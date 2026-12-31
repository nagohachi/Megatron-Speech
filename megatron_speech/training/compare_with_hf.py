import argparse
import json
import logging
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import yaml
from peft import get_peft_model
from transformers import Qwen3ASRForConditionalGeneration

from megatron_speech.conversion.peft_adapter import PeftAdapterConverter
from megatron_speech.models.speech_llm import ComponentLoRAConfig
from megatron_speech.training.config import ConfigDict, RunConfigLoader
from megatron_speech.training.hf_trainer import HFTrainer, TrainingStepMetrics
from megatron_speech.training.recipes import SpeechLLMRecipe

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Train a speech LLM with Megatron and with Hugging Face and compare each step.

    The two trainings run one after the other from the same weights on the same rows.
    ``steps.jsonl``, with the loss and the gradient norm of both at each step, the run config and
    Megatron's log are written to ``output_dir``. With ``model.lora`` and without
    ``model.lora_adapter``, the adapter that both trainings start from is written there too.
    """

    def parse_args() -> argparse.Namespace:
        """Parse ``argv`` and check the output directory before the first training."""
        parser = argparse.ArgumentParser(
            description="Compare the loss and the gradient norm of each training step between "
            "Megatron and Hugging Face."
        )
        parser.add_argument("--output-dir", type=Path, required=True)
        parser.add_argument("--config", type=Path, required=True, help="run config (YAML)")
        parser.add_argument("overrides", nargs="*", help="dotted overrides, e.g. megatron.lr=1e-5")
        args = parser.parse_args(argv)
        if args.output_dir.exists():
            parser.error(f"--output-dir already exists: {args.output_dir}")
        return args

    def build_run_config() -> ConfigDict:
        """Read the run config and change what the comparison needs.

        Every step is logged, and there are no validation and no checkpoints.
        """
        run_config = RunConfigLoader.load(args.config, args.overrides)
        megatron_section = {
            key.replace("_", "-"): value for key, value in run_config["megatron"].items()
        }
        if megatron_section.get("sequence-parallel"):
            raise ValueError(
                "megatron.sequence-parallel is not supported: its padding changes the rows"
            )
        if megatron_section.get("optimizer", "adam") != "adam":
            raise ValueError(
                f"megatron.optimizer={megatron_section['optimizer']!r} is not supported; "
                "Hugging Face's side uses AdamW"
            )
        for key in ("save", "load"):
            megatron_section.pop(key, None)
        megatron_section["log-interval"] = 1
        run_config["data"].pop("valid_shar_dirs", None)
        return {**run_config, "megatron": megatron_section}

    def write_initial_adapter() -> Path:
        """Write a PEFT adapter of the layers of ``model.lora``, as PEFT starts one: A random, B 0.

        Both trainings start from it, since Megatron and PEFT draw A differently.
        """
        recipe = SpeechLLMRecipe(run_config)
        peft_config = PeftAdapterConverter(recipe.config_reader.build_mappings()).build_peft_config(
            ComponentLoRAConfig.build(run_config["model"]["lora"])
        )
        model = Qwen3ASRForConditionalGeneration.from_pretrained(recipe.hf_checkpoint)
        adapter_dir = args.output_dir / "initial_adapter"
        get_peft_model(model, peft_config).save_pretrained(adapter_dir)
        return adapter_dir

    def train_with_megatron() -> list[TrainingStepMetrics]:
        """Train in new processes, one for each tensor parallel rank, and read their log."""
        config_path = args.output_dir / "run.yaml"
        config_path.write_text(yaml.safe_dump(run_config))
        num_processes = run_config["megatron"].get("tensor-model-parallel-size", 1)
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
        command += ["--nproc-per-node", str(num_processes)]
        command += ["-m", "megatron_speech.training.train", "--config", str(config_path)]
        log_path = args.output_dir / "megatron.log"
        with open(log_path, "w") as log_file:
            subprocess.run(command, stdout=log_file, stderr=subprocess.STDOUT, check=True)
        return [
            TrainingStepMetrics(float(loss), float(grad_norm))
            for loss, grad_norm in re.findall(
                r"iteration +\d+/.* lm loss: (\S+) .* grad norm: (\S+) ", log_path.read_text()
            )
        ]

    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    run_config = build_run_config()
    args.output_dir.mkdir(parents=True)
    model_section = run_config["model"]
    if model_section.get("lora") is not None and model_section.get("lora_adapter") is None:
        model_section["lora_adapter"] = str(write_initial_adapter())
    megatron_steps = train_with_megatron()
    hf_steps = HFTrainer(
        RunConfigLoader.merge_dicts(run_config, {"megatron": {"tensor-model-parallel-size": 1}})
    ).train()

    with open(args.output_dir / "steps.jsonl", "w") as steps_file:
        for index, (megatron_step, hf_step) in enumerate(
            zip(megatron_steps, hf_steps, strict=True), start=1
        ):
            step = {"step": index, "megatron": asdict(megatron_step), "hf": asdict(hf_step)}
            steps_file.write(json.dumps(step) + "\n")
            logger.info(
                "step %d: loss %.6f (Megatron) %.6f (HF), gradient norm %.3f (Megatron) %.3f (HF)",
                index,
                megatron_step.loss,
                hf_step.loss,
                megatron_step.grad_norm,
                hf_step.grad_norm,
            )


if __name__ == "__main__":
    main()
