import argparse
import logging
import os
from pathlib import Path

import torch
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import MegatronModule
from megatron.core.utils import unwrap_model
from megatron.training.models.base import ModelConfig
from megatron.training.utils.checkpoint_utils import (
    get_checkpoint_run_config_filename,
    read_run_config,
)
from transformers import AutoConfig

from megatron_speech.conversion import CONFIG_READERS
from megatron_speech.conversion.bridge import MappingBridge
from megatron_speech.conversion.moshi import KyutaiCheckpoint, MoshiConfigReader
from megatron_speech.conversion.peft_adapter import PeftAdapterConverter
from megatron_speech.models.moshi import MoshiConfig
from megatron_speech.models.speech_llm import SpeechLLMConfig, apply_component_lora

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Write the weights of a Megatron checkpoint in the format of the model it was trained from.

    - Speech LLM: a Hugging Face checkpoint, or an adapter of PEFT for a training with LoRA.
    - Moshi: a Kyutai checkpoint, laid out as the Kyutai checkpoint given. Its weights must have
      the shapes of the trained model, since the files and their weights are taken from it.

    The model is built from the run config that Megatron saves in the checkpoint, split over the
    processes of this run, whose number can differ from that of the training.
    """

    def parse_args() -> argparse.Namespace:
        """Parse ``argv`` and check the directories before the model is built."""
        parser = argparse.ArgumentParser(
            description="Write a Megatron checkpoint of a speech LLM in the Hugging Face format, "
            "or as an adapter of PEFT if it was trained with LoRA, and one of Moshi in Kyutai's "
            "format."
        )
        parser.add_argument(
            "checkpoint_dir", type=Path, help="directory of one iteration, such as iter_0001000"
        )
        parser.add_argument(
            "source_checkpoint",
            help="for a speech LLM, Hugging Face model id or directory that the training started "
            "from; its config, tokenizer and processor files are copied, or with LoRA, its id or "
            "absolute path is written in the adapter instead. For Moshi, directory of a Kyutai "
            "checkpoint whose weights have the shapes of the model, such as that of moshiko; its "
            "files are copied, with the weights of the model in place of its own",
        )
        parser.add_argument("output_dir", type=Path)
        args = parser.parse_args(argv)
        if not Path(get_checkpoint_run_config_filename(str(args.checkpoint_dir))).is_file():
            parser.error(f"checkpoint_dir has no run config of Megatron: {args.checkpoint_dir}")
        if args.output_dir.exists():
            parser.error(f"output_dir already exists: {args.output_dir}")
        return args

    def build_model_config() -> SpeechLLMConfig | MoshiConfig:
        """Build the config of the trained model, split over the processes of this run."""
        run_config = read_run_config(get_checkpoint_run_config_filename(str(args.checkpoint_dir)))
        transformer_section = run_config["model"]["llm_config"]["transformer"]
        transformer_section["tensor_model_parallel_size"] = torch.distributed.get_world_size()
        transformer_section["sequence_parallel"] = False
        config = ModelConfig.from_dict(run_config["model"])
        if not isinstance(config, SpeechLLMConfig | MoshiConfig):
            raise ValueError(
                f"checkpoint_dir holds a model of {type(config).__name__}, which this script "
                "does not write (expected SpeechLLMConfig or MoshiConfig)"
            )
        if isinstance(config, MoshiConfig) and not source_path.is_dir():
            raise ValueError(
                "source_checkpoint must be the directory of a Kyutai checkpoint for Moshi, got "
                f"{args.source_checkpoint}"
            )
        return config

    def save_speech_llm(config: SpeechLLMConfig, model: MegatronModule) -> None:
        """Write the speech LLM as a Hugging Face checkpoint or, with LoRA, as a PEFT adapter."""
        hf_config = AutoConfig.from_pretrained(args.source_checkpoint)
        if hf_config.model_type not in CONFIG_READERS:
            raise ValueError(
                f"source_checkpoint={args.source_checkpoint} has the model type "
                f"{hf_config.model_type!r} (expected one of {sorted(CONFIG_READERS)})"
            )
        mappings = CONFIG_READERS[hf_config.model_type](hf_config).build_mappings()
        if config.lora_config is not None:
            # A relative path would not lead to the base model from another working directory.
            base_model = (
                str(source_path.absolute()) if source_path.is_dir() else args.source_checkpoint
            )
            PeftAdapterConverter(mappings).save_adapter(model, args.output_dir, base_model)
        else:
            MappingBridge(mappings).save_hf_checkpoint(
                [model],
                PreTrainedCausalLM.from_pretrained(args.source_checkpoint),
                args.output_dir,
            )

    def save_moshi(config: MoshiConfig, model: MegatronModule) -> None:
        """Write Moshi as a Kyutai checkpoint, laid out as the one in ``source_checkpoint``."""
        MappingBridge(
            MoshiConfigReader(config.lm_config).build_mappings(config.stream_names)
        ).save_safetensors_checkpoint(
            [model], KyutaiCheckpoint(source_path, config.lm_config["dep_q"]), args.output_dir
        )

    args = parse_args()
    # A Hugging Face model id for a speech LLM, or a directory.
    source_path = Path(args.source_checkpoint)
    logging.basicConfig(level=logging.INFO)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.distributed.init_process_group(backend="nccl")
    parallel_state.initialize_model_parallel(torch.distributed.get_world_size())
    # Megatron's layers draw their initial weights, which the checkpoint replaces.
    model_parallel_cuda_manual_seed(0)
    config = build_model_config()
    [wrapped_model] = config.get_builder_cls()(config).build_distributed_models(
        ProcessGroupCollection.use_mpu_process_groups(), wrap_with_ddp=False
    )
    model = unwrap_model(wrapped_model)
    if isinstance(config, SpeechLLMConfig) and config.lora_config is not None:
        apply_component_lora(config, [model])
    state_dict = dist_checkpointing.load(
        {
            "model": model.sharded_state_dict(
                metadata={
                    "dp_cp_group": parallel_state.get_data_parallel_group(
                        with_context_parallel=True
                    )
                }
            )
        },
        str(args.checkpoint_dir),
    )
    model.load_state_dict(state_dict["model"])
    if isinstance(config, MoshiConfig):
        save_moshi(config, model)
    else:
        save_speech_llm(config, model)
    logger.info("wrote %s to %s", args.checkpoint_dir, args.output_dir)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
