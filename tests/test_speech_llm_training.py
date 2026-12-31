import logging
import math
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice, pairwise
from pathlib import Path

import pytest
import torch
import yaml
from megatron.training.models.base import ModelConfig
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from torch.distributed.checkpoint import FileSystemReader
from transformers import Qwen3ASRForConditionalGeneration

from megatron_speech.components.encoders.qwen3_asr import Qwen3ASREncoderConfig
from megatron_speech.components.frontends.qwen3_asr import Qwen3ASRLogMel
from megatron_speech.data.dataset import AudioTextDataset
from megatron_speech.data.provider import PackedRowDatasetsProvider
from megatron_speech.data.qwen3_asr import Qwen3ASRExampleBuilder
from megatron_speech.models.speech_llm import SpeechLLMConfig
from megatron_speech.training.config import ConfigDict
from megatron_speech.training.recipes import SpeechLLMRecipe
from tests.hf_audio_inputs import build_hf_audio_inputs
from tests.noise_shar import write_noise_shar
from tests.numerical_error import TOLERANCES, WITH_DTYPES, WITH_MODULE_SCOPED_DTYPES
from tests.one_process import WITH_ONE_PROCESS
from tests.small_hf_checkpoint import save_small_hf_checkpoint

logger = logging.getLogger(__name__)
# In module scope, the LoRA tests of a dtype and a TP size share one training.
WITH_TP_SIZES = pytest.mark.parametrize(
    "tensor_parallel_size", [1, 2], ids=["tp1", "tp2"], scope="module"
)

pytestmark = [pytest.mark.gpu, WITH_ONE_PROCESS]

NUM_STEPS = 10
NUM_ROWS_PER_STEP = 2
# 0.5 s to 1.3 s of audio at 16 kHz.
UTTERANCE_LENGTHS = [8000 + 640 * index for index in range(20)]


@pytest.fixture(name="hf_dir", scope="module")
def build_hf_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Save a small Qwen3-ASR with random weights and the tokenizer of the released one."""
    return save_small_hf_checkpoint(tmp_path_factory.mktemp("hf"))


@pytest.fixture(name="run_config", scope="module")
def build_run_config(hf_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> ConfigDict:
    """Build the run config that trains the small model on noise."""
    shar_dir = write_noise_shar(
        tmp_path_factory.mktemp("data"), UTTERANCE_LENGTHS, sampling_rate=16000
    )
    return {
        "model": {"type": "speech_llm", "hf_checkpoint": str(hf_dir)},
        "data": {
            "train_shar_dirs": [str(shar_dir)],
            "valid_shar_dirs": [str(shar_dir)],
            "language": "English",
            "token_bucketing_config": {
                "max_tokens_per_batch": 256,
                "max_tokens_per_example": 128,
                "num_buckets": 2,
                "buffer_size": 20,
            },
        },
        "megatron": {
            "global-batch-size": NUM_ROWS_PER_STEP,
            "lr": 1.0e-2,
            "bf16": True,
            "log-interval": 1,
            "eval-interval": 5,
            "eval-iters": 1,
        },
    }


@pytest.fixture(name="run_training", scope="module")
def build_training_command(
    run_config: ConfigDict, tmp_path_factory: pytest.TempPathFactory
) -> Callable[..., str]:
    """Build a function that trains the small model in new processes and returns the log.

    The function takes overrides of the run config, such as ``megatron.train-iters=2``, and the
    numbers of tensor parallel and data parallel ranks.
    """
    config_path = tmp_path_factory.mktemp("run") / "run.yaml"
    config_path.write_text(yaml.safe_dump(run_config))

    def run_training(
        *overrides: str, tensor_parallel_size: int = 1, data_parallel_size: int = 1
    ) -> str:
        """Train with ``overrides`` and return what the training logs."""
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
        command += ["--nproc-per-node", str(tensor_parallel_size * data_parallel_size)]
        command += ["-m", "megatron_speech.training.train", "--config", str(config_path)]
        command += [f"megatron.tensor-model-parallel-size={tensor_parallel_size}", *overrides]
        # The tests of other modules leave up to 46 GB in this process's cache.
        torch.cuda.empty_cache()
        process = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
        )
        assert process.returncode == 0, process.stdout[-5000:]
        return process.stdout

    return run_training


@pytest.fixture(name="checkpoint_dir", scope="module")
def build_checkpoint_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the directory of the checkpoints of the training that the tests share."""
    return tmp_path_factory.mktemp("checkpoint")


@pytest.fixture(name="training_log", scope="module")
def train_small_model(run_training: Callable[..., str], checkpoint_dir: Path) -> str:
    """Train the small model from the Hugging Face weights and return the log."""
    return run_training(f"megatron.train-iters={NUM_STEPS}", f"megatron.save={checkpoint_dir}")


def run_hf_model(model: torch.nn.Module, run_config: ConfigDict) -> float:
    """Run Hugging Face's ``model`` on the utterances of the first step, one at a time.

    The rows of the step are read again with the train loader, whose order the seed fixes.
    Returns the mean loss over the target tokens.
    """
    recipe = SpeechLLMRecipe(run_config)
    encoder_section = {
        key: value for key, value in recipe.model_section["encoder"].items() if key != "type"
    }
    encoder_config = Qwen3ASREncoderConfig(**encoder_section)
    log_mel_config = recipe.build_log_mel_config()
    example_builder = Qwen3ASRExampleBuilder(
        recipe.processor, log_mel_config, encoder_config, recipe.language, recipe.force_language
    )
    provider = PackedRowDatasetsProvider(
        recipe.data_config,
        AudioTextDataset(example_builder, pad_to_multiple=1),
        num_microbatches_per_evaluation=1,
    )
    log_mel = Qwen3ASRLogMel(log_mel_config)
    summed_loss, num_target_tokens = 0.0, 0.0
    for batch in islice(provider.build_train_loader(0, 1, 0), NUM_ROWS_PER_STEP):
        segments = pairwise(batch.cu_seqlens.tolist())
        for waveform, (start, end) in zip(batch.waveforms, segments, strict=True):
            with torch.no_grad():
                logits = model(
                    input_ids=batch.input_ids[:, start:end].cuda(),
                    **build_hf_audio_inputs(log_mel([waveform]), encoder_config),
                ).logits[0]
            losses = torch.nn.functional.cross_entropy(
                logits, batch.labels[0, start:end].cuda(), reduction="none"
            )
            loss_mask = batch.loss_mask[0, start:end].cuda()
            summed_loss += (losses * loss_mask).sum().item()
            num_target_tokens += loss_mask.sum().item()
    return summed_loss / num_target_tokens


@pytest.fixture(name="hf_loss", scope="module")
def run_reference(hf_dir: Path, run_config: ConfigDict) -> float:
    """Return the loss of Hugging Face's model in fp32 on the first step."""
    model = Qwen3ASRForConditionalGeneration.from_pretrained(hf_dir, dtype=torch.float32)
    return run_hf_model(model.cuda(), run_config)


# PEFT's pattern of the whole names of the HF layers that LoRA of the encoder and the LLM adapts.
HF_LORA_TARGET_MODULES = (
    r"model\.audio_tower\.layers\.\d+\.(self_attn\.(q|k|v|out)_proj|fc1|fc2)"
    r"|model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
)


@pytest.fixture(name="adapter_dir", scope="module")
def build_adapter(hf_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Save a PEFT adapter of the encoder and the LLM whose A and B are both random."""
    model = Qwen3ASRForConditionalGeneration.from_pretrained(hf_dir, dtype=torch.float32)
    torch.manual_seed(0)
    lora_config = LoraConfig(
        r=4, lora_alpha=8, target_modules=HF_LORA_TARGET_MODULES, init_lora_weights=False
    )
    adapter_dir = tmp_path_factory.mktemp("adapter")
    get_peft_model(model, lora_config).save_pretrained(adapter_dir)
    return adapter_dir


@pytest.fixture(name="hf_adapter_loss", scope="module")
def run_peft_reference(hf_dir: Path, adapter_dir: Path, run_config: ConfigDict) -> float:
    """Return the loss of Hugging Face's model in fp32 with the PEFT adapter on the first step."""
    model = Qwen3ASRForConditionalGeneration.from_pretrained(hf_dir, dtype=torch.float32)
    return run_hf_model(PeftModel.from_pretrained(model, adapter_dir).cuda(), run_config)


@WITH_DTYPES
@WITH_TP_SIZES
def test_first_loss_matches_hf(
    run_training: Callable[..., str],
    hf_loss: float,
    dtype: torch.dtype,
    tensor_parallel_size: int,
) -> None:
    """Check that the loss before the first update is Hugging Face's on the same utterances."""
    if torch.cuda.device_count() < tensor_parallel_size:
        pytest.skip("needs a GPU for each tensor parallel rank")
    log = run_training(
        "megatron.train-iters=1",
        f"megatron.bf16={dtype == torch.bfloat16}",
        "data.valid_shar_dirs=[]",
        tensor_parallel_size=tensor_parallel_size,
    )
    [loss] = re.findall(r"iteration +1/.* lm loss: (\S+) ", log)
    error = abs(float(loss) - hf_loss) / hf_loss
    logger.info("%s, TP=%d: loss relative error %.2e", dtype, tensor_parallel_size, error)
    assert error < TOLERANCES[dtype]


@WITH_DTYPES
@WITH_TP_SIZES
def test_first_loss_with_lora_adapter_matches_peft(
    run_training: Callable[..., str],
    adapter_dir: Path,
    hf_adapter_loss: float,
    dtype: torch.dtype,
    tensor_parallel_size: int,
) -> None:
    """Check that the loss before the first update with ``model.lora_adapter`` is PEFT's."""
    if torch.cuda.device_count() < tensor_parallel_size:
        pytest.skip("needs a GPU for each tensor parallel rank")
    log = run_training(
        "model.lora={components: [encoder, language_model], r: 4, lora_alpha: 8}",
        f"model.lora_adapter={adapter_dir}",
        "megatron.train-iters=1",
        f"megatron.bf16={dtype == torch.bfloat16}",
        "data.valid_shar_dirs=[]",
        tensor_parallel_size=tensor_parallel_size,
    )
    [loss] = re.findall(r"iteration +1/.* lm loss: (\S+) ", log)
    error = abs(float(loss) - hf_adapter_loss) / hf_adapter_loss
    logger.info(
        "%s, TP=%d with an adapter: loss relative error %.2e (PEFT loss %.4f)",
        dtype,
        tensor_parallel_size,
        error,
        hf_adapter_loss,
    )
    assert error < TOLERANCES[dtype]


def test_frozen_encoder_keeps_hf_weights(
    run_training: Callable[..., str], hf_dir: Path, tmp_path: Path
) -> None:
    """Check that ``model.frozen_components`` trains the projector but not the encoder."""
    run_training(
        "model.frozen_components=[encoder]",
        "megatron.train-iters=2",
        "megatron.bf16=False",
        f"megatron.save={tmp_path}",
    )
    checkpoint_dir = tmp_path / "iter_0000002"
    encoder_name = "modality_submodules.audio.encoders.encoder.conv2d1.weight"
    projector_name = "modality_submodules.audio.input_projections.0.layers.0.weight"
    metadata = FileSystemReader(checkpoint_dir).read_metadata().state_dict_metadata
    checkpoint_encoder_weight = torch.empty(metadata[encoder_name].size)
    checkpoint_projector_weight = torch.empty(metadata[projector_name].size)
    torch.distributed.checkpoint.load(
        {encoder_name: checkpoint_encoder_weight, projector_name: checkpoint_projector_weight},
        checkpoint_id=checkpoint_dir,
        no_dist=True,
    )
    hf_weights = load_file(hf_dir / "model.safetensors")
    hf_encoder_weight = hf_weights["model.audio_tower.conv2d1.weight"]
    hf_projector_weight = hf_weights["model.multi_modal_projector.linear_1.weight"]
    assert torch.equal(checkpoint_encoder_weight, hf_encoder_weight)
    assert not torch.equal(checkpoint_projector_weight, hf_projector_weight)


@dataclass
class LoRATraining:
    """Result of the LoRA training that the tests of LoRA read.

    It holds the dtype, the loss of the first of the two steps, and the weights of
    ``LORA_CHECKPOINT_NAMES`` in the saved checkpoint, keyed by their roles.
    """

    dtype: torch.dtype
    first_loss: float
    checkpoint_weights: dict[str, torch.Tensor]


# Megatron stacks the weights of the layers in one tensor of each name.
LLM_LINEAR_PROJ = "language_model.decoder.layers.self_attention.linear_proj."
ENCODER_LINEAR_PROJ = (
    "modality_submodules.audio.encoders.encoder.transformer.layers.self_attention.linear_proj."
)
# Names in the checkpoint, and in the Hugging Face checkpoint for those that it holds.
LORA_CHECKPOINT_NAMES = {
    "llm_embeddings": "language_model.embedding.word_embeddings.weight",
    "llm_linear_proj": f"{LLM_LINEAR_PROJ}weight",
    "llm_lora_b": f"{LLM_LINEAR_PROJ}lora_b.0",
    "encoder_linear_proj": f"{ENCODER_LINEAR_PROJ}weight",
    "encoder_lora_b": f"{ENCODER_LINEAR_PROJ}lora_b.0",
    "projector": "modality_submodules.audio.input_projections.0.layers.0.weight",
}
HF_NAMES = {
    "llm_embeddings": "model.language_model.embed_tokens.weight",
    "llm_linear_proj": "model.language_model.layers.0.self_attn.o_proj.weight",
    "encoder_linear_proj": "model.audio_tower.layers.0.self_attn.out_proj.weight",
    "projector": "model.multi_modal_projector.linear_1.weight",
}


@pytest.fixture(name="lora_training", scope="module")
def train_with_lora(
    dtype: torch.dtype,
    tensor_parallel_size: int,
    run_training: Callable[..., str],
    tmp_path_factory: pytest.TempPathFactory,
) -> LoRATraining:
    """Train two steps with LoRA on the encoder and the LLM and read the saved checkpoint."""
    if torch.cuda.device_count() < tensor_parallel_size:
        pytest.skip("needs a GPU for each tensor parallel rank")
    save_dir = tmp_path_factory.mktemp("lora")
    log = run_training(
        "model.lora={components: [encoder, language_model], r: 4, lora_alpha: 8}",
        "megatron.train-iters=2",
        f"megatron.bf16={dtype == torch.bfloat16}",
        "data.valid_shar_dirs=[]",
        f"megatron.save={save_dir}",
        tensor_parallel_size=tensor_parallel_size,
    )
    checkpoint_dir = save_dir / "iter_0000002"
    metadata = FileSystemReader(checkpoint_dir).read_metadata().state_dict_metadata
    checkpoint_weights = {
        name: torch.empty(metadata[name].size, dtype=dtype)
        for name in LORA_CHECKPOINT_NAMES.values()
    }
    torch.distributed.checkpoint.load(
        checkpoint_weights, checkpoint_id=checkpoint_dir, no_dist=True
    )
    return LoRATraining(
        dtype,
        float(re.findall(r"iteration +1/.* lm loss: (\S+) ", log)[0]),
        {role: checkpoint_weights[name] for role, name in LORA_CHECKPOINT_NAMES.items()},
    )


@WITH_MODULE_SCOPED_DTYPES
@WITH_TP_SIZES
def test_lora_starts_from_hf_loss(lora_training: LoRATraining, hf_loss: float) -> None:
    """Check that the first loss with LoRA, whose B is 0, is Hugging Face's."""
    error = abs(lora_training.first_loss - hf_loss) / hf_loss
    logger.info("%s with LoRA: first loss relative error %.2e", lora_training.dtype, error)
    assert error < TOLERANCES[lora_training.dtype]


@WITH_MODULE_SCOPED_DTYPES
@WITH_TP_SIZES
def test_lora_keeps_weights_of_adapted_components(
    lora_training: LoRATraining, hf_dir: Path
) -> None:
    """Check that the components with LoRA keep the Hugging Face weights under their names."""
    hf_weights = load_file(hf_dir / "model.safetensors")
    checkpoint_weights = lora_training.checkpoint_weights
    assert torch.equal(
        checkpoint_weights["llm_embeddings"],
        hf_weights[HF_NAMES["llm_embeddings"]].to(lora_training.dtype),
    )
    for role in ("llm_linear_proj", "encoder_linear_proj"):
        # The checkpoint stacks the layers; HF_NAMES name the weight of layer 0.
        hf_weight = hf_weights[HF_NAMES[role]].to(lora_training.dtype)
        assert torch.equal(checkpoint_weights[role][0], hf_weight), role


@WITH_MODULE_SCOPED_DTYPES
@WITH_TP_SIZES
def test_lora_trains_adapters(lora_training: LoRATraining) -> None:
    """Check that training moves B of the encoder's and the LLM's LoRA away from 0."""
    for role in ("llm_lora_b", "encoder_lora_b"):
        assert lora_training.checkpoint_weights[role].abs().max() > 0, role


@WITH_MODULE_SCOPED_DTYPES
@WITH_TP_SIZES
def test_lora_trains_projector(lora_training: LoRATraining, hf_dir: Path) -> None:
    """Check that the projector, which is neither frozen nor adapted, is trained whole."""
    hf_weight = load_file(hf_dir / "model.safetensors")[HF_NAMES["projector"]]
    assert not torch.equal(
        lora_training.checkpoint_weights["projector"], hf_weight.to(lora_training.dtype)
    )


def test_lora_resumes_with_data_parallel_ranks(
    run_training: Callable[..., str], tmp_path: Path
) -> None:
    """Check that two data parallel ranks save a checkpoint with LoRA and train on from it."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs a GPU for each data parallel rank")
    overrides = [
        "model.lora={components: [encoder, language_model], r: 4, lora_alpha: 8}",
        "data.valid_shar_dirs=[]",
        f"megatron.save={tmp_path}",
        f"megatron.load={tmp_path}",
        "megatron.override-opt-param-scheduler=True",
    ]
    run_training("megatron.train-iters=1", *overrides, data_parallel_size=2)
    resumed_log = run_training("megatron.train-iters=2", *overrides, data_parallel_size=2)
    assert re.findall(r"iteration +(\d+)/", resumed_log) == ["2"]


def test_training_lowers_loss(training_log: str) -> None:
    """Check that each step logs a finite loss and gradient norm and that the loss falls."""
    steps = re.findall(r"iteration +\d+/.* lm loss: (\S+) .* grad norm: (\S+) ", training_log)
    assert len(steps) == NUM_STEPS
    assert all(math.isfinite(float(value)) for step in steps for value in step)
    assert float(steps[-1][0]) < 0.8 * float(steps[0][0])


def test_checkpoint_holds_model_config(training_log: str, checkpoint_dir: Path) -> None:
    """Check that the model config is restored from the run config saved with the checkpoint."""
    path = checkpoint_dir / f"iter_{NUM_STEPS:07d}" / "run_config.yaml"
    model_config = ModelConfig.from_dict(yaml.safe_load(path.read_text())["model"])
    assert isinstance(model_config, SpeechLLMConfig)
    assert model_config.encoder_config.d_model == 32


def test_training_resumes_from_checkpoint(
    training_log: str, run_training: Callable[..., str], checkpoint_dir: Path
) -> None:
    """Check that a second run continues after the saved step, not from the first one."""
    resumed_log = run_training(
        f"megatron.train-iters={NUM_STEPS + 2}",
        f"megatron.load={checkpoint_dir}",
        # The resumed run has more steps, which Megatron refuses without this flag.
        "megatron.override-opt-param-scheduler=True",
    )
    steps = re.findall(r"iteration +(\d+)/", resumed_log)
    assert [int(step) for step in steps] == [NUM_STEPS + 1, NUM_STEPS + 2]
