import math
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import yaml
from megatron.training.models.base import ModelConfig
from transformers import AutoProcessor, Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

from megatron_speech.models.speech_llm import SpeechLLMConfig
from tests.hf_audio_inputs import HF_MODEL
from tests.noise_shar import write_noise_shar

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        int(os.environ.get("WORLD_SIZE", "1")) > 1, reason="each test starts its own training"
    ),
]

NUM_STEPS = 10
# 0.5 s to 1.3 s of audio at 16 kHz.
UTTERANCE_LENGTHS = [8000 + 640 * index for index in range(20)]


@pytest.fixture(name="hf_dir", scope="module")
def build_hf_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Save a small Qwen3-ASR with random weights and the tokenizer of the released one."""
    processor = AutoProcessor.from_pretrained(HF_MODEL)
    hf_config = Qwen3ASRConfig(
        audio_config={
            "d_model": 32,
            "encoder_layers": 1,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 64,
            "downsample_hidden_size": 8,
            "output_dim": 64,
        },
        text_config={
            "vocab_size": 151936,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 1024,
        },
        audio_token_id=processor.audio_token_id,
    )
    hf_dir = tmp_path_factory.mktemp("hf")
    torch.manual_seed(0)
    Qwen3ASRForConditionalGeneration(hf_config).save_pretrained(hf_dir)
    processor.save_pretrained(hf_dir)
    return hf_dir


@pytest.fixture(name="run_training", scope="module")
def build_training_command(
    hf_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> Callable[[Path, int], str]:
    """Build a function that trains the small model to a step and returns the log.

    The function takes the directory from which the checkpoint is loaded, if there is one, and
    in which it is saved, and the last step.
    """
    data_dir = tmp_path_factory.mktemp("data")
    shar_dir = write_noise_shar(data_dir, UTTERANCE_LENGTHS, sampling_rate=16000)
    run_config = {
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
            "global-batch-size": 2,
            "lr": 1.0e-2,
            # The resumed run has more steps, which Megatron refuses without this flag.
            "override-opt-param-scheduler": True,
            "bf16": True,
            "log-interval": 1,
            "eval-interval": 5,
            "eval-iters": 1,
        },
    }
    config_path = data_dir / "run.yaml"
    config_path.write_text(yaml.safe_dump(run_config))

    def run_training(checkpoint_dir: Path, last_step: int) -> str:
        """Train to ``last_step`` in a new process and return what it logs."""
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
        command += ["--nproc-per-node", "1", "-m", "megatron_speech.training.train"]
        command += ["--config", str(config_path), f"megatron.train-iters={last_step}"]
        command += [f"megatron.save={checkpoint_dir}", f"megatron.load={checkpoint_dir}"]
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
def train_small_model(run_training: Callable[[Path, int], str], checkpoint_dir: Path) -> str:
    """Train the small model from the Hugging Face weights and return the log."""
    return run_training(checkpoint_dir, NUM_STEPS)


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
    training_log: str, run_training: Callable[[Path, int], str], checkpoint_dir: Path
) -> None:
    """Check that a second run continues after the saved step, not from the first one."""
    resumed_log = run_training(checkpoint_dir, NUM_STEPS + 2)
    steps = re.findall(r"iteration +(\d+)/", resumed_log)
    assert [int(step) for step in steps] == [NUM_STEPS + 1, NUM_STEPS + 2]
