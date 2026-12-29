import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from megatron_speech.training.config import ConfigDict
from tests.noise_shar import write_noise_shar
from tests.numerical_error import TOLERANCES, WITH_DTYPES
from tests.small_hf_checkpoint import save_small_hf_checkpoint

logger = logging.getLogger(__name__)

NUM_STEPS = 5
# Megatron logs the loss with 7 digits and the gradient norm with 3 decimals.
ROUNDING_ERRORS = {"loss": 0.0, "grad_norm": 5e-4}


@pytest.fixture(name="run_config")
def build_run_config(tmp_path: Path) -> ConfigDict:
    """Build the run config that trains a small Qwen3-ASR on noise, with every schedule in use."""
    hf_dir = save_small_hf_checkpoint(tmp_path / "hf")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    # 0.2 s to 1.4 s of audio at 16 kHz. Below 0.5 s, Hugging Face pads the audio. The loader gives
    # no row without audio or target tokens, since every example has both.
    shar_dir = write_noise_shar(data_dir, [3200 + 1000 * index for index in range(20)], 16000)
    return {
        "model": {"type": "speech_llm", "hf_checkpoint": str(hf_dir)},
        "data": {
            "train_shar_dirs": [str(shar_dir)],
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
            "train-iters": NUM_STEPS,
            "lr": 1.0e-3,
            "min-lr": 1.0e-4,
            "lr-decay-style": "cosine",
            "lr-warmup-iters": 2,
            "weight-decay": 0.1,
            "clip-grad": 1.0,
        },
    }


@pytest.mark.gpu
@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) > 1, reason="the script starts its own training"
)
@WITH_DTYPES
@pytest.mark.parametrize("tensor_parallel_size", [1, 2], ids=["tp1", "tp2"])
def test_steps_match_hf(
    run_config: ConfigDict, dtype: torch.dtype, tensor_parallel_size: int, tmp_path: Path
) -> None:
    """Check that Megatron and Hugging Face have the same loss and gradient norm at each step."""
    if torch.cuda.device_count() < tensor_parallel_size:
        pytest.skip("needs a GPU for each tensor parallel rank")
    config_path = tmp_path / "run.yaml"
    config_path.write_text(yaml.safe_dump(run_config))
    output_dir = tmp_path / "comparison"
    subprocess.run(
        [
            *(sys.executable, "-m", "megatron_speech.training.compare_with_hf"),
            *("--config", config_path, "--output-dir", output_dir),
            f"megatron.bf16={dtype == torch.bfloat16}",
            f"megatron.tensor-model-parallel-size={tensor_parallel_size}",
        ],
        check=True,
    )
    lines = (output_dir / "steps.jsonl").read_text().splitlines()
    steps = [json.loads(line) for line in lines]
    assert len(steps) == NUM_STEPS
    for name, rounding_error in ROUNDING_ERRORS.items():
        errors = [
            max(abs(step["megatron"][name] - step["hf"][name]) - rounding_error, 0)
            / step["hf"][name]
            for step in steps
        ]
        logger.info(
            "%s, TP=%d: relative error of the %s at each step %s",
            dtype,
            tensor_parallel_size,
            name,
            " ".join(f"{error:.2e}" for error in errors),
        )
        assert max(errors) < TOLERANCES[dtype], name
