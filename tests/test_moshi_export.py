import logging
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import yaml
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.training.config.yaml_utils import safe_yaml_representers
from moshi.models import LMModel
from moshi.models.loaders import get_moshi_lm

from megatron_speech.models.moshi import MoshiConfig, build_moshi
from megatron_speech.models.multi_stream import MultiStreamMimoModel
from tests.hf_reference import take_rank0_path
from tests.numerical_error import TOLERANCES, WITH_MODULE_SCOPED_DTYPES, calc_relative_error
from tests.small_moshi import (
    LM_CONFIG,
    build_moshi_config,
    build_recording_windows,
    calc_forward_step_losses,
    run_reference,
    save_kyutai_checkpoint,
)

logger = logging.getLogger(__name__)
pytestmark = [pytest.mark.gpu, WITH_MODULE_SCOPED_DTYPES]


@pytest.fixture(name="config", scope="module")
def build_config(dtype: torch.dtype, tensor_parallel_size: int) -> MoshiConfig:
    """Build the config of the Moshi under test, which the Megatron checkpoint holds."""
    return build_moshi_config(dtype, tensor_parallel_size)


@pytest.fixture(name="model", scope="module")
def build_trained_model(config: MoshiConfig) -> MultiStreamMimoModel:
    """Build the Moshi under test with Megatron's initial weights, which no checkpoint has."""
    model_parallel_cuda_manual_seed(0)
    return build_moshi(config, ProcessGroupCollection.use_mpu_process_groups()).cuda()


@pytest.fixture(name="work_dir", scope="module")
def save_checkpoints(
    config: MoshiConfig, model: MultiStreamMimoModel, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Save the model as Megatron does in training, and a Kyutai checkpoint of its shapes.

    Returns
    -------
    Path
        Directory of rank 0 with ``iter_0000001``, the Megatron checkpoint, and ``kyutai``, a
        Kyutai checkpoint of an ``LMModel`` with other weights.
    """
    work_dir = take_rank0_path(tmp_path_factory.mktemp("export"))
    checkpoint_dir = work_dir / "iter_0000001"
    if torch.distributed.get_rank() == 0:
        checkpoint_dir.mkdir()
        with safe_yaml_representers():  # as Megatron writes the file
            run_config = yaml.safe_dump({"model": config.as_dict()})
        (checkpoint_dir / "run_config.yaml").write_text(run_config)
        torch.manual_seed(1)
        save_kyutai_checkpoint(LMModel(**LM_CONFIG), work_dir / "kyutai")
    torch.distributed.barrier()
    dp_cp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
    dist_checkpointing.save(
        {"model": model.sharded_state_dict(metadata={"dp_cp_group": dp_cp_group})},
        str(checkpoint_dir),
    )
    return work_dir


@pytest.fixture(name="export_moshi", scope="module")
def build_export_command(
    work_dir: Path,
) -> Callable[[Path, Path], subprocess.CompletedProcess[str]]:
    """Return a function that exports the Megatron checkpoint with the script on one process."""

    def export_moshi(kyutai_dir: Path, output_dir: Path) -> subprocess.CompletedProcess[str]:
        """Export the Megatron checkpoint into ``output_dir``, laid out as ``kyutai_dir``."""
        # torch.distributed.run sets the variables of its own processes.
        env = {name: value for name, value in os.environ.items() if name != "MASTER_PORT"}
        return subprocess.run(
            [
                *(sys.executable, "-m", "torch.distributed.run", "--standalone"),
                *("--nproc-per-node", "1", "-m", "megatron_speech.conversion.export"),
                *(work_dir / "iter_0000001", kyutai_dir, output_dir),
            ],
            env=env,
            capture_output=True,
            text=True,
        )

    return export_moshi


@pytest.fixture(name="exported_model", scope="module")
def load_exported_model(
    export_moshi: Callable[[Path, Path], subprocess.CompletedProcess[str]], work_dir: Path
) -> LMModel:
    """Export the Megatron checkpoint and load it with moshi's ``get_moshi_lm``, in fp32."""
    if torch.distributed.get_rank() == 0:
        result = export_moshi(work_dir / "kyutai", work_dir / "exported")
        assert result.returncode == 0, result.stderr
    torch.distributed.barrier()
    return get_moshi_lm(
        work_dir / "exported" / "model.safetensors",
        LM_CONFIG,
        # safetensors reads "cuda" as the first GPU, not the one of this rank.
        device=f"cuda:{torch.cuda.current_device()}",
        dtype=torch.float32,
    )


def test_exported_model_gives_losses_of_model(
    exported_model: LMModel,
    model: MultiStreamMimoModel,
    dtype: torch.dtype,
    tensor_parallel_size: int,
) -> None:
    """Check that moshi's ``LMModel`` with the exported weights gives the losses of the model."""
    windows = build_recording_windows()
    with torch.no_grad():
        losses = calc_forward_step_losses(model, windows)
        exported_losses = run_reference(exported_model, windows)
    errors = {
        "text loss": calc_relative_error(losses["text loss"], exported_losses.text_loss),
        "audio loss": calc_relative_error(losses["audio loss"], exported_losses.audio_loss),
    }
    logger.info(
        "%s, TP=%d: loss relative errors of the exported model %s",
        dtype,
        tensor_parallel_size,
        ", ".join(f"{name} {error:.2e}" for name, error in errors.items()),
    )
    assert all(error < TOLERANCES[dtype] for error in errors.values()), errors


def test_rejects_kyutai_checkpoint_of_other_shapes(
    export_moshi: Callable[[Path, Path], subprocess.CompletedProcess[str]], work_dir: Path
) -> None:
    """Check that the script fails for a Kyutai checkpoint whose weights have other shapes."""
    if torch.distributed.get_rank() != 0:
        return
    save_kyutai_checkpoint(
        LMModel(**{**LM_CONFIG, "dim": 2 * LM_CONFIG["dim"]}), work_dir / "kyutai_of_other_dim"
    )
    result = export_moshi(work_dir / "kyutai_of_other_dim", work_dir / "rejected")
    assert result.returncode != 0
    assert "has the shape" in result.stderr, result.stderr
