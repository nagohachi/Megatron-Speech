import logging
from pathlib import Path

import pytest
import torch
from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from moshi.models import LMModel
from safetensors.torch import load_file, save_file

from megatron_speech.conversion.bridge import MappingBridge
from megatron_speech.conversion.moshi import (
    KyutaiCheckpoint,
    KyutaiStateSource,
    KyutaiTableMapping,
    MoshiConfigReader,
)
from megatron_speech.models.moshi import build_moshi
from megatron_speech.models.multi_stream import MultiStreamMimoModel
from tests.hf_reference import take_rank0_path
from tests.numerical_error import TOLERANCES, WITH_DTYPES, calc_relative_error
from tests.small_moshi import (
    AUDIO_CARD,
    AUDIO_STREAM_NAMES,
    CODEC_WEIGHT_NAME,
    LM_CONFIG,
    NUM_CODEBOOKS,
    build_moshi_config,
    build_recording_windows,
    build_reference_lm_model,
    calc_forward_step_losses,
    run_reference,
    save_kyutai_checkpoint,
)

logger = logging.getLogger(__name__)

BRIDGE = MappingBridge(MoshiConfigReader(LM_CONFIG).build_mappings(AUDIO_STREAM_NAMES))


@pytest.fixture(name="reference")
def build_reference() -> LMModel:
    """Build Kyutai's fp32 ``LMModel`` with random weights, the same on every rank."""
    return build_reference_lm_model()


@pytest.fixture(name="kyutai_dir")
def save_reference_checkpoint(reference: LMModel, tmp_path: Path) -> Path:
    """Save the weights of ``reference`` as a Kyutai checkpoint, with a codec weight."""
    save_kyutai_checkpoint(reference, tmp_path / "kyutai")
    return tmp_path / "kyutai"


@pytest.fixture(name="moshi")
def load_moshi(
    kyutai_dir: Path, dtype: torch.dtype, tensor_parallel_size: int
) -> MultiStreamMimoModel:
    """Build the Moshi under test and load the weights of the Kyutai checkpoint into it."""
    model_parallel_cuda_manual_seed(0)
    moshi = build_moshi(
        build_moshi_config(dtype, tensor_parallel_size),
        ProcessGroupCollection.use_mpu_process_groups(),
    ).cuda()
    BRIDGE.load_weights_hf_to_megatron(KyutaiCheckpoint(kyutai_dir, NUM_CODEBOOKS), [moshi])
    return moshi


@pytest.mark.gpu
@WITH_DTYPES
def test_loaded_model_gives_moshi_losses(
    moshi: MultiStreamMimoModel,
    reference: LMModel,
    dtype: torch.dtype,
    tensor_parallel_size: int,
) -> None:
    """Check that the model with the loaded weights gives the losses of Kyutai's ``LMModel``."""
    windows = build_recording_windows()
    with torch.no_grad():
        losses = calc_forward_step_losses(moshi, windows)
        reference_losses = run_reference(reference, windows)
    errors = {
        "text loss": calc_relative_error(losses["text loss"], reference_losses.text_loss),
        "audio loss": calc_relative_error(losses["audio loss"], reference_losses.audio_loss),
    }
    logger.info(
        "%s, TP=%d: loss relative errors after loading %s",
        dtype,
        tensor_parallel_size,
        ", ".join(f"{name} {error:.2e}" for name, error in errors.items()),
    )
    assert all(error < TOLERANCES[dtype] for error in errors.values()), errors


@pytest.fixture(name="saved_weights")
def save_and_read_checkpoint(
    moshi: MultiStreamMimoModel, kyutai_dir: Path, tmp_path: Path
) -> dict[str, dict[str, torch.Tensor]]:
    """Save the loaded model as a Kyutai checkpoint and read back the weights of each file."""
    # Rank 0 writes the files, into its own tmp_path.
    saved_dir = take_rank0_path(tmp_path) / "saved"
    BRIDGE.save_safetensors_checkpoint(
        [moshi], KyutaiCheckpoint(kyutai_dir, NUM_CODEBOOKS), saved_dir
    )
    return {path.name: load_file(path) for path in saved_dir.glob("*.safetensors")}


@pytest.mark.gpu
@WITH_DTYPES
def test_saved_checkpoint_has_kyutai_files(
    saved_weights: dict[str, dict[str, torch.Tensor]], kyutai_dir: Path
) -> None:
    """Check that each file of the saved checkpoint has the weight names of the original file."""
    original_names = {
        path.name: sorted(load_file(path)) for path in kyutai_dir.glob("*.safetensors")
    }
    assert {name: sorted(weights) for name, weights in saved_weights.items()} == original_names


@pytest.mark.gpu
@WITH_DTYPES
def test_saved_checkpoint_restores_kyutai_weights(
    saved_weights: dict[str, dict[str, torch.Tensor]], kyutai_dir: Path, dtype: torch.dtype
) -> None:
    """Check that every weight of the saved checkpoint is that of the Kyutai checkpoint.

    The model's weights pass through its dtype, so in bf16 they equal the original ones rounded;
    the codec's weight is copied as it is.
    """
    saved = {name: weight for weights in saved_weights.values() for name, weight in weights.items()}
    mismatched_names = []
    for path in kyutai_dir.glob("*.safetensors"):
        for name, weight in load_file(path).items():
            expected = weight if name == CODEC_WEIGHT_NAME else weight.to(dtype)
            if name not in saved or not torch.equal(saved[name], expected):
                mismatched_names.append(name)
    assert not mismatched_names


def test_rejects_stream_names_of_another_count() -> None:
    """Check that stream names that are not ``n_q`` raise ValueError naming the setting."""
    with pytest.raises(ValueError, match="n_q"):
        MoshiConfigReader(LM_CONFIG).build_mappings(AUDIO_STREAM_NAMES[:-1])


@pytest.mark.parametrize(
    ("positions", "message"), [([0], "lack some"), ([0, 1, 2], "at position 2")]
)
def test_rejects_weights_at_other_positions(
    tmp_path: Path, positions: list[int], message: str
) -> None:
    """Check that saving raises ValueError for split weights that do not fill two positions."""
    stacked_name = "depformer.layers.0.self_attn.out_proj.weight"
    save_file({stacked_name: torch.zeros(4, 2)}, tmp_path / "model.safetensors")
    source = KyutaiStateSource(SafeTensorsStateSource(tmp_path), num_codebooks=2)
    split_weights = [
        (f"depformer.layers.0.self_attn.out_projs.{position}.weight", torch.zeros(2, 2))
        for position in positions
    ]
    with pytest.raises(ValueError, match=message):
        source.save_generator(split_weights, tmp_path / "saved")


def test_rejects_table_of_another_row_count() -> None:
    """Check that a table without the rows of the config raises ValueError naming the weight."""
    mapping = KyutaiTableMapping("embedding.weight", "emb.0.weight", num_rows=AUDIO_CARD + 1)
    with pytest.raises(ValueError, match=r"emb\.0\.weight has 16 rows, not the 17"):
        mapping.hf_to_megatron(torch.zeros(AUDIO_CARD, 2), torch.nn.Module())
