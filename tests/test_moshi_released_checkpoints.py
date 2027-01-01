import json
import logging
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.training.argument_utils import gpt_config_from_args
from megatron.training.arguments import parse_args, validate_args
from moshi.models import LMModel, loaders

from megatron_speech.conversion.bridge import MappingBridge
from megatron_speech.conversion.moshi import KyutaiCheckpoint, MoshiConfigReader
from megatron_speech.data.aligned_streams import (
    AlignedStreams,
    FrameStream,
    RecordingWindowing,
    StreamDelayer,
    WindowSplitter,
)
from megatron_speech.data.moshi import MoshiStreamConfig
from megatron_speech.data.multi_stream import TEXT_STREAM_NAME
from megatron_speech.models.moshi import build_moshi
from megatron_speech.models.multi_stream import MultiStreamMimoModel
from megatron_speech.training.config import ConfigDict
from megatron_speech.training.recipes import build_megatron_argv
from tests.numerical_error import TOLERANCES, calc_relative_error
from tests.small_moshi import FIRST_CODEBOOK_WEIGHT, calc_forward_step_losses, run_reference

logger = logging.getLogger(__name__)

# In fp32, the 7B model and Kyutai's LMModel take about 30 GB each, more than a 48 GB GPU holds
# together, so both run in bf16, the dtype of the released weights.
DTYPE = torch.bfloat16
REPOSITORIES = ["kyutai/moshiko-pytorch-bf16", "nu-dialogue/j-moshi", "llm-jp/llm-jp-moshi-v1"]
# Two windows, of 40 and 30 frames.
MAX_WINDOW_FRAMES = 40
NUM_RECORDING_FRAMES = 70

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.parametrize("repository", REPOSITORIES),
]


@pytest.fixture(name="checkpoint_dir")
def find_checkpoint_dir(repository: str) -> Path:
    """Return the directory of the repository in the Hugging Face cache, or skip without it."""
    try:
        return Path(snapshot_download(repository, local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip(f"{repository} is not in the Hugging Face cache")


@pytest.fixture(name="lm_config")
def read_lm_config(checkpoint_dir: Path) -> ConfigDict:
    """Read the ``LMModel`` arguments of the checkpoint, moshi's defaults for one without them."""
    config_path = checkpoint_dir / "moshi_lm_kwargs.json"
    if config_path.exists():
        return json.loads(config_path.read_text())
    return dict(loaders._lm_kwargs)


@pytest.fixture(name="stream_config")
def build_stream_config(lm_config: ConfigDict) -> MoshiStreamConfig:
    """Build the streams of the checkpoint's model."""
    return MoshiConfigReader(lm_config).build_stream_config()


@pytest.fixture(name="moshi")
def load_moshi(
    checkpoint_dir: Path,
    lm_config: ConfigDict,
    stream_config: MoshiStreamConfig,
    tensor_parallel_size: int,
) -> MultiStreamMimoModel:
    """Build the Moshi of the checkpoint's settings and load the checkpoint's weights into it."""
    reader = MoshiConfigReader(lm_config)
    megatron_args = {
        **reader.build_megatron_args(),
        "tensor-model-parallel-size": tensor_parallel_size,
        "bf16": True,
        "hidden-dropout": 0.0,
        "attention-dropout": 0.0,
        "micro-batch-size": 1,
        "seq-length": MAX_WINDOW_FRAMES,
    }
    with patch.object(sys, "argv", [sys.argv[0], *build_megatron_argv(megatron_args)]):
        args = parse_args()
    validate_args(args)
    moshi = build_moshi(
        reader.build_moshi_config(
            gpt_config_from_args(args, vocab_size_from_tokenizer=False), FIRST_CODEBOOK_WEIGHT
        ),
        ProcessGroupCollection.use_mpu_process_groups(),
    ).cuda()
    MappingBridge(
        reader.build_mappings(stream_config.audio_stream_names)
    ).load_weights_hf_to_megatron(KyutaiCheckpoint(checkpoint_dir, stream_config.dep_q), [moshi])
    return moshi


@pytest.fixture(name="windows")
def build_recording_windows(stream_config: MoshiStreamConfig) -> list[AlignedStreams]:
    """Build the delayed windows of a recording of random tokens, with PAD and EPAD in its text."""
    generator = torch.Generator().manual_seed(0)
    text_token_ids = torch.randint(
        stream_config.text_card, (NUM_RECORDING_FRAMES,), generator=generator
    )
    text_token_ids[::3] = stream_config.existing_text_padding_id
    text_token_ids[1::9] = stream_config.existing_text_end_padding_id
    values = {TEXT_STREAM_NAME: text_token_ids}
    for name in stream_config.audio_stream_names:
        values[name] = torch.randint(
            stream_config.card, (NUM_RECORDING_FRAMES,), generator=generator
        )
    frame_mask = torch.ones(NUM_RECORDING_FRAMES, dtype=torch.bool)
    recording = AlignedStreams(
        {
            name: FrameStream(stream_values, frame_mask, frame_mask)
            for name, stream_values in values.items()
        }
    )
    windowing = RecordingWindowing(
        WindowSplitter(MAX_WINDOW_FRAMES, split_evenly=False, min_frames=0),
        StreamDelayer(stream_config.build_stream_delays(), keep_length=True),
        delay_whole_recording=False,
    )
    return [
        windowing.take_window(recording, frames) for frames in windowing.split(NUM_RECORDING_FRAMES)
    ]


@pytest.fixture(name="reference")
def load_reference(checkpoint_dir: Path, lm_config: ConfigDict) -> LMModel:
    """Load the checkpoint into Kyutai's ``LMModel`` with the ``moshi`` package."""
    # "cuda" alone would load the weights to the first GPU on every rank.
    device = torch.device("cuda", torch.cuda.current_device())
    return loaders.get_moshi_lm(
        checkpoint_dir / "model.safetensors", lm_config, device=device, dtype=DTYPE
    )


def test_loaded_model_gives_moshi_losses(
    moshi: MultiStreamMimoModel,
    reference: LMModel,
    stream_config: MoshiStreamConfig,
    windows: list[AlignedStreams],
    repository: str,
    tensor_parallel_size: int,
) -> None:
    """Check that the model with a released checkpoint gives the losses of Kyutai's ``LMModel``."""
    with torch.no_grad():
        losses = calc_forward_step_losses(moshi, windows, stream_config)
        reference_losses = run_reference(reference, windows, stream_config)
    errors = {
        "text loss": calc_relative_error(losses["text loss"], reference_losses.text_loss),
        "audio loss": calc_relative_error(losses["audio loss"], reference_losses.audio_loss),
    }
    logger.info(
        "%s, TP=%d: loss relative errors %s",
        repository,
        tensor_parallel_size,
        ", ".join(f"{name} {error:.2e}" for name, error in errors.items()),
    )
    assert all(error < TOLERANCES[DTYPE] for error in errors.values()), errors
