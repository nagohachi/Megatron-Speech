import logging
import math
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml
from lhotse import CutSet, MonoCut, Recording, SupervisionSegment
from lhotse.supervision import AlignmentItem
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.training.arguments import parse_args, validate_args
from megatron.training.models.base import ModelConfig
from moshi.models import LMModel
from safetensors.torch import load_file

from megatron_speech.data.codec_shar import CODEC_FIELD
from megatron_speech.data.provider import PackedRowDatasetsProvider
from megatron_speech.models.moshi import STREAM_ENCODER_ARGUMENT, MoshiConfig, build_moshi
from megatron_speech.models.multi_stream import MultiStreamMimoModel
from megatron_speech.training.config import ConfigDict
from megatron_speech.training.multi_stream_step import MultiStreamForwardStep
from megatron_speech.training.recipes import MoshiRecipe, build_megatron_argv
from tests.numerical_error import TOLERANCES, WITH_DTYPES
from tests.one_process import WITH_ONE_PROCESS
from tests.small_moshi import (
    AUDIO_CARD,
    LM_CONFIG,
    MAX_WINDOW_FRAMES,
    NUM_CODEBOOKS,
    save_kyutai_checkpoint,
)

logger = logging.getLogger(__name__)

pytestmark = [pytest.mark.gpu, WITH_ONE_PROCESS]

NUM_STEPS = 10
NUM_ROWS_PER_STEP = 2
FRAMES_PER_SECOND = 12.5
# Frames of each recording: 1.6 s to 3.1 s, two or three windows each.
RECORDING_LENGTHS = [20 + index for index in range(20)]
# Kyutai's tokenizer gives the words token ids up to 32000, so the text stream has its rows.
TEXT_TOKENIZER = "hf://kyutai/moshiko-pytorch-bf16/tokenizer_spm_32k_3.model"
LOSS_NAMES = ("text loss", "audio loss")
# The recordings use 4 of the codes, so that the audio loss can fall below that of uniform codes.
NUM_USED_CODES = 4


@pytest.fixture(name="shar_dir", scope="module")
def write_dialogue_shar(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write dialogues of random codes, with an English word every 0.4 s of channel 0."""
    assert NUM_USED_CODES < AUDIO_CARD
    cuts = []
    for index, num_frames in enumerate(RECORDING_LENGTHS):
        duration = num_frames / FRAMES_PER_SECOND
        recording = Recording(
            f"recording{index}", sources=[], sampling_rate=24000, num_samples=0, duration=duration
        )
        words = [
            AlignmentItem(["hello", "there", "good", "morning"][word_index % 4], start, 0.2)
            for word_index, start in enumerate(np.arange(0.0, duration, 0.4))
        ]
        supervision = SupervisionSegment(
            f"supervision{index}",
            recording.id,
            start=0.0,
            duration=duration,
            channel=0,
            alignment={"word": words},
        )
        codes = np.random.default_rng(index).integers(
            0, NUM_USED_CODES, (2, num_frames, NUM_CODEBOOKS)
        )
        cut = MonoCut(
            recording.id,
            start=0.0,
            duration=duration,
            channel=0,
            recording=recording,
            supervisions=[supervision],
        )
        cuts.append(cut.attach_tensor(CODEC_FIELD, codes.astype(np.int16)))
    shar_dir = tmp_path_factory.mktemp("codec_shar")
    CutSet.from_cuts(cuts).to_shar(
        shar_dir, fields={CODEC_FIELD: "numpy"}, shard_size=5, include_cuts=True
    )
    return shar_dir


@pytest.fixture(name="run_config", scope="module")
def build_run_config(shar_dir: Path) -> ConfigDict:
    """Build the run config that trains the small Moshi, with Kyutai's text, on the dialogues."""
    return {
        "model": {
            "type": "moshi",
            "lm_config": {**LM_CONFIG, "text_card": 32000},
        },
        "data": {
            "text_tokenizer": TEXT_TOKENIZER,
            # With the initial frame, a window fills the context.
            "windows": {"max_frames": MAX_WINDOW_FRAMES - 1},
            "train_shar_dirs": [str(shar_dir)],
            "token_bucketing_config": {
                "max_tokens_per_batch": 48,
                "max_tokens_per_example": MAX_WINDOW_FRAMES,
                "num_buckets": 2,
                "buffer_size": 20,
            },
        },
        "megatron": {
            "global-batch-size": NUM_ROWS_PER_STEP,
            "lr": 3.0e-3,
            "log-interval": 1,
        },
    }


@pytest.fixture(name="train_moshi", scope="module")
def build_training_command(
    run_config: ConfigDict, tmp_path_factory: pytest.TempPathFactory
) -> Callable[..., str]:
    """Build a function that trains the small Moshi in new processes and returns the log.

    The function takes overrides of the run config, such as ``megatron.train-iters=2``, and the
    number of tensor parallel ranks.
    """
    config_path = tmp_path_factory.mktemp("run") / "run.yaml"
    config_path.write_text(yaml.safe_dump(run_config))

    def train_moshi(*overrides: str, tensor_parallel_size: int) -> str:
        """Train with ``overrides`` and return what the training logs."""
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
        command += ["--nproc-per-node", str(tensor_parallel_size)]
        command += ["-m", "megatron_speech.training.train", "--config", str(config_path)]
        command += [f"megatron.tensor-model-parallel-size={tensor_parallel_size}", *overrides]
        process = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
        )
        assert process.returncode == 0, process.stdout[-5000:]
        return process.stdout

    return train_moshi


def read_step_losses(log: str) -> list[dict[str, float]]:
    """Return the text and audio losses of each step that the training logs."""
    return [
        {
            name: float(re.search(rf"{name}: (\S+) ", line)[1])
            for name in (*LOSS_NAMES, "total loss")
        }
        for line in log.splitlines()
        if re.search(r"iteration +\d+/", line)
    ]


@dataclass
class FirstStep:
    """First step of a training with a learning rate of 0, which the loss test reads.

    It holds the losses that the training logs, and the checkpoint after the step, whose weights
    are those of the step.
    """

    training_losses: dict[str, float]
    checkpoint_dir: Path


@pytest.fixture(name="first_step")
def train_first_step(
    train_moshi: Callable[..., str],
    dtype: torch.dtype,
    training_tensor_parallel_size: int,
    tmp_path: Path,
) -> FirstStep:
    """Train one step with a learning rate of 0 and save the checkpoint after it."""
    if torch.cuda.device_count() < training_tensor_parallel_size:
        pytest.skip("needs a GPU for each tensor parallel rank")
    log = train_moshi(
        "megatron.train-iters=1",
        "megatron.lr=0.0",
        f"megatron.bf16={dtype == torch.bfloat16}",
        f"megatron.save={tmp_path}",
        tensor_parallel_size=training_tensor_parallel_size,
    )
    [training_losses] = read_step_losses(log)
    return FirstStep(training_losses, tmp_path / "iter_0000001")


@pytest.fixture(name="recipe", scope="module")
def build_recipe(run_config: ConfigDict) -> MoshiRecipe:
    """Build the recipe of the run config, which reads its model and data settings."""
    return MoshiRecipe(run_config)


@pytest.fixture(name="moshi")
def load_first_step_model(
    recipe: MoshiRecipe, first_step: FirstStep, dtype: torch.dtype, tensor_parallel_size: int
) -> MultiStreamMimoModel:
    """Build the model of the run config on one rank and load the checkpoint of the first step.

    ``tensor_parallel_size`` sets up Megatron's process groups of the one rank of this process.
    """
    megatron_args = {
        **recipe.build_megatron_arg_dict(),
        "tensor-model-parallel-size": 1,
        "bf16": dtype == torch.bfloat16,
        # The weight gradients go to .grad, without Megatron's data parallel wrapper.
        "no-gradient-accumulation-fusion": True,
    }
    with patch.object(sys, "argv", [sys.argv[0], *build_megatron_argv(megatron_args)]):
        args = parse_args()
    validate_args(args)
    moshi = build_moshi(
        recipe.build_model_config(args), ProcessGroupCollection.use_mpu_process_groups()
    ).cuda()
    state_dict = dist_checkpointing.load(
        {
            "model": moshi.sharded_state_dict(
                metadata={
                    "dp_cp_group": parallel_state.get_data_parallel_group(
                        with_context_parallel=True
                    )
                }
            )
        },
        str(first_step.checkpoint_dir),
    )
    moshi.load_state_dict(state_dict["model"])
    return moshi


@pytest.fixture(name="direct_losses")
def calc_first_step_losses(recipe: MoshiRecipe, moshi: MultiStreamMimoModel) -> dict[str, float]:
    """Compute the losses of the first step with the model of the checkpoint, on one rank.

    The rows of the step are read again with the train loader, whose order the seed fixes, and
    each goes through the forward step of training. The losses are the means over the rows,
    as the training logs them.
    """
    provider = PackedRowDatasetsProvider(
        recipe.data_config,
        recipe.build_dataset(pad_to_multiple=1),
        num_microbatches_per_evaluation=1,
    )
    forward_step = MultiStreamForwardStep(
        moshi.language_model.config,
        dict.fromkeys(recipe.stream_config.audio_stream_names, STREAM_ENCODER_ARGUMENT),
    )
    row_losses = []
    for batch in islice(provider.build_train_loader(0, 1, 0), NUM_ROWS_PER_STEP):
        with torch.no_grad():
            loss, report_losses = forward_step(iter([batch]), moshi)
        _, report = report_losses(loss)
        row_losses.append({name: report[name][0].item() for name in LOSS_NAMES})
    return {
        name: sum(losses[name] for losses in row_losses) / len(row_losses) for name in LOSS_NAMES
    }


@WITH_DTYPES
@pytest.mark.parametrize("training_tensor_parallel_size", [1, 2], ids=["tp1", "tp2"])
def test_first_loss_matches_model_on_one_rank(
    first_step: FirstStep,
    direct_losses: dict[str, float],
    dtype: torch.dtype,
    training_tensor_parallel_size: int,
) -> None:
    """Check that the losses of the first step are those of the same weights on one rank."""
    errors = {
        name: abs(first_step.training_losses[name] - direct_losses[name]) / direct_losses[name]
        for name in LOSS_NAMES
    }
    logger.info(
        "%s, TP=%d: first-step loss relative errors %s (direct losses %s)",
        dtype,
        training_tensor_parallel_size,
        errors,
        direct_losses,
    )
    # A NaN error fails the comparison.
    assert all(error < TOLERANCES[dtype] for error in errors.values()), errors


@pytest.mark.parametrize("dtype", [torch.float32], ids=str)
@pytest.mark.parametrize("training_tensor_parallel_size", [1], ids=["tp1"])
def test_checkpoint_holds_kyutai_settings(first_step: FirstStep, run_config: ConfigDict) -> None:
    """Check that the saved model config has the Kyutai settings that the export reads."""
    run_config_path = first_step.checkpoint_dir / "run_config.yaml"
    model_config = ModelConfig.from_dict(yaml.safe_load(run_config_path.read_text())["model"])
    assert isinstance(model_config, MoshiConfig)
    assert model_config.lm_config == run_config["model"]["lm_config"]


@pytest.fixture(name="kyutai_dir", scope="module")
def save_initial_kyutai_checkpoint(
    run_config: ConfigDict, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Save a Kyutai checkpoint of the model of the run config, with random weights."""
    torch.manual_seed(0)
    reference = LMModel(**run_config["model"]["lm_config"])
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            # The RMSNorms start at ones, which would not show a norm loaded into another place.
            if name.endswith("alpha"):
                parameter.uniform_(0.5, 1.5)
    kyutai_dir = tmp_path_factory.mktemp("initial") / "kyutai"
    save_kyutai_checkpoint(reference, kyutai_dir)
    return kyutai_dir


@WITH_DTYPES
@pytest.mark.parametrize("training_tensor_parallel_size", [1, 2], ids=["tp1", "tp2"])
def test_training_starts_from_kyutai_weights(
    train_moshi: Callable[..., str],
    kyutai_dir: Path,
    dtype: torch.dtype,
    training_tensor_parallel_size: int,
    tmp_path: Path,
) -> None:
    """Check that a step with a learning rate of 0 keeps the weights of the Kyutai checkpoint.

    The checkpoint of the step is written back in Kyutai's format with the export command. In
    bf16, the weights are the checkpoint's rounded to bf16.
    """
    if torch.cuda.device_count() < training_tensor_parallel_size:
        pytest.skip("needs a GPU for each tensor parallel rank")
    train_moshi(
        f"model.kyutai_checkpoint={kyutai_dir}",
        "megatron.train-iters=1",
        "megatron.lr=0.0",
        f"megatron.bf16={dtype == torch.bfloat16}",
        f"megatron.save={tmp_path / 'megatron'}",
        tensor_parallel_size=training_tensor_parallel_size,
    )
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    command += ["--nproc-per-node", "1", "-m", "megatron_speech.conversion.export"]
    command += [tmp_path / "megatron" / "iter_0000001", kyutai_dir, tmp_path / "exported"]
    subprocess.run(command, check=True)
    exported_weights = load_file(tmp_path / "exported" / "model.safetensors")
    initial_weights = load_file(kyutai_dir / "model.safetensors")
    assert exported_weights.keys() == initial_weights.keys()
    changed_names = [
        name
        for name, weight in initial_weights.items()
        if not torch.equal(exported_weights[name], weight.to(dtype))
    ]
    assert not changed_names


def test_training_lowers_loss(train_moshi: Callable[..., str]) -> None:
    """Check that TP=2 training in bf16 logs finite losses and lowers the text and audio losses."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs a GPU for each tensor parallel rank")
    log = train_moshi(
        f"megatron.train-iters={NUM_STEPS}", "megatron.bf16=True", tensor_parallel_size=2
    )
    step_losses = read_step_losses(log)
    logger.info("TP=2, bf16: losses of the steps %s", step_losses)
    assert len(step_losses) == NUM_STEPS
    assert all(math.isfinite(value) for losses in step_losses for value in losses.values())
    # In 10 steps, the text loss fell to 0.80 and the audio loss to 0.88 of the first step's.
    for name in LOSS_NAMES:
        assert step_losses[-1][name] < 0.95 * step_losses[0][name], name
