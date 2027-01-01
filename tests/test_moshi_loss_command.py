import json
import logging
from pathlib import Path

import numpy as np
import pytest
import torch
from lhotse import CutSet, MonoCut, Recording, SupervisionSegment
from lhotse.supervision import AlignmentItem
from moshi.models import LMModel, loaders
from safetensors.torch import save_file
from sentencepiece import SentencePieceProcessor

from megatron_speech.data.aligned_streams import (
    RecordingWindowing,
    StreamDelay,
    StreamDelayer,
    WindowSplitter,
)
from megatron_speech.data.codec_shar import CODEC_FIELD
from megatron_speech.data.multi_stream import TEXT_STREAM_NAME, MultiStreamExampleBuilder
from megatron_speech.data.multi_stream_dataset import MultiStreamDataset
from megatron_speech.data.recording_streams import RecordingStreamsReader
from megatron_speech.data.text_stream import TextStreamBuilder
from megatron_speech.data.transcript_tokenizers import JoinedWordTokenizer, SeparateWordTokenizer
from megatron_speech.evaluation.moshi_loss import MoshiLossCalculator, main
from megatron_speech.training.config import ConfigDict

logger = logging.getLogger(__name__)

# The largest measured error is 0: the command and the test do the same operations on the CPU.
MAX_RELATIVE_ERROR = 1e-6
PAD = 3
EPAD = 0
NUM_CODEBOOKS = 2
AUDIO_CARD = 16
LM_CONFIG: ConfigDict = {
    "delays": [0, 0, 1, 0, 1],
    "n_q": 2 * NUM_CODEBOOKS,
    "dep_q": NUM_CODEBOOKS,
    "card": AUDIO_CARD,
    "text_card": 32000,
    "existing_text_padding_id": PAD,
    "dim": 16,
    "num_heads": 2,
    "num_layers": 1,
    "context": 20,
    "positional_embedding": "rope",
    "depformer_dim": 16,
    "depformer_num_heads": 2,
    "depformer_num_layers": 1,
    "depformer_pos_emb": "none",
}
# Frames of each recording: two windows or more, and one window.
RECORDING_LENGTHS = [23, 9]
MOSHI_CODEBOOK_NAMES = ["moshi_0", "moshi_1"]
TOKENIZER_FILE = "hf://kyutai/moshiko-pytorch-bf16/tokenizer_spm_32k_3.model"
TOKENIZER = SentencePieceProcessor(model_file=str(loaders.hf_get(TOKENIZER_FILE)))
TEXT_INITIAL_TOKEN_ID = LM_CONFIG["text_card"]
STREAM_DELAYS = {
    TEXT_STREAM_NAME: StreamDelay(0, initial_value=TEXT_INITIAL_TOKEN_ID, padding_value=PAD),
    **{
        f"{speaker}_{codebook}": StreamDelay(
            codebook, initial_value=AUDIO_CARD, padding_value=AUDIO_CARD
        )
        for speaker in ("moshi", "user")
        for codebook in range(NUM_CODEBOOKS)
    },
}
# The settings of Kyutai's moshi-finetune, with Moshi on channel 0.
KYUTAI_ARGS = ["--max-window-frames=10"]
KYUTAI_DATASET = MultiStreamDataset(
    RecordingStreamsReader(
        ["moshi", "user"],
        split_codebooks=True,
        text_channel=0,
        text_stream_builder=TextStreamBuilder(
            loaders.FRAME_RATE,
            PAD,
            EPAD,
            keep_and_shift=False,
            divide_by_frame_duration=False,
            fill_first_padding_frame=False,
        ),
        transcript_tokenizer=SeparateWordTokenizer(TOKENIZER),
        drop_words_without_duration=True,
    ),
    RecordingWindowing(
        WindowSplitter(max_frames=10, split_evenly=False, min_frames=0),
        StreamDelayer(STREAM_DELAYS, keep_length=True),
        delay_whole_recording=False,
    ),
    MultiStreamExampleBuilder(MOSHI_CODEBOOK_NAMES, {PAD: 0.5, EPAD: 0.5}),
    pad_to_multiple=1,
)
# The settings of J-Moshi's training code for English, with Moshi on channel 1.
JMOSHI_ARGS = [
    "--max-window-frames=10",
    "--min-window-frames=2",
    "--split-evenly",
    "--delay-whole-recording",
    "--moshi-channel=1",
    "--join-words",
    "--space-between-words",
    "--keep-words-without-duration",
    "--keep-and-shift",
    "--divide-by-frame-duration",
    "--fill-first-padding-frame",
    "--end-of-padding-weight=1",
    "--average-padding-separately",
]
JMOSHI_DATASET = MultiStreamDataset(
    RecordingStreamsReader(
        ["user", "moshi"],
        split_codebooks=True,
        text_channel=1,
        text_stream_builder=TextStreamBuilder(
            loaders.FRAME_RATE,
            PAD,
            EPAD,
            keep_and_shift=True,
            divide_by_frame_duration=True,
            fill_first_padding_frame=True,
        ),
        transcript_tokenizer=JoinedWordTokenizer(TOKENIZER, space_between_words=True),
        drop_words_without_duration=False,
    ),
    RecordingWindowing(
        WindowSplitter(max_frames=10, split_evenly=True, min_frames=2),
        StreamDelayer(STREAM_DELAYS, keep_length=False),
        delay_whole_recording=True,
    ),
    MultiStreamExampleBuilder(MOSHI_CODEBOOK_NAMES, {PAD: 0.5, EPAD: 1.0}),
    pad_to_multiple=1,
)


def build_recording_cut(index: int, num_frames: int) -> MonoCut:
    """Build a cut of two channels with random codes, and words that overlap in time.

    One word of each channel has no duration.
    """
    duration = num_frames / loaders.FRAME_RATE
    recording = Recording(
        f"recording{index}", sources=[], sampling_rate=24000, num_samples=0, duration=duration
    )
    supervisions = [
        SupervisionSegment(
            f"supervision{index}_{channel}",
            recording.id,
            start=0.0,
            duration=duration,
            channel=channel,
            alignment={
                "word": [
                    AlignmentItem("unbelievable", 0.08 * (channel + 1), 0.4),
                    AlignmentItem("yes", 0.24, 0.1),
                    AlignmentItem("well", 0.56, 0.0),
                ]
            },
        )
        for channel in range(2)
    ]
    codes = np.random.default_rng(index).integers(0, AUDIO_CARD, (2, num_frames, NUM_CODEBOOKS))
    cut = MonoCut(
        recording.id,
        start=0.0,
        duration=duration,
        channel=0,
        recording=recording,
        supervisions=supervisions,
    )
    return cut.attach_tensor(CODEC_FIELD, codes.astype(np.int16))


@pytest.fixture(name="shar_dir", scope="module")
def write_codec_shar(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the recordings as Shar shards with the codec output; return their directory."""
    shar_dir = tmp_path_factory.mktemp("codec_shar")
    CutSet.from_cuts(
        build_recording_cut(index, num_frames) for index, num_frames in enumerate(RECORDING_LENGTHS)
    ).to_shar(shar_dir, fields={CODEC_FIELD: "numpy"}, shard_size=1, include_cuts=True)
    return shar_dir


@pytest.fixture(name="checkpoint_dir", scope="module")
def write_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a small random Moshi in Kyutai's format, with its config; return their directory."""
    torch.manual_seed(0)
    checkpoint_dir = tmp_path_factory.mktemp("checkpoint")
    save_file(LMModel(**LM_CONFIG).state_dict(), checkpoint_dir / "model.safetensors")
    (checkpoint_dir / "config.json").write_text(json.dumps(LM_CONFIG))
    return checkpoint_dir


def measure_losses(
    checkpoint_dir: Path, shar_dir: Path, output_dir: Path, args: list[str]
) -> tuple[ConfigDict, list[ConfigDict]]:
    """Measure the losses on the CPU; return ``loss.json`` and the lines of ``windows.jsonl``."""
    main(
        [
            str(checkpoint_dir / "model.safetensors"),
            TOKENIZER_FILE,
            str(shar_dir),
            str(output_dir),
            f"--lm-config={checkpoint_dir / 'config.json'}",
            "--device=cpu",
            "--dtype=float32",
            *args,
        ]
    )
    window_lines = (output_dir / "windows.jsonl").read_text().splitlines()
    return (
        json.loads((output_dir / "loss.json").read_text()),
        [json.loads(line) for line in window_lines],
    )


@pytest.mark.parametrize(
    ("args", "dataset", "average_padding_separately"),
    [(KYUTAI_ARGS, KYUTAI_DATASET, False), (JMOSHI_ARGS, JMOSHI_DATASET, True)],
    ids=["kyutai", "jmoshi"],
)
def test_measures_losses_with_settings(
    checkpoint_dir: Path,
    shar_dir: Path,
    tmp_path: Path,
    args: list[str],
    dataset: MultiStreamDataset,
    average_padding_separately: bool,
) -> None:
    """Check that the arguments give the losses of the data steps that they name."""
    summary, _ = measure_losses(checkpoint_dir, shar_dir, tmp_path, args)
    lm_model = loaders.get_moshi_lm(
        checkpoint_dir / "model.safetensors", LM_CONFIG, dtype=torch.float32
    )
    calculator = MoshiLossCalculator(
        lm_model,
        dataset.example_builder,
        list(STREAM_DELAYS)[1:],
        first_codebook_weight=100.0,
        average_padding_separately=average_padding_separately,
    )
    cuts = CutSet.from_shar(in_dir=shar_dir)
    first_sums, *other_sums = [
        calculator.sum_cross_entropies(dataset.read_window(cut))
        for cut in dataset.split_into_examples(cuts)
    ]
    losses = calculator.calc_losses(sum(other_sums, start=first_sums))
    text_error = abs(summary["text_loss"] / losses.text_loss - 1)
    audio_error = abs(summary["audio_loss"] / losses.audio_loss - 1)
    logger.info("text loss error %.1e, audio loss error %.1e", text_error, audio_error)
    assert text_error <= MAX_RELATIVE_ERROR
    assert audio_error <= MAX_RELATIVE_ERROR


@pytest.fixture(name="kyutai_result")
def measure_losses_as_kyutai(
    checkpoint_dir: Path, shar_dir: Path, tmp_path: Path
) -> tuple[ConfigDict, list[ConfigDict]]:
    """Measure the losses with Kyutai's settings; return what ``measure_losses`` returns."""
    return measure_losses(checkpoint_dir, shar_dir, tmp_path, KYUTAI_ARGS)


def test_writes_line_of_each_window(kyutai_result: tuple[ConfigDict, list[ConfigDict]]) -> None:
    """Check that ``windows.jsonl`` has the recording and the frames of every window."""
    _, windows = kyutai_result
    assert [(window["recording_id"], window["frames"]) for window in windows] == [
        ("recording0", [0, 10]),
        ("recording0", [10, 20]),
        ("recording0", [20, 23]),
        ("recording1", [0, 9]),
    ]


def test_sums_of_windows_give_means(kyutai_result: tuple[ConfigDict, list[ConfigDict]]) -> None:
    """Check that the sums of the windows give the mean cross entropies over all the windows."""
    summary, windows = kyutai_result
    for name, num_tokens in summary["num_tokens"].items():
        assert num_tokens == sum(window[name]["num_tokens"] for window in windows), name
        cross_entropy = sum(window[name]["cross_entropy"] for window in windows)
        assert summary["mean_cross_entropies"][name] == pytest.approx(cross_entropy / num_tokens)


def test_rejects_window_longer_than_context(
    checkpoint_dir: Path, shar_dir: Path, tmp_path: Path
) -> None:
    """Check that windows that the model cannot read whole raise ValueError."""
    with pytest.raises(ValueError, match="longer than the context of the model, 20"):
        measure_losses(checkpoint_dir, shar_dir, tmp_path, ["--max-window-frames=21"])
