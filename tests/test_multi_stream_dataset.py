from pathlib import Path

import numpy as np
import pytest
import torch
from lhotse import CutSet, MonoCut, Recording, SupervisionSegment
from lhotse.supervision import AlignmentItem

from megatron_speech.data.aligned_streams import (
    RecordingWindowing,
    StreamDelay,
    StreamDelayer,
    WindowSplitter,
)
from megatron_speech.data.codec_shar import CODEC_FIELD
from megatron_speech.data.multi_stream import (
    TEXT_STREAM_NAME,
    MultiStreamExampleBuilder,
    PackedMultiStreamBatch,
)
from megatron_speech.data.multi_stream_dataset import WINDOW_FIELD, MultiStreamDataset
from megatron_speech.data.provider import PackedRowDatasetsProvider, SharDataConfig
from megatron_speech.data.recording_streams import RecordingStreamsReader
from megatron_speech.data.sampling import TokenBucketingConfig
from megatron_speech.data.text_stream import TextStreamBuilder
from megatron_speech.data.transcript_tokenizers import SeparateWordTokenizer

FRAMES_PER_SECOND = 12.5
NUM_CODEBOOKS = 2
CHANNEL_STREAM_NAMES = ["model_audio", "user_audio"]
PAD = 3
EPAD = 0
TEXT_INITIAL_TOKEN = 32000
AUDIO_INITIAL_TOKEN = 2048
# Frames of each recording: several windows, one window, and fewer than ``min_frames``.
RECORDING_LENGTHS = [23, 6, 1]
# The text and the first codebook of each channel are not delayed, and the second codebook is
# delayed by one frame, as Moshi's acoustic codebooks.
STREAM_DELAYS = {
    TEXT_STREAM_NAME: StreamDelay(0, initial_value=TEXT_INITIAL_TOKEN, padding_value=PAD),
    **{
        f"{name}_{codebook}": StreamDelay(
            codebook, initial_value=AUDIO_INITIAL_TOKEN, padding_value=AUDIO_INITIAL_TOKEN
        )
        for name in CHANNEL_STREAM_NAMES
        for codebook in range(NUM_CODEBOOKS)
    },
}
WINDOW_SPLITTER = WindowSplitter(max_frames=8, split_evenly=False, min_frames=2)
EXAMPLE_BUILDER = MultiStreamExampleBuilder(
    [f"model_audio_{codebook}" for codebook in range(NUM_CODEBOOKS)], {PAD: 0.5, EPAD: 0.5}
)
# Kyutai's order and J-Moshi's order of the delay and the split.
WITH_WINDOWINGS = pytest.mark.parametrize(
    "windowing",
    [
        RecordingWindowing(WINDOW_SPLITTER, StreamDelayer(STREAM_DELAYS, True), False),
        RecordingWindowing(WINDOW_SPLITTER, StreamDelayer(STREAM_DELAYS, False), True),
    ],
    ids=["kyutai", "jmoshi"],
)
WITH_PAD_TO_MULTIPLES = pytest.mark.parametrize("pad_to_multiple", [1, 4])


class WordTokenizer:
    """Tokenizer for the tests, which gives each word the token ids of its characters."""

    def encode(self, text: str) -> list[int]:
        """Return a token id from 100 for each character of ``text``."""
        return [100 + ord(character) % 100 for character in text]


READER = RecordingStreamsReader(
    CHANNEL_STREAM_NAMES,
    split_codebooks=True,
    text_channel=0,
    text_stream_builder=TextStreamBuilder(
        FRAMES_PER_SECOND,
        padding_id=PAD,
        end_of_padding_id=EPAD,
        keep_and_shift=False,
        divide_by_frame_duration=False,
        fill_first_padding_frame=False,
    ),
    transcript_tokenizer=SeparateWordTokenizer(WordTokenizer()),
    drop_words_without_duration=True,
)


def build_recording_cut(index: int, num_frames: int) -> MonoCut:
    """Build a cut of two channels with random codes and a word every 0.4 s of channel 0."""
    duration = num_frames / FRAMES_PER_SECOND
    recording = Recording(
        f"recording{index}", sources=[], sampling_rate=24000, num_samples=0, duration=duration
    )
    words = [
        AlignmentItem(f"w{word_index}", start, 0.2)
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
        0, AUDIO_INITIAL_TOKEN, (len(CHANNEL_STREAM_NAMES), num_frames, NUM_CODEBOOKS)
    )
    cut = MonoCut(
        recording.id,
        start=0.0,
        duration=duration,
        channel=0,
        recording=recording,
        supervisions=[supervision],
    )
    return cut.attach_tensor(CODEC_FIELD, codes.astype(np.int16))


@pytest.fixture(name="shar_dir", scope="module")
def write_codec_shar(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the recordings as Shar shards with the codec output; return their directory."""
    cuts = CutSet.from_cuts(
        build_recording_cut(index, num_frames) for index, num_frames in enumerate(RECORDING_LENGTHS)
    )
    shar_dir = tmp_path_factory.mktemp("codec_shar")
    cuts.to_shar(shar_dir, fields={CODEC_FIELD: "numpy"}, shard_size=2, include_cuts=True)
    return shar_dir


@pytest.fixture(name="recording_cuts", scope="module")
def read_recording_cuts(shar_dir: Path) -> CutSet:
    """Read the recordings of the shards back lazily, with the codec output."""
    return CutSet.from_shar(
        fields={
            "cuts": sorted(shar_dir.glob("cuts.*.jsonl.gz")),
            CODEC_FIELD: sorted(shar_dir.glob(f"{CODEC_FIELD}.*.tar")),
        }
    )


@WITH_WINDOWINGS
def test_splits_recordings_into_windows(
    recording_cuts: CutSet, windowing: RecordingWindowing
) -> None:
    """Check that each recording gives one cut for each window of ``windowing``."""
    dataset = MultiStreamDataset(READER, windowing, EXAMPLE_BUILDER, pad_to_multiple=1)
    window_cuts = list(dataset.split_into_examples(recording_cuts))
    expected_windows = [
        (f"recording{index}", frames)
        for index, num_frames in enumerate(RECORDING_LENGTHS)
        for frames in windowing.split(num_frames)
    ]
    assert [
        (cut.recording.id, range(*cut.custom[WINDOW_FIELD])) for cut in window_cuts
    ] == expected_windows
    assert len({cut.id for cut in window_cuts}) == len(window_cuts)


@WITH_WINDOWINGS
@WITH_PAD_TO_MULTIPLES
def test_packs_windows_of_micro_batch(
    recording_cuts: CutSet, windowing: RecordingWindowing, pad_to_multiple: int
) -> None:
    """Check that a micro-batch is the packed examples of its windows, in order.

    The text is made for each window without ``delay_whole_recording``, and for the whole
    recording with it. A word that starts in the last frame of a window makes them differ.
    """
    dataset = MultiStreamDataset(READER, windowing, EXAMPLE_BUILDER, pad_to_multiple)
    window_cuts = CutSet.from_cuts(dataset.split_into_examples(recording_cuts))
    batch = dataset[window_cuts]
    expected_windows = []
    for cut in recording_cuts:
        for frames in windowing.split(getattr(cut, CODEC_FIELD).shape[1]):
            if windowing.delay_whole_recording:
                window = windowing.take_window(READER.read(cut), frames)
            else:
                window = windowing.take_window(READER.read(cut, frames), range(len(frames)))
            expected_windows.append(window)
    expected_batch = PackedMultiStreamBatch.build(
        [EXAMPLE_BUILDER.build(window) for window in expected_windows], pad_to_multiple
    )
    for name, value in vars(expected_batch).items():
        if isinstance(value, dict):
            assert value.keys() == getattr(batch, name).keys(), name
            for key, tensor in value.items():
                assert torch.equal(getattr(batch, name)[key], tensor), (name, key)
        else:
            assert torch.equal(getattr(batch, name), value), name


@WITH_WINDOWINGS
@WITH_PAD_TO_MULTIPLES
def test_counts_tokens_of_windows(
    recording_cuts: CutSet, windowing: RecordingWindowing, pad_to_multiple: int
) -> None:
    """Check that ``calc_num_tokens`` gives the length of the segment of each window."""
    dataset = MultiStreamDataset(READER, windowing, EXAMPLE_BUILDER, pad_to_multiple)
    for cut in dataset.split_into_examples(recording_cuts):
        batch = dataset[CutSet.from_cuts([cut])]
        assert dataset.calc_num_tokens(cut) == batch.input_ids.size(1), cut.id


def test_rejects_pad_to_multiple_below_one() -> None:
    """Check that ``pad_to_multiple`` below 1 fails when the dataset is built."""
    windowing = RecordingWindowing(WINDOW_SPLITTER, StreamDelayer(STREAM_DELAYS, True), False)
    with pytest.raises(ValueError, match="pad_to_multiple must be at least 1"):
        MultiStreamDataset(READER, windowing, EXAMPLE_BUILDER, pad_to_multiple=0)


@WITH_WINDOWINGS
def test_provider_gives_every_window_once(shar_dir: Path, windowing: RecordingWindowing) -> None:
    """Check that one pass of the validation micro-batches takes each window once.

    The provider finds the windows from the cut files of the shards and reads them from the
    codec output, so the packed rows hold the positions of every window.
    """
    dataset = MultiStreamDataset(READER, windowing, EXAMPLE_BUILDER, pad_to_multiple=1)
    token_bucketing_config = TokenBucketingConfig(
        max_tokens_per_batch=16, max_tokens_per_example=16, num_buckets=2, shuffle=False
    )
    provider = PackedRowDatasetsProvider(
        SharDataConfig([shar_dir], token_bucketing_config, [shar_dir]),
        dataset,
        num_microbatches_per_evaluation=1,
    )
    segment_lengths = [
        length
        for batch in provider.build_valid_loader(0, 1)
        for length in batch.cu_seqlens.diff().tolist()
    ]
    expected_lengths = [
        windowing.count_window_frames(frames) - 1
        for num_frames in RECORDING_LENGTHS
        for frames in windowing.split(num_frames)
    ]
    assert sorted(segment_lengths) == sorted(expected_lengths)
