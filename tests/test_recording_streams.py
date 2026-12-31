from dataclasses import replace

import numpy as np
import pytest
import torch
from lhotse import MonoCut, Recording, SupervisionSegment
from lhotse.supervision import AlignmentItem

from megatron_speech.data.codec_shar import CODEC_FIELD
from megatron_speech.data.multi_stream import TEXT_STREAM_NAME
from megatron_speech.data.recording_streams import RecordingStreamsReader
from megatron_speech.data.text_stream import TextStreamBuilder, TimedTokens

FRAMES_PER_SECOND = 12.5
NUM_FRAMES = 20
NUM_CODEBOOKS = 3
CHANNEL_STREAM_NAMES = ["model_audio", "user_audio"]
TEXT_STREAM_BUILDER = TextStreamBuilder(
    FRAMES_PER_SECOND,
    padding_id=0,
    end_of_padding_id=1,
    keep_and_shift=False,
    divide_by_frame_duration=False,
    fill_first_padding_frame=False,
)
# Start of the cut in its recording; the start times of the words count from the recording.
CUT_START = 1.0
# Word alignment of each channel.
CHANNEL_WORDS = [
    [AlignmentItem(" hello ", 1.1, 0.1), AlignmentItem("there", 1.3, 0.1)],
    [AlignmentItem("hi", 1.5, 0.1)],
]
WORD_TOKEN_IDS = {"hello": [10, 11], "there": [12], "hi": [13]}


class WordTokenizer:
    """Tokenizer for the tests, which knows only the words of ``WORD_TOKEN_IDS``."""

    def encode(self, text: str) -> list[int]:
        """Return the token ids of ``text`` in ``WORD_TOKEN_IDS``."""
        return WORD_TOKEN_IDS[text]


CODEC_FRAMES = np.random.default_rng(0).integers(
    0, 2048, (len(CHANNEL_STREAM_NAMES), NUM_FRAMES, NUM_CODEBOOKS), dtype=np.int16
)


def build_cut() -> MonoCut:
    """Build a cut of two channels with ``CODEC_FRAMES`` and the words of ``CHANNEL_WORDS``."""
    duration = NUM_FRAMES / FRAMES_PER_SECOND
    recording = Recording(
        "recording", sources=[], sampling_rate=24000, num_samples=48000, duration=2.0
    )
    supervisions = [
        SupervisionSegment(
            f"supervision-{channel}",
            "recording",
            start=CUT_START,
            duration=duration,
            channel=channel,
            alignment={"word": words},
        )
        for channel, words in enumerate(CHANNEL_WORDS)
    ]
    cut = MonoCut(
        "cut",
        start=CUT_START,
        duration=duration,
        channel=0,
        recording=recording,
        supervisions=supervisions,
    )
    return cut.attach_tensor(CODEC_FIELD, CODEC_FRAMES)


def build_reader(split_codebooks: bool, text_channel: int) -> RecordingStreamsReader:
    """Build the reader of the two channels of ``CODEC_FRAMES``."""
    return RecordingStreamsReader(
        CHANNEL_STREAM_NAMES,
        split_codebooks,
        text_channel,
        TEXT_STREAM_BUILDER,
        WordTokenizer(),
        drop_words_without_duration=True,
    )


@pytest.mark.parametrize("text_channel", [0, 1])
def test_text_has_words_of_text_channel(text_channel: int) -> None:
    """Check that the text stream holds the words of ``text_channel`` at their frames."""
    streams = build_reader(split_codebooks=False, text_channel=text_channel).read(build_cut())
    expected_text = TEXT_STREAM_BUILDER.build(
        [
            TimedTokens(WORD_TOKEN_IDS[word.symbol.strip()], word.start - CUT_START)
            for word in CHANNEL_WORDS[text_channel]
        ],
        NUM_FRAMES,
    )
    text_stream = streams.streams[TEXT_STREAM_NAME]
    torch.testing.assert_close(text_stream.values, expected_text, rtol=0, atol=0)
    assert text_stream.present_frame_mask.all()
    assert text_stream.target_frame_mask.all()


def test_channels_are_streams() -> None:
    """Check that each channel is one stream of all its codebooks without ``split_codebooks``."""
    streams = build_reader(split_codebooks=False, text_channel=0).read(build_cut())
    assert list(streams.streams) == [TEXT_STREAM_NAME, *CHANNEL_STREAM_NAMES]
    for channel, name in enumerate(CHANNEL_STREAM_NAMES):
        torch.testing.assert_close(
            streams.streams[name].values,
            torch.from_numpy(CODEC_FRAMES[channel]).long(),
            rtol=0,
            atol=0,
        )


def test_codebooks_are_streams() -> None:
    """Check that each codebook of each channel is one stream with ``split_codebooks``."""
    streams = build_reader(split_codebooks=True, text_channel=0).read(build_cut())
    codebook_stream_names = [
        f"{name}_{codebook}" for name in CHANNEL_STREAM_NAMES for codebook in range(NUM_CODEBOOKS)
    ]
    assert list(streams.streams) == [TEXT_STREAM_NAME, *codebook_stream_names]
    for channel, name in enumerate(CHANNEL_STREAM_NAMES):
        for codebook in range(NUM_CODEBOOKS):
            stream = streams.streams[f"{name}_{codebook}"]
            torch.testing.assert_close(
                stream.values,
                torch.from_numpy(CODEC_FRAMES[channel, :, codebook]).long(),
                rtol=0,
                atol=0,
            )
            assert stream.present_frame_mask.all()
            assert stream.target_frame_mask.all()


def test_pads_text_without_words_of_text_channel() -> None:
    """Check that the text is padding at every frame when the text channel has no supervision.

    A window of a dialogue in which the model's speaker does not speak gives such a cut.
    """
    cut = build_cut()
    cut.supervisions = [cut.supervisions[1]]
    streams = build_reader(split_codebooks=False, text_channel=0).read(cut)
    expected_text = torch.full((NUM_FRAMES,), TEXT_STREAM_BUILDER.padding_id)
    torch.testing.assert_close(
        streams.streams[TEXT_STREAM_NAME].values, expected_text, rtol=0, atol=0
    )


def test_leaves_out_words_before_cut() -> None:
    """Check that a word that starts before the cut is not in the text.

    A supervision that runs into the cut from before keeps all its words.
    """
    cut = build_cut()
    early_word = AlignmentItem("hi", CUT_START - 0.5, 0.6)
    cut.supervisions[0].alignment = {"word": [early_word, *CHANNEL_WORDS[0]]}
    streams = build_reader(split_codebooks=False, text_channel=0).read(cut)
    expected_text = TEXT_STREAM_BUILDER.build(
        [
            TimedTokens(WORD_TOKEN_IDS[word.symbol.strip()], word.start - CUT_START)
            for word in CHANNEL_WORDS[0]
        ],
        NUM_FRAMES,
    )
    torch.testing.assert_close(
        streams.streams[TEXT_STREAM_NAME].values, expected_text, rtol=0, atol=0
    )


@pytest.mark.parametrize("drop_words_without_duration", [False, True])
def test_words_without_duration(drop_words_without_duration: bool) -> None:
    """Check that the words that do not end after they start are dropped only with the setting.

    Kyutai's ``Interleaver._keep_those_with_duration`` keeps the words that start before they
    end. The two words added here start where the text has no other token.
    """
    cut = build_cut()
    words = [*CHANNEL_WORDS[0], AlignmentItem("hi", 1.7, 0.0), AlignmentItem("hi", 2.1, -0.1)]
    cut.supervisions[0].alignment = {"word": words}
    reader = replace(
        build_reader(split_codebooks=False, text_channel=0),
        drop_words_without_duration=drop_words_without_duration,
    )
    placed_words = CHANNEL_WORDS[0] if drop_words_without_duration else words
    expected_text = TEXT_STREAM_BUILDER.build(
        [
            TimedTokens(WORD_TOKEN_IDS[word.symbol.strip()], word.start - CUT_START)
            for word in placed_words
        ],
        NUM_FRAMES,
    )
    torch.testing.assert_close(
        reader.read(cut).streams[TEXT_STREAM_NAME].values, expected_text, rtol=0, atol=0
    )


def test_rejects_supervision_without_words() -> None:
    """Check that a supervision of the text channel without a word alignment is an error."""
    cut = build_cut()
    cut.supervisions[0].alignment = None
    with pytest.raises(ValueError, match="no word alignment"):
        build_reader(split_codebooks=False, text_channel=0).read(cut)


@pytest.mark.parametrize(
    ("channel_stream_names", "text_channel", "message"),
    [
        (["audio", "audio"], 0, "duplicates"),
        ([TEXT_STREAM_NAME, "audio"], 0, "name of the text stream"),
        (CHANNEL_STREAM_NAMES, 2, "text_channel must be"),
    ],
)
def test_rejects_invalid_settings(
    channel_stream_names: list[str], text_channel: int, message: str
) -> None:
    """Check that invalid stream names and text channels fail when the reader is built."""
    with pytest.raises(ValueError, match=message):
        RecordingStreamsReader(
            channel_stream_names,
            split_codebooks=False,
            text_channel=text_channel,
            text_stream_builder=TEXT_STREAM_BUILDER,
            tokenizer=WordTokenizer(),
            drop_words_without_duration=True,
        )
