from collections import deque

import pytest
import torch

from megatron_speech.data.text_stream import TextStreamBuilder, TimedTokens

# Moshi's frame rate and its PAD and EPAD tokens.
FRAMES_PER_SECOND = 12.5
PAD = 3
EPAD = 0
# Settings of the fixture ``builder`` that give the text of Kyutai's moshi-finetune, of J-Moshi,
# and of each of them in turn.
SETTING_NAMES = ("keep_and_shift", "divide_by_frame_duration", "fill_first_padding_frame")
KYUTAI_SETTINGS = (False, False, False)
JMOSHI_SETTINGS = (True, True, True)
WITH_KYUTAI_SETTINGS = pytest.mark.parametrize(SETTING_NAMES, [KYUTAI_SETTINGS])
WITH_JMOSHI_SETTINGS = pytest.mark.parametrize(SETTING_NAMES, [JMOSHI_SETTINGS])
WITH_BOTH_SETTINGS = pytest.mark.parametrize(SETTING_NAMES, [KYUTAI_SETTINGS, JMOSHI_SETTINGS])


def calc_start_time(frame: int) -> float:
    """Return the time in seconds of the middle of ``frame``."""
    return (frame + 0.5) / FRAMES_PER_SECOND


# Tokens of three words that start at frames 0, 4 and 5, without overlap.
SEPARATE_TOKENS = [
    TimedTokens(token_ids=[10, 11], start_time=calc_start_time(0)),
    TimedTokens(token_ids=[12], start_time=calc_start_time(4)),
    TimedTokens(token_ids=[13, 14], start_time=calc_start_time(5)),
]
# Tokens of four words, of which the first runs past the start of the second and the last two
# start at the same frame.
OVERLAPPING_TOKENS = [
    TimedTokens(token_ids=[10, 11, 12], start_time=calc_start_time(1)),
    TimedTokens(token_ids=[13, 14], start_time=calc_start_time(2)),
    TimedTokens(token_ids=[15], start_time=calc_start_time(5)),
    TimedTokens(token_ids=[16], start_time=calc_start_time(5)),
]
# The example in the docstring of TextStreamBuilder: "Hello" (Hel and lo, 10 and 11) starts
# at 0.10 s, "there" (12) at 0.20 s and "how" (13) at 0.42 s.
DOCSTRING_EXAMPLE_TOKENS = [
    TimedTokens(token_ids=[10, 11], start_time=0.10),
    TimedTokens(token_ids=[12], start_time=0.20),
    TimedTokens(token_ids=[13], start_time=0.42),
]
# Tokens of a word, then a word with no tokens, such as one that the tokenizer drops.
TOKENS_BEFORE_EMPTY_WORD = [
    TimedTokens(token_ids=[10, 11, 12], start_time=calc_start_time(1)),
    TimedTokens(token_ids=[], start_time=calc_start_time(2)),
]
# Tokens of 20 words that start exactly at the start of every third frame (0.24 s apart), where
# Kyutai's and J-Moshi's start frames can differ. Some words have more tokens than fit before
# the next word.
FRAME_BOUNDARY_TOKENS = [
    TimedTokens(
        token_ids=list(range(10 * word, 10 * word + 1 + word % 5)),
        start_time=round(0.24 * word, 2),
    )
    for word in range(1, 21)
]
# The example of fill_first_padding_frame in the docstring of TextStreamBuilder: each token of
# two words that overlap in time, in the order of the words.
OVERLAPPING_WORD_TOKENS = [
    TimedTokens(token_ids=[10], start_time=calc_start_time(1)),
    TimedTokens(token_ids=[11], start_time=calc_start_time(6)),
    TimedTokens(token_ids=[12], start_time=calc_start_time(3)),
    TimedTokens(token_ids=[13], start_time=calc_start_time(5)),
]


def build_text_as_kyutai(timed_tokens: list[TimedTokens], num_frames: int) -> list[int]:
    """Build the text as Kyutai's ``Interleaver.build_token_stream`` without keep_and_shift."""
    text = [PAD] * num_frames
    remaining_words = deque(timed_tokens)
    remaining_tokens: deque[int] = deque()
    for frame in range(num_frames):
        while remaining_words and remaining_words[0].start_time * FRAMES_PER_SECOND < frame + 1:
            remaining_tokens = deque(remaining_words.popleft().token_ids)
        if remaining_tokens:
            if frame > 0 and text[frame - 1] == PAD:
                text[frame - 1] = EPAD
            text[frame] = remaining_tokens.popleft()
    return text


def build_text_as_jmoshi(timed_tokens: list[TimedTokens], num_frames: int) -> list[int]:
    """Build the text as J-Moshi's ``tokenize_and_pad_text`` from the times of its tokens."""
    seconds_per_frame = 1 / FRAMES_PER_SECOND
    text = [PAD] * num_frames
    for token_group in timed_tokens:
        for token_id in token_group.token_ids:
            frame = int(token_group.start_time // seconds_per_frame)
            while frame < num_frames and text[frame] != PAD:
                frame += 1
            if frame == num_frames:
                return text
            text[frame] = token_id
            if frame > 0 and text[frame - 1] == PAD:
                text[frame - 1] = EPAD
    return text


@pytest.fixture(name="builder")
def build_text_stream_builder(
    keep_and_shift: bool, divide_by_frame_duration: bool, fill_first_padding_frame: bool
) -> TextStreamBuilder:
    """Build a builder with Moshi's frame rate and tokens and the settings of the test."""
    return TextStreamBuilder(
        frames_per_second=FRAMES_PER_SECOND,
        padding_id=PAD,
        end_of_padding_id=EPAD,
        keep_and_shift=keep_and_shift,
        divide_by_frame_duration=divide_by_frame_duration,
        fill_first_padding_frame=fill_first_padding_frame,
    )


@WITH_BOTH_SETTINGS
def test_places_tokens_from_start_frames(builder: TextStreamBuilder) -> None:
    """Check that tokens start at their frames, with EPAD only right after padding.

    The first word starts at frame 0, so no EPAD comes before it; the third word starts right
    after the second, so no EPAD comes between them.
    """
    stream = builder.build(SEPARATE_TOKENS, num_frames=9)
    assert stream.tolist() == [10, 11, PAD, EPAD, 12, 13, 14, PAD, PAD]


@WITH_KYUTAI_SETTINGS
def test_drops_leftover_tokens(builder: TextStreamBuilder) -> None:
    """Check that the tokens not placed by the next start frame are dropped.

    Only the first token of the first word fits before the second word, and the third word
    starts at the same frame as the fourth, so none of its tokens is placed.
    """
    stream = builder.build(OVERLAPPING_TOKENS, num_frames=7)
    assert stream.tolist() == [EPAD, 10, 13, 14, EPAD, 16, PAD]


@WITH_JMOSHI_SETTINGS
def test_shifts_leftover_tokens(builder: TextStreamBuilder) -> None:
    """Check that the tokens not placed by the next start frame come before the next tokens."""
    stream = builder.build(OVERLAPPING_TOKENS, num_frames=9)
    assert stream.tolist() == [EPAD, 10, 11, 12, 13, 14, 15, 16, PAD]


@WITH_JMOSHI_SETTINGS
def test_drops_tokens_shifted_past_last_frame(builder: TextStreamBuilder) -> None:
    """Check that the tokens shifted past the last frame are dropped."""
    stream = builder.build(OVERLAPPING_TOKENS, num_frames=7)
    assert stream.tolist() == [EPAD, 10, 11, 12, 13, 14, 15]


@pytest.mark.parametrize(
    (*SETTING_NAMES, "expected_stream"),
    [
        (False, False, False, [EPAD, 10, 12, PAD, EPAD, 13]),
        (True, False, False, [EPAD, 10, 11, 12, EPAD, 13]),
    ],
)
def test_matches_docstring_example(builder: TextStreamBuilder, expected_stream: list[int]) -> None:
    """Check that the builder gives the texts that the docstring of ``TextStreamBuilder`` shows."""
    assert builder.build(DOCSTRING_EXAMPLE_TOKENS, num_frames=6).tolist() == expected_stream


@WITH_KYUTAI_SETTINGS
@pytest.mark.parametrize("num_frames", [40, 80])
def test_builds_text_as_kyutai(builder: TextStreamBuilder, num_frames: int) -> None:
    """Check that the text is Kyutai's for words that start at the start of a frame.

    With 40 frames, the last words start after the last frame.
    """
    expected_text = build_text_as_kyutai(FRAME_BOUNDARY_TOKENS, num_frames)
    assert builder.build(FRAME_BOUNDARY_TOKENS, num_frames).tolist() == expected_text


@pytest.mark.parametrize(
    (*SETTING_NAMES, "expected_stream"),
    [
        (True, False, False, [EPAD, 10, EPAD, 12, EPAD, 13, 11, PAD]),
        (True, False, True, [EPAD, 10, EPAD, 12, PAD, EPAD, 11, 13]),
    ],
)
def test_places_overlapping_words(builder: TextStreamBuilder, expected_stream: list[int]) -> None:
    """Check the example of the docstring: two words of a speaker that overlap in time."""
    assert builder.build(OVERLAPPING_WORD_TOKENS, num_frames=8).tolist() == expected_stream


@WITH_JMOSHI_SETTINGS
@pytest.mark.parametrize("num_frames", [8, 12])
def test_places_overlapping_words_as_jmoshi(builder: TextStreamBuilder, num_frames: int) -> None:
    """Check that the text is J-Moshi's for two words of a speaker that overlap in time."""
    expected_text = build_text_as_jmoshi(OVERLAPPING_WORD_TOKENS, num_frames)
    assert builder.build(OVERLAPPING_WORD_TOKENS, num_frames).tolist() == expected_text


@WITH_JMOSHI_SETTINGS
@pytest.mark.parametrize("num_frames", [40, 80])
def test_builds_text_as_jmoshi(builder: TextStreamBuilder, num_frames: int) -> None:
    """Check that the text is J-Moshi's for words that start at the start of a frame.

    With 40 frames, the last words start after the last frame.
    """
    expected_text = build_text_as_jmoshi(FRAME_BOUNDARY_TOKENS, num_frames)
    assert builder.build(FRAME_BOUNDARY_TOKENS, num_frames).tolist() == expected_text


@pytest.mark.parametrize(
    (*SETTING_NAMES, "expected_stream"),
    [
        (False, False, False, [PAD, PAD, EPAD, 10, PAD]),
        (False, True, False, [PAD, EPAD, 10, PAD, PAD]),
    ],
)
def test_places_word_at_frame_boundary(
    builder: TextStreamBuilder, expected_stream: list[int]
) -> None:
    """Check the example of the docstring: a word at 0.24 s, the start of frame 3."""
    stream = builder.build([TimedTokens(token_ids=[10], start_time=0.24)], num_frames=5)
    assert stream.tolist() == expected_stream


@WITH_BOTH_SETTINGS
def test_drops_tokens_after_last_frame(builder: TextStreamBuilder) -> None:
    """Check that the tokens past the end of the frames are dropped.

    The second word starts after the last frame, so none of its tokens is placed.
    """
    timed_tokens = [
        TimedTokens(token_ids=[10, 11, 12], start_time=calc_start_time(3)),
        TimedTokens(token_ids=[13], start_time=calc_start_time(6)),
    ]
    stream = builder.build(timed_tokens, num_frames=5)
    assert stream.tolist() == [PAD, PAD, EPAD, 10, 11]


@WITH_KYUTAI_SETTINGS
def test_word_without_tokens_drops_leftover_tokens(builder: TextStreamBuilder) -> None:
    """Check that a word without tokens still drops the leftover tokens of the word before."""
    stream = builder.build(TOKENS_BEFORE_EMPTY_WORD, num_frames=5)
    assert stream.tolist() == [EPAD, 10, PAD, PAD, PAD]


@WITH_JMOSHI_SETTINGS
def test_word_without_tokens_keeps_leftover_tokens(builder: TextStreamBuilder) -> None:
    """Check that a word without tokens leaves the tokens of the word before in place."""
    stream = builder.build(TOKENS_BEFORE_EMPTY_WORD, num_frames=5)
    assert stream.tolist() == [EPAD, 10, 11, 12, PAD]


@WITH_BOTH_SETTINGS
def test_pads_frames_without_tokens(builder: TextStreamBuilder) -> None:
    """Check that audio without text gets PAD on every frame."""
    assert builder.build([], num_frames=4).tolist() == [PAD] * 4


@WITH_BOTH_SETTINGS
def test_builds_no_frames_for_zero_frames(builder: TextStreamBuilder) -> None:
    """Check that ``num_frames=0`` gives an empty stream."""
    assert builder.build(SEPARATE_TOKENS, num_frames=0).tolist() == []


@WITH_BOTH_SETTINGS
@pytest.mark.parametrize("num_frames", [0, 4])
def test_returns_int64_token_ids(builder: TextStreamBuilder, num_frames: int) -> None:
    """Check that the stream is int64, as token ids are, also when it is empty."""
    assert builder.build(SEPARATE_TOKENS, num_frames=num_frames).dtype == torch.int64


@pytest.mark.parametrize(SETTING_NAMES, [KYUTAI_SETTINGS, (True, False, False)])
def test_orders_tokens_by_start_time(builder: TextStreamBuilder) -> None:
    """Check that the tokens are placed in the order of their start times, not of the list."""
    stream = builder.build(SEPARATE_TOKENS[::-1], num_frames=9)
    assert stream.tolist() == [10, 11, PAD, EPAD, 12, 13, 14, PAD, PAD]


@WITH_BOTH_SETTINGS
def test_rejects_start_before_audio(builder: TextStreamBuilder) -> None:
    """Check that tokens that start before the audio raise ValueError."""
    with pytest.raises(ValueError, match="before the audio"):
        builder.build([TimedTokens(token_ids=[10], start_time=-0.01)], num_frames=4)


def test_rejects_frame_rate_of_zero() -> None:
    """Check that a frame rate of 0 raises ValueError when the builder is made."""
    with pytest.raises(ValueError, match="frames_per_second must be positive"):
        TextStreamBuilder(
            frames_per_second=0,
            padding_id=PAD,
            end_of_padding_id=EPAD,
            keep_and_shift=False,
            divide_by_frame_duration=False,
            fill_first_padding_frame=False,
        )


def test_rejects_fill_without_keep_and_shift() -> None:
    """Check that ``fill_first_padding_frame`` without ``keep_and_shift`` raises ValueError."""
    with pytest.raises(ValueError, match="needs keep_and_shift=True"):
        TextStreamBuilder(
            FRAMES_PER_SECOND,
            padding_id=PAD,
            end_of_padding_id=EPAD,
            keep_and_shift=False,
            divide_by_frame_duration=True,
            fill_first_padding_frame=True,
        )
