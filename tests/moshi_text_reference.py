from collections import deque

from huggingface_hub import hf_hub_download
from lhotse.supervision import AlignmentItem
from sentencepiece import SentencePieceProcessor

from megatron_speech.data.text_stream import TimedTokens

# Moshi's frame rate and its PAD and EPAD tokens.
FRAMES_PER_SECOND = 12.5
PAD = 3
EPAD = 0
# Text tokenizer of J-Moshi and LLM-jp-Moshi.
JAPANESE_TOKENIZER = SentencePieceProcessor(
    hf_hub_download("rinna/japanese-gpt2-medium", "spiece.model")
)
# Words of a speaker within 1.6 s, not in the order of time. The tokenizer makes one token of
# 今, 日 and の, and does not know 彁. 天気 overlaps in time with です, and ね has no duration.
JAPANESE_WORDS = [
    AlignmentItem("天気", 0.72, 0.3),
    AlignmentItem("です", 0.8, 0.12),
    AlignmentItem("今", 0.1, 0.06),
    AlignmentItem("日", 0.16, 0.18),
    AlignmentItem("の", 0.4, 0.1),
    AlignmentItem("彁", 0.55, 0.05),
    AlignmentItem("ね", 1.2, 0.0),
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


def tokenize_words_as_jmoshi(
    words: list[AlignmentItem], tokenizer: SentencePieceProcessor, space_between_words: bool
) -> list[TimedTokens]:
    """Tokenize the words with a time for each token, as J-Moshi's ``tokenize_and_pad_text``."""
    ordered_words = sorted(words, key=lambda word: word.start)
    symbols = [word.symbol for word in ordered_words]
    if space_between_words:
        symbols = [symbols[0].strip(), *(" " + symbol.strip() for symbol in symbols[1:])]
    remaining_times = [
        word.start + index * ((word.end - word.start) / len(symbol))
        for word, symbol in zip(ordered_words, symbols, strict=True)
        for index in range(len(symbol))
    ]
    timed_tokens = []
    for index, piece in enumerate(tokenizer.encode_as_pieces("".join(symbols))):
        if index == 0 and piece == "▁":
            continue
        num_characters = len(piece) - (index == 0 and piece.startswith("▁"))
        timed_tokens.append(TimedTokens([tokenizer.piece_to_id(piece)], remaining_times[0]))
        remaining_times = remaining_times[num_characters:]
    assert not remaining_times
    return timed_tokens
