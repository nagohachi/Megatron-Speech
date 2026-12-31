import pytest
from huggingface_hub import hf_hub_download
from lhotse.supervision import AlignmentItem
from sentencepiece import SentencePieceProcessor

from megatron_speech.data.text_stream import TimedTokens
from megatron_speech.data.transcript_tokenizers import JoinedWordTokenizer, SeparateWordTokenizer
from tests.moshi_text_reference import (
    EPAD,
    JAPANESE_WORDS,
    tokenize_words_as_jmoshi,
)

# Text tokenizer of J-Moshi and LLM-jp-Moshi.
JAPANESE_TOKENIZER = SentencePieceProcessor(
    hf_hub_download("rinna/japanese-gpt2-medium", "spiece.model")
)
# Text tokenizer of Kyutai's Moshi, which splits the characters it does not know into bytes.
KYUTAI_TOKENIZER = SentencePieceProcessor(
    hf_hub_download("kyutai/moshiko-pytorch-bf16", "tokenizer_spm_32k_3.model")
)
ENGLISH_WORDS = [
    AlignmentItem(" customer ", 0.5, 0.4),
    AlignmentItem("hello", 0.1, 0.3),
    AlignmentItem("naïve", 0.95, 0.35),
]


def test_tokenizes_each_word_alone() -> None:
    """Check that the tokens of each word are those of the word alone, at its start time."""
    timed_tokens = SeparateWordTokenizer(KYUTAI_TOKENIZER).tokenize(ENGLISH_WORDS)
    assert timed_tokens == [
        TimedTokens(KYUTAI_TOKENIZER.encode(word.symbol.strip()), word.start)
        for word in ENGLISH_WORDS
    ]


def test_joins_japanese_words_as_jmoshi() -> None:
    """Check that the tokens of words joined without spaces, and their times, are J-Moshi's."""
    tokenizer = JoinedWordTokenizer(JAPANESE_TOKENIZER, space_between_words=False)
    expected_tokens = tokenize_words_as_jmoshi(
        JAPANESE_WORDS, JAPANESE_TOKENIZER, space_between_words=False
    )
    assert tokenizer.tokenize(JAPANESE_WORDS) == expected_tokens


def test_joins_english_words_as_jmoshi() -> None:
    """Check that the tokens of words joined with spaces, and their times, are J-Moshi's."""
    tokenizer = JoinedWordTokenizer(KYUTAI_TOKENIZER, space_between_words=True)
    expected_tokens = tokenize_words_as_jmoshi(
        ENGLISH_WORDS, KYUTAI_TOKENIZER, space_between_words=True
    )
    assert tokenizer.tokenize(ENGLISH_WORDS) == expected_tokens


def test_unknown_character_gives_id_of_epad() -> None:
    """Check that an unknown character gives the id 0, as the docstring says."""
    tokenizer = JoinedWordTokenizer(JAPANESE_TOKENIZER, space_between_words=False)
    assert tokenizer.tokenize([AlignmentItem("彁", 0.5, 0.1)]) == [TimedTokens([EPAD], 0.5)]


def test_joins_no_words() -> None:
    """Check that a speaker without words gives no tokens."""
    tokenizer = JoinedWordTokenizer(JAPANESE_TOKENIZER, space_between_words=False)
    assert tokenizer.tokenize([]) == []


@pytest.mark.parametrize(
    ("symbol", "message"),
    [(" ", "is empty"), ("㍑", "number of characters from 1 to 4"), ("ｶﾞｽ", "from 3 to 2")],
)
def test_rejects_words_without_character_times(symbol: str, message: str) -> None:
    """Check that empty words and words whose length the normalization changes raise ValueError."""
    tokenizer = JoinedWordTokenizer(JAPANESE_TOKENIZER, space_between_words=False)
    with pytest.raises(ValueError, match=message):
        tokenizer.tokenize([AlignmentItem(symbol, 0.1, 0.2)])


def test_rejects_bytes() -> None:
    """Check that a tokenizer that splits a character into bytes raises ValueError."""
    tokenizer = JoinedWordTokenizer(KYUTAI_TOKENIZER, space_between_words=False)
    with pytest.raises(ValueError, match="into bytes"):
        tokenizer.tokenize([AlignmentItem("日本", 0.1, 0.2)])
