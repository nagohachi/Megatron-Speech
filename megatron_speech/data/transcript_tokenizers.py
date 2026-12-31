from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import accumulate
from typing import Protocol

from lhotse.supervision import AlignmentItem
from sentencepiece import SentencePieceProcessor

from megatron_speech.data.text_stream import TimedTokens


class TextTokenizer(Protocol):
    """Tokenizer of a text, such as ``SentencePieceProcessor``."""

    def encode(self, text: str) -> list[int]:
        """Return the token ids of ``text``, without the tokens that start or end a sequence."""
        ...


class TranscriptTokenizer(ABC):
    """Tokenizer that gives ``RecordingStreamsReader`` the timed text tokens of a speaker.

    The reader places each token on an audio frame by its start time, which makes the text stream
    of Moshi and similar models. Each subclass turns the words of the speaker into tokens in its
    own way.
    """

    @abstractmethod
    def tokenize(self, words: list[AlignmentItem]) -> list[TimedTokens]:
        """Turn the words of one speaker into tokens with the times when they are spoken.

        Parameters
        ----------
        words
            Words with their start times and durations, in any order.

        Returns
        -------
        list[TimedTokens]
            The tokens, whose start times count from the same moment as those of ``words``.
        """


@dataclass
class SeparateWordTokenizer(TranscriptTokenizer):
    """Tokenizer of each word alone, as Kyutai's moshi-finetune does.

    The spaces around a word are removed, and all tokens of a word get its start time.
    """

    tokenizer: TextTokenizer

    def tokenize(self, words: list[AlignmentItem]) -> list[TimedTokens]:
        """Return one ``TimedTokens`` for each word."""
        return [
            TimedTokens(self.tokenizer.encode(word.symbol.strip()), word.start) for word in words
        ]


@dataclass
class JoinedWordTokenizer(TranscriptTokenizer):
    """Tokenizer of all words of a speaker as one text, as J-Moshi does.

    The words are joined in the order of their start times, with a space between them if
    ``space_between_words`` is True, and without one if it is False, as in Japanese. A token can
    then hold characters of two words. The duration of a word is divided evenly among its
    characters, and each token gets the start time of its first character.

    A character that ``tokenizer`` does not know gives its unknown token, whose id is 0 in the
    tokenizer of J-Moshi, the same as Moshi's EPAD.
    """

    tokenizer: SentencePieceProcessor
    space_between_words: bool

    def tokenize(self, words: list[AlignmentItem]) -> list[TimedTokens]:
        """Return one ``TimedTokens`` for each token, in the order of the text.

        Raises
        ------
        ValueError
            If a word is empty, if ``tokenizer`` splits a character into bytes, or if its
            normalization changes the number of characters, such as from ㍑ to リットル. The
            tokens then have no characters whose times they can take.
        """
        text = ""
        character_start_times = []
        for word in sorted(words, key=lambda word: word.start):
            symbol = word.symbol.strip()
            if not symbol:
                raise ValueError(f"the word at {word.start} s is empty")
            if text and self.space_between_words:
                symbol = f" {symbol}"
            text += symbol
            character_duration = (word.end - word.start) / len(symbol)
            character_start_times += [
                word.start + index * character_duration for index in range(len(symbol))
            ]
        pieces = self.tokenizer.encode_as_pieces(text)
        token_ids = [self.tokenizer.piece_to_id(piece) for piece in pieces]
        if any(self.tokenizer.is_byte(token_id) for token_id in token_ids):
            raise ValueError(f"the tokenizer splits a character into bytes in {text!r}")
        if pieces:
            # SentencePiece puts ▁ in front of the text, which is no character of the words.
            pieces[0] = pieces[0].removeprefix("▁")
        piece_lengths = [len(piece) for piece in pieces]
        if sum(piece_lengths) != len(text):
            raise ValueError(
                f"the tokenizer changes the number of characters from {len(text)} to "
                f"{sum(piece_lengths)} in {text!r}"
            )
        first_characters = accumulate(piece_lengths, initial=0)
        return [
            TimedTokens([token_id], character_start_times[first_character])
            for token_id, piece_length, first_character in zip(
                token_ids, piece_lengths, first_characters, strict=False
            )
            # A first token of ▁ alone has no character left.
            if piece_length > 0
        ]
