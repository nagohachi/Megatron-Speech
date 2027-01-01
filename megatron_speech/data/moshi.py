from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from moshi.models import loaders
from sentencepiece import SentencePieceProcessor

from megatron_speech.data.aligned_streams import (
    RecordingWindowing,
    StreamDelay,
    StreamDelayer,
    WindowSplitter,
)
from megatron_speech.data.multi_stream import TEXT_STREAM_NAME, MultiStreamExampleBuilder
from megatron_speech.data.multi_stream_dataset import MultiStreamDataset
from megatron_speech.data.recording_streams import RecordingStreamsReader
from megatron_speech.data.text_stream import TextStreamBuilder
from megatron_speech.data.transcript_tokenizers import JoinedWordTokenizer, SeparateWordTokenizer
from megatron_speech.training.config import ConfigDict, RunConfigLoader


@dataclass
class MoshiStreamConfig:
    """Streams that a Moshi model reads at each frame, which the data of the model must follow.

    The streams are the text, the codebooks of Moshi's audio (``moshi_0``, ``moshi_1``, ...) and
    as many of the user's (``user_0``, ...). The fields have the names of the arguments of
    Kyutai's ``LMModel``.

    - ``n_q``: number of codebooks that the model reads, of Moshi and the user together.
    - ``dep_q``: number of codebooks that the model predicts, the first ones of ``n_q``.
    - ``card``: number of codes of a codebook, which is also the id of the initial token.
    - ``text_card``: number of text tokens, which is also the id of the initial token.
    - ``delays``: frames by which each stream is delayed, the text first.
    - ``existing_text_padding_id`` and ``existing_text_end_padding_id``: ids of PAD and EPAD.
    """

    n_q: int
    dep_q: int
    card: int
    text_card: int
    delays: list[int]
    existing_text_padding_id: int = 3
    existing_text_end_padding_id: int = 0

    def __post_init__(self) -> None:
        """Raise ValueError for codebooks that two speakers cannot share, or missing delays."""
        if self.n_q < 2 or self.n_q % 2:
            raise ValueError(f"n_q must be a positive even number, got {self.n_q}")
        if not 1 <= self.dep_q <= self.n_q:
            raise ValueError(f"dep_q must be from 1 to n_q={self.n_q}, got {self.dep_q}")
        if len(self.delays) != self.n_q + 1:
            raise ValueError(
                f"delays must have n_q + 1 = {self.n_q + 1} numbers, one for the text and one for "
                f"each codebook, got {len(self.delays)}"
            )

    @property
    def audio_stream_names(self) -> list[str]:
        """Names of the codebook streams, Moshi's and then the user's."""
        return [
            f"{speaker}_{codebook}"
            for speaker in ("moshi", "user")
            for codebook in range(self.n_q // 2)
        ]

    def build_stream_delays(self) -> dict[str, StreamDelay]:
        """Build the delay of each stream, with its initial token in front of the stream.

        After the end of the recording, the text has PAD and the codebooks the initial token.
        """
        text_delay, *audio_delays = self.delays
        return {
            TEXT_STREAM_NAME: StreamDelay(
                text_delay, self.text_card, self.existing_text_padding_id
            ),
            **{
                name: StreamDelay(delay, self.card, self.card)
                for name, delay in zip(self.audio_stream_names, audio_delays, strict=True)
            },
        }


@dataclass
class MoshiTextStreamConfig:
    """Rules that place the words of Moshi's side on the frames; the defaults are Kyutai's.

    ``keep_and_shift``, ``divide_by_frame_duration`` and ``fill_first_padding_frame`` are the
    settings of ``TextStreamBuilder``, and ``drop_words_without_duration`` is that of
    ``RecordingStreamsReader``. ``join_words`` tokenizes the words as one text
    (``JoinedWordTokenizer``) instead of one by one, with a space between them if
    ``space_between_words`` is True.
    """

    keep_and_shift: bool = False
    divide_by_frame_duration: bool = False
    fill_first_padding_frame: bool = False
    join_words: bool = False
    space_between_words: bool = False
    drop_words_without_duration: bool = True

    def __post_init__(self) -> None:
        """Raise ValueError for a space between words that are not joined."""
        if self.space_between_words and not self.join_words:
            raise ValueError("space_between_words=True needs join_words=True")


@dataclass
class MoshiWindowConfig:
    """Rules that split a recording into windows; the defaults are Kyutai's.

    ``max_frames``, ``min_frames`` and ``split_evenly`` are the settings of ``WindowSplitter``,
    and ``delay_whole_recording`` is that of ``RecordingWindowing``.
    """

    max_frames: int = 1250
    min_frames: int = 0
    split_evenly: bool = False
    delay_whole_recording: bool = False


@dataclass
class MoshiDataConfig:
    """Settings that turn recordings with codec output into the examples of a Moshi model.

    The defaults are the settings of Kyutai's moshi-finetune.

    - ``text_tokenizer``: SentencePiece model of the text.
    - ``moshi_channel``: channel of Moshi's side, 0 or 1; the other one is the user's.
    - ``text_stream`` and ``windows``: rules of the text and of the windows.
    - ``padding_weight`` and ``end_of_padding_weight``: weights of PAD and EPAD in the text loss.
    """

    text_tokenizer: Path
    moshi_channel: int = 0
    text_stream: MoshiTextStreamConfig = field(default_factory=MoshiTextStreamConfig)
    windows: MoshiWindowConfig = field(default_factory=MoshiWindowConfig)
    padding_weight: float = 0.5
    end_of_padding_weight: float = 0.5

    def __post_init__(self) -> None:
        """Raise ValueError for a channel other than the two of a dialogue."""
        # True equals 1, and would be taken as channel 1.
        if isinstance(self.moshi_channel, bool) or self.moshi_channel not in (0, 1):
            raise ValueError(f"moshi_channel must be 0 or 1, got {self.moshi_channel!r}")

    @classmethod
    def build(cls, section: ConfigDict) -> Self:
        """Build the config from the settings of a run config that are about Moshi's examples.

        Parameters
        ----------
        section
            The fields of this class: ``text_tokenizer`` as a path or as
            ``hf://<repository>/<file>``, and ``text_stream`` and ``windows`` as mappings.

        Raises
        ------
        ValueError
            When a setting is unknown, missing or of the wrong kind; the message names it.
        """
        section = dict(section)
        text_tokenizer = section.get("text_tokenizer")
        if not isinstance(text_tokenizer, str):
            raise ValueError(
                "data.text_tokenizer must be the path or the hf:// address of a SentencePiece "
                f"model, got {text_tokenizer!r}"
            )
        section["text_tokenizer"] = loaders.hf_get(text_tokenizer)
        for key, config_class in (
            ("text_stream", MoshiTextStreamConfig),
            ("windows", MoshiWindowConfig),
        ):
            if key in section:
                section[key] = RunConfigLoader.build_section(
                    config_class, section[key], f"data.{key}"
                )
        return RunConfigLoader.build_section(cls, section, "data")

    def build_dataset(
        self, stream_config: MoshiStreamConfig, pad_to_multiple: int
    ) -> MultiStreamDataset:
        """Build the dataset of the windows of the recordings, for training or evaluation.

        Parameters
        ----------
        stream_config
            Streams of the model that reads the examples.
        pad_to_multiple
            Multiple that each window is padded to in a packed row.
        """
        tokenizer = SentencePieceProcessor(model_file=str(self.text_tokenizer))
        reader = RecordingStreamsReader(
            ["moshi", "user"] if self.moshi_channel == 0 else ["user", "moshi"],
            split_codebooks=True,
            text_channel=self.moshi_channel,
            text_stream_builder=TextStreamBuilder(
                loaders.FRAME_RATE,
                padding_id=stream_config.existing_text_padding_id,
                end_of_padding_id=stream_config.existing_text_end_padding_id,
                keep_and_shift=self.text_stream.keep_and_shift,
                divide_by_frame_duration=self.text_stream.divide_by_frame_duration,
                fill_first_padding_frame=self.text_stream.fill_first_padding_frame,
            ),
            transcript_tokenizer=(
                JoinedWordTokenizer(tokenizer, self.text_stream.space_between_words)
                if self.text_stream.join_words
                else SeparateWordTokenizer(tokenizer)
            ),
            drop_words_without_duration=self.text_stream.drop_words_without_duration,
        )
        windowing = RecordingWindowing(
            WindowSplitter(
                self.windows.max_frames, self.windows.split_evenly, self.windows.min_frames
            ),
            # J-Moshi lengthens the recording by the delay; Kyutai keeps the length of a window.
            StreamDelayer(
                stream_config.build_stream_delays(),
                keep_length=not self.windows.delay_whole_recording,
            ),
            self.windows.delay_whole_recording,
        )
        example_builder = MultiStreamExampleBuilder(
            stream_config.audio_stream_names[: stream_config.dep_q],
            {
                stream_config.existing_text_padding_id: self.padding_weight,
                stream_config.existing_text_end_padding_id: self.end_of_padding_weight,
            },
        )
        return MultiStreamDataset(reader, windowing, example_builder, pad_to_multiple)
