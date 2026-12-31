from dataclasses import dataclass
from typing import Protocol

import torch
from lhotse.cut import Cut

from megatron_speech.data.aligned_streams import AlignedStreams, FrameStream
from megatron_speech.data.codec_shar import read_codec_streams
from megatron_speech.data.multi_stream import TEXT_STREAM_NAME
from megatron_speech.data.text_stream import TextStreamBuilder, TimedTokens


class TextTokenizer(Protocol):
    """Tokenizer of the words of a transcript, such as ``SentencePieceProcessor``."""

    def encode(self, text: str) -> list[int]:
        """Return the token ids of ``text``, without the tokens that start or end a sequence."""
        ...


@dataclass
class RecordingStreamsReader:
    """Reader of a recording as the streams that Moshi and similar models read, for training.

    ``read`` takes a cut of the shards of ``megatron_speech.data.codec_shar`` and returns one
    audio stream for each channel and the text stream ``text`` of the speaker of one channel,
    the model's speaker. The words of the text are the word alignment of the supervisions of
    that channel (``supervision.alignment["word"]``). Each word is tokenized alone, without
    the spaces around it, as Kyutai's moshi-finetune does.

    - ``channel_stream_names``: name of the audio stream of each channel, in the order of the
      channels, such as ``["model_audio", "user_audio"]``.
    - ``split_codebooks``: with True, each codebook of a channel is a stream of its own, named
      ``{channel stream name}_{codebook}``, so that ``StreamDelayer`` can delay the acoustic
      codebooks of Moshi. With False, a channel is one stream of all its codebooks or of its
      latents.
    - ``text_channel``: channel whose words make the text.
    - ``text_stream_builder``: rule that places the tokens of the words on the frames.
    - ``tokenizer``: tokenizer of the words.
    - ``drop_words_without_duration``: with True, the words that do not end after they start
      are left out of the text, as in Kyutai's moshi-finetune. With False, they are placed as
      the other words, as in J-Moshi.
    """

    channel_stream_names: list[str]
    split_codebooks: bool
    text_channel: int
    text_stream_builder: TextStreamBuilder
    tokenizer: TextTokenizer
    drop_words_without_duration: bool

    def __post_init__(self) -> None:
        """Check that the stream names differ from each other and that the text channel exists."""
        if len(set(self.channel_stream_names)) != len(self.channel_stream_names):
            raise ValueError(f"channel_stream_names has duplicates: {self.channel_stream_names}")
        if TEXT_STREAM_NAME in self.channel_stream_names:
            raise ValueError(
                f"channel_stream_names has {TEXT_STREAM_NAME}, the name of the text stream"
            )
        if not 0 <= self.text_channel < len(self.channel_stream_names):
            raise ValueError(
                f"text_channel must be from 0 to {len(self.channel_stream_names) - 1}, the "
                f"channels of channel_stream_names, got {self.text_channel}"
            )

    def read(self, cut: Cut, frames: range | None = None) -> AlignedStreams:
        """Return the audio streams and the text stream of ``cut``, or of a window of it.

        The text of a window is made from the words that start in the window alone, as Kyutai's
        moshi-finetune does. It can differ from the same frames of the text of the whole
        recording: the tokens of a word that starts before the window are not in it.

        Parameters
        ----------
        cut
            Recording with the codec output and with the word alignment of every supervision of
            ``text_channel``. The start times of the words are seconds from the start of the
            recording, as lhotse stores them. Words that start before the cut are left out.
        frames
            Consecutive frames of the cut to read, such as a window that ``WindowSplitter.split``
            returns. None reads the whole cut.

        Returns
        -------
        AlignedStreams
            The audio streams and the text stream of ``frames``, present and a target at every
            frame.

        Raises
        ------
        ValueError
            If a supervision of ``text_channel`` has no word alignment, if the recording has
            another number of channels than ``channel_stream_names``, or if its number of codec
            frames does not fit ``text_stream_builder.frames_per_second``.
        """
        channel_streams = read_codec_streams(cut, self.channel_stream_names)
        frames_per_second = self.text_stream_builder.frames_per_second
        # The last frame of a codec can be partly filled.
        if abs(channel_streams.num_frames - cut.duration * frames_per_second) > 1:
            raise ValueError(
                f"cut {cut.id} has {channel_streams.num_frames} codec frames in {cut.duration} s, "
                "which does not fit text_stream_builder.frames_per_second="
                f"{frames_per_second}"
            )
        # Seconds from the start of the recording to the first frame that is read.
        text_start_time = cut.start
        if frames is not None:
            channel_streams = channel_streams.take_frames(frames)
            text_start_time += frames.start / frames_per_second
        if self.split_codebooks:
            audio_streams = {
                f"{name}_{codebook}": FrameStream(
                    stream.values[:, codebook], stream.present_frame_mask, stream.target_frame_mask
                )
                for name, stream in channel_streams.streams.items()
                for codebook in range(stream.values.size(1))
            }
        else:
            audio_streams = channel_streams.streams
        timed_tokens = []
        for supervision in cut.supervisions:
            if supervision.channel != self.text_channel:
                continue
            if not supervision.alignment or "word" not in supervision.alignment:
                raise ValueError(
                    f"supervision {supervision.id} of cut {cut.id} has no word alignment"
                )
            # The words that start after the last frame are dropped by text_stream_builder.
            timed_tokens += [
                TimedTokens(
                    self.tokenizer.encode(word.symbol.strip()), word.start - text_start_time
                )
                for word in supervision.alignment["word"]
                if word.start >= text_start_time
                and (word.duration > 0 or not self.drop_words_without_duration)
            ]
        all_frames_mask = torch.ones(channel_streams.num_frames, dtype=torch.bool)
        text_stream = FrameStream(
            self.text_stream_builder.build(timed_tokens, channel_streams.num_frames),
            all_frames_mask,
            all_frames_mask,
        )
        return AlignedStreams({TEXT_STREAM_NAME: text_stream, **audio_streams})
