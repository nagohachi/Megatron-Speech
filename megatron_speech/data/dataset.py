from abc import ABC, abstractmethod

import numpy as np
import torch
from lhotse import CutSet
from lhotse.cut import Cut
from lhotse.utils import compute_num_samples

from megatron_speech.data.multi_stream import PackedMultiStreamBatch
from megatron_speech.data.packing import AudioTextExample, PackedAudioTextBatch

# Micro-batch of one packed row, of the speech LLM or of the multi-stream model.
type PackedBatch = PackedAudioTextBatch | PackedMultiStreamBatch


class AudioTextExampleBuilder(ABC):
    """Base class of the builders that turn an utterance into the input of a speech LLM.

    One subclass is written for each prompt format.
    """

    @property
    @abstractmethod
    def sampling_rate(self) -> int:
        """Sampling rate of the waveforms that ``build`` takes."""

    @property
    @abstractmethod
    def pad_token_id(self) -> int:
        """Token id of the padding of packed rows."""

    @abstractmethod
    def build(self, waveform: np.ndarray, transcript: str) -> AudioTextExample:
        """Build the example of ``waveform``, sampled at ``sampling_rate``, and ``transcript``."""

    @abstractmethod
    def calc_num_tokens(self, num_samples: int, transcript: str) -> int:
        """Count the tokens of the example of ``num_samples`` samples and ``transcript``."""


def read_transcript(cut: Cut) -> str:
    """Return the transcript of ``cut``, the text of its only supervision."""
    if len(cut.supervisions) != 1:
        raise ValueError(f"cut {cut.id} has {len(cut.supervisions)} supervisions instead of one")
    return cut.supervisions[0].text


class PackedRowDataset(torch.utils.data.Dataset, ABC):
    """Base class of the datasets that turn the examples of a micro-batch into one packed row.

    ``PackedRowDatasetsProvider`` reads the Shar shards with one of these datasets. A dataset is
    indexed by the cuts of the examples of a micro-batch (``CutSet``), as lhotse's samplers
    choose them from the cuts that ``split_into_examples`` returns.
    """

    def __init__(self, pad_to_multiple: int) -> None:
        """Keep the multiple that each example is padded to in a packed row."""
        if pad_to_multiple < 1:
            raise ValueError(f"pad_to_multiple must be at least 1, got {pad_to_multiple}")
        self.pad_to_multiple = pad_to_multiple

    @property
    @abstractmethod
    def shar_field(self) -> str:
        """Field of the Shar shards, besides the cuts, that the examples are read from."""

    def split_into_examples(self, cuts: CutSet) -> CutSet:
        """Return the cuts of the examples of ``cuts``, lazily.

        Each cut is one example, such as an utterance. A subclass whose examples are parts of a
        cut, such as the windows of a recording, overrides this.
        """
        return cuts

    @abstractmethod
    def __getitem__(self, cuts: CutSet) -> PackedBatch:
        """Read the examples of ``cuts`` and pack them into one row."""

    @abstractmethod
    def calc_num_tokens(self, cut: Cut) -> int:
        """Count the tokens of the example of ``cut`` in a packed row, its padding included.

        Micro-batches are limited by this count, which is taken without loading the example.
        """


class AudioTextDataset(PackedRowDataset):
    """Dataset of the data loaders that turns the utterances of a micro-batch into a packed row.

    Audio at another sampling rate is resampled to that of ``example_builder``.
    """

    shar_field = "recording"

    def __init__(self, example_builder: AudioTextExampleBuilder, pad_to_multiple: int) -> None:
        """Keep the builder of the examples and the ``pad_to_multiple`` of their packing."""
        super().__init__(pad_to_multiple)
        self.example_builder = example_builder

    def __getitem__(self, cuts: CutSet) -> PackedAudioTextBatch:
        """Load the audio and the transcripts of ``cuts`` and pack their examples into one row."""
        sampling_rate = self.example_builder.sampling_rate
        examples = [
            self.example_builder.build(
                cut.resample(sampling_rate).load_audio()[0], read_transcript(cut)
            )
            for cut in cuts
        ]
        return PackedAudioTextBatch.build(
            examples, self.pad_to_multiple, self.example_builder.pad_token_id
        )

    def calc_num_tokens(self, cut: Cut) -> int:
        """Count the tokens of ``cut`` in a packed row; micro-batches are limited by this count.

        The padding of ``cut`` is counted.

        Only the duration and the transcript are read, without the audio.
        """
        num_samples = compute_num_samples(cut.duration, self.example_builder.sampling_rate)
        return PackedAudioTextBatch.calc_segment_length(
            self.example_builder.calc_num_tokens(num_samples, read_transcript(cut)),
            self.pad_to_multiple,
        )
