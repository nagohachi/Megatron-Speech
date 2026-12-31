import math

from lhotse import CutSet
from lhotse.cut import Cut
from lhotse.lazy import LazyFlattener, LazyMapper
from lhotse.utils import fastcopy

from megatron_speech.data.aligned_streams import AlignedStreams, RecordingWindowing
from megatron_speech.data.codec_shar import CODEC_FIELD
from megatron_speech.data.dataset import PackedRowDataset
from megatron_speech.data.multi_stream import MultiStreamExampleBuilder, PackedMultiStreamBatch
from megatron_speech.data.recording_streams import RecordingStreamsReader

# Field of a window cut with the first and the end frame of its window, as
# ``RecordingWindowing.split`` numbers them.
WINDOW_FIELD = "window_frames"


class MultiStreamDataset(PackedRowDataset):
    """Dataset of the data loaders that turns the windows of a micro-batch into a packed row.

    Its examples are window cuts, which ``split_into_examples`` makes. A window cut is a copy of
    the cut of its recording with the frames of the window in ``WINDOW_FIELD``, so that the
    windows of a recording go into different micro-batches. The recording is read again for
    each of its windows.
    """

    shar_field = CODEC_FIELD

    def __init__(
        self,
        reader: RecordingStreamsReader,
        windowing: RecordingWindowing,
        example_builder: MultiStreamExampleBuilder,
        pad_to_multiple: int,
    ) -> None:
        """Keep the steps from a recording to the examples of its windows, and their packing.

        Parameters
        ----------
        reader
            Reader of the streams of a recording.
        windowing
            Rule that turns the streams of a recording into its windows.
        example_builder
            Builder of the example of a window.
        pad_to_multiple
            Multiple that each window is padded to in a packed row, as
            ``PackedMultiStreamBatch.build`` takes it.
        """
        super().__init__(pad_to_multiple)
        self.reader = reader
        self.windowing = windowing
        self.example_builder = example_builder

    def split_into_examples(self, cuts: CutSet) -> CutSet:
        """Return the window cuts of the recordings of ``cuts``, lazily, recording by recording.

        A cut needs the field ``CODEC_FIELD``, whose shape gives the frames of the recording.
        """

        def build_window_cuts(cut: Cut) -> list[Cut]:
            """Return a copy of ``cut`` for each of its windows, with the frames of the window."""
            num_frames = getattr(cut, CODEC_FIELD).shape[1]
            return [
                fastcopy(
                    cut,
                    id=f"{cut.id}_window{index}",
                    custom={**cut.custom, WINDOW_FIELD: [frames.start, frames.stop]},
                )
                for index, frames in enumerate(self.windowing.split(num_frames))
            ]

        return CutSet(LazyFlattener(LazyMapper(cuts, fn=build_window_cuts)))

    def __getitem__(self, cuts: CutSet) -> PackedMultiStreamBatch:
        """Read the windows of ``cuts`` and pack their examples into one row.

        The text is made for the part of the recording that is delayed at once: each window, as
        Kyutai's moshi-finetune does, or with ``delay_whole_recording`` the whole recording, as
        J-Moshi does.
        """

        def read_window(cut: Cut) -> AlignedStreams:
            """Return the window of ``cut``, delayed and with the initial frame."""
            frames = range(*cut.custom[WINDOW_FIELD])
            if self.windowing.delay_whole_recording:
                return self.windowing.take_window(self.reader.read(cut), frames)
            window = self.reader.read(cut, frames)
            return self.windowing.take_window(window, range(window.num_frames))

        examples = [self.example_builder.build(read_window(cut)) for cut in cuts]
        return PackedMultiStreamBatch.build(examples, self.pad_to_multiple)

    def calc_num_tokens(self, cut: Cut) -> int:
        """Count the positions of the window of ``cut`` in a packed row, its padding included.

        Micro-batches are limited by this count. The streams are not read.
        """
        num_frames = self.windowing.count_window_frames(range(*cut.custom[WINDOW_FIELD]))
        # A window of n frames gives n - 1 positions, as MultiStreamExampleBuilder describes.
        return math.ceil((num_frames - 1) / self.pad_to_multiple) * self.pad_to_multiple
