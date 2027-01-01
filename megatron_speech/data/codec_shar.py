import argparse
import logging
from pathlib import Path

import torch
from lhotse import CutSet
from lhotse.array import Array
from lhotse.cut import Cut
from lhotse.shar import ArrayTarWriter

from megatron_speech.data.aligned_streams import AlignedStreams, FrameStream
from megatron_speech.data.codecs import CODECS
from megatron_speech.training.config import RunConfigLoader

logger = logging.getLogger(__name__)

# Field of the cuts, and of the Shar shards, that holds the output of the codec.
CODEC_FIELD = "codec_frames"


def read_codec_streams(cut: Cut, stream_names: list[str]) -> AlignedStreams:
    """Return the audio streams of a recording that this module converted, for training.

    Parameters
    ----------
    cut
        Recording of the shards that ``main`` writes.
    stream_names
        Name of the stream of each channel, in the order of the channels.

    Returns
    -------
    AlignedStreams
        One stream for each channel, present and a target at every frame. Codes are int64.

    Raises
    ------
    ValueError
        If the recording has another number of channels than ``stream_names``.
    """
    codec_frames = torch.from_numpy(cut.load_custom(CODEC_FIELD))
    if len(stream_names) != codec_frames.size(0):
        raise ValueError(
            f"cut {cut.id} has {codec_frames.size(0)} channels, but the stream names are "
            f"{stream_names}"
        )
    if not codec_frames.is_floating_point():
        codec_frames = codec_frames.long()
    all_frames_mask = torch.ones(codec_frames.size(1), dtype=torch.bool)
    return AlignedStreams(
        {
            name: FrameStream(values, all_frames_mask, all_frames_mask)
            for name, values in zip(stream_names, codec_frames, strict=True)
        }
    )


def main(argv: list[str] | None = None) -> None:
    """Convert the audio of Shar shards with a codec, into shards that hold its output instead.

    The shards keep their cuts and their numbers. In place of the audio, each cut has the array
    ``[num_channels, num_frames, ...]`` of the codec in the field ``CODEC_FIELD``, whose shape
    the cut files hold.
    """

    def parse_args() -> argparse.Namespace:
        """Parse ``argv`` and check the directories before the codec is loaded."""
        parser = argparse.ArgumentParser(
            description="Convert the audio of lhotse Shar shards into the output of a codec."
        )
        parser.add_argument(
            "--config",
            type=Path,
            required=True,
            help="run config (YAML) with the codec in data.codec",
        )
        parser.add_argument(
            "--device", type=torch.device, default="cuda", help="device of the codec"
        )
        parser.add_argument("shar_dir", type=Path, help="directory of the shards with the audio")
        parser.add_argument("output_dir", type=Path)
        parser.add_argument(
            "overrides", nargs="*", help="dotted overrides, e.g. data.codec.num_codebooks=16"
        )
        args = parser.parse_args(argv)
        if not any(args.shar_dir.glob("cuts.*.jsonl.gz")):
            parser.error(f"no Shar shards in {args.shar_dir}")
        if args.output_dir.resolve() == args.shar_dir.resolve():
            parser.error("output_dir must not be the directory of the shards with the audio")
        return args

    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    # With TF32, 11% of Mimi's acoustic codes differed from those of moshi-finetune, and 1.3%
    # without. The first flag also wins over TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1, which NVIDIA's
    # PyTorch containers set.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    codec_section = RunConfigLoader.load(args.config, args.overrides)["data"].get("codec")
    if not isinstance(codec_section, dict):
        raise ValueError(f"data.codec must be a mapping, got {codec_section!r}")
    codec_config = CODECS.build_config(codec_section)
    codec = CODECS.get_built_class(codec_config)(codec_config, args.device)

    def encode_cut(cut: Cut) -> torch.Tensor:
        """Return the output of the codec for every channel of ``cut``."""
        waveforms = torch.from_numpy(cut.resample(codec.sampling_rate).load_audio())
        return torch.stack([codec.encode(waveform) for waveform in waveforms])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for cuts_path in sorted(args.shar_dir.glob("cuts.*.jsonl.gz")):
        shard_number = cuts_path.name.split(".")[1]
        cuts = CutSet.from_shar(
            fields={
                "cuts": [cuts_path],
                "recording": [args.shar_dir / f"recording.{shard_number}.tar"],
            }
        )
        codec_path = args.output_dir / f"{CODEC_FIELD}.{shard_number}.tar"
        codec_placeholders = {}
        with ArrayTarWriter(str(codec_path), shard_size=None) as writer:
            for cut in cuts:
                codec_frames = encode_cut(cut).numpy()
                codec_placeholders[cut.id] = Array("shar", "", "", shape=list(codec_frames.shape))
                writer.write(cut.id, codec_frames, codec_placeholders[cut.id])
        # As lhotse's Shar writer, the cuts hold the shape of the codec output, so that the
        # frames of a recording are known from the cuts alone. They are read again from the
        # file, since the cuts of the loop hold the loaded audio; the shapes are found by id.
        # The cuts come last, so that a shard with cuts is complete.
        CutSet.from_cuts(
            cut.with_custom(CODEC_FIELD, codec_placeholders[cut.id])
            for cut in CutSet.from_file(cuts_path)
        ).to_file(args.output_dir / cuts_path.name)
        logger.info("wrote %s", codec_path)


if __name__ == "__main__":
    # With 32 threads, LibriSpeech dev-clean took 2.5 minutes instead of 1.1 with one.
    torch.set_num_threads(1)
    main()
