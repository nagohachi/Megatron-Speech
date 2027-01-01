from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from lhotse import CutSet, Recording
from moshi.models import MimiModel, loaders
from safetensors.torch import save_file

from megatron_speech.data.codec_shar import CODEC_FIELD, main, read_codec_streams
from megatron_speech.data.codecs import CODECS
from megatron_speech.training.config import ConfigDict

pytestmark = pytest.mark.gpu

DEVICE = torch.device("cuda")
NUM_CODEBOOKS = 8
SHARD_SIZE = 2
# Samples of each recording at 24 kHz: whole frames of 1920 samples, a part of a frame at the
# end, and less than a frame.
RECORDING_LENGTHS = [48000, 60001, 1000]
# Chunk of 10 frames for the test of long audio.
NUM_SAMPLES_PER_CHUNK = 10 * 1920
MAX_CHUNK_SECONDS = NUM_SAMPLES_PER_CHUNK / 24000


@pytest.fixture(name="checkpoint_file", scope="module")
def write_mimi_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the weights of a Mimi with random parameters and codebooks."""
    torch.manual_seed(0)
    weights = loaders.get_mimi(None).state_dict()
    for name, weight in weights.items():
        # The codebooks are zeros until they are trained, and every code would be 0.
        if name.endswith("embedding_sum"):
            weight.normal_(std=0.01)
        elif name.endswith("cluster_usage"):
            weight.fill_(1.0)
    path = tmp_path_factory.mktemp("mimi") / "mimi.safetensors"
    save_file({name: weight.contiguous().clone() for name, weight in weights.items()}, path)
    return path


@pytest.fixture(name="mimi_model", scope="module")
def load_mimi(checkpoint_file: Path) -> MimiModel:
    """Load the reference, the Mimi of the ``moshi`` package."""
    return loaders.get_mimi(checkpoint_file, device=DEVICE, num_codebooks=NUM_CODEBOOKS)


@pytest.fixture(name="config_path")
def write_run_config(checkpoint_file: Path, tmp_path: Path) -> Path:
    """Write the run config that names Mimi and its checkpoint."""
    path = tmp_path / "mimi.yaml"
    path.write_text(
        "data:\n"
        "  codec:\n"
        "    type: mimi\n"
        f"    checkpoint_file: {checkpoint_file}\n"
        f"    num_codebooks: {NUM_CODEBOOKS}\n"
    )
    return path


def write_audio_shar(directory: Path, num_channels: int, sampling_rate: int) -> Path:
    """Write recordings of noise as Shar shards; return the directory of the shards."""
    rng = np.random.default_rng(0)
    cuts = []
    for index, num_samples in enumerate(RECORDING_LENGTHS):
        audio_path = directory / f"recording-{index}.flac"
        sf.write(audio_path, rng.standard_normal((num_samples, num_channels)) * 0.1, sampling_rate)
        cuts.append(Recording.from_file(audio_path).to_cut())
    shar_dir = directory / "audio"
    shar_dir.mkdir()
    CutSet.from_cuts(cuts).to_shar(shar_dir, fields={"recording": "flac"}, shard_size=SHARD_SIZE)
    return shar_dir


def run_reference_mimi(mimi_model: MimiModel, waveform: np.ndarray) -> torch.Tensor:
    """Return the codes ``[num_frames, num_codebooks]`` that the package gives one channel."""
    with torch.no_grad():
        return mimi_model.encode(torch.from_numpy(waveform)[None, None].to(DEVICE))[0].T.cpu()


@pytest.mark.parametrize("sampling_rate", [24000, 16000])
@pytest.mark.parametrize("stream_names", [["audio"], ["model", "user"]], ids=["mono", "stereo"])
def test_streams_hold_codes_of_each_channel(
    stream_names: list[str],
    sampling_rate: int,
    config_path: Path,
    mimi_model: MimiModel,
    tmp_path: Path,
) -> None:
    """Check that each channel becomes a stream with the codes that the package gives it."""
    shar_dir = write_audio_shar(tmp_path, len(stream_names), sampling_rate)
    main(["--config", str(config_path), str(shar_dir), str(tmp_path / "codes")])
    audio_cuts = list(CutSet.from_shar(in_dir=shar_dir))
    codec_cuts = list(CutSet.from_shar(in_dir=tmp_path / "codes"))
    assert [cut.id for cut in codec_cuts] == [cut.id for cut in audio_cuts]
    for audio_cut, codec_cut in zip(audio_cuts, codec_cuts, strict=True):
        streams = read_codec_streams(codec_cut, stream_names).streams
        waveforms = audio_cut.resample(24000).load_audio()
        assert list(streams) == stream_names
        for stream, waveform in zip(streams.values(), waveforms, strict=True):
            reference_codes = run_reference_mimi(mimi_model, waveform)
            # Random codes would hide a wrong frame or codebook if they were all the same.
            assert len(reference_codes.unique()) > 1
            assert torch.equal(stream.values, reference_codes)
            assert stream.present_frame_mask.all()
            assert stream.target_frame_mask.all()


def test_turns_off_tf32(config_path: Path, tmp_path: Path) -> None:
    """Check that the conversion computes in fp32 without TF32, also where TF32 was on."""
    # monkeypatch cannot restore allow_tf32 of torch.backends.cuda.matmul: it finds no attribute
    # to set back and deletes it, which raises AttributeError.
    initial_flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        main(
            [
                "--config",
                str(config_path),
                str(write_audio_shar(tmp_path, 1, 24000)),
                str(tmp_path / "codes"),
            ]
        )
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = initial_flags


def test_cuts_hold_shape_of_codec_output(config_path: Path, tmp_path: Path) -> None:
    """Check that the cut files alone give the shape of the codec output of each recording."""
    shar_dir = write_audio_shar(tmp_path, 2, 24000)
    main(["--config", str(config_path), str(shar_dir), str(tmp_path / "codes")])
    codes_dir = tmp_path / "codes"
    shapes_in_cut_files = [
        getattr(cut, CODEC_FIELD).shape
        for cut in CutSet.from_shar(fields={"cuts": sorted(codes_dir.glob("cuts.*.jsonl.gz"))})
    ]
    codec_output_shapes = [
        list(cut.load_custom(CODEC_FIELD).shape) for cut in CutSet.from_shar(in_dir=codes_dir)
    ]
    assert shapes_in_cut_files == codec_output_shapes


def test_encodes_chunks_of_long_audio_independently(
    config_path: Path, mimi_model: MimiModel, tmp_path: Path
) -> None:
    """Check that audio longer than ``max_chunk_seconds`` has the codes of its chunks in a row."""
    shar_dir = write_audio_shar(tmp_path, 1, 24000)
    override = f"data.codec.max_chunk_seconds={MAX_CHUNK_SECONDS}"
    main(["--config", str(config_path), str(shar_dir), str(tmp_path / "codes"), override])
    audio_cuts = CutSet.from_shar(in_dir=shar_dir)
    codec_cuts = CutSet.from_shar(in_dir=tmp_path / "codes")
    for audio_cut, codec_cut in zip(audio_cuts, codec_cuts, strict=True):
        waveform = audio_cut.load_audio()[0]
        chunk_codes = [
            run_reference_mimi(mimi_model, waveform[start : start + NUM_SAMPLES_PER_CHUNK])
            for start in range(0, len(waveform), NUM_SAMPLES_PER_CHUNK)
        ]
        codes = read_codec_streams(codec_cut, ["audio"]).streams["audio"].values
        assert torch.equal(codes, torch.cat(chunk_codes))


def test_rejects_wrong_number_of_stream_names(config_path: Path, tmp_path: Path) -> None:
    """Check that a stereo recording read as one stream raises ValueError with the channels."""
    shar_dir = write_audio_shar(tmp_path, 2, 24000)
    main(["--config", str(config_path), str(shar_dir), str(tmp_path / "codes")])
    cut = next(iter(CutSet.from_shar(in_dir=tmp_path / "codes")))
    with pytest.raises(ValueError, match="has 2 channels"):
        read_codec_streams(cut, ["audio"])


@pytest.mark.parametrize(
    "settings", [{"num_codebooks": 33}, {"max_chunk_seconds": 0.05}], ids=lambda s: next(iter(s))
)
def test_rejects_invalid_mimi_setting(settings: ConfigDict) -> None:
    """Check that a setting that Mimi cannot follow raises ValueError that names it."""
    section = {"type": "mimi", "checkpoint_file": "mimi.safetensors", "num_codebooks": 8}
    with pytest.raises(ValueError, match=next(iter(settings))):
        CODECS.build_config(section | settings)
