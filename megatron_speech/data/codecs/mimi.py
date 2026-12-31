from dataclasses import dataclass

import torch
from moshi.models import loaders

from megatron_speech.data.codecs.base import Codec


@dataclass(frozen=True)
class MimiCodecConfig:
    """Settings of Mimi, the codec that Moshi reads and writes audio with.

    - ``checkpoint_file``: weights in Kyutai's format, ``hf://<repository>/<file>`` on the
      Hugging Face Hub or the path of a local file.
    - ``num_codebooks``: number of codebooks to keep, from the first one. Moshi uses 8 of the 32.
    - ``max_chunk_seconds``: longer audio is cut into chunks of this length, which are encoded
      independently, as J-Moshi does. Encoding takes about 25 MB of GPU memory per second of
      the chunk.
    """

    checkpoint_file: str
    num_codebooks: int
    max_chunk_seconds: float = 1200.0

    def __post_init__(self) -> None:
        """Check that Mimi has the codebooks and that a chunk holds at least one frame."""
        if not 1 <= self.num_codebooks <= 32:
            raise ValueError(f"num_codebooks must be from 1 to 32, got {self.num_codebooks}")
        if self.max_chunk_seconds * loaders.FRAME_RATE < 1:
            raise ValueError(
                f"max_chunk_seconds must be at least {1 / loaders.FRAME_RATE}, one frame of Mimi, "
                f"got {self.max_chunk_seconds}"
            )


class MimiCodec(Codec):
    """Mimi of the ``moshi`` package, which gives 12.5 frames of codes per second of audio."""

    def __init__(self, config: MimiCodecConfig, device: torch.device) -> None:
        """Load the weights of ``config.checkpoint_file`` on ``device``."""
        self.model = loaders.get_mimi(
            loaders.hf_get(config.checkpoint_file),
            device=device,
            num_codebooks=config.num_codebooks,
        )
        self.device = device
        num_frames_per_chunk = int(config.max_chunk_seconds * self.model.frame_rate)
        self.num_samples_per_chunk = num_frames_per_chunk * self.model.frame_size

    @property
    def sampling_rate(self) -> int:
        """Sampling rate of the audio that Mimi takes, 24 kHz."""
        return self.model.sample_rate

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return the int16 codes ``[num_frames, num_codebooks]`` of ``waveform``.

        The last frame is padded with zeros when the audio ends inside it.
        """
        chunks = waveform.split(self.num_samples_per_chunk)
        # Mimi takes and returns [batch, channel or codebook, time].
        codes = [self.model.encode(chunk[None, None].to(self.device))[0] for chunk in chunks]
        return torch.cat(codes, dim=1).T.to("cpu", torch.int16)
