from abc import ABC, abstractmethod

import torch


class Codec(ABC):
    """Base class of the codecs that turn audio into the frames that a speech model is trained on.

    One subclass is written for each codec, and is built from its config and the device that it
    runs on. Codecs are not trained: the audio is converted before the training, by
    ``megatron_speech.data.codec_shar``.
    """

    @property
    @abstractmethod
    def sampling_rate(self) -> int:
        """Sampling rate of the waveforms that ``encode`` takes."""

    @abstractmethod
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convert the audio of one channel into the output of the codec.

        Parameters
        ----------
        waveform
            ``[num_samples]`` samples at ``sampling_rate``.

        Returns
        -------
        torch.Tensor
            ``[num_frames, ...]`` value at each audio frame, on the CPU: codes
            ``[num_frames, num_codebooks]`` or latents ``[num_frames, latent_size]``.
        """
