from abc import ABC, abstractmethod

from megatron_speech.training.config import ConfigDict


class HFConfigReader(ABC):
    """Reader of a Hugging Face config that gives a run config the shape of the released model.

    One subclass is written for each ``model_type`` of Hugging Face. The settings that it
    returns are defaults: the run config writes only the ones that it changes.
    """

    @abstractmethod
    def build_model_section(self) -> ConfigDict:
        """Build the ``model.encoder``, ``model.projector`` and ``model.audio_token_id`` settings.

        Returns
        -------
        ConfigDict
            ``{"encoder": ..., "projector": ..., "audio_token_id": ...}``; each component's
            section holds its ``type`` and the fields of its config.
        """

    @abstractmethod
    def build_megatron_args(self) -> ConfigDict:
        """Build the Megatron arguments that give the LLM the shape of the released one.

        Returns
        -------
        ConfigDict
            Megatron's flags without ``--`` and their values, as under ``megatron`` in the run
            config.
        """
