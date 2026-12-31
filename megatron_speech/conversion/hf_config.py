from abc import ABC, abstractmethod

from megatron.bridge.models.conversion.param_mapping import MegatronParamMapping

from megatron_speech.training.config import ConfigDict


class HFConfigReader(ABC):
    """Reader of a Hugging Face config that gives a run the shape and weights of its model.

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

    @abstractmethod
    def build_mappings(self) -> list[MegatronParamMapping]:
        """Build the table that ``MappingBridge`` loads the weights of the released model with.

        Returns
        -------
        list[MegatronParamMapping]
            The tables of the encoder, the projector and the LLM, joined, with the parameter
            names of the speech LLM and the weight names of the Hugging Face model.
        """
