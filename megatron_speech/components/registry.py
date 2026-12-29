from dataclasses import MISSING, dataclass, fields

from megatron.core.transformer import MegatronModule

from megatron_speech.components.encoders.qwen3_asr import Qwen3ASREncoder, Qwen3ASREncoderConfig
from megatron_speech.components.projectors.mlp import MLPProjector, MLPProjectorConfig
from megatron_speech.training.config import ConfigDict

# Config classes of the registered types, which SpeechLLMConfig takes. A new type adds its
# config class to the union here and its entry to ENCODERS or PROJECTORS.
type EncoderConfig = Qwen3ASREncoderConfig
type ProjectorConfig = MLPProjectorConfig


@dataclass(frozen=True)
class ComponentType[ConfigT]:
    """Config class and module class of one type of component that a run config can name."""

    config_class: type[ConfigT]
    module_class: type[MegatronModule]


class ComponentRegistry[ConfigT]:
    """Registry of the types of one kind of component of the speech LLM, such as its encoder.

    The run config names the type in the ``type`` key of the component's section, such as
    ``model.encoder``; the other keys of the section are fields of the type's config class.
    """

    def __init__(self, kind: str, types: dict[str, ComponentType[ConfigT]]) -> None:
        """Keep ``types`` by the names that the run config gives them.

        Parameters
        ----------
        kind
            Key of the components' section under ``model``, such as ``encoder``; error messages
            name the settings with it.
        types
            Types of the components, by their names in the run config.
        """
        self.kind = kind
        self.types = types

    def build_config(self, section: ConfigDict) -> ConfigT:
        """Build the config of the type that ``section["type"]`` names, from the other keys."""
        section = dict(section)
        type_name = section.pop("type", None)
        # A list or a mapping, which YAML can give, cannot be looked up in the dict.
        if not isinstance(type_name, str) or type_name not in self.types:
            raise ValueError(
                f"model.{self.kind}.type must be one of {sorted(self.types)}, got {type_name!r}"
            )
        config_class = self.types[type_name].config_class
        unknown_keys = set(section) - {field.name for field in fields(config_class)}
        if unknown_keys:
            raise ValueError(
                f"model.{self.kind} of type {type_name!r} has no fields {sorted(unknown_keys)}"
            )
        missing_keys = [
            field.name
            for field in fields(config_class)
            if field.default is MISSING
            and field.default_factory is MISSING
            and field.name not in section
        ]
        if missing_keys:
            raise ValueError(
                f"model.{self.kind} of type {type_name!r} needs the fields {missing_keys}"
            )
        return config_class(**section)

    def get_module_class(self, config: ConfigT) -> type[MegatronModule]:
        """Return the class of the component that is built from ``config``."""
        for component_type in self.types.values():
            if type(config) is component_type.config_class:
                return component_type.module_class
        raise ValueError(f"no {self.kind} type has the config class {type(config).__name__}")


ENCODERS = ComponentRegistry[EncoderConfig](
    "encoder", {"qwen3_asr": ComponentType(Qwen3ASREncoderConfig, Qwen3ASREncoder)}
)
# Q-Former is not a type: the examples hold one audio token per encoder frame, but Q-Former
# outputs a fixed number of frames per window.
PROJECTORS = ComponentRegistry[ProjectorConfig](
    "projector", {"mlp": ComponentType(MLPProjectorConfig, MLPProjector)}
)
