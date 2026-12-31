from dataclasses import MISSING, dataclass, fields

from megatron_speech.training.config import ConfigDict


@dataclass(frozen=True)
class RegisteredType[ConfigT, BuiltT]:
    """Config class of one type that a run config can name, and the class built from the config."""

    config_class: type[ConfigT]
    built_class: type[BuiltT]


class TypeRegistry[ConfigT, BuiltT]:
    """Registry of the types that a section of a run config can choose, such as the encoder types.

    The run config names the type in the ``type`` key of the section, such as
    ``model.encoder``; the other keys of the section are fields of the type's config class.
    """

    def __init__(
        self, section_name: str, types: dict[str, RegisteredType[ConfigT, BuiltT]]
    ) -> None:
        """Keep ``types`` by the names that the run config gives them.

        Parameters
        ----------
        section_name
            Dotted name of the section, such as ``model.encoder``; error messages name the
            settings with it.
        types
            The types, by their names in the run config.
        """
        self.section_name = section_name
        self.types = types

    def build_config(self, section: ConfigDict) -> ConfigT:
        """Build the config of the type that ``section["type"]`` names, from the other keys."""
        section = dict(section)
        type_name = section.pop("type", None)
        # A list or a mapping, which YAML can give, cannot be looked up in the dict.
        if not isinstance(type_name, str) or type_name not in self.types:
            raise ValueError(
                f"{self.section_name}.type must be one of {sorted(self.types)}, got {type_name!r}"
            )
        config_class = self.types[type_name].config_class
        unknown_keys = set(section) - {field.name for field in fields(config_class)}
        if unknown_keys:
            raise ValueError(
                f"{self.section_name} of type {type_name!r} has no fields {sorted(unknown_keys)}"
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
                f"{self.section_name} of type {type_name!r} needs the fields {missing_keys}"
            )
        return config_class(**section)

    def get_built_class(self, config: ConfigT) -> type[BuiltT]:
        """Return the class that is built from ``config``."""
        for registered_type in self.types.values():
            if type(config) is registered_type.config_class:
                return registered_type.built_class
        raise ValueError(
            f"no {self.section_name} type has the config class {type(config).__name__}"
        )
