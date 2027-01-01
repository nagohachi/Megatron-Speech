"""YAML run configuration with dotted command-line overrides.

A run config has three top-level sections::

    model:     # what to build (recipe name, HF checkpoint, components, PEFT)
    data:      # recipe-specific data settings
    megatron:  # Megatron-LM command-line arguments, e.g. {micro-batch-size: 1, bf16: true}

Overrides are ``key.subkey=value`` tokens; values are parsed as YAML scalars
(``megatron.lr=1e-5``, ``model.peft.llm.mode=lora``). A config may name another file in
``base:``; it is loaded first and the current file is merged on top.
"""

import copy
from dataclasses import MISSING, fields
from pathlib import Path

import yaml

type ConfigValue = str | int | float | bool | list[ConfigValue] | dict[str, ConfigValue] | None
type ConfigDict = dict[str, ConfigValue]


class RunConfigLoader:
    """Reads a run config from YAML files and applies command-line overrides."""

    @classmethod
    def load(cls, path: Path, overrides: list[str] | None = None) -> ConfigDict:
        """Read ``path`` on top of the file named by its ``base:`` key, then apply ``overrides``."""
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        base = cfg.pop("base", None)
        if base is not None:
            base_path = (path.parent / base) if not Path(base).is_absolute() else Path(base)
            cfg = cls.merge_dicts(cls.load(base_path), cfg)
        for token in overrides or []:
            if "=" not in token:
                raise ValueError(f"override must look like key.subkey=value, got {token!r}")
            dotted, raw = token.split("=", 1)
            value = yaml.safe_load(raw) if raw != "" else None
            node = cfg
            keys = dotted.split(".")
            for key in keys[:-1]:
                node = node.setdefault(key, {})
                if not isinstance(node, dict):
                    raise ValueError(f"cannot set {dotted}: {key} is not a mapping")
            node[keys[-1]] = value
        cfg.setdefault("model", {})
        cfg.setdefault("data", {})
        cfg.setdefault("megatron", {})
        return cfg

    @classmethod
    def merge_dicts(cls, base: ConfigDict, override: ConfigDict) -> ConfigDict:
        """Recursively merge ``override`` into a copy of ``base``."""
        out = copy.deepcopy(base)
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key] = cls.merge_dicts(out[key], value)
            else:
                out[key] = copy.deepcopy(value)
        return out

    @classmethod
    def build_section[ConfigT](
        cls, config_class: type[ConfigT], section: ConfigValue, section_name: str
    ) -> ConfigT:
        """Build the config object of one section of a run config, and check the section.

        Parameters
        ----------
        config_class
            Dataclass whose fields are the settings of the section.
        section
            The section. The values that are not YAML values, such as a path, are converted by
            the caller.
        section_name
            Dotted name of the section, such as ``data.windows``; error messages name it.

        Raises
        ------
        ValueError
            When the section is not a mapping, has an unknown setting, lacks one without a
            default, or has a setting that is not true or false where the field is a bool.
        """
        if not isinstance(section, dict):
            raise ValueError(f"{section_name} must be a mapping, got {section!r}")
        config_fields = {config_field.name: config_field for config_field in fields(config_class)}
        unknown_keys = sorted(section.keys() - config_fields.keys())
        if unknown_keys:
            raise ValueError(f"{section_name} has no settings {unknown_keys}")
        missing_keys = [
            name
            for name, config_field in config_fields.items()
            if config_field.default is MISSING
            and config_field.default_factory is MISSING
            and name not in section
        ]
        if missing_keys:
            raise ValueError(f"{section_name} needs the settings {missing_keys}")
        for key, value in section.items():
            # A string such as "false" would count as true.
            if config_fields[key].type is bool and not isinstance(value, bool):
                raise ValueError(f"{section_name}.{key} must be true or false, got {value!r}")
        return config_class(**section)
