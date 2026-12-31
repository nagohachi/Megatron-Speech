import pytest

from megatron_speech.components.encoders.qwen3_asr import Qwen3ASREncoder, Qwen3ASREncoderConfig
from megatron_speech.components.projectors.mlp import MLPProjector, MLPProjectorConfig
from megatron_speech.components.projectors.qformer import QFormerProjectorConfig
from megatron_speech.components.registry import ENCODERS, PROJECTORS
from megatron_speech.training.config import ConfigDict


def test_builds_config_of_named_type() -> None:
    """Check that a section builds the config of its type, with the defaults of unset fields."""
    config = PROJECTORS.build_config({"type": "mlp", "input_size": 32, "output_size": 64})
    assert config == MLPProjectorConfig(input_size=32, output_size=64)


def test_returns_built_class_of_config() -> None:
    """Check that each registered config gives the class of its component."""
    assert ENCODERS.get_built_class(Qwen3ASREncoderConfig()) is Qwen3ASREncoder
    config = MLPProjectorConfig(input_size=32, output_size=64)
    assert PROJECTORS.get_built_class(config) is MLPProjector


@pytest.mark.parametrize(
    "section",
    [{"input_size": 32}, {"type": "qformer", "input_size": 32}, {"type": ["mlp"]}],
    ids=["none", "unknown", "list"],
)
def test_rejects_section_without_registered_type(section: ConfigDict) -> None:
    """Check that a section without a registered ``type`` raises ValueError that names it."""
    with pytest.raises(ValueError, match=r"model\.projector\.type must be one of \['mlp'\]"):
        PROJECTORS.build_config(section)


def test_rejects_key_that_is_no_field() -> None:
    """Check that a key that the config class lacks raises ValueError that names the key."""
    with pytest.raises(
        ValueError, match=r"model\.encoder of type 'qwen3_asr' has no fields \['d'\]"
    ):
        ENCODERS.build_config({"type": "qwen3_asr", "d": 1})


def test_rejects_section_without_required_field() -> None:
    """Check that a section without a field that has no default raises ValueError naming it."""
    with pytest.raises(
        ValueError, match=r"model\.projector of type 'mlp' needs the fields \['output_size'\]"
    ):
        PROJECTORS.build_config({"type": "mlp", "input_size": 32})


def test_rejects_config_of_unregistered_class() -> None:
    """Check that a config whose class no type has raises ValueError that names the class."""
    config = QFormerProjectorConfig(encoder_hidden_size=32, output_size=64)
    with pytest.raises(ValueError, match=r"no model\.projector type has the config class QFormer"):
        PROJECTORS.get_built_class(config)
