import pytest
import torch
from transformers import Qwen3ASRConfig

from megatron_speech.conversion.qwen3_asr import Qwen3ASRConfigReader
from megatron_speech.models.speech_llm import SpeechLLMBuilder, SpeechLLMConfig
from megatron_speech.training.config import ConfigDict
from tests.small_speech_llm_config import build_small_speech_llm_config

LLM_CONFIG = build_small_speech_llm_config(torch.float32, tensor_parallel_size=1).llm_config
MODEL_SECTION = Qwen3ASRConfigReader(Qwen3ASRConfig()).build_model_section()


def test_builds_components_of_model_section() -> None:
    """Check that the config takes the components and the audio token of the model section."""
    config = SpeechLLMConfig.build(LLM_CONFIG, MODEL_SECTION)
    assert config.encoder_config.d_model == MODEL_SECTION["encoder"]["d_model"]
    assert config.projector_config.output_size == MODEL_SECTION["projector"]["output_size"]
    assert config.audio_token_id == MODEL_SECTION["audio_token_id"]
    assert config.frozen_components == ()


def test_builds_frozen_components() -> None:
    """Check that the config takes the components that ``model.frozen_components`` names."""
    config = SpeechLLMConfig.build(LLM_CONFIG, {**MODEL_SECTION, "frozen_components": ["encoder"]})
    assert config.frozen_components == ("encoder",)


@pytest.mark.parametrize(
    ("model_section", "message"),
    [
        ({**MODEL_SECTION, "encoder": None}, r"model\.encoder must be a mapping"),
        ({**MODEL_SECTION, "projector": "mlp"}, r"model\.projector must be a mapping"),
        ({**MODEL_SECTION, "audio_token_id": None}, r"model\.audio_token_id must be an int"),
        ({**MODEL_SECTION, "audio_token_id": True}, r"model\.audio_token_id must be an int"),
        (
            {**MODEL_SECTION, "frozen_components": "encoder"},
            r"model\.frozen_components must be a list",
        ),
        ({**MODEL_SECTION, "frozen_components": [1]}, r"model\.frozen_components must be a list"),
    ],
    ids=[
        "no-encoder",
        "projector-name",
        "no-audio-token",
        "bool-audio-token",
        "frozen-name",
        "frozen-number",
    ],
)
def test_rejects_invalid_model_section(model_section: ConfigDict, message: str) -> None:
    """Check that a model section without the settings of the components raises ValueError."""
    with pytest.raises(ValueError, match=message):
        SpeechLLMConfig.build(LLM_CONFIG, model_section)


def test_config_names_its_builder() -> None:
    """Check that Megatron's training loop finds ``SpeechLLMBuilder`` from the config."""
    config = SpeechLLMConfig.build(LLM_CONFIG, MODEL_SECTION)
    assert config.get_builder_cls() is SpeechLLMBuilder


def test_config_is_restored_from_dict() -> None:
    """Check that the dict that Megatron saves in checkpoints gives the config back."""
    config_dict = SpeechLLMConfig.build(LLM_CONFIG, MODEL_SECTION).as_dict()
    # The configs hold init methods as functools.partial, which only equal themselves.
    assert SpeechLLMConfig.from_dict(config_dict).as_dict() == config_dict
