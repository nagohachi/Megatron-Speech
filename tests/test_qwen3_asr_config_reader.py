import pytest
from transformers import Qwen3ASRConfig

from megatron_speech.conversion.qwen3_asr import Qwen3ASRConfigReader
from megatron_speech.training.config import ConfigValue


@pytest.mark.parametrize(
    ("text_setting", "message"),
    [
        ({"hidden_act": "gelu"}, r"text_config\.hidden_act must be 'silu'"),
        (
            {"rope_parameters": {"rope_type": "linear", "rope_theta": 10000, "factor": 2.0}},
            r"text_config\.rope_parameters\['rope_type'\] must be 'default'",
        ),
        (
            {"rope_parameters": {"rope_type": "default", "rope_theta": 10000.5}},
            r"text_config\.rope_parameters\['rope_theta'\] must be a whole number",
        ),
        ({"attention_bias": True}, r"text_config\.attention_bias must be False"),
    ],
    ids=["activation", "rope-type", "rope-theta", "attention-bias"],
)
def test_rejects_llm_that_megatron_arguments_lack(
    text_setting: dict[str, ConfigValue], message: str
) -> None:
    """Check that an LLM setting without a Megatron argument raises ValueError that names it."""
    with pytest.raises(ValueError, match=message):
        Qwen3ASRConfigReader(Qwen3ASRConfig(text_config=text_setting))
