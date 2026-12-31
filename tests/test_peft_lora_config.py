from pathlib import Path

import pytest
from peft import get_peft_model
from transformers import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

from megatron_speech.conversion.peft_adapter import WEIGHT_NAME_PREFIX, PeftAdapterConverter
from megatron_speech.conversion.qwen3_asr import Qwen3ASRConfigReader
from megatron_speech.models.speech_llm import LORA_COMPONENT_NAMES, ComponentLoRAConfig
from megatron_speech.peft.lora import LORA_TARGET_MODULES
from tests.small_hf_checkpoint import save_small_hf_checkpoint

# The Hugging Face layers that each target of LoRA stands for, under a layer of the component.
HF_LAYER_NAMES = {
    "encoder": {
        "linear_qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        "linear_proj": ["self_attn.out_proj"],
        "linear_fc1": ["fc1"],
        "linear_fc2": ["fc2"],
    },
    "language_model": {
        "linear_qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        "linear_proj": ["self_attn.o_proj"],
        "linear_fc1": ["mlp.gate_proj", "mlp.up_proj"],
        "linear_fc2": ["mlp.down_proj"],
    },
}


@pytest.fixture(name="hf_dir", scope="module")
def build_hf_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Save a small Qwen3-ASR with random weights."""
    return save_small_hf_checkpoint(tmp_path_factory.mktemp("hf"))


@pytest.mark.parametrize(
    ("components", "target_modules"),
    [
        (LORA_COMPONENT_NAMES, LORA_TARGET_MODULES),
        (("language_model",), ("linear_qkv",)),
        (("encoder",), ("linear_fc1", "linear_fc2")),
    ],
    ids=["all", "llm-qkv", "encoder-mlp"],
)
def test_peft_config_adapts_layers_of_lora_config(
    hf_dir: Path, components: tuple[str, ...], target_modules: tuple[str, ...]
) -> None:
    """Check that PEFT adapts exactly the Hugging Face layers of the components and targets."""
    hf_config = Qwen3ASRConfig.from_pretrained(hf_dir)
    lora_config = ComponentLoRAConfig(
        r=4, lora_alpha=8, components=components, target_modules=target_modules
    )
    converter = PeftAdapterConverter(Qwen3ASRConfigReader(hf_config).build_mappings())
    model = get_peft_model(
        Qwen3ASRForConditionalGeneration.from_pretrained(hf_dir),
        converter.build_peft_config(lora_config),
    )
    adapted_layer_names = {
        name.removeprefix(WEIGHT_NAME_PREFIX)
        for name, module in model.named_modules()
        if hasattr(module, "lora_A")
    }
    num_layers_per_component = {
        "encoder": hf_config.audio_config.encoder_layers,
        "language_model": hf_config.text_config.num_hidden_layers,
    }
    component_prefixes = {"encoder": "model.audio_tower", "language_model": "model.language_model"}
    assert adapted_layer_names == {
        f"{component_prefixes[component]}.layers.{index}.{hf_layer_name}"
        for component in components
        for index in range(num_layers_per_component[component])
        for target in target_modules
        for hf_layer_name in HF_LAYER_NAMES[component][target]
    }


def test_peft_config_rejects_mappings_without_layers() -> None:
    """Check that mappings without a layer of the LoRA config raise ValueError."""
    lora_config = ComponentLoRAConfig(r=4, lora_alpha=8, components=("language_model",))
    with pytest.raises(ValueError, match="the mappings have no layer that"):
        PeftAdapterConverter([]).build_peft_config(lora_config)
