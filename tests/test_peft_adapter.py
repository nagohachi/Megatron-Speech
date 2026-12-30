import copy
import json
import logging
import shutil
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import torch
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.core.models.mimo import MimoModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import gather_from_tensor_model_parallel_region
from megatron.core.utils import unwrap_model
from peft import PeftModel
from transformers import AutoProcessor, Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

from megatron_speech.components.encoders.qwen3_asr import (
    Qwen3ASREncoderConfig,
    Qwen3ASREncoderInputs,
)
from megatron_speech.components.frontends.qwen3_asr import Qwen3ASRLogMel, Qwen3ASRLogMelConfig
from megatron_speech.conversion.bridge import MappingBridge
from megatron_speech.conversion.peft_adapter import PeftAdapterConverter
from megatron_speech.conversion.qwen3_asr import Qwen3ASRConfigReader
from megatron_speech.data.packing import PackedAudioTextBatch
from megatron_speech.data.qwen3_asr import Qwen3ASRExampleBuilder
from megatron_speech.models.speech_llm import AUDIO_MODALITY, ENCODER_NAME, SpeechLLMBuilder
from megatron_speech.peft.lora import LoRAConfig, LoRALinear, apply_lora
from tests.hf_audio_inputs import HF_MODEL, TRANSCRIPT, WAVEFORM_LENGTHS, build_hf_audio_inputs
from tests.hf_reference import take_rank0_path
from tests.numerical_error import TOLERANCES, calc_norm_relative_error, calc_relative_error
from tests.qwen3_asr_config import build_speech_llm_config
from tests.small_hf_checkpoint import save_small_hf_checkpoint

logger = logging.getLogger(__name__)
# In module scope, the tests of a dtype share one model and its adapter.
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.parametrize("dtype", list(TOLERANCES), ids=str, scope="module"),
]
# Limit of the bf16 error, as a multiple of that of PEFT's model in bf16. The small model's own bf16
# logits are 4e-2 from its fp32 logits, above the shared tolerance. Largest measured: 1.06.
BF16_ERROR_RATIO_LIMIT = 1.5
# The LLM and the encoder get different ranks and scales, 2 and 3.
LLM_LORA_CONFIG = LoRAConfig(r=4, lora_alpha=8.0)
ENCODER_LORA_CONFIG = LoRAConfig(r=2, lora_alpha=6.0)
PROCESSOR = AutoProcessor.from_pretrained(HF_MODEL)


@pytest.fixture(name="hf_dir", scope="module")
def build_hf_checkpoint(
    tmp_path_factory: pytest.TempPathFactory, tensor_parallel_size: int
) -> Path:
    """Save the small Qwen3-ASR that LoRA adapts; ``tensor_parallel_size`` starts the ranks."""
    hf_dir = take_rank0_path(tmp_path_factory.mktemp("hf"))
    if torch.distributed.get_rank() == 0:
        save_small_hf_checkpoint(hf_dir)
    torch.distributed.barrier()
    return hf_dir


@pytest.fixture(name="converter", scope="module")
def build_converter(hf_dir: Path) -> PeftAdapterConverter:
    """Build the converter under test with the table of Qwen3-ASR."""
    reader = Qwen3ASRConfigReader(Qwen3ASRConfig.from_pretrained(hf_dir))
    return PeftAdapterConverter(reader.build_mappings())


@pytest.fixture(name="model", scope="module")
def build_lora_model(hf_dir: Path, dtype: torch.dtype, tensor_parallel_size: int) -> MimoModel:
    """Build the speech LLM of ``hf_dir`` with LoRA on its LLM and encoder, A and B random."""
    hf_config = Qwen3ASRConfig.from_pretrained(hf_dir)
    config = build_speech_llm_config(hf_config, dtype, tensor_parallel_size)
    [wrapped_model] = SpeechLLMBuilder(config).build_distributed_models(
        ProcessGroupCollection.use_mpu_process_groups(), wrap_with_ddp=False
    )
    model = unwrap_model(wrapped_model)
    bridge = MappingBridge(Qwen3ASRConfigReader(hf_config).build_mappings())
    bridge.load_weights_hf_to_megatron(PreTrainedCausalLM.from_pretrained(hf_dir), [model])
    apply_lora(model.language_model, LLM_LORA_CONFIG)
    encoder = model.modality_submodules[AUDIO_MODALITY].encoders[ENCODER_NAME]
    apply_lora(encoder, ENCODER_LORA_CONFIG)
    lora_layers = [layer for layer in model.modules() if isinstance(layer, LoRALinear)]
    with torch.no_grad():
        for index, layer in enumerate(lora_layers):
            # The B that a column-parallel layer splits differs between the ranks; the B of a
            # row-parallel layer is the same on all of them.
            split_index = torch.distributed.get_rank() if layer.parallel_mode == "column" else 0
            torch.manual_seed(index * tensor_parallel_size + split_index)
            for lora_b in layer.lora_b:
                lora_b.normal_(std=0.1)
    return model


@pytest.fixture(name="adapter_dir", scope="module")
def save_adapter(
    model: MimoModel, converter: PeftAdapterConverter, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Write the LoRA of the model with the converter under test."""
    adapter_dir = take_rank0_path(tmp_path_factory.mktemp("adapter"))
    converter.save_adapter(model, adapter_dir)
    return adapter_dir


@pytest.fixture(name="peft_model", scope="module")
def load_peft_model(hf_dir: Path, adapter_dir: Path) -> PeftModel:
    """Load the written adapter with PEFT on Hugging Face's Qwen3-ASR in fp32."""
    hf_model = Qwen3ASRForConditionalGeneration.from_pretrained(hf_dir, dtype=torch.float32)
    return PeftModel.from_pretrained(hf_model, adapter_dir).cuda()


def test_logits_match_peft(model: MimoModel, peft_model: PeftModel, dtype: torch.dtype) -> None:
    """Check that PEFT with the written adapter gives the logits of the model with LoRA.

    The bf16 error against PEFT's fp32 logits is divided by that of PEFT's own bf16 logits.
    """
    rng = np.random.default_rng(0)
    builder = Qwen3ASRExampleBuilder(
        PROCESSOR, Qwen3ASRLogMelConfig(), Qwen3ASREncoderConfig(), "English", False
    )
    examples = [
        builder.build((rng.standard_normal(length) * 0.1).astype(np.float32), TRANSCRIPT)
        for length in WAVEFORM_LENGTHS.values()
    ]
    batch = PackedAudioTextBatch.build(examples, 1, PROCESSOR.tokenizer.pad_token_id)
    log_mel_transform = Qwen3ASRLogMel(Qwen3ASRLogMelConfig()).cuda()
    mels = log_mel_transform([waveform.cuda() for waveform in batch.waveforms])

    def calc_model_logits() -> torch.Tensor:
        """Calculate the logits of the model under test for the packed row."""
        encoder_inputs = Qwen3ASREncoderInputs.build(mels, Qwen3ASREncoderConfig()).to("cuda")
        encoder_kwargs = {
            field.name: getattr(encoder_inputs, field.name) for field in fields(encoder_inputs)
        }
        logits, _ = model(
            input_ids=batch.input_ids.cuda(),
            position_ids=batch.position_ids.cuda(),
            modality_inputs={AUDIO_MODALITY: {ENCODER_NAME: encoder_kwargs}},
            cu_seqlens=batch.cu_seqlens.cuda(),
            max_seqlen=batch.max_seqlen,
        )
        return gather_from_tensor_model_parallel_region(logits)[0]

    def run_reference(reference_model: PeftModel) -> torch.Tensor:
        """Run the utterances one by one through ``reference_model`` and join their logits."""
        utterance_logits = []
        for example, mel in zip(examples, mels, strict=True):
            audio_inputs = build_hf_audio_inputs([mel], Qwen3ASREncoderConfig())
            audio_inputs["input_features"] = audio_inputs["input_features"].to(
                reference_model.dtype
            )
            input_ids = example.input_ids[None].cuda()
            utterance_logits.append(reference_model(input_ids=input_ids, **audio_inputs).logits[0])
        return torch.cat(utterance_logits)

    with torch.no_grad():
        logits, expected = calc_model_logits(), run_reference(peft_model)
        with peft_model.disable_adapter():
            adapter_effect = calc_relative_error(run_reference(peft_model), expected)
        if dtype == torch.bfloat16:
            bf16_logits = run_reference(copy.deepcopy(peft_model).to(dtype))
            error = calc_norm_relative_error(logits, expected) / calc_norm_relative_error(
                bf16_logits, expected
            )
            limit = BF16_ERROR_RATIO_LIMIT
        else:
            error, limit = calc_relative_error(logits, expected), TOLERANCES[dtype]
    logger.info(
        "%s: logits error %.2e; the adapter changes the logits by %.2e",
        dtype,
        error,
        adapter_effect,
    )
    assert error < limit
    assert adapter_effect > 0.1


def test_load_restores_adapter(
    model: MimoModel,
    peft_model: PeftModel,
    converter: PeftAdapterConverter,
    tmp_path: Path,
    dtype: torch.dtype,
) -> None:
    """Check that an adapter written by PEFT gives back every A and B exactly."""
    peft_dir = take_rank0_path(tmp_path)
    if torch.distributed.get_rank() == 0:
        peft_model.save_pretrained(peft_dir)
    torch.distributed.barrier()
    adapter_params = {name: param for name, param in model.named_parameters() if ".lora_" in name}
    saved_params = {name: param.detach().clone() for name, param in adapter_params.items()}
    with torch.no_grad():
        for param in adapter_params.values():
            param.zero_()
    converter.load_adapter(model, peft_dir)
    for name, param in adapter_params.items():
        assert torch.equal(param, saved_params[name]), name


@pytest.mark.parametrize(
    ("changed_settings", "message"),
    [
        ({"lora_alpha": 16.0}, "lora_alpha=16.0 in the adapter"),
        ({"use_rslora": True}, "use_rslora=True is not supported"),
    ],
    ids=["scale", "rslora"],
)
def test_load_rejects_other_scale(
    model: MimoModel,
    converter: PeftAdapterConverter,
    adapter_dir: Path,
    tmp_path: Path,
    dtype: torch.dtype,
    changed_settings: dict[str, float | bool],
    message: str,
) -> None:
    """Check that an adapter whose scale differs from the model's is not loaded."""
    changed_dir = tmp_path / "changed"
    shutil.copytree(adapter_dir, changed_dir)
    config_path = changed_dir / "adapter_config.json"
    config_path.write_text(json.dumps(json.loads(config_path.read_text()) | changed_settings))
    with pytest.raises(ValueError, match=message):
        converter.load_adapter(model, changed_dir)


def test_load_rejects_missing_layers(
    model: MimoModel, converter: PeftAdapterConverter, adapter_dir: Path, dtype: torch.dtype
) -> None:
    """Check that an adapter is not loaded when one of its layers has no LoRA in the model."""
    [lora_name] = [
        name
        for name, _ in model.named_modules()
        if name.endswith("transformer.layers.0.mlp.linear_fc1")
    ]
    parent_name, _, child_name = lora_name.rpartition(".")
    parent, lora_layer = model.get_submodule(parent_name), model.get_submodule(lora_name)
    setattr(parent, child_name, lora_layer.base)
    try:
        with pytest.raises(ValueError, match=r"2 weights are only in the adapter"):
            converter.load_adapter(model, adapter_dir)
    finally:
        setattr(parent, child_name, lora_layer)
