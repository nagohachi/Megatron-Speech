import copy
import json
import logging
import shutil
from dataclasses import dataclass, fields
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import torch
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.core.distributed import (
    DistributedDataParallel,
    DistributedDataParallelConfig,
    finalize_model_grads,
)
from megatron.core.models.mimo import MimoModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import gather_from_tensor_model_parallel_region
from megatron.core.utils import unwrap_model
from peft import PeftModel
from peft.utils import CONFIG_NAME, SAFETENSORS_WEIGHTS_NAME
from safetensors.torch import load_file, save_file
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
# Limits of ``calc_error``. The bf16 limit is a multiple of the error of PEFT's model in bf16: the
# small model's own bf16 logits are 4e-2 from its fp64 logits, above the shared tolerance.
ERROR_LIMITS = {torch.float32: TOLERANCES[torch.float32], torch.bfloat16: 1.5}
# The LLM and the encoder get different ranks and scales, 2 and 3. With r=2 in the encoder, too few
# values decide the bf16 error of its A: of 100 seeds, 24 were above the limit, and 8 with r=8.
LLM_LORA_CONFIG = LoRAConfig(r=4, lora_alpha=8.0)
ENCODER_LORA_CONFIG = LoRAConfig(r=8, lora_alpha=24.0)
PROCESSOR = AutoProcessor.from_pretrained(HF_MODEL)


@dataclass
class AdapterOutputs:
    """Outputs of the speech LLM or of PEFT's model for the packed row, which the tests compare.

    - ``logits``: ``[num_tokens, vocab]`` logits of the row.
    - ``gradients``: gradients of every A and B and of the projector, joined over the tensor
      parallel ranks, by the names in PEFT's adapter file.
    """

    logits: torch.Tensor
    gradients: dict[str, torch.Tensor]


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
def build_lora_model(
    hf_dir: Path, dtype: torch.dtype, tensor_parallel_size: int
) -> DistributedDataParallel:
    """Build the speech LLM of ``hf_dir`` with LoRA on its LLM and encoder, A and B random."""
    hf_config = Qwen3ASRConfig.from_pretrained(hf_dir)
    bridge = MappingBridge(Qwen3ASRConfigReader(hf_config).build_mappings())

    def load_weights_and_apply_lora(models: list[MimoModel]) -> list[MimoModel]:
        """Prepare the model before DistributedDataParallel looks for the trained parameters."""
        bridge.load_weights_hf_to_megatron(PreTrainedCausalLM.from_pretrained(hf_dir), models)
        [model] = models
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
        return models

    config = build_speech_llm_config(hf_config, dtype, tensor_parallel_size)
    config.pre_wrap_hooks.append(load_weights_and_apply_lora)
    # As in training, Megatron's DistributedDataParallel accumulates the gradients in fp32.
    [model] = SpeechLLMBuilder(config).build_distributed_models(
        ProcessGroupCollection.use_mpu_process_groups(),
        DistributedDataParallelConfig(grad_reduce_in_fp32=True),
    )
    return model


@pytest.fixture(name="adapter_dir", scope="module")
def save_adapter(
    model: DistributedDataParallel,
    converter: PeftAdapterConverter,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Write the LoRA of the model with the converter under test."""
    adapter_dir = take_rank0_path(tmp_path_factory.mktemp("adapter"))
    converter.save_adapter(unwrap_model(model), adapter_dir)
    return adapter_dir


@pytest.fixture(name="peft_model", scope="module")
def load_peft_model(hf_dir: Path, adapter_dir: Path) -> PeftModel:
    """Load the written adapter with PEFT on Hugging Face's Qwen3-ASR in fp32."""
    hf_model = Qwen3ASRForConditionalGeneration.from_pretrained(hf_dir, dtype=torch.float32)
    return PeftModel.from_pretrained(hf_model, adapter_dir, is_trainable=True).cuda()


@pytest.fixture(name="batch", scope="module")
def build_batch() -> PackedAudioTextBatch:
    """Pack utterances of each length of ``WAVEFORM_LENGTHS``, of noise, into one row."""
    rng = np.random.default_rng(0)
    builder = Qwen3ASRExampleBuilder(
        PROCESSOR, Qwen3ASRLogMelConfig(), Qwen3ASREncoderConfig(), "English", False
    )
    examples = [
        builder.build((rng.standard_normal(length) * 0.1).astype(np.float32), TRANSCRIPT)
        for length in WAVEFORM_LENGTHS.values()
    ]
    return PackedAudioTextBatch.build(examples, 1, PROCESSOR.tokenizer.pad_token_id)


@pytest.fixture(name="mels", scope="module")
def calc_mels(batch: PackedAudioTextBatch) -> list[torch.Tensor]:
    """Calculate the log-mel of each utterance, which both models are given."""
    log_mel_transform = Qwen3ASRLogMel(Qwen3ASRLogMelConfig()).cuda()
    return log_mel_transform([waveform.cuda() for waveform in batch.waveforms])


def calc_target_loss(row_logits: torch.Tensor, batch: PackedAudioTextBatch) -> torch.Tensor:
    """Sum the cross entropy of ``[num_tokens, vocab]`` logits at the tokens that are learned."""
    losses = torch.nn.functional.cross_entropy(
        row_logits.double(), batch.labels[0].cuda(), reduction="none"
    )
    return (losses * batch.loss_mask[0].cuda()).sum()


def run_peft_by_utterance(
    reference_model: PeftModel, batch: PackedAudioTextBatch, mels: list[torch.Tensor]
) -> AdapterOutputs:
    """Run the utterances of the row one by one through a model of PEFT and backpropagate."""
    utterance_logits = []
    for mel, (start, end) in zip(mels, pairwise(batch.cu_seqlens.tolist()), strict=True):
        audio_inputs = build_hf_audio_inputs([mel], Qwen3ASREncoderConfig())
        audio_inputs["input_features"] = audio_inputs["input_features"].to(reference_model.dtype)
        input_ids = batch.input_ids[:, start:end].cuda()
        utterance_logits.append(reference_model(input_ids=input_ids, **audio_inputs).logits[0])
    row_logits = torch.cat(utterance_logits)
    reference_model.zero_grad()
    calc_target_loss(row_logits, batch).backward()
    gradients = {
        name.replace(".modules_to_save", "").replace(".default.", "."): param.grad.cpu()
        for name, param in reference_model.named_parameters()
        if param.requires_grad
    }
    return AdapterOutputs(logits=row_logits.detach(), gradients=gradients)


@pytest.fixture(name="reference", scope="module")
def run_peft_fp64(
    peft_model: PeftModel, batch: PackedAudioTextBatch, mels: list[torch.Tensor]
) -> AdapterOutputs:
    """Run a copy of PEFT's model in fp64.

    In fp32, SDPA's error reaches 2e-5 in the gradients of the encoder, above the fp32 limit.
    """
    return run_peft_by_utterance(copy.deepcopy(peft_model).to(torch.float64), batch, mels)


@pytest.fixture(name="bf16_references", scope="module")
def run_peft_bf16(
    peft_model: PeftModel, batch: PackedAudioTextBatch, mels: list[torch.Tensor]
) -> list[AdapterOutputs]:
    """Run a copy of PEFT's model in bf16 with SDPA and with eager attention."""
    bf16_model = copy.deepcopy(peft_model).to(torch.bfloat16)
    references = []
    for attn_implementation in ("sdpa", "eager"):
        bf16_model.get_base_model().set_attn_implementation(attn_implementation)
        references.append(run_peft_by_utterance(bf16_model, batch, mels))
    return references


@pytest.fixture(name="model_outputs", scope="module")
def calc_model_outputs(
    model: DistributedDataParallel,
    converter: PeftAdapterConverter,
    batch: PackedAudioTextBatch,
    mels: list[torch.Tensor],
    tmp_path_factory: pytest.TempPathFactory,
) -> AdapterOutputs:
    """Run the model under test on the packed row, as training does, and backpropagate."""

    def export_gradients() -> dict[str, torch.Tensor]:
        """Write the gradients of the trained weights, in place of the values, as an adapter.

        DistributedDataParallel accumulates the gradients in fp32 in ``main_grad``, from which the
        optimizer reads them; ``grad`` is empty after the backward pass.
        """
        gradient_dir = take_rank0_path(tmp_path_factory.mktemp("gradients"))
        params = [param for param in model.parameters() if param.requires_grad]
        values = [param.data for param in params]
        for param in params:
            param.data = param.main_grad
        try:
            converter.save_adapter(unwrap_model(model), gradient_dir)
        finally:
            for param, value in zip(params, values, strict=True):
                param.data = value
        return load_file(gradient_dir / SAFETENSORS_WEIGHTS_NAME)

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
    # The logits are split over the TP ranks along the vocabulary.
    row_logits = gather_from_tensor_model_parallel_region(logits)[0]
    calc_target_loss(row_logits, batch).backward()
    finalize_model_grads([model])
    return AdapterOutputs(logits=row_logits.detach(), gradients=export_gradients())


def calc_error(
    value: torch.Tensor,
    target: torch.Tensor,
    bf16_targets: list[torch.Tensor],
    dtype: torch.dtype,
) -> float:
    """Calculate the error of ``value`` against ``target``, the value of PEFT's model in fp64.

    - fp32: the largest relative error.
    - bf16: the norm relative error, divided by the largest of those of ``bf16_targets``, the values
      of PEFT's model in bf16.
    """
    if dtype == torch.float32:
        return calc_relative_error(value, target)
    return calc_norm_relative_error(value, target) / max(
        calc_norm_relative_error(bf16_target, target) for bf16_target in bf16_targets
    )


def test_logits_match_peft(
    model_outputs: AdapterOutputs,
    reference: AdapterOutputs,
    bf16_references: list[AdapterOutputs],
    dtype: torch.dtype,
) -> None:
    """Check that PEFT with the written adapter gives the logits of the model with LoRA."""
    error = calc_error(
        model_outputs.logits,
        reference.logits,
        [outputs.logits for outputs in bf16_references],
        dtype,
    )
    logger.info("%s: logits error %.2e", dtype, error)
    assert error < ERROR_LIMITS[dtype]


def test_gradients_match_peft(
    model_outputs: AdapterOutputs,
    reference: AdapterOutputs,
    bf16_references: list[AdapterOutputs],
    dtype: torch.dtype,
) -> None:
    """Check that every trained weight gets the gradient of its counterpart in PEFT's model."""
    assert model_outputs.gradients.keys() == reference.gradients.keys()
    errors = {
        name: calc_error(
            gradient,
            reference.gradients[name],
            [outputs.gradients[name] for outputs in bf16_references],
            dtype,
        )
        for name, gradient in model_outputs.gradients.items()
    }
    largest_error_name = max(errors, key=errors.get)
    logger.info(
        "%s: gradient error max %.2e (%s), median %.2e",
        dtype,
        errors[largest_error_name],
        largest_error_name,
        np.median(list(errors.values())),
    )
    assert errors[largest_error_name] < ERROR_LIMITS[dtype], largest_error_name


def test_adapter_changes_logits(
    peft_model: PeftModel,
    reference: AdapterOutputs,
    batch: PackedAudioTextBatch,
    mels: list[torch.Tensor],
) -> None:
    """Check that the logits depend on the adapter, so that a lost adapter would be seen."""
    audio_inputs = build_hf_audio_inputs(mels[:1], Qwen3ASREncoderConfig())
    num_tokens = batch.cu_seqlens[1]
    with torch.no_grad(), peft_model.disable_adapter():
        base_logits = peft_model(
            input_ids=batch.input_ids[:, :num_tokens].cuda(), **audio_inputs
        ).logits[0]
    assert calc_relative_error(base_logits, reference.logits[:num_tokens]) > 0.1


def test_load_restores_adapter(
    model: DistributedDataParallel,
    peft_model: PeftModel,
    converter: PeftAdapterConverter,
    tmp_path: Path,
) -> None:
    """Check that an adapter written by PEFT gives back every trained weight exactly."""
    peft_dir = take_rank0_path(tmp_path)
    if torch.distributed.get_rank() == 0:
        peft_model.save_pretrained(peft_dir)
    torch.distributed.barrier()
    trained_params = {
        name: param for name, param in model.named_parameters() if param.requires_grad
    }
    saved_params = {name: param.detach().clone() for name, param in trained_params.items()}
    with torch.no_grad():
        for param in trained_params.values():
            param.zero_()
    converter.load_adapter(unwrap_model(model), peft_dir)
    for name, param in trained_params.items():
        assert torch.equal(param, saved_params[name]), name


def test_save_rejects_trained_tied_embeddings(
    model: DistributedDataParallel,
    converter: PeftAdapterConverter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that an adapter that PEFT would load with the old output layer is not written."""
    speech_llm = unwrap_model(model)
    [embeddings] = [
        param
        for name, param in speech_llm.named_parameters()
        if name.endswith("word_embeddings.weight")
    ]
    monkeypatch.setattr(embeddings, "requires_grad", True)
    with pytest.raises(ValueError, match="trained embeddings that the output layer shares"):
        converter.save_adapter(speech_llm, tmp_path / "adapter")
    assert not (tmp_path / "adapter").exists()


@pytest.fixture(name="copied_adapter_dir")
def copy_adapter(adapter_dir: Path, tmp_path: Path) -> Path:
    """Copy the written adapter for a test that changes it."""
    return Path(shutil.copytree(adapter_dir, tmp_path / "adapter"))


def test_load_keeps_weights_that_adapter_lacks(
    model: DistributedDataParallel, converter: PeftAdapterConverter, copied_adapter_dir: Path
) -> None:
    """Check that an adapter with only A and B restores them and leaves the trained projector."""
    weights_path = copied_adapter_dir / SAFETENSORS_WEIGHTS_NAME
    lora_weights = {
        name: weight for name, weight in load_file(weights_path).items() if ".lora_" in name
    }
    save_file(lora_weights, weights_path)
    saved_params = {name: param.detach().clone() for name, param in model.named_parameters()}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".lora_" in name:
                param.zero_()
    converter.load_adapter(unwrap_model(model), copied_adapter_dir)
    for name, param in model.named_parameters():
        assert torch.equal(param, saved_params[name]), name


def change_adapter_config(directory: Path, changed_settings: dict[str, float | bool]) -> None:
    """Write ``changed_settings`` over those of the adapter in ``directory``."""
    config_path = directory / CONFIG_NAME
    config_path.write_text(json.dumps(json.loads(config_path.read_text()) | changed_settings))


@pytest.mark.parametrize(
    ("changed_settings", "message"),
    [
        ({"lora_alpha": 16.0}, "lora_alpha=16.0 in the adapter"),
        ({"use_rslora": True}, "use_rslora=True is not supported"),
    ],
    ids=["scale", "rslora"],
)
def test_load_rejects_other_scale(
    model: DistributedDataParallel,
    converter: PeftAdapterConverter,
    copied_adapter_dir: Path,
    changed_settings: dict[str, float | bool],
    message: str,
) -> None:
    """Check that an adapter whose scale differs from the model's is not loaded."""
    change_adapter_config(copied_adapter_dir, changed_settings)
    with pytest.raises(ValueError, match=message):
        converter.load_adapter(unwrap_model(model), copied_adapter_dir)


def test_load_rejects_other_rank(
    model: DistributedDataParallel,
    converter: PeftAdapterConverter,
    copied_adapter_dir: Path,
) -> None:
    """Check that an adapter with the model's scale but a smaller rank in the LLM is not loaded."""
    kept_rank = LLM_LORA_CONFIG.r // 2
    weights_path = copied_adapter_dir / SAFETENSORS_WEIGHTS_NAME
    weights = {
        # A is [rank, num_input_features] and B is [num_output_features, rank].
        name: weight.narrow(0 if ".lora_A." in name else 1, 0, kept_rank).contiguous()
        if ".language_model." in name
        else weight
        for name, weight in load_file(weights_path).items()
    }
    save_file(weights, weights_path)
    lora_alpha = LLM_LORA_CONFIG.lora_alpha * kept_rank / LLM_LORA_CONFIG.r
    change_adapter_config(copied_adapter_dir, {"lora_alpha": lora_alpha})
    with pytest.raises(ValueError, match=r"has r=2 and lora_alpha=4.0 in .*, but r=4 "):
        converter.load_adapter(unwrap_model(model), copied_adapter_dir)


def test_load_rejects_missing_layers(
    model: DistributedDataParallel, converter: PeftAdapterConverter, adapter_dir: Path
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
            converter.load_adapter(unwrap_model(model), adapter_dir)
    finally:
        setattr(parent, child_name, lora_layer)
