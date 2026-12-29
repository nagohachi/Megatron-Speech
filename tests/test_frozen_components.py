import logging
from dataclasses import replace

import pytest
import torch
from megatron.core.distributed import (
    DistributedDataParallel,
    DistributedDataParallelConfig,
    finalize_model_grads,
)
from megatron.core.enums import ModelType
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

from megatron_speech.components.frontends.qwen3_asr import Qwen3ASRLogMelConfig
from megatron_speech.data.packing import AudioTextExample, PackedAudioTextBatch
from megatron_speech.models.speech_llm import SpeechLLMConfig, build_speech_llm
from megatron_speech.training.speech_llm_step import SpeechLLMForwardStep
from tests.numerical_error import TOLERANCES, WITH_DTYPES, calc_relative_error
from tests.small_speech_llm_config import (
    AUDIO_TOKEN_ID,
    ENCODER_CONFIG,
    build_small_speech_llm_config,
)

pytestmark = [
    pytest.mark.gpu,
    WITH_DTYPES,
    pytest.mark.parametrize(
        "frozen_components",
        [("encoder",), ("encoder", "projector"), ("language_model",)],
        ids="+".join,
    ),
]
logger = logging.getLogger(__name__)

PAD_TOKEN_ID = 0
NUM_PROMPT_TOKENS = 3
LOG_MEL_CONFIG = Qwen3ASRLogMelConfig(feature_size=ENCODER_CONFIG.num_mel_bins)
# Prefixes of the parameter names of each component inside MimoModel.
COMPONENT_PREFIXES = {
    "encoder": "modality_submodules.audio.encoders.",
    "projector": "modality_submodules.audio.input_projections.",
    "language_model": "language_model.",
}


def build_config(
    dtype: torch.dtype, tensor_parallel_size: int, frozen_components: tuple[str, ...]
) -> SpeechLLMConfig:
    """Build the small speech LLM config with ``frozen_components``, as training runs it."""
    config = build_small_speech_llm_config(dtype, tensor_parallel_size)
    transformer_config = replace(
        config.llm_config.transformer,
        calculate_per_token_loss=True,
        finalize_model_grads_func=finalize_model_grads,
    )
    return replace(
        config,
        llm_config=replace(config.llm_config, transformer=transformer_config),
        frozen_components=frozen_components,
    )


FORWARD_STEP = SpeechLLMForwardStep(build_config(torch.float32, 1, ()), LOG_MEL_CONFIG)


def build_trained_model(
    dtype: torch.dtype, tensor_parallel_size: int, frozen_components: tuple[str, ...]
) -> DistributedDataParallel:
    """Build the speech LLM in Megatron's DDP and backpropagate one micro-batch through it.

    The weights and the micro-batch are the same for every ``frozen_components``.
    """
    torch.manual_seed(0)
    model_parallel_cuda_manual_seed(0)
    config = build_config(dtype, tensor_parallel_size, frozen_components)
    model = build_speech_llm(config, ProcessGroupCollection.use_mpu_process_groups()).cuda()
    # Megatron's schedule reads the model type, which pretrain() sets on the model.
    model.model_type = ModelType.encoder_or_decoder
    model = DistributedDataParallel(
        config.llm_config.transformer,
        DistributedDataParallelConfig(grad_reduce_in_fp32=True),
        model,
    )

    def build_example(num_samples: int, num_target_tokens: int) -> AudioTextExample:
        """Build an utterance of random audio with random prompt and target tokens."""
        num_audio_tokens = ENCODER_CONFIG.calc_num_encoder_frames(
            LOG_MEL_CONFIG.calc_num_frames(num_samples)
        )
        return AudioTextExample(
            waveform=0.1 * torch.randn(num_samples, generator=generator),
            input_ids=torch.cat(
                [
                    torch.randint(AUDIO_TOKEN_ID, (NUM_PROMPT_TOKENS,), generator=generator),
                    torch.full((num_audio_tokens,), AUDIO_TOKEN_ID),
                    torch.randint(AUDIO_TOKEN_ID, (num_target_tokens,), generator=generator),
                ]
            ),
            loss_mask=torch.cat(
                [torch.zeros(NUM_PROMPT_TOKENS + num_audio_tokens), torch.ones(num_target_tokens)]
            ),
        )

    generator = torch.Generator().manual_seed(1)
    examples = [build_example(16000, 5), build_example(6000, 3)]
    get_forward_backward_func()(
        forward_step_func=FORWARD_STEP,
        data_iterator=iter([PackedAudioTextBatch.build(examples, 1, PAD_TOKEN_ID)]),
        model=[model],
        num_microbatches=1,
        seq_length=0,
        micro_batch_size=1,
    )
    return model


@pytest.fixture(name="frozen_model")
def build_frozen_model(
    dtype: torch.dtype, tensor_parallel_size: int, frozen_components: tuple[str, ...]
) -> DistributedDataParallel:
    """Build the model with ``frozen_components`` frozen, after one backward pass."""
    return build_trained_model(dtype, tensor_parallel_size, frozen_components)


def is_in_frozen_component(name: str, frozen_components: tuple[str, ...]) -> bool:
    """Check whether the parameter ``name`` belongs to one of ``frozen_components``."""
    return name.startswith(tuple(COMPONENT_PREFIXES[component] for component in frozen_components))


def test_frozen_parameters_take_no_gradient(
    frozen_model: DistributedDataParallel, frozen_components: tuple[str, ...]
) -> None:
    """Check that only the parameters of the frozen components lack a gradient buffer."""
    for name, param in frozen_model.module.named_parameters():
        frozen = is_in_frozen_component(name, frozen_components)
        assert param.requires_grad != frozen, name
        assert hasattr(param, "main_grad") != frozen, name


def test_trainable_gradients_match_full_training(
    frozen_model: DistributedDataParallel,
    dtype: torch.dtype,
    tensor_parallel_size: int,
    frozen_components: tuple[str, ...],
) -> None:
    """Check that the trainable parameters get the gradients of training every component.

    With TP=1, a frozen encoder ran other kernels: its bf16 output differed by 2.7e-3 and the
    LLM's bf16 gradients by 1.3e-2 (fp32: 8.4e-8 and 3.4e-7) from those of a trained encoder.
    """
    full_model = build_trained_model(dtype, tensor_parallel_size, ())
    full_gradients = {name: param.main_grad for name, param in full_model.module.named_parameters()}
    errors = {
        name: calc_relative_error(param.main_grad, full_gradients[name])
        for name, param in frozen_model.module.named_parameters()
        if param.requires_grad and full_gradients[name].abs().max() > 0
    }
    largest_error_names = sorted(errors, key=errors.get, reverse=True)[:3]
    logger.info(
        "%s %s: gradient error max %.2e; largest: %s",
        dtype,
        frozen_components,
        max(errors.values()),
        ", ".join(f"{name} {errors[name]:.2e}" for name in largest_error_names),
    )
    assert max(errors.values()) < TOLERANCES[dtype], errors


def test_optimizer_step_keeps_frozen_parameters(
    frozen_model: DistributedDataParallel, dtype: torch.dtype, frozen_components: tuple[str, ...]
) -> None:
    """Check that Megatron's optimizer changes the trainable parameters and no frozen one."""
    optimizer = get_megatron_optimizer(
        OptimizerConfig(lr=1e-2, bf16=dtype == torch.bfloat16, params_dtype=dtype),
        [frozen_model],
        use_gloo_process_groups=False,
    )
    weights = {
        name: param.detach().clone() for name, param in frozen_model.module.named_parameters()
    }
    optimizer.step()
    for name, param in frozen_model.module.named_parameters():
        if is_in_frozen_component(name, frozen_components):
            assert torch.equal(param, weights[name]), name
        elif param.main_grad.abs().max() > 0:
            assert not torch.equal(param, weights[name]), name
