import logging
import re
from dataclasses import dataclass, replace

import pytest
import torch
from megatron.core import parallel_state
from megatron.core.distributed import (
    DistributedDataParallel,
    DistributedDataParallelConfig,
    finalize_model_grads,
)
from megatron.core.enums import ModelType
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.spec_utils import ModuleSpec

from megatron_speech.data.aligned_streams import AlignedStreams, FrameStream
from megatron_speech.data.multi_stream import (
    TEXT_STREAM_NAME,
    MultiStreamExample,
    MultiStreamExampleBuilder,
    PackedMultiStreamBatch,
)
from megatron_speech.models.language_model import MultiStreamLanguageModel
from megatron_speech.models.multi_stream import MultiStreamLosses, MultiStreamMimoModel
from megatron_speech.training.multi_stream_step import (
    MultiStreamForwardStep,
    StreamEncoderArgument,
)
from tests.numerical_error import TOLERANCES, WITH_DTYPES, calc_relative_error
from tests.small_multi_stream_config import (
    ENCODER_NAME,
    HIDDEN_SIZE,
    STREAM_INPUT_SIZE,
    VOCAB_SIZE,
    build_small_llm_config,
    build_small_mimo_config,
)

logger = logging.getLogger(__name__)

# The audio of the model's speaker, which the audio decoder predicts, and the audio of the
# user, which the model only reads.
AUDIO_DECODER_STREAM_NAME = "model_audio"
INPUT_STREAM_NAME = "user_audio"
STREAM_NAMES = [AUDIO_DECODER_STREAM_NAME, INPUT_STREAM_NAME]
STREAM_ENCODER_ARGUMENTS = dict.fromkeys(
    STREAM_NAMES, StreamEncoderArgument(encoder_name=ENCODER_NAME, argument_name="hidden_states")
)
PAD_TOKEN_ID = 3
BUILDER = MultiStreamExampleBuilder([AUDIO_DECODER_STREAM_NAME], {PAD_TOKEN_ID: 0.5})
# Micro-batches that each data parallel rank runs in one training step.
NUM_MICROBATCHES = 2
# Weights of the two losses in the total loss, different so that swapping them changes it.
TEXT_LOSS_WEIGHT = 0.5
AUDIO_LOSS_WEIGHT = 2.0


class MaskedLinearAudioDecoder(torch.nn.Module):
    """Audio decoder for the tests: a linear layer and the squared error at the audio targets."""

    def __init__(self, params_dtype: torch.dtype) -> None:
        """Build the linear layer from the LLM's hidden size to the values of the stream."""
        super().__init__()
        self.linear = torch.nn.Linear(
            HIDDEN_SIZE, STREAM_INPUT_SIZE, device="cuda", dtype=params_dtype
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_targets: dict[str, torch.Tensor],
        audio_target_masks: dict[str, torch.Tensor],
        audio_present_masks: dict[str, torch.Tensor],
        text_targets: torch.Tensor,
    ) -> torch.Tensor:
        """Return the mean squared error at the targets of the stream, or 0 without targets.

        The present masks and the text targets are not read;
        ``test_passes_text_targets_and_present_masks`` checks them.
        """
        target_mask = audio_target_masks[AUDIO_DECODER_STREAM_NAME]
        predicted_values = self.linear(hidden_states).float()[target_mask]
        errors = predicted_values - audio_targets[AUDIO_DECODER_STREAM_NAME][target_mask]
        return errors.square().sum() / max(errors.numel(), 1)


@dataclass
class TrainingStepOutputs:
    """Losses and gradients of a training step, compared in the tests with those of the reference.

    The losses are the means over the micro-batches of the step, keyed by the names in Megatron's
    log. The gradients are keyed by the names of the parameters.
    """

    losses: dict[str, torch.Tensor]
    gradients: dict[str, torch.Tensor]


def build_llm_config(dtype: torch.dtype, tensor_parallel_size: int) -> TransformerConfig:
    """Build the small LLM config with the loss averaged over the micro-batches."""
    return replace(
        build_small_llm_config(dtype, tensor_parallel_size, sequence_parallel=False),
        finalize_model_grads_func=finalize_model_grads,
    )


def build_multi_stream_model(llm_config: TransformerConfig) -> MultiStreamMimoModel:
    """Build the multi-stream model with a projector per stream and ``MaskedLinearAudioDecoder``."""
    return MultiStreamMimoModel(
        build_small_mimo_config(llm_config, MultiStreamLanguageModel, "thd", STREAM_NAMES),
        ModuleSpec(
            module=MaskedLinearAudioDecoder, params={"params_dtype": llm_config.params_dtype}
        ),
        TEXT_LOSS_WEIGHT,
        AUDIO_LOSS_WEIGHT,
        tp_group=parallel_state.get_tensor_model_parallel_group(),
    )


@pytest.fixture(name="model")
def build_model(dtype: torch.dtype, data_parallel_size: int) -> DistributedDataParallel:
    """Build the model with random weights, the same on every rank, in Megatron's DDP."""
    torch.manual_seed(0)
    model_parallel_cuda_manual_seed(0)
    llm_config = build_llm_config(dtype, parallel_state.get_tensor_model_parallel_world_size())
    model = build_multi_stream_model(llm_config)
    # Megatron's schedule reads the model type, which pretrain() sets on the model.
    model.model_type = ModelType.encoder_or_decoder
    # As in training, the gradients are accumulated in fp32.
    return DistributedDataParallel(
        llm_config, DistributedDataParallelConfig(grad_reduce_in_fp32=True), model
    )


@pytest.fixture(name="microbatch_examples")
def build_microbatch_examples(data_parallel_size: int) -> list[list[MultiStreamExample]]:
    """Build the windows of the micro-batches of all DP ranks, the same on every rank.

    The micro-batches hold 1 to 3 windows of 4 to 12 frames, so that their numbers of targets
    differ. A stream is absent at about a fifth of the frames, and a frame is no target at about
    a fifth. The last micro-batch has no targets.
    """

    def build_frame_mask(num_frames: int) -> torch.Tensor:
        """Build a mask of ``num_frames`` frames that is True at about four fifths of them."""
        return torch.rand(num_frames, generator=generator) < 0.8

    def build_window() -> AlignedStreams:
        """Build a window of random text tokens, about a third PAD, and random audio values."""
        num_frames = int(torch.randint(4, 13, (), generator=generator))
        words = torch.randint(PAD_TOKEN_ID + 1, VOCAB_SIZE, (num_frames,), generator=generator)
        text = torch.where(torch.rand(num_frames, generator=generator) < 1 / 3, PAD_TOKEN_ID, words)
        streams = {
            TEXT_STREAM_NAME: FrameStream(
                text, torch.ones(num_frames, dtype=torch.bool), build_frame_mask(num_frames)
            )
        }
        for name in STREAM_NAMES:
            streams[name] = FrameStream(
                torch.randn(num_frames, STREAM_INPUT_SIZE, generator=generator),
                build_frame_mask(num_frames),
                build_frame_mask(num_frames),
            )
        return AlignedStreams(streams)

    generator = torch.Generator().manual_seed(1)
    microbatch_windows = [
        [build_window() for _ in range(int(torch.randint(1, 4, (), generator=generator)))]
        for _ in range(data_parallel_size * NUM_MICROBATCHES)
    ]
    for window in microbatch_windows[-1]:
        for stream in window.streams.values():
            stream.target_frame_mask.zero_()
    return [[BUILDER.build(window) for window in windows] for windows in microbatch_windows]


@pytest.fixture(name="model_outputs")
def backpropagate_microbatches(
    model: DistributedDataParallel, microbatch_examples: list[list[MultiStreamExample]]
) -> TrainingStepOutputs:
    """Run the micro-batches of this DP rank through Megatron's schedule with the forward step.

    The forward step is built from the LLM config of ``model``, so that it casts the stream inputs
    to the dtype of ``model``. The losses are computed from the reports of the micro-batches of
    all DP ranks, as Megatron's log computes them.
    """
    rank = parallel_state.get_data_parallel_rank()
    batches = [
        PackedMultiStreamBatch.build(examples, pad_to_multiple=1)
        for examples in microbatch_examples[rank * NUM_MICROBATCHES : (rank + 1) * NUM_MICROBATCHES]
    ]
    reports = get_forward_backward_func()(
        forward_step_func=MultiStreamForwardStep(model.config, STREAM_ENCODER_ARGUMENTS),
        data_iterator=iter(batches),
        model=[model],
        num_microbatches=NUM_MICROBATCHES,
        seq_length=0,
        micro_batch_size=1,
    )
    losses = {}
    for name in reports[0]:
        summed_report = torch.stack([report[name] for report in reports]).sum(dim=0)
        torch.distributed.all_reduce(summed_report, group=parallel_state.get_data_parallel_group())
        losses[name] = summed_report[0] / summed_report[1]
    # Megatron's DDP accumulates the gradients in main_grad.
    return TrainingStepOutputs(
        losses=losses,
        gradients={name: param.main_grad for name, param in model.module.named_parameters()},
    )


@pytest.fixture(name="reference_outputs")
def run_microbatches_on_one_rank(
    model: DistributedDataParallel, microbatch_examples: list[list[MultiStreamExample]]
) -> TrainingStepOutputs:
    """Run the micro-batches of all DP ranks one by one on this rank alone, in fp32.

    The micro-batches run through an fp32 copy of ``model``. The losses are the means of the
    losses of the micro-batches of all DP ranks, and the gradients are those of their mean total
    loss, which the tests compare with the gradients that DDP averages over the ranks.
    """

    def run_reference_model(batch: PackedMultiStreamBatch) -> MultiStreamLosses:
        """Run ``batch`` through ``reference_model``, each stream as its projector's input."""
        return reference_model(
            input_ids=batch.input_ids.cuda(),
            position_ids=batch.position_ids.cuda(),
            labels=batch.labels.cuda(),
            loss_mask=batch.loss_mask.cuda(),
            modality_inputs={
                name: {ENCODER_NAME: {"hidden_states": values.cuda()}}
                for name, values in batch.stream_inputs.items()
            },
            modality_token_indices={
                name: positions.cuda() for name, positions in batch.modality_token_indices.items()
            },
            audio_decoder_token_indices=batch.audio_decoder_token_indices.cuda(),
            audio_decoder_inputs={
                "audio_targets": {
                    name: values.cuda() for name, values in batch.audio_targets.items()
                },
                "audio_target_masks": {
                    name: masks.cuda() for name, masks in batch.audio_target_masks.items()
                },
                "audio_present_masks": {
                    name: masks.cuda() for name, masks in batch.audio_present_masks.items()
                },
                "text_targets": batch.labels[0, batch.audio_decoder_token_indices].cuda(),
            },
            cu_seqlens=batch.cu_seqlens.cuda(),
            max_seqlen=batch.max_seqlen,
        )

    reference_model = build_multi_stream_model(
        build_llm_config(torch.float32, parallel_state.get_tensor_model_parallel_world_size())
    )
    model_parameters = dict(model.module.named_parameters())
    with torch.no_grad():
        for name, param in reference_model.named_parameters():
            param.copy_(model_parameters[name])
    microbatch_losses = [
        run_reference_model(PackedMultiStreamBatch.build(examples, pad_to_multiple=1))
        for examples in microbatch_examples
    ]
    mean_losses = {
        "total loss": torch.stack([losses.total_loss for losses in microbatch_losses]).mean(),
        "text loss": torch.stack([losses.text_loss for losses in microbatch_losses]).mean(),
        "audio loss": torch.stack([losses.audio_loss for losses in microbatch_losses]).mean(),
    }
    mean_losses["total loss"].backward()
    return TrainingStepOutputs(
        losses={name: loss.detach() for name, loss in mean_losses.items()},
        gradients={name: param.grad for name, param in reference_model.named_parameters()},
    )


@pytest.mark.gpu
@WITH_DTYPES
def test_losses_match_mean_of_microbatches(
    model_outputs: TrainingStepOutputs,
    reference_outputs: TrainingStepOutputs,
    dtype: torch.dtype,
    data_parallel_size: int,
) -> None:
    """Check that the logged losses are the means over the micro-batches of all ranks."""
    errors = {
        name: calc_relative_error(loss, reference_outputs.losses[name])
        for name, loss in model_outputs.losses.items()
    }
    logger.info(
        "%s, TP=%d, DP=%d: loss relative errors %s",
        dtype,
        parallel_state.get_tensor_model_parallel_world_size(),
        data_parallel_size,
        ", ".join(f"{name} {error:.2e}" for name, error in errors.items()),
    )
    assert model_outputs.losses.keys() == reference_outputs.losses.keys()
    assert max(errors.values()) < TOLERANCES[dtype], errors


@pytest.mark.gpu
@WITH_DTYPES
def test_gradients_match_mean_of_microbatches(
    model_outputs: TrainingStepOutputs,
    reference_outputs: TrainingStepOutputs,
    dtype: torch.dtype,
    data_parallel_size: int,
) -> None:
    """Check that the gradients are those of the mean total loss of the micro-batches."""
    errors = {
        name: calc_relative_error(gradient, reference_outputs.gradients[name])
        for name, gradient in model_outputs.gradients.items()
    }
    logger.info(
        "%s, TP=%d, DP=%d: largest gradient relative error %.2e (%s)",
        dtype,
        parallel_state.get_tensor_model_parallel_world_size(),
        data_parallel_size,
        max(errors.values()),
        max(errors, key=errors.get),
    )
    assert max(errors.values()) < TOLERANCES[dtype], errors


def test_rejects_loss_averaged_per_token() -> None:
    """Check that a config with ``calculate_per_token_loss`` raises ValueError."""
    llm_config = replace(build_llm_config(torch.float32, 1), calculate_per_token_loss=True)
    with pytest.raises(ValueError, match="calculate_per_token_loss=False"):
        MultiStreamForwardStep(llm_config, STREAM_ENCODER_ARGUMENTS)


def test_rejects_encoder_of_text() -> None:
    """Check that an encoder argument for the text stream raises ValueError."""
    stream_encoder_arguments = {
        **STREAM_ENCODER_ARGUMENTS,
        TEXT_STREAM_NAME: STREAM_ENCODER_ARGUMENTS[INPUT_STREAM_NAME],
    }
    with pytest.raises(ValueError, match=f"has the text stream {TEXT_STREAM_NAME}"):
        MultiStreamForwardStep(build_llm_config(torch.float32, 1), stream_encoder_arguments)


def test_rejects_micro_batch_of_other_streams() -> None:
    """Check that a micro-batch whose streams have no encoder arguments raises ValueError."""
    forward_step = MultiStreamForwardStep(
        build_llm_config(torch.float32, 1),
        {AUDIO_DECODER_STREAM_NAME: STREAM_ENCODER_ARGUMENTS[AUDIO_DECODER_STREAM_NAME]},
    )
    num_frames = 4
    all_frames = torch.ones(num_frames, dtype=torch.bool)
    stream_values = {TEXT_STREAM_NAME: torch.arange(num_frames)} | {
        name: torch.zeros(num_frames, STREAM_INPUT_SIZE) for name in STREAM_NAMES
    }
    window = AlignedStreams(
        {
            name: FrameStream(values, all_frames, all_frames)
            for name, values in stream_values.items()
        }
    )
    batch = PackedMultiStreamBatch.build([BUILDER.build(window)], pad_to_multiple=1)
    with pytest.raises(ValueError, match=re.escape(f"{sorted(STREAM_NAMES)} besides the text")):
        forward_step(iter([batch]), torch.nn.Identity())


@pytest.mark.gpu
def test_passes_text_targets_and_present_masks(
    microbatch_examples: list[list[MultiStreamExample]],
) -> None:
    """Check that the audio decoder gets the text targets and the present masks of its positions.

    The text targets are the labels at the positions of the audio decoder, window after window.
    """

    def record_model_arguments(
        **arguments: torch.Tensor | dict[str, torch.Tensor | dict[str, torch.Tensor]],
    ) -> MultiStreamLosses:
        """Keep the audio decoder inputs that the forward step passes, and return zero losses."""
        audio_decoder_inputs.update(arguments["audio_decoder_inputs"])
        zero = torch.zeros((), device="cuda")
        return MultiStreamLosses(text_loss=zero, audio_loss=zero, total_loss=zero)

    audio_decoder_inputs = {}
    examples = microbatch_examples[0]
    forward_step = MultiStreamForwardStep(
        build_llm_config(torch.float32, 1), STREAM_ENCODER_ARGUMENTS
    )
    forward_step(
        iter([PackedMultiStreamBatch.build(examples, pad_to_multiple=1)]), record_model_arguments
    )
    expected_text_targets = torch.cat(
        [example.labels[example.audio_decoder_positions] for example in examples]
    )
    assert torch.equal(audio_decoder_inputs["text_targets"].cpu(), expected_text_targets)
    present_masks = audio_decoder_inputs["audio_present_masks"]
    assert present_masks.keys() == {AUDIO_DECODER_STREAM_NAME}
    expected_present_mask = torch.cat(
        [example.audio_present_masks[AUDIO_DECODER_STREAM_NAME] for example in examples]
    )
    assert torch.equal(present_masks[AUDIO_DECODER_STREAM_NAME].cpu(), expected_present_mask)
