from collections.abc import Callable
from dataclasses import dataclass
from typing import TypedDict, Unpack

import torch
from megatron.core.extensions.transformer_engine import TELMHeadColumnParallelLinear
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.models.gpt import GPTModel
from megatron.core.models.mimo import MimoModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import (
    ColumnParallelLinear,
    gather_from_sequence_parallel_region,
)
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.training.models.base import ModelConfig
from megatron.training.models.gpt import GPTModelBuilder, GPTModelConfig, default_layer_spec
from megatron.training.vocab_utils import calculate_padded_vocab_size


@dataclass(kw_only=True)
class SpeechModelConfig(ModelConfig):
    """Base of the configs of the models built around an LLM that Megatron's training loop trains.

    Megatron reads the parallelism, the precision and the vocabulary from a model config. These
    configs take them from the config of their LLM, ``llm_config``.
    """

    llm_config: GPTModelConfig

    @property
    def transformer(self) -> TransformerConfig:
        """Config of the LLM's layers, from which Megatron takes the parallelism and precision."""
        return self.llm_config.transformer

    @property
    def make_vocab_size_divisible_by(self) -> int:
        """Multiple to which Megatron pads the vocabulary when it builds the tokenizer."""
        return self.llm_config.make_vocab_size_divisible_by

    @property
    def vocab_size(self) -> int | None:
        """Vocabulary of the LLM, from which Megatron counts the operations of a training step."""
        return self.llm_config.vocab_size

    @property
    def should_pad_vocab(self) -> bool:
        """Whether the vocabulary is padded to a multiple of ``make_vocab_size_divisible_by``."""
        return self.llm_config.should_pad_vocab

    @property
    def share_embeddings_and_output_weights(self) -> bool:
        """Whether the LLM's output layer uses the weights of its token embeddings."""
        return self.llm_config.share_embeddings_and_output_weights


class SpeechModelBuilder(GPTModelBuilder):
    """Base of the builders that Megatron's training loop makes from a ``SpeechModelConfig``.

    ``GPTModelBuilder.build_distributed_models`` runs the hooks of the config and wraps the model
    that ``build_model`` returns. Of the config, it reads only the fields of every
    ``ModelConfig`` and ``transformer``. Subclasses build the model in ``build_mimo_model``.
    """

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> MimoModel:
        """Build the model, which is whole on every rank whatever pipeline stage is given."""
        model = self.build_mimo_model(pg_collection)
        # The training loop reads the groups from the model; MimoModel does not keep them.
        model.pg_collection = pg_collection
        return model

    def build_mimo_model(self, pg_collection: ProcessGroupCollection) -> MimoModel:
        """Build the model of the config with the process groups of ``pg_collection``."""
        raise NotImplementedError


class OutputProcessorArguments(TypedDict):
    """Arguments besides ``hidden_states`` that ``GPTModel`` passes to its ``output_processor``."""

    output_layer: ColumnParallelLinear | TELMHeadColumnParallelLinear
    output_weight: torch.Tensor | None
    labels: torch.Tensor | None
    loss_mask: torch.Tensor | None
    input_ids: torch.Tensor | None
    position_ids: torch.Tensor | None
    attention_mask: torch.Tensor | None
    decoder_input: torch.Tensor | None
    inference_context: BaseInferenceContext | None
    packed_seq_params: PackedSeqParams | None
    runtime_gather_output: bool | None
    context: None
    compute_language_model_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    scale_logits: Callable[[torch.Tensor], torch.Tensor]
    config: TransformerConfig


class TargetLossLanguageModel(GPTModel):
    """``GPTModel`` that computes the loss only at the target positions of the last layer."""

    def gather_last_layer_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Gather the ``[sequence, batch, hidden]`` output that sequence parallelism splits.

        Without sequence parallelism, return ``hidden_states`` as it is. The backward keeps this
        rank's part of the gradient without summing it over the TP ranks: the computation after
        the gather is the same on every rank, and its tensor parallel layers, such as the output
        layer without sequence parallelism, all-reduce the gradient of their input.
        """
        if not self.config.sequence_parallel:
            return hidden_states
        return gather_from_sequence_parallel_region(
            hidden_states, tensor_parallel_output_grad=False, group=self.pg_collection.tp
        )

    def calc_target_loss(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        loss_mask: torch.Tensor,
        num_output_tokens: int | None = None,
    ) -> torch.Tensor:
        """Calculate the loss ``[batch, sequence]`` at the positions where ``loss_mask`` is not 0.

        The output layer runs only at these positions; the other positions get a loss of 0.

        Parameters
        ----------
        hidden_states
            The whole ``[sequence, batch, hidden]`` output of the last layer, as
            ``gather_last_layer_output`` returns it.
        labels
            Token ids ``[batch, sequence]`` to predict.
        loss_mask
            ``[batch, sequence]``, not 0 at the positions to compute the loss at.
        num_output_tokens
            Number of tokens, from id 0, that the model predicts; the softmax leaves out the
            logits of the ids from this number on, such as Moshi's initial text token, which
            the input embeddings have and the output does not. The labels at the targets
            must be below it; a label from it on gets a loss of about the largest value of the
            dtype, as it is not checked, which would wait for the GPU. None keeps every logit.
        """
        # (sequence, batch) indices of the targets, in the layout of hidden_states. Indexing
        # with a boolean mask instead would run nonzero again for each tensor.
        target_indices = loss_mask.transpose(0, 1).nonzero(as_tuple=True)
        output_weight = (
            self.shared_embedding_or_output_weight()
            if self.share_embeddings_and_output_weights
            else None
        )
        # The hidden states are gathered, so the output layer runs without sequence parallelism
        # and all-reduces the gradient of its input.
        sequence_parallel = self.output_layer.sequence_parallel
        self.output_layer.sequence_parallel = False
        try:
            logits, _ = self.output_layer(
                hidden_states[target_indices].unsqueeze(1), weight=output_weight
            )
        finally:
            self.output_layer.sequence_parallel = sequence_parallel
        # GPTModel passes _scale_logits to its output processor as scale_logits; a caller that
        # runs after forward, such as the model around MultiStreamLanguageModel, has no such
        # argument.
        logits = self._scale_logits(logits)
        if num_output_tokens is not None:
            # logits [targets, 1, vocabulary / TP] hold this rank's part of the vocabulary. The
            # lowest value instead of -inf keeps Megatron's cross entropy free of inf - inf.
            first_token_id = self.pg_collection.tp.rank() * logits.size(-1)
            token_ids = torch.arange(
                first_token_id, first_token_id + logits.size(-1), device=logits.device
            )
            logits = logits.masked_fill(
                token_ids >= num_output_tokens, torch.finfo(logits.dtype).min
            )
        target_labels = labels.transpose(0, 1)[target_indices].unsqueeze(0)
        target_loss = self.compute_language_model_loss(target_labels, logits)
        loss = target_loss.new_zeros(hidden_states.shape[:2])
        return loss.index_put(target_indices, target_loss[0]).transpose(0, 1).contiguous()


class SpeechLanguageModel(TargetLossLanguageModel):
    """``GPTModel`` used as the LLM of the speech LLM."""

    def forward(
        self,
        input_ids: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        decoder_input: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        *,
        loss_mask: torch.Tensor | None = None,
        mtp_input_mask: torch.Tensor | None = None,
        packed_seq_params: PackedSeqParams | None = None,
    ) -> torch.Tensor:
        """Run ``GPTModel.forward`` with the arguments that ``MimoModel`` passes.

        The return value depends on ``labels`` and ``loss_mask``:

        - both given: the loss ``[batch, sequence]`` from ``calc_target_loss``, computed only
          where ``loss_mask`` is set and 0 elsewhere.
        - ``labels`` only: ``GPTModel``'s loss ``[batch, sequence]`` at every position.
        - no ``labels``: ``GPTModel``'s logits ``[batch, sequence, vocabulary]``, split over the TP
          ranks along the vocabulary.
        """

        def calc_target_loss_from_last_layer(
            *, hidden_states: torch.Tensor, **_: Unpack[OutputProcessorArguments]
        ) -> torch.Tensor:
            """Gather the output of the last layer and pass it to ``calc_target_loss``.

            ``GPTModel`` calls this as its ``output_processor``.
            """
            return self.calc_target_loss(
                self.gather_last_layer_output(hidden_states), labels, loss_mask
            )

        return super().forward(
            input_ids,
            position_ids,
            attention_mask,
            decoder_input,
            labels,
            packed_seq_params=packed_seq_params,
            loss_mask=loss_mask,
            mtp_input_mask=mtp_input_mask,
            output_processor=(
                None if labels is None or loss_mask is None else calc_target_loss_from_last_layer
            ),
        )


class MultiStreamLanguageModel(TargetLossLanguageModel):
    """LLM of a model that predicts the text and the audio from the output of the last layer.

    ``forward`` returns this output; the caller computes the text loss with
    ``calc_target_loss`` and the audio loss with its own decoder.
    """

    def forward(
        self,
        input_ids: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        decoder_input: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        *,
        loss_mask: torch.Tensor | None = None,
        mtp_input_mask: torch.Tensor | None = None,
        packed_seq_params: PackedSeqParams | None = None,
    ) -> torch.Tensor:
        """Return the output of the last layer, ``[sequence, batch, hidden]``, after its norm.

        The output is whole on every TP rank, also under sequence parallelism. The arguments are
        those that ``MimoModel`` passes; ``labels`` and ``loss_mask`` must be None.
        """
        if labels is not None or loss_mask is not None:
            raise ValueError(
                "MultiStreamLanguageModel returns the output of the last layer; compute the "
                "text loss from it with calc_target_loss instead of passing labels or loss_mask"
            )

        def return_last_layer_output(
            *, hidden_states: torch.Tensor, **_: Unpack[OutputProcessorArguments]
        ) -> torch.Tensor:
            """Return the gathered last layer output; ``GPTModel`` calls this as its processor."""
            return self.gather_last_layer_output(hidden_states)

        return super().forward(
            input_ids,
            position_ids,
            attention_mask,
            decoder_input,
            packed_seq_params=packed_seq_params,
            mtp_input_mask=mtp_input_mask,
            output_processor=return_last_layer_output,
        )


def build_language_model_spec(
    llm_config: GPTModelConfig,
    language_model_class: type[TargetLossLanguageModel],
    pg_collection: ProcessGroupCollection,
) -> ModuleSpec:
    """Build the spec of the LLM of a ``MimoModel`` from the fields of ``llm_config``.

    The speech LLM takes ``SpeechLanguageModel`` and the multi-stream model
    ``MultiStreamLanguageModel``.
    """
    transformer_config = llm_config.transformer
    vocab_size = llm_config.vocab_size
    if llm_config.should_pad_vocab:
        vocab_size = calculate_padded_vocab_size(
            vocab_size,
            llm_config.make_vocab_size_divisible_by,
            transformer_config.tensor_model_parallel_size,
        )
    return ModuleSpec(
        module=language_model_class,
        params={
            "config": transformer_config,
            "transformer_layer_spec": default_layer_spec(llm_config, vp_stage=None),
            "vocab_size": vocab_size,
            "max_sequence_length": llm_config.seq_length,
            "fp16_lm_cross_entropy": llm_config.fp16_lm_cross_entropy,
            "logit_dtype": llm_config.logit_dtype,
            "parallel_output": llm_config.parallel_output,
            "share_embeddings_and_output_weights": llm_config.share_embeddings_and_output_weights,
            "position_embedding_type": llm_config.position_embedding_type,
            "rotary_percent": llm_config.rotary_percent,
            "rotary_base": llm_config.rotary_base,
            "rope_scaling": llm_config.rope_scaling,
            "rope_scaling_factor": llm_config.rope_scaling_factor,
            "seq_len_interpolation_factor": llm_config.seq_len_interpolation_factor,
            # MimoModel scatters the merged embeddings over the sequence parallel ranks.
            "scatter_embedding_sequence_parallel": False,
            "pg_collection": pg_collection,
        },
    )
