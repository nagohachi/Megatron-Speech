from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
from megatron.core.transformer import TransformerConfig

from megatron_speech.data.multi_stream import TEXT_STREAM_NAME, PackedMultiStreamBatch


@dataclass
class StreamEncoderArgument:
    """Encoder of the modality of a stream, and the argument of the encoder that takes the stream.

    ``MimoModel`` calls each encoder of a modality with keyword arguments, so the forward step
    needs both names to pass the values of the stream to its encoder.
    """

    encoder_name: str
    argument_name: str


class MultiStreamForwardStep:
    """Forward step that Megatron's training loop runs on each micro-batch of the multi-stream LLM.

    The loss of a training step is the mean of the total losses of its micro-batches, as in
    Kyutai's moshi-finetune and J-Moshi's training code, which needs
    ``calculate_per_token_loss=False``.

    The audio decoder of the model takes ``audio_targets``, ``audio_target_masks`` and
    ``audio_present_masks`` of ``PackedMultiStreamBatch`` as keyword arguments, dicts from the
    stream names to the tensors, and ``text_targets``, the ``labels`` at
    ``audio_decoder_token_indices``: Moshi's depth transformer reads the text token that the
    position predicts before the first codebook.
    """

    def __init__(
        self,
        llm_config: TransformerConfig,
        stream_encoder_arguments: dict[str, StreamEncoderArgument],
    ) -> None:
        """Check that the forward step can run with ``llm_config``.

        Parameters
        ----------
        llm_config
            Config of the LLM of the model. Floating-point stream inputs are cast to its
            ``params_dtype``.
        stream_encoder_arguments
            Encoder and argument that take the values of each stream other than the text.
        """
        if llm_config.calculate_per_token_loss:
            raise ValueError(
                "the forward step of the multi-stream model averages the loss over the "
                "micro-batches, not over the target tokens; set "
                "llm_config.calculate_per_token_loss=False (no --calculate-per-token-loss)"
            )
        if TEXT_STREAM_NAME in stream_encoder_arguments:
            raise ValueError(
                f"stream_encoder_arguments has the text stream {TEXT_STREAM_NAME}, which the "
                "LLM's word embeddings take"
            )
        self.params_dtype = llm_config.params_dtype
        self.stream_encoder_arguments = stream_encoder_arguments

    def __call__(
        self, data_iterator: Iterator[PackedMultiStreamBatch], model: torch.nn.Module
    ) -> tuple[
        torch.Tensor, Callable[[torch.Tensor], tuple[torch.Tensor, dict[str, torch.Tensor]]]
    ]:
        """Run the next micro-batch of ``data_iterator`` through ``MultiStreamMimoModel``.

        Returns
        -------
        loss
            Total loss of the micro-batch, a scalar.
        loss_func
            ``report_losses``, which Megatron calls on ``loss``.
        """

        def report_losses(loss: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            """Return ``loss`` and the losses of the micro-batch, as Megatron's loss function.

            Returns
            -------
            loss
                ``loss`` as it is.
            report
                ``[loss, 1]`` of the total, text and audio losses, so that the log shows their
                means over the micro-batches.
            """
            micro_batch_losses = {
                "total loss": loss,
                "text loss": losses.text_loss,
                "audio loss": losses.audio_loss,
            }
            report = {
                name: torch.stack([value.detach().float(), torch.ones((), device=value.device)])
                for name, value in micro_batch_losses.items()
            }
            return loss, report

        batch = next(data_iterator)
        if batch.stream_inputs.keys() != self.stream_encoder_arguments.keys():
            raise ValueError(
                f"the micro-batch has the streams {sorted(batch.stream_inputs)} besides the "
                f"text, but stream_encoder_arguments has {sorted(self.stream_encoder_arguments)}"
            )
        modality_inputs = {}
        for name, values in batch.stream_inputs.items():
            encoder_argument = self.stream_encoder_arguments[name]
            # Encoders take floating-point inputs, such as codec latents, in the LLM's dtype.
            if values.is_floating_point():
                values = values.to(self.params_dtype)
            modality_inputs[name] = {
                encoder_argument.encoder_name: {encoder_argument.argument_name: values.cuda()}
            }
        losses = model(
            input_ids=batch.input_ids.cuda(),
            position_ids=batch.position_ids.cuda(),
            labels=batch.labels.cuda(),
            loss_mask=batch.loss_mask.cuda(),
            modality_inputs=modality_inputs,
            modality_token_indices={
                name: positions.cuda() for name, positions in batch.modality_token_indices.items()
            },
            audio_decoder_token_indices=batch.audio_decoder_token_indices.cuda(),
            audio_decoder_inputs={
                "audio_targets": {
                    name: targets.cuda() for name, targets in batch.audio_targets.items()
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
        return losses.total_loss, report_losses
