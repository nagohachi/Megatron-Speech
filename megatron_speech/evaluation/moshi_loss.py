from dataclasses import dataclass, fields
from typing import Self

import torch
from moshi.models import LMModel

from megatron_speech.data.aligned_streams import AlignedStreams
from megatron_speech.data.multi_stream import TEXT_STREAM_NAME, MultiStreamExampleBuilder


@dataclass(frozen=True)
class CrossEntropySum:
    """Cross entropies of some target tokens, summed so that the sums of windows can be added.

    - ``cross_entropy``: sum of the cross entropies, without the weights.
    - ``weighted_cross_entropy``: sum of the cross entropies times the weights of the tokens.
    - ``weight``: sum of the weights.
    - ``num_tokens``: number of tokens.
    """

    cross_entropy: float
    weighted_cross_entropy: float
    weight: float
    num_tokens: int

    def __add__(self, other: Self) -> Self:
        """Return the sum over the tokens of both."""
        return type(self)(
            *(getattr(self, field.name) + getattr(other, field.name) for field in fields(self))
        )


@dataclass(frozen=True)
class MoshiCrossEntropySums:
    """Cross entropies of Moshi's targets in one window or more, by the kind of the target.

    - ``text_padding``: PAD, the text token of the frames without a word.
    - ``text_end_of_padding``: EPAD, the text token of the frame before a word.
    - ``text_words``: the other text tokens.
    - ``first_codebook``: first codebook of the audio of the model's speaker.
    - ``other_codebooks``: its other codebooks.
    """

    text_padding: CrossEntropySum
    text_end_of_padding: CrossEntropySum
    text_words: CrossEntropySum
    first_codebook: CrossEntropySum
    other_codebooks: CrossEntropySum

    def __add__(self, other: Self) -> Self:
        """Return the sums over the targets of both, such as those of two windows."""
        return type(self)(
            *(getattr(self, field.name) + getattr(other, field.name) for field in fields(self))
        )


@dataclass(frozen=True)
class MoshiLosses:
    """Losses of Moshi, as its training code defines them."""

    text_loss: float
    audio_loss: float

    @property
    def total_loss(self) -> float:
        """Sum of the text loss and the audio loss."""
        return self.text_loss + self.audio_loss


@dataclass
class MoshiLossCalculator:
    """Calculator of the losses of a Moshi model of the ``moshi`` package, for evaluation.

    ``sum_cross_entropies`` runs the model on one window, and ``calc_losses`` turns the sums of
    one window, or of all the windows of the evaluation data, into the losses.

    - ``lm_model``: the model, such as moshiko or J-Moshi.
    - ``example_builder``: builder of the training examples, which gives the weight of each text
      token. Its ``audio_decoder_stream_names`` are the codebooks that ``lm_model`` predicts.
    - ``audio_stream_names``: streams of the codebooks that ``lm_model`` reads, in its order:
      those of the model's speaker, then those of the user.
    - ``first_codebook_weight``: weight of the first codebook in the audio loss, such as 100.
      The other codebooks have a weight of 1.
    - ``average_padding_separately``: with False, the text loss is the weighted mean over all
      the text tokens, as in Kyutai's moshi-finetune. With True, it is the sum of two means, one
      over the PAD tokens and one over the other tokens, each of the weighted cross entropies
      divided by the number of tokens, as in J-Moshi's training code.
    """

    lm_model: LMModel
    example_builder: MultiStreamExampleBuilder
    audio_stream_names: list[str]
    first_codebook_weight: float
    average_padding_separately: bool

    def __post_init__(self) -> None:
        """Check that the streams are the codebooks of ``lm_model``, and the weight."""
        if len(self.audio_stream_names) != self.lm_model.n_q:
            raise ValueError(
                f"audio_stream_names must name the {self.lm_model.n_q} codebooks that the model "
                f"reads, got {self.audio_stream_names}"
            )
        predicted_stream_names = self.audio_stream_names[: self.lm_model.dep_q]
        if self.example_builder.audio_decoder_stream_names != predicted_stream_names:
            raise ValueError(
                "example_builder.audio_decoder_stream_names must be the codebooks that the model "
                f"predicts, {predicted_stream_names}, got "
                f"{self.example_builder.audio_decoder_stream_names}"
            )
        if self.first_codebook_weight < 0:
            raise ValueError(
                f"first_codebook_weight must not be negative, got {self.first_codebook_weight}"
            )

    @torch.no_grad()
    def sum_cross_entropies(self, window: AlignedStreams) -> MoshiCrossEntropySums:
        """Run the model on ``window`` and sum the cross entropies of its targets.

        Parameters
        ----------
        window
            Window of a recording, delayed and with the initial frame, as
            ``RecordingWindowing.take_window`` returns it.

        Returns
        -------
        MoshiCrossEntropySums
            Sums over the targets of the window.
        """
        example = self.example_builder.build(window)
        streams = [window.streams[name] for name in [TEXT_STREAM_NAME, *self.audio_stream_names]]
        # [1, stream, frame], with the id that LMModel reads as no input where a stream is absent.
        codes = torch.stack(
            [
                stream.values.where(stream.present_frame_mask, self.lm_model.zero_token_id)
                for stream in streams
            ]
        )[None].to(self.lm_model.device)
        target_masks = torch.stack(
            [stream.present_frame_mask & stream.target_frame_mask for stream in streams]
        )[:, 1:].to(self.lm_model.device)
        # LMModel.forward would delay the window again.
        hidden_states, text_logits = self.lm_model.forward_text(codes[:, :, :-1])
        audio_logits = self.lm_model.forward_depformer_training(codes[:, :, 1:], hidden_states)
        targets = codes[0, :, 1:]
        text_weights = example.loss_mask.to(self.lm_model.device).double()

        def sum_targets(
            logits: torch.Tensor, stream_targets: torch.Tensor, weights: torch.Tensor
        ) -> CrossEntropySum:
            """Sum the cross entropies of ``[num_tokens]`` targets with ``weights``."""
            cross_entropies = torch.nn.functional.cross_entropy(
                logits.float(), stream_targets, reduction="none"
            ).double()
            return CrossEntropySum(
                cross_entropy=cross_entropies.sum().item(),
                weighted_cross_entropy=(cross_entropies * weights).sum().item(),
                weight=weights.sum().item(),
                num_tokens=len(stream_targets),
            )

        def sum_text(mask: torch.Tensor) -> CrossEntropySum:
            """Sum the cross entropies of the text targets in ``mask``."""
            return sum_targets(text_logits[0, 0, mask], targets[0, mask], text_weights[mask])

        def sum_codebooks(codebooks: slice, weight: float) -> CrossEntropySum:
            """Sum the cross entropies of the targets of ``codebooks``, each with ``weight``."""
            mask = target_masks[1 : self.lm_model.dep_q + 1][codebooks]
            codebook_targets = targets[1 : self.lm_model.dep_q + 1][codebooks][mask]
            weights = torch.full_like(codebook_targets, weight, dtype=torch.float64)
            return sum_targets(audio_logits[0, codebooks][mask], codebook_targets, weights)

        padding_target_mask = targets[0] == self.lm_model.text_padding_token_id
        end_of_padding_target_mask = targets[0] == self.lm_model.end_of_text_padding_id
        return MoshiCrossEntropySums(
            text_padding=sum_text(target_masks[0] & padding_target_mask),
            text_end_of_padding=sum_text(target_masks[0] & end_of_padding_target_mask),
            text_words=sum_text(
                target_masks[0] & ~padding_target_mask & ~end_of_padding_target_mask
            ),
            first_codebook=sum_codebooks(slice(0, 1), self.first_codebook_weight),
            other_codebooks=sum_codebooks(slice(1, None), 1.0),
        )

    def calc_losses(self, sums: MoshiCrossEntropySums) -> MoshiLosses:
        """Calculate the losses over the targets of ``sums``; the mean of no target is 0."""

        def divide(numerator: float, denominator: float) -> float:
            """Divide, with 0 where there is no target."""
            return numerator / denominator if denominator > 0 else 0.0

        text_without_padding = sums.text_end_of_padding + sums.text_words
        if self.average_padding_separately:
            text_loss = sum(
                divide(tokens.weighted_cross_entropy, tokens.num_tokens)
                for tokens in (text_without_padding, sums.text_padding)
            )
        else:
            text = text_without_padding + sums.text_padding
            text_loss = divide(text.weighted_cross_entropy, text.weight)
        audio = sums.first_codebook + sums.other_codebooks
        return MoshiLosses(text_loss, divide(audio.weighted_cross_entropy, audio.weight))
