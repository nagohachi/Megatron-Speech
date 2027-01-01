import argparse
import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Self

import torch
from lhotse import CutSet
from moshi.models import LMModel, loaders
from sentencepiece import SentencePieceProcessor

from megatron_speech.data.aligned_streams import (
    AlignedStreams,
    RecordingWindowing,
    StreamDelay,
    StreamDelayer,
    WindowSplitter,
)
from megatron_speech.data.codec_shar import CODEC_FIELD
from megatron_speech.data.multi_stream import TEXT_STREAM_NAME, MultiStreamExampleBuilder
from megatron_speech.data.multi_stream_dataset import WINDOW_FIELD, MultiStreamDataset
from megatron_speech.data.recording_streams import RecordingStreamsReader
from megatron_speech.data.text_stream import TextStreamBuilder
from megatron_speech.data.transcript_tokenizers import JoinedWordTokenizer, SeparateWordTokenizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WindowSums:
    """Base class of the sums over the targets of a window, which are added over the windows."""

    def __add__(self, other: Self) -> Self:
        """Return the sums over the targets of both, field by field."""
        return type(self)(
            *(getattr(self, field.name) + getattr(other, field.name) for field in fields(self))
        )


@dataclass(frozen=True)
class CrossEntropySum(WindowSums):
    """Cross entropies of some target tokens, summed.

    - ``cross_entropy``: sum of the cross entropies, without the weights.
    - ``weighted_cross_entropy``: sum of the cross entropies times the weights of the tokens.
    - ``weight``: sum of the weights.
    - ``num_tokens``: number of tokens.
    """

    cross_entropy: float
    weighted_cross_entropy: float
    weight: float
    num_tokens: int


@dataclass(frozen=True)
class MoshiCrossEntropySums(WindowSums):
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


@dataclass(frozen=True)
class MoshiLosses:
    """Losses of Moshi, as its training code defines them."""

    text_loss: float
    audio_loss: float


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

        non_padding_text_sums = sums.text_end_of_padding + sums.text_words
        if self.average_padding_separately:
            text_loss = sum(
                divide(token_sums.weighted_cross_entropy, token_sums.num_tokens)
                for token_sums in (non_padding_text_sums, sums.text_padding)
            )
        else:
            text_sums = non_padding_text_sums + sums.text_padding
            text_loss = divide(text_sums.weighted_cross_entropy, text_sums.weight)
        audio_sums = sums.first_codebook + sums.other_codebooks
        return MoshiLosses(text_loss, divide(audio_sums.weighted_cross_entropy, audio_sums.weight))


def main(argv: list[str] | None = None) -> None:
    """Measure the losses of a Moshi checkpoint in Kyutai's format on recordings with codec output.

    ``loss.json`` (the losses over all the windows, the mean cross entropy of each kind of target
    and the settings) and ``windows.jsonl`` (the sums of each window) are written to
    ``output_dir``.
    """

    def parse_args() -> argparse.Namespace:
        """Parse ``argv`` and check the directory before the model is loaded."""
        parser = argparse.ArgumentParser(
            description="Measure the text and audio losses of a Moshi checkpoint in Kyutai's "
            "format. The defaults are the settings of Kyutai's moshi-finetune."
        )
        parser.add_argument(
            "checkpoint", help="model.safetensors: a path or hf://<repository>/<file>"
        )
        parser.add_argument(
            "text_tokenizer", help="SentencePiece model: a path or hf://<repository>/<file>"
        )
        parser.add_argument(
            "shar_dir", type=Path, help="directory that megatron_speech.data.codec_shar wrote"
        )
        parser.add_argument("output_dir", type=Path)
        parser.add_argument(
            "--lm-config",
            type=Path,
            help="JSON file of the arguments of LMModel; by default, those of moshiko",
        )
        parser.add_argument("--device", type=torch.device, default="cuda")
        parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")

        loss_group = parser.add_argument_group("loss")
        loss_group.add_argument(
            "--padding-weight", type=float, default=0.5, help="weight of PAD in the text loss"
        )
        loss_group.add_argument(
            "--end-of-padding-weight",
            type=float,
            default=0.5,
            help="weight of EPAD in the text loss",
        )
        loss_group.add_argument(
            "--average-padding-separately",
            action="store_true",
            help="add the mean over PAD and the mean over the other text, as J-Moshi does",
        )
        loss_group.add_argument(
            "--first-codebook-weight",
            type=float,
            default=100.0,
            help="weight of the first codebook in the audio loss",
        )

        window_group = parser.add_argument_group("windows")
        window_group.add_argument("--max-window-frames", type=int, default=1250)
        window_group.add_argument("--min-window-frames", type=int, default=0)
        window_group.add_argument(
            "--split-evenly",
            action="store_true",
            help="split a recording into windows of even lengths, as J-Moshi does",
        )
        window_group.add_argument(
            "--delay-whole-recording",
            action="store_true",
            help="delay a recording and make its text before the split, as J-Moshi does",
        )

        text_stream_group = parser.add_argument_group("text stream")
        text_stream_group.add_argument(
            "--moshi-channel", type=int, choices=[0, 1], default=0, help="channel of Moshi's side"
        )
        text_stream_group.add_argument(
            "--join-words",
            action="store_true",
            help="tokenize the words of a speaker as one text, as J-Moshi does",
        )
        text_stream_group.add_argument(
            "--space-between-words",
            action="store_true",
            help="with --join-words, put a space between the words, for languages such as English",
        )
        text_stream_group.add_argument(
            "--keep-words-without-duration",
            action="store_true",
            help="keep the words that do not end after they start, as J-Moshi does",
        )
        for name in ("keep_and_shift", "divide_by_frame_duration", "fill_first_padding_frame"):
            text_stream_group.add_argument(
                f"--{name.replace('_', '-')}",
                action="store_true",
                help="setting of TextStreamBuilder, which J-Moshi's text needs",
            )
        args = parser.parse_args(argv)
        if args.space_between_words and not args.join_words:
            parser.error("--space-between-words needs --join-words")
        if not any(args.shar_dir.glob("cuts.*.jsonl.gz")):
            parser.error(f"shar_dir has no Shar shards: {args.shar_dir}")
        return args

    args = parse_args()
    logging.basicConfig(level=logging.INFO)

    def load_lm_model() -> LMModel:
        """Load the checkpoint and check that it can read the windows whole."""
        lm_model = loaders.get_moshi_lm(
            loaders.hf_get(args.checkpoint),
            json.loads(args.lm_config.read_text()) if args.lm_config is not None else None,
            device=args.device,
            dtype=getattr(torch, args.dtype),
        )
        # A window gives as many positions as its frames, before the initial frame is added.
        if lm_model.context is not None and args.max_window_frames > lm_model.context:
            raise ValueError(
                f"--max-window-frames {args.max_window_frames} is longer than the context of the "
                f"model, {lm_model.context}"
            )
        return lm_model

    def build_stream_delays(lm_model: LMModel) -> dict[str, StreamDelay]:
        """Build the delay of the text and of each codebook, in the order that the model reads."""
        names = [
            TEXT_STREAM_NAME,
            *(f"moshi_{codebook}" for codebook in range(lm_model.n_q // 2)),
            *(f"user_{codebook}" for codebook in range(lm_model.n_q // 2)),
        ]
        audio_token_id = lm_model.initial_token_id
        initial_values = [lm_model.text_initial_token_id] + [audio_token_id] * lm_model.n_q
        padding_values = [lm_model.text_padding_token_id] + [audio_token_id] * lm_model.n_q
        stream_delays = map(StreamDelay, lm_model.delays, initial_values, padding_values)
        return dict(zip(names, stream_delays, strict=True))

    def build_reader(lm_model: LMModel) -> RecordingStreamsReader:
        """Build the reader of the recordings with the settings of the text stream."""
        tokenizer = SentencePieceProcessor(model_file=str(loaders.hf_get(args.text_tokenizer)))
        return RecordingStreamsReader(
            ["moshi", "user"] if args.moshi_channel == 0 else ["user", "moshi"],
            split_codebooks=True,
            text_channel=args.moshi_channel,
            text_stream_builder=TextStreamBuilder(
                loaders.FRAME_RATE,
                padding_id=lm_model.text_padding_token_id,
                end_of_padding_id=lm_model.end_of_text_padding_id,
                keep_and_shift=args.keep_and_shift,
                divide_by_frame_duration=args.divide_by_frame_duration,
                fill_first_padding_frame=args.fill_first_padding_frame,
            ),
            transcript_tokenizer=(
                JoinedWordTokenizer(tokenizer, args.space_between_words)
                if args.join_words
                else SeparateWordTokenizer(tokenizer)
            ),
            drop_words_without_duration=not args.keep_words_without_duration,
        )

    def build_dataset(
        lm_model: LMModel, stream_delays: dict[str, StreamDelay], predicted_stream_names: list[str]
    ) -> MultiStreamDataset:
        """Build the dataset that reads the windows, with the settings of the windows."""
        return MultiStreamDataset(
            build_reader(lm_model),
            RecordingWindowing(
                WindowSplitter(args.max_window_frames, args.split_evenly, args.min_window_frames),
                # J-Moshi lengthens the recording by the delay; Kyutai keeps the length of a window.
                StreamDelayer(stream_delays, keep_length=not args.delay_whole_recording),
                args.delay_whole_recording,
            ),
            MultiStreamExampleBuilder(
                predicted_stream_names,
                {
                    lm_model.text_padding_token_id: args.padding_weight,
                    lm_model.end_of_text_padding_id: args.end_of_padding_weight,
                },
            ),
            pad_to_multiple=1,
        )

    def measure_windows(
        dataset: MultiStreamDataset, calculator: MoshiLossCalculator
    ) -> list[MoshiCrossEntropySums]:
        """Measure every window, write its sums to ``windows.jsonl`` and return them."""
        cuts = CutSet.from_shar(
            fields={
                "cuts": sorted(args.shar_dir.glob("cuts.*.jsonl.gz")),
                CODEC_FIELD: sorted(args.shar_dir.glob(f"{CODEC_FIELD}.*.tar")),
            }
        )
        window_sums_list = []
        with open(args.output_dir / "windows.jsonl", "w") as windows_file:
            for cut in dataset.split_into_examples(cuts):
                window_sums = calculator.sum_cross_entropies(dataset.read_window(cut))
                window_sums_list.append(window_sums)
                window_result = {
                    "recording_id": cut.recording.id,
                    "frames": cut.custom[WINDOW_FIELD],
                    **asdict(window_sums),
                }
                windows_file.write(json.dumps(window_result, ensure_ascii=False) + "\n")
                logger.info("measured %d windows", len(window_sums_list))
        if not window_sums_list:
            raise ValueError(f"the recordings of {args.shar_dir} have no window")
        return window_sums_list

    def write_summary(
        losses: MoshiLosses, total_sums: MoshiCrossEntropySums, num_windows: int
    ) -> None:
        """Write the losses, the means of each kind of target and the settings to ``loss.json``."""
        sums_by_target = {
            field.name: getattr(total_sums, field.name) for field in fields(total_sums)
        }
        summary = {
            "total_loss": losses.text_loss + losses.audio_loss,
            "text_loss": losses.text_loss,
            "audio_loss": losses.audio_loss,
            "mean_cross_entropies": {
                name: target_sums.cross_entropy / target_sums.num_tokens
                if target_sums.num_tokens
                else None
                for name, target_sums in sums_by_target.items()
            },
            "num_tokens": {
                name: target_sums.num_tokens for name, target_sums in sums_by_target.items()
            },
            "num_windows": num_windows,
            "settings": {
                name: value if isinstance(value, bool | int | float | None) else str(value)
                for name, value in vars(args).items()
            },
        }
        (args.output_dir / "loss.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        )

    lm_model = load_lm_model()
    stream_delays = build_stream_delays(lm_model)
    audio_stream_names = [name for name in stream_delays if name != TEXT_STREAM_NAME]
    dataset = build_dataset(lm_model, stream_delays, audio_stream_names[: lm_model.dep_q])
    calculator = MoshiLossCalculator(
        lm_model,
        dataset.example_builder,
        audio_stream_names,
        args.first_codebook_weight,
        args.average_padding_separately,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    window_sums_list = measure_windows(dataset, calculator)
    total_sums = sum(window_sums_list[1:], start=window_sums_list[0])
    losses = calculator.calc_losses(total_sums)
    write_summary(losses, total_sums, len(window_sums_list))
    logger.info(
        "%s on %s: text loss %.4f, audio loss %.4f",
        args.checkpoint,
        args.shar_dir,
        losses.text_loss,
        losses.audio_loss,
    )


if __name__ == "__main__":
    main()
