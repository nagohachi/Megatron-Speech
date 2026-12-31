import argparse
import json
import logging
import time
from pathlib import Path

import jiwer
import torch
from lhotse import CutSet
from lhotse.dataset import DynamicCutSampler
from peft import PeftModel
from peft.utils import CONFIG_NAME
from transformers import BatchFeature, Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor

from megatron_speech.data.dataset import read_transcript
from megatron_speech.data.recipes import RECIPES

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Transcribe the utterances of a Shar directory with a Qwen3-ASR model and measure its errors.

    ``wer.json`` (the WER, the CER and the counts behind them) and ``utterances.jsonl`` (the
    reference and the hypothesis of each utterance) are written to ``output_dir``.
    """

    def parse_args() -> argparse.Namespace:
        """Parse ``argv`` and check the directories before the model is loaded."""
        parser = argparse.ArgumentParser(
            description="Measure the word and character error rates of a Qwen3-ASR model in the "
            "Hugging Face format. The dtype and the generation config are those of the checkpoint."
        )
        parser.add_argument("recipe", choices=sorted(RECIPES), help="name of the corpus recipe")
        parser.add_argument("model", help="Hugging Face model id or checkpoint directory")
        parser.add_argument("shar_dir", type=Path, help="directory of the lhotse Shar shards")
        parser.add_argument("output_dir", type=Path)
        parser.add_argument(
            "--adapter",
            type=Path,
            help="directory of a PEFT adapter that was trained from the model",
        )
        parser.add_argument(
            "--language",
            help="language that is forced, such as English; by default, the model detects it",
        )
        parser.add_argument(
            "--max-batch-duration",
            type=float,
            default=400.0,
            help="limit of the seconds of audio in a batch, counted with the padding",
        )
        args = parser.parse_args(argv)
        if args.max_batch_duration <= 0:
            parser.error(f"--max-batch-duration must be positive, got {args.max_batch_duration}")
        if not any(args.shar_dir.glob("cuts.*.jsonl.gz")):
            parser.error(f"shar_dir has no Shar shards: {args.shar_dir}")
        if args.adapter is not None and not (args.adapter / CONFIG_NAME).is_file():
            parser.error(f"--adapter has no {CONFIG_NAME}: {args.adapter}")
        return args

    args = parse_args()
    logging.basicConfig(level=logging.INFO)

    normalize = RECIPES[args.recipe]().normalize_for_scoring
    processor = Qwen3ASRProcessor.from_pretrained(args.model)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(args.model, dtype="auto")
    if args.adapter is not None:
        # By default, PEFT computes a bf16 adapter in fp32, unlike the training.
        model = PeftModel.from_pretrained(model, args.adapter, autocast_adapter_dtype=False)
    model.cuda().eval()

    @torch.inference_mode()
    def transcribe(cuts: CutSet) -> list[str]:
        """Return the transcript that the model writes for each of ``cuts``, in one batch."""
        sampling_rate = processor.feature_extractor.sampling_rate
        # The features are extracted from one utterance at a time and padded with zeros, as in
        # training. If the processor pads the waveforms, the end of an utterance changes with
        # the longest one in its batch.
        requests = [
            processor.apply_transcription_request(
                cut.resample(sampling_rate).load_audio()[0], language=args.language
            )
            for cut in cuts
        ]
        text_inputs = processor.tokenizer.pad(
            [{"input_ids": request["input_ids"][0]} for request in requests],
            padding_side="left",
            return_tensors="pt",
        )
        input_features, input_features_mask = (
            torch.nn.utils.rnn.pad_sequence(
                [request[name][0].movedim(-1, 0) for request in requests], batch_first=True
            )
            for name in ("input_features", "input_features_mask")
        )
        inputs = BatchFeature(
            {
                **text_inputs,
                "input_features": input_features.transpose(1, 2),
                "input_features_mask": input_features_mask,
            }
        ).to(model.device, dtype=model.dtype)
        output_ids = model.generate(**inputs)
        return processor.decode(
            output_ids[:, inputs["input_ids"].shape[1] :], return_format="transcription_only"
        )

    def calc_summary() -> dict[str, float]:
        """Count the errors of all ``utterances`` and divide them by the reference lengths."""
        references = [utterance["normalized_reference"] for utterance in utterances]
        hypotheses = [utterance["normalized_hypothesis"] for utterance in utterances]
        word_errors = jiwer.process_words(references, hypotheses)
        character_errors = jiwer.process_characters(references, hypotheses)
        return {
            "wer": word_errors.wer,
            "num_substitutions": word_errors.substitutions,
            "num_deletions": word_errors.deletions,
            "num_insertions": word_errors.insertions,
            "num_reference_words": sum(len(words) for words in word_errors.references),
            "cer": character_errors.cer,
            "num_character_substitutions": character_errors.substitutions,
            "num_character_deletions": character_errors.deletions,
            "num_character_insertions": character_errors.insertions,
            "num_reference_characters": sum(map(len, character_errors.references)),
            "num_utterances": len(utterances),
            "audio_seconds": sum(cut.duration for cut in cuts),
            "transcription_seconds": transcription_seconds,
        }

    def write_results() -> None:
        """Write ``summary`` and ``utterances`` to the output directory."""
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "wer.json").write_text(json.dumps(summary, indent=2) + "\n")
        with open(args.output_dir / "utterances.jsonl", "w") as utterances_file:
            for utterance in utterances:
                utterances_file.write(json.dumps(utterance, ensure_ascii=False) + "\n")

    # Sorted by duration, the utterances of a batch have little padding.
    cuts = CutSet.from_shar(in_dir=args.shar_dir).to_eager().sort_by_duration()
    utterances = []
    start_time = time.perf_counter()
    for batch_cuts in DynamicCutSampler(cuts, max_duration=args.max_batch_duration):
        for cut, hypothesis in zip(batch_cuts, transcribe(batch_cuts), strict=True):
            reference = read_transcript(cut)
            utterances.append(
                {
                    "id": cut.supervisions[0].id,
                    "reference": reference,
                    "hypothesis": hypothesis,
                    "normalized_reference": normalize(reference),
                    "normalized_hypothesis": normalize(hypothesis),
                }
            )
        logger.info("transcribed %d of %d utterances", len(utterances), len(cuts))
    transcription_seconds = time.perf_counter() - start_time

    summary = calc_summary()
    write_results()
    model_description = args.model
    if args.adapter is not None:
        model_description += f" with the adapter {args.adapter}"
    logger.info(
        "%s on %s: WER %.2f%%, CER %.2f%%",
        model_description,
        args.shar_dir,
        100 * summary["wer"],
        100 * summary["cer"],
    )


if __name__ == "__main__":
    # The features are small tensors, one utterance each; more threads only wait for one another.
    torch.set_num_threads(1)
    main()
