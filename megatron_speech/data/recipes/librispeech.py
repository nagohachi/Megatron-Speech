from pathlib import Path

from lhotse import CutSet
from lhotse.recipes import prepare_librispeech
from whisper_normalizer.english import EnglishTextNormalizer

from megatron_speech.data.recipes.base import CorpusRecipe


class LibriSpeechRecipe(CorpusRecipe):
    """LibriSpeech, read with lhotse's LibriSpeech recipe."""

    def __init__(self) -> None:
        """Build the normalizer of the scoring, with only the rules that Whisper has."""
        self.scoring_normalizer = EnglishTextNormalizer(compat="whisper")

    def build_cuts(self, corpus_dir: Path, parts: list[str], num_jobs: int) -> dict[str, CutSet]:
        """Build one cut per utterance of each of ``parts`` of LibriSpeech, by part.

        In ``corpus_dir``, the parts are laid out as OpenSLR distributes them, such as
        ``train-clean-100`` and ``dev-clean``. The audio files are read in ``num_jobs`` threads.
        """
        manifests = prepare_librispeech(corpus_dir, dataset_parts=parts, num_jobs=num_jobs)
        # From lhotse 2.0 on, each part also has "cuts", which from_manifests does not take.
        return {
            part: CutSet.from_manifests(
                recordings=manifests[part]["recordings"],
                supervisions=manifests[part]["supervisions"],
            )
            for part in parts
        }

    def normalize_transcript(self, transcript: str) -> str:
        """Return ``transcript`` in lowercase; the transcripts of LibriSpeech are in capitals."""
        return transcript.lower()

    def normalize_for_scoring(self, transcript: str) -> str:
        """Return ``transcript`` normalized as Whisper's evaluation normalizes English.

        Case, punctuation, fillers such as ``um``, British spellings, contractions and the ways
        to write a number are unified.
        """
        return self.scoring_normalizer(transcript)
