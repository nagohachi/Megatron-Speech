import re
import unicodedata
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

from lhotse import CutSet, Recording, RecordingSet, SupervisionSegment, SupervisionSet
from lhotse.cut import Cut

from megatron_speech.data.recipes.base import CorpusRecipe

# The talks of the evaluation sets, as Kaldi's and ESPnet's recipes divide CSJ.
EVAL_TALKS = {
    "eval1": [
        "A01M0097",
        "A01M0110",
        "A01M0137",
        "A03M0106",
        "A03M0112",
        "A03M0156",
        "A04M0051",
        "A04M0121",
        "A04M0123",
        "A05M0011",
    ],
    "eval2": [
        "A01F0001",
        "A01F0034",
        "A01F0063",
        "A01M0056",
        "A01M0141",
        "A02M0012",
        "A03F0072",
        "A03M0016",
        "A06F0135",
        "A06M0064",
    ],
    "eval3": [
        "S00F0019",
        "S00F0066",
        "S00F0148",
        "S00F0152",
        "S00M0008",
        "S00M0070",
        "S00M0079",
        "S00M0112",
        "S00M0213",
        "S01F0105",
    ],
}
# The talks by a speaker of eval2, which are left out of the training. Kaldi's and ESPnet's recipes
# also list four dialogues of the speaker, but no dialogue is in the training.
EXCLUDED_TALKS = ["R00M0187", "S05M0613"]
# The limits in milliseconds with which ESPnet's recipe joins inter-pausal units into utterances.
MAX_PAUSE_MS = 500
MAX_JOINED_MS = 10000

# Columns of an SDB file. The time is that of the inter-pausal unit, after its number.
TIME_COLUMN = 3
SURFACE_COLUMN = 5
DICTIONARY_FORM_COLUMN = 9
PART_OF_SPEECH_COLUMN = 11


@dataclass
class _Word:
    """A word of a talk, with the times in milliseconds of the inter-pausal unit that holds it."""

    unit_id: str
    unit_start: int
    unit_end: int
    text: str


def _build_talk_cuts(sdb_path: Path) -> list[Cut]:
    """Build one cut per utterance of a talk of CSJ.

    Inter-pausal units are joined into utterances as Kaldi's and ESPnet's recipes join them:
    up to a pause longer than 0.5 seconds, or until the utterance is longer than 10 seconds.

    Parameters
    ----------
    sdb_path
        SDB file of the talk, with the WAV file beside it.

    Returns
    -------
        The cuts in the order of time, each with the transcript as it is in CSJ, before
        ``normalize_transcript``.
    """

    def read_words() -> Iterator[_Word]:
        """Read the words from the SDB file, which has one word in each row.

        The words are written as Kaldi's and ESPnet's recipes write them. Fillers (``(F えー)``) and
        word fragments (``(D モド)``) are kept, without their tags.
        """
        numeral = re.compile("ゼロ|[０零一二三四五六七八九十百千．]")  # noqa: RUF001
        tagged_rows: list[list[str]] = []
        for line in sdb_path.read_text(encoding="cp932").splitlines():
            columns = line.split("\t")
            surface = columns[SURFACE_COLUMN]
            if not columns[PART_OF_SPEECH_COLUMN]:
                continue  # a sound that is not a word, such as <雑音> (noise)
            if tagged_rows or "(A" in surface:
                # An A tag, (A reading;written form), may span several rows.
                tagged_rows.append(columns)
                if ";" not in surface:
                    continue
                if numeral.search(tagged_rows[0][SURFACE_COLUMN]):
                    # Numbers stay in kanji: the dictionary forms, not the written form in digits.
                    rows, texts = tagged_rows, [row[DICTIONARY_FORM_COLUMN] for row in tagged_rows]
                else:
                    rows, texts = [columns], [surface.split(";", 1)[1]]
                tagged_rows = []
            else:
                rows, texts = [columns], [surface]
            for row, text in zip(rows, texts, strict=True):
                # Tags are written in ASCII and the words in full-width characters.
                word = re.sub("([んン])ー+", r"\1", re.sub(r"[\x00-\x7f]|・$", "", text))
                if word:
                    unit_id, unit_times, _ = row[TIME_COLUMN].split(" ", 2)
                    unit_start, unit_end = (int(t.replace(".", "")) for t in unit_times.split("-"))
                    yield _Word(unit_id, unit_start, unit_end, word)

    talk_id = sdb_path.stem
    utterances: list[list[_Word]] = []
    for word in read_words():
        if utterances:
            last_word = utterances[-1][-1]
            if word.unit_id == last_word.unit_id or (
                word.unit_start - last_word.unit_end <= MAX_PAUSE_MS
                and last_word.unit_end - utterances[-1][0].unit_start <= MAX_JOINED_MS
            ):
                utterances[-1].append(word)
                continue
        utterances.append([word])

    supervisions = []
    for utterance in utterances:
        start, end = utterance[0].unit_start, utterance[-1].unit_end
        text = "".join(word.text for word in utterance)
        # The multiplication sign stands for speech that is masked or could not be transcribed.
        if "\N{MULTIPLICATION SIGN}" not in text:
            supervisions.append(
                SupervisionSegment(
                    id=f"{talk_id}_{start:07d}_{end:07d}",
                    recording_id=talk_id,
                    start=start / 1000,
                    duration=(end - start) / 1000,
                    text=text,
                    language="Japanese",
                    speaker=talk_id,
                )
            )
    recording = Recording.from_file(sdb_path.with_suffix(".wav"), recording_id=talk_id)
    cuts = CutSet.from_manifests(
        recordings=RecordingSet.from_recordings([recording]),
        supervisions=SupervisionSet.from_segments(supervisions),
    )
    return list(cuts.trim_to_supervisions(keep_overlapping=False))


class CSJRecipe(CorpusRecipe):
    """Corpus of Spontaneous Japanese (CSJ), divided and transcribed as in ESPnet's recipe."""

    def __init__(self, num_dev_utterances: int = 4000) -> None:
        """Set the number of utterances in ``train_dev``; the default is that of ESPnet."""
        self.num_dev_utterances = num_dev_utterances

    def build_cuts(self, corpus_dir: Path, parts: list[str], num_jobs: int) -> dict[str, CutSet]:
        """Build one cut per utterance of each of ``parts`` of CSJ, by part.

        Parameters
        ----------
        corpus_dir
            Directory with the layout of the DVDs, ``dvd*/<talk>/<talk>.sdb`` and ``.wav``.
        parts
            Names of ESPnet's recipe: ``eval1``, ``eval2`` and ``eval3``, ten talks each;
            ``train_dev``, the first ``num_dev_utterances`` utterances of the other talks; and
            ``train_nodev``, the rest of them. The dialogues are in no part.
        num_jobs
            Number of processes that read the talks.

        Returns
        -------
            The cuts of each of ``parts``, by its name.
        """

        def build_cuts_of_talks(talk_ids: list[str]) -> CutSet:
            """Build the cuts of the utterances of the talks, in the order of ``talk_ids``."""
            missing_talks = [talk_id for talk_id in talk_ids if talk_id not in sdb_paths]
            if missing_talks:
                raise FileNotFoundError(f"no .sdb of the talks {missing_talks} in {corpus_dir}")
            sdb_paths_of_talks = [sdb_paths[talk_id] for talk_id in talk_ids]
            with ProcessPoolExecutor(num_jobs) as executor:
                return CutSet.from_cuts(
                    chain.from_iterable(executor.map(_build_talk_cuts, sdb_paths_of_talks))
                )

        training_parts = {"train_dev", "train_nodev"}
        unknown_parts = set(parts) - training_parts - EVAL_TALKS.keys()
        if unknown_parts:
            raise ValueError(f"CSJ has no parts {sorted(unknown_parts)}")
        # The first DVD also has the SDB files of all talks in one directory, without the audio.
        sdb_paths = {
            path.stem: path
            for path in corpus_dir.glob("dvd*/*/*.sdb")
            if path.stem == path.parent.name
        }
        if not sdb_paths:
            raise FileNotFoundError(f"no dvd*/<talk>/<talk>.sdb in {corpus_dir}")

        cuts = {part: build_cuts_of_talks(EVAL_TALKS[part]) for part in parts if part in EVAL_TALKS}
        if training_parts & set(parts):
            other_talks = {*EXCLUDED_TALKS, *chain.from_iterable(EVAL_TALKS.values())}
            training_cuts = build_cuts_of_talks(
                sorted(talk for talk in sdb_paths.keys() - other_talks if talk[0] != "D")
            )
            cuts["train_dev"] = training_cuts.subset(first=self.num_dev_utterances)
            cuts["train_nodev"] = CutSet.from_cuts(list(training_cuts)[self.num_dev_utterances :])
        return {part: cuts[part] for part in parts}

    def normalize_transcript(self, transcript: str) -> str:
        """Return ``transcript`` with the full-width letters and digits in ASCII (NFKC)."""
        return unicodedata.normalize("NFKC", transcript)

    def normalize_for_scoring(self, transcript: str) -> str:
        """Return ``transcript`` without spaces and punctuation, in lowercase and in NFKC."""
        return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", transcript).lower())
