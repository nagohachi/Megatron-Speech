# ruff: noqa: RUF001 (the transcripts of CSJ have full-width letters)
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from lhotse import CutSet

from megatron_speech.data.recipes.csj import (
    DICTIONARY_FORM_COLUMN,
    EVAL_TALKS,
    PART_OF_SPEECH_COLUMN,
    SURFACE_COLUMN,
    TIME_COLUMN,
    CSJRecipe,
)

SAMPLING_RATE = 16000
WAVEFORM = np.random.default_rng(0).standard_normal(30 * SAMPLING_RATE).astype(np.float32) * 0.1
# The rows of the talks: the number and the times of the inter-pausal unit, then the columns that
# hold the word, its dictionary form and its part of speech.
SDB_ROWS = """\
0001 00000.500-00001.250|(F えー)|えー|感動詞
0001 00000.500-00001.250|音声|音声|名詞
0002 00001.750-00002.000|(D にん)|にん|言いよどみ
0002 00001.750-00002.000|認識|認識|名詞
0003 00002.501-00003.000|うんーー|うん|感動詞
0004 00004.000-00005.000|(A エス|Ｓ|記号
0004 00004.000-00005.000|エヌ;ＳＮ)|Ｎ|記号
0004 00004.000-00005.000|(A 二十|二十|名詞
0005 00005.200-00006.000|五;２５)|五|名詞
0006 00007.000-00008.000|<雑音>||
0007 00009.000-00010.000|(R ××)|××|名詞
0008 00011.000-00021.001|長い|長い|形容詞
0009 00021.101-00022.000|発話|発話|名詞
"""
# The utterances of a talk, with the times in seconds.
UTTERANCES = [
    {"text": "えー音声にん認識", "start": 0.5, "duration": 1.5},
    {"text": "うん", "start": 2.501, "duration": 0.499},
    {"text": "ＳＮ二十五", "start": 4.0, "duration": 2.0},
    {"text": "長い", "start": 11.0, "duration": 10.001},
    {"text": "発話", "start": 21.101, "duration": 0.899},
]


@pytest.fixture(name="corpus_dir", scope="module")
def build_corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a CSJ whose talks all have ``SDB_ROWS`` and ``WAVEFORM``, laid out as the DVDs.

    The first DVD has another copy of the SDB files, without the audio.
    """
    corpus_dir = tmp_path_factory.mktemp("CSJ")
    sdb_lines = []
    for row in SDB_ROWS.splitlines():
        unit, surface, dictionary_form, part_of_speech = row.split("|")
        columns = [""] * 25
        columns[TIME_COLUMN] = f"{unit} L:-001-001"
        columns[SURFACE_COLUMN] = surface
        columns[DICTIONARY_FORM_COLUMN] = dictionary_form
        columns[PART_OF_SPEECH_COLUMN] = part_of_speech
        sdb_lines.append("\t".join(columns) + "\n")
    # A talk for the training, a talk that is left out of it, a dialogue and the talks of eval1.
    for talk_id in ["A01F0019", "S05M0613", "D01F0002", *EVAL_TALKS["eval1"]]:
        talk_dir = corpus_dir / "dvd3" / talk_id
        talk_dir.mkdir(parents=True)
        (talk_dir / f"{talk_id}.sdb").write_text("".join(sdb_lines), encoding="cp932")
        sf.write(talk_dir / f"{talk_id}.wav", WAVEFORM, SAMPLING_RATE, subtype="FLOAT")
    sdb_dir = corpus_dir / "dvd1" / "SDB"
    sdb_dir.mkdir(parents=True)
    for sdb_path in corpus_dir.glob("dvd3/*/*.sdb"):
        (sdb_dir / sdb_path.name).write_bytes(sdb_path.read_bytes())
    return corpus_dir


@pytest.fixture(name="cuts_by_part", scope="module")
def build_cuts_by_part(corpus_dir: Path) -> dict[str, CutSet]:
    """Build the cuts of eval1 and of the two training parts, with a dev part of 2 utterances."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr("megatron_speech.data.recipes.csj.NUM_DEV_UTTERANCES", 2)
        return CSJRecipe().build_cuts(corpus_dir, ["eval1", "train_nodev", "train_dev"], 2)


def test_units_are_joined_into_utterances(cuts_by_part: dict[str, CutSet]) -> None:
    """Check the transcripts and the times of the utterances of one talk.

    A pause of 0.5 seconds joins two units and a longer one splits them, a unit that follows more
    than 10 seconds of speech begins an utterance, and masked speech and noise are in none.
    """
    cuts = [cut for cut in cuts_by_part["eval1"] if cut.recording_id == "A01M0097"]
    assert [
        {"text": cut.supervisions[0].text, "start": cut.start, "duration": cut.duration}
        for cut in cuts
    ] == UTTERANCES


def test_cuts_hold_audio_of_utterances(cuts_by_part: dict[str, CutSet]) -> None:
    """Check that each cut has the samples of the talk between its start and its end."""
    for cut in cuts_by_part["train_nodev"]:
        start = round(cut.start * SAMPLING_RATE)
        np.testing.assert_array_equal(
            cut.load_audio()[0], WAVEFORM[start : start + cut.num_samples]
        )


def test_parts_hold_their_talks(cuts_by_part: dict[str, CutSet]) -> None:
    """Check that no part has the dialogue or the talk that is left out of the training."""
    talks_by_part = {
        part: {cut.recording_id for cut in cuts} for part, cuts in cuts_by_part.items()
    }
    assert talks_by_part == {
        "eval1": set(EVAL_TALKS["eval1"]),
        "train_nodev": {"A01F0019"},
        "train_dev": {"A01F0019"},
    }


def test_train_dev_holds_first_utterances(cuts_by_part: dict[str, CutSet]) -> None:
    """Check that train_dev has the first 2 utterances of the training and train_nodev the rest."""
    transcripts_by_part = {
        part: [cut.supervisions[0].text for cut in cuts_by_part[part]]
        for part in ["train_dev", "train_nodev"]
    }
    transcripts = [utterance["text"] for utterance in UTTERANCES]
    assert transcripts_by_part == {"train_dev": transcripts[:2], "train_nodev": transcripts[2:]}


def test_rejects_unknown_part(corpus_dir: Path) -> None:
    """Check that the name of a part that CSJ does not have is in the error."""
    with pytest.raises(ValueError, match="eval4"):
        CSJRecipe().build_cuts(corpus_dir, ["eval1", "eval4"], 1)


def test_rejects_corpus_without_evaluation_talk(corpus_dir: Path) -> None:
    """Check that the talks that a part needs and the corpus lacks are in the error."""
    with pytest.raises(FileNotFoundError, match=EVAL_TALKS["eval2"][0]):
        CSJRecipe().build_cuts(corpus_dir, ["eval2"], 1)


def test_normalizes_transcripts() -> None:
    """Check that letters become ASCII in training, and that case and punctuation do not count."""
    recipe = CSJRecipe()
    assert recipe.normalize_transcript("ＳＮ比") == "SN比"
    assert recipe.normalize_for_scoring("ＳＮ比、データー。") == "sn比データー"
