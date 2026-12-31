import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from lhotse import CutSet, Recording, SupervisionSegment
from lhotse.cut import Cut
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor, Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

from megatron_speech.data.recipes import RECIPES
from megatron_speech.evaluation.wer import main
from tests.hf_audio_inputs import HF_MODEL, TRANSCRIPT, WAVEFORM_LENGTHS
from tests.one_process import WITH_ONE_PROCESS

PROCESSOR = AutoProcessor.from_pretrained(HF_MODEL)
SAMPLING_RATE = 16000
# The vocabulary and the mel bins of the processor, with small layers. With tied embeddings and
# the default ``initializer_range``, the transcript of every waveform would be empty.
HF_CONFIG = Qwen3ASRConfig(
    audio_config={
        "d_model": 32,
        "encoder_layers": 1,
        "encoder_attention_heads": 4,
        "encoder_ffn_dim": 64,
        "downsample_hidden_size": 8,
        "output_dim": 64,
        "initializer_range": 0.2,
    },
    text_config={
        "vocab_size": 151936,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "initializer_range": 0.2,
    },
    initializer_range=0.2,
    tie_word_embeddings=False,
)
MAX_NEW_TOKENS = 12
# A reference without spaces, whose errors only the CER counts one by one.
JAPANESE_TRANSCRIPT = "音声認識の例"


def calc_num_errors(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Calculate the smallest number of edits that turn ``reference`` into ``hypothesis``.

    The edits are of words for lists of words, and of characters for strings.
    """
    distances = list(range(len(hypothesis) + 1))
    for num_reference_units, reference_unit in enumerate(reference, start=1):
        previous_distances = distances
        distances = [num_reference_units]
        for index, hypothesis_unit in enumerate(hypothesis):
            distances.append(
                min(
                    previous_distances[index + 1] + 1,
                    distances[index] + 1,
                    previous_distances[index] + (reference_unit != hypothesis_unit),
                )
            )
    return distances[-1]


def read_utterances(output_dir: Path) -> list[dict[str, str]]:
    """Read the reference and the hypothesis of each utterance that the script wrote."""
    with open(output_dir / "utterances.jsonl") as utterances_file:
        return [json.loads(line) for line in utterances_file]


def run_reference(
    model: Qwen3ASRForConditionalGeneration, waveforms: dict[str, np.ndarray]
) -> dict[str, str]:
    """Run Hugging Face's model on one waveform at a time, without padding."""
    model.cuda().eval()
    transcripts = {}
    for name, waveform in waveforms.items():
        inputs = PROCESSOR.apply_transcription_request(waveform).to("cuda")
        output_ids = model.generate(**inputs)[0, inputs["input_ids"].shape[1] :]
        transcripts[name] = PROCESSOR.decode(output_ids, return_format="transcription_only")
    return transcripts


@pytest.fixture(name="model_dir", scope="module")
def build_hf_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Save a small Qwen3-ASR with random weights in fp32, with the processor of ``HF_MODEL``."""
    model_dir = tmp_path_factory.mktemp("model")
    torch.manual_seed(0)
    model = Qwen3ASRForConditionalGeneration(HF_CONFIG)
    model.generation_config.max_new_tokens = MAX_NEW_TOKENS
    model.save_pretrained(model_dir)
    PROCESSOR.save_pretrained(model_dir)
    return model_dir


@pytest.fixture(name="waveforms", scope="module")
def build_waveforms() -> dict[str, np.ndarray]:
    """Build 16-bit noise, which FLAC keeps exactly, of each length of ``WAVEFORM_LENGTHS``."""
    rng = np.random.default_rng(0)
    return {
        name: (rng.integers(-3000, 3000, num_samples) / 32768).astype(np.float32)
        for name, num_samples in WAVEFORM_LENGTHS.items()
    }


@pytest.fixture(name="hf_transcripts", scope="module")
def run_base_model(model_dir: Path, waveforms: dict[str, np.ndarray]) -> dict[str, str]:
    """Run the model of ``model_dir``, without an adapter, on each waveform."""
    return run_reference(Qwen3ASRForConditionalGeneration.from_pretrained(model_dir), waveforms)


@pytest.fixture(name="shar_dir", scope="module")
def build_shar(
    waveforms: dict[str, np.ndarray],
    hf_transcripts: dict[str, str],
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Write the waveforms as Shar shards.

    The transcripts are those of ``hf_transcripts``, but that of the first waveform is
    ``TRANSCRIPT`` and that of the second one is ``JAPANESE_TRANSCRIPT``, so that a part of the
    words and of the characters are errors.
    """
    data_dir = tmp_path_factory.mktemp("data")
    first_name, second_name, *_ = waveforms
    transcripts = {
        **hf_transcripts,
        first_name: TRANSCRIPT,
        second_name: JAPANESE_TRANSCRIPT,
    }

    def build_cut(name: str) -> Cut:
        """Build the cut of the waveform of ``name`` with its transcript."""
        audio_path = data_dir / f"{name}.wav"
        sf.write(audio_path, waveforms[name], SAMPLING_RATE)
        recording = Recording.from_file(audio_path, recording_id=name)
        cut = recording.to_cut()
        cut.supervisions = [
            SupervisionSegment(name, name, 0.0, recording.duration, text=transcripts[name])
        ]
        return cut

    shar_dir = data_dir / "shar"
    shar_dir.mkdir()
    CutSet.from_cuts(build_cut(name) for name in waveforms).to_shar(
        shar_dir, fields={"recording": "flac"}
    )
    return shar_dir


@pytest.fixture(name="peft_model")
def build_peft_model(model_dir: Path) -> PeftModel:
    """Add an adapter with random weights to the model of ``model_dir``.

    The adapter has LoRA of the LLM and, in ``modules_to_save``, the weights of the projector.
    """
    peft_model = get_peft_model(
        Qwen3ASRForConditionalGeneration.from_pretrained(model_dir),
        LoraConfig(
            target_modules=r".*language_model.*\.(q_proj|v_proj)",
            modules_to_save=["multi_modal_projector"],
        ),
    )
    torch.manual_seed(1)
    for param in peft_model.parameters():
        if param.requires_grad:
            torch.nn.init.normal_(param, std=0.2)
    return peft_model


@pytest.fixture(name="output_dir", scope="module")
def build_wer_output(
    model_dir: Path, shar_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Run the script on the shards, with all waveforms in one batch; return its output."""
    output_dir = tmp_path_factory.mktemp("output")
    main(["librispeech", str(model_dir), str(shar_dir), str(output_dir)])
    return output_dir


@pytest.mark.gpu
@WITH_ONE_PROCESS
def test_hypotheses_match_hf(output_dir: Path, hf_transcripts: dict[str, str]) -> None:
    """Check that batched utterances are transcribed as Hugging Face transcribes them alone."""
    # Each waveform has another transcript, so a hypothesis given to another utterance is found.
    assert len(set(hf_transcripts.values())) == len(hf_transcripts)
    hypotheses = {
        utterance["id"]: utterance["hypothesis"] for utterance in read_utterances(output_dir)
    }
    assert hypotheses == hf_transcripts


@pytest.mark.gpu
@WITH_ONE_PROCESS
def test_adapter_matches_merged_weights(
    peft_model: PeftModel,
    model_dir: Path,
    shar_dir: Path,
    waveforms: dict[str, np.ndarray],
    hf_transcripts: dict[str, str],
    tmp_path: Path,
) -> None:
    """Check that an adapter transcribes as the model with the weights of the adapter merged."""
    adapter_dir = tmp_path / "adapter"
    peft_model.save_pretrained(adapter_dir)
    merged_transcripts = run_reference(peft_model.merge_and_unload(), waveforms)
    assert merged_transcripts != hf_transcripts

    output_dir = tmp_path / "output"
    paths = [str(path) for path in (model_dir, shar_dir, output_dir)]
    main(["librispeech", *paths, "--adapter", str(adapter_dir)])
    hypotheses = {
        utterance["id"]: utterance["hypothesis"] for utterance in read_utterances(output_dir)
    }
    assert hypotheses == merged_transcripts


@pytest.mark.gpu
@WITH_ONE_PROCESS
def test_adapter_keeps_bf16(
    peft_model: PeftModel,
    model_dir: Path,
    shar_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that a bf16 model transcribes with an adapter in bf16, as in training."""
    bf16_model_dir, adapter_dir = tmp_path / "model", tmp_path / "adapter"
    Qwen3ASRForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16
    ).save_pretrained(bf16_model_dir)
    PROCESSOR.save_pretrained(bf16_model_dir)
    peft_model.save_pretrained(adapter_dir)
    generate = Qwen3ASRForConditionalGeneration.generate
    param_dtypes = {}

    def record_param_dtypes(
        model: Qwen3ASRForConditionalGeneration, **inputs: torch.Tensor
    ) -> torch.Tensor:
        """Record the dtypes of the parameters of ``model`` and generate the transcripts."""
        param_dtypes.update({name: param.dtype for name, param in model.named_parameters()})
        return generate(model, **inputs)

    monkeypatch.setattr(Qwen3ASRForConditionalGeneration, "generate", record_param_dtypes)
    paths = [str(path) for path in (bf16_model_dir, shar_dir, tmp_path / "output")]
    main(["librispeech", *paths, "--adapter", str(adapter_dir)])
    assert any("lora_A" in name for name in param_dtypes)
    assert set(param_dtypes.values()) == {torch.bfloat16}


@pytest.mark.gpu
@WITH_ONE_PROCESS
def test_wer_matches_edit_distance(output_dir: Path) -> None:
    """Check that the WER is the word edits of all utterances divided by the reference words."""
    utterances = read_utterances(output_dir)
    references = [utterance["normalized_reference"].split() for utterance in utterances]
    hypotheses = [utterance["normalized_hypothesis"].split() for utterance in utterances]
    num_errors = sum(map(calc_num_errors, references, hypotheses))
    num_reference_words = sum(map(len, references))
    assert 0 < num_errors < num_reference_words
    summary = json.loads((output_dir / "wer.json").read_text())
    assert summary["wer"] == num_errors / num_reference_words
    assert summary["num_reference_words"] == num_reference_words
    assert num_errors == sum(
        summary[f"num_{error}"] for error in ["substitutions", "deletions", "insertions"]
    )


@pytest.mark.gpu
@WITH_ONE_PROCESS
def test_cer_matches_edit_distance(output_dir: Path) -> None:
    """Check that the CER is the character edits of all utterances over the reference characters."""
    utterances = read_utterances(output_dir)
    references = [utterance["normalized_reference"] for utterance in utterances]
    hypotheses = [utterance["normalized_hypothesis"] for utterance in utterances]
    num_errors = sum(map(calc_num_errors, references, hypotheses))
    num_reference_characters = sum(map(len, references))
    assert 0 < num_errors < num_reference_characters
    summary = json.loads((output_dir / "wer.json").read_text())
    assert summary["cer"] == num_errors / num_reference_characters
    assert summary["num_reference_characters"] == num_reference_characters
    assert num_errors == sum(
        summary[f"num_character_{error}"] for error in ["substitutions", "deletions", "insertions"]
    )


@pytest.mark.parametrize(
    ("transcript", "normalized_transcript"),
    [
        ("Concord RETURNED, to its place!", "concord returned to its place"),
        ("Mr. Smith won't sell twenty-one colours.", "mister smith will not sell 21 colors"),
    ],
    ids=["case-and-punctuation", "numbers-and-spellings"],
)
def test_librispeech_scoring_unifies_writing(transcript: str, normalized_transcript: str) -> None:
    """Check that transcripts that differ only in writing are the same words for LibriSpeech."""
    assert RECIPES["librispeech"]().normalize_for_scoring(transcript) == normalized_transcript


def test_rejects_directory_without_shards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a directory without shards is rejected before the model is loaded."""
    with pytest.raises(SystemExit):
        main(["librispeech", HF_MODEL, str(tmp_path), str(tmp_path / "output")])
    assert "shar_dir has no Shar shards" in capsys.readouterr().err


def test_rejects_directory_without_adapter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a directory without a PEFT adapter is rejected before the model is loaded."""
    (tmp_path / "cuts.000000.jsonl.gz").touch()
    with pytest.raises(SystemExit):
        main(["librispeech", HF_MODEL, *[str(tmp_path)] * 2, "--adapter", str(tmp_path)])
    assert "--adapter has no adapter_config.json" in capsys.readouterr().err
