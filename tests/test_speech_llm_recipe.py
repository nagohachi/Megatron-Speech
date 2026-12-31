from pathlib import Path

import pytest

from megatron_speech.training.config import ConfigDict, RunConfigLoader
from megatron_speech.training.recipes import SpeechLLMRecipe, get_recipe
from tests.hf_audio_inputs import HF_MODEL

RUN_CONFIG = {
    "model": {"type": "speech_llm", "hf_checkpoint": HF_MODEL},
    "data": {
        "train_shar_dirs": ["shar/train"],
        "language": "English",
        "token_bucketing_config": {"max_tokens_per_batch": 4096, "max_tokens_per_example": 1024},
    },
    "megatron": {"lr": 1.0e-5},
}
LORA_SECTION = {"components": ["language_model"], "r": 4, "lora_alpha": 8}


def test_shipped_config_is_accepted() -> None:
    """Check that the recipe takes the fine-tuning config of ``configs/qwen3_asr``."""
    path = Path(__file__).parents[1] / "configs/qwen3_asr/finetune_librispeech.yaml"
    run_config = RunConfigLoader.load(path)
    recipe = get_recipe(run_config["model"]["type"])(run_config)
    assert recipe.data_config.train_shar_dirs == [Path("data/librispeech/shar/train-clean-100")]
    assert recipe.build_megatron_arg_dict()["global-batch-size"] == 16


def test_megatron_args_come_from_checkpoint_and_data() -> None:
    """Check that the LLM has the checkpoint's shape and that rows fit in the sequence length."""
    megatron_args = SpeechLLMRecipe(RUN_CONFIG).build_megatron_arg_dict()
    assert megatron_args["num-layers"] == 28
    assert megatron_args["padded-vocab-size"] == megatron_args["vocab-size"]
    assert megatron_args["seq-length"] == 4096
    assert megatron_args["lr"] == 1.0e-5


def test_run_config_replaces_checkpoint_args() -> None:
    """Check that a flag of the run config, also one written with ``_``, takes precedence."""
    run_config = RunConfigLoader.merge_dicts(RUN_CONFIG, {"megatron": {"hidden_dropout": 0.1}})
    megatron_args = SpeechLLMRecipe(run_config).build_megatron_arg_dict()
    assert megatron_args["hidden-dropout"] == 0.1
    assert "hidden_dropout" not in megatron_args


def test_no_evaluation_without_validation_data() -> None:
    """Check that ``eval-iters`` is 0 without validation data, also when the run config sets it."""
    run_config = RunConfigLoader.merge_dicts(RUN_CONFIG, {"megatron": {"eval-iters": 4}})
    assert SpeechLLMRecipe(run_config).build_megatron_arg_dict()["eval-iters"] == 0


def test_rejects_change_of_fixed_megatron_arg() -> None:
    """Check that a micro-batch size other than one packed row raises ValueError."""
    run_config = RunConfigLoader.merge_dicts(RUN_CONFIG, {"megatron": {"micro_batch_size": 2}})
    with pytest.raises(ValueError, match=r"megatron\.micro-batch-size must be 1"):
        SpeechLLMRecipe(run_config).build_megatron_arg_dict()


@pytest.mark.parametrize(
    ("changed_settings", "message"),
    [
        ({"model": {"hf_checkpoint": None}}, r"model\.hf_checkpoint must be the name"),
        ({"model": {"frozen_component": ["encoder"]}}, r"no settings \['frozen_component'\]"),
        (
            {"model": {"projector": {"type": "qformer"}}},
            r"model\.projector\.type='qformer' differs",
        ),
        ({"model": {"lora_adapter": "adapter"}}, r"model\.lora_adapter needs model\.lora"),
        (
            {"model": {"lora": None, "lora_adapter": "adapter"}},
            r"model\.lora_adapter needs model\.lora",
        ),
        (
            {"model": {"lora": LORA_SECTION, "lora_adapter": ["adapter"]}},
            r"model\.lora_adapter must be the directory",
        ),
        (
            {"model": {"lora": LORA_SECTION, "lora_adapter": "missing_adapter"}},
            r"model\.lora_adapter=missing_adapter is not the directory of a PEFT adapter",
        ),
        ({"data": {"language": None}}, r"data\.language must be the full name"),
        ({"data": {"force_language": "false"}}, r"data\.force_language must be true or false"),
        ({"data": {"num_worker": 2}}, r"data has no settings \['num_worker'\]"),
        ({"data": {"train_shar_dirs": "shar"}}, r"data\.train_shar_dirs must be a list"),
        (
            {"data": {"token_bucketing_config": 4096}},
            r"data\.token_bucketing_config must be a mapping",
        ),
        (
            {"data": {"token_bucketing_config": {"max_tokens": 1}}},
            r"data\.token_bucketing_config has no settings \['max_tokens'\]",
        ),
    ],
    ids=[
        "checkpoint",
        "unknown-model",
        "component-type",
        "adapter-without-lora",
        "adapter-with-null-lora",
        "adapter-list",
        "adapter-missing",
        "language",
        "force-language",
        "unknown-data",
        "dirs",
        "bucketing",
        "unknown-bucketing",
    ],
)
def test_rejects_invalid_setting(changed_settings: ConfigDict, message: str) -> None:
    """Check that an invalid setting raises ValueError that names it when the recipe is built."""
    with pytest.raises(ValueError, match=message):
        SpeechLLMRecipe(RunConfigLoader.merge_dicts(RUN_CONFIG, changed_settings))


@pytest.mark.parametrize("missing_key", ["train_shar_dirs", "token_bucketing_config"])
def test_rejects_missing_data_setting(missing_key: str) -> None:
    """Check that ``data`` without a needed setting raises ValueError that names it."""
    data_section = {key: value for key, value in RUN_CONFIG["data"].items() if key != missing_key}
    with pytest.raises(ValueError, match=rf"data needs the settings \['{missing_key}'\]"):
        SpeechLLMRecipe({**RUN_CONFIG, "data": data_section})
