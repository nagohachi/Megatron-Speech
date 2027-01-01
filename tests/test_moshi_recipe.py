import json
from pathlib import Path

import pytest

from megatron_speech.training.config import ConfigDict, RunConfigLoader
from megatron_speech.training.recipes import MoshiRecipe
from tests.small_moshi import LM_CONFIG, MAX_WINDOW_FRAMES

# A run config of the small Moshi, whose windows fill its context with the initial frame.
RUN_CONFIG: ConfigDict = {
    "model": {"type": "moshi", "lm_config": LM_CONFIG},
    "data": {
        "text_tokenizer": "hf://kyutai/moshiko-pytorch-bf16/tokenizer_spm_32k_3.model",
        "windows": {"max_frames": MAX_WINDOW_FRAMES - 1},
        "train_shar_dirs": ["shar"],
        "token_bucketing_config": {"max_tokens_per_batch": 48, "max_tokens_per_example": 12},
    },
    "megatron": {"global-batch-size": 2},
}


def test_gives_row_length_to_megatron() -> None:
    """Check that Megatron's position limit takes packed rows longer than the context."""
    megatron_args = MoshiRecipe(RUN_CONFIG).build_megatron_arg_dict()
    assert megatron_args["seq-length"] == 48
    assert megatron_args["max-position-embeddings"] == 48
    assert megatron_args["calculate-per-token-loss"] is False


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"model": {"dropout": 0.1}}, r"model of type 'moshi' has no settings \['dropout'\]"),
        ({"model": {"lm_config": "moshiko"}}, "model.lm_config must be a mapping"),
        ({"model": {"lm_config": {"dep_q": 0}}}, "dep_q must be from 1"),
        ({"model": {"text_loss_weight": "1"}}, "model.text_loss_weight must be a number, got '1'"),
        (
            {"model": {"kyutai_checkpoint": "missing"}},
            "model.kyutai_checkpoint must be the directory of a Kyutai checkpoint, got 'missing'",
        ),
        ({"data": {"moshi_channel": 2}}, "moshi_channel must be 0 or 1"),
        ({"data": {"language": "English"}}, r"data has no settings \['language'\]"),
        (
            {"data": {"windows": {"max_frames": MAX_WINDOW_FRAMES}}},
            rf"has {MAX_WINDOW_FRAMES + 1} positions, more than the "
            rf"model\.lm_config\.context={MAX_WINDOW_FRAMES}",
        ),
    ],
)
def test_rejects_invalid_setting(override: ConfigDict, message: str) -> None:
    """Check that an invalid setting of the run config raises ValueError naming it."""
    run_config = RunConfigLoader.merge_dicts(RUN_CONFIG, override)
    with pytest.raises(ValueError, match=message):
        MoshiRecipe(run_config)


def test_rejects_loss_over_tokens() -> None:
    """Check that the loss averaged over the target tokens raises ValueError naming it."""
    run_config = RunConfigLoader.merge_dicts(
        RUN_CONFIG, {"megatron": {"calculate-per-token-loss": True}}
    )
    with pytest.raises(ValueError, match=r"megatron\.calculate-per-token-loss must be False"):
        MoshiRecipe(run_config).build_megatron_arg_dict()


@pytest.mark.parametrize(
    ("checkpoint_config", "message"),
    [
        ({**LM_CONFIG, "num_layers": LM_CONFIG["num_layers"] + 1}, r"in \['num_layers'\]"),
        ({**LM_CONFIG, "conditioners": {}}, r"in \['conditioners'\]"),
    ],
)
def test_rejects_kyutai_checkpoint_of_other_settings(
    checkpoint_config: ConfigDict, message: str, tmp_path: Path
) -> None:
    """Check that a Kyutai checkpoint with other LMModel settings raises ValueError naming them.

    Of the checkpoint's ``config.json``, the file names that moshi reads are not compared.
    """
    (tmp_path / "config.json").write_text(
        json.dumps({**checkpoint_config, "moshi_name": "model.safetensors"})
    )
    run_config = RunConfigLoader.merge_dicts(
        RUN_CONFIG, {"model": {"kyutai_checkpoint": str(tmp_path)}}
    )
    with pytest.raises(ValueError, match=rf"differs from the config\.json .*{message}"):
        MoshiRecipe(run_config)


def test_takes_kyutai_checkpoint_of_same_settings(tmp_path: Path) -> None:
    """Check that a ``config.json`` with the file names besides ``lm_config`` is accepted."""
    (tmp_path / "config.json").write_text(
        json.dumps({**LM_CONFIG, "moshi_name": "model.safetensors", "lm_gen_config": {}})
    )
    run_config = RunConfigLoader.merge_dicts(
        RUN_CONFIG, {"model": {"kyutai_checkpoint": str(tmp_path)}}
    )
    assert MoshiRecipe(run_config).kyutai_checkpoint == tmp_path
