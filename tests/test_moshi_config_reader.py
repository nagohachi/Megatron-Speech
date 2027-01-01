import pytest
from moshi.models import LMModel

from megatron_speech.components.decoders.moshi_depth import (
    MoshiDepthConfig,
    MoshiDepthDecoderConfig,
)
from megatron_speech.components.encoders.codebook_embedding import CodebookEmbeddingConfig
from megatron_speech.conversion.moshi import MoshiConfigReader
from megatron_speech.data.moshi import MoshiStreamConfig
from megatron_speech.training.config import ConfigDict, ConfigValue
from tests.small_moshi import (
    AUDIO_CARD,
    DEPTH_CONFIG,
    EPAD,
    FIRST_CODEBOOK_WEIGHT,
    LM_CONFIG,
    MODEL_STREAM_NAMES,
    PAD,
    STREAM_DELAYS,
    TABLE_ROW_MULTIPLE,
    TEXT_CARD,
)

# The LMModel arguments of moshiko and J-Moshi, those of moshi 0.2.13 for checkpoints without a
# config.
MOSHIKO_LM_CONFIG: ConfigDict = {
    "dim": 4096,
    "text_card": 32000,
    "existing_text_padding_id": 3,
    "n_q": 16,
    "dep_q": 8,
    "card": 2048,
    "num_heads": 32,
    "num_layers": 32,
    "hidden_scale": 4.125,
    "causal": True,
    "layer_scale": None,
    "context": 3000,
    "max_period": 10000,
    "gating": "silu",
    "norm": "rms_norm_f32",
    "positional_embedding": "rope",
    "depformer_dim": 1024,
    "depformer_dim_feedforward": 4224,
    "depformer_num_heads": 16,
    "depformer_num_layers": 6,
    "depformer_layer_scale": None,
    "depformer_multi_linear": True,
    "depformer_context": 8,
    "depformer_max_period": 10000,
    "depformer_gating": "silu",
    "depformer_pos_emb": "none",
    "depformer_weights_per_step": True,
    "delays": [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
}


def test_builds_decoder_config_of_moshiko() -> None:
    """Check that moshiko's settings give the depth transformer of the released models."""
    decoder_config = MoshiConfigReader(MOSHIKO_LM_CONFIG).build_decoder_config(100.0)
    assert decoder_config == MoshiDepthDecoderConfig(
        MoshiDepthConfig(), [f"moshi_{index}" for index in range(8)], 100.0
    )


def test_builds_decoder_config_of_small_moshi() -> None:
    """Check that the settings of the small Moshi of the tests give its depth decoder."""
    decoder_config = MoshiConfigReader(LM_CONFIG).build_decoder_config(
        FIRST_CODEBOOK_WEIGHT, TABLE_ROW_MULTIPLE
    )
    assert decoder_config == MoshiDepthDecoderConfig(
        DEPTH_CONFIG, MODEL_STREAM_NAMES, FIRST_CODEBOOK_WEIGHT, TABLE_ROW_MULTIPLE
    )


def test_builds_decoder_config_without_feedforward_size() -> None:
    """Check that a config without ``depformer_dim_feedforward`` gives ``LMModel``'s MLP.

    ``LMModel`` then takes ``hidden_scale`` times ``depformer_dim``.
    """
    lm_config = {
        key: value for key, value in LM_CONFIG.items() if key != "depformer_dim_feedforward"
    }
    decoder_config = MoshiConfigReader(lm_config).build_decoder_config(FIRST_CODEBOOK_WEIGHT)
    ffn_dims_of_layers = {
        module.out_features
        for name, module in LMModel(**lm_config).depformer.named_modules()
        if name.endswith("gating.0.linear_in")
    }
    assert ffn_dims_of_layers == {decoder_config.depth_config.ffn_dim}


def test_builds_embedding_config() -> None:
    """Check that the codebook tables have the ``card`` codes and the given row multiple."""
    embedding_config = MoshiConfigReader(LM_CONFIG).build_embedding_config(TABLE_ROW_MULTIPLE)
    assert embedding_config == CodebookEmbeddingConfig(AUDIO_CARD, TABLE_ROW_MULTIPLE)


def test_builds_stream_config() -> None:
    """Check that the streams have the sizes, the delays and the PAD and EPAD of the config."""
    stream_config = MoshiConfigReader(LM_CONFIG).build_stream_config()
    assert stream_config == MoshiStreamConfig(
        n_q=LM_CONFIG["n_q"],
        dep_q=LM_CONFIG["dep_q"],
        card=AUDIO_CARD,
        text_card=TEXT_CARD,
        delays=[stream_delay.num_delay_frames for stream_delay in STREAM_DELAYS.values()],
        existing_text_padding_id=PAD,
        existing_text_end_padding_id=EPAD,
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("gating", "gelu"),
        ("norm", "layer_norm"),
        ("positional_embedding", "sin"),
        ("causal", False),
        ("layer_scale", 0.01),
        ("kv_repeat", 2),
        ("bias_proj", True),
        ("max_period", 10000.5),
        ("context", None),
        ("dim", 64.0),
        ("hidden_scale", "4"),
        ("hidden_scale", 0),
        ("card", "2048"),
        ("dep_q", 0),
        ("dep_q", 17),
        ("depformer_multi_linear", False),
        ("depformer_weights_per_step", False),
        ("depformer_pos_emb", "sin"),
        ("depformer_gating", "gelu"),
        ("depformer_causal", False),
        ("depformer_layer_scale", 0.01),
        ("depformer_kv_repeat", 2),
        ("depformer_weights_per_step_schedule", [0, 0, 1, 1, 2, 2, 3, 3]),
        ("depformer_low_rank_embeddings", 8),
        ("depformer_norm", "rms_norm"),
        ("depformer_dim", "1024"),
        ("depformer_dim_feedforward", [4224]),
        ("depformer_dim_feedforward", 0),
        ("delays", [0] * 16),
        ("delays", [True, *[0] * 16]),
    ],
)
def test_rejects_setting_that_moshi_cannot_take(key: str, value: ConfigValue) -> None:
    """Check that a setting of Kyutai's that ``build_moshi``'s model cannot take raises ValueError.

    The message names the setting.
    """
    with pytest.raises(ValueError, match=f"^{key} must be"):
        MoshiConfigReader({**MOSHIKO_LM_CONFIG, key: value})


@pytest.mark.parametrize(
    "key",
    [
        "dim",
        "num_heads",
        "num_layers",
        "hidden_scale",
        "max_period",
        "context",
        "text_card",
        "n_q",
        "dep_q",
        "card",
        "depformer_dim",
        "depformer_num_heads",
        "depformer_num_layers",
        "depformer_multi_linear",
        "depformer_weights_per_step",
        "depformer_pos_emb",
        "delays",
    ],
)
def test_rejects_config_without_setting(key: str) -> None:
    """Check that a config without a setting whose default Moshi cannot take raises ValueError.

    The settings are the sizes, the delays and the depformer settings whose LMModel defaults
    differ from Moshi's. The message names the setting.
    """
    lm_config = {name: value for name, value in MOSHIKO_LM_CONFIG.items() if name != key}
    with pytest.raises(ValueError, match=f"^{key} must be"):
        MoshiConfigReader(lm_config)
