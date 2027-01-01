from moshi.models import LMModel

from megatron_speech.components.decoders.moshi_depth import (
    MoshiDepthConfig,
    MoshiDepthDecoderConfig,
)
from megatron_speech.components.encoders.codebook_embedding import CodebookEmbeddingConfig
from megatron_speech.conversion.moshi import MoshiConfigReader
from megatron_speech.data.moshi import MoshiStreamConfig
from megatron_speech.training.config import ConfigDict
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
    num_mlp_input_features = {
        module.out_features
        for name, module in LMModel(**lm_config).depformer.named_modules()
        if name.endswith("gating.0.linear_in")
    }
    assert num_mlp_input_features == {decoder_config.depth_config.ffn_dim}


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
