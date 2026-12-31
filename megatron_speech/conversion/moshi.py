from megatron_speech.training.config import ConfigDict


class MoshiConfigReader:
    """Reader of the config of a Kyutai checkpoint of Moshi, such as moshiko or J-Moshi.

    The config is the ``LMModel`` settings of the checkpoint's ``config.json`` (for moshiko,
    those of ``moshi.models.loaders._lm_kwargs``). The temporal transformer, Moshi's LLM that
    reads one step of text and audio at a time, becomes a GPT of Megatron: SwiGLU, RMSNorm and
    rotary positions without biases. Kyutai's rotary positions rotate the pairs of adjacent
    features (interleaved), and Megatron's the pairs of features half a head apart; the
    conversion of the weights reorders the rows of the queries and the keys to match. The
    sequence is limited to Kyutai's ``context`` steps, the window of its attention, so that the
    attention of every step reads all the steps before it, as Megatron's does.
    """

    def __init__(self, lm_config: ConfigDict) -> None:
        """Check that Megatron's GPT can take the temporal transformer of ``lm_config``.

        Raises
        ------
        ValueError
            For a setting that the Megatron arguments of ``build_megatron_args`` do not give: a
            ``gating`` other than ``silu``, a ``norm`` other than ``rms_norm_f32``, a
            ``positional_embedding`` other than ``rope``, attention that is not causal, a
            ``layer_scale``, repeated keys and values (``kv_repeat``) or a bias in the text
            output (``bias_proj``). Also for a missing or mistyped size: ``dim``,
            ``num_heads``, ``num_layers``, ``context`` or ``text_card`` that is not an int, a
            ``hidden_scale`` that is not a number or a ``max_period`` that is not a whole number.
        """
        # LMModel's defaults, for the settings that a config may leave out.
        default_values = {"causal": True, "layer_scale": None, "kv_repeat": 1, "bias_proj": False}
        expected_values = {
            **default_values,
            "gating": "silu",
            "norm": "rms_norm_f32",
            "positional_embedding": "rope",
        }
        for key, expected_value in expected_values.items():
            value = lm_config.get(key, default_values.get(key))
            if value != expected_value:
                raise ValueError(f"{key} must be {expected_value!r}, got {value!r}")
        for key in ("dim", "num_heads", "num_layers", "context", "text_card"):
            value = lm_config.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} must be an int, got {value!r}")
        hidden_scale = lm_config.get("hidden_scale")
        if isinstance(hidden_scale, bool) or not isinstance(hidden_scale, int | float):
            raise ValueError(f"hidden_scale must be a number, got {hidden_scale!r}")
        max_period = lm_config.get("max_period")
        if (
            isinstance(max_period, bool)
            or not isinstance(max_period, int | float)
            or max_period != int(max_period)
        ):
            raise ValueError(
                f"max_period must be a whole number for --rotary-base, got {max_period!r}"
            )
        self.lm_config = lm_config

    def build_megatron_args(self) -> ConfigDict:
        """Build the Megatron arguments of the temporal transformer.

        The vocabulary is Kyutai's text embeddings, ``text_card`` tokens and the initial token.
        """
        lm_config = self.lm_config
        dim = lm_config["dim"]
        num_ffn_features = int(lm_config["hidden_scale"] * dim)
        return {
            "num-layers": lm_config["num_layers"],
            "hidden-size": dim,
            # Kyutai's ActivationGating has 2/3 of hidden_scale * dim features in the gate, and
            # 21/8 of dim when hidden_scale is 4.
            "ffn-hidden-size": (
                21 * dim // 8 if num_ffn_features == 4 * dim else 2 * num_ffn_features // 3
            ),
            "num-attention-heads": lm_config["num_heads"],
            "normalization": "RMSNorm",
            # The epsilon of Kyutai's rms_norm_f32.
            "norm-epsilon": 1e-8,
            "swiglu": True,
            "disable-bias-linear": True,
            "position-embedding-type": "rope",
            "rotary-base": int(lm_config["max_period"]),
            "max-position-embeddings": lm_config["context"],
            "vocab-size": lm_config["text_card"] + 1,
            "untie-embeddings-and-output-weights": True,
        }
