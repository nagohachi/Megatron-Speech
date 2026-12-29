from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    MegatronParamMapping,
    QKVMapping,
    ReplicatedMapping,
)
from megatron.bridge.models.qwen.qwen3_bridge import Qwen3Bridge
from transformers import Qwen3ASRConfig

from megatron_speech.components.encoders.qwen3_asr import NUM_CONVOLUTIONS
from megatron_speech.conversion.hf_config import HFConfigReader
from megatron_speech.models.speech_llm import AUDIO_MODALITY, ENCODER_NAME
from megatron_speech.training.config import ConfigDict

# Qwen3-ASR's encoder, with names relative to the encoder and to Hugging Face's audio tower.
# The convolutions and conv_out are not split over the tensor parallel ranks.
ENCODER_MAPPINGS = [
    *[
        ReplicatedMapping(f"conv2d{index}.{suffix}", f"conv2d{index}.{suffix}")
        for index in range(1, NUM_CONVOLUTIONS + 1)
        for suffix in ("weight", "bias")
    ],
    ReplicatedMapping("conv_out.weight", "conv_out.weight"),
    *[
        mapping
        for suffix in ("weight", "bias")
        for mapping in (
            QKVMapping(
                f"transformer.layers.*.self_attention.linear_qkv.{suffix}",
                q=f"layers.*.self_attn.q_proj.{suffix}",
                k=f"layers.*.self_attn.k_proj.{suffix}",
                v=f"layers.*.self_attn.v_proj.{suffix}",
            ),
            AutoMapping(
                f"transformer.layers.*.self_attention.linear_qkv.layer_norm_{suffix}",
                f"layers.*.self_attn_layer_norm.{suffix}",
            ),
            AutoMapping(
                f"transformer.layers.*.self_attention.linear_proj.{suffix}",
                f"layers.*.self_attn.out_proj.{suffix}",
            ),
            AutoMapping(
                f"transformer.layers.*.mlp.linear_fc1.layer_norm_{suffix}",
                f"layers.*.final_layer_norm.{suffix}",
            ),
            AutoMapping(f"transformer.layers.*.mlp.linear_fc1.{suffix}", f"layers.*.fc1.{suffix}"),
            AutoMapping(f"transformer.layers.*.mlp.linear_fc2.{suffix}", f"layers.*.fc2.{suffix}"),
            AutoMapping(f"transformer.final_layernorm.{suffix}", f"ln_post.{suffix}"),
        )
    ],
]

# Qwen3-ASR's MLP projector, with names relative to the projector and to Hugging Face's
# multi_modal_projector. Hugging Face's Qwen3-ASR projector has exactly two linear layers
# (linear_1, linear_2).
PROJECTOR_MAPPINGS = [
    AutoMapping(f"layers.{index}.{suffix}", f"linear_{index + 1}.{suffix}")
    for index in range(2)
    for suffix in ("weight", "bias")
]


def _rebase_mappings(
    mappings: list[MegatronParamMapping],
    megatron_prefix: str,
    hf_old_prefix: str,
    hf_new_prefix: str,
) -> list[MegatronParamMapping]:
    """Return copies of ``mappings`` with the names of a part inside a larger model.

    - Megatron names: ``megatron_prefix`` is added in front.
    - Hugging Face names: a leading ``hf_old_prefix`` becomes ``hf_new_prefix``; names without
      it stay, such as ``lm_head.weight``. An empty ``hf_old_prefix`` adds ``hf_new_prefix``.
    """

    def rebase_hf_name(name: str) -> str:
        """Replace the leading ``hf_old_prefix`` of ``name`` with ``hf_new_prefix``."""
        if not name.startswith(hf_old_prefix):
            return name
        return hf_new_prefix + name.removeprefix(hf_old_prefix)

    rebased = []
    for mapping in mappings:
        megatron_name = megatron_prefix + mapping.megatron_param
        # QKVMapping (q, k, v) and GatedMLPMapping (gate, up) hold several HF names.
        if isinstance(mapping.hf_param, dict):
            hf_names = {key: rebase_hf_name(name) for key, name in mapping.hf_param.items()}
            rebased.append(type(mapping)(megatron_name, **hf_names))
        else:
            rebased.append(type(mapping)(megatron_name, rebase_hf_name(mapping.hf_param)))
    return rebased


class Qwen3ASRConfigReader(HFConfigReader):
    """Reader of Hugging Face's ``Qwen3ASRConfig``, the shape of a released Qwen3-ASR.

    - Encoder: the ``qwen3_asr`` encoder with the fields of ``audio_config``.
    - Projector: Qwen3-ASR's two linear layers, an ``mlp`` from the encoder's ``d_model`` to
      ``output_dim``.
    - LLM: Qwen3 of ``text_config``, with grouped-query attention, RMSNorm on the queries and
      keys, SwiGLU and rotary positions.
    """

    def __init__(self, hf_config: Qwen3ASRConfig) -> None:
        """Check that Megatron's layers can take the LLM of ``hf_config``.

        Raises
        ------
        ValueError
            For an LLM setting that the Megatron arguments of ``build_megatron_args`` do not
            give: an activation other than SiLU, rotary positions other than the default ones
            or with a fractional base, or biases in the attention.
        """
        text_config = hf_config.text_config
        if text_config.hidden_act != "silu":
            raise ValueError(
                f"text_config.hidden_act must be 'silu' for SwiGLU, got {text_config.hidden_act!r}"
            )
        rope_type = text_config.rope_parameters["rope_type"]
        if rope_type != "default":
            raise ValueError(
                f"text_config.rope_parameters['rope_type'] must be 'default', got {rope_type!r}"
            )
        rope_theta = text_config.rope_parameters["rope_theta"]
        if rope_theta != int(rope_theta):
            raise ValueError(
                "text_config.rope_parameters['rope_theta'] must be a whole number for Megatron's "
                f"--rotary-base, got {rope_theta}"
            )
        if text_config.attention_bias:
            raise ValueError("text_config.attention_bias must be False")
        self.hf_config = hf_config

    def build_model_section(self) -> ConfigDict:
        """Build the encoder and projector of Qwen3-ASR and its audio token."""
        audio_config = self.hf_config.audio_config
        return {
            "encoder": {
                "type": "qwen3_asr",
                "num_mel_bins": audio_config.num_mel_bins,
                "d_model": audio_config.d_model,
                "encoder_layers": audio_config.encoder_layers,
                "encoder_attention_heads": audio_config.encoder_attention_heads,
                "encoder_ffn_dim": audio_config.encoder_ffn_dim,
                "downsample_hidden_size": audio_config.downsample_hidden_size,
                "n_window": audio_config.n_window,
                "n_window_infer": audio_config.n_window_infer,
                "activation_function": audio_config.activation_function,
            },
            "projector": {
                "type": "mlp",
                "input_size": audio_config.d_model,
                "output_size": audio_config.output_dim,
                "hidden_size": audio_config.d_model,
                "activation": audio_config.activation_function,
            },
            "audio_token_id": self.hf_config.audio_token_id,
        }

    def build_megatron_args(self) -> ConfigDict:
        """Build the Megatron arguments of Qwen3, the LLM of Qwen3-ASR."""
        text_config = self.hf_config.text_config
        return {
            "num-layers": text_config.num_hidden_layers,
            "hidden-size": text_config.hidden_size,
            "ffn-hidden-size": text_config.intermediate_size,
            "num-attention-heads": text_config.num_attention_heads,
            "group-query-attention": True,
            "num-query-groups": text_config.num_key_value_heads,
            "kv-channels": text_config.head_dim,
            "normalization": "RMSNorm",
            "norm-epsilon": text_config.rms_norm_eps,
            "qk-layernorm": True,
            "swiglu": True,
            "disable-bias-linear": True,
            "position-embedding-type": "rope",
            "rotary-base": int(text_config.rope_parameters["rope_theta"]),
            "max-position-embeddings": text_config.max_position_embeddings,
            "vocab-size": text_config.vocab_size,
            "untie-embeddings-and-output-weights": not self.hf_config.tie_word_embeddings,
        }

    def build_mappings(self) -> list[MegatronParamMapping]:
        """Build the table that ``MappingBridge`` loads the weights of a released Qwen3-ASR with.

        - Encoder: ``ENCODER_MAPPINGS`` under ``model.audio_tower``.
        - Projector: ``PROJECTOR_MAPPINGS`` under ``model.multi_modal_projector``.
        - LLM: Megatron-Bridge's table of Qwen3, under ``model.language_model``.
        """
        audio = f"modality_submodules.{AUDIO_MODALITY}."
        return [
            *_rebase_mappings(
                ENCODER_MAPPINGS, f"{audio}encoders.{ENCODER_NAME}.", "", "model.audio_tower."
            ),
            *_rebase_mappings(
                PROJECTOR_MAPPINGS,
                f"{audio}input_projections.0.",
                "",
                "model.multi_modal_projector.",
            ),
            *_rebase_mappings(
                Qwen3Bridge().mapping_registry().get_all_mappings(),
                "language_model.",
                "model.",
                "model.language_model.",
            ),
        ]
