import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import fields
from pathlib import Path
from typing import Self

import torch
from megatron.bridge.models.conversion.param_mapping import (
    ColumnParallelMapping,
    MegatronParamMapping,
    ReplicatedMapping,
    RowParallelMapping,
)
from megatron.bridge.models.hf_pretrained.state import (
    SafeTensorsStateSource,
    StateDict,
    StateSource,
)
from megatron.training.models.gpt import GPTModelConfig

from megatron_speech.components.decoders.moshi_depth import (
    MoshiDepthConfig,
    MoshiDepthDecoderConfig,
)
from megatron_speech.components.encoders.codebook_embedding import CodebookEmbeddingConfig
from megatron_speech.conversion.bridge import SafeTensorsCheckpoint
from megatron_speech.data.moshi import MoshiStreamConfig
from megatron_speech.models.moshi import STREAM_ENCODER_ARGUMENT, MoshiConfig
from megatron_speech.training.config import ConfigDict

# Weights of the depth transformer's attention that Kyutai's checkpoints stack over the
# codebooks, one block of rows per codebook, and the names that moshi's LMModel splits them into.
STACKED_WEIGHT_PATTERN = re.compile(
    r"(depformer\.layers\.\d+\.self_attn\.)(in_proj_weight|out_proj\.weight)"
)
SPLIT_WEIGHT_PATTERN = re.compile(
    r"(depformer\.layers\.\d+\.self_attn\.)(in_projs|out_projs)\.(\d+)\.weight"
)
SPLIT_WEIGHT_NAMES = {"in_proj_weight": "in_projs", "out_proj.weight": "out_projs"}
STACKED_WEIGHT_NAMES = {value: name for name, value in SPLIT_WEIGHT_NAMES.items()}
# Keys of the config.json of a Kyutai checkpoint that moshi's loaders take out before the rest
# goes to LMModel.
NON_LM_CONFIG_KEYS = frozenset(
    {
        "moshi_name",
        "mimi_name",
        "mimi_config_name",
        "tokenizer_name",
        "lora_name",
        "model_type",
        "lm_gen_config",
        "tts_config",
        "stt_config",
        "model_id",
    }
)


class MoshiConfigReader:
    """Reader of the config of a Kyutai checkpoint of Moshi, such as moshiko or J-Moshi.

    It reads the ``LMModel`` settings of the checkpoint's ``config.json`` and builds the Megatron
    arguments of the temporal transformer, Moshi's LLM that reads one step of text and audio at
    a time, and the table that converts the checkpoint's weights.
    """

    def __init__(self, lm_config: ConfigDict) -> None:
        """Check that Megatron's GPT can take the temporal transformer, and the sizes of the rest.

        Raises
        ------
        ValueError
            For a setting that the Megatron arguments of ``build_megatron_args`` do not give: a
            ``gating`` other than ``silu``, a ``norm`` other than ``rms_norm_f32``, a
            ``positional_embedding`` other than ``rope``, attention that is not causal, a
            ``layer_scale``, repeated keys and values (``kv_repeat``) or a bias in the text
            output (``bias_proj``). For a depth transformer that ``MoshiDepthDecoder`` is not:
            one without ``depformer_multi_linear`` and ``depformer_weights_per_step``, with a
            ``depformer_pos_emb`` other than ``none``, or with a setting of its own that differs
            from the temporal transformer's above, a schedule of its weights, low-rank
            embeddings or a ``depformer_norm``. Also for a missing or mistyped size: ``dim``,
            ``num_heads``, ``num_layers``, ``context``, ``text_card``, ``n_q``, ``dep_q``,
            ``card``, ``depformer_dim``, ``depformer_num_heads`` or ``depformer_num_layers``
            that is not an int, a ``depformer_dim_feedforward`` that is neither a positive int nor
            None, a ``dep_q`` outside 1 to ``n_q``, ``delays`` that are not ``n_q + 1`` ints, a
            ``hidden_scale`` that is not a positive number or a ``max_period`` that is not a whole
            number.
        """

        def check_values() -> None:
            """Raise ValueError for a setting of a layer that Moshi's modules do not have."""
            # LMModel's defaults, for the settings that a config may leave out. A depformer_ setting
            # that a config leaves out takes the value of the temporal transformer's, checked here.
            default_values = {
                "causal": True,
                "layer_scale": None,
                "kv_repeat": 1,
                "bias_proj": False,
                "depformer_causal": True,
                "depformer_layer_scale": None,
                "depformer_kv_repeat": 1,
                "depformer_gating": "silu",
                "depformer_multi_linear": False,
                "depformer_weights_per_step": False,
                "depformer_pos_emb": "sin",
                "depformer_weights_per_step_schedule": None,
                "depformer_low_rank_embeddings": None,
                "depformer_norm": None,
            }
            expected_values = {
                **default_values,
                "gating": "silu",
                "norm": "rms_norm_f32",
                "positional_embedding": "rope",
                # MoshiDepthDecoder has an input projection and weights of its own for each
                # codebook, and no position embedding.
                "depformer_multi_linear": True,
                "depformer_weights_per_step": True,
                "depformer_pos_emb": "none",
            }
            for key, expected_value in expected_values.items():
                value = lm_config.get(key, default_values.get(key))
                if value != expected_value:
                    raise ValueError(f"{key} must be {expected_value!r}, got {value!r}")

        def check_sizes() -> None:
            """Raise ValueError for a size that is missing or not of its type."""
            integer_keys = (
                "dim",
                "num_heads",
                "num_layers",
                "context",
                "text_card",
                "n_q",
                "dep_q",
                "card",
                "depformer_dim",
                "depformer_num_heads",
                "depformer_num_layers",
            )
            for key in integer_keys:
                value = lm_config.get(key)
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"{key} must be an int, got {value!r}")
            depformer_dim_feedforward = lm_config.get("depformer_dim_feedforward")
            if depformer_dim_feedforward is not None and (
                isinstance(depformer_dim_feedforward, bool)
                or not isinstance(depformer_dim_feedforward, int)
                or depformer_dim_feedforward < 1
            ):
                raise ValueError(
                    "depformer_dim_feedforward must be a positive int or None, got "
                    f"{depformer_dim_feedforward!r}"
                )
            if not 1 <= lm_config["dep_q"] <= lm_config["n_q"]:
                raise ValueError(
                    f"dep_q must be from 1 to n_q={lm_config['n_q']}, got {lm_config['dep_q']}"
                )
            hidden_scale = lm_config.get("hidden_scale")
            if (
                isinstance(hidden_scale, bool)
                or not isinstance(hidden_scale, int | float)
                or hidden_scale <= 0
            ):
                raise ValueError(f"hidden_scale must be a positive number, got {hidden_scale!r}")
            max_period = lm_config.get("max_period")
            if (
                isinstance(max_period, bool)
                or not isinstance(max_period, int | float)
                or max_period != int(max_period)
            ):
                raise ValueError(
                    f"max_period must be a whole number for --rotary-base, got {max_period!r}"
                )

        def check_delays() -> None:
            """Raise ValueError for delays that are not one int for each stream."""
            delays = lm_config.get("delays")
            if (
                not isinstance(delays, list)
                or len(delays) != lm_config["n_q"] + 1
                or any(isinstance(delay, bool) or not isinstance(delay, int) for delay in delays)
            ):
                raise ValueError(
                    f"delays must be n_q + 1 = {lm_config['n_q'] + 1} ints, one for the text and "
                    f"one for each codebook, got {delays!r}"
                )

        check_values()
        check_sizes()
        check_delays()
        self.lm_config = lm_config

    def build_megatron_args(self) -> ConfigDict:
        """Build the Megatron arguments of the temporal transformer.

        The vocabulary is Kyutai's text embeddings, ``text_card`` tokens and the initial token.
        """
        lm_config = self.lm_config
        dim = lm_config["dim"]
        return {
            "num-layers": lm_config["num_layers"],
            "hidden-size": dim,
            "ffn-hidden-size": _calc_num_gate_features(dim, int(lm_config["hidden_scale"] * dim)),
            "num-attention-heads": lm_config["num_heads"],
            "normalization": "RMSNorm",
            # The epsilon of Kyutai's rms_norm_f32.
            "norm-epsilon": 1e-8,
            "swiglu": True,
            "disable-bias-linear": True,
            "position-embedding-type": "rope",
            "rotary-base": int(lm_config["max_period"]),
            # Kyutai's attention reads the last context steps; in sequences of at most context
            # steps, it reads all the steps before, as Megatron's does.
            "max-position-embeddings": lm_config["context"],
            "vocab-size": lm_config["text_card"] + 1,
            "untie-embeddings-and-output-weights": True,
        }

    def build_stream_config(self) -> MoshiStreamConfig:
        """Build the streams that the data of the checkpoint's model must follow."""
        return MoshiStreamConfig(
            **{
                config_field.name: self.lm_config[config_field.name]
                for config_field in fields(MoshiStreamConfig)
                if config_field.name in self.lm_config
            }
        )

    def build_embedding_config(
        self, make_vocab_size_divisible_by: int = 128
    ) -> CodebookEmbeddingConfig:
        """Build the config of the table of each codebook stream, with the ``card`` codes.

        Parameters
        ----------
        make_vocab_size_divisible_by
            Multiple that the rows of the table are padded to.
        """
        return CodebookEmbeddingConfig(self.lm_config["card"], make_vocab_size_divisible_by)

    def build_decoder_config(
        self, first_codebook_weight_multiplier: float, make_vocab_size_divisible_by: int = 128
    ) -> MoshiDepthDecoderConfig:
        """Build the config of the depth decoder, which predicts the first ``dep_q`` codebooks.

        Parameters
        ----------
        first_codebook_weight_multiplier
            Weight of the loss of the first codebook relative to the others, which the
            checkpoint's config does not give (100 in Kyutai's moshi-finetune).
        make_vocab_size_divisible_by
            Multiple that the rows of the decoder's embedding tables are padded to.
        """
        lm_config = self.lm_config
        depformer_dim = lm_config["depformer_dim"]
        depformer_dim_feedforward = lm_config.get("depformer_dim_feedforward")
        if depformer_dim_feedforward is None:
            # LMModel's default.
            depformer_dim_feedforward = int(lm_config["hidden_scale"] * depformer_dim)
        depth_config = MoshiDepthConfig(
            hidden_size=depformer_dim,
            num_hidden_layers=lm_config["depformer_num_layers"],
            num_attention_heads=lm_config["depformer_num_heads"],
            # The gate's features and as many that it multiplies.
            ffn_dim=2 * _calc_num_gate_features(depformer_dim, depformer_dim_feedforward),
            num_codebooks=lm_config["dep_q"],
            input_size=lm_config["dim"],
            vocab_size=lm_config["text_card"],
            audio_vocab_size=lm_config["card"],
        )
        return MoshiDepthDecoderConfig(
            depth_config,
            self.build_stream_config().audio_stream_names[: lm_config["dep_q"]],
            first_codebook_weight_multiplier,
            make_vocab_size_divisible_by,
        )

    def build_moshi_config(
        self,
        llm_config: GPTModelConfig,
        first_codebook_weight_multiplier: float,
        text_loss_weight: float = 1.0,
        audio_loss_weight: float = 1.0,
        make_vocab_size_divisible_by: int = 128,
    ) -> MoshiConfig:
        """Build the config of ``build_moshi``'s model of the checkpoint.

        Parameters
        ----------
        llm_config
            The temporal transformer, built from the arguments of ``build_megatron_args`` with
            the parallelism and the precision of the run. Its ``vocab_size`` is ``text_card + 1``,
            which the model pads when ``should_pad_vocab`` is set.
        first_codebook_weight_multiplier
            Weight of the loss of the first codebook relative to the others.
        text_loss_weight
            Weight of the text loss in the total loss.
        audio_loss_weight
            Weight of the audio loss in the total loss.
        make_vocab_size_divisible_by
            Multiple that the rows of the codebook tables are padded to.
        """
        dep_q = self.lm_config["dep_q"]
        return MoshiConfig(
            llm_config=llm_config,
            embedding_config=self.build_embedding_config(make_vocab_size_divisible_by),
            decoder_config=self.build_decoder_config(
                first_codebook_weight_multiplier, make_vocab_size_divisible_by
            ),
            user_stream_names=self.build_stream_config().audio_stream_names[dep_q:],
            num_text_output_tokens=self.lm_config["text_card"],
            lm_config=self.lm_config,
            text_loss_weight=text_loss_weight,
            audio_loss_weight=audio_loss_weight,
        )

    def build_mappings(self, stream_names: list[str]) -> list[MegatronParamMapping]:
        """Build the table that ``MappingBridge`` converts the weights of ``build_moshi`` with.

        The names on Kyutai's side are those of ``KyutaiCheckpoint``, which splits the weights
        that the checkpoint stacks over the codebooks.

        Parameters
        ----------
        stream_names
            Codebook streams of the model, in the order of Kyutai's ``emb`` tables: those of
            Moshi's audio, then those of the user's.

        Raises
        ------
        ValueError
            If ``stream_names`` does not have ``n_q`` streams.
        """
        lm_config = self.lm_config
        if len(stream_names) != lm_config["n_q"]:
            raise ValueError(
                f"stream_names must have the n_q={lm_config['n_q']} codebook streams, got "
                f"{stream_names}"
            )
        card = lm_config["card"]
        num_codebooks = lm_config["dep_q"]
        temporal = "language_model.decoder.layers.*."
        depth = "audio_decoder.depth_transformer.transformer.layers.*."
        mappings = [
            KyutaiTableMapping(
                "language_model.embedding.word_embeddings.weight",
                "text_emb.weight",
                lm_config["text_card"] + 1,
            ),
            KyutaiQKVMapping(
                f"{temporal}self_attention.linear_qkv.weight",
                "transformer.layers.*.self_attn.in_proj_weight",
                lm_config["num_heads"],
                interleaved_rotary=True,
            ),
            RowParallelMapping(
                f"{temporal}self_attention.linear_proj.weight",
                "transformer.layers.*.self_attn.out_proj.weight",
            ),
            KyutaiNormMapping(
                f"{temporal}self_attention.linear_qkv.layer_norm_weight",
                "transformer.layers.*.norm1.alpha",
            ),
            KyutaiNormMapping(
                f"{temporal}mlp.linear_fc1.layer_norm_weight", "transformer.layers.*.norm2.alpha"
            ),
            KyutaiGatedMLPMapping(
                f"{temporal}mlp.linear_fc1.weight", "transformer.layers.*.gating.linear_in.weight"
            ),
            RowParallelMapping(
                f"{temporal}mlp.linear_fc2.weight", "transformer.layers.*.gating.linear_out.weight"
            ),
            KyutaiNormMapping("language_model.decoder.final_layernorm.weight", "out_norm.alpha"),
            KyutaiTableMapping(
                "language_model.output_layer.weight", "text_linear.weight", lm_config["text_card"]
            ),
            KyutaiTableMapping(
                "audio_decoder.text_embed_tokens.weight",
                "depformer_text_emb.weight",
                lm_config["text_card"] + 1,
            ),
            KyutaiNormMapping(f"{depth}input_layernorm.weight", "depformer.layers.*.norm1.alpha"),
            KyutaiNormMapping(f"{depth}pre_mlp_layernorm.weight", "depformer.layers.*.norm2.alpha"),
            KyutaiQKVMapping(
                f"{depth}self_attention.linear_qkv.*.weight",
                "depformer.layers.*.self_attn.in_projs.*.weight",
                lm_config["depformer_num_heads"],
                interleaved_rotary=False,
            ),
            RowParallelMapping(
                f"{depth}self_attention.linear_proj.*.weight",
                "depformer.layers.*.self_attn.out_projs.*.weight",
            ),
            KyutaiGatedMLPMapping(
                f"{depth}mlp.linear_fc1.*.weight", "depformer.layers.*.gating.*.linear_in.weight"
            ),
            RowParallelMapping(
                f"{depth}mlp.linear_fc2.*.weight", "depformer.layers.*.gating.*.linear_out.weight"
            ),
            ColumnParallelMapping(
                "audio_decoder.input_projections.*.weight", "depformer_in.*.weight"
            ),
            ColumnParallelMapping("audio_decoder.lm_heads.*.weight", "linears.*.weight"),
        ]
        for index in range(num_codebooks - 1):
            mappings.append(
                KyutaiTableMapping(
                    f"audio_decoder.embed_tokens.{index}.weight",
                    f"depformer_emb.{index}.weight",
                    card + 1,
                )
            )
        for index, name in enumerate(stream_names):
            encoder = f"modality_submodules.{name}.encoders.{STREAM_ENCODER_ARGUMENT.encoder_name}"
            mappings.append(
                KyutaiTableMapping(f"{encoder}.embedding.weight", f"emb.{index}.weight", card + 1)
            )
        return mappings


def _calc_num_gate_features(dim: int, dim_feedforward: int) -> int:
    """Return the features of the gate of Kyutai's ``ActivationGating`` of ``dim_feedforward``.

    The gate has 2/3 of ``dim_feedforward`` features, and 21/8 of ``dim`` when
    ``dim_feedforward`` is 4 times ``dim``.
    """
    return 21 * dim // 8 if dim_feedforward == 4 * dim else 2 * dim_feedforward // 3


class KyutaiQKVMapping(ColumnParallelMapping):
    """Mapping of the q, k and v weights of Kyutai's attention to Megatron's ``linear_qkv``.

    Kyutai holds the q of all heads, then the k and the v; Megatron the q, k and v of each head.
    Kyutai's rotary embedding also rotates the features 2i and 2i + 1 of a head together, and
    Megatron's the features i and i + head_dim / 2, so the rows of q and k are reordered where
    the attention has a rotary embedding (``interleaved_rotary``).
    """

    def __init__(
        self, megatron_param: str, hf_param: str, num_heads: int, interleaved_rotary: bool
    ) -> None:
        """Keep the number of heads and whether the attention has a rotary embedding."""
        super().__init__(megatron_param, hf_param)
        self.num_heads = num_heads
        self.interleaved_rotary = interleaved_rotary

    def resolve(self, captures: tuple[str, ...]) -> Self:
        """Return the mapping of the names with the captured layer numbers."""
        megatron_param, hf_param = self._resolve_names(captures)
        return type(self)(megatron_param, hf_param, self.num_heads, self.interleaved_rotary)

    def hf_to_megatron(
        self, hf_weights: torch.Tensor | None, megatron_module: torch.nn.Module
    ) -> torch.Tensor:
        """Reorder Kyutai's rows as Megatron's, and take this rank's part."""
        if hf_weights is not None:
            qkv = hf_weights.view(3, self.num_heads, -1, hf_weights.size(1))
            if self.interleaved_rotary:
                head_dim = qkv.size(2)
                rotated = qkv[:2].unflatten(2, (head_dim // 2, 2)).transpose(2, 3).flatten(2, 3)
                qkv = torch.cat([rotated, qkv[2:]])
            hf_weights = qkv.transpose(0, 1).flatten(0, 2)
        return super().hf_to_megatron(hf_weights, megatron_module)

    def megatron_to_hf(
        self, megatron_weights: torch.Tensor | None, megatron_module: torch.nn.Module | None
    ) -> dict[str, torch.Tensor]:
        """Gather the rows of all the ranks, and reorder them as Kyutai's."""
        hf_weights = super().megatron_to_hf(megatron_weights, megatron_module)
        for name, weight in hf_weights.items():
            qkv = weight.view(self.num_heads, 3, -1, weight.size(1)).transpose(0, 1)
            if self.interleaved_rotary:
                head_dim = qkv.size(2)
                rotated = qkv[:2].unflatten(2, (2, head_dim // 2)).transpose(2, 3).flatten(2, 3)
                qkv = torch.cat([rotated, qkv[2:]])
            hf_weights[name] = qkv.flatten(0, 2)
        return hf_weights


class KyutaiGatedMLPMapping(ColumnParallelMapping):
    """Mapping of the input weight of Kyutai's gated MLP to Megatron's ``linear_fc1``.

    Kyutai holds the rows of the gate, then those that the gate multiplies. Each rank of
    Megatron holds its part of the gate's rows, then its part of the others.
    """

    def hf_to_megatron(
        self, hf_weights: torch.Tensor | None, megatron_module: torch.nn.Module
    ) -> torch.Tensor:
        """Put each rank's rows of the gate before its other rows, and take this rank's part."""
        if hf_weights is not None:
            hf_weights = (
                hf_weights.view(2, self.tp_size, -1, hf_weights.size(1))
                .transpose(0, 1)
                .flatten(0, 2)
            )
        return super().hf_to_megatron(hf_weights, megatron_module)

    def megatron_to_hf(
        self, megatron_weights: torch.Tensor | None, megatron_module: torch.nn.Module | None
    ) -> dict[str, torch.Tensor]:
        """Gather the rows of all the ranks, with all the rows of the gate first."""
        return {
            name: weight.view(self.tp_size, 2, -1, weight.size(1)).transpose(0, 1).flatten(0, 2)
            for name, weight in super().megatron_to_hf(megatron_weights, megatron_module).items()
        }


class KyutaiNormMapping(ReplicatedMapping):
    """Mapping of the ``[1, 1, dim]`` scale of Kyutai's RMSNorm to Megatron's ``[dim]`` weight."""

    def hf_to_megatron(
        self, hf_weights: torch.Tensor, megatron_module: torch.nn.Module
    ) -> torch.Tensor:
        """Flatten the scale and give it to every rank."""
        return super().hf_to_megatron(hf_weights.flatten(), megatron_module)

    def megatron_to_hf(
        self, megatron_weights: torch.Tensor | None, megatron_module: torch.nn.Module | None
    ) -> dict[str, torch.Tensor]:
        """Return the weight in Kyutai's shape."""
        return {
            name: weight.view(1, 1, -1)
            for name, weight in super().megatron_to_hf(megatron_weights, megatron_module).items()
        }


class KyutaiTableMapping(ColumnParallelMapping):
    """Mapping of an embedding table or output layer of Kyutai to one that Megatron pads.

    Megatron's table has more rows than Kyutai's ``num_rows``, such as a multiple of
    ``make_vocab_size_divisible_by``. The rows that Megatron adds are zeros, and the export
    leaves them out.
    """

    def __init__(self, megatron_param: str, hf_param: str, num_rows: int) -> None:
        """Keep the number of rows of Kyutai's table."""
        super().__init__(megatron_param, hf_param)
        self.num_rows = num_rows

    def resolve(self, captures: tuple[str, ...]) -> Self:
        """Return the mapping of the names with the captured numbers."""
        megatron_param, hf_param = self._resolve_names(captures)
        return type(self)(megatron_param, hf_param, self.num_rows)

    def hf_to_megatron(
        self, hf_weights: torch.Tensor | None, megatron_module: torch.nn.Module
    ) -> torch.Tensor:
        """Pad Kyutai's rows with zeros to the rows of all the ranks, and take this rank's part."""
        if hf_weights is not None:
            if hf_weights.size(0) != self.num_rows:
                raise ValueError(
                    f"{self.hf_param} has {hf_weights.size(0)} rows, not the {self.num_rows} "
                    "of the config"
                )
            num_rows = megatron_module.weight.size(0) * self.tp_size
            hf_weights = torch.nn.functional.pad(hf_weights, (0, 0, 0, num_rows - self.num_rows))
        return super().hf_to_megatron(hf_weights, megatron_module)

    def megatron_to_hf(
        self, megatron_weights: torch.Tensor | None, megatron_module: torch.nn.Module | None
    ) -> dict[str, torch.Tensor]:
        """Gather the rows of all the ranks, without the rows that Megatron adds."""
        return {
            name: weight[: self.num_rows]
            for name, weight in super().megatron_to_hf(megatron_weights, megatron_module).items()
        }


class KyutaiStateSource(StateSource):
    """Weights of a Kyutai checkpoint of Moshi, with the stacked weights split by codebook.

    Kyutai's checkpoints stack the attention weights of the depth transformer over its
    ``num_codebooks`` positions: ``depformer.layers.{l}.self_attn.in_proj_weight`` holds the
    rows of every position. This source gives them as moshi's ``LMModel`` splits them on
    loading, ``in_projs.{position}.weight`` and ``out_projs.{position}.weight``, and stacks them
    back when it saves.
    """

    def __init__(self, source: SafeTensorsStateSource, num_codebooks: int) -> None:
        """Keep the checkpoint's weights and the number of positions that they stack."""
        self.source = source
        self.num_codebooks = num_codebooks
        self.last_stacked_name: str | None = None
        self.last_stacked: torch.Tensor | None = None

    def get_all_keys(self) -> list[str]:
        """Return the names of the weights, with the split names for the stacked ones."""
        keys = []
        for key in self.source.get_all_keys():
            match = STACKED_WEIGHT_PATTERN.fullmatch(key)
            if match is None:
                keys.append(key)
                continue
            split_name = SPLIT_WEIGHT_NAMES[match[2]]
            keys.extend(
                f"{match[1]}{split_name}.{position}.weight"
                for position in range(self.num_codebooks)
            )
        return keys

    def load_tensors(self, keys: list[str]) -> dict[str, torch.Tensor]:
        """Load the weights of ``keys``, reading each stacked one once for its positions."""
        other_keys = []
        positions_by_name: dict[str, dict[str, int]] = {}
        for key in keys:
            match = SPLIT_WEIGHT_PATTERN.fullmatch(key)
            if match is None:
                other_keys.append(key)
            else:
                stacked_name = f"{match[1]}{STACKED_WEIGHT_NAMES[match[2]]}"
                positions_by_name.setdefault(stacked_name, {})[key] = int(match[3])
        tensors = self.source.load_tensors(other_keys) if other_keys else {}
        for stacked_name, positions in positions_by_name.items():
            # Megatron-Bridge reads one key at a time, the positions of a weight one after
            # another, so the last stacked weight is kept for the next positions.
            if self.last_stacked_name != stacked_name:
                self.last_stacked_name = stacked_name
                self.last_stacked = self.source[stacked_name]
            stacked = self.last_stacked
            split = stacked.view(self.num_codebooks, -1, stacked.size(1))
            tensors.update({key: split[position] for key, position in positions.items()})
        return tensors

    def save_generator(
        self, generator: Iterable[tuple[str, torch.Tensor]], output_path: Path
    ) -> set[str]:
        """Save the weights of ``generator`` as the checkpoint's files, stacking the split ones.

        Returns
        -------
        set[str]
            The files written, as ``SafeTensorsStateSource.save_generator`` returns them.
        """

        def stack_split_weights() -> Iterator[tuple[str, torch.Tensor]]:
            """Yield the weights, each stacked one once all its positions have come.

            Raises
            ------
            ValueError
                If a split weight is at a position that the weights do not stack, or if a
                stacked weight lacks some positions when ``generator`` ends.
            """
            positions_by_name: dict[str, dict[int, torch.Tensor]] = {}
            for name, tensor in generator:
                match = SPLIT_WEIGHT_PATTERN.fullmatch(name)
                if match is None:
                    yield name, tensor
                    continue
                stacked_name = f"{match[1]}{STACKED_WEIGHT_NAMES[match[2]]}"
                position = int(match[3])
                if position >= self.num_codebooks:
                    raise ValueError(
                        f"{name} is at position {position}, but the weights stack "
                        f"{self.num_codebooks} positions"
                    )
                positions = positions_by_name.setdefault(stacked_name, {})
                positions[position] = tensor
                if len(positions) == self.num_codebooks:
                    yield stacked_name, torch.cat([positions[p] for p in range(self.num_codebooks)])
                    del positions_by_name[stacked_name]
            if positions_by_name:
                received_positions = {
                    name: sorted(positions) for name, positions in positions_by_name.items()
                }
                raise ValueError(
                    f"stacked weights lack some of their {self.num_codebooks} positions; got "
                    f"only the positions {received_positions}"
                )

        return self.source.save_generator(stack_split_weights(), output_path)


class KyutaiCheckpoint(SafeTensorsCheckpoint):
    """Kyutai checkpoint of Moshi, such as moshiko, that ``MappingBridge`` reads and writes.

    Its weights are those of ``KyutaiStateSource``, with the names of ``build_mappings``.
    """

    def __init__(self, path: Path, num_codebooks: int) -> None:
        """Index the weights of the safetensors files in ``path``, ``dep_q`` of the config."""
        super().__init__(path)
        self.state = StateDict(KyutaiStateSource(SafeTensorsStateSource(path), num_codebooks))

    @staticmethod
    def read_lm_config(path: Path) -> ConfigDict | None:
        """Return the ``LMModel`` settings of the ``config.json`` in ``path``, if it has one.

        moshiko and some other checkpoints have no ``config.json``; moshi's loaders then take the
        settings of Moshi 7B.
        """
        config_path = path / "config.json"
        if not config_path.is_file():
            return None
        config = json.loads(config_path.read_text())
        return {key: value for key, value in config.items() if key not in NON_LM_CONFIG_KEYS}
