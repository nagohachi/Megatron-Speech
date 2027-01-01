import math
from dataclasses import dataclass
from functools import partial

import torch
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TEDotProductAttention,
    TENorm,
    TERowParallelLinear,
)
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import (
    VocabParallelEmbedding,
    gather_from_tensor_model_parallel_region,
    vocab_parallel_cross_entropy,
)
from megatron.core.transformer import MegatronModule, ModuleSpec, TransformerConfig
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules, apply_swiglu_sharded_factory
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.transformer.utils import ensure_metadata_has_dp_cp_group

from megatron_speech.components.activations import ACTIVATIONS
from megatron_speech.components.containers import ShardedModuleList
from megatron_speech.components.per_position_linear import PerPositionLinear
from megatron_speech.components.transformer_config import build_component_transformer_config


@dataclass
class MoshiDepthConfig:
    """Shape of ``MoshiDepthTransformer``; the defaults are those of the released Moshi models.

    The fields have the names of Hugging Face's ``MoshiDepthConfig``. ``ffn_dim`` counts the
    features of the gate of the MLP and those that the gate multiplies together. ``input_size``
    is the hidden size of the temporal transformer, ``vocab_size`` the number of text tokens and
    ``audio_vocab_size`` the number of codes of a codebook; ``MoshiDepthDecoder`` reads them.
    """

    hidden_size: int = 1024
    num_hidden_layers: int = 6
    num_attention_heads: int = 16
    ffn_dim: int = 5632
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-8
    num_codebooks: int = 8
    input_size: int = 4096
    vocab_size: int = 32000
    audio_vocab_size: int = 2048

    def __post_init__(self) -> None:
        """Raise ValueError for a shape that the layers cannot have."""
        for name in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "ffn_dim",
            "num_codebooks",
            "input_size",
            "vocab_size",
            "audio_vocab_size",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError(
                f"hidden_size={self.hidden_size} is not a multiple of "
                f"num_attention_heads={self.num_attention_heads}"
            )
        if self.ffn_dim % 2:
            raise ValueError(f"ffn_dim must be even, got {self.ffn_dim}")
        if self.hidden_act not in ACTIVATIONS:
            raise ValueError(f"hidden_act={self.hidden_act!r} is not one of {sorted(ACTIVATIONS)}")


class PerPositionGatedMLP(MLP):
    """Gated MLP of the depth transformer, whose linear layers are ``PerPositionLinear``.

    On each tensor parallel rank, the weights of ``linear_fc1`` hold the rank's features of the
    gate and then those that the gate multiplies. ``MLP`` saves the two parts apart only for a
    weight named ``linear_fc1.weight``; this class does so for the weight of every position, so
    that a checkpoint can be loaded with another tensor parallel size.
    """

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: tuple[tuple[int, int, int], ...] = (),
        metadata: dict[str, torch.distributed.ProcessGroup | bool | str] | None = None,
    ) -> ShardedStateDict:
        """Build the sharded state dict with both parts of each ``linear_fc1`` weight apart."""
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        for position in range(len(self.linear_fc1)):
            key = f"{prefix}linear_fc1.{position}.weight"
            sharded_state_dict[key] = apply_swiglu_sharded_factory(
                sharded_state_dict[key],
                sharded_offsets,
                metadata.get("singleton_local_shards", False),
                tp_group=self.tp_group,
                dp_group=metadata["dp_cp_group"],
            )
        return sharded_state_dict


class MoshiDepthTransformer(MegatronModule):
    """Transformer with which Moshi predicts the codebooks of one audio frame, one after another.

    Its sequence is the codebooks of a frame, and every frame is a sequence of its own. Each
    codebook has separate weights in the attention and the MLP, while the RMSNorms are shared.
    The attention is causal, without position embeddings, and there is no norm after the last
    layer, as in Kyutai's ``moshi`` package.
    """

    def __init__(
        self,
        depth_config: MoshiDepthConfig,
        llm_config: TransformerConfig,
        pg_collection: ProcessGroupCollection | None = None,
    ) -> None:
        """Build the layers with the tensor parallelism and precision of ``llm_config``.

        Parameters
        ----------
        depth_config
            Shape of the layers.
        llm_config
            Config of the LLM that the depth transformer belongs to.
        pg_collection
            Process groups of the LLM. None takes those of Megatron's ``parallel_state``.

        Raises
        ------
        ValueError
            If the tensor parallel ranks cannot split the attention heads or the MLP, or if
            ``pg_collection`` has another number of them than ``llm_config``.
        """
        tp_size = llm_config.tensor_model_parallel_size
        ffn_hidden_size = depth_config.ffn_dim // 2
        num_codebooks = depth_config.num_codebooks

        def check_config() -> None:
            """Raise ValueError for a config that cannot be built on ``tp_size`` ranks."""
            if pg_collection is not None and pg_collection.tp.size() != tp_size:
                raise ValueError(
                    f"pg_collection.tp has {pg_collection.tp.size()} ranks, but "
                    f"llm_config.tensor_model_parallel_size is {tp_size}"
                )
            if depth_config.num_attention_heads % tp_size:
                raise ValueError(
                    f"num_attention_heads={depth_config.num_attention_heads} cannot be split "
                    f"over {tp_size} tensor parallel ranks"
                )
            if ffn_hidden_size % tp_size:
                raise ValueError(
                    f"half of ffn_dim={depth_config.ffn_dim} cannot be split over {tp_size} "
                    "tensor parallel ranks"
                )

        def build_layer_spec() -> ModuleSpec:
            """Build the spec of a layer with separate weights for each codebook."""
            column_parallel_linear = partial(
                PerPositionLinear, TEColumnParallelLinear, num_codebooks
            )
            row_parallel_linear = partial(PerPositionLinear, TERowParallelLinear, num_codebooks)
            return ModuleSpec(
                module=TransformerLayer,
                submodules=TransformerLayerSubmodules(
                    input_layernorm=TENorm,
                    self_attention=ModuleSpec(
                        module=SelfAttention,
                        params={"attn_mask_type": AttnMaskType.causal},
                        submodules=SelfAttentionSubmodules(
                            linear_qkv=column_parallel_linear,
                            core_attention=TEDotProductAttention,
                            linear_proj=row_parallel_linear,
                        ),
                    ),
                    self_attn_bda=get_bias_dropout_add,
                    pre_mlp_layernorm=TENorm,
                    mlp=partial(
                        PerPositionGatedMLP.as_mlp_submodule,
                        submodules=MLPSubmodules(
                            linear_fc1=column_parallel_linear, linear_fc2=row_parallel_linear
                        ),
                    ),
                    mlp_bda=get_bias_dropout_add,
                ),
            )

        check_config()
        config = build_component_transformer_config(
            llm_config,
            num_layers=depth_config.num_hidden_layers,
            hidden_size=depth_config.hidden_size,
            num_attention_heads=depth_config.num_attention_heads,
            ffn_hidden_size=ffn_hidden_size,
            normalization="RMSNorm",
            layernorm_epsilon=depth_config.rms_norm_eps,
            add_bias_linear=False,
            gated_linear_unit=True,
            activation_func=ACTIVATIONS[depth_config.hidden_act],
        )
        super().__init__(config=config)
        self.transformer = TransformerBlock(
            config=config,
            spec=build_layer_spec(),
            post_layer_norm=False,
            pre_process=True,
            post_process=True,
            pg_collection=pg_collection,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the layers to the codebooks of every frame.

        Parameters
        ----------
        hidden_states
            ``[num_codebooks, num_frames, hidden_size]``. ``num_frames`` may be 0, for a batch
            without audio.

        Returns
        -------
        torch.Tensor
            Output of the last layer, ``[num_codebooks, num_frames, hidden_size]``.
        """
        num_frames = hidden_states.size(1)
        if num_frames == 0:
            # Transformer Engine fails on an empty batch. A frame of zeros, which the slice
            # below removes, gives every parameter a gradient of 0.
            hidden_states = hidden_states.new_zeros(hidden_states.size(0), 1, hidden_states.size(2))
        output = self.transformer(hidden_states=hidden_states, attention_mask=None)
        return output[:, :num_frames]


@dataclass
class MoshiDepthDecoderConfig:
    """Settings of ``MoshiDepthDecoder``.

    - ``depth_config``: shape of the depth transformer and of its embeddings and output layers.
    - ``stream_names``: streams of the codebooks, in the order in which the decoder predicts
      them, one for each of ``depth_config.num_codebooks``.
    - ``first_codebook_weight_multiplier``: weight of the loss of the first codebook, Moshi's
      semantic codebook, relative to the others (100 in Kyutai's moshi-finetune).
    - ``make_vocab_size_divisible_by``: multiple that the rows of the embedding tables are
      padded to. Unlike Megatron's setting of the same name, it is not multiplied by the tensor
      parallel size, so that the tables have the same shape with every tensor parallel size.
      Optimizer states, which load only with the shape they were saved with, then do so too.
    """

    depth_config: MoshiDepthConfig
    stream_names: list[str]
    first_codebook_weight_multiplier: float = 1.0
    make_vocab_size_divisible_by: int = 128

    def __post_init__(self) -> None:
        """Raise ValueError for streams that do not match the codebooks, or an invalid number."""
        num_codebooks = self.depth_config.num_codebooks
        if len(self.stream_names) != num_codebooks:
            raise ValueError(
                f"stream_names has {len(self.stream_names)} streams, but depth_config has "
                f"num_codebooks={num_codebooks}"
            )
        if len(set(self.stream_names)) != num_codebooks:
            raise ValueError(f"stream_names has a stream twice: {self.stream_names}")
        if self.first_codebook_weight_multiplier < 0:
            raise ValueError(
                "first_codebook_weight_multiplier must not be negative, got "
                f"{self.first_codebook_weight_multiplier}"
            )
        if self.make_vocab_size_divisible_by < 1:
            raise ValueError(
                "make_vocab_size_divisible_by must be at least 1, got "
                f"{self.make_vocab_size_divisible_by}"
            )


class MoshiDepthDecoder(MegatronModule):
    """Audio decoder of ``MultiStreamMimoModel`` that predicts Moshi's codebooks one by one.

    It computes the loss of the codebooks as Kyutai's ``LMModel.forward_depformer_training`` and
    moshi-finetune do. For each frame, the input of codebook k is the LLM's output projected
    with the weights of k, plus the embedding of the text token that the frame predicts for
    k = 0, or of the value of codebook k - 1 for k > 0. The depth transformer reads these
    inputs, and the output layer of each codebook gives its logits. As in Kyutai's training
    code, where the id -1 gives a zero embedding, the embedding of codebook k - 1 is zero at the
    frames where it is absent.

    The output layers and the embedding tables are split by rows over the tensor parallel
    ranks, with the rows of the tables padded to a multiple of ``make_vocab_size_divisible_by``.
    """

    def __init__(
        self,
        decoder_config: MoshiDepthDecoderConfig,
        llm_config: TransformerConfig,
        pg_collection: ProcessGroupCollection | None = None,
    ) -> None:
        """Build the layers with the tensor parallelism and precision of ``llm_config``.

        Raises
        ------
        ValueError
            If the tensor parallel ranks cannot split ``audio_vocab_size`` or
            ``make_vocab_size_divisible_by``, or for the reasons of ``MoshiDepthTransformer``.
        """
        depth_config = decoder_config.depth_config
        tp_size = llm_config.tensor_model_parallel_size
        row_multiple = decoder_config.make_vocab_size_divisible_by

        def check_config() -> None:
            """Raise ValueError for output layers or tables that ``tp_size`` ranks cannot split."""
            for name, value in (
                ("audio_vocab_size", depth_config.audio_vocab_size),
                ("make_vocab_size_divisible_by", row_multiple),
            ):
                if value % tp_size:
                    raise ValueError(
                        f"{name}={value} cannot be split over {tp_size} tensor parallel ranks"
                    )

        def build_table(num_codes: int) -> VocabParallelEmbedding:
            """Build the table of ``num_codes`` codes and Moshi's initial token, the last row.

            The rows are padded to a multiple of ``row_multiple``.
            """
            return VocabParallelEmbedding(
                math.ceil((num_codes + 1) / row_multiple) * row_multiple,
                depth_config.hidden_size,
                init_method=config.init_method,
                config=config,
                tp_group=self.tp_group,
            )

        check_config()
        depth_transformer = MoshiDepthTransformer(depth_config, llm_config, pg_collection)
        config = depth_transformer.config
        super().__init__(config=config)
        self.stream_names = decoder_config.stream_names
        self.first_codebook_weight_multiplier = decoder_config.first_codebook_weight_multiplier
        self.tp_group = pg_collection.tp if pg_collection is not None else None
        num_codebooks = depth_config.num_codebooks
        build_linear = partial(
            PerPositionLinear,
            TEColumnParallelLinear,
            num_codebooks,
            config=config,
            bias=False,
            init_method=config.init_method,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.input_projections = build_linear(depth_config.input_size, depth_config.hidden_size)
        self.text_embed_tokens = build_table(depth_config.vocab_size)
        # The last codebook is no input, since no codebook comes after it.
        self.embed_tokens = ShardedModuleList(
            build_table(depth_config.audio_vocab_size) for _ in range(num_codebooks - 1)
        )
        self.depth_transformer = depth_transformer
        self.lm_heads = build_linear(depth_config.hidden_size, depth_config.audio_vocab_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        text_targets: torch.Tensor,
        audio_targets: dict[str, torch.Tensor],
        audio_target_masks: dict[str, torch.Tensor],
        audio_present_masks: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Calculate the loss of the codebooks at the frames that the LLM's outputs predict.

        Parameters
        ----------
        hidden_states
            LLM's outputs ``[num_frames, input_size]``, one for each frame.
        text_targets
            ``[num_frames]`` text token that each frame predicts, from 0 to ``vocab_size``,
            Moshi's initial token.
        audio_targets
            ``[num_frames]`` codes of the frames, from 0 to ``audio_vocab_size``, Moshi's initial
            token, for each stream of ``stream_names``.
        audio_target_masks
            ``[num_frames]`` bool of each stream, True where its code is a target.
        audio_present_masks
            ``[num_frames]`` bool of each stream, True where the stream is present, where its
            code is read as the input of the next codebook.

        Returns
        -------
        torch.Tensor
            Cross entropy of the targets, weighted by ``first_codebook_weight_multiplier`` for
            the first codebook and by 1 for the others, and divided by the sum of the weights,
            or 0 without targets.
        """
        codes = torch.stack([audio_targets[name] for name in self.stream_names])
        target_masks = torch.stack([audio_target_masks[name] for name in self.stream_names])
        present_masks = torch.stack([audio_present_masks[name] for name in self.stream_names])
        if hidden_states.size(0) == 0:
            # Transformer Engine fails on an empty batch. A frame that is no target and where
            # no stream is present adds 0 to the loss and to every gradient.
            hidden_states = hidden_states.new_zeros(1, hidden_states.size(1))
            text_targets = text_targets.new_zeros(1)
            codes = codes.new_zeros(codes.size(0), 1)
            target_masks = target_masks.new_zeros(target_masks.size(0), 1)
            present_masks = present_masks.new_zeros(present_masks.size(0), 1)
        num_codebooks = codes.size(0)
        projected_states, _ = self.input_projections(hidden_states.expand(num_codebooks, -1, -1))
        projected_states = gather_from_tensor_model_parallel_region(
            projected_states, group=self.tp_group
        )
        code_embeddings = [
            torch.where(present_masks[index, :, None], embedding(codes[index]), 0)
            for index, embedding in enumerate(self.embed_tokens)
        ]
        token_embeddings = torch.stack([self.text_embed_tokens(text_targets), *code_embeddings])
        output_states = self.depth_transformer(projected_states + token_embeddings)
        logits, _ = self.lm_heads(output_states)
        losses = vocab_parallel_cross_entropy(
            logits.float(), torch.where(target_masks, codes, 0), tp_group=self.tp_group
        )
        weights = target_masks.float()
        weights[0] *= self.first_codebook_weight_multiplier
        weight_sum = weights.sum()
        # Dividing by 1 where the weights sum to 0 keeps the loss and its gradients at 0.
        return (losses * weights).sum() / torch.where(weight_sum > 0, weight_sum, 1)
