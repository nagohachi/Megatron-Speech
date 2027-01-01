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
from megatron.core.transformer import MegatronModule, ModuleSpec, TransformerConfig
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules, apply_swiglu_sharded_factory
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.transformer.utils import ensure_metadata_has_dp_cp_group

from megatron_speech.components.activations import ACTIVATIONS
from megatron_speech.components.per_position_linear import PerPositionLinear
from megatron_speech.components.transformer_config import build_component_transformer_config


@dataclass
class MoshiDepthConfig:
    """Shape of ``MoshiDepthTransformer``; the defaults are those of the released Moshi models.

    The fields have the names of Hugging Face's ``MoshiDepthConfig``. ``ffn_dim`` counts the
    features of the gate of the MLP and those that the gate multiplies together.
    """

    hidden_size: int = 1024
    num_hidden_layers: int = 6
    num_attention_heads: int = 16
    ffn_dim: int = 5632
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-8
    num_codebooks: int = 8

    def __post_init__(self) -> None:
        """Raise ValueError for a shape that the layers cannot have."""
        for name in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "ffn_dim",
            "num_codebooks",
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
