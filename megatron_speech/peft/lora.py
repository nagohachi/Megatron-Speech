import math
from dataclasses import dataclass

import torch
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TELayerNormColumnParallelLinear,
    TERowParallelLinear,
)
from megatron.core.tensor_parallel import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    reduce_from_tensor_model_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
)
from megatron.core.tensor_parallel.layers import set_tensor_model_parallel_attributes
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.utils import (
    ensure_metadata_has_dp_cp_group,
    make_sharded_tensors_for_checkpoint,
)

# Linear layers of Megatron's transformer layers that LoRA adapts.
LORA_TARGET_MODULES = ("linear_qkv", "linear_proj", "linear_fc1", "linear_fc2")


@dataclass(frozen=True)
class LoRAConfig:
    """Settings of LoRA, under the names of Hugging Face PEFT's ``LoraConfig``.

    ``target_modules`` names Megatron's linear layers, from ``LORA_TARGET_MODULES``, not the
    projections of Hugging Face's models.
    """

    r: int
    lora_alpha: float
    target_modules: tuple[str, ...] = LORA_TARGET_MODULES

    def __post_init__(self) -> None:
        """Raise ValueError for a rank below 1, no target, or a target that LoRA cannot adapt."""
        if self.r < 1:
            raise ValueError(f"r must be at least 1, got {self.r}")
        if not self.target_modules:
            raise ValueError(f"target_modules must name at least one of {LORA_TARGET_MODULES}")
        unknown_modules = set(self.target_modules) - set(LORA_TARGET_MODULES)
        if unknown_modules:
            raise ValueError(
                f"target_modules={self.target_modules} has {sorted(unknown_modules)}, which are "
                f"not in {LORA_TARGET_MODULES}"
            )


def _calc_num_query_groups_per_rank(config: TransformerConfig, tp_size: int) -> int:
    """Return the number of query groups whose q, k and v linear_qkv holds on one rank."""
    return (config.num_query_groups or config.num_attention_heads) // tp_size


class LoRALinear(torch.nn.Module):
    """Linear layer of a transformer layer with the low-rank update that LoRA trains.

    The output is that of ``base`` plus ``lora_alpha / r * B_i A_i x`` for each projection i that
    Hugging Face keeps as its own linear layer: q, k and v of ``linear_qkv``, and gate and up of
    a gated ``linear_fc1``. The adapter so converts one to one to Hugging Face PEFT's. x is the
    input of the base's matmul: the norm of a base with a fused input norm is computed again here,
    since Transformer Engine does not return it.

    A column-parallel base keeps A whole on every tensor parallel rank and splits each B as its
    weight; a row-parallel base splits A as its weight and keeps B whole. ``lora_a`` holds the A of
    every projection, one after another along the rank dimension.
    """

    def __init__(self, base: torch.nn.Module, name: str, lora_config: LoRAConfig) -> None:
        """Wrap the linear layer ``base``, named ``name`` in its transformer layer.

        A has Hugging Face PEFT's initialization, the same on every tensor parallel rank, and B
        is 0, so the layer first gives the output of ``base``.

        Parameters
        ----------
        base
            ``TELayerNormColumnParallelLinear``, ``TEColumnParallelLinear`` or
            ``TERowParallelLinear``.
        name
            Name of ``base`` in its transformer layer. ``linear_qkv`` gets A and B for each of q,
            k and v, and ``linear_fc1`` of a gated MLP for each of gate and up; other layers get
            one pair.
        lora_config
            Rank and scale of the adapters.

        Raises
        ------
        ValueError
            When ``base`` is not one of the three Transformer Engine layers.
        """
        super().__init__()
        if isinstance(base, (TELayerNormColumnParallelLinear, TEColumnParallelLinear)):
            self.parallel_mode = "column"
        elif isinstance(base, TERowParallelLinear):
            self.parallel_mode = "row"
        else:
            raise ValueError(f"LoRA cannot adapt {name}, a {type(base).__name__}")
        self.base = base
        self.config = base.config
        self.r = lora_config.r
        self.scale = lora_config.lora_alpha / lora_config.r
        tp_size = base.tp_size
        num_output_features, num_input_features = base.weight.shape
        self.name = name

        def list_output_sizes() -> list[int]:
            """List the output features on this rank of each projection of the base."""
            if name == "linear_qkv":
                q_size = self.config.num_attention_heads // tp_size * self.config.kv_channels
                kv_size = (
                    _calc_num_query_groups_per_rank(self.config, tp_size) * self.config.kv_channels
                )
                return [q_size, kv_size, kv_size]
            if name == "linear_fc1" and self.config.gated_linear_unit:
                return [num_output_features // 2] * 2
            return [num_output_features]

        output_sizes = list_output_sizes()
        num_projections = len(output_sizes)

        def build_lora_a() -> torch.Tensor:
            """Initialize A of every projection over all input features, then take this rank's."""
            full_lora_a = torch.empty(
                num_projections * self.r,
                num_input_features * (tp_size if self.parallel_mode == "row" else 1),
                device=base.weight.device,
            )
            for lora_a in full_lora_a.split(self.r):
                torch.nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5))
            if tp_size > 1:
                torch.distributed.broadcast(
                    full_lora_a,
                    torch.distributed.get_global_rank(base.tp_group, 0),
                    group=base.tp_group,
                )
            if self.parallel_mode == "row":
                full_lora_a = full_lora_a.chunk(tp_size, dim=1)[
                    torch.distributed.get_rank(base.tp_group)
                ]
            # DistributedDataParallel broadcasts the parameters, which must be contiguous.
            return full_lora_a.to(base.weight.dtype).contiguous()

        self.lora_a = torch.nn.Parameter(build_lora_a())
        self.lora_b = torch.nn.ParameterList(
            torch.nn.Parameter(
                torch.zeros(size, self.r, device=base.weight.device, dtype=base.weight.dtype)
            )
            for size in output_sizes
        )

        def mark_parallel_params() -> None:
            """Mark the split parameters for Megatron, and the whole ones for sequence parallelism.

            With sequence parallelism, each rank computes the gradients of the whole parameters
            from its part of the sequence, which finalize_model_grads sums over TP.
            """
            if self.parallel_mode == "column":
                for lora_b in self.lora_b:
                    set_tensor_model_parallel_attributes(lora_b, True, 0, 1)
                whole_params = [self.lora_a]
            else:
                set_tensor_model_parallel_attributes(self.lora_a, True, 1, 1)
                whole_params = list(self.lora_b)
            for param in whole_params:
                param.sequence_parallel = self.config.sequence_parallel

        mark_parallel_params()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Add the low-rank update to the output of the base.

        Parameters
        ----------
        x
            ``[sequence, batch, features]``, as the base takes it: with sequence parallelism, a
            column-parallel base takes this rank's part of the sequence, and a row-parallel base
            this rank's part of the features.

        Returns
        -------
        output
            Output of the base with the update, in the base's layout.
        bias
            Bias that the base returns apart from its output, or None, unchanged.
        """
        tp_group = self.base.tp_group

        def normalize_input() -> torch.Tensor:
            """Compute again the norm that a base with a fused input norm applies to ``x``."""
            weight = self.base.layer_norm_weight
            if self.config.layernorm_zero_centered_gamma:
                weight = weight + 1
            if self.config.normalization == "RMSNorm":
                return torch.nn.functional.rms_norm(
                    x, (x.shape[-1],), weight, self.config.layernorm_epsilon
                )
            return torch.nn.functional.layer_norm(
                x, (x.shape[-1],), weight, self.base.layer_norm_bias, self.config.layernorm_epsilon
            )

        def communicate(lora_a_output: torch.Tensor) -> torch.Tensor:
            """Bring ``A x`` of this rank to the tokens and features that B of this rank takes."""
            if self.parallel_mode == "column" and self.config.sequence_parallel:
                return gather_from_sequence_parallel_region(lora_a_output, group=tp_group)
            if self.parallel_mode == "column":
                return copy_to_tensor_model_parallel_region(lora_a_output, group=tp_group)
            if self.config.sequence_parallel:
                return reduce_scatter_to_sequence_parallel_region(lora_a_output, group=tp_group)
            return reduce_from_tensor_model_parallel_region(lora_a_output, group=tp_group)

        def join_projection_outputs(projection_outputs: list[torch.Tensor]) -> torch.Tensor:
            """Join the outputs of the projections in the order of the base's output features."""
            if self.name != "linear_qkv":
                return torch.cat(projection_outputs, dim=-1)
            # Megatron's linear_qkv holds q, k and v of one query group after another.
            leading_shape = projection_outputs[0].shape[:-1]
            num_query_groups_per_rank = _calc_num_query_groups_per_rank(
                self.config, self.base.tp_size
            )
            grouped_outputs = [
                projection_output.reshape(*leading_shape, num_query_groups_per_rank, -1)
                for projection_output in projection_outputs
            ]
            return torch.cat(grouped_outputs, dim=-1).reshape(*leading_shape, -1)

        output, bias = self.base(x)
        if isinstance(self.base, TELayerNormColumnParallelLinear):
            x = normalize_input()
        lora_a_output = communicate(torch.nn.functional.linear(x, self.lora_a))
        update = join_projection_outputs(
            [
                torch.nn.functional.linear(projection_lora_a_output, lora_b)
                for projection_lora_a_output, lora_b in zip(
                    lora_a_output.split(self.r, dim=-1), self.lora_b, strict=True
                )
            ]
        )
        return output + (self.scale * update).to(output.dtype), bias

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: tuple[tuple[int, int, int], ...] = (),
        metadata: dict[str, torch.distributed.ProcessGroup | bool | str] | None = None,
    ) -> ShardedStateDict:
        """Return the base's sharded state, and A and B split over TP as they are held.

        The base's state keeps the keys of the layer without LoRA, both in the checkpoint and in
        the returned dict, so that a checkpoint saved without LoRA loads into the base, and so
        that Megatron's MLP finds a gated linear_fc1 by its keys and saves it as it does without
        LoRA. ``_load_from_state_dict`` moves these keys under ``base.`` when the state loads.
        """
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        sharded_state = self.base.sharded_state_dict(prefix, sharded_offsets, metadata)
        adapter_state = {"lora_a": self.lora_a} | {
            f"lora_b.{index}": lora_b for index, lora_b in enumerate(self.lora_b)
        }
        if self.parallel_mode == "column":
            tensor_parallel_axes = {f"lora_b.{index}": 0 for index in range(len(self.lora_b))}
        else:
            tensor_parallel_axes = {"lora_a": 1}
        sharded_state.update(
            make_sharded_tensors_for_checkpoint(
                adapter_state,
                prefix,
                tensor_parallel_axes,
                sharded_offsets,
                tp_group=self.base.tp_group,
                # Without the group, every data parallel rank would save A and B as the main copy.
                dp_cp_group=metadata["dp_cp_group"],
            )
        )
        return sharded_state

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, int],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Move the base's keys, which carry no ``base.`` in a checkpoint, under ``base.``."""
        for key in [key for key in state_dict if key.startswith(prefix)]:
            name = key.removeprefix(prefix)
            if not name.startswith(("lora_", "base.")):
                state_dict[f"{prefix}base.{name}"] = state_dict.pop(key)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


def apply_lora(module: torch.nn.Module, lora_config: LoRAConfig) -> int:
    """Freeze ``module`` and replace its linear layers of ``lora_config.target_modules`` with LoRA.

    Only A and B of the new layers are then trained.

    Parameters
    ----------
    module
        Module whose layers are replaced in place, such as a transformer block.
    lora_config
        Rank, scale and target layers of the adapters.

    Returns
    -------
    int
        Number of layers replaced.

    Raises
    ------
    ValueError
        When ``module`` already has LoRA, has no layer of ``lora_config.target_modules``, or
        has one that is not a Transformer Engine layer. ``module`` is then left unchanged.
    """
    if any(isinstance(submodule, LoRALinear) for submodule in module.modules()):
        raise ValueError("the module already has LoRA layers; apply_lora adapts a module once")
    target_names = [
        name
        for name, _ in module.named_modules()
        if name.rpartition(".")[2] in lora_config.target_modules
    ]
    if not target_names:
        raise ValueError(f"the module has no layer of target_modules={lora_config.target_modules}")
    # The new layers are built before the module changes, so that a layer that LoRA cannot adapt
    # leaves the module as it was.
    lora_layers = {
        name: LoRALinear(module.get_submodule(name), name.rpartition(".")[2], lora_config)
        for name in target_names
    }
    module.requires_grad_(False)
    for name, lora_layer in lora_layers.items():
        parent_name, _, child_name = name.rpartition(".")
        setattr(module.get_submodule(parent_name), child_name, lora_layer)
    return len(target_names)
