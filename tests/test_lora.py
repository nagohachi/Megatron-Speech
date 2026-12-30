import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, get_args

import pytest
import torch
from megatron.bridge.models.conversion.param_mapping import merge_qkv_weights
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TENorm,
    TERowParallelLinear,
)
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_layer import TransformerLayer

from megatron_speech.peft.lora import LORA_TARGET_MODULES, LoRAConfig, LoRALinear, apply_lora
from tests.hf_reference import take_rank0_path
from tests.numerical_error import TOLERANCES, WITH_DTYPES, calc_relative_error

pytestmark = pytest.mark.gpu
logger = logging.getLogger(__name__)

LORA_CONFIG = LoRAConfig(r=4, lora_alpha=8.0)
SEQUENCE_LENGTH = 8
# Layers that TE splits over their input features; the others split over their outputs.
ROW_PARALLEL_LAYER_NAMES = ("linear_proj", "linear_fc2")
BATCH_SIZE = 2
# "llm" is a layer like Qwen3's, "encoder" one like Qwen3-ASR's encoder, and "separate-norm" the
# LLM's layer with its norms as layers of their own, so that the linear layers that LoRA adapts
# are TEColumnParallelLinear without a fused norm.
type LayerKind = Literal["llm", "encoder", "separate-norm"]
WITH_LAYER_KINDS = pytest.mark.parametrize("layer_kind", get_args(LayerKind.__value__))


@dataclass
class FullAdapter:
    """A and B of each projection of a linear layer, over all its features, as Hugging Face
    PEFT holds them: ``lora_a[i]`` is ``[r, num_input_features]`` and ``lora_b[i]`` is
    ``[num_output_features, r]``."""

    lora_a: list[torch.Tensor]
    lora_b: list[torch.Tensor]


@dataclass
class LayerOutputs:
    """Output of a transformer layer, the gradient of its input, and the gradients of A and B of
    each adapted linear layer on this rank, keyed by ``"<layer name>.lora_a"`` and
    ``"<layer name>.lora_b.<i>"``."""

    output: torch.Tensor
    input_gradient: torch.Tensor
    adapter_gradients: dict[str, torch.Tensor]


def build_transformer_config(
    layer_kind: LayerKind, dtype: torch.dtype, tensor_parallel_size: int, sequence_parallel: bool
) -> TransformerConfig:
    """Build the config of a small transformer layer of ``layer_kind``."""
    if layer_kind in ("llm", "separate-norm"):
        kind_settings = {
            "num_query_groups": 2,
            "normalization": "RMSNorm",
            "gated_linear_unit": True,
            "activation_func": torch.nn.functional.silu,
            "add_bias_linear": False,
        }
    elif layer_kind == "encoder":
        kind_settings = {
            "normalization": "LayerNorm",
            # Zero-centered, so that both ways of reading a norm weight are tested.
            "layernorm_zero_centered_gamma": True,
            "add_bias_linear": True,
        }
    else:
        raise ValueError(f"layer_kind={layer_kind!r} is not one of {get_args(LayerKind.__value__)}")
    return TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        ffn_hidden_size=96,
        kv_channels=16,
        tensor_model_parallel_size=tensor_parallel_size,
        sequence_parallel=sequence_parallel,
        params_dtype=dtype,
        bf16=dtype == torch.bfloat16,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        **kind_settings,
    )


def build_layer(config: TransformerConfig, layer_kind: LayerKind) -> TransformerLayer:
    """Build a transformer layer with Megatron's Transformer Engine spec and random weights.

    The norm weights and biases are random too, as Megatron initializes them to constants that
    would hide their use in LoRA's norm.
    """
    torch.manual_seed(0)
    model_parallel_cuda_manual_seed(0)
    layer_spec = get_gpt_layer_with_transformer_engine_spec()
    if layer_kind == "encoder":
        layer_spec.submodules.self_attention.params["attn_mask_type"] = AttnMaskType.no_mask
    if layer_kind == "separate-norm":
        layer_spec.submodules.input_layernorm = TENorm
        layer_spec.submodules.self_attention.submodules.linear_qkv = TEColumnParallelLinear
        layer_spec.submodules.pre_mlp_layernorm = TENorm
        layer_spec.submodules.mlp = ModuleSpec(
            module=MLP,
            submodules=MLPSubmodules(
                linear_fc1=TEColumnParallelLinear, linear_fc2=TERowParallelLinear
            ),
        )
    layer = build_module(layer_spec, config=config, layer_number=1).cuda()
    with torch.no_grad():
        for name, param in layer.named_parameters():
            if name.endswith(("layer_norm_weight", "layernorm.weight")):
                param.normal_(0.0 if config.layernorm_zero_centered_gamma else 1.0, 0.1)
            elif name.endswith(("layer_norm_bias", "layernorm.bias")):
                param.normal_(0.0, 0.1)
    return layer


def build_full_input(config: TransformerConfig) -> torch.Tensor:
    """Build the random fp32 ``[sequence, batch, hidden]`` input of a layer on the CPU."""
    generator = torch.Generator().manual_seed(3)
    return torch.randn(SEQUENCE_LENGTH, BATCH_SIZE, config.hidden_size, generator=generator)


@pytest.fixture(name="reference_config")
def build_reference_config(
    layer_kind: LayerKind, tensor_parallel_size: int, sequence_parallel: bool
) -> TransformerConfig:
    """Build the fp32 config of the reference layer."""
    return build_transformer_config(
        layer_kind, torch.float32, tensor_parallel_size, sequence_parallel
    )


@pytest.fixture(name="reference_layer")
def build_reference_layer(
    reference_config: TransformerConfig, layer_kind: LayerKind
) -> TransformerLayer:
    """Build the fp32 layer without LoRA that the reference runs."""
    return build_layer(reference_config, layer_kind)


@pytest.fixture(name="full_adapters")
def build_full_adapters(
    reference_config: TransformerConfig, dtype: torch.dtype
) -> dict[str, FullAdapter]:
    """Build random A and B of every adapted linear layer, the same on every rank.

    B is not 0, as LoRA initializes it, so that the update shows in the outputs. The values are
    rounded to ``dtype``, so that the layer under test and the reference hold the same ones.
    """
    hidden_size = reference_config.hidden_size
    num_query_groups = reference_config.num_query_groups or reference_config.num_attention_heads
    q_size = reference_config.num_attention_heads * reference_config.kv_channels
    kv_size = num_query_groups * reference_config.kv_channels
    fc1_output_sizes = [reference_config.ffn_hidden_size] * (
        2 if reference_config.gated_linear_unit else 1
    )
    projection_shapes = {
        "self_attention.linear_qkv": [
            (q_size, hidden_size),
            (kv_size, hidden_size),
            (kv_size, hidden_size),
        ],
        "self_attention.linear_proj": [(hidden_size, q_size)],
        "mlp.linear_fc1": [(size, hidden_size) for size in fc1_output_sizes],
        "mlp.linear_fc2": [(hidden_size, reference_config.ffn_hidden_size)],
    }
    generator = torch.Generator().manual_seed(2)

    def build_random(shape: tuple[int, int]) -> torch.Tensor:
        """Build a random matrix of ``shape``, rounded to ``dtype``, in fp32 on the GPU."""
        return (0.1 * torch.randn(shape, generator=generator)).to(dtype).float().cuda()

    return {
        name: FullAdapter(
            lora_a=[build_random((LORA_CONFIG.r, num_inputs)) for _, num_inputs in shapes],
            lora_b=[build_random((num_outputs, LORA_CONFIG.r)) for num_outputs, _ in shapes],
        )
        for name, shapes in projection_shapes.items()
    }


@pytest.fixture(name="lora_layer")
def build_lora_layer(
    reference_config: TransformerConfig,
    dtype: torch.dtype,
    layer_kind: LayerKind,
    reference_layer: TransformerLayer,
    full_adapters: dict[str, FullAdapter],
    tensor_parallel_size: int,
) -> TransformerLayer:
    """Build the layer in ``dtype`` with the reference's weights, LoRA, and this rank's part of
    the adapters."""
    config = replace(reference_config, params_dtype=dtype, bf16=dtype == torch.bfloat16)
    layer = build_layer(config, layer_kind)
    reference_weights = reference_layer.state_dict()
    with torch.no_grad():
        for name, value in layer.state_dict().items():
            if isinstance(value, torch.Tensor) and name in reference_weights:
                value.copy_(reference_weights[name])
    apply_lora(layer, LORA_CONFIG)
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    with torch.no_grad():
        for name, full_adapter in full_adapters.items():
            lora_linear = layer.get_submodule(name)
            if lora_linear.parallel_mode == "column":
                lora_linear.lora_a.copy_(torch.cat(full_adapter.lora_a))
                for lora_b, full_lora_b in zip(
                    lora_linear.lora_b, full_adapter.lora_b, strict=True
                ):
                    lora_b.copy_(full_lora_b.chunk(tensor_parallel_size)[tp_rank])
            else:
                lora_linear.lora_a.copy_(
                    full_adapter.lora_a[0].chunk(tensor_parallel_size, dim=1)[tp_rank]
                )
                lora_linear.lora_b[0].copy_(full_adapter.lora_b[0])
    return layer


@pytest.fixture(name="layer_input")
def build_layer_input(
    reference_config: TransformerConfig, tensor_parallel_size: int
) -> torch.Tensor:
    """Build the fp32 ``[sequence, batch, hidden]`` input, split over TP with sequence
    parallelism."""
    full_input = build_full_input(reference_config)
    if reference_config.sequence_parallel:
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        full_input = full_input.chunk(tensor_parallel_size)[tp_rank]
    return full_input.cuda()


def calc_loss(output: torch.Tensor) -> torch.Tensor:
    """Weigh each output element with a fixed random weight and sum them."""
    generator = torch.Generator().manual_seed(4)
    weights = torch.randn(output.shape, generator=generator).cuda()
    return (output.float() * weights).sum()


@pytest.fixture(name="lora_outputs")
def calc_lora_layer_outputs(
    lora_layer: TransformerLayer,
    layer_input: torch.Tensor,
    full_adapters: dict[str, FullAdapter],
    dtype: torch.dtype,
) -> LayerOutputs:
    """Run the layer under test and backpropagate, summing gradients as finalize_model_grads.

    With sequence parallelism, Megatron sums the gradients of the parameters that every rank
    holds whole over TP.
    """
    layer_input = layer_input.detach().to(dtype).requires_grad_()
    output, _ = lora_layer(layer_input, attention_mask=None)
    calc_loss(output).backward()
    adapter_gradients = {}
    for name in full_adapters:
        for param_name, param in lora_layer.get_submodule(name).named_parameters():
            if param_name.startswith("lora_"):
                gradient = param.grad.float()
                if getattr(param, "sequence_parallel", False):
                    torch.distributed.all_reduce(
                        gradient, group=parallel_state.get_tensor_model_parallel_group()
                    )
                adapter_gradients[f"{name}.{param_name}"] = gradient
    return LayerOutputs(output.detach().float(), layer_input.grad.float(), adapter_gradients)


@pytest.fixture(name="reference_outputs")
def run_reference_layer(
    reference_config: TransformerConfig,
    reference_layer: TransformerLayer,
    layer_input: torch.Tensor,
    full_adapters: dict[str, FullAdapter],
    tensor_parallel_size: int,
) -> LayerOutputs:
    """Run the fp32 layer whose weights hold ``lora_alpha / r * B_i A_i`` of every projection.

    The updates of the projections are placed into Megatron's fused weights as Megatron-Bridge
    places Hugging Face's weights, and their gradients are summed over TP and cut to this rank's.
    """
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    scale = LORA_CONFIG.lora_alpha / LORA_CONFIG.r

    def merge_updates(name: str, adapter: FullAdapter) -> torch.Tensor:
        """Place the updates of the projections of layer ``name`` as its weight on this rank."""
        updates = [
            scale * lora_b @ lora_a
            for lora_a, lora_b in zip(adapter.lora_a, adapter.lora_b, strict=True)
        ]
        if name.endswith(ROW_PARALLEL_LAYER_NAMES):
            return updates[0].chunk(tensor_parallel_size, dim=1)[tp_rank]
        if name.endswith("linear_qkv"):
            return merge_qkv_weights(reference_config, *updates).chunk(tensor_parallel_size)[
                tp_rank
            ]
        # A gated linear_fc1 holds this rank's part of gate, then of up.
        return torch.cat([update.chunk(tensor_parallel_size)[tp_rank] for update in updates])

    def cut_gradients(name: str, adapter: FullAdapter) -> dict[str, torch.Tensor]:
        """Sum the gradients of A and B over TP and cut them to this rank's parameters.

        Each rank's gradient comes from its part of the weights, and with sequence parallelism
        from its part of the sequence.
        """
        for param in adapter.lora_a + adapter.lora_b:
            torch.distributed.all_reduce(
                param.grad, group=parallel_state.get_tensor_model_parallel_group()
            )
        if name.endswith(ROW_PARALLEL_LAYER_NAMES):
            return {
                f"{name}.lora_a": adapter.lora_a[0].grad.chunk(tensor_parallel_size, dim=1)[
                    tp_rank
                ],
                f"{name}.lora_b.0": adapter.lora_b[0].grad,
            }
        return {f"{name}.lora_a": torch.cat([lora_a.grad for lora_a in adapter.lora_a])} | {
            f"{name}.lora_b.{index}": lora_b.grad.chunk(tensor_parallel_size)[tp_rank]
            for index, lora_b in enumerate(adapter.lora_b)
        }

    trainable_adapters = {
        name: FullAdapter(
            [lora_a.clone().requires_grad_() for lora_a in adapter.lora_a],
            [lora_b.clone().requires_grad_() for lora_b in adapter.lora_b],
        )
        for name, adapter in full_adapters.items()
    }
    weights = {
        f"{name}.weight": reference_layer.get_parameter(f"{name}.weight")
        + merge_updates(name, adapter)
        for name, adapter in trainable_adapters.items()
    }
    layer_input = layer_input.detach().clone().requires_grad_()
    output, _ = torch.func.functional_call(
        reference_layer, weights, (layer_input,), {"attention_mask": None}
    )
    calc_loss(output).backward()
    adapter_gradients = {}
    for name, adapter in trainable_adapters.items():
        adapter_gradients |= cut_gradients(name, adapter)
    return LayerOutputs(output.detach(), layer_input.grad, adapter_gradients)


@WITH_DTYPES
@WITH_LAYER_KINDS
def test_outputs_match_merged_weights(
    lora_outputs: LayerOutputs, reference_outputs: LayerOutputs, dtype: torch.dtype
) -> None:
    """Check that LoRA gives the output of the layer with the updates merged into its weights."""
    error = calc_relative_error(lora_outputs.output, reference_outputs.output)
    logger.info("%s: output relative error %.2e", dtype, error)
    assert error < TOLERANCES[dtype]


@WITH_DTYPES
@WITH_LAYER_KINDS
def test_input_gradients_match_merged_weights(
    lora_outputs: LayerOutputs, reference_outputs: LayerOutputs, dtype: torch.dtype
) -> None:
    """Check that LoRA gives the input gradient of the layer with the updates merged."""
    error = calc_relative_error(lora_outputs.input_gradient, reference_outputs.input_gradient)
    logger.info("%s: input gradient relative error %.2e", dtype, error)
    assert error < TOLERANCES[dtype]


@WITH_DTYPES
@WITH_LAYER_KINDS
def test_adapter_gradients_match_merged_weights(
    lora_outputs: LayerOutputs, reference_outputs: LayerOutputs, dtype: torch.dtype
) -> None:
    """Check that A and B get the gradients of the updates merged into the weights."""
    errors = {
        name: calc_relative_error(gradient, reference_outputs.adapter_gradients[name])
        for name, gradient in lora_outputs.adapter_gradients.items()
    }
    assert errors.keys() == reference_outputs.adapter_gradients.keys()
    largest_error_name = max(errors, key=errors.get)
    logger.info(
        "%s: adapter gradient error max %.2e (%s)",
        dtype,
        errors[largest_error_name],
        largest_error_name,
    )
    assert errors[largest_error_name] < TOLERANCES[dtype], errors


@pytest.fixture(name="plain_config")
def build_plain_config(layer_kind: LayerKind, tensor_parallel_size: int) -> TransformerConfig:
    """Build the fp32 config of a layer without sequence parallelism."""
    return build_transformer_config(layer_kind, torch.float32, tensor_parallel_size, False)


@pytest.fixture(name="plain_layer")
def build_plain_layer(plain_config: TransformerConfig, layer_kind: LayerKind) -> TransformerLayer:
    """Build an fp32 layer without LoRA and without sequence parallelism."""
    return build_layer(plain_config, layer_kind)


@pytest.fixture(name="new_lora_layer")
def build_new_lora_layer(
    plain_config: TransformerConfig, layer_kind: LayerKind
) -> TransformerLayer:
    """Build a layer like ``plain_layer`` and apply LoRA to it as training does."""
    layer = build_layer(plain_config, layer_kind)
    apply_lora(layer, LORA_CONFIG)
    return layer


@WITH_LAYER_KINDS
def test_new_adapters_give_base_output(
    new_lora_layer: TransformerLayer, plain_layer: TransformerLayer, plain_config: TransformerConfig
) -> None:
    """Check that the layer gives the output of the layer without LoRA until B is trained."""
    layer_input = build_full_input(plain_config).cuda()
    output, _ = new_lora_layer(layer_input, attention_mask=None)
    base_output, _ = plain_layer(layer_input, attention_mask=None)
    assert torch.equal(output, base_output)


@WITH_LAYER_KINDS
def test_only_adapters_are_trained(new_lora_layer: TransformerLayer) -> None:
    """Check that A and B are the only parameters that require gradients."""
    for name, param in new_lora_layer.named_parameters():
        assert param.requires_grad == (".lora_" in name), name


@WITH_LAYER_KINDS
def test_whole_adapter_parameters_match_over_tensor_parallel_ranks(
    new_lora_layer: TransformerLayer, tensor_parallel_size: int
) -> None:
    """Check that A of a column-parallel layer and B of a row-parallel one are the same on every
    tensor parallel rank, which each holds them whole."""
    if tensor_parallel_size == 1:
        pytest.skip("one rank holds every parameter")
    for module in new_lora_layer.modules():
        if isinstance(module, LoRALinear):
            whole_param = module.lora_a if module.parallel_mode == "column" else module.lora_b[0]
            gathered_params = [torch.empty_like(whole_param) for _ in range(tensor_parallel_size)]
            torch.distributed.all_gather(
                gathered_params,
                whole_param.detach(),
                group=parallel_state.get_tensor_model_parallel_group(),
            )
            for gathered_param in gathered_params:
                assert torch.equal(gathered_param, whole_param)


@WITH_LAYER_KINDS
def test_checkpoint_restores_adapters(
    new_lora_layer: TransformerLayer, plain_layer: TransformerLayer, tmp_path: Path
) -> None:
    """Check that Megatron's distributed checkpoint saves A and B and loads them back."""
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    with torch.no_grad():
        for name, param in new_lora_layer.named_parameters():
            if ".lora_" in name:
                # A split parameter differs over the ranks; a whole one is the same on each.
                seed = 5 + (tp_rank if getattr(param, "tensor_model_parallel", False) else 0)
                generator = torch.Generator().manual_seed(seed)
                param.copy_(torch.randn(param.shape, generator=generator))
    checkpoint_dir = take_rank0_path(tmp_path)
    dist_checkpointing.save(new_lora_layer.sharded_state_dict(), checkpoint_dir)
    apply_lora(plain_layer, LORA_CONFIG)
    plain_layer.load_state_dict(
        dist_checkpointing.load(plain_layer.sharded_state_dict(), checkpoint_dir)
    )
    saved_params = dict(new_lora_layer.named_parameters())
    for name, param in plain_layer.named_parameters():
        assert torch.equal(param, saved_params[name]), name


@WITH_LAYER_KINDS
def test_checkpoint_without_lora_loads_into_base(
    plain_layer: TransformerLayer, new_lora_layer: TransformerLayer, tmp_path: Path
) -> None:
    """Check that a checkpoint saved without LoRA loads into the layers that LoRA wraps."""
    with torch.no_grad():
        for param in plain_layer.parameters():
            param.add_(1.0)
    checkpoint_dir = take_rank0_path(tmp_path)
    dist_checkpointing.save(plain_layer.sharded_state_dict(), checkpoint_dir)
    base_state = {
        key: value
        for key, value in new_lora_layer.sharded_state_dict().items()
        if ".lora_" not in key
    }
    new_lora_layer.load_state_dict(
        dist_checkpointing.load(base_state, checkpoint_dir), strict=False
    )
    lora_params = dict(new_lora_layer.named_parameters())
    for name, param in plain_layer.named_parameters():
        module_name, _, param_name = name.rpartition(".")
        if module_name.endswith(LORA_TARGET_MODULES):
            name = f"{module_name}.base.{param_name}"
        assert torch.equal(lora_params[name], param), name


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"r": 0, "lora_alpha": 8.0}, "r must be at least 1"),
        ({"r": 4, "lora_alpha": 8.0, "target_modules": ()}, "target_modules must name"),
        (
            {"r": 4, "lora_alpha": 8.0, "target_modules": ("linear_qkv", "q_proj")},
            r"has \['q_proj'\]",
        ),
    ],
    ids=["zero-rank", "no-target", "hf-projection-name"],
)
def test_rejects_invalid_config(
    settings: dict[str, int | float | tuple[str, ...]], message: str
) -> None:
    """Check that a rank below 1, no target, or a target that is not Megatron's linear layer
    raises."""
    with pytest.raises(ValueError, match=message):
        LoRAConfig(**settings)


def test_rejects_module_without_targets() -> None:
    """Check that applying LoRA to a module without the target layers raises ValueError and
    leaves the module trainable."""
    module = torch.nn.Sequential(torch.nn.Linear(4, 4))
    with pytest.raises(ValueError, match="has no layer of target_modules"):
        apply_lora(module, LORA_CONFIG)
    assert all(param.requires_grad for param in module.parameters())


@WITH_LAYER_KINDS
def test_adapts_every_target_by_default(plain_layer: TransformerLayer) -> None:
    """Check that the default ``target_modules`` replace the four linear layers of the layer."""
    assert apply_lora(plain_layer, LORA_CONFIG) == len(LORA_TARGET_MODULES)
    adapted_names = {
        name for name, module in plain_layer.named_modules() if isinstance(module, LoRALinear)
    }
    assert {name.rpartition(".")[2] for name in adapted_names} == set(LORA_TARGET_MODULES)


@WITH_LAYER_KINDS
def test_adapts_only_chosen_targets(plain_layer: TransformerLayer) -> None:
    """Check that LoRA replaces only the layers of ``target_modules`` and freezes the rest."""
    lora_config = replace(LORA_CONFIG, target_modules=("linear_qkv", "linear_fc2"))
    assert apply_lora(plain_layer, lora_config) == 2
    adapted_names = {
        name for name, module in plain_layer.named_modules() if isinstance(module, LoRALinear)
    }
    assert adapted_names == {"self_attention.linear_qkv", "mlp.linear_fc2"}
    for name, param in plain_layer.named_parameters():
        assert param.requires_grad == (".lora_" in name), name


@WITH_LAYER_KINDS
def test_rejects_second_application(new_lora_layer: TransformerLayer) -> None:
    """Check that applying LoRA to a module that already has it raises ValueError."""
    with pytest.raises(ValueError, match="already has LoRA layers"):
        apply_lora(new_lora_layer, LORA_CONFIG)


@WITH_LAYER_KINDS
def test_rejects_module_with_target_other_than_transformer_engine(
    plain_layer: TransformerLayer,
) -> None:
    """Check that a target layer that is not one of Megatron's TE layers raises ValueError and
    leaves the module as it was."""
    module = torch.nn.ModuleDict({"layer": plain_layer, "linear_fc1": torch.nn.Linear(4, 4)})
    with pytest.raises(ValueError, match="LoRA cannot adapt linear_fc1, a Linear"):
        apply_lora(module, LORA_CONFIG)
    assert not any(isinstance(submodule, LoRALinear) for submodule in module.modules())
    assert all(param.requires_grad for param in module.parameters())


def test_rejects_layer_other_than_transformer_engine() -> None:
    """Check that LoRA refuses a linear layer that is not one of Megatron's TE layers."""
    with pytest.raises(ValueError, match="LoRA cannot adapt linear_fc1, a Linear"):
        LoRALinear(torch.nn.Linear(4, 4), "linear_fc1", LORA_CONFIG)
