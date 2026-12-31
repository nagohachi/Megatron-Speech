import logging
from functools import partial

import pytest
import torch
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TERowParallelLinear
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from moshi.modules.gating import ActivationGating
from moshi.modules.transformer import apply_weights_per_step

from megatron_speech.components.per_position_linear import PerPositionLinear
from tests.numerical_error import TOLERANCES, WITH_DTYPES, calc_relative_error
from tests.tensor_parallel_shard import take_shard

pytestmark = pytest.mark.gpu
logger = logging.getLogger(__name__)

# The number of codebooks that Moshi's depth transformer predicts.
NUM_POSITIONS = 8
BATCH_SIZE = 64
HIDDEN_SIZE = 32
FFN_HIDDEN_SIZE = 64


def build_config(
    dtype: torch.dtype, tensor_parallel_size: int, sequence_parallel: bool = False
) -> TransformerConfig:
    """Build the config of an MLP with the gating of Moshi's depth transformer."""
    return TransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN_SIZE,
        ffn_hidden_size=FFN_HIDDEN_SIZE,
        num_attention_heads=tensor_parallel_size,
        tensor_model_parallel_size=tensor_parallel_size,
        sequence_parallel=sequence_parallel,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        bf16=dtype == torch.bfloat16,
        params_dtype=dtype,
    )


@pytest.fixture(name="reference_mlps")
def build_reference_mlps(tensor_parallel_size: int) -> torch.nn.ModuleList:
    """Build the fp32 MLP of each position with Moshi's gating, the same on every rank."""
    torch.manual_seed(0)
    # ActivationGating has 2/3 of the features that it is given.
    return torch.nn.ModuleList(
        ActivationGating(HIDDEN_SIZE, FFN_HIDDEN_SIZE * 3 // 2, torch.nn.functional.silu)
        for _ in range(NUM_POSITIONS)
    ).cuda()


def pair_with_reference(
    mlp: MLP, reference_mlps: torch.nn.ModuleList
) -> list[tuple[str, torch.nn.Parameter, torch.nn.Parameter]]:
    """Pair each weight of the MLP under test with the reference weight, by its name."""
    parameters = dict(mlp.named_parameters())
    pairs = []
    for position, reference_mlp in enumerate(reference_mlps):
        for name, reference_name in {"linear_fc1": "linear_in", "linear_fc2": "linear_out"}.items():
            weight_name = f"{name}.{position}.weight"
            reference_weight = reference_mlp.get_parameter(f"{reference_name}.weight")
            pairs.append((weight_name, parameters.pop(weight_name), reference_weight))
    assert not parameters
    return pairs


def take_weight_shard(name: str, reference: torch.Tensor) -> torch.Tensor:
    """Cut out the part of a reference weight, or of its gradient, that this rank holds."""
    if name.startswith("linear_fc2"):
        return take_shard(reference, 1)
    # Each rank holds its features of the gate, then those that the gate multiplies.
    return torch.cat([take_shard(half, 0) for half in reference.chunk(2)])


@pytest.fixture(name="mlp")
def build_mlp(
    reference_mlps: torch.nn.ModuleList, dtype: torch.dtype, tensor_parallel_size: int
) -> MLP:
    """Build Megatron's MLP of per-position layers with this rank's shards of the reference."""
    mlp = MLP(
        build_config(dtype, tensor_parallel_size),
        MLPSubmodules(
            linear_fc1=partial(PerPositionLinear, TEColumnParallelLinear, NUM_POSITIONS),
            linear_fc2=partial(PerPositionLinear, TERowParallelLinear, NUM_POSITIONS),
        ),
        tp_group=ProcessGroupCollection.use_mpu_process_groups().tp,
    )
    with torch.no_grad():
        for name, weight, reference_weight in pair_with_reference(mlp, reference_mlps):
            weight.copy_(take_weight_shard(name, reference_weight))
    return mlp


def build_hidden_states(batch_size: int) -> torch.Tensor:
    """Build fp32 hidden states ``[positions, batch, features]``, the same on every rank."""
    torch.manual_seed(1)
    return torch.randn(NUM_POSITIONS, batch_size, HIDDEN_SIZE, device="cuda", requires_grad=True)


def run_reference_mlps(
    reference_mlps: torch.nn.ModuleList, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Apply Moshi's MLP of each position, on hidden states with the positions first."""
    return apply_weights_per_step(reference_mlps, None, hidden_states.transpose(0, 1), 0).transpose(
        0, 1
    )


@WITH_DTYPES
def test_output_matches_moshi(
    mlp: MLP, reference_mlps: torch.nn.ModuleList, dtype: torch.dtype
) -> None:
    """Check that the output at every position is that of Moshi's MLP of the position."""
    hidden_states = build_hidden_states(BATCH_SIZE)
    with torch.no_grad():
        output, _ = mlp(hidden_states.to(dtype))
        reference_output = run_reference_mlps(reference_mlps, hidden_states)
    assert output.shape == reference_output.shape
    error = calc_relative_error(output, reference_output)
    logger.info("%s: output max relative error %.2e", dtype, error)
    assert error < TOLERANCES[dtype]


@WITH_DTYPES
def test_gradients_match_moshi(
    mlp: MLP, reference_mlps: torch.nn.ModuleList, dtype: torch.dtype
) -> None:
    """Check that the gradients of the input and of every weight are those of Moshi's MLPs."""
    hidden_states = build_hidden_states(BATCH_SIZE)
    reference_hidden_states = hidden_states.detach().clone().requires_grad_()
    output_gradient = torch.randn_like(hidden_states)
    mlp(hidden_states.to(dtype))[0].backward(output_gradient.to(dtype))
    run_reference_mlps(reference_mlps, reference_hidden_states).backward(output_gradient)
    errors = {"input": calc_relative_error(hidden_states.grad, reference_hidden_states.grad)}
    for name, weight, reference_weight in pair_with_reference(mlp, reference_mlps):
        errors[name] = calc_relative_error(
            weight.grad, take_weight_shard(name, reference_weight.grad)
        )
    worst_name = max(errors, key=errors.get)
    logger.info("%s: gradient max relative error %.2e (%s)", dtype, errors[worst_name], worst_name)
    assert errors[worst_name] < TOLERANCES[dtype]


@WITH_DTYPES
def test_batch_without_audio_gives_zero_gradients(mlp: MLP) -> None:
    """Check that a batch without audio frames gives an empty output and gradients of 0."""
    hidden_states = build_hidden_states(0)
    output, _ = mlp(hidden_states.to(mlp.config.params_dtype))
    assert output.shape == hidden_states.shape
    output.sum().backward()
    for name, weight in mlp.named_parameters():
        assert weight.grad is not None, name
        assert not weight.grad.any(), name


@pytest.mark.parametrize("dtype", [torch.float32], ids=str)
def test_rejects_other_number_of_positions(mlp: MLP) -> None:
    """Check that a sequence with another length raises ValueError with both lengths."""
    with pytest.raises(ValueError, match="7 positions, but the layer has weights for 8"):
        mlp(build_hidden_states(BATCH_SIZE)[:7])


@pytest.mark.parametrize(
    ("num_positions", "bias", "sequence_parallel", "message"),
    [
        (0, False, False, "num_positions"),
        (NUM_POSITIONS, True, False, "add_bias_linear"),
        (NUM_POSITIONS, False, True, "sequence_parallel"),
    ],
    ids=["no positions", "bias", "sequence parallel"],
)
def test_rejects_invalid_setting(
    num_positions: int,
    bias: bool,
    sequence_parallel: bool,
    message: str,
) -> None:
    """Check that a setting that the layer cannot follow raises ValueError that names it."""
    with pytest.raises(ValueError, match=message):
        PerPositionLinear(
            TEColumnParallelLinear,
            num_positions,
            HIDDEN_SIZE,
            HIDDEN_SIZE,
            # Megatron's config takes sequence parallelism only with two or more TP ranks.
            config=build_config(torch.float32, 2, sequence_parallel),
            bias=bias,
        )
