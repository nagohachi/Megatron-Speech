import logging
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from moshi.modules.transformer import StreamingTransformer

from megatron_speech.components.decoders.moshi_depth import MoshiDepthConfig, MoshiDepthTransformer
from tests.hf_reference import take_rank0_path
from tests.numerical_error import TOLERANCES, WITH_DTYPES, calc_relative_error
from tests.tensor_parallel_shard import take_shard

pytestmark = pytest.mark.gpu
logger = logging.getLogger(__name__)

DEPTH_CONFIG = MoshiDepthConfig(
    hidden_size=64, num_hidden_layers=2, num_attention_heads=4, ffn_dim=192
)
NUM_FRAMES = 32
# Over 30 seeds, the largest bf16 gradient error is 2.1e-02 (an MLP weight of layer 1, TP=2), and
# 1.75e-02 with the reference RMSNorm scales at ones.
GRADIENT_TOLERANCES = {**TOLERANCES, torch.bfloat16: 3e-2}


@pytest.fixture(name="reference_transformer")
def build_reference_transformer(tensor_parallel_size: int) -> StreamingTransformer:
    """Build Moshi's fp32 depth transformer with random weights, the same on every rank.

    The RMSNorms start at ones; random scales check that each takes the right weight.
    """
    torch.manual_seed(0)
    reference_transformer = StreamingTransformer(
        d_model=DEPTH_CONFIG.hidden_size,
        num_heads=DEPTH_CONFIG.num_attention_heads,
        num_layers=DEPTH_CONFIG.num_hidden_layers,
        # Moshi's MLP multiplies 2/3 of these features by as many of the gate.
        dim_feedforward=DEPTH_CONFIG.ffn_dim * 3 // 4,
        causal=True,
        positional_embedding="none",
        gating="silu",
        norm="rms_norm_f32",
        weights_per_step=DEPTH_CONFIG.num_codebooks,
    ).cuda()
    with torch.no_grad():
        for name, parameter in reference_transformer.named_parameters():
            if name.endswith("alpha"):
                parameter.uniform_(0.5, 1.5)
    return reference_transformer


def build_depth_transformer(dtype: torch.dtype, tensor_parallel_size: int) -> MoshiDepthTransformer:
    """Build the depth transformer under test for an LLM of ``dtype``."""
    llm_config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=tensor_parallel_size,
        tensor_model_parallel_size=tensor_parallel_size,
        bf16=dtype == torch.bfloat16,
        params_dtype=dtype,
    )
    return MoshiDepthTransformer(
        DEPTH_CONFIG, llm_config, ProcessGroupCollection.use_mpu_process_groups()
    ).cuda()


def calc_reference_shards(
    reference_tensors: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Calculate the part of each reference tensor that this rank holds, by the names under test.

    Parameters
    ----------
    reference_tensors
        Weights of ``StreamingTransformer``, or their gradients, by their names in it.

    Returns
    -------
    dict[str, torch.Tensor]
        Parts of the tensors, by the names of the parameters of ``MoshiDepthTransformer``.
    """
    shards = {}
    for layer in range(DEPTH_CONFIG.num_hidden_layers):
        source, target = f"layers.{layer}", f"transformer.layers.{layer}"
        for norm, reference_norm in {"input_layernorm": "1", "pre_mlp_layernorm": "2"}.items():
            shards[f"{target}.{norm}.weight"] = reference_tensors[
                f"{source}.norm{reference_norm}.alpha"
            ].flatten()
        for position in range(DEPTH_CONFIG.num_codebooks):
            # Moshi holds the q of all heads, then k, then v; Megatron the q, k and v of each head.
            qkv = reference_tensors[f"{source}.self_attn.in_projs.{position}.weight"]
            qkv = qkv.view(3, DEPTH_CONFIG.num_attention_heads, -1, DEPTH_CONFIG.hidden_size)
            shards[f"{target}.self_attention.linear_qkv.{position}.weight"] = take_shard(
                qkv.transpose(0, 1).flatten(0, 2), 0
            )
            shards[f"{target}.self_attention.linear_proj.{position}.weight"] = take_shard(
                reference_tensors[f"{source}.self_attn.out_projs.{position}.weight"], 1
            )
            # Each rank holds its features of the gate, then those that the gate multiplies.
            gating = f"{source}.gating.{position}"
            shards[f"{target}.mlp.linear_fc1.{position}.weight"] = torch.cat(
                [
                    take_shard(half, 0)
                    for half in reference_tensors[f"{gating}.linear_in.weight"].chunk(2)
                ]
            )
            shards[f"{target}.mlp.linear_fc2.{position}.weight"] = take_shard(
                reference_tensors[f"{gating}.linear_out.weight"], 1
            )
    return shards


@pytest.fixture(name="depth_transformer")
def load_reference_weights_into_depth_transformer(
    reference_transformer: StreamingTransformer, dtype: torch.dtype, tensor_parallel_size: int
) -> MoshiDepthTransformer:
    """Build the depth transformer under test with this rank's part of the reference weights."""
    depth_transformer = build_depth_transformer(dtype, tensor_parallel_size)
    parameters = dict(depth_transformer.named_parameters())
    shards = calc_reference_shards(dict(reference_transformer.named_parameters()))
    assert parameters.keys() == shards.keys()
    with torch.no_grad():
        for name, shard in shards.items():
            assert parameters[name].shape == shard.shape, name
            parameters[name].copy_(shard)
    return depth_transformer


def build_hidden_states(num_frames: int) -> torch.Tensor:
    """Build fp32 hidden states ``[codebooks, frames, features]``, the same on every rank."""
    torch.manual_seed(1)
    return torch.randn(
        DEPTH_CONFIG.num_codebooks,
        num_frames,
        DEPTH_CONFIG.hidden_size,
        device="cuda",
        requires_grad=True,
    )


def run_reference_transformer(
    reference_transformer: StreamingTransformer, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Apply Moshi's depth transformer to hidden states with the codebooks first."""
    return reference_transformer(hidden_states.transpose(0, 1)).transpose(0, 1)


@WITH_DTYPES
def test_output_matches_moshi(
    depth_transformer: MoshiDepthTransformer,
    reference_transformer: StreamingTransformer,
    dtype: torch.dtype,
) -> None:
    """Check that the output is that of Moshi's depth transformer."""
    hidden_states = build_hidden_states(NUM_FRAMES)
    with torch.no_grad():
        output = depth_transformer(hidden_states.to(dtype))
        reference_output = run_reference_transformer(reference_transformer, hidden_states)
    assert output.shape == reference_output.shape
    error = calc_relative_error(output, reference_output)
    logger.info("%s: output max relative error %.2e", dtype, error)
    assert error < TOLERANCES[dtype]


@WITH_DTYPES
def test_gradients_match_moshi(
    depth_transformer: MoshiDepthTransformer,
    reference_transformer: StreamingTransformer,
    dtype: torch.dtype,
) -> None:
    """Check that the gradients of the input and of every weight are those of Moshi's."""
    hidden_states = build_hidden_states(NUM_FRAMES)
    reference_hidden_states = hidden_states.detach().clone().requires_grad_()
    output_gradient = torch.randn_like(hidden_states)
    depth_transformer(hidden_states.to(dtype)).backward(output_gradient.to(dtype))
    run_reference_transformer(reference_transformer, reference_hidden_states).backward(
        output_gradient
    )
    reference_gradients = calc_reference_shards(
        {name: weight.grad for name, weight in reference_transformer.named_parameters()}
    )
    errors = {"input": calc_relative_error(hidden_states.grad, reference_hidden_states.grad)}
    for name, weight in depth_transformer.named_parameters():
        errors[name] = calc_relative_error(weight.grad, reference_gradients[name])
    worst_name = max(errors, key=errors.get)
    logger.info("%s: gradient max relative error %.2e (%s)", dtype, errors[worst_name], worst_name)
    assert errors[worst_name] < GRADIENT_TOLERANCES[dtype]


@WITH_DTYPES
def test_batch_without_audio_gives_zero_gradients(
    depth_transformer: MoshiDepthTransformer, dtype: torch.dtype
) -> None:
    """Check that a batch without audio frames gives an empty output and gradients of 0."""
    hidden_states = build_hidden_states(0)
    output = depth_transformer(hidden_states.to(dtype))
    assert output.shape == hidden_states.shape
    output.sum().backward()
    for name, weight in depth_transformer.named_parameters():
        assert weight.grad is not None, name
        assert not weight.grad.any(), name


@pytest.fixture(name="checkpoint_dir")
def save_checkpoint(depth_transformer: MoshiDepthTransformer, tmp_path: Path) -> Path:
    """Save the depth transformer with TP over all processes; return the directory."""
    checkpoint_dir = take_rank0_path(tmp_path)
    dist_checkpointing.save(depth_transformer.sharded_state_dict(), str(checkpoint_dir))
    return checkpoint_dir


@pytest.fixture(name="groups_without_tensor_parallelism")
def init_groups_without_tensor_parallelism(
    checkpoint_dir: Path, tensor_parallel_size: int
) -> Iterator[None]:
    """Rebuild Megatron's process groups with TP=1 after the checkpoint is saved."""
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=1)
    model_parallel_cuda_manual_seed(1234)
    yield
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=tensor_parallel_size)
    model_parallel_cuda_manual_seed(1234)


@pytest.mark.parametrize("dtype", [torch.float32], ids=str)
@pytest.mark.usefixtures("groups_without_tensor_parallelism")
def test_checkpoint_loads_without_tensor_parallelism(
    checkpoint_dir: Path, reference_transformer: StreamingTransformer
) -> None:
    """Check that a checkpoint saved with TP over all processes gives the weights with TP=1."""
    depth_transformer = build_depth_transformer(torch.float32, 1)
    depth_transformer.load_state_dict(
        dist_checkpointing.load(depth_transformer.sharded_state_dict(), str(checkpoint_dir))
    )
    reference_weights = calc_reference_shards(dict(reference_transformer.named_parameters()))
    for name, weight in depth_transformer.named_parameters():
        assert torch.equal(weight, reference_weights[name]), name


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_codebooks", 0),
        ("num_attention_heads", 3),
        ("ffn_dim", 191),
        ("hidden_act", "tanh"),
    ],
)
def test_rejects_invalid_config(field: str, value: int | str) -> None:
    """Check that a shape that the layers cannot have raises ValueError that names the field."""
    with pytest.raises(ValueError, match=field):
        replace(DEPTH_CONFIG, **{field: value})


@pytest.mark.parametrize("field", ["num_attention_heads", "ffn_dim"])
def test_rejects_shape_that_ranks_cannot_split(field: str) -> None:
    """Check that heads or MLP features that the ranks cannot split raise ValueError."""
    depth_config = replace(DEPTH_CONFIG, **{field: 2})
    llm_config = TransformerConfig(
        num_layers=1, hidden_size=64, num_attention_heads=4, tensor_model_parallel_size=4
    )
    with pytest.raises(ValueError, match=field):
        MoshiDepthTransformer(depth_config, llm_config)


def test_rejects_process_group_of_another_size(tensor_parallel_size: int) -> None:
    """Check that a TP group of another size than the LLM's TP size raises ValueError."""
    llm_config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=tensor_parallel_size + 1,
        tensor_model_parallel_size=tensor_parallel_size + 1,
    )
    with pytest.raises(ValueError, match=r"llm_config\.tensor_model_parallel_size"):
        MoshiDepthTransformer(
            DEPTH_CONFIG, llm_config, ProcessGroupCollection.use_mpu_process_groups()
        )
