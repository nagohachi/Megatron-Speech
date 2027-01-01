import logging
import sys
from unittest.mock import patch

import pytest
import torch
from megatron.core.models.gpt import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.training.argument_utils import gpt_config_from_args
from megatron.training.arguments import parse_args, validate_args
from megatron.training.models.gpt import default_layer_spec
from moshi.modules.gating import ActivationGating
from moshi.modules.transformer import StreamingTransformer, create_norm_fn

from megatron_speech.conversion.moshi import MoshiConfigReader
from megatron_speech.training.config import ConfigDict, ConfigValue
from megatron_speech.training.recipes import build_megatron_argv
from tests.numerical_error import TOLERANCES, WITH_DTYPES, calc_relative_error
from tests.tensor_parallel_shard import take_shard

logger = logging.getLogger(__name__)

# A small Moshi with Kyutai's settings; hidden_scale 4.125 is that of moshiko.
LM_CONFIG: ConfigDict = {
    "dim": 64,
    "text_card": 31,
    "num_heads": 4,
    "num_layers": 2,
    "hidden_scale": 4.125,
    "causal": True,
    "layer_scale": None,
    "context": 24,
    "max_period": 10000,
    "gating": "silu",
    "norm": "rms_norm_f32",
    "positional_embedding": "rope",
    # Settings of the audio and the depth transformer, which the reader checks too, as moshiko's.
    "n_q": 16,
    "dep_q": 8,
    "card": 2048,
    "depformer_dim": 1024,
    "depformer_num_heads": 16,
    "depformer_num_layers": 6,
    "depformer_multi_linear": True,
    "depformer_weights_per_step": True,
    "depformer_pos_emb": "none",
    "delays": [0, 0, *[1] * 7, 0, *[1] * 7],
}
HEAD_DIM = LM_CONFIG["dim"] // LM_CONFIG["num_heads"]
# The sequence fills Kyutai's context, the longest one that Megatron's arguments allow.
NUM_STEPS = LM_CONFIG["context"]
BATCH_SIZE = 2


class ReferenceTransformer(torch.nn.Module):
    """Moshi's temporal transformer and the RMSNorm after it, built as ``LMModel`` builds them."""

    def __init__(self) -> None:
        """Build the layers of ``LM_CONFIG`` with random fp32 weights."""
        super().__init__()
        self.transformer = StreamingTransformer(
            d_model=LM_CONFIG["dim"],
            num_heads=LM_CONFIG["num_heads"],
            num_layers=LM_CONFIG["num_layers"],
            dim_feedforward=int(LM_CONFIG["hidden_scale"] * LM_CONFIG["dim"]),
            causal=LM_CONFIG["causal"],
            context=LM_CONFIG["context"],
            layer_scale=LM_CONFIG["layer_scale"],
            positional_embedding=LM_CONFIG["positional_embedding"],
            max_period=LM_CONFIG["max_period"],
            gating=LM_CONFIG["gating"],
            norm=LM_CONFIG["norm"],
        )
        self.out_norm = create_norm_fn(LM_CONFIG["norm"], LM_CONFIG["dim"])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the layers to ``[batch, steps, dim]`` hidden states."""
        return self.out_norm(self.transformer(hidden_states))


@pytest.fixture(name="reference")
def build_reference() -> ReferenceTransformer:
    """Build the reference with random weights, the same on every rank.

    The RMSNorms start at ones; random scales check that each takes the right weight.
    """
    torch.manual_seed(0)
    reference = ReferenceTransformer().cuda()
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if name.endswith("alpha"):
                parameter.uniform_(0.5, 1.5)
    return reference


def list_reference_shards(reference_tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """List the part of each reference tensor that this rank holds, by the names of the GPT.

    Parameters
    ----------
    reference_tensors
        Weights of ``ReferenceTransformer``, or their gradients, by their names in it.

    Returns
    -------
    dict[str, torch.Tensor]
        Parts of the tensors, by the names of the parameters of the GPT's decoder.
    """
    shards = {"decoder.final_layernorm.weight": reference_tensors["out_norm.alpha"].flatten()}
    for layer in range(LM_CONFIG["num_layers"]):
        source, target = f"transformer.layers.{layer}", f"decoder.layers.{layer}"
        qkv = reference_tensors[f"{source}.self_attn.in_projs.0.weight"]
        qkv = qkv.view(3, LM_CONFIG["num_heads"], HEAD_DIM, LM_CONFIG["dim"])
        # Kyutai rotates the features 2i and 2i + 1 of a head, Megatron the features i and
        # i + HEAD_DIM / 2: put the even rows of q and k first, then the odd ones.
        rotated = qkv[:2].unflatten(2, (HEAD_DIM // 2, 2)).transpose(2, 3).flatten(2, 3)
        qkv = torch.cat([rotated, qkv[2:]])
        # Kyutai holds the q of all heads, then k, then v; Megatron the q, k and v of each head.
        shards[f"{target}.self_attention.linear_qkv.weight"] = take_shard(
            qkv.transpose(0, 1).flatten(0, 2), 0
        )
        shards[f"{target}.self_attention.linear_qkv.layer_norm_weight"] = reference_tensors[
            f"{source}.norm1.alpha"
        ].flatten()
        shards[f"{target}.self_attention.linear_proj.weight"] = take_shard(
            reference_tensors[f"{source}.self_attn.out_projs.0.weight"], 1
        )
        shards[f"{target}.mlp.linear_fc1.layer_norm_weight"] = reference_tensors[
            f"{source}.norm2.alpha"
        ].flatten()
        # Each rank holds its features of the gate, then those that the gate multiplies.
        shards[f"{target}.mlp.linear_fc1.weight"] = torch.cat(
            [
                take_shard(half, 0)
                for half in reference_tensors[f"{source}.gating.linear_in.weight"].chunk(2)
            ]
        )
        shards[f"{target}.mlp.linear_fc2.weight"] = take_shard(
            reference_tensors[f"{source}.gating.linear_out.weight"], 1
        )
    return shards


@pytest.fixture(name="gpt_model")
def build_gpt_model(
    reference: ReferenceTransformer, dtype: torch.dtype, tensor_parallel_size: int
) -> GPTModel:
    """Build the GPT with this rank's part of the reference weights in its decoder.

    The GPT is built from the arguments of ``MoshiConfigReader``, parsed as in training.
    """
    megatron_args = {
        **MoshiConfigReader(LM_CONFIG).build_megatron_args(),
        "tensor-model-parallel-size": tensor_parallel_size,
        "bf16": dtype == torch.bfloat16,
        "hidden-dropout": 0.0,
        "attention-dropout": 0.0,
        "micro-batch-size": 1,
        "seq-length": NUM_STEPS,
        # The weight gradients go to .grad, without Megatron's data parallel wrapper.
        "no-gradient-accumulation-fusion": True,
    }
    with patch.object(sys, "argv", [sys.argv[0], *build_megatron_argv(megatron_args)]):
        args = parse_args()
    validate_args(args)
    args.padded_vocab_size = args.vocab_size
    llm_config = gpt_config_from_args(args)
    gpt_model = GPTModel(
        config=llm_config.transformer,
        transformer_layer_spec=default_layer_spec(llm_config, vp_stage=None),
        vocab_size=args.padded_vocab_size,
        max_sequence_length=llm_config.seq_length,
        share_embeddings_and_output_weights=llm_config.share_embeddings_and_output_weights,
        position_embedding_type=llm_config.position_embedding_type,
        rotary_percent=llm_config.rotary_percent,
        rotary_base=llm_config.rotary_base,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    ).cuda()
    parameters = dict(gpt_model.named_parameters())
    shards = list_reference_shards(dict(reference.named_parameters()))
    assert {name for name in parameters if name.startswith("decoder.")} == shards.keys()
    with torch.no_grad():
        for name, shard in shards.items():
            assert parameters[name].shape == shard.shape, name
            parameters[name].copy_(shard)
    return gpt_model


@pytest.fixture(name="hidden_states")
def build_hidden_states() -> torch.Tensor:
    """Build fp32 hidden states ``[batch, steps, dim]``, the same on every rank."""
    torch.manual_seed(1)
    return torch.randn(BATCH_SIZE, NUM_STEPS, LM_CONFIG["dim"], device="cuda", requires_grad=True)


def calc_gpt_decoder_output(gpt_model: GPTModel, hidden_states: torch.Tensor) -> torch.Tensor:
    """Apply the GPT's layers to ``[batch, steps, dim]`` hidden states with its rotary positions."""
    output = gpt_model.decoder(
        hidden_states.transpose(0, 1),
        attention_mask=None,
        rotary_pos_emb=gpt_model.rotary_pos_emb(hidden_states.size(1)),
    )
    return output.transpose(0, 1)


@pytest.mark.gpu
@WITH_DTYPES
def test_output_matches_moshi(
    gpt_model: GPTModel,
    reference: ReferenceTransformer,
    hidden_states: torch.Tensor,
    dtype: torch.dtype,
    tensor_parallel_size: int,
) -> None:
    """Check that the GPT's layers give the output of Moshi's temporal transformer."""
    with torch.no_grad():
        output = calc_gpt_decoder_output(gpt_model, hidden_states.to(dtype))
        expected = reference(hidden_states)
    error = calc_relative_error(output, expected)
    logger.info("%s, TP=%d: output max relative error %.2e", dtype, tensor_parallel_size, error)
    assert error < TOLERANCES[dtype]


@pytest.mark.gpu
@WITH_DTYPES
def test_gradients_match_moshi(
    gpt_model: GPTModel,
    reference: ReferenceTransformer,
    hidden_states: torch.Tensor,
    dtype: torch.dtype,
    tensor_parallel_size: int,
) -> None:
    """Check that the input and every weight of the GPT's layers get the reference gradients."""
    gpt_hidden_states = hidden_states.detach().to(dtype).requires_grad_()
    expected = reference(hidden_states)
    output = calc_gpt_decoder_output(gpt_model, gpt_hidden_states)
    grad_output = torch.randn_like(expected)
    expected.backward(grad_output)
    output.backward(grad_output.to(dtype))

    parameters = dict(gpt_model.named_parameters())
    reference_grads = {name: p.grad for name, p in reference.named_parameters()}
    errors = {"input": calc_relative_error(gpt_hidden_states.grad, hidden_states.grad)}
    for name, expected_grad in list_reference_shards(reference_grads).items():
        errors[name] = calc_relative_error(parameters[name].grad, expected_grad)
    logger.info(
        "%s, TP=%d: largest gradient max relative error %.2e (%s)",
        dtype,
        tensor_parallel_size,
        max(errors.values()),
        max(errors, key=errors.get),
    )
    assert max(errors.values()) < TOLERANCES[dtype], errors


@pytest.mark.parametrize("hidden_scale", [4, 4.125])
def test_ffn_size_matches_moshi(hidden_scale: float) -> None:
    """Check that the GPT's MLP has the features of Kyutai's, also for its exception at 4."""
    megatron_args = MoshiConfigReader(
        {**LM_CONFIG, "hidden_scale": hidden_scale}
    ).build_megatron_args()
    num_ffn_features = int(hidden_scale * LM_CONFIG["dim"])
    gating = ActivationGating(LM_CONFIG["dim"], num_ffn_features, torch.nn.functional.silu)
    assert megatron_args["ffn-hidden-size"] == gating.linear_out.in_features


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("gating", "gelu"),
        ("norm", "layer_norm"),
        ("positional_embedding", "sin"),
        ("causal", False),
        ("layer_scale", 0.01),
        ("kv_repeat", 2),
        ("bias_proj", True),
        ("max_period", 10000.5),
        ("context", None),
        ("dim", 64.0),
        ("hidden_scale", "4"),
        ("hidden_scale", 0),
        ("card", "2048"),
        ("dep_q", 0),
        ("dep_q", 17),
        ("depformer_multi_linear", False),
        ("depformer_weights_per_step", False),
        ("depformer_pos_emb", "sin"),
        ("depformer_gating", "gelu"),
        ("depformer_causal", False),
        ("depformer_layer_scale", 0.01),
        ("depformer_kv_repeat", 2),
        ("depformer_weights_per_step_schedule", [0, 0, 1, 1, 2, 2, 3, 3]),
        ("depformer_low_rank_embeddings", 8),
        ("depformer_norm", "rms_norm"),
        ("depformer_dim", "1024"),
        ("depformer_dim_feedforward", [4224]),
        ("depformer_dim_feedforward", 0),
        ("delays", [0] * 16),
        ("delays", [True, *[0] * 16]),
    ],
)
def test_rejects_setting_that_moshi_cannot_take(key: str, value: ConfigValue) -> None:
    """Check that a setting of Kyutai's that ``build_moshi``'s model cannot take raises ValueError.

    The message names the setting.
    """
    with pytest.raises(ValueError, match=f"^{key} must be"):
        MoshiConfigReader({**LM_CONFIG, key: value})


@pytest.mark.parametrize(
    "key",
    [
        "dim",
        "num_heads",
        "num_layers",
        "hidden_scale",
        "max_period",
        "context",
        "text_card",
        "n_q",
        "dep_q",
        "card",
        "depformer_dim",
        "depformer_num_heads",
        "depformer_num_layers",
        "depformer_multi_linear",
        "depformer_weights_per_step",
        "depformer_pos_emb",
        "delays",
    ],
)
def test_rejects_config_without_setting(key: str) -> None:
    """Check that a config without a setting whose default Moshi cannot take raises ValueError.

    The settings are the sizes, the delays and the depformer settings whose LMModel defaults
    differ from Moshi's. The message names the setting.
    """
    lm_config = {name: value for name, value in LM_CONFIG.items() if name != key}
    with pytest.raises(ValueError, match=f"^{key} must be"):
        MoshiConfigReader(lm_config)
