import logging
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import torch
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from moshi.models.lm import LMModel
from moshi.modules.transformer import StreamingTransformer

from megatron_speech.components.decoders.moshi_depth import (
    MoshiDepthConfig,
    MoshiDepthDecoder,
    MoshiDepthDecoderConfig,
    MoshiDepthTransformer,
)
from tests.hf_reference import take_rank0_path
from tests.numerical_error import TOLERANCES, WITH_DTYPES, calc_relative_error
from tests.tensor_parallel_shard import take_shard

pytestmark = pytest.mark.gpu
logger = logging.getLogger(__name__)

DEPTH_CONFIG = MoshiDepthConfig(
    hidden_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    ffn_dim=192,
    input_size=96,
    vocab_size=31,
    audio_vocab_size=30,
)
# Names of the streams of the codebooks, in the order that the decoder predicts them; the
# tests pass the streams in another order.
STREAM_NAMES = [f"codebook_{index}" for index in range(DEPTH_CONFIG.num_codebooks)]
DECODER_CONFIG = MoshiDepthDecoderConfig(
    DEPTH_CONFIG, STREAM_NAMES, first_codebook_weight_multiplier=100.0
)
# The codebook that is absent at frame 0 while the others are present, so that the input of
# the next codebook takes a zero embedding there.
ABSENT_CODEBOOK = 2
NUM_FRAMES = 32
# Over 30 seeds, the largest bf16 gradient error is 2.1e-02 (an MLP weight of layer 1, TP=2), and
# 1.75e-02 with the reference RMSNorm scales at ones; through the decoder, 2.67e-02 (an MLP weight
# of the depth transformer, TP=1).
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


def build_llm_config(dtype: torch.dtype, tensor_parallel_size: int) -> TransformerConfig:
    """Build the config of an LLM of ``dtype`` that the modules under test take."""
    return TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=tensor_parallel_size,
        tensor_model_parallel_size=tensor_parallel_size,
        bf16=dtype == torch.bfloat16,
        params_dtype=dtype,
    )


def calc_reference_transformer_shards(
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
    depth_transformer = MoshiDepthTransformer(
        DEPTH_CONFIG,
        build_llm_config(dtype, tensor_parallel_size),
        ProcessGroupCollection.use_mpu_process_groups(),
    ).cuda()
    parameters = dict(depth_transformer.named_parameters())
    shards = calc_reference_transformer_shards(dict(reference_transformer.named_parameters()))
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
    reference_gradients = calc_reference_transformer_shards(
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


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_codebooks", 0),
        ("num_attention_heads", 3),
        ("ffn_dim", 191),
        ("hidden_act", "tanh"),
        ("input_size", 0),
        ("vocab_size", 0),
        ("audio_vocab_size", 0),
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


@pytest.fixture(name="reference_lm_model")
def build_reference_lm_model() -> LMModel:
    """Build Kyutai's fp32 ``LMModel`` with random weights, the same on every rank.

    Only its depth transformer, embeddings and output layers are used. The RMSNorms of the depth
    transformer start at ones; random scales check that each takes the right weight.
    """
    torch.manual_seed(0)
    reference_lm_model = LMModel(
        delays=[0] * (DEPTH_CONFIG.num_codebooks + 1),
        n_q=DEPTH_CONFIG.num_codebooks,
        dep_q=DEPTH_CONFIG.num_codebooks,
        card=DEPTH_CONFIG.audio_vocab_size,
        text_card=DEPTH_CONFIG.vocab_size,
        dim=DEPTH_CONFIG.input_size,
        num_heads=4,
        num_layers=1,
        norm="rms_norm_f32",
        causal=True,
        gating="silu",
        positional_embedding="none",
        depformer_dim=DEPTH_CONFIG.hidden_size,
        # Kyutai's MLP multiplies 2/3 of these features by as many of the gate.
        depformer_dim_feedforward=DEPTH_CONFIG.ffn_dim * 3 // 4,
        depformer_num_heads=DEPTH_CONFIG.num_attention_heads,
        depformer_num_layers=DEPTH_CONFIG.num_hidden_layers,
        depformer_multi_linear=True,
        depformer_weights_per_step=True,
        depformer_pos_emb="none",
    ).cuda()
    with torch.no_grad():
        for name, parameter in reference_lm_model.depformer.named_parameters():
            if name.endswith("alpha"):
                parameter.uniform_(0.5, 1.5)
    return reference_lm_model


def calc_reference_decoder_shards(
    reference_tensors: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Calculate the part of each reference tensor of the decoder that this rank holds.

    Parameters
    ----------
    reference_tensors
        Weights of ``LMModel``, or their gradients, by their names in it.

    Returns
    -------
    dict[str, torch.Tensor]
        Parts of the tensors, by the names of the parameters of ``MoshiDepthDecoder``.
    """

    def take_table_shard(table: torch.Tensor) -> torch.Tensor:
        """Pad the rows of an embedding table as the decoder does, and take this rank's shard."""
        num_padding_rows = -table.size(0) % DECODER_CONFIG.make_vocab_size_divisible_by
        return take_shard(torch.nn.functional.pad(table, (0, 0, 0, num_padding_rows)), 0)

    transformer_tensors = {
        name.removeprefix("depformer."): tensor
        for name, tensor in reference_tensors.items()
        if name.startswith("depformer.")
    }
    shards = {
        f"depth_transformer.{name}": shard
        for name, shard in calc_reference_transformer_shards(transformer_tensors).items()
    }
    shards["text_embed_tokens.weight"] = take_table_shard(
        reference_tensors["depformer_text_emb.weight"]
    )
    for index in range(DEPTH_CONFIG.num_codebooks):
        shards[f"input_projections.{index}.weight"] = take_shard(
            reference_tensors[f"depformer_in.{index}.weight"], 0
        )
        shards[f"lm_heads.{index}.weight"] = take_shard(
            reference_tensors[f"linears.{index}.weight"], 0
        )
    for index in range(DEPTH_CONFIG.num_codebooks - 1):
        shards[f"embed_tokens.{index}.weight"] = take_table_shard(
            reference_tensors[f"depformer_emb.{index}.weight"]
        )
    return shards


def build_depth_decoder(dtype: torch.dtype, tensor_parallel_size: int) -> MoshiDepthDecoder:
    """Build the decoder under test for an LLM of ``dtype``."""
    return MoshiDepthDecoder(
        DECODER_CONFIG,
        build_llm_config(dtype, tensor_parallel_size),
        ProcessGroupCollection.use_mpu_process_groups(),
    ).cuda()


@pytest.fixture(name="depth_decoder")
def load_reference_weights_into_depth_decoder(
    reference_lm_model: LMModel, dtype: torch.dtype, tensor_parallel_size: int
) -> MoshiDepthDecoder:
    """Build the decoder under test with this rank's part of the reference weights."""
    depth_decoder = build_depth_decoder(dtype, tensor_parallel_size)
    parameters = dict(depth_decoder.named_parameters())
    shards = calc_reference_decoder_shards(dict(reference_lm_model.named_parameters()))
    assert parameters.keys() == shards.keys()
    with torch.no_grad():
        for name, shard in shards.items():
            assert parameters[name].shape == shard.shape, name
            parameters[name].copy_(shard)
    return depth_decoder


@dataclass
class DecoderInputs:
    """Inputs of ``MoshiDepthDecoder.forward`` for ``NUM_FRAMES`` frames, the same on every rank.

    ``codes``, ``target_masks`` and ``present_masks`` are ``[num_codebooks, num_frames]`` in
    the order of ``STREAM_NAMES``.
    """

    hidden_states: torch.Tensor
    text_targets: torch.Tensor
    codes: torch.Tensor
    target_masks: torch.Tensor
    present_masks: torch.Tensor

    def build_keyword_arguments(
        self, dtype: torch.dtype
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Build the keyword arguments of the decoder, with the streams in reverse order."""

        def split_streams(values: torch.Tensor) -> dict[str, torch.Tensor]:
            """Return the row of each stream, keyed by its name, the last stream first."""
            return {name: values[index] for index, name in reversed(list(enumerate(STREAM_NAMES)))}

        return {
            "hidden_states": self.hidden_states.to(dtype),
            "text_targets": self.text_targets,
            "audio_targets": split_streams(self.codes),
            "audio_target_masks": split_streams(self.target_masks),
            "audio_present_masks": split_streams(self.present_masks),
        }


def build_decoder_inputs(num_frames: int) -> DecoderInputs:
    """Build random inputs, with initial tokens, no targets and absent codebooks among them.

    At frame 0, only ``ABSENT_CODEBOOK`` is absent. About half of the frames that are present but
    no target hold the initial token, as the frames before a delay do.
    """
    generator = torch.Generator("cuda").manual_seed(2)
    present_masks = (
        torch.rand(DEPTH_CONFIG.num_codebooks, num_frames, device="cuda", generator=generator) < 0.8
    )
    if num_frames:
        present_masks[:, 0] = True
        present_masks[ABSENT_CODEBOOK, 0] = False
    target_masks = present_masks & (
        torch.rand(DEPTH_CONFIG.num_codebooks, num_frames, device="cuda", generator=generator) < 0.8
    )
    codes = torch.randint(
        DEPTH_CONFIG.audio_vocab_size,
        (DEPTH_CONFIG.num_codebooks, num_frames),
        device="cuda",
        generator=generator,
    )
    initial_token_mask = ~target_masks & (
        torch.rand(DEPTH_CONFIG.num_codebooks, num_frames, device="cuda", generator=generator) < 0.5
    )
    return DecoderInputs(
        hidden_states=torch.randn(
            num_frames, DEPTH_CONFIG.input_size, device="cuda", generator=generator
        ).requires_grad_(),
        text_targets=torch.randint(
            DEPTH_CONFIG.vocab_size + 1, (num_frames,), device="cuda", generator=generator
        ),
        codes=torch.where(initial_token_mask, DEPTH_CONFIG.audio_vocab_size, codes),
        target_masks=target_masks,
        present_masks=present_masks,
    )


def run_reference_decoder(
    reference_lm_model: LMModel, inputs: DecoderInputs, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Calculate Kyutai's loss of the codebooks from ``hidden_states``, the temporal output.

    The codebooks take the id -1 where they are absent, and the loss is that of
    moshi-finetune's ``compute_loss_with_mask``.
    """
    codes = torch.where(inputs.present_masks, inputs.codes, -1)
    # LMModel reads the text and the codebooks of the frames as [batch, streams, frames].
    sequence = torch.cat([inputs.text_targets[None], codes])[None]
    logits = reference_lm_model.forward_depformer_training(sequence, hidden_states[None])[0]
    losses = torch.nn.functional.cross_entropy(
        logits.float().flatten(0, 1),
        torch.where(inputs.target_masks, inputs.codes, 0).flatten(),
        reduction="none",
    ).view_as(inputs.codes)
    weights = inputs.target_masks.float()
    weights[0] *= DECODER_CONFIG.first_codebook_weight_multiplier
    return (losses * weights).sum() / weights.sum()


@WITH_DTYPES
def test_decoder_loss_matches_moshi(
    depth_decoder: MoshiDepthDecoder, reference_lm_model: LMModel, dtype: torch.dtype
) -> None:
    """Check that the loss is that of Kyutai's depth transformer and moshi-finetune."""
    inputs = build_decoder_inputs(NUM_FRAMES)
    with torch.no_grad():
        loss = depth_decoder(**inputs.build_keyword_arguments(dtype))
        reference_loss = run_reference_decoder(reference_lm_model, inputs, inputs.hidden_states)
    error = calc_relative_error(loss, reference_loss)
    logger.info("%s: decoder loss relative error %.2e", dtype, error)
    assert error < TOLERANCES[dtype]


@WITH_DTYPES
def test_decoder_gradients_match_moshi(
    depth_decoder: MoshiDepthDecoder, reference_lm_model: LMModel, dtype: torch.dtype
) -> None:
    """Check that the gradients of the LLM's outputs and of every weight are those of Kyutai's."""
    inputs = build_decoder_inputs(NUM_FRAMES)
    reference_hidden_states = inputs.hidden_states.detach().clone().requires_grad_()
    depth_decoder(**inputs.build_keyword_arguments(dtype)).backward()
    run_reference_decoder(reference_lm_model, inputs, reference_hidden_states).backward()
    reference_gradients = calc_reference_decoder_shards(
        {name: weight.grad for name, weight in reference_lm_model.named_parameters()}
    )
    errors = {
        "hidden_states": calc_relative_error(
            inputs.hidden_states.grad, reference_hidden_states.grad
        )
    }
    for name, weight in depth_decoder.named_parameters():
        errors[name] = calc_relative_error(weight.grad, reference_gradients[name])
    worst_name = max(errors, key=errors.get)
    logger.info(
        "%s: decoder gradient max relative error %.2e (%s)", dtype, errors[worst_name], worst_name
    )
    assert errors[worst_name] < GRADIENT_TOLERANCES[dtype]


@pytest.mark.parametrize("dtype", [torch.float32], ids=str)
def test_decoder_reads_zeros_for_absent_codebook(depth_decoder: MoshiDepthDecoder) -> None:
    """Check that the code of an absent codebook does not change the loss.

    The code of ``ABSENT_CODEBOOK`` at frame 0 would be the input of the next codebook there.
    """
    inputs = build_decoder_inputs(NUM_FRAMES)
    changed_codes = inputs.codes.clone()
    changed_codes[ABSENT_CODEBOOK, 0] = (changed_codes[ABSENT_CODEBOOK, 0] + 1) % (
        DEPTH_CONFIG.audio_vocab_size + 1
    )
    with torch.no_grad():
        loss = depth_decoder(**inputs.build_keyword_arguments(torch.float32))
        changed_loss = depth_decoder(
            **replace(inputs, codes=changed_codes).build_keyword_arguments(torch.float32)
        )
    assert torch.equal(loss, changed_loss)


@WITH_DTYPES
def test_decoder_without_frames_gives_zero_loss_and_gradients(
    depth_decoder: MoshiDepthDecoder, dtype: torch.dtype
) -> None:
    """Check that a batch without audio frames gives a loss of 0 and gradients of 0."""
    loss = depth_decoder(**build_decoder_inputs(0).build_keyword_arguments(dtype))
    assert loss.item() == 0
    loss.backward()
    for name, weight in depth_decoder.named_parameters():
        assert weight.grad is not None, name
        assert not weight.grad.any(), name


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"stream_names": STREAM_NAMES[1:]}, "stream_names has 7 streams"),
        ({"stream_names": [STREAM_NAMES[0], *STREAM_NAMES[:-1]]}, "a stream twice"),
        ({"first_codebook_weight_multiplier": -1.0}, "first_codebook_weight_multiplier"),
        ({"make_vocab_size_divisible_by": 0}, "make_vocab_size_divisible_by"),
    ],
)
def test_rejects_invalid_decoder_config(
    changes: dict[str, list[str] | float | int], message: str
) -> None:
    """Check that streams that do not match the codebooks or an invalid number raise ValueError."""
    with pytest.raises(ValueError, match=message):
        replace(DECODER_CONFIG, **changes)


@pytest.mark.parametrize(
    ("decoder_config", "name"),
    [
        (DECODER_CONFIG, "audio_vocab_size"),
        (
            replace(
                DECODER_CONFIG,
                depth_config=replace(DEPTH_CONFIG, audio_vocab_size=32),
                make_vocab_size_divisible_by=130,
            ),
            "make_vocab_size_divisible_by",
        ),
    ],
)
def test_rejects_size_that_ranks_cannot_split_in_decoder(
    decoder_config: MoshiDepthDecoderConfig, name: str
) -> None:
    """Check that rows that 4 ranks cannot split raise ValueError that names the setting.

    ``DEPTH_CONFIG`` has 30 codes; with 32 codes, a multiple of 130 rows is no multiple of 4.
    """
    llm_config = TransformerConfig(
        num_layers=1, hidden_size=64, num_attention_heads=4, tensor_model_parallel_size=4
    )
    with pytest.raises(ValueError, match=name):
        MoshiDepthDecoder(decoder_config, llm_config)


@pytest.fixture(name="checkpoint_dir")
def save_checkpoint(depth_decoder: MoshiDepthDecoder, tmp_path: Path) -> Path:
    """Save the decoder with TP over all processes; return the directory that every rank reads."""
    checkpoint_dir = take_rank0_path(tmp_path)
    dist_checkpointing.save(depth_decoder.sharded_state_dict(), str(checkpoint_dir))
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
    checkpoint_dir: Path, reference_lm_model: LMModel
) -> None:
    """Check that a checkpoint saved with TP over all processes gives the weights with TP=1.

    The decoder holds the gated MLPs of the depth transformer and the padded embedding tables,
    whose parts on each rank a checkpoint of another TP size must put in their places.
    """
    depth_decoder = build_depth_decoder(torch.float32, 1)
    depth_decoder.load_state_dict(
        dist_checkpointing.load(depth_decoder.sharded_state_dict(), str(checkpoint_dir))
    )
    reference_weights = calc_reference_decoder_shards(dict(reference_lm_model.named_parameters()))
    for name, weight in depth_decoder.named_parameters():
        assert torch.equal(weight, reference_weights[name]), name
