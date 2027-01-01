import logging
from dataclasses import replace

import pytest
import torch
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from moshi.models import LMModel

from megatron_speech.components.decoders.moshi_depth import MoshiDepthDecoderConfig
from megatron_speech.components.encoders.codebook_embedding import CodebookEmbeddingConfig
from megatron_speech.data.aligned_streams import AlignedStreams
from megatron_speech.data.multi_stream import TEXT_STREAM_NAME
from megatron_speech.models.moshi import STREAM_ENCODER_ARGUMENT, build_moshi
from megatron_speech.models.multi_stream import MultiStreamMimoModel
from tests.numerical_error import TOLERANCES, WITH_DTYPES, calc_relative_error
from tests.small_moshi import (
    AUDIO_CARD,
    AUDIO_LOSS_WEIGHT,
    AUDIO_STREAM_NAMES,
    DEPTH_CONFIG,
    HEAD_DIM,
    LM_CONFIG,
    MODEL_STREAM_NAMES,
    NUM_CODEBOOKS,
    STREAM_CONFIG,
    TABLE_ROW_MULTIPLE,
    TEXT_CARD,
    TEXT_LOSS_WEIGHT,
    build_moshi_config,
    build_recording_windows,
    build_reference_lm_model,
    calc_forward_step_losses,
    run_reference,
)
from tests.tensor_parallel_shard import take_shard

logger = logging.getLogger(__name__)

# Over 6 seeds, the largest bf16 gradient error is 5.09e-02 (TP=2); Kyutai's LMModel in bf16
# differs from itself in fp32 by up to 5.03e-02 on the same seeds.
GRADIENT_TOLERANCES = {**TOLERANCES, torch.bfloat16: 6e-2}

pytestmark = pytest.mark.gpu


@pytest.fixture(name="reference")
def build_reference() -> LMModel:
    """Build Kyutai's fp32 ``LMModel`` with random weights, the same on every rank."""
    return build_reference_lm_model()


def calc_reference_shards(reference_tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Calculate the part of each reference tensor that this rank holds, by the names of Moshi.

    Parameters
    ----------
    reference_tensors
        Weights of ``LMModel``, or their gradients, by their names in it.

    Returns
    -------
    dict[str, torch.Tensor]
        Parts of the tensors, by the names of the parameters of ``build_moshi``'s model.
    """
    tensor_parallel_size = ProcessGroupCollection.use_mpu_process_groups().tp.size()

    def take_row_shard(table: torch.Tensor, row_multiple: int) -> torch.Tensor:
        """Pad the rows of a table with zeros to a multiple of ``row_multiple``, take a shard."""
        num_padding_rows = -table.size(0) % row_multiple
        return take_shard(torch.nn.functional.pad(table, (0, 0, 0, num_padding_rows)), 0)

    def add_layer_shards(source: str, target: str, num_heads: int, position: str) -> None:
        """Add the shards of one transformer layer; ``position`` is "" or ".<codebook>"."""
        qkv = reference_tensors[f"{source}.self_attn.in_projs{position or '.0'}.weight"]
        qkv = qkv.view(3, num_heads, -1, qkv.size(1))
        if not position:
            # Kyutai rotates the features 2i and 2i + 1 of a head, Megatron the features i and
            # i + HEAD_DIM / 2: put the even rows of q and k first, then the odd ones.
            rotated = qkv[:2].unflatten(2, (HEAD_DIM // 2, 2)).transpose(2, 3).flatten(2, 3)
            qkv = torch.cat([rotated, qkv[2:]])
        # Kyutai holds the q of all heads, then k, then v; Megatron the q, k and v of each head.
        shards[f"{target}.self_attention.linear_qkv{position}.weight"] = take_shard(
            qkv.transpose(0, 1).flatten(0, 2), 0
        )
        shards[f"{target}.self_attention.linear_proj{position}.weight"] = take_shard(
            reference_tensors[f"{source}.self_attn.out_projs{position or '.0'}.weight"], 1
        )
        gating = f"{source}.gating{position}"
        # Each rank holds its features of the gate, then those that the gate multiplies.
        shards[f"{target}.mlp.linear_fc1{position}.weight"] = torch.cat(
            [
                take_shard(half, 0)
                for half in reference_tensors[f"{gating}.linear_in.weight"].chunk(2)
            ]
        )
        shards[f"{target}.mlp.linear_fc2{position}.weight"] = take_shard(
            reference_tensors[f"{gating}.linear_out.weight"], 1
        )

    def add_temporal_transformer_shards() -> None:
        """Add the shards of the text embeddings, the temporal layers and the output layer."""
        shards["language_model.embedding.word_embeddings.weight"] = take_row_shard(
            reference_tensors["text_emb.weight"], tensor_parallel_size
        )
        for layer in range(LM_CONFIG["num_layers"]):
            source = f"transformer.layers.{layer}"
            target = f"language_model.decoder.layers.{layer}"
            add_layer_shards(source, target, LM_CONFIG["num_heads"], "")
            for norm, attribute in {
                "1": "self_attention.linear_qkv",
                "2": "mlp.linear_fc1",
            }.items():
                shards[f"{target}.{attribute}.layer_norm_weight"] = reference_tensors[
                    f"{source}.norm{norm}.alpha"
                ].flatten()
        shards["language_model.decoder.final_layernorm.weight"] = reference_tensors[
            "out_norm.alpha"
        ].flatten()
        # The output layer has a row for the initial token too, which no target reads.
        shards["language_model.output_layer.weight"] = take_row_shard(
            reference_tensors["text_linear.weight"], TEXT_CARD + 1
        )

    def add_depth_decoder_shards() -> None:
        """Add the shards of the depth decoder's tables, layers and heads of each codebook."""
        shards["audio_decoder.text_embed_tokens.weight"] = take_row_shard(
            reference_tensors["depformer_text_emb.weight"], TABLE_ROW_MULTIPLE
        )
        for index in range(NUM_CODEBOOKS - 1):
            shards[f"audio_decoder.embed_tokens.{index}.weight"] = take_row_shard(
                reference_tensors[f"depformer_emb.{index}.weight"], TABLE_ROW_MULTIPLE
            )
        for layer in range(DEPTH_CONFIG.num_hidden_layers):
            source = f"depformer.layers.{layer}"
            target = f"audio_decoder.depth_transformer.transformer.layers.{layer}"
            for norm, reference_norm in {"input_layernorm": "1", "pre_mlp_layernorm": "2"}.items():
                shards[f"{target}.{norm}.weight"] = reference_tensors[
                    f"{source}.norm{reference_norm}.alpha"
                ].flatten()
            for index in range(NUM_CODEBOOKS):
                add_layer_shards(source, target, DEPTH_CONFIG.num_attention_heads, f".{index}")
        for index in range(NUM_CODEBOOKS):
            shards[f"audio_decoder.input_projections.{index}.weight"] = take_shard(
                reference_tensors[f"depformer_in.{index}.weight"], 0
            )
            shards[f"audio_decoder.lm_heads.{index}.weight"] = take_shard(
                reference_tensors[f"linears.{index}.weight"], 0
            )

    shards = {}
    for index, name in enumerate(AUDIO_STREAM_NAMES):
        encoder = f"modality_submodules.{name}.encoders.{STREAM_ENCODER_ARGUMENT.encoder_name}"
        shards[f"{encoder}.embedding.weight"] = take_row_shard(
            reference_tensors[f"emb.{index}.weight"], TABLE_ROW_MULTIPLE
        )
    add_temporal_transformer_shards()
    add_depth_decoder_shards()
    return shards


@pytest.fixture(name="moshi")
def build_moshi_with_reference_weights(
    reference: LMModel, dtype: torch.dtype, tensor_parallel_size: int
) -> MultiStreamMimoModel:
    """Build the Moshi under test with this rank's part of the reference weights."""
    model_parallel_cuda_manual_seed(0)
    moshi = build_moshi(
        build_moshi_config(dtype, tensor_parallel_size),
        ProcessGroupCollection.use_mpu_process_groups(),
    ).cuda()
    parameters = dict(moshi.named_parameters())
    shards = calc_reference_shards(dict(reference.named_parameters()))
    assert parameters.keys() == shards.keys()
    with torch.no_grad():
        for name, shard in shards.items():
            assert parameters[name].shape == shard.shape, name
            parameters[name].copy_(shard)
    return moshi


@pytest.fixture(name="windows")
def build_windows() -> list[AlignedStreams]:
    """Build the delayed windows of a random recording."""
    return build_recording_windows()


@WITH_DTYPES
def test_losses_match_moshi(
    moshi: MultiStreamMimoModel,
    reference: LMModel,
    windows: list[AlignedStreams],
    dtype: torch.dtype,
    tensor_parallel_size: int,
) -> None:
    """Check that the text, audio and total losses are those of Kyutai's ``LMModel``."""
    with torch.no_grad():
        losses = calc_forward_step_losses(moshi, windows, STREAM_CONFIG)
        reference_losses = run_reference(reference, windows, STREAM_CONFIG)
    expected = {
        "text loss": reference_losses.text_loss,
        "audio loss": reference_losses.audio_loss,
        "total loss": TEXT_LOSS_WEIGHT * reference_losses.text_loss
        + AUDIO_LOSS_WEIGHT * reference_losses.audio_loss,
    }
    errors = {name: calc_relative_error(losses[name], value) for name, value in expected.items()}
    logger.info(
        "%s, TP=%d: loss relative errors %s",
        dtype,
        tensor_parallel_size,
        ", ".join(f"{name} {error:.2e}" for name, error in errors.items()),
    )
    assert max(errors.values()) < TOLERANCES[dtype], errors


@WITH_DTYPES
def test_gradients_match_moshi(
    moshi: MultiStreamMimoModel,
    reference: LMModel,
    windows: list[AlignedStreams],
    dtype: torch.dtype,
    tensor_parallel_size: int,
) -> None:
    """Check that the total loss gives every parameter the gradient of Kyutai's ``LMModel``."""
    calc_forward_step_losses(moshi, windows, STREAM_CONFIG)["total loss"].backward()
    reference_losses = run_reference(reference, windows, STREAM_CONFIG)
    (
        TEXT_LOSS_WEIGHT * reference_losses.text_loss
        + AUDIO_LOSS_WEIGHT * reference_losses.audio_loss
    ).backward()
    parameters = dict(moshi.named_parameters())
    reference_grads = {name: param.grad for name, param in reference.named_parameters()}
    errors = {
        name: calc_relative_error(parameters[name].grad, expected_grad)
        for name, expected_grad in calc_reference_shards(reference_grads).items()
    }
    name, error = max(errors.items(), key=lambda item: item[1])
    logger.info(
        "%s, TP=%d: gradient max relative error %.2e (%s)", dtype, tensor_parallel_size, error, name
    )
    # A NaN error, of a shard without a gradient, fails too.
    assert all(error < GRADIENT_TOLERANCES[dtype] for error in errors.values()), errors


@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        ("user_stream_names", ["moshi_0"], "must differ from each other"),
        ("user_stream_names", [TEXT_STREAM_NAME], "must differ from each other"),
        ("num_text_output_tokens", TEXT_CARD - 1, "num_text_output_tokens"),
        ("embedding_config", CodebookEmbeddingConfig(num_codes=AUDIO_CARD * 2), "num_codes"),
        (
            "decoder_config",
            MoshiDepthDecoderConfig(
                replace(DEPTH_CONFIG, input_size=LM_CONFIG["dim"] // 2), MODEL_STREAM_NAMES
            ),
            "input_size",
        ),
        ("llm_config.vocab_size", TEXT_CARD, "llm_config.vocab_size"),
        ("llm_config.transformer.pipeline_model_parallel_size", 2, "pipeline_model_parallel_size"),
    ],
)
def test_rejects_invalid_config(
    tensor_parallel_size: int,
    setting: str,
    value: list[str] | int | CodebookEmbeddingConfig | MoshiDepthDecoderConfig,
    message: str,
) -> None:
    """Check that streams that repeat or sizes that differ raise ValueError naming them.

    ``setting`` is the path of the setting in ``MoshiConfig``, such as ``llm_config.vocab_size``.
    """
    config = build_moshi_config(torch.float32, tensor_parallel_size)
    *parent_names, name = setting.split(".")
    parent = config
    for parent_name in parent_names:
        parent = getattr(parent, parent_name)
    setattr(parent, name, value)
    with pytest.raises(ValueError, match=message):
        build_moshi(config, ProcessGroupCollection.use_mpu_process_groups())
