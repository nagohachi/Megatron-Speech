import logging
import sys
from dataclasses import dataclass, replace
from unittest.mock import patch

import pytest
import torch
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.training.argument_utils import gpt_config_from_args
from megatron.training.arguments import parse_args, validate_args
from moshi.models import LMModel

from megatron_speech.components.decoders.moshi_depth import (
    MoshiDepthConfig,
    MoshiDepthDecoderConfig,
)
from megatron_speech.components.encoders.codebook_embedding import CodebookEmbeddingConfig
from megatron_speech.conversion.moshi import MoshiConfigReader
from megatron_speech.data.aligned_streams import (
    AlignedStreams,
    FrameStream,
    RecordingWindowing,
    StreamDelay,
    StreamDelayer,
    WindowSplitter,
)
from megatron_speech.data.multi_stream import (
    TEXT_STREAM_NAME,
    MultiStreamExampleBuilder,
    PackedMultiStreamBatch,
)
from megatron_speech.models.moshi import STREAM_ENCODER_ARGUMENT, MoshiConfig, build_moshi
from megatron_speech.models.multi_stream import MultiStreamMimoModel
from megatron_speech.training.config import ConfigDict
from megatron_speech.training.multi_stream_step import MultiStreamForwardStep
from megatron_speech.training.recipes import build_megatron_argv
from tests.numerical_error import TOLERANCES, WITH_DTYPES, calc_relative_error
from tests.tensor_parallel_shard import take_shard

logger = logging.getLogger(__name__)

PAD = 3
EPAD = 0
# One more input token, the initial one, makes 32 rows, which two ranks split.
TEXT_CARD = 31
AUDIO_CARD = 16
NUM_CODEBOOKS = 4
MAX_WINDOW_FRAMES = 12
NUM_RECORDING_FRAMES = 29
# A small Moshi with the settings of moshiko.
LM_CONFIG: ConfigDict = {
    "dim": 64,
    "text_card": TEXT_CARD,
    "num_heads": 4,
    "num_layers": 2,
    "hidden_scale": 4.125,
    "causal": True,
    "layer_scale": None,
    "context": MAX_WINDOW_FRAMES,
    "max_period": 10000,
    "gating": "silu",
    "norm": "rms_norm_f32",
    "positional_embedding": "rope",
}
HEAD_DIM = LM_CONFIG["dim"] // LM_CONFIG["num_heads"]
DEPTH_CONFIG = MoshiDepthConfig(
    hidden_size=16,
    num_hidden_layers=2,
    num_attention_heads=2,
    ffn_dim=88,
    num_codebooks=NUM_CODEBOOKS,
    input_size=LM_CONFIG["dim"],
    vocab_size=TEXT_CARD,
    audio_vocab_size=AUDIO_CARD,
)
MODEL_STREAM_NAMES = [f"moshi_{index}" for index in range(NUM_CODEBOOKS)]
USER_STREAM_NAMES = [f"user_{index}" for index in range(NUM_CODEBOOKS)]
AUDIO_STREAM_NAMES = [*MODEL_STREAM_NAMES, *USER_STREAM_NAMES]
FIRST_CODEBOOK_WEIGHT = 100.0
PADDING_WEIGHT = 0.5
# The weights of the two losses differ, so that swapping them changes the total.
TEXT_LOSS_WEIGHT = 0.5
AUDIO_LOSS_WEIGHT = 2.0
STREAM_DELAYS = {
    TEXT_STREAM_NAME: StreamDelay(num_delay_frames=0, initial_value=TEXT_CARD, padding_value=PAD),
    **{
        name: StreamDelay(
            num_delay_frames=0 if name.endswith("_0") else 1,
            initial_value=AUDIO_CARD,
            padding_value=AUDIO_CARD,
        )
        for name in AUDIO_STREAM_NAMES
    },
}
# Kyutai's windows: the last of the 29 frames is shorter than the others.
WINDOWING = RecordingWindowing(
    WindowSplitter(MAX_WINDOW_FRAMES, split_evenly=False, min_frames=0),
    StreamDelayer(STREAM_DELAYS, keep_length=True),
    delay_whole_recording=False,
)
EXAMPLE_BUILDER = MultiStreamExampleBuilder(
    MODEL_STREAM_NAMES, {PAD: PADDING_WEIGHT, EPAD: PADDING_WEIGHT}
)
# Frames where the second codebook of the user is absent, which Kyutai's code gives the id -1.
ABSENT_FRAMES = slice(4, 7)
ABSENT_STREAM_NAME = "user_1"
# Rows of the embedding tables are padded to a multiple of 4, not 128, so that the second rank of
# TP=2 holds rows of codes too, whose gradients are compared.
TABLE_ROW_MULTIPLE = 4
# Over 6 seeds, the largest bf16 gradient error is 5.09e-02 (TP=2); Kyutai's LMModel in bf16
# differs from itself in fp32 by up to 5.03e-02 on the same seeds.
GRADIENT_TOLERANCES = {**TOLERANCES, torch.bfloat16: 6e-2}

pytestmark = pytest.mark.gpu


@dataclass
class ReferenceLosses:
    """Text and audio losses of Kyutai's ``LMModel``, which the gradient test backpropagates."""

    text_loss: torch.Tensor
    audio_loss: torch.Tensor


@pytest.fixture(name="reference")
def build_reference() -> LMModel:
    """Build Kyutai's fp32 ``LMModel`` with random weights, the same on every rank.

    The RMSNorms start at ones and the output layers give almost equal logits; random scales
    check that each weight goes to its place.
    """
    torch.manual_seed(0)
    reference = LMModel(
        delays=[stream_delay.num_delay_frames for stream_delay in STREAM_DELAYS.values()],
        n_q=len(AUDIO_STREAM_NAMES),
        dep_q=NUM_CODEBOOKS,
        card=AUDIO_CARD,
        existing_text_padding_id=PAD,
        existing_text_end_padding_id=EPAD,
        depformer_dim=DEPTH_CONFIG.hidden_size,
        # Kyutai's MLP multiplies 2/3 of these features by as many of the gate.
        depformer_dim_feedforward=DEPTH_CONFIG.ffn_dim * 3 // 4,
        depformer_num_heads=DEPTH_CONFIG.num_attention_heads,
        depformer_num_layers=DEPTH_CONFIG.num_hidden_layers,
        depformer_multi_linear=True,
        depformer_weights_per_step=True,
        depformer_pos_emb="none",
        **LM_CONFIG,
    ).cuda()
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if name.endswith("alpha"):
                parameter.uniform_(0.5, 1.5)
            elif name.startswith(("text_linear", "linears")):
                parameter *= 5
    return reference


def build_moshi_config(dtype: torch.dtype, tensor_parallel_size: int) -> MoshiConfig:
    """Build the config of the Moshi under test, its LLM from ``MoshiConfigReader``'s arguments."""
    megatron_args = {
        **MoshiConfigReader(LM_CONFIG).build_megatron_args(),
        "tensor-model-parallel-size": tensor_parallel_size,
        "bf16": dtype == torch.bfloat16,
        "hidden-dropout": 0.0,
        "attention-dropout": 0.0,
        "micro-batch-size": 1,
        "seq-length": MAX_WINDOW_FRAMES,
        # The weight gradients go to .grad, without Megatron's data parallel wrapper.
        "no-gradient-accumulation-fusion": True,
    }
    with patch.object(sys, "argv", [sys.argv[0], *build_megatron_argv(megatron_args)]):
        args = parse_args()
    validate_args(args)
    # Without padding, the embeddings take Kyutai's text embeddings one to one.
    args.padded_vocab_size = args.vocab_size
    return MoshiConfig(
        llm_config=gpt_config_from_args(args),
        embedding_config=CodebookEmbeddingConfig(
            num_codes=AUDIO_CARD, make_vocab_size_divisible_by=TABLE_ROW_MULTIPLE
        ),
        decoder_config=MoshiDepthDecoderConfig(
            DEPTH_CONFIG,
            MODEL_STREAM_NAMES,
            FIRST_CODEBOOK_WEIGHT,
            make_vocab_size_divisible_by=TABLE_ROW_MULTIPLE,
        ),
        user_stream_names=USER_STREAM_NAMES,
        num_text_output_tokens=TEXT_CARD,
        text_loss_weight=TEXT_LOSS_WEIGHT,
        audio_loss_weight=AUDIO_LOSS_WEIGHT,
    )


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
    """Build the delayed windows of a random recording, with words, PAD and EPAD in its text.

    One codebook of the user is absent at ``ABSENT_FRAMES``.
    """
    generator = torch.Generator().manual_seed(1)
    text_token_ids = torch.tensor([PAD, PAD, EPAD, 7, 8, 30])
    values = {
        TEXT_STREAM_NAME: text_token_ids[
            torch.randint(len(text_token_ids), (NUM_RECORDING_FRAMES,), generator=generator)
        ]
    }
    for name in AUDIO_STREAM_NAMES:
        values[name] = torch.randint(AUDIO_CARD, (NUM_RECORDING_FRAMES,), generator=generator)
    streams = {}
    for name, stream_values in values.items():
        present_frame_mask = torch.ones(NUM_RECORDING_FRAMES, dtype=torch.bool)
        if name == ABSENT_STREAM_NAME:
            present_frame_mask[ABSENT_FRAMES] = False
        streams[name] = FrameStream(stream_values, present_frame_mask, present_frame_mask.clone())
    recording = AlignedStreams(streams)
    return [
        WINDOWING.take_window(recording, frames) for frames in WINDOWING.split(NUM_RECORDING_FRAMES)
    ]


def run_reference(reference: LMModel, windows: list[AlignedStreams]) -> ReferenceLosses:
    """Run Kyutai's ``LMModel`` on each window and take the losses over all the windows.

    The windows are delayed already, so the forward of ``LMModel``, which delays, is not used.

    Returns
    -------
    ReferenceLosses
        ``text_loss``: mean of the text cross entropies over the targets of all the windows,
        weighted by the example's loss mask (0.5 for PAD and EPAD), as in Kyutai's
        moshi-finetune. ``audio_loss``: mean of the cross entropies of Moshi's codebooks over
        their targets, with a weight of ``FIRST_CODEBOOK_WEIGHT`` for the first codebook.
    """
    text_sums = []
    audio_sums = []
    for window in windows:
        example = EXAMPLE_BUILDER.build(window)
        streams = [window.streams[name] for name in [TEXT_STREAM_NAME, *AUDIO_STREAM_NAMES]]
        codes = torch.stack(
            [
                stream.values.where(stream.present_frame_mask, reference.zero_token_id)
                for stream in streams
            ]
        )[None].cuda()
        target_masks = torch.stack(
            [stream.present_frame_mask & stream.target_frame_mask for stream in streams]
        )[:, 1:].cuda()
        hidden_states, text_logits = reference.forward_text(codes[:, :, :-1])
        audio_logits = reference.forward_depformer_training(codes[:, :, 1:], hidden_states)
        targets = codes[0, :, 1:]
        text_mask = target_masks[0]
        text_weights = example.loss_mask.cuda()[text_mask]
        text_cross_entropies = torch.nn.functional.cross_entropy(
            text_logits[0, 0, text_mask], targets[0, text_mask], reduction="none"
        )
        text_sums.append(
            torch.stack([(text_cross_entropies * text_weights).sum(), text_weights.sum()])
        )
        for index in range(NUM_CODEBOOKS):
            mask = target_masks[1 + index]
            weight = FIRST_CODEBOOK_WEIGHT if index == 0 else 1.0
            cross_entropies = torch.nn.functional.cross_entropy(
                audio_logits[0, index, mask], targets[1 + index, mask], reduction="none"
            )
            audio_sums.append(torch.stack([cross_entropies.sum() * weight, mask.sum() * weight]))
    text_sum, text_weight = torch.stack(text_sums).sum(0)
    audio_sum, audio_weight = torch.stack(audio_sums).sum(0)
    return ReferenceLosses(text_sum / text_weight, audio_sum / audio_weight)


def calc_forward_step_losses(
    moshi: MultiStreamMimoModel, windows: list[AlignedStreams]
) -> dict[str, torch.Tensor]:
    """Run the forward step of training on the packed windows, and return its losses.

    Returns
    -------
    dict[str, torch.Tensor]
        ``"text loss"`` and ``"audio loss"``: the losses that the forward step reports, detached,
        defined as those of ``run_reference``. ``"total loss"``: the loss that the training
        backpropagates, ``TEXT_LOSS_WEIGHT`` times the text loss plus ``AUDIO_LOSS_WEIGHT`` times
        the audio loss, with its graph.
    """
    batch = PackedMultiStreamBatch.build(
        [EXAMPLE_BUILDER.build(window) for window in windows], pad_to_multiple=1
    )
    forward_step = MultiStreamForwardStep(
        moshi.language_model.config, dict.fromkeys(AUDIO_STREAM_NAMES, STREAM_ENCODER_ARGUMENT)
    )
    loss, report_losses = forward_step(iter([batch]), moshi)
    _, report = report_losses(loss)
    return {**{name: value[0] for name, value in report.items()}, "total loss": loss}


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
        losses = calc_forward_step_losses(moshi, windows)
        reference_losses = run_reference(reference, windows)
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
    calc_forward_step_losses(moshi, windows)["total loss"].backward()
    reference_losses = run_reference(reference, windows)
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
