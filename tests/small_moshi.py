import sys
from dataclasses import dataclass
from unittest.mock import patch

import torch
from megatron.training.argument_utils import gpt_config_from_args
from megatron.training.arguments import parse_args, validate_args
from moshi.models import LMModel

from megatron_speech.components.decoders.moshi_depth import MoshiDepthConfig
from megatron_speech.conversion.moshi import MoshiConfigReader
from megatron_speech.data.aligned_streams import (
    AlignedStreams,
    FrameStream,
    RecordingWindowing,
    StreamDelay,
    StreamDelayer,
    WindowSplitter,
)
from megatron_speech.data.moshi import MoshiStreamConfig
from megatron_speech.data.multi_stream import (
    TEXT_STREAM_NAME,
    MultiStreamExampleBuilder,
    PackedMultiStreamBatch,
)
from megatron_speech.models.moshi import STREAM_ENCODER_ARGUMENT, MoshiConfig
from megatron_speech.models.multi_stream import MultiStreamMimoModel
from megatron_speech.training.config import ConfigDict
from megatron_speech.training.multi_stream_step import MultiStreamForwardStep
from megatron_speech.training.recipes import build_megatron_argv

PAD = 3
EPAD = 0
# One more input token, the initial one, makes 32 rows, which two ranks split.
TEXT_CARD = 31
AUDIO_CARD = 16
NUM_CODEBOOKS = 4
MAX_WINDOW_FRAMES = 12
NUM_RECORDING_FRAMES = 29
DIM = 64
DEPTH_CONFIG = MoshiDepthConfig(
    hidden_size=16,
    num_hidden_layers=2,
    num_attention_heads=2,
    ffn_dim=88,
    num_codebooks=NUM_CODEBOOKS,
    input_size=DIM,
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
# A small Moshi with the settings of moshiko, as the LMModel arguments of a Kyutai config.
LM_CONFIG: ConfigDict = {
    "dim": DIM,
    "text_card": TEXT_CARD,
    "existing_text_padding_id": PAD,
    "existing_text_end_padding_id": EPAD,
    "n_q": len(AUDIO_STREAM_NAMES),
    "dep_q": NUM_CODEBOOKS,
    "card": AUDIO_CARD,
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
    "depformer_dim": DEPTH_CONFIG.hidden_size,
    # Kyutai's MLP multiplies 2/3 of these features by as many of the gate.
    "depformer_dim_feedforward": DEPTH_CONFIG.ffn_dim * 3 // 4,
    "depformer_num_heads": DEPTH_CONFIG.num_attention_heads,
    "depformer_num_layers": DEPTH_CONFIG.num_hidden_layers,
    "depformer_multi_linear": True,
    "depformer_weights_per_step": True,
    "depformer_pos_emb": "none",
    "delays": [stream_delay.num_delay_frames for stream_delay in STREAM_DELAYS.values()],
}
STREAM_CONFIG = MoshiConfigReader(LM_CONFIG).build_stream_config()
HEAD_DIM = LM_CONFIG["dim"] // LM_CONFIG["num_heads"]
# Kyutai's windows: the last of the 29 frames is shorter than the others.
WINDOWING = RecordingWindowing(
    WindowSplitter(MAX_WINDOW_FRAMES, split_evenly=False, min_frames=0),
    StreamDelayer(STREAM_DELAYS, keep_length=True),
    delay_whole_recording=False,
)
# Frames where the second codebook of the user is absent, which Kyutai's code gives the id -1.
ABSENT_FRAMES = slice(4, 7)
ABSENT_STREAM_NAME = "user_1"
# Rows of the embedding tables are padded to a multiple of 4, not 128, so that the second rank of
# TP=2 holds rows of codes too, whose gradients are compared.
TABLE_ROW_MULTIPLE = 4


@dataclass
class ReferenceLosses:
    """Text and audio losses of Kyutai's ``LMModel``, which the gradient test backpropagates."""

    text_loss: torch.Tensor
    audio_loss: torch.Tensor


def build_reference_lm_model() -> LMModel:
    """Build Kyutai's fp32 ``LMModel`` with random weights, the same on every rank.

    The RMSNorms start at ones and the output layers give almost equal logits; random scales
    check that each weight goes to its place.
    """
    torch.manual_seed(0)
    reference = LMModel(**LM_CONFIG).cuda()
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if name.endswith("alpha"):
                parameter.uniform_(0.5, 1.5)
            elif name.startswith(("text_linear", "linears")):
                parameter *= 5
    return reference


def build_moshi_config(dtype: torch.dtype, tensor_parallel_size: int) -> MoshiConfig:
    """Build the config of the Moshi under test with ``MoshiConfigReader``."""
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
    return MoshiConfigReader(LM_CONFIG).build_moshi_config(
        gpt_config_from_args(args),
        FIRST_CODEBOOK_WEIGHT,
        TEXT_LOSS_WEIGHT,
        AUDIO_LOSS_WEIGHT,
        make_vocab_size_divisible_by=TABLE_ROW_MULTIPLE,
    )


def build_recording_windows() -> list[AlignedStreams]:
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


def build_example_builder(stream_config: MoshiStreamConfig) -> MultiStreamExampleBuilder:
    """Build the examples of Moshi's codebooks with Kyutai's weight of PAD and EPAD in the text."""
    return MultiStreamExampleBuilder(
        stream_config.audio_stream_names[: stream_config.dep_q],
        {
            stream_config.existing_text_padding_id: PADDING_WEIGHT,
            stream_config.existing_text_end_padding_id: PADDING_WEIGHT,
        },
    )


def run_reference(
    reference: LMModel, windows: list[AlignedStreams], stream_config: MoshiStreamConfig
) -> ReferenceLosses:
    """Run Kyutai's ``LMModel`` on each window and take the losses over all the windows.

    The windows are delayed already, so the forward of ``LMModel``, which delays, is not used.

    Parameters
    ----------
    reference
        The model, in fp32 or in bf16; the cross entropies are taken in fp32.
    windows
        Windows with the streams of ``stream_config``.
    stream_config
        Streams of the model, whose first ``dep_q`` codebooks have losses.

    Returns
    -------
    ReferenceLosses
        ``text_loss``: mean of the text cross entropies over the targets of all the windows,
        weighted by the example's loss mask (0.5 for PAD and EPAD), as in Kyutai's
        moshi-finetune. ``audio_loss``: mean of the cross entropies of Moshi's codebooks over
        their targets, with a weight of ``FIRST_CODEBOOK_WEIGHT`` for the first codebook.
    """
    example_builder = build_example_builder(stream_config)
    text_sums = []
    audio_sums = []
    for window in windows:
        example = example_builder.build(window)
        streams = [
            window.streams[name] for name in [TEXT_STREAM_NAME, *stream_config.audio_stream_names]
        ]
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
            text_logits[0, 0, text_mask].float(), targets[0, text_mask], reduction="none"
        )
        text_sums.append(
            torch.stack([(text_cross_entropies * text_weights).sum(), text_weights.sum()])
        )
        for index in range(stream_config.dep_q):
            mask = target_masks[1 + index]
            weight = FIRST_CODEBOOK_WEIGHT if index == 0 else 1.0
            cross_entropies = torch.nn.functional.cross_entropy(
                audio_logits[0, index, mask].float(), targets[1 + index, mask], reduction="none"
            )
            audio_sums.append(torch.stack([cross_entropies.sum() * weight, mask.sum() * weight]))
    text_sum, text_weight = torch.stack(text_sums).sum(0)
    audio_sum, audio_weight = torch.stack(audio_sums).sum(0)
    return ReferenceLosses(text_sum / text_weight, audio_sum / audio_weight)


def calc_forward_step_losses(
    moshi: MultiStreamMimoModel, windows: list[AlignedStreams], stream_config: MoshiStreamConfig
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
        [build_example_builder(stream_config).build(window) for window in windows],
        pad_to_multiple=1,
    )
    forward_step = MultiStreamForwardStep(
        moshi.language_model.config,
        dict.fromkeys(stream_config.audio_stream_names, STREAM_ENCODER_ARGUMENT),
    )
    loss, report_losses = forward_step(iter([batch]), moshi)
    _, report = report_losses(loss)
    return {**{name: value[0] for name, value in report.items()}, "total loss": loss}
