import logging
from dataclasses import replace

import numpy as np
import pytest
import torch
from moshi.models import LMModel

from megatron_speech.data.aligned_streams import (
    AlignedStreams,
    FrameStream,
    RecordingWindowing,
    StreamDelay,
    StreamDelayer,
    WindowSplitter,
)
from megatron_speech.data.multi_stream import TEXT_STREAM_NAME, MultiStreamExampleBuilder
from megatron_speech.evaluation.moshi_loss import MoshiLossCalculator, MoshiLosses
from tests.numerical_error import WITH_DTYPES

logger = logging.getLogger(__name__)

PAD = 3
EPAD = 0
TEXT_CARD = 31
AUDIO_CARD = 16
NUM_CODEBOOKS = 4
MAX_WINDOW_FRAMES = 12
# The reference runs the same model in the same dtype, with the windows in one batch; the largest
# errors measured were 2.1e-7 in fp32 and 3.2e-4 in bf16.
MAX_RELATIVE_ERRORS = {torch.float32: 1e-5, torch.bfloat16: 1e-3}
# Weights of the first codebook and of PAD (and for Kyutai EPAD) in both training codes.
FIRST_CODEBOOK_WEIGHT = 100.0
PADDING_WEIGHT = 0.5

# The codebooks of the model's speaker, which the model predicts, then those of the user.
AUDIO_STREAM_NAMES = [
    f"{speaker}_{codebook}" for speaker in ("model", "user") for codebook in range(NUM_CODEBOOKS)
]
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
KYUTAI_WINDOWING = RecordingWindowing(
    WindowSplitter(MAX_WINDOW_FRAMES, split_evenly=False, min_frames=0),
    StreamDelayer(STREAM_DELAYS, keep_length=True),
    delay_whole_recording=False,
)
JMOSHI_WINDOWING = RecordingWindowing(
    WindowSplitter(MAX_WINDOW_FRAMES, split_evenly=True, min_frames=2),
    StreamDelayer(STREAM_DELAYS, keep_length=False),
    delay_whole_recording=True,
)
KYUTAI_EXAMPLE_BUILDER = MultiStreamExampleBuilder(
    AUDIO_STREAM_NAMES[:NUM_CODEBOOKS], {PAD: PADDING_WEIGHT, EPAD: PADDING_WEIGHT}
)
JMOSHI_EXAMPLE_BUILDER = MultiStreamExampleBuilder(
    AUDIO_STREAM_NAMES[:NUM_CODEBOOKS], {PAD: PADDING_WEIGHT}
)
# Mask of a stream of one window that is absent, or that has no target.
EMPTY_FRAME_MASK = torch.zeros(MAX_WINDOW_FRAMES, dtype=torch.bool)
# A recording of one window whose text has PAD and a word.
WITH_ONE_WINDOW = pytest.mark.parametrize(
    ("text_token_ids", "num_frames"), [([PAD, 5], MAX_WINDOW_FRAMES)]
)
# A text with words, PAD and EPAD, and texts that lack some of them.
WITH_TEXTS = pytest.mark.parametrize(
    "text_token_ids",
    [[PAD, PAD, PAD, EPAD, 7, 8, 30], [PAD], [5, 6]],
    ids=["mixed", "only-padding", "only-words"],
)


@pytest.fixture(name="lm_model")
def build_lm_model(dtype: torch.dtype) -> LMModel:
    """Build a small Moshi with random weights and the settings of moshiko."""
    torch.manual_seed(0)
    lm_model = LMModel(
        delays=[stream_delay.num_delay_frames for stream_delay in STREAM_DELAYS.values()],
        n_q=len(AUDIO_STREAM_NAMES),
        dep_q=NUM_CODEBOOKS,
        card=AUDIO_CARD,
        text_card=TEXT_CARD,
        existing_text_padding_id=PAD,
        existing_text_end_padding_id=EPAD,
        dim=32,
        num_heads=4,
        num_layers=2,
        hidden_scale=4.125,
        causal=True,
        context=MAX_WINDOW_FRAMES,
        gating="silu",
        norm="rms_norm_f32",
        positional_embedding="rope",
        depformer_dim=16,
        depformer_dim_feedforward=66,
        depformer_num_heads=2,
        depformer_num_layers=2,
        depformer_multi_linear=True,
        depformer_gating="silu",
        depformer_pos_emb="none",
        depformer_weights_per_step=True,
    )
    # The initial weights give almost equal logits, which would hide errors in the inputs.
    with torch.no_grad():
        for name, parameter in lm_model.named_parameters():
            if name.startswith(("text_linear", "linears")):
                parameter *= 5
    return lm_model.to(dtype).eval()


@pytest.fixture(name="calculator")
def build_calculator(lm_model: LMModel, average_padding_separately: bool) -> MoshiLossCalculator:
    """Build the calculator with the settings of Kyutai, or of J-Moshi if the PAD is separate."""
    return MoshiLossCalculator(
        lm_model,
        JMOSHI_EXAMPLE_BUILDER if average_padding_separately else KYUTAI_EXAMPLE_BUILDER,
        AUDIO_STREAM_NAMES,
        FIRST_CODEBOOK_WEIGHT,
        average_padding_separately,
    )


@pytest.fixture(name="recording")
def build_recording(text_token_ids: list[int], num_frames: int) -> AlignedStreams:
    """Build random audio and a random text of ``text_token_ids``, before the delay."""
    generator = torch.Generator().manual_seed(num_frames)
    token_indices = torch.randint(len(text_token_ids), (num_frames,), generator=generator)
    values = {TEXT_STREAM_NAME: torch.tensor(text_token_ids)[token_indices]}
    for name in AUDIO_STREAM_NAMES:
        values[name] = torch.randint(AUDIO_CARD, (num_frames,), generator=generator)
    full_frame_mask = torch.ones(num_frames, dtype=torch.bool)
    return AlignedStreams(
        {
            name: FrameStream(stream, full_frame_mask, full_frame_mask)
            for name, stream in values.items()
        }
    )


def stack_codes(streams: AlignedStreams) -> torch.Tensor:
    """Stack the streams into the ``[stream, frame]`` codes that the training codes read."""
    return torch.stack([stream.values for stream in streams.streams.values()])


def calc_losses_of_windows(
    calculator: MoshiLossCalculator, recording: AlignedStreams, windowing: RecordingWindowing
) -> MoshiLosses:
    """Calculate the losses over all the windows of ``recording`` together."""
    first_sums, *other_sums = [
        calculator.sum_cross_entropies(windowing.take_window(recording, frames))
        for frames in windowing.split(recording.num_frames)
    ]
    return calculator.calc_losses(sum(other_sums, start=first_sums))


def pad_and_stack(windows: list[torch.Tensor]) -> torch.Tensor:
    """Pad ``[stream, frame]`` windows at their ends with -1, LMModel's id of no token."""
    num_frames = max(window.size(1) for window in windows)
    return torch.stack(
        [
            torch.nn.functional.pad(window, (0, num_frames - window.size(1)), value=-1)
            for window in windows
        ]
    )


def split_windows_as_kyutai(recording_codes: torch.Tensor) -> torch.Tensor:
    """Split a recording into a batch of windows as Kyutai's moshi-finetune, before the delay.

    Kyutai pads the last window before the delay, so that the last frame of its delayed codebooks
    stays a target. ``StreamDelayer`` keeps the length of the window and drops this frame, as it
    does in the other windows; it is left out here.
    """
    windows = [window.clone() for window in recording_codes.split(MAX_WINDOW_FRAMES, dim=1)]
    for index, stream_delay in enumerate(STREAM_DELAYS.values()):
        if stream_delay.num_delay_frames == 1:
            windows[-1][index, -1] = -1
    return pad_and_stack(windows)


def run_kyutai_training_code(lm_model: LMModel, codes: torch.Tensor) -> MoshiLosses:
    """Run ``lm_model`` on a batch of windows and return the losses of Kyutai's ``evaluate``.

    Parameters
    ----------
    lm_model
        The model.
    codes
        ``[window, stream, frame]`` tokens before the delay, with -1 after the end of a window
        that is shorter than the others.

    Returns
    -------
    MoshiLosses
        The text loss and the audio loss, each the weighted mean over the targets of all the
        windows. PAD and EPAD have ``PADDING_WEIGHT``, the first codebook has
        ``FIRST_CODEBOOK_WEIGHT``, and the other targets have 1.
    """

    def calc_weighted_mean(
        logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor
    ) -> float:
        """Average the cross entropy as Kyutai's ``compute_loss_with_mask``.

        Parameters
        ----------
        logits
            ``[window, stream, frame, token]`` logits, aligned with ``targets``.
        targets
            ``[window, stream, frame]`` token ids.
        mask
            ``[window, stream, frame]`` bool, False where there is no target.
        weights
            ``[window, stream, frame]`` weights of the targets, read only where ``mask`` is True.

        Returns
        -------
        float
            Sum of the weighted cross entropies of the targets, divided by the sum of their weights.
        """
        weights = (weights * mask).flatten()
        targets = targets.where(mask, 0).flatten()
        losses = torch.nn.functional.cross_entropy(
            logits.flatten(0, -2).float(), targets, reduction="none"
        )
        # LMModel.forward gives NaN logits where there is no target.
        return (losses.where(weights > 0, 0) * weights).sum().item() / weights.sum().item()

    with torch.no_grad():
        output = lm_model(codes)
    text_targets, audio_targets = codes[:, :1], codes[:, 1 : NUM_CODEBOOKS + 1]
    text_weights = torch.ones(text_targets.shape)
    text_weights[(text_targets == PAD) | (text_targets == EPAD)] = PADDING_WEIGHT
    audio_weights = torch.ones(audio_targets.shape)
    audio_weights[:, 0] = FIRST_CODEBOOK_WEIGHT
    return MoshiLosses(
        calc_weighted_mean(output.text_logits, text_targets, output.text_mask, text_weights),
        calc_weighted_mean(output.logits, audio_targets, output.mask, audio_weights),
    )


def split_windows_as_jmoshi(recording_codes: torch.Tensor) -> list[torch.Tensor]:
    """Delay a recording and split it as J-Moshi's ``preprocess_function``."""
    num_streams, num_frames = recording_codes.shape
    initial_ids = torch.tensor([[TEXT_CARD]] + [[AUDIO_CARD]] * (num_streams - 1))
    padding_ids = torch.tensor([[PAD]] + [[AUDIO_CARD]] * (num_streams - 1))
    delayed_codes = torch.cat([initial_ids, recording_codes, padding_ids], dim=1)
    for index, stream_delay in enumerate(STREAM_DELAYS.values()):
        if stream_delay.num_delay_frames == 1:
            delayed_codes[index] = torch.cat(
                [initial_ids[index], initial_ids[index], recording_codes[index]]
            )
    num_windows = -(-(num_frames + 2) // MAX_WINDOW_FRAMES)
    return [
        torch.from_numpy(window)
        for window in np.array_split(delayed_codes.numpy(), num_windows, axis=1)
    ]


def run_jmoshi_training_code(lm_model: LMModel, windows: list[torch.Tensor]) -> MoshiLosses:
    """Run ``lm_model`` on a recording's windows and return the losses of J-Moshi's ``forward``.

    J-Moshi also takes a loss at the PAD that the delay adds to the end of the text, which
    ``StreamDelayer`` does not make a target; it is left out here.

    Parameters
    ----------
    lm_model
        The model.
    windows
        ``[stream, frame]`` tokens of each window of the recording, as
        ``split_windows_as_jmoshi`` returns them.

    Returns
    -------
    MoshiLosses
        The text loss, which is the mean over the targets other than PAD plus ``PADDING_WEIGHT``
        times the mean over PAD, and the audio loss, which is the weighted mean with
        ``FIRST_CODEBOOK_WEIGHT`` for the first codebook and 1 for the others.
    """
    labels = [window.clone() for window in windows]
    for label in labels:
        label[0][label[0] >= TEXT_CARD] = -1
        label[1:][label[1:] >= AUDIO_CARD] = -1
    labels[-1][0, -1] = -1
    codes, targets = pad_and_stack(windows), pad_and_stack(labels)[:, :, 1:]
    with torch.no_grad():
        hidden_states, text_logits = lm_model.forward_text(codes)
        audio_logits = lm_model.forward_depformer_training(codes[:, :, 1:], hidden_states[:, :-1])

    def calc_cross_entropies(logits: torch.Tensor, stream_targets: torch.Tensor) -> torch.Tensor:
        """Calculate the cross entropy of each target, 0 where there is none."""
        return torch.nn.functional.cross_entropy(
            logits.flatten(0, -2).float(),
            stream_targets.flatten(),
            ignore_index=-1,
            reduction="none",
        ).view(stream_targets.shape)

    text_targets = targets[:, 0]
    text_losses = calc_cross_entropies(text_logits[:, 0, :-1], text_targets)
    text_loss = 0.0
    if (word_target_mask := (text_targets != PAD) & (text_targets != -1)).any():
        text_loss += text_losses[word_target_mask].mean().item()
    if (text_targets == PAD).any():
        text_loss += text_losses[text_targets == PAD].mean().item() * PADDING_WEIGHT
    audio_targets = targets[:, 1 : NUM_CODEBOOKS + 1]
    audio_losses = calc_cross_entropies(audio_logits, audio_targets)
    semantic_losses = audio_losses[:, 0][audio_targets[:, 0] != -1]
    acoustic_losses = audio_losses[:, 1:][audio_targets[:, 1:] != -1]
    audio_weight = len(semantic_losses) * FIRST_CODEBOOK_WEIGHT + len(acoustic_losses)
    audio_loss = semantic_losses.sum() * FIRST_CODEBOOK_WEIGHT + acoustic_losses.sum()
    return MoshiLosses(text_loss, audio_loss.item() / audio_weight)


def check_losses(losses: MoshiLosses, expected_losses: MoshiLosses, dtype: torch.dtype) -> None:
    """Check that the text and the audio loss are within ``MAX_RELATIVE_ERRORS``."""
    text_error = abs(losses.text_loss / expected_losses.text_loss - 1)
    audio_error = abs(losses.audio_loss / expected_losses.audio_loss - 1)
    logger.info("%s: text loss error %.1e, audio loss error %.1e", dtype, text_error, audio_error)
    assert text_error <= MAX_RELATIVE_ERRORS[dtype]
    assert audio_error <= MAX_RELATIVE_ERRORS[dtype]


@pytest.mark.parametrize("average_padding_separately", [False])
@WITH_DTYPES
@WITH_TEXTS
# One window, and three windows of which the last is shorter.
@pytest.mark.parametrize("num_frames", [12, 29])
def test_losses_match_kyutai(
    calculator: MoshiLossCalculator, recording: AlignedStreams, dtype: torch.dtype
) -> None:
    """Check that the losses are those of moshi-finetune for the windows in one batch."""
    check_losses(
        calc_losses_of_windows(calculator, recording, KYUTAI_WINDOWING),
        run_kyutai_training_code(
            calculator.lm_model, split_windows_as_kyutai(stack_codes(recording))
        ),
        dtype,
    )


@pytest.mark.parametrize("average_padding_separately", [True])
@WITH_DTYPES
@WITH_TEXTS
# One window and three windows, after the two frames that the delay and the initial frame add.
@pytest.mark.parametrize("num_frames", [10, 29])
def test_losses_match_jmoshi(
    calculator: MoshiLossCalculator, recording: AlignedStreams, dtype: torch.dtype
) -> None:
    """Check that the losses are those of J-Moshi's code for the windows in one batch."""
    check_losses(
        calc_losses_of_windows(calculator, recording, JMOSHI_WINDOWING),
        run_jmoshi_training_code(
            calculator.lm_model, split_windows_as_jmoshi(stack_codes(recording))
        ),
        dtype,
    )


@pytest.mark.parametrize("dtype", [torch.float32], ids=str)
@pytest.mark.parametrize("average_padding_separately", [False, True])
@WITH_ONE_WINDOW
def test_loss_without_targets_is_zero(
    calculator: MoshiLossCalculator, recording: AlignedStreams
) -> None:
    """Check that a window whose streams are only inputs, such as a prompt, has losses of 0."""
    prompt = AlignedStreams(
        {
            name: replace(stream, target_frame_mask=EMPTY_FRAME_MASK)
            for name, stream in recording.streams.items()
        }
    )
    losses = calc_losses_of_windows(calculator, prompt, KYUTAI_WINDOWING)
    assert losses == MoshiLosses(text_loss=0.0, audio_loss=0.0)


@pytest.mark.parametrize("average_padding_separately", [False])
@pytest.mark.parametrize("dtype", [torch.float32], ids=str)
@WITH_ONE_WINDOW
def test_absent_stream_is_no_input(
    calculator: MoshiLossCalculator, recording: AlignedStreams
) -> None:
    """Check that the values of the user's audio do not change the losses where it is absent."""
    losses_of_values = []
    for value in (1, 2):
        absent_stream = FrameStream(
            torch.full((MAX_WINDOW_FRAMES,), value), EMPTY_FRAME_MASK, EMPTY_FRAME_MASK
        )
        user_streams = dict.fromkeys(AUDIO_STREAM_NAMES[NUM_CODEBOOKS:], absent_stream)
        losses_of_values.append(
            calc_losses_of_windows(
                calculator, AlignedStreams({**recording.streams, **user_streams}), KYUTAI_WINDOWING
            )
        )
    assert losses_of_values[0] == losses_of_values[1]


@pytest.mark.parametrize("dtype", [torch.float32], ids=str)
@pytest.mark.parametrize(
    ("audio_stream_names", "first_codebook_weight", "message"),
    [
        (AUDIO_STREAM_NAMES[:NUM_CODEBOOKS], 100.0, "must name the 8 codebooks"),
        (AUDIO_STREAM_NAMES[::-1], 100.0, "must be the codebooks that the model predicts"),
        (AUDIO_STREAM_NAMES, -1.0, "first_codebook_weight must not be negative"),
    ],
)
def test_rejects_invalid_setting(
    lm_model: LMModel, audio_stream_names: list[str], first_codebook_weight: float, message: str
) -> None:
    """Check that wrong codebooks and a negative weight raise ValueError."""
    with pytest.raises(ValueError, match=message):
        MoshiLossCalculator(
            lm_model,
            KYUTAI_EXAMPLE_BUILDER,
            audio_stream_names,
            first_codebook_weight,
            average_padding_separately=False,
        )
