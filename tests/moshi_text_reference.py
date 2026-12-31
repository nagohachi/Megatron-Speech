from collections import deque

from megatron_speech.data.text_stream import TimedTokens

# Moshi's frame rate and its PAD and EPAD tokens.
FRAMES_PER_SECOND = 12.5
PAD = 3
EPAD = 0


def build_text_as_kyutai(timed_tokens: list[TimedTokens], num_frames: int) -> list[int]:
    """Build the text as Kyutai's ``Interleaver.build_token_stream`` without keep_and_shift."""
    text = [PAD] * num_frames
    remaining_words = deque(timed_tokens)
    remaining_tokens: deque[int] = deque()
    for frame in range(num_frames):
        while remaining_words and remaining_words[0].start_time * FRAMES_PER_SECOND < frame + 1:
            remaining_tokens = deque(remaining_words.popleft().token_ids)
        if remaining_tokens:
            if frame > 0 and text[frame - 1] == PAD:
                text[frame - 1] = EPAD
            text[frame] = remaining_tokens.popleft()
    return text


def build_text_as_jmoshi(timed_tokens: list[TimedTokens], num_frames: int) -> list[int]:
    """Build the text as J-Moshi's ``tokenize_and_pad_text`` from the times of its tokens."""
    seconds_per_frame = 1 / FRAMES_PER_SECOND
    text = [PAD] * num_frames
    for token_group in timed_tokens:
        for token_id in token_group.token_ids:
            frame = int(token_group.start_time // seconds_per_frame)
            while frame < num_frames and text[frame] != PAD:
                frame += 1
            if frame == num_frames:
                return text
            text[frame] = token_id
            if frame > 0 and text[frame - 1] == PAD:
                text[frame - 1] = EPAD
    return text
