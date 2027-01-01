from dataclasses import replace
from pathlib import Path

import pytest

from megatron_speech.data.aligned_streams import StreamDelay
from megatron_speech.data.moshi import (
    MoshiDataConfig,
    MoshiStreamConfig,
    MoshiTextStreamConfig,
    MoshiWindowConfig,
)
from megatron_speech.data.multi_stream import TEXT_STREAM_NAME
from megatron_speech.training.config import ConfigDict

STREAM_CONFIG = MoshiStreamConfig(n_q=4, dep_q=2, card=16, text_card=32, delays=[0, 0, 1, 0, 1])
# The settings of J-Moshi's training code, with Moshi on channel 1.
JMOSHI_SECTION: ConfigDict = {
    "text_tokenizer": "tokenizer.model",
    "moshi_channel": 1,
    "text_stream": {
        "keep_and_shift": True,
        "divide_by_frame_duration": True,
        "fill_first_padding_frame": True,
        "join_words": True,
        "drop_words_without_duration": False,
    },
    "windows": {
        "max_frames": 2048,
        "min_frames": 128,
        "split_evenly": True,
        "delay_whole_recording": True,
    },
    # An int, which a float setting takes.
    "end_of_padding_weight": 1,
}
JMOSHI_DATA_CONFIG = MoshiDataConfig(
    Path("tokenizer.model"),
    moshi_channel=1,
    text_stream=MoshiTextStreamConfig(
        keep_and_shift=True,
        divide_by_frame_duration=True,
        fill_first_padding_frame=True,
        join_words=True,
        space_between_words=False,
        drop_words_without_duration=False,
    ),
    windows=MoshiWindowConfig(
        max_frames=2048, min_frames=128, split_evenly=True, delay_whole_recording=True
    ),
    padding_weight=0.5,
    end_of_padding_weight=1.0,
)


@pytest.mark.parametrize(
    ("section", "data_config"),
    [
        ({"text_tokenizer": "tokenizer.model"}, MoshiDataConfig(Path("tokenizer.model"))),
        (JMOSHI_SECTION, JMOSHI_DATA_CONFIG),
    ],
    ids=["defaults", "jmoshi"],
)
def test_builds_config_from_section(section: ConfigDict, data_config: MoshiDataConfig) -> None:
    """Check that every setting of a run config goes into the field of its name."""
    assert MoshiDataConfig.build(section) == data_config


@pytest.mark.parametrize(
    ("changed_settings", "message"),
    [
        ({"text_tokenizer": None}, r"data\.text_tokenizer must be the path"),
        ({"channel": 1}, r"data has no settings \['channel'\]"),
        ({"moshi_channel": 2}, "moshi_channel must be 0 or 1, got 2"),
        ({"moshi_channel": True}, r"data\.moshi_channel must be an int, got True"),
        ({"moshi_channel": "1"}, r"data\.moshi_channel must be an int, got '1'"),
        ({"padding_weight": "0.5"}, r"data\.padding_weight must be a number, got '0\.5'"),
        (
            {"windows": {"max_frames": "1250"}},
            r"data\.windows\.max_frames must be an int, got '1250'",
        ),
        ({"windows": 1250}, r"data\.windows must be a mapping"),
        ({"windows": {"frames": 1}}, r"data\.windows has no settings \['frames'\]"),
        (
            {"text_stream": {"keep_and_shift": "false"}},
            r"data\.text_stream\.keep_and_shift must be true or false, got 'false'",
        ),
        ({"text_stream": {"space_between_words": True}}, "needs join_words=True"),
    ],
)
def test_rejects_invalid_setting(changed_settings: ConfigDict, message: str) -> None:
    """Check that a setting that is unknown or of the wrong kind raises ValueError naming it."""
    with pytest.raises(ValueError, match=message):
        MoshiDataConfig.build({**JMOSHI_SECTION, **changed_settings})


def test_rejects_bool_channel() -> None:
    """Check that a config built in code rejects True, which equals channel 1."""
    with pytest.raises(ValueError, match="moshi_channel must be 0 or 1, got True"):
        replace(JMOSHI_DATA_CONFIG, moshi_channel=True)


def test_builds_delay_of_each_stream() -> None:
    """Check that the delays go to the text, Moshi's codebooks and the user's, in this order."""
    audio_delays = [StreamDelay(0, 16, 16), StreamDelay(1, 16, 16)]
    assert STREAM_CONFIG.build_stream_delays() == {
        TEXT_STREAM_NAME: StreamDelay(0, initial_value=32, padding_value=3),
        **dict(zip(["moshi_0", "moshi_1"], audio_delays, strict=True)),
        **dict(zip(["user_0", "user_1"], audio_delays, strict=True)),
    }


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"n_q": 3}, "n_q must be a positive even number, got 3"),
        ({"dep_q": 5}, "dep_q must be from 1 to n_q=4, got 5"),
        ({"delays": [0, 0, 1]}, r"delays must have n_q \+ 1 = 5 numbers"),
    ],
)
def test_rejects_invalid_streams(changes: dict[str, int | list[int]], message: str) -> None:
    """Check that streams that do not fit together raise ValueError."""
    with pytest.raises(ValueError, match=message):
        replace(STREAM_CONFIG, **changes)
