from pathlib import Path

import numpy as np
import soundfile as sf
from lhotse import CutSet, Recording, SupervisionSegment


def write_noise_shar(directory: Path, utterance_lengths: list[int], sampling_rate: int) -> Path:
    """Write utterances of noise with transcripts as lhotse Shar shards, the data of training tests.

    Parameters
    ----------
    directory
        Empty directory, in which the audio files and the shards are written.
    utterance_lengths
        Number of samples of each utterance.
    sampling_rate
        Sampling rate of the audio.

    Returns
    -------
    Path
        Directory of the shards, each of 10 utterances.
    """
    rng = np.random.default_rng(0)
    cuts = []
    for index, num_samples in enumerate(utterance_lengths):
        audio_path = directory / f"utterance-{index}.flac"
        sf.write(audio_path, rng.standard_normal(num_samples) * 0.1, sampling_rate)
        cut = Recording.from_file(audio_path).to_cut()
        cut.supervisions = [
            SupervisionSegment(
                id=cut.recording_id,
                recording_id=cut.recording_id,
                start=0,
                duration=cut.duration,
                text=f"UTTERANCE {index}",
            )
        ]
        cuts.append(cut)
    shar_dir = directory / "shar"
    shar_dir.mkdir()
    CutSet.from_cuts(cuts).to_shar(shar_dir, fields={"recording": "flac"}, shard_size=10)
    return shar_dir
