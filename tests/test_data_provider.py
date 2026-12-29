import re
from copy import deepcopy
from dataclasses import replace
from itertools import combinations, islice
from pathlib import Path

import numpy as np
import pytest
import torch
from lhotse import CutSet
from lhotse.utils import compute_num_samples
from megatron.training.state import TrainState

from megatron_speech.data.dataset import AudioTextDataset, AudioTextExampleBuilder
from megatron_speech.data.packing import AudioTextExample, PackedAudioTextBatch
from megatron_speech.data.provider import AudioTextDataConfig, AudioTextDatasetsProvider
from megatron_speech.data.sampling import TokenBucketingConfig
from tests.noise_shar import write_noise_shar

SAMPLING_RATE = 16000
SAMPLES_PER_AUDIO_TOKEN = 1600
PAD_TO_MULTIPLE = 4
# A small buffer, so that the endless train cuts are not read many times before a micro-batch.
TOKEN_BUCKETING_CONFIG = TokenBucketingConfig(
    max_tokens_per_batch=100, max_tokens_per_example=60, num_buckets=3, buffer_size=50
)
# Enough train micro-batches for each rank to read every utterance.
NUM_TRAIN_BATCHES = 60
# Lengths of the utterances in samples. They all differ, so that a waveform tells its utterance.
UTTERANCE_LENGTHS = [8000 + 397 * index for index in range(40)]


class CharExampleBuilder(AudioTextExampleBuilder):
    """Builder of the examples of these tests: an audio token per 0.1 s, a token per character."""

    sampling_rate = SAMPLING_RATE
    pad_token_id = 0

    def build(self, waveform: np.ndarray, transcript: str) -> AudioTextExample:
        """Build the example; the audio tokens are 1 and the characters are the targets."""
        input_ids = torch.tensor(
            [1] * (len(waveform) // SAMPLES_PER_AUDIO_TOKEN) + [ord(char) for char in transcript]
        )
        return AudioTextExample(
            waveform=torch.from_numpy(waveform),
            input_ids=input_ids,
            loss_mask=input_ids.ne(1).float(),
        )

    def calc_num_tokens(self, num_samples: int, transcript: str) -> int:
        """Count the tokens of the example of ``num_samples`` samples and ``transcript``."""
        return num_samples // SAMPLES_PER_AUDIO_TOKEN + len(transcript)


DATASET = AudioTextDataset(CharExampleBuilder(), PAD_TO_MULTIPLE)


@pytest.fixture(name="shar_dir", scope="module")
def build_shar(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write noise of ``UTTERANCE_LENGTHS`` as Shar shards."""
    return write_noise_shar(tmp_path_factory.mktemp("shar"), UTTERANCE_LENGTHS, SAMPLING_RATE)


@pytest.fixture(name="cuts")
def build_cuts(shar_dir: Path) -> CutSet:
    """Read the first 5 utterances of the shards with their audio."""
    return CutSet.from_shar(in_dir=shar_dir).subset(first=5).to_eager()


@pytest.fixture(name="batch")
def build_batch(cuts: CutSet) -> PackedAudioTextBatch:
    """Pack the utterances of ``cuts`` into one row."""
    return DATASET[cuts]


def test_segments_take_counted_tokens(batch: PackedAudioTextBatch, cuts: CutSet) -> None:
    """Check that each utterance takes the tokens that the sampler counts for it."""
    assert torch.diff(batch.cu_seqlens).tolist() == [DATASET.calc_num_tokens(cut) for cut in cuts]


def test_waveforms_are_audio_of_cuts(batch: PackedAudioTextBatch, cuts: CutSet) -> None:
    """Check that the micro-batch holds the audio of each utterance."""
    for waveform, cut in zip(batch.waveforms, cuts, strict=True):
        assert torch.equal(waveform, torch.from_numpy(cut.load_audio()[0]))


def test_other_sampling_rate_is_resampled(cuts: CutSet) -> None:
    """Check that audio at 8 kHz is resampled to 16 kHz and takes the counted tokens."""
    cuts_at_8khz = CutSet.from_cuts(cut.resample(8000) for cut in cuts)
    batch = DATASET[cuts_at_8khz]
    for waveform, cut in zip(batch.waveforms, cuts_at_8khz, strict=True):
        assert len(waveform) == compute_num_samples(cut.duration, SAMPLING_RATE)
    assert torch.diff(batch.cu_seqlens).tolist() == [
        DATASET.calc_num_tokens(cut) for cut in cuts_at_8khz
    ]


@pytest.fixture(name="provider", scope="module")
def build_provider(shar_dir: Path) -> AudioTextDatasetsProvider:
    """Build the provider of the shards for training and validation, with 2 workers."""
    data_config = AudioTextDataConfig(
        train_shar_dirs=[shar_dir],
        valid_shar_dirs=[shar_dir],
        token_bucketing_config=TOKEN_BUCKETING_CONFIG,
        num_workers=2,
    )
    return AudioTextDatasetsProvider(
        data_config, CharExampleBuilder(), PAD_TO_MULTIPLE, num_microbatches_per_evaluation=3
    )


@pytest.fixture(name="train_batches_of_ranks", scope="module")
def build_train_batches_of_ranks(
    provider: AudioTextDatasetsProvider,
) -> list[list[PackedAudioTextBatch]]:
    """Load the first train micro-batches of two data parallel ranks; return them by rank.

    The micro-batches are copied, so that the shared memory of each tensor from the workers,
    which holds a file descriptor, is released.
    """
    return [
        [
            deepcopy(batch)
            for batch in islice(provider.build_train_loader(rank, 2, 0), NUM_TRAIN_BATCHES)
        ]
        for rank in range(2)
    ]


@pytest.fixture(name="valid_batches_of_ranks", scope="module")
def build_valid_batches_of_ranks(
    provider: AudioTextDatasetsProvider,
) -> list[list[PackedAudioTextBatch]]:
    """Load one pass of the validation micro-batches of two data parallel ranks, by rank."""
    return [list(provider.build_valid_loader(rank, 2)) for rank in range(2)]


def test_batches_stay_within_token_limit(
    train_batches_of_ranks: list[list[PackedAudioTextBatch]],
    valid_batches_of_ranks: list[list[PackedAudioTextBatch]],
) -> None:
    """Check that no packed row, padding included, is longer than ``max_tokens_per_batch``."""
    for batches in [*train_batches_of_ranks, *valid_batches_of_ranks]:
        for batch in batches:
            assert batch.cu_seqlens[-1] <= TOKEN_BUCKETING_CONFIG.max_tokens_per_batch


def test_train_ranks_read_every_utterance(
    train_batches_of_ranks: list[list[PackedAudioTextBatch]],
) -> None:
    """Check that the train data are not divided: each rank reads every utterance."""
    for batches in train_batches_of_ranks:
        lengths = {len(waveform) for batch in batches for waveform in batch.waveforms}
        assert lengths == set(UTTERANCE_LENGTHS)


def test_train_ranks_read_in_different_orders(
    train_batches_of_ranks: list[list[PackedAudioTextBatch]],
) -> None:
    """Check that the two data parallel ranks get different train micro-batches."""
    batches_of_rank0, batches_of_rank1 = train_batches_of_ranks
    assert not torch.equal(batches_of_rank0[0].input_ids, batches_of_rank1[0].input_ids)


def test_train_loaders_of_one_rank_give_same_batches(
    train_batches_of_ranks: list[list[PackedAudioTextBatch]],
    provider: AudioTextDatasetsProvider,
) -> None:
    """Check that another train loader of rank 0, as on another tensor parallel rank, agrees."""
    batches = islice(provider.build_train_loader(0, 2, 0), NUM_TRAIN_BATCHES)
    for batch, batch_of_rank0 in zip(batches, train_batches_of_ranks[0], strict=True):
        assert torch.equal(batch.input_ids, batch_of_rank0.input_ids)


def test_every_resumed_training_reads_in_new_order(tmp_path: Path) -> None:
    """Check that no worker of any rank repeats an order, also after a second resume.

    lhotse adds 100 for each worker and 100000 for each rank to the seed, hence the numbers of
    consumed rows. Without the shuffle of the sampler, the micro-batches depend only on the order
    of the shards. There are 28 shards, as few shards take the same order by chance.
    """
    num_workers = 2
    shar_dir = write_noise_shar(tmp_path, [8000 + 97 * i for i in range(280)], SAMPLING_RATE)
    data_config = AudioTextDataConfig(
        [shar_dir], replace(TOKEN_BUCKETING_CONFIG, shuffle=False), num_workers=num_workers
    )
    provider = AudioTextDatasetsProvider(data_config, CharExampleBuilder(), PAD_TO_MULTIPLE, 0)
    orders = []
    for num_consumed_rows in [0, 1, 100, 200, 100000]:
        for rank in range(2):
            loader = provider.build_train_loader(rank, 2, num_consumed_rows)
            # The loader takes the micro-batches from its workers in turn.
            batches = [batch.input_ids.tolist() for batch in islice(loader, 3 * num_workers)]
            orders += [batches[worker::num_workers] for worker in range(num_workers)]
    for order, other_order in combinations(orders, 2):
        assert order != other_order


def test_valid_ranks_take_every_utterance_once(
    valid_batches_of_ranks: list[list[PackedAudioTextBatch]],
) -> None:
    """Check that the data parallel ranks together take each validation utterance once."""
    lengths = [
        len(waveform)
        for batches in valid_batches_of_ranks
        for batch in batches
        for waveform in batch.waveforms
    ]
    assert sorted(lengths) == UTTERANCE_LENGTHS


def test_evaluations_take_same_batches(provider: AudioTextDatasetsProvider) -> None:
    """Check that each evaluation, also one longer than a pass, takes the same micro-batches."""
    loader = provider.build_valid_loader(0, 1)
    num_microbatches_per_evaluation = len(list(loader)) + 2
    provider_of_long_evaluations = AudioTextDatasetsProvider(
        provider.data_config, CharExampleBuilder(), PAD_TO_MULTIPLE, num_microbatches_per_evaluation
    )
    batches = list(
        islice(
            provider_of_long_evaluations.iterate_evaluations(loader),
            2 * num_microbatches_per_evaluation,
        )
    )
    for batch, batch_of_first_evaluation in zip(
        batches[num_microbatches_per_evaluation:],
        batches[:num_microbatches_per_evaluation],
        strict=True,
    ):
        assert torch.equal(batch.input_ids, batch_of_first_evaluation.input_ids)


def test_evaluations_reject_empty_data(provider: AudioTextDatasetsProvider) -> None:
    """Check that validation data without micro-batches is rejected instead of read forever."""
    with pytest.raises(RuntimeError, match="no micro-batch"):
        next(provider.iterate_evaluations([]))


@pytest.mark.parametrize(
    ("setting", "value"), [("pad_to_multiple", 0), ("num_microbatches_per_evaluation", 0)]
)
def test_provider_rejects_impossible_settings(shar_dir: Path, setting: str, value: int) -> None:
    """Check that an impossible padding or evaluation setting is rejected with its name."""
    data_config = AudioTextDataConfig([shar_dir], TOKEN_BUCKETING_CONFIG, [shar_dir])
    settings = {"pad_to_multiple": PAD_TO_MULTIPLE, "num_microbatches_per_evaluation": 3}
    with pytest.raises(ValueError, match=setting):
        AudioTextDatasetsProvider(data_config, CharExampleBuilder(), **{**settings, setting: value})


def test_provider_without_validation_data_needs_no_evaluations(shar_dir: Path) -> None:
    """Check that without validation data, no micro-batches of an evaluation are needed."""
    data_config = AudioTextDataConfig([shar_dir], TOKEN_BUCKETING_CONFIG)
    AudioTextDatasetsProvider(data_config, CharExampleBuilder(), PAD_TO_MULTIPLE, 0)


def test_data_config_rejects_no_workers(shar_dir: Path) -> None:
    """Check that training without workers, which would sample in the training process, fails."""
    with pytest.raises(ValueError, match="num_workers"):
        AudioTextDataConfig([shar_dir], TOKEN_BUCKETING_CONFIG, num_workers=0)


def test_loader_rejects_directories_without_shards(tmp_path: Path) -> None:
    """Check that directories without Shar shards are rejected with their paths."""
    data_config = AudioTextDataConfig([tmp_path], TOKEN_BUCKETING_CONFIG)
    provider = AudioTextDatasetsProvider(data_config, CharExampleBuilder(), PAD_TO_MULTIPLE, 0)
    with pytest.raises(ValueError, match=re.escape(str(tmp_path))):
        provider.build_train_loader(0, 1, 0)


@pytest.mark.gpu
def test_tensor_parallel_ranks_get_same_batches(
    tensor_parallel_size: int,
    provider: AudioTextDatasetsProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that the ranks of one data parallel group get the same train and valid batches."""
    monkeypatch.setattr("megatron_speech.data.provider.get_train_state", TrainState)
    train_iterator, valid_iterator, _ = provider((0, 0, 0))
    batches = [*islice(train_iterator, 3), *islice(valid_iterator, 3)]
    input_ids = [batch.input_ids.tolist() for batch in batches]
    input_ids_of_ranks = [None] * tensor_parallel_size
    torch.distributed.all_gather_object(input_ids_of_ranks, input_ids)
    assert all(rank_input_ids == input_ids for rank_input_ids in input_ids_of_ranks)


@pytest.mark.gpu
def test_provider_resumes_from_train_state(
    tensor_parallel_size: int,
    provider: AudioTextDatasetsProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that the train order follows the consumed rows of Megatron's train state."""
    monkeypatch.setattr(
        "megatron_speech.data.provider.get_train_state",
        lambda: TrainState(consumed_train_samples=8),
    )
    train_iterator, _, _ = provider((0, 0, 0))
    resumed_loader = provider.build_train_loader(0, 1, 8)
    for batch, resumed_batch in zip(islice(train_iterator, 3), resumed_loader, strict=False):
        assert torch.equal(batch.input_ids, resumed_batch.input_ids)
