import logging
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from moshi.models.lm_utils import ScaledEmbedding

from megatron_speech.components.encoders.codebook_embedding import (
    CodebookEmbedding,
    CodebookEmbeddingConfig,
)
from tests.hf_reference import take_rank0_path
from tests.numerical_error import TOLERANCES, WITH_DTYPES, calc_relative_error
from tests.tensor_parallel_shard import take_shard

pytestmark = pytest.mark.gpu
logger = logging.getLogger(__name__)

# 11 rows, num_codes + 1, that are padded to 12, so that each of two ranks holds rows of codes.
EMBEDDING_CONFIG = CodebookEmbeddingConfig(num_codes=10, make_vocab_size_divisible_by=4)
HIDDEN_SIZE = 64
NUM_FRAMES = 40


def build_llm_config(dtype: torch.dtype, tensor_parallel_size: int) -> TransformerConfig:
    """Build the config of an LLM with ``HIDDEN_SIZE`` and the given precision and TP size."""
    return TransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=tensor_parallel_size,
        tensor_model_parallel_size=tensor_parallel_size,
        bf16=dtype == torch.bfloat16,
        params_dtype=dtype,
    )


@pytest.fixture(name="reference")
def build_reference() -> ScaledEmbedding:
    """Build Kyutai's embedding of Moshi with random fp32 weights, the same on every rank."""
    torch.manual_seed(0)
    return ScaledEmbedding(EMBEDDING_CONFIG.num_codes + 1, HIDDEN_SIZE, zero_idx=-1).cuda()


def pad_rows(weight: torch.Tensor) -> torch.Tensor:
    """Return ``weight`` with rows of zeros below it, as many as the embedding adds."""
    num_padding_rows = -weight.size(0) % EMBEDDING_CONFIG.make_vocab_size_divisible_by
    return torch.nn.functional.pad(weight, (0, 0, 0, num_padding_rows))


def build_copy_of_reference(
    reference: ScaledEmbedding, dtype: torch.dtype, tensor_parallel_size: int
) -> CodebookEmbedding:
    """Build the embedding under test with this rank's rows of the reference weights."""
    embedding = CodebookEmbedding(
        EMBEDDING_CONFIG,
        build_llm_config(dtype, tensor_parallel_size),
        ProcessGroupCollection.use_mpu_process_groups(),
    )
    weight = dict(embedding.named_parameters())["embedding.weight"]
    with torch.no_grad():
        weight.copy_(take_shard(pad_rows(reference.weight), 0))
    return embedding


@pytest.fixture(name="embedding")
def build_embedding(
    reference: ScaledEmbedding, dtype: torch.dtype, tensor_parallel_size: int
) -> CodebookEmbedding:
    """Build the embedding under test for an LLM of ``dtype``."""
    return build_copy_of_reference(reference, dtype, tensor_parallel_size)


@pytest.fixture(name="codes")
def build_codes() -> torch.Tensor:
    """Build codes from 0 to ``num_codes``, the initial token, the same on every rank."""
    torch.manual_seed(1)
    codes = torch.randint(EMBEDDING_CONFIG.num_codes + 1, (NUM_FRAMES,), device="cuda")
    codes[:2] = torch.tensor([0, EMBEDDING_CONFIG.num_codes])
    return codes


@WITH_DTYPES
def test_output_matches_kyutai(
    embedding: CodebookEmbedding,
    reference: ScaledEmbedding,
    codes: torch.Tensor,
    dtype: torch.dtype,
    tensor_parallel_size: int,
) -> None:
    """Check that the embeddings are those of Kyutai's ``ScaledEmbedding``, in the LLM's dtype."""
    with torch.no_grad():
        output = embedding(codes)
        expected = reference(codes)
    assert output.dtype == dtype
    error = calc_relative_error(output, expected)
    logger.info("%s, TP=%d: output max relative error %.2e", dtype, tensor_parallel_size, error)
    assert error < TOLERANCES[dtype]


@WITH_DTYPES
def test_gradients_match_kyutai(
    embedding: CodebookEmbedding,
    reference: ScaledEmbedding,
    codes: torch.Tensor,
    dtype: torch.dtype,
    tensor_parallel_size: int,
) -> None:
    """Check that this rank's rows of the table get the gradients of the reference's rows.

    The padding rows get no gradient.
    """
    expected = reference(codes)
    output = embedding(codes)
    grad_output = torch.randn_like(expected)
    expected.backward(grad_output)
    output.backward(grad_output.to(dtype))
    expected_grad = take_shard(pad_rows(reference.weight.grad), 0)
    weight = dict(embedding.named_parameters())["embedding.weight"]
    error = calc_relative_error(weight.grad, expected_grad)
    logger.info("%s, TP=%d: gradient max relative error %.2e", dtype, tensor_parallel_size, error)
    assert error < TOLERANCES[dtype]


def test_accepts_zero_frames(tensor_parallel_size: int) -> None:
    """Check that a stream without frames in a micro-batch gives no embeddings."""
    embedding = CodebookEmbedding(
        EMBEDDING_CONFIG, build_llm_config(torch.float32, tensor_parallel_size)
    )
    codes = torch.zeros(0, dtype=torch.int64, device="cuda")
    assert embedding(codes).shape == (0, HIDDEN_SIZE)


@pytest.fixture(name="checkpoint_dir")
def save_checkpoint(reference: ScaledEmbedding, tensor_parallel_size: int, tmp_path: Path) -> Path:
    """Save the embedding with TP over all processes; return the directory that every rank reads."""
    embedding = build_copy_of_reference(reference, torch.float32, tensor_parallel_size)
    checkpoint_dir = take_rank0_path(tmp_path)
    dist_checkpointing.save(embedding.sharded_state_dict(), str(checkpoint_dir))
    return checkpoint_dir


@pytest.fixture(name="groups_without_tensor_parallelism")
def init_groups_without_tensor_parallelism(
    checkpoint_dir: Path, tensor_parallel_size: int
) -> Iterator[None]:
    """Rebuild Megatron's process groups with TP=1 after the checkpoint is saved.

    ``checkpoint_dir`` is requested only for this order: saving needs the groups with TP over
    all processes.
    """
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=1)
    model_parallel_cuda_manual_seed(1234)
    yield
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=tensor_parallel_size)
    model_parallel_cuda_manual_seed(1234)


@pytest.mark.usefixtures("groups_without_tensor_parallelism")
def test_checkpoint_loads_without_tensor_parallelism(
    checkpoint_dir: Path, reference: ScaledEmbedding
) -> None:
    """Check that a checkpoint saved with TP over all processes gives the table with TP=1.

    The comparison includes the padding rows, whose number must not depend on the TP size.
    """
    embedding = CodebookEmbedding(
        EMBEDDING_CONFIG,
        build_llm_config(torch.float32, 1),
        ProcessGroupCollection.use_mpu_process_groups(),
    )
    embedding.load_state_dict(
        dist_checkpointing.load(embedding.sharded_state_dict(), str(checkpoint_dir))
    )
    weight = dict(embedding.named_parameters())["embedding.weight"]
    assert torch.equal(weight, pad_rows(reference.weight))


@pytest.mark.parametrize("name", ["num_codes", "make_vocab_size_divisible_by"])
def test_rejects_number_below_one(name: str) -> None:
    """Check that a setting below 1 raises ValueError that names it."""
    with pytest.raises(ValueError, match=f"{name} must be at least 1"):
        replace(EMBEDDING_CONFIG, **{name: 0})


def test_rejects_rows_that_ranks_cannot_split() -> None:
    """Check that rows that the TP ranks cannot split raise ValueError that names the setting."""
    with pytest.raises(ValueError, match="make_vocab_size_divisible_by=4 cannot be split over 3"):
        CodebookEmbedding(EMBEDDING_CONFIG, build_llm_config(torch.float32, 3))


def test_rejects_process_group_of_another_size(tensor_parallel_size: int) -> None:
    """Check that a TP group of another size than the LLM's TP size raises ValueError."""
    llm_config = build_llm_config(torch.float32, tensor_parallel_size + 1)
    with pytest.raises(ValueError, match=r"llm_config\.tensor_model_parallel_size"):
        CodebookEmbedding(
            EMBEDDING_CONFIG, llm_config, ProcessGroupCollection.use_mpu_process_groups()
        )
