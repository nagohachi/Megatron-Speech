import logging
import math

import pytest
import torch
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from moshi.models.lm_utils import ScaledEmbedding

from megatron_speech.components.encoders.codebook_embedding import (
    CodebookEmbedding,
    CodebookEmbeddingConfig,
)
from tests.numerical_error import TOLERANCES, WITH_DTYPES, calc_relative_error
from tests.tensor_parallel_shard import take_shard

pytestmark = pytest.mark.gpu
logger = logging.getLogger(__name__)

# An odd number of rows, num_codes + 1, so that the table is padded for two tensor parallel ranks.
EMBEDDING_CONFIG = CodebookEmbeddingConfig(num_codes=10)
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


def pad_rows(weight: torch.Tensor, tensor_parallel_size: int) -> torch.Tensor:
    """Return ``weight`` with rows of zeros below it, up to a multiple of the TP size."""
    num_rows = math.ceil(weight.size(0) / tensor_parallel_size) * tensor_parallel_size
    return torch.cat([weight, weight.new_zeros(num_rows - weight.size(0), weight.size(1))])


@pytest.fixture(name="embedding")
def build_embedding(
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
        weight.copy_(take_shard(pad_rows(reference.weight, tensor_parallel_size), 0))
    return embedding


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
    expected_grad = take_shard(pad_rows(reference.weight.grad, tensor_parallel_size), 0)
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


def test_rejects_codebook_without_codes(tensor_parallel_size: int) -> None:
    """Check that a codebook of no codes raises ValueError that names ``num_codes``."""
    with pytest.raises(ValueError, match="num_codes must be at least 1"):
        CodebookEmbedding(
            CodebookEmbeddingConfig(num_codes=0),
            build_llm_config(torch.float32, tensor_parallel_size),
        )


def test_rejects_process_group_of_another_size(tensor_parallel_size: int) -> None:
    """Check that a TP group of another size than the LLM's TP size raises ValueError."""
    llm_config = build_llm_config(torch.float32, tensor_parallel_size + 1)
    with pytest.raises(ValueError, match=r"llm_config\.tensor_model_parallel_size"):
        CodebookEmbedding(
            EMBEDDING_CONFIG, llm_config, ProcessGroupCollection.use_mpu_process_groups()
        )
