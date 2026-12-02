import os

# Tests compare against fp32 references; TF32 GEMMs, which the NGC container enables in cuBLAS
# and cuDNN, would add about 1e-3 relative error. This must be set before CUDA initializes.
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

import socket
from collections.abc import Iterator

import pytest
import torch
from megatron.core import parallel_state
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed


@pytest.fixture(scope="session", name="tensor_parallel_size")
def init_model_parallel() -> Iterator[int]:
    """Set up torch.distributed and Megatron's process groups with TP over all processes.

    Tests receive the TP size as ``tensor_parallel_size``.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    if "MASTER_PORT" not in os.environ:  # one process started by pytest, not by torch.distributed
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            os.environ["MASTER_PORT"] = str(sock.getsockname()[1])
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.distributed.init_process_group(backend="nccl")
    world_size = torch.distributed.get_world_size()
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=world_size)
    model_parallel_cuda_manual_seed(1234)
    yield world_size
    parallel_state.destroy_model_parallel()
    torch.distributed.destroy_process_group()


@pytest.fixture(name="sequence_parallel", params=[False, True], ids=["no-sp", "sp"])
def get_sequence_parallel(request: pytest.FixtureRequest, tensor_parallel_size: int) -> bool:
    """Return whether the models run with sequence parallelism, which needs two TP ranks."""
    if request.param and tensor_parallel_size == 1:
        pytest.skip("sequence parallelism needs more than one TP rank")
    return request.param


@pytest.fixture(name="data_parallel_size", scope="module", params=["data", "tensor"])
def init_process_groups(request: pytest.FixtureRequest, tensor_parallel_size: int) -> Iterator[int]:
    """Rebuild Megatron's process groups with all processes over DP or all over TP.

    The parameter names the parallelism. The groups with TP over all processes come back after
    the tests of the module.
    """
    if request.param == "tensor" and tensor_parallel_size == 1:
        pytest.skip("one process runs TP=1 and DP=1, as the data parallel tests do")
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=tensor_parallel_size if request.param == "tensor" else 1
    )
    yield parallel_state.get_data_parallel_world_size()
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=tensor_parallel_size)
    model_parallel_cuda_manual_seed(1234)
