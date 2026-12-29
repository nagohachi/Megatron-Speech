from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import MegatronModule, TransformerConfig

from megatron_speech.components.encoders.qwen3_asr import Qwen3ASREncoder, Qwen3ASREncoderConfig
from megatron_speech.components.heads.adaln_mlp import AdaLNMLPHead, AdaLNMLPHeadConfig
from megatron_speech.components.projectors.mlp import MLPProjector, MLPProjectorConfig
from megatron_speech.components.projectors.qformer import QFormerProjector, QFormerProjectorConfig
from tests.hf_reference import take_rank0_path

type ComponentBuilder = Callable[[TransformerConfig, ProcessGroupCollection], MegatronModule]


def build_encoder(
    llm_config: TransformerConfig, pg_collection: ProcessGroupCollection
) -> Qwen3ASREncoder:
    """Build a small Qwen3-ASR encoder."""
    encoder_config = Qwen3ASREncoderConfig(
        d_model=32,
        encoder_layers=1,
        encoder_attention_heads=4,
        encoder_ffn_dim=64,
        downsample_hidden_size=8,
    )
    return Qwen3ASREncoder(encoder_config, llm_config, pg_collection)


def build_mlp_projector(
    llm_config: TransformerConfig, pg_collection: ProcessGroupCollection
) -> MLPProjector:
    """Build an MLP projector with layers that split their output and their input features."""
    projector_config = MLPProjectorConfig(
        input_size=48, output_size=64, num_layers=3, hidden_size=96
    )
    return MLPProjector(projector_config, llm_config, pg_collection)


def build_qformer_projector(
    llm_config: TransformerConfig, pg_collection: ProcessGroupCollection
) -> QFormerProjector:
    """Build a small Q-Former projector."""
    projector_config = QFormerProjectorConfig(
        encoder_hidden_size=48,
        output_size=64,
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=128,
        num_hidden_layers=2,
    )
    return QFormerProjector(projector_config, llm_config, pg_collection)


def build_adaln_mlp_head(
    llm_config: TransformerConfig, pg_collection: ProcessGroupCollection
) -> AdaLNMLPHead:
    """Build a small AdaLN head with the embedding of one scalar condition."""
    head_config = AdaLNMLPHeadConfig(
        latent_size=16, hidden_size=64, ffn_hidden_size=96, num_layers=2
    )
    return AdaLNMLPHead(head_config, llm_config, pg_collection)


def build_sharded_state_dict(component: MegatronModule) -> ShardedStateDict:
    """Build the sharded state dict of ``component`` as Megatron's training does."""
    dp_cp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
    return component.sharded_state_dict(metadata={"dp_cp_group": dp_cp_group})


@pytest.mark.gpu
@pytest.mark.parametrize(
    "build_component",
    [build_encoder, build_mlp_projector, build_qformer_projector, build_adaln_mlp_head],
)
def test_checkpoint_restores_every_rank(
    build_component: ComponentBuilder, tensor_parallel_size: int, tmp_path: Path
) -> None:
    """Check that a Megatron checkpoint gives each rank back its own part of the parameters."""
    llm_config = TransformerConfig(
        num_layers=1,
        hidden_size=48,
        num_attention_heads=tensor_parallel_size,
        tensor_model_parallel_size=tensor_parallel_size,
    )
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    component = build_component(llm_config, pg_collection).cuda()
    checkpoint_dir = take_rank0_path(tmp_path)
    with torch.no_grad():
        for param in component.parameters():
            # The values of a split parameter differ between the ranks.
            rank_seed = (
                torch.distributed.get_rank()
                if getattr(param, "tensor_model_parallel", False)
                else 0
            )
            generator = torch.Generator("cuda").manual_seed(rank_seed)
            param.normal_(generator=generator)
    saved_params = {
        param_name: param.detach().clone() for param_name, param in component.named_parameters()
    }
    dist_checkpointing.save(build_sharded_state_dict(component), str(checkpoint_dir))
    with torch.no_grad():
        for param in component.parameters():
            param.zero_()
    component.load_state_dict(
        dist_checkpointing.load(build_sharded_state_dict(component), str(checkpoint_dir))
    )
    for param_name, param in component.named_parameters():
        assert torch.equal(param, saved_params[param_name]), param_name
