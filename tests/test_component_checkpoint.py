from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import MegatronModule, TransformerConfig

from megatron_speech.components.decoders.moshi_depth import (
    MoshiDepthConfig,
    MoshiDepthDecoder,
    MoshiDepthDecoderConfig,
)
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


def build_moshi_depth_decoder(
    llm_config: TransformerConfig, pg_collection: ProcessGroupCollection
) -> MoshiDepthDecoder:
    """Build a small Moshi depth decoder of two codebooks."""
    depth_config = MoshiDepthConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        ffn_dim=64,
        num_codebooks=2,
        input_size=48,
        vocab_size=7,
        audio_vocab_size=8,
    )
    decoder_config = MoshiDepthDecoderConfig(depth_config, ["semantic", "acoustic"])
    return MoshiDepthDecoder(decoder_config, llm_config, pg_collection)


def build_sharded_state_dict(component: MegatronModule) -> ShardedStateDict:
    """Build the sharded state dict of ``component`` as Megatron's training does."""
    dp_cp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
    return component.sharded_state_dict(metadata={"dp_cp_group": dp_cp_group})


@pytest.fixture(name="component")
def build_component_with_rank_values(
    build_component: ComponentBuilder, tensor_parallel_size: int
) -> MegatronModule:
    """Build the component with random parameters; the split ones differ between the ranks."""
    llm_config = TransformerConfig(
        num_layers=1,
        hidden_size=48,
        num_attention_heads=tensor_parallel_size,
        tensor_model_parallel_size=tensor_parallel_size,
    )
    component = build_component(llm_config, ProcessGroupCollection.use_mpu_process_groups()).cuda()
    with torch.no_grad():
        for param in component.parameters():
            is_split = getattr(param, "tensor_model_parallel", False)
            seed = torch.distributed.get_rank() if is_split else 0
            param.normal_(generator=torch.Generator("cuda").manual_seed(seed))
    return component


@pytest.fixture(name="checkpoint_dir")
def save_component(component: MegatronModule, tmp_path: Path) -> Path:
    """Save the component as a Megatron checkpoint; return the directory that every rank reads."""
    checkpoint_dir = take_rank0_path(tmp_path)
    dist_checkpointing.save(build_sharded_state_dict(component), str(checkpoint_dir))
    return checkpoint_dir


@pytest.mark.gpu
@pytest.mark.parametrize(
    "build_component",
    [
        build_encoder,
        build_mlp_projector,
        build_qformer_projector,
        build_adaln_mlp_head,
        build_moshi_depth_decoder,
    ],
)
def test_checkpoint_restores_every_rank(component: MegatronModule, checkpoint_dir: Path) -> None:
    """Check that a Megatron checkpoint gives each rank back its own part of the parameters."""
    saved_params = {name: param.detach().clone() for name, param in component.named_parameters()}
    with torch.no_grad():
        for param in component.parameters():
            param.zero_()
    component.load_state_dict(
        dist_checkpointing.load(build_sharded_state_dict(component), str(checkpoint_dir))
    )
    for name, param in component.named_parameters():
        assert torch.equal(param, saved_params[name]), name
