import torch
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.mimo.config.base_configs import MimoModelConfig
from megatron.core.models.mimo.submodules.audio import AudioModalitySubmodules
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.spec_utils import ModuleSpec

from megatron_speech.components.projectors.mlp import MLPProjector, MLPProjectorConfig

VOCAB_SIZE = 128
HIDDEN_SIZE = 64
STREAM_INPUT_SIZE = 16
# Name of the projector of each stream, the only encoder of its modality. The projector takes
# the values of the stream as its argument hidden_states.
ENCODER_NAME = "encoder"


def build_small_llm_config(
    dtype: torch.dtype, tensor_parallel_size: int, sequence_parallel: bool
) -> TransformerConfig:
    """Build the config of the two-layer LLM without dropout of the multi-stream model tests."""
    return TransformerConfig(
        num_layers=2,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=4,
        tensor_model_parallel_size=tensor_parallel_size,
        sequence_parallel=sequence_parallel,
        bf16=dtype == torch.bfloat16,
        params_dtype=dtype,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )


def build_small_mimo_config(
    llm_config: TransformerConfig,
    language_model_class: type[GPTModel],
    kv_format: str,
    stream_names: list[str],
) -> MimoModelConfig:
    """Build the config of an LLM with rotary positions and a one-layer projector per stream.

    Each stream of ``stream_names`` is a modality whose projector maps ``STREAM_INPUT_SIZE``
    values to the LLM's hidden size.
    """
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    stream_spec = ModuleSpec(
        module=AudioModalitySubmodules,
        submodules={
            "encoders": {
                ENCODER_NAME: ModuleSpec(
                    module=MLPProjector,
                    params={
                        "projector_config": MLPProjectorConfig(
                            input_size=STREAM_INPUT_SIZE, output_size=HIDDEN_SIZE, num_layers=1
                        ),
                        "llm_config": llm_config,
                        "pg_collection": pg_collection,
                    },
                )
            }
        },
    )
    return MimoModelConfig(
        language_model_spec=ModuleSpec(
            module=language_model_class,
            params={
                "config": llm_config,
                "transformer_layer_spec": get_gpt_layer_with_transformer_engine_spec(),
                "vocab_size": VOCAB_SIZE,
                "max_sequence_length": 64,
                "position_embedding_type": "rope",
                "scatter_embedding_sequence_parallel": False,
                "pg_collection": pg_collection,
            },
        ),
        modality_submodules_spec=dict.fromkeys(stream_names, stream_spec),
        kv_format=kv_format,
    )
