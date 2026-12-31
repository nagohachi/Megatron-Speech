from megatron.core.transformer import MegatronModule

from megatron_speech.components.encoders.qwen3_asr import Qwen3ASREncoder, Qwen3ASREncoderConfig
from megatron_speech.components.projectors.mlp import MLPProjector, MLPProjectorConfig
from megatron_speech.type_registry import RegisteredType, TypeRegistry

# Config classes of the registered types, which SpeechLLMConfig takes. A new type adds its
# config class to the union here and its entry to ENCODERS or PROJECTORS.
type EncoderConfig = Qwen3ASREncoderConfig
type ProjectorConfig = MLPProjectorConfig

ENCODERS = TypeRegistry[EncoderConfig, MegatronModule](
    "model.encoder", {"qwen3_asr": RegisteredType(Qwen3ASREncoderConfig, Qwen3ASREncoder)}
)
# Q-Former is not a type: the examples hold one audio token per encoder frame, but Q-Former
# outputs a fixed number of frames per window.
PROJECTORS = TypeRegistry[ProjectorConfig, MegatronModule](
    "model.projector", {"mlp": RegisteredType(MLPProjectorConfig, MLPProjector)}
)
