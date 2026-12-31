from megatron_speech.data.codecs.base import Codec
from megatron_speech.data.codecs.mimi import MimiCodec, MimiCodecConfig
from megatron_speech.type_registry import RegisteredType, TypeRegistry

# Config classes of the registered types. A new codec adds its config class to the union here
# and its entry to CODECS.
type CodecConfig = MimiCodecConfig

CODECS = TypeRegistry[CodecConfig, Codec](
    "data.codec", {"mimi": RegisteredType(MimiCodecConfig, MimiCodec)}
)
