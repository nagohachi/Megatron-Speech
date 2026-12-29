from megatron_speech.conversion.hf_config import HFConfigReader
from megatron_speech.conversion.qwen3_asr import Qwen3ASRConfigReader

# Readers of Hugging Face configs by the ``model_type`` of the config.
CONFIG_READERS: dict[str, type[HFConfigReader]] = {"qwen3_asr": Qwen3ASRConfigReader}
