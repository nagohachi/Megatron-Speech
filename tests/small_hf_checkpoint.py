from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

from tests.hf_audio_inputs import HF_MODEL

# Silencing the audio changes the loss of the small model by 3e-2 of it; with Hugging Face's
# default of 0.02, by only 6e-7.
INITIALIZER_RANGE = 0.3


def save_small_hf_checkpoint(directory: Path) -> Path:
    """Save the small Qwen3-ASR that the training tests start from, with random weights.

    The tokenizer and the feature extractor are those of the released model. Returns
    ``directory``.
    """
    processor = AutoProcessor.from_pretrained(HF_MODEL)
    hf_config = Qwen3ASRConfig(
        audio_config={
            "d_model": 32,
            "encoder_layers": 1,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 64,
            "downsample_hidden_size": 8,
            "output_dim": 64,
            "initializer_range": INITIALIZER_RANGE,
        },
        text_config={
            "vocab_size": 151936,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 1024,
            "initializer_range": INITIALIZER_RANGE,
        },
        audio_token_id=processor.audio_token_id,
        initializer_range=INITIALIZER_RANGE,
    )
    torch.manual_seed(0)
    Qwen3ASRForConditionalGeneration(hf_config).save_pretrained(directory)
    processor.save_pretrained(directory)
    return directory
