import sys
from unittest.mock import patch

import torch
from megatron.training.argument_utils import gpt_config_from_args
from megatron.training.arguments import parse_args, validate_args
from transformers import Qwen3ASRConfig

from megatron_speech.conversion.qwen3_asr import Qwen3ASRConfigReader
from megatron_speech.models.speech_llm import SpeechLLMConfig
from megatron_speech.training.recipes import build_megatron_argv


def build_speech_llm_config(
    hf_config: Qwen3ASRConfig, dtype: torch.dtype, tensor_parallel_size: int
) -> SpeechLLMConfig:
    """Build the speech LLM config of the shape of ``hf_config``, with ``dtype`` parameters.

    The LLM is built from the Megatron arguments of ``Qwen3ASRConfigReader``, parsed by
    Megatron, as in training; dropout is off so that the outputs match Hugging Face's.
    """
    reader = Qwen3ASRConfigReader(hf_config)
    megatron_args = {
        **reader.build_megatron_args(),
        "tensor-model-parallel-size": tensor_parallel_size,
        "bf16": dtype == torch.bfloat16,
        "hidden-dropout": 0.0,
        "attention-dropout": 0.0,
        "micro-batch-size": 1,
        "seq-length": hf_config.text_config.max_position_embeddings,
        # The limits of test_qwen3_asr_model were measured without Megatron's fused kernels.
        # With them, one encoder layer norm's bf16 gradient error is 4.8 times Hugging Face's.
        "no-masked-softmax-fusion": True,
        "no-bias-dropout-fusion": True,
        "no-rope-fusion": True,
        "no-bias-swiglu-fusion": True,
        "no-persist-layer-norm": True,
    }
    with patch.object(sys, "argv", [sys.argv[0], *build_megatron_argv(megatron_args)]):
        args = parse_args()
    validate_args(args)
    # Without padding, the embeddings take Hugging Face's weights one to one.
    args.padded_vocab_size = args.vocab_size
    return SpeechLLMConfig.build(gpt_config_from_args(args), reader.build_model_section())
