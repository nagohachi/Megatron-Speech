import logging
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.models.mimo import MimoModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import gather_from_tensor_model_parallel_region
from megatron.core.utils import unwrap_model
from megatron.training.config.yaml_utils import safe_yaml_representers
from peft.utils import SAFETENSORS_WEIGHTS_NAME
from safetensors.torch import load_file
from transformers import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

from megatron_speech.conversion.bridge import MappingBridge
from megatron_speech.conversion.export import main
from megatron_speech.conversion.qwen3_asr import Qwen3ASRConfigReader
from megatron_speech.models.speech_llm import (
    ComponentLoRAConfig,
    SpeechLLMBuilder,
    SpeechLLMConfig,
    apply_component_lora,
)
from tests.hf_reference import randomize_norms, save_hf_checkpoint, take_rank0_path
from tests.numerical_error import TOLERANCES, WITH_MODULE_SCOPED_DTYPES, calc_relative_error
from tests.qwen3_asr_config import build_speech_llm_config

logger = logging.getLogger(__name__)
LORA_CONFIG = ComponentLoRAConfig(r=4, lora_alpha=8.0, components=("language_model",))
WITHOUT_LORA = pytest.mark.parametrize("lora_config", [None], ids=["full"], scope="module")
WITH_LORA = pytest.mark.parametrize("lora_config", [LORA_CONFIG], ids=["lora"], scope="module")
WITH_AND_WITHOUT_LORA = pytest.mark.parametrize(
    "lora_config", [None, LORA_CONFIG], ids=["full", "lora"], scope="module"
)
HF_CONFIG = Qwen3ASRConfig(
    audio_config={
        "num_mel_bins": 32,
        "d_model": 32,
        "encoder_layers": 1,
        "encoder_attention_heads": 4,
        "encoder_ffn_dim": 64,
        "downsample_hidden_size": 8,
        "output_dim": 64,
    },
    text_config={
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 64,
    },
    audio_token_id=127,
)
SEQUENCE_LENGTH = 16
BRIDGE = MappingBridge(Qwen3ASRConfigReader(HF_CONFIG).build_mappings())


@pytest.fixture(name="hf_dir", scope="module")
def build_hf_checkpoint(
    tmp_path_factory: pytest.TempPathFactory, tensor_parallel_size: int
) -> Path:
    """Save the Qwen3-ASR with random weights that the training starts from.

    ``tensor_parallel_size`` makes torch.distributed start first.
    """
    torch.manual_seed(0)
    hf_model = Qwen3ASRForConditionalGeneration(HF_CONFIG)
    randomize_norms(hf_model, ("norm", "ln_post"))
    return save_hf_checkpoint(hf_model, tmp_path_factory.mktemp("hf"))


@pytest.fixture(name="config", scope="module")
def build_config(
    dtype: torch.dtype, tensor_parallel_size: int, lora_config: ComponentLoRAConfig | None
) -> SpeechLLMConfig:
    """Build the config of the training, with ``lora_config`` if it is given."""
    config = build_speech_llm_config(HF_CONFIG, dtype, tensor_parallel_size)
    return replace(config, lora_config=lora_config)


@pytest.fixture(name="model", scope="module")
def build_trained_model(hf_dir: Path, config: SpeechLLMConfig) -> MimoModel:
    """Build the speech LLM of ``hf_dir``, with the trained weights changed as training does."""
    [wrapped_model] = SpeechLLMBuilder(config).build_distributed_models(
        ProcessGroupCollection.use_mpu_process_groups(), wrap_with_ddp=False
    )
    model = unwrap_model(wrapped_model)
    BRIDGE.load_weights_hf_to_megatron(PreTrainedCausalLM.from_pretrained(hf_dir), [model])
    if config.lora_config is not None:
        apply_component_lora(config, [model])
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param.mul_(1.25).add_(0.01)
    return model


@pytest.fixture(name="exported_dir", scope="module")
def export_checkpoint(
    model: MimoModel,
    hf_dir: Path,
    config: SpeechLLMConfig,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Save the model as Megatron does in training and export it with the script on one process."""
    work_dir = take_rank0_path(tmp_path_factory.mktemp("export"))
    checkpoint_dir = work_dir / "iter_0000001"
    if torch.distributed.get_rank() == 0:
        checkpoint_dir.mkdir()
        with safe_yaml_representers():  # as Megatron writes the file
            run_config = yaml.safe_dump({"model": config.as_dict()})
        (checkpoint_dir / "run_config.yaml").write_text(run_config)
    torch.distributed.barrier()
    dp_cp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
    dist_checkpointing.save(
        {"model": model.sharded_state_dict(metadata={"dp_cp_group": dp_cp_group})},
        str(checkpoint_dir),
    )
    if torch.distributed.get_rank() == 0:
        # torch.distributed.run sets the variables of its own processes.
        env = {name: value for name, value in os.environ.items() if name != "MASTER_PORT"}
        subprocess.run(
            [
                *(sys.executable, "-m", "torch.distributed.run", "--standalone"),
                *("--nproc-per-node", "1", "-m", "megatron_speech.conversion.export"),
                *(checkpoint_dir, hf_dir.name, work_dir / "exported"),
            ],
            cwd=hf_dir.parent,  # the tests read an adapter's base model from another directory
            env=env,
            check=True,
        )
    torch.distributed.barrier()
    return work_dir / "exported"


@pytest.mark.gpu
@WITH_MODULE_SCOPED_DTYPES
@WITHOUT_LORA
def test_exported_weights_match_model(
    exported_dir: Path, hf_dir: Path, model: MimoModel, dtype: torch.dtype
) -> None:
    """Check that the exported weights are the trained model's and all differ from ``hf_dir``."""
    source = PreTrainedCausalLM.from_pretrained(hf_dir)
    trained_weights = dict(
        BRIDGE.stream_weights_megatron_to_hf([model], source, show_progress=False)
    )
    if torch.distributed.get_rank() != 0:  # the other ranks get no tensors
        return
    exported = PreTrainedCausalLM.from_pretrained(exported_dir).state
    assert set(exported.keys()) == set(source.state.keys())
    for name, tensor in trained_weights.items():
        assert exported[name].dtype == dtype, name
        assert torch.equal(exported[name], tensor.cpu()), name
        assert not torch.equal(exported[name], source.state[name].to(dtype)), name


@pytest.fixture(name="trained_component_names", scope="module")
def get_trained_component_names(hf_dir: Path) -> set[str]:
    """Return the names of the weights of the encoder and the projector, trained without LoRA."""
    return {
        name
        for name in PreTrainedCausalLM.from_pretrained(hf_dir).state
        if name.startswith(("model.audio_tower.", "model.multi_modal_projector."))
    }


@pytest.mark.gpu
@WITH_MODULE_SCOPED_DTYPES
@WITH_LORA
def test_exported_adapter_holds_trained_components(
    exported_dir: Path, trained_component_names: set[str]
) -> None:
    """Check that the weights without LoRA in the adapter are the encoder's and the projector's."""
    adapter_names = load_file(exported_dir / SAFETENSORS_WEIGHTS_NAME).keys()
    assert {
        name.removeprefix("base_model.model.") for name in adapter_names if ".lora_" not in name
    } == trained_component_names


@pytest.mark.gpu
@WITH_MODULE_SCOPED_DTYPES
@WITH_LORA
def test_exported_adapter_restores_trained_components(
    exported_dir: Path, hf_dir: Path, trained_component_names: set[str], dtype: torch.dtype
) -> None:
    """Check that Hugging Face's model with the adapter has the changed weights of the encoder and
    the projector.
    """
    source = PreTrainedCausalLM.from_pretrained(hf_dir).state
    # PEFT uses the trained copy of a layer, which it keeps under modules_to_save.
    loaded_weights = {
        name.replace(".modules_to_save.default", ""): param
        for name, param in Qwen3ASRForConditionalGeneration.from_pretrained(
            exported_dir, dtype=dtype
        ).named_parameters()
        if ".modules_to_save." in name
    }
    assert loaded_weights.keys() == trained_component_names
    for name, weight in loaded_weights.items():
        # On the GPU, as the model's weights are: the CPU rounds bf16 differently.
        expected = source[name].to("cuda", dtype).mul(1.25).add(0.01)
        assert torch.equal(weight.cuda(), expected), name


@pytest.mark.gpu
@WITH_MODULE_SCOPED_DTYPES
@WITH_AND_WITHOUT_LORA
def test_exported_logits_match_model(
    exported_dir: Path,
    model: MimoModel,
    dtype: torch.dtype,
    lora_config: ComponentLoRAConfig | None,
) -> None:
    """Check that Hugging Face's model with the exported weights gives the logits of Megatron.

    ``from_pretrained`` finds the base model of an adapter by the name in the adapter.
    """
    reference = Qwen3ASRForConditionalGeneration.from_pretrained(exported_dir, dtype=torch.float32)
    torch.manual_seed(1)
    input_ids = torch.randint(HF_CONFIG.audio_token_id, (1, SEQUENCE_LENGTH), device="cuda")
    with torch.no_grad():
        expected = reference.cuda()(input_ids=input_ids).logits
        logits, _ = model(
            input_ids=input_ids,
            position_ids=torch.arange(SEQUENCE_LENGTH, device="cuda")[None],
            cu_seqlens=torch.tensor([0, SEQUENCE_LENGTH], dtype=torch.int32, device="cuda"),
            max_seqlen=torch.tensor(SEQUENCE_LENGTH),
        )
        actual = gather_from_tensor_model_parallel_region(logits)
    error = calc_relative_error(actual, expected)
    logger.info("%s, %s: exported logits max relative error %.2e", dtype, lora_config, error)
    assert error < TOLERANCES[dtype]


def test_rejects_existing_output_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Check that the script does not write into a directory that exists."""
    (tmp_path / "run_config.yaml").touch()
    with pytest.raises(SystemExit):
        main([str(tmp_path), "unused", str(tmp_path)])
    assert "output_dir already exists" in capsys.readouterr().err
