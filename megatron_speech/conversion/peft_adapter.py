import math
import re
from pathlib import Path
from statistics import mode

import torch
from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.param_mapping import MegatronParamMapping
from megatron.core.tensor_parallel import gather_from_tensor_model_parallel_region
from peft import LoraConfig
from peft.utils import SAFETENSORS_WEIGHTS_NAME
from safetensors.torch import load_file, save_file

from megatron_speech.models.speech_llm import COMPONENT_MODULE_NAMES, ComponentLoRAConfig
from megatron_speech.peft.lora import LoRALinear

# PEFT puts this in front of the name of each adapted layer in adapter_model.safetensors.
WEIGHT_NAME_PREFIX = "base_model.model."


class PeftAdapterConverter:
    """Converter of the LoRA of a trained model to and from an adapter of Hugging Face PEFT.

    The adapter is the directory that ``PeftModel.from_pretrained`` reads: the settings in
    ``adapter_config.json`` and A and B of each projection in ``adapter_model.safetensors``. The
    weights of the base model are not in it.
    """

    def __init__(self, mappings: list[MegatronParamMapping]) -> None:
        """Keep the table that relates the parameters of the model without LoRA to HF weights."""
        self.registry = MegatronMappingRegistry(*mappings)

    def find_hf_layer_names(self, model: torch.nn.Module) -> dict[LoRALinear, list[str]]:
        """Find the Hugging Face layers that each LoRA layer of ``model`` stands for.

        Returns
        -------
        dict[LoRALinear, list[str]]
            Names of the Hugging Face linear layers, in the order of the projections of the LoRA
            layer: q, k and v for ``linear_qkv``.

        Raises
        ------
        ValueError
            When ``model`` has no LoRA layer, or has one that is not in the table.
        """
        hf_layer_names = {}
        for name, layer in model.named_modules():
            if not isinstance(layer, LoRALinear):
                continue
            mapping = self.registry.megatron_to_hf_lookup(f"{name}.weight")
            if mapping is None:
                raise ValueError(f"the mappings have no Hugging Face weight for {name}.weight")
            # QKVMapping (q, k, v) and GatedMLPMapping (gate, up) hold several HF names.
            hf_param = mapping.hf_param
            hf_weight_names = hf_param.values() if isinstance(hf_param, dict) else [hf_param]
            hf_layer_names[layer] = [
                hf_weight_name.removesuffix(".weight") for hf_weight_name in hf_weight_names
            ]
        if not hf_layer_names:
            raise ValueError("the model has no LoRA layer; apply_lora adds them")
        return hf_layer_names

    def build_peft_config(self, lora_config: ComponentLoRAConfig) -> LoraConfig:
        """Build PEFT's settings for the Hugging Face layers that ``lora_config`` adapts.

        ``get_peft_model`` adapts the same layers with these settings as ``apply_lora`` does in
        the components of ``lora_config``, so that the two can start from one adapter.

        Raises
        ------
        ValueError
            When the mappings have no layer that ``lora_config`` adapts.
        """
        component_prefixes = tuple(
            f"{COMPONENT_MODULE_NAMES[component]}." for component in lora_config.components
        )
        hf_layer_patterns = []
        for mapping in self.registry.get_all_mappings():
            layer_name, _, param_name = mapping.megatron_param.rpartition(".")
            if (
                param_name != "weight"
                or layer_name.rpartition(".")[2] not in lora_config.target_modules
                or not layer_name.startswith(component_prefixes)
            ):
                continue
            hf_param = mapping.hf_param
            for hf_weight_name in hf_param.values() if isinstance(hf_param, dict) else [hf_param]:
                # A wildcard of the mappings stands for the index of a layer.
                hf_layer_name = re.escape(hf_weight_name.removesuffix(".weight"))
                hf_layer_patterns.append(hf_layer_name.replace(r"\*", r"\d+"))
        if not hf_layer_patterns:
            raise ValueError(f"the mappings have no layer that {lora_config} adapts")
        return LoraConfig(
            r=lora_config.r,
            lora_alpha=lora_config.lora_alpha,
            target_modules="|".join(hf_layer_patterns),
        )

    @torch.no_grad()
    def save_adapter(self, model: torch.nn.Module, path: Path) -> None:
        """Write the LoRA of ``model`` in the directory ``path`` as an adapter of PEFT.

        Every rank calls this, since gathering A and B over the tensor parallel ranks is
        collective; rank 0 writes the files, and every rank returns once they are written.
        """
        weights, lora_ranks, lora_alphas = {}, {}, {}

        def build_peft_config() -> LoraConfig:
            """Build PEFT's settings, with the most common rank and alpha as the defaults."""
            default_rank, default_alpha = mode(lora_ranks.values()), mode(lora_alphas.values())
            # The names are whole, since the encoder and the LLM both have a q_proj, and LoRA may
            # adapt only one of them.
            return LoraConfig(
                r=default_rank,
                lora_alpha=default_alpha,
                target_modules=list(lora_ranks),
                rank_pattern={
                    name: rank for name, rank in lora_ranks.items() if rank != default_rank
                },
                alpha_pattern={
                    name: alpha for name, alpha in lora_alphas.items() if alpha != default_alpha
                },
                inference_mode=True,
            )

        for layer, hf_names in self.find_hf_layer_names(model).items():
            lora_a, lora_b = layer.lora_a, list(layer.lora_b)
            group = layer.base.tp_group
            if layer.parallel_mode == "row":
                lora_a = gather_from_tensor_model_parallel_region(lora_a, group=group)
            else:
                # The function gathers the last dimension; B is split along its first.
                lora_b = [
                    gather_from_tensor_model_parallel_region(split_b.T, group=group).T
                    for split_b in lora_b
                ]
            for hf_name, projection_a, projection_b in zip(
                hf_names, lora_a.split(layer.r), lora_b, strict=True
            ):
                prefix = f"{WEIGHT_NAME_PREFIX}{hf_name}"
                weights[f"{prefix}.lora_A.weight"] = projection_a.contiguous().cpu()
                weights[f"{prefix}.lora_B.weight"] = projection_b.contiguous().cpu()
                lora_ranks[hf_name] = layer.r
                lora_alphas[hf_name] = layer.scale * layer.r
        if torch.distributed.get_rank() == 0:
            path.mkdir(parents=True, exist_ok=True)
            build_peft_config().save_pretrained(path)
            save_file(weights, path / SAFETENSORS_WEIGHTS_NAME, metadata={"format": "pt"})
        torch.distributed.barrier()

    @torch.no_grad()
    def load_adapter(self, model: torch.nn.Module, path: Path) -> None:
        """Copy the adapter of PEFT in the directory ``path`` into the LoRA layers of ``model``.

        Raises
        ------
        ValueError
            When the adapter and the LoRA layers do not cover the same layers with the same rank
            and scale. ``model`` is then left unchanged.
        """
        peft_config = LoraConfig.from_pretrained(path)
        weights = load_file(path / SAFETENSORS_WEIGHTS_NAME)
        hf_layer_names = self.find_hf_layer_names(model)

        def check_adapter() -> None:
            """Compare the layers, the ranks and the scales of the adapter with the model's."""
            if peft_config.use_rslora:
                raise ValueError("use_rslora=True is not supported: the scale is lora_alpha / r")
            expected_names = {
                f"{WEIGHT_NAME_PREFIX}{hf_name}.{suffix}.weight"
                for hf_names in hf_layer_names.values()
                for hf_name in hf_names
                for suffix in ("lora_A", "lora_B")
            }
            different_names = sorted(expected_names ^ weights.keys())
            if different_names:
                raise ValueError(
                    f"{len(different_names)} weights are only in the adapter {path} or only in "
                    f"the model, such as {different_names[0]}"
                )
            for layer, hf_names in hf_layer_names.items():
                for hf_name in hf_names:
                    adapter_rank = len(weights[f"{WEIGHT_NAME_PREFIX}{hf_name}.lora_A.weight"])
                    # As in PEFT, the first key that matches the end of the name gives the alpha.
                    adapter_alpha = next(
                        (
                            alpha
                            for pattern, alpha in peft_config.alpha_pattern.items()
                            if re.fullmatch(rf"(.*\.)?({pattern})", hf_name)
                        ),
                        peft_config.lora_alpha,
                    )
                    if adapter_rank != layer.r or not math.isclose(
                        adapter_alpha / adapter_rank, layer.scale
                    ):
                        raise ValueError(
                            f"{hf_name} has r={adapter_rank} and lora_alpha={adapter_alpha} in the "
                            f"adapter {path}, but r={layer.r} and "
                            f"lora_alpha={layer.scale * layer.r} in the model"
                        )

        check_adapter()
        for layer, hf_names in hf_layer_names.items():
            prefixes = [f"{WEIGHT_NAME_PREFIX}{hf_name}" for hf_name in hf_names]
            lora_a = torch.cat([weights[f"{prefix}.lora_A.weight"] for prefix in prefixes])
            lora_b = [weights[f"{prefix}.lora_B.weight"] for prefix in prefixes]
            tp_size = layer.base.tp_size
            tp_rank = torch.distributed.get_rank(layer.base.tp_group)
            if layer.parallel_mode == "row":
                lora_a = lora_a.chunk(tp_size, dim=1)[tp_rank]
            else:
                lora_b = [full_b.chunk(tp_size)[tp_rank] for full_b in lora_b]
            layer.lora_a.copy_(lora_a)
            for param, projection_b in zip(layer.lora_b, lora_b, strict=True):
                param.copy_(projection_b)
