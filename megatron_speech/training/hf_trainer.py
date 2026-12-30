from dataclasses import dataclass
from itertools import islice, pairwise

import torch
from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.training.training import get_optimizer_param_scheduler
from peft import PeftModel
from transformers import Qwen3ASRForConditionalGeneration

from megatron_speech.conversion.peft_adapter import WEIGHT_NAME_PREFIX
from megatron_speech.data.packing import PackedAudioTextBatch
from megatron_speech.models.speech_llm import COMPONENT_MODULE_NAMES
from megatron_speech.training.config import ConfigDict
from megatron_speech.training.recipes import SpeechLLMRecipe


@dataclass
class TrainingStepMetrics:
    """Loss of one training step before its update, and the norm of its gradient before clipping."""

    loss: float
    grad_norm: float


class HFTrainer:
    """Trainer that Megatron's training is compared with, for Hugging Face's Qwen3-ASR.

    It runs the training that a run config describes on one GPU, with the same rows in the same
    order as ``megatron_speech.training.train`` and the same schedules. The rest is not
    Megatron's: Hugging Face's model and feature extractor, PyTorch's AdamW and gradient clipping,
    and one utterance at a time.

    With ``megatron.bf16``, the model computes in bf16, and the gradients are summed and the
    weights updated in fp32, as Megatron does.

    As in Megatron, the components of ``model.frozen_components`` are not trained. With
    ``model.lora``, PEFT adds LoRA from the adapter of ``model.lora_adapter``, and the components
    with LoRA train only its A and B.
    """

    def __init__(self, run_config: ConfigDict) -> None:
        """Load the model and build the optimizer; ``run_config`` has one tensor parallel rank."""

        def load_model() -> torch.nn.Module:
            """Load the model of the checkpoint, with the PEFT adapter of ``model.lora_adapter``.

            As in Megatron, A and B have the dtype of the model.
            """
            model = Qwen3ASRForConditionalGeneration.from_pretrained(
                recipe.hf_checkpoint, dtype=model_config.transformer.params_dtype
            )
            if model_config.lora_config is None:
                return model
            return PeftModel.from_pretrained(
                model, recipe.lora_adapter, is_trainable=True, autocast_adapter_dtype=False
            )

        def select_trained_params() -> None:
            """Train only A and B in the components with LoRA, and nothing in frozen ones."""
            untrained_components = set(model_config.frozen_components)
            if model_config.lora_config is not None:
                untrained_components |= set(model_config.lora_config.components)
            untrained_prefixes = tuple(
                f"{COMPONENT_MODULE_NAMES[component]}." for component in untrained_components
            )
            registry = MegatronMappingRegistry(*recipe.config_reader.build_mappings())
            for name, param in model.named_parameters():
                if "lora_" in name:
                    continue
                # PEFT adds a prefix to every name and moves each adapted layer to base_layer.
                hf_name = name.removeprefix(WEIGHT_NAME_PREFIX).replace(".base_layer.", ".")
                mapping = registry.hf_to_megatron_lookup(hf_name)
                if mapping is None:
                    raise ValueError(f"the mappings have no Megatron parameter for {hf_name}")
                param.requires_grad_(not mapping.megatron_param.startswith(untrained_prefixes))

        recipe = SpeechLLMRecipe(run_config)
        pretrain_config = recipe.build_pretrain_config()
        pretrain_config.finalize()  # turns the schedules from steps into rows
        optimizer_config = pretrain_config.optimizer
        model_config = pretrain_config.model
        self.num_steps = pretrain_config.train.train_iters
        self.num_rows_per_step = pretrain_config.train.global_batch_size
        self.max_grad_norm = optimizer_config.clip_grad
        self.train_loader = recipe.get_datasets_provider().build_train_loader(0, 1, 0)
        self.feature_extractor = recipe.processor.feature_extractor
        model = load_model()
        select_trained_params()
        self.model = model.cuda()
        self.model.train()
        # The weights that the optimizer updates: the model's own in fp32, else fp32 copies.
        self.main_params = {
            name: param if param.dtype == torch.float32 else param.detach().float()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        # As in Megatron, biases and one-dimensional weights have no weight decay.
        undecayed_names = {
            name
            for name, param in self.main_params.items()
            if param.dim() == 1 or name.endswith(".bias")
        }
        decayed_params = [
            param for name, param in self.main_params.items() if name not in undecayed_names
        ]
        undecayed_params = [self.main_params[name] for name in sorted(undecayed_names)]
        self.optimizer = torch.optim.AdamW(
            [{"params": decayed_params}, {"params": undecayed_params, "wd_mult": 0.0}],
            betas=(optimizer_config.adam_beta1, optimizer_config.adam_beta2),
            eps=optimizer_config.adam_eps,
        )
        # Megatron's scheduler sets the learning rate and the weight decay of each step.
        self.scheduler = get_optimizer_param_scheduler(self.optimizer)

    def train(self) -> list[TrainingStepMetrics]:
        """Train for the steps of the run config and return the metrics of each step."""

        def backpropagate_row(row: PackedAudioTextBatch, num_target_tokens: int) -> float:
            """Add the gradients of the loss of ``row``, divided by ``num_target_tokens``.

            Return the loss summed over the target tokens of the row.
            """
            summed_loss = 0.0
            segments = pairwise(row.cu_seqlens.tolist())
            for waveform, (start, end) in zip(row.waveforms, segments, strict=True):
                audio_inputs = self.feature_extractor(
                    waveform.numpy(),
                    sampling_rate=self.feature_extractor.sampling_rate,
                    padding=True,
                    return_attention_mask=True,
                ).to("cuda", dtype=self.model.dtype)
                logits = self.model(
                    input_ids=row.input_ids[:, start:end].cuda(),
                    input_features=audio_inputs["input_features"],
                    input_features_mask=audio_inputs["attention_mask"],
                ).logits[0]
                losses = torch.nn.functional.cross_entropy(
                    logits.float(), row.labels[0, start:end].cuda(), reduction="none"
                )
                loss = (losses * row.loss_mask[0, start:end].cuda()).sum()
                (loss / num_target_tokens).backward()
                summed_loss += loss.item()
                accumulate_gradients()
            return summed_loss

        def accumulate_gradients() -> None:
            """Move the gradients of a bf16 model to the fp32 weights, added to those there."""
            for name, param in self.model.named_parameters():
                main_param = self.main_params.get(name)
                if main_param is None or main_param is param or param.grad is None:
                    continue
                if main_param.grad is None:
                    main_param.grad = param.grad.float()
                else:
                    main_param.grad += param.grad
                param.grad = None

        def update_weights() -> float:
            """Clip the gradients, update the weights and return the norm before clipping."""
            max_norm = self.max_grad_norm if self.max_grad_norm > 0 else float("inf")
            grad_norm = torch.nn.utils.clip_grad_norm_(self.main_params.values(), max_norm)
            self.optimizer.step()
            self.scheduler.step(increment=self.num_rows_per_step)
            self.optimizer.zero_grad()
            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    if name in self.main_params:
                        param.copy_(self.main_params[name])
            return grad_norm.item()

        steps = []
        rows = iter(self.train_loader)
        for _ in range(self.num_steps):
            step_rows = list(islice(rows, self.num_rows_per_step))
            num_target_tokens = int(sum(row.loss_mask.sum() for row in step_rows))
            summed_loss = sum(backpropagate_row(row, num_target_tokens) for row in step_rows)
            steps.append(TrainingStepMetrics(summed_loss / num_target_tokens, update_weights()))
        return steps
