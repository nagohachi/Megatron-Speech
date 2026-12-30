from dataclasses import MISSING, dataclass, fields
from typing import ClassVar

import torch
from megatron.core.models.mimo import MimoModel
from megatron.core.models.mimo.config.base_configs import MimoModelConfig
from megatron.core.models.mimo.submodules.audio import AudioModalitySubmodules
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import MegatronModule, TransformerConfig
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.training.models.base import ModelConfig
from megatron.training.models.gpt import GPTModelBuilder, GPTModelConfig, default_layer_spec
from megatron.training.vocab_utils import calculate_padded_vocab_size

from megatron_speech.components.registry import (
    ENCODERS,
    PROJECTORS,
    EncoderConfig,
    ProjectorConfig,
)
from megatron_speech.models.language_model import SpeechLanguageModel
from megatron_speech.peft.lora import LoRAConfig, apply_lora
from megatron_speech.training.config import ConfigDict

# Names of the audio modality and of its encoder inside MimoModel. Parameter names, and so
# checkpoints, contain them: modality_submodules.audio.encoders.encoder.*.
AUDIO_MODALITY = "audio"
ENCODER_NAME = "encoder"
# Components that SpeechLLMConfig.frozen_components can name, and the names of their modules in
# the speech LLM, which begin the names of their parameters.
COMPONENT_MODULE_NAMES = {
    "encoder": f"modality_submodules.{AUDIO_MODALITY}.encoders",
    "projector": f"modality_submodules.{AUDIO_MODALITY}.input_projections",
    "language_model": "language_model",
}
COMPONENT_NAMES = tuple(COMPONENT_MODULE_NAMES)
# Components that ComponentLoRAConfig.components can name: those built of Megatron's
# transformer layers. The projector's linear layers have other names than LoRA's targets.
LORA_COMPONENT_NAMES = ("encoder", "language_model")


@dataclass(frozen=True, kw_only=True)
class ComponentLoRAConfig(LoRAConfig):
    """LoRA that the speech LLM adds to the linear layers of some of its components.

    ``components`` are from ``LORA_COMPONENT_NAMES``; the other fields are those of LoRA's layers.
    """

    components: tuple[str, ...]

    def __post_init__(self) -> None:
        """Raise ValueError for no component or one that LoRA cannot adapt, or as LoRAConfig."""
        super().__post_init__()
        if not self.components:
            raise ValueError(f"components must name at least one of {LORA_COMPONENT_NAMES}")
        unknown_components = set(self.components) - set(LORA_COMPONENT_NAMES)
        if unknown_components:
            raise ValueError(
                f"components={self.components} has {sorted(unknown_components)}, which are not "
                f"in {LORA_COMPONENT_NAMES}"
            )

    @classmethod
    def build(cls, lora_section: ConfigDict) -> "ComponentLoRAConfig":
        """Build the config from ``model.lora`` of the run config.

        Raises
        ------
        ValueError
            When ``model.lora`` is not a mapping, lacks a setting without a default or has an
            unknown one, or when the config rejects a value.
        """
        if not isinstance(lora_section, dict):
            raise ValueError(f"model.lora must be a mapping, got {lora_section!r}")
        lora_fields = fields(cls)
        unknown_keys = sorted(set(lora_section) - {field.name for field in lora_fields})
        if unknown_keys:
            raise ValueError(f"model.lora has no settings {unknown_keys}")
        required_names = {field.name for field in lora_fields if field.default is MISSING}
        missing_keys = sorted(required_names - set(lora_section))
        if missing_keys:
            raise ValueError(f"model.lora lacks the settings {missing_keys}")
        # YAML gives lists, and the frozen config holds tuples.
        return cls(
            **{
                key: tuple(value) if isinstance(value, list) else value
                for key, value in lora_section.items()
            }
        )


@dataclass(kw_only=True)
class SpeechLLMConfig(ModelConfig):
    """Shape of the speech LLM: the LLM, the audio encoder and the projector between them.

    Each ``audio_token_id`` in the LLM's input takes one projected encoder frame, in order.
    The parameters of the components in ``frozen_components``, from ``COMPONENT_NAMES``, are not
    trained. The components of ``lora_config`` are trained with LoRA only, which
    ``apply_component_lora`` adds once the weights are loaded.

    Megatron's training loop builds the model from this config with ``SpeechLLMBuilder``. A
    function in ``pre_wrap_hooks``, such as one that loads Hugging Face weights, runs on the
    model before the mixed precision and data parallel wrappers.
    """

    builder: ClassVar[str] = "megatron_speech.models.speech_llm.SpeechLLMBuilder"
    llm_config: GPTModelConfig
    encoder_config: EncoderConfig
    projector_config: ProjectorConfig
    audio_token_id: int
    frozen_components: tuple[str, ...] = ()
    lora_config: ComponentLoRAConfig | None = None

    def __post_init__(self) -> None:
        """Raise ValueError for a component that is both frozen and adapted with LoRA."""
        if self.lora_config is None:
            return
        frozen_lora_components = set(self.lora_config.components) & set(self.frozen_components)
        if frozen_lora_components:
            raise ValueError(
                f"{sorted(frozen_lora_components)} are in both lora_config.components and "
                "frozen_components; LoRA trains its adapters in a frozen component itself"
            )

    @property
    def transformer(self) -> TransformerConfig:
        """Config of the LLM's layers, from which Megatron takes the parallelism and precision."""
        return self.llm_config.transformer

    @property
    def make_vocab_size_divisible_by(self) -> int:
        """Multiple to which Megatron pads the vocabulary when it builds the tokenizer."""
        return self.llm_config.make_vocab_size_divisible_by

    @property
    def vocab_size(self) -> int | None:
        """Vocabulary of the LLM, from which Megatron counts the operations of a training step."""
        return self.llm_config.vocab_size

    @property
    def should_pad_vocab(self) -> bool:
        """Whether the vocabulary is padded to a multiple of ``make_vocab_size_divisible_by``."""
        return self.llm_config.should_pad_vocab

    @property
    def share_embeddings_and_output_weights(self) -> bool:
        """Whether the LLM's output layer uses the weights of its token embeddings."""
        return self.llm_config.share_embeddings_and_output_weights

    @classmethod
    def build(cls, llm_config: GPTModelConfig, model_section: ConfigDict) -> "SpeechLLMConfig":
        """Build the config of the LLM of ``llm_config`` and the components of ``model_section``.

        Parameters
        ----------
        llm_config
            The LLM, as Megatron builds it from its arguments.
        model_section
            ``model`` of the run config: the sections of the encoder and the projector, each
            with its ``type``, ``audio_token_id``, and optionally ``frozen_components`` and
            ``lora``, the fields of ``ComponentLoRAConfig``.

        Raises
        ------
        ValueError
            When ``model.encoder`` or ``model.projector`` is not a mapping, when
            ``model.audio_token_id`` is not an int, when ``model.frozen_components`` is not a
            list of strings, when ``model.lora`` is not a mapping, lacks a setting without a
            default or has an unknown one, or when ``ENCODERS``, ``PROJECTORS``,
            ``ComponentLoRAConfig`` or the config rejects a setting.
        """

        for key in ("encoder", "projector"):
            if not isinstance(model_section.get(key), dict):
                raise ValueError(f"model.{key} must be a mapping, got {model_section.get(key)!r}")
        audio_token_id = model_section.get("audio_token_id")
        if isinstance(audio_token_id, bool) or not isinstance(audio_token_id, int):
            raise ValueError(f"model.audio_token_id must be an int, got {audio_token_id!r}")
        frozen_components = model_section.get("frozen_components", [])
        if not isinstance(frozen_components, list) or not all(
            isinstance(name, str) for name in frozen_components
        ):
            raise ValueError(
                "model.frozen_components must be a list of component names, "
                f"got {frozen_components!r}"
            )
        return cls(
            llm_config=llm_config,
            encoder_config=ENCODERS.build_config(model_section["encoder"]),
            projector_config=PROJECTORS.build_config(model_section["projector"]),
            audio_token_id=audio_token_id,
            frozen_components=tuple(frozen_components),
            lora_config=(
                None
                if model_section.get("lora") is None
                else ComponentLoRAConfig.build(model_section["lora"])
            ),
        )


def build_speech_llm(config: SpeechLLMConfig, pg_collection: ProcessGroupCollection) -> MimoModel:
    """Build the speech LLM as a ``MimoModel`` that holds every module on every rank.

    The encoder and the projector take the tensor parallelism and precision of the LLM. The
    parameters of ``config.frozen_components`` do not require gradients, so Megatron's
    DistributedDataParallel and optimizer leave them out.
    """
    llm_config = config.llm_config
    transformer_config = llm_config.transformer

    def check_config() -> None:
        """Raise ValueError for a config that the speech LLM cannot be built from."""
        if transformer_config.pipeline_model_parallel_size != 1:
            raise ValueError(
                "a MimoModel with every module on every rank needs pipeline_model_parallel_size=1, "
                f"got {transformer_config.pipeline_model_parallel_size}"
            )
        # The target loss over packed rows is tested without context parallelism only.
        if transformer_config.context_parallel_size != 1:
            raise ValueError(
                "the speech LLM does not support context parallelism; it needs "
                f"context_parallel_size=1, got {transformer_config.context_parallel_size}"
            )
        if config.projector_config.input_size != config.encoder_config.d_model:
            raise ValueError(
                f"projector_config.input_size={config.projector_config.input_size} differs from "
                f"encoder_config.d_model={config.encoder_config.d_model}"
            )
        if config.projector_config.output_size != transformer_config.hidden_size:
            raise ValueError(
                f"projector_config.output_size={config.projector_config.output_size} differs from "
                f"llm_config.hidden_size={transformer_config.hidden_size}"
            )
        if llm_config.vocab_size is None:
            raise ValueError("llm_config.vocab_size is not set")
        tp_size = transformer_config.tensor_model_parallel_size
        if not llm_config.should_pad_vocab and llm_config.vocab_size % tp_size:
            raise ValueError(
                f"llm_config.vocab_size={llm_config.vocab_size} cannot be split over {tp_size} "
                "tensor parallel ranks; set llm_config.should_pad_vocab to pad it"
            )
        if not 0 <= config.audio_token_id < llm_config.vocab_size:
            raise ValueError(
                f"audio_token_id={config.audio_token_id} is outside the vocabulary of "
                f"llm_config.vocab_size={llm_config.vocab_size} tokens"
            )
        unknown_components = set(config.frozen_components) - set(COMPONENT_NAMES)
        if unknown_components:
            raise ValueError(
                f"frozen_components={config.frozen_components} has {sorted(unknown_components)}, "
                f"which are not in {COMPONENT_NAMES}"
            )
        if set(config.frozen_components) == set(COMPONENT_NAMES):
            raise ValueError(
                f"frozen_components={config.frozen_components} freezes every component, "
                "which leaves no parameter to train"
            )

    def build_audio_spec() -> ModuleSpec:
        """Build the spec of the audio modality: the encoder and the projector."""
        component_params = {"llm_config": transformer_config, "pg_collection": pg_collection}
        return ModuleSpec(
            module=AudioModalitySubmodules,
            submodules={
                "encoders": {
                    ENCODER_NAME: ModuleSpec(
                        module=ENCODERS.get_module_class(config.encoder_config),
                        params={"encoder_config": config.encoder_config, **component_params},
                    )
                },
                "input_projections": [
                    ModuleSpec(
                        module=PROJECTORS.get_module_class(config.projector_config),
                        params={"projector_config": config.projector_config, **component_params},
                    )
                ],
            },
        )

    def build_language_model_spec() -> ModuleSpec:
        """Build the spec of the LLM from the fields of ``config.llm_config``."""
        vocab_size = llm_config.vocab_size
        if llm_config.should_pad_vocab:
            vocab_size = calculate_padded_vocab_size(
                vocab_size,
                llm_config.make_vocab_size_divisible_by,
                transformer_config.tensor_model_parallel_size,
            )
        return ModuleSpec(
            module=SpeechLanguageModel,
            params={
                "config": transformer_config,
                "transformer_layer_spec": default_layer_spec(llm_config, vp_stage=None),
                "vocab_size": vocab_size,
                "max_sequence_length": llm_config.seq_length,
                "fp16_lm_cross_entropy": llm_config.fp16_lm_cross_entropy,
                "logit_dtype": llm_config.logit_dtype,
                "parallel_output": llm_config.parallel_output,
                "share_embeddings_and_output_weights": (
                    llm_config.share_embeddings_and_output_weights
                ),
                "position_embedding_type": llm_config.position_embedding_type,
                "rotary_percent": llm_config.rotary_percent,
                "rotary_base": llm_config.rotary_base,
                "rope_scaling": llm_config.rope_scaling,
                "rope_scaling_factor": llm_config.rope_scaling_factor,
                "seq_len_interpolation_factor": llm_config.seq_len_interpolation_factor,
                # MimoModel scatters the merged embeddings over the sequence parallel ranks.
                "scatter_embedding_sequence_parallel": False,
                "pg_collection": pg_collection,
            },
        )

    check_config()
    mimo_config = MimoModelConfig(
        language_model_spec=build_language_model_spec(),
        modality_submodules_spec={AUDIO_MODALITY: build_audio_spec()},
        special_token_ids={AUDIO_MODALITY: config.audio_token_id},
        kv_format="thd",
    )
    model = MimoModel(mimo_config, cp_group=pg_collection.cp, tp_group=pg_collection.tp)
    component_modules = _get_component_modules(model)
    for name in config.frozen_components:
        component_modules[name].requires_grad_(False)
    return model


def apply_component_lora(
    config: SpeechLLMConfig, models: list[MegatronModule]
) -> list[MegatronModule]:
    """Add LoRA of ``config.lora_config`` to its components in each speech LLM.

    A hook of ``SpeechLLMConfig.pre_wrap_hooks`` that runs after the hook that loads the weights:
    LoRA moves each adapted layer under ``base.``, where the Hugging Face weights do not find it.
    """
    for model in models:
        component_modules = _get_component_modules(model)
        for name in config.lora_config.components:
            apply_lora(component_modules[name], config.lora_config)
    return models


def _get_component_modules(model: MimoModel) -> dict[str, torch.nn.Module]:
    """Return the module of each component of ``COMPONENT_NAMES`` in the speech LLM."""
    return {name: model.get_submodule(path) for name, path in COMPONENT_MODULE_NAMES.items()}


class SpeechLLMBuilder(GPTModelBuilder):
    """Builder that Megatron's training loop makes from a ``SpeechLLMConfig`` to get the model.

    ``GPTModelBuilder.build_distributed_models`` runs the hooks of the config and wraps the model
    that ``build_model`` returns. Of the config, it reads only the fields of every
    ``ModelConfig`` and ``transformer``.
    """

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> MimoModel:
        """Build the speech LLM, which is whole on every rank whatever pipeline stage is given."""
        model = build_speech_llm(self._model_config, pg_collection)
        # The training loop reads the groups from the model; MimoModel does not keep them.
        model.pg_collection = pg_collection
        return model
