"""Recipes tie a run config to a model config, a data provider and a forward step.

``model.type`` in the run config selects the recipe:

* ``gpt``         upstream Megatron GPT model and datasets (sanity check of the entry point)
* ``speech_llm``  audio encoder, projector and LLM, started from a Hugging Face checkpoint
* ``moshi``       Kyutai's Moshi of the settings of a Kyutai checkpoint, from random weights
"""

import sys
from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from dataclasses import fields
from functools import partial
from pathlib import Path
from typing import ClassVar, TypedDict

import torch
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.core.enums import ModelType
from megatron.core.transformer import MegatronModule
from megatron.training import pretrain
from megatron.training.argument_utils import (
    gpt_config_from_args,
    gpt_data_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_and_validate_args
from megatron.training.config import DataConfig, PretrainConfigContainer
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.models.base import ModelConfig
from peft.utils import CONFIG_NAME
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoProcessor, Qwen3ASRConfig

from megatron_speech.components.frontends.qwen3_asr import Qwen3ASRLogMelConfig
from megatron_speech.conversion.bridge import MappingBridge
from megatron_speech.conversion.moshi import KyutaiCheckpoint, MoshiConfigReader
from megatron_speech.conversion.peft_adapter import PeftAdapterConverter
from megatron_speech.conversion.qwen3_asr import Qwen3ASRConfigReader
from megatron_speech.data.dataset import AudioTextDataset, PackedRowDataset
from megatron_speech.data.moshi import MoshiDataConfig
from megatron_speech.data.multi_stream_dataset import MultiStreamDataset
from megatron_speech.data.provider import PackedRowDatasetsProvider, SharDataConfig
from megatron_speech.data.qwen3_asr import Qwen3ASRExampleBuilder
from megatron_speech.models.moshi import STREAM_ENCODER_ARGUMENT
from megatron_speech.models.speech_llm import SpeechLLMConfig, apply_component_lora
from megatron_speech.training.config import ConfigDict, RunConfigLoader
from megatron_speech.training.multi_stream_step import MultiStreamForwardStep
from megatron_speech.training.speech_llm_step import SpeechLLMForwardStep

type LossFunc = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]]
type ForwardStep = Callable[..., tuple[torch.Tensor, LossFunc]]
type DatasetsProvider = Callable[..., tuple[Dataset | None, Dataset | None, Dataset | None]]


def build_megatron_argv(megatron_args: ConfigDict) -> list[str]:
    """Build the command-line arguments that Megatron's argument parser reads for a run.

    Parameters
    ----------
    megatron_args
        ``megatron`` section of the run config: Megatron's flags without ``--``, written with
        ``-`` or ``_``.

    Returns
    -------
    list[str]
        The flags with ``--`` and their values. ``True`` gives a bare flag; ``False`` and
        ``None`` drop the flag (write the explicit ``no-...`` flag to turn a default-on option
        off); a list gives its items as separate values.
    """
    argv: list[str] = []
    for key, value in megatron_args.items():
        flag = "--" + key.replace("_", "-")
        if value is None or value is False:
            continue
        if value is True:
            argv.append(flag)
        elif isinstance(value, (list, tuple)):
            argv.append(flag)
            argv.extend(str(v) for v in value)
        else:
            argv.extend([flag, str(value)])
    return argv


class PretrainKwargs(TypedDict, total=False):
    """Optional keyword arguments of ``megatron.training.pretrain`` that recipes set."""

    get_embedding_ranks: Callable[[list[int]], list[int]]
    build_tokenizer: bool


class Recipe:
    """Base recipe. Subclasses override the hooks that differ between model families."""

    def __init__(self, cfg: ConfigDict) -> None:
        """Keep the run config that ``RunConfigLoader.load`` returned."""
        self.cfg = cfg

    # -- hooks -------------------------------------------------------------------------------
    def build_megatron_arg_dict(self) -> ConfigDict:
        """Build the Megatron CLI arguments; recipes add the ones derived from the model."""
        return dict(self.cfg["megatron"])

    def get_extra_args_provider(self) -> Callable[[ArgumentParser], ArgumentParser] | None:
        """Return a function that adds recipe-specific arguments to Megatron's parser, if any."""
        return None

    def build_model_config(self, args: Namespace) -> ModelConfig:
        """Build the model section of the ``PretrainConfigContainer`` from Megatron's args."""
        raise NotImplementedError

    def build_data_config(self, args: Namespace) -> DataConfig | None:
        """Build the data section; None keeps only Megatron's data loader settings."""
        return None

    def get_datasets_provider(self) -> DatasetsProvider:
        """Return the function that ``pretrain()`` calls to build the train, valid and test data."""
        raise NotImplementedError

    def get_forward_step(self) -> ForwardStep:
        """Return the function that ``pretrain()`` calls to run a micro-batch through the model."""
        raise NotImplementedError

    def build_pretrain_kwargs(self) -> PretrainKwargs:
        """Return the optional keyword arguments that this recipe passes to ``pretrain()``."""
        return {}

    # -- driver ------------------------------------------------------------------------------
    def build_pretrain_config(self) -> PretrainConfigContainer:
        """Parse Megatron's args, build the pretrain config and register both with Megatron."""
        # parse_and_validate_args reads sys.argv and registers the result for get_args().
        saved_argv = sys.argv
        sys.argv = [saved_argv[0], *build_megatron_argv(self.build_megatron_arg_dict())]
        try:
            args = parse_and_validate_args(extra_args_provider=self.get_extra_args_provider())
        finally:
            sys.argv = saved_argv

        pretrain_config = pretrain_cfg_container_from_args(
            args, self.build_model_config(args), data_cfg=self.build_data_config(args)
        )
        set_run_config(pretrain_config)
        return pretrain_config

    def run(self) -> None:
        """Build the pretrain config and run Megatron's training loop."""
        # Megatron's run config, which the hooks below read, is registered here.
        pretrain_config = self.build_pretrain_config()
        pretrain(
            pretrain_config,
            self.get_datasets_provider(),
            ModelType.encoder_or_decoder,
            self.get_forward_step(),
            **self.build_pretrain_kwargs(),
        )


class GPTRecipe(Recipe):
    """Upstream GPT model through the Megatron-Speech entry point."""

    def build_model_config(self, args: Namespace) -> ModelConfig:
        """Build the upstream ``GPTModelConfig`` from Megatron's args."""
        return gpt_config_from_args(args)

    def build_data_config(self, args: Namespace) -> DataConfig | None:
        """Build the upstream GPT data section (``--data-path``, ``--mock-data``, ...)."""
        return gpt_data_config_from_args(args)

    def get_datasets_provider(self) -> DatasetsProvider:
        """Return the datasets provider of ``pretrain_gpt.py``."""
        import pretrain_gpt  # third_party/Megatron-LM is on sys.path via the venv .pth file

        provider = pretrain_gpt.train_valid_test_datasets_provider
        provider.is_distributed = True
        return provider

    def get_forward_step(self) -> ForwardStep:
        """Return the forward step of ``pretrain_gpt.py``."""
        import pretrain_gpt

        return pretrain_gpt.forward_step

    def build_pretrain_kwargs(self) -> PretrainKwargs:
        """Pass ``get_embedding_ranks`` of ``pretrain_gpt.py``, as its ``__main__`` block does."""
        import pretrain_gpt

        return {"get_embedding_ranks": pretrain_gpt.get_embedding_ranks}


class PackedRowRecipe(Recipe):
    """Base of the recipes whose micro-batches are the packed rows of lhotse Shar shards.

    Subclasses set ``data_config`` and build the dataset of the rows in ``build_dataset``.
    """

    data_config: SharDataConfig

    def build_dataset(self, pad_to_multiple: int) -> PackedRowDataset:
        """Build the dataset that turns the cuts of a micro-batch into a packed row.

        Parameters
        ----------
        pad_to_multiple
            Multiple that each example is padded to in a packed row.
        """
        raise NotImplementedError

    def get_datasets_provider(self) -> PackedRowDatasetsProvider:
        """Return the provider of the packed rows of the Shar shards that ``data`` names."""
        run_config = get_run_config()
        transformer_config = run_config.model.transformer
        validation_config = run_config.validation
        num_rows_per_evaluation_step = (
            validation_config.eval_global_batch_size // run_config.get_batch_parallel_size()
        )
        return PackedRowDatasetsProvider(
            self.data_config,
            self.build_dataset(
                # With sequence parallelism, each packed row is split over the tensor parallel
                # ranks.
                transformer_config.tensor_model_parallel_size
                if transformer_config.sequence_parallel
                else 1
            ),
            num_microbatches_per_evaluation=(
                validation_config.eval_iters * num_rows_per_evaluation_step
            ),
        )


class SpeechLLMRecipe(PackedRowRecipe):
    """Recipe that trains a speech LLM from a Hugging Face checkpoint of Qwen3-ASR.

    - Shape: the components and the LLM of ``model.hf_checkpoint``; the values that the run
      config writes under ``model`` and ``megatron`` replace those of the checkpoint.
    - Weights: read from the checkpoint each time the model is built, and A and B of LoRA from
      the PEFT adapter of ``model.lora_adapter``, if it is set.
    - Data: lhotse Shar shards, packed into rows by ``PackedRowDatasetsProvider``.
    """

    # Settings that the run config can write under ``model``.
    MODEL_KEYS: ClassVar[set[str]] = {
        "type",
        "hf_checkpoint",
        "encoder",
        "projector",
        "audio_token_id",
        "frozen_components",
        "lora",
        "lora_adapter",
    }
    # Megatron arguments that the data loader and the loss are written for.
    FIXED_MEGATRON_ARGS: ClassVar[ConfigDict] = {
        "dataloader-type": "external",
        # A micro-batch is one packed row.
        "micro-batch-size": 1,
        "calculate-per-token-loss": True,
    }

    def __init__(self, cfg: ConfigDict) -> None:
        """Read the Hugging Face config that ``model.hf_checkpoint`` names and the data settings.

        Raises
        ------
        ValueError
            When ``model`` has an unknown setting, when ``model.hf_checkpoint`` is missing or is no
            Qwen3-ASR, when a component has another type than the checkpoint's, when
            ``data.language`` is missing, when ``data.force_language`` is no bool, or when
            ``SharDataConfig`` rejects the other settings of ``data``, or when
            ``model.lora_adapter`` is set without ``model.lora`` or is not the directory of a PEFT
            adapter.
        """

        def load_hf_config() -> Qwen3ASRConfig:
            """Load the config of ``model.hf_checkpoint``, if it names a Qwen3-ASR."""
            if not isinstance(self.hf_checkpoint, str):
                raise ValueError(
                    "model.hf_checkpoint must be the name or the path of a Hugging Face "
                    f"checkpoint, got {self.hf_checkpoint!r}"
                )
            hf_config = AutoConfig.from_pretrained(self.hf_checkpoint)
            if not isinstance(hf_config, Qwen3ASRConfig):
                raise ValueError(
                    f"model.hf_checkpoint={self.hf_checkpoint} has the model type "
                    f"{hf_config.model_type!r}; only 'qwen3_asr' is supported"
                )
            return hf_config

        def merge_model_section() -> ConfigDict:
            """Put the ``model`` settings of the run config on top of the checkpoint's."""
            unknown_keys = sorted(set(cfg["model"]) - self.MODEL_KEYS)
            if unknown_keys:
                raise ValueError(f"model of type 'speech_llm' has no settings {unknown_keys}")
            hf_section = self.config_reader.build_model_section()
            model_section = RunConfigLoader.merge_dicts(hf_section, cfg["model"])
            for key in ("encoder", "projector"):
                section = model_section[key]
                if isinstance(section, dict) and section["type"] != hf_section[key]["type"]:
                    raise ValueError(
                        f"model.{key}.type={section['type']!r} differs from the type of "
                        f"model.hf_checkpoint, {hf_section[key]['type']!r}"
                    )
            return model_section

        super().__init__(cfg)
        self.hf_checkpoint = cfg["model"].get("hf_checkpoint")
        self.config_reader = Qwen3ASRConfigReader(load_hf_config())
        self.model_section = merge_model_section()
        lora_adapter = cfg["model"].get("lora_adapter")
        if lora_adapter is not None and not isinstance(lora_adapter, str):
            raise ValueError(
                f"model.lora_adapter must be the directory of a PEFT adapter, got {lora_adapter!r}"
            )
        if lora_adapter is not None and cfg["model"].get("lora") is None:
            raise ValueError("model.lora_adapter needs model.lora, which adds the LoRA layers")
        self.lora_adapter = None if lora_adapter is None else Path(lora_adapter)
        if self.lora_adapter is not None and not (self.lora_adapter / CONFIG_NAME).is_file():
            raise ValueError(
                f"model.lora_adapter={lora_adapter} is not the directory of a PEFT adapter: it has "
                f"no {CONFIG_NAME}"
            )
        data_section = dict(cfg["data"])
        self.language = data_section.pop("language", None)
        if not isinstance(self.language, str):
            raise ValueError(
                "data.language must be the full name of the language of the transcripts, such as "
                f"English, got {self.language!r}"
            )
        self.force_language = data_section.pop("force_language", False)
        if not isinstance(self.force_language, bool):
            raise ValueError(
                f"data.force_language must be true or false, got {self.force_language!r}"
            )
        self.data_config = SharDataConfig.build(data_section)
        self.processor = AutoProcessor.from_pretrained(self.hf_checkpoint)

    def build_megatron_arg_dict(self) -> ConfigDict:
        """Build the arguments of the checkpoint's LLM, with those of the run config on top."""
        hf_args = self.config_reader.build_megatron_args()
        # Megatron's flags can be written with - or _.
        run_args = {key.replace("_", "-"): value for key, value in self.cfg["megatron"].items()}
        for key, value in self.FIXED_MEGATRON_ARGS.items():
            if run_args.get(key, value) != value:
                raise ValueError(
                    f"megatron.{key} must be {value!r} for a speech LLM, got {run_args[key]!r}"
                )
        if not self.data_config.valid_shar_dirs:
            # Megatron evaluates at the end of a run unless this is 0.
            run_args["eval-iters"] = 0
        return {
            **hf_args,
            # The embeddings keep the rows of the checkpoint, without padding.
            "padded-vocab-size": hf_args["vocab-size"],
            "seq-length": self.data_config.token_bucketing_config.max_tokens_per_batch,
            # Megatron's default is 0.1; Qwen3-ASR has no dropout.
            "hidden-dropout": 0.0,
            "attention-dropout": 0.0,
            # Megatron does not build the tokenizer, so checkpoints cannot hold its files.
            "no-save-tokenizer-assets": True,
            **self.FIXED_MEGATRON_ARGS,
            **run_args,
        }

    def build_model_config(self, args: Namespace) -> ModelConfig:
        """Build the speech LLM config, with the hooks that load the weights and add LoRA.

        The hook that adds LoRA comes only with ``model.lora``, and the one that copies the PEFT
        adapter into it only with ``model.lora_adapter``.
        """

        def load_lora_adapter(models: list[MegatronModule]) -> list[MegatronModule]:
            """Copy A and B of the adapter of ``model.lora_adapter`` into each speech LLM."""
            converter = PeftAdapterConverter(mappings)
            for model in models:
                converter.load_adapter(model, self.lora_adapter)
            return models

        model_config = SpeechLLMConfig.build(gpt_config_from_args(args), self.model_section)
        mappings = self.config_reader.build_mappings()
        model_config.pre_wrap_hooks.append(
            partial(
                MappingBridge(mappings).load_weights_hf_to_megatron,
                PreTrainedCausalLM.from_pretrained(self.hf_checkpoint),
            )
        )
        if model_config.lora_config is not None:
            model_config.pre_wrap_hooks.append(partial(apply_component_lora, model_config))
        if self.lora_adapter is not None:
            model_config.pre_wrap_hooks.append(load_lora_adapter)
        return model_config

    def build_log_mel_config(self) -> Qwen3ASRLogMelConfig:
        """Build the log-mel settings from the feature extractor of the checkpoint."""
        return Qwen3ASRLogMelConfig(
            **{
                field.name: getattr(self.processor.feature_extractor, field.name)
                for field in fields(Qwen3ASRLogMelConfig)
            }
        )

    def build_dataset(self, pad_to_multiple: int) -> AudioTextDataset:
        """Build the dataset of the utterances, tokenized with the checkpoint's processor."""
        return AudioTextDataset(
            Qwen3ASRExampleBuilder(
                self.processor,
                self.build_log_mel_config(),
                get_run_config().model.encoder_config,
                self.language,
                self.force_language,
            ),
            pad_to_multiple,
        )

    def get_forward_step(self) -> ForwardStep:
        """Return the forward step that computes the log-mel and the loss of the target tokens."""
        return SpeechLLMForwardStep(get_run_config().model, self.build_log_mel_config())

    def build_pretrain_kwargs(self) -> PretrainKwargs:
        """Turn off Megatron's tokenizer; the examples are tokenized with the checkpoint's."""
        return {"build_tokenizer": False}


class MoshiRecipe(PackedRowRecipe):
    """Recipe that trains Moshi, Kyutai's model of speech and text.

    - Shape: the ``LMModel`` settings of a Kyutai checkpoint in ``model.lm_config``.
    - Weights: those of the Kyutai checkpoint in ``model.kyutai_checkpoint``, or random ones
      without it.
    - Data: lhotse Shar shards of two-channel dialogues with the codec output. ``MoshiDataConfig``
      turns their windows into examples, and ``PackedRowDatasetsProvider`` packs them into rows.
    """

    # Settings that the run config can write under ``model``, besides ``type`` and ``lm_config``,
    # with their defaults, those of the example config of Kyutai's moshi-finetune.
    LOSS_WEIGHT_DEFAULTS: ClassVar[dict[str, float]] = {
        "first_codebook_weight_multiplier": 100.0,
        "text_loss_weight": 1.0,
        "audio_loss_weight": 1.0,
    }
    # Megatron arguments that the data loader and the loss are written for.
    FIXED_MEGATRON_ARGS: ClassVar[ConfigDict] = {
        "dataloader-type": "external",
        # A micro-batch is one packed row.
        "micro-batch-size": 1,
        # The loss of a step is the mean of the losses of its micro-batches, as Kyutai's.
        "calculate-per-token-loss": False,
    }

    def __init__(self, cfg: ConfigDict) -> None:
        """Read the settings of the model and of the data.

        Raises
        ------
        ValueError
            When ``model`` has an unknown setting, when ``model.lm_config`` is not a mapping or
            ``MoshiConfigReader`` rejects it, when a loss weight is not a number, when
            ``model.kyutai_checkpoint`` is not a directory or its ``config.json`` has other
            ``LMModel`` settings than ``model.lm_config``, when ``MoshiDataConfig`` or
            ``SharDataConfig`` rejects a setting of ``data``, or when a
            window of ``data.windows.max_frames`` is longer than ``model.lm_config.context``.
        """

        def check_model_section() -> None:
            """Raise ValueError for an unknown setting of ``model``, or one of the wrong type."""
            unknown_keys = sorted(
                set(model_section)
                - {"type", "lm_config", "kyutai_checkpoint", *self.LOSS_WEIGHT_DEFAULTS}
            )
            if unknown_keys:
                raise ValueError(f"model of type 'moshi' has no settings {unknown_keys}")
            if not isinstance(model_section.get("lm_config"), dict):
                raise ValueError(
                    "model.lm_config must be a mapping of the LMModel settings of a Kyutai "
                    f"checkpoint, got {model_section.get('lm_config')!r}"
                )
            for key in self.LOSS_WEIGHT_DEFAULTS.keys() & model_section.keys():
                value = model_section[key]
                if isinstance(value, bool) or not isinstance(value, int | float):
                    raise ValueError(f"model.{key} must be a number, got {value!r}")

        def check_kyutai_checkpoint() -> None:
            """Raise ValueError if ``model.kyutai_checkpoint`` does not fit ``model.lm_config``."""
            if not isinstance(self.kyutai_checkpoint, Path) or not self.kyutai_checkpoint.is_dir():
                raise ValueError(
                    "model.kyutai_checkpoint must be the directory of a Kyutai checkpoint, got "
                    f"{model_section['kyutai_checkpoint']!r}"
                )
            checkpoint_lm_config = KyutaiCheckpoint.read_lm_config(self.kyutai_checkpoint)
            if checkpoint_lm_config is None:
                return
            lm_config = model_section["lm_config"]
            mismatched_keys = sorted(
                key
                for key in checkpoint_lm_config.keys() | lm_config.keys()
                if checkpoint_lm_config.get(key) != lm_config.get(key)
            )
            if mismatched_keys:
                raise ValueError(
                    f"model.lm_config differs from the config.json of model.kyutai_checkpoint="
                    f"{self.kyutai_checkpoint} in {mismatched_keys}"
                )

        def check_window_length() -> None:
            """Raise ValueError for a window longer than the steps that Moshi attends to."""
            max_frames = self.moshi_data_config.windows.max_frames
            num_window_positions = self.build_dataset(
                pad_to_multiple=1
            ).windowing.count_window_frames(range(max_frames))
            context = model_section["lm_config"]["context"]
            if num_window_positions > context:
                raise ValueError(
                    f"a window of data.windows.max_frames={max_frames} has "
                    f"{num_window_positions} positions, more than the "
                    f"model.lm_config.context={context} steps that Moshi attends to"
                )

        super().__init__(cfg)
        model_section = cfg["model"]
        check_model_section()
        kyutai_checkpoint = model_section.get("kyutai_checkpoint")
        self.kyutai_checkpoint = (
            Path(kyutai_checkpoint) if isinstance(kyutai_checkpoint, str) else kyutai_checkpoint
        )
        if self.kyutai_checkpoint is not None:
            check_kyutai_checkpoint()
        self.config_reader = MoshiConfigReader(model_section["lm_config"])
        self.loss_weights = {
            key: model_section.get(key, default)
            for key, default in self.LOSS_WEIGHT_DEFAULTS.items()
        }
        moshi_data_keys = {data_field.name for data_field in fields(MoshiDataConfig)}
        self.moshi_data_config = MoshiDataConfig.build(
            {key: value for key, value in cfg["data"].items() if key in moshi_data_keys}
        )
        self.data_config = SharDataConfig.build(
            {key: value for key, value in cfg["data"].items() if key not in moshi_data_keys}
        )
        self.stream_config = self.config_reader.build_stream_config()
        check_window_length()

    def build_megatron_arg_dict(self) -> ConfigDict:
        """Build the arguments of the temporal transformer, with those of the run config on top."""
        lm_args = self.config_reader.build_megatron_args()
        # Megatron's flags can be written with - or _.
        run_args = {key.replace("_", "-"): value for key, value in self.cfg["megatron"].items()}
        for key, value in self.FIXED_MEGATRON_ARGS.items():
            if run_args.get(key, value) != value:
                raise ValueError(
                    f"megatron.{key} must be {value!r} for Moshi, got {run_args[key]!r}"
                )
        if not self.data_config.valid_shar_dirs:
            # Megatron evaluates at the end of a run unless this is 0.
            run_args["eval-iters"] = 0
        seq_length = run_args.get(
            "seq-length", self.data_config.token_bucketing_config.max_tokens_per_batch
        )
        return {
            **lm_args,
            "seq-length": seq_length,
            # A packed row holds several windows, each of at most context steps, whose
            # positions start again from 0; Megatron checks the row against this limit.
            "max-position-embeddings": max(lm_args["max-position-embeddings"], seq_length),
            # Kyutai's LMModel has no dropout.
            "hidden-dropout": 0.0,
            "attention-dropout": 0.0,
            # Megatron does not build the tokenizer, so checkpoints cannot hold its files.
            "no-save-tokenizer-assets": True,
            **self.FIXED_MEGATRON_ARGS,
            **run_args,
        }

    def build_model_config(self, args: Namespace) -> ModelConfig:
        """Build the config of Moshi, with the hook that loads ``model.kyutai_checkpoint``.

        The tables are padded to ``make-vocab-size-divisible-by``, and the text vocabulary
        further, to that multiple times the tensor parallel size.
        """
        model_config = self.config_reader.build_moshi_config(
            gpt_config_from_args(args, vocab_size_from_tokenizer=False),
            make_vocab_size_divisible_by=args.make_vocab_size_divisible_by,
            **self.loss_weights,
        )
        if self.kyutai_checkpoint is not None:
            model_config.pre_wrap_hooks.append(
                partial(
                    MappingBridge(
                        self.config_reader.build_mappings(model_config.stream_names)
                    ).load_weights_hf_to_megatron,
                    KyutaiCheckpoint(self.kyutai_checkpoint, model_config.lm_config["dep_q"]),
                )
            )
        return model_config

    def build_dataset(self, pad_to_multiple: int) -> MultiStreamDataset:
        """Build the dataset of the windows of the dialogues, with the streams of the model."""
        return self.moshi_data_config.build_dataset(self.stream_config, pad_to_multiple)

    def get_forward_step(self) -> ForwardStep:
        """Return the forward step that passes the codes of each codebook stream to its table."""
        return MultiStreamForwardStep(
            get_run_config().model.transformer,
            dict.fromkeys(self.stream_config.audio_stream_names, STREAM_ENCODER_ARGUMENT),
        )

    def build_pretrain_kwargs(self) -> PretrainKwargs:
        """Turn off Megatron's tokenizer; the text is tokenized with ``data.text_tokenizer``."""
        return {"build_tokenizer": False}


# Recipes by the names that ``model.type`` gives them.
RECIPES: dict[str, type[Recipe]] = {
    "gpt": GPTRecipe,
    "speech_llm": SpeechLLMRecipe,
    "moshi": MoshiRecipe,
}


def get_recipe(model_type: str) -> type[Recipe]:
    """Return the recipe class that ``model.type`` names."""
    if model_type not in RECIPES:
        raise ValueError(f"unknown model.type {model_type!r} (expected one of {sorted(RECIPES)})")
    return RECIPES[model_type]
