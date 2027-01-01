from dataclasses import dataclass
from typing import ClassVar

from megatron.core.models.mimo.config.base_configs import MimoModelConfig
from megatron.core.models.mimo.submodules.audio import AudioModalitySubmodules
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.training.models.gpt import GPTModelBuilder

from megatron_speech.components.decoders.moshi_depth import (
    MoshiDepthDecoder,
    MoshiDepthDecoderConfig,
)
from megatron_speech.components.encoders.codebook_embedding import (
    CodebookEmbedding,
    CodebookEmbeddingConfig,
)
from megatron_speech.data.multi_stream import TEXT_STREAM_NAME
from megatron_speech.models.language_model import (
    MultiStreamLanguageModel,
    SpeechModelConfig,
    build_language_model_spec,
)
from megatron_speech.models.multi_stream import MultiStreamMimoModel
from megatron_speech.training.multi_stream_step import StreamEncoderArgument

# Encoder of each codebook stream and the argument that takes its codes. Parameter names
# contain the encoder name: modality_submodules.<stream>.encoders.codebook_embedding.*.
STREAM_ENCODER_ARGUMENT = StreamEncoderArgument("codebook_embedding", "codes")


@dataclass(kw_only=True)
class MoshiConfig(SpeechModelConfig):
    """Config of Moshi built as a ``MultiStreamMimoModel``.

    - ``llm_config``: the temporal transformer, from the Megatron arguments of
      ``MoshiConfigReader``. Its vocabulary has the text tokens and the initial token.
    - ``embedding_config``: table of each codebook stream, with Kyutai's ``card`` codes.
    - ``decoder_config``: the depth decoder. Its ``stream_names`` are the codebooks of Moshi's
      audio, which it predicts.
    - ``user_stream_names``: codebooks of the user's audio, which the model only reads.
    - ``num_text_output_tokens``: text tokens that the LLM's output predicts, Kyutai's
      ``text_card``, one fewer than the input tokens.
    - ``text_loss_weight`` and ``audio_loss_weight``: weights of the two losses in the total.

    Megatron's training loop builds the model from this config with ``MoshiBuilder``.
    """

    builder: ClassVar[str] = "megatron_speech.models.moshi.MoshiBuilder"
    embedding_config: CodebookEmbeddingConfig
    decoder_config: MoshiDepthDecoderConfig
    user_stream_names: list[str]
    num_text_output_tokens: int
    text_loss_weight: float = 1.0
    audio_loss_weight: float = 1.0

    @property
    def stream_names(self) -> list[str]:
        """Codebook streams that the temporal transformer reads, Moshi's and then the user's."""
        return [*self.decoder_config.stream_names, *self.user_stream_names]


def build_moshi(config: MoshiConfig, pg_collection: ProcessGroupCollection) -> MultiStreamMimoModel:
    """Build Moshi, Kyutai's model of speech and text, as a ``MultiStreamMimoModel`` to train.

    The temporal transformer reads the sum of the text embedding and of the embeddings of every
    codebook stream at each frame. Its output layer predicts the text, and the depth decoder
    Moshi's codebooks. Every module is on every rank. The components take the tensor
    parallelism and precision of the LLM.

    Raises
    ------
    ValueError
        For pipeline parallelism, for streams that repeat or that are named as the text, and
        for sizes of the components that differ from those of the LLM or of each other.
    """
    llm_config = config.llm_config
    transformer_config = llm_config.transformer
    depth_config = config.decoder_config.depth_config

    def check_same_size(name: str, size: int, other_name: str, other_size: int) -> None:
        """Raise ValueError naming both settings if their sizes differ."""
        if size != other_size:
            raise ValueError(f"{name}={size} differs from {other_name}={other_size}")

    def check_config() -> None:
        """Raise ValueError for a config that Moshi cannot be built from."""
        if transformer_config.pipeline_model_parallel_size != 1:
            raise ValueError(
                "a MimoModel with every module on every rank needs pipeline_model_parallel_size=1, "
                f"got {transformer_config.pipeline_model_parallel_size}"
            )
        stream_names = config.stream_names
        if len(set(stream_names)) != len(stream_names) or TEXT_STREAM_NAME in stream_names:
            raise ValueError(
                f"the codebook streams {stream_names} must differ from each other and from "
                f"the text stream {TEXT_STREAM_NAME}"
            )
        check_same_size(
            "decoder_config.depth_config.input_size",
            depth_config.input_size,
            "llm_config.hidden_size",
            transformer_config.hidden_size,
        )
        check_same_size(
            "decoder_config.depth_config.vocab_size",
            depth_config.vocab_size,
            "num_text_output_tokens",
            config.num_text_output_tokens,
        )
        check_same_size(
            "decoder_config.depth_config.audio_vocab_size",
            depth_config.audio_vocab_size,
            "embedding_config.num_codes",
            config.embedding_config.num_codes,
        )
        check_same_size(
            "llm_config.vocab_size",
            llm_config.vocab_size,
            "num_text_output_tokens + 1",
            config.num_text_output_tokens + 1,
        )

    check_config()
    stream_spec = ModuleSpec(
        module=AudioModalitySubmodules,
        submodules={
            "encoders": {
                STREAM_ENCODER_ARGUMENT.encoder_name: ModuleSpec(
                    module=CodebookEmbedding,
                    params={
                        "embedding_config": config.embedding_config,
                        "llm_config": transformer_config,
                        "pg_collection": pg_collection,
                    },
                )
            }
        },
    )
    mimo_config = MimoModelConfig(
        language_model_spec=build_language_model_spec(
            llm_config, MultiStreamLanguageModel, pg_collection
        ),
        modality_submodules_spec=dict.fromkeys(config.stream_names, stream_spec),
        kv_format="thd",
    )
    audio_decoder_spec = ModuleSpec(
        module=MoshiDepthDecoder,
        params={
            "decoder_config": config.decoder_config,
            "llm_config": transformer_config,
            "pg_collection": pg_collection,
        },
    )
    return MultiStreamMimoModel(
        mimo_config,
        audio_decoder_spec,
        config.text_loss_weight,
        config.audio_loss_weight,
        tp_group=pg_collection.tp,
        num_text_output_tokens=config.num_text_output_tokens,
    )


class MoshiBuilder(GPTModelBuilder):
    """Builder that Megatron's training loop makes from a ``MoshiConfig`` to get the model.

    ``GPTModelBuilder.build_distributed_models`` runs the hooks of the config and wraps the model
    that ``build_model`` returns.
    """

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> MultiStreamMimoModel:
        """Build Moshi, which is whole on every rank whatever pipeline stage is given."""
        model = build_moshi(self._model_config, pg_collection)
        # The training loop reads the groups from the model; MimoModel does not keep them.
        model.pg_collection = pg_collection
        return model
