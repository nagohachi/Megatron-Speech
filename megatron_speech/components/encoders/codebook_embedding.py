import math
from dataclasses import dataclass

import torch
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import VocabParallelEmbedding
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.module import MegatronModule

from megatron_speech.components.transformer_config import build_component_transformer_config


@dataclass
class CodebookEmbeddingConfig:
    """Settings of ``CodebookEmbedding``.

    - ``num_codes``: number of codes of the codebook, 2048 for Mimi (Kyutai's ``card``). The
      table has ``num_codes + 1`` rows; the last is the embedding of Moshi's initial token,
      whose id is ``num_codes``.
    - ``make_vocab_size_divisible_by``: multiple that the rows of the table are padded to. Megatron
      multiplies its setting of the same name by the tensor parallel size; this one is used as
      it is, so that the number of rows does not depend on that size.
    """

    num_codes: int
    make_vocab_size_divisible_by: int = 128

    def __post_init__(self) -> None:
        """Raise ValueError for a number below 1."""
        if self.num_codes < 1:
            raise ValueError(f"num_codes must be at least 1, got {self.num_codes}")
        if self.make_vocab_size_divisible_by < 1:
            raise ValueError(
                "make_vocab_size_divisible_by must be at least 1, got "
                f"{self.make_vocab_size_divisible_by}"
            )


class CodebookEmbedding(MegatronModule):
    """Encoder of a stream of codec codes, such as a codebook of Moshi's audio, as an embedding.

    Moshi adds the embeddings of the text and of its 16 audio codebooks at each frame, with one
    table for each codebook (Kyutai's ``ScaledEmbedding`` with ``norm=False`` and no low rank).
    The table has the LLM's hidden size and is split by rows over the tensor parallel ranks, as
    Megatron splits the word embeddings. Its rows are padded to a multiple of
    ``make_vocab_size_divisible_by``; no code reads the padding rows. Kyutai's id -1, which
    gives zeros, is not taken: ``MultiStreamMimoModel`` reads a stream only at the frames where
    it is present.
    """

    def __init__(
        self,
        embedding_config: CodebookEmbeddingConfig,
        llm_config: TransformerConfig,
        pg_collection: ProcessGroupCollection | None = None,
    ) -> None:
        """Build the table with the hidden size, TP size and precision of ``llm_config``."""
        tp_size = llm_config.tensor_model_parallel_size
        if pg_collection is not None and pg_collection.tp.size() != tp_size:
            raise ValueError(
                f"pg_collection.tp has {pg_collection.tp.size()} ranks, but "
                f"llm_config.tensor_model_parallel_size is {tp_size}"
            )
        row_multiple = embedding_config.make_vocab_size_divisible_by
        if row_multiple % tp_size:
            raise ValueError(
                f"make_vocab_size_divisible_by={row_multiple} cannot be split over {tp_size} "
                "tensor parallel ranks"
            )
        config = build_component_transformer_config(
            llm_config,
            # The table is built directly; TransformerConfig only requires these fields, with
            # num_attention_heads a multiple of the TP size.
            num_layers=1,
            hidden_size=llm_config.hidden_size,
            num_attention_heads=tp_size,
        )
        super().__init__(config=config)
        self.embedding = VocabParallelEmbedding(
            math.ceil((embedding_config.num_codes + 1) / row_multiple) * row_multiple,
            llm_config.hidden_size,
            init_method=config.init_method,
            config=config,
            tp_group=pg_collection.tp if pg_collection is not None else None,
        )

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """Return the embeddings ``[num_frames, hidden_size]`` of the codes ``[num_frames]``.

        The codes are from 0 to ``num_codes``, Moshi's initial token. Every rank gets the whole
        embeddings.
        """
        return self.embedding(codes)
