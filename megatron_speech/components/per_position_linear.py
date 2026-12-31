from collections.abc import Callable

import torch
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TERowParallelLinear
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig

from megatron_speech.components.containers import ShardedModuleList

# Values of the arguments that Megatron's attention and MLP pass to their linear layers.
type LinearArgument = (
    bool
    | int
    | str
    | Callable[[torch.Tensor], torch.Tensor]
    | torch.distributed.ProcessGroup
    | ProcessGroupCollection
    | None
)


class PerPositionLinear(ShardedModuleList):
    """Linear layer of Moshi's depth transformer, with separate weights for each codebook.

    The depth transformer predicts the codebooks of one audio frame in order, so a position of
    its sequence is a codebook. This layer takes the place of a linear layer of Megatron's
    attention or MLP, whose spec builds it from
    ``functools.partial(PerPositionLinear, linear_class, num_positions)``.

    Each position has a ``linear_class`` of its own, which tensor parallelism splits as usual.
    Transformer Engine's ``GroupedLinear`` is not used: it leaves the communication of tensor
    parallelism to its caller, and Megatron's wrapper takes only the experts of an MoE.
    """

    def __init__(
        self,
        linear_class: type[TEColumnParallelLinear] | type[TERowParallelLinear],
        num_positions: int,
        input_size: int,
        output_size: int,
        *,
        config: TransformerConfig,
        bias: bool,
        **linear_arguments: LinearArgument,
    ) -> None:
        """Build the linear layer of every position.

        Parameters
        ----------
        linear_class
            Layer that each position gets.
        num_positions
            Length of the sequences: the number of codebooks that the depth transformer predicts.
        input_size
            Number of input features of each position, before tensor parallelism splits them.
        output_size
            Number of output features of each position, before tensor parallelism splits them.
        config
            Config of the depth transformer, without sequence parallelism.
        bias
            Whether the layers have a bias, which must be False.
        linear_arguments
            Other arguments of ``linear_class``, which every position's layer gets as they are.

        Raises
        ------
        ValueError
            If there is no position, or if the config asks for a bias, which Moshi's depth
            transformer does not have, or for sequence parallelism, which would split the
            positions over the ranks.
        """
        if num_positions < 1:
            raise ValueError(f"num_positions must be at least 1, got {num_positions}")
        if bias:
            raise ValueError("PerPositionLinear has no bias: set add_bias_linear to False")
        if config.sequence_parallel:
            raise ValueError("PerPositionLinear needs whole sequences: unset sequence_parallel")
        super().__init__(
            linear_class(input_size, output_size, config=config, bias=False, **linear_arguments)
            for _ in range(num_positions)
        )

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Apply the layer of each position to the hidden states of that position.

        Parameters
        ----------
        hidden_states
            ``[num_positions, batch, input_size]``, with the features split over the tensor
            parallel ranks if ``linear_class`` is row parallel.

        Returns
        -------
        output
            ``[num_positions, batch, output_size]``, with the features split over the tensor
            parallel ranks if ``linear_class`` is column parallel.
        bias
            None, in the place where Megatron's linear layers return their bias.
        """
        if hidden_states.size(0) != len(self):
            raise ValueError(
                f"hidden_states has {hidden_states.size(0)} positions, but the layer has weights "
                f"for {len(self)}"
            )
        outputs = [
            linear(position_states)[0]
            for linear, position_states in zip(self, hidden_states.split(1), strict=True)
        ]
        return torch.cat(outputs), None
