import torch
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.transformer.utils import sharded_state_dict_default


class _ShardedContainerMixin(torch.nn.Module):
    """Container of layers whose Megatron checkpoint records how each layer is split."""

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: tuple[tuple[int, int, int], ...] = (),
        metadata: dict[str, torch.distributed.ProcessGroup] | None = None,
    ) -> ShardedStateDict:
        """Build the sharded state dict of every layer, with the arguments of Megatron's modules.

        Megatron takes the parameters of a module without this method, such as PyTorch's
        containers, as equal on every tensor parallel rank and saves those of one rank only.
        """
        sharded_state_dict = {}
        for name, module in self.named_children():
            sharded_state_dict.update(
                sharded_state_dict_default(module, f"{prefix}{name}.", sharded_offsets, metadata)
            )
        return sharded_state_dict


class ShardedModuleList(_ShardedContainerMixin, torch.nn.ModuleList):
    """``torch.nn.ModuleList`` for layers that tensor parallelism splits."""


class ShardedModuleDict(_ShardedContainerMixin, torch.nn.ModuleDict):
    """``torch.nn.ModuleDict`` for layers that tensor parallelism splits."""
