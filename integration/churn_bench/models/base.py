from __future__ import annotations
from abc import ABC, abstractmethod
import torch


class Model(ABC):
    @abstractmethod
    def numel(self) -> int: ...

    @abstractmethod
    def flat_params(self) -> torch.Tensor: ...

    @abstractmethod
    def inner_steps(self, batches, H: int, lr: float, inject) -> torch.Tensor:
        """Run H local steps; return flat pseudo-gradient (params_after - params_before)."""

    @abstractmethod
    def apply_pseudo_grad(self, update: torch.Tensor, outer_lr: float, momentum: float) -> None:
        """Outer optimizer: SGD+Nesterov on the averaged pseudo-grad (momentum=0 => plain)."""

    @abstractmethod
    def eval_loss(self, val_batches) -> float: ...

    @abstractmethod
    def train_batches(self, n): ...

    @abstractmethod
    def val_batches(self, n): ...
