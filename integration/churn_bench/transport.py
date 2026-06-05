from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Callable
import torch

APPLY, SIDELINE, EVICT = 1.0, 0.0, -1.0


def encode_response(flag: float, update: torch.Tensor) -> torch.Tensor:
    body = (update if flag == APPLY else torch.zeros_like(update)).to(torch.float32)
    return torch.cat([torch.tensor([flag], dtype=torch.float32), body]).contiguous()


def decode_response(payload: torch.Tensor):
    return payload[0].item(), payload[1:]


class Gather(ABC):
    @abstractmethod
    def poll(self) -> list[tuple[int, float]]: ...
    @abstractmethod
    def buffer(self, rank: int) -> torch.Tensor: ...
    @abstractmethod
    def drain(self, ranks: list[int], cap: float) -> None: ...


class Transport(ABC):
    @abstractmethod
    def rank(self) -> int: ...
    @abstractmethod
    def is_coordinator(self) -> bool: ...
    @abstractmethod
    def barrier(self) -> None: ...
    @abstractmethod
    def shutdown(self) -> None: ...
    # worker side
    @abstractmethod
    def send_pseudograd(self, step: int, pg: torch.Tensor) -> None: ...
    @abstractmethod
    def recv_response(self, step: int, numel: int) -> torch.Tensor: ...
    # coordinator side
    @abstractmethod
    def open_gather(self, step: int, members: list[int], numel: int) -> Gather: ...
    @abstractmethod
    def send_response(self, step: int, rank: int, payload: torch.Tensor) -> None: ...


class Backend(ABC):
    @abstractmethod
    def launch(self, entry: "Callable[[Transport], dict]", cfg) -> dict:
        """Spawn the world; each worker builds a Transport and calls entry(transport).
        Return the coordinator's result dict."""
