"""Shared interfaces for synthetic anomaly generators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch


@dataclass
class StepOutput:
    """Return value for one train/validation step."""

    loss: torch.Tensor
    metrics: dict[str, Any]


@runtime_checkable
class TrainableModule(Protocol):
    """Capability interface consumed by hybrid_sample_generator.generation.training.loop."""

    def warmup(self, shape, device=None, dtype=None, config=None):
        ...

    def training_step(self, batch, batch_idx: int, config=None) -> StepOutput:
        ...

    def validation_step(self, batch, batch_idx: int, config=None) -> StepOutput:
        ...

    def on_epoch_start(self, epoch: int, config=None) -> None:
        ...

    def configure_optimizers(self, config) -> tuple[torch.optim.Optimizer, Any | None]:
        ...

    def save_checkpoint(self, path: str, **state) -> None:
        ...

    def load_checkpoint(self, path: str, **kwargs) -> None:
        ...


@runtime_checkable
class GenerativeBackend(Protocol):
    """Capability interface consumed by HybridDataGenerator."""

    def to(self, device):
        ...

    def warmup(self, shape, device=None, dtype=None, config=None):
        ...

    def load_checkpoint(self, path: str, **kwargs) -> None:
        ...

    def generate(self, sample, *, mode: str, **kwargs):
        ...


@runtime_checkable
class TrainingFreeBackend(Protocol):
    """Capability interface of generators that need no training.

    The generation service builds them from the configured model parameters.
    Models registered with ``full_resolution=True`` receive
    ``full_resolution=FullResolutionInputs`` and return an image and mask of the
    original size. ``close()`` runs once generation has finished and releases
    resources such as worker processes; the next ``generate`` call may reopen them.
    """

    def generate(self, sample, *, mode: str, **kwargs):
        ...

    def close(self) -> None:
        ...
