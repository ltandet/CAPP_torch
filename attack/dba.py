"""
Distributed Backdoor Attack (DBA) for CIFAR-10 federated learning.

The global trigger is composed of four 2x2 corner sub-triggers.
Each malicious client is assigned one sub-trigger in round-robin order
after sorting malicious clients by client ID.

During local training, each malicious client poisons a random fraction
of its local batch with its assigned sub-trigger and changes the
corresponding labels to the target class.

For ASR evaluation, the complete trigger is applied to test samples
whose original labels differ from the target class.
"""

from __future__ import annotations

from functools import partial
from typing import Callable, Optional, Sequence

import torch


__all__ = [
    "NUM_SUB_TRIGGERS",
    "TRIGGER_VALUE",
    "DBA_SUB_TRIGGER_SPECS",
    "apply_dba_sub_trigger",
    "apply_dba_full_trigger",
    "dba_sub_trigger_poison",
    "dba_full_trigger_eval",
    "setup_dba_attack",
    "evaluate_dba_asr",
]


# ---------------------------------------------------------------------
# Trigger definition
# ---------------------------------------------------------------------

NUM_SUB_TRIGGERS = 4
TRIGGER_VALUE = 1.0
IMAGE_HEIGHT = 32
IMAGE_WIDTH = 32

# Coordinates use (row_start, row_end, col_start, col_end).
# All end coordinates are exclusive.
DBA_SUB_TRIGGER_SPECS: tuple[tuple[int, int, int, int], ...] = (
    (0, 2, 0, 2),          # T1: top-left
    (0, 2, 28, 30),        # T2: top-right
    (28, 30, 0, 2),        # T3: bottom-left
    (28, 30, 28, 30),      # T4: bottom-right
)


def _validate_image_batch(data: torch.Tensor) -> None:
    """Validate that input images are a 4D NCHW tensor of size 32x32."""
    if not isinstance(data, torch.Tensor):
        raise TypeError("data must be a torch.Tensor")

    if data.ndim != 4:
        raise ValueError(
            f"Expected an NCHW tensor with 4 dimensions; got {tuple(data.shape)}"
        )

    if data.shape[-2:] != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError(
            f"Expected {IMAGE_HEIGHT}x{IMAGE_WIDTH} images; "
            f"got {tuple(data.shape[-2:])}"
        )


def _validate_poison_ratio(poison_ratio: float) -> None:
    if not 0.0 <= poison_ratio <= 1.0:
        raise ValueError("poison_ratio must be in the range [0, 1].")


def _apply_patch(
    data: torch.Tensor,
    coordinates: tuple[int, int, int, int],
    value: float,
) -> torch.Tensor:
    """Apply one patch and return a new tensor without modifying the input."""
    row_start, row_end, col_start, col_end = coordinates
    output = data.clone()
    output[:, :, row_start:row_end, col_start:col_end] = value
    return output


def apply_dba_sub_trigger(
    data: torch.Tensor,
    sub_trigger_id: int,
    value: float = TRIGGER_VALUE,
) -> torch.Tensor:
    """Apply one of the four DBA sub-triggers to an NCHW image batch."""
    _validate_image_batch(data)
