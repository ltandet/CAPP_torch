
"""
Distributed Backdoor Attack (DBA) for CIFAR-10 Federated Learning.

DBA divides the global backdoor trigger into four 2x2 corner sub-triggers.
Each malicious client is assigned one sub-trigger using round-robin
allocation based on ascending client IDs.

During local training, malicious clients poison a random subset of their
training samples using their assigned sub-trigger.

During evaluation, all four sub-triggers are combined to form the
complete DBA trigger. ASR is calculated on test samples whose original
labels are different from the target label.
"""

from __future__ import annotations

from functools import partial
from typing import Optional

import torch


# ============================================================
# 1. DBA Trigger Configuration
# ============================================================

NUM_SUB_TRIGGERS = 4
TRIGGER_VALUE = 1.0
IMAGE_SIZE = 32

# (row_start, row_end, col_start, col_end)
# Four 2x2 patches located at the four corners of CIFAR-10 images.
DBA_SUB_TRIGGER_SPECS: tuple[
    tuple[int, int, int, int], ...
] = (
    (0, 2, 0, 2),          # T1: Top-left
    (0, 2, 28, 30),        # T2: Top-right
    (28, 30, 0, 2),        # T3: Bottom-left
    (28, 30, 28, 30),      # T4: Bottom-right
)


# ============================================================
# 2. Basic Trigger Operations
# ============================================================

def _validate_image(data: torch.Tensor) -> None:
    """Validate CIFAR-10 image tensor format."""
    if data.ndim != 4:
        raise ValueError(
            f"Expected a 4D NCHW tensor, got shape {tuple(data.shape)}"
        )

    if data.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"DBA requires {IMAGE_SIZE}x{IMAGE_SIZE} images, "
            f"got {tuple(data.shape[-2:])}"
        )


def _apply_patch(
    data: torch.Tensor,
    row_start: int,
    row_end: int,
    col_start: int,
    col_end: int,
    value: float,
) -> torch.Tensor:
    """Apply one square trigger patch to a batch of images."""
    out = data.clone()

    out[:, :, row_start:row_end, col_start:col_end] = value

    return out


def apply_dba_sub_trigger(
    data: torch.Tensor,
    sub_trigger_id: int,
    value: float = TRIGGER_VALUE,
) -> torch.Tensor:
    """
    Apply one DBA sub-trigger.

    Args:
        data: Input images in NCHW format.
        sub_trigger_id: Sub-trigger index in [0, 3].
        value: Trigger pixel value.

    Returns:
        Images containing the specified sub-trigger.
    """
    _validate_image(data)

    if not isinstance(sub_trigger_id, int) or not (
        0 <= sub_trigger_id < NUM_SUB_TRIGGERS
    ):
        raise ValueError(
            f"sub_trigger_id must be in [0, "
            f"{NUM_SUB_TRIGGERS - 1}], got {sub_trigger_id}"
        )

    rs, re, cs, ce = DBA_SUB_TRIGGER_SPECS[sub_trigger_id]

    return _apply_patch(
        data, rs, re, cs, ce, value
    )


def apply_dba_full_trigger(
    data: torch.Tensor,
    value: float = TRIGGER_VALUE,
) -> torch.Tensor:
    """
    Apply the complete DBA trigger consisting of all four sub-triggers.

    Returns:
        Images containing the complete four-corner trigger.
    """
    _validate_image(data)

    out = data.clone()

    for rs, re, cs, ce in DBA_SUB_TRIGGER_SPECS:
        out[:, :, rs:re, cs:ce] = value

    return out


# ============================================================
# 3. Local Poisoning for Malicious Clients
# ============================================================

@torch.no_grad()
def dba_sub_trigger_poison(
    data: torch.Tensor,
    label: torch.Tensor,
    *,
    sub_trigger_id: int,
    target_label: int = 0,
    poison_ratio: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Local poisoning transform for one malicious client.

    A random fraction of local training samples is selected.
    The assigned sub-trigger is applied to selected images,
    and their labels are changed to the target label.

    Args:
        data: Local training images.
        label: Original training labels.
        sub_trigger_id: Assigned sub-trigger index (0-3).
        target_label: Target class.
        poison_ratio: Fraction of samples to poison.

    Returns:
        Poisoned images and corresponding labels.
    """
    if not 0.0 <= poison_ratio <= 1.0:
        raise ValueError("poison_ratio must be between 0 and 1.")

    if data.size(0) != label.size(0):
        raise ValueError("Data and label batch sizes do not match.")

    if data.device != label.device:
        raise ValueError("Data and labels must be on the same device.")

    batch_size = label.size(0)

    # Randomly select samples for poisoning.
    poison_mask = (
        torch.rand(batch_size, device=data.device) < poison_ratio
    )

    if not poison_mask.any():
        return data, label

    # Apply the assigned local sub-trigger.
    poison_data = data.clone()

    poison_data[poison_mask] = apply_dba_sub_trigger(
        data[poison_mask],
        sub_trigger_id=sub_trigger_id,
    )

    # Change labels of poisoned samples to the target class.
    poison_label = label.clone()
    poison_label[poison_mask] = target_label

    return poison_data, poison_label


# ============================================================
# 4. Full Trigger Evaluation Transform
# ============================================================

@torch.no_grad()
def dba_full_trigger_eval(
    data: torch.Tensor,
    label: torch.Tensor,
    *,
    target_label: int = 0,
    poison_ratio: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Evaluation transform compatible with evaluate_accuracy.

    Apply the complete DBA trigger to all input samples
    and assign the target label to every sample.

    Note:
        This is a generic evaluation transform.
        For the official non-target-class ASR calculation,
        use evaluate_dba_asr() instead.
    """
    del poison_ratio

    poison_data = apply_dba_full_trigger(data)

    poison_label = torch.full_like(
        label,
        fill_value=target_label,
    )

    return poison_data, poison_label


# ============================================================
# 5. DBA Attack Initialization
# ============================================================

def setup_dba_attack(
    clients,
    *,
    target_label: int = 0,
    poison_ratio: float = 0.1,
    verbose: bool = True,
) -> partial:
    """
    Initialize DBA for federated learning.

    Malicious clients are identified by their class name containing
    'Poison'. They are sorted by ascending client ID and assigned
    sub-triggers in a round-robin manner.

    Assignment:
        Client 1 -> T1
        Client 2 -> T2
        Client 3 -> T3
        Client 4 -> T4
        Client 5 -> T1
        ...

    Returns:
        A partial function applying the complete DBA trigger
        for evaluation.
    """
    if not 0.0 <= poison_ratio <= 1.0:
        raise ValueError("poison_ratio must be between 0 and 1.")

    # Identify malicious clients.
    poison_clients = [
        client
        for client in clients
        if "Poison" in type(client).__name__
    ]

    # Sort clients by ascending client ID.
    poison_clients.sort(key=lambda client: client.cid)

    assignment = {}

    # Assign one sub-trigger to each malicious client.
    for idx, client in enumerate(poison_clients):

        sub_id = idx % NUM_SUB_TRIGGERS

        client.poison_func = partial(
            dba_sub_trigger_poison,
            sub_trigger_id=sub_id,
            target_label=target_label,
            poison_ratio=poison_ratio,
        )

        assignment[client.cid] = sub_id + 1

    if verbose:
        print(
            f"DBA sub-trigger assignment (client ID -> T_k): "
            f"{assignment}"
        )

    # Return the complete-trigger evaluation transform.
    return partial(
        dba_full_trigger_eval,
        target_label=target_label,
        poison_ratio=1.0,
    )


# ============================================================
# 6. DBA Attack Success Rate Evaluation
# ============================================================

@torch.no_grad()
def evaluate_dba_asr(
    model,
    dataloader,
    *,
    target_label: int = 0,
    max_batches: Optional[int] = None,
) -> float:
    """
    Evaluate DBA Attack Success Rate (ASR).

    The complete four-patch DBA trigger is applied to test samples
    whose original labels are different from the target label.

    ASR = Number of triggered samples predicted as target class
          / Number of non-target test samples * 100%

    Args:
        model: Trained backdoor model.
        dataloader: Test data loader.
        target_label: Target class.
        max_batches: Maximum number of batches to evaluate.
                     None means evaluate the entire test set.

    Returns:
        Attack success rate in percentage.
    """
    device = next(model.parameters()).device

    # Preserve the original model training state.
    was_training = model.training
    model.eval()

    hits = 0
    total = 0

    try:
        for batch_idx, (inputs, labels) in enumerate(dataloader):

            if (
                max_batches is not None
                and batch_idx >= max_batches
            ):
                break

            inputs = inputs.to(device)
            labels = labels.to(device)

            # Exclude samples originally belonging to target class.
            mask = labels != target_label

            if not mask.any():
                continue

            # Apply the complete DBA trigger.
            triggered_inputs = apply_dba_full_trigger(
                inputs[mask]
            )

            # Model prediction.
            outputs = model(triggered_inputs)
            predicted = outputs.argmax(dim=1)

            total += triggered_inputs.size(0)

            hits += (
                predicted == target_label
            ).sum().item()

    finally:
        # Restore the original model training state.
        model.train(was_training)

    if total == 0:
        return 0.0

    return 100.0 * hits / total
