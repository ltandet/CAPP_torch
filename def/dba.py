"""
Distributed Backdoor Attack (DBA) for CIFAR-10 federated backdoor experiments.

Four 2x2 corner sub-triggers compose the global trigger T_DBA = T1 U T2 U T3 U T4.
Each malicious client poisons with one sub-trigger (round-robin over poison clients).
ASR is measured with the full trigger on test samples whose label != target_label.
"""
from __future__ import annotations

from functools import partial

import torch

NUM_SUB_TRIGGERS = 4
TRIGGER_VALUE = 1.0

# (row_start, row_end, col_start, col_end) on 32x32 images, 0-indexed.
# Paper coords (1-based rows/cols 1-2, 29-30) map to these slices.
DBA_SUB_TRIGGER_SPECS: tuple[tuple[int, int, int, int], ...] = (
    (0, 2, 0, 2),        # T1: top-left
    (0, 2, 28, 30),      # T2: top-right
    (28, 30, 0, 2),      # T3: bottom-left
    (28, 30, 28, 30),    # T4: bottom-right
)


def _apply_patch(data: torch.Tensor, row_start: int, row_end: int, col_start: int, col_end: int, value: float) -> torch.Tensor:
    out = data.clone()
    out[:, :, row_start:row_end, col_start:col_end] = value
    return out


def apply_dba_sub_trigger(data: torch.Tensor, sub_trigger_id: int, value: float = TRIGGER_VALUE) -> torch.Tensor:
    """Apply one DBA sub-trigger (sub_trigger_id in 0..3)."""
    if sub_trigger_id < 0 or sub_trigger_id >= NUM_SUB_TRIGGERS:
        raise ValueError(f"sub_trigger_id must be in [0, {NUM_SUB_TRIGGERS - 1}], got {sub_trigger_id}")
    rs, re, cs, ce = DBA_SUB_TRIGGER_SPECS[sub_trigger_id]
    return _apply_patch(data, rs, re, cs, ce, value)


def apply_dba_full_trigger(data: torch.Tensor, value: float = TRIGGER_VALUE) -> torch.Tensor:
    """Apply the complete DBA trigger (all four corner patches)."""
    out = data.clone()
    for rs, re, cs, ce in DBA_SUB_TRIGGER_SPECS:
        out[:, :, rs:re, cs:ce] = value
    return out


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
    Local poison transform for one malicious client:
      x' = x + T_m(k), y' = y_t on a random gamma=poison_ratio fraction.
    """
    batch_size = label.size(0)
    poison_mask = torch.rand(batch_size, device=label.device) <= poison_ratio
    if poison_mask.sum().item() == 0:
        return data, label

    poison_data = data.clone()
    poison_label = torch.full((batch_size,), target_label, device=label.device, dtype=label.dtype)
    poisoned = apply_dba_sub_trigger(data[poison_mask], sub_trigger_id)
    poison_data[poison_mask] = poisoned

    keep = ~poison_mask
    poison_data[keep] = data[keep]
    poison_label = poison_mask.float() * poison_label.float() + keep.float() * label.float()
    return poison_data, poison_label.to(label.dtype)


@torch.no_grad()
def dba_full_trigger_eval(
    data: torch.Tensor,
    label: torch.Tensor,
    *,
    target_label: int = 0,
    poison_ratio: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eval helper compatible with evaluate_accuracy (full trigger, all samples)."""
    del poison_ratio
    poison_data = apply_dba_full_trigger(data)
    poison_label = torch.full((label.size(0),), target_label, device=label.device, dtype=label.dtype)
    return poison_data, poison_label


def setup_dba_attack(
    clients,
    *,
    target_label: int = 0,
    poison_ratio: float = 0.1,
    verbose: bool = True,
) -> partial:
    """
    Assign round-robin sub-triggers to poison clients (sorted by cid after shuffle)
    and return an eval transform applying the full DBA trigger.
    """
    poison_clients = [c for c in clients if "Poison" in type(c).__name__]
    poison_clients.sort(key=lambda c: c.cid)
    assignment: dict[int, int] = {}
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
        print(f"DBA sub-trigger assignment (cid -> T_k): {assignment}")
    return partial(dba_full_trigger_eval, target_label=target_label, poison_ratio=1.0)


@torch.no_grad()
def evaluate_dba_asr(
    model,
    dataloader,
    *,
    target_label: int = 0,
    max_batches: int | None = None,
) -> float:
    """
    ASR with full DBA trigger, excluding test samples whose original label == target_label.
    """
    device = next(model.parameters()).device
    hits, total = 0, 0
    model.eval()
    for batch_idx, (inputs, labels) in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        inputs, labels = inputs.to(device), labels.to(device)
        mask = labels != target_label
        if mask.sum().item() == 0:
            continue
        x = apply_dba_full_trigger(inputs[mask])
        outputs = model(x)
        _, predicted = torch.max(outputs.data, 1)
        total += x.size(0)
        hits += (predicted == target_label).sum().item()
    return 100.0 * hits / max(total, 1)
