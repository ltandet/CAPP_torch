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



NUM_SUB_TRIGGERS = 4
TRIGGER_VALUE = 1.0
IMAGE_HEIGHT = 32
IMAGE_WIDTH = 32

DBA_SUB_TRIGGER_SPECS: tuple[tuple[int, int, int, int], ...] = (
    (0, 2, 0, 2),
    (0, 2, 28, 30),
    (28, 30, 0, 2),
    (28, 30, 28, 30),
)


def _validate_image_batch(data: torch.Tensor) -> None:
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
    row_start, row_end, col_start, col_end = coordinates
    output = data.clone()
    output[:, :, row_start:row_end, col_start:col_end] = value
    return output


def apply_dba_sub_trigger(
    data: torch.Tensor,
    sub_trigger_id: int,
    value: float = TRIGGER_VALUE,
) -> torch.Tensor:
    _validate_image_batch(data)
    if not 0 <= int(sub_trigger_id) < NUM_SUB_TRIGGERS:
        raise ValueError(
            f"sub_trigger_id must be in [0, {NUM_SUB_TRIGGERS - 1}], "
            f"got {sub_trigger_id}"
        )
    return _apply_patch(data, DBA_SUB_TRIGGER_SPECS[int(sub_trigger_id)], value)


def apply_dba_full_trigger(data: torch.Tensor, value: float = TRIGGER_VALUE) -> torch.Tensor:
    _validate_image_batch(data)
    output = data.clone()
    for coordinates in DBA_SUB_TRIGGER_SPECS:
        row_start, row_end, col_start, col_end = coordinates
        output[:, :, row_start:row_end, col_start:col_end] = value
    return output


def sub_trigger_assignment(client_ids: Sequence[int]) -> dict[int, int]:
    ordered = sorted(int(cid) for cid in client_ids)
    return {cid: index % NUM_SUB_TRIGGERS for index, cid in enumerate(ordered)}


@torch.no_grad()
def dba_sub_trigger_poison(
    data: torch.Tensor,
    label: torch.Tensor,
    *,
    sub_trigger_id: int,
    target_label: int = 0,
    poison_ratio: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_image_batch(data)
    _validate_poison_ratio(float(poison_ratio))
    if data.shape[0] != label.shape[0]:
        raise ValueError("data and label must share the same batch size.")

    if float(poison_ratio) <= 0.0:
        return data, label

    mask = torch.rand(label.shape[0], device=label.device) <= float(poison_ratio)
    if not bool(mask.any()):
        return data, label

    poison_data = data.clone()
    poison_data[mask] = apply_dba_sub_trigger(data[mask], sub_trigger_id)

    target = torch.as_tensor(int(target_label), dtype=label.dtype, device=label.device)
    return poison_data, torch.where(mask, target, label)


@torch.no_grad()
def dba_full_trigger_eval(
    data: torch.Tensor,
    label: torch.Tensor,
    *,
    target_label: int = 0,
    poison_ratio: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_image_batch(data)
    _validate_poison_ratio(float(poison_ratio))
    trigger = apply_dba_full_trigger(data)
    return trigger, torch.full_like(label, int(target_label))


def setup_dba_attack(
    clients: Sequence[object],
    *,
    target_label: int = 0,
    poison_ratio: float = 0.1,
    verbose: bool = True,
) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    malicious = [client for client in clients if "Poison" in type(client).__name__]
    assignment = sub_trigger_assignment([int(client.cid) for client in malicious])
    for client in malicious:
        client.poison_func = partial(
            dba_sub_trigger_poison,
            sub_trigger_id=assignment[int(client.cid)],
            target_label=target_label,
            poison_ratio=poison_ratio,
        )
    if verbose:
        print(
            "DBA sub-trigger assignment (cid -> T_k): "
            f"{ {cid: sub + 1 for cid, sub in assignment.items()} }"
        )
    return partial(dba_full_trigger_eval, target_label=target_label, poison_ratio=1.0)


def evaluate_dba_asr(
    model: torch.nn.Module,
    dataloader,
    *,
    target_label: int = 0,
    max_batches: Optional[int] = None,
) -> float:
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    from attack.metrics import attack_success_rate

    model.eval()
    result = attack_success_rate(
        model,
        dataloader,
        lambda images, labels=None: apply_dba_full_trigger(images),
        target_label=int(target_label),
        device=device,
        max_batches=max_batches,
    )
    return float(result["asr"])
