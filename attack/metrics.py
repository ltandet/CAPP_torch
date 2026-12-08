from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch


__all__ = [
    "ASR_DENOMINATOR",
    "PRE_REPAIR_REFERENCES",
    "PreRepairReference",
    "attack_success_rate",
    "clean_accuracy",
    "defense_effectiveness",
    "reference_for",
]


ASR_DENOMINATOR = "non_target"


@dataclass(frozen=True)
class PreRepairReference:
    clean_acc: float
    asr: float
    source: str


PRE_REPAIR_REFERENCES: dict[tuple[str, str], PreRepairReference] = {
    ("cifar10", "fba"): PreRepairReference(
        clean_acc=79.11,
        asr=91.53,
        source="Table 5, row 'Contaminated FedAvg' (single-run pre-repair reference)",
    ),
    ("cifar10", "dba"): PreRepairReference(
        clean_acc=73.15,
        asr=97.22,
        source="Table 9, row 'DBA-contaminated'",
    ),
    ("cifar10", "badnets"): PreRepairReference(
        clean_acc=74.57,
        asr=97.02,
        source="Table 6, row 'BadNets-FL (initial)'",
    ),
    ("gtsrb", "fba"): PreRepairReference(
        clean_acc=96.40,
        asr=93.78,
        source="Section 5.3.2 text; Clean ACC follows from the stated 0.62-point drop",
    ),
    ("ciciot2023", "fba"): PreRepairReference(
        clean_acc=76.32,
        asr=99.99,
        source="Section 5.3.3 text",
    ),
}


def reference_for(dataset: str, attack: str) -> PreRepairReference:
    key = (str(dataset).lower(), str(attack).lower())
    try:
        return PRE_REPAIR_REFERENCES[key]
    except KeyError:
        known = ", ".join(f"{d}/{a}" for d, a in sorted(PRE_REPAIR_REFERENCES))
        raise KeyError(
            f"No pre-repair reference for dataset={dataset!r}, attack={attack!r}. "
            f"Known pairs: {known}. Pass the measured values explicitly instead."
        ) from None


def _as_1d(pred: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pred = torch.as_tensor(pred).reshape(-1)
    labels = torch.as_tensor(labels).reshape(-1)
    if pred.numel() != labels.numel():
        raise ValueError(
            f"predictions and labels must have the same length; got "
            f"{pred.numel()} and {labels.numel()}"
        )
    return pred, labels


# Eq. 28: hit count over triggered samples, target-class rows excluded.
def asr_counts(
    pred: torch.Tensor, labels: torch.Tensor, target_label: int
) -> tuple[int, int]:
    pred, labels = _as_1d(pred, labels)
    keep = labels != int(target_label)
    total = int(keep.sum().item())
    success = int(((pred == int(target_label)) & keep).sum().item())
    return success, total


# Eq. 28: ASR (%) over the test split.
def attack_success_rate(
    forward: Callable[[torch.Tensor], torch.Tensor],
    loader,
    trigger_fn: Callable[..., torch.Tensor],
    target_label: int,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> dict:
    success = total = 0
    for index, (inputs, labels) in enumerate(loader):
        if max_batches is not None and index >= int(max_batches):
            break
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        keep = labels != int(target_label)
        if not bool(keep.any()):
            continue
        triggered = trigger_fn(inputs[keep], labels[keep])
        with torch.no_grad():
            pred = forward(triggered).argmax(dim=1)
        batch_success, batch_total = asr_counts(pred, labels[keep], target_label)
        success += batch_success
        total += batch_total
    return {
        "asr": 100.0 * success / max(total, 1),
        "n_success": success,
        "n_trigger": total,
        "denominator": ASR_DENOMINATOR,
        "target_label": int(target_label),
    }


# Eq. 27: Clean ACC (%).
@torch.no_grad()
def clean_accuracy(
    forward: Callable[[torch.Tensor], torch.Tensor],
    loader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> dict:
    correct = total = 0
    for index, (inputs, labels) in enumerate(loader):
        if max_batches is not None and index >= int(max_batches):
            break
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        correct += int((forward(inputs).argmax(dim=1) == labels).sum().item())
        total += int(labels.size(0))
    return {
        "clean_acc": 100.0 * correct / max(total, 1),
        "n_correct": correct,
        "n_clean": total,
    }


# Eq. 29: DER, computed on fractions in [0, 1].
def defense_effectiveness(
    acc_before: float, asr_before: float, acc_after: float, asr_after: float
) -> float:
    d_acc = max(0.0, (float(acc_before) - float(acc_after)) / 100.0)
    d_asr = max(0.0, (float(asr_before) - float(asr_after)) / 100.0)
    return (1.0 + d_asr - d_acc) / 2.0
