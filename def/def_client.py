from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np


__all__ = [
    "dirichlet_split",
    "split_train_val",
    "client_class_counts",
    "global_class_counts",
    "class_coverage",
    "selection_objective",
    "greedy_select_k_clients_for_class_coverage",
]


def dirichlet_split(
    labels: Sequence[int],
    num_clients: int,
    alpha: float,
    rng: Optional[np.random.RandomState] = None,
    seed: Optional[int] = None,
) -> List[np.ndarray]:
    labels = np.asarray(labels).astype(np.int64, copy=False)
    num_clients = int(num_clients)
    alpha = float(alpha)

    if labels.ndim != 1:
        raise ValueError("labels must be a one-dimensional sequence")
    if num_clients < 1:
        raise ValueError(f"num_clients must be >= 1, got {num_clients}")
    if alpha <= 0.0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    if labels.size and num_clients > labels.size:
        raise ValueError(
            f"num_clients={num_clients} exceeds the number of samples ({labels.size})"
        )
    if seed is not None and rng is not None:
        raise ValueError("pass either rng or seed, not both")

    if seed is not None:
        rng = np.random.RandomState(int(seed))
    elif rng is None:
        rng = np.random

    concrete = np.full(num_clients, alpha, dtype=np.float64)
    shards: List[List[int]] = [[] for _ in range(num_clients)]

    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        n_c = int(idx.size)
        if n_c == 0:
            continue
        idx = idx[rng.permutation(n_c)]
        proportions = rng.dirichlet(concrete)
        allocation = rng.multinomial(n_c, proportions)

        start = 0
        for k in range(num_clients):
            take = int(allocation[k])
            if take > 0:
                shards[k].append(idx[start:start + take])
            start += take

    client_indices = [
        np.sort(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
        for parts in shards
    ]

    _ensure_non_empty(client_indices)
    return client_indices


def split_train_val(
    client_indices: Sequence[Sequence[int]],
    val_ratio: float = 0.0,
    seed: Optional[int] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    client_indices = [np.asarray(idx, dtype=np.int64) for idx in client_indices]
    val_ratio = float(val_ratio)

    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")
    if val_ratio == 0.0:
        return [(idx, np.empty(0, dtype=np.int64)) for idx in client_indices]

    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for cid, idx in enumerate(client_indices):
        n = int(idx.size)
        n_val = int(round(n * val_ratio))
        if n >= 2:
            n_val = min(max(n_val, 1), n - 1)
        else:
            n_val = 0
        if n_val == 0:
            pairs.append((np.sort(idx), np.empty(0, dtype=np.int64)))
            continue
        generator = (
            np.random.RandomState(int(seed) * 1009 + cid) if seed is not None else np.random
        )
        order = generator.permutation(n)
        val = np.sort(idx[order[:n_val]])
        train = np.sort(idx[order[n_val:]])
        pairs.append((train, val))
    return pairs


def _ensure_non_empty(client_indices: List[np.ndarray]) -> None:
    empty = [k for k, idx in enumerate(client_indices) if idx.size == 0]
    while empty:
        donor = max(range(len(client_indices)), key=lambda k: client_indices[k].size)
        if client_indices[donor].size <= 1:
            raise RuntimeError(
                "cannot give every client at least one sample; "
                "reduce num_clients or increase the dataset size"
            )
        receiver = empty.pop(0)
        moved = client_indices[donor][-1:]
        client_indices[donor] = client_indices[donor][:-1]
        client_indices[receiver] = moved


# Class-count summaries and coverage (Eq. 9 and Eq. 10)
def client_class_counts(
    client_indices: Sequence[Sequence[int]],
    labels: Sequence[int],
    num_classes: int,
) -> np.ndarray:
    labels = np.asarray(labels).astype(np.int64, copy=False)
    num_classes = int(num_classes)
    counts = np.zeros((len(client_indices), num_classes), dtype=np.int64)

    for k, idx in enumerate(client_indices):
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            continue
        local = labels[idx]
        valid = (local >= 0) & (local < num_classes)
        if not bool(valid.all()):
            raise ValueError(f"client {k} holds labels outside [0, {num_classes})")
        counts[k] = np.bincount(local, minlength=num_classes)
    return counts


def global_class_counts(labels: Sequence[int], num_classes: int) -> np.ndarray:
    labels = np.asarray(labels).astype(np.int64, copy=False)
    num_classes = int(num_classes)
    if labels.size and (labels.min() < 0 or labels.max() >= num_classes):
        raise ValueError(f"labels must lie in [0, {num_classes})")
    return np.bincount(labels, minlength=num_classes).astype(np.int64)


def class_coverage(
    counts: np.ndarray,
    selected: Sequence[int],
    available: Optional[np.ndarray] = None,
) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    if available is None:
        available = counts.sum(axis=0)
    available = np.asarray(available, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[1] != available.shape[0]:
        raise ValueError("counts must be (num_clients, num_classes) and match available")

    selected = [int(k) for k in selected]
    if not selected:
        return np.zeros(counts.shape[1], dtype=np.float64)

    covered = counts[selected].sum(axis=0)
    return covered / np.maximum(available, 1.0)


# Eq. 11: objective sum_c min(rho, r_c(S)).
def selection_objective(coverage: np.ndarray, rho: float) -> float:
    coverage = np.asarray(coverage, dtype=np.float64)
    return float(np.minimum(float(rho), coverage).sum())


# Coverage-aware greedy selection (Eq. 11 and Eq. 12)
def greedy_select_k_clients_for_class_coverage(
    client_indices: Sequence[Sequence[int]],
    train_labels: Sequence[int],
    k: int,
    min_frac: float = 0.05,
    num_classes: int = 10,
) -> Tuple[List[int], float, np.ndarray, np.ndarray]:
    k = int(k)
    rho = float(min_frac)
    num_classes = int(num_classes)

    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if rho <= 0.0:
        raise ValueError(f"min_frac (rho) must be > 0, got {rho}")
    if len(client_indices) < 1:
        raise ValueError("client_indices must not be empty")
    if k > len(client_indices):
        raise ValueError(f"k={k} cannot exceed the number of clients ({len(client_indices)})")

    counts = client_class_counts(client_indices, train_labels, num_classes)
    available = counts.sum(axis=0).astype(np.float64)
    denom = np.maximum(available, 1.0)

    covered = np.zeros(num_classes, dtype=np.float64)
    selected: List[int] = []

    while len(selected) < k:
        remaining = np.setdiff1d(np.arange(len(client_indices)), np.asarray(selected, dtype=np.int64))
        if remaining.size == 0:
            break

        candidate = np.minimum(rho, (covered[None, :] + counts[remaining]) / denom)
        current = np.minimum(rho, covered / denom)
        gains = (candidate - current).sum(axis=1)

        best = int(np.argmax(gains))
        if gains[best] <= 0.0:
            break

        chosen = int(remaining[best])
        selected.append(chosen)
        covered = covered + counts[chosen]

    selected.sort()
    coverage = covered / denom
    return selected, selection_objective(coverage, rho), coverage, counts
