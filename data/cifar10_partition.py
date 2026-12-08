from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torchvision
import torchvision.transforms as transforms

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEF = os.path.join(os.path.dirname(_HERE), "def")
if _DEF not in sys.path:
    sys.path.insert(0, _DEF)

from def_client import dirichlet_split, split_train_val

ALPHAS = (0.1, 0.3, 0.5, 0.7, 1.0)


def default_data_root() -> str:
    return os.path.join(os.path.dirname(_HERE), "data_files", "cifar10")


def partition(data_root: str, num_clients: int, alpha: float, seed: int, download: bool):
    ds = torchvision.datasets.CIFAR10(
        data_root, train=True, download=download, transform=transforms.ToTensor()
    )
    labels = np.asarray(ds.targets, dtype=np.int64)
    indices = dirichlet_split(labels, int(num_clients), float(alpha), seed=int(seed))
    return labels, indices


def summarize(labels, indices) -> dict:
    sizes = [len(c) for c in indices]
    return {
        "n_train": int(len(labels)),
        "n_clients": int(len(indices)),
        "n_classes": int(len(np.unique(labels))),
        "size_min": int(min(sizes)),
        "size_max": int(max(sizes)),
        "size_mean": float(np.mean(sizes)),
        "empty_clients": int(sum(s == 0 for s in sizes)),
    }


def verify_partition(labels, indices, pairs) -> dict:
    n = int(len(labels))
    problems = []

    all_client = np.concatenate([np.asarray(i, dtype=np.int64) for i in indices]) \
        if indices else np.empty(0, dtype=np.int64)
    if all_client.size and (all_client.min() < 0 or all_client.max() >= n):
        problems.append(f"client indices outside [0, {n})")
    if np.unique(all_client).size != all_client.size:
        problems.append(f"{all_client.size - np.unique(all_client).size} duplicated samples across clients")
    if np.unique(all_client).size != n:
        problems.append(f"clients cover {np.unique(all_client).size} of {n} training samples")

    n_train = n_val = 0
    for cid, (train_idx, val_idx) in enumerate(pairs):
        train_idx = np.asarray(train_idx, dtype=np.int64)
        val_idx = np.asarray(val_idx, dtype=np.int64)
        own = np.asarray(indices[cid], dtype=np.int64)
        n_train += int(train_idx.size)
        n_val += int(val_idx.size)
        if np.intersect1d(train_idx, val_idx).size:
            problems.append(f"client {cid}: train and validation indices overlap")
        if np.unique(np.concatenate([train_idx, val_idx])).size != own.size:
            problems.append(f"client {cid}: train+val does not cover the client")
        if not np.isin(np.concatenate([train_idx, val_idx]), own).all():
            problems.append(f"client {cid}: split holds samples from another client")

    if problems:
        raise ValueError("partition check failed: " + "; ".join(problems))
    return {
        "n_train": int(n_train),
        "n_val_held_out": int(n_val),
        "n_samples": n,
        "covered_once": True,
        "train_val_disjoint": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-10 download, Dirichlet partition, split record.")
    parser.add_argument("--data_root", default=default_data_root())
    parser.add_argument("--num_clients", type=int, default=100)
    parser.add_argument("--dirichlet_alpha", type=float, default=0.1, help=f"Paper options: {ALPHAS}")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--download", action="store_true", help="Let torchvision fetch CIFAR-10 into --data_root.")
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.0,
        help="Per-client validation fraction. 0 reproduces the CAPP protocol (Section 5.1); "
        "0.15 gives the 85/15 split used to tune comparison-method learning rates.",
    )
    parser.add_argument("--save", default="", help="Write the partition record JSON. Omit for a dry run.")
    args = parser.parse_args()

    labels, indices = partition(
        args.data_root, args.num_clients, args.dirichlet_alpha, args.seed, args.download
    )
    pairs = split_train_val(indices, float(args.val_ratio), int(args.seed))

    info = summarize(labels, indices)
    info["dirichlet_alpha"] = float(args.dirichlet_alpha)
    info["seed"] = int(args.seed)
    info["val_ratio"] = float(args.val_ratio)
    check = verify_partition(labels, indices, pairs)
    info["n_train_used"] = check["n_train"]
    info["n_val_held_out"] = check["n_val_held_out"]
    info["partition_verified"] = True
    print(json.dumps(info, indent=2))
    print(
        "check: clients cover every training sample exactly once; "
        "train/val parts are disjoint; test split is a separate CIFAR-10 file."
    )

    if args.save:
        out = args.save if os.path.isabs(args.save) else os.path.join(_HERE, args.save)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        payload = {
            "meta": info,
            "client_indices": [idx.tolist() for idx in indices],
            "train_indices": [pair[0].tolist() for pair in pairs],
            "val_indices": [pair[1].tolist() for pair in pairs],
        }
        with open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
