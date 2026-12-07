"""Download CIFAR-10 if needed and partition the training set.

The split is def_client.dirichlet_split: one Dirichlet draw per class, then a
multinomial allocation, then a repair so no client is empty. numpy is seeded
before the split, which is the same order as train_snpd_plug_and_eval.main.
"""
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

from def_client import dirichlet_split  # noqa: E402

ALPHAS = (0.1, 0.3, 0.5, 0.7, 1.0)


def default_data_root() -> str:
    return os.path.join(os.path.dirname(_HERE), "data_files", "cifar10")


def partition(data_root: str, num_clients: int, alpha: float, seed: int, download: bool):
    ds = torchvision.datasets.CIFAR10(
        data_root, train=True, download=download, transform=transforms.ToTensor()
    )
    labels = np.asarray(ds.targets, dtype=np.int64)
    np.random.seed(int(seed))
    indices = dirichlet_split(labels, int(num_clients), float(alpha))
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


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-10 download and Dirichlet partition.")
    parser.add_argument("--data_root", default=default_data_root())
    parser.add_argument("--num_clients", type=int, default=100)
    parser.add_argument("--dirichlet_alpha", type=float, default=0.1, help=f"Paper options: {ALPHAS}")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--download", action="store_true", help="Let torchvision fetch CIFAR-10 into --data_root.")
    parser.add_argument("--save", default="", help="Write client index JSON. Omit for a dry run.")
    args = parser.parse_args()

    labels, indices = partition(
        args.data_root, args.num_clients, args.dirichlet_alpha, args.seed, args.download
    )
    info = summarize(labels, indices)
    info["dirichlet_alpha"] = float(args.dirichlet_alpha)
    info["seed"] = int(args.seed)
    print(json.dumps(info, indent=2))
    if args.save:
        out = args.save if os.path.isabs(args.save) else os.path.join(_HERE, args.save)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        payload = {"meta": info, "client_indices": indices}
        with open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
