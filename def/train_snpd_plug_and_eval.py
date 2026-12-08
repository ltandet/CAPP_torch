"""CAPP: coverage-aware plug-in purification for post-deployment federated repair.


Usage (from the repository root):

    python def/train_snpd_plug_and_eval.py \
        --config configs/cifar10_main.yaml \
        --poisoned_ckpt checkpoints/poisoned_resnet18.pth \
        --num_workers 0 \
        --device 0 \
        --run_tag main_r60_a0.1_s2024 \
        --fed_metrics_csv logs/main_r60_a0.1_s2024.csv \
        --save_combined checkpoints/main_r60_a0.1_s2024.pth

Command-line arguments override the values read from --config.
"""

from __future__ import annotations

import argparse
import copy
import csv
import os
import random
import sys

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _path in (_HERE, _ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from dba import evaluate_dba_asr
from def_client import dirichlet_split, greedy_select_k_clients_for_class_coverage
from load_config import apply_config_argv
from plug_optimizer import PLUG_OPTIMIZERS, build_plug_optimizer, describe_plug_optimizer
from resnet_cifar import resnet18 as build_resnet18
from s_npd import ResNetWithNPD, TPGD, train_epoch_snpd_joint
from trigger import grid_trigger_adder

NUM_CLASSES = 10

# Reference metrics of the contaminated CIFAR-10 FBA model before repair
# (Section 5.2). They are used only to report DER, never during optimization.
PRE_REPAIR_ACC = 79.11
PRE_REPAIR_ASR = 91.53

CSV_FIELDS = (
    "row_type",
    "run_tag",
    "random_seed",
    "dirichlet_alpha",
    "fed_rounds",
    "fed_local_epochs",
    "fed_plug_lr",
    "num_trusted_clients",
    "min_class_frac",
    "round",
    "selected_clients",
    "local_loss",
    "local_loss_acc",
    "local_loss_ra",
    "local_loss_bce",
    "local_loss_asr",
    "clean_acc",
    "asr",
    "der",
    "save_combined",
)


# ---------------------------------------------------------------------------
# Paths, seeding, checkpoint I/O
# ---------------------------------------------------------------------------

def _abs(path: str) -> str:
    """Resolve repository-relative paths without relying on the caller's cwd."""
    path = os.path.expanduser(str(path))
    return path if os.path.isabs(path) else os.path.join(_ROOT, path)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_state_dict(path: str, device: torch.device) -> dict:
    path = _abs(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    return state


def _build_backbone(state: dict):
    """Restore the frozen ResNet18 backbone from the released checkpoint."""
    backbone = build_resnet18(num_classes=NUM_CLASSES)
    own = backbone.state_dict()
    matched = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    missing = sorted(set(own) - set(matched))
    if missing:
        raise ValueError(
            "Checkpoint does not match the CIFAR-10 ResNet18 backbone; "
            f"missing or shape-mismatched entries: {missing[:5]}"
        )
    backbone.load_state_dict(matched, strict=True)
    return backbone


def _build_repair_model(state: dict, device: torch.device) -> ResNetWithNPD:
    """Attach the plug-in and freeze everything except the plug-in."""
    if any(str(k).startswith("base_model.") for k in state):
        raise ValueError(
            "--poisoned_ckpt must be the deployed backbone without a plug-in; "
            "got a combined (backbone + plug-in) state dict."
        )
    backbone = _build_backbone(state).to(device)
    model = ResNetWithNPD(backbone, num_classes=NUM_CLASSES, plug_position="layer4").to(device)
    model.freeze_backbone()
    return model


def _count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    plug = sum(p.numel() for p in model.plug_layer.parameters())
    return total, plug


# ---------------------------------------------------------------------------
# Data: partitioning and coverage-aware repair-client selection
# ---------------------------------------------------------------------------

def _client_loader(dataset, indices, batch_size: int, num_workers: int):
    return DataLoader(
        Subset(dataset, [int(i) for i in indices]),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def _select_repair_clients(args, client_indices, labels: np.ndarray) -> list[int]:
    """Eq. (11) under a client budget, solved by the greedy approximation."""
    if args.clean_client_select == "ilp_greedy_k":
        selected, _, _, _ = greedy_select_k_clients_for_class_coverage(
            client_indices,
            labels,
            k=int(args.num_trusted_clients),
            min_frac=float(args.min_class_frac),
            num_classes=NUM_CLASSES,
        )
    elif args.clean_client_select == "random_k":
        rng = np.random.RandomState(int(args.random_seed))
        picks = rng.choice(
            np.arange(int(args.num_clients)), size=int(args.num_trusted_clients), replace=False
        )
        selected = sorted(int(x) for x in picks.tolist())
    else:
        raise ValueError(f"Unsupported --clean_client_select {args.clean_client_select!r}")
    return [int(c) for c in selected]


def _coverage_report(client_indices, labels: np.ndarray, selected: list[int], num_clients: int) -> dict:
    """Per-class coverage r_c(S) of the selected set (Eq. 10)."""
    counts = np.zeros((num_clients, NUM_CLASSES), dtype=np.int64)
    for cid in range(num_clients):
        idx = np.asarray(client_indices[cid], dtype=np.int64)
        if idx.size:
            counts[cid] = np.bincount(labels[idx], minlength=NUM_CLASSES)
    available = counts.sum(axis=0)
    covered = counts[selected].sum(axis=0)
    ratio = covered / np.maximum(available, 1)
    return {
        "available": available.tolist(),
        "covered": covered.tolist(),
        "coverage": [round(float(r), 4) for r in ratio],
    }


# ---------------------------------------------------------------------------
# Server-side aggregation and evaluation
# ---------------------------------------------------------------------------

def _fedavg_plug(model, updates: list[tuple[int, np.ndarray]], mix: float) -> np.ndarray:
    """Sample-size-weighted FedAvg over plug-in weights (Eq. 20-21).

    ``mix`` interpolates between the pre-round global plug-in and the FedAvg
    result; the paper configuration uses ``mix = 1.0``.
    """
    weight = model.plug_layer.conv.weight
    before = weight.detach().cpu().numpy().astype(np.float64)
    total = float(sum(n for n, _ in updates))
    if total <= 0.0:
        raise RuntimeError("Aggregation received no local repair samples")
    averaged = np.zeros_like(before)
    for n, local in updates:
        averaged += (float(n) / total) * local
    m = float(np.clip(mix, 0.0, 1.0))
    aggregated = averaged if m >= 1.0 - 1e-12 else (1.0 - m) * before + m * averaged
    with torch.no_grad():
        weight.copy_(torch.from_numpy(aggregated).to(weight.dtype).view_as(weight))
    return aggregated


@torch.no_grad()
def _eval_clean_acc(model, loader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        correct += int((model(inputs).argmax(dim=1) == labels).sum().item())
        total += int(labels.size(0))
    return 100.0 * correct / max(total, 1)


@torch.no_grad()
def _eval_asr(model, loader, device: torch.device, args) -> float:
    """Attack success rate on triggered test inputs (Eq. 28)."""
    if args.asr_eval_attack == "dba":
        return float(evaluate_dba_asr(model, loader, target_label=int(args.ba_target_label)))
    model.eval()
    success = total = 0
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        triggered, _ = grid_trigger_adder(
            inputs,
            labels,
            target_label=int(args.ba_target_label),
            poison_ratio=1.0,
            position="left_top",
        )
        success += int((model(triggered).argmax(dim=1) == int(args.ba_target_label)).sum().item())
        total += int(labels.size(0))
    return 100.0 * success / max(total, 1)


def _defense_effectiveness(
    acc_before: float, asr_before: float, acc_after: float, asr_after: float
) -> float:
    """DER of Eq. (29), computed on fractions in [0, 1]."""
    d_acc = max(0.0, (acc_before - acc_after) / 100.0)
    d_asr = max(0.0, (asr_before - asr_after) / 100.0)
    return (1.0 + d_asr - d_acc) / 2.0


# ---------------------------------------------------------------------------
# Metrics log
# ---------------------------------------------------------------------------

def _csv_base(args) -> dict:
    return {
        "run_tag": args.run_tag,
        "random_seed": int(args.random_seed),
        "dirichlet_alpha": float(args.dirichlet_alpha),
        "fed_rounds": int(args.fed_rounds),
        "fed_local_epochs": int(args.fed_local_epochs),
        "fed_plug_lr": float(args.fed_plug_lr),
        "num_trusted_clients": int(args.num_trusted_clients),
        "min_class_frac": float(args.min_class_frac),
        "save_combined": args.save_combined,
    }


def _write_csv(path: str, row: dict) -> None:
    if not path:
        return
    path = _abs(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = (not os.path.isfile(path)) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


# ---------------------------------------------------------------------------
# Repair session
# ---------------------------------------------------------------------------

def _run_repair(args, model, device: torch.device) -> dict:
    transform = transforms.Compose([transforms.ToTensor()])
    train_set = torchvision.datasets.CIFAR10(
        _abs(args.data_root), train=True, download=True, transform=transform
    )
    labels = np.asarray(train_set.targets, dtype=np.int64)

    np.random.seed(int(args.random_seed))
    client_indices = dirichlet_split(labels, int(args.num_clients), float(args.dirichlet_alpha))
    selected = _select_repair_clients(args, client_indices, labels)
    coverage = _coverage_report(client_indices, labels, selected, int(args.num_clients))

    print(
        f"Partition: clients={args.num_clients} alpha={args.dirichlet_alpha} "
        f"seed={args.random_seed}"
    )
    print(
        f"Repair set S ({len(selected)} clients, selection={args.clean_client_select}, "
        f"min_class_frac={args.min_class_frac}): {selected}"
    )
    print(f"Class coverage r_c(S): {coverage['coverage']}")
    print(f"Available samples per class: {coverage['available']}")

    loaders = {
        cid: _client_loader(
            train_set, client_indices[cid], int(args.batch_size), int(args.num_workers)
        )
        for cid in selected
    }
    empty = [cid for cid in selected if len(loaders[cid].dataset) == 0]
    if empty:
        raise RuntimeError(f"Selected repair clients hold no samples: {empty}")

    # One local replica is reused across clients and rounds; its plug-in is
    # reloaded from the global model at the start of every client update.
    local_model = copy.deepcopy(model).to(device)
    local_model.freeze_backbone()
    attacker = TPGD(
        local_model,
        eps=float(args.tpgd_eps),
        eps_iter=float(args.tpgd_eps) * 0.2,
        steps=int(args.tpgd_steps),
        bounds=(0.0, 1.0),
        device=device,
    )
    loss_weights = (args.loss_w_acc, args.loss_w_ra, args.loss_w_bce, args.loss_w_asr)
    loss_scales = (1.0, 5.0, 5.0, float(args.asr_scale))
    plug_shape = model.plug_layer.conv.weight.shape

    for r in range(int(args.fed_rounds)):
        updates: list[tuple[int, object]] = []
        runnings: list[dict] = []
        for cid in selected:
            local_model.load_state_dict(model.state_dict(), strict=True)
            optimizer = build_plug_optimizer(
                local_model, args.plug_optimizer, float(args.fed_plug_lr)
            )
            if r == 0 and cid == selected[0]:
                info = describe_plug_optimizer(optimizer, local_model)
                print(
                    f"[plug-optimizer] {info['class']} lr={info['lr']} "
                    f"wd={info['weight_decay']} opt_params={info['n_opt_params']} "
                    f"trainable={info['n_trainable']} plug_only={info['plug_only']}"
                )
                if not info["plug_only"]:
                    raise RuntimeError("Only plug-in parameters may be trainable during repair")
            generator = None
            if args.snpd_adv_target_mode == "random_wrong":
                generator = torch.Generator()
                generator.manual_seed(int(args.random_seed) + r * 100003 + int(cid) * 1009)
            running = None
            for epoch in range(int(args.fed_local_epochs)):
                running = train_epoch_snpd_joint(
                    local_model,
                    loaders[cid],
                    optimizer,
                    attacker,
                    device,
                    epoch,
                    loss_weights=loss_weights,
                    loss_scales=loss_scales,
                    adv_target_mode=args.snpd_adv_target_mode,
                    adv_target_generator=generator,
                )
            runnings.append(running)
            local = local_model.plug_layer.conv.weight.detach().cpu().numpy().astype(np.float64)
            updates.append((len(loaders[cid].dataset), local.reshape(plug_shape)))

        global_plug = _fedavg_plug(model, updates, float(args.fedavg_plug_mix))
        mean = {
            key: float(np.mean([float(run[key]) for run in runnings]))
            for key in ("loss", "loss_acc", "loss_ra", "loss_bce", "loss_asr")
        }
        print(
            f"Round {r + 1}/{args.fed_rounds} | S={len(selected)} | "
            f"loss={mean['loss']:.4f} (acc={mean['loss_acc']:.4f} ra={mean['loss_ra']:.4f} "
            f"bce={mean['loss_bce']:.4f} asr={mean['loss_asr']:.4f}) | "
            f"|plug|_2={float(np.linalg.norm(global_plug.ravel())):.4f}"
        )
        _write_csv(
            args.fed_metrics_csv,
            {
                "row_type": "train",
                "round": r + 1,
                "selected_clients": " ".join(str(c) for c in selected),
                "local_loss": f"{mean['loss']:.6f}",
                "local_loss_acc": f"{mean['loss_acc']:.6f}",
                "local_loss_ra": f"{mean['loss_ra']:.6f}",
                "local_loss_bce": f"{mean['loss_bce']:.6f}",
                "local_loss_asr": f"{mean['loss_asr']:.6f}",
                **_csv_base(args),
            },
        )
    return {"selected": selected, "coverage": coverage}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CAPP: coverage-aware plug-in purification for post-deployment federated repair.",
    )
    p.add_argument("--config", type=str, default="", help="Optional YAML configuration file.")

    p.add_argument("--device", type=str, default="0", help="'cpu' or a CUDA device index.")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--data_root", type=str, default="data", help="Directory holding the CIFAR-10 files.")
    p.add_argument("--poisoned_ckpt", type=str, default="checkpoints/poisoned_resnet18.pth")

    p.add_argument(
        "--defense_mode", type=str, default="snpd_fed_evolution", choices=("snpd_fed_evolution",)
    )

    # Federated repair budget (Table 3).
    p.add_argument("--fed_rounds", type=int, default=60)
    p.add_argument("--fed_local_epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--fed_plug_lr", type=float, default=0.025)
    p.add_argument("--plug_optimizer", type=str, default="sgd", choices=PLUG_OPTIMIZERS)
    p.add_argument("--fed_agg", type=str, default="fedavg", choices=("fedavg",))
    p.add_argument("--fedavg_plug_mix", type=float, default=1.0)

    # Partition and coverage-aware selection.
    p.add_argument("--num_clients", type=int, default=100)
    p.add_argument("--dirichlet_alpha", type=float, default=0.1)
    p.add_argument("--random_seed", type=int, default=2024)
    p.add_argument("--num_trusted_clients", type=int, default=10, help="Repair-client budget Ks.")
    p.add_argument("--min_class_frac", type=float, default=0.05, help="Coverage threshold rho.")
    p.add_argument(
        "--clean_client_select",
        type=str,
        default="ilp_greedy_k",
        choices=("ilp_greedy_k", "random_k"),
    )

    # Proxy-guided purification (Eq. 13-19).
    p.add_argument(
        "--snpd_adv_target_mode", type=str, default="npd", choices=("npd", "random_wrong")
    )
    p.add_argument("--tpgd_eps", type=float, default=8 / 255)
    p.add_argument("--tpgd_steps", type=int, default=10)
    p.add_argument("--loss_w_acc", type=float, default=1.0)
    p.add_argument("--loss_w_ra", type=float, default=0.5)
    p.add_argument("--loss_w_bce", type=float, default=0.5)
    p.add_argument("--loss_w_asr", type=float, default=1.0)
    p.add_argument("--asr_scale", type=float, default=10.0)

    # Evaluation and output.
    p.add_argument("--ba_target_label", type=int, default=0)
    p.add_argument("--asr_eval_attack", type=str, default="grid", choices=("grid", "dba"))
    p.add_argument(
        "--fed_eval_test_interval",
        type=int,
        default=0,
        help="Must stay 0: the test split is evaluated once, after the last round.",
    )
    p.add_argument(
        "--pre_repair_acc", type=float, default=PRE_REPAIR_ACC, help="Reference Clean ACC for DER."
    )
    p.add_argument(
        "--pre_repair_asr", type=float, default=PRE_REPAIR_ASR, help="Reference ASR for DER."
    )
    p.add_argument("--run_tag", type=str, default="")
    p.add_argument("--fed_metrics_csv", type=str, default="")
    p.add_argument("--save_combined", type=str, default="")
    return p.parse_args(argv)


def main() -> None:
    argv = apply_config_argv(sys.argv[:])
    args = parse_args(argv[1:])
    if int(args.fed_eval_test_interval) != 0:
        raise ValueError(
            "--fed_eval_test_interval must be 0: repair rounds are fixed by --fed_rounds and the "
            "test split is evaluated once, on the final plug-in."
        )
    if not 0.0 <= float(args.fedavg_plug_mix) <= 1.0:
        raise ValueError("--fedavg_plug_mix must be in [0, 1]")

    device = (
        torch.device("cpu")
        if str(args.device) == "cpu"
        else torch.device(f"cuda:{args.device}")
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but no GPU is available; pass --device cpu.")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    _set_seed(int(args.random_seed))

    state = _load_state_dict(args.poisoned_ckpt, device)
    model = _build_repair_model(state, device)
    total, plug = _count_params(model)
    print(f"Deployed model: {args.poisoned_ckpt}")
    print(f"Parameters: total={total} plug-in={plug} ratio={100.0 * plug / total:.2f}%")

    session = _run_repair(args, model, device)

    # The test split is constructed only now, after the last aggregation round.
    transform = transforms.Compose([transforms.ToTensor()])
    test_set = torchvision.datasets.CIFAR10(
        _abs(args.data_root), train=False, download=True, transform=transform
    )
    test_loader = DataLoader(
        test_set,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
    )
    clean = _eval_clean_acc(model, test_loader, device)
    asr = _eval_asr(model, test_loader, device, args)
    der = _defense_effectiveness(
        float(args.pre_repair_acc), float(args.pre_repair_asr), clean, asr
    )

    print(f"Repair set S: {session['selected']}")
    print(f"Final plug-in omega_R ({args.fed_rounds} rounds, E={args.fed_local_epochs})")
    print(f"Clean ACC: {clean:.4f}%")
    print(f"ASR (target={args.ba_target_label}, eval={args.asr_eval_attack}): {asr:.4f}%")
    print(
        f"DER: {der:.4f} (reference Clean ACC={float(args.pre_repair_acc):.2f}, "
        f"ASR={float(args.pre_repair_asr):.2f})"
    )

    _write_csv(
        args.fed_metrics_csv,
        {
            "row_type": "final",
            "round": int(args.fed_rounds),
            "selected_clients": " ".join(str(c) for c in session["selected"]),
            "clean_acc": f"{clean:.4f}",
            "asr": f"{asr:.4f}",
            "der": f"{der:.4f}",
            **_csv_base(args),
        },
    )

    if args.save_combined:
        out = _abs(args.save_combined)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        torch.save(model.state_dict(), out)
        print(f"Combined model saved to: {args.save_combined}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
