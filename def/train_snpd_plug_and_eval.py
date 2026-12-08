from __future__ import annotations

import argparse
import copy
import csv
import json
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

from attack.dba import apply_dba_full_trigger
from attack.metrics import (
    ASR_DENOMINATOR,
    attack_success_rate,
    clean_accuracy,
    defense_effectiveness,
    reference_for,
)
from attack.resnet_cifar import resnet18 as build_resnet18
from attack.trigger import Autoencoder, badnets_trigger, grid_trigger_adder, make_fba_trigger
from def_client import (
    class_coverage,
    client_class_counts,
    dirichlet_split,
    greedy_select_k_clients_for_class_coverage,
    split_train_val,
)
from load_config import apply_config_argv
from plug_optimizer import PLUG_OPTIMIZERS, build_plug_optimizer, describe_plug_optimizer
from s_npd import LOSS_KEYS, ResNetWithNPD, TPGD, train_epoch_snpd_joint

NUM_CLASSES = 10
DATASET = "cifar10"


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
    "val_ratio",
    "round",
    "selected_clients",
    "local_loss",
    "local_loss_clean",
    "local_loss_cons",
    "local_loss_err",
    "local_loss_proxy",
    "clean_acc",
    "asr",
    "der",
    "save_combined",
)


def _abs(path: str) -> str:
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


def _client_loader(dataset, indices, batch_size: int, num_workers: int):
    return DataLoader(
        Subset(dataset, [int(i) for i in indices]),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def _load_split_indices(path: str) -> dict:
    resolved = _abs(path)
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"Split index file not found: {resolved}")
    with open(resolved, encoding="utf-8") as f:
        payload = json.load(f)
    if "client_indices" not in payload:
        raise ValueError(f"{path} is not a partition record: missing 'client_indices'.")

    def _arrays(values):
        if values is None:
            return None
        return [np.asarray(entry, dtype=np.int64) for entry in values]

    return {
        "meta": payload.get("meta") or {},
        "client_indices": _arrays(payload["client_indices"]),
        "train_indices": _arrays(payload.get("train_indices")),
        "val_indices": _arrays(payload.get("val_indices")),
    }


def _resolve_partition(args, labels: np.ndarray):
    num_clients = int(args.num_clients)

    if args.split_indices:
        record = _load_split_indices(args.split_indices)
        client_indices = record["client_indices"]
        if len(client_indices) != num_clients:
            raise ValueError(
                f"--split_indices holds {len(client_indices)} clients but "
                f"--num_clients is {num_clients}."
            )
        total = int(sum(int(idx.size) for idx in client_indices))
        if total != int(labels.size):
            raise ValueError(
                f"--split_indices covers {total} samples but the dataset has {labels.size}; "
                "the index file and the training split disagree."
            )
        train_parts, val_parts = record["train_indices"], record["val_indices"]
        if train_parts is None:
            pairs = split_train_val(client_indices, float(args.val_ratio), int(args.random_seed))
            train_parts = [pair[0] for pair in pairs]
            val_parts = [pair[1] for pair in pairs]
        source = args.split_indices
    else:
        client_indices = dirichlet_split(
            labels,
            num_clients,
            float(args.dirichlet_alpha),
            seed=int(args.random_seed),
        )
        pairs = split_train_val(client_indices, float(args.val_ratio), int(args.random_seed))
        train_parts = [pair[0] for pair in pairs]
        val_parts = [pair[1] for pair in pairs]
        source = f"dirichlet(alpha={args.dirichlet_alpha}, seed={args.random_seed})"

    return client_indices, train_parts, val_parts, source


def _verify_split(client_indices, train_parts, val_parts) -> None:
    for cid, (own, tr, va) in enumerate(zip(client_indices, train_parts, val_parts)):
        own = np.asarray(own, dtype=np.int64)
        tr = np.asarray(tr, dtype=np.int64)
        va = np.asarray(va, dtype=np.int64)
        if tr.size == 0:
            continue
        if va.size and np.intersect1d(tr, va).size:
            raise RuntimeError(f"client {cid}: training and validation indices overlap")
        if np.unique(np.concatenate([tr, va])).size != own.size:
            raise RuntimeError(
                f"client {cid}: train+val covers {np.unique(np.concatenate([tr, va])).size} "
                f"of {own.size} samples, so the split is not exact"
            )


def _select_repair_clients(args, client_indices, labels: np.ndarray) -> list[int]:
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


def _coverage_report(client_indices, labels: np.ndarray, selected: list[int]) -> dict:
    counts = client_class_counts(client_indices, labels, NUM_CLASSES)
    available = counts.sum(axis=0)
    covered = counts[list(selected)].sum(axis=0) if selected else np.zeros(NUM_CLASSES, dtype=np.int64)
    ratio = class_coverage(counts, selected, available)
    return {
        "available": available.tolist(),
        "covered": covered.tolist(),
        "coverage": [round(float(r), 4) for r in ratio],
    }


# Eq. 20-21: sample-size-weighted average of the plug-in weights.
def _fedavg_plug(model, updates: list[tuple[int, np.ndarray]], mix: float) -> np.ndarray:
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
def _build_final_triggers(model, device: torch.device, args):
    ae = None
    fba_note = "FBA: PGD component only (4/255 budget and step, 1 iteration)"
    if str(args.asr_fba_ae_ckpt).strip():
        ae = Autoencoder()
        state = _load_state_dict(args.asr_fba_ae_ckpt, device)
        ae.load_state_dict(state, strict=True)
        ae.to(device).eval()
        for param in ae.parameters():
            param.requires_grad_(False)
        fba_note = "FBA: PGD component plus 4/255 * tanh(generator)"
    triggers = {
        "fba": (
            make_fba_trigger(model, ae, eps=4.0 / 255.0, alpha=4.0 / 255.0, steps=1),
            fba_note,
        ),
        "dba": (
            lambda images, labels=None: apply_dba_full_trigger(images),
            "DBA: complete trigger, four 2x2 patches value 1.0",
        ),
        "badnets": (
            lambda images, labels=None: badnets_trigger(images, size=4, position="bottom_right"),
            "BadNets: 4x4 patch value 1.0 at bottom-right",
        ),
        "grid": (
            lambda images, labels=None: grid_trigger_adder(
                images,
                torch.zeros(images.size(0), dtype=torch.long, device=images.device),
                target_label=int(args.ba_target_label),
                poison_ratio=1.0,
                position="left_top",
                trigger_size=3,
            )[0],
            "legacy fixed 3x3 top-left patch value 1.0",
        ),
    }
    return triggers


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
        "val_ratio": float(args.val_ratio),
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


def _run_repair(args, model, device: torch.device) -> dict:
    transform = transforms.Compose([transforms.ToTensor()])
    train_set = torchvision.datasets.CIFAR10(
        _abs(args.data_root), train=True, download=True, transform=transform
    )
    labels = np.asarray(train_set.targets, dtype=np.int64)

    client_indices, train_parts, val_parts, partition_source = _resolve_partition(args, labels)
    _verify_split(client_indices, train_parts, val_parts)
    # the class counts n_{k,c} of Eq. 9, and the test split does not exist yet.
    selected = _select_repair_clients(args, train_parts, labels)
    coverage = _coverage_report(train_parts, labels, selected)

    print(
        f"Partition: clients={args.num_clients} alpha={args.dirichlet_alpha} "
        f"seed={args.random_seed} source={partition_source}"
    )
    print(
        f"Repair set S ({len(selected)} clients, selection={args.clean_client_select}, "
        f"budget Ks={args.num_trusted_clients}, rho={args.min_class_frac}): {selected}"
    )
    print(f"Class coverage r_c(S): {coverage['coverage']}")
    print(f"Available samples per class: {coverage['available']}")

    n_train = int(sum(int(idx.size) for idx in train_parts))
    n_val = int(sum(int(idx.size) for idx in val_parts))
    print(
        f"Local data: train={n_train} val={n_val} "
        f"(val_ratio={float(args.val_ratio):.2f}; §5.1 keeps 0 for CAPP, 0.15 only for LR tuning)"
    )

    loaders = {
        cid: _client_loader(
            train_set, train_parts[cid], int(args.batch_size), int(args.num_workers)
        )
        for cid in selected
    }
    empty = [cid for cid in selected if len(loaders[cid].dataset) == 0]
    if empty:
        raise RuntimeError(f"Selected repair clients hold no samples: {empty}")

    for cid, loader in loaders.items():
        source = loader.dataset.dataset if isinstance(loader.dataset, Subset) else None
        if source is not train_set:
            raise RuntimeError(
                f"client {cid}: loader is not backed by the training split; "
                "perturbations must not be generated from held-out data"
            )

    local_model = copy.deepcopy(model).to(device)
    local_model.freeze_backbone()
    attacker = TPGD(
        local_model,
        eps=float(args.tpgd_eps),
        # Eq. 14: alpha_p = eps / 4 (2/255 for images, 0.0875 for CICIoT2023).
        eps_iter=float(args.tpgd_eps) / 4.0,
        steps=int(args.tpgd_steps),
        bounds=(0.0, 1.0),
        device=device,
    )
    loss_weights = (
        args.loss_w_clean,
        args.loss_w_cons,
        args.loss_w_err,
        args.loss_w_proxy,
    )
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
                    adv_target_mode=args.snpd_adv_target_mode,
                    adv_target_generator=generator,
                )
            runnings.append(running)
            local = local_model.plug_layer.conv.weight.detach().cpu().numpy().astype(np.float64)
            updates.append((len(loaders[cid].dataset), local.reshape(plug_shape)))

        global_plug = _fedavg_plug(model, updates, float(args.fedavg_plug_mix))
        mean = {
            key: float(np.mean([float(run[key]) for run in runnings]))
            for key in LOSS_KEYS
        }
        print(
            f"Round {r + 1}/{args.fed_rounds} | S={len(selected)} | "
            f"loss={mean['loss']:.4f} (L_clean={mean['loss_clean']:.4f} "
            f"L_cons={mean['loss_cons']:.4f} L_err={mean['loss_err']:.4f} "
            f"L_proxy={mean['loss_proxy']:.4f}) | "
            f"|plug|_2={float(np.linalg.norm(global_plug.ravel())):.4f}"
        )
        _write_csv(
            args.fed_metrics_csv,
            {
                "row_type": "train",
                "round": r + 1,
                "selected_clients": " ".join(str(c) for c in selected),
                "local_loss": f"{mean['loss']:.6f}",
                "local_loss_clean": f"{mean['loss_clean']:.6f}",
                "local_loss_cons": f"{mean['loss_cons']:.6f}",
                "local_loss_err": f"{mean['loss_err']:.6f}",
                "local_loss_proxy": f"{mean['loss_proxy']:.6f}",
                **_csv_base(args),
            },
        )
    return {"selected": selected, "coverage": coverage}


def build_parser() -> argparse.ArgumentParser:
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

    p.add_argument("--fed_rounds", type=int, default=60)
    p.add_argument("--fed_local_epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--fed_plug_lr", type=float, default=0.025)
    p.add_argument("--plug_optimizer", type=str, default="sgd", choices=PLUG_OPTIMIZERS)
    p.add_argument("--fed_agg", type=str, default="fedavg", choices=("fedavg",))
    p.add_argument("--fedavg_plug_mix", type=float, default=1.0)

    p.add_argument(
        "--split_indices",
        type=str,
        default="",
        help="Partition record written by data/cifar10_partition.py --save; "
        "when given it replaces the Dirichlet re-draw and pins the exact indices.",
    )
    p.add_argument(
        "--val_ratio",
        type=float,
        default=0.0,
        help="Per-client validation fraction. 0 reproduces the CAPP protocol (Section 5.1 "
        "uses the full local repair data); 0.15 gives the 85/15 split used to tune the "
        "learning rate of comparison methods.",
    )
    p.add_argument("--num_clients", type=int, default=100)
    p.add_argument("--dirichlet_alpha", type=float, default=0.1)
    p.add_argument("--random_seed", type=int, default=2024)
    p.add_argument(
        "--num_trusted_clients",
        type=int,
        default=10,
        help="Repair-client budget Ks. Eq. (11) may stop earlier, so |S| can be smaller.",
    )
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
    # Eq. 15 weights (lambda_1, lambda_2, lambda_3, lambda_4).
    p.add_argument("--loss_w_clean", type=float, default=1.0)
    p.add_argument("--loss_w_cons", type=float, default=0.5)
    p.add_argument("--loss_w_err", type=float, default=0.5)
    p.add_argument("--loss_w_proxy", type=float, default=1.0)

    p.add_argument("--ba_target_label", type=int, default=0)
    p.add_argument(
        "--asr_eval_attack",
        type=str,
        default="fba",
        choices=("fba", "dba", "badnets", "grid"),
        help="Trigger used for the final ASR: the evaluated attack, or the legacy 3x3 grid.",
    )
    p.add_argument(
        "--asr_fba_ae_ckpt",
        type=str,
        default="",
        help="Trigger generator for the FBA term; without it the PGD component alone is measured.",
    )
    p.add_argument(
        "--fed_eval_test_interval",
        type=int,
        default=0,
        help="Must stay 0: the test split is evaluated once, after the last round.",
    )
    p.add_argument(
        "--pre_repair_clean_acc",
        type=float,
        default=None,
        help="Reference Clean ACC for DER; default is the value of the evaluated attack.",
    )
    p.add_argument(
        "--pre_repair_asr",
        type=float,
        default=None,
        help="Reference ASR for DER; default is the value of the evaluated attack.",
    )
    p.add_argument("--run_tag", type=str, default="")
    p.add_argument("--fed_metrics_csv", type=str, default="")
    p.add_argument("--save_combined", type=str, default="")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main() -> None:
    parser = build_parser()
    argv = apply_config_argv(sys.argv[:], known={action.dest for action in parser._actions})
    args = parser.parse_args(argv[1:])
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
    triggers = _build_final_triggers(model, device, args)
    trigger_fn, trigger_note = triggers[str(args.asr_eval_attack)]
    model.eval()
    clean = clean_accuracy(model, test_loader, device)["clean_acc"]
    asr = attack_success_rate(
        model,
        test_loader,
        trigger_fn,
        target_label=int(args.ba_target_label),
        device=device,
    )["asr"]

    reference = reference_for(DATASET, str(args.asr_eval_attack))
    acc_before = (
        float(args.pre_repair_clean_acc)
        if args.pre_repair_clean_acc is not None
        else reference.clean_acc
    )
    asr_before = (
        float(args.pre_repair_asr) if args.pre_repair_asr is not None else reference.asr
    )
    der = defense_effectiveness(acc_before, asr_before, clean, asr)

    print(f"Repair set S: {session['selected']}")
    print(f"Final plug-in omega_R ({args.fed_rounds} rounds, E={args.fed_local_epochs})")
    print(f"Clean ACC: {clean:.4f}%")
    print(f"ASR (target={args.ba_target_label}, {trigger_note}): {asr:.4f}%")
    print(f"ASR denominator: {ASR_DENOMINATOR} (target-class test samples excluded)")
    print(
        f"DER: {der:.4f} (reference Clean ACC={acc_before:.2f}, ASR={asr_before:.2f}; "
        f"{reference.source})"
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
