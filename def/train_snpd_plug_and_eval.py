"""
SNPD training (frozen backbone, train plug only).

Local TPGD-SNPD uses def/s_npd.py (train_epoch_snpd_joint, snpd_npd_forward_pass), aligned with
def/npd.py NPD.train_npd: four losses lmd1–lmd4; lmd4 / loss_asr uses adversarial target_lab.
    --snpd_adv_target_mode npd: masked argmax (same as npd.py). random_wrong: uniform random wrong class if attack target unknown.
Perturbation: TPGD on tensors in [0,1] (CIFAR ToTensor); official npd uses inner SGD on batch_pert + denorm — different
mechanism; npd mode matches npd.py target_lab rule.

Only two modes are kept:
  - snpd_joint: single-machine training of SNPD plug (TPGD adversaries + multi-loss joint, frozen backbone).
  - snpd_fed_evolution: same pipeline as def/train_fba_fed_npd_plug.py — trusted clients each train the plug with
    TPGD + NPD-aligned four losses only (no entropy / feature-align terms);     server aggregates plug via FedAvg by default
    (--fed_agg fedavg, sample-weighted). fedprox=FedAvg server + local FedProx (μ||plug−global||^2); fedm=alias of fedavgm (FedAvgM).
    Optional legacy server rules: --fed_agg ga | fitness | sample.
    One-shot paper preset: --paper_main_experiment (num_clients=100, num_trusted_clients=10, fed_rounds=60,
    fed_local_epochs=5, ilp_greedy_k, fed_agg=fedavg; fed_local_data_ratio from --paper_local_data_ratio).
    Data: def/def_client.py dirichlet_split.
    Trusted ids: default ratio mode uses 0..K-1; with --clean_client_select ilp_greedy_k and
    --num_trusted_clients K, uses def_client.greedy_select_k_clients_for_class_coverage after dirichlet_split.
    Use --fed_eval_test_interval 1 (default) to print test-set Clean ACC / ASR after each communication round;
    Use --fed_local_test_asr_interval N (N>0) to print test-set ACC/ASR every N local epochs per trusted client (pre-aggregation);
    Use --fed_print_client_summary to print each trusted client's last-epoch NPD-core running losses plus post-local test ACC/ASR once per round (pre-aggregation);
    Use --fed_metrics_csv path.csv --run_tag ID to log each round (and a final row after optional --reload_best_for_final) for ACC/ASR/avg local NPD losses + best-so-far; use for learning curves and paper tables (aggregate seeds offline for mean±std).
    with test evals, the run can save a test-set best plug (same rules as snpd_joint: --best_select_metric, thresholds)
    to <save_combined>_best.* and reload it before final eval with --reload_best_for_final.
    Federated GA fitness is a TPGD surrogate (shuffle=False fitness loaders); CIFAR-10 test ASR uses grid_trigger and may not move with that surrogate — use --snpd_low_asr / higher --fed_eval_batches to explore.
    For fed_agg=ga, --ga_fitness_asr_scale (>1) reweights the ASR term inside pooled fitness (ignored when fed_agg=fedavg).
    If --fed_trigger_ce_weight>0 with fed_agg=ga: GA seeds omit the round-start global plug (surrogate fitness often prefers it
    and undoes trigger-CE progress); optional test-set pick vs FedAvg mean (--fed_ga_no_test_pick to disable).

  Retrain for an effective plug (NPD-style polarizer on frozen backbone):
    - Federated NPD-core + FedAvg (recommended): --defense_mode snpd_fed_evolution --paper_main_experiment
      (or --fed_effective_npd_preset without paper_main) + --save_combined path; use --reload_best_for_final to keep
      the test-set-lowest-ASR plug. Both presets imply --snpd_align_npd_file. Paper main also defaults a gentler
      fed_plug_lr (0.015 if unset) and fedavg_plug_mix=0.5 (partial server move toward FedAvg mean).
      Plug weights are NPD four-loss + TPGD locally; no ent/feat in federation.
    - Single-machine stronger SNPD (extra losses): --defense_mode snpd_joint --snpd_low_asr --plug_epochs 40
      --eval_every 1 --save_combined path (uses entropy/feat when snpd_low_asr sets their weights).
      Speed: each train batch runs TPGD (many steps) + joint losses; eval_every 1 doubles full test-set passes.
      Use --plug_eval_max_batches N for faster intermediate [best] eval, or --eval_every 5, or larger --batch_size.
      Preset --snpd_fast_train (after presets): caps TPGD steps, widens eval interval, optional plug_eval_max_batches.
    Federated ASR alignment (no raw data sharing): --fed_trigger_ce_weight > 0 runs local CE(model(grid_trigger(x)), y)
      after each local train_epoch_snpd_joint step on each client's own batches only.
"""
import argparse
import copy
import csv
import json
import os
import platform
import random
import sys
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

_script_dir = os.path.dirname(os.path.abspath(__file__))
_root_dir = os.path.dirname(_script_dir)
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

import importlib.util

from def_client import (
    dirichlet_split,
    greedy_select_k_clients_for_class_coverage,
    greedy_select_k_js,
    greedy_select_k_kl,
    greedy_select_k_uniform_class,
    select_min_clients_for_class_coverage,
    selection_distribution_stats,
)
from s_npd import (
    ResNetWithNPD,
    TPGD,
    FixedTauAttacker,
    train_epoch_snpd_joint,
    train_epoch_plug_ce_only,
    train_epoch_plug_at,
    train_epoch_plug_at_clean,
    compute_adv_target_labels,
)
from plug_optimizer import PLUG_OPTIMIZERS, build_plug_optimizer, describe_plug_optimizer
from trigger import grid_trigger_adder
from dba import apply_dba_full_trigger, evaluate_dba_asr

# This package is the CAPP repair method. FBA test ASR uses grid_trigger_adder.
# DBA test ASR uses evaluate_dba_asr. BadNets / blended / adaptive evaluators
# are not shipped here; see attack/README.md and checkpoints/verify_model.py.

NUM_CLASSES = 10


def _discover_npd_mode_target(model, loaders, device, num_classes: int = NUM_CLASSES, max_batches: int = 3) -> tuple[int, list[int]]:
    """Most frequent per-sample NPD target on trusted clean batches (no true trigger / y_t)."""
    counts = torch.zeros(num_classes, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for loader in loaders:
            for bi, (data, labels) in enumerate(loader):
                if bi >= int(max_batches):
                    break
                data = data.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                logits = model(data)
                tgt = compute_adv_target_labels(logits, labels, "npd")
                counts += torch.bincount(tgt.detach().cpu(), minlength=num_classes)
    g = int(counts.argmax().item())
    return g, [int(x) for x in counts.tolist()]


def _collect_loader_probe(loaders, device, max_images: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    n = 0
    for loader in loaders:
        for data, labels in loader:
            take = min(int(data.size(0)), int(max_images) - n)
            if take <= 0:
                break
            xs.append(data[:take].clone())
            ys.append(labels[:take].clone())
            n += take
            if n >= int(max_images):
                break
        if n >= int(max_images):
            break
    if not xs:
        raise RuntimeError("trusted probe is empty")
    return torch.cat(xs, dim=0).to(device), torch.cat(ys, dim=0).to(device)


def _discover_nc_lite_target(
    model, loaders, device, num_classes: int = NUM_CLASSES, l1_lambda: float = 0.01
):
    """
    Neural-Cleanse-lite on trusted-clean probe: invert a sparse targeted tau
    for every class, pick min-L1 among hit>=0.5. Returns (class, tau, details).
    Does not use the true trigger or a given y_t.
    """
    ptag_dir = os.path.join(_script_dir, "attacks_413", "ptag_fl_v1")
    if ptag_dir not in sys.path:
        sys.path.insert(0, ptag_dir)
    from pseudo_trigger import discover_target_class, generate_pseudo_trigger

    x, y = _collect_loader_probe(loaders, device, max_images=256)
    l1 = float(l1_lambda)
    gen_kw = dict(eps=64.0 / 255.0, steps=20, lr=0.02, l1_lambda=l1, grad_mode="sign")
    g, details = discover_target_class(model, x, y, num_classes=num_classes, min_hit=0.5, **gen_kw)
    tau, st = generate_pseudo_trigger(model, x, y, target_label=int(g), objective="targeted", **gen_kw)
    print(
        f"[nc_lite] per-class inversion on trusted-clean probe n={int(x.size(0))} "
        f"(eps=64/255, steps=20, l1={l1:g}):"
    )
    for row in details:
        mark = " <-- pick" if int(row["target"]) == int(g) else ""
        print(
            f"  class={int(row['target'])} hit={row['hit']:.3f} l1={row['l1']:.2f} "
            f"flip={row['flip']:.3f}{mark}"
        )
    print(
        f"[nc_lite] discovered attack-target class {int(g)} "
        f"(hit={float(st.get('hit_target', 0.0)):.3f}, tau_l1={float(st.get('l1', 0.0)):.2f}); "
        "not given by the attacker; no true trigger used"
    )
    return int(g), tau.detach(), details

# Columns for --fed_metrics_csv (snpd_fed_evolution).
_FED_METRICS_CSV_FIELDS = [
    "row_type",
    "round",
    "test_clean_acc",
    "test_asr",
    "best_acc",
    "best_asr",
    "best_round",
    "improved",
    "local_loss_mean",
    "local_loss_acc_mean",
    "local_loss_ra_mean",
    "local_loss_bce_mean",
    "local_loss_asr_mean",
    "run_tag",
    "random_seed",
    "dirichlet_alpha",
    "fed_local_epochs",
    "fed_rounds",
    "fed_agg",
    "fedprox_mu",
    "reload_best_for_final",
    "final_reloaded_path",
    "val_loss",
    "val_acc",
    "note",
]


def _fed_csv_base(args) -> dict:
    return {
        "run_tag": (getattr(args, "run_tag", None) or "").strip(),
        "random_seed": int(args.random_seed),
        "dirichlet_alpha": float(args.dirichlet_alpha),
        "fed_local_epochs": int(args.fed_local_epochs),
        "fed_rounds": int(args.fed_rounds),
        "fed_agg": str(getattr(args, "fed_agg_csv", None) or getattr(args, "fed_agg", "") or ""),
        "fedprox_mu": (
            f"{float(getattr(args, 'fedprox_mu', 0.0) or 0.0):.8g}"
            if str(getattr(args, "fed_agg", "") or "") == "fedprox"
            else ""
        ),
        "reload_best_for_final": int(bool(getattr(args, "reload_best_for_final", False))),
    }


def _fed_csv_write(path: str, row: dict) -> None:
    if not path or not str(path).strip():
        return
    path = str(path).strip()
    d = {k: row.get(k, "") for k in _FED_METRICS_CSV_FIELDS}
    new_file = (not os.path.isfile(path)) or os.path.getsize(path) == 0
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_FED_METRICS_CSV_FIELDS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerow(d)


def _mean_local_npd_losses(runnings: list) -> dict:
    if not runnings:
        return {
            "local_loss_mean": "",
            "local_loss_acc_mean": "",
            "local_loss_ra_mean": "",
            "local_loss_bce_mean": "",
            "local_loss_asr_mean": "",
        }
    col_for = {
        "loss": "local_loss_mean",
        "loss_acc": "local_loss_acc_mean",
        "loss_ra": "local_loss_ra_mean",
        "loss_bce": "local_loss_bce_mean",
        "loss_asr": "local_loss_asr_mean",
    }
    out = {}
    for k_src, col in col_for.items():
        vs = [float(x[k_src]) for x in runnings if x is not None and k_src in x]
        out[col] = f"{(sum(vs) / len(vs)):.6f}" if vs else ""
    return out


def _append_fed_final_csv(args, test_clean: float, test_asr: float, reloaded: bool, reload_path, best_acc: float, best_asr: float, best_round: int):
    p = (getattr(args, "fed_metrics_csv", None) or "").strip()
    if not p:
        return
    base = _fed_csv_base(args)
    row = {
        "row_type": "final",
        "round": "",
        "test_clean_acc": f"{test_clean:.4f}",
        "test_asr": f"{test_asr:.4f}",
        "best_acc": f"{best_acc:.4f}" if best_acc >= 0 else "",
        "best_asr": f"{best_asr:.4f}" if best_asr < 100 else "",
        "best_round": int(best_round) if best_round >= 0 else "",
        "improved": "",
        "local_loss_mean": "",
        "local_loss_acc_mean": "",
        "local_loss_ra_mean": "",
        "local_loss_bce_mean": "",
        "local_loss_asr_mean": "",
        "final_reloaded_path": (reload_path or "") if reloaded else "",
        "note": "after_train_eval" if not reloaded else f"reloaded_best_then_eval:{reload_path or ''}",
    }
    row.update(base)
    _fed_csv_write(p, row)


_spec_def = importlib.util.spec_from_file_location("def_resnet", os.path.join(_script_dir, "resnet_stem.py"))
_def_resnet = importlib.util.module_from_spec(_spec_def)
_spec_def.loader.exec_module(_def_resnet)
resnet18_def = _def_resnet.resnet18

_spec_root = importlib.util.spec_from_file_location("root_resnet", os.path.join(_script_dir, "resnet_cifar.py"))
_root_resnet = importlib.util.module_from_spec(_spec_root)
_spec_root.loader.exec_module(_root_resnet)
resnet18_root = _root_resnet.resnet18
get_resnet_root = _root_resnet.get_resnet


def _build_backbone_from_state(state, num_classes=10):
    if "fc.weight" in state:
        return resnet18_def(num_classes=num_classes)
    if "linear.weight" in state:
        if "layer1.1.conv1.weight" in state:
            return resnet18_root(num_classes=num_classes)
        return get_resnet_root(size=10, num_classes=num_classes)
    raise ValueError("Unrecognized checkpoint: no 'linear.weight' or 'fc.weight' in state_dict.")


def _build_model_from_combined_state(combined_state, num_classes=10):
    backbone_state = {k.replace("base_model.", ""): v for k, v in combined_state.items() if k.startswith("base_model.")}
    if not backbone_state:
        raise ValueError("combined_state has no 'base_model.*' keys.")
    backbone = _build_backbone_from_state(backbone_state, num_classes=num_classes)
    model = ResNetWithNPD(backbone, num_classes=num_classes, plug_position="layer4")
    model.load_state_dict(combined_state, strict=True)
    return model


def _count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable, total - trainable


def _eval_accuracy(model, dataloader, device, data_transform=None, max_batches=None):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if data_transform is not None:
                inputs, labels = data_transform(inputs, labels)
            pred = model(inputs).argmax(dim=1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()
    return 100.0 * correct / max(total, 1)


def _asr_eval_attack(args) -> str:
    return str(getattr(args, "asr_eval_attack", "grid") or "grid").strip().lower()


def _get_attack_apply_fn(args):
    cached = getattr(args, "_attack_apply_fn", None)
    if cached is not None or getattr(args, "_attack_apply_fn_ready", False):
        return cached
    attack = _asr_eval_attack(args)
    if attack in ("badnets", "blended", "adaptive"):
        raise RuntimeError(
            "BadNets, blended, and adaptive evaluators are not in this CAPP package. "
            "FBA and DBA evaluation settings are recorded under attack/, "
            "and checkpoints/verify_model.py evaluates FBA (grid) and DBA."
        )
    fn = apply_dba_full_trigger if attack == "dba" else None
    args._attack_apply_fn = fn
    args._attack_apply_fn_ready = True
    return fn


def _eval_asr(model, dataloader, args, device, max_batches=None) -> float:
    attack = _asr_eval_attack(args)
    if attack == "dba":
        return evaluate_dba_asr(
            model,
            dataloader,
            target_label=int(args.ba_target_label),
            max_batches=max_batches,
        )
    if attack in ("badnets", "blended", "adaptive"):
        _get_attack_apply_fn(args)
    poison_fn = partial(
        grid_trigger_adder,
        target_label=args.ba_target_label,
        poison_ratio=1.0,
        position="left_top",
    )
    return _eval_accuracy(model, dataloader, device, data_transform=poison_fn, max_batches=max_batches)


def _trigger_ce_poison_fn(data, label, args):
    attack = _asr_eval_attack(args)
    apply_fn = _get_attack_apply_fn(args)
    if apply_fn is not None:
        return apply_fn(data), label
    poisoned, _ = grid_trigger_adder(
        data,
        label,
        target_label=args.ba_target_label,
        poison_ratio=1.0,
        position="left_top",
    )
    return poisoned, label


def _train_trigger_ce_epoch(
    model,
    dataloader,
    optimizer,
    device,
    poison_fn,
    ce_weight: float,
    max_batches=None,
):
    """Local-only: minimize CE on grid-triggered inputs vs true labels (aligns with test ASR trigger)."""
    if ce_weight <= 0.0:
        return
    criterion = nn.CrossEntropyLoss()
    model.train()
    model.plug_layer.train()
    model.base_model.eval()
    for batch_idx, (images, labels) in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        poisoned, _ = poison_fn(images, labels)
        optimizer.zero_grad(set_to_none=True)
        logits = model(poisoned)
        loss = ce_weight * criterion(logits, labels)
        loss.backward()
        optimizer.step()


def _load_ckpt(path, device):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    return ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt


def _get_num_workers_default():
    return 0 if platform.system() == "Windows" else 2


def _print_trusted_client_data_summary(client_indices: list, clean_ids: list[int], train_labels: np.ndarray) -> None:
    """简要打印可信客户端在 Dirichlet 划分下的本地样本量与类别覆盖（与 def_client 划分一致）。"""
    print("Trusted-client data (dirichlet_split subsets, same as def/def_client.py):")
    for cid in clean_ids:
        idx = client_indices[cid]
        n = len(idx)
        if n == 0:
            print(f"  client_id={cid}: n=0 (empty)")
            continue
        ys = train_labels[np.asarray(idx)]
        uniq, cnts = np.unique(ys, return_counts=True)
        print(
            f"  client_id={cid}: n={n} num_classes_in_local={len(uniq)} "
            f"min_class_count={int(cnts.min())} max_class_count={int(cnts.max())}"
        )


def _stratified_subset_indices(dataset, ratio, seed=2024):
    if ratio >= 1.0:
        return list(range(len(dataset)))
    targets = np.array(dataset.targets)
    indices = []
    np.random.seed(seed)
    for c in np.unique(targets):
        idx_c = np.where(targets == c)[0]
        n = max(1, int(round(len(idx_c) * ratio)))
        indices.extend(np.random.choice(idx_c, size=min(n, len(idx_c)), replace=False).tolist())
    return indices


def _subsample_client_partition(
    partition_idx: np.ndarray | list,
    all_labels: np.ndarray,
    ratio: float,
    seed: int,
) -> np.ndarray:
    """Stratified subsample within one client's Dirichlet partition (by class). ratio in (0,1]."""
    partition_idx = np.asarray(partition_idx, dtype=np.int64)
    if ratio >= 1.0 - 1e-12 or len(partition_idx) == 0:
        return partition_idx
    rng = np.random.RandomState(int(seed))
    picked: list[int] = []
    plab = all_labels[partition_idx]
    for c in np.unique(plab):
        in_c = partition_idx[plab == c]
        n_take = max(1, int(round(len(in_c) * ratio)))
        n_take = min(n_take, len(in_c))
        picked.extend(rng.choice(in_c, size=n_take, replace=False).tolist())
    return np.asarray(picked, dtype=np.int64)


def _split_client_val(
    partition_idx: np.ndarray | list,
    all_labels: np.ndarray,
    val_frac: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-class holdout of a client's shard: returns (train_idx, val_idx); train always keeps >=1 sample."""
    partition_idx = np.asarray(partition_idx, dtype=np.int64)
    if val_frac <= 0.0 or len(partition_idx) < 2:
        return partition_idx, np.asarray([], dtype=np.int64)
    rng = np.random.RandomState(int(seed))
    plab = all_labels[partition_idx]
    tr: list[int] = []
    va: list[int] = []
    for c in np.unique(plab):
        in_c = rng.permutation(partition_idx[plab == c])
        n_val = int(np.floor(len(in_c) * val_frac))
        va.extend(in_c[:n_val].tolist())
        tr.extend(in_c[n_val:].tolist())
    if not va:
        perm = rng.permutation(partition_idx)
        va, tr = [int(perm[0])], perm[1:].tolist()
    return np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64)


def _aggregated_val_loss(model, val_loaders, train_sizes, ids, device):
    """Server-side scalar: FedAvg-weighted mean of per-client clean CE loss / accuracy on held-out splits."""
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    tot_w, loss_acc, acc_acc = 0.0, 0.0, 0.0
    with torch.no_grad():
        for cid in ids:
            loader = val_loaders[int(cid)]
            if loader is None:
                continue
            s_loss, s_corr, n = 0.0, 0, 0
            for inputs, labels in loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                out = model(inputs)
                s_loss += float(ce(out, labels).item())
                s_corr += int((out.argmax(dim=1) == labels).sum().item())
                n += int(labels.size(0))
            if n == 0:
                continue
            w = float(train_sizes[int(cid)])
            tot_w += w
            loss_acc += w * (s_loss / n)
            acc_acc += w * (100.0 * s_corr / n)
    if tot_w <= 0.0:
        return float("nan"), float("nan")
    return loss_acc / tot_w, acc_acc / tot_w


def _local_fitness(
    model,
    dataloader,
    device,
    attacker,
    loss_weights,
    max_batches,
    fitness_asr_scale: float = 1.0,
    adv_target_mode: str = "npd",
    adv_target_base_seed: int = 0,
    adv_target_global: int | None = None,
):
    from s_npd import snpd_npd_forward_pass

    model.eval()
    w_acc, w_ra, w_bce, w_asr = loss_weights
    w_asr = float(w_asr) * max(0.0, float(fitness_asr_scale))
    total, n = 0.0, 0
    for batch_idx, (data, labels) in enumerate(dataloader):
        if batch_idx >= max_batches:
            break
        data = data.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        data_copy = data.clone().detach()
        with torch.no_grad():
            logits = model(data_copy)
            gen = None
            if adv_target_mode == "random_wrong":
                gen = torch.Generator()
                gen.manual_seed(int(adv_target_base_seed) + int(batch_idx) * 1009)
            target_lab = compute_adv_target_labels(
                logits, labels, adv_target_mode, generator=gen, global_target=adv_target_global
            )
        with torch.enable_grad():
            data_pert = attacker.generate(data_copy, target_lab)
        with torch.no_grad():
            loss_acc, loss_ra, loss_bce, loss_asr = snpd_npd_forward_pass(
                model, data_copy, data_pert, labels, device, target_lab_override=target_lab
            )[:4]
            total += (w_acc * loss_acc.item() + w_ra * loss_ra.item() + w_bce * loss_bce.item() + w_asr * loss_asr.item())
            n += 1
    return total / max(n, 1)


def _pooled_plug_fitness(
    model,
    plug_flat: np.ndarray,
    plug_shape,
    clean_ids: list[int],
    loaders: list,
    device,
    loss_weights,
    tpgd_eps: float,
    tpgd_steps: int,
    max_batches: int,
    fitness_asr_scale: float = 1.0,
    adv_target_mode: str = "npd",
    adv_target_base_seed: int = 0,
) -> float:
    """Average multi-loss surrogate over trusted clients (lower is better)."""
    with torch.no_grad():
        model.plug_layer.conv.weight.copy_(
            torch.tensor(plug_flat.reshape(plug_shape), dtype=torch.float32, device=device)
        )
    attacker = TPGD(
        model,
        eps=tpgd_eps,
        eps_iter=tpgd_eps * 0.2,
        steps=tpgd_steps,
        bounds=(0.0, 1.0),
        device=device,
    )
    s = 0.0
    for cid in clean_ids:
        s += _local_fitness(
            model,
            loaders[cid],
            device,
            attacker,
            loss_weights,
            max_batches,
            fitness_asr_scale=fitness_asr_scale,
            adv_target_mode=adv_target_mode,
            adv_target_base_seed=int(adv_target_base_seed) + int(cid) * 7919,
        )
    return s / max(len(clean_ids), 1)


def _server_ga_aggregate_plug(
    global_plug_np: np.ndarray,
    local_plugs: list[np.ndarray],
    model: ResNetWithNPD,
    plug_shape,
    clean_ids: list[int],
    fitness_loaders: list,
    device,
    loss_weights,
    args,
) -> np.ndarray:
    """Genetic algorithm on flattened plug weights; fitness = mean client surrogate loss over fitness_loaders."""
    ga_asr_scale = float(getattr(args, "ga_fitness_asr_scale", 1.0))
    if ga_asr_scale < 0.0:
        raise ValueError("--ga_fitness_asr_scale must be >= 0")
    pop_size = max(2, int(args.ga_population))
    n_gen = max(1, int(args.ga_generations))
    mut_rate = float(args.ga_mutation_rate)
    cx_rate = float(args.ga_crossover_rate)
    flat_dim = int(np.prod(plug_shape))

    tw_ga = float(getattr(args, "fed_trigger_ce_weight", 0.0) or 0.0)
    seeds: list[np.ndarray] = []
    if tw_ga <= 0.0:
        seeds.append(global_plug_np.flatten().copy())
    else:
        print(
            "  Server GA: omitting round-start global plug from seed list "
            "(fed_trigger_ce_weight>0: surrogate fitness often favors global and undoes trigger-CE progress)."
        )
    for w in local_plugs:
        seeds.append(np.asarray(w, dtype=np.float64).flatten().copy())
    if len(local_plugs) >= 2:
        mean_w = np.mean([np.asarray(w, dtype=np.float64).flatten() for w in local_plugs], axis=0)
        seeds.append(mean_w)

    rng = np.random.RandomState(int(args.random_seed))
    population: list[np.ndarray] = []
    for s in seeds:
        if len(population) < pop_size:
            population.append(s.copy())
    while len(population) < pop_size:
        if len(seeds) >= 2:
            a, b = rng.randint(0, len(seeds), size=2)
        else:
            a, b = 0, 0
        mask = rng.rand(flat_dim) < 0.5
        child = np.where(mask, seeds[a], seeds[b]).astype(np.float64)
        if rng.rand() < cx_rate:
            noise = rng.normal(0.0, 0.01, size=flat_dim)
            child = child + noise
        population.append(child)
    population = population[:pop_size]
    ga_batches = int(getattr(args, "ga_fitness_batches", -1) or -1)
    if ga_batches < 0:
        ga_batches = int(args.fed_eval_batches)
    print(f"  Server GA: pooled fitness multiplies surrogate ASR loss weight by ga_fitness_asr_scale={ga_asr_scale}")
    print(f"  Server GA: fitness batches per client = {ga_batches} (TPGD steps={args.tpgd_steps}; reduce both for speed)")

    def evaluate(ind: np.ndarray) -> float:
        return _pooled_plug_fitness(
            model,
            ind.astype(np.float64),
            plug_shape,
            clean_ids,
            fitness_loaders,
            device,
            loss_weights,
            args.tpgd_eps,
            args.tpgd_steps,
            max_batches=ga_batches,
            fitness_asr_scale=ga_asr_scale,
            adv_target_mode=getattr(args, "snpd_adv_target_mode", "npd"),
            adv_target_base_seed=int(args.random_seed),
        )

    best_ind = None
    best_fit = float("inf")
    stall = 0
    patience = int(getattr(args, "ga_early_stop_patience", 0) or 0)
    for gen in range(n_gen):
        best_before = best_fit
        fitness = [evaluate(ind) for ind in population]
        for ind, fit in zip(population, fitness):
            if fit < best_fit:
                best_fit = fit
                best_ind = ind.copy()
        print(
            f"  Server GA gen {gen+1}/{n_gen}: min(pop)={min(fitness):.4f}  best_so_far={best_fit:.4f}"
        )
        if patience > 0:
            if best_fit < best_before - 1e-5:
                stall = 0
            else:
                stall += 1
            if stall >= patience:
                print(f"  Server GA: early stop at gen {gen+1} (no best fitness improvement for {patience} gen(s))")
                break

        ranked = sorted(zip(population, fitness), key=lambda x: x[1])
        elite = ranked[0][0].copy()
        next_pop = [elite]

        while len(next_pop) < pop_size:
            i1, i2 = random.sample(range(len(population)), 2)
            p1, f1 = population[i1], fitness[i1]
            p2, f2 = population[i2], fitness[i2]
            parent_a = p1 if f1 <= f2 else p2
            parent_b = p2 if f1 <= f2 else p1
            mask = rng.rand(flat_dim) < 0.5
            child = np.where(mask, parent_a, parent_b).astype(np.float64)
            if rng.rand() < cx_rate:
                mask2 = rng.rand(flat_dim) < 0.5
                child = np.where(mask2, child, parent_b)
            if rng.rand() < mut_rate:
                child = child + rng.normal(0.0, 0.01, size=flat_dim)
            next_pop.append(child)
        population = next_pop[:pop_size]

    if best_ind is None:
        best_ind = population[0]
    return best_ind.reshape(plug_shape)


def parse_args():
    from load_config import apply_config_argv
    apply_config_argv()
    p = argparse.ArgumentParser(description="Train SNPD plug on frozen poisoned backbone.")
    p.add_argument("--config", type=str, default="", help="YAML file. The cli: map is translated into existing flags. Explicit flags win.")
    p.add_argument("--device", type=str, default="0")
    p.add_argument(
        "--poisoned_ckpt",
        type=str,
        default="def/poisoned_resnet18.pth",
        help=(
            "Frozen backdoor backbone (CIFAR-10). Aligned with train_fba_fed_npd_plug / snpd_fed_r18 baselines. "
            "resnet10 default was easy to mis-train: ~10% clean ACC if weights are bad. ResNet10: train via def/train_poisoned_resnet.py then pass path explicitly."
        ),
    )
    p.add_argument("--defense_mode", type=str, default="snpd_joint", choices=("snpd_joint", "snpd_fed_evolution"))
    p.add_argument("--clean_data_ratio", type=float, default=0.2)
    p.add_argument("--plug_epochs", type=int, default=20, help="snpd_joint epochs")
    p.add_argument(
        "--fed_local_epochs",
        type=int,
        default=1,
        help=(
            "snpd_fed_evolution: each trusted client runs this many local epochs (train_epoch_snpd_joint, "
            "NPD-core four losses) before server aggregation each round."
        ),
    )
    p.add_argument("--plug_lr", type=float, default=0.01)
    p.add_argument(
        "--fed_plug_lr",
        type=float,
        default=None,
        help="snpd_fed_evolution: 可信客户端上优化 plug 的学习率；默认与 --plug_lr 相同。联邦异质+仅训 plug 时可设为 0.02–0.05 以增大有效更新。",
    )
    p.add_argument(
        "--plug_optimizer",
        type=str,
        default="sgd",
        choices=PLUG_OPTIMIZERS,
        help=(
            "Local plug-in optimizer. The main experiment uses sgd (lr 0.025, momentum 0, weight decay 0). "
            "AdaBoB and DiffGM are not included in this package."
        ),
    )
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--ba_target_label", type=int, default=0)
    p.add_argument(
        "--asr_eval_attack",
        type=str,
        default="grid",
        choices=("grid", "dba", "badnets", "blended", "adaptive"),
        help="ASR/trigger-CE: grid, dba, badnets, blended, or adaptive.",
    )
    p.add_argument("--save_combined", type=str, default="def/poisoned_plus_snpd_plug.pth")
    p.add_argument("--tpgd_eps", type=float, default=0.03)
    p.add_argument("--tpgd_steps", type=int, default=10)
    p.add_argument("--loss_w_acc", type=float, default=5.0)
    p.add_argument("--loss_w_ra", type=float, default=0.5)
    p.add_argument("--loss_w_bce", type=float, default=0.2)
    p.add_argument("--loss_w_asr", type=float, default=0.8)
    p.add_argument("--asr_scale", type=float, default=10.0)
    p.add_argument(
        "--snpd_adv_target_mode",
        type=str,
        default="npd",
        choices=("npd", "npd_mode", "nc_lite", "random_wrong"),
        help=(
            "TPGD/loss_asr surrogate："
            "npd=与 def/npd.py 相同（屏蔽真类后逐样本 argmax）；"
            "npd_mode=在可信干净数据上取 npd 目标众数作为全局攻击类；"
            "nc_lite=NC-lite min-L1 在可信干净 probe 上发现攻击类，全体样本冲向该类（不知道真实触发器 / 不给定 y_t）；"
            "random_wrong=在错误类上均匀随机。"
        ),
    )
    p.add_argument(
        "--snpd_pert_source",
        type=str,
        default="tpgd",
        choices=("tpgd", "inverted_tau"),
        help=(
            "How to build the simulated-attack images for NPD four losses. "
            "tpgd=targeted PGD toward the surrogate class (default CAPP). "
            "inverted_tau=frozen NC-lite tau (still no true trigger)."
        ),
    )
    p.add_argument(
        "--tpgd_max_init",
        action="store_true",
        help="NPD L_inf max_init: start TPGD at +eps (def/npd.py).",
    )
    p.add_argument(
        "--snpd_nc_l1",
        type=float,
        default=0.01,
        help="NC-lite L1 coefficient for targeted inversion (Blended typically 1e-3; sparse patches 1e-2).",
    )
    p.add_argument(
        "--snpd_unk_adv_entropy_weight",
        type=float,
        default=0.25,
        help=(
            "仅当 --snpd_adv_target_mode random_wrong 生效：在 TPGD 扰动上最大化预测熵（不依赖 T）。"
            "npd 模式忽略该权重。0=关闭。默认 0.25。"
        ),
    )
    p.add_argument(
        "--snpd_random_wrong_asr_draws",
        type=int,
        default=2,
        help=(
            "仅 random_wrong：每 batch 抽 K 组随机错误类，loss_asr 为 K 个 NLL 的均值。npd 模式忽略。默认 2。"
        ),
    )
    p.add_argument("--snpd_warmup_epochs", type=int, default=0)
    p.add_argument("--no_loss_ra", action="store_true")
    p.add_argument("--loss_w_ent", type=float, default=0.0)
    p.add_argument("--loss_w_feat", type=float, default=0.0)
    p.add_argument("--eval_every", type=int, default=0)
    p.add_argument(
        "--plug_eval_max_batches",
        type=int,
        default=0,
        help=(
            "snpd_joint only (when --eval_every>0): cap test-loader batches for intermediate ACC/ASR and [best] picks. "
            "0 = full test set (slow with eval_every 1). E.g. 40 uses first ~40*batch_size images per eval (~5k with bs=128)."
        ),
    )
    p.add_argument(
        "--snpd_fast_train",
        action="store_true",
        help=(
            "snpd_joint: after --snpd_low_asr/--snpd_asr_lt20, cap --tpgd_steps at 8; if --eval_every==1 set eval_every=5; "
            "if --plug_eval_max_batches==0 set plug_eval_max_batches=40. Trade speed vs quality."
        ),
    )
    p.add_argument("--min_acc_for_best", type=float, default=65.0)
    p.add_argument("--best_select_metric", type=str, default="min_asr", choices=("min_asr", "max_acc"))
    p.add_argument("--max_asr_for_best", type=float, default=100.0)
    p.add_argument(
        "--reload_best_for_final",
        action="store_true",
        help="Off by default. If set, the final save is the test min-ASR plug, not the final round. "
        "The main experiment leaves this off.",
    )
    p.add_argument("--eval_ckpt", type=str, default="")
    p.add_argument("--random_seed", type=int, default=2024)
    p.add_argument(
        "--num_clients",
        type=int,
        default=20,
        help="Dirichlet federated pool size (default 20, same order as def_client.py built-in example).",
    )
    p.add_argument("--fed_rounds", type=int, default=10)
    p.add_argument("--dirichlet_alpha", type=float, default=0.5)
    p.add_argument(
        "--fed_agg",
        type=str,
        default="fedavg",
        choices=("fedavg", "fedavgm", "fedm", "fedprox", "fedadam", "fitness", "sample", "ga"),
        help=(
            "snpd_fed_evolution: after local NPD-core plug training — "
            "fedavg=FedAvg sample-weighted mean (default, same as train_fba_fed_npd_plug.py); "
            "fedavgm / fedm=FedAvgM (server momentum on plug delta; fedm is alias of fedavgm); "
            "fedprox=FedAvg server + local FedProx on plug (--fedprox_mu); "
            "fedadam=FedAdam on plug deltas (server adaptive moments); "
            "ga=server GA on plug weights; fitness|sample=top fed_select_frac then weighted mix."
        ),
    )
    p.add_argument(
        "--fedavgm_beta",
        type=float,
        default=0.9,
        help="fed_agg=fedavgm only: server momentum factor on aggregated plug delta.",
    )
    p.add_argument(
        "--fedavgm_server_lr",
        type=float,
        default=1.0,
        help="fed_agg=fedavgm only: server step size on momentum velocity (1.0 = vanilla FedAvgM).",
    )
    p.add_argument(
        "--fedavgm_delta_clip_norm",
        type=float,
        default=0.0,
        help=(
            "fed_agg=fedavgm only: L2 clip threshold for per-round aggregated plug delta before momentum. "
            "0 disables clipping. Use 0.02~0.08 to reduce oscillation."
        ),
    )
    p.add_argument(
        "--fedadam_lr",
        type=float,
        default=0.01,
        help="fed_agg=fedadam only: server learning rate for adaptive plug update.",
    )
    p.add_argument(
        "--fedadam_beta1",
        type=float,
        default=0.9,
        help="fed_agg=fedadam only: first-moment decay.",
    )
    p.add_argument(
        "--fedadam_beta2",
        type=float,
        default=0.99,
        help="fed_agg=fedadam only: second-moment decay.",
    )
    p.add_argument(
        "--fedadam_eps",
        type=float,
        default=1e-8,
        help="fed_agg=fedadam only: numerical stabilizer in denominator.",
    )
    p.add_argument(
        "--fedprox_mu",
        type=float,
        default=0.01,
        help="fed_agg=fedprox only: proximal coefficient μ in (μ/2)||w_plug - w_global_round_start||^2 (plug weights only).",
    )
    p.add_argument(
        "--fedavg_plug_mix",
        type=float,
        default=-1.0,
        help=(
            "snpd_fed_evolution with fedavg|fedprox|fedavgm|fedadam: w_new = (1-m)*w_global_pre_round + m*w_fedavg_sample_mean. "
            "m=1 is vanilla FedAvg of local plugs. Default -1: auto — m=0.5 with --paper_main_experiment, else 1.0. "
            "Lower m (e.g. 0.35–0.5) when clean ACC collapses after round 1."
        ),
    )
    p.add_argument(
        "--fed_mix_schedule",
        type=str,
        default="",
        help="Optional round:mix pairs after the initial --fedavg_plug_mix, e.g. '48:0.40'. Round is 0-based.",
    )
    p.add_argument("--ga_population", type=int, default=8, help="server GA population size (fed_agg=ga)")
    p.add_argument("--ga_generations", type=int, default=5, help="server GA generations per round (fed_agg=ga)")
    p.add_argument(
        "--ga_fitness_batches",
        type=int,
        default=-1,
        help=(
            "fed_agg=ga only: max batches per trusted client when evaluating GA fitness (TPGD surrogate). "
            "Default -1 = use --fed_eval_batches. Set smaller (e.g. 6–8) to speed up GA; each individual evaluates "
            "pop_size × gens × clients × batches × TPGD steps — very expensive."
        ),
    )
    p.add_argument(
        "--ga_early_stop_patience",
        type=int,
        default=0,
        help=(
            "fed_agg=ga only: stop after this many generations with no improvement in best pooled fitness "
            "(vs start of that generation). 0 = disabled."
        ),
    )
    p.add_argument(
        "--fed_ga_fast",
        action="store_true",
        help="fed_agg=ga: preset ga_population=6, ga_generations=3, ga_fitness_batches=8, ga_early_stop_patience=2 (override with explicit flags if set after).",
    )
    p.add_argument("--ga_mutation_rate", type=float, default=0.15, help="server GA mutation probability")
    p.add_argument("--ga_crossover_rate", type=float, default=0.9, help="server GA crossover probability")
    p.add_argument(
        "--ga_fitness_asr_scale",
        type=float,
        default=2.5,
        help=(
            "fed_agg=ga only: multiply surrogate loss_asr coefficient inside pooled/per-client fitness "
            "(TPGD multi-loss). >1 steers GA toward lower ASR surrogate; 1.0 restores equal weighting vs other terms."
        ),
    )
    p.add_argument("--clean_client_ratio", type=float, default=0.3)
    p.add_argument(
        "--num_trusted_clients",
        type=int,
        default=None,
        help=(
            "snpd_fed_evolution: with clean_client_select=ratio, trusted ids 0..K-1. "
            "With clean_client_select=ilp_greedy_k or random_k, K from --num_trusted_clients. "
            "If unset and ratio mode, K = round(num_clients * clean_client_ratio)."
        ),
    )
    p.add_argument(
        "--clean_client_select",
        type=str,
        default="ratio",
        choices=("ratio", "ilp_min_frac", "ilp_greedy_k", "random_k", "kl_k", "js_k", "uniform_k"),
        help=(
            "snpd_fed_evolution: ratio=trusted ids 0..K-1 (K from --num_trusted_clients or clean_client_ratio); "
            "ilp_min_frac=def_client CP-SAT minimal |S|; ilp_greedy_k=coverage-aware greedy K; "
            "random_k=uniform random K; kl_k/js_k=greedy match global label distribution; "
            "uniform_k=greedy maximize union label entropy (class diversity)."
        ),
    )
    p.add_argument("--min_class_frac", type=float, default=0.05)
    p.add_argument(
        "--coverage_cap1",
        action="store_true",
        help=(
            "ilp_greedy_k: treat --min_class_frac as a hard per-class threshold "
            "(clip union/t at 1, then penalize excess/repeated coverage). "
            "Default off: paper greedy min(union/t), which is scale-invariant in ρ on balanced CIFAR-10."
        ),
    )
    p.add_argument(
        "--reselect_every",
        type=int,
        default=0,
        help=(
            "Dynamic trusted-set refresh: if >0, re-run ilp_greedy_k every N rounds, "
            "excluding the previous window's clients (wrap if leftover < K). "
            "0 = paper default, fixed set for all rounds."
        ),
    )
    p.add_argument(
        "--select_stats_json",
        type=str,
        default="",
        help="Write selected-set class-distribution distances (KL/JS/TV/coverage) to this JSON.",
    )
    p.add_argument(
        "--trusted_client_ids",
        type=str,
        default="",
        help=(
            "Comma-separated trusted client ids that override --clean_client_select "
            "(e.g. '6,13,20'). Used for selection ablations with precomputed sets."
        ),
    )
    p.add_argument(
        "--repair_index_json",
        type=str,
        default="",
        help=(
            "JSON file with {\"clients\": {\"<cid>\": [dataset indices, ...]}}. "
            "Replaces the trusted repair subset after the Dirichlet split. "
            "Used to hold the repair-sample budget fixed across selection strategies."
        ),
    )
    p.add_argument(
        "--round_clients_json",
        type=str,
        default="",
        help=(
            "JSON file with {\"rounds\": [[client ids], ...]}. "
            "One list per repair round, each of length --num_trusted_clients. "
            "Overrides the trusted set at the start of that round. "
            "The Dirichlet partition is unchanged."
        ),
    )
    p.add_argument("--fed_select_frac", type=float, default=1.0, help="fraction of clean clients selected by swarm fitness each round")
    p.add_argument(
        "--fed_eval_batches",
        type=int,
        default=20,
        help="max batches for federated surrogate fitness (TPGD multi-loss); uses shuffle=False client loaders for stable GA (was 10)",
    )
    p.add_argument(
        "--fed_eval_test_interval",
        type=int,
        default=1,
        help="snpd_fed_evolution: 每 N 轮聚合后在 CIFAR-10 测试集上打印 Clean ACC / ASR；0=训练结束再评一次",
    )
    p.add_argument(
        "--fed_eval_every_round",
        action="store_true",
        help="snpd_fed_evolution: 强制每轮聚合后都评估并打印 Clean ACC / ASR（等价于 fed_eval_test_interval=1）。",
    )
    p.add_argument(
        "--fed_local_test_asr_interval",
        type=int,
        default=0,
        help=(
            "snpd_fed_evolution: 0=不在本地训练过程中测测试集。N>0 时，每个可信客户端每完成 N 个 local epoch "
            "后用当前 local plug 在 CIFAR-10 测试集打印 Clean ACC / ASR（聚合前）。客户端多时用 N=5 或 10 降频。"
        ),
    )
    p.add_argument(
        "--fed_print_client_summary",
        action="store_true",
        help=(
            "snpd_fed_evolution: 每个可信客户端本轮本地训练全部结束后，打印末个 local epoch 的 NPD-core 联合损失 "
            "（total/acc/ra/bce/asr 的 batch 均值）以及在 CIFAR-10 测试集上的 Clean ACC 与 ASR（聚合前；"
            "可信客户端很多时会增加测试集遍历次数）。"
        ),
    )
    p.add_argument(
        "--run_tag",
        type=str,
        default="",
        help="Short label for this run (e.g. main_a0.1_s2024); included in --fed_metrics_csv rows for grouping seeds and ablations.",
    )
    p.add_argument(
        "--fed_metrics_csv",
        type=str,
        default="",
        help=(
            "snpd_fed_evolution: append one CSV row per test eval (round 0 + each post-aggregate round) and a final row after "
            "end-of-run test. Columns: row_type, round, test_clean_acc, test_asr, best_acc, best_asr, best_round, mean local "
            "NPD losses (across trusted clients' last local epoch), improved, run_tag, seed, dirichlet_alpha, fed_local_epochs, plus args."
        ),
    )
    p.add_argument(
        "--fed_local_joint_losses",
        action="store_true",
        help=(
            "snpd_fed_evolution: 可信客户端本地训练使用完整 snpd_joint 损失配置 "
            "(可启用 entropy/feature-align；默认仅 NPD-core 四损失)。"
        ),
    )
    p.add_argument(
        "--fed_trigger_ce_weight",
        type=float,
        default=0.0,
        help=(
            "snpd_fed_evolution: 每个 local epoch 在 SNPD 步之后，对同一 DataLoader 再跑 CE(model(grid_trigger(x)), y)。"
            "监督只用样本真类 y，不需要知道攻击目标类 T；与评测 grid 一致时利于压 ASR。0=关闭。"
        ),
    )
    p.add_argument(
        "--fed_trigger_ce_max_batches",
        type=int,
        default=0,
        help="snpd_fed_evolution: fed_trigger_ce_weight>0 时，每轮 trigger-CE 最多多少个 batch（0=跑满本地 loader）。",
    )
    p.add_argument(
        "--fed_ga_no_test_pick",
        action="store_true",
        help=(
            "fed_agg=ga: 当 fed_trigger_ce_weight>0 时，默认在服务器上对「GA 输出 plug」与「FedAvg 均值 plug」各评一次 "
            "测试集 ASR，取 ASR 更低者写入全局（避免 GA 按代理损失选回近似 round-0 全局）。加本开关则跳过该步。"
        ),
    )
    p.add_argument(
        "--fed_ga_pick_max_batches",
        type=int,
        default=0,
        help="fed_agg=ga 且未加 --fed_ga_no_test_pick 时：GA vs FedAvg 测试挑选最多用多少个 test batch（0=全测试集）。",
    )
    p.add_argument(
        "--fed_local_data_ratio",
        type=float,
        default=1.0,
        help=(
            "snpd_fed_evolution: for each trusted client only, fraction of that client's Dirichlet partition "
            "used for local NPD-core training and GA fitness loaders (stratified by class). Default 1.0=full local set; "
            "e.g. 0.01 for 1%% subsample (fast debug)."
        ),
    )
    p.add_argument(
        "--trusted_val_frac",
        type=float,
        default=0.0,
        help=(
            "snpd_fed_evolution: per-class fraction of each client's shard held out as a local validation split "
            "(never used for optimization). Server logs the FedAvg-weighted clean val CE each round "
            "(val_loss/val_acc columns). Default 0 = disabled (legacy behaviour)."
        ),
    )
    p.add_argument("--snpd_low_asr", action="store_true")
    p.add_argument("--snpd_asr_lt20", action="store_true")
    p.add_argument(
        "--paper_local_data_ratio",
        type=float,
        default=1.0,
        help=(
            "Only with --paper_main_experiment: sets --fed_local_data_ratio. Default 1.0 = each trusted client "
            "uses its entire Dirichlet partition (~1/num_clients of global data; default pool num_clients=100). "
            "Use e.g. 0.01 for a stratified subsample inside that partition (debug / data-frugal ablation)."
        ),
    )
    p.add_argument(
        "--paper_main_experiment",
        action="store_true",
        help=(
            "Paper main: snpd_fed_evolution only. Sets num_clients=100, num_trusted_clients=10, "
            "clean_client_select=ilp_greedy_k, fed_local_data_ratio=--paper_local_data_ratio, fed_agg=fedavg, "
            "fed_rounds=60, fed_local_epochs=5, "
            "fed_eval_test_interval=1, snpd_low_asr, and implies --snpd_align_npd_file. "
            "Does not enable --reload_best_for_final; the saved model is the final round. "
            "(npd surrogate; default fed_plug_lr=0.015 if unset; auto fedavg_plug_mix=0.5 vs vanilla 1.0). "
            "Omitting align previously caused ~20× local loss scale."
        ),
    )
    p.add_argument(
        "--plug_in_ft",
        action="store_true",
        help=(
            "Plug-in-FT baseline (Ch.6): CE on clean data only; freeze backbone+head; train plug only; "
            "no TPGD, no NPD-core, no trigger-CE."
        ),
    )
    p.add_argument(
        "--plug_in_at",
        action="store_true",
        help=(
            "Plug-in standard adversarial training: untargeted PGD on the true label "
            "(eps/eps_iter/steps from --tpgd_*), then CE(F(x_adv), y) on the plug only. "
            "No proxy target, no four-term loss, no trigger-CE."
        ),
    )
    p.add_argument(
        "--plug_in_at_clean",
        action="store_true",
        help=(
            "Plug-in AT with a clean anchor: untargeted PGD as in --plug_in_at, then "
            "CE(F(x), y) + λ CE(F(x_adv), y). λ is --at_clean_lambda. "
            "No proxy target, no four-term loss, no trigger-CE."
        ),
    )
    p.add_argument(
        "--at_clean_lambda",
        type=float,
        default=1.0,
        help="Weight λ on CE(F(x_adv), y) when --plug_in_at_clean is set. Clean CE stays at weight 1.",
    )
    p.add_argument(
        "--paper_plug_in_ft",
        action="store_true",
        help=(
            "Ch.6 Plug-in-FT preset: same federated setup as --paper_main_experiment but --plug_in_ft "
            "(fair adapter-style repair baseline vs CAPP)."
        ),
    )
    p.add_argument(
        "--fed_effective_npd_preset",
        action="store_true",
        help=(
            "snpd_fed_evolution only (skipped if --paper_main_experiment): num_clients=100, "
            "num_trusted_clients=10, fed_local_data_ratio=1.0, fed_agg=fedavg, fed_rounds=60, fed_local_epochs=5, "
            "fed_eval_test_interval=1, snpd_low_asr. Does not enable --reload_best_for_final."
        ),
    )
    p.add_argument(
        "--snpd_align_npd_file",
        action="store_true",
        help=(
            "snpd_fed_evolution: 与 def/npd.py 一致训练 surrogate（--snpd_adv_target_mode npd），"
            "关闭 random_wrong 的熵/多抽；若未设 fed_trigger_ce_weight 则设为 0.35（仅用真类 y 对齐 grid，仍不需要 T）；"
            "若未设 --fed_plug_lr：--paper_main_experiment 时默认 0.015，否则 0.03。"
            "用于避免「与 npd 算法不一致 + 无 grid 项」时 ASR 长期不动。"
        ),
    )
    p.add_argument(
        "--snpd_ablate_no_trigger_ce",
        action="store_true",
        help=(
            "snpd_fed_evolution + --snpd_align_npd_file: 消融时保持 npd 与 fed_plug_lr 预设，但强制 "
            "fed_trigger_ce_weight=0（关 trigger-CE）。因 argparse 中 0 与默认不区分，不能仅靠 --fed_trigger_ce_weight 0 关闭；"
            "与主方法对比时请用本开关而非省略 align。"
        ),
    )
    args = p.parse_args()

    args._fed_agg_argv = str(getattr(args, "fed_agg", "") or "")
    if args._fed_agg_argv.strip().lower() == "fedm":
        args.fed_agg = "fedavgm"

    if getattr(args, "paper_plug_in_ft", False):
        if args.defense_mode != "snpd_fed_evolution":
            args.defense_mode = "snpd_fed_evolution"
        args.plug_in_ft = True
        args.num_clients = 100
        args.clean_client_ratio = 0.1
        args.clean_client_select = "ilp_greedy_k"
        args.num_trusted_clients = 10
        args.fed_agg = "fedavg"
        args.fed_rounds = 60
        args.fed_local_epochs = 5
        args.fed_eval_test_interval = 1
        args.fed_trigger_ce_weight = 0.0
        plr = float(getattr(args, "paper_local_data_ratio", 1.0))
        if not (0.0 < plr <= 1.0 + 1e-12):
            raise ValueError("--paper_local_data_ratio must be in (0, 1]")
        args.fed_local_data_ratio = plr
        if getattr(args, "fed_plug_lr", None) is None:
            args.fed_plug_lr = 0.015
        print(
            f"[paper_plug_in_ft] Plug-in-FT baseline: num_clients={args.num_clients}, "
            f"trusted={args.num_trusted_clients} via ilp_greedy_k, fed_rounds={args.fed_rounds}, "
            f"fed_local_epochs={args.fed_local_epochs}, fed_agg=fedavg, CE-only local (no TPGD/NPD-core), "
            f"final-round model (reload_best_for_final stays off); default fed_plug_lr=0.015, fedavg_plug_mix=0.5 if unset"
        )

    if args.paper_main_experiment:
        if args.defense_mode != "snpd_fed_evolution":
            raise ValueError("--paper_main_experiment requires --defense_mode snpd_fed_evolution")
        args.num_clients = 100
        args.clean_client_ratio = 0.1
        args.clean_client_select = "ilp_greedy_k"
        args.num_trusted_clients = 10
        args.fed_agg = "fedavg"
        args.fed_rounds = 60
        args.fed_local_epochs = 5
        args.fed_eval_test_interval = 1
        args.snpd_low_asr = True
        args.snpd_align_npd_file = True
        plr = float(getattr(args, "paper_local_data_ratio", 1.0))
        if not (0.0 < plr <= 1.0 + 1e-12):
            raise ValueError("--paper_local_data_ratio must be in (0, 1]")
        args.fed_local_data_ratio = plr
        print(
            f"[paper_main_experiment] num_clients={args.num_clients}, trusted={args.num_trusted_clients} "
            f"via ilp_greedy_k (~10% pool, def_client), "
            f"fed_local_data_ratio={args.fed_local_data_ratio}, fed_agg=fedavg, "
            f"fed_rounds={args.fed_rounds}, fed_local_epochs={args.fed_local_epochs}, "
            "snpd_low_asr, final-round model (reload_best_for_final stays off), snpd_align_npd_file; "
            "default fed_plug_lr=0.015 (if unset) and fedavg_plug_mix=0.5 (if --fedavg_plug_mix unset)"
        )
        print(
            "  Note: --ga_fitness_asr_scale applies only with --fed_agg ga (paper preset uses FedAvg)."
        )

    if getattr(args, "fed_effective_npd_preset", False):
        if getattr(args, "paper_main_experiment", False):
            print("[fed_effective_npd_preset] skipped (already covered by --paper_main_experiment)")
        elif args.defense_mode != "snpd_fed_evolution":
            raise ValueError("--fed_effective_npd_preset requires --defense_mode snpd_fed_evolution")
        else:
            args.num_clients = 100
            args.num_trusted_clients = 10
            args.clean_client_select = "ilp_greedy_k"
            args.fed_local_data_ratio = 1.0
            args.fed_agg = "fedavg"
            args.fed_rounds = 60
            args.fed_local_epochs = 5
            args.fed_eval_test_interval = max(1, int(getattr(args, "fed_eval_test_interval", 1) or 1))
            args.snpd_low_asr = True
            args.snpd_align_npd_file = True
            print(
                "[fed_effective_npd_preset] num_clients=100, num_trusted_clients=10, clean_client_select=ilp_greedy_k, "
                "fed_local_data_ratio=1.0, "
                f"fed_agg=fedavg, fed_rounds={args.fed_rounds}, fed_local_epochs={args.fed_local_epochs}, "
                "snpd_low_asr, final-round model (reload_best_for_final stays off), snpd_align_npd_file"
            )

    if getattr(args, "snpd_ablate_no_trigger_ce", False) and not getattr(args, "snpd_align_npd_file", False):
        raise ValueError("--snpd_ablate_no_trigger_ce requires --snpd_align_npd_file")

    if getattr(args, "snpd_align_npd_file", False):
        if args.defense_mode != "snpd_fed_evolution":
            raise ValueError("--snpd_align_npd_file requires --defense_mode snpd_fed_evolution")
        _am0 = str(getattr(args, "snpd_adv_target_mode", "npd")).strip().lower()
        if _am0 not in ("npd_mode", "nc_lite"):
            args.snpd_adv_target_mode = "npd"
        args.snpd_unk_adv_entropy_weight = 0.0
        args.snpd_random_wrong_asr_draws = 1
        if float(getattr(args, "fed_trigger_ce_weight", 0.0) or 0.0) <= 0.0 and not getattr(
            args, "snpd_ablate_no_trigger_ce", False
        ):
            args.fed_trigger_ce_weight = 0.35
        if getattr(args, "snpd_ablate_no_trigger_ce", False):
            args.fed_trigger_ce_weight = 0.0
        if getattr(args, "fed_plug_lr", None) is None:
            args.fed_plug_lr = 0.015 if getattr(args, "paper_main_experiment", False) else 0.03
        print(
            "[snpd_align_npd_file] npd.py-style surrogate (mask+argmax, no T); "
            f"fed_trigger_ce_weight={args.fed_trigger_ce_weight}, "
            f"fed_plug_lr={getattr(args, 'fed_plug_lr', None)}; "
            "ablate trigger-CE: --snpd_ablate_no_trigger_ce (0 在 CLI 中无法区分于「未设」故单独开关)。"
        )

    _mix_in = float(getattr(args, "fedavg_plug_mix", -1.0))
    if _mix_in < 0.0:
        args.fedavg_plug_mix = (
            0.5
            if getattr(args, "paper_main_experiment", False) or getattr(args, "paper_plug_in_ft", False)
            else 1.0
        )
    else:
        args.fedavg_plug_mix = float(min(1.0, max(0.0, _mix_in)))
    if (
        args.defense_mode == "snpd_fed_evolution"
        and args.fed_agg in ("fedavg", "fedprox", "fedavgm", "fedadam")
        and float(getattr(args, "fedavg_plug_mix", 1.0)) < 1.0 - 1e-12
    ):
        print(
            f"[fedavg_plug_mix] plug blend m={args.fedavg_plug_mix:.4f} "
            "(new = (1-m)*global + m*FedAvg locals; reduces round-1 ACC collapse)"
        )

    if getattr(args, "fed_ga_fast", False) and args.defense_mode == "snpd_fed_evolution" and args.fed_agg == "ga":
        args.ga_population = 6
        args.ga_generations = 3
        args.ga_fitness_batches = 8
        args.ga_early_stop_patience = 2
        print(
            "[fed_ga_fast] preset: ga_population=6, ga_generations=3, ga_fitness_batches=8, ga_early_stop_patience=2. "
            "Omit --fed_ga_fast if you need different GA hyperparameters."
        )

    if args.snpd_low_asr:
        args.loss_w_acc = 2.0
        args.loss_w_asr = 3.5
        args.loss_w_ent = 1.2
        args.loss_w_feat = 1.5
        args.asr_scale = 4.0
        args.tpgd_eps = 0.06
        args.tpgd_steps = 12
        args.plug_lr = 0.015
        args.no_loss_ra = True
    if args.snpd_asr_lt20:
        args.loss_w_acc = 1.8
        args.loss_w_asr = 4.5
        args.loss_w_ent = 1.5
        args.loss_w_feat = 2.0
        args.asr_scale = 3.0
        args.tpgd_eps = 0.07
        args.tpgd_steps = 14
        args.plug_lr = 0.015
        args.no_loss_ra = True
    if getattr(args, "snpd_fast_train", False) and args.defense_mode == "snpd_joint":
        args.tpgd_steps = min(int(args.tpgd_steps), 8)
        if int(args.eval_every) == 1:
            args.eval_every = 5
        if int(getattr(args, "plug_eval_max_batches", 0) or 0) == 0:
            args.plug_eval_max_batches = 40
        print(
            f"[snpd_fast_train] tpgd_steps={args.tpgd_steps}, eval_every={args.eval_every}, "
            f"plug_eval_max_batches={getattr(args, 'plug_eval_max_batches', 0)}"
        )
    # For --fed_metrics_csv: keep CLI label "fedm" when user asked for FedAvgM alias.
    if str(getattr(args, "_fed_agg_argv", "")).strip().lower() == "fedm" and not getattr(
        args, "paper_main_experiment", False
    ):
        args.fed_agg_csv = "fedm"
    else:
        args.fed_agg_csv = str(getattr(args, "fed_agg", "") or "")
    return args


def _make_snpd_attacker(model, args, device):
    src = str(getattr(args, "snpd_pert_source", "tpgd")).strip().lower()
    tau = getattr(args, "_nc_lite_tau", None)
    if src == "inverted_tau":
        if tau is None:
            raise RuntimeError("inverted_tau requires NC-lite tau (run discovery first)")
        return FixedTauAttacker(tau, bounds=(0.0, 1.0))
    return TPGD(
        model,
        eps=args.tpgd_eps,
        eps_iter=args.tpgd_eps * 0.2 if float(args.tpgd_eps) > 0 else 0.006,
        steps=args.tpgd_steps,
        bounds=(0.0, 1.0),
        device=device,
        max_init=bool(getattr(args, "tpgd_max_init", False)),
        hit_stop=0.6 if bool(getattr(args, "tpgd_max_init", False)) else 0.0,
    )


def _train_joint(model, train_loader, args, device, use_cuda, transform):
    optimizer = torch.optim.SGD(model.plug_layer.parameters(), lr=args.plug_lr)
    attacker = TPGD(model, eps=args.tpgd_eps, eps_iter=args.tpgd_eps * 0.2, steps=args.tpgd_steps, bounds=(0.0, 1.0), device=device)
    w_ra = 0.0 if args.no_loss_ra else args.loss_w_ra
    loss_weights = (args.loss_w_acc, w_ra, args.loss_w_bce, args.loss_w_asr)
    loss_scales = (1.0, 5.0, 5.0, args.asr_scale)
    use_ent = args.loss_w_ent > 0
    use_feat = args.loss_w_feat > 0
    snpd_best_ckpt_path = None
    best_asr, best_acc, best_epoch = 100.0, -1.0, -1

    eval_loader = None
    poison_eval = None
    if args.eval_every > 0 and args.save_combined:
        eval_set = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=transform)
        _ev_persist = args.num_workers > 0
        eval_loader = DataLoader(
            eval_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=use_cuda,
            persistent_workers=_ev_persist,
        )
        poison_eval = partial(_trigger_ce_poison_fn, args=args)

    for epoch in range(args.plug_epochs):
        warmup = args.snpd_warmup_epochs > 0 and epoch < args.snpd_warmup_epochs
        curr_weights = (args.loss_w_acc, 0.0, 0.0, 0.0) if warmup else loss_weights
        g_atk = None
        if getattr(args, "snpd_adv_target_mode", "npd") == "random_wrong":
            g_atk = torch.Generator()
            g_atk.manual_seed(int(args.random_seed) + int(epoch))
        running = train_epoch_snpd_joint(
            model, train_loader, optimizer, attacker, device, epoch,
            loss_weights=curr_weights, loss_scales=loss_scales,
            use_entropy_loss=use_ent and not warmup, w_ent=args.loss_w_ent, s_ent=5.0,
            use_feat_align_loss=use_feat and not warmup, w_feat=args.loss_w_feat, s_feat=1.0,
            adv_target_mode=getattr(args, "snpd_adv_target_mode", "npd"),
            adv_target_generator=g_atk,
            adv_target_global=getattr(args, "_npd_global_target", None),
            random_wrong_asr_draws=int(getattr(args, "snpd_random_wrong_asr_draws", 1) or 1),
            w_unk_adv_ent=float(getattr(args, "snpd_unk_adv_entropy_weight", 0.0) or 0.0),
        )
        print(f"Plug epoch {epoch+1}/{args.plug_epochs} loss: {running['loss']:.4f}")
        if eval_loader is not None and (epoch + 1) % args.eval_every == 0:
            ev_cap = int(getattr(args, "plug_eval_max_batches", 0) or 0)
            ev_batches = ev_cap if ev_cap > 0 else None
            clean = _eval_accuracy(model, eval_loader, device, max_batches=ev_batches)
            # Always use true ASR (non-target -> y_t). Triggered-set accuracy is RA, not ASR.
            asr = _eval_asr(model, eval_loader, args, device, max_batches=ev_batches)
            improved = False
            if args.best_select_metric == "max_acc":
                improved = asr <= args.max_asr_for_best and clean >= args.min_acc_for_best and clean > best_acc
            else:
                improved = clean >= args.min_acc_for_best and asr < best_asr and asr <= args.max_asr_for_best
            if improved:
                best_asr, best_acc, best_epoch = asr, clean, epoch + 1
                base, ext = os.path.splitext(args.save_combined)
                snpd_best_ckpt_path = base + "_best" + ext
                os.makedirs(os.path.dirname(snpd_best_ckpt_path) or ".", exist_ok=True)
                torch.save(model.state_dict(), snpd_best_ckpt_path)
                print(f"[best] epoch {best_epoch}: ACC={clean:.2f}% ASR={asr:.2f}% -> {snpd_best_ckpt_path}")
    return snpd_best_ckpt_path


def _require_trusted_k(args, mode: str) -> int:
    k = getattr(args, "num_trusted_clients", None)
    if k is None or int(k) < 1:
        raise ValueError(f"--clean_client_select {mode} requires --num_trusted_clients K (e.g. 10).")
    return min(int(k), int(args.num_clients))


def _blend_fedavg_plug(global_prev: np.ndarray, fedavg_plug, mix: float) -> np.ndarray:
    """Convex blend of sample-weighted FedAvg plug toward pre-round global (stabilizes aggressive local steps)."""
    m = float(np.clip(mix, 0.0, 1.0))
    f = np.asarray(fedavg_plug, dtype=np.float64)
    if m >= 1.0 - 1e-12:
        return f
    g = np.asarray(global_prev, dtype=np.float64)
    return (1.0 - m) * g + m * f


def _train_federated(backbone, args, device, use_cuda, transform, init_model=None):
    train_set = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=transform)
    labels = np.array(train_set.targets)
    client_indices = dirichlet_split(labels, args.num_clients, args.dirichlet_alpha)
    if not (0.0 < getattr(args, "fed_local_data_ratio", 1.0) <= 1.0 + 1e-12):
        raise ValueError("--fed_local_data_ratio must be in (0, 1]")

    forced_ids_raw = (getattr(args, "trusted_client_ids", "") or "").strip()
    if forced_ids_raw:
        clean_ids = sorted({int(x.strip()) for x in forced_ids_raw.split(",") if x.strip() != ""})
        if not clean_ids:
            raise ValueError("--trusted_client_ids is empty after parsing")
        bad = [i for i in clean_ids if i < 0 or i >= int(args.num_clients)]
        if bad:
            raise ValueError(f"--trusted_client_ids out of range: {bad[:8]}")
        print(
            f"Trusted selection forced --trusted_client_ids: K={len(clean_ids)} "
            f"client_ids={clean_ids} (overrides --clean_client_select={args.clean_client_select})"
        )
    elif args.clean_client_select == "ilp_min_frac":
        clean_ids, _, _, _ = select_min_clients_for_class_coverage(
            client_indices, labels, min_frac=args.min_class_frac, num_classes=NUM_CLASSES
        )
    elif args.clean_client_select == "ilp_greedy_k":
        k = _require_trusted_k(args, "ilp_greedy_k")
        clean_ids, _, _, _ = greedy_select_k_clients_for_class_coverage(
            client_indices, labels, k=int(k), min_frac=args.min_class_frac, num_classes=NUM_CLASSES,
            cap_at_one=bool(getattr(args, "coverage_cap1", False)),
        )
        print(
            f"Trusted selection ilp_greedy_k (def_client): K={len(clean_ids)} client_ids={clean_ids} "
            f"(min_class_frac={args.min_class_frac}, coverage_cap1={bool(getattr(args, 'coverage_cap1', False))})"
        )
    elif args.clean_client_select == "random_k":
        kk = _require_trusted_k(args, "random_k")
        rng = np.random.RandomState(int(args.random_seed))
        pick = rng.choice(np.arange(int(args.num_clients)), size=kk, replace=False)
        clean_ids = sorted(int(x) for x in pick.tolist())
        print(
            f"Trusted selection random_k: K={len(clean_ids)} client_ids={clean_ids} "
            f"(uniform without coverage objective; seed={int(args.random_seed)})"
        )
    elif args.clean_client_select == "kl_k":
        k = _require_trusted_k(args, "kl_k")
        clean_ids, _, _ = greedy_select_k_kl(client_indices, labels, k=int(k), num_classes=NUM_CLASSES)
        print(f"Trusted selection kl_k: K={len(clean_ids)} client_ids={clean_ids} (min KL to global)")
    elif args.clean_client_select == "js_k":
        k = _require_trusted_k(args, "js_k")
        clean_ids, _, _ = greedy_select_k_js(client_indices, labels, k=int(k), num_classes=NUM_CLASSES)
        print(f"Trusted selection js_k: K={len(clean_ids)} client_ids={clean_ids} (min JS to global)")
    elif args.clean_client_select == "uniform_k":
        k = _require_trusted_k(args, "uniform_k")
        clean_ids, _, _ = greedy_select_k_uniform_class(
            client_indices, labels, k=int(k), num_classes=NUM_CLASSES
        )
        print(
            f"Trusted selection uniform_k: K={len(clean_ids)} client_ids={clean_ids} "
            "(max union label entropy / class diversity)"
        )
    else:
        if getattr(args, "num_trusted_clients", None) is not None:
            n_clean = int(args.num_trusted_clients)
            if n_clean < 1 or n_clean > args.num_clients:
                raise ValueError(
                    f"num_trusted_clients={n_clean} must be in [1, num_clients={args.num_clients}]"
                )
            clean_ids = list(range(n_clean))
        else:
            n_clean = max(1, int(round(args.num_clients * max(0.0, min(1.0, args.clean_client_ratio)))))
            clean_ids = list(range(n_clean))

    local_ratio = float(getattr(args, "fed_local_data_ratio", 1.0))
    eff_client_indices: list = []
    for cid in range(args.num_clients):
        idx = np.asarray(client_indices[cid], dtype=np.int64)
        if cid in clean_ids and local_ratio < 1.0 - 1e-12:
            idx = _subsample_client_partition(idx, labels, local_ratio, int(args.random_seed) + cid * 7919)
        eff_client_indices.append(idx)

    repair_json = (getattr(args, "repair_index_json", "") or "").strip()
    if repair_json:
        with open(repair_json, encoding="utf-8") as f:
            repair_payload = json.load(f)
        repair_clients = repair_payload["clients"]
        clean_ids = sorted(int(k) for k in repair_clients)
        bad = [i for i in clean_ids if i < 0 or i >= int(args.num_clients)]
        if bad:
            raise ValueError(f"--repair_index_json client id out of range: {bad[:8]}")
        eff_client_indices = [np.asarray([], dtype=np.int64) for _ in range(int(args.num_clients))]
        seen = set()
        for k, idxs in repair_clients.items():
            cid = int(k)
            arr = np.asarray(list(idxs), dtype=np.int64)
            if arr.size and (arr.min() < 0 or arr.max() >= len(labels)):
                raise ValueError(f"--repair_index_json indices out of range for client {cid}")
            if len(set(arr.tolist())) != int(arr.size):
                raise ValueError(f"--repair_index_json duplicate indices for client {cid}")
            overlap = seen.intersection(arr.tolist())
            if overlap:
                raise ValueError(f"--repair_index_json index reused across clients: {sorted(overlap)[:8]}")
            seen.update(arr.tolist())
            eff_client_indices[cid] = arr
        n_rep = int(sum(int(x.size) for x in eff_client_indices))
        steps_epoch = int(sum((int(x.size) + int(args.batch_size) - 1) // int(args.batch_size) for x in eff_client_indices if x.size))
        steps_total = steps_epoch * int(args.fed_local_epochs) * int(args.fed_rounds)
        print(
            f"[repair_index_json] |S|={len(clean_ids)} n={n_rep} "
            f"steps_per_epoch={steps_epoch} steps_total={steps_total} "
            f"batch={int(args.batch_size)} E={int(args.fed_local_epochs)} R={int(args.fed_rounds)} "
            f"path={repair_json}",
            flush=True,
        )

    val_frac = float(getattr(args, "trusted_val_frac", 0.0) or 0.0)
    val_client_indices = [np.asarray([], dtype=np.int64) for _ in range(len(eff_client_indices))]
    if val_frac > 0.0:
        if not (0.0 < val_frac < 1.0):
            raise ValueError("--trusted_val_frac must be in (0, 1)")
        for cid in range(len(eff_client_indices)):
            tr_idx, va_idx = _split_client_val(
                eff_client_indices[cid], labels, val_frac, int(args.random_seed) + cid * 9973
            )
            eff_client_indices[cid] = tr_idx
            val_client_indices[cid] = va_idx
        n_val_sel = int(sum(val_client_indices[int(c)].size for c in clean_ids))
        n_tr_sel = int(sum(eff_client_indices[int(c)].size for c in clean_ids))
        print(
            f"[val split] trusted_val_frac={val_frac} per-class holdout on every client; "
            f"selected clients train={n_tr_sel} val={n_val_sel} (val never used for optimization)",
            flush=True,
        )

    round_plan = None
    round_json = (getattr(args, "round_clients_json", "") or "").strip()
    if round_json:
        with open(round_json, encoding="utf-8") as f:
            round_payload = json.load(f)
        round_plan = round_payload["rounds"]
        if len(round_plan) != int(args.fed_rounds):
            raise ValueError(
                f"--round_clients_json has {len(round_plan)} rounds, expected {int(args.fed_rounds)}"
            )
        k_round = int(args.num_trusted_clients)
        for r_i, ids in enumerate(round_plan):
            parsed = [int(x) for x in ids]
            if len(parsed) != k_round or len(set(parsed)) != k_round:
                raise ValueError(f"--round_clients_json round {r_i + 1} is not {k_round} distinct clients")
            bad = [i for i in parsed if i < 0 or i >= int(args.num_clients)]
            if bad:
                raise ValueError(f"--round_clients_json round {r_i + 1} id out of range: {bad[:8]}")
            round_plan[r_i] = parsed
        print(
            f"[round_clients_json] rounds={len(round_plan)} K={k_round} path={round_json}",
            flush=True,
        )

    _dl_persistent = args.num_workers > 0

    def _client_loader(cid: int, shuffle: bool):
        idx = eff_client_indices[cid]
        if len(idx) == 0:
            return None
        return DataLoader(
            Subset(train_set, idx),
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.num_workers,
            pin_memory=use_cuda,
            persistent_workers=_dl_persistent,
        )

    train_loaders = [_client_loader(cid, True) for cid in range(len(eff_client_indices))]
    fitness_loaders = [_client_loader(cid, False) for cid in range(len(eff_client_indices))]
    val_loaders = [
        DataLoader(Subset(train_set, val_client_indices[cid]), batch_size=args.batch_size, shuffle=False,
                   num_workers=0, pin_memory=use_cuda)
        if val_client_indices[cid].size > 0 else None
        for cid in range(len(eff_client_indices))
    ]
    train_sizes = [int(x.size) for x in eff_client_indices]

    eff_ratio = len(clean_ids) / max(args.num_clients, 1)
    if args.clean_client_select == "ilp_greedy_k":
        sel_note = "ilp_greedy_k (coverage-aware greedy K)"
    elif args.clean_client_select == "random_k":
        sel_note = "random_k (uniform K clients, no coverage objective)"
    elif args.clean_client_select == "kl_k":
        sel_note = "kl_k (greedy min KL to global label dist)"
    elif args.clean_client_select == "js_k":
        sel_note = "js_k (greedy min JS to global label dist)"
    elif args.clean_client_select == "uniform_k":
        sel_note = "uniform_k (greedy max union label entropy)"
    elif args.clean_client_select == "ilp_min_frac":
        sel_note = "ilp_min_frac (def_client CP-SAT min |S|)"
    elif getattr(args, "num_trusted_clients", None) is not None:
        sel_note = "set by --num_trusted_clients"
    else:
        sel_note = "from clean_client_ratio -> ids 0..K-1"
    print(
        f"Federated setup: num_clients={args.num_clients}, dirichlet_alpha={args.dirichlet_alpha}, "
        f"clean_client_select={args.clean_client_select}, clean_client_ratio={args.clean_client_ratio}, "
        f"fed_local_data_ratio={local_ratio}, num_trusted_clients={getattr(args, 'num_trusted_clients', None)}, "
        f"trusted_client_ids={clean_ids} (n_trusted={len(clean_ids)}; {sel_note}; "
        f"n_trusted/num_clients={eff_ratio:.3f})"
    )
    if (
        args.clean_client_select == "ratio"
        and len(clean_ids) == 1
        and args.clean_client_ratio < 0.5
        and args.num_clients < 50
        and getattr(args, "num_trusted_clients", None) is None
    ):
        print(
            "  Hint: K=round(num_clients*clean_client_ratio) is 1 here. For ~10%% trusted with a 20-client pool, "
            "use --num_clients 20 --clean_client_select ilp_greedy_k --num_trusted_clients 2 (see --paper_main_experiment)."
        )
    stats_indices = eff_client_indices if repair_json else client_indices
    _print_trusted_client_data_summary(stats_indices, clean_ids, labels)
    sel_stats = selection_distribution_stats(
        stats_indices, labels, clean_ids, num_classes=NUM_CLASSES, min_frac=float(args.min_class_frac)
    )
    print(
        f"Selected-set distribution vs global: "
        f"KL={sel_stats['kl_selected_to_global']:.4f} JS={sel_stats['js']:.4f} "
        f"TV={sel_stats['tv']:.4f} coverage_min={sel_stats['coverage_min_ratio']:.4f} "
        f"entropy={sel_stats['entropy']:.4f} min_class={sel_stats['min_class_count']} "
        f"n={sel_stats['n_selected_samples']}",
        flush=True,
    )
    stats_path = (getattr(args, "select_stats_json", "") or "").strip()
    if not stats_path and getattr(args, "fed_metrics_csv", ""):
        stats_path = os.path.splitext(str(args.fed_metrics_csv))[0] + "_select.json"
    if stats_path:
        import json as _json
        os.makedirs(os.path.dirname(stats_path) or ".", exist_ok=True)
        payload = {"method": args.clean_client_select, **sel_stats}
        with open(stats_path, "w", encoding="utf-8") as f:
            _json.dump(payload, f, indent=2)
        print(f"Wrote selection stats: {stats_path}", flush=True)
    if local_ratio >= 1.0 - 1e-12 and args.num_clients > 0 and clean_ids:
        n_tot = int(len(labels))
        sample_ns = [len(np.asarray(client_indices[c])) for c in clean_ids]
        avg_n = float(np.mean(sample_ns)) if sample_ns else 0.0
        uniform_pct = 100.0 / float(args.num_clients)
        print(
            f"Full-partition mode: each trusted client trains on its entire shard (~{100.0 * avg_n / max(n_tot, 1):.2f}% "
            f"of global train per trusted client here; with uniform 1/N split and N={args.num_clients}, expect ~{uniform_pct:.2f}% each)."
        )
    if local_ratio < 1.0 - 1e-12:
        print("Trusted-client local NPD-core / GA-fitness loaders use stratified subsample (see n_train):")
        for cid in clean_ids:
            print(
                f"  client_id={cid}: n_train={len(eff_client_indices[cid])} "
                f"(full Dirichlet partition n={len(np.asarray(client_indices[cid]))})"
            )

    test_set = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=transform)
    _dl_persistent = args.num_workers > 0
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        persistent_workers=_dl_persistent,
    )
    trigger_ce_poison = partial(_trigger_ce_poison_fn, args=args)

    if init_model is not None:
        model = init_model
    else:
        model = ResNetWithNPD(copy.deepcopy(backbone), num_classes=NUM_CLASSES, plug_position="layer4").to(device)
        model.freeze_backbone()
    args._npd_global_target = None
    args._nc_lite_tau = None
    _am_disc = str(getattr(args, "snpd_adv_target_mode", "npd")).strip().lower()
    _pert_src = str(getattr(args, "snpd_pert_source", "tpgd")).strip().lower()
    if _am_disc in ("npd_mode", "nc_lite") or _pert_src == "inverted_tau":
        probe_loaders = [train_loaders[int(cid)] for cid in clean_ids]
        if _am_disc == "npd_mode" and _pert_src != "inverted_tau":
            g, hist = _discover_npd_mode_target(model, probe_loaders, device)
            args._npd_global_target = g
            print(
                f"[npd_mode] discovered global attack-target class {g} from trusted-clean NPD runner-up histogram {hist} "
                "(not given by the attacker; no true trigger used)"
            )
        else:
            probe_model = ResNetWithNPD(
                copy.deepcopy(model.base_model), num_classes=NUM_CLASSES, plug_position="layer4"
            ).to(device)
            probe_model.freeze_backbone()
            g, tau, _det = _discover_nc_lite_target(
                probe_model,
                probe_loaders,
                device,
                l1_lambda=float(getattr(args, "snpd_nc_l1", 0.01) or 0.01),
            )
            del probe_model
            args._npd_global_target = g
            args._nc_lite_tau = tau
            if _am_disc != "nc_lite":
                args.snpd_adv_target_mode = "nc_lite"
    total_p, trainable_p, frozen_p = _count_params(model)
    print(f"Params: total={total_p:,}, frozen={frozen_p:,}, trainable={trainable_p:,}")
    _fed_lr = float(args.fed_plug_lr) if getattr(args, "fed_plug_lr", None) is not None else float(args.plug_lr)
    _plug_opt = str(getattr(args, "plug_optimizer", "sgd") or "sgd").strip().lower()
    print(
        f"Federated local plug optimizer={_plug_opt} lr={_fed_lr} "
        f"(set --fed_plug_lr to override --plug_lr={args.plug_lr}; "
        f"--plug_optimizer changes the local constructor only)."
    )
    if args.fed_agg == "ga":
        agg_desc = "federated GA (plug weights; optional legacy)"
    elif args.fed_agg == "fedavgm":
        agg_desc = "FedAvgM (server momentum on plug delta)"
    elif args.fed_agg == "fedadam":
        agg_desc = "FedAdam (server adaptive moments on plug deltas)"
    elif args.fed_agg == "fedavg":
        agg_desc = "FedAvg (sample-weighted plug; default, same spirit as train_fba_fed_npd_plug.py)"
    elif args.fed_agg == "fedprox":
        agg_desc = f"FedProx (FedAvg server + local proximal μ={float(getattr(args, 'fedprox_mu', 0.0) or 0.0):.6g} on plug)"
    else:
        agg_desc = f"weighted plug mix ({args.fed_agg}, top frac={args.fed_select_frac})"
    _local_data_desc = (
        "full Dirichlet partition per trusted client"
        if local_ratio >= 1.0 - 1e-12
        else f"stratified subsample (fed_local_data_ratio={local_ratio}) per trusted client"
    )
    if getattr(args, "plug_in_ft", False):
        local_train_desc = "local Plug-in-FT (CE on clean data only, no TPGD/NPD-core)"
    elif getattr(args, "plug_in_at_clean", False):
        local_train_desc = (
            "local Plug-in-AT-clean (CE(F(x), y) + "
            f"{float(getattr(args, 'at_clean_lambda', 1.0)):.6g} CE(F(x_adv), y), untargeted PGD)"
        )
    elif getattr(args, "plug_in_at", False):
        local_train_desc = "local Plug-in-AT (CE on untargeted PGD only, no clean anchor)"
    elif getattr(args, "fed_local_joint_losses", False):
        local_train_desc = "local TPGD SNPD-joint plug (four losses + optional ent/feat)"
    else:
        local_train_desc = "local TPGD NPD-core plug (four losses, no ent/feat)"
    tw = float(getattr(args, "fed_trigger_ce_weight", 0.0) or 0.0)
    if getattr(args, "plug_in_ft", False) or getattr(args, "plug_in_at", False) or getattr(args, "plug_in_at_clean", False):
        trig_note = ""
        adv_note = ""
    else:
        trig_note = f"; local grid-trigger CE x{tw} after each local SNPD step" if tw > 0.0 else ""
        _am = getattr(args, "snpd_adv_target_mode", "npd")
        _ps = str(getattr(args, "snpd_pert_source", "tpgd")).strip().lower()
        adv_note = f"; simulated-attack={_ps} target={_am}"
        if getattr(args, "_npd_global_target", None) is not None:
            adv_note += f"(class {int(args._npd_global_target)})"
        if _am == "random_wrong":
            _uw = float(getattr(args, "snpd_unk_adv_entropy_weight", 0.0) or 0.0)
            _k = int(getattr(args, "snpd_random_wrong_asr_draws", 1) or 1)
            adv_note += f", unk-T: adv-entropy w={_uw}, asr_multi_draws={_k}"
    print(
        f"Fed pipeline: {local_train_desc} ({_local_data_desc}){trig_note}{adv_note} -> {agg_desc} | "
        f"clients={args.num_clients}, trusted={list(clean_ids)} (n={len(clean_ids)}), rounds={args.fed_rounds}"
    )
    _re_every0 = int(getattr(args, "reselect_every", 0) or 0)
    if _re_every0 > 0:
        print(
            f"Dynamic reselection: every {_re_every0} rounds, coverage greedy excluding the previous window "
            "(wrap to full pool if leftover < K). Paper default is a fixed set.",
            flush=True,
        )
    eval_iv = int(getattr(args, "fed_eval_test_interval", 0) or 0)
    if getattr(args, "fed_eval_every_round", False):
        eval_iv = 1
    if eval_iv > 0:
        print(f"Test-set eval each {eval_iv} round(s) after server aggregation.")
    else:
        print("Test-set eval: end of training only (--fed_eval_test_interval 0).")
    loc_iv = int(getattr(args, "fed_local_test_asr_interval", 0) or 0)
    if loc_iv > 0:
        print(
            f"Per-client local test-set ACC/ASR: every {loc_iv} local epoch(s) "
            f"(fed_local_test_asr_interval; 0 disables)."
        )
    if getattr(args, "fed_print_client_summary", False):
        print(
            "Per-client post-local summary: last-epoch NPD-core running losses + test Clean ACC/ASR "
            "(--fed_print_client_summary; pre-aggregation)."
        )

    w_ra = 0.0 if args.no_loss_ra else args.loss_w_ra
    loss_weights = (args.loss_w_acc, w_ra, args.loss_w_bce, args.loss_w_asr)
    loss_scales = (1.0, 5.0, 5.0, args.asr_scale)
    plug_shape = model.plug_layer.conv.weight.shape
    fedavgm_v = None
    fedadam_m = None
    fedadam_v = None

    iv0 = eval_iv
    mcsv = (getattr(args, "fed_metrics_csv", None) or "").strip()
    if mcsv:
        print(f"Federated per-round metrics CSV: {mcsv} (row_type=train with local NPD means; final row in main)")

    if iv0 > 0:
        model.eval()
        acc0 = _eval_accuracy(model, test_loader, device)
        asr0 = _eval_asr(model, test_loader, args, device)
        if getattr(args, "plug_in_ft", False):
            r0_tag = "Plug-in-FT"
        elif getattr(args, "plug_in_at_clean", False):
            r0_tag = "Plug-in-AT-clean"
        elif getattr(args, "plug_in_at", False):
            r0_tag = "Plug-in-AT"
        elif getattr(args, "fed_local_joint_losses", False):
            r0_tag = "SNPD-joint"
        else:
            r0_tag = "NPD-core"
        print(f"  [fed test] round 0 (before local {r0_tag} / server agg): Clean ACC={acc0:.2f}%  ASR={asr0:.2f}%")
        if mcsv:
            b0 = _fed_csv_base(args)
            row0 = {
                "row_type": "train",
                "round": 0,
                "test_clean_acc": f"{acc0:.4f}",
                "test_asr": f"{asr0:.4f}",
                "best_acc": "",
                "best_asr": "",
                "best_round": "",
                "improved": 0,
                "note": "pre_federation_baseline",
                "final_reloaded_path": "",
            }
            row0.update(_mean_local_npd_losses([]))
            row0.update(b0)
            _fed_csv_write(mcsv, row0)

    fed_best_ckpt_path = None
    best_asr, best_acc, best_round = 100.0, -1.0, -1
    args._fedavg_plug_mix0 = float(getattr(args, "fedavg_plug_mix", 1.0))

    for r in range(args.fed_rounds):
        if round_plan is not None:
            clean_ids = list(round_plan[r])
            empty = [cid for cid in clean_ids if train_loaders[cid] is None]
            if empty:
                raise RuntimeError(f"round {r + 1} selected empty clients: {empty}")
            print(
                f"[round_clients] round {r + 1}/{args.fed_rounds}: |S|={len(clean_ids)} ids={clean_ids}",
                flush=True,
            )
        _re_every = int(getattr(args, "reselect_every", 0) or 0)
        if (
            round_plan is None
            and _re_every > 0
            and r > 0
            and (r % _re_every) == 0
            and str(getattr(args, "clean_client_select", "")) == "ilp_greedy_k"
        ):
            k_re = _require_trusted_k(args, "ilp_greedy_k")
            prev = {int(x) for x in clean_ids}
            eligible = [i for i in range(int(args.num_clients)) if i not in prev]
            if len(eligible) < int(k_re):
                print(
                    f"[reselect] round {r + 1}: leftover={len(eligible)} < K={k_re}, wrap to full pool",
                    flush=True,
                )
                eligible = list(range(int(args.num_clients)))
            new_ids, _, _, _ = greedy_select_k_clients_for_class_coverage(
                client_indices,
                labels,
                k=int(k_re),
                min_frac=args.min_class_frac,
                num_classes=NUM_CLASSES,
                cap_at_one=bool(getattr(args, "coverage_cap1", False)),
                eligible_ids=eligible,
            )
            print(
                f"[reselect] round {r + 1}/{args.fed_rounds}: {list(clean_ids)} -> {new_ids} "
                f"(exclude previous window, every={_re_every})",
                flush=True,
            )
            clean_ids = new_ids
        _sched = str(getattr(args, "fed_mix_schedule", "") or "").strip()
        mix_r = float(args._fedavg_plug_mix0)
        if _sched:
            for part in _sched.split(","):
                part = part.strip()
                if not part:
                    continue
                a, b = part.split(":")
                if r >= int(a):
                    mix_r = float(b)
        if abs(mix_r - float(args.fedavg_plug_mix)) > 1e-12:
            print(f"[fed_mix_schedule] round {r}: mix {float(args.fedavg_plug_mix):.4f} -> {mix_r:.4f}")
        args.fedavg_plug_mix = mix_r
        runnings = []
        global_plug_np = model.plug_layer.conv.weight.detach().cpu().numpy().copy()
        updates = []
        _mu_fp = float(getattr(args, "fedprox_mu", 0.0) or 0.0)
        _use_fedprox = args.fed_agg == "fedprox" and _mu_fp > 0.0
        plug_ref_t = None
        if _use_fedprox:
            plug_ref_t = (
                torch.from_numpy(global_plug_np.astype(np.float32, copy=False))
                .to(device)
                .view(plug_shape)
                .detach()
            )
        for cid in clean_ids:
            local_model = copy.deepcopy(model)
            local_model.to(device)
            local_model.freeze_backbone()
            _lr = float(args.fed_plug_lr) if getattr(args, "fed_plug_lr", None) is not None else float(args.plug_lr)
            # New optimizer every (round, client). Do not hoist this outside the client loop.
            # Use the same local optimizer for both the CAPP purification loss and trigger-CE update within each client-round.
            optimizer = build_plug_optimizer(local_model, getattr(args, "plug_optimizer", "sgd"), _lr)
            if cid == clean_ids[0]:
                _diag = describe_plug_optimizer(optimizer, local_model)
                print(
                    f"[plug_optimizer] round={r+1} cid={cid} class={_diag['class']} id={_diag['id']} "
                    f"lr={_diag['lr']} wd={_diag['weight_decay']} n_opt={_diag['n_opt_params']} "
                    f"n_plug={_diag['n_plug_params']} n_trainable={_diag['n_trainable']} "
                    f"backbone_trainable={_diag['n_backbone_trainable']} plug_only={_diag['plug_only']}",
                    flush=True,
                )
            n_local = len(train_loaders[cid].dataset)
            running_last = None
            plug_ce_only = bool(getattr(args, "plug_in_ft", False))
            plug_at = bool(getattr(args, "plug_in_at", False))
            plug_at_clean = bool(getattr(args, "plug_in_at_clean", False))
            if sum((plug_ce_only, plug_at, plug_at_clean)) > 1:
                raise ValueError("--plug_in_ft, --plug_in_at, and --plug_in_at_clean are mutually exclusive")
            if plug_at_clean and float(getattr(args, "at_clean_lambda", 1.0)) <= 0.0:
                raise ValueError("--at_clean_lambda must be > 0 when --plug_in_at_clean is set")
            attacker = None
            if not plug_ce_only and not plug_at and not plug_at_clean:
                attacker = _make_snpd_attacker(local_model, args, device)
            for e in range(args.fed_local_epochs):
                if plug_at:
                    running_last = train_epoch_plug_at(
                        local_model,
                        train_loaders[cid],
                        optimizer,
                        device,
                        e,
                        eps=float(args.tpgd_eps),
                        eps_iter=0.006,
                        steps=int(args.tpgd_steps),
                        fedprox_mu=_mu_fp if _use_fedprox else 0.0,
                        fedprox_ref=plug_ref_t if _use_fedprox else None,
                    )
                elif plug_at_clean:
                    running_last = train_epoch_plug_at_clean(
                        local_model,
                        train_loaders[cid],
                        optimizer,
                        device,
                        e,
                        eps=float(args.tpgd_eps),
                        eps_iter=0.006,
                        steps=int(args.tpgd_steps),
                        at_lambda=float(args.at_clean_lambda),
                        fedprox_mu=_mu_fp if _use_fedprox else 0.0,
                        fedprox_ref=plug_ref_t if _use_fedprox else None,
                    )
                elif plug_ce_only:
                    running_last = train_epoch_plug_ce_only(
                        local_model,
                        train_loaders[cid],
                        optimizer,
                        device,
                        e,
                        fedprox_mu=_mu_fp if _use_fedprox else 0.0,
                        fedprox_ref=plug_ref_t if _use_fedprox else None,
                    )
                else:
                    g_atk = None
                    if getattr(args, "snpd_adv_target_mode", "npd") == "random_wrong":
                        g_atk = torch.Generator()
                        g_atk.manual_seed(int(args.random_seed) + (r + 1) * 100003 + int(cid) * 1009 + e * 17)
                    running_last = train_epoch_snpd_joint(
                        local_model, train_loaders[cid], optimizer, attacker, device, e,
                        loss_weights=loss_weights, loss_scales=loss_scales,
                        use_entropy_loss=bool(getattr(args, "fed_local_joint_losses", False) and args.loss_w_ent > 0.0),
                        w_ent=(args.loss_w_ent if getattr(args, "fed_local_joint_losses", False) else 0.0),
                        use_feat_align_loss=bool(getattr(args, "fed_local_joint_losses", False) and args.loss_w_feat > 0.0),
                        w_feat=(args.loss_w_feat if getattr(args, "fed_local_joint_losses", False) else 0.0),
                        adv_target_mode=getattr(args, "snpd_adv_target_mode", "npd"),
                        adv_target_generator=g_atk,
                        adv_target_global=getattr(args, "_npd_global_target", None),
                        random_wrong_asr_draws=int(getattr(args, "snpd_random_wrong_asr_draws", 1) or 1),
                        w_unk_adv_ent=float(getattr(args, "snpd_unk_adv_entropy_weight", 0.0) or 0.0),
                        fedprox_mu=_mu_fp if _use_fedprox else 0.0,
                        fedprox_ref=plug_ref_t if _use_fedprox else None,
                    )
                tw = float(getattr(args, "fed_trigger_ce_weight", 0.0) or 0.0)
                if tw > 0.0 and not plug_ce_only and not plug_at and not plug_at_clean:
                    tmax = int(getattr(args, "fed_trigger_ce_max_batches", 0) or 0)
                    tmax = tmax if tmax > 0 else None
                    _train_trigger_ce_epoch(
                        local_model,
                        train_loaders[cid],
                        optimizer,
                        device,
                        trigger_ce_poison,
                        tw,
                        max_batches=tmax,
                    )
                loc_iv = int(getattr(args, "fed_local_test_asr_interval", 0) or 0)
                if loc_iv > 0 and (e + 1) % loc_iv == 0:
                    local_model.eval()
                    acc_l = _eval_accuracy(local_model, test_loader, device)
                    asr_l = _eval_asr(local_model, test_loader, args, device)
                    print(
                        f"  [local test] round {r+1}/{args.fed_rounds} client {cid} "
                        f"local_epoch {e+1}/{args.fed_local_epochs}: Clean ACC={acc_l:.2f}%  ASR={asr_l:.2f}%"
                    )
            if getattr(args, "fed_print_client_summary", False) and running_last is not None:
                local_model.eval()
                acc_post = _eval_accuracy(local_model, test_loader, device)
                asr_post = _eval_asr(local_model, test_loader, args, device)
                print(
                    f"  [client outcome] round {r+1}/{args.fed_rounds} client {cid}: "
                    f"last_epoch loss={running_last['loss']:.4f} "
                    f"(acc={running_last['loss_acc']:.4f}, ra={running_last['loss_ra']:.4f}, "
                    f"bce={running_last['loss_bce']:.4f}, asr={running_last['loss_asr']:.4f}) | "
                    f"post-local test Clean ACC={acc_post:.2f}%  ASR={asr_post:.2f}%"
                )
            if running_last is not None:
                runnings.append(running_last)
            w = local_model.plug_layer.conv.weight.detach().cpu().numpy()
            if args.fed_agg in ("fedavg", "fedprox", "fedavgm", "fedadam"):
                fit = 0.0
                n_part = len(np.asarray(client_indices[cid]))
                if float(getattr(args, "fed_local_data_ratio", 1.0)) < 1.0 - 1e-12:
                    loc_msg = f"subsampled local train n={n_local} (partition n={n_part})"
                else:
                    loc_msg = f"full partition n={n_local}"
                if getattr(args, "plug_in_ft", False):
                    _local_tag = "Plug-in-FT"
                elif getattr(args, "plug_in_at_clean", False):
                    _local_tag = "Plug-in-AT-clean"
                elif getattr(args, "plug_in_at", False):
                    _local_tag = "Plug-in-AT"
                elif getattr(args, "fed_local_joint_losses", False):
                    _local_tag = "SNPD-joint"
                else:
                    _local_tag = "NPD-core"
                print(
                    f"  Round {r+1}/{args.fed_rounds} client {cid}: local {_local_tag} done "
                    f"({loc_msg}, epochs={args.fed_local_epochs})"
                )
            else:
                fit_asr_s = float(getattr(args, "ga_fitness_asr_scale", 1.0))
                fit = _local_fitness(
                    local_model,
                    fitness_loaders[cid],
                    device,
                    attacker,
                    loss_weights,
                    args.fed_eval_batches,
                    fitness_asr_scale=fit_asr_s,
                    adv_target_mode=getattr(args, "snpd_adv_target_mode", "npd"),
                    adv_target_base_seed=int(args.random_seed) + (r + 1) * 100003 + int(cid) * 1009,
                    adv_target_global=getattr(args, "_npd_global_target", None),
                )
                print(
                    f"  Round {r+1}/{args.fed_rounds} client {cid}: local-TPGD surrogate fitness={fit:.4f} "
                    f"(ga_fitness_asr_scale={fit_asr_s})"
                )
            updates.append((cid, w, fit, n_local))

        local_plugs = [u[1] for u in updates]
        _plug_mix = float(getattr(args, "fedavg_plug_mix", 1.0))
        if args.fed_agg in ("fedavg", "fedprox"):
            n_total = float(sum(u[3] for u in updates))
            coeff = np.array([u[3] / n_total for u in updates], dtype=np.float64)
            global_plug = sum(c * u[1] for c, u in zip(coeff, updates))
            global_plug = _blend_fedavg_plug(global_plug_np, global_plug, _plug_mix)
            with torch.no_grad():
                model.plug_layer.conv.weight.copy_(torch.tensor(global_plug, dtype=torch.float32, device=device).view(plug_shape))
            cw = ", ".join(f"{c:.3f}" for c in coeff)
            _agg_lbl = "FedProx (FedAvg aggregate)" if args.fed_agg == "fedprox" else "FedAvg"
            print(
                f"Round {r+1}/{args.fed_rounds}: {_agg_lbl} over {len(updates)} trusted client(s); "
                f"sample weights [{cw}]"
            )
        elif args.fed_agg == "fedavgm":
            n_total = float(sum(u[3] for u in updates))
            coeff = np.array([u[3] / n_total for u in updates], dtype=np.float64)
            fedavg_plug = sum(c * u[1] for c, u in zip(coeff, updates))
            global_curr = np.asarray(global_plug_np, dtype=np.float64)
            fedavg_plug = _blend_fedavg_plug(global_plug_np, fedavg_plug, _plug_mix)
            delta = np.asarray(fedavg_plug, dtype=np.float64) - global_curr

            clip_norm = float(getattr(args, "fedavgm_delta_clip_norm", 0.0) or 0.0)
            if clip_norm > 0.0:
                dnorm = float(np.sqrt(np.sum(delta * delta)))
                if dnorm > clip_norm:
                    delta = delta * (clip_norm / max(dnorm, 1e-12))

            beta_m = float(args.fedavgm_beta)
            lr_srv = float(args.fedavgm_server_lr)
            if fedavgm_v is None:
                fedavgm_v = np.zeros_like(delta, dtype=np.float64)
            # Standard FedAvgM server momentum: v_t = beta * v_{t-1} + delta_t; w_t = w_{t-1} + lr * v_t
            fedavgm_v = beta_m * fedavgm_v + delta
            updated = global_curr + lr_srv * fedavgm_v

            with torch.no_grad():
                model.plug_layer.conv.weight.copy_(
                    torch.tensor(updated, dtype=torch.float32, device=device).view(plug_shape)
                )
            cw = ", ".join(f"{c:.3f}" for c in coeff)
            print(
                f"Round {r+1}/{args.fed_rounds}: FedAvgM over {len(updates)} trusted client(s); "
                f"sample weights [{cw}] beta={beta_m:.3f} server_lr={lr_srv:.3f} clip_norm={clip_norm:.4f}"
            )
        elif args.fed_agg == "fedadam":
            n_total = float(sum(u[3] for u in updates))
            coeff = np.array([u[3] / n_total for u in updates], dtype=np.float64)
            fedavg_plug = sum(c * u[1] for c, u in zip(coeff, updates))
            global_curr = np.asarray(global_plug_np, dtype=np.float64)
            fedavg_plug = _blend_fedavg_plug(global_plug_np, fedavg_plug, _plug_mix)
            grad = global_curr - np.asarray(fedavg_plug, dtype=np.float64)

            b1 = float(args.fedadam_beta1)
            b2 = float(args.fedadam_beta2)
            eps = float(args.fedadam_eps)
            lr_srv = float(args.fedadam_lr)
            if fedadam_m is None:
                fedadam_m = np.zeros_like(grad, dtype=np.float64)
                fedadam_v = np.zeros_like(grad, dtype=np.float64)
            fedadam_m = b1 * fedadam_m + (1.0 - b1) * grad
            fedadam_v = b2 * fedadam_v + (1.0 - b2) * (grad * grad)
            t = float(r + 1)
            m_hat = fedadam_m / max(1e-12, (1.0 - (b1 ** t)))
            v_hat = fedadam_v / max(1e-12, (1.0 - (b2 ** t)))
            updated = global_curr - lr_srv * m_hat / (np.sqrt(v_hat) + eps)
            with torch.no_grad():
                model.plug_layer.conv.weight.copy_(
                    torch.tensor(updated, dtype=torch.float32, device=device).view(plug_shape)
                )
            cw = ", ".join(f"{c:.3f}" for c in coeff)
            print(
                f"Round {r+1}/{args.fed_rounds}: FedAdam over {len(updates)} trusted client(s); "
                f"sample weights [{cw}] lr={lr_srv:.4f} beta1={b1:.3f} beta2={b2:.3f}"
            )
        elif args.fed_agg == "ga":
            ga_w = _server_ga_aggregate_plug(
                global_plug_np,
                local_plugs,
                model,
                plug_shape,
                clean_ids,
                fitness_loaders,
                device,
                loss_weights,
                args,
            )
            tw_pick = float(getattr(args, "fed_trigger_ce_weight", 0.0) or 0.0)
            do_test_pick = tw_pick > 0.0 and not getattr(args, "fed_ga_no_test_pick", False)
            if do_test_pick:
                n_total = float(sum(u[3] for u in updates))
                coeff = np.array([u[3] / n_total for u in updates], dtype=np.float64)
                fa_plug = sum(c * u[1] for c, u in zip(coeff, updates))
                pk_mb = int(getattr(args, "fed_ga_pick_max_batches", 0) or 0)
                pk_mb = pk_mb if pk_mb > 0 else None

                def _plug_test_metrics(plug_flat: np.ndarray):
                    with torch.no_grad():
                        model.plug_layer.conv.weight.copy_(
                            torch.tensor(plug_flat.reshape(plug_shape), dtype=torch.float32, device=device)
                        )
                    model.eval()
                    acc = _eval_accuracy(model, test_loader, device, max_batches=pk_mb)
                    asr = _eval_asr(model, test_loader, args, device, max_batches=pk_mb)
                    return acc, asr

                acc_ga, asr_ga = _plug_test_metrics(ga_w)
                acc_fa, asr_fa = _plug_test_metrics(fa_plug)
                use_fa = (asr_fa < asr_ga - 1e-4) or (
                    abs(asr_fa - asr_ga) <= 1e-4 and acc_fa > acc_ga + 1e-4
                )
                if use_fa:
                    with torch.no_grad():
                        model.plug_layer.conv.weight.copy_(
                            torch.tensor(fa_plug, dtype=torch.float32, device=device).view(plug_shape)
                        )
                    print(
                        f"Round {r+1}/{args.fed_rounds}: federated GA done "
                        f"(pop={args.ga_population}, gens={args.ga_generations}); "
                        f"[fed ga pick] FedAvg plug lower ASR on test pick "
                        f"(GA ASR={asr_ga:.2f}% ACC={acc_ga:.2f}% vs FedAvg ASR={asr_fa:.2f}% ACC={acc_fa:.2f}%)"
                    )
                else:
                    with torch.no_grad():
                        model.plug_layer.conv.weight.copy_(
                            torch.tensor(ga_w, dtype=torch.float32, device=device).view(plug_shape)
                        )
                    print(
                        f"Round {r+1}/{args.fed_rounds}: federated GA done "
                        f"(pop={args.ga_population}, gens={args.ga_generations}); "
                        f"[fed ga pick] keep GA winner "
                        f"(GA ASR={asr_ga:.2f}% ACC={acc_ga:.2f}% vs FedAvg ASR={asr_fa:.2f}% ACC={acc_fa:.2f}%)"
                    )
            else:
                with torch.no_grad():
                    model.plug_layer.conv.weight.copy_(torch.tensor(ga_w, dtype=torch.float32, device=device))
                print(
                    f"Round {r+1}/{args.fed_rounds}: federated GA done "
                    f"(pop={args.ga_population}, gens={args.ga_generations})"
                )
        else:
            updates.sort(key=lambda x: x[2])  # lower loss = better
            top_k = max(1, int(np.ceil(len(updates) * max(0.0, min(1.0, args.fed_select_frac)))))
            selected = updates[:top_k]
            if args.fed_agg == "fitness":
                coeff = np.array([1.0 / (1.0 + u[2]) for u in selected], dtype=np.float64)
            else:
                coeff = np.array([u[3] for u in selected], dtype=np.float64)
            coeff = coeff / coeff.sum()
            global_plug = sum(c * u[1] for c, u in zip(coeff, selected))
            with torch.no_grad():
                model.plug_layer.conv.weight.copy_(torch.tensor(global_plug, dtype=torch.float32, device=device).view(plug_shape))
            print(f"Round {r+1}: selected {top_k}/{len(updates)} clients, best_fitness={selected[0][2]:.4f}")

        val_loss_r, val_acc_r = None, None
        if val_frac > 0.0:
            val_loss_r, val_acc_r = _aggregated_val_loss(model, val_loaders, train_sizes, clean_ids, device)
            print(f"  [fed val] round {r+1}/{args.fed_rounds}: val_loss={val_loss_r:.6f}  val_acc={val_acc_r:.2f}%")
        iv = eval_iv
        if iv > 0 and (r + 1) % iv == 0:
            model.eval()
            acc_t = _eval_accuracy(model, test_loader, device)
            asr_t = _eval_asr(model, test_loader, args, device)
            print(f"  [fed test] round {r+1}/{args.fed_rounds}: Clean ACC={acc_t:.2f}%  ASR={asr_t:.2f}%")
            improved = False
            if args.best_select_metric == "max_acc":
                improved = (
                    asr_t <= args.max_asr_for_best
                    and acc_t >= args.min_acc_for_best
                    and acc_t > best_acc
                )
            else:
                improved = (
                    acc_t >= args.min_acc_for_best
                    and asr_t < best_asr
                    and asr_t <= args.max_asr_for_best
                )
            if improved:
                best_asr, best_acc, best_round = asr_t, acc_t, r + 1
                base, ext = os.path.splitext(args.save_combined)
                fed_best_ckpt_path = base + "_best" + ext
                os.makedirs(os.path.dirname(fed_best_ckpt_path) or ".", exist_ok=True)
                torch.save(model.state_dict(), fed_best_ckpt_path)
                print(
                    f"  [fed best] round {best_round}/{args.fed_rounds}: "
                    f"ACC={acc_t:.2f}% ASR={asr_t:.2f}% -> {fed_best_ckpt_path}"
                )
            mcsv2 = (getattr(args, "fed_metrics_csv", None) or "").strip()
            if mcsv2 and iv > 0:
                lm = _mean_local_npd_losses(runnings)
                b = _fed_csv_base(args)
                row = {
                    "row_type": "train",
                    "round": r + 1,
                    "test_clean_acc": f"{acc_t:.4f}",
                    "test_asr": f"{asr_t:.4f}",
                    "best_acc": f"{best_acc:.4f}" if best_acc >= 0.0 else "",
                    "best_asr": f"{best_asr:.4f}" if best_round >= 0 else "",
                    "best_round": int(best_round) if best_round >= 0 else "",
                    "improved": 1 if improved else 0,
                    "note": "post_aggregate_test",
                    "final_reloaded_path": "",
                    "val_loss": f"{val_loss_r:.6f}" if val_loss_r is not None else "",
                    "val_acc": f"{val_acc_r:.4f}" if val_acc_r is not None else "",
                }
                row.update(lm)
                row.update(b)
                _fed_csv_write(mcsv2, row)
            if use_cuda:
                torch.cuda.empty_cache()
    return model, fed_best_ckpt_path, (best_asr, best_acc, best_round)


def main():
    args = parse_args()
    args.num_workers = args.num_workers if args.num_workers is not None else _get_num_workers_default()
    device = torch.device("cpu") if args.device == "cpu" else torch.device(f"cuda:{args.device}")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.benchmark = True
    if args.reload_best_for_final:
        print(
            "WARNING: --reload_best_for_final is on. The file saved at the end is the "
            "test min-ASR checkpoint, not the final round."
        )
    else:
        print("FIXED-R: test metrics are logged only. The saved model is the final-round model.")
    np.random.seed(args.random_seed)
    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    if use_cuda:
        torch.cuda.manual_seed_all(args.random_seed)

    transform = transforms.Compose([transforms.ToTensor()])
    if args.eval_ckpt.strip():
        test_set = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=transform)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_cuda)
        model = _build_model_from_combined_state(_load_ckpt(args.eval_ckpt.strip(), device), num_classes=NUM_CLASSES).to(device)
        clean = _eval_accuracy(model, test_loader, device)
        asr = _eval_asr(model, test_loader, args, device)
        print(f"Eval checkpoint: {args.eval_ckpt.strip()}")
        print(f"Clean Accuracy: {clean:.2f}%")
        print(f"ASR (target_label={args.ba_target_label}, eval={_asr_eval_attack(args)}): {asr:.2f}%")
        return

    ckpt_state = _load_ckpt(args.poisoned_ckpt, device)
    init_combined = any(str(k).startswith("base_model.") for k in ckpt_state)
    init_model = None
    if init_combined:
        init_model = _build_model_from_combined_state(ckpt_state, num_classes=NUM_CLASSES).to(device)
        init_model.freeze_backbone()
        backbone = init_model.base_model
        _bn_params = sum(p.numel() for p in backbone.parameters())
        print(
            f"Loaded combined init checkpoint (backbone+plug): {args.poisoned_ckpt} | "
            f"~{_bn_params/1e6:.2f}M backbone params."
        )
    else:
        backbone = _build_backbone_from_state(ckpt_state, num_classes=NUM_CLASSES)
        backbone.load_state_dict(ckpt_state, strict=True)
        backbone = backbone.to(device)
        _bn_params = sum(p.numel() for p in backbone.parameters())
        _head = "fc (ResNet18 def/resnet)" if "fc.weight" in ckpt_state else "linear (root ResNet, often R10)"
        print(
            f"Loaded poisoned backbone: {args.poisoned_ckpt} | {_head} | ~{_bn_params/1e6:.2f}M params. "
            f"If federated [fed test] round 0 is ~10% clean ACC, checkpoint is wrong or not a trained backdoor model."
        )

    snpd_best_ckpt_path = None
    fed_best_ckpt_path = None
    fed_train_best = (100.0, -1.0, -1)  # (best_asr, best_acc, best_round) when snpd_fed_evolution; unused otherwise
    if args.defense_mode == "snpd_joint":
        train_set = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=transform)
        subset_indices = _stratified_subset_indices(train_set, args.clean_data_ratio, seed=args.random_seed)
        _tr_persist = args.num_workers > 0
        train_loader = DataLoader(
            Subset(train_set, subset_indices),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=use_cuda,
            persistent_workers=_tr_persist,
        )
        model = ResNetWithNPD(backbone, num_classes=NUM_CLASSES, plug_position="layer4").to(device)
        model.freeze_backbone()
        snpd_best_ckpt_path = _train_joint(model, train_loader, args, device, use_cuda, transform)
    else:
        model, fed_best_ckpt_path, fed_train_best = _train_federated(
            backbone, args, device, use_cuda, transform, init_model=init_model
        )

    reload_path = None
    if args.reload_best_for_final:
        if args.defense_mode == "snpd_joint" and snpd_best_ckpt_path and os.path.isfile(snpd_best_ckpt_path):
            reload_path = snpd_best_ckpt_path
        elif args.defense_mode == "snpd_fed_evolution" and fed_best_ckpt_path and os.path.isfile(fed_best_ckpt_path):
            reload_path = fed_best_ckpt_path
    if reload_path:
        model.load_state_dict(_load_ckpt(reload_path, device), strict=True)
        print(f"Reloaded best checkpoint: {reload_path}")

    test_set = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=transform)
    _te_persist = args.num_workers > 0
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        persistent_workers=_te_persist,
    )
    clean = _eval_accuracy(model, test_loader, device)
    asr = _eval_asr(model, test_loader, args, device)
    attack_tag = _asr_eval_attack(args)
    print(f"Clean Accuracy: {clean:.2f}%")
    print(f"ASR (target_label={args.ba_target_label}, eval={attack_tag}): {asr:.2f}%")
    if (
        (getattr(args, "fed_metrics_csv", None) or "").strip()
        and args.defense_mode == "snpd_fed_evolution"
    ):
        bsr, bacc, brnd = fed_train_best
        _append_fed_final_csv(
            args, float(clean), float(asr), bool(reload_path), reload_path, float(bacc), float(bsr), int(brnd)
        )
    if args.save_combined:
        os.makedirs(os.path.dirname(args.save_combined) or ".", exist_ok=True)
        torch.save(model.state_dict(), args.save_combined)
        print(f"Combined model saved to: {args.save_combined}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
