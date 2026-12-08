"""CAPP/SNPD training with strict train-validation-test separation.

The federated paper protocol is preserved: CIFAR-10 training data are partitioned
into Dirichlet non-IID clients; trusted clients are selected using training labels;
trusted clients optimize only the plug-in with TPGD and the NPD-aligned four-loss
SNPD objective; the server aggregates plug-in parameters with sample-weighted FedAvg.

Data protocol:
- Training: client partitioning, trusted-client selection, TPGD, SNPD losses,
  local optimization, and server aggregation use CIFAR-10 train=True only.
- Validation: a per-class holdout is carved from each client's training shard;
  it is used only for checkpoint selection by aggregated clean validation CE.
- Test: CIFAR-10 train=False is loaded only after training/checkpoint selection
  and evaluated once. It is never used for gradients, client selection, aggregation,
  hyperparameter selection, early stopping, or checkpoint selection.

Paper preset: 100 clients, 10 trusted clients, 60 rounds, 5 local epochs,
coverage-aware greedy trusted-client selection, and FedAvg.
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
