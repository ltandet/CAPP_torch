"""Local plug-in optimizer factory for CAPP.

Locked protocol (do not change when swapping the optimizer):
  poisoned model        = poisoned_resnet18.pth
  Before                = 79.11 / 91.53
  N                     = 100
  alpha                 = 0.1
  trusted clients       = 10
  client selection      = ilp_greedy_k
  client set            = fixed for a given seed
  fed aggregation       = FedAvg   # never fedadam / fedavgm
  repair rounds         = 60
  local epochs          = 4
  plug-in architecture  = unchanged
  loss                  = unchanged
  trigger-CE            = unchanged
  TPGD                  = unchanged
  rho                   = unchanged
  backbone              = frozen
  weight_decay          = 0

Only the constructor of the local plug optimizer changes. A new optimizer is
created for every (round, client). Adaptive moments are not kept across rounds.
"""
from __future__ import annotations

import torch

PLUG_OPTIMIZERS = ("sgd", "adam")


def build_plug_optimizer(model, optimizer_name: str, lr: float):
    """Build a local optimizer over plug_layer only. Call once per client-round."""
    name = str(optimizer_name or "sgd").strip().lower()
    params = model.plug_layer.parameters()
    lr = float(lr)

    if name == "sgd":
        return torch.optim.SGD(
            params,
            lr=lr,
            momentum=0.0,
            weight_decay=0.0,
            nesterov=False,
        )
    if name == "adam":
        return torch.optim.Adam(
            params,
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
        )
    if name in ("adabob", "diffgm"):
        raise ValueError(
            f"{name} is an optimizer-comparison baseline and is not included in this CAPP package. "
            f"The main experiment uses sgd. Expected one of {PLUG_OPTIMIZERS}."
        )
    raise ValueError(f"Unknown --plug_optimizer {optimizer_name!r}; expected one of {PLUG_OPTIMIZERS}")


def describe_plug_optimizer(optimizer, model) -> dict:
    """Diagnostics for the optimizer-robustness smoke checks."""
    n_opt = 0
    wds = []
    lrs = []
    for group in optimizer.param_groups:
        wds.append(float(group.get("weight_decay", 0.0) or 0.0))
        lrs.append(float(group.get("lr", 0.0) or 0.0))
        for p in group["params"]:
            n_opt += int(p.numel())
    n_plug = sum(int(p.numel()) for p in model.plug_layer.parameters())
    n_trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    n_backbone_grad = sum(
        int(p.numel())
        for name, p in model.named_parameters()
        if p.requires_grad and "plug_layer" not in name
    )
    return {
        "class": type(optimizer).__name__,
        "id": id(optimizer),
        "lr": lrs[0] if lrs else None,
        "weight_decay": wds[0] if wds else None,
        "n_opt_params": n_opt,
        "n_plug_params": n_plug,
        "n_trainable": n_trainable,
        "n_backbone_trainable": n_backbone_grad,
        "plug_only": n_opt == n_plug and n_trainable == n_plug and n_backbone_grad == 0,
    }
