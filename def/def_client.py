"""
Client management and data partitioning utilities.

This module provides:
- Basic, personalized, and malicious client implementations.
- Dirichlet non-IID partitioning.
- Class-coverage-based trusted-client selection.
- Distribution-matching client selection using KL, reverse KL, JS, TV,
  beam search, and class entropy.
- Assignment of malicious clients while excluding protected clients.

The module is designed to be imported by the federated training pipeline.
It does not download datasets, create local directories, or launch training
when imported.
"""

from __future__ import annotations

import copy
import functools
import warnings
from typing import Callable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch


def enable_mix_precision(func: Callable) -> Callable:
    """Compatibility decorator retained for existing client integrations."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _make_grad_scaler(device: torch.device):
    enabled = device.type == "cuda"
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


class BasicClient:
    """A standard federated client with one local model and optimizer."""

    def __init__(
        self,
        local_model: torch.nn.Module,
        train_dataloader,
        test_dataloader,
        loss_func: Callable,
        optimizer: Callable,
        device: Optional[torch.device] = None,
    ):
        self.cid = None
        self.local_model = local_model
        self.device = torch.device(device) if device is not None else _model_device(local_model)
        self.local_model.to(self.device)
        self.local_model.device = self.device

        self.local_dataloader = train_dataloader
        self.test_dataloader = test_dataloader
        self.fetch = iter(self.local_dataloader)

        self.optimizer = optimizer(self.local_model.parameters())
        self.loss_func = loss_func
        self.scaler = _make_grad_scaler(self.device)

        self.client_info = {}
        self.training_info = {}
        self.registered_funcs = {}
        self.upload_state_dict = None

    def init_round(self) -> None:
        self.training_info.clear()
        self.fetch = iter(self.local_dataloader)

    def receive_model(self, global_state_dict) -> None:
        self.local_model.load_state_dict(global_state_dict, strict=False)
        self.call_registered_func("before_local_training")

    def upload_model(self):
        self.upload_state_dict = self.local_model.state_dict()
        self.call_registered_func("before_upload_model")
        return self.upload_state_dict

    def local_update(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
