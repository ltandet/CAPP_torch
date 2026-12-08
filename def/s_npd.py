from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "PlugLayer",
    "ResNetWithNPD",
    "TPGD",
    "FixedTauAttacker",
    "compute_proxy_targets",
    "purification_losses",
    "train_epoch_snpd_joint",
    "train_epoch_plug_at",
    "train_epoch_plug_at_clean",
    "train_epoch_plug_ce_only",
]


LOSS_KEYS = ("loss", "loss_clean", "loss_cons", "loss_err", "loss_proxy")


class PlugLayer(nn.Module):
    def __init__(self, in_channels: int, use_channel_mask: bool = False) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        with torch.no_grad():
            nn.init.eye_(self.conv.weight[:, :, 0, 0])

        self.use_channel_mask = bool(use_channel_mask)
        if self.use_channel_mask:
            self.mask_logit = nn.Parameter(torch.full((in_channels, 1, 1), 2.0))

    def channel_mask(self) -> Optional[torch.Tensor]:
        if not self.use_channel_mask:
            return None
        return torch.sigmoid(self.mask_logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_channel_mask:
            x = x * self.channel_mask()
        return self.conv(x)


class ResNetWithNPD(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        num_classes: int = 10,
        plug_position: str = "layer4",
        use_channel_mask: bool = False,
        pool_size: int = 4,
    ) -> None:
        super().__init__()

        if plug_position not in ("layer4", "fc"):
            raise ValueError(
                f"Unsupported plug_position {plug_position!r}; expected 'layer4' or 'fc'."
            )

        head_name, head = self._resolve_head(base_model)
        if int(head.out_features) != int(num_classes):
            raise ValueError(
                f"num_classes={num_classes} does not match the classifier "
                f"({head.out_features} outputs)."
            )

        self.base_model = base_model
        self.plug_position = plug_position
        self.num_classes = int(num_classes)
        self._head_name = head_name
        self.feature_dim = int(head.in_features)

        self.plug_layer = PlugLayer(self.feature_dim, use_channel_mask=use_channel_mask)
        self.use_plug = True
        self._pool_size = int(pool_size)

        self._has_stem_modules = all(
            hasattr(base_model, name) for name in ("relu", "maxpool", "avgpool")
        )

    @staticmethod
    def _resolve_head(model: nn.Module) -> Tuple[str, nn.Linear]:
        for name in ("fc", "linear"):
            head = getattr(model, name, None)
            if isinstance(head, nn.Linear):
                return name, head
        raise AttributeError(
            "base_model must expose a linear classifier as .fc or .linear."
        )

    @property
    def classifier(self) -> nn.Linear:
        return getattr(self.base_model, self._head_name)

    def _feature_map(self, x: torch.Tensor):
        b = self.base_model
        if self._has_stem_modules:
            x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        else:
            x = F.relu(b.bn1(b.conv1(x)))
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        return x

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        if self._has_stem_modules:
            x = self.base_model.avgpool(x)
        else:
            x = F.avg_pool2d(x, self._pool_size)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self._feature_map(x)
        if self.use_plug:
            z = self.plug_layer(z)
        return self.classifier(self._pool(z))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        z = self._feature_map(x)
        if self.use_plug:
            z = self.plug_layer(z)
        return self._pool(z)

    def freeze_backbone(self) -> None:
        for name, param in self.named_parameters():
            if "plug_layer" not in name:
                param.requires_grad = False
        self.base_model.eval()

    def plug_numel(self) -> int:
        return sum(int(p.numel()) for p in self.plug_layer.parameters())

    def trainable_numel(self) -> int:
        return sum(int(p.numel()) for p in self.parameters() if p.requires_grad)


# Proxy targets and targeted perturbation (Eq. 13 and Eq. 14)
def _cpu_generator(provided: Optional[torch.Generator], epoch: int) -> Optional[torch.Generator]:
    if provided is not None and provided.device.type == "cpu":
        return provided
    gen = torch.Generator()
    gen.manual_seed(10007 + 100003 * int(epoch))
    return gen


def compute_proxy_targets(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mode: str = "npd",
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    mode = (mode or "npd").strip().lower()
    labels = labels.long().view(-1)

    if mode == "npd":
        masked = logits.clone()
        masked.scatter_(1, labels.view(-1, 1), torch.finfo(logits.dtype).min)
        return masked.argmax(dim=1)

    if mode == "random_wrong":
        num_classes = int(logits.shape[1])
        shift = torch.randint(1, num_classes, (int(labels.numel()),), generator=generator)
        return (labels + shift.to(labels.device)) % num_classes

    raise ValueError(f"Unknown proxy-target mode {mode!r}; expected 'npd' or 'random_wrong'.")


class TPGD:
    def __init__(
        self,
        model: nn.Module,
        eps: float = 8.0 / 255.0,
        eps_iter: Optional[float] = None,
        steps: int = 10,
        bounds: Tuple[float, float] = (0.0, 1.0),
        norm_level: str = "inf",
        device: Optional[torch.device] = None,
        init: str = "clean",
        hit_stop: float = 0.0,
    ) -> None:
        self.model = model
        self.eps = float(eps)
        # Eq. 14 uses alpha_p = eps / 4 unless a step size is given explicitly.
        self.eps_iter = self.eps / 4.0 if eps_iter is None else float(eps_iter)
        self.steps = int(steps)
        self.bounds = (float(bounds[0]), float(bounds[1]))
        self.norm_level = str(norm_level).strip().lower()
        if self.norm_level != "inf":
            raise ValueError(f"Unsupported norm_level {norm_level!r}; only 'inf' is implemented.")
        self.device = torch.device(device) if device is not None else _module_device(model)

        self.init = str(init).strip().lower()
        if self.init not in ("clean", "noise", "max"):
            raise ValueError(f"Unknown init {init!r}; expected 'clean', 'noise', or 'max'.")
        self.hit_stop = float(hit_stop or 0.0)

    def generate(self, inputs: torch.Tensor, target_labels: torch.Tensor) -> torch.Tensor:
        inputs = inputs.detach().to(self.device)
        target = target_labels.detach().to(self.device).long().view(-1)

        if self.init == "noise":
            adv = inputs + torch.randn_like(inputs) * 1e-3
        elif self.init == "max":
            adv = inputs + self.eps
        else:
            adv = inputs.clone()
        adv = adv.clamp(*self.bounds).detach()

        for _ in range(self.steps):
            adv = adv.detach().requires_grad_(True)
            with torch.enable_grad():
                loss = F.cross_entropy(self.model(adv), target)
            grad = torch.autograd.grad(loss, adv, create_graph=False, retain_graph=False)[0]
            adv = adv.detach() - self.eps_iter * grad.sign()

            delta = (adv - inputs).clamp(-self.eps, self.eps)
            adv = (inputs + delta).clamp(*self.bounds).detach()

            if self.hit_stop > 0.0:
                with torch.no_grad():
                    hit = (self.model(adv).argmax(dim=1) == target).float().mean().item()
                if hit >= self.hit_stop:
                    break

        return adv


class FixedTauAttacker:
    def __init__(self, tau: torch.Tensor, bounds: Tuple[float, float] = (0.0, 1.0)) -> None:
        self.tau = tau.detach()
        self.bounds = (float(bounds[0]), float(bounds[1]))

    def generate(self, inputs: torch.Tensor, target_labels: torch.Tensor) -> torch.Tensor:
        tau = self.tau.to(device=inputs.device, dtype=inputs.dtype)
        return (inputs + tau).clamp(*self.bounds).detach()


def _module_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _hold_frozen_path_in_eval(net: ResNetWithNPD) -> None:
    net.base_model.eval()
    net.classifier.eval()
    net.plug_layer.train()


# Purification loss (Eq. 15 to Eq. 19)
def purification_losses(
    net: ResNetWithNPD,
    data: torch.Tensor,
    data_pert: torch.Tensor,
    labels: torch.Tensor,
    proxy_targets: torch.Tensor,
    eps0: float = 1e-12,
    return_entropy: bool = False,
    return_feat_align: bool = False,
):
    labels = labels.long().view(-1)
    targets = proxy_targets.long().view(-1)
    n = int(data.shape[0])

    logits = net(torch.cat([data, data_pert], dim=0))
    logits_clean = logits[:n]
    logits_pert = logits[n:]

    # Eq. 16: clean-task preservation on the clean input.
    loss_clean = F.cross_entropy(logits_clean, labels)
    # Eq. 17: consistency of the perturbed prediction with the ground truth.
    loss_cons = F.cross_entropy(logits_pert, labels)

    rows = torch.arange(n, device=logits.device)
    p_clean = F.softmax(logits_clean, dim=1)[rows, targets].clamp(0.0, 1.0)
    p_pert = F.softmax(logits_pert, dim=1)[rows, targets].clamp(0.0, 1.0)

    # Eq. 18: suppress the proxy class on the clean forward pass.
    loss_err = -torch.log1p(-p_clean + float(eps0)).mean()
    # Eq. 19: suppress the proxy class on the perturbed forward pass.
    loss_proxy = -torch.log1p(-p_pert + float(eps0)).mean()

    out = [loss_clean, loss_cons, loss_err, loss_proxy]

    if return_entropy:
        probs = F.softmax(logits_pert, dim=1).clamp_min(float(eps0))
        out.append((probs * probs.log()).sum(dim=1).mean())
    if return_feat_align:
        out.append(((net.forward_features(data) - net.forward_features(data_pert)) ** 2).mean())

    return tuple(out)


def train_epoch_snpd_joint(
    net: ResNetWithNPD,
    dataloader,
    optimizer,
    attacker: TPGD,
    device: torch.device,
    epoch: int,
    loss_weights: Tuple[float, float, float, float] = (1.0, 0.5, 0.5, 1.0),
    adv_target_mode: str = "npd",
    adv_target_generator: Optional[torch.Generator] = None,
    eps0: float = 1e-12,
    use_entropy_loss: bool = False,
    w_ent: float = 0.0,
    use_feat_align_loss: bool = False,
    w_feat: float = 0.0,
) -> dict:
    lam1, lam2, lam3, lam4 = (float(w) for w in loss_weights)
    _hold_frozen_path_in_eval(net)

    totals = {key: 0.0 for key in LOSS_KEYS}
    totals["loss_ent"] = 0.0
    totals["loss_feat"] = 0.0
    n_batches = 0

    for data, labels in dataloader:
        data = data.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Eq. 13 reads the current plug-in, so it is evaluated before the step.
        with torch.no_grad():
            logits = net(data)
        targets = _proxy_targets_with(logits, labels, adv_target_mode, adv_target_generator, epoch)

        # Eq. 14. The perturbation is a constant with respect to the plug-in.
        data_pert = attacker.generate(data, targets)

        optimizer.zero_grad(set_to_none=True)
        terms = purification_losses(
            net,
            data,
            data_pert,
            labels,
            targets,
            eps0=eps0,
            return_entropy=use_entropy_loss,
            return_feat_align=use_feat_align_loss,
        )
        loss_clean, loss_cons, loss_err, loss_proxy = terms[0], terms[1], terms[2], terms[3]

        # Eq. 15.
        loss = lam1 * loss_clean + lam2 * loss_cons + lam3 * loss_err + lam4 * loss_proxy

        idx = 4
        if use_entropy_loss:
            loss = loss + float(w_ent) * terms[idx]
            totals["loss_ent"] += float(terms[idx].detach().item())
            idx += 1
        if use_feat_align_loss:
            loss = loss + float(w_feat) * terms[idx]
            totals["loss_feat"] += float(terms[idx].detach().item())

        loss.backward()
        optimizer.step()

        totals["loss"] += float(loss.detach().item())
        totals["loss_clean"] += float(loss_clean.detach().item())
        totals["loss_cons"] += float(loss_cons.detach().item())
        totals["loss_err"] += float(loss_err.detach().item())
        totals["loss_proxy"] += float(loss_proxy.detach().item())
        n_batches += 1

    for key in totals:
        totals[key] /= max(n_batches, 1)
    return totals


def _proxy_targets_with(logits, labels, mode, generator, epoch) -> torch.Tensor:
    name = (mode or "npd").strip().lower()
    gen = _cpu_generator(generator, epoch) if name == "random_wrong" else None
    return compute_proxy_targets(logits, labels, mode=name, generator=gen)


def _untargeted_pgd(net, data, labels, eps, eps_iter, steps) -> torch.Tensor:
    adv = data.detach()
    for _ in range(int(steps)):
        adv = adv.detach().requires_grad_(True)
        with torch.enable_grad():
            loss_atk = F.cross_entropy(net(adv), labels)
        grad = torch.autograd.grad(loss_atk, adv, create_graph=False, retain_graph=False)[0]
        adv = adv.detach() + float(eps_iter) * grad.sign()
        delta = (adv - data).clamp(-float(eps), float(eps))
        adv = (data + delta).clamp(0.0, 1.0).detach()
    return adv


def train_epoch_plug_at(
    net: ResNetWithNPD,
    dataloader,
    optimizer,
    device: torch.device,
    epoch: int = 0,
    eps: float = 8.0 / 255.0,
    eps_iter: Optional[float] = None,
    steps: int = 10,
) -> dict:
    step = float(eps) / 4.0 if eps_iter is None else float(eps_iter)
    _hold_frozen_path_in_eval(net)

    totals = {"loss": 0.0, "loss_clean": 0.0, "loss_adv": 0.0}
    n_batches = 0
    for data, labels in dataloader:
        data = data.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        adv = _untargeted_pgd(net, data, labels, eps, step, steps)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(adv), labels)
        loss.backward()
        optimizer.step()
        totals["loss"] += float(loss.detach().item())
        totals["loss_adv"] += float(loss.detach().item())
        n_batches += 1

    for key in totals:
        totals[key] /= max(n_batches, 1)
    return totals


def train_epoch_plug_at_clean(
    net: ResNetWithNPD,
    dataloader,
    optimizer,
    device: torch.device,
    epoch: int = 0,
    eps: float = 8.0 / 255.0,
    eps_iter: Optional[float] = None,
    steps: int = 10,
    at_lambda: float = 1.0,
) -> dict:
    step = float(eps) / 4.0 if eps_iter is None else float(eps_iter)
    lam = float(at_lambda)
    _hold_frozen_path_in_eval(net)

    totals = {"loss": 0.0, "loss_clean": 0.0, "loss_adv": 0.0}
    n_batches = 0
    for data, labels in dataloader:
        data = data.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        adv = _untargeted_pgd(net, data, labels, eps, step, steps)
        optimizer.zero_grad(set_to_none=True)
        loss_clean = F.cross_entropy(net(data), labels)
        loss_adv = F.cross_entropy(net(adv), labels)
        loss = loss_clean + lam * loss_adv
        loss.backward()
        optimizer.step()
        totals["loss"] += float(loss.detach().item())
        totals["loss_clean"] += float(loss_clean.detach().item())
        totals["loss_adv"] += float(loss_adv.detach().item())
        n_batches += 1

    for key in totals:
        totals[key] /= max(n_batches, 1)
    return totals


def train_epoch_plug_ce_only(
    net: ResNetWithNPD,
    dataloader,
    optimizer,
    device: torch.device,
    epoch: int = 0,
) -> dict:
    _hold_frozen_path_in_eval(net)

    totals = {"loss": 0.0, "loss_clean": 0.0}
    n_batches = 0
    for data, labels in dataloader:
        data = data.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(data), labels)
        loss.backward()
        optimizer.step()
        totals["loss"] += float(loss.detach().item())
        totals["loss_clean"] += float(loss.detach().item())
        n_batches += 1

    for key in totals:
        totals[key] /= max(n_batches, 1)
    return totals
