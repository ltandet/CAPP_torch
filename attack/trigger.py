from __future__ import annotations

from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "GRID_TRIGGER_DEFAULTS",
    "Autoencoder",
    "badnets_trigger",
    "fba_pgd_perturb",
    "grid_trigger_adder",
    "make_fba_trigger",
]


GRID_TRIGGER_DEFAULTS = {
    "trigger_val": 1.0,
    "position": "left_top",
    "trigger_size": 3,
    "strategy": "paste",
}

_POSITIONS = ("left_top", "center", "random")
_STRATEGIES = ("paste", "blend")


def _as_size(trigger_size: Union[int, Sequence[int]]) -> tuple[int, int]:
    if isinstance(trigger_size, int):
        size = (trigger_size, trigger_size)
    else:
        size = tuple(int(v) for v in trigger_size)
        if len(size) != 2:
            raise ValueError("trigger_size must be an int or a (height, width) pair.")
    if size[0] <= 0 or size[1] <= 0:
        raise ValueError(f"trigger_size must be positive, got {size}.")
    return size[0], size[1]


def _build_trigger(
    trigger_val: Union[float, Sequence[float], torch.Tensor],
    batch_size: int,
    channels: int,
    size: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    height, width = size
    if isinstance(trigger_val, torch.Tensor):
        patch = trigger_val.to(device)
        if patch.ndim == 3:
            patch = patch.unsqueeze(0)
        return patch
    if isinstance(trigger_val, (int, float)):
        return torch.full(
            (batch_size, channels, height, width), float(trigger_val), device=device
        )
    values = torch.as_tensor(list(trigger_val), dtype=torch.float32, device=device)
    if values.numel() != channels * height * width:
        raise ValueError(
            "A per-channel trigger list must provide C*h*w values; "
            f"got {values.numel()} for C={channels}, size={size}."
        )
    return values.view(1, channels, height, width).repeat(batch_size, 1, 1, 1)


@torch.no_grad()
def grid_trigger_adder(
    data: torch.Tensor,
    label: torch.Tensor,
    target_label: int,
    poison_ratio: float,
    trigger_val: Union[float, Sequence[float], torch.Tensor] = 1.0,
    position: str = "left_top",
    trigger_size: Union[int, Sequence[int]] = 3,
    strategy: str = "paste",
    blend_ratio: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(data, torch.Tensor) or data.ndim != 4:
        raise ValueError("data must be a 4D (B, C, H, W) tensor.")
    if not isinstance(label, torch.Tensor) or label.ndim != 1:
        raise ValueError("label must be a 1D (B,) tensor.")
    if data.shape[0] != label.shape[0]:
        raise ValueError("data and label must share the same batch size.")
    if position not in _POSITIONS:
        raise ValueError(f"position must be one of {_POSITIONS}, got {position!r}.")
    if strategy not in _STRATEGIES:
        raise ValueError(f"strategy must be one of {_STRATEGIES}, got {strategy!r}.")
    if not 0.0 <= float(poison_ratio) <= 1.0:
        raise ValueError(f"poison_ratio must be in [0, 1], got {poison_ratio}.")

    batch_size, channels, height, width = data.shape
    patch_h, patch_w = _as_size(trigger_size)
    if patch_h > height or patch_w > width:
        raise ValueError(
            f"trigger_size {(patch_h, patch_w)} does not fit a {height}x{width} image."
        )

    if float(poison_ratio) <= 0.0:
        return data, label

    poison_mask = torch.rand(batch_size, device=label.device) <= float(poison_ratio)
    if not bool(poison_mask.any()):
        return data, label

    if position == "left_top":
        top, left = 0, 0
    elif position == "center":
        top = height // 2 - patch_h // 2
        left = width // 2 - patch_w // 2
    else:
        top = int(torch.randint(0, height - patch_h + 1, (1,)).item())
        left = int(torch.randint(0, width - patch_w + 1, (1,)).item())

    patch = _build_trigger(trigger_val, batch_size, channels, (patch_h, patch_w), data.device)

    poison_data = data.clone()
    region = (slice(None), slice(None), slice(top, top + patch_h), slice(left, left + patch_w))
    if strategy == "paste":
        poison_data[region] = patch
    else:
        poison_data[region] = (1.0 - float(blend_ratio)) * poison_data[region] + float(
            blend_ratio
        ) * patch

    mask = poison_mask.view(-1, 1, 1, 1).to(poison_data.dtype)
    poison_data = mask * poison_data + (1.0 - mask) * data

    target = torch.as_tensor(int(target_label), dtype=label.dtype, device=label.device)
    poison_label = torch.where(poison_mask, target, label)
    return poison_data, poison_label



_BADNETS_POSITIONS = ("bottom_right", "bottom_left", "top_left", "top_right")


def badnets_trigger(
    images: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    *,
    size: Union[int, Sequence[int]] = 4,
    value: float = 1.0,
    position: str = "bottom_right",
) -> torch.Tensor:
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise ValueError("images must be a 4D (B, C, H, W) tensor.")
    if position not in _BADNETS_POSITIONS:
        raise ValueError(f"position must be one of {_BADNETS_POSITIONS}, got {position!r}.")

    batch, _, height, width = images.shape
    patch_h, patch_w = _as_size(size)
    if patch_h > height or patch_w > width:
        raise ValueError(f"size {(patch_h, patch_w)} does not fit a {height}x{width} image.")

    top = 0 if position.startswith("top") else height - patch_h
    left = 0 if position.endswith("left") else width - patch_w

    triggered = images.clone()
    triggered[:, :, top : top + patch_h, left : left + patch_w] = float(value)
    return triggered


class Autoencoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.Conv2d(16, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def fba_pgd_perturb(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    eps: float = 4.0 / 255.0,
    alpha: float = 4.0 / 255.0,
    steps: int = 1,
    random_start: bool = True,
) -> torch.Tensor:
    if int(steps) < 1:
        raise ValueError("steps must be at least 1.")
    if random_start:
        adv = images + torch.zeros_like(images).uniform_(-float(eps), float(eps))
        adv = torch.clamp(adv, 0.0, 1.0)
    else:
        adv = images.clone()

    for _ in range(int(steps)):
        adv = adv.detach().requires_grad_(True)
        loss = F.cross_entropy(model(adv), labels)
        grad, = torch.autograd.grad(loss, adv, retain_graph=False, create_graph=False)
        adv = adv.detach() + float(alpha) * torch.sign(grad)
        eta = torch.clamp(adv - images, -float(eps), float(eps))
        adv = torch.clamp(images + eta, 0.0, 1.0).detach()
    return adv


def make_fba_trigger(
    model: nn.Module,
    ae: Optional[nn.Module] = None,
    *,
    eps: float = 4.0 / 255.0,
    alpha: float = 4.0 / 255.0,
    steps: int = 1,
    ae_scale: float = 4.0 / 255.0,
    random_start: bool = True,
    clamp_sum: bool = False,
):
    model.eval()

    def trigger(images: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        if labels is None:
            with torch.no_grad():
                labels = model(images).argmax(dim=1)
        perturbed = fba_pgd_perturb(
            model,
            images,
            labels,
            eps=eps,
            alpha=alpha,
            steps=steps,
            random_start=random_start,
        )
        if ae is None:
            return perturbed
        with torch.no_grad():
            generator = torch.tanh(ae(images)) * float(ae_scale)
        triggered = perturbed + generator
        if clamp_sum:
            triggered = torch.clamp(triggered, 0.0, 1.0)
        return triggered

    return trigger
