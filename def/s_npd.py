"""
SNPD 层：群智适应度 + npd 式联合训练。
- PlugLayer / ResNetWithNPD：插层与包装模型。
- TPGD：每 batch 生成对抗样本。
- snpd_npd_forward_pass：原始+对抗拼接，计算 loss_acc / loss_ra / loss_bce / loss_asr。
- train_epoch_snpd_joint：少量干净数据 + TPGD 对抗训练，多维度损失联合优化 SNPD。
- GeneticOptimizer：适应度可为仅 CE 或多维度损失（需传入 attacker 与 loss_weights）。
"""
from __future__ import annotations

import os
import sys
import torch
import torch.nn as nn
from torch.nn import functional as F
import torchvision
import torchvision.transforms as transforms
import numpy as np
import copy
import random
from torch.utils.data import Subset, DataLoader

# ---------- 客户端与数据划分：从 def_client 复用（保证脚本所在目录在 path 中） ----------
_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)
from def_client import BasicClient, PoisonClient, dirichlet_split, create_poison_func

# ========== 新增：NPD 相关模型定义 ==========
class PlugLayer(nn.Module):
    """插件层：1x1卷积，用于特征净化。可选通道 mask：z' = P(M ⊙ z)。"""
    def __init__(self, in_channels, use_channel_mask=False):
        super(PlugLayer, self).__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        # 初始化为单位矩阵
        nn.init.eye_(self.conv.weight.data[:, :, 0, 0])
        self.use_channel_mask = bool(use_channel_mask)
        if self.use_channel_mask:
            # sigmoid(2)≈0.88: near-identity but not saturated, so M can still drop.
            self.mask_logit = nn.Parameter(torch.full((in_channels, 1, 1), 2.0))

    def channel_mask(self):
        if not self.use_channel_mask:
            return None
        return torch.sigmoid(self.mask_logit)

    def forward(self, x):
        if self.use_channel_mask:
            x = self.channel_mask() * x
        return self.conv(x)

class ResNetWithNPD(nn.Module):
    """带有 NPD 插件的 ResNet，backbone 可冻结。兼容 .fc（def/resnet、torchvision）与 .linear（根目录 resnet）。"""
    def __init__(self, base_model, num_classes=10, plug_position='layer4', use_channel_mask=False):
        super(ResNetWithNPD, self).__init__()
        self.base_model = base_model
        self.plug_position = plug_position

        # 分类头：def/resnet 与 torchvision 用 .fc，根目录 resnet 用 .linear
        self.classifier = getattr(base_model, 'fc', None) or getattr(base_model, 'linear', None)
        if self.classifier is None:
            raise AttributeError("base_model must have 'fc' or 'linear' (classifier)")

        if plug_position in ('layer4', 'fc'):
            self.feature_dim = self.classifier.in_features
        else:
            raise ValueError(f"Unsupported plug position: {plug_position}")

        # 插件层
        self.plug_layer = PlugLayer(self.feature_dim, use_channel_mask=use_channel_mask)

        # 是否使用插件（默认使用）
        self.use_plug = True
        # 根目录 resnet 无 .relu/.maxpool/.avgpool，用 F 内联；def/torchvision 有这些模块
        self._backbone_has_modules = hasattr(base_model, "relu") and hasattr(base_model, "avgpool")

    def forward(self, x):
        # 到 layer4 输出（兼容根 resnet 与 def/torchvision resnet）
        if self._backbone_has_modules:
            x = self.base_model.conv1(x)
            x = self.base_model.bn1(x)
            x = self.base_model.relu(x)
            x = self.base_model.maxpool(x)
        else:
            x = F.relu(self.base_model.bn1(self.base_model.conv1(x)))
        x = self.base_model.layer1(x)
        x = self.base_model.layer2(x)
        x = self.base_model.layer3(x)
        x = self.base_model.layer4(x)

        if self.use_plug:
            x = self.plug_layer(x)

        if self._backbone_has_modules:
            x = self.base_model.avgpool(x)
            x = torch.flatten(x, 1)
        else:
            x = F.avg_pool2d(x, 4)
            x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def forward_features(self, x):
        """返回 plug 之后、分类头之前的特征向量（用于特征空间对齐损失）。"""
        if self._backbone_has_modules:
            x = self.base_model.conv1(x)
            x = self.base_model.bn1(x)
            x = self.base_model.relu(x)
            x = self.base_model.maxpool(x)
        else:
            x = F.relu(self.base_model.bn1(self.base_model.conv1(x)))
        x = self.base_model.layer1(x)
        x = self.base_model.layer2(x)
        x = self.base_model.layer3(x)
        x = self.base_model.layer4(x)
        if self.use_plug:
            x = self.plug_layer(x)
        if self._backbone_has_modules:
            x = self.base_model.avgpool(x)
            x = torch.flatten(x, 1)
        else:
            x = F.avg_pool2d(x, 4)
            x = torch.flatten(x, 1)
        return x

    def freeze_backbone(self):
        """冻结 backbone 所有参数"""
        for name, param in self.named_parameters():
            if 'plug_layer' not in name:
                param.requires_grad = False


# ========== TPGD 对抗攻击（来自 npd.py，用于每 batch 生成对抗样本）==========
class TPGD:
    """Trojan Perturbation Gradient Descent，用于生成对抗样本并参与联合损失计算。"""
    def __init__(
        self,
        model,
        eps=0.03,
        eps_iter=0.006,
        steps=10,
        bounds=(0.0, 1.0),
        norm_level='inf',
        device='cuda',
        max_init: bool = False,
        hit_stop: float = 0.0,
    ):
        self.model = model
        self.eps = eps
        self.eps_iter = eps_iter
        self.steps = steps
        self.bounds = bounds
        self.norm_level = norm_level
        self.device = device
        self.max_init = bool(max_init)
        self.hit_stop = float(hit_stop or 0.0)

    def generate(self, inputs, target_labels):
        """生成对抗样本，使模型倾向于预测 target_labels。"""
        inputs = inputs.to(self.device)
        target_labels = target_labels.to(self.device)
        if self.max_init:
            # Official NPD L_inf: start at +eps (npd.py max_init).
            adv = torch.clamp(inputs + float(self.eps), self.bounds[0], self.bounds[1])
        else:
            adv = inputs.clone().detach() + torch.randn_like(inputs, device=self.device) * 0.001
            adv = torch.clamp(adv, self.bounds[0], self.bounds[1])
        criterion = nn.CrossEntropyLoss()
        for _ in range(self.steps):
            adv = adv.detach().requires_grad_(True)
            outputs = self.model(adv)
            loss = criterion(outputs, target_labels)
            self.model.zero_grad()
            loss.backward()
            grad = adv.grad.data
            if self.norm_level == 'inf':
                # Targeted PGD (NPD): descent on CE(adv, target_labels).
                adv = adv - self.eps_iter * grad.sign()
            delta = torch.clamp(adv - inputs, min=-self.eps, max=self.eps)
            adv = torch.clamp(inputs + delta, self.bounds[0], self.bounds[1])
            if self.hit_stop > 0.0:
                with torch.no_grad():
                    hit = (self.model(adv).argmax(dim=1) == target_labels).float().mean().item()
                if hit >= self.hit_stop:
                    break
        return adv.detach()


class FixedTauAttacker:
    """Use a frozen inverted tau as the simulated attack (no true trigger)."""

    def __init__(self, tau: torch.Tensor, bounds=(0.0, 1.0)):
        self.tau = tau.detach()
        self.bounds = bounds

    def generate(self, inputs, target_labels):
        tau = self.tau.to(device=inputs.device, dtype=inputs.dtype)
        return torch.clamp(inputs + tau, self.bounds[0], self.bounds[1]).detach()


def compute_adv_target_labels(
    logits: torch.Tensor,
    labels: torch.Tensor,
    adv_target_mode: str,
    generator: torch.Generator | None = None,
    global_target: int | None = None,
) -> torch.Tensor:
    """
    TPGD 目标类（batch）。npd：对真类 logits 置为强负后 argmax。
    npd_mode / nc_lite：全体样本冲向全局发现的攻击类；
    已是该类的样本回退到逐样本 npd。
    random_wrong：每样本 (labels + shift) % C，shift 在 1..C-1 上随机。
    """
    device = logits.device
    b = int(labels.shape[0])
    c = int(logits.shape[1])
    mode = (adv_target_mode or "npd").strip().lower()
    if mode == "npd":
        logits_mod = logits.clone()
        logits_mod[torch.arange(b, device=device), labels.long()] = -1e10
        return logits_mod.argmax(dim=1).long()
    if mode in ("npd_mode", "nc_lite"):
        if global_target is None:
            raise ValueError(f"{mode} requires global_target")
        g = int(global_target) % c
        out = torch.full((b,), g, device=device, dtype=torch.long)
        mask = labels.long() == g
        if bool(mask.any()):
            logits_mod = logits.clone()
            logits_mod[torch.arange(b, device=device), labels.long()] = -1e10
            out = torch.where(mask, logits_mod.argmax(dim=1).long(), out)
        return out
    if mode == "random_wrong":
        shift = torch.randint(1, c, (b,), device=device, generator=generator)
        return (labels.long() + shift) % c
    raise ValueError(f"Unknown adv_target_mode: {adv_target_mode!r}")


def snpd_npd_forward_pass(
    net,
    data,
    data_pert,
    labels,
    device,
    return_entropy_loss=False,
    return_feat_align_loss=False,
    target_lab_override: torch.Tensor | None = None,
):
    """
    多维度损失前向：原始数据与对抗样本拼接后计算 loss_acc / loss_ra / loss_bce / loss_asr；
    可选 loss_ent = -entropy(softmax(logits_pert))，最小化即最大化对抗样本上的预测不确定性；
    可选 loss_feat = || feat(clean) - feat(adv) ||^2（特征空间对齐），使对抗/触发样本经 plug 后特征逼近干净样本，利于泛化到未知触发器。
    返回顺序：acc, ra, bce, asr [, loss_ent] [, loss_feat]。
    """
    data_all = torch.cat([data, data_pert], dim=0)
    all_logits = net(data_all)
    n = data.shape[0]
    logits = all_logits[:n]
    logits_pert = all_logits[n:]
    orig_pred = logits.argmax(1)
    criterion = nn.CrossEntropyLoss()
    loss_acc = criterion(logits, labels)
    loss_ra = criterion(logits_pert, orig_pred)
    tmp_lab = torch.argsort(logits_pert, dim=1)[:, -2:]
    top1_pred = tmp_lab[:, -1]
    top2_pred = tmp_lab[:, -2]
    new_y = torch.where(top1_pred == labels, top2_pred, top1_pred)
    eps = 1e-12
    probs_pert = F.softmax(logits_pert, dim=1).clamp(min=eps, max=1 - eps)
    nll_loss = nn.NLLLoss(reduction='none')
    log_one_minus_probs = torch.log(1.0001 - probs_pert + eps)
    loss_bce = torch.mean(nll_loss(log_one_minus_probs, new_y))
    asr_idx = orig_pred if target_lab_override is None else target_lab_override.long()
    # NPD paper loss_4: suppress P(adv = simulated attack target). Pass target_lab_override.
    loss_asr = torch.mean(nll_loss(log_one_minus_probs, asr_idx))
    out = [loss_acc, loss_ra, loss_bce, loss_asr]
    if return_entropy_loss:
        ent = -(probs_pert * (probs_pert + eps).log()).sum(dim=1).mean()
        loss_ent = -ent
        out.append(loss_ent)
    if return_feat_align_loss:
        feat_clean = net.forward_features(data)
        feat_pert = net.forward_features(data_pert)
        loss_feat = ((feat_clean - feat_pert) ** 2).mean()
        out.append(loss_feat)
    return tuple(out)


def train_epoch_snpd_joint(
    net,
    dataloader,
    optimizer,
    attacker,
    device,
    epoch,
    loss_weights=None,
    loss_scales=None,
    use_entropy_loss=False,
    w_ent=0.0,
    s_ent=5.0,
    use_feat_align_loss=False,
    w_feat=0.0,
    s_feat=1.0,
    adv_target_mode: str = "npd",
    adv_target_generator: torch.Generator | None = None,
    adv_target_global: int | None = None,
    random_wrong_asr_draws: int = 1,
    w_unk_adv_ent: float = 0.0,
    fedprox_mu: float = 0.0,
    fedprox_ref: torch.Tensor | None = None,
):
    """
    使用少量干净数据 + 每 batch TPGD 对抗样本，拼接后多维度损失联合训练 SNPD 层。
    loss_weights: (w_acc, w_ra, w_bce, w_asr)；可选 loss_ent、loss_feat（特征对齐）。
    adv_target_* / random_wrong_asr_draws / w_unk_adv_ent：与 train_snpd_plug_and_eval 联邦/单机 SNPD 调用一致。
    fedprox_mu / fedprox_ref：FedProx 项 (μ/2)||w_plug - w^t||^2，w^t 为通信轮开始时服务器 plug（与 net 同 device，已 detach）。
    """
    if loss_weights is None:
        loss_weights = (1.0, 1.0, 1.0, 1.0)
    if loss_scales is None:
        loss_scales = (1.0, 5.0, 5.0, 10.0)
    w_acc, w_ra, w_bce, w_asr = loss_weights
    s_acc, s_ra, s_bce, s_asr = loss_scales
    net.base_model.eval()
    net.plug_layer.train()
    if hasattr(net, 'classifier'):
        net.classifier.eval()
    running = {'loss': 0.0, 'loss_acc': 0.0, 'loss_ra': 0.0, 'loss_bce': 0.0, 'loss_asr': 0.0, 'loss_ent': 0.0, 'loss_feat': 0.0}
    n_batches = 0
    draws = max(1, int(random_wrong_asr_draws or 1))
    w_ent_adv = float(w_unk_adv_ent or 0.0)
    for batch_idx, (data, labels) in enumerate(dataloader):
        data, labels = data.to(device), labels.to(device)
        data_copy = data.clone().detach()
        with torch.no_grad():
            logits = net(data_copy)
        mode = (adv_target_mode or "npd").strip().lower()
        multi = mode == "random_wrong" and draws > 1
        draw_range = draws if multi else 1

        def _rng_for_draw(d_off: int) -> torch.Generator:
            g = torch.Generator()
            if adv_target_generator is not None:
                r = torch.randint(0, 2**30 - 1, (1,), device="cpu", generator=adv_target_generator)
                g.manual_seed(int(r.item()) + d_off * 1009 + int(batch_idx) * 17)
            else:
                g.manual_seed(10007 + int(epoch) * 100003 + int(batch_idx) * 1009 + d_off * 17)
            return g

        optimizer.zero_grad()
        total_loss_t = None
        acc_m = ra_m = bce_m = asr_m = 0.0
        ent_run = feat_run = 0.0
        ent_n = feat_n = 0
        for d in range(draw_range):
            gen = _rng_for_draw(d) if multi else adv_target_generator
            with torch.no_grad():
                target_lab = compute_adv_target_labels(
                logits, labels, mode, generator=gen, global_target=adv_target_global
            )
            data_pert = attacker.generate(data_copy, target_lab)
            out = snpd_npd_forward_pass(
                net,
                data_copy,
                data_pert,
                labels,
                device,
                return_entropy_loss=use_entropy_loss,
                return_feat_align_loss=use_feat_align_loss,
                target_lab_override=target_lab,
            )
            loss_acc, loss_ra, loss_bce, loss_asr = out[0], out[1], out[2], out[3]
            piece = (
                w_acc * loss_acc / s_acc
                + w_ra * loss_ra / s_ra
                + w_bce * loss_bce / s_bce
                + w_asr * loss_asr / s_asr
            )
            idx = 4
            if use_entropy_loss and len(out) > idx:
                loss_ent = out[idx]
                piece = piece + w_ent * loss_ent / s_ent
                ent_run += float(loss_ent.detach().item())
                ent_n += 1
                idx += 1
            if use_feat_align_loss and len(out) > idx:
                loss_feat = out[idx]
                piece = piece + w_feat * loss_feat / s_feat
                feat_run += float(loss_feat.detach().item())
                feat_n += 1
            if w_ent_adv > 0.0 and mode == "random_wrong":
                logits_pert = net(data_pert)
                probs = F.softmax(logits_pert, dim=1)
                eps = 1e-12
                ent = -(probs * (probs + eps).log()).sum(dim=1).mean()
                piece = piece + w_ent_adv * (-ent)
            total_loss_t = piece if total_loss_t is None else (total_loss_t + piece)
            acc_m += float(loss_acc.detach().item())
            ra_m += float(loss_ra.detach().item())
            bce_m += float(loss_bce.detach().item())
            asr_m += float(loss_asr.detach().item())

        assert total_loss_t is not None
        total_loss_t = total_loss_t / float(draw_range)
        if fedprox_mu > 0.0 and fedprox_ref is not None:
            plug_w = net.plug_layer.conv.weight
            prox = 0.5 * float(fedprox_mu) * ((plug_w - fedprox_ref) ** 2).sum()
            total_loss_t = total_loss_t + prox
        total_loss_t.backward()
        optimizer.step()

        running['loss'] += float(total_loss_t.detach().item())
        running['loss_acc'] += acc_m / float(draw_range)
        running['loss_ra'] += ra_m / float(draw_range)
        running['loss_bce'] += bce_m / float(draw_range)
        running['loss_asr'] += asr_m / float(draw_range)
        if ent_n:
            running['loss_ent'] += ent_run / float(ent_n)
        if feat_n:
            running['loss_feat'] += feat_run / float(feat_n)
        n_batches += 1
    for k in running:
        running[k] /= max(n_batches, 1)
    return running


def train_epoch_plug_at(
    net,
    dataloader,
    optimizer,
    device,
    epoch,
    eps: float = 0.03,
    eps_iter: float = 0.006,
    steps: int = 18,
    fedprox_mu: float = 0.0,
    fedprox_ref: torch.Tensor | None = None,
):
    """Plug-in standard AT: untargeted PGD on the true label, then CE(F(x_adv), y).

    Same plug and frozen backbone as CAPP. No proxy target, no four-term purification loss.
    The attack gradient is taken only w.r.t. the input.
    """
    criterion = nn.CrossEntropyLoss()
    net.base_model.eval()
    if hasattr(net, "classifier"):
        net.classifier.eval()
    running = {"loss": 0.0, "loss_acc": 0.0, "loss_ra": 0.0, "loss_bce": 0.0, "loss_asr": 0.0}
    n_batches = 0
    for batch_idx, (data, labels) in enumerate(dataloader):
        data, labels = data.to(device), labels.to(device)
        net.eval()
        adv = data.detach()
        for _ in range(int(steps)):
            adv = adv.detach().requires_grad_(True)
            loss_atk = criterion(net(adv), labels)
            grad = torch.autograd.grad(loss_atk, adv)[0]
            adv = adv + float(eps_iter) * grad.sign()
            delta = torch.clamp(adv - data, min=-float(eps), max=float(eps))
            adv = torch.clamp(data + delta, 0.0, 1.0)
        adv = adv.detach()
        net.plug_layer.train()
        optimizer.zero_grad(set_to_none=True)
        logits = net(adv)
        loss = criterion(logits, labels)
        if fedprox_mu > 0.0 and fedprox_ref is not None:
            plug_w = net.plug_layer.conv.weight
            loss = loss + 0.5 * float(fedprox_mu) * ((plug_w - fedprox_ref) ** 2).sum()
        loss.backward()
        optimizer.step()
        lv = float(loss.detach().item())
        running["loss"] += lv
        running["loss_acc"] += lv
        n_batches += 1
    for k in running:
        running[k] /= max(n_batches, 1)
    return running


def train_epoch_plug_at_clean(
    net,
    dataloader,
    optimizer,
    device,
    epoch,
    eps: float = 0.03,
    eps_iter: float = 0.006,
    steps: int = 18,
    at_lambda: float = 1.0,
    fedprox_mu: float = 0.0,
    fedprox_ref: torch.Tensor | None = None,
):
    """Plug-in AT with a clean anchor: CE(F(x), y) + λ CE(F(x_adv), y).

    Untargeted PGD matches train_epoch_plug_at. λ multiplies only the adversarial
    term. Backbone and classifier stay frozen; only the plug is updated.
    """
    criterion = nn.CrossEntropyLoss()
    net.base_model.eval()
    if hasattr(net, "classifier"):
        net.classifier.eval()
    running = {"loss": 0.0, "loss_acc": 0.0, "loss_ra": 0.0, "loss_bce": 0.0, "loss_asr": 0.0}
    n_batches = 0
    lam = float(at_lambda)
    for batch_idx, (data, labels) in enumerate(dataloader):
        data, labels = data.to(device), labels.to(device)
        net.eval()
        adv = data.detach()
        for _ in range(int(steps)):
            adv = adv.detach().requires_grad_(True)
            loss_atk = criterion(net(adv), labels)
            grad = torch.autograd.grad(loss_atk, adv)[0]
            adv = adv + float(eps_iter) * grad.sign()
            delta = torch.clamp(adv - data, min=-float(eps), max=float(eps))
            adv = torch.clamp(data + delta, 0.0, 1.0)
        adv = adv.detach()
        net.plug_layer.train()
        optimizer.zero_grad(set_to_none=True)
        loss_clean = criterion(net(data), labels)
        loss_adv = criterion(net(adv), labels)
        loss = loss_clean + lam * loss_adv
        if fedprox_mu > 0.0 and fedprox_ref is not None:
            plug_w = net.plug_layer.conv.weight
            loss = loss + 0.5 * float(fedprox_mu) * ((plug_w - fedprox_ref) ** 2).sum()
        loss.backward()
        optimizer.step()
        running["loss"] += float(loss.detach().item())
        running["loss_acc"] += float(loss_clean.detach().item())
        running["loss_ra"] += float(loss_adv.detach().item())
        n_batches += 1
    for k in running:
        running[k] /= max(n_batches, 1)
    return running


def train_epoch_plug_ce_only(
    net,
    dataloader,
    optimizer,
    device,
    epoch,
    fedprox_mu: float = 0.0,
    fedprox_ref: torch.Tensor | None = None,
):
    """
    Plug-in fine-tuning baseline: L = CE(F*(x), y) on clean batches only.
    Backbone and classifier frozen; only plug_layer is trained.
    """
    criterion = nn.CrossEntropyLoss()
    net.base_model.eval()
    net.plug_layer.train()
    if hasattr(net, "classifier"):
        net.classifier.eval()
    running = {"loss": 0.0, "loss_acc": 0.0, "loss_ra": 0.0, "loss_bce": 0.0, "loss_asr": 0.0}
    n_batches = 0
    for batch_idx, (data, labels) in enumerate(dataloader):
        data, labels = data.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = net(data)
        loss = criterion(logits, labels)
        if fedprox_mu > 0.0 and fedprox_ref is not None:
            plug_w = net.plug_layer.conv.weight
            loss = loss + 0.5 * float(fedprox_mu) * ((plug_w - fedprox_ref) ** 2).sum()
        loss.backward()
        optimizer.step()
        lv = float(loss.detach().item())
        running["loss"] += lv
        running["loss_acc"] += lv
        n_batches += 1
    for k in running:
        running[k] /= max(n_batches, 1)
    return running


# ========== 遗传算法优化 NPD 层（适应度可基于多维度损失）==========
class GeneticOptimizer:
    """遗传算法优化器：适应度可在「仅 loss_acc」与「loss_acc+loss_ra+loss_bce+loss_asr[+loss_feat]」间切换。"""
    def __init__(self, model, dataloader, device, population_size=20, generations=50,
                 mutation_rate=0.1, crossover_rate=0.8, elitism=True,
                 attacker=None, loss_weights=(1.0, 1.0, 1.0, 1.0), max_batches_for_fitness=10,
                 use_feat_align_loss=False, w_feat=0.0):
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.pop_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism = elitism
        self.attacker = attacker
        self.loss_weights = loss_weights
        self.max_batches_for_fitness = max_batches_for_fitness
        self.use_feat_align_loss = use_feat_align_loss
        self.w_feat = w_feat

        self.weight_shape = model.plug_layer.conv.weight.shape
        self.num_params = np.prod(self.weight_shape)

    def _evaluate(self, individual):
        """适应度：若提供 attacker 则为多维度损失（acc+ra+bce+asr），否则为干净数据 CE 损失。"""
        with torch.no_grad():
            w = torch.tensor(individual, dtype=torch.float32, device=self.device).view(self.weight_shape)
            self.model.plug_layer.conv.weight.data.copy_(w)

        self.model.eval()
        if self.attacker is None:
            total_loss = 0.0
            total_samples = 0
            criterion = nn.CrossEntropyLoss(reduction='sum')
            with torch.no_grad():
                for data, labels in self.dataloader:
                    data, labels = data.to(self.device), labels.to(self.device)
                    outputs = self.model(data)
                    loss = criterion(outputs, labels)
                    total_loss += loss.item()
                    total_samples += labels.size(0)
            return total_loss / max(total_samples, 1)

        w_acc, w_ra, w_bce, w_asr = self.loss_weights
        total_loss_sum = 0.0
        n_batches = 0
        for batch_idx, (data, labels) in enumerate(self.dataloader):
            if batch_idx >= self.max_batches_for_fitness:
                break
            data, labels = data.to(self.device), labels.to(self.device)
            data_copy = data.clone().detach()
            with torch.no_grad():
                logits = self.model(data_copy)
                logits_mod = logits.clone()
                logits_mod[torch.arange(len(labels), device=self.device), labels] = -1e10
                target_lab = logits_mod.argmax(1)
            with torch.enable_grad():
                data_pert = self.attacker.generate(data_copy, target_lab)
            with torch.no_grad():
                out = snpd_npd_forward_pass(
                    self.model, data_copy, data_pert, labels, self.device,
                    return_feat_align_loss=self.use_feat_align_loss,
                    target_lab_override=target_lab)
                loss_acc, loss_ra, loss_bce, loss_asr = out[0], out[1], out[2], out[3]
                total_loss_sum += (w_acc * loss_acc.item() + w_ra * loss_ra.item() +
                                  w_bce * loss_bce.item() + w_asr * loss_asr.item())
                if self.use_feat_align_loss and len(out) > 4:
                    total_loss_sum += self.w_feat * out[4].item()
            n_batches += 1
        return total_loss_sum / max(n_batches, 1)

    def _initialize_population(self):
        """初始化种群：以当前权重为基础加噪声，或随机初始化"""
        current_weight = self.model.plug_layer.conv.weight.data.cpu().numpy().flatten()
        population = []
        for _ in range(self.pop_size):
            # 添加高斯噪声
            noise = np.random.normal(0, 0.01, size=current_weight.shape)
            individual = current_weight + noise
            population.append(individual)
        return population

    def _selection(self, population, fitness):
        """锦标赛选择"""
        selected = []
        for _ in range(self.pop_size):
            idx1, idx2 = random.sample(range(self.pop_size), 2)
            if fitness[idx1] < fitness[idx2]:
                selected.append(population[idx1])
            else:
                selected.append(population[idx2])
        return selected

    def _crossover(self, parent1, parent2):
        """均匀交叉"""
        if random.random() < self.crossover_rate:
            mask = np.random.randint(0, 2, size=parent1.shape).astype(bool)
            child1 = np.where(mask, parent1, parent2)
            child2 = np.where(mask, parent2, parent1)
            return child1, child2
        else:
            return parent1.copy(), parent2.copy()

    def _mutation(self, individual):
        """高斯变异"""
        if random.random() < self.mutation_rate:
            noise = np.random.normal(0, 0.01, size=individual.shape)
            individual += noise
        return individual

    def optimize(self):
        """执行遗传算法优化，返回最佳个体"""
        population = self._initialize_population()
        best_individual = None
        best_fitness = float('inf')

        for gen in range(self.generations):
            # 评估适应度
            fitness = [self._evaluate(ind) for ind in population]

            # 更新最优解
            for ind, fit in zip(population, fitness):
                if fit < best_fitness:
                    best_fitness = fit
                    best_individual = ind.copy()

            print(f"Generation {gen+1}: best loss = {best_fitness:.4f}")

            # 选择
            selected = self._selection(population, fitness)

            # 交叉生成下一代
            next_population = []
            if self.elitism:
                # 保留最优个体
                next_population.append(best_individual.copy())

            while len(next_population) < self.pop_size:
                parents = random.sample(selected, 2)
                child1, child2 = self._crossover(parents[0], parents[1])
                child1 = self._mutation(child1)
                child2 = self._mutation(child2)
                next_population.append(child1)
                if len(next_population) < self.pop_size:
                    next_population.append(child2)

            population = next_population[:self.pop_size]

        # 最终评估并返回最佳个体
        final_fitness = [self._evaluate(ind) for ind in population]
        for ind, fit in zip(population, final_fitness):
            if fit < best_fitness:
                best_fitness = fit
                best_individual = ind.copy()

        return best_individual, best_fitness

# ========== 主程序修改 ==========
def main():
    # 参数设置
    num_clients = 100
    alpha = 0.5               # 狄利克雷浓度，越小异构性越强
    clean_ratio = 0.8         # 干净数据比例（此处用于遗传算法，即每个客户端保留多少干净样本）
    batch_size = 32
    local_epochs = 1          # 每个客户端本地训练轮数（联邦学习用）
    num_rounds = 2            # 联邦通信轮数（示例）

    # 遗传算法参数
    ga_population = 20
    ga_generations = 30
    ga_mutation_rate = 0.1
    ga_crossover_rate = 0.8

    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载 CIFAR-10 数据集
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

    # 提取所有训练标签
    train_labels = np.array(trainset.targets)

    # 狄利克雷划分（生成每个客户端的样本索引）
    print("正在进行狄利克雷 Non-IID 划分...")
    client_indices = dirichlet_split(train_labels, num_clients, alpha)

    # 为每个客户端创建两个 DataLoader：
    #   - 完整 DataLoader（用于联邦学习，可能带投毒）
    #   - 干净 DataLoader（用于遗传算法训练 NPD，取该客户端的前 clean_ratio 比例样本）
    client_full_loaders = []   # 用于联邦学习（可能投毒）
    client_clean_loaders = []  # 用于 NPD 训练（干净）
    for indices in client_indices:
        # 完整子集
        subset_full = Subset(trainset, indices)
        loader_full = DataLoader(subset_full, batch_size=batch_size, shuffle=True, drop_last=False)
        client_full_loaders.append(loader_full)

        # 干净子集：从该客户端索引中随机选取 clean_ratio 比例的样本
        num_clean = int(len(indices) * clean_ratio)
        clean_indices = np.random.choice(indices, num_clean, replace=False)
        subset_clean = Subset(trainset, clean_indices)
        loader_clean = DataLoader(subset_clean, batch_size=batch_size, shuffle=True, drop_last=False)
        client_clean_loaders.append(loader_clean)

    # 全局测试集 DataLoader
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False)

    # 创建基础模型（例如 ResNet18）
    from torchvision.models import resnet18
    base_model = resnet18(num_classes=10)
    # 可选：加载预训练后门模型权重（若有）
    # attack_model_path = f"record/cifar10_resnet18_badnets10/attack_model.pth"
    # if os.path.exists(attack_model_path):
    #     base_model.load_state_dict(torch.load(attack_model_path, map_location=device)['state_dict'])

    # 为每个客户端创建带 NPD 的模型（共享 backbone，但插件层独立）
    client_models = []
    for i in range(num_clients):
        model = ResNetWithNPD(copy.deepcopy(base_model), num_classes=10, plug_position='layer4')
        model = model.to(device)
        model.freeze_backbone()   # 冻结 backbone，只训练插件层
        client_models.append(model)

    # ---------- 遗传算法训练每个客户端的 NPD 层 ----------
    print("开始使用遗传算法训练每个客户端的 NPD 层...")
    for i, (model, clean_loader) in enumerate(zip(client_models, client_clean_loaders)):
        print(f"\n--- 训练客户端 {i+1}/{num_clients} ---")
        ga = GeneticOptimizer(
            model=model,
            dataloader=clean_loader,
            device=device,
            population_size=ga_population,
            generations=ga_generations,
            mutation_rate=ga_mutation_rate,
            crossover_rate=ga_crossover_rate,
            elitism=True
        )
        best_weights, best_loss = ga.optimize()
        # 将最佳权重载入模型
        with torch.no_grad():
            w = torch.tensor(best_weights, dtype=torch.float32, device=device).view(model.plug_layer.conv.weight.shape)
            model.plug_layer.conv.weight.data.copy_(w)
        print(f"客户端 {i+1} 训练完成，最佳损失: {best_loss:.4f}")

    # ---------- 可选：联邦学习模拟（使用完整 DataLoader，可能带投毒）----------
    # 这里仅作为示例，实际可根据需要选择是否进行联邦学习
    print("\n开始联邦学习模拟...")
    # 创建投毒函数（用于联邦学习）
    poison_func = create_poison_func(clean_ratio, num_classes=10)

    # 为每个客户端创建 PoisonClient 实例，传入完整 DataLoader 和投毒函数
    clients = []
    for i, full_loader in enumerate(client_full_loaders):
        client = PoisonClient(
            local_model=client_models[i],  # 使用已训练好 NPD 的模型
            train_dataloader=full_loader,
            test_dataloader=test_loader,
            loss_func=torch.nn.CrossEntropyLoss(),
            optimizer=lambda params: torch.optim.SGD(params, lr=0.01),
            poison_func=poison_func
        )
        client.cid = i
        clients.append(client)

    # 联邦训练循环（简单示例）
    global_model = copy.deepcopy(base_model).to(device)
    for round_idx in range(num_rounds):
        print(f"\n--- 通信轮次 {round_idx+1} ---")
        selected_clients = clients

        # 只分发 backbone：global_model 是纯 ResNet，client.local_model 是 ResNetWithNPD
        global_state = global_model.state_dict()
        for client in selected_clients:
            client.local_model.base_model.load_state_dict(global_state, strict=True)

        # 客户端本地训练（联邦学习，使用完整 DataLoader 并可能投毒）
        for client in selected_clients:
            client.local_fine_tuning(iter_nums=local_epochs * (len(client.local_dataloader)))

        # 聚合模型（只聚合 backbone，从各客户端的 base_model 取 state_dict）
        total_samples = 0
        backbone_states = [client.local_model.base_model.state_dict() for client in selected_clients]
        sample_counts = [len(client.local_dataloader.dataset) for client in selected_clients]
        total_samples = sum(sample_counts)
        averaged_state = {}
        for key in backbone_states[0].keys():
            averaged_state[key] = sum(backbone_states[i][key] * sample_counts[i] for i in range(len(selected_clients))) / total_samples
        global_model.load_state_dict(averaged_state)

        # 在测试集上评估全局模型
        global_model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = global_model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        print(f"全局模型测试准确率: {100 * correct / total:.2f}%")

    print("\n程序运行完毕。")

if __name__ == "__main__":
    main()