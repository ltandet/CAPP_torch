"""CIFAR-10 Clean ACC, ASR, and Eq. 29 DER for one checkpoint. No repo imports."""
import argparse
import os
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))

# ============================================================================
# MODEL INTERFACE
# Replace build_model() / load_model(ckpt_path) to load a different model.
# Edit CKPT_PATH, or override it with --ckpt.
# ============================================================================
CKPT_PATH = os.path.join("def", "poisoned_resnet18.pth")


def build_model(ckpt_path):
    state = _read_state(ckpt_path)
    num_classes = _num_classes(state)
    if any(k.startswith("base_model.") for k in state):
        return _build_model_from_combined_state(state, num_classes=num_classes)
    backbone = _build_backbone_from_state(state, num_classes=num_classes)
    backbone.load_state_dict(state, strict=True)
    return ResNetWithNPD(backbone, num_classes=num_classes, plug_position="layer4")


def load_model(ckpt_path):
    return build_model(ckpt_path)


# ============================================================================
# DATASET INTERFACE
# Replace get_test_loader() for another dataset.
# DATA_ROOT is the dataset root. NORMALIZE is applied after ToTensor
# (None means ToTensor only, which is the CIFAR-10 repair evaluation).
# BATCH_SIZE is the default; --batch_size overrides it.
# ============================================================================
DATA_ROOT = os.path.join(_HERE, "data")
NORMALIZE = None
BATCH_SIZE = 128


def get_test_loader(batch_size=None, data_root=None):
    if batch_size is None:
        batch_size = BATCH_SIZE
    if data_root is None:
        data_root = DATA_ROOT
    ops = [transforms.ToTensor()]
    if NORMALIZE is not None:
        ops.append(NORMALIZE)
    dataset = torchvision.datasets.CIFAR10(
        data_root, train=False, download=True, transform=transforms.Compose(ops)
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)


# Pre-repair CIFAR-10 pair used by Eq. 29. FBA target class is 0.
ACC_BEFORE = 79.11
ASR_BEFORE = 91.53
TARGET_LABEL = 0


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class CifarResNet(nn.Module):
    """Root resnet.py: 3x3 stem, no max-pool, classifier name is linear."""

    def __init__(self, block, num_blocks, input_channel=3, num_classes=10):
        super(CifarResNet, self).__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(input_channel, 64, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


class StemResNet(nn.Module):
    """def/resnet.py: 7x7 stem, max-pool, classifier name is fc."""

    def __init__(self, block, layer_nums, out_channels, strides, num_classes=10):
        super(StemResNet, self).__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, out_channels[0], layer_nums[0], stride=strides[0])
        self.layer2 = self._make_layer(block, out_channels[1], layer_nums[1], stride=strides[1])
        self.layer3 = self._make_layer(block, out_channels[2], layer_nums[2], stride=strides[2])
        self.layer4 = self._make_layer(block, out_channels[3], layer_nums[3], stride=strides[3])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(out_channels[3] * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def resnet18_cifar(num_classes=10):
    return CifarResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)


def resnet10_cifar(num_classes=10):
    return CifarResNet(BasicBlock, [1, 1, 1, 1], num_classes=num_classes)


def resnet18_stem(num_classes=10):
    return StemResNet(
        BasicBlock,
        layer_nums=[2, 2, 2, 2],
        out_channels=[64, 128, 256, 512],
        strides=[1, 2, 2, 2],
        num_classes=num_classes,
    )


class PlugLayer(nn.Module):
    def __init__(self, in_channels, use_channel_mask=False):
        super(PlugLayer, self).__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        nn.init.eye_(self.conv.weight.data[:, :, 0, 0])
        self.use_channel_mask = bool(use_channel_mask)
        if self.use_channel_mask:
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
    def __init__(self, base_model, num_classes=10, plug_position="layer4", use_channel_mask=False):
        super(ResNetWithNPD, self).__init__()
        self.base_model = base_model
        self.plug_position = plug_position
        self.classifier = getattr(base_model, "fc", None) or getattr(base_model, "linear", None)
        if self.classifier is None:
            raise AttributeError("base_model must have 'fc' or 'linear' (classifier)")
        if plug_position in ("layer4", "fc"):
            self.feature_dim = self.classifier.in_features
        else:
            raise ValueError(f"Unsupported plug position: {plug_position}")
        self.plug_layer = PlugLayer(self.feature_dim, use_channel_mask=use_channel_mask)
        self.use_plug = True
        self._backbone_has_modules = hasattr(base_model, "relu") and hasattr(base_model, "avgpool")

    def forward(self, x):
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


@torch.no_grad()
def grid_trigger_adder(data, label, target_label, poison_ratio, trigger_val=1., position="left_top", trigger_size=3,
                       strategy="paste", blend_ratio=0.5):
    batch_size, channel, height, width = data.size(0), data.size(1), data.size(2), data.size(3)
    trigger_size = [trigger_size for _ in range(2)] if isinstance(trigger_size, int) else trigger_size
    poison_mask = torch.rand(batch_size, device=label.device) <= poison_ratio
    if poison_mask.sum().item() == 0:
        return data, label
    poison_data, poison_label = data.clone(), torch.full([batch_size,], target_label, device=label.device)
    if position == "left_top":
        start_height, start_width = 0, 0
    elif position == "random":
        start_height, start_width = torch.randint(0, height - trigger_size[0] + 1, (1,)).item(), torch.randint(0, width - trigger_size[1] + 1, (1,)).item()
    elif position == "center":
        start_height, start_width = height // 2 - trigger_size[0] // 2, width // 2 - trigger_size[1] // 2
    if isinstance(trigger_val, float):
        trigger = torch.full((batch_size, channel, *trigger_size), trigger_val, device=label.device)
    elif isinstance(trigger_val, list):
        trigger = torch.Tensor(trigger_val).view(1, channel, *trigger_size).to(label.device).repeat(batch_size, 1, 1, 1)
    elif isinstance(trigger_val, torch.Tensor):
        trigger = trigger_val.to(label.device)
    if strategy == "paste":
        poison_data[:, :, start_height:start_height + trigger_size[0], start_width:start_width + trigger_size[1]] = trigger
    elif strategy == "blend":
        poison_data = (1 - blend_ratio) * poison_data + blend_ratio * trigger
    else:
        raise ValueError("strategy must be either 'paste' or 'blend'")
    poison_data = poison_mask.view(-1, 1, 1, 1).float() * poison_data + (~poison_mask.view(-1, 1, 1, 1)).float() * data
    poison_label = poison_mask.float() * poison_label + (~poison_mask).float() * label
    return poison_data, poison_label.to(torch.long)


TRIGGER_VALUE = 1.0
DBA_SUB_TRIGGER_SPECS = (
    (0, 2, 0, 2),
    (0, 2, 28, 30),
    (28, 30, 0, 2),
    (28, 30, 28, 30),
)


def apply_dba_full_trigger(data, value=TRIGGER_VALUE):
    out = data.clone()
    for rs, re, cs, ce in DBA_SUB_TRIGGER_SPECS:
        out[:, :, rs:re, cs:ce] = value
    return out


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


def _asr_eval_attack(args):
    return str(getattr(args, "asr_eval_attack", "grid") or "grid").strip().lower()


@torch.no_grad()
def evaluate_dba_asr(model, dataloader, *, target_label=0, max_batches=None):
    device = next(model.parameters()).device
    hits, total = 0, 0
    model.eval()
    for batch_idx, (inputs, labels) in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        inputs, labels = inputs.to(device), labels.to(device)
        mask = labels != target_label
        if mask.sum().item() == 0:
            continue
        x = apply_dba_full_trigger(inputs[mask])
        outputs = model(x)
        _, predicted = torch.max(outputs.data, 1)
        total += x.size(0)
        hits += (predicted == target_label).sum().item()
    return 100.0 * hits / max(total, 1)


def _eval_asr(model, dataloader, args, device, max_batches=None):
    attack = _asr_eval_attack(args)
    if attack == "dba":
        return evaluate_dba_asr(
            model,
            dataloader,
            target_label=int(args.ba_target_label),
            max_batches=max_batches,
        )
    poison_fn = partial(
        grid_trigger_adder,
        target_label=args.ba_target_label,
        poison_ratio=1.0,
        position="left_top",
    )
    return _eval_accuracy(model, dataloader, device, data_transform=poison_fn, max_batches=max_batches)


def der_eq29(acc, asr):
    d_asr = max(0.0, (ASR_BEFORE - float(asr)) / 100.0)
    d_acc = max(0.0, (ACC_BEFORE - float(acc)) / 100.0)
    return (1.0 + d_asr - d_acc) / 2.0


def _resolve(path):
    if os.path.isabs(path):
        return path
    return os.path.join(_HERE, path)


def _read_state(path):
    path = _resolve(path)
    if not os.path.isfile(path):
        raise SystemExit(f"Checkpoint not found: {path}")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            inner = obj.get(key)
            if isinstance(inner, dict) and any(torch.is_tensor(v) for v in inner.values()):
                obj = inner
                break
    if not isinstance(obj, dict):
        raise TypeError(f"Checkpoint is {type(obj).__name__}, not a state_dict.")
    tensors = {k: v for k, v in obj.items() if torch.is_tensor(v)}
    if not tensors:
        raise ValueError("Checkpoint dict has no tensors.")
    if any(k.startswith("module.") for k in tensors):
        tensors = {k[len("module."):] if k.startswith("module.") else k: v for k, v in tensors.items()}
    return tensors


def _num_classes(state):
    for key in ("linear.weight", "fc.weight", "base_model.linear.weight", "base_model.fc.weight"):
        if key in state:
            return int(state[key].shape[0])
    return 10


def _build_backbone_from_state(state, num_classes=10):
    if "fc.weight" in state:
        return resnet18_stem(num_classes=num_classes)
    if "linear.weight" in state:
        if "layer1.1.conv1.weight" in state:
            return resnet18_cifar(num_classes=num_classes)
        return resnet10_cifar(num_classes=num_classes)
    raise ValueError("Unrecognized checkpoint: no 'linear.weight' or 'fc.weight' in state_dict.")


def _build_model_from_combined_state(combined_state, num_classes=10):
    backbone_state = {k.replace("base_model.", ""): v for k, v in combined_state.items() if k.startswith("base_model.")}
    if not backbone_state:
        raise ValueError("combined_state has no 'base_model.*' keys.")
    use_mask = any(k.endswith("plug_layer.mask_logit") for k in combined_state)
    backbone = _build_backbone_from_state(backbone_state, num_classes=num_classes)
    model = ResNetWithNPD(backbone, num_classes=num_classes, plug_position="layer4", use_channel_mask=use_mask)
    model.load_state_dict(combined_state, strict=True)
    return model


def _device(name):
    if name == "cpu":
        return torch.device("cpu")
    if name.startswith("cuda"):
        return torch.device(name)
    return torch.device(f"cuda:{name}")


def main():
    parser = argparse.ArgumentParser(description="Clean ACC / ASR / DER for one checkpoint.")
    parser.add_argument("--ckpt", default=CKPT_PATH)
    parser.add_argument("--attack", choices=("fba", "dba"), default="fba")
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    device = _device(args.device)
    model = load_model(args.ckpt).to(device)
    model.eval()
    loader = get_test_loader(batch_size=args.batch_size)
    eval_args = argparse.Namespace(
        asr_eval_attack="dba" if args.attack == "dba" else "grid",
        ba_target_label=TARGET_LABEL,
    )
    acc = _eval_accuracy(model, loader, device)
    asr = _eval_asr(model, loader, eval_args, device)
    der = der_eq29(acc, asr)

    print(f"ckpt: {_resolve(args.ckpt)}")
    print(f"attack: {args.attack}")
    print(f"Clean ACC: {acc:.2f}%")
    print(f"ASR: {asr:.2f}%")
    print(f"DER: {der:.4f}  (Eq. 29 vs {ACC_BEFORE:.2f}/{ASR_BEFORE:.2f})")


if __name__ == "__main__":
    main()
