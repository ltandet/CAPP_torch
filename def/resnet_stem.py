"""
ResNet with pluggable adapter layer (NPD style) in PyTorch.
Structure mimics resnet.py (MindSpore) and integrates Neural Polarizer (NPD) defense.

GTSRB：build_gtsrb_train_eval_loaders / train_gtsrb_resnet18（data/gtsrb，43 类），或 python def/resnet.py --mode npd

Reference:
[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    Deep Residual Learning for Image Recognition. arXiv:1512.03385
[2] Neural Polarizer: A Lightweight and Effective Backdoor Defense via Purifying Poisoned Features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """Basic residual block for ResNet-18/34 (expansion=1)"""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    """Bottleneck residual block for ResNet-50/101/152 (expansion=4)"""
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    """
    ResNet base class, mimicking the structure in MindSpore resnet.py.
    Args:
        block: type of residual block (BasicBlock or Bottleneck)
        layer_nums: number of blocks in each layer (list of 4)
        in_channels: input channels of each layer (list of 4)
        out_channels: output channels of each layer (list of 4)
        strides: stride of the first block in each layer (list of 4)
        num_classes: number of output classes
    """
    def __init__(self, block, layer_nums, in_channels, out_channels, strides, num_classes=10):
        super(ResNet, self).__init__()
        if not (len(layer_nums) == len(in_channels) == len(out_channels) == len(strides) == 4):
            raise ValueError("Length of layer_nums, in_channels, out_channels, strides must be 4.")

        self.block = block
        self.in_planes = 64

        # Initial convolution (same as MindSpore's conv7x7)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Residual layers
        self.layer1 = self._make_layer(block, out_channels[0], layer_nums[0], stride=strides[0])
        self.layer2 = self._make_layer(block, out_channels[1], layer_nums[1], stride=strides[1])
        self.layer3 = self._make_layer(block, out_channels[2], layer_nums[2], stride=strides[2])
        self.layer4 = self._make_layer(block, out_channels[3], layer_nums[3], stride=strides[3])

        # Global average pooling and classifier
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


# ----------------------------------------------------------------------
# NPD-style ResNet with pluggable adapter layer and frozen backbone
# ----------------------------------------------------------------------
class ResNet_npd(ResNet):
    """
    ResNet with an extra pluggable layer (1x1 conv + BN) inserted after the
    last convolutional stage. The backbone is frozen, only the plug layer is trainable.
    """
    def __init__(self, block, layer_nums, in_channels, out_channels, strides, num_classes=10, plug_position='layer4'):
        super(ResNet_npd, self).__init__(block, layer_nums, in_channels, out_channels, strides, num_classes)
        self.plug_position = plug_position

        # Determine the feature dimension after the last convolutional stage
        # For layer4, the output channels is out_channels[3] * block.expansion
        self.feature_channels = out_channels[3] * block.expansion

        # Plug layer: 1x1 conv + BN (same as original NPD paper)
        self.plug_layer = nn.Sequential(
            nn.Conv2d(self.feature_channels, self.feature_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.feature_channels)
        )

        # Initialize plug layer to approximate identity
        self._init_plug_layer()

        # Freeze backbone parameters (all except plug_layer)
        self._freeze_backbone()

    def _init_plug_layer(self):
        """Initialize plug layer: conv as identity, BN as affine(1,0)."""
        conv = self.plug_layer[0]
        bn = self.plug_layer[1]

        nn.init.zeros_(conv.weight)
        with torch.no_grad():
            # weight shape: (out_channels, in_channels, 1, 1)
            for i in range(conv.weight.size(0)):
                conv.weight[i, i, 0, 0] = 1.0

        nn.init.ones_(bn.weight)
        nn.init.zeros_(bn.bias)

    def _freeze_backbone(self):
        """Freeze all parameters except those in plug_layer."""
        for name, param in self.named_parameters():
            if 'plug_layer' not in name:
                param.requires_grad = False

    def forward(self, x):
        # Forward until the last convolutional stage (layer4)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)   # feature map, shape [B, C, H, W]

        # Apply plug layer
        x = self.plug_layer(x)

        # Global pooling and classification
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ----------------------------------------------------------------------
# Factory functions for plain ResNet (no plug, for training poisoned model)
# ----------------------------------------------------------------------
def resnet18(num_classes=10):
    """Plain ResNet-18 (MindSpore structure), for backdoor training then plug insertion."""
    return ResNet(BasicBlock,
                  layer_nums=[2, 2, 2, 2],
                  in_channels=[64, 64, 128, 256],
                  out_channels=[64, 128, 256, 512],
                  strides=[1, 2, 2, 2],
                  num_classes=num_classes)


# ----------------------------------------------------------------------
# Factory functions for standard ResNet variants (NPD style)
# ----------------------------------------------------------------------
def resnet18_npd(num_classes=10):
    """ResNet-18 with NPD plug layer"""
    return ResNet_npd(BasicBlock,
                      layer_nums=[2, 2, 2, 2],
                      in_channels=[64, 64, 128, 256],
                      out_channels=[64, 128, 256, 512],
                      strides=[1, 2, 2, 2],
                      num_classes=num_classes)

def resnet34_npd(num_classes=10):
    """ResNet-34 with NPD plug layer"""
    return ResNet_npd(BasicBlock,
                      layer_nums=[3, 4, 6, 3],
                      in_channels=[64, 64, 128, 256],
                      out_channels=[64, 128, 256, 512],
                      strides=[1, 2, 2, 2],
                      num_classes=num_classes)

def resnet50_npd(num_classes=10):
    """ResNet-50 with NPD plug layer"""
    return ResNet_npd(Bottleneck,
                      layer_nums=[3, 4, 6, 3],
                      in_channels=[64, 256, 512, 1024],
                      out_channels=[256, 512, 1024, 2048],
                      strides=[1, 2, 2, 2],
                      num_classes=num_classes)

def resnet101_npd(num_classes=10):
    """ResNet-101 with NPD plug layer"""
    return ResNet_npd(Bottleneck,
                      layer_nums=[3, 4, 23, 3],
                      in_channels=[64, 256, 512, 1024],
                      out_channels=[256, 512, 1024, 2048],
                      strides=[1, 2, 2, 2],
                      num_classes=num_classes)

def resnet152_npd(num_classes=10):
    """ResNet-152 with NPD plug layer"""
    return ResNet_npd(Bottleneck,
                      layer_nums=[3, 8, 36, 3],
                      in_channels=[64, 256, 512, 1024],
                      out_channels=[256, 512, 1024, 2048],
                      strides=[1, 2, 2, 2],
                      num_classes=num_classes)


# ----------------------------------------------------------------------
# GTSRB（data/gtsrb，43 类）：DataLoader 与训练入口
# ----------------------------------------------------------------------
def build_gtsrb_train_eval_loaders(
    data_root=None,
    batch_size=64,
    img_size=32,
    num_workers=0,
    pin_memory=False,
):
    """
    构建 GTSRB 训练/测试 DataLoader，见 gtsrb_data_prep.build_gtsrb_train_eval_loaders。
    """
    from gtsrb_data_prep import build_gtsrb_train_eval_loaders as _build

    return _build(
        data_root=data_root,
        batch_size=batch_size,
        img_size=img_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def train_gtsrb_resnet18(
    data_root=None,
    epochs=50,
    batch_size=64,
    lr=0.05,
    mode="npd",
    device=None,
    num_workers=0,
):
    """
    在本模块 MindSpore 风格 ResNet-18 上训练 GTSRB。
    mode: 'full' — 训练 resnet18 全部参数；'npd' — 仅训练 resnet18_npd 的 plug_layer（backbone 冻结）。
    """
    import torch

    from gtsrb_data_prep import (
        NUM_CLASSES_GTSRB,
        build_gtsrb_train_eval_loaders,
        run_gtsrb_classification_training,
    )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    pin = device.type == "cuda"
    train_loader, test_loader = build_gtsrb_train_eval_loaders(
        data_root=data_root,
        batch_size=batch_size,
        img_size=32,
        num_workers=num_workers,
        pin_memory=pin,
    )
    if mode == "full":
        model = resnet18(num_classes=NUM_CLASSES_GTSRB)
    elif mode == "npd":
        model = resnet18_npd(num_classes=NUM_CLASSES_GTSRB)
    else:
        raise ValueError("mode 应为 'full' 或 'npd'")

    run_gtsrb_classification_training(
        model, train_loader, test_loader, device, epochs=epochs, lr=lr
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="GTSRB 上训练本文件的 ResNet-18（full / npd）")
    p.add_argument("--data_root", type=str, default=None, help="默认 <项目>/data/gtsrb")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--mode", type=str, default="npd", choices=("full", "npd"))
    p.add_argument("--device", type=str, default=None, help="如 cuda:0 或 cpu；默认自动")
    p.add_argument("--num_workers", type=int, default=0)
    args = p.parse_args()
    train_gtsrb_resnet18(
        data_root=args.data_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        mode=args.mode,
        device=args.device,
        num_workers=args.num_workers,
    )