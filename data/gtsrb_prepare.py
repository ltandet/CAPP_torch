"""
GTSRB 本地数据（data/gtsrb）上的联邦数据准备：与 def_client.py 一致。

流程:
  1) 从 GTSRB/Training 各子目录的 GT-*.csv 收集 (路径, ClassId)；
  2) dirichlet_split 按标签做 Non-IID 划分到各客户端；
  3) 可选 select_min_clients_for_class_coverage 选可信客户端（需 ortools，43 类）。

测试集: 使用 data/gtsrb/GT-final_test.csv 的 ClassId，图片在 GTSRB/Final_Test/Images/。

用法（项目根目录）:
  python def/gtsrb_data_prep.py --data_root data/gtsrb --num_clients 50 --dirichlet_alpha 0.5
  python def/gtsrb_data_prep.py --data_root data/gtsrb --ilp-demo --min_frac 0.05
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

_script_dir = os.path.dirname(os.path.abspath(__file__))
_pkg_dir = os.path.dirname(_script_dir)
_def_dir = os.path.join(_pkg_dir, "def")
if _def_dir not in sys.path:
    sys.path.insert(0, _def_dir)

from def_client import dirichlet_split, select_min_clients_for_class_coverage  # noqa: E402

NUM_CLASSES_GTSRB = 43


def default_gtsrb_root() -> str:
    return os.path.join(_pkg_dir, "data_files", "gtsrb")


def _read_training_gt_csv(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def load_gtsrb_train_paths_labels(data_root: str) -> Tuple[List[str], np.ndarray]:
    """
    扫描 data_root/GTSRB/Training/00xxx/GT-*.csv，返回全训练样本路径与 ClassId（0..42）。
    """
    train_root = os.path.join(data_root, "GTSRB", "Training")
    if not os.path.isdir(train_root):
        raise FileNotFoundError(f"未找到训练目录: {train_root}")

    paths: List[str] = []
    labels: List[int] = []
    for sub in sorted(os.listdir(train_root)):
        subdir = os.path.join(train_root, sub)
        if not os.path.isdir(subdir):
            continue
        gts = glob.glob(os.path.join(subdir, "GT-*.csv"))
        if not gts:
            continue
        rows = _read_training_gt_csv(gts[0])
        for row in rows:
            fn = row["Filename"].strip()
            cid = int(row["ClassId"])
            paths.append(os.path.join(subdir, fn))
            labels.append(cid)
    if not paths:
        raise RuntimeError(f"训练集为空，请检查 {train_root} 下是否有 GT-*.csv 与图片。")
    return paths, np.asarray(labels, dtype=np.int64)


def load_gtsrb_test_paths_labels(data_root: str) -> Tuple[List[str], np.ndarray]:
    """
    使用 data_root/GT-final_test.csv（含 ClassId），图片位于 GTSRB/Final_Test/Images/。
    """
    csv_path = os.path.join(data_root, "GT-final_test.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"未找到测试标注: {csv_path}")
    img_root = os.path.join(data_root, "GTSRB", "Final_Test", "Images")
    if not os.path.isdir(img_root):
        raise FileNotFoundError(f"未找到测试图片目录: {img_root}")

    rows = _read_training_gt_csv(csv_path)
    paths: List[str] = []
    labels: List[int] = []
    for row in rows:
        fn = row["Filename"].strip()
        cid = int(row["ClassId"])
        paths.append(os.path.join(img_root, fn))
        labels.append(cid)
    return paths, np.asarray(labels, dtype=np.int64)


class GTSRBPathsDataset(Dataset):
    """PIL 读 ppm，返回 Tensor 与 int64 标签。"""

    def __init__(self, paths: Sequence[str], labels: np.ndarray, transform=None):
        self.paths = list(paths)
        self.labels = labels.astype(np.int64, copy=False)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        from PIL import Image

        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        y = int(self.labels[idx])
        return img, y


def gtsrb_train_transform(img_size: int = 32):
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.3337, 0.3136, 0.3020),
                std=(0.2672, 0.2564, 0.2629),
            ),
        ]
    )


def build_gtsrb_train_eval_loaders(
    data_root: Optional[str] = None,
    batch_size: int = 64,
    img_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """
    从 data/gtsrb 构建全训练集与官方测试集的 DataLoader（43 类）。
    data_root 默认项目根下 data/gtsrb。
    """
    if data_root is None:
        data_root = default_gtsrb_root()
    data_root = os.path.abspath(data_root)
    train_paths, train_labels = load_gtsrb_train_paths_labels(data_root)
    test_paths, test_labels = load_gtsrb_test_paths_labels(data_root)
    tfm = gtsrb_train_transform(img_size)
    train_ds = GTSRBPathsDataset(train_paths, train_labels, transform=tfm)
    test_ds = GTSRBPathsDataset(test_paths, test_labels, transform=tfm)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader


def evaluate_gtsrb_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(inputs)
            pred = logits.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    return float(correct) / max(total, 1)


def run_gtsrb_classification_training(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 50,
    lr: float = 0.05,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    print_every: int = 1,
) -> None:
    """
    通用 GTSRB 分类训练：仅优化 requires_grad=True 的参数（全量或仅 NPD 插层均可）。
    """
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("没有可训练参数（requires_grad 全为 False）。")
    optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss()
    model.to(device)
    for epoch in range(epochs):
        model.train()
        running, n = 0.0, 0
        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
            running += loss.item() * labels.size(0)
            n += labels.size(0)
        scheduler.step()
        if print_every and (epoch + 1) % print_every == 0 or epoch == 0:
            train_loss = running / max(n, 1)
            acc = evaluate_gtsrb_accuracy(model, test_loader, device)
            print(f"epoch {epoch + 1}/{epochs}  train_loss={train_loss:.4f}  test_acc={acc * 100:.2f}%")


def build_client_train_loaders(
    train_dataset: Dataset,
    client_indices: Sequence[Sequence[int]],
    batch_size: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> List[DataLoader]:
    loaders = []
    for idx in client_indices:
        subset = Subset(train_dataset, list(idx))
        loaders.append(
            DataLoader(
                subset,
                batch_size=batch_size,
                shuffle=True,
                drop_last=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
        )
    return loaders


def prepare_gtsrb_federated(
    data_root: str,
    num_clients: int,
    dirichlet_alpha: float,
    seed: int,
    img_size: int = 32,
) -> Tuple[GTSRBPathsDataset, np.ndarray, List[List[int]]]:
    """
    返回: 全训练 Dataset、train_labels、client_indices（与 def_client.dirichlet_split 一致）。
    """
    np.random.seed(seed)
    paths, train_labels = load_gtsrb_train_paths_labels(data_root)
    tfm = gtsrb_train_transform(img_size)
    train_ds = GTSRBPathsDataset(paths, train_labels, transform=tfm)
    client_indices = dirichlet_split(train_labels, num_clients, dirichlet_alpha)
    return train_ds, train_labels, client_indices


def _print_split_summary(train_labels: np.ndarray, client_indices: List[List[int]], num_clients: int) -> None:
    print(f"训练样本数: {len(train_labels)}, 客户端数: {num_clients}, 类别数: {len(np.unique(train_labels))}")
    sizes = [len(c) for c in client_indices]
    print(f"每客户端样本量: min={min(sizes)}, max={max(sizes)}, mean={np.mean(sizes):.1f}")


def main():
    parser = argparse.ArgumentParser(description="GTSRB 联邦数据准备（Dirichlet + 可选 ILP 可信客户端）")
    parser.add_argument("--data_root", type=str, default=default_gtsrb_root(), help="含 GTSRB/ 与 GT-final_test.csv 的根目录")
    parser.add_argument("--num_clients", type=int, default=100)
    parser.add_argument("--dirichlet_alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--img_size", type=int, default=32)
    parser.add_argument(
        "--ilp-demo",
        action="store_true",
        help="在划分后运行 CP-SAT 最少可信客户端选择（需 pip install ortools）",
    )
    parser.add_argument("--min_frac", type=float, default=0.05)
    args = parser.parse_args()

    data_root = os.path.abspath(args.data_root)
    train_ds, train_labels, client_indices = prepare_gtsrb_federated(
        data_root,
        args.num_clients,
        args.dirichlet_alpha,
        args.seed,
        img_size=args.img_size,
    )
    _print_split_summary(train_labels, client_indices, args.num_clients)

    use_cuda = torch.cuda.is_available()
    loaders = build_client_train_loaders(
        train_ds,
        client_indices,
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=use_cuda,
    )
    print(f"已构建 {len(loaders)} 个客户端 DataLoader（示例 batch_size={args.batch_size}）。")

    if args.ilp_demo:
        try:
            selected, c, N_l, t = select_min_clients_for_class_coverage(
                client_indices,
                train_labels,
                min_frac=args.min_frac,
                num_classes=NUM_CLASSES_GTSRB,
            )
            union = c[selected].sum(axis=0)
            print(
                f"ILP: 最少 {len(selected)} 个可信客户端，min_frac={args.min_frac} "
                f"(各类覆盖下界 t 已满足)。"
            )
            print(f"  选中 id 前 40 个: {selected[:40]}{'...' if len(selected) > 40 else ''}")
            print(f"  并集每类样本数 min/max: {int(union.min())}/{int(union.max())}")
        except Exception as e:
            print(f"ILP 步骤失败: {e}")

    # 可选：测试集 DataLoader（用于联邦里共享评估）
    try:
        test_paths, test_labels = load_gtsrb_test_paths_labels(data_root)
        test_ds = GTSRBPathsDataset(test_paths, test_labels, transform=gtsrb_train_transform(args.img_size))
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=use_cuda,
        )
        print(f"测试集: {len(test_ds)} 张，已构造 test_loader。")
    except FileNotFoundError as e:
        print(f"跳过测试集: {e}")


if __name__ == "__main__":
    main()
