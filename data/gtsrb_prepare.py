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

from def_client import dirichlet_split, split_train_val

NUM_CLASSES_GTSRB = 43


def default_gtsrb_root() -> str:
    return os.path.join(_pkg_dir, "data_files", "gtsrb")


def _read_training_gt_csv(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def load_gtsrb_train_paths_labels(data_root: str) -> Tuple[List[str], np.ndarray]:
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


def _loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int, pin_memory: bool):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def build_gtsrb_train_val_loaders(
    data_root: Optional[str] = None,
    batch_size: int = 64,
    img_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = False,
    val_ratio: float = 0.15,
    seed: int = 2024,
) -> Tuple[DataLoader, DataLoader, GTSRBPathsDataset]:
    data_root = os.path.abspath(data_root or default_gtsrb_root())
    paths, labels = load_gtsrb_train_paths_labels(data_root)
    tfm = gtsrb_train_transform(img_size)
    train_ds = GTSRBPathsDataset(paths, labels, transform=tfm)

    all_idx = np.arange(len(paths), dtype=np.int64)
    (train_idx, val_idx), = split_train_val([all_idx], val_ratio, seed)
    if val_idx.size == 0 and float(val_ratio) > 0.0:
        raise RuntimeError("validation split is empty; the training set is too small")

    train_loader = _loader(
        Subset(train_ds, train_idx.tolist()), batch_size, True, num_workers, pin_memory
    )
    val_loader = _loader(
        Subset(train_ds, val_idx.tolist()), batch_size, False, num_workers, pin_memory
    )
    return train_loader, val_loader, train_ds


def build_gtsrb_test_loader(
    data_root: Optional[str] = None,
    batch_size: int = 64,
    img_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    data_root = os.path.abspath(data_root or default_gtsrb_root())
    test_paths, test_labels = load_gtsrb_test_paths_labels(data_root)
    test_ds = GTSRBPathsDataset(test_paths, test_labels, transform=gtsrb_train_transform(img_size))
    return _loader(test_ds, batch_size, False, num_workers, pin_memory)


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
    val_loader: Optional[DataLoader] = None,
    device: torch.device = torch.device("cpu"),
    epochs: int = 50,
    lr: float = 0.05,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    print_every: int = 1,
) -> dict:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("没有可训练参数（requires_grad 全为 False）。")
    optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss()
    model.to(device)
    history: dict = {"train_loss": [], "val_acc": [], "val_loss": []}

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

        train_loss = running / max(n, 1)
        val_acc = val_loss = float("nan")
        if val_loader is not None:
            val_acc, val_loss = _evaluate_with_loss(model, val_loader, device, criterion)

        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)
        history["val_loss"].append(val_loss)

        if print_every and ((epoch + 1) % print_every == 0 or epoch == 0):
            line = f"epoch {epoch + 1}/{epochs}  train_loss={train_loss:.4f}"
            if val_loader is not None:
                line += f"  val_acc={val_acc * 100:.2f}%  val_loss={val_loss:.4f}"
            print(line)
    return history


def _evaluate_with_loss(
    model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module
) -> Tuple[float, float]:
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(inputs)
            loss_sum += float(criterion(logits, labels).item()) * labels.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.size(0))
    return correct / max(total, 1), loss_sum / max(total, 1)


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
    np.random.seed(seed)
    paths, train_labels = load_gtsrb_train_paths_labels(data_root)
    tfm = gtsrb_train_transform(img_size)
    train_ds = GTSRBPathsDataset(paths, train_labels, transform=tfm)
    client_indices = dirichlet_split(train_labels, num_clients, dirichlet_alpha, seed=seed)
    return train_ds, train_labels, client_indices


def _print_split_summary(train_labels: np.ndarray, client_indices: List[List[int]], num_clients: int) -> None:
    print(f"训练样本数: {len(train_labels)}, 客户端数: {num_clients}, 类别数: {len(np.unique(train_labels))}")
    sizes = [len(c) for c in client_indices]
    print(f"每客户端样本量: min={min(sizes)}, max={max(sizes)}, mean={np.mean(sizes):.1f}")


def main():
    parser = argparse.ArgumentParser(description="GTSRB 联邦数据准备（Dirichlet 划分 + 训练/验证切分）")
    parser.add_argument("--data_root", type=str, default=default_gtsrb_root(), help="含 GTSRB/ 与 GT-final_test.csv 的根目录")
    parser.add_argument("--num_clients", type=int, default=100)
    parser.add_argument("--dirichlet_alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--img_size", type=int, default=32)
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.15,
        help="从训练数据切出的验证集比例；训练监控只用它，测试集不参与",
    )
    parser.add_argument(
        "--final_eval",
        action="store_true",
        help="训练结束后再构造官方测试集并报告样本数（训练过程不碰测试集）",
    )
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

    train_loader, val_loader, _ = build_gtsrb_train_val_loaders(
        data_root=data_root,
        batch_size=args.batch_size,
        img_size=args.img_size,
        pin_memory=use_cuda,
        val_ratio=float(args.val_ratio),
        seed=int(args.seed),
    )
    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    print(
        f"训练监控划分: train={n_train} val={n_val} "
        f"(val_ratio={float(args.val_ratio):.2f}, 验证集来自训练数据)"
    )

    if args.final_eval:
        try:
            test_loader = build_gtsrb_test_loader(
                data_root=data_root,
                batch_size=args.batch_size,
                img_size=args.img_size,
                pin_memory=use_cuda,
            )
            print(f"测试集: {len(test_loader.dataset)} 张，仅供训练结束后的最终评估。")
        except FileNotFoundError as e:
            print(f"跳过测试集: {e}")


if __name__ == "__main__":
    main()
