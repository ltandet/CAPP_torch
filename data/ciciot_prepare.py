"""
IoT 流量 CSV（如 data/CICIoT2023 下 part-*.csv）联邦数据准备，流程对齐 gtsrb_data_prep 思路：

  1) 读取多个 CSV，指定标签列；
  2) 去掉无效列 / 疑似 ID、时间戳列（可额外 --drop_columns）；
  3) 剩余非数值列做类别编码（factorize），标签列单独编码为 0..C-1；
  4) 删除含 NaN/Inf 的行；
  5) 分层划分 train / test；
  6) 仅用训练集拟合数值标准化（均值方差），应用到 train/test；
  7) 得到 train_features, train_labels，并对 train_labels 做 dirichlet_split（与 def_client 一致）。

依赖：pandas（建议 pip install pandas）

用法（项目根目录）:
  python def/iot_data_prep.py --csv_dir data/CICIoT2023 --label_column label --num_clients 50 --dirichlet_alpha 0.5
  python def/iot_data_prep.py --csv_glob "data/CICIoT2023/part-*.csv" --max_rows_per_file 5000 --test_ratio 0.2
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

_script_dir = os.path.dirname(os.path.abspath(__file__))
_pkg_dir = os.path.dirname(_script_dir)
_def_dir = os.path.join(_pkg_dir, "def")
_root_dir = _pkg_dir
if _def_dir not in sys.path:
    sys.path.insert(0, _def_dir)

from def_client import (  # noqa: E402
    dirichlet_split,
    greedy_select_k_clients_for_class_coverage,
    select_min_clients_for_class_coverage,
)

try:
    import pandas as pd
except ImportError as e:
    raise ImportError("iot_data_prep 需要 pandas，请执行: pip install pandas") from e


def default_iot_csv_dir() -> str:
    return os.path.join(_pkg_dir, "data_files", "CICIoT2023")


def discover_csv_files(
    csv_dir: Optional[str] = None,
    csv_glob: Optional[str] = None,
    max_files: Optional[int] = None,
) -> List[str]:
    if csv_glob:
        import glob

        paths = sorted(glob.glob(csv_glob))
        paths = [p for p in paths if os.path.isfile(p)]
    else:
        d = csv_dir or default_iot_csv_dir()
        d = os.path.abspath(d)
        if not os.path.isdir(d):
            raise FileNotFoundError(f"csv_dir 不存在: {d}")
        paths = sorted(
            os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".csv")
        )
    if not paths:
        raise FileNotFoundError("未找到任何 CSV 文件，请检查 --csv_dir 或 --csv_glob")
    if max_files is not None:
        paths = paths[: int(max_files)]
    return paths


_DEFAULT_DROP_NAME_PATTERNS = (
    re.compile(r"^id$", re.I),
    re.compile(r"_id$", re.I),
    re.compile(r"^ids?$", re.I),
    re.compile(r"timestamp", re.I),
    re.compile(r"\btime\b", re.I),
    re.compile(r"\bdate\b", re.I),
    re.compile(r"flow_id", re.I),
    re.compile(r"^unnamed", re.I),
    re.compile(r"^index$", re.I),
)


def columns_to_drop_by_heuristic(names: Sequence[str]) -> List[str]:
    out = []
    for n in names:
        s = str(n).strip()
        if any(p.search(s) for p in _DEFAULT_DROP_NAME_PATTERNS):
            out.append(n)
    return out


def _parse_extra_drop(s: str) -> List[str]:
    if not s or not s.strip():
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def _factorize_series(s: pd.Series) -> Tuple[np.ndarray, Dict[str, int]]:
    """返回 int64 编码数组与 原始值->id 映射（仅用于非数值特征列）。"""
    codes, uniques = pd.factorize(s.astype(str), sort=True)
    mapping = {str(uniques[i]): int(i) for i in range(len(uniques))}
    return codes.astype(np.int64), mapping


def stratified_subsample_indices(labels: np.ndarray, max_n: Optional[int], seed: int) -> np.ndarray:
    """
    分层抽样至多 max_n 条索引（labels 可为 factorize 后的整数编码）。
    当全量矩阵过大无法装入内存时，在 prepare 阶段先用此下采样 DataFrame。
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    N = labels.shape[0]
    if max_n is None or N <= max_n:
        return np.arange(N, dtype=np.int64)
    classes = np.unique(labels)
    n_cls = len(classes)
    base = max_n // n_cls
    rem = max_n % n_cls
    parts: List[np.ndarray] = []
    for i, c in enumerate(classes):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        take_n = base + (1 if i < rem else 0)
        take_n = min(max(take_n, 1), len(idx)) if len(idx) else 0
        if take_n > 0:
            parts.append(idx[:take_n])
    if not parts:
        return rng.choice(N, size=min(max_n, N), replace=False).astype(np.int64)
    out = np.concatenate(parts)
    if len(out) > max_n:
        out = rng.choice(out, size=max_n, replace=False)
    rng.shuffle(out)
    return out.astype(np.int64)


def subsample_dataframe_stratified(
    data: pd.DataFrame,
    label_column: str,
    max_rows: Optional[int],
    seed: int,
) -> pd.DataFrame:
    if max_rows is None or len(data) <= max_rows:
        return data
    y_codes, _ = pd.factorize(data[label_column], sort=False)
    idx = stratified_subsample_indices(y_codes.astype(np.int64), max_rows, seed)
    return data.iloc[idx].reset_index(drop=True)


def stratified_train_test_split(
    labels: np.ndarray,
    test_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """返回 train_idx, test_idx（整型索引）。"""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    tr_parts: List[np.ndarray] = []
    te_parts: List[np.ndarray] = []
    for c in classes:
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_test = int(round(n * test_ratio))
        n_test = max(0, min(n_test, n))
        te_parts.append(idx[:n_test])
        tr_parts.append(idx[n_test:])
    train_idx = np.concatenate(tr_parts) if tr_parts else np.array([], dtype=np.int64)
    test_idx = np.concatenate(te_parts) if te_parts else np.array([], dtype=np.int64)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def fit_standardize(
    x_train: np.ndarray,
    x_other: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
    """在 x_train 上拟合 mean/std，标准化 x_train 与可选 x_other。"""
    mean = np.nanmean(x_train.astype(np.float64, copy=False), axis=0)
    std = np.nanstd(x_train.astype(np.float64, copy=False), axis=0)
    std = np.where(std < eps, 1.0, std)
    mean = mean.astype(np.float32)
    std = std.astype(np.float32)
    xt = ((x_train.astype(np.float32, copy=False) - mean) / std).astype(np.float32)
    xo = None
    if x_other is not None:
        xo = ((x_other.astype(np.float32, copy=False) - mean) / std).astype(np.float32)
    return xt, xo, mean, std


def apply_iot_column_drops(
    data: pd.DataFrame,
    label_column: str,
    extra_drop_columns: Optional[Sequence[str]] = None,
    drop_heuristic: bool = True,
) -> pd.DataFrame:
    if label_column not in data.columns:
        raise KeyError(f"标签列不存在: {label_column!r}，当前列: {list(data.columns)[:20]} ...")
    drop_set = set(extra_drop_columns or [])
    if drop_heuristic:
        for c in columns_to_drop_by_heuristic(data.columns):
            if c != label_column:
                drop_set.add(c)
    drop_set.discard(label_column)
    cols_drop = [c for c in drop_set if c in data.columns]
    if cols_drop:
        data = data.drop(columns=cols_drop)
    return data


def load_iot_concat(
    csv_paths: Sequence[str],
    label_column: str,
    extra_drop_columns: Optional[Sequence[str]] = None,
    drop_heuristic: bool = True,
    max_rows_per_file: Optional[int] = None,
) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for p in csv_paths:
        df = pd.read_csv(p, low_memory=False, nrows=max_rows_per_file)
        frames.append(df)
    data = pd.concat(frames, axis=0, ignore_index=True)
    return apply_iot_column_drops(data, label_column, extra_drop_columns, drop_heuristic)


def load_iot_pre_split_train_test(
    train_csv: str,
    test_csv: str,
    label_column: str,
    extra_drop_columns: Optional[Sequence[str]] = None,
    drop_heuristic: bool = True,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    读取已划分好的 train.csv / test.csv（列与原始 part-*.csv 一致），合并后做列裁剪与特征构建用。
    返回 (data_concat, split_flag)，split_flag[i]∈{0,1} 表示 train / test 行。
    """
    train_p = os.path.abspath(train_csv)
    test_p = os.path.abspath(test_csv)
    if not os.path.isfile(train_p):
        raise FileNotFoundError(train_p)
    if not os.path.isfile(test_p):
        raise FileNotFoundError(test_p)
    train_df = pd.read_csv(train_p, low_memory=False)
    test_df = pd.read_csv(test_p, low_memory=False)
    if list(train_df.columns) != list(test_df.columns):
        raise ValueError(
            "train/test CSV 列不一致："
            f"train {len(train_df.columns)} cols vs test {len(test_df.columns)} cols"
        )
    n_tr = len(train_df)
    data = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    data = apply_iot_column_drops(data, label_column, extra_drop_columns, drop_heuristic)
    split_flag = np.zeros(len(data), dtype=np.int8)
    split_flag[n_tr:] = 1
    return data, split_flag


def build_features_and_label_arrays(
    data: pd.DataFrame,
    label_column: str,
    *,
    return_kept_row_indices: bool = False,
) -> Union[
    Tuple[np.ndarray, np.ndarray, Dict[str, int], List[str], Dict[str, Dict[str, int]]],
    Tuple[np.ndarray, np.ndarray, Dict[str, int], List[str], Dict[str, Dict[str, int]], np.ndarray],
]:
    """
    标签列 factorize；其余列中 object/category 先 factorize，再与数值列合并为 float32 特征矩阵。
    返回: X, y, label_class_to_index, feature_column_names, feature_encoders
    若 return_kept_row_indices=True，额外返回 data 中行下标（去除 NaN/Inf 后保留的行）。
    """
    y_raw = data[label_column]
    y, label_class_to_index = _factorize_series(y_raw)

    feat_df = data.drop(columns=[label_column])
    feature_encoders: Dict[str, Dict[str, int]] = {}
    numeric_blocks: List[pd.DataFrame] = []

    for col in feat_df.columns:
        s = feat_df[col]
        if pd.api.types.is_numeric_dtype(s):
            numeric_blocks.append(s.astype(np.float32).to_frame(name=col))
        else:
            codes, mapping = _factorize_series(s)
            feature_encoders[str(col)] = mapping
            numeric_blocks.append(pd.Series(codes, dtype=np.float32, name=col).to_frame())

    if not numeric_blocks:
        raise ValueError("特征为空：请检查 CSV 与列过滤")

    X_df = pd.concat(numeric_blocks, axis=1)
    feature_names = list(X_df.columns)
    # float32 约为 float64 一半内存；千万级样本全量 float64 易 OOM
    X = X_df.to_numpy(dtype=np.float32, copy=False)

    mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    kept = np.nonzero(mask)[0].astype(np.int64)
    n_bad = int((~mask).sum())
    if n_bad:
        X = X[mask]
        y = y[mask]
    if return_kept_row_indices:
        return X, y, label_class_to_index, feature_names, feature_encoders, kept
    return X, y, label_class_to_index, feature_names, feature_encoders


def prepare_iot_federated(
    csv_dir: Optional[str] = None,
    csv_glob: Optional[str] = None,
    label_column: str = "label",
    test_ratio: float = 0.2,
    num_clients: int = 50,
    dirichlet_alpha: float = 0.5,
    seed: int = 2024,
    extra_drop_columns: Optional[Sequence[str]] = None,
    drop_heuristic: bool = True,
    max_rows_per_file: Optional[int] = None,
    max_files: Optional[int] = None,
    max_total_samples: Optional[int] = None,
    standardize: bool = True,
    train_csv: Optional[str] = None,
    test_csv: Optional[str] = None,
) -> Dict[str, Union[np.ndarray, List, Dict, int]]:
    """
    完整流程：读 CSV -> 清洗/编码 -> train/test -> 标准化 -> Dirichlet 划分训练集。

    max_total_samples: 全量合并后、构矩阵前按标签分层最多保留的行数（CICIoT2023 全量约数千万行，
    需限制此值或 max_rows_per_file，否则易 MemoryError）。

    若同时提供 train_csv 与 test_csv（如 export_ciciot_subset.py 生成的精简集），则不再从
    csv_dir/csv_glob 读取，也不再按 test_ratio 随机划分；max_total_samples / max_rows_per_file
    / max_files 在此模式下忽略。

    返回字典含:
      train_features, train_labels, test_features, test_labels,
      client_indices, label_class_to_index, feature_names,
      scaler_mean, scaler_std (标准化前为全零/一若 standardize=False)
    """
    use_pre_split = bool(train_csv and test_csv)
    if (train_csv or test_csv) and not use_pre_split:
        raise ValueError("预划分模式需同时指定 train_csv 与 test_csv")
    if use_pre_split:
        print(
            "IoT 数据: 预划分 train/test CSV（忽略 csv_dir/csv_glob、test_ratio、max_total_samples）。"
        )
        data, split_flag = load_iot_pre_split_train_test(
            train_csv,
            test_csv,
            label_column=label_column,
            extra_drop_columns=extra_drop_columns,
            drop_heuristic=drop_heuristic,
        )
        X, y, label_map, feat_names, _, kept = build_features_and_label_arrays(
            data, label_column, return_kept_row_indices=True
        )
        split_flag = split_flag[kept]
        tr_idx = np.where(split_flag == 0)[0]
        te_idx = np.where(split_flag == 1)[0]
        x_train, y_train = X[tr_idx], y[tr_idx]
        x_test, y_test = X[te_idx], y[te_idx]
    else:
        paths = discover_csv_files(csv_dir=csv_dir, csv_glob=csv_glob, max_files=max_files)
        data = load_iot_concat(
            paths,
            label_column=label_column,
            extra_drop_columns=extra_drop_columns,
            drop_heuristic=drop_heuristic,
            max_rows_per_file=max_rows_per_file,
        )
        n_before = len(data)
        data = subsample_dataframe_stratified(data, label_column, max_total_samples, seed)
        if max_total_samples is not None and n_before > len(data):
            print(f"分层下采样: {n_before} -> {len(data)} 行（max_total_samples={max_total_samples}）")
        X, y, label_map, feat_names, _ = build_features_and_label_arrays(data, label_column)

        np.random.seed(seed)
        tr_idx, te_idx = stratified_train_test_split(y, test_ratio=test_ratio, seed=seed)
        x_train, y_train = X[tr_idx], y[tr_idx]
        x_test, y_test = X[te_idx], y[te_idx]

    scaler_mean = np.zeros(X.shape[1], dtype=np.float32)
    scaler_std = np.ones(X.shape[1], dtype=np.float32)
    if standardize:
        x_train, x_test, scaler_mean, scaler_std = fit_standardize(x_train, x_test)
    else:
        x_train = x_train.astype(np.float32)
        x_test = x_test.astype(np.float32)

    y_train_i = y_train.astype(np.int64)
    client_indices = dirichlet_split(y_train_i, num_clients, dirichlet_alpha)

    return {
        "train_features": x_train.astype(np.float32) if standardize else x_train,
        "train_labels": y_train_i,
        "test_features": x_test.astype(np.float32) if standardize else x_test,
        "test_labels": y_test.astype(np.int64),
        "client_indices": client_indices,
        "label_class_to_index": label_map,
        "feature_names": feat_names,
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
        "num_classes": int(y.max() + 1) if len(y) else 0,
    }


def subsample_client_indices(
    client_indices: Sequence[Sequence[int]],
    local_ratio: float,
    seed: int,
) -> List[List[int]]:
    if local_ratio >= 1.0:
        return [list(c) for c in client_indices]
    if local_ratio <= 0.0:
        raise ValueError("local_ratio must be in (0, 1].")
    rng = np.random.RandomState(seed)
    out: List[List[int]] = []
    for c in client_indices:
        c = list(c)
        if not c:
            out.append([])
            continue
        k = max(1, int(round(len(c) * local_ratio)))
        pick = rng.choice(c, size=min(k, len(c)), replace=False)
        out.append([int(x) for x in pick.tolist()])
    return out


def _flatten_int_ids(values) -> List[int]:
    flat: List[int] = []

    def _walk(x) -> None:
        if isinstance(x, (list, tuple, np.ndarray)):
            for y in x:
                _walk(y)
        else:
            flat.append(int(x))

    _walk(values)
    return flat


def select_trusted_clients_iot(
    client_indices: Sequence[Sequence[int]],
    labels: np.ndarray,
    num_classes: int,
    strategy: str = "ratio",
    clean_client_ratio: float = 0.1,
    num_trusted_clients: Optional[int] = None,
    min_class_frac: float = 0.05,
) -> Tuple[List[int], str]:
    n_clients = len(client_indices)
    if n_clients <= 0:
        raise ValueError("client_indices is empty.")

    if strategy == "ratio":
        if num_trusted_clients is not None:
            k = int(num_trusted_clients)
        else:
            k = int(round(n_clients * float(clean_client_ratio)))
        k = max(1, min(k, n_clients))
        return list(range(k)), f"ratio(first {k})"

    if strategy == "ilp_greedy_k":
        if num_trusted_clients is None:
            raise ValueError("ilp_greedy_k requires --num_trusted_clients K.")
        k = int(num_trusted_clients)
        if k < 1 or k > n_clients:
            raise ValueError(f"num_trusted_clients={k} must be in [1, {n_clients}]")
        greedy_out = greedy_select_k_clients_for_class_coverage(
            client_indices, labels, k, num_classes=num_classes
        )
        selected = greedy_out[0] if isinstance(greedy_out, tuple) else greedy_out
        return _flatten_int_ids(selected), f"ilp_greedy_k(k={k})"

    if strategy == "ilp_min_frac":
        selected, _, _, _ = select_min_clients_for_class_coverage(
            client_indices,
            labels,
            min_frac=float(min_class_frac),
            num_classes=num_classes,
        )
        return list(selected), f"ilp_min_frac(min_frac={min_class_frac})"

    raise ValueError(f"Unsupported strategy: {strategy}")


def export_iot_split_json(
    out_path: str,
    labels: np.ndarray,
    client_indices: Sequence[Sequence[int]],
    trusted_ids: Sequence[int],
    args_dict: dict,
) -> None:
    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    sizes = [len(c) for c in client_indices]
    trusted_flat = _flatten_int_ids(trusted_ids)
    payload = {
        "meta": {
            "num_clients": len(client_indices),
            "num_classes": int(len(np.unique(labels))),
            "total_samples": int(len(labels)),
            "client_size_min": int(min(sizes)) if sizes else 0,
            "client_size_max": int(max(sizes)) if sizes else 0,
            "client_size_mean": float(np.mean(sizes)) if sizes else 0.0,
            "num_trusted_clients": int(len(trusted_flat)),
        },
        "args": args_dict,
        "trusted_client_ids": trusted_flat,
        "client_indices": [[int(i) for i in c] for c in client_indices],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _print_summary(pack: Dict, num_clients: int) -> None:
    xf, yf = pack["train_features"], pack["train_labels"]
    print(f"train: X={xf.shape}, y={yf.shape}, test: X={pack['test_features'].shape}")
    print(f"num_classes={pack['num_classes']}, num_clients={num_clients}")
    sizes = [len(c) for c in pack["client_indices"]]
    print(f"client sample sizes: min={min(sizes)}, max={max(sizes)}, mean={np.mean(sizes):.1f}")


def main():
    parser = argparse.ArgumentParser(description="IoT CSV 联邦数据准备（Dirichlet + 可选 ILP）")
    parser.add_argument("--csv_dir", type=str, default=None, help="含多个 CSV 的目录，默认 data/CICIoT2023")
    parser.add_argument("--csv_glob", type=str, default=None, help="覆盖 csv_dir，如 data/CICIoT2023/part-*.csv")
    parser.add_argument("--label_column", type=str, default="label")
    parser.add_argument("--drop_columns", type=str, default="", help="额外删除列，逗号分隔")
    parser.add_argument("--no_drop_heuristic", action="store_true", help="关闭 ID/时间戳等启发式删列")
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--num_clients", type=int, default=100)
    parser.add_argument("--dirichlet_alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--max_rows_per_file", type=int, default=None)
    parser.add_argument("--max_files", type=int, default=None)
    parser.add_argument(
        "--max_total_samples",
        type=int,
        default=None,
        help="合并后分层下采样的最大行数，避免数千万行 float64 矩阵 OOM（建议例如 2000000）",
    )
    parser.add_argument("--no_standardize", action="store_true")
    parser.add_argument(
        "--ilp-demo",
        action="store_true",
        help="对 train 的 client_indices 做 CP-SAT 最少可信客户端覆盖（需 ortools）",
    )
    parser.add_argument("--min_frac", type=float, default=0.05)
    parser.add_argument("--fed_local_data_ratio", type=float, default=1.0)
    parser.add_argument(
        "--clean_client_select",
        type=str,
        default="ilp_greedy_k",
        choices=("ratio", "ilp_greedy_k", "ilp_min_frac"),
    )
    parser.add_argument("--clean_client_ratio", type=float, default=0.1)
    parser.add_argument("--num_trusted_clients", type=int, default=10)
    parser.add_argument("--save_split_json", type=str, default="")
    parser.add_argument(
        "--train_csv",
        type=str,
        default="",
        help="与 --test_csv 同时指定时使用预划分数据（忽略 csv_dir/csv_glob、test_ratio、max_total_samples）",
    )
    parser.add_argument("--test_csv", type=str, default="", help="见 --train_csv")
    args = parser.parse_args()

    extra = _parse_extra_drop(args.drop_columns)
    tc = args.train_csv.strip() or None
    tec = args.test_csv.strip() or None
    pack = prepare_iot_federated(
        csv_dir=args.csv_dir,
        csv_glob=args.csv_glob,
        label_column=args.label_column,
        test_ratio=args.test_ratio,
        num_clients=args.num_clients,
        dirichlet_alpha=args.dirichlet_alpha,
        seed=args.seed,
        extra_drop_columns=extra,
        drop_heuristic=not args.no_drop_heuristic,
        max_rows_per_file=args.max_rows_per_file,
        max_files=args.max_files,
        max_total_samples=args.max_total_samples,
        standardize=not args.no_standardize,
        train_csv=tc,
        test_csv=tec,
    )
    if not (0.0 < float(args.fed_local_data_ratio) <= 1.0):
        raise ValueError("--fed_local_data_ratio must be in (0, 1].")
    pack["client_indices"] = subsample_client_indices(
        pack["client_indices"],
        local_ratio=float(args.fed_local_data_ratio),
        seed=int(args.seed) + 17,
    )
    _print_summary(pack, args.num_clients)

    nc = int(pack["num_classes"])
    trusted_ids, trusted_note = select_trusted_clients_iot(
        pack["client_indices"],
        pack["train_labels"],
        num_classes=nc,
        strategy=args.clean_client_select,
        clean_client_ratio=float(args.clean_client_ratio),
        num_trusted_clients=int(args.num_trusted_clients),
        min_class_frac=float(args.min_frac),
    )
    print(f"可信客户端选择: {trusted_note}, count={len(trusted_ids)}")
    print(f"trusted ids 前40个: {trusted_ids[:40]}{'...' if len(trusted_ids) > 40 else ''}")

    if args.save_split_json.strip():
        out = os.path.abspath(args.save_split_json.strip())
        export_iot_split_json(
            out,
            pack["train_labels"],
            pack["client_indices"],
            trusted_ids,
            {
                "csv_dir": args.csv_dir,
                "csv_glob": args.csv_glob,
                "train_csv": tc,
                "test_csv": tec,
                "label_column": args.label_column,
                "num_clients": int(args.num_clients),
                "dirichlet_alpha": float(args.dirichlet_alpha),
                "seed": int(args.seed),
                "fed_local_data_ratio": float(args.fed_local_data_ratio),
                "clean_client_select": str(args.clean_client_select),
                "clean_client_ratio": float(args.clean_client_ratio),
                "num_trusted_clients": int(args.num_trusted_clients),
                "min_frac": float(args.min_frac),
            },
        )
        print(f"已导出 split: {out}")

    if args.ilp_demo:
        try:
            nc = int(pack["num_classes"])
            selected, _, _, _ = select_min_clients_for_class_coverage(
                pack["client_indices"],
                pack["train_labels"],
                min_frac=args.min_frac,
                num_classes=nc,
            )
            print(f"ILP: min trusted clients = {len(selected)}, min_frac={args.min_frac}")
            print(f"  selected ids (first 40): {selected[:40]}{'...' if len(selected) > 40 else ''}")
        except Exception as e:
            print(f"ILP failed: {e}")


if __name__ == "__main__":
    main()
