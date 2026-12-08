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

from def_client import (
    dirichlet_split,
    greedy_select_k_clients_for_class_coverage,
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


def fit_label_map(values: Sequence) -> Tuple[Dict[str, int], List[str]]:
    classes = sorted({str(v) for v in np.asarray(list(values), dtype=object)})
    return {c: i for i, c in enumerate(classes)}, classes


def fit_feature_encoders(feature_frame: pd.DataFrame) -> Dict[str, Dict[str, int]]:
    encoders: Dict[str, Dict[str, int]] = {}
    for col in feature_frame.columns:
        s = feature_frame[col]
        if pd.api.types.is_numeric_dtype(s):
            continue
        values = sorted({str(v) for v in s})
        encoders[str(col)] = {v: i for i, v in enumerate(values)}
    return encoders


def fit_preprocessors(train_frame: pd.DataFrame, label_column: str) -> Dict[str, object]:
    if label_column not in train_frame.columns:
        raise KeyError(f"标签列不存在: {label_column!r}")
    label_map, classes = fit_label_map(train_frame[label_column])
    feature_names = [c for c in train_frame.columns if c != label_column]
    encoders = fit_feature_encoders(train_frame[feature_names])
    return {
        "label_map": label_map,
        "label_classes": classes,
        "feature_names": list(feature_names),
        "feature_encoders": encoders,
    }


def transform_features(
    frame: pd.DataFrame,
    label_column: str,
    pre: Dict[str, object],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    if label_column not in frame.columns:
        raise KeyError(f"标签列不存在: {label_column!r}")
    missing = [c for c in pre["feature_names"] if c not in frame.columns]
    if missing:
        raise KeyError(f"特征列缺失: {missing[:5]} ...")

    y = frame[label_column].astype(str).map(pre["label_map"]).to_numpy(dtype=np.float64)

    columns: List[np.ndarray] = []
    for name in pre["feature_names"]:
        s = frame[name]
        encoder = pre["feature_encoders"].get(name)
        if encoder is None:
            values = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
        else:
            values = s.astype(str).map(encoder).to_numpy(dtype=np.float64)
        columns.append(values.astype(np.float32))

    if columns:
        X = np.stack(columns, axis=1)
    else:
        X = np.zeros((len(frame), 0), dtype=np.float32)

    mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    kept = np.nonzero(mask)[0].astype(np.int64)
    n_dropped = int((~mask).sum())
    return X[mask], y[mask].astype(np.int64), kept, n_dropped


def stratified_subsample_indices(labels: np.ndarray, max_n: Optional[int], seed: int) -> np.ndarray:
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
) -> Tuple[pd.DataFrame, pd.DataFrame]:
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
    train_df = apply_iot_column_drops(train_df, label_column, extra_drop_columns, drop_heuristic)
    test_df = apply_iot_column_drops(test_df, label_column, extra_drop_columns, drop_heuristic)
    if list(train_df.columns) != list(test_df.columns):
        raise ValueError("删列后 train/test 列不一致，两个 CSV 的列名或 --drop_columns 需对齐")
    return train_df, test_df


def save_preprocess_params(
    out_path: str,
    pre: Dict[str, object],
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    standardized: bool,
    extra: Optional[Dict[str, object]] = None,
) -> str:
    resolved = os.path.abspath(out_path)
    directory = os.path.dirname(resolved)
    if directory:
        os.makedirs(directory, exist_ok=True)
    payload: Dict[str, object] = {
        "meta": {
            "standardized": bool(standardized),
            "feature_dim": int(len(pre["feature_names"])),
            "num_classes": int(len(pre["label_classes"])),
            **(extra or {}),
        },
        "label_classes": list(pre["label_classes"]),
        "label_map": dict(pre["label_map"]),
        "feature_names": list(pre["feature_names"]),
        "feature_encoders": {k: dict(v) for k, v in pre["feature_encoders"].items()},
        "scaler": {
            "mean": [float(v) for v in np.asarray(scaler_mean).ravel()],
            "std": [float(v) for v in np.asarray(scaler_std).ravel()],
        },
    }
    with open(resolved, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return resolved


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
    use_pre_split = bool(train_csv and test_csv)
    if (train_csv or test_csv) and not use_pre_split:
        raise ValueError("预划分模式需同时指定 train_csv 与 test_csv")
    if use_pre_split:
        print(
            "IoT 数据: 预划分 train/test CSV（忽略 csv_dir/csv_glob、test_ratio、max_total_samples）。"
        )
        train_df, test_df = load_iot_pre_split_train_test(
            train_csv,
            test_csv,
            label_column=label_column,
            extra_drop_columns=extra_drop_columns,
            drop_heuristic=drop_heuristic,
        )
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
        raw_labels = data[label_column].astype(str).to_numpy()
        tr_idx, te_idx = stratified_train_test_split(raw_labels, test_ratio=test_ratio, seed=seed)
        train_df = data.iloc[tr_idx].reset_index(drop=True)
        test_df = data.iloc[te_idx].reset_index(drop=True)

    pre = fit_preprocessors(train_df, label_column)
    x_train, y_train, _, dropped_train = transform_features(train_df, label_column, pre)
    x_test, y_test, _, dropped_test = transform_features(test_df, label_column, pre)
    if dropped_train or dropped_test:
        print(
            f"丢弃行（含 NaN/Inf 或训练集未出现的类别）: train={dropped_train}, test={dropped_test}"
        )
    if x_train.shape[0] == 0:
        raise ValueError("训练集为空：请检查标签列与列过滤")

    scaler_mean = np.zeros(x_train.shape[1], dtype=np.float32)
    scaler_std = np.ones(x_train.shape[1], dtype=np.float32)
    if standardize:
        x_train, x_test, scaler_mean, scaler_std = fit_standardize(x_train, x_test)

    y_train_i = y_train.astype(np.int64)
    client_indices = dirichlet_split(y_train_i, num_clients, dirichlet_alpha, seed=seed)

    return {
        "train_features": x_train.astype(np.float32),
        "train_labels": y_train_i,
        "test_features": x_test.astype(np.float32),
        "test_labels": y_test.astype(np.int64),
        "client_indices": client_indices,
        "label_class_to_index": dict(pre["label_map"]),
        "feature_names": list(pre["feature_names"]),
        "feature_encoders": {k: dict(v) for k, v in pre["feature_encoders"].items()},
        "preprocess": pre,
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
        "num_classes": int(len(pre["label_classes"])),
        "n_dropped_train": int(dropped_train),
        "n_dropped_test": int(dropped_test),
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
        selected, _, coverage, _ = greedy_select_k_clients_for_class_coverage(
            client_indices,
            labels,
            k=n_clients,
            min_frac=float(min_class_frac),
            num_classes=num_classes,
        )
        return list(selected), (
            f"ilp_min_frac(min_frac={min_class_frac}, |S|={len(selected)}, "
            f"min r_c={float(np.min(coverage)):.4f})"
        )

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
        help="额外打印 Eq.(12) 贪心在无预算（rho 处耗尽）时得到的最小可信客户端集合",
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
        "--save_preprocess",
        type=str,
        default="",
        help="把标签编码、类别特征编码与 scaler 的 mean/std 写入该 JSON，评测侧直接复用",
    )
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

    if args.save_preprocess.strip():
        out_pre = save_preprocess_params(
            args.save_preprocess.strip(),
            pack["preprocess"],
            pack["scaler_mean"],
            pack["scaler_std"],
            standardized=not args.no_standardize,
            extra={
                "label_column": args.label_column,
                "num_clients": int(args.num_clients),
                "dirichlet_alpha": float(args.dirichlet_alpha),
                "seed": int(args.seed),
                "test_ratio": float(args.test_ratio),
                "train_rows": int(pack["train_features"].shape[0]),
                "test_rows": int(pack["test_features"].shape[0]),
                "dropped_train": int(pack["n_dropped_train"]),
                "dropped_test": int(pack["n_dropped_test"]),
            },
        )
        print(f"已导出预处理参数（label_map / feature_encoders / scaler）: {out_pre}")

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
        selected, note = select_trusted_clients_iot(
            pack["client_indices"],
            pack["train_labels"],
            num_classes=nc,
            strategy="ilp_min_frac",
            num_trusted_clients=None,
            min_class_frac=float(args.min_frac),
        )
        print(f"最少可信客户端（无预算，rho={args.min_frac}）: {note}")
        print(f"  selected ids (first 40): {selected[:40]}{'...' if len(selected) > 40 else ''}")


if __name__ == "__main__":
    main()
