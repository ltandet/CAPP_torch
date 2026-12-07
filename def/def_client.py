"""
客户端与数据划分（def_client）。

推荐流程（与 snpd_fed_evolution / NPD 训练一致）:
  1) 使用 dirichlet_split 将训练集按 Dirichlet 非 IID 划分到各客户端；
  2) 可信客户端选取二选一：
     - select_min_clients_for_class_coverage（CP-SAT）：最少客户端数满足每类覆盖 >= min_frac；
     - greedy_select_k_clients_for_class_coverage：在划分上贪心选恰好 K 个客户端（如 K=10），
       逐步最大化瓶颈类覆盖相对阈值的比例；train_snpd_plug_and_eval 中 clean_client_select=ilp_greedy_k。
  仅在这些客户端的本地数据上训练 NPD 插层。

可选：assign_poison_clients_excluding_protected 用于联邦投毒场景（先选保护客户端再分配投毒者）。
ILP 依赖（仅调用上述函数时需要）: pip install ortools

内置示例：`main()` 与 `python def_client.py --ilp-demo` 默认 **20** 个客户端（可用参数覆盖）。
"""
from __future__ import annotations

import argparse
import sys

import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import copy
from typing import List, Optional, Sequence, Set, Tuple

from torch.utils.data import Subset, DataLoader

# ---------- 模拟 utils.enable_mix_precision 装饰器（若无可直接忽略） ----------
def enable_mix_precision(func):
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper

# ---------- 客户端类定义（复制自原问题） ----------
class BasicClient:
    def __init__(self, local_model, train_dataloader, test_dataloader, loss_func, optimizer):
        self.cid = None
        self.local_model = local_model
        self.local_model.device = torch.device("cpu")
        self.local_dataloader = train_dataloader
        self.test_dataloader = test_dataloader
        self.fetch = iter(self.local_dataloader)
        self.optimizer = optimizer(self.local_model.parameters())
        self.loss_func = loss_func
        self.scaler = torch.cuda.amp.GradScaler()
        self.client_info = {}
        self.training_info = {}
        self.registered_funcs = {}

    def init_round(self):
        self.training_info.clear()

    def receive_model(self, global_state_dict):
        self.local_model.load_state_dict(global_state_dict, strict=False)
        self.call_registered_func("before_local_training")
        
    def upload_model(self):
        self.upload_state_dict = self.local_model.state_dict()
        self.call_registered_func("before_upload_model")
        return self.upload_state_dict

    def local_update(self):
        torch.cuda.empty_cache()
        self.optimizer.zero_grad()
        self.local_model.train()
        data = self.fetch_data()
        pred = self.forward(data)
        loss = self.loss_computation(pred, data)
        self.backward_and_update(loss, self.optimizer)
        self.call_registered_func("after_local_update")
        torch.cuda.empty_cache()

    def local_fine_tuning(self, iter_nums):
        self.init_round()
        for _ in range(iter_nums):
            self.local_update()

    def fetch_data(self):
        try:
            data = next(self.fetch)
        except StopIteration:
            self.fetch = iter(self.local_dataloader)
            data = next(self.fetch)
        if isinstance(data, (list, tuple)):
            return [d.to(self.local_model.device) for d in data]
        return data.to(self.local_model.device)

    @enable_mix_precision
    def forward(self, data):
        pred = self.local_model(data[0])
        return pred

    @enable_mix_precision
    def loss_computation(self, pred, data):
        loss = self.loss_func(pred, data[1])
        return loss

    def backward_and_update(self, loss, optimizer):
        self.scaler.scale(loss).backward()
        self.call_registered_func("before_update")
        self.scaler.step(optimizer)
        self.scaler.update()

    def register_func(self, func, stage):
        if stage not in self.registered_funcs:
            self.registered_funcs[stage] = []
        self.registered_funcs[stage].append(func)

    def call_registered_func(self, stage):
        if stage in self.registered_funcs:
            for func in self.registered_funcs[stage]:
                func(self)


class PMClient(BasicClient):
    def __init__(self, local_model, local_dataloader, test_dataloader, loss_func, optimizer,
                 personalized_model=None, personalized_optimizer=None, personalized_loss_func=None):
        super().__init__(local_model, local_dataloader, test_dataloader, loss_func, optimizer)

        self.personalized_model = copy.deepcopy(self.local_model) if personalized_model is None else personalized_model
        self.personalized_optimizer = optimizer(self.personalized_model.parameters()) if personalized_optimizer is None else personalized_optimizer(self.personalized_model.parameters())
        self.personalized_loss_func = loss_func if personalized_loss_func is None else personalized_loss_func
        self.update_order = "global_personalized" # or personalized_global

    def local_update(self):
        if self.update_order == "global_personalized":
            super().local_update()
  
        torch.cuda.empty_cache()
        self.personalized_optimizer.zero_grad()
        self.personalized_model.train()
        data = self.fetch_data()
        pred = self.personalized_forward(data)
        loss = self.loss_computation(pred, data)
        self.backward_and_update(loss, self.personalized_optimizer)
        torch.cuda.empty_cache()

        if self.update_order == "personalized_global":
            super().local_update()

    @enable_mix_precision
    def personalized_forward(self, data):
        pred = self.personalized_model(data[0])
        return pred


class PoisonClient(BasicClient):

    def __init__(self, local_model, local_dataloader, test_dataloader, loss_func, optimizer, poison_func):
        super().__init__(local_model, local_dataloader, test_dataloader, loss_func, optimizer)
        self.poison_func = poison_func
    
    def fetch_data(self):
        return self.poison_func(*super().fetch_data())


class PMPoisonClient(PMClient):

    def __init__(self, local_model, local_dataloader, test_dataloader, loss_func, optimizer,
                 personalized_model=None, personalized_optimizer=None, personalized_loss_func=None, poison_func=None):
        super().__init__(local_model, local_dataloader, test_dataloader, loss_func, optimizer,
                         personalized_model, personalized_optimizer, personalized_loss_func)
        self.poison_func = poison_func
    
    def fetch_data(self):
        return self.poison_func(*super().fetch_data())


# ---------- 辅助函数：动态投毒（标签翻转） ----------
def create_poison_func(clean_ratio, num_classes=10):
    """
    返回一个投毒函数，在每个批次中以概率 (1-clean_ratio) 随机翻转标签。
    """
    def poison_func(images, labels):
        # 生成随机掩码：True 表示该样本需要被投毒
        mask = torch.rand(labels.size(0), device=labels.device) > clean_ratio
        if mask.any():
            # 为被选中的样本随机分配新标签（注意避免与原标签相同？不必须，但可加）
            new_labels = torch.randint(0, num_classes, labels[mask].shape, device=labels.device)
            labels[mask] = new_labels
        return images, labels
    return poison_func


# ---------- 狄利克雷 Non-IID 数据划分 ----------
def dirichlet_split(labels, num_clients, alpha, samples_per_client=None):
    """
    根据狄利克雷分布做 Non-IID 划分，为每个客户端分配样本索引。

    实现：对**每个类别**独立采样 p ~ Dirichlet([α,...,α])，再用多项式分布 Multinomial(n_c, p)
    将该类的 n_c 个样本划分为 num_clients 份。这样保证全训练集每个样本恰好出现一次，无遗漏、无重复，
    且不会出现「按客户端固定配额 + 按类舍入」导致的负计数与空客户端（旧实现 bug）。

    注意：各客户端总样本量一般**不再**严格等于 N/num_clients，而是随 α 与随机性变化；α 越小异质性越强。

    Args:
        labels: 所有训练样本的标签列表或数组 (长度为 N)
        num_clients: 客户端数量
        alpha: 狄利克雷浓度参数
        samples_per_client: 已弃用。若传入非 None，将发出警告并仍使用上述按类划分（不再强制等额配额）。
    Returns:
        client_indices: 列表的列表，每个子列表是该客户端拥有的样本索引
    """
    if samples_per_client is not None:
        import warnings

        warnings.warn(
            "dirichlet_split: samples_per_client is deprecated and ignored; "
            "using per-class Dirichlet + multinomial split (exact partition per class).",
            UserWarning,
            stacklevel=2,
        )

    labels = np.asarray(labels)
    classes = np.unique(labels)
    client_indices = [[] for _ in range(num_clients)]

    for c in classes:
        idx = np.where(labels == c)[0].copy()
        np.random.shuffle(idx)
        n_c = len(idx)
        if n_c == 0:
            continue
        probs = np.random.dirichlet([alpha] * num_clients)
        alloc = np.random.multinomial(n_c, probs)
        start = 0
        for k in range(num_clients):
            take = int(alloc[k])
            if take > 0:
                client_indices[k].extend(idx[start : start + take].tolist())
            start += take

    # With many clients (e.g. 100) and small α, some clients can receive zero samples across all classes.
    # Downstream builds one DataLoader per client_id; empty Subset raises. When N >= num_clients, reassign
    # one sample at a time from a donor client until no empty client remains (partition size unchanged).
    N = int(len(labels))
    if N >= num_clients:
        while True:
            empty_ks = [k for k in range(num_clients) if len(client_indices[k]) == 0]
            if not empty_ks:
                break
            rich_k = max(range(num_clients), key=lambda kk: len(client_indices[kk]))
            if len(client_indices[rich_k]) <= 1:
                raise RuntimeError(
                    f"dirichlet_split: cannot give every client >=1 sample "
                    f"(N={N}, num_clients={num_clients}, alpha={alpha}); check num_clients vs dataset size."
                )
            mv = int(client_indices[rich_k].pop())
            client_indices[empty_ks[0]].append(mv)

    return client_indices


# ---------- ILP：划分后选取「可信客户端」用于 NPD（最少客户端数 + 每类覆盖下界） ----------
def count_labels_per_client(
    train_labels: np.ndarray,
    client_indices: Sequence[Sequence[int]],
    num_classes: int,
) -> np.ndarray:
    """返回形状 (num_clients, num_classes) 的整数矩阵 c[i, l]。"""
    num_clients = len(client_indices)
    c = np.zeros((num_clients, num_classes), dtype=np.int64)
    for i, idx in enumerate(client_indices):
        if len(idx) == 0:
            continue
        sub = train_labels[np.asarray(idx, dtype=np.int64)]
        for l in range(num_classes):
            c[i, l] = int(np.sum(sub == l))
    return c


def global_label_counts(train_labels: np.ndarray, num_classes: int) -> np.ndarray:
    """N_l，形状 (num_classes,)。"""
    out = np.zeros(num_classes, dtype=np.int64)
    for l in range(num_classes):
        out[l] = int(np.sum(train_labels == l))
    return out


def thresholds_from_global(N_l: np.ndarray, min_frac: float) -> np.ndarray:
    """t_l = ceil(min_frac * N_l)，保证相对全训练集至少覆盖 min_frac。"""
    return np.ceil(min_frac * N_l.astype(np.float64)).astype(np.int64)


def solve_min_clients_cp_sat(
    c: np.ndarray,
    t: np.ndarray,
) -> Tuple[List[int], object]:
    """
    最小化选中客户端数量，满足每类覆盖 >= t[l]。
    返回 (selected_client_ids, solver_status)。
    """
    try:
        from ortools.sat.python import cp_model
    except ImportError as e:
        raise ImportError(
            "ILP 客户端选择需要 ortools。请安装: pip install ortools"
        ) from e

    num_clients, num_classes = c.shape
    model = cp_model.CpModel()
    x = [model.NewBoolVar(f"x_{i}") for i in range(num_clients)]
    model.Minimize(sum(x))

    for l in range(num_classes):
        if t[l] <= 0:
            continue
        model.Add(sum(int(c[i, l]) * x[i] for i in range(num_clients)) >= int(t[l]))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 120.0
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return [], status

    selected = [i for i in range(num_clients) if solver.Value(x[i]) == 1]
    return selected, status


def select_min_clients_for_class_coverage(
    client_indices: Sequence[Sequence[int]],
    train_labels: np.ndarray,
    min_frac: float = 0.05,
    num_classes: int = 10,
) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]:
    """
    在 dirichlet_split 得到的 client_indices 上，用 ILP 选出最少数量客户端，
    使每类在全训练集上的样本在选中客户端并集中覆盖 >= min_frac。

    典型用途：作为「可信客户端」ID 列表，仅在这些客户端上训练 NPD 插层。

    返回:
      selected_ids: 选中的客户端下标列表（升序）
      c: (num_clients, num_classes) 每客户端每类计数
      N_l: (num_classes,) 全训练集每类总数
      t: (num_classes,) 每类要求的最小覆盖数
    """
    train_labels = np.asarray(train_labels)
    c = count_labels_per_client(train_labels, client_indices, num_classes)
    N_l = global_label_counts(train_labels, num_classes)
    t = thresholds_from_global(N_l, min_frac)

    selected, status = solve_min_clients_cp_sat(c, t)
    from ortools.sat.python import cp_model as _cp

    if status not in (_cp.OPTIMAL, _cp.FEASIBLE) or not selected:
        raise RuntimeError(
            f"CP-SAT 无可行解或空解（status={status}）。可能 min_frac={min_frac} 过大，"
            "或 Dirichlet 划分导致无法同时满足所有类的覆盖下界。"
        )

    selected.sort()
    return selected, c, N_l, t


def greedy_select_k_clients_for_class_coverage(
    client_indices: Sequence[Sequence[int]],
    train_labels: np.ndarray,
    k: int,
    min_frac: float = 0.05,
    num_classes: int = 10,
    cap_at_one: bool = False,
    eligible_ids: Optional[Sequence[int]] = None,
    sort_selected: bool = True,
) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]:
    """
    在 dirichlet_split 得到的划分上，贪心选取恰好 k 个客户端，使并集在每类上的计数相对阈值 t
    的「瓶颈比值」max 化（每步加入使 min_l (sum c[j,l])/t[l] 最大的客户端；t 同 ILP）。

    cap_at_one=True：把 ρ 当成硬阈值（比值截断到 1），再惩罚已达标类上的过量覆盖。
    用于 ρ 敏感性；默认 False 与论文主实验一致（类别均衡时 min(u/t) 对 ρ 尺度不变）。

    用于「固定 K 个可信客户端」（例如 K=10），与 select_min_clients_for_class_coverage（最少客户端数）互补。
    返回 (selected_ids 升序, c, N_l, t)。
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    train_labels = np.asarray(train_labels)
    num_clients = len(client_indices)
    if k > num_clients:
        raise ValueError(f"k={k} cannot exceed num_clients={num_clients}")
    if eligible_ids is None:
        remaining = set(range(num_clients))
    else:
        remaining = {int(x) for x in eligible_ids}
        bad = [i for i in remaining if i < 0 or i >= num_clients]
        if bad:
            raise ValueError(f"eligible_ids out of range: {bad[:8]}")
    if k > len(remaining):
        raise ValueError(f"k={k} cannot exceed |eligible|={len(remaining)}")
    c = count_labels_per_client(train_labels, client_indices, num_classes)
    N_l = global_label_counts(train_labels, num_classes)
    t = thresholds_from_global(N_l, min_frac)
    t_f = np.maximum(t.astype(np.float64), 1.0)

    selected: List[int] = []
    union = np.zeros(num_classes, dtype=np.int64)

    if cap_at_one:
        def _key(j: int):
            u = union + c[j]
            ratios = u.astype(np.float64) / t_f
            hit = float(np.min(np.minimum(1.0, ratios)))
            unsat = ratios[ratios < 1.0 - 1e-12]
            unsat_min = float(unsat.min()) if unsat.size else 1.0
            excess = float(np.maximum(0.0, ratios - 1.0).sum())
            return (hit, unsat_min, -excess, -int(j))

        while len(selected) < k and remaining:
            best_j = max(remaining, key=_key)
            selected.append(best_j)
            remaining.remove(best_j)
            union = union + c[best_j]
    else:

        def marginal_score(j: int) -> float:
            u = union + c[j]
            return float(min(u[l] / t_f[l] for l in range(num_classes)))

        while len(selected) < k and remaining:
            best_j, best_s = None, -1.0
            for j in remaining:
                s = marginal_score(j)
                if s > best_s or (s == best_s and (best_j is None or j < best_j)):
                    best_s, best_j = s, j
            assert best_j is not None
            selected.append(best_j)
            remaining.remove(best_j)
            union = union + c[best_j]

    if sort_selected:
        selected.sort()
    return selected, c, N_l, t


def _hist_to_prob(counts: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    n = counts.size
    return (counts + eps) / (float(counts.sum()) + eps * n)


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0)
    q = np.clip(np.asarray(q, dtype=np.float64), eps, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


def _greedy_select_k(
    client_indices: Sequence[Sequence[int]],
    train_labels: np.ndarray,
    k: int,
    score_fn,
    num_classes: int = 10,
    maximize: bool = False,
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    if k < 1:
        raise ValueError("k must be >= 1")
    train_labels = np.asarray(train_labels)
    num_clients = len(client_indices)
    if k > num_clients:
        raise ValueError(f"k={k} cannot exceed num_clients={num_clients}")
    c = count_labels_per_client(train_labels, client_indices, num_classes)
    N_l = global_label_counts(train_labels, num_classes)
    selected: List[int] = []
    union = np.zeros(num_classes, dtype=np.int64)
    remaining = set(range(num_clients))
    while len(selected) < k and remaining:
        best_j, best_s = None, None
        for j in remaining:
            s = score_fn(union + c[j], N_l, c[j])
            if best_s is None:
                best_j, best_s = j, s
                continue
            better = s > best_s if maximize else s < best_s
            if better or (s == best_s and j < best_j):
                best_j, best_s = j, s
        assert best_j is not None
        selected.append(best_j)
        remaining.remove(best_j)
        union = union + c[best_j]
    selected.sort()
    return selected, c, N_l


def greedy_select_k_kl(
    client_indices: Sequence[Sequence[int]],
    train_labels: np.ndarray,
    k: int,
    num_classes: int = 10,
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Greedy K-set minimizing KL(p_S || p_global). Distribution matching, not coverage volume."""
    p_g_cache = None

    def score(union, N_l, _added):
        nonlocal p_g_cache
        if p_g_cache is None:
            p_g_cache = _hist_to_prob(N_l)
        return kl_divergence(_hist_to_prob(union), p_g_cache)

    return _greedy_select_k(client_indices, train_labels, k, score, num_classes, maximize=False)


def greedy_select_k_js(
    client_indices: Sequence[Sequence[int]],
    train_labels: np.ndarray,
    k: int,
    num_classes: int = 10,
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Greedy K-set minimizing JS(p_S, p_global)."""
    p_g_cache = None

    def score(union, N_l, _added):
        nonlocal p_g_cache
        if p_g_cache is None:
            p_g_cache = _hist_to_prob(N_l)
        return js_divergence(_hist_to_prob(union), p_g_cache)

    return _greedy_select_k(client_indices, train_labels, k, score, num_classes, maximize=False)


def greedy_select_k_reverse_kl(
    client_indices: Sequence[Sequence[int]],
    train_labels: np.ndarray,
    k: int,
    num_classes: int = 10,
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Greedy K-set minimizing reverse KL(p_global || p_S). Often differs from forward KL."""
    p_g_cache = None

    def score(union, N_l, _added):
        nonlocal p_g_cache
        if p_g_cache is None:
            p_g_cache = _hist_to_prob(N_l)
        return kl_divergence(p_g_cache, _hist_to_prob(union))

    return _greedy_select_k(client_indices, train_labels, k, score, num_classes, maximize=False)


def _div_score(union: np.ndarray, p_g: np.ndarray, kind: str) -> float:
    p = _hist_to_prob(union)
    if kind == "kl":
        return kl_divergence(p, p_g)
    if kind == "rkl":
        return kl_divergence(p_g, p)
    if kind == "js":
        return js_divergence(p, p_g)
    if kind == "tv":
        return 0.5 * float(np.abs(p - p_g).sum())
    raise ValueError(f"unknown divergence kind: {kind!r}")


def beam_select_k_divergence(
    client_indices: Sequence[Sequence[int]],
    train_labels: np.ndarray,
    k: int,
    kind: str = "kl",
    beam_width: int = 8,
    num_classes: int = 10,
    forbid_equal_to: Optional[Sequence[int]] = None,
    min_symmetric_diff: int = 0,
) -> Tuple[List[int], np.ndarray, np.ndarray, float]:
    """
    Beam search for a size-k client set minimizing a distributional divergence to p_global.

    If forbid_equal_to is set, reject candidates whose set equals that set, or (when
    min_symmetric_diff>0) whose symmetric difference size is < min_symmetric_diff.
    Used to obtain a JS-oriented set that is forced distinct from the KL-optimal set
    under a uniform global prior (where unconstrained greedy KL/JS often coincide).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    train_labels = np.asarray(train_labels)
    num_clients = len(client_indices)
    if k > num_clients:
        raise ValueError(f"k={k} cannot exceed num_clients={num_clients}")
    c = count_labels_per_client(train_labels, client_indices, num_classes)
    N_l = global_label_counts(train_labels, num_classes)
    p_g = _hist_to_prob(N_l)
    forbid = frozenset(int(x) for x in forbid_equal_to) if forbid_equal_to is not None else None
    bw = max(1, int(beam_width))

    def _ok(sel: frozenset) -> bool:
        if forbid is None:
            return True
        if sel == forbid:
            return False
        if min_symmetric_diff > 0 and len(sel.symmetric_difference(forbid)) < int(min_symmetric_diff):
            return False
        return True

    # beams: (score, frozenset ids, union counts)
    beams: list[tuple[float, frozenset, np.ndarray]] = [
        (0.0, frozenset(), np.zeros(num_classes, dtype=np.int64))
    ]
    for _step in range(k):
        cand: list[tuple[float, frozenset, np.ndarray]] = []
        for _sc, sel, uni in beams:
            for j in range(num_clients):
                if j in sel:
                    continue
                sel2 = sel | {j}
                u2 = uni + c[j]
                s = _div_score(u2, p_g, kind)
                cand.append((s, sel2, u2))
        cand.sort(key=lambda t: (t[0], sorted(t[1])))
        seen: set[frozenset] = set()
        beams = []
        for s, sel2, u2 in cand:
            if sel2 in seen:
                continue
            seen.add(sel2)
            beams.append((s, sel2, u2))
            if len(beams) >= bw:
                break
        if not beams:
            raise RuntimeError("beam_select_k_divergence: empty beam")

    ranked = sorted(beams, key=lambda t: (t[0], sorted(t[1])))
    for s, sel, _u in ranked:
        if _ok(sel):
            ids = sorted(int(x) for x in sel)
            return ids, c, N_l, float(s)
    # Fallback: widen — pick best among all beam leaves ignoring constraint only if none ok
    raise RuntimeError(
        f"beam_select_k_divergence: no candidate with kind={kind} distinct from forbid "
        f"(min_symmetric_diff={min_symmetric_diff}); increase beam_width"
    )


def greedy_select_k_uniform_class(
    client_indices: Sequence[Sequence[int]],
    train_labels: np.ndarray,
    k: int,
    num_classes: int = 10,
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Greedy K-set maximizing union label entropy (class diversity / evenness).

    One extra sample of a missing class boosts entropy even if the count is far
    below a repair coverage threshold — unlike ilp_greedy coverage volume.
    """
    def score(union, _N_l, _added):
        p = _hist_to_prob(union)
        return float(-np.sum(p * np.log(p)))

    return _greedy_select_k(client_indices, train_labels, k, score, num_classes, maximize=True)


def selection_distribution_stats(
    client_indices: Sequence[Sequence[int]],
    train_labels: np.ndarray,
    selected_ids: Sequence[int],
    num_classes: int = 10,
    min_frac: float = 0.05,
) -> dict:
    """Class-distribution distances of the selected union vs the global training prior."""
    train_labels = np.asarray(train_labels)
    c = count_labels_per_client(train_labels, client_indices, num_classes)
    N_l = global_label_counts(train_labels, num_classes)
    t = thresholds_from_global(N_l, min_frac)
    ids = [int(x) for x in selected_ids]
    union = c[ids].sum(axis=0) if ids else np.zeros(num_classes, dtype=np.int64)
    p_s = _hist_to_prob(union)
    p_g = _hist_to_prob(N_l)
    t_f = np.maximum(t.astype(np.float64), 1.0)
    return {
        "client_ids": ids,
        "union_counts": [int(x) for x in union.tolist()],
        "global_counts": [int(x) for x in N_l.tolist()],
        "kl_selected_to_global": round(kl_divergence(p_s, p_g), 6),
        "kl_global_to_selected": round(kl_divergence(p_g, p_s), 6),
        "js": round(js_divergence(p_s, p_g), 6),
        "tv": round(0.5 * float(np.abs(p_s - p_g).sum()), 6),
        "l1": round(float(np.abs(p_s - p_g).sum()), 6),
        "entropy": round(float(-np.sum(p_s * np.log(np.clip(p_s, 1e-12, 1.0)))), 6),
        "coverage_min_ratio": round(float(np.min(union.astype(np.float64) / t_f)), 6),
        "min_class_count": int(union.min()) if union.size else 0,
        "n_selected_samples": int(union.sum()),
        "classes_present": int(np.sum(union > 0)),
    }


def assign_poison_clients_excluding_protected(
    num_clients: int,
    protected_ids: Sequence[int],
    bad_client_num: int,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[Set[int], Set[int]]:
    """
    在已确定「保护客户端」（永不投毒）的前提下，从其余客户端中随机选出 bad_client_num 个作为投毒客户端。
    返回 (protected_set, poison_set)。
    """
    protected_set = set(int(x) for x in protected_ids)
    if len(protected_set) != len(protected_ids):
        raise ValueError("protected_ids 含重复 id")
    pool = [i for i in range(num_clients) if i not in protected_set]
    if len(pool) < bad_client_num:
        raise ValueError(
            f"非保护客户端仅 {len(pool)} 个，不足以指定 {bad_client_num} 个投毒客户端。"
            "请减小 bad_client_num 或放宽 ILP（降低 min_frac / 增大 num_clients）。"
        )
    if rng is None:
        rng = np.random.default_rng(0)
    chosen = rng.choice(pool, size=bad_client_num, replace=False)
    poison_set = set(int(x) for x in chosen.tolist())
    return protected_set, poison_set


def demo_ilp_trusted_selection():
    """命令行演示：Dirichlet 划分 → ILP 选可信客户端。"""
    parser = argparse.ArgumentParser(description="Dirichlet 划分 + ILP 选最少可信客户端")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--num_clients", type=int, default=20, help="Dirichlet 划分的客户端数（默认 20）")
    parser.add_argument("--dirichlet_alpha", type=float, default=0.5)
    parser.add_argument("--min_frac", type=float, default=0.05, help="每类相对全训练集的最小比例")
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()

    np.random.seed(args.seed)

    try:
        import torchvision
    except ImportError:
        print("需要 torchvision 与 CIFAR-10 数据。")
        sys.exit(1)

    train_set = torchvision.datasets.CIFAR10(
        args.data_root, train=True, download=True, transform=None
    )
    train_labels = np.array(train_set.targets)

    client_indices = dirichlet_split(
        train_labels, args.num_clients, args.dirichlet_alpha
    )

    selected, c, N_l, t = select_min_clients_for_class_coverage(
        client_indices, train_labels, min_frac=args.min_frac, num_classes=10
    )

    union_counts = c[selected].sum(axis=0)
    print(f"num_clients={args.num_clients}, dirichlet_alpha={args.dirichlet_alpha}, min_frac={args.min_frac}")
    print(f"N_l (global per class): {N_l.tolist()}")
    print(f"t_l (required min per class): {t.tolist()}")
    print(f"ILP selected {len(selected)} trusted clients: {selected[:30]}{' ...' if len(selected) > 30 else ''}")
    print(f"Union per-class counts after selection: {union_counts.tolist()}")
    for l in range(10):
        ok = union_counts[l] >= t[l]
        print(f"  class {l}: {union_counts[l]} >= {t[l]} ({'OK' if ok else 'FAIL'})")


# ---------- 主程序 ----------
def main():
    # 参数设置（示例实验：20 个客户端）
    num_clients = 20
    alpha = 0.5               # 狄利克雷浓度，越小异构性越强
    clean_ratio = 0.8         # 干净数据比例（剩余20%被投毒）
    batch_size = 32
    local_epochs = 1          # 每个客户端本地训练轮数
    num_rounds = 2            # 联邦通信轮数（示例）
    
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
    
    # 狄利克雷划分
    print("正在进行狄利克雷 Non-IID 划分...")
    client_indices = dirichlet_split(train_labels, num_clients, alpha)
    
    # 创建每个客户端的 DataLoader
    client_loaders = []
    for indices in client_indices:
        subset = Subset(trainset, indices)
        loader = DataLoader(subset, batch_size=batch_size, shuffle=True, drop_last=False)
        client_loaders.append(loader)
    
    # 全局测试集 DataLoader
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False)
    
    # 创建一个简单的 CNN 模型（示例）
    class SimpleCNN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 32, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(32, 64, 3, padding=1)
            self.pool = torch.nn.MaxPool2d(2, 2)
            self.fc1 = torch.nn.Linear(64 * 8 * 8, 128)
            self.fc2 = torch.nn.Linear(128, 10)
            self.relu = torch.nn.ReLU()
        
        def forward(self, x):
            x = self.pool(self.relu(self.conv1(x)))
            x = self.pool(self.relu(self.conv2(x)))
            x = x.view(-1, 64 * 8 * 8)
            x = self.relu(self.fc1(x))
            x = self.fc2(x)
            return x
    
    # 初始化全局模型
    global_model = SimpleCNN().to(device)
    
    # 为每个客户端创建 PoisonClient 实例
    clients = []
    poison_func = create_poison_func(clean_ratio, num_classes=10)
    for i, loader in enumerate(client_loaders):
        client = PoisonClient(
            local_model=copy.deepcopy(global_model).to(device),
            train_dataloader=loader,
            test_dataloader=test_loader,      # 共享测试集（可根据需要改为本地测试集）
            loss_func=torch.nn.CrossEntropyLoss(),
            optimizer=lambda params: torch.optim.SGD(params, lr=0.01),
            poison_func=poison_func
        )
        client.cid = i
        clients.append(client)
    
    print(f"已创建 {len(clients)} 个客户端，干净比例 {clean_ratio}，狄利克雷 α={alpha}")
    
    # ---------- 简单联邦训练示例 ----------
    for round_idx in range(num_rounds):
        print(f"\n--- 通信轮次 {round_idx+1} ---")
        # 随机选择一部分客户端参与本轮（此处模拟全部参与）
        selected_clients = clients
        
        # 分发全局模型
        global_state = global_model.state_dict()
        for client in selected_clients:
            client.receive_model(global_state)
        
        # 客户端本地训练
        for client in selected_clients:
            client.local_fine_tuning(iter_nums=local_epochs * (len(client.local_dataloader)))  # 训练一个 epoch
        
        # 聚合模型（简单平均）
        total_samples = 0
        averaged_state = copy.deepcopy(global_state)
        for key in averaged_state.keys():
            averaged_state[key].zero_()
        
        for client in selected_clients:
            client_state = client.upload_model()
            num_samples = len(client.local_dataloader.dataset)
            total_samples += num_samples
            for key in averaged_state.keys():
                averaged_state[key] += client_state[key] * num_samples
        
        for key in averaged_state.keys():
            averaged_state[key] /= total_samples
        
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
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument(
        "--ilp-demo",
        action="store_true",
        help="Dirichlet 划分后运行 ILP 可信客户端选择演示（需 ortools）",
    )
    args, rest = p.parse_known_args()
    if args.ilp_demo:
        sys.argv = [sys.argv[0]] + rest
        demo_ilp_trusted_selection()
    else:
        main()