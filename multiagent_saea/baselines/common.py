"""5 个近三年 SOTA 代理辅助多目标算法共享基类、代理模型库与进化算子。

设计原则：
1. 与 EvoX 和 ``multiagent_saea.experiments.metrics._metrics`` 完全兼容，统一暴露
   ``dim``、``n_objs``、``pop``、``fit``、``true_eval_count``。
2. 内部 surrogate / geometry 运算统一使用 NumPy ``float64``，确保 Kriging Cholesky、
   RBF 鞍点求解与解析闭式 DirHV-EI 的数值稳定性与高吞吐速度。
3. 严格执行 ``max_true_evaluations`` 预算守卫，绝不越界评估。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from sklearn.svm import SVR
import torch

from ..optimization.lhs import generate_lhs_samples
from ..optimization.reference import _das_dennis_grid_cpu


# ---------------------------------------------------------------------------
# 几何与多目标选择工具
# ---------------------------------------------------------------------------


def das_dennis_vectors(n_objs: int, target_size: int) -> np.ndarray:
    """返回归一化单纯形 Das-Dennis 参考向量 (K, M)，float64。"""

    grid = _das_dennis_grid_cpu(int(n_objs), max(1, int(target_size)))
    return np.asarray(grid.numpy(), dtype=np.float64)


def unit_vectors(vectors: np.ndarray) -> np.ndarray:
    """将参考向量按 L2 范数单位化。"""

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def nondominated_mask(Y: np.ndarray) -> np.ndarray:
    """返回最小化目标下的非支配解布尔掩码 (N,)。"""

    Y = np.asarray(Y, dtype=np.float64)
    n = Y.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    finite = np.all(np.isfinite(Y), axis=1)
    mask = np.zeros(n, dtype=bool)
    idx = np.flatnonzero(finite)
    if idx.size == 0:
        return mask
    F = Y[idx]
    m_n = F.shape[0]
    dominated = np.zeros(m_n, dtype=bool)
    # 向量化分块处理避免大矩阵内存膨胀
    if m_n <= 512:
        le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
        lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
        dominated = np.any(le & lt, axis=0)
    else:
        for i in range(m_n):
            if dominated[i]:
                continue
            row = F[i]
            dom_by_i = np.all(row <= F, axis=1) & np.any(row < F, axis=1)
            dominated |= dom_by_i
    mask[idx[~dominated]] = True
    return mask


def fast_nondominated_sort(Y: np.ndarray) -> list[np.ndarray]:
    """返回最小化目标下的非支配分层索引列表。"""

    Y = np.asarray(Y, dtype=np.float64)
    n = Y.shape[0]
    if n == 0:
        return []
    safe_Y = np.where(np.isfinite(Y), Y, np.inf)
    le = np.all(safe_Y[:, None, :] <= safe_Y[None, :, :], axis=2)
    lt = np.any(safe_Y[:, None, :] < safe_Y[None, :, :], axis=2)
    dominates = le & lt
    incoming = dominates.sum(axis=0).astype(np.int64)
    fronts: list[np.ndarray] = []
    while True:
        front = np.flatnonzero(incoming == 0)
        if front.size == 0:
            break
        fronts.append(front)
        incoming[front] = -1
        incoming -= dominates[front].sum(axis=0)
    return fronts


def normalize_objectives(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将目标矩阵归一化到 [0, 1]^M 并返回 (Y_norm, z_min, span)。"""

    Y = np.asarray(Y, dtype=np.float64)
    finite = np.all(np.isfinite(Y), axis=1)
    if not np.any(finite):
        m = Y.shape[1]
        return np.zeros_like(Y), np.zeros(m), np.ones(m)
    z_min = np.min(Y[finite], axis=0)
    z_max = np.max(Y[finite], axis=0)
    span = np.maximum(z_max - z_min, 1e-8)
    return (Y - z_min) / span, z_min, span


def compute_sde(Y_norm: np.ndarray) -> np.ndarray:
    """Shift-Based Density Estimation (Li et al., 2014, IEEE TEVC)。

    值越大表示收敛性与多样性综合表现越优（远离被平移后的其他解）。
    """

    Y = np.asarray(Y_norm, dtype=np.float64)
    n = Y.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.array([np.inf], dtype=np.float64)
    # shifted[i, j, m] = max(Y[j, m], Y[i, m]) - Y[i, m] = max(0, Y[j, m] - Y[i, m])
    # 这是 SDE 的等价高效写法，精确一致且节省一次加减运算。
    sde_vals = np.empty(n, dtype=np.float64)
    chunk = 128
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        diff = np.maximum(0.0, Y[None, :, :] - Y[start:end, None, :])
        dists = np.linalg.norm(diff, axis=2)
        for offset in range(end - start):
            dists[offset, start + offset] = np.inf
        sde_vals[start:end] = np.min(dists, axis=1)
    return sde_vals


def rvea_apd_select(
    X: np.ndarray,
    Y: np.ndarray,
    ref_vectors: np.ndarray,
    progress: float,
    alpha: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RVEA 角度惩罚距离 (APD) 环境选择（Cheng et al., 2016, IEEE TEVC）。

    返回选中的 ``(X_sel, Y_sel, selected_indices)``。
    """

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n, m = Y.shape
    if n == 0:
        return X, Y, np.zeros(0, dtype=np.int64)
    valid = np.all(np.isfinite(Y), axis=1)
    if not np.any(valid):
        idx = np.arange(min(n, ref_vectors.shape[0]), dtype=np.int64)
        return X[idx], Y[idx], idx

    valid_idx = np.flatnonzero(valid)
    Yv = Y[valid_idx]
    z_min = np.min(Yv, axis=0)
    translated = np.maximum(0.0, Yv - z_min)

    V = unit_vectors(np.asarray(ref_vectors, dtype=np.float64))
    n_ref = V.shape[0]
    # 参考向量之间的最小夹角 gamma_j
    cos_vv = np.clip(V @ V.T, -1.0, 1.0)
    np.fill_diagonal(cos_vv, -1.0)
    gamma = np.maximum(np.arccos(np.max(cos_vv, axis=1)), 1e-6)

    norms = np.linalg.norm(translated, axis=1, keepdims=True)
    Y_unit = translated / np.maximum(norms, 1e-12)
    cos_yv = np.clip(Y_unit @ V.T, -1.0, 1.0)
    theta = np.arccos(cos_yv)
    # 每个个体关联余弦最大（夹角最小）的参考向量
    assign = np.argmin(theta, axis=1)

    t = float(np.clip(progress, 0.0, 1.0))
    penalty_factor = float(m) * (t ** float(alpha))
    selected_local: list[int] = []
    flat_norms = norms[:, 0]
    for j in range(n_ref):
        members = np.flatnonzero(assign == j)
        if members.size == 0:
            continue
        apd = (1.0 + penalty_factor * (theta[members, j] / gamma[j])) * flat_norms[members]
        best = members[int(np.argmin(apd))]
        selected_local.append(int(best))

    sel_idx = valid_idx[np.asarray(selected_local, dtype=np.int64)]
    return X[sel_idx], Y[sel_idx], sel_idx


def nsga3_select_indices(
    Y: np.ndarray,
    ref_vectors: np.ndarray,
    n_select: int,
) -> np.ndarray:
    """简洁稳定的 NumPy 版 NSGA-III 环境选择，返回索引 (<= n_select,)。"""

    Y = np.asarray(Y, dtype=np.float64)
    n, m = Y.shape
    if n <= n_select:
        return np.arange(n, dtype=np.int64)
    fronts = fast_nondominated_sort(Y)
    chosen: list[int] = []
    split_front = None
    for front in fronts:
        if len(chosen) + front.size <= n_select:
            chosen.extend(front.tolist())
        else:
            split_front = front
            break
    if split_front is None or len(chosen) >= n_select:
        return np.asarray(chosen[:n_select], dtype=np.int64)

    pool = np.asarray(chosen + split_front.tolist(), dtype=np.int64)
    Yp = Y[pool]
    z_min = np.min(Yp, axis=0)
    shifted = np.maximum(0.0, Yp - z_min)
    z_max = np.max(shifted, axis=0)
    span = np.where(z_max > 1e-8, z_max, 1.0)
    Yn = shifted / span

    V = unit_vectors(np.asarray(ref_vectors, dtype=np.float64))
    n_ref = V.shape[0]
    proj = Yn @ V.T
    perp_sq = np.maximum(0.0, np.sum(Yn ** 2, axis=1, keepdims=True) - proj ** 2)
    perp = np.sqrt(perp_sq)
    nearest_ref = np.argmin(perp, axis=1)
    nearest_dist = perp[np.arange(pool.shape[0]), nearest_ref]

    n_chosen = len(chosen)
    niche_count = np.zeros(n_ref, dtype=np.int64)
    for k in range(n_chosen):
        niche_count[nearest_ref[k]] += 1

    remaining_local = list(range(n_chosen, pool.shape[0]))
    active_ref = np.ones(n_ref, dtype=bool)
    need = n_select - n_chosen
    for _ in range(need):
        if not remaining_local:
            break
        candidates_ref = np.flatnonzero(active_ref)
        if candidates_ref.size == 0:
            chosen.extend(pool[idx] for idx in remaining_local[: need])
            break
        min_count = np.min(niche_count[candidates_ref])
        tied = candidates_ref[niche_count[candidates_ref] == min_count]
        j = int(tied[0])
        members = [idx for idx in remaining_local if nearest_ref[idx] == j]
        if not members:
            active_ref[j] = False
            # 重新选择一次
            continue
        if niche_count[j] == 0:
            pick = min(members, key=lambda idx: nearest_dist[idx])
        else:
            pick = members[0]
        chosen.append(int(pool[pick]))
        remaining_local.remove(pick)
        niche_count[j] += 1

    # 若有参考方向跳过导致尚未填满，按距离补齐
    if len(chosen) < n_select and remaining_local:
        remaining_local.sort(key=lambda idx: nearest_dist[idx])
        for idx in remaining_local:
            if len(chosen) >= n_select:
                break
            chosen.append(int(pool[idx]))
    return np.asarray(chosen[:n_select], dtype=np.int64)


# ---------------------------------------------------------------------------
# 进化算子与重复点过滤
# ---------------------------------------------------------------------------


def sbx_pm_offspring(
    parents: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    rng: np.random.Generator,
    n_offspring: int | None = None,
    *,
    pc: float = 1.0,
    eta_c: float = 20.0,
    pm: float | None = None,
    eta_m: float = 20.0,
) -> np.ndarray:
    """标准 Deb 模拟二进制交叉 (SBX) + 多项式变异 (PM)。"""

    parents = np.asarray(parents, dtype=np.float64)
    n_p, d = parents.shape
    if n_offspring is None:
        n_offspring = n_p
    if n_offspring <= 0:
        return np.zeros((0, d), dtype=np.float64)
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    span = np.maximum(ub - lb, 1e-12)
    if pm is None:
        pm = 1.0 / float(d)

    n_pairs = (n_offspring + 1) // 2
    idx1 = rng.integers(0, n_p, size=n_pairs)
    idx2 = rng.integers(0, n_p, size=n_pairs)
    p1 = parents[idx1].copy()
    p2 = parents[idx2].copy()

    # SBX
    u = rng.random((n_pairs, d))
    beta = np.where(
        u <= 0.5,
        (2.0 * u) ** (1.0 / (eta_c + 1.0)),
        (1.0 / np.maximum(2.0 * (1.0 - u), 1e-12)) ** (1.0 / (eta_c + 1.0)),
    )
    beta = beta * np.where(rng.random((n_pairs, d)) <= 0.5, 1.0, -1.0)
    no_cross_gene = rng.random((n_pairs, d)) > 0.5
    no_cross_pair = rng.random((n_pairs, 1)) > pc
    beta = np.where(no_cross_gene | no_cross_pair, 1.0, beta)

    c1 = 0.5 * ((p1 + p2) - beta * (p1 - p2))
    c2 = 0.5 * ((p1 + p2) + beta * (p1 - p2))
    offspring = np.vstack([c1, c2])[:n_offspring]

    # 多项式变异 (PM)
    offspring = np.clip(offspring, lb, ub)
    site = rng.random(offspring.shape) < pm
    if np.any(site):
        mu = rng.random(offspring.shape)
        delta1 = (offspring - lb) / span
        delta2 = (ub - offspring) / span
        mut_pow = 1.0 / (eta_m + 1.0)

        low_mask = site & (mu <= 0.5)
        high_mask = site & (mu > 0.5)

        if np.any(low_mask):
            xy = 1.0 - delta1[low_mask]
            val = 2.0 * mu[low_mask] + (1.0 - 2.0 * mu[low_mask]) * (np.maximum(xy, 0.0) ** (eta_m + 1.0))
            delta_q = np.maximum(val, 0.0) ** mut_pow - 1.0
            offspring[low_mask] += delta_q * span[np.nonzero(low_mask)[1]]

        if np.any(high_mask):
            xy = 1.0 - delta2[high_mask]
            val = 2.0 * (1.0 - mu[high_mask]) + 2.0 * (mu[high_mask] - 0.5) * (np.maximum(xy, 0.0) ** (eta_m + 1.0))
            delta_q = 1.0 - np.maximum(val, 0.0) ** mut_pow
            offspring[high_mask] += delta_q * span[np.nonzero(high_mask)[1]]

    return np.clip(offspring, lb, ub)


def filter_archive_duplicates(
    candidates: np.ndarray,
    archive_x: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    min_dist: float = 1e-4,
) -> np.ndarray:
    """过滤与历史真实档案或批内先选点过近的重复候选解，返回保留索引。"""

    candidates = np.asarray(candidates, dtype=np.float64)
    if candidates.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    span = np.maximum(np.asarray(ub, dtype=np.float64) - np.asarray(lb, dtype=np.float64), 1e-12)
    C_n = (candidates - lb) / span
    A_n = (np.asarray(archive_x, dtype=np.float64) - lb) / span if archive_x.shape[0] > 0 else np.zeros((0, C_n.shape[1]))
    # 距离阈值按 sqrt(D) 缩放保持跨维度一致语义
    threshold = float(min_dist) * math.sqrt(float(C_n.shape[1]))
    if A_n.shape[0] > 0:
        d_arch = cdist(C_n, A_n).min(axis=1)
    else:
        d_arch = np.full(C_n.shape[0], np.inf)

    keep: list[int] = []
    for i in range(C_n.shape[0]):
        if d_arch[i] < threshold:
            continue
        if keep:
            d_batch = np.linalg.norm(C_n[keep] - C_n[i], axis=1).min()
            if d_batch < threshold:
                continue
        keep.append(i)
    return np.asarray(keep, dtype=np.int64)


# ---------------------------------------------------------------------------
# 高性能数值精确代理模型库
# ---------------------------------------------------------------------------


_HYPERPARAM_REFIT_ITERS = frozenset({1, 5, 10, 20, 40, 60, 80})


def should_refit_hyperparams(iteration: int) -> bool:
    """按对数稀疏调度决定是否重新执行完整 MLE 超参数搜索。"""

    return int(iteration) in _HYPERPARAM_REFIT_ITERS


def select_surrogate_training_set(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    max_points: int = 250,
    max_nd_points: int = 150,
) -> tuple[np.ndarray, np.ndarray]:
    """PlatEMO 标准代理训练子集管理：保留前沿非支配解 + 最新评估样本。

    当样本总数 ``<= max_points`` 时直接返回全部档案；超过时优先保留当前真实非支配解
    （若非支配解超过 ``max_nd_points`` 则均匀截取），并用最近评估的新解补足至 ``max_points``。
    """

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n = X.shape[0]
    if n <= max_points:
        return X, Y
    nd_idx = np.flatnonzero(nondominated_mask(Y))
    if nd_idx.size > max_nd_points:
        step_sel = np.linspace(0, nd_idx.size - 1, num=max_nd_points, dtype=np.int64)
        nd_idx = nd_idx[step_sel]
    chosen = set(int(i) for i in nd_idx.tolist())
    # 从最新评估解倒序补足，保证代理反映当前搜索前沿最新动态
    selected: list[int] = sorted(chosen)
    need = max_points - len(selected)
    if need > 0:
        recent = [i for i in range(n - 1, -1, -1) if i not in chosen]
        selected.extend(recent[:need])
    idx = np.asarray(sorted(selected), dtype=np.int64)
    return X[idx], Y[idx]


def _kernel_from_dists(dists: np.ndarray, theta: float, kernel: str = "matern52") -> np.ndarray:
    r = dists / max(float(theta), 1e-6)
    if kernel == "gaussian":
        return np.exp(-0.5 * r * r)
    s5r = math.sqrt(5.0) * r
    return (1.0 + s5r + (5.0 / 3.0) * r * r) * np.exp(-s5r)


def _kernel_matrix(
    X1: np.ndarray,
    X2: np.ndarray,
    theta: float,
    kernel: str = "matern52",
) -> np.ndarray:
    return _kernel_from_dists(cdist(X1, X2, metric="euclidean"), theta, kernel)


class _SingleOutputKriging:
    """精确 float64 Ordinary Kriging (DACE 形式：常数均值 GLS + 预计算 L^{-1} 快速预测)。"""

    def __init__(self, kernel: str = "matern52", use_ard: bool = False) -> None:
        self.kernel = kernel
        self.use_ard = bool(use_ard)
        self.theta: float = 0.8
        self.nugget: float = 1e-4
        self.ard_weights: np.ndarray | None = None
        self._X_scaled: np.ndarray | None = None
        self._L_inv: np.ndarray | None = None
        self._w_ones: np.ndarray | None = None
        self._mu0: float = 0.0
        self._alpha: np.ndarray | None = None
        self._denom: float = 1.0
        self._sigma2_p: float = 1.0
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._constant: bool = False

    def _profile_nll(self, D_mat: np.ndarray, y: np.ndarray, ones: np.ndarray, theta: float, nugget: float) -> float:
        n = D_mat.shape[0]
        K = _kernel_from_dists(D_mat, theta, self.kernel)
        K[np.diag_indices(n)] += nugget
        try:
            cho = cho_factor(K, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return float("inf")
        rhs = np.column_stack([y, ones])
        sol = cho_solve(cho, rhs, check_finite=False)
        k_inv_y = sol[:, 0]
        k_inv_1 = sol[:, 1]
        denom = float(ones @ k_inv_1)
        if denom <= 1e-12:
            return float("inf")
        mu0 = float(ones @ k_inv_y) / denom
        resid = y - mu0
        k_inv_r = k_inv_y - mu0 * k_inv_1
        sigma2 = float(resid @ k_inv_r) / float(n)
        if sigma2 <= 1e-15 or not math.isfinite(sigma2):
            sigma2 = 1e-15
        logdet = 2.0 * float(np.sum(np.log(np.diag(cho[0]))))
        return float(n) * math.log(sigma2) + logdet

    def fit(
        self,
        X_norm: np.ndarray,
        y_raw: np.ndarray,
        *,
        refit_hyperparams: bool = True,
        precomputed_dists: np.ndarray | None = None,
    ) -> None:
        X_norm = np.asarray(X_norm, dtype=np.float64)
        y_raw = np.asarray(y_raw, dtype=np.float64).ravel()
        n, d = X_norm.shape
        self._y_mean = float(np.mean(y_raw))
        y_std = float(np.std(y_raw))
        if y_std < 1e-10 or n < 3:
            self._constant = True
            self._y_std = 1.0
            return
        self._constant = False
        self._y_std = y_std
        y = (y_raw - self._y_mean) / y_std

        if self.use_ard and (refit_hyperparams or self.ard_weights is None):
            xc = X_norm - np.mean(X_norm, axis=0, keepdims=True)
            x_std = np.maximum(np.std(xc, axis=0), 1e-8)
            corr = np.abs((xc / x_std).T @ y) / float(max(1, n))
            w = np.clip(0.35 + 1.65 * corr, 0.25, 2.0)
            w /= max(float(np.mean(w)), 1e-8)
            self.ard_weights = w

        if self.use_ard and self.ard_weights is not None:
            X_s = X_norm * self.ard_weights
            D_mat = cdist(X_s, X_s, metric="euclidean")
        else:
            X_s = X_norm
            D_mat = precomputed_dists if precomputed_dists is not None else cdist(X_s, X_s, metric="euclidean")

        ones = np.ones(n, dtype=np.float64)
        if refit_hyperparams or self._X_scaled is None:
            d_scale = math.sqrt(float(d))
            candidates_theta = np.geomspace(0.15 * d_scale, 4.0 * d_scale, num=6)
            candidates_nugget = (1e-5, 1e-3)
            best_nll = float("inf")
            best_pair = (float(d_scale), 1e-4)
            for nug in candidates_nugget:
                for th in candidates_theta:
                    nll = self._profile_nll(D_mat, y, ones, float(th), float(nug))
                    if nll < best_nll:
                        best_nll = nll
                        best_pair = (float(th), float(nug))
            best_th, best_nug = best_pair
            lo = max(0.05 * d_scale, best_th * 0.55)
            hi = min(6.0 * d_scale, best_th * 1.8)
            phi = (math.sqrt(5.0) - 1.0) / 2.0
            a, b = lo, hi
            c = b - phi * (b - a)
            e = a + phi * (b - a)
            fc = self._profile_nll(D_mat, y, ones, c, best_nug)
            fe = self._profile_nll(D_mat, y, ones, e, best_nug)
            for _ in range(4):
                if fc < fe:
                    b, e, fe = e, c, fc
                    c = b - phi * (b - a)
                    fc = self._profile_nll(D_mat, y, ones, c, best_nug)
                else:
                    a, c, fc = c, e, fe
                    e = a + phi * (b - a)
                    fe = self._profile_nll(D_mat, y, ones, e, best_nug)
            self.theta = float(c if fc < fe else e)
            self.nugget = float(best_nug)

        # 带 jitter 阶梯退避的最终 Cholesky 分解 + 预计算 L^{-1} 加速预测
        K_base = _kernel_from_dists(D_mat, self.theta, self.kernel)
        cho = None
        for jitter in (self.nugget, max(self.nugget * 10.0, 1e-4), 1e-3, 1e-2, 1e-1):
            K = K_base.copy()
            K[np.diag_indices(n)] += jitter
            try:
                cho = cho_factor(K, lower=True, check_finite=False)
                self.nugget = float(jitter)
                break
            except np.linalg.LinAlgError:
                continue
        if cho is None:
            self._constant = True
            return

        L = cho[0]
        L_inv = solve_triangular(L, np.eye(n, dtype=np.float64), lower=True, check_finite=False)
        w_y = L_inv @ y
        w_1 = L_inv @ ones
        denom = max(float(w_1 @ w_1), 1e-12)
        mu0 = float(w_1 @ w_y) / denom
        w_r = w_y - mu0 * w_1
        alpha = L_inv.T @ w_r
        sigma2_p = max(float(w_r @ w_r) / float(n), 1e-12)

        self._X_scaled = X_s
        self._L_inv = L_inv
        self._w_ones = w_1
        self._mu0 = mu0
        self._alpha = alpha
        self._denom = denom
        self._sigma2_p = sigma2_p

    def predict(
        self,
        X_norm: np.ndarray,
        *,
        return_std: bool = True,
        precomputed_dists: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        X_norm = np.asarray(X_norm, dtype=np.float64)
        n_q = X_norm.shape[0]
        if self._constant or self._L_inv is None or self._X_scaled is None or self._alpha is None:
            return np.full(n_q, self._y_mean, dtype=np.float64), np.zeros(n_q, dtype=np.float64)
        if self.use_ard and self.ard_weights is not None:
            D_star = cdist(self._X_scaled, X_norm * self.ard_weights, metric="euclidean")
        else:
            D_star = precomputed_dists if precomputed_dists is not None else cdist(self._X_scaled, X_norm, metric="euclidean")
        K_star = _kernel_from_dists(D_star, self.theta, self.kernel)  # (N, Q)
        mean_norm = self._mu0 + K_star.T @ self._alpha
        mean = mean_norm * self._y_std + self._y_mean
        if not return_std:
            return mean, np.zeros(n_q, dtype=np.float64)
        # V = L^{-1} K_* => k_*^T K^{-1} k_* = ||V||_2^2, 1^T K^{-1} k_* = w_1^T V
        V = self._L_inv @ K_star
        k_inv_k = np.sum(V * V, axis=0)
        u = 1.0 - (self._w_ones @ V)
        var_norm = self._sigma2_p * np.maximum(0.0, 1.0 - k_inv_k + (u * u) / self._denom)
        std = np.sqrt(var_norm) * self._y_std
        return mean, std


class DaceKrigingGP:
    """多输出 Ordinary Kriging 代理封装，跨目标共享距离矩阵。"""

    def __init__(self, kernel: str = "matern52", use_ard: bool = False) -> None:
        self.kernel = kernel
        self.use_ard = bool(use_ard)
        self.models: list[_SingleOutputKriging] = []
        self._lb: np.ndarray | None = None
        self._ub: np.ndarray | None = None
        self._span: np.ndarray | None = None
        self._X_n: np.ndarray | None = None

    def copy_hyperparams_from(self, other: "DaceKrigingGP") -> None:
        """复制另一已拟合 DaceKrigingGP 的各目标超参数，用于 CV 快速拟合。"""

        if len(other.models) == 0:
            return
        self.models = [_SingleOutputKriging(kernel=self.kernel, use_ard=self.use_ard) for _ in other.models]
        for dst, src in zip(self.models, other.models):
            dst.theta = float(src.theta)
            dst.nugget = float(src.nugget)
            dst.ard_weights = None if src.ard_weights is None else src.ard_weights.copy()

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        *,
        refit_hyperparams: bool = True,
    ) -> "DaceKrigingGP":
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        self._lb = np.asarray(lb, dtype=np.float64)
        self._ub = np.asarray(ub, dtype=np.float64)
        self._span = np.maximum(self._ub - self._lb, 1e-12)
        X_n = (X - self._lb) / self._span
        self._X_n = X_n
        m = Y.shape[1]
        if len(self.models) != m:
            self.models = [_SingleOutputKriging(kernel=self.kernel, use_ard=self.use_ard) for _ in range(m)]
            refit_hyperparams = True
        shared_dists = None if self.use_ard else cdist(X_n, X_n, metric="euclidean")
        for j in range(m):
            self.models[j].fit(
                X_n,
                Y[:, j],
                refit_hyperparams=refit_hyperparams,
                precomputed_dists=shared_dists,
            )
        return self

    def predict(self, X: np.ndarray, *, return_std: bool = True) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        X_n = (X - self._lb) / self._span
        m = len(self.models)
        means = np.empty((X.shape[0], m), dtype=np.float64)
        stds = np.empty((X.shape[0], m), dtype=np.float64)
        shared_dists = (
            None
            if (self.use_ard or self._X_n is None)
            else cdist(self._X_n, X_n, metric="euclidean")
        )
        for j, model in enumerate(self.models):
            mu, sd = model.predict(X_n, return_std=return_std, precomputed_dists=shared_dists)
            means[:, j] = mu
            stds[:, j] = sd
        return means, stds


class CubicRBF:
    """带线性多项式尾的多输出三次径向基函数代理 (phi(r) = r^3)。"""

    def __init__(self, reg: float = 1e-8) -> None:
        self.reg = float(reg)
        self._X_n: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        self._poly: np.ndarray | None = None
        self._lb: np.ndarray | None = None
        self._span: np.ndarray | None = None
        self._y_mean: np.ndarray | None = None
        self._y_std: np.ndarray | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> "CubicRBF":
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        self._lb = np.asarray(lb, dtype=np.float64)
        self._span = np.maximum(np.asarray(ub, dtype=np.float64) - self._lb, 1e-12)
        X_n = (X - self._lb) / self._span
        n, d = X_n.shape
        self._y_mean = np.mean(Y, axis=0)
        y_std = np.std(Y, axis=0)
        self._y_std = np.where(y_std > 1e-10, y_std, 1.0)
        Y_n = (Y - self._y_mean) / self._y_std

        D_mat = cdist(X_n, X_n, metric="euclidean")
        Phi = D_mat ** 3
        Phi[np.diag_indices(n)] += self.reg
        P = np.hstack([np.ones((n, 1), dtype=np.float64), X_n])
        zeros = np.zeros((d + 1, d + 1), dtype=np.float64)
        zeros[np.diag_indices(d + 1)] = 1e-10
        A = np.block([[Phi, P], [P.T, zeros]])
        rhs = np.vstack([Y_n, np.zeros((d + 1, Y.shape[1]), dtype=np.float64)])
        try:
            sol = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            sol, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
        self._X_n = X_n
        self._weights = sol[:n]
        self._poly = sol[n:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        X_n = (X - self._lb) / self._span
        D_mat = cdist(X_n, self._X_n, metric="euclidean")
        Phi = D_mat ** 3
        P = np.hstack([np.ones((X_n.shape[0], 1), dtype=np.float64), X_n])
        Y_n = Phi @ self._weights + P @ self._poly
        return Y_n * self._y_std + self._y_mean


def idw_uncertainty(
    X_cand: np.ndarray,
    X_train: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    power: float = 2.0,
) -> np.ndarray:
    """决策空间反距离加权 (IDW) 预测不确定度（SAMOEA-TL2M）。

    距训练样本越远，不确定度越高；与样本重合处为 0。
    采用距离归一化平滑映射：``u(x) = min_dist(x) / (min_dist(x) + mean_nn_scale)``
    与 IDW 密度权重的几何结合，值域为 ``[0, 1)``。
    """

    lb = np.asarray(lb, dtype=np.float64)
    span = np.maximum(np.asarray(ub, dtype=np.float64) - lb, 1e-12)
    C_n = (np.asarray(X_cand, dtype=np.float64) - lb) / span
    T_n = (np.asarray(X_train, dtype=np.float64) - lb) / span
    if C_n.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    if T_n.shape[0] == 0:
        return np.ones(C_n.shape[0], dtype=np.float64)
    dists = np.maximum(cdist(C_n, T_n, metric="euclidean"), 1e-12)
    min_d = np.min(dists, axis=1)
    weights = dists ** (-float(power))
    # 反距离加权局部稀疏度指标（越稀疏、最近邻越远，IDW 不确定度越大）
    inv_density = 1.0 / np.maximum(np.sum(weights, axis=1), 1e-12)
    scale = math.sqrt(float(C_n.shape[1])) * 0.25
    return 0.5 * (min_d / (min_d + scale)) + 0.5 * (inv_density ** (1.0 / float(power)) / (inv_density ** (1.0 / float(power)) + scale))


class SVRSurrogate:
    """基于 sklearn RBF-SVR 的多输出代理封装。"""

    def __init__(self, C: float = 10.0, epsilon: float = 0.01) -> None:
        self.C = float(C)
        self.epsilon = float(epsilon)
        self.models: list[SVR | None] = []
        self._lb: np.ndarray | None = None
        self._span: np.ndarray | None = None
        self._y_mean: np.ndarray | None = None
        self._y_std: np.ndarray | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> "SVRSurrogate":
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        self._lb = np.asarray(lb, dtype=np.float64)
        self._span = np.maximum(np.asarray(ub, dtype=np.float64) - self._lb, 1e-12)
        X_n = (X - self._lb) / self._span
        self._y_mean = np.mean(Y, axis=0)
        y_std = np.std(Y, axis=0)
        self._y_std = np.where(y_std > 1e-10, y_std, 1.0)
        Y_n = (Y - self._y_mean) / self._y_std

        self.models = []
        for j in range(Y.shape[1]):
            if y_std[j] < 1e-10 or X_n.shape[0] < 3:
                self.models.append(None)
                continue
            svr = SVR(kernel="rbf", C=self.C, epsilon=self.epsilon, gamma="scale")
            svr.fit(X_n, Y_n[:, j])
            self.models.append(svr)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        X_n = (X - self._lb) / self._span
        out = np.empty((X.shape[0], len(self.models)), dtype=np.float64)
        for j, svr in enumerate(self.models):
            if svr is None:
                out[:, j] = self._y_mean[j]
            else:
                out[:, j] = svr.predict(X_n) * self._y_std[j] + self._y_mean[j]
        return out


# ---------------------------------------------------------------------------
# SOTA SAEA 统一基类
# ---------------------------------------------------------------------------


class BaseSOTASAEA(ABC):
    """与 EvoX ``metrics._metrics`` 接口完全兼容的 SOTA 代理辅助算法基类。"""

    algorithm_name: str = "BaseSOTASAEA"

    def __init__(
        self,
        *,
        pop_size: int,
        lb: torch.Tensor | np.ndarray,
        ub: torch.Tensor | np.ndarray,
        n_objs: int,
        initial_evaluations: int = 100,
        max_true_evaluations: int = 600,
        infill_size: int = 5,
        w_max: int = 20,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.pop_size = int(pop_size)
        self.n_objs = int(n_objs)
        self.initial_evaluations = int(initial_evaluations)
        self.max_true_evaluations = int(max_true_evaluations)
        self.infill_size = int(infill_size)
        self.w_max = int(w_max)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(self.seed)

        lb_arr = np.asarray(lb.detach().cpu().numpy() if isinstance(lb, torch.Tensor) else lb, dtype=np.float64).ravel()
        ub_arr = np.asarray(ub.detach().cpu().numpy() if isinstance(ub, torch.Tensor) else ub, dtype=np.float64).ravel()
        self.lb = lb_arr
        self.ub = ub_arr
        self.dim = int(lb_arr.shape[0])

        self.archive_x = np.zeros((0, self.dim), dtype=np.float64)
        self.archive_y = np.zeros((0, self.n_objs), dtype=np.float64)
        self.iteration = 0
        self.extra_stats: dict[str, Any] = {}

        # 与 multiagent_saea.experiments.metrics._metrics 兼容的属性
        self.pop = torch.zeros((0, self.dim), dtype=torch.float32, device=self.device)
        self.fit = torch.zeros((0, self.n_objs), dtype=torch.float32, device=self.device)
        self.true_eval_count = torch.zeros((), dtype=torch.long, device=self.device)

    @property
    def evaluated(self) -> int:
        return int(self.archive_x.shape[0])

    @property
    def progress(self) -> float:
        denom = max(1, self.max_true_evaluations - self.initial_evaluations)
        return float(np.clip((self.evaluated - self.initial_evaluations) / float(denom), 0.0, 1.0))

    def _lhs_sample(self, n: int) -> np.ndarray:
        return generate_lhs_samples(n, self.dim, self.lb, self.ub, seed=self.seed)

    def _evaluate_true(self, problem: Any, X_np: np.ndarray) -> np.ndarray:
        """执行真实黑盒评估，严格截断到 ``max_true_evaluations``。"""

        X_np = np.asarray(X_np, dtype=np.float64)
        if X_np.ndim == 1:
            X_np = X_np[None, :]
        remaining = self.max_true_evaluations - self.evaluated
        if remaining <= 0 or X_np.shape[0] == 0:
            return np.zeros((0, self.n_objs), dtype=np.float64)
        if X_np.shape[0] > remaining:
            X_np = X_np[:remaining]
        X_np = np.clip(X_np, self.lb, self.ub)

        x_tensor = torch.as_tensor(X_np, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            y_tensor = problem.evaluate(x_tensor)
        Y_np = y_tensor.detach().cpu().double().numpy()
        if Y_np.ndim == 1:
            Y_np = Y_np[:, None]

        self.archive_x = np.vstack([self.archive_x, X_np])
        self.archive_y = np.vstack([self.archive_y, Y_np])
        self.pop = torch.as_tensor(self.archive_x, dtype=torch.float32, device=self.device)
        self.fit = torch.as_tensor(self.archive_y, dtype=torch.float32, device=self.device)
        self.true_eval_count = torch.as_tensor(self.evaluated, dtype=torch.long, device=self.device)
        return Y_np

    def _select_initial_parents(self, n_parents: int) -> np.ndarray:
        """从当前档案按非支配分层优先提取演化初始父代种群。"""

        if self.archive_x.shape[0] <= n_parents:
            return self.archive_x.copy()
        fronts = fast_nondominated_sort(self.archive_y)
        chosen: list[int] = []
        for f in fronts:
            if len(chosen) + f.size <= n_parents:
                chosen.extend(f.tolist())
            else:
                perm = self.rng.permutation(f)
                chosen.extend(perm[: n_parents - len(chosen)].tolist())
                break
        return self.archive_x[np.asarray(chosen, dtype=np.int64)].copy()

    def _ensure_batch_size(self, candidates: np.ndarray, target: int) -> np.ndarray:
        """去重并确保恰好返回 target 个合法决策向量。"""

        candidates = np.asarray(candidates, dtype=np.float64)
        if candidates.ndim == 1 and candidates.size == self.dim:
            candidates = candidates[None, :]
        elif candidates.size == 0:
            candidates = np.zeros((0, self.dim), dtype=np.float64)
        candidates = np.clip(candidates, self.lb, self.ub)
        keep = filter_archive_duplicates(candidates, self.archive_x, self.lb, self.ub, min_dist=1e-4)
        selected = candidates[keep]
        if selected.shape[0] >= target:
            return selected[:target]

        # 若去重后不足，使用当前非支配父代做 SBX+PM 扰动补足
        attempts = 0
        while selected.shape[0] < target and attempts < 8:
            attempts += 1
            need = max(target * 2, 10)
            parents = self._select_initial_parents(min(self.pop_size, self.archive_x.shape[0]))
            extra = sbx_pm_offspring(parents, self.lb, self.ub, self.rng, n_offspring=need, pm=1.0 / self.dim)
            combined_arch = np.vstack([self.archive_x, selected]) if selected.shape[0] > 0 else self.archive_x
            keep_e = filter_archive_duplicates(extra, combined_arch, self.lb, self.ub, min_dist=1e-4)
            if keep_e.size > 0:
                selected = np.vstack([selected, extra[keep_e]])
        if selected.shape[0] < target:
            filler = self.lb + self.rng.random((target - selected.shape[0], self.dim)) * (self.ub - self.lb)
            selected = np.vstack([selected, filler])
        return np.clip(selected[:target], self.lb, self.ub)

    def _on_after_true_eval(self, X_new: np.ndarray, Y_new: np.ndarray) -> None:
        """子类可选钩子：在每批真实评估完成后更新内部指标或自适应状态。"""

    @abstractmethod
    def _propose_infill(self, batch_size: int) -> np.ndarray:
        """子类实现核心代理建模与采集/模型管理逻辑，返回 (batch_size, D)。"""

    def run(self, problem: Any) -> "BaseSOTASAEA":
        """执行完整优化闭环直至精确耗尽 ``max_true_evaluations``。"""

        init_n = min(self.initial_evaluations, self.max_true_evaluations)
        X_init = self._lhs_sample(init_n)
        self._evaluate_true(problem, X_init)

        while self.evaluated < self.max_true_evaluations:
            self.iteration += 1
            remaining = self.max_true_evaluations - self.evaluated
            batch_size = min(self.infill_size, remaining)
            proposed = self._propose_infill(batch_size)
            batch = self._ensure_batch_size(proposed, batch_size)
            Y_new = self._evaluate_true(problem, batch)
            self._on_after_true_eval(batch, Y_new)
        return self
