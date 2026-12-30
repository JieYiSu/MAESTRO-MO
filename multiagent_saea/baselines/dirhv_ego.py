"""DirHV-EGO: Hypervolume-Guided Decomposition for Parallel Expensive Multiobjective Optimization.

论文来源：Liang Zhao & Qingfu Zhang, IEEE Transactions on Evolutionary Computation (2024).

核心机制：
1. 每目标独立构建 Matérn-5/2 Ordinary Kriging 代理模型（在归一化目标空间建模）。
2. 利用修正切比雪夫 (modified Tchebycheff, mTche) 标量化为每条方向向量 ``lambda^{(k)}``
   确定当前非支配前沿诱导的轴平行改进盒上界 ``xi(lambda^{(k)})``。
3. 精确闭式计算 Expected Direction-based Hypervolume Improvement (DirHV-EI)：
       alpha_DirHV-EI(x | lambda) = prod_{i=1}^M [ (xi_i - mu_i) Phi(z_i) + sigma_i phi(z_i) ]
   其中 ``z_i = (xi_i - mu_i) / sigma_i``。
4. 使用 MOEA/D 邻域协同优化所有方向向量上的 DirHV-EI 子问题。
5. 使用基于子模性 (submodularity) 的贪心批量选择策略从候选池中挑选 ``q=5`` 个并行评估解，
   最大化联合覆盖目标 ``F(S) = sum_k max_{x in S} alpha_DirHV-EI(x | lambda^{(k)})``。
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtr

from .common import (
    BaseSOTASAEA,
    DaceKrigingGP,
    das_dennis_vectors,
    filter_archive_duplicates,
    nondominated_mask,
    normalize_objectives,
    sbx_pm_offspring,
    select_surrogate_training_set,
    should_refit_hyperparams,
)

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def compute_mTche_boxes(
    Y_nd_norm: np.ndarray,
    ref_dirs: np.ndarray,
    *,
    z_ideal: float = -0.05,
    z_ref: float = 1.10,
) -> np.ndarray:
    """计算每条方向向量下 mTche 标量化诱导的轴平行上界 ``xi`` (K, M)。

    ``g^{mTche}(y | lambda) = max_i (y_i - z_i^*) / lambda_i``
    ``s^*(lambda^{(k)}) = min_{y in Y_nd} g^{mTche}(y | lambda^{(k)})``
    ``xi_i(lambda^{(k)}) = min(z_ref, z_i^* + lambda_i^{(k)} * s^*(lambda^{(k)}))``
    """

    Y = np.asarray(Y_nd_norm, dtype=np.float64)
    lam = np.maximum(np.asarray(ref_dirs, dtype=np.float64), 1e-6)
    lam = lam / np.sum(lam, axis=1, keepdims=True)
    if Y.ndim == 1:
        Y = Y[None, :]
    K, M = lam.shape
    if Y.shape[0] == 0:
        return np.full((K, M), float(z_ref), dtype=np.float64)

    z_star = np.full(M, float(z_ideal), dtype=np.float64)
    # shape: (K, N_nd, M)
    shifted = np.maximum(Y[None, :, :] - z_star[None, None, :], 0.0)
    mtche = np.max(shifted / lam[:, None, :], axis=2)  # (K, N_nd)
    s_star = np.min(mtche, axis=1, keepdims=True)  # (K, 1)
    xi = z_star[None, :] + lam * s_star
    return np.minimum(xi, float(z_ref))


def dirhv_ei_closed_form(
    mu: np.ndarray,
    sigma: np.ndarray,
    xi: np.ndarray,
    *,
    sigma_eps: float = 1e-9,
    pairwise: bool | None = None,
) -> np.ndarray:
    """精确闭式计算 DirHV-EI（支持广播）。

    支持两种常见形状：
    - ``mu, sigma: (N, M)``, ``xi: (N, M)``（且 ``pairwise`` 为 True 或 None）-> 返回 ``(N,)``（逐一对子问题评估）；
    - ``mu, sigma: (N, M)``, ``xi: (K, M)``（或 ``pairwise=False``）-> 返回 ``(N, K)``（全候选 × 全方向矩阵）。
    """

    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 0.0)
    xi = np.asarray(xi, dtype=np.float64)

    if mu.ndim != 2 or xi.ndim != 2:
        raise ValueError("mu, sigma and xi must be 2D arrays")

    use_pairwise = (mu.shape == xi.shape and mu.shape[0] != 0) if pairwise is None else bool(pairwise)
    if use_pairwise:
        diff = xi - mu
        safe_s = np.maximum(sigma, sigma_eps)
        z = diff / safe_s
        phi = _INV_SQRT_2PI * np.exp(-0.5 * np.minimum(z * z, 700.0))
        term = np.where(
            sigma > sigma_eps,
            diff * ndtr(z) + sigma * phi,
            np.maximum(0.0, diff),
        )
        return np.prod(np.maximum(term, 0.0), axis=1)

    # 全矩阵广播: (N, 1, M) vs (1, K, M)
    diff = xi[None, :, :] - mu[:, None, :]
    s = sigma[:, None, :]
    safe_s = np.maximum(s, sigma_eps)
    z = diff / safe_s
    phi = _INV_SQRT_2PI * np.exp(-0.5 * np.minimum(z * z, 700.0))
    term = np.where(
        s > sigma_eps,
        diff * ndtr(z) + s * phi,
        np.maximum(0.0, diff),
    )
    return np.prod(np.maximum(term, 0.0), axis=2)


def submodular_batch_select(
    ei_matrix: np.ndarray,
    candidates_norm: np.ndarray,
    q: int,
    *,
    min_dist: float = 1e-3,
) -> np.ndarray:
    """子模贪心批量选择：最大化 ``F(S) = sum_k max_{x in S} DirHV-EI(x | lambda^{(k)})``。"""

    A = np.maximum(np.asarray(ei_matrix, dtype=np.float64), 0.0)
    C = np.asarray(candidates_norm, dtype=np.float64)
    n, k = A.shape
    if n == 0 or q <= 0:
        return np.zeros(0, dtype=np.int64)
    threshold = float(min_dist) * math.sqrt(float(max(1, C.shape[1])))

    current_max = np.zeros(k, dtype=np.float64)
    available = np.ones(n, dtype=bool)
    chosen: list[int] = []

    for _ in range(min(int(q), n)):
        gains = np.sum(np.maximum(A - current_max[None, :], 0.0), axis=1)
        gains = np.where(available, gains, -np.inf)
        best = int(np.argmax(gains))
        if not np.isfinite(gains[best]):
            break
        chosen.append(best)
        available[best] = False
        current_max = np.maximum(current_max, A[best])
        # 抑制决策空间中过于重合的候选点，保持并行批次多样性
        if np.any(available) and threshold > 0.0:
            dists = np.linalg.norm(C - C[best : best + 1], axis=1)
            available &= dists >= threshold

    # 若强距离过滤导致不足 q 个，放宽距离再按边际增益补齐
    if len(chosen) < min(int(q), n):
        rem_avail = np.ones(n, dtype=bool)
        rem_avail[chosen] = False
        while len(chosen) < min(int(q), n) and np.any(rem_avail):
            gains = np.sum(np.maximum(A - current_max[None, :], 0.0), axis=1)
            gains = np.where(rem_avail, gains, -np.inf)
            best = int(np.argmax(gains))
            chosen.append(best)
            rem_avail[best] = False
            current_max = np.maximum(current_max, A[best])

    return np.asarray(chosen, dtype=np.int64)


class DirHVEGOAlgorithm(BaseSOTASAEA):
    """DirHV-EGO (Zhao & Zhang, 2024, IEEE TEVC) Python/EvoX 忠实复现。"""

    algorithm_name = "DirHV-EGO"

    def __init__(
        self,
        *,
        delta_neighbor: float = 0.9,
        nr_replace: int = 2,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.delta_neighbor = float(delta_neighbor)
        self.nr_replace = int(nr_replace)
        self.ref_dirs = das_dennis_vectors(self.n_objs, self.pop_size)
        self.n_dirs = int(self.ref_dirs.shape[0])
        self.neighbor_size = max(5, int(math.ceil(0.1 * self.n_dirs)))
        dist_w = cdist(self.ref_dirs, self.ref_dirs)
        self.neighbors = np.argsort(dist_w, axis=1)[:, : self.neighbor_size]
        self.gp = DaceKrigingGP(kernel="matern52", use_ard=False)
        self.extra_stats = {"last_submodular_gain": 0.0}

    def _propose_infill(self, batch_size: int) -> np.ndarray:
        Y_norm, _, _ = normalize_objectives(self.archive_y)
        train_x, train_y = select_surrogate_training_set(self.archive_x, Y_norm, max_points=250)
        refit = should_refit_hyperparams(self.iteration)
        self.gp.fit(train_x, train_y, self.lb, self.ub, refit_hyperparams=refit)

        nd_mask = nondominated_mask(Y_norm)
        Y_nd = Y_norm[nd_mask] if np.any(nd_mask) else Y_norm
        xi_all = compute_mTche_boxes(Y_nd, self.ref_dirs, z_ideal=-0.05, z_ref=1.10)

        # 初始化 MOEA/D 协作种群（每个方向向量对应一个最优子问题解）
        init_parents = self._select_initial_parents(min(self.n_dirs, self.archive_x.shape[0]))
        if init_parents.shape[0] < self.n_dirs:
            extra = self.lb + self.rng.random((self.n_dirs - init_parents.shape[0], self.dim)) * (self.ub - self.lb)
            pop_x = np.vstack([init_parents, extra])
        else:
            pop_x = init_parents[: self.n_dirs].copy()

        # 若用完全等于档案的点初始化，加入少量扰动以推动新候选探索
        mu_p, sd_p = self.gp.predict(pop_x, return_std=True)
        pop_ei = dirhv_ei_closed_form(mu_p, sd_p, xi_all)

        # 收集演化过程中出现的高质量候选，丰富子模选择池
        pool_x_list: list[np.ndarray] = []

        # MOEA/D 协作最大化各子问题 DirHV-EI
        for _ in range(self.w_max):
            # 向量化批量生成每个方向的新子代
            parent1 = pop_x
            use_local = self.rng.random(self.n_dirs) < self.delta_neighbor
            p2_idx = np.empty(self.n_dirs, dtype=np.int64)
            for k in range(self.n_dirs):
                if use_local[k]:
                    p2_idx[k] = int(self.rng.choice(self.neighbors[k]))
                else:
                    p2_idx[k] = int(self.rng.integers(0, self.n_dirs))
            parent2 = pop_x[p2_idx]

            # 成对 SBX + PM 生成每方向一个子代
            u = self.rng.random((self.n_dirs, self.dim))
            eta_c = 20.0
            beta = np.where(
                u <= 0.5,
                (2.0 * u) ** (1.0 / (eta_c + 1.0)),
                (1.0 / np.maximum(2.0 * (1.0 - u), 1e-12)) ** (1.0 / (eta_c + 1.0)),
            )
            beta = beta * np.where(self.rng.random((self.n_dirs, self.dim)) <= 0.5, 1.0, -1.0)
            beta = np.where(self.rng.random((self.n_dirs, self.dim)) > 0.5, 1.0, beta)
            off = 0.5 * ((parent1 + parent2) - beta * (parent1 - parent2))
            off = np.clip(off, self.lb, self.ub)

            # PM
            span = np.maximum(self.ub - self.lb, 1e-12)
            site = self.rng.random(off.shape) < (1.0 / float(self.dim))
            if np.any(site):
                mu_r = self.rng.random(off.shape)
                eta_m = 20.0
                mut_pow = 1.0 / (eta_m + 1.0)
                d1 = (off - self.lb) / span
                d2 = (self.ub - off) / span
                lo_m = site & (mu_r <= 0.5)
                hi_m = site & (mu_r > 0.5)
                if np.any(lo_m):
                    val = 2.0 * mu_r[lo_m] + (1.0 - 2.0 * mu_r[lo_m]) * (np.maximum(1.0 - d1[lo_m], 0.0) ** (eta_m + 1.0))
                    off[lo_m] += (np.maximum(val, 0.0) ** mut_pow - 1.0) * span[np.nonzero(lo_m)[1]]
                if np.any(hi_m):
                    val = 2.0 * (1.0 - mu_r[hi_m]) + 2.0 * (mu_r[hi_m] - 0.5) * (np.maximum(1.0 - d2[hi_m], 0.0) ** (eta_m + 1.0))
                    off[hi_m] += (1.0 - np.maximum(val, 0.0) ** mut_pow) * span[np.nonzero(hi_m)[1]]
                off = np.clip(off, self.lb, self.ub)

            # 一次批量预测所有子代并一次性计算全方向 DirHV-EI 矩阵 (K, K)
            mu_o, sd_o = self.gp.predict(off, return_std=True)
            ei_mat = dirhv_ei_closed_form(mu_o, sd_o, xi_all, pairwise=False)
            for k in range(self.n_dirs):
                nb = self.neighbors[k]
                ei_nb = ei_mat[k, nb]
                diff = ei_nb - pop_ei[nb]
                imp_mask = diff > 0.0
                if np.any(imp_mask):
                    imp_pos = np.flatnonzero(imp_mask)
                    if imp_pos.size > self.nr_replace:
                        imp_pos = imp_pos[np.argsort(-diff[imp_pos])[: self.nr_replace]]
                    targets = nb[imp_pos]
                    pop_x[targets] = off[k]
                    pop_ei[targets] = ei_nb[imp_pos]

        pool_x_list.append(pop_x)
        # 追加一批围绕当前最优解的局部探索候选避免候选池过窄
        extra_cand = sbx_pm_offspring(pop_x, self.lb, self.ub, self.rng, n_offspring=self.n_dirs)
        pool_x_list.append(extra_cand)

        candidates = np.vstack(pool_x_list)
        keep = filter_archive_duplicates(candidates, self.archive_x, self.lb, self.ub, min_dist=1e-4)
        if keep.size == 0:
            return extra_cand[:batch_size]
        candidates = candidates[keep]

        # 精确子模贪心批量选择 q = batch_size 个并行评估解
        mu_c, sd_c = self.gp.predict(candidates, return_std=True)
        ei_matrix = dirhv_ei_closed_form(mu_c, sd_c, xi_all, pairwise=False)  # (N_cand, K)
        span = np.maximum(self.ub - self.lb, 1e-12)
        cand_norm = (candidates - self.lb) / span
        sel_idx = submodular_batch_select(ei_matrix, cand_norm, batch_size, min_dist=1e-3)
        if sel_idx.size > 0:
            total_cov = float(np.sum(np.max(ei_matrix[sel_idx], axis=0)))
            self.extra_stats["last_submodular_gain"] = total_cov
        return candidates[sel_idx]
