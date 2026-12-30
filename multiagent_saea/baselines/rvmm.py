"""RVMM: Reference Vector-Assisted Adaptive Model Management (Liu et al., 2023, IEEE TEVC).

核心机制：
1. 对每个目标独立构建 Gaussian 核 Ordinary Kriging (DACE) 代理模型。
2. 维护双参考向量集：
   - 固定均匀 Das-Dennis 参考向量 ``V_fixed``（保障解集多样性）；
   - 自适应参考向量 ``V_adapt``（根据当前真实非支配前沿各目标极差缩放，聚焦收敛性）。
3. 采用 Amplified Upper Confidence Bound (AUCB) 采集准则：
   ``AUCB_m(x) = mu_m(x) - beta_amp(t) * sigma_m(x)``（最小化形式），
   放大系数随不确定度尺度与优化进度自适应调整，平衡探索与开发。
4. 双路并行 RVEA-APD 代理演化（分别由 ``V_adapt`` 与 ``V_fixed`` 驱动），
   再从两支路非支配集中按 3:2 比例筛选 ``mu=5`` 个高价值且互异的真实评估点。
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .common import (
    BaseSOTASAEA,
    DaceKrigingGP,
    das_dennis_vectors,
    filter_archive_duplicates,
    nondominated_mask,
    rvea_apd_select,
    sbx_pm_offspring,
    select_surrogate_training_set,
    should_refit_hyperparams,
    unit_vectors,
)


def adaptive_reference_vectors(
    base_vectors: np.ndarray,
    archive_y: np.ndarray,
) -> np.ndarray:
    """根据当前真实非支配前沿的目标尺度构造自适应参考向量集 V_adapt。"""

    nd_mask = nondominated_mask(archive_y)
    front = archive_y[nd_mask] if np.any(nd_mask) else archive_y
    if front.shape[0] < 2:
        return base_vectors.copy()
    z_min = np.min(front, axis=0)
    z_max = np.max(front, axis=0)
    span = np.maximum(z_max - z_min, 1e-6)
    scaled = base_vectors * span[None, :]
    return unit_vectors(scaled)


def compute_aucb(
    mu: np.ndarray,
    sigma: np.ndarray,
    progress: float,
    beta_base: float = 2.0,
) -> tuple[np.ndarray, float]:
    """计算最小化方向的 Amplified Upper Confidence Bound (AUCB)。

    随着迭代推进 ``progress: 0 -> 1``，基础探索系数从 ``beta_base`` 退火至
    ``0.5 * beta_base``；当候选集整体预测方差相对目标尺度偏小时，
    通过不确定度放大项避免代理早期过早坍缩到局部最优。
    """

    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 0.0)
    t = float(np.clip(progress, 0.0, 1.0))
    mu_span = np.maximum(np.max(mu, axis=0) - np.min(mu, axis=0), 1e-8)
    sigma_ratio = float(np.mean(np.mean(sigma, axis=0) / mu_span))
    # 放大因子：在不确定度适中时保持强化探索，避免低估 Kriging 方差
    amp = 1.0 + 0.5 * float(np.clip(1.0 - sigma_ratio, 0.0, 1.0)) * (1.0 - t)
    beta = float(beta_base) * (1.0 - 0.5 * t) * amp
    return mu - beta * sigma, beta


class RVMMAlgorithm(BaseSOTASAEA):
    """RVMM (Liu et al., 2023, IEEE TEVC) Python/EvoX 忠实复现。"""

    algorithm_name = "RVMM"

    def __init__(
        self,
        *,
        beta_base: float = 2.0,
        alpha: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.beta_base = float(beta_base)
        self.alpha = float(alpha)
        self.fixed_refs = das_dennis_vectors(self.n_objs, self.pop_size)
        self.gp = DaceKrigingGP(kernel="gaussian", use_ard=False)
        self.extra_stats = {"last_beta": 0.0, "adapt_picks": 0, "fixed_picks": 0}

    def _run_rvea_branch(
        self,
        init_pop: np.ndarray,
        ref_vectors: np.ndarray,
        base_progress: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """在指定参考向量集上执行 w_max 代 RVEA-APD 代理搜索，最小化 AUCB。"""

        pop = init_pop.copy()
        mu_p, sd_p = self.gp.predict(pop, return_std=True)
        aucb_p, beta = compute_aucb(mu_p, sd_p, base_progress, self.beta_base)
        self.extra_stats["last_beta"] = float(beta)

        for gen in range(1, self.w_max + 1):
            off = sbx_pm_offspring(
                pop,
                self.lb,
                self.ub,
                self.rng,
                n_offspring=max(pop.shape[0], 2),
                pc=1.0,
                eta_c=20.0,
                pm=1.0 / float(self.dim),
                eta_m=20.0,
            )
            comb_x = np.vstack([pop, off])
            mu_c, sd_c = self.gp.predict(comb_x, return_std=True)
            aucb_c, _ = compute_aucb(mu_c, sd_c, base_progress, self.beta_base)
            # 按 RVEA 进度退火角度惩罚因子
            inner_t = float(gen) / float(max(1, self.w_max))
            pop, _, sel_idx = rvea_apd_select(
                comb_x,
                aucb_c,
                ref_vectors,
                progress=inner_t,
                alpha=self.alpha,
            )
            if pop.shape[0] < 2:
                pop = init_pop.copy()
                break
            aucb_p = aucb_c[sel_idx]

        mu_f, sd_f = self.gp.predict(pop, return_std=True)
        aucb_f, _ = compute_aucb(mu_f, sd_f, base_progress, self.beta_base)
        return pop, aucb_f, sd_f

    def _select_from_branch(
        self,
        cand_x: np.ndarray,
        cand_aucb: np.ndarray,
        cand_sd: np.ndarray,
        ref_vectors: np.ndarray,
        existing_x: np.ndarray,
        n_pick: int,
        prefer_uncertainty: bool,
    ) -> np.ndarray:
        """从单支路非支配解中挑选与档案/已选点分散的候选解。"""

        if n_pick <= 0 or cand_x.shape[0] == 0:
            return np.zeros((0, self.dim), dtype=np.float64)
        nd = nondominated_mask(cand_aucb)
        pool_x = cand_x[nd] if np.any(nd) else cand_x
        pool_f = cand_aucb[nd] if np.any(nd) else cand_aucb
        pool_s = cand_sd[nd] if np.any(nd) else cand_sd

        combined_arch = np.vstack([self.archive_x, existing_x]) if existing_x.shape[0] > 0 else self.archive_x
        keep = filter_archive_duplicates(pool_x, combined_arch, self.lb, self.ub, min_dist=1e-4)
        if keep.size == 0:
            return np.zeros((0, self.dim), dtype=np.float64)
        pool_x, pool_f, pool_s = pool_x[keep], pool_f[keep], pool_s[keep]

        # 归一化目标并关联参考向量以兼顾覆盖度
        z_min = np.min(pool_f, axis=0)
        shifted = np.maximum(0.0, pool_f - z_min)
        V = unit_vectors(ref_vectors)
        norms = np.maximum(np.linalg.norm(shifted, axis=1, keepdims=True), 1e-12)
        cos_sim = np.clip((shifted / norms) @ V.T, -1.0, 1.0)
        assoc = np.argmax(cos_sim, axis=1)

        # 计算与现有真实档案及已选点的最小归一化决策空间距离
        span = np.maximum(self.ub - self.lb, 1e-12)
        P_n = (pool_x - self.lb) / span
        A_n = (combined_arch - self.lb) / span
        min_d = cdist(P_n, A_n).min(axis=1)

        # 确定综合得分
        if prefer_uncertainty:
            unc_score = np.mean(pool_s / np.maximum(np.max(pool_s, axis=0), 1e-8), axis=1)
            dist_score = min_d / max(float(np.max(min_d)), 1e-8)
            priority = 0.55 * unc_score + 0.45 * dist_score
        else:
            conv_score = -np.linalg.norm(shifted / np.maximum(np.max(shifted, axis=0), 1e-8), axis=1)
            conv_norm = (conv_score - np.min(conv_score)) / max(float(np.ptp(conv_score)), 1e-8)
            dist_score = min_d / max(float(np.max(min_d)), 1e-8)
            priority = 0.70 * conv_norm + 0.30 * dist_score

        picked_local: list[int] = []
        used_refs: set[int] = set()
        for _ in range(min(n_pick, pool_x.shape[0])):
            best_idx = -1
            best_val = -np.inf
            for i in range(pool_x.shape[0]):
                if i in picked_local:
                    continue
                # 优先选择尚未覆盖的新参考向量生态位
                bonus = 0.35 if int(assoc[i]) not in used_refs else 0.0
                if picked_local:
                    d_sel = np.linalg.norm(P_n[picked_local] - P_n[i], axis=1).min()
                    bonus += 0.25 * (d_sel / max(float(np.max(min_d)), 1e-8))
                val = float(priority[i]) + bonus
                if val > best_val:
                    best_val = val
                    best_idx = i
            if best_idx < 0:
                break
            picked_local.append(best_idx)
            used_refs.add(int(assoc[best_idx]))
        return pool_x[np.asarray(picked_local, dtype=np.int64)]

    def _propose_infill(self, batch_size: int) -> np.ndarray:
        train_x, train_y = select_surrogate_training_set(self.archive_x, self.archive_y, max_points=250)
        refit = should_refit_hyperparams(self.iteration)
        self.gp.fit(train_x, train_y, self.lb, self.ub, refit_hyperparams=refit)

        v_adapt = adaptive_reference_vectors(self.fixed_refs, self.archive_y)
        init_pop = self._select_initial_parents(min(self.fixed_refs.shape[0], self.archive_x.shape[0]))
        t = self.progress

        # 并行逻辑：双路 RVEA 搜索（自适应收敛支路 + 固定多样性支路）
        x_adapt, f_adapt, s_adapt = self._run_rvea_branch(init_pop, v_adapt, t)
        x_fixed, f_fixed, s_fixed = self._run_rvea_branch(init_pop, self.fixed_refs, t)

        n_adapt = max(1, int(round(batch_size * 0.6))) if batch_size >= 2 else batch_size
        n_fixed = batch_size - n_adapt

        picks_adapt = self._select_from_branch(
            x_adapt, f_adapt, s_adapt, v_adapt,
            existing_x=np.zeros((0, self.dim), dtype=np.float64),
            n_pick=n_adapt,
            prefer_uncertainty=False,
        )
        picks_fixed = self._select_from_branch(
            x_fixed, f_fixed, s_fixed, self.fixed_refs,
            existing_x=picks_adapt,
            n_pick=n_fixed,
            prefer_uncertainty=True,
        )
        selected = np.vstack([p for p in (picks_adapt, picks_fixed) if p.shape[0] > 0]) if (picks_adapt.shape[0] + picks_fixed.shape[0]) > 0 else np.zeros((0, self.dim))

        # 若某支路不足，用另一支路补足
        if selected.shape[0] < batch_size:
            extra_a = self._select_from_branch(
                x_adapt, f_adapt, s_adapt, v_adapt,
                existing_x=selected,
                n_pick=batch_size - selected.shape[0],
                prefer_uncertainty=False,
            )
            if extra_a.shape[0] > 0:
                selected = np.vstack([selected, extra_a])
        if selected.shape[0] < batch_size:
            extra_f = self._select_from_branch(
                x_fixed, f_fixed, s_fixed, self.fixed_refs,
                existing_x=selected,
                n_pick=batch_size - selected.shape[0],
                prefer_uncertainty=True,
            )
            if extra_f.shape[0] > 0:
                selected = np.vstack([selected, extra_f])

        self.extra_stats["adapt_picks"] = int(self.extra_stats.get("adapt_picks", 0) + picks_adapt.shape[0])
        self.extra_stats["fixed_picks"] = int(self.extra_stats.get("fixed_picks", 0) + picks_fixed.shape[0])
        return selected
