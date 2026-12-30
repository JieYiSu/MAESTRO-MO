"""SAMOEA-TL2M: Two-Level Model Management SAEA for Medium-Scale Expensive MOPs.

论文来源：Yuanchao Liu, J.L. Ding, Qian Li, Jianchang Liu (2025),
*IEEE Transactions on Systems, Man, and Cybernetics: Systems*, Vol. 55, No. 11, pp. 8166–8180.

核心机制：
1. 使用高效多输出三次径向基函数代理 (CubicRBF) 适配中维度 (D=10, 30, 50) 昂贵多目标问题。
2. 提出 Accuracy Rate Indicator (ARI) 衡量上一轮代理对新评估批的成对排序与相对档案
   非支配关系预测准确率，平滑反映当前代理模型的可靠性状态。
3. 引入反距离加权 (Inverse Distance Weighting, IDW) 在决策空间量化未采样区域不确定度。
4. 内部演化采用 Shift-Based Density Estimation (SDE) 同时驱动收敛性与多样性。
5. 双层模型管理 (Two-Level Model Management)：
   - **Level 1**（``ARI >= tau_ari``）：代理可靠，从估计非支配解中选取 SDE 最大的 ``mu=5`` 个解；
   - **Level 2**（``ARI < tau_ari``）：代理不可靠，组合 ``mu1=2`` 个高 SDE 估计非支配解 +
     ``mu2=3`` 个高 IDW 不确定度且空间分散的探索解。
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .common import (
    BaseSOTASAEA,
    CubicRBF,
    compute_sde,
    filter_archive_duplicates,
    idw_uncertainty,
    nondominated_mask,
    sbx_pm_offspring,
)


def compute_ari(
    prev_pred_y: np.ndarray,
    prev_true_y: np.ndarray,
    archive_y: np.ndarray,
) -> float:
    """计算 Accuracy Rate Indicator (ARI) ∈ [0, 1]。

    综合两项代理可靠性判据：
    1. **批内目标排序一致率**：代理对新评估批次中任意两解在各目标上的大小关系判断准确率；
    2. **相对档案非支配判断准确率**：代理预测的非支配/被支配标签与真实评估标签的一致率。
    """

    pred = np.asarray(prev_pred_y, dtype=np.float64)
    true = np.asarray(prev_true_y, dtype=np.float64)
    arch = np.asarray(archive_y, dtype=np.float64)
    n, m = true.shape
    if n == 0:
        return 0.5

    # 1. 批内成对排序一致率
    if n >= 2:
        correct_pairs = 0
        total_pairs = 0
        for obj in range(m):
            p_diff = pred[:, obj : obj + 1] - pred[None, :, obj]
            t_diff = true[:, obj : obj + 1] - true[None, :, obj]
            tri = np.triu_indices(n, k=1)
            pd_u = p_diff[tri]
            td_u = t_diff[tri]
            valid = np.abs(td_u) > 1e-12
            if np.any(valid):
                correct_pairs += int(np.sum((pd_u[valid] * td_u[valid]) > 0.0))
                total_pairs += int(np.sum(valid))
        rank_acc = float(correct_pairs) / float(total_pairs) if total_pairs > 0 else 0.5
    else:
        rank_acc = 0.5

    # 2. 相对历史档案的非支配判别一致率
    if arch.shape[0] > 0:
        pred_nd = np.array(
            [not np.any(np.all(arch <= pred[i], axis=1) & np.any(arch < pred[i], axis=1)) for i in range(n)],
            dtype=bool,
        )
        true_nd = np.array(
            [not np.any(np.all(arch <= true[i], axis=1) & np.any(arch < true[i], axis=1)) for i in range(n)],
            dtype=bool,
        )
        dom_acc = float(np.mean(pred_nd == true_nd))
    else:
        dom_acc = rank_acc

    return float(np.clip(0.55 * rank_acc + 0.45 * dom_acc, 0.0, 1.0))


class SAMOEATL2MAlgorithm(BaseSOTASAEA):
    """SAMOEA-TL2M (Liu et al., 2025, IEEE Trans. SMC: Systems) Python/EvoX 忠实复现。"""

    algorithm_name = "SAMOEA-TL2M"

    def __init__(
        self,
        *,
        ari_threshold: float = 0.60,
        ari_ema: float = 0.5,
        idw_power: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.ari_threshold = float(ari_threshold)
        self.ari_ema = float(ari_ema)
        self.idw_power = float(idw_power)
        self.rbf = CubicRBF(reg=1e-7)
        self.ari_state = 0.50
        self._last_pred_y: np.ndarray | None = None
        self._prev_archive_y: np.ndarray | None = None
        self.extra_stats = {"level1_steps": 0, "level2_steps": 0, "final_ari": 0.50}

    def _sde_environmental_select(self, X: np.ndarray, Y: np.ndarray, n_select: int) -> np.ndarray:
        """按 SDE 降序执行环境选择（先归一化目标空间）。"""

        if X.shape[0] <= n_select:
            return X.copy()
        z_min = np.min(Y, axis=0)
        span = np.maximum(np.max(Y, axis=0) - z_min, 1e-8)
        Y_n = (Y - z_min) / span
        sde = compute_sde(Y_n)
        order = np.argsort(-sde)[:n_select]
        return X[order].copy()

    def _propose_infill(self, batch_size: int) -> np.ndarray:
        self._prev_archive_y = self.archive_y.copy()
        self.rbf.fit(self.archive_x, self.archive_y, self.lb, self.ub)

        # 内部 SDE 代理演化（中维度下适当增大随机子空间交叉多样度）
        pop = self._select_initial_parents(min(self.pop_size, self.archive_x.shape[0]))
        candidate_pool_x: list[np.ndarray] = []
        pm_val = (1.5 / float(self.dim)) if self.dim >= 30 else (1.0 / float(self.dim))

        for gen in range(self.w_max):
            off = sbx_pm_offspring(
                pop,
                self.lb,
                self.ub,
                self.rng,
                n_offspring=self.pop_size,
                pc=1.0,
                eta_c=20.0,
                pm=pm_val,
                eta_m=20.0,
            )
            comb_x = np.vstack([pop, off])
            comb_y = self.rbf.predict(comb_x)
            pop = self._sde_environmental_select(comb_x, comb_y, self.pop_size)
            if gen >= self.w_max - 3:
                candidate_pool_x.append(off)

        pool_x = np.vstack([pop, *candidate_pool_x])
        keep = filter_archive_duplicates(pool_x, self.archive_x, self.lb, self.ub, min_dist=1e-4)
        if keep.size == 0:
            chosen = pop[:batch_size]
            self._last_pred_y = self.rbf.predict(chosen)
            return chosen
        pool_x = pool_x[keep]
        pool_y = self.rbf.predict(pool_x)

        # 在预测目标归一化空间计算 SDE 与非支配掩码
        z_min = np.min(pool_y, axis=0)
        span_y = np.maximum(np.max(pool_y, axis=0) - z_min, 1e-8)
        pool_yn = (pool_y - z_min) / span_y
        nd = nondominated_mask(pool_yn)
        nd_idx = np.flatnonzero(nd) if np.any(nd) else np.arange(pool_x.shape[0], dtype=np.int64)
        sde_all = compute_sde(pool_yn)

        # 双层模型管理决策（基于 ARI 评估状态）
        if self.ari_state >= self.ari_threshold:
            # Level 1：代理精度高 -> 纯 SDE 选取估计非支配解（兼顾收敛与多样性）
            self.extra_stats["level1_steps"] = int(self.extra_stats.get("level1_steps", 0) + 1)
            nd_order = nd_idx[np.argsort(-sde_all[nd_idx])]
            chosen_idx = nd_order[:batch_size].tolist()
            if len(chosen_idx) < batch_size:
                rem = np.setdiff1d(np.argsort(-sde_all), chosen_idx, assume_unique=True)
                chosen_idx.extend(rem[: batch_size - len(chosen_idx)].tolist())
        else:
            # Level 2：代理精度不足 -> 2 个最高 SDE 估计非支配解 + 3 个最高 IDW 不确定度探索解
            self.extra_stats["level2_steps"] = int(self.extra_stats.get("level2_steps", 0) + 1)
            n_l1 = max(1, int(round(batch_size * 0.4))) if batch_size >= 2 else batch_size
            n_l2 = batch_size - n_l1
            nd_order = nd_idx[np.argsort(-sde_all[nd_idx])]
            chosen_idx = nd_order[:n_l1].tolist()

            # 对剩余候选计算 IDW 不确定度，贪心挑选彼此在决策空间分散的高不确定度解
            idw = idw_uncertainty(pool_x, self.archive_x, self.lb, self.ub, power=self.idw_power)
            span_x = np.maximum(self.ub - self.lb, 1e-12)
            P_n = (pool_x - self.lb) / span_x
            available = np.ones(pool_x.shape[0], dtype=bool)
            for idx in chosen_idx:
                available[idx] = False
            for _ in range(n_l2):
                if not np.any(available):
                    break
                score = idw.copy()
                if chosen_idx:
                    d_sel = cdist(P_n, P_n[chosen_idx]).min(axis=1)
                    score = 0.65 * score + 0.35 * (d_sel / max(float(np.max(d_sel)), 1e-8))
                score = np.where(available, score, -np.inf)
                pick = int(np.argmax(score))
                chosen_idx.append(pick)
                available[pick] = False

        chosen_x = pool_x[np.asarray(chosen_idx[:batch_size], dtype=np.int64)]
        self._last_pred_y = self.rbf.predict(chosen_x)
        return chosen_x

    def _on_after_true_eval(self, X_new: np.ndarray, Y_new: np.ndarray) -> None:
        if self._last_pred_y is None or self._prev_archive_y is None:
            return
        if self._last_pred_y.shape == Y_new.shape:
            raw_ari = compute_ari(self._last_pred_y, Y_new, self._prev_archive_y)
            self.ari_state = float(self.ari_ema * raw_ari + (1.0 - self.ari_ema) * self.ari_state)
            self.extra_stats["final_ari"] = round(self.ari_state, 4)
