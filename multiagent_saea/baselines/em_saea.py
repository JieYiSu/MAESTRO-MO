"""EM-SAEA: Ensemble-Model Surrogate-Assisted Evolutionary Algorithm (PlatEMO v4.12/v4.13, 2025).

核心机制：
1. 为每个目标独立构建 4 个异构基代理模型池：
   - ``Kriging-Gaussian``
   - ``Kriging-Matern52``
   - ``CubicRBF``
   - ``SVRSurrogate`` (RBF-SVR)
2. 采用 5 折交叉验证 (5-fold CV) RMSE 按每个目标自适应计算逆平方误差集成权重：
       w_{m,j} = (e_{m,j} + eps)^{-2} / sum_l (e_{m,l} + eps)^{-2}
3. 同时融合模型间预测分歧方差与 Kriging 自身后验方差，得到集成不确定度 ``sigma_ens``。
4. 在内部 NSGA-III 代理演化（``w_max=20`` 代）中优化 LCB 修正目标 ``mu_ens - omega(t) * sigma_ens``，
   最后按参考方向生态位多样性与集成 LCB 选出 ``mu=5`` 个真实评估点。
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .common import (
    BaseSOTASAEA,
    CubicRBF,
    DaceKrigingGP,
    SVRSurrogate,
    das_dennis_vectors,
    filter_archive_duplicates,
    nondominated_mask,
    nsga3_select_indices,
    sbx_pm_offspring,
    select_surrogate_training_set,
    should_refit_hyperparams,
    unit_vectors,
)

MODEL_NAMES = ("kriging_gaussian", "kriging_matern52", "cubic_rbf", "svr_rbf")
_CV_UPDATE_ITERS = frozenset({1, 10, 20, 35, 50, 70, 90})


def compute_cv_ensemble_weights(
    X: np.ndarray,
    Y: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    n_folds: int = 5,
    rng: np.random.Generator | None = None,
    eps: float = 1e-6,
    preset_gp_g: DaceKrigingGP | None = None,
    preset_gp_m: DaceKrigingGP | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """按每个目标独立运行 k-fold CV 计算逆平方 RMSE 集成权重。

    支持传入已通过全集 MLE 优化的主模型 ``preset_gp_g`` / ``preset_gp_m``，
    在各个 fold 内直接复用超参数（仅执行 1 次 Cholesky），显著加速同时保持高保真。
    """

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n, m = Y.shape
    n_models = len(MODEL_NAMES)
    k = max(2, min(int(n_folds), n // 2))
    if rng is None:
        rng = np.random.default_rng(0)

    if preset_gp_g is None:
        preset_gp_g = DaceKrigingGP(kernel="gaussian").fit(X, Y, lb, ub, refit_hyperparams=True)
    if preset_gp_m is None:
        preset_gp_m = DaceKrigingGP(kernel="matern52").fit(X, Y, lb, ub, refit_hyperparams=True)

    # 标准化目标 RMSE 避免尺度偏差
    y_std = np.maximum(np.std(Y, axis=0), 1e-8)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    sq_errors = np.zeros((m, n_models), dtype=np.float64)
    counts = 0

    for fold_idx in range(k):
        val_idx = folds[fold_idx]
        if val_idx.size == 0:
            continue
        train_idx = np.concatenate([folds[j] for j in range(k) if j != fold_idx])
        X_tr, Y_tr = X[train_idx], Y[train_idx]
        X_va, Y_va = X[val_idx], Y[val_idx]

        # 复用主模型已优化好的超参数，每个 fold 仅需 1 次快速 Cholesky
        gp_g = DaceKrigingGP(kernel="gaussian")
        gp_g.copy_hyperparams_from(preset_gp_g)
        gp_g.fit(X_tr, Y_tr, lb, ub, refit_hyperparams=False)
        pred_g, _ = gp_g.predict(X_va, return_std=False)

        gp_m = DaceKrigingGP(kernel="matern52")
        gp_m.copy_hyperparams_from(preset_gp_m)
        gp_m.fit(X_tr, Y_tr, lb, ub, refit_hyperparams=False)
        pred_m, _ = gp_m.predict(X_va, return_std=False)

        rbf = CubicRBF().fit(X_tr, Y_tr, lb, ub)
        pred_r = rbf.predict(X_va)
        svr = SVRSurrogate().fit(X_tr, Y_tr, lb, ub)
        pred_s = svr.predict(X_va)

        for j_mod, pred in enumerate((pred_g, pred_m, pred_r, pred_s)):
            err = (pred - Y_va) / y_std[None, :]
            sq_errors[:, j_mod] += np.sum(err * err, axis=0)
        counts += val_idx.size

    rmse = np.sqrt(sq_errors / float(max(1, counts)))
    inv_sq = 1.0 / ((rmse + eps) ** 2)
    weights = inv_sq / np.maximum(np.sum(inv_sq, axis=1, keepdims=True), 1e-12)
    return weights, rmse


class EMSAEAAlgorithm(BaseSOTASAEA):
    """EM-SAEA (2025, PlatEMO) Python/EvoX 忠实复现。"""

    algorithm_name = "EM-SAEA"

    def __init__(
        self,
        *,
        n_folds: int = 5,
        cv_interval: int = 5,
        omega_base: float = 1.5,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.n_folds = int(n_folds)
        self.cv_interval = max(1, int(cv_interval))
        self.omega_base = float(omega_base)
        self.ref_vectors = das_dennis_vectors(self.n_objs, self.pop_size)
        self.weights = np.full((self.n_objs, len(MODEL_NAMES)), 1.0 / len(MODEL_NAMES), dtype=np.float64)
        self.last_rmse = np.zeros((self.n_objs, len(MODEL_NAMES)), dtype=np.float64)

        self.gp_g = DaceKrigingGP(kernel="gaussian")
        self.gp_m = DaceKrigingGP(kernel="matern52")
        self.rbf = CubicRBF()
        self.svr = SVRSurrogate()
        self.extra_stats = {"last_weights_mean": [0.25] * len(MODEL_NAMES)}

    def _fit_ensemble(self) -> None:
        train_x, train_y = select_surrogate_training_set(self.archive_x, self.archive_y, max_points=250)
        refit = should_refit_hyperparams(self.iteration)
        self.gp_g.fit(train_x, train_y, self.lb, self.ub, refit_hyperparams=refit)
        self.gp_m.fit(train_x, train_y, self.lb, self.ub, refit_hyperparams=refit)
        self.rbf.fit(train_x, train_y, self.lb, self.ub)
        self.svr.fit(train_x, train_y, self.lb, self.ub)

        if self.iteration in _CV_UPDATE_ITERS:
            self.weights, self.last_rmse = compute_cv_ensemble_weights(
                train_x,
                train_y,
                self.lb,
                self.ub,
                n_folds=self.n_folds,
                rng=self.rng,
                preset_gp_g=self.gp_g,
                preset_gp_m=self.gp_m,
            )
            self.extra_stats["last_weights_mean"] = [round(float(x), 4) for x in np.mean(self.weights, axis=0)]

    def _predict_ensemble(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu_g, sd_g = self.gp_g.predict(X, return_std=True)
        mu_m, sd_m = self.gp_m.predict(X, return_std=True)
        mu_r = self.rbf.predict(X)
        mu_s = self.svr.predict(X)
        preds = np.stack([mu_g, mu_m, mu_r, mu_s], axis=2)  # (N, M, 4)
        w = self.weights[None, :, :]  # (1, M, 4)
        mu_ens = np.sum(w * preds, axis=2)  # (N, M)

        # 总不确定度 = 模型分歧方差 + GP 加权后验方差
        disagreement_var = np.sum(w * ((preds - mu_ens[:, :, None]) ** 2), axis=2)
        gp_var = w[:, :, 0] * (sd_g ** 2) + w[:, :, 1] * (sd_m ** 2)
        sd_ens = np.sqrt(np.maximum(0.0, disagreement_var + gp_var))
        return mu_ens, sd_ens

    def _propose_infill(self, batch_size: int) -> np.ndarray:
        self._fit_ensemble()
        omega = self.omega_base * (1.0 - 0.6 * self.progress)

        pop = self._select_initial_parents(min(self.pop_size, self.archive_x.shape[0]))
        for _ in range(self.w_max):
            off = sbx_pm_offspring(
                pop,
                self.lb,
                self.ub,
                self.rng,
                n_offspring=self.pop_size,
                pc=1.0,
                eta_c=20.0,
                pm=1.0 / float(self.dim),
                eta_m=20.0,
            )
            comb_x = np.vstack([pop, off])
            mu_c, sd_c = self._predict_ensemble(comb_x)
            lcb_c = mu_c - omega * sd_c
            sel_idx = nsga3_select_indices(lcb_c, self.ref_vectors, self.pop_size)
            pop = comb_x[sel_idx]

        mu_f, sd_f = self._predict_ensemble(pop)
        lcb_f = mu_f - omega * sd_f
        nd = nondominated_mask(lcb_f)
        cand_x = pop[nd] if np.any(nd) else pop
        cand_f = lcb_f[nd] if np.any(nd) else lcb_f
        cand_s = sd_f[nd] if np.any(nd) else sd_f

        keep = filter_archive_duplicates(cand_x, self.archive_x, self.lb, self.ub, min_dist=1e-4)
        if keep.size == 0:
            return pop[:batch_size]
        cand_x, cand_f, cand_s = cand_x[keep], cand_f[keep], cand_s[keep]
        if cand_x.shape[0] <= batch_size:
            return cand_x

        # 按参考方向覆盖多样性 + 集成不确定度/距离贪心挑选 batch_size 个解
        z_min = np.min(cand_f, axis=0)
        shifted = np.maximum(0.0, cand_f - z_min)
        V = unit_vectors(self.ref_vectors)
        norms = np.maximum(np.linalg.norm(shifted, axis=1, keepdims=True), 1e-12)
        assoc = np.argmax(np.clip((shifted / norms) @ V.T, -1.0, 1.0), axis=1)

        span = np.maximum(self.ub - self.lb, 1e-12)
        C_n = (cand_x - self.lb) / span
        A_n = (self.archive_x - self.lb) / span
        d_arch = cdist(C_n, A_n).min(axis=1)
        d_norm = d_arch / max(float(np.max(d_arch)), 1e-8)
        s_norm = np.mean(cand_s / np.maximum(np.max(cand_s, axis=0), 1e-8), axis=1)
        conv = -np.linalg.norm(shifted / np.maximum(np.max(shifted, axis=0), 1e-8), axis=1)
        conv_norm = (conv - np.min(conv)) / max(float(np.ptp(conv)), 1e-8)

        base_score = 0.50 * conv_norm + 0.30 * s_norm + 0.20 * d_norm
        chosen: list[int] = []
        used_refs: set[int] = set()
        for _ in range(batch_size):
            best_i = -1
            best_v = -np.inf
            for i in range(cand_x.shape[0]):
                if i in chosen:
                    continue
                bonus = 0.40 if int(assoc[i]) not in used_refs else 0.0
                if chosen:
                    d_sel = np.linalg.norm(C_n[chosen] - C_n[i], axis=1).min()
                    bonus += 0.20 * (d_sel / max(float(np.max(d_arch)), 1e-8))
                v = float(base_score[i]) + bonus
                if v > best_v:
                    best_v = v
                    best_i = i
            chosen.append(best_i)
            used_refs.add(int(assoc[best_i]))
        return cand_x[np.asarray(chosen, dtype=np.int64)]
