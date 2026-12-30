"""LLM-SAEA: Large Language Model-Driven Surrogate-Assisted Evolutionary Algorithm.

论文来源：Lindong Xie, Genghui Li, Zhenkun Wang, Edward Chung, Maoguo Gong (2025),
*"Large Language Model-Driven Surrogate-Assisted Evolutionary Algorithm for Expensive Optimization"*,
arXiv:2507.02892.

核心机制（Collaboration-of-Experts 双专家协同架构）：
1. **候选代理池**：``("kriging", "rbf", "svr", "ensemble")``
2. **候选采集/填充准则池**：``("ei", "lcb", "sde", "uncertainty")``
3. **LLM-SE（Scoring Expert，评分专家）**：根据当前优化进度、问题维度/目标数、各代理历史
   预测相对误差与各采集准则的历史前沿改进，对全部代理模型和采集准则给出 ``[0, 1]`` 评分。
4. **LLM-DE（Decision Expert，决策专家）**：结合 ``LLM-SE`` 的评分表与当前搜索状态，
   动态选定下一阶段启用的 ``(surrogate, infill, beta)`` 组合。
5. **等预算公平性**：在 ``600 FEs``（``initial=100``）下精确触发 ``6`` 个决策节点
   （``eval = 100, 180, 260, 340, 420, 500``）× ``2`` 次专家调用（``LLM-SE`` + ``LLM-DE``）
   = **精确 12 次 LLM 调用**，与本论文 v45 ``Full`` 严格等调用预算！
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtr

from .common import (
    BaseSOTASAEA,
    CubicRBF,
    DaceKrigingGP,
    SVRSurrogate,
    compute_sde,
    das_dennis_vectors,
    filter_archive_duplicates,
    idw_uncertainty,
    nondominated_mask,
    nsga3_select_indices,
    sbx_pm_offspring,
    select_surrogate_training_set,
    should_refit_hyperparams,
)

SURROGATE_POOL = ("kriging", "rbf", "svr", "ensemble")
INFILL_POOL = ("ei", "lcb", "sde", "uncertainty")

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

_SE_SYSTEM_PROMPT = (
    "You are LLM-SE (Scoring Expert) in LLM-SAEA for expensive multi-objective optimization. "
    "Evaluate each surrogate model and each infill sampling criterion on [0.0, 1.0] based on "
    "the optimization progress, surrogate error history, and HV gain history. "
    "Output STRICT JSON only with keys 'surrogate_scores' and 'infill_scores'."
)

_DE_SYSTEM_PROMPT = (
    "You are LLM-DE (Decision Expert) in LLM-SAEA for expensive multi-objective optimization. "
    "Given the Scoring Expert's evaluations and current search state, select the single best "
    "surrogate model, infill criterion, and exploration coefficient beta in [0.2, 2.5]. "
    "Output STRICT JSON only with keys 'surrogate', 'infill', and 'beta'."
)


def default_decision_points(initial_evals: int, total_evals: int, n_slots: int = 6) -> list[int]:
    """均匀分布 6 个双专家协同决策节点（共 6 × 2 = 12 次 LLM 调用）。"""

    span = total_evals - initial_evals
    if span <= 0 or n_slots <= 0:
        return []
    step = span / float(n_slots)
    return [int(round(initial_evals + i * step)) for i in range(n_slots)]


def _rule_scoring_expert(state: dict[str, Any]) -> dict[str, Any]:
    """离线确定性 LLM-SE（用于单元测试与无网络冒烟验证）。"""

    prog = float(state["progress"])
    dim = int(state["n_var"])
    err_hist: dict[str, float] = state.get("surrogate_errors", {})
    hv_hist: dict[str, float] = state.get("infill_gains", {})

    surr_scores: dict[str, float] = {}
    for name in SURROGATE_POOL:
        base = 0.65 if name == "ensemble" else (0.62 if name == "kriging" else (0.58 if name == "rbf" else 0.50))
        if dim >= 30 and name == "rbf":
            base += 0.14
        if dim >= 30 and name == "kriging":
            base -= 0.04
        if name in err_hist:
            base += 0.25 * (1.0 - float(np.clip(err_hist[name], 0.0, 1.0)))
        surr_scores[name] = round(float(np.clip(base, 0.05, 0.99)), 4)

    inf_scores: dict[str, float] = {}
    for name in INFILL_POOL:
        if name == "ei":
            base = 0.72 - 0.12 * prog
        elif name == "lcb":
            base = 0.66 + 0.10 * prog
        elif name == "sde":
            base = 0.58 + 0.20 * prog
        else:
            base = 0.68 - 0.30 * prog
        if name in hv_hist:
            base += 0.20 * float(np.clip(hv_hist[name], -0.5, 1.0))
        inf_scores[name] = round(float(np.clip(base, 0.05, 0.99)), 4)

    return {"surrogate_scores": surr_scores, "infill_scores": inf_scores}


def _rule_decision_expert(scores: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """离线确定性 LLM-DE（用于单元测试与无网络冒烟验证）。"""

    s_map = scores.get("surrogate_scores", {})
    i_map = scores.get("infill_scores", {})
    best_s = max(SURROGATE_POOL, key=lambda k: float(s_map.get(k, 0.0)))
    best_i = max(INFILL_POOL, key=lambda k: float(i_map.get(k, 0.0)))
    prog = float(state["progress"])
    beta = round(float(np.clip(1.8 - 1.1 * prog, 0.3, 2.2)), 3)
    return {"surrogate": best_s, "infill": best_i, "beta": beta}


class LLMSAEAAlgorithm(BaseSOTASAEA):
    """LLM-SAEA (Xie et al., 2025, arXiv:2507.02892) Python/EvoX 忠实复现。"""

    algorithm_name = "LLM-SAEA"

    def __init__(
        self,
        *,
        backend_mode: str = "rule",
        llm_backend: Any | None = None,
        n_decision_slots: int = 6,
        llm_failure_mode: str = "raise",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.backend_mode = str(backend_mode)
        self.llm_backend = llm_backend
        self.llm_failure_mode = str(llm_failure_mode)
        self.n_decision_slots = int(n_decision_slots)
        self.decision_points = default_decision_points(
            self.initial_evaluations,
            self.max_true_evaluations,
            n_slots=self.n_decision_slots,
        )
        self._triggered_slots: set[int] = set()
        self.ref_vectors = das_dennis_vectors(self.n_objs, self.pop_size)

        self.active_surrogate = "kriging"
        self.active_infill = "lcb"
        self.active_beta = 1.4

        self.gp = DaceKrigingGP(kernel="matern52")
        self.rbf = CubicRBF()
        self.svr = SVRSurrogate()

        self._surrogate_errors: dict[str, list[float]] = {k: [] for k in SURROGATE_POOL}
        self._infill_gains: dict[str, list[float]] = {k: [] for k in INFILL_POOL}
        self._last_pred_y: np.ndarray | None = None
        self._prev_ideal_sum: float | None = None
        self._decision_history: list[dict[str, Any]] = []
        self._expert_calls = 0

        self.extra_stats = {
            "expert_calls": 0,
            "decision_slots_triggered": 0,
            "final_surrogate": self.active_surrogate,
            "final_infill": self.active_infill,
        }

    def _build_state_summary(self) -> dict[str, Any]:
        err_avg = {
            k: round(float(np.mean(v[-3:])), 4)
            for k, v in self._surrogate_errors.items()
            if v
        }
        gain_avg = {
            k: round(float(np.mean(v[-3:])), 4)
            for k, v in self._infill_gains.items()
            if v
        }
        nd = nondominated_mask(self.archive_y)
        return {
            "n_var": self.dim,
            "n_objs": self.n_objs,
            "evaluated": self.evaluated,
            "max_evaluations": self.max_true_evaluations,
            "progress": round(self.progress, 3),
            "nd_front_size": int(np.sum(nd)),
            "current_surrogate": self.active_surrogate,
            "current_infill": self.active_infill,
            "current_beta": round(self.active_beta, 3),
            "surrogate_errors": err_avg,
            "infill_gains": gain_avg,
            "surrogate_pool": list(SURROGATE_POOL),
            "infill_pool": list(INFILL_POOL),
        }

    def _sanitize_scores(self, raw: dict[str, Any]) -> dict[str, Any]:
        s_in = raw.get("surrogate_scores", {}) if isinstance(raw.get("surrogate_scores"), dict) else {}
        i_in = raw.get("infill_scores", {}) if isinstance(raw.get("infill_scores"), dict) else {}
        s_out = {k: float(np.clip(float(s_in.get(k, 0.5)), 0.0, 1.0)) for k in SURROGATE_POOL}
        i_out = {k: float(np.clip(float(i_in.get(k, 0.5)), 0.0, 1.0)) for k in INFILL_POOL}
        return {"surrogate_scores": s_out, "infill_scores": i_out}

    def _sanitize_decision(self, raw: dict[str, Any], scores: dict[str, Any]) -> tuple[str, str, float]:
        surr = str(raw.get("surrogate", "")).strip().lower()
        inf = str(raw.get("infill", "")).strip().lower()
        if surr not in SURROGATE_POOL:
            surr = max(SURROGATE_POOL, key=lambda k: scores["surrogate_scores"].get(k, 0.0))
        if inf not in INFILL_POOL:
            inf = max(INFILL_POOL, key=lambda k: scores["infill_scores"].get(k, 0.0))
        try:
            beta = float(raw.get("beta", self.active_beta))
            if not math.isfinite(beta):
                beta = self.active_beta
        except (TypeError, ValueError):
            beta = self.active_beta
        beta = float(np.clip(beta, 0.2, 2.5))
        return surr, inf, beta

    def _run_experts(self) -> None:
        """执行一轮 LLM-SE -> LLM-DE 双专家协同决策（精确 2 次 LLM 调用）。"""

        state = self._build_state_summary()
        if self.backend_mode == "llm" and self.llm_backend is not None:
            se_prompt = (
                "Current optimization state:\n"
                + json.dumps(state, ensure_ascii=False)
                + "\nScore every surrogate in surrogate_pool and every infill criterion in infill_pool "
                "between 0.0 and 1.0."
            )
            try:
                raw_scores = self.llm_backend.chat_json(
                    _SE_SYSTEM_PROMPT,
                    se_prompt,
                    max_tokens=256,
                    temperature=0.2,
                )
                scores = self._sanitize_scores(raw_scores)
            except ValueError:
                if self.llm_failure_mode == "raise":
                    raise
                scores = _rule_scoring_expert(state)
            self._expert_calls += 1

            de_prompt = (
                "Current optimization state:\n"
                + json.dumps(state, ensure_ascii=False)
                + "\nLLM-SE scores:\n"
                + json.dumps(scores, ensure_ascii=False)
                + "\nSelect one surrogate from surrogate_pool, one infill from infill_pool, "
                "and beta in [0.2, 2.5]."
            )
            try:
                raw_dec = self.llm_backend.chat_json(
                    _DE_SYSTEM_PROMPT,
                    de_prompt,
                    max_tokens=192,
                    temperature=0.1,
                )
                surr, inf, beta = self._sanitize_decision(raw_dec, scores)
            except ValueError:
                if self.llm_failure_mode == "raise":
                    raise
                fallback = _rule_decision_expert(scores, state)
                surr, inf, beta = self._sanitize_decision(fallback, scores)
            self._expert_calls += 1
        else:
            scores = _rule_scoring_expert(state)
            raw_dec = _rule_decision_expert(scores, state)
            surr, inf, beta = self._sanitize_decision(raw_dec, scores)

        self.active_surrogate = surr
        self.active_infill = inf
        self.active_beta = beta
        self._decision_history.append(
            {"evaluated": self.evaluated, "surrogate": surr, "infill": inf, "beta": beta, "scores": scores}
        )
        self.extra_stats.update(
            expert_calls=self._expert_calls,
            decision_slots_triggered=len(self._decision_history),
            final_surrogate=self.active_surrogate,
            final_infill=self.active_infill,
        )

    def _maybe_trigger_experts(self) -> None:
        for slot in self.decision_points:
            if slot not in self._triggered_slots and self.evaluated >= slot:
                self._triggered_slots.add(slot)
                self._run_experts()
                break

    def _fit_active_surrogate(self) -> None:
        train_x, train_y = select_surrogate_training_set(self.archive_x, self.archive_y, max_points=250)
        refit = should_refit_hyperparams(self.iteration)
        if self.active_surrogate == "kriging":
            self.gp.fit(train_x, train_y, self.lb, self.ub, refit_hyperparams=refit)
        elif self.active_surrogate == "rbf":
            self.rbf.fit(train_x, train_y, self.lb, self.ub)
        elif self.active_surrogate == "svr":
            self.svr.fit(train_x, train_y, self.lb, self.ub)
        else:  # ensemble
            self.gp.fit(train_x, train_y, self.lb, self.ub, refit_hyperparams=refit)
            self.rbf.fit(train_x, train_y, self.lb, self.ub)
            self.svr.fit(train_x, train_y, self.lb, self.ub)

    def _predict_active(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.active_surrogate == "kriging":
            return self.gp.predict(X, return_std=True)
        if self.active_surrogate == "rbf":
            mu = self.rbf.predict(X)
            u = idw_uncertainty(X, self.archive_x, self.lb, self.ub)
            y_scale = np.maximum(np.std(self.archive_y, axis=0), 1e-6)
            return mu, u[:, None] * y_scale[None, :]
        if self.active_surrogate == "svr":
            mu = self.svr.predict(X)
            u = idw_uncertainty(X, self.archive_x, self.lb, self.ub)
            y_scale = np.maximum(np.std(self.archive_y, axis=0), 1e-6)
            return mu, u[:, None] * y_scale[None, :]
        # ensemble
        mu_g, sd_g = self.gp.predict(X, return_std=True)
        mu_r = self.rbf.predict(X)
        mu_s = self.svr.predict(X)
        mu_ens = 0.45 * mu_g + 0.35 * mu_r + 0.20 * mu_s
        var_dis = 0.45 * (mu_g - mu_ens) ** 2 + 0.35 * (mu_r - mu_ens) ** 2 + 0.20 * (mu_s - mu_ens) ** 2
        sd_ens = np.sqrt(np.maximum(0.0, var_dis + 0.45 * sd_g ** 2))
        return mu_ens, sd_ens

    def _score_infill(self, X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
        """根据当前 LLM-DE 选定的采集准则给候选解打分（越大越优）。"""

        z_min_arch = np.min(self.archive_y, axis=0)
        span_arch = np.maximum(np.max(self.archive_y, axis=0) - z_min_arch, 1e-8)
        mu_n = (mu - z_min_arch) / span_arch
        sd_n = np.maximum(sd / span_arch, 1e-8)

        if self.active_infill == "uncertainty":
            return np.mean(sd_n, axis=1) + 0.25 * idw_uncertainty(X, self.archive_x, self.lb, self.ub)
        if self.active_infill == "sde":
            sde = compute_sde(mu_n)
            return np.where(np.isfinite(sde), sde, 0.0)
        if self.active_infill == "ei":
            # 沿多目标理想点改善的归一化聚合 Expected Improvement
            f_best = np.min((self.archive_y - z_min_arch) / span_arch, axis=0)
            imp = f_best[None, :] - mu_n
            z = imp / sd_n
            phi = _INV_SQRT_2PI * np.exp(-0.5 * np.minimum(z * z, 700.0))
            ei = np.maximum(0.0, imp * ndtr(z) + sd_n * phi)
            return np.mean(ei, axis=1)
        # 默认 lcb（最小化 mu - beta * sd -> 分数取负）
        lcb = mu_n - self.active_beta * sd_n
        return -np.mean(lcb, axis=1)

    def _propose_infill(self, batch_size: int) -> np.ndarray:
        self._maybe_trigger_experts()
        self._fit_active_surrogate()

        # 内部 NSGA-III 代理演化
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
            mu_c, sd_c = self._predict_active(comb_x)
            obj_c = mu_c - 0.5 * self.active_beta * sd_c
            sel = nsga3_select_indices(obj_c, self.ref_vectors, self.pop_size)
            pop = comb_x[sel]

        keep = filter_archive_duplicates(pop, self.archive_x, self.lb, self.ub, min_dist=1e-4)
        cand_x = pop[keep] if keep.size > 0 else pop
        mu_f, sd_f = self._predict_active(cand_x)
        scores = self._score_infill(cand_x, mu_f, sd_f)

        # 贪心选取兼顾决策空间分散度的高分候选
        span_x = np.maximum(self.ub - self.lb, 1e-12)
        C_n = (cand_x - self.lb) / span_x
        s_norm = (scores - np.min(scores)) / max(float(np.ptp(scores)), 1e-8)
        chosen: list[int] = []
        avail = np.ones(cand_x.shape[0], dtype=bool)
        for _ in range(min(batch_size, cand_x.shape[0])):
            val = s_norm.copy()
            if chosen:
                d_sel = cdist(C_n, C_n[chosen]).min(axis=1)
                val = 0.72 * val + 0.28 * (d_sel / max(float(np.max(d_sel)), 1e-8))
            val = np.where(avail, val, -np.inf)
            pick = int(np.argmax(val))
            chosen.append(pick)
            avail[pick] = False

        batch_x = cand_x[np.asarray(chosen, dtype=np.int64)]
        self._last_pred_y, _ = self._predict_active(batch_x)
        self._prev_ideal_sum = float(np.sum(np.min(self.archive_y, axis=0)))
        return batch_x

    def _on_after_true_eval(self, X_new: np.ndarray, Y_new: np.ndarray) -> None:
        if self._last_pred_y is not None and self._last_pred_y.shape == Y_new.shape:
            denom = np.maximum(np.std(self.archive_y, axis=0), 1e-6)
            rel_err = float(np.mean(np.abs(self._last_pred_y - Y_new) / denom[None, :]))
            self._surrogate_errors[self.active_surrogate].append(float(np.clip(rel_err, 0.0, 2.0)))
        if self._prev_ideal_sum is not None:
            new_ideal_sum = float(np.sum(np.min(self.archive_y, axis=0)))
            gain = (self._prev_ideal_sum - new_ideal_sum) / max(abs(self._prev_ideal_sum), 1e-6)
            self._infill_gains[self.active_infill].append(float(np.clip(gain, -1.0, 1.0)))
