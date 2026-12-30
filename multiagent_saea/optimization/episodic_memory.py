"""问题景观指纹与代理残差-跃迁轨迹双层情节记忆（B1 核心模块）。

模块职责（仅在开启记忆的变体中启用，w/o-Memory 中完全关闭）：
1. 零成本景观指纹提取（extract_landscape_fingerprint）：
   在初始 100 次真实评估及每次调度时，从真实档案与留一法残差计算 5 个
   归一化到 [0, 1] 的通用几何特征，供 StateAwareRAG 进行问题原型匹配：
   - funnel_r2: 可分二次漏斗留出拟合优度 R²
   - ruggedness: 归一化 LOO 残差 MAE（衡量多峰崎岖程度）
   - axis_skew: 首层前沿各目标轴覆盖不均衡度（衡量目标轴饥饿/偏置）
   - manifold_degeneracy: 首层前沿单纯形 SVD 尾部奇异值塌缩度（衡量低维退化流形）
   - discontinuity: 首层前沿最近邻距离最大/中位数比值（衡量不连续分块前沿）
2. 连续在线双层情节记忆（EpisodicLandscapeMemory）：
   - 层 2A：核化乐观代理残差偏置场（Residual Bias Rectifier）。
     记录历史真实评估点的正残差 max(0, y_obs - y_pred_before_refit)，
     在采集阶段对代理反复低估（假极小陷阱）的局部决策区域施加平滑惩罚。
   - 层 2B：Pareto 突破跃迁向量库（Pareto-Success Transition Archive）。
     记录新评估后进入新 Front 0 或显著缩短理想点距离的决策空间跃迁 Δx，
     在后代生成阶段为部分父代注入邻域加权的成功跃迁扰动。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .reference import detect_front_components


FINGERPRINT_KEYS = (
    "funnel_r2",
    "ruggedness",
    "axis_skew",
    "manifold_degeneracy",
    "discontinuity",
)


def extract_landscape_fingerprint(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    lb: torch.Tensor,
    ub: torch.Tensor,
    loo_mean: torch.Tensor | None = None,
    front0_y: torch.Tensor | None = None,
    funnel_r2: float = 0.0,
) -> dict[str, float]:
    """零额外真实评估开销提取 5 维归一化问题景观指纹 [0, 1]。"""

    r2 = float(funnel_r2) if math.isfinite(float(funnel_r2)) else 0.0
    r2 = max(0.0, min(1.0, r2))

    # 1. ruggedness: 归一化 LOO 残差 MAE（多峰崎岖问题残差大）
    ruggedness = 0.5
    if (
        train_y.ndim == 2
        and train_y.shape[0] >= 8
        and loo_mean is not None
        and loo_mean.shape == train_y.shape
    ):
        finite_y = torch.isfinite(train_y).all(dim=1) & torch.isfinite(loo_mean).all(dim=1)
        if int(finite_y.sum().item()) >= 8:
            y_val = train_y[finite_y].to(torch.float64)
            p_val = loo_mean[finite_y].to(torch.float64)
            q_lo = torch.quantile(y_val, 0.05, dim=0)
            q_hi = torch.quantile(y_val, 0.95, dim=0)
            y_span = (q_hi - q_lo).clamp_min(1e-6)
            norm_mae = ((p_val - y_val).abs() / y_span.unsqueeze(0)).mean()
            ruggedness = max(0.0, min(1.0, float(norm_mae.item()) / 0.45))

    # 使用 front0_y；若为空则从 train_y 取非支配近似池
    front = front0_y
    if front is None or front.ndim != 2 or front.shape[0] < 3:
        if train_y.ndim == 2 and train_y.shape[0] >= 3:
            finite_mask = torch.isfinite(train_y).all(dim=1)
            front = train_y[finite_mask]
        else:
            front = torch.empty((0, 0), device=train_y.device, dtype=train_y.dtype)

    axis_skew = 0.0
    manifold_degeneracy = 0.0
    discontinuity = 0.0

    if front.ndim == 2 and front.shape[0] >= 4 and front.shape[1] >= 2:
        f64 = front.detach().to(torch.float64)
        f64 = f64[torch.isfinite(f64).all(dim=1)]
        if f64.shape[0] >= 4:
            n_objs = int(f64.shape[1])
            ideal = f64.amin(dim=0)
            shifted = (f64 - ideal).clamp_min(0.0)
            span = shifted.amax(dim=0).clamp_min(1e-6)
            norm_f = shifted / span.unsqueeze(0)
            positive = norm_f.clamp_min(1e-6)
            dirs = positive / positive.sum(dim=1, keepdim=True).clamp_min(1e-8)

            # 2. axis_skew: 基于未放大小轴的原始方向覆盖 75% 分位数检测目标轴偏斜/饥饿
            raw_pos = shifted.clamp_min(1e-6)
            raw_dirs = raw_pos / raw_pos.sum(dim=1, keepdim=True).clamp_min(1e-8)
            q75 = torch.quantile(raw_dirs, 0.75, dim=0)
            min_q75 = float(q75.amin().item())
            mean_q75 = max(1e-6, float(q75.mean().item()))
            ratio_skew = max(0.0, min(1.0, 1.0 - min_q75 / mean_q75))
            rel_span = span / span.amax().clamp_min(1e-6)
            span_skew = max(0.0, min(1.0, 1.0 - float(rel_span.amin().item())))
            axis_skew = max(0.0, min(1.0, 0.60 * ratio_skew + 0.40 * span_skew))

            # 3. manifold_degeneracy: 单纯形投影 SVD 奇异值尾部塌缩度
            if dirs.shape[0] >= max(8, n_objs * 2) and n_objs >= 3:
                centered = dirs - dirs.mean(dim=0, keepdim=True)
                svals = torch.linalg.svdvals(centered)
                if svals.numel() >= n_objs - 1 and float(svals[0].item()) > 1e-6:
                    tail_ratio = float((svals[n_objs - 2] / svals[0]).item())
                    manifold_degeneracy = max(0.0, min(1.0, (0.22 - tail_ratio) / 0.17))

            # 4. discontinuity: 复用 Prim MST 断层检测，稳定刻画分块不连续前沿（如 DTLZ7）
            if norm_f.shape[0] >= 6:
                _, mst_disc, _ = detect_front_components(norm_f)
                discontinuity = float(mst_disc)

    return {
        "funnel_r2": round(r2, 4),
        "ruggedness": round(ruggedness, 4),
        "axis_skew": round(axis_skew, 4),
        "manifold_degeneracy": round(manifold_degeneracy, 4),
        "discontinuity": round(discontinuity, 4),
    }


@dataclass(frozen=True)
class EpisodicMemorySnapshot:
    """可随 TrialCheckpoint 完整快照/回滚的双层情节记忆状态（含分区域信任权重）。"""

    res_x: torch.Tensor
    res_pos: torch.Tensor
    res_raw: torch.Tensor
    trans_origin: torch.Tensor
    trans_delta: torch.Tensor
    trans_weight: torch.Tensor
    trans_step: torch.Tensor
    step_counter: int
    residual_rectification_calls: int
    transition_offspring_generated: int
    region_centers: torch.Tensor | None = None
    region_trust: torch.Tensor | None = None


class EpisodicLandscapeMemory:
    """连续在线运行的分区域代理残差偏置场 + 防负迁移 Pareto 突破跃迁向量库。"""

    def __init__(
        self,
        enabled: bool = False,
        max_residuals: int = 256,
        max_transitions: int = 128,
        max_regions: int = 4,
    ) -> None:
        self.enabled = bool(enabled)
        self.max_residuals = int(max(16, max_residuals))
        self.max_transitions = int(max(8, max_transitions))
        self.max_regions = int(max(1, max_regions))
        self._res_x = torch.empty((0, 0))
        self._res_pos = torch.empty((0, 0))
        self._res_raw = torch.empty((0, 0))
        self._trans_origin = torch.empty((0, 0))
        self._trans_delta = torch.empty((0, 0))
        self._trans_weight = torch.empty((0,))
        self._trans_step = torch.empty((0,), dtype=torch.long)
        self._region_centers = torch.empty((0, 0))
        self._region_trust = torch.empty((0,))
        self._step_counter = 0
        self.residual_rectification_calls = 0
        self.transition_offspring_generated = 0

    @property
    def region_count(self) -> int:
        return int(self._region_centers.shape[0]) if self._region_centers.ndim == 2 else 0

    def _refresh_regions(self, norm_points: torch.Tensor) -> None:
        """基于历史真实样本（残差+跃迁起点）维护 <=4 个确定性决策空间区域中心与信任度。"""

        if norm_points.ndim != 2 or norm_points.shape[0] < 16:
            return
        pts = norm_points.detach().to(torch.float64)
        n = int(pts.shape[0])
        k = min(self.max_regions, max(2, n // 30))
        seed_idx: list[int] = [0]
        while len(seed_idx) < k:
            d_s = torch.cdist(pts, pts[seed_idx]).amin(dim=1)
            d_s[seed_idx] = -1.0
            seed_idx.append(int(torch.argmax(d_s).item()))
        centers = pts[seed_idx].clone()
        for _ in range(3):
            assign = torch.cdist(pts, centers).argmin(dim=1)
            for c_i in range(k):
                mem = pts[assign == c_i]
                if mem.shape[0] > 0:
                    centers[c_i] = mem.mean(dim=0)
        old_trust = self._region_trust
        new_trust = torch.ones(k, device=pts.device, dtype=torch.float64)
        if old_trust.numel() > 0 and self._region_centers.ndim == 2 and self._region_centers.shape[0] > 0:
            old_c = self._region_centers.to(device=pts.device, dtype=torch.float64)
            nn = torch.cdist(centers, old_c).argmin(dim=1)
            new_trust = old_trust.to(device=pts.device, dtype=torch.float64)[nn].clamp(0.25, 1.0)
        self._region_centers = centers.to(device=norm_points.device, dtype=norm_points.dtype)
        self._region_trust = new_trust.to(device=norm_points.device, dtype=norm_points.dtype)

    def _assign_regions(self, norm_x: torch.Tensor) -> torch.Tensor:
        if self.region_count == 0 or norm_x.shape[0] == 0:
            return torch.zeros(norm_x.shape[0], dtype=torch.long, device=norm_x.device)
        centers = self._region_centers.to(device=norm_x.device, dtype=torch.float64)
        return torch.cdist(norm_x.to(torch.float64), centers).argmin(dim=1)

    @property
    def residual_count(self) -> int:
        return int(self._res_x.shape[0]) if self._res_x.ndim == 2 else 0

    @property
    def transition_count(self) -> int:
        return int(self._trans_origin.shape[0]) if self._trans_origin.ndim == 2 else 0

    @staticmethod
    def _normalize_x(x: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor) -> torch.Tensor:
        span = (ub - lb).to(device=x.device, dtype=x.dtype).clamp_min(1e-8)
        return (x - lb.to(device=x.device, dtype=x.dtype)) / span

    def _append_residuals(
        self,
        norm_x: torch.Tensor,
        pos_res: torch.Tensor,
        raw_res: torch.Tensor,
    ) -> None:
        if norm_x.numel() == 0:
            return
        if self._res_x.numel() == 0:
            self._res_x = norm_x.detach().clone()
            self._res_pos = pos_res.detach().clone()
            self._res_raw = raw_res.detach().clone()
        else:
            self._res_x = torch.cat((self._res_x, norm_x.detach().to(self._res_x.device, self._res_x.dtype)), dim=0)
            self._res_pos = torch.cat((self._res_pos, pos_res.detach().to(self._res_pos.device, self._res_pos.dtype)), dim=0)
            self._res_raw = torch.cat((self._res_raw, raw_res.detach().to(self._res_raw.device, self._res_raw.dtype)), dim=0)
        if self._res_x.shape[0] > self.max_residuals:
            self._res_x = self._res_x[-self.max_residuals :]
            self._res_pos = self._res_pos[-self.max_residuals :]
            self._res_raw = self._res_raw[-self.max_residuals :]

    def _append_transitions(
        self,
        origins: torch.Tensor,
        deltas: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        if origins.numel() == 0:
            return
        steps = torch.full(
            (origins.shape[0],),
            self._step_counter,
            device=origins.device,
            dtype=torch.long,
        )
        if self._trans_origin.numel() == 0:
            self._trans_origin = origins.detach().clone()
            self._trans_delta = deltas.detach().clone()
            self._trans_weight = weights.detach().clone()
            self._trans_step = steps
        else:
            dev = self._trans_origin.device
            dt = self._trans_origin.dtype
            self._trans_origin = torch.cat((self._trans_origin, origins.detach().to(dev, dt)), dim=0)
            self._trans_delta = torch.cat((self._trans_delta, deltas.detach().to(dev, dt)), dim=0)
            self._trans_weight = torch.cat((self._trans_weight, weights.detach().to(dev, dt)), dim=0)
            self._trans_step = torch.cat((self._trans_step, steps.to(dev)), dim=0)
        if self._trans_origin.shape[0] > self.max_transitions:
            self._trans_origin = self._trans_origin[-self.max_transitions :]
            self._trans_delta = self._trans_delta[-self.max_transitions :]
            self._trans_weight = self._trans_weight[-self.max_transitions :]
            self._trans_step = self._trans_step[-self.max_transitions :]

    @torch.no_grad()
    def record_batch(
        self,
        x_eval: torch.Tensor,
        y_obs: torch.Tensor,
        y_pred: torch.Tensor | None,
        lb: torch.Tensor,
        ub: torch.Tensor,
        prev_x: torch.Tensor | None = None,
        prev_y: torch.Tensor | None = None,
    ) -> None:
        """在每轮真实评估完成后、代理重训前记录残差偏置与 Pareto 突破跃迁。"""

        if not self.enabled or x_eval.ndim != 2 or y_obs.ndim != 2 or x_eval.shape[0] == 0:
            return
        self._step_counter += 1
        finite_eval = torch.isfinite(x_eval).all(dim=1) & torch.isfinite(y_obs).all(dim=1)
        if not bool(finite_eval.any()):
            return
        xe = x_eval[finite_eval]
        yo = y_obs[finite_eval]
        norm_xe = self._normalize_x(xe, lb, ub)

        # 层 2A：记录乐观低估残差 (y_obs - y_pred)_+
        if y_pred is not None and y_pred.shape == y_obs.shape:
            yp = y_pred[finite_eval].to(device=yo.device, dtype=yo.dtype)
            valid_p = torch.isfinite(yp).all(dim=1)
            if bool(valid_p.any()):
                raw_res = yo[valid_p] - yp[valid_p]
                pos_res = raw_res.clamp_min(0.0)
                self._append_residuals(norm_xe[valid_p], pos_res, raw_res)

        # 层 2B：记录相对评估前真实档案的非支配/理想点突破跃迁
        if prev_x is None or prev_y is None or prev_x.shape[0] < 4 or prev_y.shape[0] < 4:
            return
        valid_prev = torch.isfinite(prev_x).all(dim=1) & torch.isfinite(prev_y).all(dim=1)
        if int(valid_prev.sum().item()) < 4:
            return
        px = prev_x[valid_prev].to(device=xe.device, dtype=xe.dtype)
        py = prev_y[valid_prev].to(device=yo.device, dtype=yo.dtype)
        # 严格判定哪些新解不被先前档案中的任何解支配
        dominated_by_prev = (
            (py.unsqueeze(0) <= yo.unsqueeze(1)).all(dim=2)
            & (py.unsqueeze(0) < yo.unsqueeze(1)).any(dim=2)
        ).any(dim=1)
        nondom_new = ~dominated_by_prev

        # 同时接纳在归一化径向收敛度上明显优于先前档案中位水平的改进解
        ideal = py.amin(dim=0)
        span = (py.amax(dim=0) - ideal).clamp_min(1e-6)
        prev_rad = torch.linalg.vector_norm((py - ideal) / span, dim=1)
        new_rad = torch.linalg.vector_norm((yo - ideal) / span, dim=1)
        rad_gain = (float(torch.median(prev_rad).item()) - new_rad).clamp_min(0.0)
        success_mask = nondom_new | (rad_gain > 0.08)

        # P2: 当历史残差足够支撑多区域划分（>=32）时刷新区域中心并按区域更新在线信任度
        if self.residual_count >= 32:
            self._refresh_regions(self._res_x)
        if self.region_count > 0:
            batch_reg = self._assign_regions(norm_xe)
            trust = self._region_trust.clone().to(device=norm_xe.device, dtype=torch.float64)
            for r_i in range(self.region_count):
                r_mask = batch_reg == r_i
                if int(r_mask.sum().item()) > 0:
                    r_succ = float(success_mask[r_mask].to(torch.float64).mean().item())
                    # EMA 更新区域信任度：成功率高趋向 1.0，反复失败平滑衰减至最低 0.25
                    target_t = max(0.25, min(1.0, 0.35 + 0.90 * r_succ))
                    trust[r_i] = 0.72 * trust[r_i] + 0.28 * target_t
            self._region_trust = trust.to(device=self._region_trust.device, dtype=self._region_trust.dtype)

        if not bool(success_mask.any()):
            return

        succ_x = xe[success_mask]
        succ_norm_x = norm_xe[success_mask]
        succ_nondom = nondom_new[success_mask].to(dtype=xe.dtype)
        succ_gain = rad_gain[success_mask].to(dtype=xe.dtype)

        # 为每个成功新解寻找先前档案中最近的决策空间起点
        norm_px = self._normalize_x(px, lb, ub)
        dists = torch.cdist(succ_norm_x, norm_px)
        nn_dist, nn_idx = dists.amin(dim=1), dists.argmin(dim=1)
        valid_step = nn_dist > 1e-4
        if not bool(valid_step.any()):
            return

        origins = norm_px[nn_idx[valid_step]]
        deltas = succ_x[valid_step] - px[nn_idx[valid_step]]
        weights = (0.65 * succ_nondom[valid_step] + 0.35 + succ_gain[valid_step]).clamp(0.2, 2.0)
        # 限制单批写入数量，防止单次幸运大跃迁淹没多样化历史向量
        if origins.shape[0] > 12:
            top_idx = torch.topk(weights, k=12, largest=True).indices
            origins = origins[top_idx]
            deltas = deltas[top_idx]
            weights = weights[top_idx]
        self._append_transitions(origins, deltas, weights)

    @torch.no_grad()
    def residual_bias_penalty(
        self,
        x: torch.Tensor,
        lb: torch.Tensor,
        ub: torch.Tensor,
        obj_scale: torch.Tensor,
        bandwidth: float = 0.22,
    ) -> torch.Tensor:
        """P2 分区域核化乐观偏置惩罚 [0, 1.5]：仅用同区域历史残差，防止跨区域误污染。"""

        if not self.enabled or self.residual_count < 4 or x.shape[0] == 0:
            return torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)

        norm_x = self._normalize_x(x, lb, ub).to(torch.float64)
        rx = self._res_x.to(device=x.device, dtype=torch.float64)
        if rx.shape[1] != norm_x.shape[1]:
            return torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        rpos = self._res_pos.to(device=x.device, dtype=torch.float64)
        scale = obj_scale.to(device=x.device, dtype=torch.float64).clamp_min(1e-6)
        pos_scalar = (rpos / scale.unsqueeze(0)).mean(dim=1).clamp(0.0, 3.0)

        dim = max(1, int(norm_x.shape[1]))
        dist_sq = torch.cdist(norm_x, rx).square() / float(dim)
        ell_sq = max(1e-4, float(bandwidth) ** 2)
        weights = torch.exp(-dist_sq / (2.0 * ell_sq))

        # 若已建立分区，仅保留同区域历史残差（或极近邻 dist_sq <= 0.6 * ell_sq）
        if self.region_count >= 2:
            q_reg = self._assign_regions(norm_x)
            r_reg = self._assign_regions(rx)
            same_reg = q_reg.unsqueeze(1) == r_reg.unsqueeze(0)
            local_close = dist_sq <= (0.60 * ell_sq)
            valid_mask = same_reg | local_close
            # 若某区域历史残差不足 3 条，保持零偏置避免跨区误纠偏
            reg_counts = same_reg.sum(dim=1, keepdim=True)
            weights = torch.where(valid_mask & (reg_counts >= 3), weights, torch.zeros_like(weights))

        weight_sum = weights.sum(dim=1)
        penalty = (weights @ pos_scalar) / (weight_sum + 0.35)
        self.residual_rectification_calls += 1
        return penalty.clamp(0.0, 1.5).to(dtype=x.dtype)

    @torch.no_grad()
    def sample_transition_offspring(
        self,
        parents: torch.Tensor,
        lb: torch.Tensor,
        ub: torch.Tensor,
        max_count: int,
    ) -> tuple[torch.Tensor, int]:
        """P2 分区域防负迁移跃迁采样：仅从同区域且高信任度的成功跃迁库采样 Δx。"""

        if (
            not self.enabled
            or self.transition_count < 4
            or max_count <= 0
            or parents.shape[0] == 0
        ):
            return torch.empty((0, parents.shape[1]), device=parents.device, dtype=parents.dtype), 0

        count = min(int(max_count), int(parents.shape[0]))
        sub_p = parents[:count]
        dim = max(1, int(sub_p.shape[1]))
        norm_p = self._normalize_x(sub_p, lb, ub).to(torch.float64)
        origins = self._trans_origin.to(device=sub_p.device, dtype=torch.float64)
        if origins.shape[1] != dim:
            return torch.empty((0, dim), device=parents.device, dtype=parents.dtype), 0
        deltas = self._trans_delta.to(device=sub_p.device, dtype=sub_p.dtype)
        weights = self._trans_weight.to(device=sub_p.device, dtype=torch.float64).clamp_min(1e-4)
        age = (self._step_counter - self._trans_step.to(device=sub_p.device)).clamp_min(0).to(torch.float64)
        recency = torch.exp(-0.08 * age)

        dist_sq = torch.cdist(norm_p, origins).square() / float(dim)
        logits = -dist_sq / (2.0 * 0.12) + torch.log(weights * recency).unsqueeze(0)

        trust_scales = torch.ones(count, device=sub_p.device, dtype=sub_p.dtype)
        if self.region_count >= 2:
            p_reg = self._assign_regions(norm_p)
            o_reg = self._assign_regions(origins)
            same_reg = p_reg.unsqueeze(1) == o_reg.unsqueeze(0)
            reg_hits = same_reg.sum(dim=1)
            reg_trust = self._region_trust.to(device=sub_p.device, dtype=torch.float64)[p_reg]
            # 同区历史成功跃迁 < 2 或区域信任度 < 0.35 时拒绝跨区迁移（宁缺毋滥）
            eligible = (reg_hits >= 2) & (reg_trust >= 0.35)
            if not bool(eligible.any()):
                return torch.empty((0, dim), device=parents.device, dtype=parents.dtype), 0
            logits = logits.masked_fill(~same_reg, -1e9)
            trust_scales = reg_trust.to(dtype=sub_p.dtype)
            # 对不合格父代退回原地加微扰（外部可直接保留）
            valid_idx = torch.nonzero(eligible, as_tuple=False).flatten()
            norm_p_v = norm_p[valid_idx]
            sub_p_v = sub_p[valid_idx]
            logits_v = logits[valid_idx]
            trust_v = trust_scales[valid_idx]
            probs = torch.softmax(logits_v, dim=1)
            chosen = torch.multinomial(probs, num_samples=1).squeeze(1)
            chosen_delta = deltas[chosen]
            n_gen = int(valid_idx.numel())
            alpha = (0.50 + 0.55 * torch.rand((n_gen, 1), device=sub_p.device, dtype=sub_p.dtype)) * trust_v.unsqueeze(1)
            p_mask = max(0.55, min(1.0, 0.45 + 6.0 / float(dim)))
            mask = (torch.rand_like(sub_p_v) <= p_mask).to(sub_p.dtype)
            j_rand = torch.randint(0, dim, (n_gen, 1), device=sub_p.device)
            mask.scatter_(1, j_rand, 1.0)
            span = (ub - lb).to(device=sub_p.device, dtype=sub_p.dtype).unsqueeze(0)
            noise = 0.02 * span * torch.randn_like(sub_p_v)
            moved = torch.clamp(
                sub_p_v + alpha * mask * chosen_delta + noise,
                min=lb.to(device=sub_p.device, dtype=sub_p.dtype),
                max=ub.to(device=sub_p.device, dtype=sub_p.dtype),
            )
            children = sub_p.clone()
            children[valid_idx] = moved
            self.transition_offspring_generated += n_gen
            return children, count

        probs = torch.softmax(logits, dim=1)
        chosen = torch.multinomial(probs, num_samples=1).squeeze(1)
        chosen_delta = deltas[chosen]
        alpha = 0.55 + 0.60 * torch.rand((count, 1), device=sub_p.device, dtype=sub_p.dtype)
        p_mask = max(0.55, min(1.0, 0.45 + 6.0 / float(dim)))
        mask = (torch.rand_like(sub_p) <= p_mask).to(sub_p.dtype)
        j_rand = torch.randint(0, dim, (count, 1), device=sub_p.device)
        mask.scatter_(1, j_rand, 1.0)

        span = (ub - lb).to(device=sub_p.device, dtype=sub_p.dtype).unsqueeze(0)
        noise = 0.02 * span * torch.randn_like(sub_p)
        children = torch.clamp(
            sub_p + alpha * mask * chosen_delta + noise,
            min=lb.to(device=sub_p.device, dtype=sub_p.dtype),
            max=ub.to(device=sub_p.device, dtype=sub_p.dtype),
        )
        self.transition_offspring_generated += count
        return children, count

    def snapshot(self) -> EpisodicMemorySnapshot:
        return EpisodicMemorySnapshot(
            res_x=self._res_x.detach().clone(),
            res_pos=self._res_pos.detach().clone(),
            res_raw=self._res_raw.detach().clone(),
            trans_origin=self._trans_origin.detach().clone(),
            trans_delta=self._trans_delta.detach().clone(),
            trans_weight=self._trans_weight.detach().clone(),
            trans_step=self._trans_step.detach().clone(),
            step_counter=int(self._step_counter),
            residual_rectification_calls=int(self.residual_rectification_calls),
            transition_offspring_generated=int(self.transition_offspring_generated),
            region_centers=self._region_centers.detach().clone(),
            region_trust=self._region_trust.detach().clone(),
        )

    def restore(self, snap: EpisodicMemorySnapshot, device: torch.device | None = None) -> None:
        if device is None:
            self._res_x = snap.res_x.detach().clone()
            self._res_pos = snap.res_pos.detach().clone()
            self._res_raw = snap.res_raw.detach().clone()
            self._trans_origin = snap.trans_origin.detach().clone()
            self._trans_delta = snap.trans_delta.detach().clone()
            self._trans_weight = snap.trans_weight.detach().clone()
            self._trans_step = snap.trans_step.detach().clone()
            self._region_centers = (
                snap.region_centers.detach().clone()
                if snap.region_centers is not None
                else torch.empty((0, 0))
            )
            self._region_trust = (
                snap.region_trust.detach().clone()
                if snap.region_trust is not None
                else torch.empty((0,))
            )
        else:
            self._res_x = snap.res_x.detach().to(device=device).clone()
            self._res_pos = snap.res_pos.detach().to(device=device).clone()
            self._res_raw = snap.res_raw.detach().to(device=device).clone()
            self._trans_origin = snap.trans_origin.detach().to(device=device).clone()
            self._trans_delta = snap.trans_delta.detach().to(device=device).clone()
            self._trans_weight = snap.trans_weight.detach().to(device=device).clone()
            self._trans_step = snap.trans_step.detach().to(device=device).clone()
            self._region_centers = (
                snap.region_centers.detach().to(device=device).clone()
                if snap.region_centers is not None
                else torch.empty((0, 0), device=device)
            )
            self._region_trust = (
                snap.region_trust.detach().to(device=device).clone()
                if snap.region_trust is not None
                else torch.empty((0,), device=device)
            )
        self._step_counter = int(snap.step_counter)
        self.residual_rectification_calls = int(snap.residual_rectification_calls)
        self.transition_offspring_generated = int(snap.transition_offspring_generated)
