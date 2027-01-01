"""可由代理子 Agent 动态重构的异构多目标代理模型库。

支持在 EvoX GPU/CPU 张量流程中无缝运行与动态切换多种代理模型架构：
1. ``local_nw``: 维度自适应 Log-Sum-Exp 局部高斯核回归（稳定不发生高维下溢的固定基线）
2. ``matern52_gp``: 维度归一化 Matérn-5/2 高斯过程（Kriging），输出精确 GP 后验均值与方差
3. ``rbf_trend``: 全局岭回归线性趋势 + 多二次/薄板径向基残差外推模型（擅长高维多峰漏斗斜率外推）
4. ``ard_local_kernel``: 自动相关性判定（ARD）特征敏感度加权局部核模型（自动分离位置变量与距离变量）
5. ``hybrid_gp_trend``: 代理子 Agent 合成的异构集成模型（融合 GP、线性趋势 RBF 与 ARD 局部核，并结合
   GP 后验标准差与模型间认知分歧度量化不确定性）

同时内置零额外真实评估开销的向量化留一法（LOO）交叉验证，消除优化初期的冷启动盲区。
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


SURROGATE_FAMILIES = (
    "local_nw",
    "matern52_gp",
    "rbf_trend",
    "ard_local_kernel",
    "hybrid_gp_trend",
    "local_partition_gp",
)

SURROGATE_FAMILY_ALIASES = {
    "nw": "local_nw",
    "kernel": "local_nw",
    "gaussian_nw": "local_nw",
    "local_kernel": "ard_local_kernel",
    "ard": "ard_local_kernel",
    "ard_kernel": "ard_local_kernel",
    "gp": "matern52_gp",
    "kriging": "matern52_gp",
    "matern": "matern52_gp",
    "matern_gp": "matern52_gp",
    "rbf": "rbf_trend",
    "trend_rbf": "rbf_trend",
    "linear_rbf": "rbf_trend",
    "hybrid": "hybrid_gp_trend",
    "ensemble": "hybrid_gp_trend",
    "multiscale_hybrid": "hybrid_gp_trend",
    "local_gp": "local_partition_gp",
    "partition_gp": "local_partition_gp",
    "regional_gp": "local_partition_gp",
}


def normalize_surrogate_family(name: str) -> str:
    token = str(name or "").strip().lower()
    token = SURROGATE_FAMILY_ALIASES.get(token, token)
    if token not in SURROGATE_FAMILIES:
        raise ValueError(
            f"surrogate_family must be one of {', '.join(SURROGATE_FAMILIES)}"
        )
    return token


class KernelSurrogate(nn.Module):
    """支持多模型族与异构集成动态重构的多目标代理模型。"""

    # Applies only to per-objective directional Kriging, before the first fit.
    enable_directional_ard = True
    # Upper-tail Winsorization on general surrogates (Q_0.92 + 0.25 * span).
    enable_upper_tail_cap = True

    def __init__(
        self,
        length_scale: float = 0.25,
        max_points: int = 4096,
        surrogate_family: str = "local_nw",
        ridge_noise: float = 1e-3,
        ard_strength: float = 0.0,
        gp_weight: float = 0.45,
        trend_weight: float = 0.35,
        local_weight: float = 0.20,
    ) -> None:
        super().__init__()
        if length_scale <= 0:
            raise ValueError("length_scale must be positive")
        if max_points < 1:
            raise ValueError("max_points must be positive")
        self.length_scale = float(length_scale)
        self.max_points = int(max_points)
        self.surrogate_family = normalize_surrogate_family(surrogate_family)
        self.ridge_noise = max(1e-6, min(1.0, float(ridge_noise)))
        self.ard_strength = max(0.0, min(1.0, float(ard_strength)))
        self.gp_weight = max(0.0, float(gp_weight))
        self.trend_weight = max(0.0, float(trend_weight))
        self.local_weight = max(0.0, float(local_weight))
        self.register_buffer("train_x", torch.empty((0, 0)))
        self.register_buffer("train_y", torch.empty((0, 0)))

        # 拟合缓存（按张量指针/版本与超参数签名自动失效更新）
        self._fit_signature: tuple[object, ...] | None = None
        self._fit_cache: dict[str, torch.Tensor] = {}
        # 逐目标经验贝叶斯 Matérn-5/2 Ordinary Kriging 缓存
        self._eb_signature: tuple[object, ...] | None = None
        self._eb_cache: dict[str, object] = {}
        # 可分二次收敛趋势缓存（v44 已验证创新点二）
        self._trend_inputs: tuple[object, ...] = ()
        self._trend_versions: tuple[int, ...] = ()
        self._trend_target: tuple[torch.Tensor, torch.Tensor] | None = None
        self._trend_r2: float = 0.0

    @property
    def output_dim(self) -> int:
        return int(self.train_y.shape[1]) if self.train_y.ndim == 2 and self.train_y.numel() else 1

    def set_length_scale(self, value: float) -> None:
        if value <= 0:
            raise ValueError("length_scale must be positive")
        self.length_scale = float(value)
        self._fit_signature = None

    def set_max_points(self, value: int) -> None:
        """由 Agent 调整代理的历史训练窗口，不改变真实评估预算。"""

        value = int(value)
        if value < 1:
            raise ValueError("max_points must be positive")
        self.max_points = value
        if self.train_x.shape[0] > value:
            self.train_x = self.train_x[-value:]
            self.train_y = self.train_y[-value:]
            self._invalidate_caches()

    def _invalidate_caches(self) -> None:
        self._fit_signature = None
        self._eb_signature = None
        self._eb_cache = {}
        self._trend_inputs = ()
        self._trend_versions = ()
        self._trend_target = None
        self._trend_r2 = 0.0

    def configure_architecture(
        self,
        *,
        surrogate_family: str | None = None,
        ridge_noise: float | None = None,
        ard_strength: float | None = None,
        gp_weight: float | None = None,
        trend_weight: float | None = None,
        local_weight: float | None = None,
    ) -> None:
        """由代理子 Agent 动态切换或重混异构代理模型结构。"""

        if surrogate_family is not None:
            self.surrogate_family = normalize_surrogate_family(surrogate_family)
        if ridge_noise is not None and math.isfinite(float(ridge_noise)):
            self.ridge_noise = max(1e-6, min(1.0, float(ridge_noise)))
        if ard_strength is not None and math.isfinite(float(ard_strength)):
            self.ard_strength = max(0.0, min(1.0, float(ard_strength)))
        if gp_weight is not None and math.isfinite(float(gp_weight)):
            self.gp_weight = max(0.0, min(1.0, float(gp_weight)))
        if trend_weight is not None and math.isfinite(float(trend_weight)):
            self.trend_weight = max(0.0, min(1.0, float(trend_weight)))
        if local_weight is not None and math.isfinite(float(local_weight)):
            self.local_weight = max(0.0, min(1.0, float(local_weight)))
        self._fit_signature = None

    @torch.no_grad()
    def update(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """把新的真实评估样本加入代理训练集。"""

        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError("x and y must be two-dimensional tensors with equal batch size")
        if x.shape[0] == 0:
            return

        x = x.detach()
        y = y.detach()
        if self.train_x.numel() == 0:
            combined_x, combined_y = x, y
        else:
            if x.shape[1] != self.train_x.shape[1] or y.shape[1] != self.train_y.shape[1]:
                raise ValueError("new samples have incompatible dimensions")
            combined_x = torch.cat((self.train_x, x), dim=0)
            combined_y = torch.cat((self.train_y, y), dim=0)

        if combined_x.shape[0] > self.max_points:
            combined_x = combined_x[-self.max_points :]
            combined_y = combined_y[-self.max_points :]
        self.train_x = combined_x
        self.train_y = combined_y
        self._invalidate_caches()

    def _fit_convergence_target_with_r2(
        self,
        lb: torch.Tensor,
        ub: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor] | None, float]:
        """用历史真实样本拟合可分二次趋势，返回 (目标点, 可动掩码) 与留出 R²。"""

        if self.train_x.ndim != 2 or self.train_y.ndim != 2 or self.train_x.numel() == 0:
            return None, 0.0
        n, dim = int(self.train_x.shape[0]), int(self.train_x.shape[1])
        if n < max(32, 2 * dim + 8):
            return None, 0.0

        x = (self.train_x - lb) / (ub - lb).clamp_min(1e-8) - 0.5
        y = self.train_y
        train = (torch.arange(n, device=x.device) % 5) != 4
        tx, ty = x[train], y[train]
        if not bool(torch.isfinite(x).all() & torch.isfinite(y).all()):
            return None, 0.0

        radius = torch.linalg.vector_norm(y - ty.amin(dim=0), dim=1)
        features = torch.cat((x, x.square()), dim=1)
        features = features - features[train].mean(dim=0)
        response = radius - radius[train].mean()
        design = features[train]
        gram = design.T @ design
        gram.diagonal().add_(0.02)
        weights, info = torch.linalg.solve_ex(gram, design.T @ response[train])
        error = features[~train] @ weights - response[~train]
        variance = response[~train].square().mean()
        if int(info.item()) != 0 or float(variance.item()) <= 1e-10:
            return None, 0.0
        mse = float(error.square().mean().item())
        var = float(variance.item())
        r2 = max(0.0, min(1.0, 1.0 - mse / max(var, 1e-12)))
        if mse >= 0.35 * var:
            return None, r2

        linear, curvature = weights.chunk(2)
        vertex = -linear / (2.0 * curvature.clamp_min(1e-8))
        boundary = -0.5 * linear.sign()
        optimum = torch.where(curvature > 0.0, vertex.clamp(-0.5, 0.5), boundary)
        centered_x = F.normalize(tx - tx.mean(dim=0), dim=0)
        centered_y = F.normalize(ty - ty.mean(dim=0), dim=0)
        sensitivity = (centered_x.T @ centered_y).abs().amax(dim=1)
        effect = linear.abs() + 0.25 * curvature.abs()
        movable = (sensitivity < 0.65) & (effect > 0.1 * effect.mean())
        if not bool(movable.any()):
            return None, r2
        target = lb + (optimum + 0.5) * (ub - lb)
        return (target, movable), r2

    def _fit_convergence_target(
        self,
        lb: torch.Tensor,
        ub: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """用历史真实样本拟合可分二次趋势，只在留出样本支持时引导部分父代。"""

        target, _ = self._fit_convergence_target_with_r2(lb, ub)
        return target

    def _ensure_trend_cached(self, lb: torch.Tensor, ub: torch.Tensor) -> None:
        inputs = (self.train_x, self.train_y, lb, ub)
        if any(t.is_inference() for t in inputs):
            self._trend_target, self._trend_r2 = self._fit_convergence_target_with_r2(lb, ub)
            self._trend_inputs = ()
            self._trend_versions = ()
            return
        versions = tuple(int(t._version) for t in inputs)
        if (
            versions != self._trend_versions
            or len(self._trend_inputs) != len(inputs)
            or any(a is not b for a, b in zip(inputs, self._trend_inputs))
        ):
            self._trend_target, self._trend_r2 = self._fit_convergence_target_with_r2(lb, ub)
            self._trend_inputs = inputs
            self._trend_versions = versions

    def convergence_target(
        self,
        lb: torch.Tensor,
        ub: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """影子预览共享同一训练窗口的趋势，包括验证未通过的结果。"""

        self._ensure_trend_cached(lb, ub)
        return self._trend_target

    def separable_funnel_r2(self, lb: torch.Tensor, ub: torch.Tensor) -> float:
        """零成本复用可分二次趋势留出拟合优度 R²，供景观指纹使用。"""

        self._ensure_trend_cached(lb, ub)
        return float(self._trend_r2)

    def _effective_length_scale(self, dim: int) -> float:
        """按决策空间维度的期望欧氏距离尺度自动归一化核带宽，消除 30D/50D 下溢。"""

        dim_scale = max(1.0, math.sqrt(float(max(1, dim)) / 6.0))
        return max(1e-4, float(self.length_scale) * dim_scale)

    def _blend_weights_normalized(self) -> tuple[float, float, float]:
        total = self.gp_weight + self.trend_weight + self.local_weight
        if total <= 1e-8:
            return (0.45, 0.35, 0.20)
        return (
            self.gp_weight / total,
            self.trend_weight / total,
            self.local_weight / total,
        )

    def _current_signature(self, device: torch.device) -> tuple[object, ...]:
        return (
            int(self.train_x.data_ptr()),
            tuple(self.train_x.shape),
            int(getattr(self.train_x, "_version", 0)),
            int(self.train_y.data_ptr()),
            tuple(self.train_y.shape),
            int(getattr(self.train_y, "_version", 0)),
            str(device),
            self.surrogate_family,
            round(self.length_scale, 6),
            round(self.ridge_noise, 7),
            round(self.ard_strength, 5),
            round(self.gp_weight, 4),
            round(self.trend_weight, 4),
            round(self.local_weight, 4),
        )

    @staticmethod
    def _estimate_ard_weights(
        train_x: torch.Tensor,
        scaled_y: torch.Tensor,
        ard_strength: float,
    ) -> torch.Tensor:
        """联合一阶单调相关性与二阶精英盆地偏离相关性估计 ARD 权重，兼顾位置变量与二次型距离变量。"""

        dim = int(train_x.shape[1])
        ones = torch.ones(dim, device=train_x.device, dtype=train_x.dtype)
        effective_ard = max(0.0, min(1.0, float(ard_strength)))
        n_samples = int(train_x.shape[0])
        if effective_ard <= 1e-6 or n_samples < 10 or dim <= 1:
            return ones

        y_centered = scaled_y - scaled_y.mean(dim=0, keepdim=True)
        y_norm = y_centered / y_centered.std(dim=0, unbiased=False).clamp_min(1e-6)

        # 一阶单调相关性（捕捉位置变量）
        x_centered = train_x - train_x.mean(dim=0, keepdim=True)
        x_norm = x_centered / x_centered.std(dim=0, unbiased=False).clamp_min(1e-6)
        lin_corr = (x_norm.transpose(0, 1) @ y_norm).abs() / float(n_samples)

        # 二阶精英盆地距离相关性（捕捉对称二次漏斗收敛变量，如 (x_i - 0.5)^2）
        top_k = max(3, n_samples // 5)
        elite_idx = torch.topk(scaled_y.mean(dim=1), k=top_k, largest=False).indices
        elite_center = train_x[elite_idx].mean(dim=0, keepdim=True)
        quad_feat = (train_x - elite_center).square()
        quad_c = quad_feat - quad_feat.mean(dim=0, keepdim=True)
        quad_norm = quad_c / quad_c.std(dim=0, unbiased=False).clamp_min(1e-6)
        quad_corr = (quad_norm.transpose(0, 1) @ y_norm).abs() / float(n_samples)

        combined_corr = torch.maximum(lin_corr, quad_corr)
        relevance = 0.65 * combined_corr.amax(dim=1) + 0.35 * combined_corr.mean(dim=1)
        relevance = (relevance / relevance.mean().clamp_min(1e-6)).clamp(0.65, 1.45)
        weights = (1.0 - effective_ard) * ones + effective_ard * relevance
        return torch.sqrt(weights / weights.mean().clamp_min(1e-6))

    def _ensure_fitted(self, device: torch.device) -> dict[str, torch.Tensor]:
        sig = self._current_signature(device)
        if self._fit_signature == sig and self._fit_cache:
            return self._fit_cache

        # 内部统一采用 float64 进行核矩阵求解，保证高维病态核系统的数值精度
        tx = self.train_x.to(device=device, dtype=torch.float64)
        ty = torch.nan_to_num(
            self.train_y.to(device=device, dtype=torch.float64),
            nan=0.0,
            posinf=1e6,
            neginf=-1e6,
        )
        n_samples, dim = int(tx.shape[0]), int(tx.shape[1])
        l_eff = self._effective_length_scale(dim)

        # 仅保留上尾 Winsorization（压制 DTLZ1/3 等极端高值离群点），绝不截断下尾最优 Pareto 前沿梯度
        if self.enable_upper_tail_cap and n_samples >= 8:
            q_high = torch.quantile(ty, 0.92, dim=0)
            q_span = (q_high - ty.amin(dim=0)).clamp_min(1e-6)
            upper_cap = q_high + 0.25 * q_span
            ty_clipped = torch.minimum(ty, upper_cap)
        else:
            ty_clipped = ty
        y_min = ty.amin(dim=0)
        y_max = ty.amax(dim=0)
        y_mean = ty_clipped.mean(dim=0, keepdim=True)
        y_std = ty_clipped.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
        scaled_y = (ty_clipped - y_mean) / y_std

        if self.surrogate_family == "local_nw":
            self._fit_cache = {
                "tx": tx,
                "ty": ty,
                "l_eff": torch.tensor(l_eff, device=device, dtype=torch.float64),
            }
            self._fit_signature = sig
            return self._fit_cache

        effective_ard = self.ard_strength
        if self.surrogate_family in {"ard_local_kernel", "hybrid_gp_trend"}:
            effective_ard = max(effective_ard, 0.55)
        ard_weights = self._estimate_ard_weights(tx, scaled_y, effective_ard)
        weighted_tx = tx * ard_weights.unsqueeze(0)

        if self.surrogate_family == "ard_local_kernel":
            self._fit_cache = {
                "tx": tx,
                "ty": ty,
                "weighted_tx": weighted_tx,
                "ard_weights": ard_weights,
                "y_min": y_min,
                "y_max": y_max,
                "y_mean": y_mean,
                "y_std": y_std,
                "scaled_y": scaled_y,
                "l_eff": torch.tensor(l_eff, device=device, dtype=torch.float64),
            }
            self._fit_signature = sig
            return self._fit_cache

        # P2: 局部多区域重叠线性趋势 + Matérn-5/2 残差 GP（兼顾不连续多区域保真与边界线性外推）
        if self.surrogate_family == "local_partition_gp":
            n_regions = min(6, max(2, n_samples // 35)) if n_samples >= 24 else 1
            # 确定性最远点种子初始化 + 3 步 K-Means 细化
            seed_idx: list[int] = [0]
            while len(seed_idx) < n_regions:
                d_to_seeds = torch.cdist(weighted_tx, weighted_tx[seed_idx]).amin(dim=1)
                d_to_seeds[seed_idx] = -1.0
                seed_idx.append(int(torch.argmax(d_to_seeds).item()))
            centers = weighted_tx[seed_idx].clone()
            assign = torch.zeros(n_samples, dtype=torch.long, device=device)
            for _ in range(3):
                d_c = torch.cdist(weighted_tx, centers)
                assign = d_c.argmin(dim=1)
                for c_i in range(n_regions):
                    mem = weighted_tx[assign == c_i]
                    if mem.shape[0] > 0:
                        centers[c_i] = mem.mean(dim=0)

            local_models: list[dict[str, torch.Tensor]] = []
            local_size = min(n_samples, max(28, min(80, int(round(n_samples * 0.42)))))
            # 自由度门控：仅当局部样本数至少为特征维数 2 倍时拟合局部线性趋势，防止高维欠定过拟合
            use_local_trend = local_size >= max(24, 2 * dim)
            eye_d = torch.eye(dim, device=device, dtype=torch.float64)
            # 局部趋势使用轻度正则，避免过强的 loc_ridge * N 惩罚吞噬线性外推斜率
            loc_ridge = max(1e-2, min(0.08, float(dim) / max(float(local_size), 1.0) * 0.25))
            for c_i in range(n_regions):
                d_to_c = torch.linalg.vector_norm(weighted_tx - centers[c_i : c_i + 1], dim=1)
                nbr_idx = torch.topk(d_to_c, k=local_size, dim=0, largest=False).indices
                lx = weighted_tx[nbr_idx]
                lx_raw = tx[nbr_idx]
                lx_mean = lx_raw.mean(dim=0, keepdim=True)
                lxc = lx_raw - lx_mean
                ly_raw = ty[nbr_idx]
                ly_mean = ly_raw.mean(dim=0, keepdim=True)
                ly_std = ly_raw.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
                ly_scaled = (ly_raw - ly_mean) / ly_std

                if use_local_trend:
                    # 局部岭回归线性趋势：解决核衰减向均值回弹导致的边界外推失真，并记录帽子矩阵杠杆
                    x_var_scale = (lxc.square().mean(dim=0).mean()).clamp_min(1e-4)
                    loc_xtx = lxc.transpose(0, 1) @ lxc + (loc_ridge * float(max(1, local_size)) * x_var_scale) * eye_d
                    loc_trend_w = torch.linalg.solve(loc_xtx, lxc.transpose(0, 1) @ ly_scaled)
                    loc_trend_train = lxc @ loc_trend_w
                    loc_res = ly_scaled - loc_trend_train
                    h_diag = (
                        lxc * torch.linalg.solve(loc_xtx, lxc.transpose(0, 1)).transpose(0, 1)
                    ).sum(dim=1).clamp(0.0, 0.88)
                else:
                    loc_trend_w = torch.zeros((dim, int(ty.shape[1])), device=device, dtype=torch.float64)
                    loc_trend_train = torch.zeros_like(ly_scaled)
                    loc_res = ly_scaled
                    h_diag = torch.zeros(local_size, device=device, dtype=torch.float64)

                l_dist = torch.cdist(lx, lx)
                pos_d = l_dist[l_dist > 1e-8]
                l_local = max(0.25 * l_eff, min(1.5 * l_eff, float(torch.median(pos_d).item()) if pos_d.numel() > 0 else l_eff))
                r_loc = l_dist / l_local
                s5_loc = math.sqrt(5.0) * r_loc
                k_loc = (1.0 + s5_loc + (5.0 / 3.0) * r_loc.square()) * torch.exp(-s5_loc)
                eye_l = torch.eye(local_size, device=device, dtype=torch.float64)
                k_loc_reg = k_loc + max(1e-5, self.ridge_noise) * eye_l
                chol_l, info_l = torch.linalg.cholesky_ex(k_loc_reg)
                if int(info_l.item()) != 0:
                    k_loc_reg = k_loc + max(1e-2, self.ridge_noise * 10.0) * eye_l
                    chol_l, info_l = torch.linalg.cholesky_ex(k_loc_reg)
                if int(info_l.item()) == 0:
                    alpha_l = torch.cholesky_solve(loc_res, chol_l)
                    k_inv_d_l = None
                else:
                    chol_l = torch.empty((0, 0), device=device, dtype=torch.float64)
                    alpha_l = torch.linalg.lstsq(k_loc_reg, loc_res).solution
                    k_inv_d_l = torch.ones(local_size, device=device, dtype=torch.float64)
                local_models.append(
                    {
                        "nbr_idx": nbr_idx,
                        "lx": lx,
                        "lx_mean": lx_mean,
                        "trend_w": loc_trend_w,
                        "loc_trend_train": loc_trend_train,
                        "loc_res": loc_res,
                        "h_diag": h_diag,
                        "ly_mean": ly_mean,
                        "ly_std": ly_std,
                        "ly_scaled": ly_scaled,
                        "l_local": torch.tensor(l_local, device=device, dtype=torch.float64),
                        "chol": chol_l,
                        "alpha": alpha_l,
                        "k_inv_diag": k_inv_d_l,
                    }
                )

            self._fit_cache = {
                "tx": tx,
                "ty": ty,
                "weighted_tx": weighted_tx,
                "ard_weights": ard_weights,
                "y_min": y_min,
                "y_max": y_max,
                "l_eff": torch.tensor(l_eff, device=device, dtype=torch.float64),
                "region_centers": centers,
                "region_assign": assign,
                "local_models": local_models,  # type: ignore[dict-item]
            }
            self._fit_signature = sig
            return self._fit_cache

        dist = torch.cdist(weighted_tx, weighted_tx)
        pos_d = dist[dist > 1e-8]
        if pos_d.numel() > 0:
            med_d = float(torch.median(pos_d).item())
            l_kernel = max(l_eff, min(2.0 * l_eff, 0.70 * med_d))
        else:
            l_kernel = l_eff
        r = dist / l_kernel

        # 1. Matérn-5/2 GP 拟合：(K + lambda * I) alpha = scaled_y
        sqrt5_r = math.sqrt(5.0) * r
        k_matern = (1.0 + sqrt5_r + (5.0 / 3.0) * r.square()) * torch.exp(-sqrt5_r)
        eye_n = torch.eye(n_samples, device=device, dtype=torch.float64)
        reg = max(1e-5, self.ridge_noise) * eye_n
        k_reg = k_matern + reg
        chol, info = torch.linalg.cholesky_ex(k_reg)
        if int(info.item()) != 0:
            k_reg = k_matern + max(1e-2, self.ridge_noise * 10.0) * eye_n
            chol, info = torch.linalg.cholesky_ex(k_reg)
        if int(info.item()) == 0:
            gp_alpha = torch.cholesky_solve(scaled_y, chol)
            k_inv_diag = None
        else:
            chol = torch.empty((0, 0), device=device, dtype=torch.float64)
            gp_alpha = torch.linalg.lstsq(k_reg, scaled_y).solution
            k_inv_diag = torch.ones(n_samples, device=device, dtype=torch.float64)

        cache_data: dict[str, torch.Tensor] = {
            "tx": tx,
            "ty": ty,
            "weighted_tx": weighted_tx,
            "ard_weights": ard_weights,
            "y_min": y_min,
            "y_max": y_max,
            "y_mean": y_mean,
            "y_std": y_std,
            "scaled_y": scaled_y,
            "l_eff": torch.tensor(l_eff, device=device, dtype=torch.float64),
            "l_kernel": torch.tensor(l_kernel, device=device, dtype=torch.float64),
            "chol": chol,
            "gp_alpha": gp_alpha,
            "k_inv_diag": k_inv_diag,
        }

        if self.surrogate_family in {"rbf_trend", "hybrid_gp_trend"}:
            # 2. 全局岭回归线性趋势 + Matérn-3/2 SPD 残差核（使用快速 Cholesky 代替 SVD pinv）
            x_mean = tx.mean(dim=0, keepdim=True)
            xc = tx - x_mean
            x_var_scale = xc.square().mean(dim=0).mean().clamp_min(1e-4)
            ridge_pen = max(0.02, min(0.12, float(dim) / max(float(n_samples), 1.0) * 0.25))
            xtx = xc.transpose(0, 1) @ xc + (ridge_pen * float(max(1, n_samples)) * x_var_scale) * torch.eye(
                dim, device=device, dtype=torch.float64
            )
            trend_w = torch.linalg.solve(xtx, xc.transpose(0, 1) @ scaled_y)
            trend_pred_train = xc @ trend_w
            residual = scaled_y - trend_pred_train
            sqrt3_r = math.sqrt(3.0) * r
            k_res = (1.0 + sqrt3_r) * torch.exp(-sqrt3_r) + max(2e-4, 2.0 * self.ridge_noise) * eye_n
            chol_res, info_res = torch.linalg.cholesky_ex(k_res)
            if int(info_res.item()) != 0:
                k_res = k_res + 1e-2 * eye_n
                chol_res, info_res = torch.linalg.cholesky_ex(k_res)
            if int(info_res.item()) == 0:
                res_alpha = torch.cholesky_solve(residual, chol_res)
                k_res_inv_diag = None
            else:
                chol_res = torch.empty((0, 0), device=device, dtype=torch.float64)
                res_alpha = torch.linalg.solve(k_res, residual)
                k_res_inv_diag = torch.ones(n_samples, device=device, dtype=torch.float64)
            cache_data.update(
                x_mean=x_mean,
                trend_w=trend_w,
                res_alpha=res_alpha,
                chol_res=chol_res,
                k_res_inv_diag=k_res_inv_diag,
            )

        self._fit_cache = cache_data
        self._fit_signature = sig
        return self._fit_cache

    @staticmethod
    def _nw_predict_from_dist(
        dist: torch.Tensor,
        ty: torch.Tensor,
        l_eff: float,
        local_k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Log-Sum-Exp 稳定核回归预测与局部密度不确定性。"""

        dist_sq = dist.square()
        if local_k is not None and 2 <= local_k < dist.shape[1]:
            knn_dist, knn_idx = torch.topk(dist, k=local_k, dim=1, largest=False)
            local_scale = knn_dist[:, -1:].clamp_min(l_eff * 0.35)
            log_w = -knn_dist.square() / (2.0 * local_scale.square())
            log_w_shifted = log_w - log_w.amax(dim=1, keepdim=True)
            w = torch.exp(log_w_shifted)
            norm_w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
            gathered_y = ty[knn_idx]
            mean = torch.einsum("bk,bkm->bm", norm_w, gathered_y)
        else:
            log_w = -dist_sq / (2.0 * (l_eff**2))
            log_w_shifted = log_w - log_w.amax(dim=1, keepdim=True)
            w = torch.exp(log_w_shifted)
            norm_w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
            mean = norm_w @ ty

        nearest_dist = dist.amin(dim=1)
        # 距离驱动的平滑不确定性：在已知点处为 0，远离已采样区域时单调趋近 1
        dist_uncertainty = 1.0 - torch.exp(-nearest_dist.square() / (2.0 * (l_eff**2)))
        entropy_uncertainty = 1.0 - norm_w.amax(dim=1)
        uncertainty = (0.70 * dist_uncertainty + 0.30 * entropy_uncertainty).clamp(0.0, 1.0)
        return mean, uncertainty

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        return_disagreement: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回多目标预测均值、不确定性（以及可选的异构模型认知分歧度）。"""

        if x.ndim != 2:
            raise ValueError("x must be a two-dimensional tensor")
        if self.train_x.numel() == 0:
            zeros = torch.zeros((x.shape[0], self.output_dim), device=x.device, dtype=x.dtype)
            ones = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
            if return_disagreement:
                return zeros, ones, torch.zeros_like(ones)
            return zeros, ones
        if x.shape[1] != self.train_x.shape[1]:
            raise ValueError("x has an incompatible feature dimension")

        cache = self._ensure_fitted(x.device)
        tx = cache["tx"]
        ty = cache["ty"]
        l_eff = float(cache["l_eff"].item())
        qx = x.to(device=x.device, dtype=torch.float64)

        raw_dist = torch.cdist(qx, tx)
        nearest_distance, nearest_index = raw_dist.amin(dim=1), raw_dist.argmin(dim=1)
        known = nearest_distance <= 1e-8

        if self.surrogate_family == "local_nw":
            mean64, unc64 = self._nw_predict_from_dist(raw_dist, ty, l_eff)
            disagreement64 = torch.zeros_like(unc64)
        else:
            weighted_qx = qx * cache["ard_weights"].unsqueeze(0)
            y_min = cache["y_min"]
            y_max = cache["y_max"]
            y_span = (y_max - y_min).clamp_min(1e-6)
            # 允许受控向下/向上外推（寻找未采样边界与更优前沿），同时阻止非物理发散
            lower_clamp = y_min - 0.65 * y_span
            upper_clamp = y_max + 0.65 * y_span

            if self.surrogate_family == "local_partition_gp":
                centers = cache["region_centers"]
                local_models = cache["local_models"]  # type: ignore[assignment]
                n_reg = len(local_models)
                d_to_c = torch.cdist(weighted_qx, centers)
                # 对每个查询点融合最近的 k_mix <= 2 个局部区域 GP，避免硬边界跳变
                k_mix = min(2, n_reg)
                top_d, top_c = torch.topk(d_to_c, k=k_mix, dim=1, largest=False)
                scale_mix = top_d[:, 0:1].clamp_min(0.25 * l_eff)
                soft_w = torch.softmax(-top_d / scale_mix, dim=1)  # (Q, k_mix)

                reg_means = []
                reg_uncs = []
                for m_i in range(n_reg):
                    lm = local_models[m_i]
                    l_loc = float(lm["l_local"].item())
                    r_q = torch.cdist(weighted_qx, lm["lx"]) / l_loc
                    s5_q = math.sqrt(5.0) * r_q
                    ks_q = (1.0 + s5_q + (5.0 / 3.0) * r_q.square()) * torch.exp(-s5_q)
                    pred_scaled = (qx - lm["lx_mean"]) @ lm["trend_w"] + ks_q @ lm["alpha"]
                    m_loc = torch.minimum(
                        torch.maximum(pred_scaled * lm["ly_std"] + lm["ly_mean"], lower_clamp),
                        upper_clamp,
                    )
                    chol_l = lm["chol"]
                    if chol_l.numel() > 0:
                        v_l = torch.linalg.solve_triangular(chol_l, ks_q.transpose(0, 1), upper=False)
                        var_l = (1.0 - v_l.square().sum(dim=0)).clamp(0.0, 1.0)
                    else:
                        var_l = (1.0 - ks_q.amax(dim=1).square()).clamp(0.0, 1.0)
                    reg_means.append(m_loc)
                    reg_uncs.append(torch.sqrt(var_l))

                all_means = torch.stack(reg_means, dim=1)  # (Q, R, M)
                all_uncs = torch.stack(reg_uncs, dim=1)    # (Q, R)
                idx_m = top_c.unsqueeze(2).expand(-1, -1, all_means.shape[2])
                picked_means = all_means.gather(1, idx_m)  # (Q, k_mix, M)
                picked_uncs = all_uncs.gather(1, top_c)    # (Q, k_mix)
                mean64 = torch.sum(soft_w.unsqueeze(2) * picked_means, dim=1)
                if k_mix > 1:
                    dis_loc = (
                        torch.sum(soft_w.unsqueeze(2) * (picked_means - mean64.unsqueeze(1)).square(), dim=1).sqrt()
                        / y_span.unsqueeze(0)
                    ).mean(dim=1).clamp(0.0, 1.0)
                else:
                    dis_loc = torch.zeros(qx.shape[0], device=qx.device, dtype=torch.float64)
                unc64 = (torch.sum(soft_w * picked_uncs, dim=1) + 0.25 * dis_loc).clamp(0.0, 1.0)
                disagreement64 = dis_loc
            else:
                w_dist = torch.cdist(weighted_qx, cache["weighted_tx"])
                l_kernel = float(cache["l_kernel"].item()) if "l_kernel" in cache else l_eff
                r = w_dist / l_kernel
                y_mean = cache["y_mean"]
                y_std = cache["y_std"]

                if self.surrogate_family == "ard_local_kernel":
                    local_k = min(max(8, int(round(math.sqrt(tx.shape[0]) * 2.0))), int(tx.shape[0]))
                    mean64, unc64 = self._nw_predict_from_dist(w_dist, ty, l_eff, local_k=local_k)
                    disagreement64 = torch.zeros_like(unc64)
                else:
                    # Matérn-5/2 GP 预测与精确后验方差
                    sqrt5_r = math.sqrt(5.0) * r
                    k_star = (1.0 + sqrt5_r + (5.0 / 3.0) * r.square()) * torch.exp(-sqrt5_r)
                    gp_scaled = k_star @ cache["gp_alpha"]
                    gp_mean = torch.minimum(torch.maximum(gp_scaled * y_std + y_mean, lower_clamp), upper_clamp)
                    chol = cache["chol"]
                    if chol.numel() > 0:
                        v = torch.linalg.solve_triangular(chol, k_star.transpose(0, 1), upper=False)
                        gp_var = (1.0 - v.square().sum(dim=0)).clamp(0.0, 1.0)
                    else:
                        gp_var = (1.0 - k_star.amax(dim=1).square()).clamp(0.0, 1.0)
                    gp_unc = torch.sqrt(gp_var)

                    if self.surrogate_family == "matern52_gp":
                        mean64, unc64 = gp_mean, gp_unc
                        disagreement64 = torch.zeros_like(unc64)
                    else:
                        # 全局线性趋势 + 残差 RBF 外推预测
                        sqrt3_r = math.sqrt(3.0) * r
                        k_res_star = (1.0 + sqrt3_r) * torch.exp(-sqrt3_r)
                        trend_scaled = (qx - cache["x_mean"]) @ cache["trend_w"] + k_res_star @ cache["res_alpha"]
                        trend_mean = torch.minimum(
                            torch.maximum(trend_scaled * y_std + y_mean, lower_clamp),
                            upper_clamp,
                        )
                        if self.surrogate_family == "rbf_trend":
                            mean64, unc64 = trend_mean, gp_unc
                            disagreement64 = ((gp_mean - trend_mean).abs() / y_span.unsqueeze(0)).mean(dim=1).clamp(0.0, 1.0)
                        else:
                            # hybrid_gp_trend: 融合 GP + 线性趋势 RBF + ARD 局部核
                            local_k = min(max(8, int(round(math.sqrt(tx.shape[0]) * 2.0))), int(tx.shape[0]))
                            local_mean, local_unc = self._nw_predict_from_dist(w_dist, ty, l_eff, local_k=local_k)
                            w_gp, w_tr, w_loc = self._blend_weights_normalized()
                            mean64 = w_gp * gp_mean + w_tr * trend_mean + w_loc * local_mean
                            stacked = torch.stack((gp_mean, trend_mean, local_mean), dim=0)
                            disagreement64 = (
                                stacked.std(dim=0, unbiased=False) / y_span.unsqueeze(0)
                            ).mean(dim=1).clamp(0.0, 1.0)
                            unc64 = (0.55 * gp_unc + 0.25 * local_unc + 0.20 * disagreement64).clamp(0.0, 1.0)

        if known.any():
            mean64 = torch.where(known[:, None], ty[nearest_index], mean64)
            unc64 = torch.where(known, torch.zeros_like(unc64), unc64)
            disagreement64 = torch.where(known, torch.zeros_like(disagreement64), disagreement64)

        mean_out = mean64.to(dtype=x.dtype)
        unc_out = unc64.clamp(0.0, 1.0).to(dtype=x.dtype)
        if return_disagreement:
            return mean_out, unc_out, disagreement64.clamp(0.0, 1.0).to(dtype=x.dtype)
        return mean_out, unc_out

    @torch.no_grad()
    def loo_predict(self) -> torch.Tensor | None:
        """零额外真实评估开销的向量化留一法（LOO）交叉验证预测。"""

        n_samples = int(self.train_x.shape[0]) if self.train_x.ndim == 2 else 0
        if n_samples < 4:
            return None
        cache = self._ensure_fitted(self.train_x.device)
        tx = cache["tx"]
        ty = cache["ty"]
        l_eff = float(cache["l_eff"].item())

        def nw_loo(points: torch.Tensor) -> torch.Tensor:
            dist = torch.cdist(points, points)
            log_w = -dist.square() / (2.0 * (l_eff**2))
            log_w.fill_diagonal_(-torch.inf)
            log_w = log_w - log_w.amax(dim=1, keepdim=True)
            w = torch.exp(log_w)
            norm_w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
            return norm_w @ ty

        if self.surrogate_family == "local_nw":
            return nw_loo(tx).to(dtype=self.train_y.dtype)
        if self.surrogate_family == "ard_local_kernel":
            return nw_loo(cache["weighted_tx"]).to(dtype=self.train_y.dtype)
        if self.surrogate_family == "local_partition_gp":
            assign = cache["region_assign"]
            local_models = cache["local_models"]  # type: ignore[assignment]
            loo_out = ty.clone()
            for m_i, lm in enumerate(local_models):
                members = torch.nonzero(assign == m_i, as_tuple=False).flatten()
                if members.numel() == 0:
                    continue
                nbr_idx = lm["nbr_idx"]
                k_inv_raw = lm["k_inv_diag"]
                if k_inv_raw is None:
                    chol_l = lm["chol"]
                    k_inv_raw = (
                        torch.cholesky_inverse(chol_l).diagonal()
                        if chol_l.numel() > 0
                        else torch.ones(int(nbr_idx.shape[0]), device=tx.device, dtype=torch.float64)
                    )
                    lm["k_inv_diag"] = k_inv_raw
                k_inv_d = k_inv_raw.clamp_min(1e-6).unsqueeze(1)
                h_factor = (1.0 - lm["h_diag"]).clamp_min(0.18).unsqueeze(1)
                eff_err = (lm["alpha"] / k_inv_d) / h_factor
                loc_loo = (lm["ly_scaled"] - eff_err) * lm["ly_std"] + lm["ly_mean"]
                # 映射回全局样本索引
                eq = members.unsqueeze(1) == nbr_idx.unsqueeze(0)
                has_match = eq.any(dim=1)
                if bool(has_match.any()):
                    match_pos = eq[has_match].to(torch.long).argmax(dim=1)
                    loo_out[members[has_match]] = loc_loo[match_pos]
            return loo_out.to(dtype=self.train_y.dtype)

        # Rasmussen & Williams 精确 GP 留一法公式：y_i - y_hat_{-i} = alpha_i / (K^{-1})_{ii}
        k_inv_raw = cache["k_inv_diag"]
        if k_inv_raw is None:
            chol = cache["chol"]
            k_inv_raw = (
                torch.cholesky_inverse(chol).diagonal()
                if chol.numel() > 0
                else torch.ones(n_samples, device=tx.device, dtype=torch.float64)
            )
            cache["k_inv_diag"] = k_inv_raw
        k_inv_diag = k_inv_raw.clamp_min(1e-6).unsqueeze(1)
        gp_loo_scaled = cache["scaled_y"] - cache["gp_alpha"] / k_inv_diag
        gp_loo = gp_loo_scaled * cache["y_std"] + cache["y_mean"]
        if self.surrogate_family == "matern52_gp":
            return gp_loo.to(dtype=self.train_y.dtype)

        k_res_inv_raw = cache["k_res_inv_diag"]
        if k_res_inv_raw is None:
            chol_res = cache["chol_res"]
            k_res_inv_raw = (
                torch.cholesky_inverse(chol_res).diagonal()
                if chol_res.numel() > 0
                else torch.ones(n_samples, device=tx.device, dtype=torch.float64)
            )
            cache["k_res_inv_diag"] = k_res_inv_raw
        k_res_inv_diag = k_res_inv_raw.clamp_min(1e-6).unsqueeze(1)
        xc = tx - cache["x_mean"]
        trend_train = xc @ cache["trend_w"]
        res_train = cache["scaled_y"] - trend_train
        res_loo = res_train - cache["res_alpha"] / k_res_inv_diag
        trend_loo = (trend_train + res_loo) * cache["y_std"] + cache["y_mean"]
        if self.surrogate_family == "rbf_trend":
            return trend_loo.to(dtype=self.train_y.dtype)

        local_loo = nw_loo(cache["weighted_tx"])
        w_gp, w_tr, w_loc = self._blend_weights_normalized()
        hybrid_loo = w_gp * gp_loo + w_tr * trend_loo + w_loc * local_loo
        return hybrid_loo.to(dtype=self.train_y.dtype)

    @staticmethod
    def _nondominated_indices(y: torch.Tensor) -> torch.Tensor:
        """向量化返回最小化目标下的非支配解索引。"""

        n = int(y.shape[0])
        if n == 0:
            return torch.empty(0, dtype=torch.long, device=y.device)
        finite = torch.isfinite(y).all(dim=1)
        idx = torch.nonzero(finite, as_tuple=False).flatten()
        if idx.numel() <= 1:
            return idx
        f = y[idx]
        m_n = int(f.shape[0])
        if m_n <= 512:
            le = (f.unsqueeze(1) <= f.unsqueeze(0)).all(dim=2)
            lt = (f.unsqueeze(1) < f.unsqueeze(0)).any(dim=2)
            dominated = (le & lt).any(dim=0)
        else:
            dominated = torch.zeros(m_n, dtype=torch.bool, device=y.device)
            for i in range(m_n):
                if bool(dominated[i].item()):
                    continue
                row = f[i : i + 1]
                dominated |= (row <= f).all(dim=1) & (row < f).any(dim=1)
        return idx[~dominated]

    @staticmethod
    def _select_eb_active_indices(
        tx: torch.Tensor,
        y_norm: torch.Tensor,
        max_points: int,
    ) -> torch.Tensor:
        """精选 <= max_points 个活跃样本：优先保留非支配前沿，余量均匀覆盖历史档案。"""

        n = int(tx.shape[0])
        if n <= max_points:
            return torch.arange(n, dtype=torch.long, device=tx.device)

        nd_idx = KernelSurrogate._nondominated_indices(y_norm)
        if nd_idx.numel() >= max_points:
            # 归一化目标空间最远点抽样保留前沿多样性
            pts = y_norm[nd_idx]
            pick = int(torch.argmin(pts.square().sum(dim=1)).item())
            chosen: list[int] = [pick]
            min_d = torch.linalg.vector_norm(pts - pts[pick : pick + 1], dim=1)
            min_d[pick] = -1.0
            for _ in range(max_points - 1):
                nxt = int(torch.argmax(min_d).item())
                chosen.append(nxt)
                d_new = torch.linalg.vector_norm(pts - pts[nxt : nxt + 1], dim=1)
                min_d = torch.minimum(min_d, d_new)
                min_d[nxt] = -1.0
            return nd_idx[torch.tensor(chosen, dtype=torch.long, device=tx.device)]

        chosen_mask = torch.zeros(n, dtype=torch.bool, device=tx.device)
        chosen_mask[nd_idx] = True
        rem_idx = torch.nonzero(~chosen_mask, as_tuple=False).flatten()
        need = max_points - int(nd_idx.numel())
        if need > 0 and rem_idx.numel() > 0:
            if rem_idx.numel() <= need:
                extra_idx = rem_idx
            else:
                # 30% 近前沿收敛样本（最小归一化目标 L2 范数）+ 70% 均匀档案覆盖，兼顾前沿分辨率与全局边界多样性
                n_near = max(1, int(round(need * 0.30)))
                n_uni = need - n_near
                rem_norms = y_norm[rem_idx].square().sum(dim=1)
                near_order = torch.argsort(rem_norms)
                near_idx = rem_idx[near_order[:n_near]]
                uni_pool = rem_idx[near_order[n_near:]]
                if n_uni > 0 and uni_pool.numel() > 0:
                    if uni_pool.numel() <= n_uni:
                        uni_idx = uni_pool
                    else:
                        pick_pos = torch.linspace(0, int(uni_pool.numel()) - 1, n_uni, device=tx.device).round().long()
                        uni_idx = uni_pool[pick_pos]
                    extra_idx = torch.cat((near_idx, uni_idx), dim=0)
                else:
                    extra_idx = near_idx
            return torch.cat((nd_idx, extra_idx), dim=0)
        return nd_idx

    def _eb_current_signature(self, device: torch.device, max_points: int) -> tuple[object, ...]:
        return (
            int(self.train_x.data_ptr()),
            tuple(self.train_x.shape),
            int(getattr(self.train_x, "_version", 0)),
            int(self.train_y.data_ptr()),
            tuple(self.train_y.shape),
            int(getattr(self.train_y, "_version", 0)),
            str(device),
            int(max_points),
            round(self.ridge_noise, 7),
        )

    def _ensure_eb_fitted(self, device: torch.device, max_points: int = 250) -> dict[str, object]:
        """共享 5 网格 Cholesky 的逐目标 Type-II MLE Matérn-5/2 Ordinary Kriging 拟合与缓存。"""

        sig = self._eb_current_signature(device, max_points)
        if self._eb_signature == sig and self._eb_cache:
            return self._eb_cache

        tx_all = self.train_x.to(device=device, dtype=torch.float64)
        ty_raw = torch.nan_to_num(
            self.train_y.to(device=device, dtype=torch.float64),
            nan=0.0,
            posinf=1e6,
            neginf=-1e6,
        )
        y_min = ty_raw.amin(dim=0)
        y_span = (ty_raw.amax(dim=0) - y_min).clamp_min(1e-8)
        y_all_norm = (ty_raw - y_min) / y_span

        act_idx = self._select_eb_active_indices(tx_all, y_all_norm, max(8, int(max_points)))
        tx_act = tx_all[act_idx]
        y_act_norm = y_all_norm[act_idx]
        n_act, n_objs = int(tx_act.shape[0]), int(y_act_norm.shape[1])

        dist = torch.cdist(tx_act, tx_act)
        pos_d = dist[dist > 1e-8]
        med_d = float(torch.median(pos_d).item()) if pos_d.numel() > 0 else 1.0
        l_grid = [max(1e-3, med_d * c) for c in (0.25, 0.55, 1.10, 2.20, 4.50)]

        eye_n = torch.eye(n_act, device=device, dtype=torch.float64)
        ones = torch.ones((n_act, 1), device=device, dtype=torch.float64)
        base_jitter = 1e-4
        sqrt5 = math.sqrt(5.0)

        def _fit_chol(dmat: torch.Tensor, l_val: float) -> torch.Tensor:
            r = dmat / l_val
            s5r = sqrt5 * r
            k_mat = (1.0 + s5r + (5.0 / 3.0) * r.square()) * torch.exp(-s5r)
            chol, info = torch.linalg.cholesky_ex(k_mat + base_jitter * eye_n)
            if int(info.item()) != 0:
                chol, info = torch.linalg.cholesky_ex(k_mat + 1e-3 * eye_n)
            if int(info.item()) != 0:
                chol, info = torch.linalg.cholesky_ex(k_mat + 1e-2 * eye_n)
            if int(info.item()) != 0:
                return eye_n
            return chol

        # 第一组：各向同性共享 5 网格 Cholesky
        chols: list[torch.Tensor] = []
        grid_mu0: list[torch.Tensor] = []
        grid_alpha: list[torch.Tensor] = []
        grid_sigma2: list[torch.Tensor] = []
        grid_kinv1: list[torch.Tensor] = []
        grid_denom: list[torch.Tensor] = []
        nll_rows: list[torch.Tensor] = []

        for l_val in l_grid:
            chol = _fit_chol(dist, l_val)
            k_inv_1 = torch.cholesky_solve(ones, chol)
            k_inv_y = torch.cholesky_solve(y_act_norm, chol)
            denom = (ones.transpose(0, 1) @ k_inv_1).squeeze().clamp_min(1e-12)
            mu0 = (ones.transpose(0, 1) @ k_inv_y) / denom  # (1, M)
            res = y_act_norm - mu0
            alpha = torch.cholesky_solve(res, chol)
            sigma2 = (res * alpha).sum(dim=0).clamp_min(1e-10) / float(max(1, n_act))  # (M,)
            log_det = 2.0 * chol.diagonal().clamp_min(1e-12).log().sum()
            nll_m = float(n_act) * sigma2.log() + log_det

            chols.append(chol)
            grid_mu0.append(mu0.squeeze(0))
            grid_alpha.append(alpha)
            grid_sigma2.append(sigma2)
            grid_kinv1.append(k_inv_1)
            grid_denom.append(denom)
            nll_rows.append(nll_m)

        nll_mat = torch.stack(nll_rows, dim=0)  # (G, M)
        best_g = torch.argmin(nll_mat, dim=0).tolist()
        best_iso_nll = nll_mat.amin(dim=0).tolist()
        obj_specs: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for m in range(n_objs):
            g = int(best_g[m])
            obj_specs.append(
                (
                    g,
                    grid_mu0[g][m],
                    grid_alpha[g][:, m],
                    grid_sigma2[g][m],
                    grid_kinv1[g],
                    grid_denom[g],
                )
            )

        # 第二组：逐目标 ARD 3 网格 Cholesky（仅在样本充分时启用，BIC/AICc 防过拟合门控 delta_nll >= 2.0）
        ard_specs: dict[int, dict[str, object]] = {}
        dim = int(tx_act.shape[1])
        if self.enable_directional_ard and n_act >= max(32, 3 * dim) and dim > 1:
            xc = tx_act - tx_act.mean(dim=0, keepdim=True)
            xn = xc / xc.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
            top_k = max(4, n_act // 5)
            for m in range(n_objs):
                ym = y_act_norm[:, m : m + 1]
                yc = ym - ym.mean(dim=0, keepdim=True)
                y_sd = yc.std(dim=0, unbiased=False, keepdim=True)
                if float(y_sd.item()) <= 1e-8:
                    continue
                yn = yc / y_sd
                lin_c = (xn.transpose(0, 1) @ yn).abs().squeeze(1) / float(n_act)
                e_idx = torch.topk(ym.squeeze(1), k=top_k, largest=False).indices
                qf = (tx_act - tx_act[e_idx].mean(dim=0, keepdim=True)).square()
                qfn = (qf - qf.mean(dim=0, keepdim=True)) / qf.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
                quad_c = (qfn.transpose(0, 1) @ yn).abs().squeeze(1) / float(n_act)
                rel = torch.maximum(lin_c, quad_c).clamp_min(0.05)
                w_m = (rel / rel.mean().clamp_min(1e-6)).clamp(0.25, 3.0)
                w_m = w_m / w_m.square().mean().sqrt().clamp_min(1e-6)

                tx_m = tx_act * w_m.unsqueeze(0)
                d_m = torch.cdist(tx_m, tx_m)
                pos_dm = d_m[d_m > 1e-8]
                med_dm = float(torch.median(pos_dm).item()) if pos_dm.numel() > 0 else 1.0
                best_ard_nll = float(best_iso_nll[m]) - 2.0
                best_ard_pack: dict[str, object] | None = None
                for c_ard in (0.40, 1.00, 2.20):
                    l_ard = max(1e-3, med_dm * c_ard)
                    chol_a = _fit_chol(d_m, l_ard)
                    k_inv_1_a = torch.cholesky_solve(ones, chol_a)
                    k_inv_y_a = torch.cholesky_solve(ym, chol_a)
                    denom_a = (ones.transpose(0, 1) @ k_inv_1_a).squeeze().clamp_min(1e-12)
                    mu0_a = (ones.transpose(0, 1) @ k_inv_y_a).squeeze() / denom_a
                    res_a = ym.squeeze(1) - mu0_a
                    alpha_a = torch.cholesky_solve(res_a.unsqueeze(1), chol_a).squeeze(1)
                    sigma2_a = (res_a * alpha_a).sum().clamp_min(1e-10) / float(max(1, n_act))
                    log_det_a = 2.0 * chol_a.diagonal().clamp_min(1e-12).log().sum()
                    nll_a = float(n_act) * float(sigma2_a.log().item()) + float(log_det_a.item())
                    if nll_a < best_ard_nll:
                        best_ard_nll = nll_a
                        best_ard_pack = {
                            "w_m": w_m,
                            "tx_m": tx_m,
                            "l_ard": l_ard,
                            "chol": chol_a,
                            "mu0": mu0_a,
                            "alpha": alpha_a,
                            "sigma2": sigma2_a,
                            "k_inv_1": k_inv_1_a,
                            "denom": denom_a,
                        }
                if best_ard_pack is not None:
                    ard_specs[m] = best_ard_pack

        unique_iso_g = sorted(set(int(best_g[m]) for m in range(n_objs) if m not in ard_specs))
        self._eb_cache = {
            "tx_all": tx_all,
            "y_all_norm": y_all_norm,
            "tx_act": tx_act,
            "y_min": y_min,
            "y_span": y_span,
            "l_grid": l_grid,
            "chols": chols,
            "obj_specs": obj_specs,
            "ard_specs": ard_specs,
            "unique_g": unique_iso_g,
        }
        self._eb_signature = sig
        return self._eb_cache

    @torch.no_grad()
    def predict_per_obj_eb(
        self,
        x: torch.Tensor,
        *,
        max_points: int = 250,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回逐目标经验贝叶斯 Ordinary Kriging 归一化均值/标准差与缩放锚点（自动按剖面 NLL 择优 Isotropic/ARD）。

        Returns:
            ``(mean_norm, std_norm, y_min, y_span)``，张量 dtype 与 ``x`` 对齐。
        """

        if x.ndim != 2:
            raise ValueError("x must be a two-dimensional tensor")
        if self.train_x.numel() == 0:
            zeros = torch.zeros((x.shape[0], self.output_dim), device=x.device, dtype=x.dtype)
            ones = torch.ones((x.shape[0], self.output_dim), device=x.device, dtype=x.dtype)
            return (
                zeros,
                ones,
                torch.zeros(self.output_dim, device=x.device, dtype=x.dtype),
                torch.ones(self.output_dim, device=x.device, dtype=x.dtype),
            )
        if x.shape[1] != self.train_x.shape[1]:
            raise ValueError("x has an incompatible feature dimension")

        cache = self._ensure_eb_fitted(x.device, max_points=max_points)
        tx_all = cache["tx_all"]
        y_all_norm = cache["y_all_norm"]
        tx_act = cache["tx_act"]
        y_min = cache["y_min"]
        y_span = cache["y_span"]
        l_grid = cache["l_grid"]
        chols = cache["chols"]
        obj_specs = cache["obj_specs"]
        ard_specs = cache["ard_specs"]
        unique_g = cache["unique_g"]

        qx = x.to(device=x.device, dtype=torch.float64)
        n_q = int(qx.shape[0])
        n_objs = len(obj_specs)
        mean_norm = torch.empty((n_q, n_objs), device=x.device, dtype=torch.float64)
        std_norm = torch.empty((n_q, n_objs), device=x.device, dtype=torch.float64)

        sqrt5 = math.sqrt(5.0)
        k_by_g: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        if unique_g:
            q_dist_act = torch.cdist(qx, tx_act)
            for g in unique_g:
                r = q_dist_act / float(l_grid[g])
                s5r = sqrt5 * r
                k_star = (1.0 + s5r + (5.0 / 3.0) * r.square()) * torch.exp(-s5r)
                v = torch.linalg.solve_triangular(chols[g], k_star.transpose(0, 1), upper=False)
                v_sq_sum = v.square().sum(dim=0)
                k_by_g[g] = (k_star, v_sq_sum)

        for m in range(n_objs):
            if m in ard_specs:
                spec_a = ard_specs[m]
                q_m = qx * spec_a["w_m"].unsqueeze(0)
                r_m = torch.cdist(q_m, spec_a["tx_m"]) / float(spec_a["l_ard"])
                s5_m = sqrt5 * r_m
                k_star_m = (1.0 + s5_m + (5.0 / 3.0) * r_m.square()) * torch.exp(-s5_m)
                v_m = torch.linalg.solve_triangular(spec_a["chol"], k_star_m.transpose(0, 1), upper=False)
                mean_norm[:, m] = spec_a["mu0"] + k_star_m @ spec_a["alpha"]
                u_ok_m = 1.0 - (k_star_m @ spec_a["k_inv_1"]).squeeze(1)
                var_unit_m = (1.0 - v_m.square().sum(dim=0) + u_ok_m.square() / spec_a["denom"]).clamp(1e-10, 1.5)
                std_norm[:, m] = torch.sqrt(spec_a["sigma2"] * var_unit_m)
            else:
                g, mu0_m, alpha_m, sigma2_m, k_inv_1_m, denom_m = obj_specs[m]
                k_star, v_sq_sum = k_by_g[g]
                mean_norm[:, m] = mu0_m + k_star @ alpha_m
                u_ok = 1.0 - (k_star @ k_inv_1_m).squeeze(1)
                var_unit = (1.0 - v_sq_sum + u_ok.square() / denom_m).clamp(1e-10, 1.5)
                std_norm[:, m] = torch.sqrt(sigma2_m * var_unit)

        # 对已真实评估过的点精确还原并置零后验标准差
        raw_dist = torch.cdist(qx, tx_all)
        nearest_dist, nearest_idx = raw_dist.amin(dim=1), raw_dist.argmin(dim=1)
        known = nearest_dist <= 1e-8
        if bool(known.any()):
            mean_norm = torch.where(known[:, None], y_all_norm[nearest_idx], mean_norm)
            std_norm = torch.where(known[:, None], torch.zeros_like(std_norm), std_norm)

        return (
            mean_norm.to(dtype=x.dtype),
            std_norm.to(dtype=x.dtype),
            y_min.to(dtype=x.dtype),
            y_span.to(dtype=x.dtype),
        )
