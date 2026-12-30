"""AUV-HullMDO: 1000m 深海 Myring 壳体-耐压结构-推进器四目标联合设计问题。

物理模型（D = 10, M = 4）：
- 10 个真实物理设计变量（映射自归一化 [0, 1]^10）：
  1. ``a`` ∈ [0.40, 1.20] m — 首部长度（Myring 鼻锥段）
  2. ``b`` ∈ [1.00, 3.00] m — 圆柱耐压中体长度
  3. ``c`` ∈ [0.50, 1.40] m — 尾部收敛段长度
  4. ``d`` ∈ [0.28, 0.65] m — 最大壳体直径
  5. ``n`` ∈ [1.20, 3.50]   — Myring 首部丰满度指数
  6. ``theta`` ∈ [12°, 36°] — 尾部半收敛角
  7. ``t_s`` ∈ [0.008, 0.032] m — Ti-6Al-4V 耐压壳壁厚
  8. ``V`` ∈ [1.5, 4.0] m/s — 巡航设计航速
  9. ``r_p`` ∈ [0.45, 0.80] — 尾桨直径与壳体直径比 D_p / d
  10. ``x_cg_rel`` ∈ [0.38, 0.56] — 相对重心纵向位置 x_CG / L
- 物理子学科模型：
  1. Myring (1976) 轴对称轮廓曲线与梯形积分（排水体积、湿表面积、浮心 x_CB、中体有效载荷容积）；
  2. ITTC-1957 平板摩擦阻力 + Hoerner 形状因子 + 尾部流动分离压差阻力 → 水动力阻力 Drag (N)；
  3. 动量盘螺旋桨伴流/推进效率模型（eta_p）→ 单位航程能耗 Specific Energy (kJ/km)；
  4. 1000m 深海静水外压（p_ext = 10.05 MPa）Ti-6Al-4V 环向屈服安全系数 S_y 与
     Windenburg-Trilling 薄壁圆筒临界屈曲安全系数 S_b 校核 + 净浮力裕度与静稳力臂配平。
- 四冲突最小化目标：
  - f1: 巡航水动力总阻力 Drag (N)（含极端尾分离惩罚）；
  - f2: 单位航程推进能耗 Spec. Energy (kJ/km)；
  - f3: 有效载荷容积赤字 Payload Deficit (m³) = max(0.05, V_target - V_payload) + 浮力不足惩罚；
  - f4: 耐压壳结构质量与强度/静稳综合代价 Mass-Trim Cost（壳体质量 + 屈服/屈曲/浮心-重心偏离惩罚）。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from evox.core import Problem


class AUVHullMDOProblem(Problem):
    """10D 四目标 AUV Myring 壳体-耐压结构-推进联合设计问题（EvoX 原生接口）。"""

    objective_names = ("Drag (N)", "Spec. Energy (kJ/km)", "Payload Deficit (m^3)", "Mass-Trim Cost")
    var_names = ("a", "b", "c", "d", "n", "theta_deg", "t_s", "V", "r_p", "x_cg_rel")

    def __init__(self, d: int = 10, m: int = 4, n_stations: int = 80) -> None:
        super().__init__()
        if d != 10:
            raise ValueError(f"AUVHullMDOProblem expects d == 10, got {d}")
        if m != 4:
            raise ValueError(f"AUVHullMDOProblem expects m == 4, got {m}")
        self.d = int(d)
        self.m = int(m)
        self.n_stations = int(n_stations)
        self.lb = torch.zeros(self.d, dtype=torch.float32)
        self.ub = torch.ones(self.d, dtype=torch.float32)

        # 10 个物理变量上下界
        self.phys_lb = np.array([0.40, 1.00, 0.50, 0.28, 1.20, 12.0, 0.008, 1.50, 0.45, 0.38], dtype=np.float64)
        self.phys_ub = np.array([1.20, 3.00, 1.40, 0.65, 3.50, 36.0, 0.032, 4.00, 0.80, 0.56], dtype=np.float64)

        # 环境与材料常量（1000m 深海 + Ti-6Al-4V 钛合金）
        self.rho_w = 1025.0       # kg/m^3 海水密度
        self.nu_w = 1.19e-6       # m^2/s 海水运动黏度
        self.g = 9.81             # m/s^2
        self.depth_op = 1000.0    # m 设计工作水深
        self.p_ext = self.rho_w * self.g * self.depth_op  # ~10.055 MPa
        self.rho_ti = 4430.0      # kg/m^3 Ti-6Al-4V 密度
        self.E_ti = 113.8e9       # Pa 弹性模量
        self.nu_ti = 0.342        # 泊松比
        self.sigma_y = 880e6      # Pa 屈服强度
        self.sf_req = 1.80        # 最低屈服/屈曲安全系数
        self.payload_target = 0.85  # m^3 目标有效载荷内腔容积（确保形成显著容积-阻力冲突）
        self.p_hotel = 90.0       # W 航电基础功耗

    def _decode_vars(self, X_np: np.ndarray) -> np.ndarray:
        X_np = np.clip(np.asarray(X_np, dtype=np.float64), 0.0, 1.0)
        return self.phys_lb[None, :] + X_np * (self.phys_ub - self.phys_lb)[None, :]

    def _myring_profile(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d_hull: np.ndarray, n_exp: np.ndarray, theta_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """沿纵向无量纲坐标 s ∈ [0, 1] 计算 Myring (1976) 轮廓坐标 x_grid 和半径 r_grid (N, K)。"""

        L = a + b + c
        s = np.linspace(0.0, 1.0, self.n_stations)
        x = L[:, None] * s[None, :]
        half_d = 0.5 * d_hull[:, None]

        # 首部段: 0 <= x <= a
        xi_n = np.clip((a[:, None] - x) / np.maximum(a[:, None], 1e-6), 0.0, 1.0)
        r_nose = half_d * np.power(np.maximum(0.0, 1.0 - np.power(xi_n, 2.0)), 1.0 / n_exp[:, None])

        # 中体段: a < x <= a + b
        r_mid = np.broadcast_to(half_d, x.shape)

        # 尾部段: a + b < x <= L
        xc = np.clip(x - (a + b)[:, None], 0.0, c[:, None])
        c_col = np.maximum(c[:, None], 1e-6)
        t_tan = np.tan(theta_rad)[:, None]
        term1 = (3.0 * d_hull[:, None] / (2.0 * c_col * c_col) - t_tan / c_col) * (xc * xc)
        term2 = (d_hull[:, None] / (c_col ** 3) - t_tan / (c_col * c_col)) * (xc ** 3)
        r_tail = half_d - term1 + term2

        in_nose = x <= a[:, None]
        in_tail = x > (a + b)[:, None]
        r = np.where(in_nose, r_nose, np.where(in_tail, r_tail, r_mid))
        r = np.clip(r, 0.0, 0.55 * d_hull[:, None])
        return x, r

    def _evaluate_numpy(self, X_np: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        P = self._decode_vars(X_np)
        a, b, c, d_hull, n_exp = P[:, 0], P[:, 1], P[:, 2], P[:, 3], P[:, 4]
        theta_deg, t_s, V, r_p, x_cg_rel = P[:, 5], P[:, 6], P[:, 7], P[:, 8], P[:, 9]
        theta_rad = np.deg2rad(theta_deg)
        L = a + b + c
        fineness = L / d_hull

        x_grid, r_grid = self._myring_profile(a, b, c, d_hull, n_exp, theta_rad)
        dx = x_grid[:, 1:] - x_grid[:, :-1]
        r_mid_seg = 0.5 * (r_grid[:, 1:] + r_grid[:, :-1])
        dr = r_grid[:, 1:] - r_grid[:, :-1]
        ds = np.sqrt(dx * dx + dr * dr)
        x_mid_seg = 0.5 * (x_grid[:, 1:] + x_grid[:, :-1])

        # 排水体积、湿表面积与浮心
        vol_seg = math.pi * (r_mid_seg ** 2) * dx
        volume = np.maximum(np.sum(vol_seg, axis=1), 1e-4)
        s_wet = np.maximum(np.sum(2.0 * math.pi * r_mid_seg * ds, axis=1), 1e-4)
        x_cb = np.sum(vol_seg * x_mid_seg, axis=1) / volume

        # 有效载荷内腔容积（扣除耐压壳壁厚与内部设备预留系数 0.78）
        r_inner = np.maximum(0.0, r_grid - t_s[:, None])
        r_inner_mid = 0.5 * (r_inner[:, 1:] + r_inner[:, :-1])
        in_payload_zone = (x_mid_seg >= 0.65 * a[:, None]) & (x_mid_seg <= (a + b + 0.25 * c)[:, None])
        vol_inner = np.sum(math.pi * (r_inner_mid ** 2) * dx * in_payload_zone, axis=1)
        payload_vol = 0.85 * vol_inner

        # 耐压壳质量（Ti-6Al-4V，按壳体体积差估算 + 内部肋骨系数 1.15）
        shell_vol = np.maximum(volume - np.sum(math.pi * (r_inner_mid ** 2) * dx, axis=1), 1e-4)
        hull_mass = self.rho_ti * shell_vol * 1.15

        # 水动力阻力：ITTC-1957 摩擦阻力 + Hoerner 形状因子 + 尾部流动分离修正
        Re = np.maximum(V * L / self.nu_w, 1e4)
        cf = 0.075 / ((np.log10(Re) - 2.0) ** 2)
        ff = 1.0 + 1.5 * (fineness ** -1.5) + 7.0 * (fineness ** -3.0)
        # 尾角过高触发流动分离附加压差阻力
        sep_drag = 0.018 * np.maximum(theta_deg - 24.0, 0.0) ** 1.6 / 100.0
        # 首部过钝轻微增加压差系数
        blunt_pen = 0.0006 * np.maximum(n_exp - 2.5, 0.0) ** 2
        cd_swet = cf * ff + sep_drag + blunt_pen
        # 附体（鳍/舵/推进器支架）修正系数 1.12
        drag = 0.5 * self.rho_w * (V ** 2) * s_wet * cd_swet * 1.12

        # 动量盘螺旋桨推进效率模型
        d_prop = r_p * d_hull
        a_disk = math.pi * (0.5 * d_prop) ** 2
        wake = 0.10 + 0.18 * (d_hull / np.maximum(L, 1e-6))
        v_a = V * (1.0 - wake)
        ct = drag / np.maximum(0.5 * self.rho_w * a_disk * (v_a ** 2), 1e-6)
        eta_ideal = 2.0 / (1.0 + np.sqrt(1.0 + np.maximum(ct, 0.0)))
        # 机械与电机损失 + 大桨距尾流效率折扣
        eta_p = np.clip(0.84 * eta_ideal * (1.0 - 0.15 * np.maximum(r_p - 0.72, 0.0)), 0.25, 0.80)
        p_total = drag * V / eta_p + self.p_hotel
        spec_energy_kj_km = p_total / np.maximum(V, 1e-6)  # J/m == kJ/km

        # 1000m 深海静水外压强度与 Windenburg-Trilling 屈曲校核
        r_mid = 0.5 * d_hull
        sigma_hoop = self.p_ext * r_mid / np.maximum(t_s, 1e-4)
        sf_yield = self.sigma_y / np.maximum(sigma_hoop, 1e-6)
        # Windenburg-Trilling 弹性临界屈曲外压（考虑典型肋距 L_rib = 0.65 * b）
        l_rib = np.maximum(0.35, 0.45 * b)
        p_cr_num = 2.42 * self.E_ti * np.power(t_s / np.maximum(d_hull, 1e-4), 2.5)
        p_cr_den = (
            np.power(1.0 - self.nu_ti ** 2, 0.75)
            * np.maximum(l_rib / d_hull - 0.45 * np.sqrt(t_s / d_hull), 0.15)
        )
        p_cr = p_cr_num / p_cr_den
        sf_buckling = p_cr / self.p_ext

        # 浮力裕度与静稳配平（要求浮心 x_CB 与重心 x_CG 接近且具备正向净浮力）
        buoyancy_mass = self.rho_w * volume
        struct_ratio = hull_mass / np.maximum(buoyancy_mass, 1e-6)
        x_cg = x_cg_rel * L
        trim_err = np.abs(x_cb - x_cg) / np.maximum(L, 1e-6)

        # 软惩罚（平滑连续，有利于代理模型学习梯度）
        pen_yield = np.maximum(0.0, self.sf_req - sf_yield)
        pen_buckle = np.maximum(0.0, self.sf_req - sf_buckling)
        pen_buoy = np.maximum(0.0, struct_ratio - 0.62)
        pen_fineness = np.maximum(0.0, 4.5 - fineness) + np.maximum(0.0, fineness - 11.5)

        f1_drag = drag + 25.0 * (pen_fineness ** 2)
        f2_energy = spec_energy_kj_km + 15.0 * (pen_fineness ** 2)
        f3_payload_deficit = np.maximum(0.0, self.payload_target - payload_vol) + 0.05 * np.exp(-payload_vol) + 0.8 * pen_buoy
        f4_mass_trim = (
            hull_mass / 100.0
            + 3.5 * trim_err
            + 6.0 * (pen_yield ** 2)
            + 6.0 * (pen_buckle ** 2)
            + 4.0 * (pen_buoy ** 2)
        )

        F = np.column_stack([f1_drag, f2_energy, f3_payload_deficit, f4_mass_trim])
        F = np.nan_to_num(F, nan=1e4, posinf=1e4, neginf=0.0)
        details = {
            "params": P,
            "x_grid": x_grid,
            "r_grid": r_grid,
            "r_inner": r_inner,
            "L": L,
            "fineness": fineness,
            "volume": volume,
            "payload_vol": payload_vol,
            "hull_mass": hull_mass,
            "s_wet": s_wet,
            "drag": drag,
            "eta_p": eta_p,
            "sf_yield": sf_yield,
            "sf_buckling": sf_buckling,
            "x_cb": x_cb,
            "x_cg": x_cg,
            "trim_err": trim_err,
            "struct_ratio": struct_ratio,
        }
        return F, details

    def evaluate(self, pop: torch.Tensor) -> torch.Tensor:
        if pop.ndim == 1:
            pop = pop.unsqueeze(0)
        X_np = pop.detach().cpu().double().numpy()
        F_np, _ = self._evaluate_numpy(X_np)
        return torch.as_tensor(F_np, device=pop.device, dtype=pop.dtype)

    def decode_design(self, x: np.ndarray | torch.Tensor) -> dict[str, Any]:
        """解码单个设计向量，返回完整 Myring 几何轮廓与所有结构/水动力物理指标。"""

        x_np = x.detach().cpu().double().numpy() if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.float64)
        x_np = x_np.reshape(1, -1)
        F, det = self._evaluate_numpy(x_np)
        param_dict = {name: float(det["params"][0, i]) for i, name in enumerate(self.var_names)}
        return {
            "params": param_dict,
            "x_grid": det["x_grid"][0],
            "r_grid": det["r_grid"][0],
            "r_inner": det["r_inner"][0],
            "L": float(det["L"][0]),
            "fineness": float(det["fineness"][0]),
            "volume_m3": float(det["volume"][0]),
            "payload_vol_m3": float(det["payload_vol"][0]),
            "hull_mass_kg": float(det["hull_mass"][0]),
            "s_wet_m2": float(det["s_wet"][0]),
            "drag_n": float(det["drag"][0]),
            "spec_energy_kj_km": float(F[0, 1]),
            "eta_p": float(det["eta_p"][0]),
            "sf_yield": float(det["sf_yield"][0]),
            "sf_buckling": float(det["sf_buckling"][0]),
            "x_cb": float(det["x_cb"][0]),
            "x_cg": float(det["x_cg"][0]),
            "trim_err": float(det["trim_err"][0]),
            "struct_ratio": float(det["struct_ratio"][0]),
            "objectives": F[0],
        }
