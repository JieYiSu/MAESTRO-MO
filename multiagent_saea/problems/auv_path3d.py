"""AUV-Path3D: 复杂三维海洋流场与海底地形下的水下机器人四目标轨迹-速度联合规划问题。

物理模型（D = 30, M = 4）：
- 海域尺寸：1000 × 1000 × 200 m，起点 (50, 100, 35) m，终点 (950, 900, 130) m。
- 决策变量：[0, 1]^30，编码 10 个内部控制节点 (y_k, z_k, v_k)：
  - y_k ∈ [50, 950] m（横向航路位置）
  - z_k ∈ [15, 185] m（航行深度，向下为正）
  - v_k ∈ [1.0, 3.0] m/s（相对水体推进速度）
  纵向 x_k 在起点和终点之间均匀分布（50 m -> 950 m）。
- 环境物理场：
  1. 6 座高斯海底山峰组成的连续海底地形 z_bed(x, y)（基准水深 195 m）；
  2. 稳定背景海流 [0.22, -0.15, 0.0] m/s + 4 个 3D Lamb-Oseen 海洋涡旋流场；
  3. 5 个水下三维球形/椭球暗礁与声呐禁区障碍物。
- 四冲突最小化目标：
  - f1: 推进总能耗 Energy (MJ)，含电子基准功耗 P_hotel=120 W 与三次方水阻功耗 k_d * v_r^3 / eta_p；
  - f2: 任务航行总时间 Time (min)；
  - f3: 综合安全风险 Safety Risk（暗礁接近势能 + 碰撞惩罚 + 海底/海面安全净空越界 + 强涡核剪切）；
  - f4: 轨迹动力学平滑度与操控代价 Smoothness（航向/俯仰转角变化 + 推进速度变化率）。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from evox.core import Problem


class AUVPath3DProblem(Problem):
    """30D 四目标三维水下机器人路径-速度联合规划问题（EvoX 原生接口）。"""

    objective_names = ("Energy (MJ)", "Time (min)", "Safety Risk", "Smoothness")

    def __init__(
        self,
        d: int = 30,
        m: int = 4,
        n_waypoints: int = 10,
        n_samples: int = 60,
    ) -> None:
        super().__init__()
        if d != 3 * n_waypoints:
            raise ValueError(f"AUVPath3DProblem expects d == 3 * n_waypoints ({3 * n_waypoints}), got {d}")
        if m != 4:
            raise ValueError(f"AUVPath3DProblem expects m == 4, got {m}")
        self.d = int(d)
        self.m = int(m)
        self.n_waypoints = int(n_waypoints)
        self.n_samples = int(n_samples)
        self.lb = torch.zeros(self.d, dtype=torch.float32)
        self.ub = torch.ones(self.d, dtype=torch.float32)

        # 海域与起终点（z 向下为正：0 为海面，200 为深海基准）
        self.domain_xy = (0.0, 1000.0)
        self.domain_z = (0.0, 200.0)
        self.start = np.array([50.0, 100.0, 35.0], dtype=np.float64)
        self.goal = np.array([950.0, 900.0, 130.0], dtype=np.float64)
        self.min_surface_depth = 10.0
        self.min_seabed_clearance = 12.0

        # 物理参数
        self.p_hotel = 120.0  # W（传感器/航电基准功耗）
        self.k_drag = 38.0    # W / (m/s)^3（对应水动力阻力推进等效系数）
        self.eta_prop = 0.68  # 推进器综合效率
        self.v_bounds = (1.0, 3.0)
        self.y_bounds = (50.0, 950.0)
        self.z_bounds = (15.0, 185.0)
        self.base_current = np.array([0.22, -0.15, 0.0], dtype=np.float64)

        # 6 座高斯海底山峰：(cx, cy, height_above_195, sigma_x, sigma_y)
        self.seamounts = np.array(
            [
                [260.0, 260.0, 88.0, 110.0, 95.0],
                [520.0, 480.0, 112.0, 125.0, 115.0],
                [760.0, 680.0, 95.0, 105.0, 120.0],
                [380.0, 740.0, 78.0, 120.0, 100.0],
                [690.0, 230.0, 84.0, 115.0, 95.0],
                [850.0, 420.0, 70.0, 90.0, 105.0],
            ],
            dtype=np.float64,
        )

        # 4 个 3D Lamb-Oseen 海洋涡旋：(cx, cy, cz, circulation_gamma, core_radius, z_sigma)
        # 正 gamma 为逆时针，负为顺时针
        self.vortices = np.array(
            [
                [290.0, 460.0, 65.0, 210.0, 95.0, 65.0],
                [540.0, 310.0, 90.0, -240.0, 105.0, 75.0],
                [640.0, 720.0, 110.0, 200.0, 90.0, 70.0],
                [800.0, 520.0, 85.0, -185.0, 85.0, 65.0],
            ],
            dtype=np.float64,
        )

        # 5 个三维暗礁/声呐禁区障碍物：(cx, cy, cz, radius_xy, radius_z)
        self.obstacles = np.array(
            [
                [250.0, 290.0, 78.0, 65.0, 38.0],
                [470.0, 520.0, 88.0, 82.0, 45.0],
                [630.0, 540.0, 112.0, 68.0, 40.0],
                [750.0, 720.0, 118.0, 72.0, 42.0],
                [410.0, 350.0, 130.0, 58.0, 36.0],
            ],
            dtype=np.float64,
        )

        # 内部节点固定 x 坐标与样条插值基矩阵
        self.wp_x = np.linspace(self.start[0], self.goal[0], self.n_waypoints + 2)[1:-1]
        self._spline_t = np.linspace(0.0, 1.0, self.n_samples)
        self._catmull_matrix = self._build_catmull_rom_matrix(self.n_waypoints + 2, self.n_samples)

    @staticmethod
    def _build_catmull_rom_matrix(n_ctrl: int, n_samples: int) -> np.ndarray:
        """预计算分段 Catmull-Rom 样条线性插值矩阵 W (n_samples, n_ctrl)。"""

        W = np.zeros((n_samples, n_ctrl), dtype=np.float64)
        u_all = np.linspace(0.0, float(n_ctrl - 1), n_samples)
        for s_idx, u in enumerate(u_all):
            seg = min(int(math.floor(u)), n_ctrl - 2)
            t = u - float(seg)
            t2 = t * t
            t3 = t2 * t
            i0 = max(0, seg - 1)
            i1 = seg
            i2 = seg + 1
            i3 = min(n_ctrl - 1, seg + 2)
            W[s_idx, i0] += 0.5 * (-t + 2.0 * t2 - t3)
            W[s_idx, i1] += 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3)
            W[s_idx, i2] += 0.5 * (t + 4.0 * t2 - 3.0 * t3)
            W[s_idx, i3] += 0.5 * (-t2 + t3)
        return W

    def seabed_depth(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """计算海底深度 z_bed(x, y)（数值越小表示海底山越高）。"""

        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        elev = np.zeros_like(x, dtype=np.float64)
        for cx, cy, h, sx, sy in self.seamounts:
            elev += h * np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
        return np.clip(195.0 - elev, 28.0, 198.0)

    def ocean_current(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """计算 3D Lamb-Oseen 涡旋流场速度分量 (u, v, w) 与涡核剪切强度。"""

        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        u = np.full_like(x, self.base_current[0], dtype=np.float64)
        v = np.full_like(x, self.base_current[1], dtype=np.float64)
        w = np.full_like(x, self.base_current[2], dtype=np.float64)
        shear = np.zeros_like(x, dtype=np.float64)
        for cx, cy, cz, gamma, rc, sz in self.vortices:
            dx = x - cx
            dy = y - cy
            dz = z - cz
            r2 = dx * dx + dy * dy + 1e-6
            r = np.sqrt(r2)
            v_z_decay = np.exp(-0.5 * (dz / sz) ** 2)
            # Lamb-Oseen 切向速度：v_theta = gamma / (2*pi*r) * (1 - exp(-r^2/rc^2))
            decay = 1.0 - np.exp(-r2 / (rc * rc))
            v_theta = (gamma / (2.0 * math.pi * r)) * decay * v_z_decay
            u += -v_theta * (dy / r)
            v += v_theta * (dx / r)
            # 微弱垂向次级流
            w += 0.04 * (gamma / 200.0) * (dz / sz) * np.exp(-r2 / (1.5 * rc * rc)) * v_z_decay
            shear += np.exp(-0.5 * (r2 / (0.65 * rc) ** 2)) * v_z_decay
        return u, v, w, shear

    def _decode_batch(self, X_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """将 [0, 1]^(N, 30) 解码为控制点坐标 (N, K+2, 3) 与速度 (N, K+2)。"""

        X_np = np.clip(np.asarray(X_np, dtype=np.float64), 0.0, 1.0)
        n = X_np.shape[0]
        raw = X_np.reshape(n, self.n_waypoints, 3)
        y_wp = self.y_bounds[0] + raw[:, :, 0] * (self.y_bounds[1] - self.y_bounds[0])
        z_wp = self.z_bounds[0] + raw[:, :, 1] * (self.z_bounds[1] - self.z_bounds[0])
        v_wp = self.v_bounds[0] + raw[:, :, 2] * (self.v_bounds[1] - self.v_bounds[0])

        ctrl = np.zeros((n, self.n_waypoints + 2, 3), dtype=np.float64)
        ctrl[:, 0, :] = self.start[None, :]
        ctrl[:, -1, :] = self.goal[None, :]
        ctrl[:, 1:-1, 0] = self.wp_x[None, :]
        ctrl[:, 1:-1, 1] = y_wp
        ctrl[:, 1:-1, 2] = z_wp

        v_ctrl = np.zeros((n, self.n_waypoints + 2), dtype=np.float64)
        v_ctrl[:, 1:-1] = v_wp
        v_ctrl[:, 0] = v_wp[:, 0]
        v_ctrl[:, -1] = v_wp[:, -1]
        return ctrl, v_ctrl

    def _evaluate_numpy(self, X_np: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        ctrl, v_ctrl = self._decode_batch(X_np)
        W = self._catmull_matrix  # (S, K+2)
        # 插值得到连续采样轨迹 (N, S, 3) 与对水速度 (N, S)
        pts = np.einsum("sk,nkd->nsd", W, ctrl)
        pts[:, 0, :] = self.start[None, :]
        pts[:, -1, :] = self.goal[None, :]
        pts[:, :, 2] = np.clip(pts[:, :, 2], 0.0, 200.0)
        v_water = np.clip(np.einsum("sk,nk->ns", W, v_ctrl), self.v_bounds[0], self.v_bounds[1])

        # 分段几何 (N, S-1, 3)
        seg = pts[:, 1:, :] - pts[:, :-1, :]
        seg_len = np.maximum(np.linalg.norm(seg, axis=2), 1e-6)
        tangent = seg / seg_len[:, :, None]
        mid = 0.5 * (pts[:, 1:, :] + pts[:, :-1, :])
        v_seg = 0.5 * (v_water[:, 1:] + v_water[:, :-1])

        # 流场速度三角形：v_ground = v_along_current + sqrt(max(v_min^2, v_water^2 - v_perp^2))
        u_c, v_c, w_c, shear = self.ocean_current(mid[:, :, 0], mid[:, :, 1], mid[:, :, 2])
        cur = np.stack([u_c, v_c, w_c], axis=2)
        c_along = np.sum(cur * tangent, axis=2)
        c_perp_sq = np.maximum(0.0, np.sum(cur * cur, axis=2) - c_along * c_along)
        rad = v_seg * v_seg - c_perp_sq
        stall_pen = np.maximum(0.0, -rad)
        v_ground = np.maximum(0.35, c_along + np.sqrt(np.maximum(rad, 0.04)))

        dt = seg_len / v_ground  # s
        power = self.p_hotel + (self.k_drag / self.eta_prop) * (v_seg ** 3)  # W
        seg_energy = (power * dt) * 1e-6  # MJ
        f_energy = np.sum(seg_energy, axis=1) + 0.35 * np.sum(stall_pen, axis=1)
        f_time = np.sum(dt, axis=1) / 60.0  # min

        # 安全风险（障碍物势能 + 碰撞惩罚 + 海底/海面安全净空 + 涡核剪切）
        risk_obs = np.zeros(mid.shape[:2], dtype=np.float64)
        min_obs_clearance = np.full(mid.shape[:2], np.inf, dtype=np.float64)
        for cx, cy, cz, r_xy, r_z in self.obstacles:
            norm_d = np.sqrt(
                ((mid[:, :, 0] - cx) / r_xy) ** 2
                + ((mid[:, :, 1] - cy) / r_xy) ** 2
                + ((mid[:, :, 2] - cz) / r_z) ** 2
            )
            # 近障碍平滑风险与侵入强惩罚
            risk_obs += np.exp(-2.8 * np.maximum(norm_d - 0.8, 0.0) ** 2) * (norm_d < 2.2)
            risk_obs += 8.0 * np.maximum(1.05 - norm_d, 0.0) ** 2
            approx_m = (norm_d - 1.0) * min(r_xy, r_z)
            min_obs_clearance = np.minimum(min_obs_clearance, approx_m)

        bed_z = self.seabed_depth(mid[:, :, 0], mid[:, :, 1])
        bed_clearance = bed_z - mid[:, :, 2]
        surf_clearance = mid[:, :, 2]
        bed_pen = np.maximum(0.0, self.min_seabed_clearance - bed_clearance) / 20.0
        surf_pen = np.maximum(0.0, self.min_surface_depth - surf_clearance) / 10.0

        risk_seg = (
            0.45 * risk_obs
            + 3.2 * (bed_pen ** 2)
            + 2.8 * (surf_pen ** 2)
            + 0.18 * shear
            + 0.12 * np.exp(-np.maximum(bed_clearance - self.min_seabed_clearance, 0.0) / 18.0)
        )
        f_risk = np.sum(risk_seg * (seg_len / 100.0), axis=1)

        # 动力学平滑度（相邻切向转角 + 俯仰变化 + 速度变化率）
        cos_ang = np.clip(np.sum(tangent[:, :-1, :] * tangent[:, 1:, :], axis=2), -1.0, 1.0)
        turn_angle = np.arccos(cos_ang)
        pitch = np.arcsin(np.clip(tangent[:, :, 2], -1.0, 1.0))
        d_pitch = np.abs(pitch[:, 1:] - pitch[:, :-1])
        d_speed = np.abs(v_seg[:, 1:] - v_seg[:, :-1]) / 2.0
        f_smooth = (
            np.sum(turn_angle ** 2, axis=1) * 4.5
            + np.sum(d_pitch ** 2, axis=1) * 3.0
            + np.sum(d_speed ** 2, axis=1) * 1.2
        )

        # 轻微保证所有目标严格正且有限
        F = np.column_stack([f_energy, f_time, f_risk, f_smooth])
        F = np.nan_to_num(F, nan=1e3, posinf=1e3, neginf=0.0)
        details = {
            "pts": pts,
            "mid": mid,
            "v_seg": v_seg,
            "v_ground": v_ground,
            "seg_energy": seg_energy,
            "bed_clearance": bed_clearance,
            "obs_clearance": min_obs_clearance,
            "bed_z": bed_z,
        }
        return F, details

    def evaluate(self, pop: torch.Tensor) -> torch.Tensor:
        if pop.ndim == 1:
            pop = pop.unsqueeze(0)
        X_np = pop.detach().cpu().double().numpy()
        F_np, _ = self._evaluate_numpy(X_np)
        return torch.as_tensor(F_np, device=pop.device, dtype=pop.dtype)

    def decode_trajectory(self, x: np.ndarray | torch.Tensor) -> dict[str, Any]:
        """解码单个解向量，返回 3D 轨迹、遥测序列与 4 个物理目标值。"""

        x_np = x.detach().cpu().double().numpy() if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.float64)
        x_np = x_np.reshape(1, -1)
        F, det = self._evaluate_numpy(x_np)
        pts = det["pts"][0]
        cum_energy = np.concatenate([[0.0], np.cumsum(det["seg_energy"][0])])
        seg_dist = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
        cum_dist = np.concatenate([[0.0], np.cumsum(seg_dist)])
        min_clearance = np.minimum(det["bed_clearance"][0], det["obs_clearance"][0])
        return {
            "pts": pts,
            "mid": det["mid"][0],
            "cum_dist": cum_dist,
            "cum_energy_mj": cum_energy,
            "v_water": det["v_seg"][0],
            "v_ground": det["v_ground"][0],
            "bed_z": det["bed_z"][0],
            "bed_clearance": det["bed_clearance"][0],
            "obs_clearance": det["obs_clearance"][0],
            "min_clearance": min_clearance,
            "objectives": F[0],
            "energy_mj": float(F[0, 0]),
            "time_min": float(F[0, 1]),
            "safety_risk": float(F[0, 2]),
            "smoothness": float(F[0, 3]),
            "path_length_m": float(cum_dist[-1]),
            "min_clearance_m": float(np.min(min_clearance)),
        }
