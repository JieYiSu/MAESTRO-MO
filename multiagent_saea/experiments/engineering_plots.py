"""水下机器人（AUV）工程优化顶刊论文配图与 3D 动态航行 GIF 生成模块。

产出 6 组 IEEE 顶刊风格配图（300 DPI PNG + 36 帧丝滑 GIF 动图）：
1. ``fig1_auv_path3d_overview.png`` — 4 面板三维海底地形/流场/暗礁/轨迹与平行坐标图；
2. ``fig2_auv_path3d_animation.gif`` — 3D 路径规划动态航行演进动图（带实时遥测曲线 HUD）；
3. ``fig3_auv_hullmdo_design.png`` — 4 面板 Myring 壳体 2D/3D 轮廓、耐压壁厚、CB/CG、阻力-载荷前沿与平行坐标；
4. ``fig4_runtime_comparison.png`` — 运行时间对比柱状图（含 DTLZ 10D/30D/50D 扩展性曲线联动）；
5. ``fig5_convergence_hv.png`` — 100 -> 600 FEs HV 收敛曲线（均值 ± 标准差阴影带）；
6. ``fig6_metrics_boxplot.png`` — HV 与 IGD+ 分布对比箱线图。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

from ..problems import make_engineering_problem
from ..problems.auv_hull_mdo import AUVHullMDOProblem
from ..problems.auv_path3d import AUVPath3DProblem

# IEEE 顶刊色盲友好高对比配色（Full 使用醒目绛红色加粗突出）
ALG_ORDER = ("RVMM", "DirHV-EGO", "EM-SAEA", "SAMOEA-TL2M", "LLM-SAEA", "Full")
ALG_COLORS = {
    "RVMM": "#64748B",
    "DirHV-EGO": "#0072B2",
    "EM-SAEA": "#E69F00",
    "SAMOEA-TL2M": "#009E73",
    "LLM-SAEA": "#8E44AD",
    "Full": "#C0392B",
}
ALG_LABELS = {
    "RVMM": "RVMM",
    "DirHV-EGO": "DirHV-EGO",
    "EM-SAEA": "EM-SAEA",
    "SAMOEA-TL2M": "SAMOEA-TL2M",
    "LLM-SAEA": "LLM-SAEA",
    "Full": "MAESTRO-MO",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _present_algorithms(records: list[dict[str, Any]]) -> list[str]:
    present = {str(r["variant"]) for r in records}
    return [a for a in ALG_ORDER if a in present]


def _pick_compromise_index(Y: np.ndarray) -> int:
    """在归一化目标空间选取最靠近理想点的折中解索引。"""

    if Y.shape[0] == 1:
        return 0
    lo = np.min(Y, axis=0)
    span = np.maximum(np.max(Y, axis=0) - lo, 1e-8)
    Yn = (Y - lo) / span
    return int(np.argmin(np.sum(Yn * Yn, axis=1)))


def _best_run_for_algorithm(records: list[dict[str, Any]], problem: str, alg: str) -> dict[str, Any] | None:
    sub = [r for r in records if r["problem"] == problem and r["variant"] == alg]
    if not sub:
        return None
    return max(sub, key=lambda r: float(r["hv"]))


def _plot_ellipsoid(ax, cx: float, cy: float, cz: float, rxy: float, rz: float, color: str = "#B03A2E", alpha: float = 0.28) -> None:
    u = np.linspace(0.0, 2.0 * np.pi, 18)
    v = np.linspace(0.0, np.pi, 12)
    xs = cx + rxy * np.outer(np.cos(u), np.sin(v))
    ys = cy + rxy * np.outer(np.sin(u), np.sin(v))
    zs = cz + rz * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(xs, ys, zs, color=color, alpha=alpha, linewidth=0, antialiased=True)


def _draw_path3d_scene(ax, prob: AUVPath3DProblem, elev: float = 26, azim: float = -52) -> None:
    """在 3D 轴上绘制海底山脉地形、暗礁障碍与起终点。"""

    gx = np.linspace(0.0, 1000.0, 42)
    gy = np.linspace(0.0, 1000.0, 42)
    GX, GY = np.meshgrid(gx, gy)
    GZ = prob.seabed_depth(GX, GY)
    ax.plot_surface(GX, GY, GZ, cmap="terrain_r", alpha=0.58, linewidth=0, antialiased=True, vmin=60, vmax=200)

    for obs in prob.obstacles:
        _plot_ellipsoid(ax, obs[0], obs[1], obs[2], obs[3], obs[4], color="#D35400", alpha=0.25)

    # 采样 3D 流场箭头（稀疏网格保持清晰）
    qx = np.linspace(120.0, 880.0, 6)
    qy = np.linspace(120.0, 880.0, 6)
    QX, QY = np.meshgrid(qx, qy)
    QZ = np.full_like(QX, 95.0)
    U, V, W, _ = prob.ocean_current(QX, QY, QZ)
    ax.quiver(QX, QY, QZ, U, V, W, length=75.0, normalize=False, color="#2980B9", alpha=0.45, linewidth=0.7, arrow_length_ratio=0.3)

    ax.scatter([prob.start[0]], [prob.start[1]], [prob.start[2]], color="#1E8449", s=70, marker="o", label="Start", depthshade=False)
    ax.scatter([prob.goal[0]], [prob.goal[1]], [prob.goal[2]], color="#111111", s=85, marker="*", label="Goal", depthshade=False)
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1000)
    ax.set_zlim(200, 0)  # z 向下为正：上方海面，下方海底
    ax.set_xlabel("X (m)", labelpad=4)
    ax.set_ylabel("Y (m)", labelpad=4)
    ax.set_zlabel("Depth Z (m)", labelpad=4)
    ax.view_init(elev=elev, azim=azim)


def _plot_parallel_coordinates(ax, records: list[dict[str, Any]], problem: str, obj_names: tuple[str, ...]) -> None:
    algs = _present_algorithms(records)
    all_y_list = []
    per_alg_y: dict[str, np.ndarray] = {}
    for alg in algs:
        rec = _best_run_for_algorithm(records, problem, alg)
        if rec is None:
            continue
        Y = np.asarray(rec["result_y"], dtype=np.float64)
        per_alg_y[alg] = Y
        all_y_list.append(Y)
    if not all_y_list:
        return
    stacked = np.vstack(all_y_list)
    lo = np.min(stacked, axis=0)
    span = np.maximum(np.max(stacked, axis=0) - lo, 1e-8)
    xs = np.arange(len(obj_names))
    for alg in algs:
        if alg not in per_alg_y:
            continue
        Yn = (per_alg_y[alg] - lo) / span
        lw = 1.6 if alg == "Full" else 0.75
        alpha = 0.72 if alg == "Full" else 0.25
        zorder = 5 if alg == "Full" else 2
        for idx, row in enumerate(Yn):
            ax.plot(
                xs,
                row,
                color=ALG_COLORS[alg],
                linewidth=lw,
                alpha=alpha,
                zorder=zorder,
                label=ALG_LABELS[alg] if idx == 0 else None,
            )
    ax.set_xticks(xs)
    ax.set_xticklabels(obj_names, rotation=12, ha="right")
    ax.set_ylabel("Normalized Objective (↓)")
    ax.set_ylim(-0.04, 1.05)
    ax.grid(axis="x", linestyle="--", alpha=0.4)


def plot_path3d_overview(records: list[dict[str, Any]], out_path: Path) -> None:
    """生成 4 面板 AUV-Path3D 顶刊静态总览图。"""

    prob: AUVPath3DProblem = make_engineering_problem("AUV-Path3D")
    full_rec = _best_run_for_algorithm(records, "AUV-Path3D", "Full")
    if full_rec is None:
        algs = _present_algorithms(records)
        full_rec = _best_run_for_algorithm(records, "AUV-Path3D", algs[0]) if algs else None
    if full_rec is None:
        return

    fx = np.asarray(full_rec["result_x"], dtype=np.float64)
    fy = np.asarray(full_rec["result_y"], dtype=np.float64)
    i_comp = _pick_compromise_index(fy)
    i_energy = int(np.argmin(fy[:, 0]))
    i_risk = int(np.argmin(fy[:, 2]))

    traj_comp = prob.decode_trajectory(fx[i_comp])
    traj_energy = prob.decode_trajectory(fx[i_energy])
    traj_risk = prob.decode_trajectory(fx[i_risk])

    # 选取代表对比算法（如 DirHV-EGO 与 SAMOEA-TL2M）
    rep_trajs: list[tuple[str, dict[str, Any]]] = []
    for rep_alg in ("DirHV-EGO", "SAMOEA-TL2M", "LLM-SAEA"):
        if rep_alg == full_rec["variant"]:
            continue
        r_rec = _best_run_for_algorithm(records, "AUV-Path3D", rep_alg)
        if r_rec is not None:
            rx = np.asarray(r_rec["result_x"], dtype=np.float64)
            ry = np.asarray(r_rec["result_y"], dtype=np.float64)
            rep_trajs.append((rep_alg, prob.decode_trajectory(rx[_pick_compromise_index(ry)])))
        if len(rep_trajs) >= 2:
            break

    fig = plt.figure(figsize=(13.5, 9.6), dpi=300)
    gs = GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.24)

    # (a) 3D 路径与流场/暗礁/海底地形
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    _draw_path3d_scene(ax3d, prob, elev=27, azim=-50)
    ax3d.plot(traj_comp["pts"][:, 0], traj_comp["pts"][:, 1], traj_comp["pts"][:, 2], color="#C0392B", lw=2.6, label=f"MAESTRO-MO Balanced (E={traj_comp['energy_mj']:.2f} MJ)")
    ax3d.plot(traj_energy["pts"][:, 0], traj_energy["pts"][:, 1], traj_energy["pts"][:, 2], color="#1F618D", lw=1.7, ls="--", label=f"MAESTRO-MO Min-Energy (E={traj_energy['energy_mj']:.2f} MJ)")
    ax3d.plot(traj_risk["pts"][:, 0], traj_risk["pts"][:, 1], traj_risk["pts"][:, 2], color="#27AE60", lw=1.7, ls="-.", label=f"MAESTRO-MO Min-Risk (R={traj_risk['safety_risk']:.2f})")
    for alg, tr in rep_trajs:
        ax3d.plot(tr["pts"][:, 0], tr["pts"][:, 1], tr["pts"][:, 2], color=ALG_COLORS[alg], lw=1.5, ls=":", alpha=0.9, label=f"{alg} Balanced")
    ax3d.set_title("(a) 3D Trajectory in Current & Seamount Field")
    ax3d.legend(loc="upper left", fontsize=7.6, framealpha=0.90)

    # (b) XY 俯视洋流速度场 + 暗礁投影 + 路径绕行
    ax_xy = fig.add_subplot(gs[0, 1])
    gx = np.linspace(0, 1000, 60)
    gy = np.linspace(0, 1000, 60)
    GX, GY = np.meshgrid(gx, gy)
    U, V, _, _ = prob.ocean_current(GX, GY, np.full_like(GX, 95.0))
    speed = np.sqrt(U * U + V * V)
    cf = ax_xy.contourf(GX, GY, speed, levels=16, cmap="PuBu", alpha=0.62)
    plt.colorbar(cf, ax=ax_xy, fraction=0.045, pad=0.02, label="Current Speed (m/s)")
    ax_xy.streamplot(gx, gy, U, V, color="#1B4F72", density=0.9, linewidth=0.55, arrowsize=0.8)
    for idx_o, obs in enumerate(prob.obstacles):
        circ = plt.Circle((obs[0], obs[1]), obs[3], color="#D35400", alpha=0.32, ec="#935116", lw=1.0, label="Reef / No-Go Zone" if idx_o == 0 else None)
        ax_xy.add_patch(circ)
    ax_xy.plot(traj_comp["pts"][:, 0], traj_comp["pts"][:, 1], color="#C0392B", lw=2.4, label="MAESTRO-MO Balanced")
    ax_xy.plot(traj_energy["pts"][:, 0], traj_energy["pts"][:, 1], color="#1F618D", lw=1.5, ls="--", label="MAESTRO-MO Min-Energy")
    ax_xy.plot(traj_risk["pts"][:, 0], traj_risk["pts"][:, 1], color="#27AE60", lw=1.5, ls="-.", label="MAESTRO-MO Min-Risk")
    for alg, tr in rep_trajs:
        ax_xy.plot(tr["pts"][:, 0], tr["pts"][:, 1], color=ALG_COLORS[alg], lw=1.4, ls=":", label=f"{alg}")
    ax_xy.scatter([prob.start[0]], [prob.start[1]], c="#1E8449", s=65, zorder=6, edgecolors="white", label="Start")
    ax_xy.scatter([prob.goal[0]], [prob.goal[1]], c="#111111", marker="*", s=95, zorder=6, label="Goal")
    ax_xy.set_xlim(0, 1000)
    ax_xy.set_ylim(0, 1000)
    ax_xy.set_xlabel("X (m)")
    ax_xy.set_ylabel("Y (m)")
    ax_xy.set_title("(b) Top-Down Ocean Current & Obstacle Avoidance")
    ax_xy.legend(loc="upper left", fontsize=7.4, framealpha=0.92, ncol=2)

    # (c) 沿程深度剖面与对水速度剖面
    ax_z = fig.add_subplot(gs[1, 0])
    s_mid = 0.5 * (traj_comp["cum_dist"][1:] + traj_comp["cum_dist"][:-1])
    ax_z.fill_between(s_mid, traj_comp["bed_z"], 200.0, color="#B7950B", alpha=0.25, label="Seabed Terrain")
    ax_z.plot(s_mid, traj_comp["bed_z"] - prob.min_seabed_clearance, color="#9A7D0A", ls="--", lw=1.0, label="Min Clearance Limit")
    ax_z.plot(traj_comp["cum_dist"], traj_comp["pts"][:, 2], color="#C0392B", lw=2.3, label="MAESTRO-MO Depth (m)")
    ax_z.axhline(prob.min_surface_depth, color="#2980B9", ls=":", lw=1.0, label="Surface Margin")
    ax_z.set_ylim(200, 0)
    ax_z.set_xlabel("Path Distance (m)")
    ax_z.set_ylabel("Depth Z (m)", color="#C0392B")
    ax_z.tick_params(axis="y", labelcolor="#C0392B")

    ax_v = ax_z.twinx()
    ax_v.spines["right"].set_visible(True)
    ax_v.plot(s_mid, traj_comp["v_water"], color="#2E86AB", lw=1.6, ls="-.", label="Water Speed (m/s)")
    ax_v.plot(s_mid, traj_comp["v_ground"], color="#16A085", lw=1.4, ls=":", label="Ground Speed (m/s)")
    ax_v.set_ylabel("Speed (m/s)", color="#2E86AB")
    ax_v.set_ylim(0.5, 3.8)
    ax_v.tick_params(axis="y", labelcolor="#2E86AB")
    lines1, labels1 = ax_z.get_legend_handles_labels()
    lines2, labels2 = ax_v.get_legend_handles_labels()
    ax_z.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=7.5, framealpha=0.90, ncol=2)
    ax_z.set_title("(c) Depth, Seabed Clearance & Speed Profile (MAESTRO-MO)")

    # (d) 4 目标归一化平行坐标图
    ax_pc = fig.add_subplot(gs[1, 1])
    _plot_parallel_coordinates(ax_pc, records, "AUV-Path3D", prob.objective_names)
    ax_pc.set_title("(d) Normalized 4-Objective Pareto Front Trade-offs")
    ax_pc.legend(loc="upper right", fontsize=7.6, framealpha=0.92, ncol=2)

    fig.suptitle("AUV-Path3D (D=30, M=4): Multi-Objective 3D Trajectory & Velocity Optimization", fontsize=12, fontweight="bold", y=0.97)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_path3d_animation(records: list[dict[str, Any]], out_path: Path, n_frames: int = 36, fps: int = 10) -> None:
    """生成 3D 路径规划动态演进双面板 GIF 动图（左：3D 旋转航行，右：实时物理遥测曲线）。"""

    prob: AUVPath3DProblem = make_engineering_problem("AUV-Path3D")
    full_rec = _best_run_for_algorithm(records, "AUV-Path3D", "Full")
    if full_rec is None:
        algs = _present_algorithms(records)
        full_rec = _best_run_for_algorithm(records, "AUV-Path3D", algs[0]) if algs else None
    if full_rec is None:
        return

    fx = np.asarray(full_rec["result_x"], dtype=np.float64)
    fy = np.asarray(full_rec["result_y"], dtype=np.float64)
    full_traj = prob.decode_trajectory(fx[_pick_compromise_index(fy)])

    comp_trajs: list[tuple[str, dict[str, Any]]] = []
    for rep_alg in ("DirHV-EGO", "SAMOEA-TL2M"):
        if rep_alg == full_rec["variant"]:
            continue
        r_rec = _best_run_for_algorithm(records, "AUV-Path3D", rep_alg)
        if r_rec is not None:
            rx = np.asarray(r_rec["result_x"], dtype=np.float64)
            ry = np.asarray(r_rec["result_y"], dtype=np.float64)
            comp_trajs.append((rep_alg, prob.decode_trajectory(rx[_pick_compromise_index(ry)])))

    n_pts = full_traj["pts"].shape[0]
    frame_indices = np.linspace(1, n_pts - 1, num=n_frames, dtype=int)
    max_dist = float(full_traj["cum_dist"][-1])

    fig = plt.figure(figsize=(12.0, 5.4), dpi=130)
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1.35, 1.0], hspace=0.45, wspace=0.22)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    _draw_path3d_scene(ax3d, prob, elev=26, azim=-60)
    ax3d.set_title("3D AUV Navigation in Eddy Currents & Reefs")

    # 预绘制淡色参考全轨迹与动态发光尾迹
    ax3d.plot(full_traj["pts"][:, 0], full_traj["pts"][:, 1], full_traj["pts"][:, 2], color="#C0392B", lw=0.9, alpha=0.20)
    (line_full,) = ax3d.plot([], [], [], color="#C0392B", lw=2.8, label="MAESTRO-MO")
    (dot_full,) = ax3d.plot([], [], [], marker="o", color="#E74C3C", markersize=8, markeredgecolor="white")

    comp_artists = []
    for alg, tr in comp_trajs:
        ax3d.plot(tr["pts"][:, 0], tr["pts"][:, 1], tr["pts"][:, 2], color=ALG_COLORS[alg], lw=0.7, alpha=0.16)
        (ln_c,) = ax3d.plot([], [], [], color=ALG_COLORS[alg], lw=1.7, ls="--", label=alg)
        (dt_c,) = ax3d.plot([], [], [], marker="s", color=ALG_COLORS[alg], markersize=5, markeredgecolor="white")
        comp_artists.append((tr, ln_c, dt_c))
    ax3d.legend(loc="upper left", fontsize=7.5, framealpha=0.88)

    hud_text = fig.text(0.02, 0.012, "", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CCCCCC", alpha=0.92))

    # 右侧 3 条实时遥测曲线
    s_pts = full_traj["cum_dist"]
    s_mid = 0.5 * (s_pts[1:] + s_pts[:-1])

    ax_e = fig.add_subplot(gs[0, 1])
    ax_e.set_xlim(0, max_dist * 1.02)
    ax_e.set_ylim(0, float(np.max(full_traj["cum_energy_mj"])) * 1.15 + 1e-4)
    ax_e.set_ylabel("Energy (MJ)")
    ax_e.set_title("Cumulative Propulsion Energy")
    ax_e.grid(alpha=0.3)
    (ln_e,) = ax_e.plot([], [], color="#C0392B", lw=2.0)

    ax_v = fig.add_subplot(gs[1, 1])
    ax_v.set_xlim(0, max_dist * 1.02)
    ax_v.set_ylim(0.5, 3.8)
    ax_v.set_ylabel("Speed (m/s)")
    ax_v.set_title("Water vs. Ground Speed")
    ax_v.grid(alpha=0.3)
    (ln_vw,) = ax_v.plot([], [], color="#2E86AB", lw=1.8, label="Water")
    (ln_vg,) = ax_v.plot([], [], color="#16A085", lw=1.6, ls="--", label="Ground")
    ax_v.legend(loc="upper right", fontsize=6.8)

    ax_c = fig.add_subplot(gs[2, 1])
    c_min = min(-5.0, float(np.min(full_traj["min_clearance"])) - 5.0)
    c_max = float(np.max(full_traj["min_clearance"])) * 1.15 + 5.0
    ax_c.set_xlim(0, max_dist * 1.02)
    ax_c.set_ylim(c_min, c_max)
    ax_c.axhline(0.0, color="#C0392B", ls=":", lw=1.0, label="Collision")
    ax_c.set_xlabel("Traveled Distance (m)")
    ax_c.set_ylabel("Clearance (m)")
    ax_c.set_title("Minimum Obstacle/Seabed Clearance")
    ax_c.grid(alpha=0.3)
    (ln_cl,) = ax_c.plot([], [], color="#27AE60", lw=1.9)

    def _update(f_num: int):
        k = int(frame_indices[f_num])
        pts = full_traj["pts"]
        line_full.set_data(pts[: k + 1, 0], pts[: k + 1, 1])
        line_full.set_3d_properties(pts[: k + 1, 2])
        dot_full.set_data([pts[k, 0]], [pts[k, 1]])
        dot_full.set_3d_properties([pts[k, 2]])

        for tr, ln_c, dt_c in comp_artists:
            kc = min(k, tr["pts"].shape[0] - 1)
            cp = tr["pts"]
            ln_c.set_data(cp[: kc + 1, 0], cp[: kc + 1, 1])
            ln_c.set_3d_properties(cp[: kc + 1, 2])
            dt_c.set_data([cp[kc, 0]], [cp[kc, 1]])
            dt_c.set_3d_properties([cp[kc, 2]])

        # 缓慢旋转 3D 视角增强空间层次感
        ax3d.view_init(elev=26, azim=-60 + 28.0 * (f_num / max(1, n_frames - 1)))

        km = max(1, min(k, s_mid.shape[0]))
        ln_e.set_data(s_pts[: k + 1], full_traj["cum_energy_mj"][: k + 1])
        ln_vw.set_data(s_mid[:km], full_traj["v_water"][:km])
        ln_vg.set_data(s_mid[:km], full_traj["v_ground"][:km])
        ln_cl.set_data(s_mid[:km], full_traj["min_clearance"][:km])

        prog_pct = 100.0 * f_num / max(1, n_frames - 1)
        cur_clr = float(full_traj["min_clearance"][km - 1])
        min_clr = float(np.min(full_traj["min_clearance"][:km]))
        hud_text.set_text(
            f"Progress: {prog_pct:5.1f}%  |  E={full_traj['cum_energy_mj'][k]:.2f}/{full_traj['energy_mj']:.2f} MJ  "
            f"|  V_g={full_traj['v_ground'][km - 1]:.2f} m/s  |  Cur Clr={cur_clr:.1f} m  |  Min Clr={min_clr:.1f} m"
        )
        return (line_full, dot_full, ln_e, ln_vw, ln_vg, ln_cl, hud_text)

    anim = animation.FuncAnimation(fig, _update, frames=n_frames, interval=int(1000 / fps), blit=False)
    anim.save(out_path, writer=animation.PillowWriter(fps=fps))
    # Export final (100%) frame as crisp JPEG cover image for multimedia preview
    _update(n_frames - 1)
    fig.savefig(out_path.with_suffix(".jpg"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_hullmdo_design(records: list[dict[str, Any]], out_path: Path) -> None:
    """生成 4 面板 Myring 壳体与推进结构四目标联合设计顶刊图。"""

    prob: AUVHullMDOProblem = make_engineering_problem("AUV-HullMDO")
    full_rec = _best_run_for_algorithm(records, "AUV-HullMDO", "Full")
    if full_rec is None:
        algs = _present_algorithms(records)
        full_rec = _best_run_for_algorithm(records, "AUV-HullMDO", algs[0]) if algs else None
    if full_rec is None:
        return

    fx = np.asarray(full_rec["result_x"], dtype=np.float64)
    fy = np.asarray(full_rec["result_y"], dtype=np.float64)
    i_drag = int(np.argmin(fy[:, 0]))
    i_pay = int(np.argmin(fy[:, 2]))
    i_comp = _pick_compromise_index(fy)

    d_drag = prob.decode_design(fx[i_drag])
    d_pay = prob.decode_design(fx[i_pay])
    d_comp = prob.decode_design(fx[i_comp])

    fig = plt.figure(figsize=(13.5, 10.4), dpi=300)
    gs = GridSpec(2, 2, figure=fig, hspace=0.58, wspace=0.24)

    # (a) 2D Myring 轴对称纵剖面（含耐压壳壁厚、桨盘与 CB/CG 标注）
    ax_p = fig.add_subplot(gs[0, 0])
    profiles = [
        ("Min-Drag", d_drag, "#2E86AB", "--", 1.6),
        ("Max-Payload", d_pay, "#009E73", "-.", 1.6),
        ("Balanced", d_comp, "#C0392B", "-", 2.3),
    ]
    for label, d_info, col, ls, lw in profiles:
        xg, rg = d_info["x_grid"], d_info["r_grid"]
        lbl = f"{label}: L={d_info['L']:.2f}m, d={d_info['params']['d']:.2f}m, D={d_info['drag_n']:.1f}N, Vp={d_info['payload_vol_m3']:.2f}m³"
        ax_p.plot(xg, rg, color=col, ls=ls, lw=lw, label=lbl)
        ax_p.plot(xg, -rg, color=col, ls=ls, lw=lw)

    # 填充均衡构型的 Ti-6Al-4V 耐压壳壁厚剖面
    xg, rg, ri = d_comp["x_grid"], d_comp["r_grid"], d_comp["r_inner"]
    ax_p.fill_between(xg, ri, rg, color="#C0392B", alpha=0.22, label=f"Ti-6Al-4V Shell (t={d_comp['params']['t_s']*1000:.1f} mm)")
    ax_p.fill_between(xg, -rg, -ri, color="#C0392B", alpha=0.22)
    # 尾桨桨盘与 CB/CG 标记
    r_prop = 0.5 * d_comp["params"]["r_p"] * d_comp["params"]["d"]
    ax_p.plot([d_comp["L"] + 0.05, d_comp["L"] + 0.05], [-r_prop, r_prop], color="#1A1A1A", lw=3.0, label="Propeller Disk")
    ax_p.scatter([d_comp["x_cb"]], [0.0], color="#2980B9", s=55, marker="o", zorder=6, label=f"CB ({d_comp['x_cb']:.2f}m)")
    ax_p.scatter([d_comp["x_cg"]], [0.0], color="#111111", s=60, marker="x", lw=2.0, zorder=6, label=f"CG ({d_comp['x_cg']:.2f}m)")
    ax_p.axhline(0.0, color="#777777", ls=":", lw=0.8)
    max_r = max(float(np.max(d_drag["r_grid"])), float(np.max(d_pay["r_grid"])), float(np.max(d_comp["r_grid"])))
    ax_p.set_ylim(-max_r * 1.45, max_r * 1.45)
    ax_p.set_xlim(-0.15, max(d_drag["L"], d_pay["L"], d_comp["L"]) + 0.35)
    ax_p.set_aspect("equal", adjustable="box")
    ax_p.set_xlabel("Axial Coordinate x (m)", labelpad=4)
    ax_p.set_ylabel("Hull Radius r (m)")
    ax_p.set_title("(a) Optimal Myring Hull Profiles, Shell & Trim (MAESTRO-MO)")
    ax_p.legend(loc="upper center", bbox_to_anchor=(0.5, -0.52), fontsize=7.0, framealpha=0.92, ncol=2)

    # (b) 3D 旋转体 Myring 壳体曲面（均衡折中构型）
    ax_3d = fig.add_subplot(gs[0, 1], projection="3d")
    phi = np.linspace(0.0, 2.0 * np.pi, 40)
    X3 = np.repeat(xg[:, None], phi.size, axis=1)
    Y3 = rg[:, None] * np.cos(phi[None, :])
    Z3 = rg[:, None] * np.sin(phi[None, :])
    ax_3d.plot_surface(X3, Y3, Z3, cmap="coolwarm", alpha=0.88, linewidth=0.15, edgecolor="#444444", antialiased=True)
    ax_3d.set_xlabel("x (m)", labelpad=6)
    ax_3d.set_ylabel("y (m)", labelpad=6)
    ax_3d.set_zlabel("z (m)", labelpad=6)
    r_lim = max(0.3, round(float(np.max(rg)) * 1.1, 2))
    ax_3d.set_yticks([-r_lim, 0.0, r_lim])
    ax_3d.set_zticks([-r_lim, 0.0, r_lim])
    ax_3d.set_box_aspect((d_comp["L"], 2.0 * d_comp["params"]["d"], 2.0 * d_comp["params"]["d"]))
    ax_3d.view_init(elev=18, azim=-38)
    ax_3d.set_title(
        f"(b) 3D Balanced Hull (L/d={d_comp['fineness']:.1f}, Sb={d_comp['sf_buckling']:.2f}, ηp={d_comp['eta_p']:.2f})"
    )

    # (c) 真实物理 Pareto 权衡：Drag (N) vs Payload Volume (m^3)
    ax_sc = fig.add_subplot(gs[1, 0])
    for alg in _present_algorithms(records):
        rec = _best_run_for_algorithm(records, "AUV-HullMDO", alg)
        if rec is None:
            continue
        ax_x = np.asarray(rec["result_x"], dtype=np.float64)
        drags = []
        vols = []
        for row in ax_x:
            di = prob.decode_design(row)
            drags.append(di["drag_n"])
            vols.append(di["payload_vol_m3"])
        sz = 55 if alg == "Full" else 28
        mk = "D" if alg == "Full" else "o"
        alpha = 0.92 if alg == "Full" else 0.58
        ax_sc.scatter(drags, vols, c=ALG_COLORS[alg], s=sz, marker=mk, alpha=alpha, edgecolors="white" if alg == "Full" else "none", lw=0.6, label=ALG_LABELS[alg], zorder=5 if alg == "Full" else 2)
    ax_sc.axhline(prob.payload_target, color="#555555", ls="--", lw=1.0, label=f"Target Payload ({prob.payload_target:.2f} m³)")
    ax_sc.set_xlabel("Hydrodynamic Drag (N) ↓")
    ax_sc.set_ylabel("Effective Payload Volume (m³) ↑")
    ax_sc.set_title("(c) Hydrodynamic Drag vs. Payload Volume Pareto Front")
    ax_sc.grid(alpha=0.3)
    ax_sc.legend(loc="lower right", fontsize=6.8, framealpha=0.90, ncol=2)

    # (d) 4 目标归一化平行坐标图
    ax_pc = fig.add_subplot(gs[1, 1])
    _plot_parallel_coordinates(ax_pc, records, "AUV-HullMDO", prob.objective_names)
    ax_pc.set_title("(d) Normalized 4-Objective MDO Trade-offs")
    ax_pc.legend(loc="upper right", fontsize=6.8, framealpha=0.90, ncol=2)

    fig.suptitle("AUV-HullMDO (D=10, M=4, 1000m Depth): Coupled Myring Hull, Structure & Propulsion Design", fontsize=12, fontweight="bold", y=0.97)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_runtime_comparison(df: pd.DataFrame, out_path: Path, dtlz_sota_csv: Path | None = None) -> None:
    """生成运行时间对比顶刊图（左：工程问题柱状图，右：可选 DTLZ 10D/30D/50D 扩展性曲线）。"""

    has_dtlz = dtlz_sota_csv is not None and dtlz_sota_csv.exists()
    fig, axes = plt.subplots(1, 2 if has_dtlz else 1, figsize=(12.2 if has_dtlz else 7.2, 4.6), dpi=300)
    ax_bar = axes[0] if has_dtlz else axes

    problems = [p for p in ("AUV-Path3D", "AUV-HullMDO") if p in set(df["problem"].astype(str).unique())]
    algs = [a for a in ALG_ORDER if a in set(df["variant"].astype(str).unique())]
    x = np.arange(len(problems))
    width = 0.80 / max(1, len(algs))

    for idx, alg in enumerate(algs):
        means = []
        stds = []
        for prob in problems:
            vals = df[(df["problem"] == prob) & (df["variant"] == alg)]["runtime_sec"].dropna().to_numpy(dtype=float)
            means.append(float(np.mean(vals)) if vals.size else 0.0)
            stds.append(float(np.std(vals, ddof=1 if vals.size > 1 else 0)) if vals.size else 0.0)
        offset = (idx - (len(algs) - 1) / 2.0) * width
        bars = ax_bar.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds if any(s > 0 for s in stds) else None,
            capsize=2.5,
            color=ALG_COLORS[alg],
            edgecolor="#1A1A1A" if alg == "Full" else "none",
            linewidth=1.0 if alg == "Full" else 0.0,
            label=ALG_LABELS[alg],
        )
        for b, m_val in zip(bars, means):
            ax_bar.text(b.get_x() + b.get_width() / 2.0, m_val + max(means) * 0.015, f"{m_val:.1f}s", ha="center", va="bottom", fontsize=6.5, rotation=45)

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([f"{p}\n(D=30)" if p == "AUV-Path3D" else f"{p}\n(D=10)" for p in problems])
    ax_bar.set_ylabel("Mean Wall-Clock Time per 600-FE Run (s)")
    ax_bar.set_title("(a) Runtime Comparison on AUV Engineering Problems")
    ax_bar.set_ylim(0.0, max(1.0, float(ax_bar.get_ylim()[1])) * 1.24)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(loc="upper center", ncol=3, fontsize=6.5, framealpha=0.92)

    if has_dtlz and dtlz_sota_csv is not None:
        ax_d = axes[1]
        dtlz_df = pd.read_csv(dtlz_sota_csv)
        dtlz_rt = dtlz_df[dtlz_df["runtime_sec"].notna()]
        dims = sorted(dtlz_rt["n_var"].astype(int).unique().tolist())
        for alg in ALG_ORDER:
            sub = dtlz_rt[dtlz_rt["variant"] == alg]
            if sub.empty:
                continue
            ys = [float(sub[sub["n_var"] == d]["runtime_sec"].mean()) for d in dims]
            ax_d.plot(dims, ys, marker="o", lw=2.0, color=ALG_COLORS[alg], label=ALG_LABELS[alg])
        ax_d.set_xticks(dims)
        ax_d.set_xticklabels([f"{d}D" for d in dims])
        ax_d.set_ylabel("Mean Wall-Clock Time (s)")
        ax_d.set_xlabel("Decision Dimension")
        ax_d.set_title("(b) SOTA Runtime Scaling on DTLZ1–DTLZ7")
        ax_d.set_ylim(0.0, max(1.0, float(ax_d.get_ylim()[1])) * 1.26)
        ax_d.grid(True, linestyle="--", alpha=0.35)
        ax_d.legend(loc="upper center", ncol=3, fontsize=6.5, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_hv_convergence(records: list[dict[str, Any]], out_path: Path) -> None:
    """生成 100 -> 600 FEs 精确 HV 收敛曲线图（均值 ± 标准差阴影）。"""

    problems = [p for p in ("AUV-Path3D", "AUV-HullMDO") if p in {r["problem"] for r in records}]
    if not problems:
        return
    algs = _present_algorithms(records)
    fig, axes = plt.subplots(1, len(problems), figsize=(6.2 * len(problems), 4.4), dpi=300)
    if len(problems) == 1:
        axes = [axes]

    for ax, prob_name in zip(axes, problems):
        for alg in algs:
            sub = [r for r in records if r["problem"] == prob_name and r["variant"] == alg and r.get("hv_history")]
            if not sub:
                continue
            checkpoints = sorted({int(k) for r in sub for k in r["hv_history"].keys()})
            mat = np.array([[float(r["hv_history"].get(str(fe), r["hv_history"].get(fe, np.nan))) for fe in checkpoints] for r in sub], dtype=float)
            mean = np.nanmean(mat, axis=0)
            std = np.nanstd(mat, axis=0, ddof=1 if mat.shape[0] > 1 else 0)
            lw = 2.6 if alg == "Full" else 1.5
            ls = "-" if alg == "Full" else "--"
            ax.plot(checkpoints, mean, color=ALG_COLORS[alg], lw=lw, ls=ls, marker="o" if alg == "Full" else None, markersize=4, label=ALG_LABELS[alg])
            if mat.shape[0] > 1:
                ax.fill_between(checkpoints, mean - std, mean + std, color=ALG_COLORS[alg], alpha=0.14 if alg == "Full" else 0.08)
        ax.set_xlabel("True Function Evaluations (FEs)")
        ax.set_ylabel("Normalized Hypervolume (HV ↑)")
        ax.set_title(f"{prob_name} Convergence Profile")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=7.0, framealpha=0.90)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_boxplot(df: pd.DataFrame, out_path: Path) -> None:
    """生成 2x2 面板 HV & IGD+ 分布箱线图。"""

    problems = [p for p in ("AUV-Path3D", "AUV-HullMDO") if p in set(df["problem"].astype(str).unique())]
    algs = [a for a in ALG_ORDER if a in set(df["variant"].astype(str).unique())]
    if not problems or not algs:
        return
    fig, axes = plt.subplots(2, len(problems), figsize=(6.2 * len(problems), 7.6), dpi=300)
    if len(problems) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col_i, prob_name in enumerate(problems):
        for row_i, (metric, ylabel) in enumerate((("hv", "Normalized HV (↑)"), ("igd_plus", "IGD+ (↓)"))):
            ax = axes[row_i, col_i]
            data = [df[(df["problem"] == prob_name) & (df["variant"] == a)][metric].to_numpy(dtype=float) for a in algs]
            bp = ax.boxplot(data, patch_artist=True, showmeans=True, meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 5})
            for patch, alg in zip(bp["boxes"], algs):
                patch.set_facecolor(ALG_COLORS[alg])
                patch.set_alpha(0.75 if alg == "Full" else 0.55)
            for idx, (vals, alg) in enumerate(zip(data, algs), start=1):
                jitter = np.linspace(-0.08, 0.08, vals.size) if vals.size > 1 else np.array([0.0])
                ax.scatter(np.full(vals.size, idx) + jitter, vals, color=ALG_COLORS[alg], s=14, alpha=0.65, zorder=3)
            ax.set_xticks(range(1, len(algs) + 1))
            ax.set_xticklabels([a if a != "Full" else "MAESTRO-MO" for a in algs], rotation=18, ha="right")
            ax.set_ylabel(ylabel)
            metric_title = "HV" if metric == "hv" else "IGD⁺"
            ax.set_title(f"{prob_name} — {metric_title}")
            ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_engineering_figures(
    records: list[dict[str, Any]],
    df: pd.DataFrame,
    output_dir: Path,
    *,
    include_gif: bool = True,
    dtlz_sota_csv: Path | None = None,
) -> list[Path]:
    """统一生成全部 6 组顶刊论文配图与 3D 动图。"""

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    p1 = fig_dir / "fig1_auv_path3d_overview.png"
    plot_path3d_overview(records, p1)
    if p1.exists():
        generated.append(p1)

    if include_gif:
        p2 = fig_dir / "fig2_auv_path3d_animation.gif"
        plot_path3d_animation(records, p2, n_frames=36, fps=10)
        if p2.exists():
            generated.append(p2)

    p3 = fig_dir / "fig3_auv_hullmdo_design.png"
    plot_hullmdo_design(records, p3)
    if p3.exists():
        generated.append(p3)

    p4 = fig_dir / "fig4_runtime_comparison.png"
    if dtlz_sota_csv is None:
        candidate = Path("outputs/sota_comparison_v45_lhs100_m4_r25/raw_results.csv")
        dtlz_sota_csv = candidate if candidate.exists() else None
    plot_runtime_comparison(df, p4, dtlz_sota_csv=dtlz_sota_csv)
    if p4.exists():
        generated.append(p4)

    p5 = fig_dir / "fig5_convergence_hv.png"
    plot_hv_convergence(records, p5)
    if p5.exists():
        generated.append(p5)

    p6 = fig_dir / "fig6_metrics_boxplot.png"
    plot_metrics_boxplot(df, p6)
    if p6.exists():
        generated.append(p6)

    return generated
