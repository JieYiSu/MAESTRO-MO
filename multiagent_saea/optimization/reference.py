"""参考方向环境选择与基于当前真实前沿的父代配对。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
import torch
from evox.operators.selection import tournament_selection_multifit


@lru_cache(maxsize=64)
def _das_dennis_grid_cpu(n_objs: int, target_size: int) -> torch.Tensor:
    """在 CPU 上生成并缓存对称无偏的 Das-Dennis 单纯形参考方向（修复末维双重除法 Bug）。"""

    divisions = 1
    while math.comb(divisions + n_objs - 1, n_objs - 1) < target_size:
        divisions += 1
    vectors: list[list[float]] = []

    def visit(prefix: list[int], remaining: int, slots: int) -> None:
        if slots == 1:
            vectors.append([float(item) for item in (*prefix, remaining)])
            return
        for value in range(remaining + 1):
            visit(prefix + [value], remaining - value, slots - 1)

    visit([], divisions, n_objs)
    grid = torch.tensor(vectors, dtype=torch.float64) / float(divisions)
    return grid.clamp_min(1e-6)


def _das_dennis_reference_vectors(
    n_objs: int,
    target_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """返回指定设备与精度的 Das-Dennis 参考向量集合。"""

    grid = _das_dennis_grid_cpu(int(n_objs), max(1, int(target_size)))
    return grid.to(device=device, dtype=dtype)


def _pareto_fronts(fitness: torch.Tensor) -> list[list[int]]:
    """返回最小化目标下的非支配分层索引列表。"""

    # 后续选择需要 Python 索引。一次取回小种群，避免每层都触发设备同步。
    values = fitness.detach().cpu()
    if values.dtype == torch.bfloat16:
        values = values.float()
    finite = np.nan_to_num(values.numpy(), nan=np.inf, posinf=np.inf, neginf=-np.inf)
    dominates = (
        (finite[:, None, :] <= finite[None, :, :]).all(axis=2)
        & (finite[:, None, :] < finite[None, :, :]).any(axis=2)
    )
    incoming = dominates.sum(axis=0)
    fronts: list[list[int]] = []
    while True:
        front = np.flatnonzero(incoming == 0)
        if not front.size:
            break
        fronts.append(front.tolist())
        incoming[front] = -1
        incoming -= dominates[front].sum(axis=0)
    return fronts


def _front_normalization_scale(
    shifted: torch.Tensor,
    fronts: list[list[int]],
    pop_size: int,
) -> torch.Tensor:
    """基于非支配前沿与 ASF 极值点估计鲁棒目标尺度，防止 DTLZ1/3 离群劣解压缩前沿。"""

    n_objs = int(shifted.shape[1])
    active_indices: list[int] = []
    for front in fronts:
        active_indices.extend(front)
        if len(active_indices) >= max(pop_size, n_objs * 2):
            break
    front0 = shifted[fronts[0]] if fronts and fronts[0] else shifted
    pool = shifted[active_indices] if active_indices else shifted

    # 用 Achievement Scalarizing Function (ASF) 在首层/活跃前沿寻找各目标轴极值点
    extreme_max = front0.amax(dim=0)
    if front0.shape[0] >= n_objs:
        eye_weights = torch.full(
            (n_objs, n_objs),
            1e-4,
            device=shifted.device,
            dtype=shifted.dtype,
        )
        eye_weights.fill_diagonal_(1.0)
        # shape: (n_objs, N_front0, n_objs) -> max over objectives -> argmin over candidates
        asf = (front0.unsqueeze(0) / eye_weights.unsqueeze(1)).amax(dim=2)
        extreme_idx = asf.argmin(dim=1)
        asf_nadir = front0[extreme_idx].amax(dim=0)
        scale = torch.maximum(extreme_max, asf_nadir)
    else:
        scale = pool.quantile(0.90, dim=0) if pool.shape[0] > 4 else pool.amax(dim=0)

    # 若某个目标在首层完全退化为 0，回退到活跃池跨度避免除零放大噪声
    fallback_scale = pool.amax(dim=0).clamp_min(1e-6)
    scale = torch.where(scale > 1e-6, scale, fallback_scale)
    return scale.clamp_min(1e-6)


def detect_front_components(
    normalized_front: torch.Tensor,
) -> tuple[torch.Tensor, float, int]:
    """基于 Prim 最小生成树（MST）检测归一化前沿的连通岛屿与不连续断层强度。

    返回 ``(component_labels, discontinuity_score, n_components)``：
    - ``component_labels``: ``(N,)`` long 张量，表示每个首层前沿解所属岛屿编号；
    - ``discontinuity_score``: ``[0, 1]``，值越大表示存在越明显的分块断层（如 DTLZ7）；
    - ``n_components``: 断层切分后的连通岛屿数量。
    """

    n = int(normalized_front.shape[0]) if normalized_front.ndim == 2 else 0
    device = normalized_front.device
    if n == 0:
        return torch.empty(0, dtype=torch.long, device=device), 0.0, 0
    if n < 6:
        return torch.zeros(n, dtype=torch.long, device=device), 0.0, 1

    pts = normalized_front.detach().to(device="cpu", dtype=torch.float64).numpy()
    if not np.all(np.isfinite(pts)):
        return torch.zeros(n, dtype=torch.long, device=device), 0.0, 1

    # 确定性 O(N^2) Prim MST
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    in_tree = np.zeros(n, dtype=bool)
    min_dist = np.full(n, np.inf, dtype=np.float64)
    parent = np.full(n, -1, dtype=np.int64)
    min_dist[0] = 0.0
    edges: list[tuple[int, int, float]] = []

    for _ in range(n):
        masked = np.where(in_tree, np.inf, min_dist)
        u = int(np.argmin(masked))
        in_tree[u] = True
        if parent[u] >= 0:
            edges.append((int(parent[u]), u, float(dist[parent[u], u])))
        row = dist[u]
        better = (~in_tree) & (row < min_dist)
        min_dist[better] = row[better]
        parent[better] = u

    if not edges:
        return torch.zeros(n, dtype=torch.long, device=device), 0.0, 1

    weights = np.array([e[2] for e in edges], dtype=np.float64)
    # 4D 随机连续前沿中 MST 尾部边会有自然波动，使用 50% 中位数作为基准并用多桥接边共同确认断层
    base_edge = max(1e-6, float(np.median(weights)))
    max_edge = float(np.max(weights))
    gap_ratio = max_edge / base_edge
    if weights.size >= 10:
        top3_ratio = float(np.mean(np.sort(weights)[-3:])) / base_edge
    else:
        top3_ratio = gap_ratio
    disc_score = max(
        0.0,
        min(
            1.0,
            0.55 * (gap_ratio - 2.35) / 2.2 + 0.45 * (top3_ratio - 2.00) / 1.8,
        ),
    )
    # 4D 随机连续前沿中 MST 尾部单个离群点会拉高 max_edge，使用多桥接边（top3_ratio）联合门控避免误切分
    gap_thresh = (
        max(0.16, 2.35 * base_edge)
        if (gap_ratio >= 2.60 and top3_ratio >= 2.25)
        else np.inf
    )

    # 并查集切断大于 gap_thresh 的断层长边，提取连通岛屿
    uf = list(range(n))

    def find(a: int) -> int:
        while uf[a] != a:
            uf[a] = uf[uf[a]]
            a = uf[a]
        return a

    for u, v, w in edges:
        if w <= gap_thresh:
            ru, rv = find(u), find(v)
            if ru != rv:
                uf[rv] = ru

    remap: dict[int, int] = {}
    labels_np = np.empty(n, dtype=np.int64)
    for i in range(n):
        r = find(i)
        if r not in remap:
            remap[r] = len(remap)
        labels_np[i] = remap[r]

    labels = torch.as_tensor(labels_np, dtype=torch.long, device=device)
    return labels, float(disc_score), len(remap)


def _adapt_reference_manifold(
    base_reference: torch.Tensor,
    normalized_front: torch.Tensor,
    reference_bias: float,
    selection_strategy: str = "active_manifold",
) -> torch.Tensor:
    """基于经验非支配前沿的 SVD 退化度与 MST 连通岛屿断层检测，自适应重构空闲参考方向。"""

    bias = max(0.0, min(1.0, float(reference_bias)))
    if bias <= 1e-6 or normalized_front.shape[0] < 4:
        return base_reference

    reference = base_reference.clone()
    n_refs, n_objs = int(reference.shape[0]), int(reference.shape[1])

    # 将首层非支配解投影到目标单纯形并检测流形本征维数退化度
    front_positive = normalized_front.clamp_min(1e-6)
    front_dirs = front_positive / front_positive.sum(dim=1, keepdim=True).clamp_min(1e-8)

    # 检测目标轴饥饿坍缩（区分 DTLZ4 早期偏置与 DTLZ5/6 真实低维退化流形）
    axis_starved = False
    if front_dirs.shape[0] >= 8:
        axis_q75 = torch.quantile(front_dirs, 0.75, dim=0)
        axis_starved = bool(float(axis_q75.amin().item()) < 0.04)

    degeneracy = 0.0
    if not axis_starved and front_dirs.shape[0] >= max(12, n_objs * 3) and n_objs >= 3:
        centered = (front_dirs - front_dirs.mean(dim=0, keepdim=True)).to(torch.float64)
        svals = torch.linalg.svdvals(centered)
        if svals.numel() >= n_objs - 1 and float(svals[0].item()) > 1e-6:
            tail_ratio = float((svals[n_objs - 2] / svals[0]).item())
            degeneracy = max(0.0, min(1.0, (0.20 - tail_ratio) / 0.15))

    # P1: 检测满维不连续分块前沿（如 DTLZ7），将“空海死射线”定向重定位至稀疏岛屿
    comp_labels, disc_score, n_components = (
        detect_front_components(normalized_front)
        if (selection_strategy != "asf_nsga3" and normalized_front.shape[0] >= 6)
        else (torch.zeros(normalized_front.shape[0], dtype=torch.long, device=reference.device), 0.0, 1)
    )
    discontinuous_mode = (
        selection_strategy != "asf_nsga3"
        and n_components >= 2
        and disc_score >= 0.25
    )

    if selection_strategy == "asf_nsga3" or (degeneracy <= 0.12 and not discontinuous_mode):
        # 光滑满维前沿（如 DTLZ1/2/3/4）：完整保留单纯形边界与内部射线
        if degeneracy <= 0.05:
            return reference
        spread = normalized_front.std(dim=0, unbiased=False)
        mean_spread = spread.mean().clamp_min(1e-8)
        inv_spread = (mean_spread / spread.clamp_min(0.35 * mean_spread)).clamp(0.80, 1.25)
        eff_bias = 0.15 * bias * degeneracy
        direction_scale = (1.0 - eff_bias) + eff_bias * inv_spread
        reference = reference * direction_scale.unsqueeze(0)
        return (reference / reference.sum(dim=1, keepdim=True).clamp_min(1e-8)).clamp_min(1e-6)

    ref_unit = reference / torch.linalg.vector_norm(reference, dim=1, keepdim=True).clamp_min(1e-12)
    proj = (normalized_front @ ref_unit.transpose(0, 1)).clamp_min(0.0)
    perp = torch.linalg.vector_norm(
        normalized_front[:, None, :] - proj[:, :, None] * ref_unit[None, :, :],
        dim=2,
    )
    assoc = perp.argmin(dim=1)
    active_mask = torch.zeros(n_refs, dtype=torch.bool, device=reference.device)
    active_mask[assoc] = True

    if discontinuous_mode and degeneracy <= 0.12:
        # 严格保护极端顶点射线与所有已激活射线，仅迁移落入“空海”的死射线
        min_ref_perp = perp.amin(dim=0)
        med_ref_perp = float(torch.median(min_ref_perp).item())
        dead_mask = (~active_mask) & (min_ref_perp > max(0.10, 1.40 * med_ref_perp))
        vertex_protect = reference.amax(dim=1) >= 0.92
        relocatable = torch.nonzero(dead_mask & (~vertex_protect), as_tuple=False).flatten()
        effective_bias = min(0.48, bias * (0.55 + 0.45 * disc_score))
        if relocatable.numel() > 0 and effective_bias > 0.05:
            relocate_count = min(
                int(relocatable.numel()),
                max(1, int(round(float(relocatable.numel()) * effective_bias))),
            )
            # 统计各岛屿点数与已分配射线数，按反密度优先给稀疏岛屿补射线
            comp_counts = torch.bincount(comp_labels, minlength=n_components).to(dtype=torch.float64)
            covered_dirs = reference[active_mask | vertex_protect]
            landmarks: list[torch.Tensor] = []
            # 先按稀疏岛屿轮询选取最远未覆盖地标
            comp_order = torch.argsort(comp_counts).tolist()
            for step_i in range(relocate_count):
                cid = comp_order[step_i % len(comp_order)]
                c_idx = torch.nonzero(comp_labels == cid, as_tuple=False).flatten()
                if c_idx.numel() == 0:
                    continue
                c_dirs = front_dirs[c_idx]
                dists = torch.cdist(c_dirs, covered_dirs).amin(dim=1)
                pick_local = int(dists.argmax().item())
                chosen_dir = c_dirs[pick_local]
                landmarks.append(chosen_dir)
                covered_dirs = torch.cat((covered_dirs, chosen_dir.unsqueeze(0)), dim=0)
            if landmarks:
                landmark_tensor = torch.stack(landmarks, dim=0)
                target_slots = relocatable[: landmark_tensor.shape[0]]
                interp = 0.55 + 0.35 * effective_bias
                adapted = (1.0 - interp) * reference[target_slots] + interp * landmark_tensor
                adapted = adapted / adapted.sum(dim=1, keepdim=True).clamp_min(1e-8)
                reference[target_slots] = adapted.clamp_min(1e-6)
        return (reference / reference.sum(dim=1, keepdim=True).clamp_min(1e-8)).clamp_min(1e-6)

    # 低维退化流形模式（如 DTLZ5/6）
    if degeneracy >= 0.55:
        protected_mask = reference.amax(dim=1) >= 0.98
    else:
        protected_mask = reference.amin(dim=1) <= 1e-4

    relocatable = torch.nonzero(~active_mask & ~protected_mask, as_tuple=False).flatten()
    effective_bias = min(0.55, bias * degeneracy)

    if relocatable.numel() > 0 and front_dirs.shape[0] >= 2 and effective_bias > 0.05:
        relocate_count = min(
            int(relocatable.numel()),
            max(1, int(round(float(relocatable.numel()) * effective_bias))),
        )
        active_dirs = reference[active_mask | protected_mask]
        landmarks = []
        covered = active_dirs
        for _ in range(min(relocate_count, int(front_dirs.shape[0]))):
            dists = torch.cdist(front_dirs, covered).amin(dim=1)
            farthest_idx = int(dists.argmax().item())
            chosen_dir = front_dirs[farthest_idx]
            landmarks.append(chosen_dir)
            covered = torch.cat((covered, chosen_dir.unsqueeze(0)), dim=0)

        if landmarks:
            landmark_tensor = torch.stack(landmarks, dim=0)
            if landmark_tensor.shape[0] < relocate_count:
                repeats = (relocate_count + landmark_tensor.shape[0] - 1) // landmark_tensor.shape[0]
                landmark_tensor = landmark_tensor.repeat((repeats, 1))[:relocate_count]
            target_slots = relocatable[:relocate_count]
            interp = 0.40 + 0.50 * effective_bias
            adapted = (1.0 - interp) * reference[target_slots] + interp * landmark_tensor
            adapted = adapted / adapted.sum(dim=1, keepdim=True).clamp_min(1e-8)
            reference[target_slots] = adapted.clamp_min(1e-6)

    return (reference / reference.sum(dim=1, keepdim=True).clamp_min(1e-8)).clamp_min(1e-6)


def nsga3_environmental_selection(
    population: torch.Tensor,
    fitness: torch.Tensor,
    pop_size: int,
    reference_bias: float = 0.0,
    selection_strategy: str = "active_manifold",
    niche_penalty: float = 3.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """使用精确法向距离、ASF 前沿归一化与可选流形自适应的 NSGA-III 环境选择。"""

    if population.shape[0] <= pop_size:
        return (
            population,
            fitness,
            torch.zeros(population.shape[0], device=population.device),
            torch.ones(population.shape[0], device=population.device),
        )
    fronts = _pareto_fronts(fitness)
    finite = torch.nan_to_num(fitness, nan=1e12, posinf=1e12, neginf=-1e12)
    ideal = finite.amin(dim=0)
    shifted = (finite - ideal).clamp_min(0.0)
    scale = _front_normalization_scale(shifted, fronts, pop_size)
    normalized = shifted / scale

    base_reference = _das_dennis_reference_vectors(
        int(fitness.shape[1]),
        pop_size,
        fitness.device,
        fitness.dtype,
    )
    front0_norm = normalized[fronts[0]] if fronts and fronts[0] else normalized
    reference = _adapt_reference_manifold(
        base_reference,
        front0_norm,
        reference_bias=reference_bias,
        selection_strategy=selection_strategy,
    )

    ref_unit = reference / torch.linalg.vector_norm(reference, dim=1, keepdim=True).clamp_min(1e-12)
    # 计算每个个体到所有参考射线的投影长度 d1 与精确欧氏垂直距离 d2
    d1_matrix = (normalized @ ref_unit.transpose(0, 1)).clamp_min(0.0)
    perp_vec = normalized[:, None, :] - d1_matrix[:, :, None] * ref_unit[None, :, :]
    d2_matrix = torch.linalg.vector_norm(perp_vec, dim=2)

    association = torch.argmin(d2_matrix, dim=1)
    perpendicular = d2_matrix.gather(1, association[:, None]).squeeze(1)
    proj_d1 = d1_matrix.gather(1, association[:, None]).squeeze(1)
    theta = max(0.5, min(10.0, float(niche_penalty)))
    pbi_score = proj_d1 + theta * perpendicular

    selected: list[int] = []
    rank = torch.full((fitness.shape[0],), torch.inf, device=fitness.device, dtype=fitness.dtype)
    distance_score = torch.zeros((fitness.shape[0],), device=fitness.device, dtype=fitness.dtype)
    assoc_list = association.detach().cpu().tolist()
    perp_list = perpendicular.detach().cpu().tolist()
    d1_list = proj_d1.detach().cpu().tolist()
    pbi_list = pbi_score.detach().cpu().tolist()
    niche_counts = [0] * int(reference.shape[0])
    split_front: list[int] = []
    split_rank = 0
    for front_rank, front in enumerate(fronts):
        if len(selected) + len(front) <= pop_size:
            selected.extend(front)
            rank[front] = float(front_rank)
            distance_score[front] = 1.0 / (perpendicular[front] + 1e-4)
            for index in front:
                niche_counts[assoc_list[index]] += 1
        else:
            split_front = front
            split_rank = front_rank
            break

    remaining = pop_size - len(selected)
    candidates = set(split_front)
    while remaining > 0 and candidates:
        available_refs = sorted({assoc_list[index] for index in candidates})
        ref = min(available_refs, key=lambda item: (niche_counts[item], item))
        ref_candidates = [index for index in candidates if assoc_list[index] == ref]
        if niche_counts[ref] == 0:
            chosen = min(
                ref_candidates,
                key=lambda index: perp_list[index] + 0.05 * d1_list[index],
            )
        else:
            chosen = min(
                ref_candidates,
                key=lambda index: pbi_list[index],
            )
        selected.append(chosen)
        candidates.remove(chosen)
        rank[chosen] = float(split_rank)
        distance_score[chosen] = 1.0 / (perp_list[chosen] + 1e-4)
        niche_counts[ref] += 1
        remaining -= 1

    if remaining > 0 and candidates:
        fallback = sorted(candidates, key=lambda index: pbi_list[index])
        picked = fallback[:remaining]
        selected.extend(picked)
        rank[picked] = float(split_rank)
        distance_score[picked] = 1.0 / (perpendicular[picked] + 1e-4)

    indices = torch.tensor(selected[:pop_size], device=population.device, dtype=torch.long)
    return population[indices], fitness[indices], rank[indices], distance_score[indices]


@dataclass(frozen=True)
class _PopulationGeometry:
    # 缓存只依赖当前真实种群，策略改变后仍需重新关联参考方向。
    source: torch.Tensor
    version: int | None
    indices: torch.Tensor
    finite: torch.Tensor
    fronts: list[list[int]]
    normalized: torch.Tensor
    axis_starved: bool
    component_labels: torch.Tensor | None = None
    discontinuity_score: float = 0.0
    n_components: int = 1


class ReferenceMating:
    """共用真实前沿的几何信息，不跨种群缓存策略相关的分配结果。"""

    def _population_geometry(self) -> _PopulationGeometry:
        """同一真实种群只分层一次，替换、原地更新和回滚都会使缓存失效。"""

        fit = self.fit
        cached = self._geometry
        version = None if fit.is_inference() else fit._version
        if cached is not None and cached.source is fit and version is not None and cached.version == version:
            return cached

        indices = torch.where(torch.isfinite(fit).all(dim=1))[0]
        finite = fit.detach()[indices]
        fronts = _pareto_fronts(finite)
        normalized = finite
        starved = False
        comp_labels: torch.Tensor | None = None
        disc_score = 0.0
        n_comp = 1
        if fronts:
            shifted = finite - finite.amin(dim=0)
            normalized = shifted / _front_normalization_scale(shifted, fronts, self.pop_size)
            if finite.shape[0] >= 8 and len(fronts[0]) >= 6 and self.n_objs >= 2:
                positive = normalized[fronts[0]].clamp_min(1e-6)
                directions = positive / positive.sum(dim=1, keepdim=True)
                starved = bool(torch.quantile(directions, 0.75, dim=0).amin() < 0.04)
                comp_labels, disc_score, n_comp = detect_front_components(normalized[fronts[0]])
        self._geometry = _PopulationGeometry(
            fit, version, indices, finite, fronts, normalized, starved,
            component_labels=comp_labels,
            discontinuity_score=float(disc_score),
            n_components=int(n_comp),
        )
        return self._geometry

    def _is_objective_axis_starved(self) -> bool:
        return self._population_geometry().axis_starved

    def _reference_guided_parent_indices(
        self, pool_size: int, *, trend_available: bool = False
    ) -> torch.Tensor | None:
        """稀疏方向锦标赛（支持不连续前沿稀疏岛屿优先与岛内交配保护）。"""

        if self.selection_mode != "adaptive_nsga3" or pool_size < 4:
            return None
        geometry = self._population_geometry()
        normalized, fronts = geometry.normalized, geometry.fronts
        pop_n = int(normalized.shape[0])
        discontinuous = geometry.n_components >= 2 and geometry.discontinuity_score >= 0.25
        if pop_n < 4 or not (geometry.axis_starved or trend_available or discontinuous):
            return None
        valid = geometry.indices
        reference = _das_dennis_reference_vectors(
            self.n_objs,
            max(self.pop_size, 16),
            self.pop.device,
            self.pop.dtype,
        )
        front0 = normalized[fronts[0]]
        reference = _adapt_reference_manifold(
            reference,
            front0,
            reference_bias=float(self.policy_state.reference_bias),
            selection_strategy=str(self.policy_state.selection_strategy),
        )
        ref_unit = reference / torch.linalg.vector_norm(reference, dim=1, keepdim=True).clamp_min(1e-12)
        projection = (normalized @ ref_unit.transpose(0, 1)).clamp_min(0.0)
        perpendicular = torch.linalg.vector_norm(
            normalized[:, None, :] - projection[:, :, None] * ref_unit[None, :, :],
            dim=2,
        )
        association = perpendicular.argmin(dim=1)
        counts = torch.bincount(association, minlength=int(reference.shape[0]))
        if int((counts > 0).sum().item()) < 2:
            return None

        chosen_perpendicular = perpendicular.gather(1, association[:, None]).squeeze(1)
        chosen_projection = projection.gather(1, association[:, None]).squeeze(1)
        theta = max(0.5, min(10.0, float(self.policy_state.niche_penalty)))
        pbi = chosen_projection + theta * chosen_perpendicular
        pbi_span = (pbi.amax() - pbi.amin()).clamp_min(1e-6)
        pbi_norm = (pbi - pbi.amin()) / pbi_span

        ranks = [0] * pop_n
        for rank_idx, front in enumerate(fronts):
            for index in front:
                ranks[index] = rank_idx
        front_rank = torch.tensor(ranks, device=self.pop.device, dtype=normalized.dtype)

        # P1: 为全部种群个体分配最近前沿岛屿标签（用于小岛屿优先和岛内交配保护）
        indiv_comp = torch.full((pop_n,), -1, dtype=torch.long, device=self.pop.device)
        island_bonus = torch.zeros(pop_n, dtype=normalized.dtype, device=self.pop.device)
        if discontinuous and geometry.component_labels is not None and len(fronts[0]) == int(geometry.component_labels.shape[0]):
            f0_idx = torch.tensor(fronts[0], dtype=torch.long, device=self.pop.device)
            f0_labels = geometry.component_labels.to(device=self.pop.device)
            indiv_comp[f0_idx] = f0_labels
            # 非首层解关联到目标空间最近的首层解所属岛屿
            d_to_f0 = torch.cdist(normalized, front0)
            nearest_f0 = d_to_f0.argmin(dim=1)
            non_f0 = indiv_comp < 0
            indiv_comp[non_f0] = f0_labels[nearest_f0[non_f0]]
            comp_counts = torch.bincount(f0_labels, minlength=geometry.n_components).clamp_min(1).to(normalized.dtype)
            # 岛屿成员越少，优先级惩罚越小（优先繁衍稀疏孤立岛屿）
            island_bonus = 0.85 * (comp_counts[indiv_comp] / comp_counts.amax().clamp_min(1.0))

        indiv_niche_count = counts[association].to(dtype=normalized.dtype)
        niche_priority = front_rank * (pop_n + 1) + indiv_niche_count + 0.25 * pbi_norm + island_bonus

        half = pool_size // 2
        guided_pairs = self._guided_pair_count(pool_size)
        pair = torch.randint(0, pop_n, (guided_pairs, 2), device=self.pop.device)
        p0 = niche_priority[pair[:, 0]]
        p1 = niche_priority[pair[:, 1]]
        p1_guided = torch.where(p0 <= p1, pair[:, 0], pair[:, 1])

        # 排除自身和相同决策向量；不连续前沿优先同岛屿交配保护，避免跨岛屿杂交落入“空海”
        decisions = self.pop[valid]
        distinct = (decisions[p1_guided, None] != decisions[None, :]).any(dim=2)
        if not bool(distinct.any() & torch.isfinite(decisions).all()):
            return None
        same_niche = association[None, :] == association[p1_guided, None]
        distances = (normalized[p1_guided, None] - normalized[None, :]).square().sum(dim=2)
        if discontinuous and bool((indiv_comp >= 0).all()):
            same_island = indiv_comp[None, :] == indiv_comp[p1_guided, None]
            pool_island = same_island & distinct
            pool_niche_island = same_niche & pool_island
            # 优先级：同生态位同岛屿 > 同岛屿最近邻 > 全局最近邻
            local_ni = torch.rand_like(distances).masked_fill(~pool_niche_island, torch.inf)
            nearest_island = distances.masked_fill(~pool_island, torch.inf).argmin(dim=1)
            nearest_global = distances.masked_fill(~distinct, torch.inf).argmin(dim=1)
            p2_guided = torch.where(
                pool_niche_island.any(dim=1),
                local_ni.argmin(dim=1),
                torch.where(pool_island.any(dim=1), nearest_island, nearest_global),
            )
        else:
            local = torch.rand_like(distances).masked_fill(~(same_niche & distinct), torch.inf)
            nearest = distances.masked_fill(~distinct, torch.inf).argmin(dim=1)
            p2_guided = torch.where((same_niche & distinct).any(dim=1), local.argmin(dim=1), nearest)

        # EvoX 的 SBX 用前后半区对应行配对，奇数池的尾行留给常规锦标赛。
        remaining = pool_size - guided_pairs * 2
        base = tournament_selection_multifit(remaining, [-self.dis[valid], self.rank[valid]])
        split = half - guided_pairs
        indices = torch.cat((p1_guided, base[:split], p2_guided, base[split:]))
        return valid[indices]

    def _guided_pair_count(self, pool_size: int) -> int:
        half = pool_size // 2
        fraction = 0.14 + 0.22 * float(self.policy_state.reference_bias)
        return min(max(1, half // 2), max(1, round(half * fraction)))
