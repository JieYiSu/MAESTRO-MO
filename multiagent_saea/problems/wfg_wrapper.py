"""EvoX-compatible wrappers for WFG multi-objective benchmark problems (via pymoo)."""

from __future__ import annotations

from math import comb

import numpy as np
import torch
from pymoo.problems import get_problem
from pymoo.problems.many import generic_sphere
from pymoo.problems.many.wfg import _shape_convex, _shape_mixed
from pymoo.util.ref_dirs import get_reference_directions


WFG_NAMES = ("WFG1", "WFG4", "WFG6", "WFG7", "WFG9")


def default_wfg_k(n_objs: int) -> int:
    """Position parameter count k (multiple of n_objs - 1, standard WFG rule)."""
    if n_objs < 2:
        raise ValueError("n_objs must be >= 2")
    return 2 * (n_objs - 1)


class WFGProblemWrapper:
    """Minimal EvoX-compatible WFG problem wrapper (unit-box [0, 1]^D mapped to [0, 2*i])."""

    def __init__(self, name: str, d: int = 30, m: int = 4, k: int | None = None) -> None:
        key = name.upper()
        if key not in {f"WFG{i}" for i in range(1, 10)}:
            raise ValueError(f"Unsupported WFG problem: {name}")
        self.name = key
        self.d = int(d)
        self.m = int(m)
        self.k = int(k if k is not None else default_wfg_k(self.m))
        if (self.k % (self.m - 1)) != 0 or self.k >= self.d:
            raise ValueError(f"Invalid WFG k={self.k} for m={self.m}, d={self.d}")
        self._prob = get_problem(key.lower(), n_var=self.d, n_obj=self.m, k=self.k)
        self._xl = np.asarray(self._prob.xl, dtype=np.float64)
        self._xu = np.asarray(self._prob.xu, dtype=np.float64)
        self._span = self._xu - self._xl
        # Keep EvoX-style attributes used by metrics/baselines
        self.lb = np.zeros(self.d, dtype=np.float64)
        self.ub = np.ones(self.d, dtype=np.float64)
        self.hv_ref_point = np.array([2.2 * (j + 1) for j in range(self.m)], dtype=np.float64)
        self._pf_cache: dict[int, np.ndarray] = {}

    def evaluate(self, pop: torch.Tensor) -> torch.Tensor:
        x_np = pop.detach().to(device="cpu", dtype=torch.float64).numpy()
        single = x_np.ndim == 1
        if single:
            x_np = x_np[None, :]
        x_clipped = np.clip(x_np, 0.0, 1.0)
        x_real = self._xl + x_clipped * self._span
        f_np = np.asarray(self._prob.evaluate(x_real), dtype=np.float64)
        if single:
            f_np = f_np[0]
        return torch.from_numpy(f_np).to(device=pop.device, dtype=pop.dtype)

    def _das_dennis_partitions(self, n_points: int) -> int:
        if self.m == 4 and n_points == 1024:
            return 16
        p = 1
        while comb(p + self.m - 1, self.m - 1) < n_points:
            p += 1
        if p > 1 and abs(comb(p - 1 + self.m - 1, self.m - 1) - n_points) < abs(comb(p + self.m - 1, self.m - 1) - n_points):
            return p - 1
        return p

    def pf(self, n_points: int = 1024) -> np.ndarray:
        """Fast exact analytical Pareto front points for IGD+ evaluation."""
        key = int(n_points)
        if key in self._pf_cache:
            return self._pf_cache[key].copy()

        scales = np.asarray(self._prob.S, dtype=np.float64)
        if self.name == "WFG1":
            n_per_axis = max(3, int(round(key ** (1.0 / max(1, self.m - 1)))))
            grid = np.meshgrid(*[np.linspace(0.0, 1.0, n_per_axis)] * (self.m - 1), indexing="ij")
            u = np.column_stack([g.ravel() for g in grid])
            h = [_shape_convex(u, j + 1) for j in range(self.m - 1)]
            h.append(_shape_mixed(u[:, 0], alpha=1.0, A=5.0))
            pf = np.column_stack(h) * scales
        elif self.name in {"WFG4", "WFG5", "WFG6", "WFG7", "WFG8", "WFG9"}:
            n_part = self._das_dennis_partitions(key)
            ref_dirs = get_reference_directions("das-dennis", self.m, n_partitions=n_part)
            pf = generic_sphere(ref_dirs) * scales
        else:
            ref_dirs = get_reference_directions("das-dennis", self.m, n_partitions=self._das_dennis_partitions(key))
            pf = self._prob.pareto_front(ref_dirs=ref_dirs)

        pf_arr = np.asarray(pf, dtype=np.float64)
        self._pf_cache[key] = pf_arr
        return pf_arr.copy()
