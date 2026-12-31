"""Lightweight sensitivity sweep for key diagnostic & trial thresholds (P1-7).

Sweeps one factor at a time around the default setting on 3 representative instances
(30D DTLZ1, 30D DTLZ4, 50D DTLZ2) x 10 paired seeds using Rule-Based mode (zero API cost)
or LLM mode:
- Diagnostic thresholds tau scale: {0.8, 1.0*, 1.2}
- Trial rejection threshold G_min: {-0.02, 0.00*, +0.02}
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import torch

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiagent_saea.agents.backend import OpenAICompatibleBackend, RuleBasedBackend
from multiagent_saea.agents.controller import ReliabilityDispatcher, UnifiedAgentController
from multiagent_saea.agents.rag import StateAwareRAG
from multiagent_saea.experiments.metrics import _metrics
from multiagent_saea.experiments.protocol import DTLZ_PROBLEMS
from multiagent_saea.optimization.nsga2 import BudgetedNSGA3
from multiagent_saea.runtime.types import SPECIALIST_TRACKS
from multiagent_saea.runtime.workflow import AdaptiveEvoXRunner


OUT_DIR = ROOT / "outputs" / "threshold_sensitivity"
INSTANCES = ((30, "DTLZ1"), (30, "DTLZ4"), (50, "DTLZ2"))
CONFIGS = (
    ("default", 1.0, 0.00),
    ("tau_x0.8", 0.8, 0.00),
    ("tau_x1.2", 1.2, 0.00),
    ("Gmin_-0.02", 1.0, -0.02),
    ("Gmin_+0.02", 1.0, 0.02),
)


def _run_job(args: tuple[str, float, float, int, str, int, str]) -> dict:
    cid, tau_scale, g_min, n_var, pname, seed, mode = args
    torch.set_num_threads(1)
    torch.set_default_device("cpu")
    np.random.seed(seed)
    torch.manual_seed(seed)
    prob = DTLZ_PROBLEMS[pname](d=n_var, m=4)
    alg = BudgetedNSGA3(
        pop_size=50, n_objs=4, lb=torch.zeros(n_var), ub=torch.ones(n_var),
        offspring_pool_size=100, exact_batch_size=25, initial_evaluation_size=100,
        max_true_evaluations=600, use_surrogate=True, selection_mode="adaptive_nsga3",
        allow_formula_innovation=True, use_coordinated_portfolio=True,
        use_episodic_memory=True, adaptive_batch_size=True,
        initial_sampling="lhs", initial_seed=seed,
    )
    backend = OpenAICompatibleBackend.from_env(max_tokens=1280, max_format_attempts=2, cache_size=0) if mode == "llm" else RuleBasedBackend()
    ctrl = UnifiedAgentController(
        backend=backend, rag=StateAwareRAG(include_priors=True, enable_online=True),
        dispatcher=ReliabilityDispatcher(
            search_threshold=min(0.95, 0.55 * tau_scale),
            surrogate_threshold=min(0.95, 0.55 * tau_scale),
            population_threshold=min(0.95, 0.50 * tau_scale),
            include_population_track=True,
        ),
        innovation_mode="innovate", refresh_period=4, arbiter_period=1,
        adaptive_coordination=True, budget_equalization=True,
        specialist_tracks=SPECIALIST_TRACKS, use_coordinator_agent=True,
        structure_mode="dual_synthesis", allow_population_innovation=True,
    )
    runner = AdaptiveEvoXRunner(
        alg, prob, ctrl, dispatch_interval=50, device="cpu",
        trial_evaluations=25, trial_reject_threshold=g_min,
        formula_trial_reject_threshold=g_min, policy_update_rate=0.65,
    )
    t0 = time.perf_counter()
    runner.run(20)
    dt = time.perf_counter() - t0
    metrics = _metrics(prob, runner.algorithm, 25)
    return {
        "config_id": cid, "tau_scale": tau_scale, "g_min": g_min,
        "n_var": n_var, "problem": pname, "seed": seed, "mode": mode,
        "hv": float(metrics["hv"]), "igd_plus": float(metrics["igd_plus"]),
        "runtime_sec": round(dt, 3),
        "accepted_trials": int(runner.accepted_trial_count),
        "rollback_trials": int(runner.rollback_count),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--mode", choices=["rule", "llm"], default="rule")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = OUT_DIR / f"checkpoint_{args.mode}.jsonl"
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["config_id"], r["n_var"], r["problem"], r["seed"])] = r

    jobs = [(cid, ts, gm, d, p, s, args.mode) for cid, ts, gm in CONFIGS for d, p in INSTANCES for s in range(args.runs) if (cid, d, p, s) not in done]
    print(f"Threshold sensitivity jobs ({args.mode}): {len(jobs)} (cached: {len(done)})", flush=True)
    if jobs:
        with open(ckpt, "a", encoding="utf-8") as fh, ProcessPoolExecutor(max_workers=args.workers) as pool:
            for fut in as_completed([pool.submit(_run_job, j) for j in jobs]):
                r = fut.result()
                done[(r["config_id"], r["n_var"], r["problem"], r["seed"])] = r
                fh.write(json.dumps(r) + "\n")
                fh.flush()
    df = pd.DataFrame(done.values())
    df.to_csv(OUT_DIR / f"raw_results_{args.mode}.csv", index=False)
    for (d, p), grp in df.groupby(["n_var", "problem"], sort=True):
        print(f"\n[{d}D {p}]")
        ref = grp[grp["config_id"] == "default"].sort_values("seed")
        for cid, _, _ in CONFIGS:
            sub = grp[grp["config_id"] == cid].sort_values("seed")
            sig = "---"
            if cid != "default" and len(sub) == len(ref) and len(sub) >= 5:
                diff = sub["igd_plus"].to_numpy() - ref["igd_plus"].to_numpy()
                pval = float(wilcoxon(diff[np.abs(diff) > 1e-15]).pvalue) if np.any(np.abs(diff) > 1e-15) else 1.0
                sig = f"p={pval:.4f}"
            print(f"  {cid:12s} | IGD+={sub['igd_plus'].mean():.4f} ({sub['igd_plus'].std():.4f}) | HV={sub['hv'].mean():.4f} | {sig}")


if __name__ == "__main__":
    main()
