"""Cross-benchmark WFG generalization runner (WFG1, WFG4, WFG6, WFG7, WFG9; D=30, M=4, 600 FEs).

Compares MAESTRO-MO (cleaned benchmark-agnostic prompts), Rule-Based, and the 5 SOTA baselines
using identical shared 100-point LHS initial designs per seed. Records API vs local compute time.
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
from multiagent_saea.baselines import create_sota_algorithm
from multiagent_saea.experiments.engineering_benchmark import _RecordingProblem, _select_result_indices
from multiagent_saea.experiments.metrics import _igd_plus, _normalized_hv
from multiagent_saea.optimization.nsga2 import BudgetedNSGA3
from multiagent_saea.problems.wfg_wrapper import WFG_NAMES, WFGProblemWrapper
from multiagent_saea.runtime.types import SPECIALIST_TRACKS
from multiagent_saea.runtime.workflow import AdaptiveEvoXRunner


OUT_DIR = ROOT / "outputs" / "wfg_generalization"
DEFAULT_ALGS = ("RVMM", "DirHV-EGO", "EM-SAEA", "SAMOEA-TL2M", "LLM-SAEA", "Rule-Based", "Full")


def _run_job(args: tuple[str, str, int, int, int, str]) -> dict:
    pname, alg_name, d, m, seed, llm_mode = args
    torch.set_num_threads(1)
    torch.set_default_device("cpu")
    np.random.seed(seed)
    torch.manual_seed(seed)

    prob = WFGProblemWrapper(pname, d=d, m=m)
    rec_p = _RecordingProblem(prob)
    ref = prob.hv_ref_point
    pf_t = torch.from_numpy(prob.pf(1024)).double()

    backend = None
    if alg_name in {"Full", "LLM-SAEA"}:
        backend = (
            OpenAICompatibleBackend.from_env(
                max_retries=4, retry_backoff=2.0, min_request_interval=0.35,
                failure_mode="raise", max_tokens=1280, max_format_attempts=1, cache_size=0,
            )
            if llm_mode == "llm"
            else RuleBasedBackend()
        )
    elif alg_name == "Rule-Based":
        backend = RuleBasedBackend()

    t0 = time.perf_counter()
    if alg_name in {"Full", "Rule-Based"}:
        alg = BudgetedNSGA3(
            pop_size=50, n_objs=m, lb=torch.zeros(d), ub=torch.ones(d),
            offspring_pool_size=100, exact_batch_size=25, initial_evaluation_size=100,
            max_true_evaluations=600, use_surrogate=True, selection_mode="adaptive_nsga3",
            allow_formula_innovation=True, use_coordinated_portfolio=True,
            use_episodic_memory=True, adaptive_batch_size=True,
            initial_sampling="lhs", initial_seed=seed,
        )
        ctrl = UnifiedAgentController(
            backend=backend, rag=StateAwareRAG(include_priors=True, enable_online=True),
            dispatcher=ReliabilityDispatcher(0.55, 0.55, 0.50, include_population_track=True),
            innovation_mode="innovate", refresh_period=4, arbiter_period=1,
            adaptive_coordination=True, budget_equalization=True,
            specialist_tracks=SPECIALIST_TRACKS, use_coordinator_agent=True,
            structure_mode="dual_synthesis", allow_population_innovation=True,
        )
        runner = AdaptiveEvoXRunner(
            alg, rec_p, ctrl, dispatch_interval=50, device="cpu",
            trial_evaluations=25, trial_reject_threshold=0.0,
            formula_trial_reject_threshold=0.0, policy_update_rate=0.65,
        )
        runner.run(20)
    else:
        extra = {}
        if alg_name == "LLM-SAEA":
            extra = {"backend_mode": llm_mode, "llm_backend": backend, "n_decision_slots": 6, "llm_failure_mode": "raise"}
        alg = create_sota_algorithm(
            alg_name, pop_size=50, lb=prob.lb, ub=prob.ub, n_objs=m,
            initial_evaluations=100, max_true_evaluations=600,
            infill_size=5, w_max=20, seed=seed, device="cpu", **extra,
        )
        alg.run(rec_p)
    total_sec = time.perf_counter() - t0

    _, Y = rec_p.stacked_history()
    Y = Y[:600]
    ry = Y[_select_result_indices(Y, 25)]
    hv = float(_normalized_hv(ry, ref))
    igd = float(_igd_plus(torch.from_numpy(ry).double(), pf_t))

    usage = backend.usage_snapshot() if backend is not None else {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "failures": 0}
    api_sec = float(backend.api_time_sec()) if (backend is not None and hasattr(backend, "api_time_sec")) else 0.0
    return {
        "problem": pname, "variant": alg_name, "n_var": d, "n_objs": m, "seed": seed,
        "hv": hv, "igd_plus": igd,
        "runtime_sec": round(total_sec, 4),
        "llm_api_time_sec": round(api_sec, 4),
        "local_compute_time_sec": round(max(0.0, total_sec - api_sec), 4),
        "llm_calls": int(usage["calls"]),
        "tokens": int(usage["prompt_tokens"]) + int(usage["completion_tokens"]),
        "llm_failures": int(usage["failures"]),
        "true_evaluations": int(Y.shape[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", default=",".join(WFG_NAMES))
    parser.add_argument("--algorithms", default=",".join(DEFAULT_ALGS))
    parser.add_argument("--n-var", type=int, default=30)
    parser.add_argument("--n-objs", type=int, default=4)
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--llm-mode", choices=["llm", "rule"], default="llm")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = OUT_DIR / "checkpoint.jsonl"
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["problem"], r["variant"], r["seed"])] = r

    probs = [p.strip() for p in args.problems.split(",") if p.strip()]
    algs = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    jobs = [(p, a, args.n_var, args.n_objs, s, args.llm_mode) for p in probs for a in algs for s in range(args.runs) if (p, a, s) not in done]
    print(f"WFG generalization jobs: {len(jobs)} (cached: {len(done)})", flush=True)
    t0 = time.perf_counter()
    if jobs:
        with open(ckpt, "a", encoding="utf-8") as fh, ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_job, j) for j in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                done[(r["problem"], r["variant"], r["seed"])] = r
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                if i % 10 == 0 or i == len(jobs):
                    print(f"  Progress: {i}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(done.values())
    df.to_csv(OUT_DIR / "raw_results.csv", index=False)
    print("\n=== WFG SUMMARY ===")
    for p in probs:
        print(f"\n[{p}]")
        fsub = df[(df["problem"] == p) & (df["variant"] == "Full")].sort_values("seed")
        for a in algs:
            sub = df[(df["problem"] == p) & (df["variant"] == a)].sort_values("seed")
            if sub.empty:
                continue
            sig_i = sig_h = "---"
            if a != "Full" and len(fsub) == len(sub) and len(sub) >= 5:
                di = sub["igd_plus"].to_numpy() - fsub["igd_plus"].to_numpy()
                dh = fsub["hv"].to_numpy() - sub["hv"].to_numpy()
                pi = float(wilcoxon(di[np.abs(di) > 1e-15]).pvalue) if np.any(np.abs(di) > 1e-15) else 1.0
                ph = float(wilcoxon(dh[np.abs(dh) > 1e-15]).pvalue) if np.any(np.abs(dh) > 1e-15) else 1.0
                sig_i = "=" if pi >= 0.05 else ("-" if np.median(di) > 0 else "+")
                sig_h = "=" if ph >= 0.05 else ("-" if np.median(dh) > 0 else "+")
            print(f"  {a:12s} | IGD+={sub['igd_plus'].mean():.4f} ({sub['igd_plus'].std():.4f}) {sig_i} | HV={sub['hv'].mean():.4f} ({sub['hv'].std():.4f}) {sig_h} | Local={sub['local_compute_time_sec'].mean():.1f}s API={sub['llm_api_time_sec'].mean():.1f}s")


if __name__ == "__main__":
    main()
