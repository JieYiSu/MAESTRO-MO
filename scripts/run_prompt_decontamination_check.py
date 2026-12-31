"""Prompt-decontamination verification on high-dimensional DTLZ4-7 (10 paired seeds, strict 12 calls/run).

Runs MAESTRO-MO (Full) using the cleaned, benchmark-agnostic skill library (zero DTLZ names, zero version tags)
with _RecordingProblem to compute exact symmetric 600-FE full-archive HV and IGD+, comparing against the
original Full full-archive runs on matched seeds 0-9 from outputs/revision_audits/dtlz_per_seed_full_archive.csv.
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

from multiagent_saea.agents.backend import OpenAICompatibleBackend
from multiagent_saea.agents.controller import ReliabilityDispatcher, UnifiedAgentController
from multiagent_saea.agents.rag import StateAwareRAG
from multiagent_saea.experiments.sota_comparison import _DTLZRecordingProblem
from multiagent_saea.experiments.metrics import _benchmark_reference, _igd_plus, _metrics, _normalized_hv, _select_result_set
from multiagent_saea.experiments.protocol import DTLZ_PROBLEMS
from multiagent_saea.optimization.nsga2 import BudgetedNSGA3
from multiagent_saea.runtime.types import SPECIALIST_TRACKS
from multiagent_saea.runtime.workflow import AdaptiveEvoXRunner

OUT_DIR = ROOT / "outputs" / "prompt_decontamination"
SOTA_FULL_CSV = ROOT / "outputs" / "revision_audits" / "dtlz_per_seed_full_archive.csv"


def _holm(ps: np.ndarray) -> np.ndarray:
    m = len(ps)
    order = np.argsort(ps)
    adj = np.empty(m, dtype=np.float64)
    rmax = 0.0
    for r, idx in enumerate(order):
        val = min(1.0, float(ps[idx]) * (m - r))
        rmax = max(rmax, val)
        adj[idx] = rmax
    return adj


def _run_job(args: tuple[int, str, int]) -> dict:
    n_var, prob_name, seed = args
    torch.set_num_threads(1)
    torch.set_default_device("cpu")
    np.random.seed(seed)
    torch.manual_seed(seed)

    inner = DTLZ_PROBLEMS[prob_name](d=n_var, m=4)
    rec = _DTLZRecordingProblem(inner)
    backend = OpenAICompatibleBackend.from_env(
        max_retries=4,
        retry_backoff=2.0,
        min_request_interval=0.35,
        failure_mode="raise",
        max_tokens=1280,
        max_format_attempts=1,
        cache_size=0,
    )
    alg = BudgetedNSGA3(
        pop_size=50,
        n_objs=4,
        lb=torch.zeros(n_var),
        ub=torch.ones(n_var),
        offspring_pool_size=100,
        exact_batch_size=25,
        initial_evaluation_size=100,
        max_true_evaluations=600,
        use_surrogate=True,
        selection_mode="adaptive_nsga3",
        allow_formula_innovation=True,
        use_coordinated_portfolio=True,
        use_episodic_memory=True,
        adaptive_batch_size=True,
        initial_sampling="lhs",
        initial_seed=seed,
    )
    ctrl = UnifiedAgentController(
        backend=backend,
        rag=StateAwareRAG(include_priors=True, enable_online=True),
        dispatcher=ReliabilityDispatcher(0.55, 0.55, 0.50, include_population_track=True),
        innovation_mode="innovate",
        refresh_period=4,
        arbiter_period=1,
        adaptive_coordination=True,
        budget_equalization=True,
        specialist_tracks=SPECIALIST_TRACKS,
        use_coordinator_agent=True,
        structure_mode="dual_synthesis",
        allow_population_innovation=True,
    )
    runner = AdaptiveEvoXRunner(
        alg,
        rec,
        ctrl,
        dispatch_interval=50,
        device="cpu",
        trial_evaluations=25,
        trial_reject_threshold=0.0,
        formula_trial_reject_threshold=0.0,
        policy_update_rate=0.65,
    )
    t0 = time.perf_counter()
    runner.run(20)
    total_sec = time.perf_counter() - t0

    ret = _metrics(inner, alg, 25)
    x_t, y_t = rec.stacked_history()
    x_t, y_t = x_t[:600], y_t[:600]
    res_y = _select_result_set(x_t, y_t, 25)
    pf = inner.pf().detach().cpu().to(dtype=y_t.dtype)
    ref = _benchmark_reference(type(inner), int(inner.d), int(inner.m))
    hv_arch = float(_normalized_hv(res_y.numpy(), ref))
    igd_arch = float(_igd_plus(res_y, pf))
    usage = backend.usage_snapshot()
    api_sec = float(backend.api_time_sec())
    return {
        "n_var": int(n_var),
        "problem": prob_name,
        "variant": "Full-CleanPrompt",
        "seed": int(seed),
        "hv_returned": float(ret["hv"]),
        "igd_returned": float(ret["igd_plus"]),
        "hv_archive": hv_arch,
        "igd_archive": igd_arch,
        "runtime_sec": round(total_sec, 4),
        "llm_api_time_sec": round(api_sec, 4),
        "local_compute_time_sec": round(max(0.0, total_sec - api_sec), 4),
        "llm_calls": int(usage["calls"]),
        "tokens": int(usage["prompt_tokens"]) + int(usage["completion_tokens"]),
        "llm_failures": int(usage["failures"]),
        "true_evaluations": int(x_t.shape[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", default="DTLZ4,DTLZ5,DTLZ6,DTLZ7")
    parser.add_argument("--dimensions", default="30,50")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = OUT_DIR / "checkpoint.jsonl"
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["n_var"], r["problem"], r["seed"])] = r

    probs = [p.strip() for p in args.problems.split(",") if p.strip()]
    dims = [int(d) for d in args.dimensions.split(",") if d.strip()]
    jobs = [(d, p, s) for d in dims for p in probs for s in range(args.runs) if (d, p, s) not in done]
    print(f"Prompt decontamination jobs: {len(jobs)} (cached: {len(done)})", flush=True)
    t0 = time.perf_counter()
    if jobs:
        with open(ckpt, "a", encoding="utf-8") as fh, ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_job, j) for j in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                done[(r["n_var"], r["problem"], r["seed"])] = r
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                if i % 10 == 0 or i == len(jobs):
                    print(f"  Progress: {i}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(done.values())
    df.to_csv(OUT_DIR / "raw_results.csv", index=False)
    print(f"\nRows: {len(df)}, mean calls: {df['llm_calls'].mean():.2f}, failures: {int(df['llm_failures'].sum())}")

    orig_all = pd.read_csv(SOTA_FULL_CSV)
    orig = orig_all[(orig_all["variant"] == "Full") & (orig_all["seed"] < args.runs)].copy()
    out_rows = []
    for metric, col, hib in (("igd_plus", "igd_archive", False), ("hv", "hv_archive", True)):
        mrows = []
        for d in dims:
            for p in probs:
                gc = df[(df["n_var"] == d) & (df["problem"] == p)].sort_values("seed")
                go = orig[(orig["n_var"] == d) & (orig["problem"] == p)].sort_values("seed")
                if len(gc) != len(go) or len(gc) == 0:
                    continue
                diff = (gc[col].to_numpy() - go[col].to_numpy()) if hib else (go[col].to_numpy() - gc[col].to_numpy())
                nz = diff[np.abs(diff) > 1e-15]
                pval = float(wilcoxon(nz).pvalue) if nz.size else 1.0
                med = float(np.median(diff))
                mrows.append({
                    "metric": metric, "n_var": int(d), "problem": p,
                    "clean_mean": float(gc[col].mean()), "clean_std": float(gc[col].std(ddof=1)),
                    "orig_mean": float(go[col].mean()), "orig_std": float(go[col].std(ddof=1)),
                    "median_clean_adv": med, "p_raw": pval,
                })
        mdf = pd.DataFrame(mrows)
        mdf["p_holm"] = _holm(mdf["p_raw"].to_numpy())
        # Perspective: '+' clean better, '=' tie, '-' clean worse
        mdf["sign_raw"] = ["=" if (p >= 0.05 or abs(m) <= 1e-15) else ("+" if m > 0 else "-") for p, m in zip(mdf["p_raw"], mdf["median_clean_adv"])]
        mdf["sign_holm"] = ["=" if (p >= 0.05 or abs(m) <= 1e-15) else ("+" if m > 0 else "-") for p, m in zip(mdf["p_holm"], mdf["median_clean_adv"])]
        out_rows.append(mdf)
        vr, vh = mdf["sign_raw"].value_counts(), mdf["sign_holm"].value_counts()
        print(f"  [{metric:8s}] Clean vs Orig (+/=/-) Unadj: {vr.get('+',0)}/{vr.get('=',0)}/{vr.get('-',0)} | Holm: {vh.get('+',0)}/{vh.get('=',0)}/{vh.get('-',0)}")
    res = pd.concat(out_rows, ignore_index=True)
    res.to_csv(OUT_DIR / "wilcoxon_holm.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
