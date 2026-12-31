"""Stage 2 DeepSeek LLM Ablation Runner: w/o-Rollback & w/o-Coordinator-Clean.

Uses the cleaned, benchmark-agnostic skill library (no DTLZ names, no version tags),
exact formal schedule (dispatch_interval=50, llm_refresh_period=4, 600 FEs), and records
both llm_api_time_sec and local_compute_time_sec separately.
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
import torch

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiagent_saea.agents.backend import OpenAICompatibleBackend
from multiagent_saea.experiments.protocol import AblationConfig, DTLZ_PROBLEMS
from multiagent_saea.experiments.runner import run_one


OUT_DIR = ROOT / "outputs" / "revision_llm_ablations"


def _run_job(args: tuple[int, str, str, int, str]) -> dict:
    n_var, prob, variant, seed, backend_mode = args
    torch.set_num_threads(1)
    cfg = AblationConfig(
        n_var=n_var,
        n_objs=4,
        total_evaluations=600,
        iterations=20,
        population_size=50,
        independent_runs=25,
        number_of_results=25,
        backend_mode=backend_mode,
        problems=(prob,),
        variants=(variant,),
        dispatch_interval=50,
        llm_refresh_period=4,
        llm_arbiter_period=1,
        budget_equalization=True,
        policy_trial_evaluations=25,
        policy_trial_reject_threshold=0.0,
        formula_trial_reject_threshold=0.0,
        policy_update_rate=0.65,
        llm_max_tokens=1280,
        llm_max_format_attempts=1,
        llm_cache_size=0,
        llm_failure_mode="raise",
        use_coordinator_agent=(variant != "w/o-Coordinator-Clean"),
        device="cpu",
    )
    backend = OpenAICompatibleBackend.from_env(
        max_retries=4, retry_backoff=2.0, min_request_interval=0.35,
        failure_mode="raise", max_tokens=1280, max_format_attempts=1, cache_size=0,
    ) if backend_mode == "llm" else None
    t0 = time.perf_counter()
    rec = run_one(prob, variant, seed, cfg, backend=backend)
    total_sec = time.perf_counter() - t0
    api_sec = float(rec.get("llm_api_time_sec", 0.0))
    return {
        "n_var": int(n_var),
        "problem": prob,
        "variant": variant,
        "seed": int(seed),
        "backend_mode": backend_mode,
        "hv": float(rec["hv"]),
        "igd_plus": float(rec["igd_plus"]),
        "runtime_sec": round(total_sec, 4),
        "llm_api_time_sec": round(api_sec, 4),
        "local_compute_time_sec": round(max(0.0, total_sec - api_sec), 4),
        "llm_calls": int(rec["llm_calls"]),
        "llm_prompt_tokens": int(rec["llm_prompt_tokens"]),
        "llm_completion_tokens": int(rec["llm_completion_tokens"]),
        "llm_failures": int(rec["llm_failures"]),
        "accepted_trials": int(rec["accepted_trials"]),
        "rollback_trials": int(rec["rollback_trials"]),
        "partial_rollbacks": int(rec["partial_rollbacks"]),
        "formula_effective_activations": int(rec["formula_effective_activations"]),
        "loo_model_rejections": int(rec["loo_model_rejections"]),
        "mean_effective_batch_size": float(rec["mean_effective_batch_size"]),
        "true_evaluations": float(rec["true_evaluations"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", default="w/o-Rollback,w/o-Coordinator-Clean")
    parser.add_argument("--dimensions", default="10,30,50")
    parser.add_argument("--problems", default=",".join(DTLZ_PROBLEMS))
    parser.add_argument("--runs", type=int, default=25)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--backend-mode", choices=["llm", "rule"], default="llm")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = OUT_DIR / "checkpoint.jsonl"
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["n_var"], r["problem"], r["variant"], r["seed"])] = r

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    dims = [int(d) for d in args.dimensions.split(",") if d.strip()]
    probs = [p.strip() for p in args.problems.split(",") if p.strip()]
    jobs = [
        (d, p, v, s, args.backend_mode)
        for v in variants for d in dims for p in probs for s in range(args.runs)
        if (d, p, v, s) not in done
    ]
    print(f"Revision LLM ablation jobs: {len(jobs)} (cached: {len(done)})", flush=True)
    t_start = time.perf_counter()
    if jobs:
        with open(ckpt, "a", encoding="utf-8") as fh, ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_job, j) for j in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                done[(r["n_var"], r["problem"], r["variant"], r["seed"])] = r
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                if i % 10 == 0 or i == len(jobs):
                    print(f"  Progress: {i}/{len(jobs)} ({time.perf_counter()-t_start:.1f}s)", flush=True)
    pd.DataFrame(done.values()).to_csv(OUT_DIR / "raw_results.csv", index=False)


if __name__ == "__main__":
    main()
