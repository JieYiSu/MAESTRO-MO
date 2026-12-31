"""Run zero-API-cost control experiments (Rule-Based & Random-Policy) and WFG smoke test.

Outputs saved to outputs/revision_controls/:
1. dtlz_controls_checkpoint.jsonl & dtlz_controls_summary.csv
   - Rule-Based & Random-Policy vs MAESTRO-MO (Full LLM) across all 21 DTLZ instances x 25 seeds
2. auv_controls_checkpoint.jsonl & auv_controls_summary.csv
   - Rule-Based & Random-Policy on AUV-Path3D & AUV-HullMDO x 25 seeds (HV, IGD+, feasibility, fHV)
3. wfg_smoke_test.csv
   - 1-seed smoke verification on WFG1, WFG4, WFG6, WFG7, WFG9 (D=30, M=4, 600 FEs)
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

from multiagent_saea.agents.backend import RandomPolicyBackend, RuleBasedBackend
from multiagent_saea.agents.controller import ReliabilityDispatcher, UnifiedAgentController
from multiagent_saea.agents.rag import StateAwareRAG
from multiagent_saea.baselines import create_sota_algorithm
from multiagent_saea.experiments.engineering_benchmark import _RecordingProblem, _select_result_indices
from multiagent_saea.experiments.metrics import _igd_plus, _metrics, _normalized_hv
from multiagent_saea.experiments.protocol import AblationConfig, DTLZ_PROBLEMS
from multiagent_saea.experiments.runner import run_one
from multiagent_saea.optimization.nsga2 import BudgetedNSGA3
from multiagent_saea.problems import AUVHullMDOProblem, AUVPath3DProblem, engineering_reference_point
from multiagent_saea.problems.wfg_wrapper import WFG_NAMES, WFGProblemWrapper
from multiagent_saea.runtime.types import SPECIALIST_TRACKS
from multiagent_saea.runtime.workflow import AdaptiveEvoXRunner


OUT_DIR = ROOT / "outputs" / "revision_controls"
SOTA_FULL_CSV = ROOT / "outputs" / "revision_audits" / "dtlz_per_seed_full_archive.csv"
AUV_PF_DIR = ROOT / "outputs" / "revision_audits"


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


def _run_dtlz_job(args: tuple[int, str, str, int]) -> dict:
    torch.set_num_threads(1)
    n_var, prob, variant, seed = args
    bmode = "rule" if variant == "Rule-Based" else "random"
    cfg = AblationConfig(
        n_var=n_var,
        n_objs=4,
        total_evaluations=600,
        iterations=20,
        population_size=50,
        independent_runs=25,
        number_of_results=25,
        backend_mode=bmode,
        problems=(prob,),
        variants=(variant,),
        use_coordinator_agent=True,
        dispatch_interval=50,
        llm_refresh_period=4,
        llm_arbiter_period=1,
        budget_equalization=True,
        policy_trial_evaluations=25,
        policy_trial_reject_threshold=0.0,
        formula_trial_reject_threshold=0.0,
        policy_update_rate=0.65,
        device="cpu",
    )
    t0 = time.perf_counter()
    rec = run_one(prob, variant, seed, cfg)
    rec["runtime_sec"] = round(time.perf_counter() - t0, 4)
    return {
        "n_var": int(n_var),
        "problem": prob,
        "variant": variant,
        "seed": int(seed),
        "hv": float(rec["hv"]),
        "igd_plus": float(rec["igd_plus"]),
        "runtime_sec": float(rec["runtime_sec"]),
        "accepted_trials": int(rec["accepted_trials"]),
        "rollback_trials": int(rec["rollback_trials"]),
        "partial_rollbacks": int(rec["partial_rollbacks"]),
        "loo_model_rejections": int(rec["loo_model_rejections"]),
        "formula_effective_activations": int(rec["formula_effective_activations"]),
        "true_evaluations": float(rec["true_evaluations"]),
    }


def _auv_feasibility(problem_name: str, x_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if problem_name == "AUV-Path3D":
        prob = AUVPath3DProblem()
        ok = np.array([
            float(np.min(d["obs_clearance"])) >= 0.0
            and float(np.min(d["bed_clearance"])) >= 12.0
            and float(np.min(d["mid"][:, 2])) >= 10.0
            for d in (prob.decode_trajectory(row) for row in x_np)
        ], dtype=bool)
        return ok, ok
    prob = AUVHullMDOProblem()
    s_ok, v_ok = [], []
    for row in x_np:
        d = prob.decode_design(row)
        s = bool(4.5 <= d["fineness"] <= 11.5 and d["struct_ratio"] <= 0.62 and d["sf_yield"] >= 1.8 and d["sf_buckling"] >= 1.8)
        s_ok.append(s)
        v_ok.append(s and d["payload_vol_m3"] >= 0.85)
    return np.asarray(s_ok, dtype=bool), np.asarray(v_ok, dtype=bool)


def _run_auv_job(args: tuple[str, str, int]) -> dict:
    torch.set_num_threads(1)
    prob_name, variant, seed = args
    torch.set_default_device("cpu")
    np.random.seed(seed)
    torch.manual_seed(seed)
    inner = AUVPath3DProblem() if prob_name == "AUV-Path3D" else AUVHullMDOProblem()
    rec_prob = _RecordingProblem(inner)
    ref = engineering_reference_point(prob_name)
    backend = RuleBasedBackend() if variant == "Rule-Based" else RandomPolicyBackend(seed=seed)

    alg = BudgetedNSGA3(
        pop_size=50,
        n_objs=inner.m,
        lb=torch.zeros(inner.d),
        ub=torch.ones(inner.d),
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
    controller = UnifiedAgentController(
        backend=backend,
        rag=StateAwareRAG(include_priors=True, enable_online=True),
        dispatcher=ReliabilityDispatcher(
            search_threshold=0.55, surrogate_threshold=0.55, population_threshold=0.50, include_population_track=True
        ),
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
        algorithm=alg,
        problem=rec_prob,
        controller=controller,
        dispatch_interval=50,
        device="cpu",
        trial_evaluations=25,
        trial_reject_threshold=0.0,
        formula_trial_reject_threshold=0.0,
        policy_update_rate=0.65,
    )
    t0 = time.perf_counter()
    runner.run(20)
    elapsed = time.perf_counter() - t0
    X_all, Y_all = rec_prob.stacked_history()
    X_all, Y_all = X_all[:600], Y_all[:600]
    idx = _select_result_indices(Y_all, 25)
    rx, ry = X_all[idx], Y_all[idx]
    hv = float(_normalized_hv(ry, ref))
    feas_p, feas_s = _auv_feasibility(prob_name, rx)
    fhv = float(_normalized_hv(ry[feas_p], ref)) if feas_p.any() else 0.0
    slug = "path3d" if prob_name == "AUV-Path3D" else "hullmdo"
    pf_np = pd.read_csv(AUV_PF_DIR / f"auv_pf_{slug}.csv").to_numpy(dtype=np.float64)
    lo = np.min(pf_np, axis=0)
    span = np.maximum(np.max(pf_np, axis=0) - lo, 1e-8)
    igd = float(_igd_plus(torch.from_numpy((ry - lo) / span).double(), torch.from_numpy((pf_np - lo) / span).double()))
    return {
        "problem": prob_name, "variant": variant, "seed": int(seed),
        "hv": hv, "igd_plus": igd, "feas_hv": fhv,
        "n_feasible": int(feas_p.sum()), "n_strict_feasible": int(feas_s.sum()),
        "feas_rate": float(feas_p.mean()), "runtime_sec": round(elapsed, 4),
        "true_evaluations": int(X_all.shape[0]),
    }


def _run_wfg_smoke() -> None:
    print("\n=== WFG 1-SEED SMOKE TEST (D=30, M=4, 600 FEs) ===")
    rows = []
    for pname in WFG_NAMES:
        prob = WFGProblemWrapper(pname, d=30, m=4)
        pf_np = prob.pf(1024)
        pf_t = torch.from_numpy(pf_np).double()
        ref = prob.hv_ref_point
        # Rule-Based MAESTRO-MO
        torch.set_default_device("cpu")
        np.random.seed(0)
        torch.manual_seed(0)
        rec_p = _RecordingProblem(prob)
        alg = BudgetedNSGA3(
            pop_size=50, n_objs=4, lb=torch.zeros(30), ub=torch.ones(30),
            offspring_pool_size=100, exact_batch_size=25, initial_evaluation_size=100,
            max_true_evaluations=600, use_surrogate=True, selection_mode="adaptive_nsga3",
            allow_formula_innovation=True, use_coordinated_portfolio=True,
            use_episodic_memory=True, adaptive_batch_size=True, initial_sampling="lhs", initial_seed=0,
        )
        ctrl = UnifiedAgentController(
            backend=RuleBasedBackend(), rag=StateAwareRAG(include_priors=True, enable_online=True),
            dispatcher=ReliabilityDispatcher(0.55, 0.55, 0.50, include_population_track=True),
            innovation_mode="innovate", refresh_period=4, arbiter_period=1,
            adaptive_coordination=True, budget_equalization=True,
            specialist_tracks=SPECIALIST_TRACKS, use_coordinator_agent=True,
            structure_mode="dual_synthesis", allow_population_innovation=True,
        )
        runner = AdaptiveEvoXRunner(alg, rec_p, ctrl, dispatch_interval=50, device="cpu", trial_evaluations=25, trial_reject_threshold=0.0, formula_trial_reject_threshold=0.0, policy_update_rate=0.65)
        t0 = time.perf_counter()
        runner.run(20)
        dt = time.perf_counter() - t0
        _, Y = rec_p.stacked_history()
        Y = Y[:600]
        ry = Y[_select_result_indices(Y, 25)]
        hv = float(_normalized_hv(ry, ref))
        igd = float(_igd_plus(torch.from_numpy(ry).double(), pf_t))
        rows.append({"problem": pname, "variant": "Rule-Based", "hv": hv, "igd_plus": igd, "runtime_sec": round(dt, 2)})
        print(f"  {pname} | Rule-Based  | HV={hv:.4f} | IGD+={igd:.4f} | {dt:.2f}s")
    pd.DataFrame(rows).to_csv(OUT_DIR / "wfg_smoke_test.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--runs", type=int, default=25)
    parser.add_argument("--skip-wfg-smoke", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dtlz_ckpt = OUT_DIR / "dtlz_controls_checkpoint.jsonl"
    done_dtlz = {}
    if dtlz_ckpt.exists():
        for line in dtlz_ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_dtlz[(r["n_var"], r["problem"], r["variant"], r["seed"])] = r

    jobs = [
        (d, p, v, s)
        for v in ("Rule-Based", "Random-Policy")
        for d in (10, 30, 50)
        for p in tuple(DTLZ_PROBLEMS)
        for s in range(args.runs)
        if (d, p, v, s) not in done_dtlz
    ]
    print(f"DTLZ control jobs to run: {len(jobs)} (cached: {len(done_dtlz)})", flush=True)
    t_start = time.perf_counter()
    if jobs:
        with open(dtlz_ckpt, "a", encoding="utf-8") as fh, ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_dtlz_job, j) for j in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                done_dtlz[(r["n_var"], r["problem"], r["variant"], r["seed"])] = r
                fh.write(json.dumps(r) + "\n")
                if i % 50 == 0 or i == len(jobs):
                    fh.flush()
                    print(f"  DTLZ progress: {i}/{len(jobs)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    df_ctrl = pd.DataFrame(done_dtlz.values())
    df_ctrl.to_csv(OUT_DIR / "dtlz_controls_raw.csv", index=False)

    # Compare vs MAESTRO-MO Full (LLM) from SOTA checkpoint
    if SOTA_FULL_CSV.exists():
        sota_df = pd.read_csv(SOTA_FULL_CSV)
        full_df = sota_df[sota_df["variant"] == "Full"].copy()
        print("\n=== DTLZ: MAESTRO-MO (LLM) vs ZERO-LLM CONTROLS (FULL-ARCHIVE / FINAL-POP MATCHED) ===")
        comp_rows = []
        for ctrl_name in ("Rule-Based", "Random-Policy"):
            csub = df_ctrl[df_ctrl["variant"] == ctrl_name]
            for metric, c_col, f_col, hib in (
                ("igd_plus", "igd_plus", "igd_returned", False),
                ("hv", "hv", "hv_returned", True),
            ):
                mrows = []
                for (d, p), grp in csub.groupby(["n_var", "problem"], sort=True):
                    g_c = grp.sort_values("seed")
                    g_f = full_df[(full_df["n_var"] == d) & (full_df["problem"] == p)].sort_values("seed")
                    if len(g_c) != len(g_f):
                        continue
                    diff = (g_f[f_col].to_numpy() - g_c[c_col].to_numpy()) if hib else (g_c[c_col].to_numpy() - g_f[f_col].to_numpy())
                    nz = diff[np.abs(diff) > 1e-15]
                    pval = float(wilcoxon(nz).pvalue) if nz.size else 1.0
                    med = float(np.median(diff))
                    mrows.append({
                        "control": ctrl_name, "metric": metric, "n_var": d, "problem": p,
                        "ctrl_mean": g_c[c_col].mean(), "ctrl_std": g_c[c_col].std(ddof=1),
                        "full_mean": g_f[f_col].mean(), "full_std": g_f[f_col].std(ddof=1),
                        "median_full_adv": med, "p_raw": pval,
                    })
                mdf = pd.DataFrame(mrows)
                mdf["p_holm"] = _holm(mdf["p_raw"].to_numpy())
                mdf["sign_raw"] = ["=" if (p >= 0.05 or abs(m) <= 1e-15) else ("-" if m > 0 else "+") for p, m in zip(mdf["p_raw"], mdf["median_full_adv"])]
                mdf["sign_holm"] = ["=" if (p >= 0.05 or abs(m) <= 1e-15) else ("-" if m > 0 else "+") for p, m in zip(mdf["p_holm"], mdf["median_full_adv"])]
                comp_rows.append(mdf)
                vc_r = mdf["sign_raw"].value_counts()
                vc_h = mdf["sign_holm"].value_counts()
                print(
                    f"  vs {ctrl_name:13s} | {metric:8s} | Unadj W/T/L={vc_r.get('-',0)}/{vc_r.get('=',0)}/{vc_r.get('+',0)} "
                    f"| Holm W/T/L={vc_h.get('-',0)}/{vc_h.get('=',0)}/{vc_h.get('+',0)}"
                )
        pd.concat(comp_rows, ignore_index=True).to_csv(OUT_DIR / "dtlz_llm_vs_controls.csv", index=False)

    # AUV controls
    auv_ckpt = OUT_DIR / "auv_controls_checkpoint.jsonl"
    done_auv = {}
    if auv_ckpt.exists():
        for line in auv_ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_auv[(r["problem"], r["variant"], r["seed"])] = r
    auv_jobs = [
        (p, v, s)
        for v in ("Rule-Based", "Random-Policy")
        for p in ("AUV-Path3D", "AUV-HullMDO")
        for s in range(args.runs)
        if (p, v, s) not in done_auv
    ]
    print(f"\nAUV control jobs to run: {len(auv_jobs)} (cached: {len(done_auv)})", flush=True)
    if auv_jobs:
        with open(auv_ckpt, "a", encoding="utf-8") as fh, ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_auv_job, j) for j in auv_jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                done_auv[(r["problem"], r["variant"], r["seed"])] = r
                fh.write(json.dumps(r) + "\n")
                if i % 25 == 0 or i == len(auv_jobs):
                    fh.flush()
                    print(f"  AUV progress: {i}/{len(auv_jobs)}", flush=True)
    adf = pd.DataFrame(done_auv.values())
    adf.to_csv(OUT_DIR / "auv_controls_raw.csv", index=False)
    print("\n=== AUV CONTROLS SUMMARY ===")
    for (p, v), g in adf.groupby(["problem", "variant"], sort=True):
        print(
            f"  {p:12s} | {v:13s} | HV={g['hv'].mean():.4f} ({g['hv'].std():.4f}) "
            f"| IGD+={g['igd_plus'].mean():.4f} | Feas={int(g['n_feasible'].sum())}/625 ({g['feas_rate'].mean()*100:.1f}%) "
            f"| fHV={g['feas_hv'].mean():.4f} | Time={g['runtime_sec'].mean():.2f}s"
        )

    if not args.skip_wfg_smoke:
        _run_wfg_smoke()


if __name__ == "__main__":
    main()
