"""Zero-cost revision audits computed directly from existing experimental checkpoints.

Outputs saved to outputs/revision_audits/:
1. dtlz_full_archive_summary.csv & dtlz_full_archive_wilcoxon_effects.csv
   - Symmetric full-archive FE-600 comparison for all 6 algorithms (RVMM..MAESTRO-MO)
   - Paired Wilcoxon signed-rank p, Holm-adjusted p_holm (family=105), median diff,
     rank-biserial effect size r_rb, bootstrap 95% CI (2000 resamples), HV saturation flag
2. auv_per_seed_metrics.csv, auv_feasibility_summary.csv, auv_pf_path3d.csv, auv_pf_hullmdo.csv
   - Exact reproduction check of Table III HV & IGD+ from returned 25 solutions
   - Per-seed feasibility rate, feasible-only HV (0 if no feasible point), feasible-only IGD+
   - Paired Wilcoxon tests on per-seed feasibility rate and feasible-only HV
3. action_activation_and_memory_summary.csv & full_variance_sota_vs_ablation.csv
   - Formula expression attempts/activations/real trial evals, population restructures,
     LOO rejections, trial accept/rollback/partial-rollback, M1/M2 retrievals, residual rectifications
   - Independent-run variance comparing SOTA Full vs Ablation Full (same config)
4. sensitivity_holm_verification.csv
   - Exact raw p & Holm-adjusted p across 24 tests for both IGD+ and HV
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiagent_saea.problems import engineering_reference_point
from multiagent_saea.problems.auv_path3d import AUVPath3DProblem
from multiagent_saea.problems.auv_hull_mdo import AUVHullMDOProblem
from multiagent_saea.experiments.metrics import _igd_plus, _normalized_hv, _pareto_fronts
import torch


OUT_DIR = ROOT / "outputs" / "revision_audits"
SOTA_CKPT = ROOT / "outputs" / "sota_comparison_v45_lhs100_m4_r25" / "checkpoint.jsonl"
ABL_DIR = ROOT / "outputs" / "ablation_suite_llm_v47_final_lhs100_m4_r25"
AUV_CKPT = ROOT / "outputs" / "auv_engineering_v45_r25" / "checkpoint.jsonl"
SENS_CSV = ROOT / "outputs" / "sensitivity_v47_r10" / "raw_results.csv"

BASELINES = ("RVMM", "DirHV-EGO", "EM-SAEA", "SAMOEA-TL2M", "LLM-SAEA")
ALL_ALGS = (*BASELINES, "Full")


def _holm_adjust(p_values: np.ndarray) -> np.ndarray:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def _wilcoxon_pair(comp: np.ndarray, full: np.ndarray, higher_is_better: bool, rng: np.random.Generator) -> dict:
    # diff_full_adv > 0 means Full is better
    diff_adv = (full - comp) if higher_is_better else (comp - full)
    nz = diff_adv[np.abs(diff_adv) > 1e-15]
    if nz.size == 0:
        p = 1.0
        r_rb = 0.0
    else:
        res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        p = float(res.pvalue)
        # Rank-biserial correlation: (W+ - W-) / total_rank_sum; positive means Full better
        ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
        w_pos = float(np.sum(ranks[nz > 0]))
        w_neg = float(np.sum(ranks[nz < 0]))
        total = w_pos + w_neg
        r_rb = (w_pos - w_neg) / total if total > 0 else 0.0
    med_adv = float(np.median(diff_adv))
    boots = rng.choice(diff_adv, size=(2000, len(diff_adv)), replace=True)
    b_meds = np.median(boots, axis=1)
    ci_lo, ci_hi = float(np.percentile(b_meds, 2.5)), float(np.percentile(b_meds, 97.5))
    return {
        "p_raw": p,
        "median_full_advantage": med_adv,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "rank_biserial": r_rb,
        "n_pairs": int(len(diff_adv)),
        "n_nonzero": int(nz.size),
    }


def _sign(p: float, med_full_adv: float, alpha: float = 0.05) -> str:
    # Perspective of comparator relative to Full:
    # '+' = comparator better, '-' = comparator worse (Full wins), '=' = tie
    if p >= alpha or abs(med_full_adv) <= 1e-15:
        return "="
    return "-" if med_full_adv > 0 else "+"


def audit_dtlz_full_archive(rng: np.random.Generator) -> None:
    rows = []
    with open(SOTA_CKPT, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            hv_hist = r.get("hv_history") or {}
            igd_hist = r.get("igd_plus_history") or {}
            if isinstance(hv_hist, dict) and hv_hist:
                k_max = str(max(int(k) for k in hv_hist.keys()))
                hv_arch = float(hv_hist[k_max])
            elif isinstance(hv_hist, list) and hv_hist:
                hv_arch = float(hv_hist[-1])
            else:
                hv_arch = float(r["hv"])
            if isinstance(igd_hist, dict) and igd_hist:
                k_max = str(max(int(k) for k in igd_hist.keys()))
                igd_arch = float(igd_hist[k_max])
            elif isinstance(igd_hist, list) and igd_hist:
                igd_arch = float(igd_hist[-1])
            else:
                igd_arch = float(r["igd_plus"])
            rows.append({
                "n_var": int(r["n_var"]),
                "problem": str(r["problem"]),
                "variant": str(r["variant"]),
                "seed": int(r["seed"]),
                "hv_returned": float(r["hv"]),
                "igd_returned": float(r["igd_plus"]),
                "hv_archive": hv_arch,
                "igd_archive": igd_arch,
                "runtime_sec": float(r["runtime_sec"]),
                "llm_calls": int(r.get("llm_calls", 0)),
                "tokens": int(r.get("llm_prompt_tokens", 0)) + int(r.get("llm_completion_tokens", 0)),
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "dtlz_per_seed_full_archive.csv", index=False)

    summary_rows = []
    test_rows = []
    for (d, prob), grp in df.groupby(["n_var", "problem"], sort=True):
        hv_means = grp.groupby("variant")["hv_archive"].mean()
        hv_sat = bool((hv_means.max() - hv_means.min()) < 0.002)
        for v in ALL_ALGS:
            sub = grp[grp["variant"] == v]
            summary_rows.append({
                "n_var": d, "problem": prob, "variant": v,
                "igd_archive_mean": sub["igd_archive"].mean(),
                "igd_archive_std": sub["igd_archive"].std(ddof=1),
                "hv_archive_mean": sub["hv_archive"].mean(),
                "hv_archive_std": sub["hv_archive"].std(ddof=1),
                "hv_saturated_lt_0p002": hv_sat,
                "runtime_mean": sub["runtime_sec"].mean(),
                "tokens_mean": sub["tokens"].mean(),
            })
        full_df = grp[grp["variant"] == "Full"].sort_values("seed")
        for b in BASELINES:
            comp_df = grp[grp["variant"] == b].sort_values("seed")
            assert list(full_df["seed"]) == list(comp_df["seed"])
            for metric, col, hib in (("igd_plus", "igd_archive", False), ("hv", "hv_archive", True)):
                st = _wilcoxon_pair(comp_df[col].to_numpy(), full_df[col].to_numpy(), hib, rng)
                test_rows.append({
                    "metric": metric, "n_var": d, "problem": prob, "comparator": b,
                    "comp_mean": float(comp_df[col].mean()), "full_mean": float(full_df[col].mean()),
                    "hv_saturated_lt_0p002": hv_sat if metric == "hv" else False,
                    **st,
                })

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "dtlz_full_archive_summary.csv", index=False)
    tdf = pd.DataFrame(test_rows)
    for metric in ("igd_plus", "hv"):
        mask = tdf["metric"] == metric
        p_adj = _holm_adjust(tdf.loc[mask, "p_raw"].to_numpy())
        tdf.loc[mask, "p_holm"] = p_adj
        tdf.loc[mask, "sign_raw"] = [
            _sign(p, m) for p, m in zip(tdf.loc[mask, "p_raw"], tdf.loc[mask, "median_full_advantage"])
        ]
        tdf.loc[mask, "sign_holm"] = [
            _sign(p, m) for p, m in zip(p_adj, tdf.loc[mask, "median_full_advantage"])
        ]
    tdf.to_csv(OUT_DIR / "dtlz_full_archive_wilcoxon_effects.csv", index=False)

    print("=== DTLZ FULL-ARCHIVE (FE=600) SUMMARY ===")
    for metric in ("igd_plus", "hv"):
        sub = tdf[tdf["metric"] == metric]
        for label, col in (("Unadj", "sign_raw"), ("Holm ", "sign_holm")):
            vc = sub[col].value_counts()
            print(f"  {metric:8s} [{label}]: Full wins(-)={vc.get('-',0)}, ties(=)={vc.get('=',0)}, losses(+)={vc.get('+',0)}")
        if metric == "hv":
            ns = sub[sub["hv_saturated_lt_0p002"]]["problem"].nunique()
            sat_pairs = sub[sub["hv_saturated_lt_0p002"]]
            print(f"  HV saturated (<0.002 spread) method-instance pairs: {len(sat_pairs)} (Full wins unadj={(sat_pairs['sign_raw']=='-').sum()}, Holm={(sat_pairs['sign_holm']=='-').sum()})")


def _auv_feasibility_flags(problem_name: str, x_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (primary_feasible_mask, strict_payload_mask) for each solution in x_np."""
    if problem_name == "AUV-Path3D":
        prob = AUVPath3DProblem()
        ok = []
        for row in x_np:
            d = prob.decode_trajectory(row)
            ok.append(
                bool(
                    float(np.min(d["obs_clearance"])) >= 0.0
                    and float(np.min(d["bed_clearance"])) >= 12.0
                    and float(np.min(d["mid"][:, 2])) >= 10.0
                )
            )
        arr = np.asarray(ok, dtype=bool)
        return arr, arr
    prob = AUVHullMDOProblem()
    struct_ok = []
    both_ok = []
    for row in x_np:
        d = prob.decode_design(row)
        s_ok = bool(
            4.5 <= d["fineness"] <= 11.5
            and d["struct_ratio"] <= 0.62
            and d["sf_yield"] >= 1.8
            and d["sf_buckling"] >= 1.8
        )
        v_ok = bool(s_ok and d["payload_vol_m3"] >= 0.85)
        struct_ok.append(s_ok)
        both_ok.append(v_ok)
    return np.asarray(struct_ok, dtype=bool), np.asarray(both_ok, dtype=bool)


def audit_auv_feasibility(rng: np.random.Generator) -> None:
    recs = [json.loads(l) for l in open(AUV_CKPT, encoding="utf-8") if l.strip()]
    hv_refs = {
        "AUV-Path3D": engineering_reference_point("AUV-Path3D"),
        "AUV-HullMDO": engineering_reference_point("AUV-HullMDO"),
    }

    # Build pooled nondominated front from returned 25 sets
    pf_info = {}
    for prob_name in ("AUV-Path3D", "AUV-HullMDO"):
        sub = [r for r in recs if r["problem"] == prob_name]
        stacked = np.vstack([np.asarray(r["result_y"], dtype=np.float64) for r in sub])
        fronts = _pareto_fronts(torch.from_numpy(stacked))
        pf_np = stacked[fronts[0]] if fronts else stacked
        lo = np.min(pf_np, axis=0)
        span = np.maximum(np.max(pf_np, axis=0) - lo, 1e-8)
        pf_info[prob_name] = (pf_np, lo, span)
        slug = "path3d" if prob_name == "AUV-Path3D" else "hullmdo"
        pd.DataFrame(pf_np, columns=[f"f{i+1}" for i in range(pf_np.shape[1])]).to_csv(
            OUT_DIR / f"auv_pf_{slug}.csv", index=False
        )

    per_seed = []
    for r in recs:
        prob_name = str(r["problem"])
        x_np = np.asarray(r["result_x"], dtype=np.float64)
        y_np = np.asarray(r["result_y"], dtype=np.float64)
        feas_prim, feas_strict = _auv_feasibility_flags(prob_name, x_np)
        pf_np, lo, span = pf_info[prob_name]
        y_t = torch.from_numpy((y_np - lo) / span).double()
        pf_t = torch.from_numpy((pf_np - lo) / span).double()
        repro_igd = float(_igd_plus(y_t, pf_t))
        repro_hv = float(_normalized_hv(torch.from_numpy(y_np).double(), hv_refs[prob_name]))

        if feas_prim.any():
            y_f = torch.from_numpy(y_np[feas_prim]).double()
            feas_hv = float(_normalized_hv(y_f, hv_refs[prob_name]))
            y_ft = torch.from_numpy((y_np[feas_prim] - lo) / span).double()
            feas_igd = float(_igd_plus(y_ft, pf_t))
        else:
            feas_hv = 0.0
            feas_igd = float("nan")

        per_seed.append({
            "problem": prob_name, "variant": str(r["variant"]), "seed": int(r["seed"]),
            "hv_stored": float(r["hv"]), "hv_repro": repro_hv,
            "igd_repro": repro_igd,
            "n_returned": len(y_np),
            "n_feasible": int(feas_prim.sum()),
            "n_strict_feasible": int(feas_strict.sum()),
            "feas_rate": float(feas_prim.mean()),
            "strict_feas_rate": float(feas_strict.mean()),
            "has_feasible_seed": bool(feas_prim.any()),
            "feas_hv": feas_hv,
            "feas_igd_plus": feas_igd,
            "runtime_sec": float(r["runtime_sec"]),
        })

    pdf = pd.DataFrame(per_seed).sort_values(["problem", "variant", "seed"])
    pdf.to_csv(OUT_DIR / "auv_per_seed_metrics.csv", index=False)

    print("\n=== AUV FEASIBILITY & FEASIBLE-ONLY METRICS ===")
    sum_rows = []
    for prob_name in ("AUV-Path3D", "AUV-HullMDO"):
        grp = pdf[pdf["problem"] == prob_name]
        full_df = grp[grp["variant"] == "Full"].sort_values("seed")
        print(f"\n  [{prob_name}]")
        for v in ALL_ALGS:
            sub = grp[grp["variant"] == v].sort_values("seed")
            hv_diff_max = float(np.max(np.abs(sub["hv_stored"].to_numpy() - sub["hv_repro"].to_numpy())))
            fr_sign = "---"
            fhv_sign = "---"
            if v != "Full":
                st_fr = _wilcoxon_pair(sub["feas_rate"].to_numpy(), full_df["feas_rate"].to_numpy(), True, rng)
                st_fhv = _wilcoxon_pair(sub["feas_hv"].to_numpy(), full_df["feas_hv"].to_numpy(), True, rng)
                fr_sign = f"{_sign(st_fr['p_raw'], st_fr['median_full_advantage'])} (p={st_fr['p_raw']:.4g})"
                fhv_sign = f"{_sign(st_fhv['p_raw'], st_fhv['median_full_advantage'])} (p={st_fhv['p_raw']:.4g})"
            row = {
                "problem": prob_name, "variant": v,
                "hv_mean": sub["hv_repro"].mean(), "hv_std": sub["hv_repro"].std(ddof=1),
                "hv_max_repro_diff": hv_diff_max,
                "igd_mean": sub["igd_repro"].mean(), "igd_std": sub["igd_repro"].std(ddof=1),
                "feas_total": int(sub["n_feasible"].sum()),
                "strict_feas_total": int(sub["n_strict_feasible"].sum()),
                "feas_rate_mean": sub["feas_rate"].mean(),
                "feas_rate_std": sub["feas_rate"].std(ddof=1),
                "seeds_with_feasible": int(sub["has_feasible_seed"].sum()),
                "feas_hv_mean": sub["feas_hv"].mean(), "feas_hv_std": sub["feas_hv"].std(ddof=1),
                "feas_igd_mean": float(sub["feas_igd_plus"].dropna().mean()) if sub["feas_igd_plus"].notna().any() else float("nan"),
                "feas_rate_vs_full": fr_sign, "feas_hv_vs_full": fhv_sign,
            }
            sum_rows.append(row)
            print(
                f"    {v:12s} | HV={row['hv_mean']:.4f} | IGD+={row['igd_mean']:.4f} "
                f"| Feas={row['feas_total']:3d}/625 ({row['feas_rate_mean']*100:5.1f}%, {row['seeds_with_feasible']:2d}/25 seeds, strict={row['strict_feas_total']}) "
                f"| fHV={row['feas_hv_mean']:.4f} [{fhv_sign}] | fIGD+={row['feas_igd_mean']:.4f}"
            )
    pd.DataFrame(sum_rows).to_csv(OUT_DIR / "auv_feasibility_summary.csv", index=False)


def audit_activation_and_variance() -> None:
    print("\n=== ACTION ACTIVATION, TRIALS & MEMORY TELEMETRY (ABLATION FULL, 525 RUNS) ===")
    fa = pd.read_csv(ABL_DIR / "formula_activation_summary.csv")
    pt = pd.read_csv(ABL_DIR / "policy_trial_summary.csv")
    pr = pd.read_csv(ABL_DIR / "population_restructure_summary.csv")
    fa_f = fa[fa["variant"] == "Full"]
    pt_f = pt[pt["variant"] == "Full"]
    pr_f = pr[pr["variant"] == "Full"]
    stats = {
        "formula_attempts_total": int(fa_f["formula_activation_attempts_sum"].sum()),
        "formula_effective_total": int(fa_f["formula_effective_activations_sum"].sum()),
        "formula_effective_rate_mean": float(fa_f["formula_effective_activation_rate_mean"].mean()),
        "formula_real_trial_evals_total": int(fa_f["formula_real_trial_evaluations_sum"].sum()),
        "pop_restructure_attempts_total": int(pr_f["population_restructure_attempts_sum"].sum()),
        "pop_restructure_effective_total": int(pr_f["population_restructure_effective_sum"].sum()),
        "ref_dir_parent_calls_total": int(pr_f["reference_direction_parent_calls_sum"].sum()),
        "policy_trials_total": int(pt_f["policy_trials_sum"].sum()),
        "accepted_trials_total": int(pt_f["accepted_trials_sum"].sum()),
        "rollback_trials_total": int(pt_f["rollback_trials_sum"].sum()),
        "partial_rollbacks_total": int(pt_f["partial_rollbacks_sum"].sum()),
        "loo_arbitration_calls_total": int(pt_f["loo_arbitration_calls_sum"].sum()),
        "loo_model_rejections_total": int(pt_f["loo_model_rejections_sum"].sum()),
        "online_memory_retrievals_total": int(pt_f["online_memory_retrievals_sum"].sum()),
        "memory_fusions_total": int(pt_f["memory_fusions_sum"].sum()),
        "memory_param_changes_total": int(pt_f["memory_parameter_changes_sum"].sum()),
        "coordinated_memory_records_total": int(pt_f["coordinated_memory_records_sum"].sum()),
        "episodic_residual_rectifications_total": int(pt_f["episodic_residual_rectifications_sum"].sum()),
        "episodic_transition_offspring_total": int(pt_f["episodic_transition_offspring_sum"].sum()),
    }
    for k, v in stats.items():
        print(f"  {k}: {v}")
    pd.DataFrame([stats]).to_csv(OUT_DIR / "action_activation_and_memory_summary.csv", index=False)

    # Compare SOTA Full vs Ablation Full independent LLM runs
    sota_df = pd.read_csv(OUT_DIR / "dtlz_per_seed_full_archive.csv")
    abl_df = pd.read_csv(ABL_DIR / "raw_results.csv")
    s_f = sota_df[sota_df["variant"] == "Full"].groupby(["n_var", "problem"])["igd_returned"].agg(["mean", "std"]).reset_index()
    a_f = abl_df[abl_df["variant"] == "Full"].groupby(["n_var", "problem"])["igd_plus"].agg(["mean", "std"]).reset_index()
    m = s_f.merge(a_f, on=["n_var", "problem"], suffixes=("_sota", "_abl"))
    m["abs_diff"] = (m["mean_sota"] - m["mean_abl"]).abs()
    m["rel_diff_pct"] = 100.0 * m["abs_diff"] / np.maximum(m["mean_sota"], 1e-8)
    m.to_csv(OUT_DIR / "full_variance_sota_vs_ablation.csv", index=False)
    r50 = m[(m["n_var"] == 50) & (m["problem"] == "DTLZ2")].iloc[0]
    print(f"  50D DTLZ2 Full SOTA vs Ablation mean IGD+: {r50['mean_sota']:.4f} vs {r50['mean_abl']:.4f} (rel diff={r50['rel_diff_pct']:.1f}%)")


def audit_sensitivity_holm() -> None:
    df = pd.read_csv(SENS_CSV)
    # Identify default config label
    print("\n=== SENSITIVITY HOLM VERIFICATION (24 TESTS PER METRIC) ===")
    print("  Columns:", list(df.columns))
    print("  Configs:", sorted(df["config_id"].unique()) if "config_id" in df.columns else sorted(df.iloc[:, 0].unique()))
    if "config_id" not in df.columns:
        return
    default_id = [c for c in df["config_id"].unique() if "12" in str(c) and "0.65" in str(c)]
    if not default_id:
        default_id = [c for c in df["config_id"].unique() if "Tr4" in str(c) and "0.65" in str(c)]
    if not default_id:
        return
    d_id = default_id[0]
    rows = []
    for metric in ("igd_plus", "hv"):
        hib = metric == "hv"
        m_rows = []
        for (n_var, prob), grp in df.groupby(["n_var", "problem"], sort=True):
            ref = grp[grp["config_id"] == d_id].sort_values("seed")
            for cid in sorted(grp["config_id"].unique()):
                if cid == d_id:
                    continue
                cur = grp[grp["config_id"] == cid].sort_values("seed")
                diff = (ref[metric].to_numpy() - cur[metric].to_numpy()) if hib else (cur[metric].to_numpy() - ref[metric].to_numpy())
                nz = diff[np.abs(diff) > 1e-15]
                p = float(wilcoxon(nz).pvalue) if nz.size else 1.0
                m_rows.append({"metric": metric, "n_var": n_var, "problem": prob, "config_id": cid, "p_raw": p, "cur_mean": cur[metric].mean(), "def_mean": ref[metric].mean()})
        mdf = pd.DataFrame(m_rows)
        mdf["p_holm"] = _holm_adjust(mdf["p_raw"].to_numpy())
        rows.append(mdf)
        sig = mdf[mdf["p_holm"] < 0.05]
        print(f"  {metric} Holm<0.05 count: {len(sig)} / {len(mdf)}")
        for _, r in sig.iterrows():
            print(f"    SIG: {r['n_var']}D {r['problem']} {r['config_id']}: cur={r['cur_mean']:.4f} vs def={r['def_mean']:.4f} p={r['p_raw']:.6f} p_holm={r['p_holm']:.6f}")
    pd.concat(rows, ignore_index=True).to_csv(OUT_DIR / "sensitivity_holm_verification.csv", index=False)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261230)
    audit_dtlz_full_archive(rng)
    audit_auv_feasibility(rng)
    audit_activation_and_variance()
    audit_sensitivity_holm()
    print(f"\nSaved all audit CSVs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
