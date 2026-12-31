"""Synchronize ALL submission CSV deliverables into paper/supplement/.

Generates:
1. paper/supplement/paired_tests.csv (unified schema: study,problem,D,metric,comparator,p,median_advantage,sign,p_holm)
   covering: main_full_archive, rule_vs_sota_full_archive, controls_full_archive, wfg_equal_budget,
   clean_llm_ablations, prompt_decontamination, ablation, sensitivity, threshold_sensitivity, auv_overall, auv_feasible.
2. paper/supplement/design_checks.csv (all 6 SOTA/Full methods + Rule-Based & Random-Policy note).
3. Copies dtlz_full_archive_wilcoxon_effects.csv, full_variance_sota_vs_ablation.csv,
   auv_pf_path3d.csv, auv_pf_hullmdo.csv, wfg_wilcoxon_holm.csv, dtlz_rule_vs_sota_full_archive.csv,
   dtlz_controls_vs_full_archive.csv, and prompt_decontamination_wilcoxon_holm.csv.
"""

from __future__ import annotations

import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SUPP = ROOT.parent / "paper" / "supplement"


def _holm(ps: np.ndarray) -> np.ndarray:
    m = len(ps)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(ps)
    adj = np.empty(m, dtype=float)
    rmax = 0.0
    for r, idx in enumerate(order):
        rmax = max(rmax, min(1.0, float(ps[idx]) * (m - r)))
        adj[idx] = rmax
    return adj


def build_paired_tests() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    # 1. main_full_archive (MAESTRO-MO Full vs 5 SOTA, 105 tests/metric; sign of comparator vs Full: + better, = tie, - worse)
    mf = pd.read_csv(OUT / "revision_audits" / "dtlz_full_archive_wilcoxon_effects.csv")
    frames.append(pd.DataFrame({
        "study": "main_full_archive",
        "problem": mf["problem"],
        "D": mf["n_var"],
        "metric": mf["metric"],
        "comparator": mf["comparator"],
        "p": mf["p_raw"],
        "median_advantage": mf["median_full_advantage"],
        "sign": mf["sign_raw"],
        "p_holm": mf["p_holm"],
    }))

    # 2. rule_vs_sota_full_archive (LG-CoEvo Rule-Based vs 5 SOTA, 105 tests/metric; sign of Rule-Based vs comp: + wins, = tie, - loses)
    rs_path = OUT / "revision_controls" / "dtlz_rule_vs_sota_full_archive.csv"
    if rs_path.exists():
        rs = pd.read_csv(rs_path)
        frames.append(pd.DataFrame({
            "study": "rule_vs_sota_full_archive",
            "problem": rs["problem"],
            "D": rs["n_var"],
            "metric": rs["metric"],
            "comparator": rs["comparator"],
            "p": rs["p_raw"],
            "median_advantage": rs["median_rule_adv"],
            "sign": rs["rule_sign_raw"],
            "p_holm": rs["p_holm"],
        }))

    # 3. controls_full_archive (Rule-Based & Random-Policy vs Full on symmetric full-archive)
    cf_path = OUT / "revision_controls" / "dtlz_controls_vs_full_archive.csv"
    if cf_path.exists():
        cf = pd.read_csv(cf_path)
        frames.append(pd.DataFrame({
            "study": "controls_full_archive",
            "problem": cf["problem"],
            "D": cf["n_var"],
            "metric": cf["metric"],
            "comparator": cf["control"],
            "p": cf["p_raw"],
            "median_advantage": cf["median_full_adv"],
            "sign": cf["sign_raw"],
            "p_holm": cf["p_holm"],
        }))

    # 4. wfg_equal_budget
    wf_path = OUT / "wfg_generalization" / "wfg_wilcoxon_holm.csv"
    if wf_path.exists():
        wf = pd.read_csv(wf_path)
        frames.append(pd.DataFrame({
            "study": "wfg_equal_budget",
            "problem": wf["problem"],
            "D": 30,
            "metric": wf["metric"],
            "comparator": wf["comparator"],
            "p": wf["p_raw"],
            "median_advantage": wf["full_mean"] - wf["comp_mean"],
            "sign": wf["sign_raw"],
            "p_holm": wf["p_holm"],
        }))

    # 5. clean_llm_ablations (w/o-Rollback & w/o-Coordinator-Clean vs Full)
    ca_path = OUT / "revision_llm_ablations" / "wilcoxon_holm_vs_full.csv"
    if ca_path.exists():
        ca = pd.read_csv(ca_path)
        frames.append(pd.DataFrame({
            "study": "clean_llm_ablations",
            "problem": ca["problem"],
            "D": ca["n_var"],
            "metric": ca["metric"],
            "comparator": ca["variant"],
            "p": ca["p_raw"],
            "median_advantage": ca["full_mean"] - ca["var_mean"],
            "sign": ca["sign_raw"],
            "p_holm": ca["p_holm"],
        }))

    # 6. prompt_decontamination (Full-CleanPrompt vs original Full, matched seeds 0-9, full-archive)
    pd_path = OUT / "prompt_decontamination" / "wilcoxon_holm.csv"
    if pd_path.exists():
        pd_df = pd.read_csv(pd_path)
        frames.append(pd.DataFrame({
            "study": "prompt_decontamination",
            "problem": pd_df["problem"],
            "D": pd_df["n_var"],
            "metric": pd_df["metric"],
            "comparator": "Full-CleanPrompt_vs_OrigFull",
            "p": pd_df["p_raw"],
            "median_advantage": pd_df["median_clean_adv"],
            "sign": pd_df["sign_raw"],
            "p_holm": pd_df["p_holm"],
        }))

    # 7. Preserve original ablation, sensitivity, and auv entries from existing paired_tests.csv
    old_pt = SUPP / "paired_tests.csv"
    if old_pt.exists():
        op = pd.read_csv(old_pt)
        keep = op[op["study"].isin(["ablation", "sensitivity", "auv"])].copy()
        frames.append(keep)

    # 8. threshold_sensitivity (tau_scale & G_min vs default)
    ts_path = OUT / "threshold_sensitivity" / "raw_results_rule.csv"
    if ts_path.exists():
        ts = pd.read_csv(ts_path)
        trows = []
        for metric, hib in (("igd_plus", False), ("hv", True)):
            pvals, recs = [], []
            for (d, p), grp in ts.groupby(["n_var", "problem"], sort=True):
                dflt = grp[grp["config_id"] == "default"].sort_values("seed")
                for cid in sorted(c for c in grp["config_id"].unique() if c != "default"):
                    cur = grp[grp["config_id"] == cid].sort_values("seed")
                    diff = (dflt[metric].to_numpy() - cur[metric].to_numpy()) if hib else (cur[metric].to_numpy() - dflt[metric].to_numpy())
                    nz = diff[np.abs(diff) > 1e-15]
                    pv = float(wilcoxon(nz).pvalue) if nz.size else 1.0
                    med = float(np.median(diff))
                    sg = "=" if (pv >= 0.05 or abs(med) <= 1e-15) else ("-" if med > 0 else "+")
                    pvals.append(pv)
                    recs.append({"study": "threshold_sensitivity", "problem": p, "D": int(d), "metric": metric, "comparator": cid, "p": pv, "median_advantage": med, "sign": sg})
            adjs = _holm(np.asarray(pvals))
            for r, ah in zip(recs, adjs):
                r["p_holm"] = float(ah)
                trows.append(r)
        frames.append(pd.DataFrame(trows))

    # 9. auv_feasible (feasibility rate and fHV paired tests vs Full)
    af_path = OUT / "revision_audits" / "auv_per_seed_metrics.csv"
    if af_path.exists():
        af = pd.read_csv(af_path)
        arows = []
        for metric in ("feas_rate", "feas_hv"):
            pvals, recs = [], []
            for prob in ("AUV-Path3D", "AUV-HullMDO"):
                d_val = 30 if prob == "AUV-Path3D" else 10
                full_p = af[(af["problem"] == prob) & (af["variant"] == "Full")].sort_values("seed")
                for comp in ("RVMM", "DirHV-EGO", "EM-SAEA", "SAMOEA-TL2M", "LLM-SAEA"):
                    cp = af[(af["problem"] == prob) & (af["variant"] == comp)].sort_values("seed")
                    diff = full_p[metric].to_numpy() - cp[metric].to_numpy()
                    nz = diff[np.abs(diff) > 1e-15]
                    pv = float(wilcoxon(nz).pvalue) if nz.size else 1.0
                    med = float(np.median(diff))
                    sg = "=" if (pv >= 0.05 or abs(med) <= 1e-15) else ("-" if med > 0 else "+")
                    pvals.append(pv)
                    recs.append({"study": "auv_feasible", "problem": prob, "D": d_val, "metric": metric, "comparator": comp, "p": pv, "median_advantage": med, "sign": sg})
            adjs = _holm(np.asarray(pvals))
            for r, ah in zip(recs, adjs):
                r["p_holm"] = float(ah)
                arows.append(r)
        frames.append(pd.DataFrame(arows))

    all_df = pd.concat(frames, ignore_index=True)
    all_df = all_df[["study", "problem", "D", "metric", "comparator", "p", "median_advantage", "sign", "p_holm"]]
    return all_df


def main() -> None:
    SUPP.mkdir(parents=True, exist_ok=True)
    # 1. Unified paired_tests.csv
    pt = build_paired_tests()
    pt.to_csv(SUPP / "paired_tests.csv", index=False)
    print(f"Wrote paired_tests.csv: {len(pt)} rows")
    print(pt["study"].value_counts().to_string())

    # 2. Copy supporting audit & new experiment CSVs
    copies = [
        (OUT / "revision_audits" / "dtlz_full_archive_wilcoxon_effects.csv", SUPP / "dtlz_full_archive_wilcoxon_effects.csv"),
        (OUT / "revision_audits" / "dtlz_full_archive_summary.csv", SUPP / "dtlz_full_archive_summary.csv"),
        (OUT / "revision_audits" / "full_variance_sota_vs_ablation.csv", SUPP / "full_variance_sota_vs_ablation.csv"),
        (OUT / "revision_audits" / "auv_feasibility_summary.csv", SUPP / "auv_feasibility_summary.csv"),
        (OUT / "revision_audits" / "auv_per_seed_metrics.csv", SUPP / "auv_per_seed_metrics.csv"),
        (OUT / "revision_audits" / "auv_pf_path3d.csv", SUPP / "auv_pf_path3d.csv"),
        (OUT / "revision_audits" / "auv_pf_hullmdo.csv", SUPP / "auv_pf_hullmdo.csv"),
        (OUT / "revision_audits" / "action_activation_and_memory_summary.csv", SUPP / "action_activation_and_memory_summary.csv"),
        (OUT / "revision_audits" / "sensitivity_holm_verification.csv", SUPP / "sensitivity_holm_verification.csv"),
        (OUT / "revision_controls" / "dtlz_controls_vs_full_archive.csv", SUPP / "dtlz_controls_vs_full_archive.csv"),
        (OUT / "revision_controls" / "dtlz_rule_vs_sota_full_archive.csv", SUPP / "dtlz_rule_vs_sota_full_archive.csv"),
        (OUT / "revision_controls" / "auv_controls_raw.csv", SUPP / "auv_controls_raw.csv"),
        (OUT / "wfg_generalization" / "raw_results.csv", SUPP / "wfg_raw_results.csv"),
        (OUT / "wfg_generalization" / "wfg_wilcoxon_holm.csv", SUPP / "wfg_wilcoxon_holm.csv"),
        (OUT / "revision_llm_ablations" / "raw_results.csv", SUPP / "clean_llm_ablations_raw.csv"),
        (OUT / "revision_llm_ablations" / "wilcoxon_holm_vs_full.csv", SUPP / "clean_llm_ablations_wilcoxon_holm.csv"),
        (OUT / "threshold_sensitivity" / "raw_results_rule.csv", SUPP / "threshold_sensitivity_raw.csv"),
        (OUT / "prompt_decontamination" / "raw_results.csv", SUPP / "prompt_decontamination_raw.csv"),
        (OUT / "prompt_decontamination" / "wilcoxon_holm.csv", SUPP / "prompt_decontamination_wilcoxon_holm.csv"),
    ]
    for src, dst in copies:
        if src.exists():
            shutil.copy2(src, dst)
            print(f"  Copied {dst.name} ({dst.stat().st_size:,} bytes)")
        else:
            print(f"  MISSING (skipped): {src}")


if __name__ == "__main__":
    main()
