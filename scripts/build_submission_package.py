"""Build the submission tables from paired, per-seed observations.

The signed advantage is always positive for a better comparator. The
reference, multiplicity family and sample size are explicit for every row.
"""

from __future__ import annotations

import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata


def exact_count_test(delta):
    """Exact paired test for rates formed from integer counts out of 25.

    Use doubled midranks and count sign assignments, excluding tied pairs.
    Return the direction of the signed-rank sum for a zero median.
    """
    counts = np.rint(25 * np.asarray(delta)).astype(int)
    np.testing.assert_allclose(counts / 25., delta, atol=1e-12, rtol=0)
    x = counts[counts != 0]
    if not len(x):
        return 1., 0.
    ranks = np.rint(2 * rankdata(abs(x))).astype(int)
    signed = int(np.sign(x) @ ranks)
    freq = np.array([1], dtype=np.int64)
    for r in ranks:
        freq = np.pad(freq, (r, 0)) + np.pad(freq, (0, r))
    extreme = abs(2 * np.arange(len(freq)) - ranks.sum()) >= abs(signed)
    return float(freq[extreme].sum() / freq.sum()), float(signed / ranks.sum())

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
    """Rebuild even on a clean checkout without a previous paired_tests.csv."""
    rows = []
    metrics = ("igd_plus", "hv")
    baselines = ("RVMM", "DirHV-EGO", "EM-SAEA", "SAMOEA-TL2M", "LLM-SAEA")
    controls = ("Rule-Based", "Random-Policy")

    def read(name):
        return pd.read_csv(OUT / name)

    def archive(source):
        return source.rename(columns={"igd_archive": "igd_plus", "hv_archive": "hv"})

    def compare(study, data, ref, methods, n, *, family="baselines",
                by_method=False, endpoints=metrics):
        for (problem, d), group in data.groupby(["problem", "n_var"], sort=True):
            for method in methods:
                pair = group[group.variant.isin([method, ref])]
                if pair.empty or method not in pair.variant.values:
                    raise ValueError(f"Missing {study} {problem} {d} {method}")
                for metric in endpoints:
                    table = pair.pivot(index="seed", columns="variant", values=metric)
                    # Some controls use only the first ten seeds of a 25-run reference.
                    table = table.reindex(range(n))
                    if not np.isfinite(table[[ref, method]].to_numpy()).all():
                        raise ValueError(f"Incomplete {study} {problem} {d} {method} {metric}")
                    advantage = (table[method] - table[ref]).to_numpy()
                    if metric == "igd_plus":
                        advantage = -advantage
                    nonzero = advantage[np.abs(advantage) > 1e-15]
                    p = float(wilcoxon(nonzero, alternative="two-sided").pvalue) if nonzero.size else 1.0
                    med = float(np.median(advantage))
                    direction = med
                    if metric == "strict_rate":
                        p, rb = exact_count_test(advantage)
                        if abs(med) <= 1e-15:
                            direction = rb
                    tag = method if by_method else family
                    rows.append(dict(study=study, problem=problem, D=int(d), metric=metric,
                                     comparator=method, reference=ref, n_pairs=n,
                                     n_nonzero=nonzero.size, median_advantage=med, direction=direction, p=p,
                                     family_id=f"{study}/{tag}/{metric}"))

    dtlz = archive(read("revision_audits/dtlz_per_seed_full_archive.csv"))
    ctrl = archive(read("revision_controls/dtlz_controls_full_archive_raw.csv"))
    common = pd.concat([dtlz, ctrl], ignore_index=True)
    compare("main_full_archive", common, "Full", baselines, 25)
    compare("rule_vs_sota_full_archive", common, "Rule-Based", baselines, 25)
    compare("controls_full_archive", common, "Full", controls, 25, by_method=True)

    wfg = read("wfg_generalization/raw_results.csv")
    compare("wfg_equal_budget", wfg, "Full", baselines, 10)
    compare("wfg_equal_budget", wfg, "Full", ["Rule-Based"], 10, by_method=True)

    ab = read("ablation_suite_llm_v47_final_lhs100_m4_r25/raw_results.csv")
    compare("ablation", ab, "Full", ["w/o-Coordinator", "w/o-Innovation", "w/o-Memory"],
            25, by_method=True)
    for study, runs, reference in (
        ("clean_llm_ablations", read("revision_llm_ablations/raw_results.csv"), ab),
    ):
        keys = ["problem", "n_var"]
        matched = reference[reference.variant == "Full"].merge(runs[keys].drop_duplicates(), on=keys)
        compare(study, pd.concat([matched, runs], ignore_index=True), "Full",
                sorted(runs.variant.unique()), 10, by_method=True)

    for study, path, ref in (
        ("sensitivity", "sensitivity_v47_r10/raw_results.csv", "Tr4_eta0.65"),
        ("threshold_sensitivity", "threshold_sensitivity/raw_results_rule.csv", "default"),
    ):
        runs = read(path).rename(columns={"config_id": "variant"})
        compare(study, runs, ref, sorted(set(runs.variant) - {ref}), 10, family="settings")

    original = read("revision_audits/auv_per_seed_metrics.csv").rename(
        columns={"hv_stored": "hv", "igd_repro": "igd_plus"})
    auv = pd.concat([original, read("revision_controls/auv_controls_raw.csv")], ignore_index=True)
    auv["n_var"] = auv.problem.map({"AUV-Path3D": 30, "AUV-HullMDO": 10})
    for study, endpoints in (("auv", metrics), ("auv_feasible", ("feas_rate", "feas_hv"))):
        compare(study, auv, "Full", baselines, 25, endpoints=endpoints)
        compare(study, auv, "Full", controls, 25, family="controls", endpoints=endpoints)

    compare("backbone_ablation", read("backbone_ablation/backbone_raw.csv"), "Rule-Based",
            ["Fixed-5", "Fixed-25", "Isotropic", "Scalar-infill", "Fixed-APD"], 10, by_method=True)
    def read_exact(name):
        return pd.read_csv(OUT / name, float_precision="round_trip")

    compare("wfg_rule_vs_sota", read_exact("wfg_generalization/raw_results.csv"),
            "Rule-Based", baselines, 10)
    gate = pd.concat([read_exact("backbone_ablation/backbone_raw.csv"),
                      read_exact("p1_followup/gate_off_raw.csv")], ignore_index=True)
    for reference in ("Fixed-25", "Rule-Based"):
        compare("landscape_gate", gate, reference, ["Gate-off"], 10, family=reference)
    # All three pairwise contrasts belong to the same 63-test family per endpoint.
    shared = read_exact("p1_followup/common_action_raw.csv")
    compare("common_action", shared, "LLM-param", ["Rule-param", "Random-param"], 25, family="all_pairs")
    compare("common_action", shared, "Rule-param", ["Random-param"], 25, family="all_pairs")
    feasible = read_exact("p2_review/feasibility_first_raw.csv")
    for reference, alternatives in (("Standard", ["Rerank","Search"]),("Rerank", ["Search"])):
        compare("feasibility_first", feasible, reference, alternatives, 25, family="all_pairs",
                endpoints=("strict_rate","strict_hv"))
    transfer = read_exact("p2_review/model_transfer_raw.csv")
    for reference in ("Full-DeepSeek", "Rule-Based"):
        compare("model_transfer", transfer, reference, ["Second-model"], 10, family="both_references")
    compare("core_driver_ablation", read_exact("core_driver_ablation/core_driver_raw.csv"),
            "LG-CoEvo", ["No-TailCap", "Local-NW", "Matern52-GP", "Fixed-Ref"], 10, by_method=True)
    frame = pd.DataFrame(rows)
    family = frame.groupby("family_id")["p"]
    frame["family_size"] = family.transform("size")
    frame["p_holm"] = family.transform(lambda ps: _holm(ps.to_numpy()))
    for col, label in [("p", "sign"), ("p_holm", "sign_holm")]:
        frame[label] = np.select(
            [(frame[col] < .05) & (frame.direction > 1e-15),
             (frame[col] < .05) & (frame.direction < -1e-15)],
            ["+", "-"], default="=")
    return frame[["study", "problem", "D", "metric", "comparator", "reference",
                  "n_pairs", "n_nonzero", "median_advantage", "p", "sign",
                  "family_id", "family_size", "p_holm", "sign_holm"]]


def main() -> None:
    SUPP.mkdir(parents=True, exist_ok=True)
    # 1. Unified paired_tests.csv
    pt = build_paired_tests()
    pt.to_csv(SUPP / "paired_tests.csv", index=False)
    print(f"Wrote paired_tests.csv: {len(pt)} rows")
    print(pt["study"].value_counts().to_string())

    # 2. Copy supporting audit & new experiment CSVs
    copies = [
        (OUT / "p2_review" / name, SUPP / name)
        for name in ("gate_steps.csv", "failure_diagnostics.csv", "feasibility_first_raw.csv",
                     "feasibility_first_designs.csv", "feasibility_first_tests.csv",
                     "model_transfer_raw.csv", "model_transfer_tests.csv")
    ] + [
        (OUT / "p1_followup" / name, SUPP / name)
        for name in ("gate_off_raw.csv", "gate_off_wilcoxon_holm.csv", "common_action_raw.csv",
                     "common_action_wilcoxon_holm.csv", "wfg_rule_vs_sota.csv")
    ] + [
        (OUT / "backbone_ablation" / name, SUPP / name)
        for name in ("backbone_raw.csv", "backbone_wilcoxon_holm.csv")
    ] + [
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
    ] + [
        (OUT / "core_driver_ablation" / name, SUPP / name)
        for name in ("core_driver_raw.csv", "core_driver_wilcoxon_holm.csv")
    ] + [
        (OUT / "threshold_sensitivity" / "raw_results_rule.csv", SUPP / "threshold_sensitivity_raw.csv"),
    ]
    for src, dst in copies:
        if src.exists():
            shutil.copy2(src, dst)
            print(f"  Copied {dst.name} ({dst.stat().st_size:,} bytes)")
        else:
            print(f"  MISSING (skipped): {src}")


    # Both AUV tables display Holm decisions. Retain the unadjusted tests
    # in explicitly named columns for readers reproducing earlier summaries.
    summary_file = SUPP / "auv_feasibility_summary.csv"
    summary = pd.read_csv(summary_file)
    index = pt[pt.study == "auv_feasible"].set_index(["problem", "comparator", "metric"])
    for metric in ["feas_rate", "feas_hv"]:
        field = metric + "_vs_full"
        summary[field + "_raw"] = summary[field]
        for i, row in summary.iterrows():
            if row["variant"] != "Full":
                test = index.loc[(row["problem"], row["variant"], metric)]
                summary.at[i, field] = f"{test.sign_holm} (p_holm={test.p_holm:.6g})"
    summary.to_csv(summary_file, index=False)

    # The terminal policy flag is distinct from an expression evaluation counter.
    full = pd.read_csv(OUT / "ablation_suite_llm_v47_final_lhs100_m4_r25/raw_results.csv")
    full = full.loc[full.variant == "Full"]
    telemetry_file = SUPP / "action_activation_and_memory_summary.csv"
    telemetry = pd.read_csv(telemetry_file)
    telemetry["formula_effective_rate_pooled"] = (
        full.formula_effective_activations.sum() / full.formula_activation_attempts.sum())
    telemetry["runs_with_final_acquisition_expression"] = int(full.acquisition_formula_active.sum())
    telemetry.to_csv(telemetry_file, index=False)

    # The legacy rule_sign columns describe the reference method. Also supply
    # comparator-oriented signs matching the unified registry.
    rule_file = SUPP / "dtlz_rule_vs_sota_full_archive.csv"
    rule = pd.read_csv(rule_file)
    for kind in ["raw", "holm"]:
        rule["sign_" + kind] = rule["rule_sign_" + kind].map({"+": "-", "-": "+", "=": "="})
    rule.to_csv(rule_file, index=False)

    # Keep the two local submission locations aligned without changing raw results.
    public_data = ROOT / "supplementary_data"
    if public_data.is_dir():
        for name in ["paired_tests.csv", *(dst.name for _, dst in copies)]:
            shutil.copy2(SUPP / name, public_data / name)


if __name__ == "__main__":
    main()
