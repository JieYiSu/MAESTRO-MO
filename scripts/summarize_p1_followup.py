"""Paired P1 comparisons. Can also reproduce the statistics from the released CSVs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from run_p1_followup import OUT, read_checkpoint, all_jobs
from run_backbone_ablation import ROOT, INSTANCES, digest
from build_submission_package import _holm

ORIGINAL = ROOT / "outputs"
BASELINES = ("RVMM", "DirHV-EGO", "EM-SAEA", "SAMOEA-TL2M", "LLM-SAEA")
LABELS = {"llm": "LLM-param", "rule": "Rule-param", "random": "Random-param"}
WFG = ["WFG1", "WFG4", "WFG6", "WFG7", "WFG9"]
KEY = ["problem", "n_var", "seed"]


def verify_keys(frame, tasks, n, methods):
    want = {(p, d, s, m) for p, d in tasks for s in range(n) for m in methods}
    got = set(frame[KEY + ["variant"]].itertuples(index=False, name=None))
    assert len(frame) == len(want) and got == want
    assert np.isfinite(frame[["igd_plus", "hv"]].to_numpy()).all()
    assert frame.true_evaluations.eq(600).all() and frame.n_objs.eq(4).all()


def prepare():
    records = read_checkpoint()
    assert set(records) == set(all_jobs())
    gate = pd.DataFrame([r for r in records.values() if r["variant"] == "Gate-off"])
    gate = gate.sort_values(KEY)
    for r in gate.itertuples():
        name = f"{r.problem}_{r.n_var}_{r.seed:02d}_"
        with np.load(OUT / "archives" / (name + "Gate-off.npz")) as a:
            x, y, b, sel = a["X"], a["Y"], a["batches"], a["selected"]
        assert x.shape == (600, r.n_var) and y.shape == (600, 4) and sel.shape == (25, 4)
        assert digest(x[:100]) == r.init_digest and digest(np.column_stack([x,y])) == r.archive_digest
        assert len(b) == 20 and (b == 25).all()
        for ref in ("Fixed-25", "Rule-Based"):
            path = ORIGINAL / "backbone_ablation" / "archives" / (name + ref + ".npz")
            with np.load(path) as a:
                np.testing.assert_array_equal(x[:100], a["X"][:100])
                np.testing.assert_array_equal(y[:100], a["Y"][:100])
                if ref == "Fixed-25":
                    np.testing.assert_array_equal(b, a["batches"])
    local = pd.DataFrame([r for r in records.values() if r["variant"] == "w/o-Innovation"])
    source = ORIGINAL / "ablation_suite_llm_v47_final_lhs100_m4_r25"
    # Read the individual original checkpoints and check the consolidated file.
    historical = pd.DataFrame([json.loads(line) for d in (10,30,50)
                                for line in (source / f"nvar_{d}" / "checkpoint.jsonl").read_text(
                                    encoding="utf8").splitlines()])
    historical = historical.loc[historical.variant == "w/o-Innovation"].copy()
    stored = pd.read_csv(source / "raw_results.csv", float_precision="round_trip")
    stored = stored.loc[stored.variant == "w/o-Innovation"].copy()
    cols = KEY + ["hv","igd_plus","backend_mode","llm_calls","accepted_trials","rollback_trials"]
    pd.testing.assert_frame_equal(historical[cols].sort_values(KEY).reset_index(drop=True),
                                  stored[cols].sort_values(KEY).reset_index(drop=True), check_dtype=False)
    historical["source"] = "original_w/o-Innovation"
    local["source"] = "local_followup"
    combined = pd.concat([historical, local], ignore_index=True)
    combined["variant"] = combined.backend_mode.map(LABELS)
    fields = KEY + ["variant","source","backend_mode","ablation_version","n_objs","initial_sampling",
              "initial_evaluations","iterations","exact_batch_size","true_evaluations","number_of_results",
              "innovation_mode","selection_mode","structure_mode","allow_formula_innovation",
              "allow_population_innovation","use_prior_rag","use_online_rag","adaptive_coordination",
              "budget_equalization","dispatches","coordinator_calls","agent_refreshes","agent_request_slots",
              "trial_slot_evaluations","policy_trial_evaluations","policy_trial_reject_threshold",
              "formula_trial_reject_threshold","policy_update_rate","llm_refresh_period","llm_arbiter_period",
              "formula_activation_attempts","formula_effective_activations","operator_formula_active",
              "acquisition_formula_active","population_restructure_attempts","final_surrogate_family",
              "final_selection_strategy","final_acquisition_mode","mean_effective_batch_size",
              "accepted_trials","rollback_trials","partial_rollbacks","policy_trials",
              "llm_calls","llm_failures","llm_cache_hits","llm_prompt_tokens","llm_completion_tokens",
              "igd_plus","hv"]
    common = combined[fields].sort_values(KEY + ["variant"])
    validate_common(common)
    common.to_csv(OUT / "common_action_raw.csv", index=False)
    gate.to_csv(OUT / "gate_off_raw.csv", index=False)


def validate_common(raw):
    verify_keys(raw, [(f"DTLZ{i}", d) for i in range(1,8) for d in (10,30,50)], 25, LABELS.values())
    assert raw.ablation_version.nunique() == 1 and not raw.isna().any().any()
    assert raw.variant.eq(raw.backend_mode.map(LABELS)).all()
    assert raw.llm_calls.eq(12 * raw.backend_mode.eq("llm")).all()
    assert (raw.policy_trials == raw.accepted_trials + raw.rollback_trials).all()
    assert raw.trial_slot_evaluations.map(json.loads).map(lambda x: x == [100,300,500]).all()
    settings = dict(initial_sampling="lhs", initial_evaluations=100, iterations=20, exact_batch_size=25,
        number_of_results=25, innovation_mode="parameter_tuning", selection_mode="nsga3",
        structure_mode="parameter_only", allow_formula_innovation=False, allow_population_innovation=False,
        use_prior_rag=True, use_online_rag=True, adaptive_coordination=True, budget_equalization=True,
        dispatches=10, coordinator_calls=3, agent_refreshes=3, agent_request_slots=12,
        policy_trial_evaluations=25, policy_trial_reject_threshold=0, formula_trial_reject_threshold=0,
        policy_update_rate=.65, llm_refresh_period=4, llm_arbiter_period=1,
        formula_activation_attempts=0, formula_effective_activations=0, operator_formula_active=False,
        acquisition_formula_active=False, population_restructure_attempts=0,
        final_surrogate_family="local_nw", llm_failures=0, llm_cache_hits=0)
    for field, value in settings.items():
        assert raw[field].eq(value).all(), (field, raw[field].unique())


def contrasts(raw, pairs, n, family_size):
    rows = []
    for (p,d), block in raw.groupby(["problem","n_var"]):
        runs = block.set_index(["variant","seed"]).sort_index()
        for ref, comp, group in pairs:
            a,b = runs.loc[ref], runs.loc[comp]
            assert list(a.index) == list(b.index) == list(range(n))
            for metric, orientation in (("igd_plus",-1),("hv",1)):
                delta = (b[metric] - a[metric]).to_numpy() * orientation
                nonzero = delta[np.abs(delta)>1e-15]
                prob, rb = 1., np.nan
                if len(nonzero):
                    ranks = rankdata(abs(nonzero))
                    rb = np.sign(nonzero) @ ranks / ranks.sum()
                    prob = float(wilcoxon(nonzero, alternative="two-sided").pvalue)
                row = dict(problem=p, n_var=d, metric=metric, reference=ref, comparator=comp,
                       n_pairs=n, n_nonzero=len(nonzero), reference_mean=a[metric].mean(),
                       reference_sd=a[metric].std(), comparator_mean=b[metric].mean(),
                       comparator_sd=b[metric].std(), median_advantage=np.median(delta),
                       rank_biserial=rb, p_raw=prob, family=group)
                if "archive_digest" in block:
                    row["n_changed_archives"] = a.archive_digest.ne(b.archive_digest).sum()
                rows.append(row)
    tests = pd.DataFrame(rows)
    families = tests.groupby(["metric","family"]).p_raw
    tests["family_size"] = families.transform("size")
    assert tests.family_size.eq(family_size).all()
    tests["p_holm"] = families.transform(lambda x: _holm(x.to_numpy()))
    for label in ["raw","holm"]:
        ok = tests["p_"+label] < .05
        tests["sign_"+label] = np.select([ok & (tests.median_advantage>1e-15),
                                          ok & (tests.median_advantage< -1e-15)], ["+","-"], default="=")
    print(tests.groupby(["reference","metric","comparator"]).sign_holm.value_counts().unstack(fill_value=0))
    print(tests[tests.sign_holm!="="][["problem","n_var","metric","reference","comparator","p_holm","sign_holm"]].to_string(index=False))
    return tests


def summarize(folder=None, only_wfg=False):
    dest = folder or OUT
    def read(path):
        return pd.read_csv(path, float_precision="round_trip")
    wfg = read(folder/"wfg_raw_results.csv" if folder else ORIGINAL/"wfg_generalization/raw_results.csv")
    verify_keys(wfg, [(p,30) for p in WFG],10,(*BASELINES,"Rule-Based","Full"))
    results = contrasts(wfg,[("Rule-Based", x, "baselines") for x in BASELINES],10,25)
    results.to_csv(dest/"wfg_rule_vs_sota.csv",index=False)
    if only_wfg:
        return
    bb = read(folder/"backbone_raw.csv" if folder else ORIGINAL/"backbone_ablation/backbone_raw.csv")
    gate = read(dest/"gate_off_raw.csv")
    ref = bb[bb.variant.isin(["Fixed-25","Rule-Based"])]
    merged = pd.concat([gate,ref],ignore_index=True)
    verify_keys(merged, INSTANCES, 10, ["Gate-off","Rule-Based","Fixed-25"])
    assert merged.groupby(KEY).init_digest.nunique().eq(1).all()
    assert gate[["inner_apd","inner_dir","directional_batches","ard_batches","batches_5","llm_calls"]].eq(0).all().all()
    assert gate.batches_25.eq(20).all()
    results = contrasts(merged, [(x,"Gate-off",x) for x in ("Fixed-25","Rule-Based")],10,8)
    results.to_csv(dest/"gate_off_wilcoxon_holm.csv",index=False)
    raw = read(dest/"common_action_raw.csv")
    validate_common(raw)
    pairs = [("LLM-param","Rule-param"),("LLM-param","Random-param"),("Rule-param","Random-param")]
    results = contrasts(raw, [(a,b,"all_pairs") for a,b in pairs],25,63)
    results.to_csv(dest/"common_action_wilcoxon_holm.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--released", type=Path, help="Recalculate from the directory containing published CSVs")
    parser.add_argument("--wfg-only", action="store_true")
    args = parser.parse_args()
    if not args.released and not args.wfg_only:
        prepare()
    summarize(args.released, args.wfg_only)
