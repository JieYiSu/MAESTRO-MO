"""Verify the matched rule-only panel and report two-sided signed-rank tests."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from build_submission_package import _holm
from run_backbone_ablation import INSTANCES, OUT, VARIANTS, digest


def check_runs(data, archives):
    keys = ["problem", "n_var", "seed", "variant"]
    expected = {(p, d, s, v) for p, d in INSTANCES for s in range(10) for v in VARIANTS}
    assert len(data) == len(expected) and set(data[keys].itertuples(index=False, name=None)) == expected
    assert data.groupby(keys[:3]).init_digest.nunique().eq(1).all()
    assert not data.isnull().any().any()
    assert np.isfinite(data[["igd_plus", "hv"]].values).all()
    assert data.n_objs.eq(4).all() and data.true_evaluations.eq(600).all() and data.llm_calls.eq(0).all()
    assert (data.batches_5 * 5 + data.batches_25 * 25).eq(500).all()
    assert data.loc[data.variant == "Fixed-5", "batches_5"].eq(100).all()
    assert data.loc[data.variant == "Fixed-25", "batches_25"].eq(20).all()
    assert data.loc[data.variant == "Isotropic", "ard_objectives"].eq(0).all()
    assert data.loc[data.variant == "Scalar-infill", "directional_batches"].eq(0).all()
    assert data.loc[data.variant == "Fixed-APD", "inner_dir"].eq(0).all()
    n = data.batches_5 + data.batches_25
    assert (data.inner_apd + data.inner_dir <= n).all()
    assert (data.directional_batches <= n).all() and (data.ard_batches <= data.directional_batches).all()
    assert data.ard_objectives.between(data.ard_batches, 4 * data.ard_batches).all()
    if archives:
        starts = {}
        for r in data.itertuples():
            key = (r.problem, r.n_var, r.seed)
            file = f"{r.problem}_{r.n_var}_{r.seed:02d}_{r.variant}.npz"
            with np.load(OUT / "archives" / file) as z:
                x, y, batches, result = z["X"], z["Y"], z["batches"], z["selected"]
            assert x.shape == (600, r.n_var) and y.shape == (600, 4) and result.shape == (25, 4)
            assert np.isfinite(x).all() and np.isfinite(y).all()
            assert digest(x[:100]) == r.init_digest and digest(np.column_stack((x, y))) == r.archive_digest
            assert starts.setdefault(key, digest(y[:100])) == digest(y[:100])
            assert (result[:, None, :] == y[None, :, :]).all(axis=2).any(axis=1).all()
            assert set(batches) <= {5, 25} and (batches == 5).sum() == r.batches_5
            assert (batches == 25).sum() == r.batches_25


def recompute_endpoints(data):
    """Truncate each archived trajectory again, then recalculate both metrics."""
    import run_backbone_ablation as run

    run.initialize()
    for (problem, dim), runs in data.groupby(["problem", "n_var"]):
        is_wfg = problem.startswith("WFG")
        if is_wfg:
            task = run.WFGProblemWrapper(problem, d=dim, m=4)
            front = run.torch.from_numpy(task.pf(1024)).double()
            ref = task.hv_ref_point
        else:
            task = run.DTLZ_PROBLEMS[problem](d=dim, m=4)
            front = task.pf().detach().cpu()
            ref = run._benchmark_reference(type(task), dim, 4)
        for r in runs.itertuples():
            name = f"{problem}_{dim}_{r.seed:02d}_{r.variant}.npz"
            with np.load(OUT / "archives" / name) as z:
                x, y, saved = z["X"], z["Y"], z["selected"]
            if is_wfg:
                chosen = run.torch.from_numpy(y[run._select_result_indices(y, 25)]).double()
            else:
                chosen = run._select_result_set(run.torch.from_numpy(x), run.torch.from_numpy(y), 25)
            np.testing.assert_array_equal(chosen.numpy(), saved)
            distance = run._igd_plus(chosen, front.to(dtype=chosen.dtype))
            volume = run._normalized_hv(chosen.numpy(), ref)
            np.testing.assert_allclose([distance, volume], [r.igd_plus, r.hv], atol=1e-12, rtol=1e-12)
        print("Recomputed", problem, dim, len(runs), flush=True)


def summarize(data):
    rows = []
    for (problem, d), runs in data.groupby(["problem", "n_var"]):
        runs = runs.set_index(["variant", "seed"]).sort_index()
        ref = runs.loc[VARIANTS[0]]
        for v in VARIANTS[1:]:
            alt = runs.loc[v]
            changed = ref.archive_digest.ne(alt.archive_digest)
            for metric, direction in (("igd_plus", -1), ("hv", 1)):
                delta = (alt[metric] - ref[metric]) * direction
                assert delta.loc[~changed].abs().le(1e-15).all()
                diff = delta[delta.abs() > 1e-15].to_numpy()
                p, effect = 1.0, np.nan
                if diff.size:
                    p = wilcoxon(diff, alternative="two-sided").pvalue
                    ranks = rankdata(np.abs(diff))
                    effect = np.dot(ranks, np.sign(diff)) / ranks.sum()
                rows.append(dict(problem=problem, n_var=d, metric=metric, reference=VARIANTS[0],
                                 comparator=v, n_pairs=len(delta), n_nonzero=len(diff),
                                 n_changed_archives=changed.sum(), reference_mean=ref[metric].mean(),
                                 reference_sd=ref[metric].std(), comparator_mean=alt[metric].mean(),
                                 comparator_sd=alt[metric].std(), median_advantage=delta.median(),
                                 rank_biserial=effect, p_raw=p))
    out = pd.DataFrame(rows)
    family = out.groupby(["comparator", "metric"])["p_raw"]
    out["family_size"] = family.transform("size")
    assert out.family_size.eq(8).all()
    out["p_holm"] = family.transform(lambda ps: _holm(ps.to_numpy()))
    for field in ["raw", "holm"]:
        reject = out["p_" + field] < .05
        out["sign_" + field] = np.select(
            [reject & (out.median_advantage > 1e-15), reject & (out.median_advantage < -1e-15)],
            ["+", "-"], default="=")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=OUT / "backbone_raw.csv")
    parser.add_argument("--check-archives", action="store_true")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    raw = pd.read_csv(args.raw)
    check_runs(raw, args.check_archives or args.recompute)
    if args.recompute:
        recompute_endpoints(raw)
    result = summarize(raw)
    result.to_csv(args.raw.with_name("backbone_wilcoxon_holm.csv"), index=False)
    print("Validated", len(raw), "runs and", len(result), "comparisons.")
    print(result.loc[result.p_holm < .05].to_string(index=False))
