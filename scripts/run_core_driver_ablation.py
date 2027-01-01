"""Zero-API core driver attribution ablation for LG-CoEvo across DTLZ1-7 (30D) and DTLZ2/4/5 (50D).

Isolates four non-LLM core components under strict paired 100-LHS initialization
and symmetric 600-FE full-archive selection (25 solutions):
  1. LG-CoEvo    : unmodified Rule-Based reference
  2. No-TailCap  : disable upper-tail Winsorization (Q_0.92 + 0.25 * span)
  3. Local-NW    : lock general surrogate family to local_nw (blocks hybrid/GP/trend/partition switching)
  4. Matern52-GP : lock general surrogate family to matern52_gp (blocks hybrid GP+trend/RBF blending & switching)
  5. Fixed-Ref   : lock selection_strategy='asf_nsga3' and reference_bias=0.0 (blocks active-manifold relocation)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "core_driver_ablation"
SUPP_DIR = ROOT.parent / "paper" / "supplement"
REPO_DATA_DIR = ROOT / "supplementary_data"

sys.path.insert(0, str(ROOT))
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

VARIANTS = ("LG-CoEvo", "No-TailCap", "Local-NW", "Matern52-GP", "Fixed-Ref")
INSTANCES = [
    ("DTLZ1", 30), ("DTLZ2", 30), ("DTLZ3", 30), ("DTLZ4", 30),
    ("DTLZ5", 30), ("DTLZ6", 30), ("DTLZ7", 30),
    ("DTLZ2", 50), ("DTLZ4", 50), ("DTLZ5", 50),
]


def initialize():
    global np, torch, RuleBasedBackend, UnifiedAgentController, ReliabilityDispatcher
    global StateAwareRAG, DTLZ_PROBLEMS, SPECIALIST_TRACKS
    global _DTLZRecordingProblem, _select_result_set, _igd_plus, _normalized_hv, _benchmark_reference
    global AdaptiveEvoXRunner, DriverInstrumented
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    from multiagent_saea.agents.backend import RuleBasedBackend
    from multiagent_saea.agents.controller import UnifiedAgentController, ReliabilityDispatcher
    from multiagent_saea.agents.rag import StateAwareRAG
    from multiagent_saea.experiments.metrics import _benchmark_reference, _igd_plus, _normalized_hv, _select_result_set
    from multiagent_saea.experiments.protocol import DTLZ_PROBLEMS
    from multiagent_saea.experiments.sota_comparison import _DTLZRecordingProblem
    from multiagent_saea.optimization.nsga2 import BudgetedNSGA3
    from multiagent_saea.runtime.types import SPECIALIST_TRACKS
    from multiagent_saea.runtime.workflow import AdaptiveEvoXRunner

    torch.set_num_threads(1)
    torch.set_default_device("cpu")

    class DriverInstrumented(BudgetedNSGA3):
        locked_family: str | None = None
        lock_fixed_ref: bool = False
        _family_obs: list[str]

        def _enforce_driver_locks(self) -> None:
            if self.locked_family is not None:
                self.policy_state = replace(self.policy_state, surrogate_family=self.locked_family)
                self._policy_anchor = replace(self._policy_anchor, surrogate_family=self.locked_family)
                self.surrogate.surrogate_family = self.locked_family
                self.surrogate._fit_signature = None
            if self.lock_fixed_ref:
                self.policy_state = replace(
                    self.policy_state,
                    selection_strategy="asf_nsga3",
                    reference_bias=0.0,
                )
                self._policy_anchor = replace(
                    self._policy_anchor,
                    selection_strategy="asf_nsga3",
                    reference_bias=0.0,
                )

        def _sync_policy_state(self) -> None:
            self._enforce_driver_locks()
            super()._sync_policy_state()
            self._enforce_driver_locks()

        def apply_action(self, action, trust_rate: float = 1.0):
            res = super().apply_action(action, trust_rate=trust_rate)
            self._enforce_driver_locks()
            return res

        def _arbitrate_surrogate_action(self, action, *args, **kwargs):
            if self.locked_family is not None:
                action = super()._arbitrate_surrogate_action(action, *args, **kwargs)
                self._enforce_driver_locks()
                return action
            return super()._arbitrate_surrogate_action(action, *args, **kwargs)

        def _select_coordinated_portfolio_batch(self, *args, **kwargs):
            self._enforce_driver_locks()
            self._family_obs.append(str(self.surrogate.surrogate_family))
            return super()._select_coordinated_portfolio_batch(*args, **kwargs)


def digest(array) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def run(job):
    problem, dim, seed, variant = job
    np.random.seed(seed)
    torch.manual_seed(seed)
    inner = DTLZ_PROBLEMS[problem](d=dim, m=4)
    rec = _DTLZRecordingProblem(inner)

    alg = DriverInstrumented(
        pop_size=50, n_objs=4, lb=torch.zeros(dim), ub=torch.ones(dim),
        offspring_pool_size=100, exact_batch_size=25, initial_evaluation_size=100,
        max_true_evaluations=600, use_surrogate=True, selection_mode="adaptive_nsga3",
        allow_formula_innovation=True, use_coordinated_portfolio=True,
        use_episodic_memory=True, adaptive_batch_size=True, initial_sampling="lhs", initial_seed=seed,
    )
    alg._family_obs = []

    if variant == "No-TailCap":
        alg.surrogate.enable_upper_tail_cap = False
    elif variant == "Local-NW":
        alg.locked_family = "local_nw"
    elif variant == "Matern52-GP":
        alg.locked_family = "matern52_gp"
    elif variant == "Fixed-Ref":
        alg.lock_fixed_ref = True

    if alg.locked_family is not None:
        orig_cfg = alg.surrogate.configure_architecture
        locked_fam = alg.locked_family

        def _locked_configure_architecture(*, surrogate_family=None, **kw):
            return orig_cfg(surrogate_family=locked_fam, **kw)

        alg.surrogate.configure_architecture = _locked_configure_architecture
        alg._enforce_driver_locks()
    elif alg.lock_fixed_ref:
        alg._enforce_driver_locks()

    backend = RuleBasedBackend()
    ctrl = UnifiedAgentController(
        backend=backend, rag=StateAwareRAG(include_priors=True, enable_online=True),
        dispatcher=ReliabilityDispatcher(0.55, 0.55, 0.50, include_population_track=True),
        innovation_mode="innovate", refresh_period=4, arbiter_period=1,
        adaptive_coordination=True, budget_equalization=True,
        specialist_tracks=SPECIALIST_TRACKS, use_coordinator_agent=True,
        structure_mode="dual_synthesis", allow_population_innovation=True,
    )
    runner = AdaptiveEvoXRunner(
        alg, rec, ctrl, dispatch_interval=50, device="cpu",
        trial_evaluations=25, trial_reject_threshold=0.0, formula_trial_reject_threshold=0.0,
        policy_update_rate=0.65,
    )
    t0 = time.perf_counter()
    runner.run(20)
    duration = time.perf_counter() - t0
    live = runner.algorithm

    X, Y = rec.stacked_history()
    assert X.shape == (600, dim) and Y.shape == (600, 4)
    selected = _select_result_set(X, Y, 25)
    pf = inner.pf().detach().cpu().to(dtype=Y.dtype)
    ref = _benchmark_reference(type(inner), dim, 4)
    igd = float(_igd_plus(selected, pf))
    hv = float(_normalized_hv(selected.numpy(), ref))

    batches = list(live.effective_batch_sizes)
    assert sum(batches) == 500 and set(batches) <= {5, 25}
    assert np.isfinite([hv, igd]).all()
    assert backend.usage_snapshot()["calls"] == 0

    if variant == "No-TailCap":
        assert live.surrogate.enable_upper_tail_cap is False
    elif variant == "Local-NW":
        assert live.surrogate.surrogate_family == "local_nw"
        assert set(live._family_obs) <= {"local_nw"}
    elif variant == "Matern52-GP":
        assert live.surrogate.surrogate_family == "matern52_gp"
        assert set(live._family_obs) <= {"matern52_gp"}
    elif variant == "Fixed-Ref":
        assert live.policy_state.selection_strategy == "asf_nsga3"
        assert float(live.policy_state.reference_bias) == 0.0

    X_np, Y_np = X.numpy(), Y.numpy()
    fam_counts = {}
    for fm in live._family_obs:
        fam_counts[fm] = fam_counts.get(fm, 0) + 1
    return dict(
        problem=problem,
        n_var=dim,
        n_objs=4,
        seed=seed,
        variant=variant,
        true_evaluations=len(X_np),
        llm_calls=0,
        hv=hv,
        igd_plus=igd,
        runtime_sec=round(duration, 4),
        batches_5=batches.count(5),
        batches_25=batches.count(25),
        final_family=str(live.surrogate.surrogate_family),
        families_used=json.dumps(fam_counts, sort_keys=True),
        final_strategy=str(live.policy_state.selection_strategy),
        final_ref_bias=round(float(live.policy_state.reference_bias), 4),
        init_digest=digest(X_np[:100]),
        archive_digest=digest(np.column_stack([X_np, Y_np])),
    )


def summarize_stats(rows):
    import numpy as np
    from scipy.stats import wilcoxon

    by_key = {(r["problem"], int(r["n_var"]), int(r["seed"]), r["variant"]): r for r in rows}
    raw_tests = []
    for variant in ("No-TailCap", "Local-NW", "Matern52-GP", "Fixed-Ref"):
        for metric in ("igd_plus", "hv"):
            fam_tests = []
            for problem, dim in INSTANCES:
                v_vals = np.array([float(by_key[(problem, dim, s, variant)][metric]) for s in range(10)])
                r_vals = np.array([float(by_key[(problem, dim, s, "LG-CoEvo")][metric]) for s in range(10)])
                # Positive adv means variant is better than LG-CoEvo
                adv = (r_vals - v_vals) if metric == "igd_plus" else (v_vals - r_vals)
                nz = adv[np.abs(adv) > 1e-15]
                if nz.size == 0:
                    p_raw = 1.0
                    med_adv = 0.0
                    r_rb = 0.0
                    sign_raw = "="
                else:
                    res = wilcoxon(nz, alternative="two-sided")
                    p_raw = float(res.pvalue)
                    med_adv = float(np.median(adv))
                    # rank-biserial correlation
                    ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
                    w_plus = float(ranks[nz > 0].sum())
                    w_total = float(ranks.sum())
                    r_rb = (2.0 * w_plus / w_total - 1.0) if w_total > 0 else 0.0
                    if p_raw < 0.05:
                        sign_raw = "+" if med_adv > 0 else ("-" if med_adv < 0 else "=")
                    else:
                        sign_raw = "="
                fam_tests.append(dict(
                    variant=variant,
                    metric=metric,
                    problem=problem,
                    n_var=dim,
                    var_mean=float(v_vals.mean()),
                    var_std=float(v_vals.std(ddof=1)),
                    ref_mean=float(r_vals.mean()),
                    ref_std=float(r_vals.std(ddof=1)),
                    median_var_adv=med_adv,
                    rank_biserial=r_rb,
                    p_raw=p_raw,
                    sign_raw=sign_raw,
                ))
            # Holm-Bonferroni within each (variant, metric) family of 10 instances
            m = len(fam_tests)
            order = sorted(range(m), key=lambda idx: fam_tests[idx]["p_raw"])
            running_max = 0.0
            for rank_i, idx in enumerate(order):
                adj = min(1.0, fam_tests[idx]["p_raw"] * (m - rank_i))
                running_max = max(running_max, adj)
                fam_tests[idx]["p_holm"] = running_max
                if running_max < 0.05:
                    med_adv = fam_tests[idx]["median_var_adv"]
                    fam_tests[idx]["sign_holm"] = "+" if med_adv > 0 else ("-" if med_adv < 0 else "=")
                else:
                    fam_tests[idx]["sign_holm"] = "="
            raw_tests.extend(fam_tests)
    return raw_tests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--sync", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    stream = OUT / "checkpoint.jsonl"
    done = {}
    if not args.pilot and stream.exists():
        for line in stream.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["problem"], r["n_var"], r["seed"], r["variant"])
            done[k] = r

    if args.pilot:
        jobs = [(p, d, 0, v) for p, d in [("DTLZ1", 30), ("DTLZ2", 30), ("DTLZ4", 30), ("DTLZ7", 30)] for v in VARIANTS]
    else:
        jobs = [(p, d, s, v) for s in range(args.seeds) for p, d in INSTANCES for v in VARIANTS]

    pending = [k for k in jobs if k not in done]
    print(f"jobs={len(jobs)} remaining={len(pending)} workers={args.workers} pilot={args.pilot}", flush=True)
    t_start = time.monotonic()

    if pending:
        mode = "w" if args.pilot else "a"
        pilot_results = {}
        with (stream.open(mode, encoding="utf8") if not args.pilot else open(os.devnull, "w")) as out, ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize
        ) as pool:
            futures = {pool.submit(run, k): k for k in pending}
            for i, f in enumerate(as_completed(futures), 1):
                k = futures[f]
                r = f.result()
                if args.pilot:
                    pilot_results[k] = r
                    print(f"PILOT {i}/{len(pending)} {k}: igd={r['igd_plus']:.4f} hv={r['hv']:.4f} fam={r['final_family']} strat={r['final_strategy']} t={r['runtime_sec']}s", flush=True)
                else:
                    out.write(json.dumps(r, allow_nan=False) + "\n")
                    out.flush()
                    done[k] = r
                    if i % 25 == 0 or i == len(pending):
                        print(f"{i}/{len(pending)} {k} elapsed={time.monotonic()-t_start:.1f}s last_t={r['runtime_sec']}s", flush=True)
        if args.pilot:
            # Verify identical LHS init and check archive changes vs LG-CoEvo
            for p, d in [("DTLZ1", 30), ("DTLZ2", 30), ("DTLZ4", 30), ("DTLZ7", 30)]:
                ref = pilot_results[(p, d, 0, "LG-CoEvo")]
                for v in VARIANTS[1:]:
                    cur = pilot_results[(p, d, 0, v)]
                    assert cur["init_digest"] == ref["init_digest"], f"Init mismatch for {p} {d} {v}"
                    changed = cur["archive_digest"] != ref["archive_digest"]
                    print(f"  CHECK {p} {d}D {v}: changed={changed} igd_diff={cur['igd_plus']-ref['igd_plus']:+.4f} ref_fam={ref['families_used']}", flush=True)
            return

    # Verify identical LHS initialization across all 5 variants for every (problem, dim, seed)
    for p, d in INSTANCES:
        for s in range(args.seeds):
            ref_d = done[(p, d, s, "LG-CoEvo")]["init_digest"]
            for v in VARIANTS[1:]:
                assert done[(p, d, s, v)]["init_digest"] == ref_d, f"Init mismatch {p} {d} {s} {v}"

    ordered_rows = [done[k] for k in jobs]
    raw_csv = OUT / "core_driver_raw.csv"
    with raw_csv.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ordered_rows[0].keys()))
        w.writeheader()
        w.writerows(ordered_rows)

    tests = summarize_stats(ordered_rows)
    stat_csv = OUT / "core_driver_wilcoxon_holm.csv"
    with stat_csv.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0].keys()))
        w.writeheader()
        w.writerows(tests)

    print(f"Wrote {raw_csv} ({len(ordered_rows)} rows) and {stat_csv} ({len(tests)} rows)", flush=True)
    for v in ("No-TailCap", "Local-NW", "Matern52-GP", "Fixed-Ref"):
        for m in ("igd_plus", "hv"):
            sub = [t for t in tests if t["variant"] == v and t["metric"] == m]
            ph = sum(t["sign_holm"] == "+" for t in sub)
            th = sum(t["sign_holm"] == "=" for t in sub)
            nh = sum(t["sign_holm"] == "-" for t in sub)
            pr = sum(t["sign_raw"] == "+" for t in sub)
            tr = sum(t["sign_raw"] == "=" for t in sub)
            nr = sum(t["sign_raw"] == "-" for t in sub)
            print(f"  {v:12s} {m:8s} | Holm +/=/- = {ph}/{th}/{nh} | raw = {pr}/{tr}/{nr}", flush=True)

    if args.sync:
        for dst in (SUPP_DIR, REPO_DATA_DIR):
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(raw_csv, dst / raw_csv.name)
            shutil.copy2(stat_csv, dst / stat_csv.name)
            print(f"Synced CSVs to {dst}", flush=True)


if __name__ == "__main__":
    main()
