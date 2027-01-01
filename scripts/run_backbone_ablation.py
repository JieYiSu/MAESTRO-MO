"""Paired, CPU-only single-intervention experiments. No network backend is constructed."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "backbone_ablation"
sys.path.insert(0, str(ROOT))
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

VARIANTS = ("Rule-Based", "Fixed-5", "Fixed-25", "Isotropic", "Scalar-infill", "Fixed-APD")
# Mechanism panel: smooth, biased, disconnected across three dimensions,
# and three out-of-family tasks including the observed nonseparable failure.
INSTANCES = [("WFG1",30), ("DTLZ7",30), ("WFG9",30), ("DTLZ7",10),
             ("DTLZ2",30), ("DTLZ4",30), ("WFG6",30), ("DTLZ7",50)]


def initialize():
    global np, torch, RuleBasedBackend, UnifiedAgentController, ReliabilityDispatcher
    global StateAwareRAG, DTLZ_PROBLEMS, WFGProblemWrapper, SPECIALIST_TRACKS
    global _DTLZRecordingProblem, _RecordingProblem, _select_result_indices
    global _select_result_set, _igd_plus, _normalized_hv, _benchmark_reference
    global AdaptiveEvoXRunner, Instrumented
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    from multiagent_saea.agents.backend import RuleBasedBackend
    from multiagent_saea.agents.controller import UnifiedAgentController, ReliabilityDispatcher
    from multiagent_saea.agents.rag import StateAwareRAG
    from multiagent_saea.experiments.engineering_benchmark import _RecordingProblem, _select_result_indices
    from multiagent_saea.experiments.sota_comparison import _DTLZRecordingProblem
    from multiagent_saea.experiments.metrics import _benchmark_reference, _igd_plus, _normalized_hv, _select_result_set
    from multiagent_saea.experiments.protocol import DTLZ_PROBLEMS
    from multiagent_saea.optimization.nsga2 import BudgetedNSGA3
    from multiagent_saea.problems.wfg_wrapper import WFGProblemWrapper
    from multiagent_saea.runtime.types import SPECIALIST_TRACKS
    from multiagent_saea.runtime.workflow import AdaptiveEvoXRunner
    torch.set_num_threads(1)
    torch.set_default_device("cpu")

    class Instrumented(BudgetedNSGA3):
        fixed_q = 0
        directional_inner = 0
        inner_calls = 0
        directional_batches = 0
        ard_batches = 0
        ard_objectives = 0

        def _choose_adaptive_subbatch_size(self, remaining_step_budget):
            if self.fixed_q:
                return min(self.fixed_q, remaining_step_budget)
            return super()._choose_adaptive_subbatch_size(remaining_step_budget)

        def _surrogate_inner_evolve(self, gen1_offspring):
            self.inner_calls += 1
            return super()._surrogate_inner_evolve(gen1_offspring)

        def _surrogate_inner_evolve_dirhv(self, gen1_offspring):
            self.directional_inner += 1
            return super()._surrogate_inner_evolve_dirhv(gen1_offspring)

        def _select_coordinated_portfolio_batch(self, *args, **kwargs):
            if self._count_formula_activation and self._last_dirhv_ei_matrix is not None:
                self.directional_batches += 1
                count = len(self.surrogate._eb_cache.get("ard_specs", {}))
                self.ard_batches += int(count > 0)
                self.ard_objectives += count
            return super()._select_coordinated_portfolio_batch(*args, **kwargs)


def digest(array):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def run(job):
    problem, dim, seed, variant = job
    np.random.seed(seed)
    torch.manual_seed(seed)
    is_wfg = problem.startswith("WFG")
    if is_wfg:
        inner = WFGProblemWrapper(problem, d=dim, m=4)
        rec = _RecordingProblem(inner)
        ref = inner.hv_ref_point
        pf = torch.from_numpy(inner.pf(1024)).double()
    else:
        inner = DTLZ_PROBLEMS[problem](d=dim, m=4)
        rec = _DTLZRecordingProblem(inner)
    alg = Instrumented(
        pop_size=50, n_objs=4, lb=torch.zeros(dim), ub=torch.ones(dim),
        offspring_pool_size=100, exact_batch_size=25, initial_evaluation_size=100,
        max_true_evaluations=600, use_surrogate=True, selection_mode="adaptive_nsga3",
        allow_formula_innovation=True, use_coordinated_portfolio=True,
        use_episodic_memory=True, adaptive_batch_size=True, initial_sampling="lhs", initial_seed=seed)
    alg.fixed_q = {"Fixed-5": 5, "Fixed-25": 25}.get(variant, 0)
    alg.enable_directional_inner = variant != "Fixed-APD"
    alg.enable_directional_infill = variant != "Scalar-infill"
    alg.surrogate.enable_directional_ard = variant != "Isotropic"
    backend = RuleBasedBackend()
    ctrl = UnifiedAgentController(
        backend=backend, rag=StateAwareRAG(include_priors=True, enable_online=True),
        dispatcher=ReliabilityDispatcher(0.55, 0.55, 0.50, include_population_track=True),
        innovation_mode="innovate", refresh_period=4, arbiter_period=1,
        adaptive_coordination=True, budget_equalization=True,
        specialist_tracks=SPECIALIST_TRACKS, use_coordinator_agent=True,
        structure_mode="dual_synthesis", allow_population_innovation=True)
    runner = AdaptiveEvoXRunner(alg, rec, ctrl, dispatch_interval=50, device="cpu",
        trial_evaluations=25, trial_reject_threshold=0.0, formula_trial_reject_threshold=0.0,
        policy_update_rate=0.65)
    t0 = time.perf_counter()
    runner.run(20)
    duration = time.perf_counter() - t0
    live = runner.algorithm
    X, Y = rec.stacked_history()
    assert X.shape == (600, dim) and Y.shape == (600, 4)
    if is_wfg:
        result = Y[_select_result_indices(Y, 25)]
        igd = float(_igd_plus(torch.from_numpy(result).double(), pf))
    else:
        selected = _select_result_set(X, Y, 25)
        pf = inner.pf().detach().cpu().to(dtype=Y.dtype)
        ref = _benchmark_reference(type(inner), dim, 4)
        igd = float(_igd_plus(selected, pf))
        result = selected.numpy()
        X, Y = X.numpy(), Y.numpy()
    hv = float(_normalized_hv(result, ref))
    batches = list(live.effective_batch_sizes)
    assert sum(batches) == 500 and set(batches) <= {5, 25}
    assert not alg.fixed_q or set(batches) == {alg.fixed_q}
    assert variant != "Isotropic" or not live.ard_batches
    assert variant != "Fixed-APD" or not live.directional_inner
    assert variant != "Scalar-infill" or not live.directional_batches
    assert np.isfinite([hv, igd]).all() and result.shape == (25, 4)
    assert backend.usage_snapshot()["calls"] == 0
    name = f"{problem}_{dim}_{seed:02d}_{variant}"
    np.savez_compressed(OUT / "archives" / name, X=X, Y=Y, selected=result, batches=batches)
    return dict(problem=problem, n_var=dim, n_objs=4, seed=seed, variant=variant,
        true_evaluations=len(X), llm_calls=0, hv=hv, igd_plus=igd, runtime_sec=round(duration, 5),
        batches_5=batches.count(5), batches_25=batches.count(25),
        inner_apd=live.inner_calls-live.directional_inner, inner_dir=live.directional_inner,
        directional_batches=live.directional_batches, ard_batches=live.ard_batches,
        ard_objectives=live.ard_objectives, init_digest=digest(X[:100]),
        archive_digest=digest(np.column_stack([X, Y])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    (OUT / "archives").mkdir(exist_ok=True, parents=True)
    stream = OUT / "checkpoint.jsonl"
    done = {}
    if stream.exists():
        for line in stream.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            k = (r["problem"], r["n_var"], r["seed"], r["variant"])
            assert k not in done
            done[k] = r
    jobs = [(p, d, seed, v) for seed in range(args.seeds) for p,d in INSTANCES for v in VARIANTS]
    if args.pilot:
        jobs = [(p,d,0,v) for p,d in [("DTLZ2",30),("WFG6",30),("DTLZ7",50)] for v in VARIANTS]
    pending = [k for k in jobs if k not in done]
    print(f"jobs={len(jobs)} remaining={len(pending)} workers={args.workers}", flush=True)
    start = time.monotonic()
    if pending:
        with stream.open("a", encoding="utf8") as out, ProcessPoolExecutor(
                max_workers=args.workers, initializer=initialize) as pool:
            futures = {pool.submit(run, k): k for k in pending}
            try:
                for i,f in enumerate(as_completed(futures), 1):
                    k = futures[f]
                    r = f.result()
                    out.write(json.dumps(r, allow_nan=False)+"\n")
                    out.flush()
                    done[k] = r
                    if i % 20 == 0 or args.pilot or i == len(pending):
                        print(i,len(pending), k,round(time.monotonic()-start,1),r["runtime_sec"],flush=True)
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
    if not args.pilot:
        with (OUT / "backbone_raw.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(done[jobs[0]]))
            writer.writeheader()
            writer.writerows(done[k] for k in jobs)


if __name__ == "__main__":
    main()
