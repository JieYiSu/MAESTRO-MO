"""Local P1 follow-up. Only rule and seeded random policies are constructed."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import run_backbone_ablation as bb

OUT = bb.ROOT / "outputs" / "p1_followup"
MODES = ("rule", "random")


def initialize():
    global run_one, AblationConfig, RuleBasedBackend, RandomPolicyBackend
    bb.initialize()
    from multiagent_saea.experiments.runner import run_one, AblationConfig
    from multiagent_saea.agents.backend import RuleBasedBackend, RandomPolicyBackend

    # This subclass is used ONLY by bb.run, never by run_one or the main algorithm.
    class GateOff(bb.Instrumented):
        def _is_nonfunnel_multiscale_landscape(self):
            return False

        def _is_discontinuous_or_asymmetric_landscape(self):
            return False

    bb.Instrumented = GateOff
    bb.OUT = OUT


def execute(job):
    problem, d, seed, mode = job
    if mode == "Gate-off":
        row = bb.run(job)
        assert row["batches_5"] == 0 and row["batches_25"] == 20
        assert all(row[k] == 0 for k in ("directional_batches", "inner_dir", "inner_apd", "ard_batches"))
        return row
    assert mode in MODES
    backend = RuleBasedBackend() if mode == "rule" else RandomPolicyBackend(seed)
    cfg = AblationConfig(n_var=d, device="cpu", variants=("w/o-Innovation",), backend_mode=mode,
                         dispatch_interval=50, llm_refresh_period=4, llm_arbiter_period=1,
                         llm_min_request_interval=.35, llm_cache_size=0, llm_max_format_attempts=1,
                         budget_equalization=True, policy_trial_evaluations=25,
                         policy_trial_reject_threshold=0., formula_trial_reject_threshold=0.,
                         policy_update_rate=.65, independent_runs=25, total_evaluations=600,
                         population_size=50, iterations=20, n_objs=4, number_of_results=25)
    row = run_one(problem, "w/o-Innovation", seed, cfg, backend=backend)
    assert row["backend_mode"] == mode and row["llm_calls"] == 0
    assert row["true_evaluations"] == 600 and row["agent_request_slots"] == 12
    assert row["formula_activation_attempts"] == row["population_restructure_attempts"] == 0
    assert row["final_surrogate_family"] == "local_nw"
    return row


def all_jobs():
    gates = [(p, d, s, "Gate-off") for s in range(10) for p, d in bb.INSTANCES]
    common = [(f"DTLZ{i}", d, s, m) for s in range(25) for d in (10, 30, 50)
              for i in range(1, 8) for m in MODES]
    return gates[:8] + common[:42] + gates[8:] + common[42:]


def key(r):
    mode = "Gate-off" if r["variant"] == "Gate-off" else r["backend_mode"]
    return r["problem"], r["n_var"], r["seed"], mode


def read_checkpoint():
    path = OUT / "checkpoint.jsonl"
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            assert key(row) not in rows
            rows[key(row)] = row
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    (OUT / "archives").mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    done = read_checkpoint()
    jobs = [k for k in all_jobs() if k not in done]
    print(len(done), "done,", len(jobs), "remaining", flush=True)
    if not jobs:
        return
    with (OUT / "checkpoint.jsonl").open("a", encoding="utf8") as out, ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize) as pool:
        tasks = {pool.submit(execute, j): j for j in jobs}
        try:
            for i, f in enumerate(as_completed(tasks), 1):
                r = f.result()
                assert key(r) == tasks[f]
                out.write(json.dumps(r, allow_nan=False) + "\n")
                out.flush()
                if i <= 10 or i % 50 == 0 or i == len(jobs):
                    print(i, key(r), round(time.perf_counter() - start, 1), flush=True)
        except BaseException:
            for f in tasks:
                f.cancel()
            raise


if __name__ == "__main__":
    main()
