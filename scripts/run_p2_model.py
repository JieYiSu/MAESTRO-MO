"""Paired model check using the same cleaned prompts, algorithms and FE budget."""
from pathlib import Path
import hashlib
import threading
import os
import json
import sys
import re
import time
from getpass import getpass
for name in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from multiagent_saea.agents.backend import OpenAICompatibleBackend
from multiagent_saea.agents.controller import ReliabilityDispatcher, UnifiedAgentController
from multiagent_saea.agents.rag import StateAwareRAG
from multiagent_saea.experiments.metrics import _benchmark_reference, _igd_plus, _metrics, _normalized_hv, _select_result_set
from multiagent_saea.experiments.protocol import DTLZ_PROBLEMS
from multiagent_saea.experiments.sota_comparison import _DTLZRecordingProblem
from multiagent_saea.optimization.nsga2 import BudgetedNSGA3
from multiagent_saea.runtime.types import SPECIALIST_TRACKS
from multiagent_saea.runtime.workflow import AdaptiveEvoXRunner

OUT = ROOT / "outputs" / "p2_review"
MODEL = "glm-5.3-flash"
URL = os.environ.get("LLM_API_ENDPOINT", "https://api.openai.com/v1/chat/completions")
LEDGER = OUT / "request_status.jsonl"
IO_LOCK = threading.Lock()


def _run_job(args, *, backend=None, archive=None):
    n_var, prob_name, seed = args
    torch.set_num_threads(1)
    torch.set_default_device("cpu")
    np.random.seed(seed)
    torch.manual_seed(seed)

    inner = DTLZ_PROBLEMS[prob_name](d=n_var, m=4)
    rec = _DTLZRecordingProblem(inner)
    alg = BudgetedNSGA3(
        pop_size=50,
        n_objs=4,
        lb=torch.zeros(n_var),
        ub=torch.ones(n_var),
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
    ctrl = UnifiedAgentController(
        backend=backend,
        rag=StateAwareRAG(include_priors=True, enable_online=True),
        dispatcher=ReliabilityDispatcher(0.55, 0.55, 0.50, include_population_track=True),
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
        alg, rec, ctrl,
        dispatch_interval=50,
        device="cpu",
        trial_evaluations=25,
        trial_reject_threshold=0.0,
        formula_trial_reject_threshold=0.0,
        policy_update_rate=0.65,
    )
    t0 = time.perf_counter()
    runner.run(20)
    total_sec = time.perf_counter() - t0
    ret = _metrics(inner, alg, 25)
    x_t, y_t = rec.stacked_history()
    if archive is not None:
        assert len(x_t) == len(y_t) == 600
        np.savez_compressed(archive, X=x_t.numpy(), Y=y_t.numpy(),
                            batches=runner.algorithm.effective_batch_sizes)
    x_t, y_t = x_t[:600], y_t[:600]
    res_y = _select_result_set(x_t, y_t, 25)
    pf = inner.pf().detach().cpu().to(dtype=y_t.dtype)
    ref = _benchmark_reference(type(inner), int(inner.d), int(inner.m))
    usage = backend.usage_snapshot()
    api_sec = float(backend.api_time_sec())
    return {
        "n_var": int(n_var),
        "problem": prob_name,
        "variant": "Full-DeepSeek",
        "seed": int(seed),
        "hv_returned": float(ret["hv"]),
        "igd_returned": float(ret["igd_plus"]),
        "hv_archive": float(_normalized_hv(res_y.numpy(), ref)),
        "igd_archive": float(_igd_plus(res_y, pf)),
        "runtime_sec": round(total_sec, 4),
        "llm_api_time_sec": round(api_sec, 4),
        "local_compute_time_sec": round(max(0.0, total_sec - api_sec), 4),
        "llm_calls": int(usage["calls"]),
        "tokens": int(usage["prompt_tokens"]) + int(usage["completion_tokens"]),
        "llm_failures": int(usage["failures"]),
        "true_evaluations": int(x_t.shape[0]),
    }


class LoggedBackend(OpenAICompatibleBackend):
    def __init__(self, key, prefix):
        super().__init__(endpoint=URL, model=MODEL, api_key=key, max_retries=0,
                         max_tokens=1280, max_format_attempts=1, cache_size=0,
                         min_request_interval=.35, failure_mode="raise", timeout=150)
        self.prefix = prefix
        self.response_models = set()
        self.truncated = self.repaired = self.rejected = self.total = 0
        self.role_counts = {}

    def _request_payload(self, req):
        if req.full_url != URL or self.api_key in req.data.decode("utf8"):
            raise RuntimeError("Unexpected destination or payload")
        with self._lock:
            self.total += 1
            if self.total > 12:
                raise RuntimeError("Exceeded per-run request cap")
        # Resume only an identical request within the same problem/seed.
        digest=hashlib.sha256(req.data).hexdigest()
        path=OUT/"responses"/(self.prefix+"_"+digest+".json")
        if path.exists():
            obj=json.loads(path.read_text(encoding="utf8"))
        else:
            for attempt in range(3):
                with IO_LOCK:
                    count=len(LEDGER.read_text().splitlines()) if LEDGER.exists() else 0
                    if count>=252:
                        raise RuntimeError("Transport request limit")
                    with LEDGER.open("a") as fp:
                        fp.write(json.dumps([self.prefix,digest,attempt])+"\n")
                try:
                    obj=super()._request_payload(req)
                    break
                except Exception as err:
                    if attempt==2 or not (isinstance(err,(TimeoutError,ConnectionError,OSError))
                                           or getattr(err,"retryable",False)):
                        raise
                    print("retry",self.prefix,type(err).__name__,flush=True)
                    time.sleep(2**attempt)
            payload=json.dumps({k:obj[k] for k in ("choices","model","usage") if k in obj})
            if self.api_key in payload:
                raise ValueError("Unsafe response")
            path.write_text(payload,encoding="utf8")
        model = obj.get("model","unspecified")
        if not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,90}",model) or model.startswith("sk-"):
            raise ValueError("Unexpected model tag")
        with self._lock:
            self.response_models.add(model)
            self.truncated += int(obj["choices"][0].get("finish_reason") == "length")
        return obj

    def _repair_action_without_formula(self, *args, **kwargs):
        act = super()._repair_action_without_formula(*args, **kwargs)
        if act is not None:
            with self._lock:
                self.repaired += 1
        return act

    def generate(self, request):
        act = super().generate(request)
        with self._lock:
            self.rejected += int(act.skill_id == "ValidationGate")
            key = "coordinator" if request.role == "coordinator" else request.track
            self.role_counts[key] = self.role_counts.get(key,0)+1
        return act


def main():
    (OUT/"model_archives").mkdir(exist_ok=True,parents=True)
    (OUT/"responses").mkdir(exist_ok=True)
    ckpt = OUT / "model_checkpoint.jsonl"
    done = set()
    if ckpt.exists():
        for ln in ckpt.read_text(encoding="utf8").splitlines():
            r=json.loads(ln)
            assert r["requested_model"] == MODEL
            done.add((r["problem"],r["seed"]))
    tasks=[(p,s) for s in range(10) for p in ("DTLZ5","DTLZ7") if (p,s) not in done]
    if not tasks:
        return
    print("ready for non-echoed input", flush=True)
    key=getpass("Gateway token: ").strip()
    if not key:
        raise ValueError("Missing gateway credential")
    with ckpt.open("a",encoding="utf8") as out:
        for p,s in tasks:
            backend=LoggedBackend(key,f"{p}_{s}")
            dest=OUT/"model_archives"/f"{p}_50_{s:02d}.npz"
            try:
                r=_run_job((50,p,s),backend=backend,archive=dest)
                assert backend.total == r["llm_calls"] == 12
                assert len(backend.role_counts)==4 and set(backend.role_counts.values())=={3}
                r.update(variant="Second-model", requested_model=MODEL,
                         returned_model="|".join(sorted(backend.response_models)),
                         truncated=backend.truncated, repaired=backend.repaired, rejected=backend.rejected,
                         input_tokens=backend.usage_snapshot()["prompt_tokens"],
                         output_tokens=backend.usage_snapshot()["completion_tokens"])
                assert key not in str(r)
                out.write(json.dumps(r,allow_nan=False)+"\n")
                out.flush()
                print(p,s,r["returned_model"],r["tokens"],r["truncated"],r["repaired"],r["rejected"],round(r["runtime_sec"],2),flush=True)
                if backend.rejected==12 or r["returned_model"].lower().find("glm") < 0:
                    raise ValueError("Check model availability or output")
            except Exception as exc:
                print("Stopped",type(exc).__name__,getattr(exc,"status_code",None),
                      p,s,backend.total,backend.usage_snapshot(),flush=True)
                return 1
    return 0


if __name__=="__main__":
    sys.exit(main())
