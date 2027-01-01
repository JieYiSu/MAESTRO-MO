"""Reproduce landscape triggers and failure traces, and compare feasibility policies locally."""
from __future__ import annotations
import json
import time
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import run_backbone_ablation as bb

OUT=bb.ROOT/"outputs"/"p2_review"
TASKS=("AUV-Path3D","AUV-HullMDO")


def initialize():
    global np, torch, ctrl, flaglog
    bb.initialize()
    import numpy as np
    import torch
    import run_revision_controls as ctrl
    flaglog=[]
    class Traced(bb.Instrumented):
        def _choose_adaptive_subbatch_size(self,remaining_step_budget):
            q=super()._choose_adaptive_subbatch_size(remaining_step_budget)
            geom=self._population_geometry()
            asym=False
            if geom.finite.shape[0]>=8 and not geom.axis_starved:
                spans=(geom.finite.amax(dim=0)-geom.finite.amin(dim=0)).clamp_min(1e-8)
                asym=float((spans.amax()/spans.amin()).item())>=5.
            ms=self._is_nonfunnel_multiscale_landscape()
            frag=self._is_true_discontinuous_front()
            assert (q==5)==bool(ms or frag or asym)
            flaglog.append([int(q),int(ms),int(frag),int(asym)])
            return q
    bb.Instrumented=Traced
    bb.OUT=OUT


def violation(problem,det):
    import numpy as np
    # The three path deficits are in metres. Hull deficits are dimensionless.
    if problem==TASKS[0]:
        v=np.stack([-det["obs_clearance"].min(axis=1),12.-det["bed_clearance"].min(axis=1),
                    10.-det["mid"][:,:,2].min(axis=1)],axis=1)
    else:
        v=np.stack([(4.5-det["fineness"])/4.5,(det["fineness"]-11.5)/11.5,
                    (det["struct_ratio"]-.62)/.62,(1.8-det["sf_yield"])/1.8,
                    (1.8-det["sf_buckling"])/1.8,(.85-det["payload_vol"])/.85],axis=1)
    return np.maximum(v,0.).sum(axis=1)


def engineering(p,seed,mode):
    cache={}
    base=ctrl.AUVPath3DProblem if p==TASKS[0] else ctrl.AUVHullMDOProblem

    class Screened(base):
        def evaluate(self,pop):
            x=pop.detach().cpu().double().numpy().reshape(-1,self.d)
            f,det=self._evaluate_numpy(x)
            for row,v in zip(x,violation(p,det)):
                cache[row.tobytes()]=v
            return torch.as_tensor(f,device=pop.device,dtype=pop.dtype)

    class FeasibleFirst(ctrl.BudgetedNSGA3):
        def _refresh_selection_state(self):
            x=self.pop.detach().cpu().double().numpy()
            v=np.array([cache[row.tobytes()] for row in x])
            ok=np.flatnonzero(v==0.)
            if len(ok)>=self.pop_size:
                self.pop,self.fit=self.pop[ok],self.fit[ok]
                return super()._refresh_selection_state()
            # All feasible members survive. Order remaining members by violation.
            chosen=torch.as_tensor(np.argsort(v,kind="stable")[:self.pop_size],dtype=torch.long)
            self.pop,self.fit=self.pop[chosen],self.fit[chosen]
            # Feasible members tie at rank zero. Stable order breaks deficit ties.
            self.rank=torch.arange(self.pop_size,dtype=self.fit.dtype)
            self.dis=torch.ones(self.pop_size,dtype=self.fit.dtype)
            if len(ok):
                self.rank[:len(ok)]=0.

    def save(x,y,batches):
        assert x.shape[0]==len(y)==600 and sum(batches)==500
        v=np.array([cache[row.tobytes()] for row in x])
        assert np.isfinite(v).all()
        np.savez_compressed(OUT/"archives"/f"{p}_{seed:02d}_{mode}.npz",X=x,Y=y,V=v,batches=batches)
    r=ctrl._run_auv_job((p,"Rule-Based",seed),problem=Screened(),
                         algorithm_class=FeasibleFirst if mode=="Search" else None,recorder=save)
    return r


def reference_run(p,d,seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    wfg=p.startswith("WFG")
    if wfg:
        inner=bb.WFGProblemWrapper(p,d=d,m=4)
        rec=bb._RecordingProblem(inner)
    else:
        inner=bb.DTLZ_PROBLEMS[p](d=d,m=4)
        rec=bb._DTLZRecordingProblem(inner)
    alg=ctrl.create_sota_algorithm("RVMM",pop_size=50,lb=torch.zeros(d),ub=torch.ones(d),n_objs=4,
             initial_evaluations=100,max_true_evaluations=600,infill_size=5,w_max=20,seed=seed,device="cpu")
    alg.run(rec)
    x,y=rec.stacked_history()
    if not wfg:
        x,y=x.numpy(),y.numpy()
    assert x.shape==(600,d) and y.shape==(600,4)
    np.savez_compressed(OUT/"archives"/f"{p}_{d}_{seed:02d}_RVMM.npz",X=x,Y=y)
    return dict(archive_digest=bb.digest(np.column_stack((x,y))))


def run(job):
    p,d,s,v=job
    if v=="Rule-Based":
        flaglog.clear()
        result=bb.run(job)
        assert len(flaglog)==20
        result["gates"]=list(flaglog)
    elif v=="RVMM":
        result=reference_run(p,d,s)
    else:
        result=engineering(p,s,v)
    return dict(job=job,record=result)


def jobs():
    eng=[(p,d,s,v) for s in range(25) for p,d in zip(TASKS,(30,10)) for v in ("Standard","Search")]
    diagnostics=[(p,d,s,v) for s in range(10) for p,d in bb.INSTANCES
                 for v in (("Rule-Based","RVMM") if p in ("DTLZ7","WFG6") else ("Rule-Based",))]
    return eng[:4]+diagnostics[:12]+eng[4:]+diagnostics[12:]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    (OUT/"archives").mkdir(exist_ok=True,parents=True)
    stream=OUT/"local_checkpoint.jsonl"
    done={tuple(json.loads(x)["job"]) for x in stream.read_text().splitlines()} if stream.exists() else set()
    pending=[j for j in jobs() if j not in done]
    start=time.monotonic()
    print("pending",len(pending),flush=True)
    with stream.open("a",encoding="utf8") as out, ProcessPoolExecutor(args.workers,initializer=initialize) as pool:
        tasks={pool.submit(run,j):j for j in pending}
        try:
            for i,f in enumerate(as_completed(tasks),1):
                result=f.result()
                out.write(json.dumps(result,allow_nan=False)+"\n")
                out.flush()
                if i<=5 or i%10==0 or i==len(pending):
                    print(i,tasks[f],round(time.monotonic()-start,1),flush=True)
        except BaseException:
            for f in tasks:
                f.cancel()
            raise
