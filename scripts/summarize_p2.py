"""Audit the P2 experiments. All calculations are local and make no model requests."""
from __future__ import annotations
import os
for name in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from build_submission_package import _holm, exact_count_test
import run_backbone_ablation as bb
from run_p2_local import jobs, OUT, TASKS, violation

BASE=OUT.parent
KEY=["problem","n_var","seed"]
MODEL_KEYS=["problem","n_var","seed","variant","igd_plus","hv","true_evaluations",
            "llm_calls","tokens","llm_failures","requested_model","returned_model",
            "input_tokens","output_tokens","rejected","repaired","truncated"]


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def get_records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def terminal(p,d,x,y):
    t=bb.torch
    if p.startswith("WFG"):
        instance=bb.WFGProblemWrapper(p,d=d,m=4)
        ref=instance.hv_ref_point
        pf=t.from_numpy(instance.pf(1024)).double()
        chosen=bb._select_result_indices(y,25)
        result=t.from_numpy(y[chosen]).double()
    else:
        instance=bb.DTLZ_PROBLEMS[p](d=d,m=4)
        pf=instance.pf().detach().cpu().to(t.from_numpy(y).dtype)
        ref=bb._benchmark_reference(type(instance),d,4)
        result=bb._select_result_set(t.from_numpy(x),t.from_numpy(y),25)
        chosen=bb._select_result_indices(y,25)
        np.testing.assert_array_equal(result.numpy(),y[chosen])
    igd=float(bb._igd_plus(result,pf))
    hv=float(bb._normalized_hv(result.numpy(),ref))
    return chosen,igd,hv,pf,instance


def diagnostics(records):
    bb.initialize()
    gatelog=[]
    failure=[]
    source=read(BASE/"backbone_ablation/backbone_raw.csv").set_index(KEY+["variant"])
    wfg=read(BASE/"wfg_generalization/raw_results.csv").set_index(KEY+["variant"])
    dtlz=read(BASE/"revision_audits/dtlz_per_seed_full_archive.csv").set_index(KEY+["variant"])
    from pymoo.problems.many.wfg import WFG1,WFG6
    for job,rec in sorted(records.items()):
        p,d,s,mode=job
        if mode not in ("Rule-Based","RVMM"):
            continue
        with np.load(OUT/"archives"/f"{p}_{d}_{s:02d}_{mode}.npz") as a:
            x,y=a["X"],a["Y"]
            if mode=="Rule-Based":
                batches=a["batches"]
        assert x.shape==(600,d) and y.shape==(600,4)
        chk=bb.digest(np.column_stack((x,y)))
        assert chk==rec["archive_digest"]
        indices,igd,hv,pf,instance=terminal(p,d,x,y)
        if mode=="Rule-Based":
            orig=source.loc[job]
            assert chk==orig.archive_digest
            assert len(rec["gates"])==20
            expected=[]
            for step,(q,ms,frag,asym) in enumerate(rec["gates"]):
                assert (q==5)==bool(ms or frag or asym)
                expected.extend([q]*(25//q))
                gatelog.append(dict(problem=p,n_var=d,seed=s,step=step+1,fe_start=100+25*step,
                                    multiscale=ms,fragmented=frag,asymmetric=asym,batch_size=q))
            np.testing.assert_array_equal(expected,batches)
            np.testing.assert_allclose([igd,hv],[orig.igd_plus,orig.hv],rtol=0,atol=1e-12)
        elif p=="WFG6":
            orig=wfg.loc[job]
            np.testing.assert_allclose([igd,hv],[orig.igd_plus,orig.hv],rtol=0,atol=1e-12)
        else:
            orig=dtlz.loc[job]
            np.testing.assert_allclose([igd,hv],[orig.igd_archive,orig.hv_archive],rtol=0,atol=5.01e-7)
        if p not in ("DTLZ7","WFG6"):
            continue
        other=OUT/"archives"/f"{p}_{d}_{s:02d}_Rule-Based.npz"
        with np.load(other) as ref_run:
            np.testing.assert_array_equal(x[:100],ref_run["X"][:100])
            np.testing.assert_array_equal(y[:100],ref_run["Y"][:100])
        # Analytical diagnostic only. No fabricated points enter a search or ranking.
        for end in (100,300,600):
            ix=bb._select_result_indices(y[:end],25)
            pts=x[ix].copy()
            val=y[ix].copy()
            base=bb._igd_plus(bb.torch.from_numpy(val),pf)
            if end==600:
                np.testing.assert_array_equal(indices,ix)
                assert abs(base-igd)<1e-12
            if p=="DTLZ7":
                offset=36*pts[:,3:].mean(axis=1)
                pts[:,3:]=0
                reduced=val.copy()
                reduced[:,-1]-=offset
                ok=np.logical_or(pts[:,:3]<=.251412,
                       (pts[:,:3]>=.631627)&(pts[:,:3]<=.859401)).all(axis=1)
                occupied=len(np.unique((pts[ok,:3]>.5).astype(int),axis=0))
            else:
                offset=WFG6.t2(WFG1.t1(pts.copy(),30,6),4,30,6)[:,-1]
                pts[:,6:]=.35
                reduced=val-offset[:,None]
                occupied=np.nan
            projected=instance.evaluate(bb.torch.from_numpy(pts)).detach().cpu()
            np.testing.assert_allclose(projected.numpy(),reduced,atol=1e-5,rtol=2e-6)
            after=bb._igd_plus(projected,pf)
            assert after<=base+1e-5
            failure.append(dict(problem=p,n_var=d,seed=s,variant=mode,fe=end,
                   igd_plus=base,position_only_igd=after,mean_distance_offset=np.mean(offset),
                   occupied_interval_products=occupied,archive_digest=chk))
    assert len(gatelog)==1600 and len(failure)==240
    pd.DataFrame(gatelog).to_csv(OUT/"gate_steps.csv",index=False)
    pd.DataFrame(failure).to_csv(OUT/"failure_diagnostics.csv",index=False)


def final_ids(y,v):
    feasible=np.flatnonzero(v==0.)
    if len(feasible)>=25:
        return feasible[bb._select_result_indices(y[feasible],25)]
    return np.argsort(v,kind="stable")[:25]


def engineering(records):
    import run_revision_controls as c
    prev=read(BASE/"revision_controls/auv_controls_raw.csv")
    prev=prev[prev.variant=="Rule-Based"].set_index(["problem","seed"])
    results=[]
    details=[]
    for p in TASKS:
        task=c.AUVPath3DProblem() if p==TASKS[0] else c.AUVHullMDOProblem()
        ref=c.engineering_reference_point(p)
        for s in range(25):
            starts=[]
            for mode in ("Standard","Search"):
                rec=records[(p,task.d,s,mode)]
                with np.load(OUT/"archives"/f"{p}_{s:02d}_{mode}.npz") as f:
                    x,y,v,b=f["X"],f["Y"],f["V"],f["batches"]
                assert x.shape==(600,task.d) and y.shape==(600,4) and b.sum()==500
                starts.append(bb.digest(np.column_stack((x[:100],y[:100]))))
                # Verify all archived outputs and violations with the original batch boundaries.
                offset=0
                for size in [100]+list(b):
                    sl=slice(offset,offset+size)
                    val,det=task._evaluate_numpy(x[sl])
                    np.testing.assert_array_equal(y[sl],val.astype(np.float32).astype(float))
                    np.testing.assert_allclose(v[sl],violation(p,det),atol=1e-12,rtol=0)
                    offset+=size
                for label in (("Standard","Rerank") if mode=="Standard" else ("Search",)):
                    ix=bb._select_result_indices(y,25) if label=="Standard" else final_ids(y,v)
                    assert len(set(ix))==25
                    structural,ok=c._auv_feasibility(p,x[ix])
                    np.testing.assert_array_equal(ok,v[ix]==0.)
                    if label!="Standard":
                        assert ok.sum()==min(25,(v==0).sum())
                    hv=c._normalized_hv(y[ix],ref)
                    strict_hv=c._normalized_hv(y[ix][ok],ref) if ok.any() else 0.
                    basic_hv=c._normalized_hv(y[ix][structural],ref) if structural.any() else 0.
                    if label=="Standard":
                        orig=prev.loc[(p,s)]
                        for row in (orig,rec):
                            np.testing.assert_allclose([hv,basic_hv,structural.sum(),ok.sum()],
                                [row["hv"],row["feas_hv"],row["n_feasible"],row["n_strict_feasible"]],atol=1e-12,rtol=0)
                    results.append(dict(problem=p,n_var=task.d,variant=label,seed=s,archive=mode,
                           true_evaluations=600,llm_calls=0,n_qualified=ok.sum(),strict_rate=ok.mean(),
                           strict_hv=strict_hv,n_base_screen=structural.sum(),base_screen_hv=basic_hv,
                           hv=hv,archive_qualified=(v==0.).sum(),min_violation=v.min(),
                           init_digest=starts[-1],archive_digest=bb.digest(np.column_stack((x,y)))))
                    for j,i in enumerate(ix):
                        details.append(dict(problem=p,seed=s,variant=label,return_index=j+1,
                            fe_index=i+1,violation=v[i],qualified=int(ok[j]),base_screen=int(structural[j]),
                            **{f"f{k+1}":z for k,z in enumerate(y[i])}))
            assert starts[0]==starts[1]
    assert len(results)==150 and len(details)==3750
    pd.DataFrame(results).to_csv(OUT/"feasibility_first_raw.csv",index=False)
    pd.DataFrame(details).to_csv(OUT/"feasibility_first_designs.csv",index=False)

def model_data():
    bb.initialize()
    from multiagent_saea.optimization.lhs import generate_lhs_tensor
    raw=pd.DataFrame(get_records(OUT/"model_checkpoint.jsonl"))
    assert len(raw)==20 and raw.llm_calls.eq(12).all()
    assert raw.true_evaluations.eq(600).all() and raw.requested_model.eq("glm-5.3-flash").all()
    assert raw.returned_model.eq("glm-5.3-flash").all()
    cp=read(OUT/"model_transfer_raw.csv")
    cp=cp[cp.variant=="Full-DeepSeek"].rename(columns={"hv":"hv_archive","igd_plus":"igd_archive"})
    rc=read(BASE/"revision_controls/dtlz_controls_full_archive_raw.csv")
    def select(df):
        return df[df.n_var.eq(50)&df.problem.isin(["DTLZ5","DTLZ7"])&df.seed.lt(10)].copy()
    original=select(cp)
    orig_rule=select(rc[rc.variant=="Rule-Based"])
    assert len(original)==len(orig_rule)==20 and original.llm_calls.eq(12).all()
    original["requested_model"]="deepseek-flash"
    orig_rule["requested_model"]="none"
    orig_rule["tokens"]=orig_rule["llm_calls"]=0
    for r in raw.itertuples():
        path=OUT/"model_archives"/f"{r.problem}_50_{r.seed:02d}.npz"
        with np.load(path) as archive:
            x,y=archive["X"],archive["Y"]
            assert x.shape==(600,50) and y.shape==(600,4) and archive["batches"].sum()==500
        ix,igd,hv,pf,task=terminal(r.problem,50,x,y)
        np.testing.assert_allclose([igd,hv],[r.igd_archive,r.hv_archive],rtol=0,atol=1e-12)
        assert r.input_tokens+r.output_tokens==r.tokens
        lhs=generate_lhs_tensor(100,bb.torch.zeros(50),bb.torch.ones(50),r.seed)
        np.testing.assert_array_equal(x[:100],lhs.numpy())
        np.testing.assert_array_equal(y[:100],task.evaluate(lhs).numpy())
        responses=[json.loads(p.read_text(encoding="utf8")) for p in
                   (OUT/"responses").glob(f"{r.problem}_{r.seed}_*.json")]
        assert len(responses)==12 and all(a["model"]==r.returned_model for a in responses)
        assert sum(a["usage"]["prompt_tokens"] for a in responses)==r.input_tokens
        assert sum(a["usage"]["completion_tokens"] for a in responses)==r.output_tokens
        assert sum(a["choices"][0]["finish_reason"]=="length" for a in responses)==r.truncated
    merged=pd.concat([raw,original,orig_rule],ignore_index=True).rename(
        columns={"hv_archive":"hv","igd_archive":"igd_plus"})
    merged[MODEL_KEYS].sort_values(KEY+["variant"]).to_csv(OUT/"model_transfer_raw.csv",index=False)


def compare(frame,metrics,pairs,n):
    tests=[]
    for (p,d),df in frame.groupby(["problem","n_var"]):
        for metric in metrics:
            table=df.pivot(index="seed",columns="variant",values=metric).sort_index()
            assert list(table.index)==list(range(n)) and np.isfinite(table.values).all()
            for ref,alt in pairs:
                a,b=table[ref],table[alt]
                delta=(b-a)*(-1 if metric=="igd_plus" else 1)
                diff=delta[delta.abs()>1e-15].to_numpy()
                pval,rb=1.,np.nan
                if diff.size:
                    ranks=rankdata(abs(diff))
                    rb=np.sign(diff)@ranks/ranks.sum()
                    pval=wilcoxon(diff,alternative="two-sided").pvalue
                if metric=="strict_rate":
                    pval,rb=exact_count_test(delta)
                tests.append(dict(problem=p,n_var=d,metric=metric,reference=ref,comparator=alt,
                                  n_pairs=n,n_nonzero=len(diff),reference_mean=a.mean(),reference_sd=a.std(),
                                  comparator_mean=b.mean(),comparator_sd=b.std(),median_advantage=delta.median(),
                                  rank_biserial=rb,p_raw=pval))
    out=pd.DataFrame(tests)
    family=out.groupby("metric").p_raw
    out["family_size"]=family.transform("size")
    out["p_holm"]=family.transform(lambda v:_holm(v.to_numpy()))
    for key in ("raw","holm"):
        sig=out["p_"+key]<.05
        direction=out.median_advantage.mask(out.metric.eq("strict_rate") & out.median_advantage.abs().le(1e-15),
                                            out.rank_biserial)
        out["sign_"+key]=np.select([sig&(direction>1e-15),sig&(direction< -1e-15)],
                                    ["+","-"],default="=")
    print(out[["problem","metric","reference","comparator","median_advantage","p_holm","sign_holm"]].to_string(index=False))
    return out


def summarize(path,local=True,model=True):
    if local:
        gates=read(path/"gate_steps.csv")
        assert gates.groupby(KEY).size().eq(20).all() and len(gates)==1600
        assert (gates.batch_size.eq(5)==gates[["multiscale","fragmented","asymmetric"]].any(axis=1)).all()
        gates["triggered"]=gates.batch_size.eq(5)
        print(gates.groupby(KEY[:2])[["multiscale","fragmented","asymmetric","triggered"]].sum())
        failure=read(path/"failure_diagnostics.csv")
        print(failure[failure.fe==600].groupby(KEY[:2]+["variant"])[
            ["igd_plus","position_only_igd","occupied_interval_products","mean_distance_offset"]].mean().to_string())
        data=read(path/"feasibility_first_raw.csv")
        details=read(path/"feasibility_first_designs.csv")
        assert len(data)==150 and len(details)==3750
        keys=["problem","seed","variant"]
        z=details.groupby(keys)
        assert z.size().eq(25).all() and z.fe_index.nunique().eq(25).all()
        counts=z.qualified.sum().sort_index()
        np.testing.assert_array_equal(counts,data.set_index(keys).sort_index().n_qualified)
        print(data.groupby(["problem","variant"])[["n_qualified","strict_rate","strict_hv","hv","archive_qualified"]].mean().to_string())
        results=compare(data,["strict_rate","strict_hv"],[("Standard","Rerank"),("Standard","Search"),
                                                           ("Rerank","Search")],25)
        results.to_csv(path/"feasibility_first_tests.csv",index=False)
    if model:
        data=read(path/"model_transfer_raw.csv")
        assert len(data)==60 and data.true_evaluations.eq(600).all()
        results=compare(data,["igd_plus","hv"],[("Full-DeepSeek","Second-model"),("Rule-Based","Second-model")],10)
        results.to_csv(path/"model_transfer_tests.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--released",type=Path)
    parser.add_argument("--only",choices=("local","model"))
    args=parser.parse_args()
    local=args.only!="model"
    model=args.only!="local"
    if args.released is None:
        if local:
            recs={tuple(r["job"]):r["record"] for r in get_records(OUT/"local_checkpoint.jsonl")}
            assert set(recs)==set(jobs())
            diagnostics(recs)
            engineering(recs)
        if model:
            model_data()
    summarize(args.released or OUT,local,model)
