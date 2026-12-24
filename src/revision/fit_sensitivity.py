"""Fit paired feature ablations and development-only capacity controls."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from build_panel import DATA, DEV, END, HERE, RESULTS, TEST, base, sha
from build_text_features import FEATURES as TEXT
from run_baseline import FEATURE_GROUPS, BOND_FEATURES, REFIT_EVERY, WINDOW
from run_gbdt import LEARNING_RATE, MAX_DEPTH, MIN_LEAF, SEED, TREE_COUNT, gbdt_predict
from run_structural_models import logit_probabilities, tabpfn_factory

VARIANTS = ("raw_k2", "center_k2", "shared", "center", "level", "pca", "pca_raw", "decay", "interaction", "semantic")
CENTRE = ("center_k2", "center", "level", "pca", "decay", "interaction", "semantic")
EVENTS = ("pmi","gdp","cpi","ppi")
FLAGS = tuple(f"release_{key}_count" for key in EVENTS)+("repo7_present","communication")
VALUE_COLUMNS = tuple(f"release_{g}_value" for g in EVENTS)+("omo_repo7_rate",)
CODES = ("B0","B1")
TENORS = (1,3,5,7,10)
SHIFTS = ("","_change_1","_change_5")
RESPONSE = (5,10,30)


def fetch():
    protocol=json.loads((HERE/"protocol.json").read_text())
    file=DATA/"official_news_panel.csv"
    if sha(file)!=protocol["input_sha256"]["official"]:
        raise ValueError("Official-only feature input differs from the fixed protocol")
    rows=list(base.read_rows(file))
    extra=list(base.read_rows(DATA/"latent_text_features.csv"))
    dates=[r["trade_date"] for r in rows]
    if dates!=[r["trade_date"] for r in extra]:
        raise ValueError("Latent text and structured dates differ")
    y=np.array([int(r["up"]) for r in rows])
    base_names=set().union(*FEATURE_GROUPS.values()) | set(base.NEWS_FIELDS)
    values={key:np.array([float(r[key]) for r in rows]) for key in base_names}
    values.update({key:np.array([float(r[key]) for r in extra]) for key in TEXT})
    for flag in FLAGS[:4]:
        values[flag+"_indicator"]=(values[flag]>0).astype(float)
    values["repo7_present"]=(values["omo_repo7_rate"]>0).astype(float)
    values["communication"]=(values["news_communication_documents"]>0).astype(float)
    macro=np.maximum.reduce([values[f"release_{g}_count_indicator"] for g in EVENTS]+[values["communication"]])
    values["event_gap"]=macro*values["opening_gap"]/values["vol_close_20d"]
    values["event_gap_abs"]=np.abs(values["event_gap"])
    for name in (*FLAGS[:4],"communication"):
        daily=(values[name]>0).astype(float)
        trailing=np.convolve(daily,[0,*[math.exp(-j/2) for j in range(1,4)]],mode="full")[:len(daily)]
        values["decay_"+name]=trailing
    return dates,y,values,protocol["logit_c"]


def curve_coordinates(values, fit, stop, mode):
    cols={}
    variance={}
    for suffix in SHIFTS:
        covariates=np.column_stack([values[f"yield_{tenor}y{suffix}"][fit.start:stop] for tenor in TENORS])
        if mode=="level":
            curve=np.column_stack([covariates.mean(axis=1),covariates[:,-1]-covariates[:,0],
                                  2*covariates[:,2]-covariates[:,0]-covariates[:,-1]])
        else:
            centre=covariates[:WINDOW].mean(axis=0)
            _,s,V=np.linalg.svd(covariates[:WINDOW]-centre,full_matrices=False)
            head=V[:3]
            signs=np.sign(head[np.arange(3),np.argmax(np.abs(head),axis=1)])
            curve=(covariates-centre)@(head*signs[:,None]).T
            variance[suffix or "level"]=float(np.sum(s[:3]**2)/np.sum(s**2))
        for j in range(3):
            cols[f"factor_{j+1}{suffix}"]=curve[:,j]
    return cols,variance


def record_curve_variance(label, variant, dates, values):
    first=bisect_left(dates,TEST)
    written=defaultdict(list)
    for end in range(first,len(dates),REFIT_EVERY):
        _,variance=curve_coordinates(values,slice(end-WINDOW,end),end,variant)
        for dimension,fraction in variance.items():
            written[dimension].append(fraction)
    stats={dimension:dict(n=len(v),min=float(min(v)),median=float(np.median(v)),max=float(max(v)))
           for dimension,v in written.items()}
    (RESULTS/f"{label}_variance.json").write_text(json.dumps(stats,indent=2)+"\n")


def fold_design(values, fit, stop, variant, group):
    span=slice(fit.start,stop)
    is_bond=group.endswith("1")
    basic=list(FEATURE_GROUPS[group])
    fields=list(base.K1)+list(base.K2)
    if variant not in ("raw_k2","center_k2"):
        fields.extend(TEXT if variant=="semantic" else base.K3)
    # Separate the presence gate from the level on both sides of the k2 comparison.
    if variant not in ("shared","pca_raw"):
        fields.append("repo7_present")
    if variant=="decay":
        fields.extend("decay_"+g for g in (*FLAGS[:4],"communication"))
    if variant=="interaction":
        fields.extend(("event_gap","event_gap_abs"))
    dim=basic+fields
    local={key:values[key][span] for key in dim}
    if variant in CENTRE:
        for col,flag in zip(VALUE_COLUMNS,FLAGS[:5],strict=True):
            occurred=values[flag][span]>0
            x=local[col]
            use=occurred[:WINDOW]
            mean=float(np.mean(x[:WINDOW][use])) if use.any() else 0.0
            local[col]=np.where(occurred,x-mean,0.0)
    variance={}
    if is_bond and variant in ("pca","pca_raw","level"):
        factors,variance=curve_coordinates(values,fit,stop,variant)
        dim=[k for k in dim if k not in BOND_FEATURES]+list(factors)
        local.update(factors)
    return tuple(dim),np.column_stack([local[k] for k in dim]),variance


def gbdt(train,labels,test,leaf):
    if leaf==MIN_LEAF:
        return gbdt_predict(train,labels,test)
    m=GradientBoostingClassifier(loss="log_loss",learning_rate=LEARNING_RATE,n_estimators=TREE_COUNT,
                max_depth=MAX_DEPTH,min_samples_leaf=leaf,subsample=1.0,random_state=SEED,
                max_features=None,n_iter_no_change=None)
    m.fit(train,labels)
    return m.predict_proba(test)[:,1]


def predict(x,names,y,c,model,tabpfn,check):
    train,test=x[:WINDOW],x[WINDOW:]
    if model=="logit":
        to_rows=lambda a:[dict(zip(names,row,strict=True)) for row in a]
        return logit_probabilities(to_rows(train),to_rows(test),y.tolist(),names,c)
    if model=="gbdt":
        return gbdt(train,y,test,c)
    model=tabpfn()
    model.fit(train,y)
    col=int(np.flatnonzero(model.classes_==1).item())
    output=model.predict_proba(test)[:,col]
    if check:
        own=model.predict_proba(test[:1])[0,col]
        if not np.isclose(own,output[0],rtol=0,atol=1e-5):
            raise ValueError("TabPFN test batch differs from prediction using a single evaluation row")
    return output


def assess_leaf(dates,y,values):
    first=bisect_left(dates,DEV)
    last=bisect_left(dates,TEST)
    losses=defaultdict(list)
    for i in range(first,last,REFIT_EVERY):
        stop=min(i+REFIT_EVERY,last)
        fit=slice(i-WINDOW,i)
        _,x,_=fold_design(values,fit,stop,"center","B0")
        for leaf in RESPONSE:
            a=gbdt(x[:WINDOW],y[fit],x[WINDOW:],leaf)
            losses[leaf].extend((a-y[i:stop])**2)
    scores={k:float(np.mean(v)) for k,v in losses.items()}
    chosen=min(RESPONSE,key=lambda k:(scores[k],-k))
    (RESULTS/"leaf_grid.json").write_text(json.dumps(dict(scores=scores,selected=chosen),indent=2))
    return chosen


def window_audit(dates,values):
    first=bisect_left(dates,TEST)
    count=Counter()
    corr=defaultdict(list)
    for i in range(first,len(dates),REFIT_EVERY):
        fit=slice(i-WINDOW,i)
        names,x,_=fold_design(values,fit,i+1,"center","B0")
        for col,flag in zip(VALUE_COLUMNS,FLAGS[:5],strict=True):
            v=(values[flag][fit]>0).astype(float)
            count[(flag,"n")]+=1
            count[(flag,"below30")]+=int(v.sum()<30)
            count[(flag,"below10")]+=int(v.sum()<10)
            count[(flag,"below5")]+=int(v.sum()<5)
            raw=values[col][fit]
            shifted=x[:WINDOW,names.index(col)]
            if 0<v.sum()<len(v) and raw.std()>0 and shifted.std()>0:
                corr[col].append((float(np.corrcoef(v,raw)[0,1]),float(np.corrcoef(v,shifted)[0,1])))
        for flag,key in (("exec_report","货币政策执行报告"),("committee","货币政策委员会例会")):
            # These separate counts are computed from the same archived events and dated windows.
            mark=values[flag][fit]
            count[(flag,"n")]+=1
            for boundary in (30,10,5):
                count[(flag,f"below{boundary}")]+=int(mark.sum()<boundary)
    stats={"leaves":{k:{name:count[k,name] for name in ("n","below30","below10","below5")}
                    for k in (*FLAGS[:5],"exec_report","committee")},
           "centering":{k:{"raw_correlation_median":float(np.median([b[0] for b in a])),
                           "centered_correlation_abs_max":float(np.max([abs(b[1]) for b in a]))} for k,a in corr.items()}}
    (RESULTS/"feature_audit.json").write_text(json.dumps(stats,indent=2))


def fit_run(model,variant,params,dates,y,values,threads):
    start=bisect_left(dates,TEST)
    groups= ("B1",) if model=="tabpfn" else CODES
    if variant=="center" and model in ("gbdt","logit"):
        groups=("A0","A1","B0","B1")
    label=f"{model}_{variant}"
    if model=="gbdt" and params["B0"]!=params["B1"]:
        raise ValueError("GBDT leaf sizes must match within the post-open comparison")
    if model=="gbdt" and variant=="center":
        label+=f"_leaf{params['B0']}"
    out=RESULTS/f"test_sens_{label}.csv"
    progress=out.with_suffix(".checkpoint.csv")
    if out.exists():
        if variant in ("pca","pca_raw"):
            record_curve_variance(label,variant,dates,values)
        return
    history=list(base.read_rows(progress)) if progress.exists() else []
    if [r["trade_date"] for r in history]!=dates[start:start+len(history)]:
        raise ValueError("Forecast checkpoint is incompatible with revised panel")
    tab=tabpfn_factory("cpu",threads) if model=="tabpfn" else None
    t=time.monotonic()
    for i in range(start+len(history),len(dates),REFIT_EVERY):
        fit=slice(i-WINDOW,i)
        stop=min(i+REFIT_EVERY,len(dates))
        rows=[dict(trade_date=d,up=int(y[j]),fit_start=dates[fit.start],fit_end=dates[i-1])
              for j,d in enumerate(dates[i:stop],i)]
        for g in groups:
            names,x,_=fold_design(values,fit,stop,variant,g)
            p=predict(x,names,y[fit],params[g],model,tab,not history)
            for row,value in zip(rows,p,strict=True):
                if not 0<=value<=1 or not math.isfinite(value):
                    raise ValueError(f"Invalid forecast for {g}")
                row[f"p_{g}"]=float(value)
        history.extend(rows)
        if tab:
            base.write_rows(progress,history)
        if i==start or stop==len(dates) or ((i-start)//REFIT_EVERY+1)%5==0 or tab:
            print(f"{label} {len(history)}/{len(dates)-start} {dates[stop-1]} {time.monotonic()-t:.1f}s",flush=True)
    base.write_rows(out,history)
    progress.unlink(missing_ok=True)
    if variant in ("pca","pca_raw"):
        record_curve_variance(label,variant,dates,values)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=("logit","gbdt","tabpfn"))
    parser.add_argument("variants",nargs="+",choices=VARIANTS)
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    if args.model=="tabpfn" and args.variants!=["pca_raw"]:
        parser.error("Registered TabPFN sensitivity uses the nine training-only PCA coordinates.")
    dates,y,values,C=fetch()
    if args.model=="gbdt":
        selected=assess_leaf(dates,y,values)
    if args.model=="logit":
        policy=defaultdict(set)
        for row in base.read_rows(DATA/"official_evidence.csv"):
            policy[row["event_type"]].add(row["trade_date"])
        values["exec_report"]=np.array([d in policy["货币政策执行报告"] for d in dates],dtype=float)
        values["committee"]=np.array([d in policy["货币政策委员会例会"] for d in dates],dtype=float)
        window_audit(dates,values)
    for v in args.variants:
        if args.model=="logit":
            level="k2" if v.endswith("k2") else "k3"
            parameters={f"{group}{flag}":float(C[level][f"{group}0"]) for group in ("A","B") for flag in (0,1)}
            fit_run("logit",v,parameters,dates,y,values,args.threads)
        elif args.model=="gbdt":
            for leaf in (RESPONSE if v=="center" else (selected,)):
                fit_run("gbdt",v,dict.fromkeys(FEATURE_GROUPS,leaf),dates,y,values,args.threads)
        else:
            fit_run("tabpfn",v,{"B1":None},dates,y,values,args.threads)


if __name__=="__main__":
    main()
