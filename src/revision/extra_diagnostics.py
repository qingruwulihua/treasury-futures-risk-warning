"""Compare input revisions on identical dates and describe observed market states."""
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
import argparse
import json
import math
import re

import numpy as np

from build_panel import DATA, EXTENSION, RESULTS, ROOT, TEST, base
from diagnostics import difference_ci, get_forecasts, group_effect, load_panel, read_prices, scores
from run_baseline import BOND_FILE


def criterion(y,p):
    return (y-p)**2


def evaluate(path,panel):
    keys=list(next(base.read_rows(path)))
    groups=tuple(g for g in ("A0","A1","B0","B1") if f"p_{g}" in keys)
    return get_forecasts(path,panel,groups=groups)


def paired_variants(panel,allow_partial):
    obtained={}
    for file in sorted(RESULTS.glob("test_sens_*.csv")):
        if file.name.endswith(".checkpoint.csv"):
            continue
        name=file.stem.removeprefix("test_sens_")
        obtained[name]=evaluate(file,panel)
    head={}
    for model in ("logit","gbdt","tabpfn"):
        for variant in ("k3","lag","k2","k1","k0"):
            if model=="tabpfn" and variant!="k3":
                continue
            filename=RESULTS/f"test_{model}_{variant}.csv"
            if not filename.exists():
                if allow_partial:
                    continue
                raise FileNotFoundError(filename)
            obtained[f"{model}_{variant}_original"]=evaluate(filename,panel)
    if "tabpfn_pca_raw" in obtained:
        if "tabpfn_k3_original" in obtained:
            obtained["tabpfn_pca_raw"][-1]["B0"]=obtained["tabpfn_k3_original"][-1]["B0"]
        elif allow_partial:
            del obtained["tabpfn_pca_raw"]
        else:
            raise ValueError("Missing TabPFN reference")
    for model in ("logit","gbdt"):
        target=f"{model}_lag_original"
        if target in obtained:
            baseline=obtained[f"{model}_k3_original"][-1]
            after_open=obtained["logit_shared"][-1]["B0"] if model=="logit" else baseline["B0"]
            obtained[target][-1].update(A0=baseline["A0"],B0=after_open)
    for name,(dates,_,y,p) in obtained.items():
        cut=np.array([d>=EXTENSION for d in dates])
        head[name]=dict(full=scores(y,p),extension=scores(y[cut],{g:a[cut] for g,a in p.items()}))

    selected=json.loads((RESULTS/"leaf_grid.json").read_text())["selected"] if (RESULTS/"leaf_grid.json").exists() else None
    paired={"logit_shared":("logit_k3_original","logit_shared"),
            "logit_event_center":("logit_raw_k2","logit_center_k2"),
            "logit_center":("logit_shared","logit_center"),
            "gbdt_leaf5":("gbdt_center_leaf30","gbdt_center_leaf5"),
            "gbdt_leaf10":("gbdt_center_leaf30","gbdt_center_leaf10"),
            "tabpfn_pca_raw":("tabpfn_k3_original","tabpfn_pca_raw")}
    for model,name in (("logit","logit_center"),("gbdt",f"gbdt_center_leaf{selected}")):
        for feature in ("level","pca","decay","interaction","semantic"):
            paired[f"{model}_{feature}"]=(name,f"{model}_{feature}")
    effects={}
    for name,(reference,active) in paired.items():
        if reference not in obtained or active not in obtained:
            if allow_partial:
                continue
            raise ValueError(f"Missing paired inputs: {reference}, {active}")
        dates,_,y,p0=obtained[reference]
        date2,_,y2,p1=obtained[active]
        assert dates==date2 and np.array_equal(y,y2)
        a={g:criterion(y,p0[g]) for g in ("B0","B1")}
        b={g:criterion(y,p1[g]) for g in ("B0","B1")}
        del_d=(b["B0"]-b["B1"])-(a["B0"]-a["B1"])
        cut=np.array([d>=EXTENSION for d in dates])
        effects[name]={"ref":reference,"current":active}
        for window,ix in (("full",slice(None)),("extension",cut)):
            effects[name][window]={"variation":difference_ci(del_d[ix]),"B0_reduction":difference_ci((a["B0"]-b["B0"])[ix]),
                                   "B1_reduction":difference_ci((a["B1"]-b["B1"])[ix])}
    return head,effects,obtained


def seen_market():
    price=read_prices()
    curve={}
    for row in base.read_rows(BOND_FILE):
        if row["Cvtype"]=="1" and row["Yield"] and math.isclose(float(row["Yeartomatu"]),10):
            curve[row["Trddt"]]=float(row["Yield"])
    dates=sorted(price)
    lookup={d:i for i,d in enumerate(dates)}
    cur=sorted(curve)
    e=defaultdict(list)
    tests={"2022":("2022-01-01","2023-01-01"),
           "2024":("2024-01-01","2025-01-01"),
           "2024_before_policy":("2024-01-01","2024-09-24"),
           "2024_from_policy":("2024-09-24","2025-01-01"),
           "2025":("2025-01-01","2026-01-01")}
    historical={m:{r["trade_date"]:r for r in base.read_rows(ROOT/"structural_baseline"/f"test_{m}_predictions.csv")}
                for m in ("logit","gbdt","tabpfn")}
    for name,(first,end) in tests.items():
        a,b=bisect_left(dates,first),bisect_left(dates,end)
        for i in range(a,b):
            d,prior=dates[i],dates[i-1]
            if d in curve:
                k=bisect_left(cur,d)
                daily_log=math.log(price[d][1]/price[prior][1])
                daily_bp=100*(curve[d]-curve[cur[k-1]])
                e[name].append((daily_log,daily_bp))
        r=np.array(e[name])
        before=curve[cur[bisect_left(cur,first)-1]]
        after=curve[cur[bisect_left(cur,end)-1]]
        effect={}
        for model,table in historical.items():
            y=np.array([(int(table[d]["up"]),float(table[d]["p_B0"]),float(table[d]["p_B1"])) for d in dates[a:b]])
            z=(y[:,0]-y[:,1])**2-(y[:,0]-y[:,2])**2
            effect[model]=difference_ci(z)
        e[name]=dict(n=b-a,matched=len(r),stock_return_percent=100*(price[dates[b-1]][1]/price[dates[a-1]][1]-1),
                    yield_change_bp=100*(after-before),joint_daily_correlation=float(np.corrcoef(r.T)[0,1]),
                    structural=effect)
    return dict(e)


def policy_states(panel,forecasts):
    official=list(base.read_rows(DATA/"official_news_panel.csv"))
    rate=np.array([float(r["yield_10y_change_1"]) for r in official])
    results={}
    for m in ("logit","gbdt","tabpfn"):
        name=f"{m}_k3_original"
        if name not in forecasts:
            continue
        dates, ix, y, p=forecasts[name]
        z=criterion(y,p["B0"])-criterion(y,p["B1"])
        selected=np.array([d>=EXTENSION for d in dates])
        stock=panel["signed_gap"][ix][selected]
        past=rate[ix][selected]
        z=z[selected]
        groups={}
        for x in (0,1):
            for q in (0,1):
                members=((stock>=0)==x)&((past>=0)==q)
                groups[f"{x}{q}"]=group_effect(z,members)
        results[m]=groups
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true")
    option=parser.parse_args()
    panel=load_panel()
    variants,comparisons,forecasts=paired_variants(panel,option.partial)
    output=dict(variants=variants,comparisons=comparisons,market=seen_market(),states=policy_states(panel,forecasts))
    fn="additional_partial.json" if option.partial else "additional.json"
    (RESULTS/fn).write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False))
    print(f"{len(variants)} forecast variants, {len(comparisons)} controlled contrasts, {len(output['states'])} state profiles")


if __name__=="__main__":
    main()
