"""Paired inference and probability diagnostics for the original and expanded thesis."""
from bisect import bisect_left
from pathlib import Path
import argparse
import json
import math

import numpy as np
from scipy.stats import chi2, norm
from sklearn.linear_model import LogisticRegression

from build_panel import DATA, DEV, END, EXTENSION, HERE, POST_RELEASE, RESULTS, ROOT, TEST, base
from analyze_results import basic, draw_blocks
from run_baseline import STOCK_FILE, WINDOW, REFIT_EVERY

G = ("A0", "A1", "B0", "B1")
MODELS = ("logit", "gbdt", "tabpfn")
INTERVALS = {"full": TEST, "extension": EXTENSION, "post_release": POST_RELEASE, "shared": TEST}
FIRST_RELEASES = ("pmi", "gdp", "cpi", "ppi")
BINS = np.array((0.0, .40, .45, .50, .55, .60, 1.0))


def read_prices():
    table = {}
    for row in base.read_rows(STOCK_FILE):
        if row["Indexcd"] == "000300":
            table[row["Trddt"]] = (float(row["Opnindex"]), float(row["Clsindex"]))
    return table


def load_panel():
    data = list(base.read_rows(DATA / "official_news_panel.csv"))
    dates = [r["trade_date"] for r in data]
    keys = {t: i for i,t in enumerate(dates)}
    assert dates == sorted(keys)
    truth = np.array([int(r["up"]) for r in data])
    gap = np.array([float(r["opening_gap"]) for r in data])
    normalized_gap = gap / np.array([float(r["vol_close_20d"]) for r in data])
    rate = np.array([float(r["yield_10y_change_1"]) for r in data])
    rate_vol = np.array([np.std(rate[max(0,i-19):i+1]) for i in range(len(rate))])
    news = np.array([any(float(r[f"release_{x}_count"]) > 0 for x in FIRST_RELEASES)
                     or float(r["news_communication_documents"]) > 0 for r in data])
    dev = np.array([DEV <= d < TEST for d in dates])
    continuous = np.column_stack((np.abs(normalized_gap), rate_vol))
    continuous = (continuous - continuous[dev].mean(axis=0)) / continuous[dev].std(axis=0, ddof=1)
    instruments = np.column_stack((np.ones(len(data)), continuous[:,0], news, continuous[:,1]))
    return dict(dates=dates, keys=keys, y=truth, news=news, signed_gap=normalized_gap, W=instruments)


def get_forecasts(path, panel, begin=TEST, end=END, groups=G, exact_windows=True):
    rows = list(base.read_rows(path))
    dates = [row["trade_date"] for row in rows]
    if dates != [day for day in panel["dates"] if begin <= day < end]:
        raise ValueError(f"Dates do not match registered calendar: {path.name}")
    y = np.array([int(r["up"]) for r in rows])
    ixs = np.array([panel["keys"][d] for d in dates])
    if not np.array_equal(y,panel["y"][ixs]):
        raise ValueError(f"Outcome differs from official panel: {path.name}")
    data = panel["dates"]
    for j in range(0,len(rows),REFIT_EVERY):
        if not exact_windows:
            break
        i = ixs[j]
        if any((r["fit_start"],r["fit_end"]) != (data[i-WINDOW],data[i-1])
               for r in rows[j:j+REFIT_EVERY]):
            raise ValueError(f"Training metadata does not match fixed rolling rules: {path.name}")
    p = {}
    for g in groups:
        p[g] = np.array([float(r[f"p_{g}"]) for r in rows])
        if (p[g] < 0).any() or (p[g] > 1).any() or not np.isfinite(p[g]).all():
            raise ValueError(f"Invalid {g} probabilities: {path.name}")
        if any(r.get(f"fallback_{g}") for r in rows):
            raise ValueError(f"Fallback in registered evaluation: {path.name}")
    return dates, ixs, y, p


def difference_ci(z, block=20, alpha=.05):
    chunks = draw_blocks(len(z),min(block,len(z)))
    return basic(z,z[chunks].mean(axis=1),alpha)


def brier(y,p):
    return float(np.mean((p-y)**2))


def losses(y,p):
    return {g:(y-value)**2 for g,value in p.items()}


def scores(y,p,blocks=(20,)):
    e = losses(y,p)
    measures = {}
    if {"B0","B1"} <= e.keys():
        measures["post"] = e["B0"]-e["B1"]
    if {"A0","A1"} <= e.keys():
        measures["pre"] = e["A0"]-e["A1"]
    if {"post","pre"} <= measures.keys():
        measures["difference"] = measures["pre"]-measures["post"]
    return {"n":len(y),"brier":{g:float(v.mean()) for g,v in e.items()},
            "effect":{k:{str(b):difference_ci(a,b) for b in blocks} for k,a in measures.items()}}


def group_effect(z, indicator):
    ix = draw_blocks(len(z),20)
    element = z[ix]
    masks = indicator[ix]
    counts = masks.sum(axis=1)
    keep = (counts>0)&(counts<len(z))
    hit = (element*masks).sum(axis=1)[keep]/counts[keep]
    miss = (element*(~masks)).sum(axis=1)[keep]/(len(z)-counts[keep])
    on = z[indicator]
    off = z[~indicator]
    return {"event_n":int(indicator.sum()),"other_n":int((~indicator).sum()),
            "event":basic(on,hit),"other":basic(off,miss),
            "contrast":basic(np.array([on.mean()-off.mean()]),hit-miss),
            "bootstrap_draws":int(keep.sum())}


def long_run_cov(moment, lag):
    x = np.atleast_2d(moment)
    x = x - x.mean(axis=0)
    n=len(x)
    v=x.T@x/n
    for j in range(1,min(lag,n-1)+1):
        s=x[j:].T@x[:-j]/n
        v+=(1-j/(lag+1))*(s+s.T)
    return v


def wald(beta,cov):
    rank=int(np.linalg.matrix_rank(cov))
    if rank != len(beta):
        raise ValueError("Rank-deficient HAC covariance in declared Wald test")
    value=float(beta@np.linalg.solve(cov,beta))
    return {"statistic":value,"df":rank,"p":float(chi2.sf(value,rank))}


def cpa(z,X,lag):
    n=len(z)
    h=X*z[:,None]
    moment=h.mean(axis=0)
    common=wald(moment,long_run_cov(h,lag)/n)
    beta=np.linalg.lstsq(X,z,rcond=None)[0]
    error=z-X@beta
    inv=np.linalg.inv(X.T@X/n)
    v=inv@long_run_cov(X*error[:,None],lag)@inv/n
    se=np.sqrt(np.diag(v))
    return dict(moments=common,slopes=wald(beta[1:],v[1:,1:]),coefficients=beta.tolist(),
                lower=(beta-norm.ppf(.975)*se).tolist(),upper=(beta+norm.ppf(.975)*se).tolist(),n=n)


def murphy(y,p):
    index=np.searchsorted(BINS[1:-1],p,side="right")
    base_rate=y.mean()
    counts=[]
    reliability=0.0
    resolution=0.0
    p_star=np.zeros(len(y))
    for j in range(len(BINS)-1):
        mask=index==j
        nk=int(mask.sum())
        if not nk:
            counts.append({"n":0})
            continue
        mean_p=p[mask].mean()
        rate=y[mask].mean()
        counts.append({"n":nk,"mean_probability":float(mean_p),"frequency":float(rate)})
        p_star[mask]=mean_p
        reliability += nk/len(y)*(mean_p-rate)**2
        resolution += nk/len(y)*(rate-base_rate)**2
    uncertainty=base_rate*(1-base_rate)
    grouped=brier(y,p_star)
    raw=brier(y,p)
    assert math.isclose(grouped,reliability-resolution+uncertainty,abs_tol=1e-12)
    result=dict(raw=raw,reliability=float(reliability),resolution=float(resolution),
                uncertainty=float(uncertainty),within_bin_remainder=float(raw-grouped),bin_counts=counts,
                sd=float(p.std(ddof=1)),n_in_40_60=int(((p>=.4)&(p<=.6)).sum()))
    return result


def logit(p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)


def calibrate(dates,y,p):
    start=84
    xs={g:logit(p[g]) for g in ("B0","B1")}
    updated={g:np.full(len(y),np.nan) for g in xs}
    events=[]
    for i in range(start,len(y),21):
        train=slice(max(0,i-126),i)
        use=slice(i,i+21)
        row={"fit_start":dates[train.start],"fit_end":dates[i-1],"first_test":dates[i]}
        for g,x in xs.items():
            obj=LogisticRegression(C=1, solver="lbfgs",max_iter=1000,tol=1e-9)
            obj.fit(x[train],y[train])
            updated[g][use]=obj.predict_proba(x[use])[:,1]
            row[g]=dict(intercept=float(obj.intercept_[0]),slope=float(obj.coef_[0,0]))
        events.append(row)
    first_evaluated=max(start,bisect_left(dates,EXTENSION))
    mask=np.arange(len(y))>=first_evaluated
    raw={g:p[g][mask] for g in xs}
    corrected={g:pstar[mask] for g,pstar in updated.items()}
    assert all(np.isfinite(x).all() for x in corrected.values())
    r,ch=losses(y[mask],raw),losses(y[mask],corrected)
    return dict(first_calibration=dates[start],first_date=dates[first_evaluated],n=int(mask.sum()),raw=scores(y[mask],raw),
                calibrated=scores(y[mask],corrected),
                gain={g:difference_ci(r[g]-ch[g]) for g in xs},fits=events), updated


def decision(y,returns,p):
    rules={"always":np.ones(len(y),dtype=bool),**{g:x>.55 for g,x in p.items() if g in ("B0","B1")}}
    results={}
    for g,mask in rules.items():
        days=int(mask.sum())
        sharpe={}
        for cost in (0,5,10):
            simple=np.expm1((returns+np.log1p(-cost/1e4))*mask)
            sharpe[str(cost)]=float(np.sqrt(252)*simple.mean()/simple.std(ddof=1)) if simple.std(ddof=1) else None
        results[g]=dict(days=days,win=float(y[mask].mean()) if days else None,
                        mean_log_bp=float(10000*returns[mask].mean()) if days else None,sharpe=sharpe)
    levels={}
    for g,pred in p.items():
        if g not in ("B0","B1"):
            continue
        levels[g]=[]
        for label,mask in (("low",pred<.45),("neutral",(pred>=.45)&(pred<=.55)),("high",pred>.55)):
            days=int(mask.sum())
            levels[g].append(dict(level=label,days=days,up=float(y[mask].mean()) if days else None,
                                  mean_log_bp=float(10000*returns[mask].mean()) if days else None))
    return {"position":results,"levels":levels}


def precision(z):
    sigma=float(np.sqrt(long_run_cov(z[:,None],10)[0,0]))
    rows={}
    for n in (241,368,609):
        se=sigma/np.sqrt(n)
        eta=.001/se
        rows[str(n)]={"se":float(se),"half_width":float(norm.ppf(.975)*se),
                      "power_against_zero":float(norm.sf(norm.ppf(.975)-eta)+norm.cdf(-norm.ppf(.975)-eta)),
                      "mde_80_zero":float((norm.ppf(.975)+norm.ppf(.8))*se),
                      "mde_80_practical":float(.001+(norm.ppf(.975)+norm.ppf(.8))*se)}
    return {"hac_sd":sigma,"scenarios":rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    panel=load_panel()
    original=ROOT/"thesis_final/results"
    prices=read_prices()
    output={"old":{},"main":{},"groups":{},"murphy":{},"cpa":{},"calibration":{},"decision":{},"precision":{}}
    old_members={}
    new_members={}
    for model in MODELS:
        _, oi, y, p=get_forecasts(original/f"test_{model}_k3.csv",panel,end=EXTENSION,exact_windows=False)
        z=(p["B0"]-y)**2-(p["B1"]-y)**2
        output["old"][model]=dict(scores=scores(y,p),groups=group_effect(z,panel["news"][oi]))
        old_members[model]=p
        file=RESULTS/f"test_{model}_k3.csv"
        if not file.exists():
            if args.partial:
                continue
            raise FileNotFoundError(file)
        dates, ix, y, p=get_forecasts(file,panel)
        new_members[model]=p
        returns=np.array([math.log(prices[d][1]/prices[d][0]) for d in dates])
        if not np.array_equal(returns>0,y.astype(bool)):
            raise ValueError("Index returns and recorded direction disagree")
        z=(p["B0"]-y)**2-(p["B1"]-y)**2
        output["main"][model]={}
        output["groups"][model]={}
        output["cpa"][model]={}
        output["murphy"][model]={}
        output["decision"][model]={}
        for window,first in INTERVALS.items():
            start=bisect_left(dates,first)
            end=bisect_left(dates,EXTENSION) if window=="shared" else len(dates)
            cut=slice(start,end)
            selected={g:x[cut] for g,x in p.items()}
            output["main"][model][window]=scores(y[cut],selected,blocks=(20,10,40))
            if window in ("full","extension"):
                output["groups"][model][window]=group_effect(z[cut],panel["news"][ix[cut]])
                output["cpa"][model][window]={str(lag):cpa(z[cut],panel["W"][ix[cut]],lag) for lag in (10,20)}
                output["murphy"][model][window]={g:murphy(y[cut],x) for g,x in selected.items() if g in ("B0","B1")}
                output["decision"][model][window]=decision(y[cut],returns[cut],selected)
        output["calibration"][model], recalibrated=calibrate(dates,y,p)
        rows=[dict(date=d,up=int(y[j]),p_B0=float(p["B0"][j]),p_B1=float(p["B1"][j]),
                   calibrated_B0=float(recalibrated["B0"][j]),calibrated_B1=float(recalibrated["B1"][j]))
              for j,d in enumerate(dates) if np.isfinite(recalibrated["B0"][j])]
        base.write_rows(RESULTS/f"calibrated_{model}.csv",rows)

    # All forecasts contributing to each average predict the same dated outcome.
    old_y=panel["y"][oi]
    p={g:np.mean([x[g] for x in old_members.values()],axis=0) for g in G}
    old_effect=(p["B0"]-old_y)**2-(p["B1"]-old_y)**2
    output["old"]["ensemble"]=dict(scores=scores(old_y,p),groups=group_effect(old_effect,panel["news"][oi]))
    if len(new_members)==3:
        dates,ix,y,_=get_forecasts(RESULTS/"test_tabpfn_k3.csv",panel)
        p={g:np.mean([x[g] for x in new_members.values()],axis=0) for g in G}
        base.write_rows(RESULTS/"test_ensemble_k3.csv",
                        [dict(trade_date=d,up=int(y[j]),**{f"p_{g}":float(p[g][j]) for g in G}) for j,d in enumerate(dates)])
        output["main"]["ensemble"]={}
        for window,first in INTERVALS.items():
            cut=slice(bisect_left(dates,first),bisect_left(dates,EXTENSION) if window=="shared" else None)
            output["main"]["ensemble"][window]=scores(y[cut],{g:x[cut] for g,x in p.items()})

    for model in ("logit","gbdt"):
        filename=ROOT/"thesis_final/results"/f"development_{model}_k3.csv"
        rows=list(base.read_rows(filename))
        yi=np.array([int(row["up"]) for row in rows])
        if model=="logit":
            selected=json.loads((ROOT/"thesis_final/protocol.json").read_text())["logit_c"]["k3"]
            col={g:f"p_{g}_{float(selected[g]):g}" for g in ("B0","B1")}
        else:
            col={g:f"p_{g}" for g in ("B0","B1")}
        prob={g:np.array([float(r[name]) for r in rows]) for g,name in col.items()}
        e=losses(yi,prob)
        output["precision"][model]=precision(e["B0"]-e["B1"])
    name="diagnostics_partial.json" if args.partial else "diagnostics.json"
    (RESULTS/name).write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False))
    print("Diagnostics available for",sorted(output["main"]),"and the original 241-day ensemble.",flush=True)


if __name__=="__main__":
    main()
