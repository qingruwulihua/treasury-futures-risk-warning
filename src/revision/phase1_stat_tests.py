#!/usr/bin/env python3
"""
Phase 1: Three-Pillar Statistical Inference Suite on Frozen 609-Day Predictions.
Implements:
  1. Clark & West (2007, JoE) nested-model MSPE-adjusted test (Eq. 2.1, 3.9, 5.1)
  2. Giacomini & White (2006, Econometrica) unconditional & 1-step conditional CPA test
     (Theorem 1 Eq. 4, Theorem 4 Eq. 8) + Section 4 two-step dynamic forecast selection
  3. Henzi & Ziegel (2022, Biometrika) Brier & Log-score GROW e-values (Theorem 1-2,
     Table 1, Prop. 1-2, Sec. 4.1 mixture & Sec. 5.2 conditional trigger-day test)
  4. Nyberg (2011, IJF) asymmetric down-day (Y=0) / up-day (Y=1) DM tests &
     Pesaran-Timmermann (1992) market-timing test (Eq. 16)

Pure Python stdlib only (zero external dependencies).
"""
import csv
import json
import math
import os
from collections import defaultdict

BASE = "<TREASURY_ROOT>/thesis_revision"
PRED_DIR = os.path.join(BASE, "predictions")
DATA_PATH = os.path.join(BASE, "data", "official_news_panel.csv")
OUT_PATH = os.path.join(BASE, "results", "phase1_stat_tests.json")


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_sf(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def chi2_sf(x, df):
    """Upper-tail p-value for chi-square(df) using exact incomplete gamma series/CF."""
    if x <= 0.0:
        return 1.0
    a = df / 2.0
    z = x / 2.0
    # Regularized upper incomplete gamma Q(a, z)
    if z < a + 1.0:
        # Series for P(a, z), then Q = 1 - P
        ap = a
        term = 1.0 / a
        s = term
        for _ in range(200):
            ap += 1.0
            term *= z / ap
            s += term
            if abs(term) < abs(s) * 1e-14:
                break
        p = s * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p))
    else:
        # Lentz continued fraction for Q(a, z)
        b = z + 1.0 - a
        c = 1.0 / 1e-30
        d = 1.0 / b
        h = d
        for i in range(1, 200):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < 1e-30:
                d = 1e-30
            c = b + an / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-14:
                break
        q = math.exp(-z + a * math.log(z) - math.lgamma(a)) * h
        return max(0.0, min(1.0, q))


def invert_matrix(A):
    """Gauss-Jordan matrix inversion for small q x q matrices."""
    n = len(A)
    M = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-14:
            return None
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        M[col] = [v / div for v in M[col]]
        for r in range(n):
            if r != col:
                fac = M[r][col]
                M[r] = [M[r][c] - fac * M[col][c] for c in range(2 * n)]
    return [row[n:] for row in M]


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def nw_variance(xs, max_lag=5):
    """Newey-West Bartlett HAC estimator of Var(sqrt(n) * mean(xs))."""
    n = len(xs)
    if n < 2:
        return 0.0
    m = mean(xs)
    d = [x - m for x in xs]
    gamma0 = sum(x * x for x in d) / n
    var = gamma0
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        cov = sum(d[t] * d[t - lag] for t in range(lag, n)) / n
        var += 2.0 * w * cov
    return max(var, 1e-18)


def clark_west_test(y, p1, p2, nw_lag=5):
    """Clark & West (2007, JoE) nested-model MSPE-adjusted test (Model 1 nested in Model 2)."""
    n = len(y)
    e1_sq = [(yi - a) ** 2 for yi, a in zip(y, p1)]
    e2_sq = [(yi - b) ** 2 for yi, b in zip(y, p2)]
    adj = [(a - b) ** 2 for a, b in zip(p1, p2)]
    f = [a - (b - c) for a, b, c in zip(e1_sq, e2_sq, adj)]
    raw_diff = mean(e1_sq) - mean(e2_sq)
    adj_mean = mean(adj)
    f_bar = mean(f)
    var_ols = sum((fi - f_bar) ** 2 for fi in f) / max(n - 1, 1)
    t_ols = math.sqrt(n) * f_bar / math.sqrt(max(var_ols, 1e-18))
    var_hac = nw_variance(f, max_lag=nw_lag)
    t_hac = math.sqrt(n) * f_bar / math.sqrt(var_hac)
    return {
        "n": n,
        "bs_1": round(mean(e1_sq), 6),
        "bs_2": round(mean(e2_sq), 6),
        "raw_diff": round(raw_diff, 6),
        "adj_term": round(adj_mean, 6),
        "cw_diff": round(f_bar, 6),
        "t_ols": round(t_ols, 4),
        "p_one_sided_ols": round(norm_sf(t_ols), 4),
        "t_hac5": round(t_hac, 4),
        "p_one_sided_hac5": round(norm_sf(t_hac), 4),
    }


def gw_unconditional(dl, nw_lag=5):
    """Giacomini & White (2006, Econometrica) Theorem 4 unconditional test."""
    n = len(dl)
    m = mean(dl)
    var0 = nw_variance(dl, max_lag=0)
    var5 = nw_variance(dl, max_lag=nw_lag)
    t0 = math.sqrt(n) * m / math.sqrt(var0)
    t5 = math.sqrt(n) * m / math.sqrt(var5)
    return {
        "mean_dl": round(m, 6),
        "t_lag0": round(t0, 4),
        "p_two_lag0": round(2.0 * norm_sf(abs(t0)), 4),
        "t_hac5": round(t5, 4),
        "p_two_hac5": round(2.0 * norm_sf(abs(t5)), 4),
    }


def gw_conditional_cpa(dl, H_rows):
    """Giacomini & White (2006, Econometrica) Theorem 1 one-step CPA Wald test (Eq. 4)."""
    n = len(dl)
    q = len(H_rows[0])
    Z = [[h * d for h in hr] for hr, d in zip(H_rows, dl)]
    zbar = [sum(Z[t][j] for t in range(n)) / n for j in range(q)]
    Omega = [
        [sum(Z[t][i] * Z[t][j] for t in range(n)) / n for j in range(q)]
        for i in range(q)
    ]
    Oinv = invert_matrix(Omega)
    if Oinv is None:
        return {"q": q, "wald": None, "p_val": None, "note": "singular"}
    wald = n * sum(zbar[i] * Oinv[i][j] * zbar[j] for i in range(q) for j in range(q))
    # Also compute OLS regression coef delta_hat of dl on H_rows for GW Sec. 4
    HtH = [
        [sum(H_rows[t][i] * H_rows[t][j] for t in range(n)) for j in range(q)]
        for i in range(q)
    ]
    Htd = [sum(H_rows[t][i] * dl[t] for t in range(n)) for i in range(q)]
    HtH_inv = invert_matrix(HtH)
    delta = (
        [sum(HtH_inv[i][j] * Htd[j] for j in range(q)) for i in range(q)]
        if HtH_inv is not None
        else None
    )
    return {
        "n": n,
        "q": q,
        "wald": round(wald, 4),
        "p_val": round(chi2_sf(wald, q), 4),
        "delta_hat": [round(x, 6) for x in delta] if delta else None,
    }


def brier_grow_evalues(y, p, q, cond=None):
    """
    Henzi & Ziegel (2022, Biometrika) Theorem 2 & Table 1 GROW e-values for Brier score.
    Null H0: p dominates q (i.e. E[(p-Y)^2 - (q-Y)^2 | F_t] <= 0).
    Large e_t is evidence AGAINST H0 (i.e. evidence that q outperforms p).
    """
    n = len(y)
    if cond is None:
        cond = [1] * n
    # 5-point mixture xi_l = l/6 (Sec. 4.1)
    xis = [l / 6.0 for l in range(1, 6)]
    log_prods = [0.0] * len(xis)
    mix_traj = []
    # Fixed-weight eta = 0.25*p + 0.75*q (Sec. 5.2)
    log_fix = 0.0
    fix_traj = []
    active_days = 0
    for t in range(n):
        if cond[t] == 0 or abs(p[t] - q[t]) < 1e-12:
            mix_e = sum(math.exp(lp) for lp in log_prods) / len(xis)
            mix_traj.append(mix_e)
            fix_traj.append(math.exp(log_fix))
            continue
        active_days += 1
        m = 0.5 * (p[t] + q[t])
        m = max(1e-6, min(1.0 - 1e-6, m))
        for k, xi in enumerate(xis):
            eta = xi * m + (1.0 - xi) * q[t]
            eta = max(1e-6, min(1.0 - 1e-6, eta))
            e_t = (eta / m) if y[t] == 1 else ((1.0 - eta) / (1.0 - m))
            log_prods[k] += math.log(max(e_t, 1e-15))
        mix_e = sum(math.exp(lp) for lp in log_prods) / len(xis)
        mix_traj.append(mix_e)

        eta_f = 0.25 * p[t] + 0.75 * q[t]
        eta_f = max(1e-6, min(1.0 - 1e-6, eta_f))
        e_f = (eta_f / m) if y[t] == 1 else ((1.0 - eta_f) / (1.0 - m))
        log_fix += math.log(max(e_f, 1e-15))
        fix_traj.append(math.exp(log_fix))

    max_mix = max(mix_traj) if mix_traj else 1.0
    max_fix = max(fix_traj) if fix_traj else 1.0
    return {
        "active_days": active_days,
        "mix_final_e": round(mix_traj[-1], 4) if mix_traj else 1.0,
        "mix_max_e": round(max_mix, 4),
        "mix_p_av": round(min(1.0, 1.0 / max_mix), 4),
        "fix75_final_e": round(fix_traj[-1], 4) if fix_traj else 1.0,
        "fix75_max_e": round(max_fix, 4),
        "fix75_p_av": round(min(1.0, 1.0 / max_fix), 4),
    }


def logscore_grow_evalues(y, p, q, cond=None):
    """Henzi & Ziegel (2022, Table 1) GROW e-values for Logarithmic score."""
    n = len(y)
    if cond is None:
        cond = [1] * n
    xis = [l / 6.0 for l in range(1, 6)]
    log_prods = [0.0] * len(xis)
    mix_traj = []
    active_days = 0
    for t in range(n):
        pt = max(1e-6, min(1.0 - 1e-6, p[t]))
        qt = max(1e-6, min(1.0 - 1e-6, q[t]))
        if cond[t] == 0 or abs(pt - qt) < 1e-12:
            mix_traj.append(sum(math.exp(lp) for lp in log_prods) / len(xis))
            continue
        active_days += 1
        num = math.log((1.0 - pt) / (1.0 - qt))
        den = math.log((qt * (1.0 - pt)) / (pt * (1.0 - qt)))
        m = num / den
        m = max(1e-6, min(1.0 - 1e-6, m))
        for k, xi in enumerate(xis):
            eta = xi * m + (1.0 - xi) * qt
            eta = max(1e-6, min(1.0 - 1e-6, eta))
            e_t = (eta / m) if y[t] == 1 else ((1.0 - eta) / (1.0 - m))
            log_prods[k] += math.log(max(e_t, 1e-15))
        mix_traj.append(sum(math.exp(lp) for lp in log_prods) / len(xis))
    max_mix = max(mix_traj) if mix_traj else 1.0
    return {
        "active_days": active_days,
        "mix_final_e": round(mix_traj[-1], 4) if mix_traj else 1.0,
        "mix_max_e": round(max_mix, 4),
        "mix_p_av": round(min(1.0, 1.0 / max_mix), 4),
    }


def pesaran_timmermann(y, p, thr=0.5):
    """Pesaran & Timmermann (1992) market-timing test (Nyberg 2011 Eq. 16)."""
    n = len(y)
    yhat = [1 if pi > thr else 0 for pi in p]
    iuu = sum(1 for yi, fi in zip(y, yhat) if yi == 1 and fi == 1)
    idu = sum(1 for yi, fi in zip(y, yhat) if yi == 1 and fi == 0)
    iud = sum(1 for yi, fi in zip(y, yhat) if yi == 0 and fi == 1)
    idd = sum(1 for yi, fi in zip(y, yhat) if yi == 0 and fi == 0)
    if (iuu + idu) == 0 or (iud + idd) == 0:
        return {"cr": None, "ks": None, "pt": None, "p_one": None}
    hr = iuu / (iuu + idu)
    fr = iud / (iud + idd)
    ks = hr - fr
    ybar = mean(y)
    pbar = ybar * hr + (1.0 - ybar) * fr
    denom = pbar * (1.0 - pbar) / max(ybar * (1.0 - ybar), 1e-12)
    if denom <= 1e-14:
        return {"cr": round((iuu + idd) / n, 4), "ks": round(ks, 4), "pt": None, "p_one": None}
    pt = math.sqrt(n) * ks / math.sqrt(denom)
    return {
        "cr": round((iuu + idd) / n, 4),
        "n_up_pred": iuu + iud,
        "hr": round(hr, 4),
        "fr": round(fr, 4),
        "ks": round(ks, 4),
        "pt": round(pt, 4),
        "p_one": round(norm_sf(pt), 4),
    }


def load_panel():
    panel = {}
    with open(DATA_PATH, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            panel[row["trade_date"]] = row
    return panel


def load_preds(fname):
    rows = []
    with open(os.path.join(PRED_DIR, fname), encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    return rows


def main():
    panel = load_panel()
    # Compute 20-day rolling std of 10y yield 1d diff in panel (strictly lagged, using available panel rows)
    dates_sorted = sorted(panel.keys())
    y10_diff = []
    sru_proxy = {}
    for idx, d in enumerate(dates_sorted):
        val = float(panel[d].get("yield_10y_change_1", 0.0) or 0.0)
        y10_diff.append(val)
        win = y10_diff[max(0, idx - 19): idx + 1]
        m = mean(win)
        sd = math.sqrt(sum((x - m) ** 2 for x in win) / max(len(win), 1))
        sru_proxy[d] = sd

    models = {
        "TabPFN-v2": "test_tabpfn_k3.csv",
        "Logit": "test_logit_k3.csv",
        "Logit_SharedC": "test_sens_logit_shared.csv",
        "GBDT": "test_gbdt_k3.csv",
        "Ensemble": "test_ensemble_k3.csv",
    }

    windows = {
        "full_609d": ("2023-07-01", "2026-01-01"),
        "early_241d": ("2023-07-01", "2024-07-01"),
        "main_368d": ("2024-07-01", "2026-01-01"),
        "postpub_126d": ("2025-07-01", "2026-01-01"),
    }

    out = {}
    for mname, fname in models.items():
        all_rows = load_preds(fname)
        out[mname] = {}
        for wname, (d0, d1) in windows.items():
            sub = [r for r in all_rows if d0 <= r["trade_date"] < d1]
            y = [int(float(r["up"])) for r in sub]
            pB0 = [float(r["p_B0"]) for r in sub]
            pB1 = [float(r["p_B1"]) for r in sub]
            dl_brier = [(yi - a) ** 2 - (yi - b) ** 2 for yi, a, b in zip(y, pB0, pB1)]

            res = {
                "n": len(sub),
                "cw_B0_vs_B1": clark_west_test(y, pB0, pB1),
                "gw_uncond_B0_vs_B1": gw_unconditional(dl_brier),
                "evalue_brier_H0_B0dom": brier_grow_evalues(y, pB0, pB1),
                "evalue_brier_H0_B1dom": brier_grow_evalues(y, pB1, pB0),
                "evalue_log_H0_B0dom": logscore_grow_evalues(y, pB0, pB1),
                "evalue_log_H0_B1dom": logscore_grow_evalues(y, pB1, pB0),
            }

            # Conditional trigger-day E-value (Henzi & Ziegel Sec. 5.2): c_t = 1{max(pB0, pB1) >= 0.55}
            cond55 = [1 if max(a, b) >= 0.55 else 0 for a, b in zip(pB0, pB1)]
            res["evalue_brier_trig55_H0_B0dom"] = brier_grow_evalues(y, pB0, pB1, cond=cond55)
            res["evalue_brier_trig55_H0_B1dom"] = brier_grow_evalues(y, pB1, pB0, cond=cond55)

            # Also A0 vs A1 if available
            if "p_A0" in sub[0] and "p_A1" in sub[0]:
                pA0 = [float(r["p_A0"]) for r in sub]
                pA1 = [float(r["p_A1"]) for r in sub]
                res["cw_A0_vs_A1"] = clark_west_test(y, pA0, pA1)

            # GW 1-step conditional CPA tests
            # (a) Lagged loss difference h_t = (1, dl_{t-1})
            H_lag = [[1.0, dl_brier[t - 1]] for t in range(1, len(dl_brier))]
            res["gw_cpa_lag1"] = gw_conditional_cpa(dl_brier[1:], H_lag)

            # (b) High-confidence trigger state h_t = (1, 1{max(pB0,pB1)>=0.55})
            H_trig = [[1.0, float(c)] for c in cond55]
            res["gw_cpa_trig55"] = gw_conditional_cpa(dl_brier, H_trig)

            # (c) Market state h_t = (1, abs_gap/vol20, sru_10y_20d)
            H_state = []
            for r in sub:
                dt = r["trade_date"]
                pr = panel.get(dt, {})
                ag = float(pr.get("abs_opening_gap", 0.0) or 0.0)
                v20 = max(float(pr.get("vol_close_20d", 0.01) or 0.01), 1e-4)
                H_state.append([1.0, ag / v20, sru_proxy.get(dt, 0.0)])
            res["gw_cpa_state"] = gw_conditional_cpa(dl_brier, H_state)

            # (d) Post-9/24 policy regime (only meaningful in full_609d and main_368d)
            if wname in ("full_609d", "main_368d"):
                H_reg = [[1.0, 1.0 if r["trade_date"] >= "2024-09-24" else 0.0] for r in sub]
                res["gw_cpa_regime924"] = gw_conditional_cpa(dl_brier, H_reg)

            # Nyberg (2011) Asymmetric down-day (Y=0) & up-day (Y=1) tests + PT test
            dl_down = [d for d, yi in zip(dl_brier, y) if yi == 0]
            dl_up = [d for d, yi in zip(dl_brier, y) if yi == 1]
            res["nyberg_down_days"] = {
                "n": len(dl_down),
                **gw_unconditional(dl_down),
            }
            res["nyberg_up_days"] = {
                "n": len(dl_up),
                **gw_unconditional(dl_up),
            }
            res["pt_B0_050"] = pesaran_timmermann(y, pB0, 0.50)
            res["pt_B1_050"] = pesaran_timmermann(y, pB1, 0.50)
            res["pt_B0_055"] = pesaran_timmermann(y, pB0, 0.55)
            res["pt_B1_055"] = pesaran_timmermann(y, pB1, 0.55)

            out[mname][wname] = res

        # GW Sec. 4 Two-step dynamic selection: train delta on early_241d, evaluate on main_368d
        early = [r for r in all_rows if "2023-07-01" <= r["trade_date"] < "2024-07-01"]
        main_s = [r for r in all_rows if "2024-07-01" <= r["trade_date"] < "2026-01-01"]
        y_e = [int(float(r["up"])) for r in early]
        dl_e = [(yi - float(r["p_B0"])) ** 2 - (yi - float(r["p_B1"])) ** 2 for yi, r in zip(y_e, early)]
        H_e = [
            [1.0, 1.0 if max(float(r["p_B0"]), float(r["p_B1"])) >= 0.55 else 0.0]
            for r in early
        ]
        cpa_e = gw_conditional_cpa(dl_e, H_e)
        delta_e = cpa_e["delta_hat"]
        if delta_e is not None:
            hybrid_losses = []
            b0_losses = []
            b1_losses = []
            choose_b1 = 0
            for r in main_s:
                yi = int(float(r["up"]))
                p0, p1 = float(r["p_B0"]), float(r["p_B1"])
                h = [1.0, 1.0 if max(p0, p1) >= 0.55 else 0.0]
                pred_dl = delta_e[0] * h[0] + delta_e[1] * h[1]
                l0, l1 = (yi - p0) ** 2, (yi - p1) ** 2
                b0_losses.append(l0)
                b1_losses.append(l1)
                if pred_dl > 0:
                    hybrid_losses.append(l1)
                    choose_b1 += 1
                else:
                    hybrid_losses.append(l0)
            out[mname]["gw_hybrid_241_to_368"] = {
                "delta_trained_241d": delta_e,
                "choose_B1_share": round(choose_b1 / len(main_s), 4),
                "bs_B0": round(mean(b0_losses), 6),
                "bs_B1": round(mean(b1_losses), 6),
                "bs_hybrid": round(mean(hybrid_losses), 6),
            }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # Print crisp console summary for main_368d and full_609d
    for wname in ["main_368d", "full_609d", "postpub_126d"]:
        print(f"\n================ {wname} ================")
        for mname in models:
            r = out[mname][wname]
            cw = r["cw_B0_vs_B1"]
            gw_u = r["gw_uncond_B0_vs_B1"]
            ev_b1 = r["evalue_brier_H0_B0dom"]
            ev_b0 = r["evalue_brier_H0_B1dom"]
            ev_t55 = r["evalue_brier_trig55_H0_B0dom"]
            cpa_t = r["gw_cpa_trig55"]
            cpa_s = r["gw_cpa_state"]
            dn = r["nyberg_down_days"]
            up = r["nyberg_up_days"]
            print(
                f"{mname:13s} | raw={cw['raw_diff']:+.6f} adj={cw['adj_term']:.6f} "
                f"CW={cw['cw_diff']:+.6f} (t={cw['t_ols']:+.2f}, p1={cw['p_one_sided_ols']:.3f}) | "
                f"GW_u(t={gw_u['t_hac5']:+.2f},p={gw_u['p_two_hac5']:.3f}) | "
                f"CPA_trig(W={cpa_t['wald']},p={cpa_t['p_val']}) CPA_st(W={cpa_s['wald']},p={cpa_s['p_val']}) | "
                f"E_B1>B0(max={ev_b1['mix_max_e']:.2f},t55={ev_t55['mix_max_e']:.2f}) E_B0>B1(max={ev_b0['mix_max_e']:.2f}) | "
                f"Down(dl={dn['mean_dl']:+.5f},t={dn['t_hac5']:+.2f}) Up(dl={up['mean_dl']:+.5f},t={up['t_hac5']:+.2f})"
            )


if __name__ == "__main__":
    main()
