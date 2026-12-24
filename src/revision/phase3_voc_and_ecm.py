#!/usr/bin/env python3
"""
Phase 3:
  Part A: Kelly, Malamud & Zhou (2024, JF) High-Dimensional Random Fourier Features (RFF)
          + Heavy L2 Shrinkage ("Virtue of Complexity" regularization path)
  Part B: Nyberg (2011, IJF) Dynamic Error-Correction Probit (ECM-Probit)
          + Static Probit benchmark + Pesaran-Timmermann (1992) directional test

Strictly adheres to 1,000-day rolling window, 21-day refit, zero-lookahead PIT rules.
Pure Python stdlib only (vectorized via C-level map(mul, ...)).
"""
import csv
import json
import math
import os
import random
from operator import mul

BASE = "<TREASURY_ROOT>/thesis_revision"
PANEL_PATH = os.path.join(BASE, "data", "official_news_panel.csv")
OUT_JSON = os.path.join(BASE, "results", "phase3_voc_and_ecm.json")
OUT_CSV = os.path.join(BASE, "predictions", "phase3_voc_ecm_preds.csv")

STOCK_AND_OPEN = [
    "return_close_prev", "return_close_5d", "return_intraday_prev",
    "return_overnight_prev", "mean_intraday_5d", "mean_intraday_20d",
    "vol_close_20d", "vol_close_60d", "range_prev", "days_since_trade",
    "tuesday", "wednesday", "thursday", "friday",
    "opening_gap", "abs_opening_gap", "opening_gap_sq", "gap_x_vol_20d",
]
NEWS_K3 = [
    "news_growth_documents", "news_inflation_documents",
    "news_operations_documents", "news_communication_documents",
    "release_pmi_count", "release_pmi_value", "release_pmi_change",
    "release_gdp_count", "release_gdp_value", "release_gdp_change",
    "release_cpi_count", "release_cpi_value", "release_cpi_change",
    "release_ppi_count", "release_ppi_value", "release_ppi_change",
    "omo_repo7_log_amount", "omo_repo7_rate", "omo_repo7_rate_change_bp",
    "omo_mlf_changed_bp", "omo_no_operation", "omo_operations_other_term",
    "omo_missing_extraction", "rare_rate_action",
]
BOND_RAW = [
    "yield_1y", "yield_1y_change_1", "yield_1y_change_5",
    "yield_3y", "yield_3y_change_1", "yield_3y_change_5",
    "yield_5y", "yield_5y_change_1", "yield_5y_change_5",
    "yield_7y", "yield_7y_change_1", "yield_7y_change_5",
    "yield_10y", "yield_10y_change_1", "yield_10y_change_5",
]

SQRT2 = math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / SQRT2))


def norm_sf(x):
    return 0.5 * math.erfc(x / SQRT2)


def norm_pdf(x):
    return INV_SQRT2PI * math.exp(-0.5 * x * x)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def cholesky_solve(A, b):
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        Li = L[i]
        Ai = A[i]
        for j in range(i):
            Lj = L[j]
            s = sum(map(mul, Li[:j], Lj[:j])) if j else 0.0
            Li[j] = (Ai[j] - s) / Lj[j]
        s = sum(map(mul, Li[:i], Li[:i])) if i else 0.0
        val = Ai[i] - s
        Li[i] = math.sqrt(val if val > 1e-12 else 1e-12)
    y = [0.0] * n
    for i in range(n):
        Li = L[i]
        s = b[i] - (sum(map(mul, Li[:i], y[:i])) if i else 0.0)
        y[i] = s / Li[i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s -= L[k][i] * x[k]
        x[i] = s / L[i][i]
    return x


def standardize_fit_transform(X_tr, X_te):
    n = len(X_tr)
    p = len(X_tr[0])
    means = [sum(row[j] for row in X_tr) / n for j in range(p)]
    stds = []
    for j in range(p):
        m = means[j]
        v = sum((row[j] - m) ** 2 for row in X_tr) / n
        s = math.sqrt(v)
        stds.append(s if s > 1e-10 else 1.0)
    Z_tr = [[(row[j] - means[j]) / stds[j] for j in range(p)] for row in X_tr]
    Z_te = [[(row[j] - means[j]) / stds[j] for j in range(p)] for row in X_te]
    return Z_tr, Z_te


def build_rff(Z_tr, Z_te, W, b_vec):
    P = len(W)
    scale = math.sqrt(2.0 / P)
    cos = math.cos

    def transform(Z):
        return [
            [scale * cos(sum(map(mul, W[j], z)) + b_vec[j]) for j in range(P)]
            for z in Z
        ]

    return transform(Z_tr), transform(Z_te)


def gram_and_rhs(S_tr, y_tr):
    T = len(S_tr)
    P = len(S_tr[0])
    invT = 1.0 / T
    y_mean = sum(y_tr) * invT
    yc = [y - y_mean for y in y_tr]
    # Transpose to columns for C-level dot products
    cols = []
    s_mean = []
    for j in range(P):
        col = [row[j] for row in S_tr]
        mj = sum(col) * invT
        s_mean.append(mj)
        cols.append([v - mj for v in col])
    G = [[0.0] * P for _ in range(P)]
    rhs = [sum(map(mul, cols[j], yc)) * invT for j in range(P)]
    for j in range(P):
        cj = cols[j]
        Gj = G[j]
        for k in range(j, P):
            val = sum(map(mul, cj, cols[k])) * invT
            Gj[k] = val
            G[k][j] = val
    return G, rhs, s_mean, y_mean


def predict_ridge_sub(G_full, rhs_full, s_mean_full, y_mean, S_te, P_sub, z_pen):
    A = [G_full[i][:P_sub] for i in range(P_sub)]
    for i in range(P_sub):
        A[i][i] += z_pen
    w = cholesky_solve(A, rhs_full[:P_sub])
    sm = s_mean_full[:P_sub]
    preds = []
    for row in S_te:
        val = y_mean + sum(w[j] * (row[j] - sm[j]) for j in range(P_sub))
        preds.append(max(0.02, min(0.98, val)))
    return preds


def fit_l2_probit(X_tr, y_tr, C=0.01, max_iter=5):
    n = len(X_tr)
    p = len(X_tr[0])
    invn = 1.0 / n
    means = [sum(row[j] for row in X_tr) * invn for j in range(p)]
    stds = []
    for j in range(p):
        m = means[j]
        v = sum((row[j] - m) ** 2 for row in X_tr) * invn
        s = math.sqrt(v)
        stds.append(s if s > 1e-10 else 1.0)
    Xs = [[1.0] + [(row[j] - means[j]) / stds[j] for j in range(p)] for row in X_tr]
    d = p + 1
    # Column view of Xs for C-level dot products
    Xcols = [[Xs[i][j] for i in range(n)] for j in range(d)]
    lam = 1.0 / C
    w = [0.0] * d

    for _ in range(max_iter):
        g_vec = [0.0] * n
        wt_vec = [0.0] * n
        for i in range(n):
            eta = sum(map(mul, w, Xs[i]))
            if eta > 6.0:
                eta = 6.0
            elif eta < -6.0:
                eta = -6.0
            phi = norm_pdf(eta)
            Phi = norm_cdf(eta)
            if Phi < 1e-7:
                Phi = 1e-7
            elif Phi > 1.0 - 1e-7:
                Phi = 1.0 - 1e-7
            denom = Phi * (1.0 - Phi)
            g_vec[i] = -(y_tr[i] - Phi) * (phi / denom)
            wt = (phi * phi) / denom
            wt_vec[i] = wt if wt > 1e-7 else 1e-7

        grad = [sum(map(mul, Xcols[j], g_vec)) for j in range(d)]
        H = [[0.0] * d for _ in range(d)]
        for j in range(d):
            w_xj = list(map(mul, wt_vec, Xcols[j]))
            Hj = H[j]
            for k in range(j, d):
                val = sum(map(mul, w_xj, Xcols[k]))
                Hj[k] = val
                H[k][j] = val
        for j in range(1, d):
            grad[j] += lam * w[j]
            H[j][j] += lam
        H[0][0] += 1e-8
        step = cholesky_solve(H, grad)
        max_step = max(abs(s) for s in step)
        w = [w[j] - step[j] for j in range(d)]
        if max_step < 1e-5:
            break
    return w, means, stds


def predict_l2_probit(X_te, model):
    w, means, stds = model
    p = len(means)
    out = []
    for row in X_te:
        eta = w[0] + sum(w[j + 1] * ((row[j] - means[j]) / stds[j]) for j in range(p))
        eta = max(-6.0, min(6.0, eta))
        out.append(max(1e-6, min(1.0 - 1e-6, norm_cdf(eta))))
    return out


def build_ecm_filtered(X_seq, y_lag_seq, alpha):
    n = len(X_seq)
    p = len(X_seq[0])
    Xf = []
    yf = []
    prev_x = [0.0] * p
    prev_y = 0.5
    one_m_a = 1.0 - alpha
    for t in range(n):
        xt = X_seq[t]
        if alpha == 0.0:
            cur_x = xt
            cur_y = y_lag_seq[t]
        else:
            cur_x = [xt[j] + alpha * prev_x[j] for j in range(p)]
            cur_y = one_m_a * y_lag_seq[t] + alpha * prev_y
        Xf.append(cur_x)
        yf.append(cur_y)
        prev_x = cur_x
        prev_y = cur_y
    return Xf, yf


def nw_var(xs, max_lag=5):
    n = len(xs)
    m = mean(xs)
    d = [x - m for x in xs]
    v = sum(x * x for x in d) / max(n, 1)
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        v += 2.0 * w * sum(d[t] * d[t - lag] for t in range(lag, n)) / n
    return max(v, 1e-18)


def pesaran_timmermann(y, p_hat):
    n = len(y)
    yhat = [1 if p >= 0.5 else 0 for p in p_hat]
    py = mean(y)
    px = mean(yhat)
    p_acc = mean([1.0 if a == b else 0.0 for a, b in zip(y, yhat)])
    p_star = py * px + (1.0 - py) * (1.0 - px)
    var_p = p_star * (1.0 - p_star) / n
    var_pstar = (
        ((2.0 * py - 1.0) ** 2) * px * (1.0 - px) / n
        + ((2.0 * px - 1.0) ** 2) * py * (1.0 - py) / n
        + 4.0 * py * px * (1.0 - py) * (1.0 - px) / (n * n)
    )
    denom = math.sqrt(max(var_p - var_pstar, 1e-12))
    pt_stat = (p_acc - p_star) / denom
    return round(p_acc, 4), round(pt_stat, 3), round(norm_sf(pt_stat), 4)


def eval_pair(y, p0, p1):
    n = len(y)
    l0 = [(yi - a) ** 2 for yi, a in zip(y, p0)]
    l1 = [(yi - b) ** 2 for yi, b in zip(y, p1)]
    adj = [(a - b) ** 2 for a, b in zip(p0, p1)]
    dl = [a - b for a, b in zip(l0, l1)]
    f_cw = [a - (b - c) for a, b, c in zip(l0, l1, adj)]
    bs0, bs1 = mean(l0), mean(l1)
    raw = bs0 - bs1
    t_gw = math.sqrt(n) * raw / math.sqrt(nw_var(dl, 5))
    cw_m = mean(f_cw)
    var_cw = sum((x - cw_m) ** 2 for x in f_cw) / max(n - 1, 1)
    t_cw = math.sqrt(n) * cw_m / math.sqrt(max(var_cw, 1e-18))

    def ll(p):
        return mean([-(yi * math.log(max(1e-6, min(1 - 1e-6, pi))) + (1 - yi) * math.log(max(1e-6, min(1 - 1e-6, 1 - pi)))) for yi, pi in zip(y, p)])

    def auroc(p):
        pos = [pi for yi, pi in zip(y, p) if yi == 1]
        neg = [pi for yi, pi in zip(y, p) if yi == 0]
        if not pos or not neg:
            return None
        wins = 0.0
        for a in pos:
            for b in neg:
                if a > b:
                    wins += 1.0
                elif a == b:
                    wins += 0.5
        return wins / (len(pos) * len(neg))

    acc0, pt0, ptp0 = pesaran_timmermann(y, p0)
    acc1, pt1, ptp1 = pesaran_timmermann(y, p1)
    dl_dn = [d for d, yi in zip(dl, y) if yi == 0]
    dl_up = [d for d, yi in zip(dl, y) if yi == 1]
    t_dn = math.sqrt(len(dl_dn)) * mean(dl_dn) / math.sqrt(nw_var(dl_dn, 5)) if len(dl_dn) > 5 else 0.0
    t_up = math.sqrt(len(dl_up)) * mean(dl_up) / math.sqrt(nw_var(dl_up, 5)) if len(dl_up) > 5 else 0.0

    return {
        "n": n,
        "bs0": round(bs0, 6),
        "bs1": round(bs1, 6),
        "delta_bs": round(raw, 6),
        "t_gw_hac5": round(t_gw, 3),
        "p_gw_two": round(2.0 * norm_sf(abs(t_gw)), 4),
        "cw_diff": round(cw_m, 6),
        "t_cw": round(t_cw, 3),
        "p_cw_one": round(norm_sf(t_cw), 4),
        "ll0": round(ll(p0), 6),
        "ll1": round(ll(p1), 6),
        "auc0": round(auroc(p0), 4),
        "auc1": round(auroc(p1), 4),
        "acc0": acc0, "pt0": pt0, "pt_p0": ptp0,
        "acc1": acc1, "pt1": pt1, "pt_p1": ptp1,
        "mean_p0": round(mean(p0), 4),
        "mean_p1": round(mean(p1), 4),
        "t_down": round(t_dn, 2),
        "t_up": round(t_up, 2),
    }


def main():
    rows = []
    with open(PANEL_PATH, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            r["_y_up"] = int(float(r["up"]))
            rows.append(r)

    N = len(rows)
    eval_start = next(i for i, r in enumerate(rows) if r["trade_date"] >= "2023-07-01")
    window = 1000
    refit = 21

    B0_cols = STOCK_AND_OPEN + NEWS_K3
    B1_cols = B0_cols + BOND_RAW
    d0 = len(B0_cols)
    d1 = len(B1_cols)

    X0_all = [[float(r[c] or 0.0) for c in B0_cols] for r in rows]
    X1_all = [[float(r[c] or 0.0) for c in B1_cols] for r in rows]
    y_all = [r["_y_up"] for r in rows]
    y_lag_all = [0.5] + [float(y_all[t - 1]) for t in range(1, N)]

    rng = random.Random(20260303)
    P_MAX = 150
    P_GRID = [50, 100, 150]
    Z_GRID = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]

    gamma0 = 1.0 / math.sqrt(d0)
    gamma1 = 1.0 / math.sqrt(d1)
    W0 = [[rng.gauss(0.0, gamma0) for _ in range(d0)] for _ in range(P_MAX)]
    b0 = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(P_MAX)]
    W1 = [[rng.gauss(0.0, gamma1) for _ in range(d1)] for _ in range(P_MAX)]
    b1 = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(P_MAX)]

    dates_eval = [rows[t]["trade_date"] for t in range(eval_start, N)]
    y_eval = [y_all[t] for t in range(eval_start, N)]

    lin_preds = {("B0", z): [] for z in Z_GRID}
    lin_preds.update({("B1", z): [] for z in Z_GRID})
    rff_preds = {("B0", P, z): [] for P in P_GRID for z in Z_GRID}
    rff_preds.update({("B1", P, z): [] for P in P_GRID for z in Z_GRID})

    probit_static = {"B0": [], "B1": []}
    ecm_probit = {"B0": [], "B1": []}
    ecm_alphas = {"B0": [], "B1": []}
    ALPHA_GRID = [0.0, 0.3, 0.6, 0.85]

    for block_start in range(eval_start, N, refit):
        block_end = min(block_start + refit, N)
        tr_start = block_start - window
        tr_end = block_start

        X0_tr, X0_te = X0_all[tr_start:tr_end], X0_all[block_start:block_end]
        X1_tr, X1_te = X1_all[tr_start:tr_end], X1_all[block_start:block_end]
        y_tr = y_all[tr_start:tr_end]

        Z0_tr, Z0_te = standardize_fit_transform(X0_tr, X0_te)
        Z1_tr, Z1_te = standardize_fit_transform(X1_tr, X1_te)

        # Part A1: Linear Ridge path
        G0_lin, r0_lin, m0_lin, ym = gram_and_rhs(Z0_tr, y_tr)
        G1_lin, r1_lin, m1_lin, _ = gram_and_rhs(Z1_tr, y_tr)
        for z in Z_GRID:
            lin_preds[("B0", z)].extend(predict_ridge_sub(G0_lin, r0_lin, m0_lin, ym, Z0_te, d0, z))
            lin_preds[("B1", z)].extend(predict_ridge_sub(G1_lin, r1_lin, m1_lin, ym, Z1_te, d1, z))

        # Part A2: RFF Ridge path (P = 50, 100, 150)
        S0_tr, S0_te = build_rff(Z0_tr, Z0_te, W0, b0)
        S1_tr, S1_te = build_rff(Z1_tr, Z1_te, W1, b1)
        G0_rff, r0_rff, m0_rff, _ = gram_and_rhs(S0_tr, y_tr)
        G1_rff, r1_rff, m1_rff, _ = gram_and_rhs(S1_tr, y_tr)
        for P in P_GRID:
            for z in Z_GRID:
                rff_preds[("B0", P, z)].extend(predict_ridge_sub(G0_rff, r0_rff, m0_rff, ym, S0_te, P, z))
                rff_preds[("B1", P, z)].extend(predict_ridge_sub(G1_rff, r1_rff, m1_rff, ym, S1_te, P, z))

        # Part B: Static Probit & Nyberg ECM-Probit
        m_st0 = fit_l2_probit(X0_tr, y_tr, C=0.01, max_iter=5)
        m_st1 = fit_l2_probit(X1_tr, y_tr, C=0.01, max_iter=5)
        probit_static["B0"].extend(predict_l2_probit(X0_te, m_st0))
        probit_static["B1"].extend(predict_l2_probit(X1_te, m_st1))

        y_lag_blk = y_lag_all[tr_start:block_end]
        for tag, X_blk in [("B0", X0_all[tr_start:block_end]), ("B1", X1_all[tr_start:block_end])]:
            best_alpha = 0.0
            best_val_bs = 1e9
            for a in ALPHA_GRID:
                Xf_all, yf_all = build_ecm_filtered(X_blk[:window], y_lag_blk[:window], a)
                X_aug_tr = [Xf_all[i] + [yf_all[i]] for i in range(800)]
                X_aug_va = [Xf_all[i] + [yf_all[i]] for i in range(800, window)]
                mdl = fit_l2_probit(X_aug_tr, y_tr[:800], C=0.01, max_iter=2)
                p_va = predict_l2_probit(X_aug_va, mdl)
                bs_va = mean([(y_tr[800 + k] - p_va[k]) ** 2 for k in range(200)])
                if bs_va < best_val_bs:
                    best_val_bs = bs_va
                    best_alpha = a
            ecm_alphas[tag].append(best_alpha)
            Xf_full, yf_full = build_ecm_filtered(X_blk, y_lag_blk, best_alpha)
            X_aug_tr_full = [Xf_full[i] + [yf_full[i]] for i in range(window)]
            X_aug_te_full = [Xf_full[i] + [yf_full[i]] for i in range(window, len(X_blk))]
            mdl_full = fit_l2_probit(X_aug_tr_full, y_tr, C=0.01, max_iter=5)
            ecm_probit[tag].extend(predict_l2_probit(X_aug_te_full, mdl_full))

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        cols = [
            "trade_date", "y_up",
            "lin_z10_B0", "lin_z10_B1", "lin_z100_B0", "lin_z100_B1",
            "rff150_z10_B0", "rff150_z10_B1", "rff150_z100_B0", "rff150_z100_B1",
            "probit_static_B0", "probit_static_B1",
            "ecm_probit_B0", "ecm_probit_B1",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i in range(len(dates_eval)):
            w.writerow({
                "trade_date": dates_eval[i],
                "y_up": y_eval[i],
                "lin_z10_B0": round(lin_preds[("B0", 10.0)][i], 6),
                "lin_z10_B1": round(lin_preds[("B1", 10.0)][i], 6),
                "lin_z100_B0": round(lin_preds[("B0", 100.0)][i], 6),
                "lin_z100_B1": round(lin_preds[("B1", 100.0)][i], 6),
                "rff150_z10_B0": round(rff_preds[("B0", 150, 10.0)][i], 6),
                "rff150_z10_B1": round(rff_preds[("B1", 150, 10.0)][i], 6),
                "rff150_z100_B0": round(rff_preds[("B0", 150, 100.0)][i], 6),
                "rff150_z100_B1": round(rff_preds[("B1", 150, 100.0)][i], 6),
                "probit_static_B0": round(probit_static["B0"][i], 6),
                "probit_static_B1": round(probit_static["B1"][i], 6),
                "ecm_probit_B0": round(ecm_probit["B0"][i], 6),
                "ecm_probit_B1": round(ecm_probit["B1"][i], 6),
            })

    windows = {
        "full_609d": ("2023-07-01", "2026-01-01"),
        "early_241d": ("2023-07-01", "2024-07-01"),
        "main_368d": ("2024-07-01", "2026-01-01"),
        "postpub_126d": ("2025-07-01", "2026-01-01"),
    }
    summary = {
        "ecm_selected_alphas": {
            "B0_mean": round(mean(ecm_alphas["B0"]), 3),
            "B1_mean": round(mean(ecm_alphas["B1"]), 3),
            "B0_counts": {str(a): ecm_alphas["B0"].count(a) for a in ALPHA_GRID},
            "B1_counts": {str(a): ecm_alphas["B1"].count(a) for a in ALPHA_GRID},
        },
        "windows": {},
    }

    for wname, (d0_s, d1_s) in windows.items():
        idxs = [i for i, dt in enumerate(dates_eval) if d0_s <= dt < d1_s]
        yw = [y_eval[i] for i in idxs]
        w_res = {"linear_ridge": {}, "rff_ridge": {}, "probit": {}}

        for z in Z_GRID:
            p0 = [lin_preds[("B0", z)][i] for i in idxs]
            p1 = [lin_preds[("B1", z)][i] for i in idxs]
            w_res["linear_ridge"][f"z={z}"] = eval_pair(yw, p0, p1)

        for P in P_GRID:
            w_res["rff_ridge"][f"P={P}"] = {}
            for z in Z_GRID:
                p0 = [rff_preds[("B0", P, z)][i] for i in idxs]
                p1 = [rff_preds[("B1", P, z)][i] for i in idxs]
                w_res["rff_ridge"][f"P={P}"][f"z={z}"] = eval_pair(yw, p0, p1)

        w_res["probit"]["static_B1_vs_B0"] = eval_pair(
            yw, [probit_static["B0"][i] for i in idxs], [probit_static["B1"][i] for i in idxs]
        )
        w_res["probit"]["ecm_B1_vs_B0"] = eval_pair(
            yw, [ecm_probit["B0"][i] for i in idxs], [ecm_probit["B1"][i] for i in idxs]
        )
        w_res["probit"]["ecm_B0_vs_static_B0"] = eval_pair(
            yw, [probit_static["B0"][i] for i in idxs], [ecm_probit["B0"][i] for i in idxs]
        )
        summary["windows"][wname] = w_res

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("ECM-Probit Selected Alphas:", summary["ecm_selected_alphas"])
    for wname in ["main_368d", "full_609d", "postpub_126d"]:
        print(f"\n================ {wname} ================")
        wr = summary["windows"][wname]
        print("--- Linear Ridge Path (B0 -> B1) ---")
        for z in Z_GRID:
            r = wr["linear_ridge"][f"z={z}"]
            print(f"  z={z:7.2f} | BS0={r['bs0']:.6f} BS1={r['bs1']:.6f} dBS={r['delta_bs']:+.6f} "
                  f"(GW t={r['t_gw_hac5']:+.2f},p={r['p_gw_two']:.3f} | CW t={r['t_cw']:+.2f},p1={r['p_cw_one']:.3f}) | AUC {r['auc0']}->{r['auc1']}")
        print("--- RFF Ridge Path (P=50, 100, 150; z=0.01, 0.1, 1, 10, 100) ---")
        for P in P_GRID:
            for z in [0.01, 0.1, 1.0, 10.0, 100.0]:
                r = wr["rff_ridge"][f"P={P}"][f"z={z}"]
                print(f"  P={P:3d} z={z:6.2f} | BS0={r['bs0']:.6f} BS1={r['bs1']:.6f} dBS={r['delta_bs']:+.6f} "
                      f"(GW t={r['t_gw_hac5']:+.2f},p={r['p_gw_two']:.3f} | CW t={r['t_cw']:+.2f},p1={r['p_cw_one']:.3f}) | AUC {r['auc0']}->{r['auc1']}")
        print("--- Static Probit vs Nyberg ECM-Probit ---")
        for k in ["static_B1_vs_B0", "ecm_B1_vs_B0", "ecm_B0_vs_static_B0"]:
            r = wr["probit"][k]
            print(f"  {k:22s} | BS0={r['bs0']:.6f} BS1={r['bs1']:.6f} dBS={r['delta_bs']:+.6f} "
                  f"(GW t={r['t_gw_hac5']:+.2f},p={r['p_gw_two']:.3f} | CW t={r['t_cw']:+.2f},p1={r['p_cw_one']:.3f}) "
                  f"| AUC {r['auc0']}->{r['auc1']} | PT {r['acc0']}({r['pt0']})->{r['acc1']}({r['pt1']})")


if __name__ == "__main__":
    main()
