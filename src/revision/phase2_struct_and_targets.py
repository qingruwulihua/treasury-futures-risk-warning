#!/usr/bin/env python3
"""
Phase 2: Rolling Cieslak-Pang (2021) 4-Shock Structural Decomposition,
PBOC/NBS Event & SRU Heterogeneity, and Left-Tail / Intraday Volatility Targets.

Strictly adheres to 1,000-day rolling window, 21-day refit, zero-lookahead PIT rules.
Pure Python stdlib only.
"""
import csv
import json
import math
import os
import random

BASE = "<TREASURY_ROOT>/thesis_revision"
PANEL_PATH = os.path.join(BASE, "data", "official_news_panel.csv")
INDEX_PATH = "<TREASURY_ROOT>/指数文件_CSMAR授权/TRD_Index.csv"
OUT_JSON = os.path.join(BASE, "results", "phase2_struct_and_targets.json")
OUT_CSV = os.path.join(BASE, "predictions", "phase2_struct_preds.csv")

# Feature blocks matching thesis official_news_panel.csv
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


def norm_sf(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def solve_linear(A, b):
    """Solve A x = b via Gauss-Jordan with partial pivoting."""
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-13:
            M[piv][col] = 1e-13
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        M[col] = [v / div for v in M[col]]
        for r in range(n):
            if r != col:
                fac = M[r][col]
                if fac != 0.0:
                    M[r] = [M[r][c] - fac * M[col][c] for c in range(n + 1)]
    return [M[i][n] for i in range(n)]


def invert_matrix(A):
    n = len(A)
    M = [A[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-13:
            return None
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        M[col] = [v / div for v in M[col]]
        for r in range(n):
            if r != col:
                fac = M[r][col]
                if fac != 0.0:
                    M[r] = [M[r][c] - fac * M[col][c] for c in range(2 * n)]
    return [row[n:] for row in M]


def cholesky4(S):
    L = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = S[i][i] - s
                L[i][j] = math.sqrt(max(val, 1e-12))
            else:
                L[i][j] = (S[i][j] - s) / max(L[j][j], 1e-12)
    return L


def matmul(A, B):
    m, k, n = len(A), len(B), len(B[0])
    return [[sum(A[i][p] * B[p][j] for p in range(k)) for j in range(n)] for i in range(m)]


def random_orthonormal4(rng):
    """Draw Haar-distributed 4x4 orthonormal matrix via QR (Gram-Schmidt)."""
    G = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(4)]
    cols = []
    for j in range(4):
        v = [G[i][j] for i in range(4)]
        for c in cols:
            dot = sum(v[i] * c[i] for i in range(4))
            v = [v[i] - dot * c[i] for i in range(4)]
        norm = math.sqrt(sum(x * x for x in v))
        if norm < 1e-12:
            return None
        cols.append([x / norm for x in v])
    return [[cols[j][i] for j in range(4)] for i in range(4)]


def fit_cieslak_pang_var(Z_train, rng, n_draws=120):
    """
    Fit 4-variable daily VAR(1) on z_t = (dy1, dy5, dy10, r_stock) strictly on Z_train,
    and identify 4 orthogonal structural shocks (growth, monetary, hedging_p+, common_p-)
    via Cieslak & Pang (2021, JFE) sign & cross-maturity restrictions + Fry-Pagan median target.
    """
    T = len(Z_train)
    # Regress Z[1:] on [1, Z[:-1]] (5 regressors)
    XtX = [[0.0] * 5 for _ in range(5)]
    XtY = [[0.0] * 4 for _ in range(5)]
    for t in range(1, T):
        x = [1.0] + Z_train[t - 1]
        y = Z_train[t]
        for i in range(5):
            xi = x[i]
            for j in range(5):
                XtX[i][j] += xi * x[j]
            for k in range(4):
                XtY[i][k] += xi * y[k]
    for i in range(5):
        XtX[i][i] += 1e-8
    B = [solve_linear(XtX, [XtY[i][k] for i in range(5)]) for k in range(4)]  # 4 x 5

    # Residuals & covariance
    U = []
    for t in range(1, T):
        x = [1.0] + Z_train[t - 1]
        u = [Z_train[t][k] - sum(B[k][j] * x[j] for j in range(5)) for k in range(4)]
        U.append(u)
    dof = max(len(U) - 5, 1)
    Sigma = [
        [sum(U[t][i] * U[t][j] for t in range(len(U))) / dof for j in range(4)]
        for i in range(4)
    ]
    L = cholesky4(Sigma)

    # Collect valid rotations satisfying Cieslak-Pang Table 1 restrictions
    # Variables: 0=dy1y, 1=dy5y, 2=dy10y, 3=r_stock
    # Shocks:
    #   0 (growth):   y1>0, y5>0, y10>0, s>0,  y1>y10 (or y5>y10)
    #   1 (monetary): y1>0, y5>0, y10>0, s<0,  y1>y10
    #   2 (hedging):  y1<0, y5<0, y10<0, s<0,  |y10|>|y1|
    #   3 (common):   y1>0, y5>0, y10>0, s<0,  y10>y1
    valid = []
    max_tries = 18000
    for _ in range(max_tries):
        if len(valid) >= n_draws:
            break
        Q = random_orthonormal4(rng)
        if Q is None:
            continue
        A = matmul(L, Q)
        # Try assigning each column (with sign flip allowed) to the 4 shock types
        # Positive stock-yield comovement columns (growth & hedging) vs negative (monetary & common)
        pos_cols = []
        neg_cols = []
        ok = True
        for j in range(4):
            col = [A[i][j] for i in range(4)]
            # Normalize so yield_5y > 0 first to check sign consistency across yields
            if col[1] < 0:
                col = [-v for v in col]
            if not (col[0] > 0 and col[1] > 0 and col[2] > 0):
                ok = False
                break
            if col[3] > 0:
                pos_cols.append(col)
            else:
                neg_cols.append(col)
        if not ok or len(pos_cols) != 2 or len(neg_cols) != 2:
            continue
        # Within pos_cols: higher (y1/y10) is growth (+), higher (y10/y1) is hedging (flip sign -> all negative)
        r0 = pos_cols[0][0] / max(pos_cols[0][2], 1e-12)
        r1 = pos_cols[1][0] / max(pos_cols[1][2], 1e-12)
        if r0 >= r1:
            g_col, h_col = pos_cols[0], [-v for v in pos_cols[1]]
        else:
            g_col, h_col = pos_cols[1], [-v for v in pos_cols[0]]
        # Enforce cross-maturity restriction: growth stronger at short/mid than 10y, hedging stronger at 10y than 1y
        if not (max(g_col[0], g_col[1]) > g_col[2] and abs(h_col[2]) > abs(h_col[0])):
            continue

        # Within neg_cols: higher (y1/y10) is monetary, higher (y10/y1) is common risk premium
        rn0 = neg_cols[0][0] / max(neg_cols[0][2], 1e-12)
        rn1 = neg_cols[1][0] / max(neg_cols[1][2], 1e-12)
        if rn0 >= rn1:
            m_col, c_col = neg_cols[0], neg_cols[1]
        else:
            m_col, c_col = neg_cols[1], neg_cols[0]
        if not (m_col[0] > m_col[2] and c_col[2] > c_col[0]):
            continue

        A_ord = [[g_col[i], m_col[i], h_col[i], c_col[i]] for i in range(4)]
        valid.append(A_ord)

    if not valid:
        # Fallback to Cholesky if rare numerical failure
        A_mt = L
    else:
        # Fry & Pagan (2011) Median Target: pick valid A closest to elementwise standardized median
        med = [[0.0] * 4 for _ in range(4)]
        sd = [[1.0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                vals = sorted(A[i][j] for A in valid)
                med[i][j] = vals[len(vals) // 2]
                m = mean(vals)
                sd[i][j] = math.sqrt(sum((v - m) ** 2 for v in vals) / max(len(vals), 1)) + 1e-12
        best_dist = 1e30
        A_mt = valid[0]
        for A in valid:
            dist = sum(((A[i][j] - med[i][j]) / sd[i][j]) ** 2 for i in range(4) for j in range(4))
            if dist < best_dist:
                best_dist = dist
                A_mt = A

    A_inv = invert_matrix(A_mt)
    # Variance decomposition shares: A_mt[i][j]^2 / sum_k A_mt[i][k]^2
    vdec = []
    for i in range(4):
        tot = sum(A_mt[i][j] ** 2 for j in range(4)) + 1e-18
        vdec.append([A_mt[i][j] ** 2 / tot for j in range(4)])
    return B, A_mt, A_inv, vdec, len(valid)


def extract_shock(z_curr, z_prev, B, A_inv):
    x = [1.0] + z_prev
    u = [z_curr[k] - sum(B[k][j] * x[j] for j in range(5)) for k in range(4)]
    return [sum(A_inv[i][j] * u[j] for j in range(4)) for i in range(4)]


def fit_l2_logit(X, y, C=0.01, max_iter=15):
    """Exact L2-penalized logistic regression via damped Newton-Raphson (IRLS)."""
    n = len(X)
    p = len(X[0])
    # Standardize features inside training window
    means = [sum(X[i][j] for i in range(n)) / n for j in range(p)]
    stds = []
    for j in range(p):
        v = sum((X[i][j] - means[j]) ** 2 for i in range(n)) / n
        s = math.sqrt(v)
        stds.append(s if s > 1e-10 else 1.0)
    Xs = [[1.0] + [(X[i][j] - means[j]) / stds[j] for j in range(p)] for i in range(n)]
    d = p + 1
    lam = 1.0 / C  # matches sklearn LogisticRegression: 0.5*lam*||w||^2 + sum logloss
    w = [0.0] * d
    # Initialize intercept to log-odds of y
    yb = max(1e-4, min(1.0 - 1e-4, mean(y)))
    w[0] = math.log(yb / (1.0 - yb))

    for _ in range(max_iter):
        grad = [0.0] * d
        H = [[0.0] * d for _ in range(d)]
        for i in range(n):
            xi = Xs[i]
            z = sum(w[j] * xi[j] for j in range(d))
            z = max(-30.0, min(30.0, z))
            pr = 1.0 / (1.0 + math.exp(-z))
            err = pr - y[i]
            wt = max(pr * (1.0 - pr), 1e-8)
            for j in range(d):
                xj = xi[j]
                grad[j] += err * xj
                wxj = wt * xj
                Hj = H[j]
                for k in range(j, d):
                    Hj[k] += wxj * xi[k]
        for j in range(d):
            for k in range(j):
                H[j][k] = H[k][j]
        # L2 penalty on non-intercept weights
        for j in range(1, d):
            grad[j] += lam * w[j]
            H[j][j] += lam
        H[0][0] += 1e-8
        step = solve_linear(H, grad)
        max_step = max(abs(s) for s in step)
        w = [w[j] - step[j] for j in range(d)]
        if max_step < 1e-6:
            break
    return w, means, stds


def predict_l2_logit(X, model):
    w, means, stds = model
    p = len(means)
    out = []
    for row in X:
        z = w[0] + sum(w[j + 1] * ((row[j] - means[j]) / stds[j]) for j in range(p))
        z = max(-30.0, min(30.0, z))
        out.append(1.0 / (1.0 + math.exp(-z)))
    return out


def fit_ridge(X, y, alpha=100.0):
    """Exact Ridge regression (standardized X, unpenalized intercept)."""
    n = len(X)
    p = len(X[0])
    means = [sum(X[i][j] for i in range(n)) / n for j in range(p)]
    stds = []
    for j in range(p):
        v = sum((X[i][j] - means[j]) ** 2 for i in range(n)) / n
        s = math.sqrt(v)
        stds.append(s if s > 1e-10 else 1.0)
    Xs = [[1.0] + [(X[i][j] - means[j]) / stds[j] for j in range(p)] for i in range(n)]
    d = p + 1
    H = [[0.0] * d for _ in range(d)]
    rhs = [0.0] * d
    for i in range(n):
        xi = Xs[i]
        yi = y[i]
        for j in range(d):
            xj = xi[j]
            rhs[j] += xj * yi
            Hj = H[j]
            for k in range(j, d):
                Hj[k] += xj * xi[k]
    for j in range(d):
        for k in range(j):
            H[j][k] = H[k][j]
    for j in range(1, d):
        H[j][j] += alpha
    H[0][0] += 1e-8
    w = solve_linear(H, rhs)
    return w, means, stds


def predict_ridge(X, model):
    w, means, stds = model
    p = len(means)
    return [w[0] + sum(w[j + 1] * ((row[j] - means[j]) / stds[j]) for j in range(p)) for row in X]


def nw_var(xs, max_lag=5):
    n = len(xs)
    m = mean(xs)
    d = [x - m for x in xs]
    v = sum(x * x for x in d) / max(n, 1)
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        v += 2.0 * w * sum(d[t] * d[t - lag] for t in range(lag, n)) / n
    return max(v, 1e-18)


def eval_binary_pair(y, p0, p1):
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

    # LogLoss
    def ll(p):
        return mean([-(yi * math.log(max(1e-6, min(1 - 1e-6, pi))) + (1 - yi) * math.log(max(1e-6, min(1 - 1e-6, 1 - pi)))) for yi, pi in zip(y, p)])

    # AUROC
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

    # Up/Down asymmetric t
    dl_dn = [d for d, yi in zip(dl, y) if yi == 0]
    dl_up = [d for d, yi in zip(dl, y) if yi == 1]
    t_dn = math.sqrt(len(dl_dn)) * mean(dl_dn) / math.sqrt(nw_var(dl_dn, 5)) if len(dl_dn) > 5 else 0.0
    t_up = math.sqrt(len(dl_up)) * mean(dl_up) / math.sqrt(nw_var(dl_up, 5)) if len(dl_up) > 5 else 0.0

    return {
        "n": n,
        "y_rate": round(mean(y), 4),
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
        "delta_ll": round(ll(p0) - ll(p1), 6),
        "auc0": round(auroc(p0), 4) if auroc(p0) is not None else None,
        "auc1": round(auroc(p1), 4) if auroc(p1) is not None else None,
        "mean_p0": round(mean(p0), 4),
        "mean_p1": round(mean(p1), 4),
        "t_down": round(t_dn, 2),
        "t_up": round(t_up, 2),
    }


def eval_cont_pair(y, yhat0, yhat1, y_bench):
    n = len(y)
    e0 = [(yi - a) ** 2 for yi, a in zip(y, yhat0)]
    e1 = [(yi - b) ** 2 for yi, b in zip(y, yhat1)]
    eb = [(yi - b) ** 2 for yi, b in zip(y, y_bench)]
    adj = [(a - b) ** 2 for a, b in zip(yhat0, yhat1)]
    dl = [a - b for a, b in zip(e0, e1)]
    f_cw = [a - (b - c) for a, b, c in zip(e0, e1, adj)]
    mse0, mse1, mseb = mean(e0), mean(e1), mean(eb)
    t_gw = math.sqrt(n) * (mse0 - mse1) / math.sqrt(nw_var(dl, 5))
    cw_m = mean(f_cw)
    var_cw = sum((x - cw_m) ** 2 for x in f_cw) / max(n - 1, 1)
    t_cw = math.sqrt(n) * cw_m / math.sqrt(max(var_cw, 1e-18))
    return {
        "n": n,
        "mse0": round(mse0, 7),
        "mse1": round(mse1, 7),
        "r2_oos_0": round(1.0 - mse0 / max(mseb, 1e-12), 4),
        "r2_oos_1": round(1.0 - mse1 / max(mseb, 1e-12), 4),
        "delta_mse": round(mse0 - mse1, 7),
        "pct_mse_improv": round(100.0 * (mse0 - mse1) / max(mse0, 1e-12), 3),
        "t_gw_hac5": round(t_gw, 3),
        "p_gw_two": round(2.0 * norm_sf(abs(t_gw)), 4),
        "t_cw": round(t_cw, 3),
        "p_cw_one": round(norm_sf(t_cw), 4),
    }


def main():
    # 1. Load CSI 300 OHLC from TRD_Index.csv
    idx_map = {}
    with open(INDEX_PATH, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["Indexcd"].strip() == "000300":
                idx_map[r["Trddt"].strip()] = (
                    float(r["Opnindex"]),
                    float(r["Hiindex"]),
                    float(r["Loindex"]),
                    float(r["Clsindex"]),
                )

    # 2. Load official_news_panel.csv
    rows = []
    with open(PANEL_PATH, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            d = r["trade_date"]
            if d not in idx_map:
                continue
            op, hi, lo, cl = idx_map[d]
            r["_r_intraday"] = math.log(cl / op)
            r["_y_up"] = int(float(r["up"]))
            r["_y_tail"] = 1 if r["_r_intraday"] < -0.01 else 0
            r["_rv"] = math.log(hi / lo)
            # Event day indicator (NBS scheduled release or PBOC rare rate action or communication)
            ev = (
                float(r["release_pmi_count"] or 0)
                + float(r["release_gdp_count"] or 0)
                + float(r["release_cpi_count"] or 0)
                + float(r["release_ppi_count"] or 0)
                + float(r["rare_rate_action"] or 0)
                + float(r["news_communication_documents"] or 0)
            )
            r["_event_day"] = 1 if ev > 0 else 0
            r["_news_intensity"] = (
                float(r["news_growth_documents"] or 0)
                + float(r["news_inflation_documents"] or 0)
                + float(r["news_operations_documents"] or 0)
                + float(r["news_communication_documents"] or 0)
            )
            rows.append(r)

    N = len(rows)
    # Compute strictly lagged 20-day SRU proxy (rolling std of yield_1y_change_1 and yield_10y_change_1)
    y1_chg = [float(r["yield_1y_change_1"] or 0.0) for r in rows]
    y10_chg = [float(r["yield_10y_change_1"] or 0.0) for r in rows]
    for i in range(N):
        w1 = y1_chg[max(0, i - 19): i + 1]
        m1 = mean(w1)
        rows[i]["_sru_1y"] = math.sqrt(sum((x - m1) ** 2 for x in w1) / max(len(w1), 1))
        w10 = y10_chg[max(0, i - 19): i + 1]
        m10 = mean(w10)
        rows[i]["_sru_10y"] = math.sqrt(sum((x - m10) ** 2 for x in w10) / max(len(w10), 1))
        rows[i]["_sru_x_news"] = rows[i]["_sru_1y"] * rows[i]["_news_intensity"]

    # Build Z vector for Cieslak-Pang VAR(1): (dy1, dy5, dy10, return_close_prev) - strictly lagged!
    Z_all = [
        [
            float(r["yield_1y_change_1"] or 0.0),
            float(r["yield_5y_change_1"] or 0.0),
            float(r["yield_10y_change_1"] or 0.0),
            float(r["return_close_prev"] or 0.0),
        ]
        for r in rows
    ]

    # Evaluation starts at first date >= 2023-07-01
    eval_start = next(i for i, r in enumerate(rows) if r["trade_date"] >= "2023-07-01")
    window = 1000
    refit = 21
    rng = random.Random(20261120)

    B0_cols = STOCK_AND_OPEN + NEWS_K3
    B1_raw_cols = B0_cols + BOND_RAW

    def get_vec(row, cols):
        return [float(row[c] or 0.0) for c in cols]

    # Rolling 1000-day estimation, refit every 21 days
    preds = []
    vdec_records = []
    for block_start in range(eval_start, N, refit):
        block_end = min(block_start + refit, N)
        tr_start = block_start - window
        tr_end = block_start  # exclusive -> strictly < block_start

        # 1. Fit Cieslak-Pang VAR(1) + sign restrictions strictly inside [tr_start, tr_end)
        Z_tr = Z_all[tr_start:tr_end]
        B_var, A_mt, A_inv, vdec, n_valid = fit_cieslak_pang_var(Z_tr, rng, n_draws=120)
        vdec_records.append({
            "fit_end": rows[tr_end - 1]["trade_date"],
            "block_start": rows[block_start]["trade_date"],
            "n_valid": n_valid,
            "vdec_1y": [round(x, 4) for x in vdec[0]],
            "vdec_5y": [round(x, 4) for x in vdec[1]],
            "vdec_10y": [round(x, 4) for x in vdec[2]],
            "vdec_stock": [round(x, 4) for x in vdec[3]],
        })

        # Extract strictly-in-window structural shocks for [tr_start, block_end)
        # Note: shock at index t uses Z_all[t] and Z_all[t-1], both strictly prior to day t's open!
        shocks = {}
        for t in range(tr_start, block_end):
            shocks[t] = extract_shock(Z_all[t], Z_all[t - 1], B_var, A_inv)

        def struct_feats(t):
            s0 = shocks[t]
            # 5-day rolling sum of shocks (strictly <= t)
            s5 = [sum(shocks[max(tr_start, t - k)][j] for k in range(5)) for j in range(4)]
            return s0 + s5 + [rows[t]["_sru_1y"], rows[t]["_sru_x_news"]]

        # Assemble training matrices
        X_B0_tr = [get_vec(rows[t], B0_cols) for t in range(tr_start, tr_end)]
        X_raw_tr = [get_vec(rows[t], B1_raw_cols) for t in range(tr_start, tr_end)]
        X_str_tr = [X_B0_tr[t - tr_start] + struct_feats(t) for t in range(tr_start, tr_end)]

        y_up_tr = [rows[t]["_y_up"] for t in range(tr_start, tr_end)]
        y_tail_tr = [rows[t]["_y_tail"] for t in range(tr_start, tr_end)]
        y_rv_tr = [rows[t]["_rv"] for t in range(tr_start, tr_end)]
        rv_q75 = sorted(y_rv_tr)[int(0.75 * len(y_rv_tr))]
        y_vol_tr = [1 if v > rv_q75 else 0 for v in y_rv_tr]
        rv_mean_tr = mean(y_rv_tr)

        # Fit models (shared C=0.01 for all binary Logit; Ridge alpha=100 for continuous RV)
        m_up_0 = fit_l2_logit(X_B0_tr, y_up_tr, C=0.01)
        m_up_raw = fit_l2_logit(X_raw_tr, y_up_tr, C=0.01)
        m_up_str = fit_l2_logit(X_str_tr, y_up_tr, C=0.01)

        m_tl_0 = fit_l2_logit(X_B0_tr, y_tail_tr, C=0.01)
        m_tl_raw = fit_l2_logit(X_raw_tr, y_tail_tr, C=0.01)
        m_tl_str = fit_l2_logit(X_str_tr, y_tail_tr, C=0.01)

        m_vh_0 = fit_l2_logit(X_B0_tr, y_vol_tr, C=0.01)
        m_vh_raw = fit_l2_logit(X_raw_tr, y_vol_tr, C=0.01)
        m_vh_str = fit_l2_logit(X_str_tr, y_vol_tr, C=0.01)

        m_rv_0 = fit_ridge(X_B0_tr, y_rv_tr, alpha=100.0)
        m_rv_raw = fit_ridge(X_raw_tr, y_rv_tr, alpha=100.0)
        m_rv_str = fit_ridge(X_str_tr, y_rv_tr, alpha=100.0)

        # Predict test block
        X_B0_te = [get_vec(rows[t], B0_cols) for t in range(block_start, block_end)]
        X_raw_te = [get_vec(rows[t], B1_raw_cols) for t in range(block_start, block_end)]
        X_str_te = [X_B0_te[t - block_start] + struct_feats(t) for t in range(block_start, block_end)]

        p_up_0 = predict_l2_logit(X_B0_te, m_up_0)
        p_up_raw = predict_l2_logit(X_raw_te, m_up_raw)
        p_up_str = predict_l2_logit(X_str_te, m_up_str)

        p_tl_0 = predict_l2_logit(X_B0_te, m_tl_0)
        p_tl_raw = predict_l2_logit(X_raw_te, m_tl_raw)
        p_tl_str = predict_l2_logit(X_str_te, m_tl_str)

        p_vh_0 = predict_l2_logit(X_B0_te, m_vh_0)
        p_vh_raw = predict_l2_logit(X_raw_te, m_vh_raw)
        p_vh_str = predict_l2_logit(X_str_te, m_vh_str)

        rv_0 = predict_ridge(X_B0_te, m_rv_0)
        rv_raw = predict_ridge(X_raw_te, m_rv_raw)
        rv_str = predict_ridge(X_str_te, m_rv_str)

        for k, t in enumerate(range(block_start, block_end)):
            preds.append({
                "trade_date": rows[t]["trade_date"],
                "y_up": rows[t]["_y_up"],
                "y_tail": rows[t]["_y_tail"],
                "rv": rows[t]["_rv"],
                "y_vol": 1 if rows[t]["_rv"] > rv_q75 else 0,
                "rv_bench": rv_mean_tr,
                "event_day": rows[t]["_event_day"],
                "sru_1y": rows[t]["_sru_1y"],
                "p_up_B0": p_up_0[k], "p_up_raw": p_up_raw[k], "p_up_str": p_up_str[k],
                "p_tl_B0": p_tl_0[k], "p_tl_raw": p_tl_raw[k], "p_tl_str": p_tl_str[k],
                "p_vh_B0": p_vh_0[k], "p_vh_raw": p_vh_raw[k], "p_vh_str": p_vh_str[k],
                "rv_B0": rv_0[k], "rv_raw": rv_raw[k], "rv_str": rv_str[k],
            })

    # Save predictions CSV
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(preds[0].keys()))
        w.writeheader()
        w.writerows(preds)

    # Evaluate across windows and event/SRU subsamples
    windows = {
        "full_609d": ("2023-07-01", "2026-01-01"),
        "main_368d": ("2024-07-01", "2026-01-01"),
        "postpub_126d": ("2025-07-01", "2026-01-01"),
    }
    summary = {"variance_decomposition": {}, "evaluation": {}}

    # Average variance decomposition pre-9/24 vs post-9/24
    pre924 = [v for v in vdec_records if v["block_start"] < "2024-09-24"]
    post924 = [v for v in vdec_records if v["block_start"] >= "2024-09-24"]
    for label, grp in [("all_29_blocks", vdec_records), ("pre_924", pre924), ("post_924", post924)]:
        if not grp:
            continue
        summary["variance_decomposition"][label] = {
            "n_blocks": len(grp),
            "avg_valid_draws": round(mean([g["n_valid"] for g in grp]), 1),
            "yield_1y": [round(mean([g["vdec_1y"][j] for g in grp]), 4) for j in range(4)],
            "yield_5y": [round(mean([g["vdec_5y"][j] for g in grp]), 4) for j in range(4)],
            "yield_10y": [round(mean([g["vdec_10y"][j] for g in grp]), 4) for j in range(4)],
            "csi300": [round(mean([g["vdec_stock"][j] for g in grp]), 4) for j in range(4)],
        }

    for wname, (d0, d1) in windows.items():
        sub = [p for p in preds if d0 <= p["trade_date"] < d1]
        sru_med = sorted(p["sru_1y"] for p in sub)[len(sub) // 2]
        ev_sub = [p for p in sub if p["event_day"] == 1]
        nonev_sub = [p for p in sub if p["event_day"] == 0]
        hi_sru = [p for p in sub if p["sru_1y"] >= sru_med]
        lo_sru = [p for p in sub if p["sru_1y"] < sru_med]

        summary["evaluation"][wname] = {
            "up_raw_vs_B0": eval_binary_pair([p["y_up"] for p in sub], [p["p_up_B0"] for p in sub], [p["p_up_raw"] for p in sub]),
            "up_struct_vs_B0": eval_binary_pair([p["y_up"] for p in sub], [p["p_up_B0"] for p in sub], [p["p_up_str"] for p in sub]),
            "up_struct_vs_raw": eval_binary_pair([p["y_up"] for p in sub], [p["p_up_raw"] for p in sub], [p["p_up_str"] for p in sub]),
            "tail_raw_vs_B0": eval_binary_pair([p["y_tail"] for p in sub], [p["p_tl_B0"] for p in sub], [p["p_tl_raw"] for p in sub]),
            "tail_struct_vs_B0": eval_binary_pair([p["y_tail"] for p in sub], [p["p_tl_B0"] for p in sub], [p["p_tl_str"] for p in sub]),
            "vol_bin_raw_vs_B0": eval_binary_pair([p["y_vol"] for p in sub], [p["p_vh_B0"] for p in sub], [p["p_vh_raw"] for p in sub]),
            "vol_bin_struct_vs_B0": eval_binary_pair([p["y_vol"] for p in sub], [p["p_vh_B0"] for p in sub], [p["p_vh_str"] for p in sub]),
            "rv_cont_raw_vs_B0": eval_cont_pair([p["rv"] for p in sub], [p["rv_B0"] for p in sub], [p["rv_raw"] for p in sub], [p["rv_bench"] for p in sub]),
            "rv_cont_struct_vs_B0": eval_cont_pair([p["rv"] for p in sub], [p["rv_B0"] for p in sub], [p["rv_str"] for p in sub], [p["rv_bench"] for p in sub]),
            "hetero_event_up_struct": eval_binary_pair([p["y_up"] for p in ev_sub], [p["p_up_B0"] for p in ev_sub], [p["p_up_str"] for p in ev_sub]),
            "hetero_nonev_up_struct": eval_binary_pair([p["y_up"] for p in nonev_sub], [p["p_up_B0"] for p in nonev_sub], [p["p_up_str"] for p in nonev_sub]),
            "hetero_hiSRU_up_struct": eval_binary_pair([p["y_up"] for p in hi_sru], [p["p_up_B0"] for p in hi_sru], [p["p_up_str"] for p in hi_sru]),
            "hetero_loSRU_up_struct": eval_binary_pair([p["y_up"] for p in lo_sru], [p["p_up_B0"] for p in lo_sru], [p["p_up_str"] for p in lo_sru]),
            "hetero_event_tail_struct": eval_binary_pair([p["y_tail"] for p in ev_sub], [p["p_tl_B0"] for p in ev_sub], [p["p_tl_str"] for p in ev_sub]),
            "hetero_hiSRU_rv_struct": eval_cont_pair([p["rv"] for p in hi_sru], [p["rv_B0"] for p in hi_sru], [p["rv_str"] for p in hi_sru], [p["rv_bench"] for p in hi_sru]),
        }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Print crisp console summary
    print("=== Cieslak-Pang 4-Shock Variance Decomposition (Growth, Monetary, Hedging, Common) ===")
    for k, v in summary["variance_decomposition"].items():
        print(f"  {k:14s} (blocks={v['n_blocks']}, valid={v['avg_valid_draws']}): "
              f"1Y={v['yield_1y']} | 10Y={v['yield_10y']} | CSI300={v['csi300']}")

    for wname in ["main_368d", "full_609d"]:
        print(f"\n================ {wname} ================")
        ev = summary["evaluation"][wname]
        for key in [
            "up_raw_vs_B0", "up_struct_vs_B0", "up_struct_vs_raw",
            "tail_raw_vs_B0", "tail_struct_vs_B0",
            "vol_bin_raw_vs_B0", "vol_bin_struct_vs_B0",
            "hetero_event_up_struct", "hetero_nonev_up_struct",
            "hetero_hiSRU_up_struct", "hetero_loSRU_up_struct",
            "hetero_event_tail_struct",
        ]:
            r = ev[key]
            print(f"  {key:25s} (n={r['n']:3d}) | BS0={r['bs0']:.6f} BS1={r['bs1']:.6f} dBS={r['delta_bs']:+.6f} "
                  f"(GW t={r['t_gw_hac5']:+.2f},p={r['p_gw_two']:.3f} | CW t={r['t_cw']:+.2f},p1={r['p_cw_one']:.3f}) "
                  f"| AUC {r['auc0']}->{r['auc1']} | pShift={r['mean_p1']-r['mean_p0']:+.4f} | dn={r['t_down']:+.2f} up={r['t_up']:+.2f}")
        for key in ["rv_cont_raw_vs_B0", "rv_cont_struct_vs_B0", "hetero_hiSRU_rv_struct"]:
            r = ev[key]
            print(f"  {key:25s} (n={r['n']:3d}) | R2: {r['r2_oos_0']:.4f}->{r['r2_oos_1']:.4f} "
                  f"| dMSE%={r['pct_mse_improv']:+.3f}% (GW t={r['t_gw_hac5']:+.2f},p={r['p_gw_two']:.3f} | CW t={r['t_cw']:+.2f},p1={r['p_cw_one']:.3f})")


if __name__ == "__main__":
    main()
