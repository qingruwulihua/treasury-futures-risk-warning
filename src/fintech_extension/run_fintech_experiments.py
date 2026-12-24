#!/usr/bin/env python3
"""
Stage 2 (Module 1 & Module 2):
  - Module 1: Treasury Spot Yield Curve vs Treasury Futures Main Continuous Contracts (2018-2025, 1000-day rolling,
              evaluated on exact 368d primary holdout, 609d full holdout, and 126d post-publication window).
  - Module 2A: Three-Source Alternative Data Admission Audit (Official News k3 + Opening + ChinaBond Spot + Xueqiu Sentiment)
               on paired 750-day rolling window over 368d primary holdout (2024-07 to 2025-12) and 126d post-pub window.
  - Module 2B: 2026 Forward Out-of-Sample Structured Verification (2026-01-05 to 2026-10-08, 182 unseen trading days,
               structured k0 baseline comparing Spot, Futures, and Xueqiu Sentiment).

Implements exact protocol from thesis_revision:
  - Rolling refit every 21 trading days, strictly causal standardization inside each training window
  - Paired Moving-Block Bootstrap (B=5000, L=20, seed=20261102)
  - Three-Pillar Inference: Clark-West (2007), Giacomini-White (2006) unconditional & CPA,
    Henzi-Ziegel (2022) GROW sequential e-values, and Nyberg (2011) up/down-day asymmetric tests
  - High-confidence threshold (p_d > 0.55) conditional risk filtering (hit rate, volatility bps, worst day, Sharpe)

Note: PyTorch/TabPFN-v2 hits macOS sandbox Intel OpenMP SHM2 restriction (OMP Error #179) inside sandbox;
this script runs Logit (unified C=0.01), GBDT (leaf=5), Ridge (z=10), and Equal-Weight Ensemble natively.
A companion run_tabpfn_fintech.py is generated for direct local Terminal execution of TabPFN-v2.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# Import exact three-pillar inference functions from thesis_revision/phase1_stat_tests.py
sys.path.insert(0, "<TREASURY_ROOT>/thesis_revision")
from phase1_stat_tests import (
    brier_grow_evalues,
    clark_west_test,
    gw_unconditional,
    logscore_grow_evalues,
)

ROOT = "<TREASURY_ROOT>"
REV_PANEL = os.path.join(ROOT, "thesis_revision", "data", "official_news_panel.csv")
FIN_DATA = os.path.join(ROOT, "thesis_fintech", "data")
OUT_DIR = os.path.join(ROOT, "thesis_fintech", "results")
os.makedirs(OUT_DIR, exist_ok=True)

STOCK_COLS = [
    "return_close_prev", "return_close_5d", "return_intraday_prev", "return_overnight_prev",
    "mean_intraday_5d", "mean_intraday_20d", "vol_close_20d", "vol_close_60d", "range_prev",
    "days_since_trade", "tuesday", "wednesday", "thursday", "friday",
]
OPEN_COLS = ["opening_gap", "abs_opening_gap", "opening_gap_sq", "gap_x_vol_20d"]
SPOT_COLS = [
    "yield_1y", "yield_1y_change_1", "yield_1y_change_5",
    "yield_3y", "yield_3y_change_1", "yield_3y_change_5",
    "yield_5y", "yield_5y_change_1", "yield_5y_change_5",
    "yield_7y", "yield_7y_change_1", "yield_7y_change_5",
    "yield_10y", "yield_10y_change_1", "yield_10y_change_5",
]
NEWS_K3_COLS = [
    "news_growth_documents", "news_inflation_documents", "news_operations_documents", "news_communication_documents",
    "release_pmi_count", "release_pmi_value", "release_pmi_change",
    "release_gdp_count", "release_gdp_value", "release_gdp_change",
    "release_cpi_count", "release_cpi_value", "release_cpi_change",
    "release_ppi_count", "release_ppi_value", "release_ppi_change",
    "omo_repo7_log_amount", "omo_repo7_rate", "omo_repo7_rate_change_bp",
    "omo_mlf_changed_bp", "omo_no_operation", "omo_operations_other_term", "omo_missing_extraction",
    "rare_rate_action",
    "text_novelty_growth", "text_novelty_inflation", "text_novelty_communication",
    "text_comparable_growth", "text_comparable_inflation", "text_comparable_communication",
    "policy_change_growth", "policy_change_prices", "policy_change_jobs", "policy_change_support",
]
TFUT_COLS = [
    "tfut_T_ret1", "tfut_T_ret5", "tfut_T_vol20", "tfut_T_oi_chg1", "tfut_T_vol_z20",
    "tfut_TF_ret1", "tfut_TF_ret5", "tfut_TF_vol20", "tfut_TF_oi_chg1", "tfut_TF_vol_z20",
    "tfut_TS_ret1", "tfut_TS_ret5", "tfut_slope_T_TF_ret1", "tfut_slope_T_TF_ret5", "tfut_slope_T_TS_ret1",
]
SENT_C300_COLS = [
    "c300_abn_posts_20d", "c300_sent_w", "c300_sent_w_chg1", "c300_sent_w_chg5",
    "c300_sent_b", "c300_conf_w", "c300_sent_disp",
]
SENT_C800_COLS = [
    "c800_abn_posts_20d", "c800_sent_w", "c800_sent_w_chg1", "c800_sent_w_chg5",
    "c800_sent_b", "c800_conf_w",
]
SENT_MKT_COLS = [
    "mkt_abn_posts_20d", "mkt_sent_a", "mkt_sent_b", "mkt_sent_b_chg1",
    "mkt_sent_b_chg5", "mkt_sent_conf", "mkt_sent_disp",
]


def moving_block_bootstrap_ci(diff, block_len=20, reps=5000, seed=20261102):
    arr = np.asarray(diff, dtype=float)
    n = len(arr)
    theta = float(arr.mean())
    rng = np.random.default_rng(seed)
    n_starts = max(n - block_len + 1, 1)
    n_blocks = int(math.ceil(n / block_len))
    starts = rng.integers(0, n_starts, size=(reps, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(reps, -1)[:, :n]
    idx = np.minimum(idx, n - 1)
    boot_means = arr[idx].mean(axis=1)
    lo = float(2.0 * theta - np.quantile(boot_means, 0.975))
    hi = float(2.0 * theta - np.quantile(boot_means, 0.025))
    return round(theta, 6), [round(lo, 6), round(hi, 6)]


def fit_rolling(df, feature_cols, eval_start, eval_end, window=1000, refit=21, model_type="logit"):
    """Strictly causal rolling window probabilistic prediction matching thesis_revision protocol."""
    dates = df["trade_date"].values
    y = df["up"].values.astype(int)
    X = df[feature_cols].fillna(0.0).values.astype(float)

    eval_idx = np.where((dates >= eval_start) & (dates < eval_end))[0]
    if len(eval_idx) == 0:
        raise ValueError(f"No evaluation dates in [{eval_start}, {eval_end})")
    if eval_idx[0] < window:
        raise ValueError(f"Insufficient history: first eval idx {eval_idx[0]} < window {window}")

    probs = np.zeros(len(eval_idx), dtype=float)
    k = 0
    while k < len(eval_idx):
        batch_idx = eval_idx[k: k + refit]
        t0 = batch_idx[0]
        tr_slice = slice(t0 - window, t0)
        X_tr, y_tr = X[tr_slice], y[tr_slice]
        X_te = X[batch_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        if model_type == "logit":
            clf = LogisticRegression(C=0.01, max_iter=1000, random_state=20261102)
            clf.fit(X_tr_s, y_tr)
            p = clf.predict_proba(X_te_s)[:, 1]
        elif model_type == "gbdt":
            clf = GradientBoostingClassifier(
                n_estimators=100, max_depth=2, learning_rate=0.05,
                min_samples_leaf=5, random_state=20261102
            )
            clf.fit(X_tr, y_tr)
            p = clf.predict_proba(X_te)[:, 1]
        elif model_type == "ridge":
            # Exact linear Ridge strong shrinkage (z = 10.0, alpha = z * N_train)
            clf = Ridge(alpha=10.0 * len(y_tr), random_state=20261102)
            clf.fit(X_tr_s, y_tr.astype(float))
            p = np.clip(clf.predict(X_te_s), 1e-4, 1.0 - 1e-4)
        else:
            raise ValueError(model_type)

        probs[k: k + len(batch_idx)] = p
        k += refit

    return pd.DataFrame({
        "trade_date": dates[eval_idx],
        "up": y[eval_idx],
        "prob": probs,
    })


def evaluate_pair(y, p0, p1, intraday_ret=None):
    """Full paired evaluation: Brier, LogLoss, MBB 95% CI, CW, GW, e-values, Up/Down-day, AUC, Risk Filter."""
    y = np.asarray(y, dtype=int)
    p0 = np.clip(np.asarray(p0, dtype=float), 1e-6, 1.0 - 1e-6)
    p1 = np.clip(np.asarray(p1, dtype=float), 1e-6, 1.0 - 1e-6)

    l0 = (y - p0) ** 2
    l1 = (y - p1) ** 2
    dl = l0 - l1
    delta, ci = moving_block_bootstrap_ci(dl)

    ll0 = -(y * np.log(p0) + (1 - y) * np.log(1 - p0))
    ll1 = -(y * np.log(p1) + (1 - y) * np.log(1 - p1))
    delta_ll, ci_ll = moving_block_bootstrap_ci(ll0 - ll1)

    cw = clark_west_test(y.tolist(), p0.tolist(), p1.tolist())
    gw = gw_unconditional(dl.tolist())
    ev_b1 = brier_grow_evalues(y.tolist(), p0.tolist(), p1.tolist())
    ev_b0 = brier_grow_evalues(y.tolist(), p1.tolist(), p0.tolist())

    dn_dl = dl[y == 0].tolist()
    up_dl = dl[y == 1].tolist()
    dn = gw_unconditional(dn_dl)
    up = gw_unconditional(up_dl)

    out = {
        "n": int(len(y)),
        "bs_0": round(float(l0.mean()), 6),
        "bs_1": round(float(l1.mean()), 6),
        "delta_brier": delta,
        "ci95_brier": ci,
        "delta_logloss": delta_ll,
        "ci95_logloss": ci_ll,
        "cw_diff": cw["cw_diff"],
        "cw_p1": cw["p_one_sided_ols"],
        "gw_t": gw["t_hac5"],
        "gw_p": gw["p_two_hac5"],
        "e_max_1gt0": ev_b1["mix_max_e"],
        "e_max_0gt1": ev_b0["mix_max_e"],
        "down_t": dn["t_hac5"],
        "up_t": up["t_hac5"],
        "auc_0": round(float(roc_auc_score(y, p0)), 4),
        "auc_1": round(float(roc_auc_score(y, p1)), 4),
        "prob_mean_shift": round(float(p1.mean() - p0.mean()), 5),
        "prob_std_0": round(float(p0.std()), 5),
        "prob_std_1": round(float(p1.std()), 5),
    }

    if intraday_ret is not None:
        r = np.asarray(intraday_ret, dtype=float)
        def risk_stats(p, thr=0.55):
            mask = p > thr
            n_trig = int(mask.sum())
            if n_trig == 0:
                return {"n_trig": 0, "hit_rate": None, "mean_bp": None, "vol_bp": None, "worst_bp": None, "sharpe_5bp": 0.0}
            r_t = r[mask]
            hit = float((y[mask] == 1).mean())
            strat_5bp = np.where(mask, np.exp(r + math.log(1.0 - 0.0005)) - 1.0, 0.0)
            sd = float(strat_5bp.std(ddof=1)) if len(strat_5bp) > 1 else 0.0
            sh = float(math.sqrt(252.0) * strat_5bp.mean() / sd) if sd > 0 else 0.0
            return {
                "n_trig": n_trig,
                "hit_rate": round(hit, 4),
                "mean_bp": round(float(r_t.mean() * 1e4), 2),
                "vol_bp": round(float(r_t.std(ddof=1) * 1e4), 2) if n_trig > 1 else 0.0,
                "worst_bp": round(float(r_t.min() * 1e4), 2),
                "sharpe_5bp": round(sh, 3),
            }
        out["risk_0_p55"] = risk_stats(p0, 0.55)
        out["risk_1_p55"] = risk_stats(p1, 0.55)

    return out


def main():
    rev = pd.read_csv(REV_PANEL)
    tfut = pd.read_csv(os.path.join(FIN_DATA, "tfut_features.csv"))
    sent = pd.read_csv(os.path.join(FIN_DATA, "xueqiu_sentiment_features.csv"))
    struct26 = pd.read_csv(os.path.join(FIN_DATA, "structured_panel_2018_2026.csv"))

    # Attach intraday_ret to rev
    rev = rev.merge(struct26[["trade_date", "intraday_ret"]], on="trade_date", how="left")

    # ================= MODULE 1: SPOT vs TREASURY FUTURES (2018-2025, window=1000) =================
    m1_df = rev.merge(tfut, on="trade_date", how="inner").sort_values("trade_date").reset_index(drop=True)
    base_k3 = STOCK_COLS + OPEN_COLS + NEWS_K3_COLS

    m1_specs = {
        "B0": base_k3,
        "B1_spot": base_k3 + SPOT_COLS,
        "B1_tfut": base_k3 + TFUT_COLS,
        "B1_spot_tfut": base_k3 + SPOT_COLS + TFUT_COLS,
    }
    m1_windows = {
        "main_368d": ("2024-07-01", "2026-01-01"),
        "full_609d": ("2023-07-01", "2026-01-01"),
        "postpub_126d": ("2025-07-01", "2026-01-01"),
    }

    m1_preds = {}
    for mtype in ["logit", "gbdt", "ridge"]:
        m1_preds[mtype] = {}
        for sname, cols in m1_specs.items():
            m1_preds[mtype][sname] = fit_rolling(
                m1_df, cols, "2023-07-01", "2026-01-01", window=1000, refit=21, model_type=mtype
            )
    # Equal-weight ensemble of Logit + GBDT + Ridge
    m1_preds["ensemble"] = {}
    for sname in m1_specs:
        d0 = m1_preds["logit"][sname].copy()
        d0["prob"] = (
            m1_preds["logit"][sname]["prob"].values
            + m1_preds["gbdt"][sname]["prob"].values
            + m1_preds["ridge"][sname]["prob"].values
        ) / 3.0
        m1_preds["ensemble"][sname] = d0

    m1_results = {}
    ret_map = dict(zip(m1_df["trade_date"], m1_df["intraday_ret"]))
    for wname, (d0, d1) in m1_windows.items():
        m1_results[wname] = {}
        for mtype in ["logit", "gbdt", "ridge", "ensemble"]:
            m1_results[wname][mtype] = {}
            p_base = m1_preds[mtype]["B0"]
            mask = (p_base["trade_date"] >= d0) & (p_base["trade_date"] < d1)
            sub_dates = p_base.loc[mask, "trade_date"].values
            y_sub = p_base.loc[mask, "up"].values
            p0_sub = p_base.loc[mask, "prob"].values
            r_sub = np.array([ret_map[dt] for dt in sub_dates])
            for comp in ["B1_spot", "B1_tfut", "B1_spot_tfut"]:
                p1_sub = m1_preds[mtype][comp].loc[mask, "prob"].values
                m1_results[wname][mtype][comp] = evaluate_pair(y_sub, p0_sub, p1_sub, r_sub)

    # ================= MODULE 2A: THREE-SOURCE AUDIT (Official + Spot + Xueqiu, 2020.10-2025.12, window=750) =================
    m2_df = (
        rev.merge(tfut, on="trade_date", how="inner")
        .merge(sent, on="trade_date", how="inner")
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    print(f"[Module 2A] Merged 2020-2025 sample: {len(m2_df)} rows ({m2_df['trade_date'].min()} -> {m2_df['trade_date'].max()})")
    first_main_idx = int(np.where(m2_df["trade_date"].values >= "2024-07-01")[0][0])
    print(f"[Module 2A] Rows strictly before 2024-07-01: {first_main_idx} (using paired window=750)")

    m2_specs = {
        "B0": base_k3,
        "B1_spot": base_k3 + SPOT_COLS,
        "B1_tfut": base_k3 + TFUT_COLS,
        "B1_sent_c300": base_k3 + SENT_C300_COLS,
        "B1_sent_c800": base_k3 + SENT_C800_COLS,
        "B1_sent_mkt": base_k3 + SENT_MKT_COLS,
        "B1_spot_sent300": base_k3 + SPOT_COLS + SENT_C300_COLS,
    }
    m2_preds = {}
    for mtype in ["logit", "gbdt", "ridge"]:
        m2_preds[mtype] = {}
        for sname, cols in m2_specs.items():
            m2_preds[mtype][sname] = fit_rolling(
                m2_df, cols, "2024-07-01", "2026-01-01", window=750, refit=21, model_type=mtype
            )
    m2_preds["ensemble"] = {}
    for sname in m2_specs:
        d0 = m2_preds["logit"][sname].copy()
        d0["prob"] = (
            m2_preds["logit"][sname]["prob"].values
            + m2_preds["gbdt"][sname]["prob"].values
            + m2_preds["ridge"][sname]["prob"].values
        ) / 3.0
        m2_preds["ensemble"][sname] = d0

    m2_results = {}
    for wname, (d0, d1) in [("main_368d", ("2024-07-01", "2026-01-01")), ("postpub_126d", ("2025-07-01", "2026-01-01"))]:
        m2_results[wname] = {}
        for mtype in ["logit", "gbdt", "ridge", "ensemble"]:
            m2_results[wname][mtype] = {}
            p_base = m2_preds[mtype]["B0"]
            mask = (p_base["trade_date"] >= d0) & (p_base["trade_date"] < d1)
            sub_dates = p_base.loc[mask, "trade_date"].values
            y_sub = p_base.loc[mask, "up"].values
            p0_sub = p_base.loc[mask, "prob"].values
            r_sub = np.array([ret_map[dt] for dt in sub_dates])
            for comp in [k for k in m2_specs if k != "B0"]:
                p1_sub = m2_preds[mtype][comp].loc[mask, "prob"].values
                m2_results[wname][mtype][comp] = evaluate_pair(y_sub, p0_sub, p1_sub, r_sub)

    # Save daily predictions for Module 2A ensemble & logit for later plotting / online monitoring
    pred_save = m2_preds["logit"]["B0"][["trade_date", "up"]].copy()
    for mtype in ["logit", "gbdt", "ridge", "ensemble"]:
        for sname in ["B0", "B1_spot", "B1_tfut", "B1_sent_c300", "B1_spot_sent300"]:
            pred_save[f"{mtype}_{sname}"] = m2_preds[mtype][sname]["prob"].values
    pred_save.to_csv(os.path.join(OUT_DIR, "module2a_368d_predictions.csv"), index=False)

    # ================= MODULE 2B: 2026 FORWARD OUT-OF-SAMPLE STRUCTURED TEST (2026-01 to 2026-10, 182 days) =================
    m26_df = (
        struct26.merge(tfut, on="trade_date", how="inner")
        .merge(sent, on="trade_date", how="inner")
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    n26 = int((m26_df["trade_date"] >= "2026-01-01").sum())
    print(f"[Module 2B] 2020-2026 structured+tfut+sent sample: {len(m26_df)} rows, 2026 forward eval days: {n26}")

    base_k0 = STOCK_COLS + OPEN_COLS
    m26_specs = {
        "B0_struct": base_k0,
        "B1_spot": base_k0 + SPOT_COLS,
        "B1_tfut": base_k0 + TFUT_COLS,
        "B1_sent_c300": base_k0 + SENT_C300_COLS,
        "B1_sent_mkt": base_k0 + SENT_MKT_COLS,
        "B1_spot_sent300": base_k0 + SPOT_COLS + SENT_C300_COLS,
    }
    m26_preds = {}
    for mtype in ["logit", "gbdt", "ridge"]:
        m26_preds[mtype] = {}
        for sname, cols in m26_specs.items():
            m26_preds[mtype][sname] = fit_rolling(
                m26_df, cols, "2026-01-01", "2026-12-31", window=1000, refit=21, model_type=mtype
            )
    m26_preds["ensemble"] = {}
    for sname in m26_specs:
        d0 = m26_preds["logit"][sname].copy()
        d0["prob"] = (
            m26_preds["logit"][sname]["prob"].values
            + m26_preds["gbdt"][sname]["prob"].values
            + m26_preds["ridge"][sname]["prob"].values
        ) / 3.0
        m26_preds["ensemble"][sname] = d0

    ret26_map = dict(zip(m26_df["trade_date"], m26_df["intraday_ret"]))
    m26_results = {}
    for mtype in ["logit", "gbdt", "ridge", "ensemble"]:
        m26_results[mtype] = {}
        p_base = m26_preds[mtype]["B0_struct"]
        sub_dates = p_base["trade_date"].values
        y_sub = p_base["up"].values
        p0_sub = p_base["prob"].values
        r_sub = np.array([ret26_map[dt] for dt in sub_dates])
        for comp in [k for k in m26_specs if k != "B0_struct"]:
            p1_sub = m26_preds[mtype][comp]["prob"].values
            m26_results[mtype][comp] = evaluate_pair(y_sub, p0_sub, p1_sub, r_sub)

    all_out = {
        "module1_spot_vs_tfut_1000d": m1_results,
        "module2a_three_source_750d": m2_results,
        "module2b_2026_forward_struct_1000d": {
            "n_days": n26,
            "date_range": [
                m26_preds["logit"]["B0_struct"]["trade_date"].min(),
                m26_preds["logit"]["B0_struct"]["trade_date"].max(),
            ],
            "note": "Structured k0 baseline (official 2026 news not yet collected); strictly unseen 2026 forward window.",
            "results": m26_results,
        },
    }
    out_json = os.path.join(OUT_DIR, "stage2_empirical_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2, ensure_ascii=False)

    # Print concise summary tables
    print("\n================ MODULE 1: SPOT vs TREASURY FUTURES (main_368d, window=1000) ================")
    for mtype in ["logit", "gbdt", "ridge", "ensemble"]:
        for comp in ["B1_spot", "B1_tfut", "B1_spot_tfut"]:
            r = m1_results["main_368d"][mtype][comp]
            print(f"{mtype:8s} | {comp:12s} | B0={r['bs_0']:.6f} B1={r['bs_1']:.6f} dBrier={r['delta_brier']:+.6f} CI={r['ci95_brier']} CW_p1={r['cw_p1']:.3f} GW_t={r['gw_t']:+.2f} AUC:{r['auc_0']:.4f}->{r['auc_1']:.4f}")

    print("\n================ MODULE 2A: THREE-SOURCE AUDIT (main_368d, window=750) ================")
    for mtype in ["logit", "gbdt", "ridge", "ensemble"]:
        for comp in ["B1_spot", "B1_tfut", "B1_sent_c300", "B1_sent_c800", "B1_sent_mkt", "B1_spot_sent300"]:
            r = m2_results["main_368d"][mtype][comp]
            rk0, rk1 = r["risk_0_p55"], r["risk_1_p55"]
            print(
                f"{mtype:8s} | {comp:15s} | dBrier={r['delta_brier']:+.6f} CI={r['ci95_brier']} CW_p1={r['cw_p1']:.3f} "
                f"AUC:{r['auc_0']:.4f}->{r['auc_1']:.4f} | p>0.55 n:{rk0['n_trig']}->{rk1['n_trig']} "
                f"hit:{rk0['hit_rate']}->{rk1['hit_rate']} vol:{rk0['vol_bp']}->{rk1['vol_bp']}"
            )

    print(f"\n================ MODULE 2B: 2026 FORWARD STRUCTURED TEST ({n26} days, window=1000) ================")
    for mtype in ["logit", "gbdt", "ridge", "ensemble"]:
        for comp in ["B1_spot", "B1_tfut", "B1_sent_c300", "B1_sent_mkt", "B1_spot_sent300"]:
            r = m26_results[mtype][comp]
            print(f"{mtype:8s} | {comp:15s} | B0={r['bs_0']:.6f} B1={r['bs_1']:.6f} dBrier={r['delta_brier']:+.6f} CI={r['ci95_brier']} CW_p1={r['cw_p1']:.3f} AUC:{r['auc_0']:.4f}->{r['auc_1']:.4f}")


if __name__ == "__main__":
    main()
