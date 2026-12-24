#!/usr/bin/env python3
"""
Standalone TabPFN-v2 runner for Module 1 (Treasury Futures) and Module 2A (Xueqiu Sentiment).
Run directly in your local macOS Terminal (outside sandbox) with:
  <TREASURY_ROOT>/structural_baseline/.venv/bin/python \
    <TREASURY_ROOT>/thesis_fintech/run_tabpfn_fintech.py --threads 4
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNClassifier

sys.path.insert(0, "<TREASURY_ROOT>/thesis_fintech")
from run_fintech_experiments import (
    FIN_DATA,
    NEWS_K3_COLS,
    OPEN_COLS,
    OUT_DIR,
    REV_PANEL,
    SENT_C300_COLS,
    SPOT_COLS,
    STOCK_COLS,
    TFUT_COLS,
    evaluate_pair,
)

CKPT = "<TREASURY_ROOT>/tabpfn-v2-classifier-v2_default.ckpt"


def fit_tabpfn_rolling(df, feature_cols, eval_start, eval_end, window=750, refit=21):
    dates = df["trade_date"].values
    y = df["up"].values.astype(int)
    X = df[feature_cols].fillna(0.0).values.astype(float)
    eval_idx = np.where((dates >= eval_start) & (dates < eval_end))[0]
    probs = np.zeros(len(eval_idx), dtype=float)
    clf = TabPFNClassifier(
        device="cpu",
        model_path=CKPT,
        n_estimators=4,
        random_state=20261102,
    )
    k = 0
    while k < len(eval_idx):
        batch = eval_idx[k: k + refit]
        t0 = batch[0]
        clf.fit(X[t0 - window: t0], y[t0 - window: t0])
        probs[k: k + len(batch)] = clf.predict_proba(X[batch])[:, 1]
        k += refit
    return pd.DataFrame({"trade_date": dates[eval_idx], "up": y[eval_idx], "prob": probs})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    rev = pd.read_csv(REV_PANEL)
    tfut = pd.read_csv(os.path.join(FIN_DATA, "tfut_features.csv"))
    sent = pd.read_csv(os.path.join(FIN_DATA, "xueqiu_sentiment_features.csv"))
    struct26 = pd.read_csv(os.path.join(FIN_DATA, "structured_panel_2018_2026.csv"))
    rev = rev.merge(struct26[["trade_date", "intraday_ret"]], on="trade_date", how="left")
    ret_map = dict(zip(rev["trade_date"], rev["intraday_ret"]))

    base_k3 = STOCK_COLS + OPEN_COLS + NEWS_K3_COLS

    # Module 1 (window=1000, main_368d)
    m1_df = rev.merge(tfut, on="trade_date", how="inner").sort_values("trade_date").reset_index(drop=True)
    p_b0 = fit_tabpfn_rolling(m1_df, base_k3, "2024-07-01", "2026-01-01", window=1000)
    p_tf = fit_tabpfn_rolling(m1_df, base_k3 + TFUT_COLS, "2024-07-01", "2026-01-01", window=1000)
    r_sub = np.array([ret_map[d] for d in p_b0["trade_date"]])
    res_m1 = evaluate_pair(p_b0["up"].values, p_b0["prob"].values, p_tf["prob"].values, r_sub)

    # Module 2A (window=750, main_368d)
    m2_df = rev.merge(sent, on="trade_date", how="inner").sort_values("trade_date").reset_index(drop=True)
    p2_b0 = fit_tabpfn_rolling(m2_df, base_k3, "2024-07-01", "2026-01-01", window=750)
    p2_spot = fit_tabpfn_rolling(m2_df, base_k3 + SPOT_COLS, "2024-07-01", "2026-01-01", window=750)
    p2_sent = fit_tabpfn_rolling(m2_df, base_k3 + SENT_C300_COLS, "2024-07-01", "2026-01-01", window=750)
    p2_both = fit_tabpfn_rolling(m2_df, base_k3 + SPOT_COLS + SENT_C300_COLS, "2024-07-01", "2026-01-01", window=750)
    r2_sub = np.array([ret_map[d] for d in p2_b0["trade_date"]])

    out = {
        "module1_tabpfn_tfut_368d_w1000": res_m1,
        "module2a_tabpfn_368d_w750": {
            "B1_spot": evaluate_pair(p2_b0["up"].values, p2_b0["prob"].values, p2_spot["prob"].values, r2_sub),
            "B1_sent_c300": evaluate_pair(p2_b0["up"].values, p2_b0["prob"].values, p2_sent["prob"].values, r2_sub),
            "B1_spot_sent300": evaluate_pair(p2_b0["up"].values, p2_b0["prob"].values, p2_both["prob"].values, r2_sub),
        },
    }
    out_path = os.path.join(OUT_DIR, "stage2_tabpfn_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("Saved TabPFN-v2 FinTech results to:", out_path)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
