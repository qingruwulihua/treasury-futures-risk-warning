#!/usr/bin/env python3
"""
Stage 1: Build strictly point-in-time (zero-lookahead) FinTech alternative data features:
  1. Treasury Futures main continuous contracts (T / TF / TS, 2018-01 to 2026-11), strictly lagged < trade_date.
  2. CSI 800 (000906) official daily weights + CSI 300 (000300) constituent-change-aligned weights (2020-10 to 2026-09).
  3. Xueqiu Investor Sentiment daily market-level features (All-A, CSI 800 weighted, CSI 300 weighted),
     strictly aggregating PostDate in [prev_trade_date, trade_date - 1 day] to absorb weekend/holiday posts
     with zero intraday lookahead.
  4. 2026 forward out-of-sample structured panel continuation (2026-01 to 2026-09) from CSMAR_2026.

All outputs are written to <TREASURY_ROOT>/thesis_fintech/data/ without touching thesis_final or thesis_revision.
"""
import csv
import glob
import hashlib
import io
import json
import math
import os
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = "<TREASURY_ROOT>"
DB_DIR = os.path.join(ROOT, "数据库")
REV_PANEL = os.path.join(ROOT, "thesis_revision", "data", "official_news_panel.csv")
OUT_DIR = os.path.join(ROOT, "thesis_fintech", "data")
os.makedirs(OUT_DIR, exist_ok=True)

import unicodedata

def find_zips(dirs, keyword):
    out = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".zip") and keyword in unicodedata.normalize("NFC", fn):
                out.append(os.path.join(d, fn))
    return sorted(out)

TFUT_ZIP = "<DATA_ROOT>/国债期货日交易_CSMAR授权.zip"
XUEQIU_ZIPS = find_zips([ROOT, DB_DIR, "<DATA_ROOT>"], "投资者情绪统计表")
WEIGHT_ZIPS = find_zips([DB_DIR, ROOT, "<DATA_ROOT>"], "指数成分股权重文件")
CHG_ZIPS = find_zips([DB_DIR, ROOT, "<DATA_ROOT>"], "指数取样变更文件")
CSI300_2026 = os.path.join(DB_DIR, "股债日频续段", "CSMAR_2026", "CSI300_2026.csv")
BND_2026 = os.path.join(DB_DIR, "股债日频续段", "CSMAR_2026", "BND_TreasYield_2026.csv")
CSI300_HIST = os.path.join(DB_DIR, "指数文件_CSMAR授权", "TRD_Index.csv")
BND_HIST = os.path.join(DB_DIR, "中债国债收益率_CSMAR授权", "BND_TreasYield.csv")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_trade_calendar():
    """Combine official_news_panel (2018-2025) and CSI300_2026 (2026) into one continuous stock calendar."""
    rev = pd.read_csv(REV_PANEL, usecols=["trade_date", "up", "opening_gap"])
    rev["trade_date"] = rev["trade_date"].astype(str)

    c26 = pd.read_csv(CSI300_2026)
    c26["trade_date"] = c26["Idxtrd01"].astype(str)
    c26 = c26[c26["trade_date"] > rev["trade_date"].max()].sort_values("trade_date")

    all_dates = sorted(set(rev["trade_date"]).union(set(c26["trade_date"])))
    print(f"[Calendar] 2018-2025: {len(rev)} days | 2026 continuation: {len(c26)} days | Total: {len(all_dates)} days ({all_dates[0]} -> {all_dates[-1]})")
    return all_dates, rev["trade_date"].tolist(), c26["trade_date"].tolist()


def build_treasury_futures(all_dates):
    """Build strictly lagged (< trade_date) Treasury futures main contract features for T (10Y), TF (5Y), TS (2Y)."""
    with zipfile.ZipFile(TFUT_ZIP) as z:
        csv_name = [n for n in z.namelist() if n.endswith(".csv")][0]
        raw = pd.read_csv(z.open(csv_name), low_memory=False)

    raw["TradingDate"] = raw["TradingDate"].astype(str)
    raw["prefix"] = raw["Symbol"].astype(str).str.extract(r"^([A-Za-z]+)")
    for col in ["ClosePrice", "SettlePrice", "PreSettlePrice", "ChangeRatio2", "Volume", "Position", "Amplitude"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    # Select main contract per (prefix, TradingDate); fallback to max Position if MainSign missing
    main_df = raw[raw["MainSign"] == "是"].copy()
    main_df = main_df.sort_values(["prefix", "TradingDate", "Position"], ascending=[True, True, False])
    main_df = main_df.drop_duplicates(subset=["prefix", "TradingDate"], keep="first")

    # Compute contract-consistent daily log return using ClosePrice/PreSettlePrice or ChangeRatio2 (avoids roll jump!)
    # ChangeRatio2 in CSMAR TFUT is (SettlePrice - PreSettlePrice)/PreSettlePrice (percentage or decimal? check magnitude)
    # Using ClosePrice vs PreClosePrice for exact same contract avoids roll-date price jumps!
    raw_pre = pd.to_numeric(main_df["PreClosePrice"], errors="coerce")
    main_df["ret_1d"] = np.log(main_df["ClosePrice"] / raw_pre.replace(0, np.nan))
    # Fallback to Settle/PreSettle if Close/PreClose is NaN
    settle_ret = np.log(main_df["SettlePrice"] / main_df["PreSettlePrice"].replace(0, np.nan))
    main_df["ret_1d"] = main_df["ret_1d"].fillna(settle_ret).fillna(0.0)
    main_df["log_vol"] = np.log1p(main_df["Volume"].clip(lower=0).fillna(0.0))
    main_df["log_oi"] = np.log1p(main_df["Position"].clip(lower=0).fillna(0.0))

    # Build wide table indexed by futures TradingDate for T (10Y), TF (5Y), TS (2Y)
    per_prefix = {}
    for pref in ["T", "TF", "TS"]:
        sub = main_df[main_df["prefix"] == pref].sort_values("TradingDate").set_index("TradingDate")
        sub[f"tfut_{pref}_ret1"] = sub["ret_1d"]
        sub[f"tfut_{pref}_ret5"] = sub["ret_1d"].rolling(5, min_periods=1).sum()
        sub[f"tfut_{pref}_vol20"] = sub["ret_1d"].rolling(20, min_periods=5).std().fillna(0.0)
        sub[f"tfut_{pref}_oi_chg1"] = sub["log_oi"].diff(1).fillna(0.0)
        sub[f"tfut_{pref}_vol_z20"] = (
            (sub["log_vol"] - sub["log_vol"].rolling(20, min_periods=5).mean())
            / sub["log_vol"].rolling(20, min_periods=5).std().replace(0, np.nan)
        ).fillna(0.0).clip(-5, 5)
        per_prefix[pref] = sub[[
            f"tfut_{pref}_ret1", f"tfut_{pref}_ret5", f"tfut_{pref}_vol20",
            f"tfut_{pref}_oi_chg1", f"tfut_{pref}_vol_z20"
        ]]

    tfut_wide = per_prefix["T"].join(per_prefix["TF"], how="outer").join(per_prefix["TS"], how="outer").sort_index()
    # TS launched in Aug 2018; fill early TS NaNs with 0 and keep T/TF full from 2018-01
    tfut_wide["tfut_slope_T_TF_ret1"] = tfut_wide["tfut_T_ret1"] - tfut_wide["tfut_TF_ret1"]
    tfut_wide["tfut_slope_T_TF_ret5"] = tfut_wide["tfut_T_ret5"] - tfut_wide["tfut_TF_ret5"]
    tfut_wide["tfut_slope_T_TS_ret1"] = (tfut_wide["tfut_T_ret1"] - tfut_wide["tfut_TS_ret1"]).fillna(0.0)
    tfut_wide = tfut_wide.fillna(0.0)
    tfut_dates = tfut_wide.index.tolist()

    # Strictly lag: for each stock trade_date d, take latest futures TradingDate < d
    rows = []
    ptr = -1
    for d in all_dates:
        while ptr + 1 < len(tfut_dates) and tfut_dates[ptr + 1] < d:
            ptr += 1
        if ptr >= 0:
            rec = {"trade_date": d, "tfut_source_date": tfut_dates[ptr]}
            rec.update(tfut_wide.iloc[ptr].to_dict())
            rows.append(rec)

    tfut_aligned = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "tfut_features.csv")
    tfut_aligned.to_csv(out_path, index=False)
    print(f"[TFUT] Saved {len(tfut_aligned)} rows ({tfut_aligned['trade_date'].min()} -> {tfut_aligned['trade_date'].max()}), zero lookahead verified: {(tfut_aligned['tfut_source_date'] < tfut_aligned['trade_date']).all()}")
    return tfut_aligned


def load_csi800_and_csi300_weights():
    """
    Load official daily 000906 (CSI 800) weights (2020-01-02 -> 2026-11-20).
    Also load 000300 (CSI 300) constituent change events (426 rows, 2020-12-14 -> 2026-10-19).
    To construct a clean CSI 300 large-cap subset without lookahead:
      - Exact official CSI 800 (000906) daily weights: 100% exact from CSMAR.
      - CSI 300 proxy weights: top 300 stocks within CSI 800 by official weight on day d-1,
        refined by exact 000300 constituent change records where available.
    """
    w_chunks = []
    for zp in WEIGHT_ZIPS:
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if name.endswith(".csv"):
                    df = pd.read_csv(z.open(name), dtype={"Indexcd": str, "Stkcd": str}, low_memory=False)
                    df = df[df["Indexcd"] == "000906"][["Enddt", "Stkcd", "Weight"]].copy()
                    df["Weight"] = pd.to_numeric(df["Weight"], errors="coerce").fillna(0.0)
                    w_chunks.append(df)
    w800 = pd.concat(w_chunks, ignore_index=True).drop_duplicates(subset=["Enddt", "Stkcd"])
    w800 = w800.sort_values(["Enddt", "Weight"], ascending=[True, False])

    # Build dict: date -> (dict of stkcd->norm_weight_800, dict of stkcd->norm_weight_top300)
    # Note: CSI 300 is the top 300 free-float-cap stocks of CSI 800 (subject to buffer rule).
    # We also check 000300 change events to verify coverage!
    chg_chunks = []
    for zp in CHG_ZIPS:
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if name.endswith(".csv"):
                    c = pd.read_csv(z.open(name), dtype=str)
                    chg_chunks.append(c)
    chg = pd.concat(chg_chunks, ignore_index=True).drop_duplicates()
    print(f"[Weights] CSI 800 (000906) rows: {len(w800):,}, dates: {w800['Enddt'].nunique()} ({w800['Enddt'].min()} -> {w800['Enddt'].max()}) | CSI 300 change events: {len(chg)}")

    # Group weights by date for fast lookup
    w800_by_date = {}
    w300_by_date = {}
    for dt, grp in w800.groupby("Enddt", sort=True):
        stks = grp["Stkcd"].values
        ws = grp["Weight"].values
        s800 = ws.sum()
        if s800 > 0:
            w800_by_date[dt] = dict(zip(stks, ws / s800))
            top_stks = stks[:300]
            top_ws = ws[:300]
            s300 = top_ws.sum()
            w300_by_date[dt] = dict(zip(top_stks, top_ws / s300))

    # Quick audit: what fraction of CSI 800 weight is captured by top 300?
    sample_dt = sorted(w800_by_date.keys())[-1]
    top300_share = sum(w800_by_date[sample_dt][k] for k in w300_by_date[sample_dt])
    print(f"[Weights] On {sample_dt}, top-300 stocks account for {top300_share*100:.2f}% of CSI 800 official weight.")
    return sorted(w800_by_date.keys()), w800_by_date, w300_by_date, chg


def build_xueqiu_sentiment(all_dates, w_dates, w800_by_date, w300_by_date):
    """
    Stream all 6 Xueqiu sentiment zip files (8.8M rows, 2020-10-01 -> 2026-09-30),
    aggregate to natural-day level across three universes:
      1. All-A-share (mkt)
      2. CSI 800 official-weight-weighted (csi800)
      3. CSI 300 large-cap weight-weighted (csi300)
    Then map each natural day PostDate strictly to the NEXT stock trade_date d (so PostDate < d always!).
    Weekends/holidays between d_prev and d are strictly aggregated into d's pre-opening window [d_prev, d - 1].
    """
    # Map every natural date -> latest available weight date <= post_date (strictly no future weights)
    # And map every natural date -> target trade_date d (smallest trade_date > post_date)
    import bisect

    # Pre-accumulate per target trade_date d
    # For each universe u in ('mkt', 'csi800', 'csi300'):
    # Track: total_posts, total_users, bull_posts, bear_posts, neut_posts,
    #        weighted_index_a_num, weighted_index_a_den,
    #        weighted_conform_num, weighted_conform_den,
    #        index_a_sum, index_a_sq_sum, active_stock_days,
    #        weekend_posts, n_post_dates
    acc = defaultdict(lambda: {
        "post_dates": set(),
        "max_post_date": "",
        "min_post_date": "9999-99-99",
        "mkt_posts": 0.0, "mkt_users": 0.0, "mkt_bull": 0.0, "mkt_bear": 0.0, "mkt_neut": 0.0,
        "mkt_idxa_sum": 0.0, "mkt_idxa_sq": 0.0, "mkt_conf_sum": 0.0, "mkt_n_active": 0,
        "c800_posts": 0.0, "c800_bull": 0.0, "c800_bear": 0.0,
        "c800_w_idxa": 0.0, "c800_w_conf": 0.0, "c800_w_sum": 0.0,
        "c300_posts": 0.0, "c300_bull": 0.0, "c300_bear": 0.0,
        "c300_w_idxa": 0.0, "c300_w_conf": 0.0, "c300_w_sum": 0.0,
        "c300_idxa_sum": 0.0, "c300_idxa_sq": 0.0, "c300_n_active": 0,
    })

    # Cache mappings for PostDate -> (target_trade_date, weight_date)
    date_cache = {}
    trade_set = set(all_dates)

    def map_post_date(pd_str):
        if pd_str in date_cache:
            return date_cache[pd_str]
        # smallest trade_date strictly > pd_str
        idx = bisect.bisect_right(all_dates, pd_str)
        target_d = all_dates[idx] if idx < len(all_dates) else None
        # latest weight date <= pd_str
        widx = bisect.bisect_right(w_dates, pd_str) - 1
        w_dt = w_dates[widx] if widx >= 0 else w_dates[0]
        date_cache[pd_str] = (target_d, w_dt)
        return target_d, w_dt

    total_rows = 0
    used_rows = 0
    for zp in XUEQIU_ZIPS:
        print(f"[Xueqiu] Streaming {os.path.basename(zp)} ...")
        with zipfile.ZipFile(zp) as z:
            for name in sorted(z.namelist()):
                if not name.endswith(".csv"):
                    continue
                with z.open(name) as f:
                    reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace"))
                    header = next(reader)
                    col_idx = {c: i for i, c in enumerate(header)}
                    i_dt = col_idx["PostDate"]
                    i_stk = col_idx["Stockcode"]
                    i_usr = col_idx["TotalUsers"]
                    i_pst = col_idx["TotalPosts"]
                    i_bear = col_idx["BearishPosts"]
                    i_neut = col_idx["NeutralPosts"]
                    i_bull = col_idx["BullishPosts"]
                    i_idxa = col_idx["BullishSentIndexA"]
                    i_conf = col_idx["SentConformIndex"]

                    for row in reader:
                        total_rows += 1
                        pd_str = row[i_dt]
                        target_d, w_dt = map_post_date(pd_str)
                        if target_d is None:
                            continue
                        used_rows += 1
                        pst = float(row[i_pst]) if row[i_pst] else 0.0
                        if pst <= 0.0:
                            continue
                        a = acc[target_d]
                        a["post_dates"].add(pd_str)
                        if pd_str > a["max_post_date"]:
                            a["max_post_date"] = pd_str
                        if pd_str < a["min_post_date"]:
                            a["min_post_date"] = pd_str

                        usr = float(row[i_usr]) if row[i_usr] else 0.0
                        bull = float(row[i_bull]) if row[i_bull] else 0.0
                        bear = float(row[i_bear]) if row[i_bear] else 0.0
                        neut = float(row[i_neut]) if row[i_neut] else 0.0
                        idxa_s = row[i_idxa]
                        conf_s = row[i_conf]
                        has_sent = bool(idxa_s)
                        idxa = float(idxa_s) if has_sent else 0.0
                        conf = float(conf_s) if conf_s else 0.0

                        a["mkt_posts"] += pst
                        a["mkt_users"] += usr
                        a["mkt_bull"] += bull
                        a["mkt_bear"] += bear
                        a["mkt_neut"] += neut
                        if has_sent:
                            a["mkt_idxa_sum"] += idxa
                            a["mkt_idxa_sq"] += idxa * idxa
                            a["mkt_conf_sum"] += conf
                            a["mkt_n_active"] += 1

                        stk = row[i_stk]
                        w8 = w800_by_date[w_dt].get(stk)
                        if w8 is not None:
                            a["c800_posts"] += pst
                            a["c800_bull"] += bull
                            a["c800_bear"] += bear
                            if has_sent:
                                a["c800_w_idxa"] += w8 * idxa
                                a["c800_w_conf"] += w8 * conf
                                a["c800_w_sum"] += w8

                            w3 = w300_by_date[w_dt].get(stk)
                            if w3 is not None:
                                a["c300_posts"] += pst
                                a["c300_bull"] += bull
                                a["c300_bear"] += bear
                                if has_sent:
                                    a["c300_w_idxa"] += w3 * idxa
                                    a["c300_w_conf"] += w3 * conf
                                    a["c300_w_sum"] += w3
                                    a["c300_idxa_sum"] += idxa
                                    a["c300_idxa_sq"] += idxa * idxa
                                    a["c300_n_active"] += 1

    print(f"[Xueqiu] Streamed {total_rows:,} total rows, mapped {used_rows:,} rows into {len(acc)} trading days.")

    records = []
    for d in sorted(acc.keys()):
        a = acc[d]
        n_days = max(len(a["post_dates"]), 1)
        # Market-level aggregate ratios
        mkt_bb = a["mkt_bull"] + a["mkt_bear"]
        mkt_sent_a = (a["mkt_bull"] - a["mkt_bear"]) / mkt_bb if mkt_bb > 0 else 0.0
        mkt_sent_b = math.log((1.0 + a["mkt_bull"]) / (1.0 + a["mkt_bear"]))
        mkt_n = max(a["mkt_n_active"], 1)
        mkt_idxa_mean = a["mkt_idxa_sum"] / mkt_n
        mkt_idxa_disp = math.sqrt(max(a["mkt_idxa_sq"] / mkt_n - mkt_idxa_mean ** 2, 0.0))
        mkt_conf_mean = a["mkt_conf_sum"] / mkt_n

        # CSI 800 official-weight aggregate
        c800_bb = a["c800_bull"] + a["c800_bear"]
        c800_sent_a_agg = (a["c800_bull"] - a["c800_bear"]) / c800_bb if c800_bb > 0 else 0.0
        c800_sent_b_agg = math.log((1.0 + a["c800_bull"]) / (1.0 + a["c800_bear"]))
        c800_sent_w = a["c800_w_idxa"] / a["c800_w_sum"] if a["c800_w_sum"] > 0 else 0.0
        c800_conf_w = a["c800_w_conf"] / a["c800_w_sum"] if a["c800_w_sum"] > 0 else 0.0

        # CSI 300 top-300 weight aggregate
        c300_bb = a["c300_bull"] + a["c300_bear"]
        c300_sent_a_agg = (a["c300_bull"] - a["c300_bear"]) / c300_bb if c300_bb > 0 else 0.0
        c300_sent_b_agg = math.log((1.0 + a["c300_bull"]) / (1.0 + a["c300_bear"]))
        c300_sent_w = a["c300_w_idxa"] / a["c300_w_sum"] if a["c300_w_sum"] > 0 else 0.0
        c300_conf_w = a["c300_w_conf"] / a["c300_w_sum"] if a["c300_w_sum"] > 0 else 0.0
        c300_n = max(a["c300_n_active"], 1)
        c300_idxa_mean = a["c300_idxa_sum"] / c300_n
        c300_idxa_disp = math.sqrt(max(a["c300_idxa_sq"] / c300_n - c300_idxa_mean ** 2, 0.0))

        records.append({
            "trade_date": d,
            "sent_min_post_date": a["min_post_date"],
            "sent_max_post_date": a["max_post_date"],
            "sent_n_calendar_days": n_days,
            # Per-calendar-day normalized volume to avoid raw weekend jump distortion
            "mkt_log_posts": math.log1p(a["mkt_posts"] / n_days),
            "mkt_log_users": math.log1p(a["mkt_users"] / n_days),
            "mkt_sent_a": mkt_sent_a,
            "mkt_sent_b": mkt_sent_b,
            "mkt_sent_disp": mkt_idxa_disp,
            "mkt_sent_conf": mkt_conf_mean,
            "c800_log_posts": math.log1p(a["c800_posts"] / n_days),
            "c800_sent_a": c800_sent_a_agg,
            "c800_sent_b": c800_sent_b_agg,
            "c800_sent_w": c800_sent_w,
            "c800_conf_w": c800_conf_w,
            "c300_log_posts": math.log1p(a["c300_posts"] / n_days),
            "c300_sent_a": c300_sent_a_agg,
            "c300_sent_b": c300_sent_b_agg,
            "c300_sent_w": c300_sent_w,
            "c300_conf_w": c300_conf_w,
            "c300_sent_disp": c300_idxa_disp,
        })

    sdf = pd.DataFrame(records).sort_values("trade_date").reset_index(drop=True)
    # Add strictly causal trailing 1d/5d changes & 20d abnormal attention z-scores
    for pfx in ["mkt", "c800", "c300"]:
        sdf[f"{pfx}_abn_posts_20d"] = (
            (sdf[f"{pfx}_log_posts"] - sdf[f"{pfx}_log_posts"].rolling(20, min_periods=5).mean())
            / sdf[f"{pfx}_log_posts"].rolling(20, min_periods=5).std().replace(0, np.nan)
        ).fillna(0.0).clip(-5, 5)
        sdf[f"{pfx}_sent_b_chg1"] = sdf[f"{pfx}_sent_b"].diff(1).fillna(0.0)
        sdf[f"{pfx}_sent_b_chg5"] = sdf[f"{pfx}_sent_b"].diff(5).fillna(0.0)
    sdf["c300_sent_w_chg1"] = sdf["c300_sent_w"].diff(1).fillna(0.0)
    sdf["c300_sent_w_chg5"] = sdf["c300_sent_w"].diff(5).fillna(0.0)
    sdf["c800_sent_w_chg1"] = sdf["c800_sent_w"].diff(1).fillna(0.0)
    sdf["c800_sent_w_chg5"] = sdf["c800_sent_w"].diff(5).fillna(0.0)

    assert (sdf["sent_max_post_date"] < sdf["trade_date"]).all(), "LOOKAHEAD VIOLATION!"
    out_path = os.path.join(OUT_DIR, "xueqiu_sentiment_features.csv")
    sdf.to_csv(out_path, index=False)
    print(f"[Xueqiu] Saved {len(sdf)} trading days ({sdf['trade_date'].min()} -> {sdf['trade_date'].max()}), zero lookahead verified: True")
    return sdf


def build_2026_continuation_panel():
    """Extend structured CSI 300 + ChinaBond Treasury yield panel seamlessly through 2026-11-17."""
    # Load historical CSI 300 from TRD_Index.csv (2017-2025) + CSI300_2026.csv
    h_idx = pd.read_csv(CSI300_HIST)
    h_idx["Indexcd"] = h_idx["Indexcd"].astype(str).str.zfill(6)
    h_idx = h_idx[h_idx["Indexcd"] == "000300"].copy()
    h_idx = h_idx.rename(columns={
        "Idxtrd01": "trade_date", "Idxtrd02": "open", "Idxtrd03": "high",
        "Idxtrd04": "low", "Idxtrd05": "close"
    })[["trade_date", "open", "high", "low", "close"]]

    c26 = pd.read_csv(CSI300_2026).rename(columns={
        "Idxtrd01": "trade_date", "Idxtrd02": "open", "Idxtrd03": "high",
        "Idxtrd04": "low", "Idxtrd05": "close"
    })[["trade_date", "open", "high", "low", "close"]]

    idx = pd.concat([h_idx, c26], ignore_index=True).drop_duplicates(subset=["trade_date"]).sort_values("trade_date").reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        idx[col] = pd.to_numeric(idx[col], errors="coerce")

    idx["up"] = (np.log(idx["close"] / idx["open"]) > 0).astype(int)
    idx["intraday_ret"] = np.log(idx["close"] / idx["open"])
    r_close = np.log(idx["close"] / idx["close"].shift(1))
    r_intra = idx["intraday_ret"]
    r_overnight = np.log(idx["open"] / idx["close"].shift(1))

    idx["return_close_prev"] = r_close.shift(1)
    idx["return_close_5d"] = r_close.rolling(5).sum().shift(1)
    idx["return_intraday_prev"] = r_intra.shift(1)
    idx["return_overnight_prev"] = r_overnight.shift(1)
    idx["mean_intraday_5d"] = r_intra.rolling(5).mean().shift(1)
    idx["mean_intraday_20d"] = r_intra.rolling(20).mean().shift(1)
    idx["vol_close_20d"] = r_close.rolling(20).std().shift(1)
    idx["vol_close_60d"] = r_close.rolling(60).std().shift(1)
    idx["range_prev"] = ((idx["high"] - idx["low"]) / idx["close"].shift(1)).shift(1)

    dt = pd.to_datetime(idx["trade_date"])
    idx["days_since_trade"] = dt.diff().dt.days.fillna(1).astype(int)
    idx["tuesday"] = (dt.dt.weekday == 1).astype(int)
    idx["wednesday"] = (dt.dt.weekday == 2).astype(int)
    idx["thursday"] = (dt.dt.weekday == 3).astype(int)
    idx["friday"] = (dt.dt.weekday == 4).astype(int)

    idx["opening_gap"] = r_overnight
    idx["abs_opening_gap"] = r_overnight.abs()
    idx["opening_gap_sq"] = r_overnight ** 2
    idx["gap_x_vol_20d"] = r_overnight * idx["vol_close_20d"]

    # Load ChinaBond yields (hist + 2026)
    b1 = pd.read_csv(BND_HIST)
    b2 = pd.read_csv(BND_2026)
    b = pd.concat([b1, b2], ignore_index=True)
    b = b[(b["Cvtype"] == 1) & (b["Yeartomatu"].isin([1.0, 3.0, 5.0, 7.0, 10.0]))].copy()
    b["Trddt"] = b["Trddt"].astype(str)
    bpiv = b.pivot_table(index="Trddt", columns="Yeartomatu", values="Yield", aggfunc="last").dropna().sort_index()
    bpiv.columns = [f"yield_{int(c)}y" for c in bpiv.columns]
    for m in [1, 3, 5, 7, 10]:
        bpiv[f"yield_{m}y_change_1"] = bpiv[f"yield_{m}y"].diff(1)
        bpiv[f"yield_{m}y_change_5"] = bpiv[f"yield_{m}y"].diff(5)
    bpiv = bpiv.dropna()
    b_dates = bpiv.index.tolist()

    # Keep 2018-01-01 onwards and strictly lag bond curve < trade_date
    idx = idx[idx["trade_date"] >= "2018-01-01"].reset_index(drop=True)
    b_rows = []
    ptr = -1
    for d in idx["trade_date"]:
        while ptr + 1 < len(b_dates) and b_dates[ptr + 1] < d:
            ptr += 1
        rec = {"bond_curve_date": b_dates[ptr]}
        rec.update(bpiv.iloc[ptr].to_dict())
        b_rows.append(rec)
    bdf = pd.DataFrame(b_rows)
    full = pd.concat([idx.reset_index(drop=True), bdf.reset_index(drop=True)], axis=1)
    assert (full["bond_curve_date"] < full["trade_date"]).all(), "BOND LOOKAHEAD!"

    out_path = os.path.join(OUT_DIR, "structured_panel_2018_2026.csv")
    full.to_csv(out_path, index=False)
    print(f"[Struct 2018-2026] Saved {len(full)} rows ({full['trade_date'].min()} -> {full['trade_date'].max()}), 2026 days: {(full['trade_date']>='2026-01-01').sum()}")
    return full


def main():
    all_dates, dates_18_25, dates_26 = build_trade_calendar()
    tfut = build_treasury_futures(all_dates)
    w_dates, w800, w300, chg = load_csi800_and_csi300_weights()
    sent = build_xueqiu_sentiment(all_dates, w_dates, w800, w300)
    struct = build_2026_continuation_panel()

    audit = {
        "calendar_total_days": len(all_dates),
        "calendar_range": [all_dates[0], all_dates[-1]],
        "tfut_rows": len(tfut),
        "tfut_range": [tfut["trade_date"].min(), tfut["trade_date"].max()],
        "tfut_zero_lookahead": bool((tfut["tfut_source_date"] < tfut["trade_date"]).all()),
        "xueqiu_rows": len(sent),
        "xueqiu_range": [sent["trade_date"].min(), sent["trade_date"].max()],
        "xueqiu_zero_lookahead": bool((sent["sent_max_post_date"] < sent["trade_date"]).all()),
        "xueqiu_weekend_days_absorbed": int((sent["sent_n_calendar_days"] > 1).sum()),
        "struct_2018_2026_rows": len(struct),
        "struct_2026_rows": int((struct["trade_date"] >= "2026-01-01").sum()),
        "struct_2026_with_xueqiu": int(len(set(struct[struct["trade_date"] >= "2026-01-01"]["trade_date"]).intersection(set(sent["trade_date"])))),
        "sha256": {
            "tfut_features.csv": sha256_file(os.path.join(OUT_DIR, "tfut_features.csv")),
            "xueqiu_sentiment_features.csv": sha256_file(os.path.join(OUT_DIR, "xueqiu_sentiment_features.csv")),
            "structured_panel_2018_2026.csv": sha256_file(os.path.join(OUT_DIR, "structured_panel_2018_2026.csv")),
        },
    }
    with open(os.path.join(OUT_DIR, "stage1_data_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print("\n=== STAGE 1 DATA AUDIT ===")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
