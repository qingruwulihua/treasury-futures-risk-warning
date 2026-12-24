"""Rebuild and audit the shared point-in-time sample for both thesis tables."""

from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from common import (
    CALENDAR, DATA, FINTECH, FUTURES15, NEWS, OFFICIAL_PANEL, PANEL, POLICY, POLICY_PATH,
    QUANTITY, REVISION, REVISION_POLICY, SPOT4, SPOT_CHANGE, design,
    sha256, source_constant, write_csv, write_json,
)

PREFIXES = ("T", "TF", "TS")
RAW_COLUMNS = (
    "TradingDate", "Symbol", "MainSign", "Position", "Volume", "ClosePrice",
    "PreClosePrice", "SettlePrice", "PreSettlePrice",
)


def ordered(frame, description):
    if not frame["trade_date"].is_monotonic_increasing or not frame["trade_date"].is_unique:
        raise ValueError(f"Unsorted or duplicated dates in {description}")
    return frame


def iso_cutoff_audit():
    evidence = {
        "official_release_ledger": ("published_at_cst", REVISION_POLICY["provenance"]["official_release_ledger"]),
        "official_evidence": ("published_at", REVISION_POLICY["provenance"]["official_evidence"]),
        "latent_text_evidence": ("published_at", None),
    }
    audit = {}
    for name, (column, fingerprint) in evidence.items():
        path = REVISION / "data" / (name + ".csv")
        digest = sha256(path)
        if fingerprint and digest != fingerprint:
            raise ValueError(f"News provenance checksum changed for {name}")
        rows = pd.read_csv(path, usecols=["trade_date", column])
        stamps = pd.to_datetime(rows[column], format="mixed", errors="raise")
        cutoffs = pd.to_datetime(rows["trade_date"] + " " + POLICY["news_cutoff_local"])
        if not (stamps < cutoffs).all():
            raise ValueError(f"Missing timestamp or release at/after cutoff in {name}")
        audit[name] = {"rows": len(rows), "sha256": digest, "strictly_before_cutoff": True}
    return audit


def read_futures(path):
    with ZipFile(path) as archive:
        candidates = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(candidates) != 1:
            raise ValueError("Expected one raw futures CSV in the source archive")
        data = pd.read_csv(archive.open(candidates[0]), usecols=RAW_COLUMNS, low_memory=False)
    data["prefix"] = data["Symbol"].str.extract(r"^([A-Za-z]+)")
    data = data.loc[
        data["prefix"].isin(PREFIXES) & (data["TradingDate"] < POLICY["evaluation_end_exclusive"])
    ].sort_values(["Symbol", "TradingDate"]).reset_index(drop=True)
    if data.duplicated(["Symbol", "TradingDate"]).any():
        raise ValueError("Duplicate raw records for a contract and trading date")
    for name in RAW_COLUMNS[3:]:
        data[name] = pd.to_numeric(data[name], errors="raise")
    return data


def contract_quantities(raw):
    """Calculate each field within a contract before filtering to main contracts."""
    sessions = pd.Series(sorted(raw["TradingDate"].unique()))
    previous = dict(zip(sessions.iloc[1:], sessions.iloc[:-1], strict=True))
    by_contract = raw.groupby("Symbol", sort=False)
    raw["previous_quote_date"] = by_contract["TradingDate"].shift(1)
    raw["previous_exchange_date"] = raw["TradingDate"].map(previous)
    log_oi = np.log1p(raw["Position"].where(raw["Position"] >= 0))
    raw["oi_chg1"] = log_oi.groupby(raw["Symbol"], sort=False).diff().where(
        raw["previous_quote_date"] == raw["previous_exchange_date"]
    )
    valid = raw.loc[raw["Volume"].ge(0), ["Symbol", "TradingDate", "Volume"]].copy()
    valid["log_volume"] = np.log1p(valid["Volume"])
    window = POLICY["futures_volume_window"]
    rolling = valid.groupby("Symbol", sort=False)["log_volume"].rolling(
        window, min_periods=POLICY["futures_volume_min_count"]
    )
    center = rolling.mean().droplevel(0)
    scale = rolling.std(ddof=1).droplevel(0)
    z = (valid["log_volume"] - center) / scale.where(scale > 0)
    clip = POLICY["futures_volume_clip"]
    raw["vol_z20"] = z.clip(-clip, clip)
    raw["volume_observations"] = valid.groupby("Symbol", sort=False).cumcount().add(1).clip(upper=window)
    valid_dates = valid.groupby("Symbol", sort=False)["TradingDate"]
    raw["volume_window_start"] = valid_dates.shift(window - 1).fillna(valid_dates.transform("first"))


def main_contracts(raw):
    contract_quantities(raw)
    flagged = raw.loc[raw["MainSign"].eq("是")].copy()
    ranked = flagged.sort_values(["prefix", "TradingDate", "Position", "Symbol"],
                                 ascending=[True, True, False, True])
    chosen = ranked.drop_duplicates(["prefix", "TradingDate"], keep="first").copy()
    chosen["main_candidates"] = flagged.groupby(["prefix", "TradingDate"])["Symbol"].transform("size")
    close = chosen["ClosePrice"].where(chosen["ClosePrice"].gt(0))
    preclose = chosen["PreClosePrice"].where(chosen["PreClosePrice"].gt(0))
    settle = chosen["SettlePrice"].where(chosen["SettlePrice"].gt(0))
    presettle = chosen["PreSettlePrice"].where(chosen["PreSettlePrice"].gt(0))
    close_return = np.log(close / preclose)
    settle_return = np.log(settle / presettle)
    chosen["price_source"] = np.select(
        [close_return.notna(), settle_return.notna()], ["close", "settle"], default="missing"
    )
    chosen["ret1"] = close_return.fillna(settle_return)
    chosen["ret5"] = (
        chosen.groupby("prefix", sort=False)["ret1"].rolling(5, min_periods=5).sum().droplevel(0)
    )
    chosen["vol20"] = (
        chosen.groupby("prefix", sort=False)["ret1"].rolling(20, min_periods=5).std().droplevel(0)
    )
    by_term = chosen.groupby("prefix", sort=False)
    chosen["roll"] = chosen["Symbol"].ne(by_term["Symbol"].shift(1))
    chosen["one_day_start"] = by_term["TradingDate"].shift(1)
    chosen["five_day_start"] = by_term["TradingDate"].shift(5)
    return chosen


def aligned_futures(selected, dates):
    sessions = np.sort(selected["TradingDate"].unique())
    last = np.searchsorted(sessions, dates.to_numpy(), side="left") - 1
    if (last < 0).any():
        raise ValueError("Futures source starts after the effective panel")
    lagged = dates.to_frame().assign(tfut_source_date=sessions[last])
    for term in PREFIXES:
        columns = ("ret1", "ret5", "vol20", "oi_chg1", "vol_z20",
                   "one_day_start", "five_day_start", "Symbol", "roll", "price_source")
        term_panel = selected.loc[selected["prefix"] == term, ["TradingDate", *columns]].rename(
            columns={"TradingDate": "tfut_source_date", **{c: f"tfut_{term}_{c}" for c in columns}}
        )
        lagged = lagged.merge(term_panel, on="tfut_source_date", how="left", validate="many_to_one")
    for short, day in [("TF", 1), ("TF", 5), ("TS", 1)]:
        lagged[f"tfut_slope_T_{short}_ret{day}"] = (
            lagged[f"tfut_T_ret{day}"] - lagged[f"tfut_{short}_ret{day}"]
        )
    return lagged


def calendar_for(panel):
    fit_count = POLICY["window"]
    batch_size = POLICY["refit_every"]
    start = int(panel["trade_date"].searchsorted(POLICY["evaluation_start"]))
    rows = []
    for step, begin in enumerate(range(start, len(panel), batch_size), start=1):
        for j in range(begin, min(begin + batch_size, len(panel))):
            rows.append({
                "trade_date": panel.at[j, "trade_date"], "batch": step,
                "fit_start": panel.at[begin - fit_count, "trade_date"],
                "fit_end": panel.at[begin - 1, "trade_date"],
                "in_main": panel.at[j, "trade_date"] >= POLICY["main_start"],
            })
    result = pd.DataFrame(rows)
    states = (len(result), int(result["in_main"].sum()), int(result["batch"].max()),
              int(result["trade_date"].ge(POLICY["post_publication_start"]).sum()))
    expected = tuple(POLICY[key] for key in (
        "expected_eval_days", "expected_main_days", "expected_windows", "expected_post_publication_days"
    ))
    if states != expected:
        raise ValueError(f"Unexpected evaluation calendar {states}")
    old = pd.read_csv(REVISION / "predictions" / "test_tabpfn_k3.csv")
    for name in ("trade_date", "fit_start", "fit_end"):
        if not result[name].equals(old[name]):
            raise ValueError(f"Old forecast calendar mismatch for {name}")
    return result


def check_legacy_prices(panel, legacy):
    old = legacy.set_index("trade_date").loc[panel["trade_date"]].reset_index(drop=True)
    if not panel["tfut_source_date"].equals(old["tfut_source_date"]):
        raise ValueError("Date alignment differs from the source draft")
    prices = [name for name in FUTURES15 if name not in QUANTITY]
    for name in prices:
        if not np.allclose(panel[name], old[name], rtol=1e-10, atol=1e-12):
            raise ValueError(f"Price reconstruction mismatch or missing values in {name}")
    return old, prices


def date_flags(panel):
    flags = panel["bond_curve_date"].eq(panel["tfut_source_date"])
    same_one = flags.copy()
    same_five = flags.copy()
    for term in ("TF", "T"):
        same_one &= panel["bond_curve_prev_date"].eq(panel[f"tfut_{term}_one_day_start"])
        same_five &= panel["bond_curve_fifth_prev_date"].eq(panel[f"tfut_{term}_five_day_start"])
    panel["same_latest"] = flags
    panel["same_one_day"] = same_one
    panel["same_both_windows"] = same_one & same_five


def roll_summary(panel, legacy):
    rows = []
    for term in ("TF", "T"):
        old_oi = legacy[f"tfut_{term}_oi_chg1"]
        new_oi = panel[f"tfut_{term}_oi_chg1"]
        volume = panel[f"tfut_{term}_vol_z20"]
        for rolled, subset in panel.groupby(f"tfut_{term}_roll"):
            indices = subset.drop_duplicates("tfut_source_date").index
            rows.append({"term": term, "switch": bool(rolled), "source_dates": len(indices),
                         "median_abs_oi_chg1_legacy": old_oi.loc[indices].abs().median(),
                         "median_abs_oi_chg1_same_contract": new_oi.loc[indices].abs().median(),
                         "vol_z20_valid": int(volume.loc[indices].count()),
                         "vol_z20_median": volume.loc[indices].median()})
    return pd.DataFrame(rows)


def ts_listing_summary(raw, selected):
    main_ts = selected.loc[selected["prefix"].eq("TS")]
    first = main_ts["TradingDate"].min()
    early = main_ts.loc[main_ts["TradingDate"].lt("2019-07-01")]
    expected = set(raw.loc[raw["TradingDate"].between(first, "2019-06-30"), "TradingDate"])
    missing = sorted(expected.difference(early["TradingDate"]))
    absolute = early["ret1"].abs()
    return {"first_source_date": first, "review_end": "2019-06-30", "exchange_dates": len(expected),
            "flagged_ts_dates": len(early), "missing_dates": missing,
            "price_sources": dict(Counter(early["price_source"])),
            "abs_daily_log_return_max": float(absolute.max()),
            "abs_daily_log_return_q99": float(absolute.quantile(0.99))}


def prepare():
    DATA.mkdir(exist_ok=True)
    source = FINTECH / "build_fintech_features.py"
    raw_path = Path(source_constant(source, "TFUT_ZIP"))
    legacy_columns = source_constant(FINTECH / "run_fintech_experiments.py", "TFUT_COLS")
    if list(FUTURES15) != legacy_columns:
        raise ValueError("Mismatch in the original fifteen-column futures specification")
    if sha256(OFFICIAL_PANEL) != REVISION_POLICY["input_sha256"]["official"]:
        raise ValueError("Official panel differs from the prior pinned version")

    official = ordered(pd.read_csv(OFFICIAL_PANEL, float_precision="round_trip"), "official news sample")
    official_calendar = ordered(pd.read_csv(REVISION / "data" / "rolling_calendar.csv"), "registered calendar")
    if not official["trade_date"].equals(official_calendar["trade_date"]):
        raise ValueError("News panel dates differ from the registered forecast calendar")
    sru = POLICY["sru"]
    official["sru_1y"] = official["yield_1y_change_1"].rolling(
        sru["lookback_days"], min_periods=1
    ).std(ddof=sru["ddof"])

    d0 = int(official["trade_date"].searchsorted(POLICY["development_start"]))
    d1 = int(official["trade_date"].searchsorted(POLICY["evaluation_start"]))
    if d1 - d0 != POLICY["expected_development_days"]:
        raise ValueError("Wrong count in the development window")
    official = official.iloc[d0 - POLICY["window"]:].reset_index(drop=True)
    dates = official["trade_date"]
    raw = read_futures(raw_path)
    selected = main_contracts(raw)
    futures = aligned_futures(selected, dates)
    panel = official.merge(futures, on="trade_date", validate="one_to_one")
    date_columns = [
        "stock_history_date", "bond_curve_date", "bond_curve_prev_date",
        "bond_curve_fifth_prev_date", "tfut_source_date",
    ]
    for name in date_columns:
        if not panel[name].lt(panel["trade_date"]).all():
            raise ValueError(f"Missing or contemporaneous input source dates in {name}")
    for term in PREFIXES:
        for lag in ("one_day_start", "five_day_start"):
            if not panel[f"tfut_{term}_{lag}"].lt(panel["tfut_source_date"]).all():
                raise ValueError(f"Missing or invalid futures start date for {term} / {lag}")
    date_flags(panel)
    for new, column in zip(SPOT4, SPOT_CHANGE, strict=True):
        panel[new] = -panel[column]
    legacy_path = FINTECH / "data" / "tfut_features.csv"
    old, verified_prices = check_legacy_prices(panel, ordered(pd.read_csv(legacy_path), "legacy futures"))
    price_path = FINTECH / "data" / "structured_panel_2018_2026.csv"
    stock = ordered(pd.read_csv(price_path, usecols=["trade_date", "open", "close", "intraday_ret", "up"]),
                    "stock returns")
    stock = stock.set_index("trade_date").loc[dates].reset_index(drop=True)
    if not panel["up"].equals(stock["up"]) or not np.array_equal(panel["up"], stock["close"].gt(stock["open"])):
        raise ValueError("Mismatched index labels")
    if not np.allclose(stock["intraday_ret"], np.log(stock["close"] / stock["open"]), atol=1e-12, rtol=0):
        raise ValueError("Intraday return does not match raw prices")
    panel["intraday_ret"] = stock["intraday_ret"]
    names = sorted(set().union(*design().values()) - set(QUANTITY))
    if not np.isfinite(panel[names].to_numpy()).all():
        raise ValueError("Nonfinite price, stock or official news feature in effective dates")

    calendar = calendar_for(panel)
    oos = panel.loc[panel["trade_date"].ge(POLICY["evaluation_start"])].reset_index(drop=True)
    old_sru_path = REVISION / "predictions" / "phase2_struct_preds.csv"
    old_sru = pd.read_csv(old_sru_path, usecols=["trade_date", "sru_1y"])
    if not oos["trade_date"].equals(old_sru["trade_date"]) or not np.allclose(
        oos["sru_1y"], old_sru["sru_1y"], atol=1e-12, rtol=0
    ):
        raise ValueError("Recomputed SRU differs from the original design")
    main = panel.loc[panel["trade_date"].ge(POLICY["main_start"])]
    counts = {key: int(main[key].sum()) for key in ["same_latest", "same_one_day", "same_both_windows"]}
    if counts["same_latest"] != POLICY["expected_matched_latest_days"]:
        raise ValueError(f"Latest source date verification changed: {counts}")
    if counts["same_both_windows"] != POLICY["expected_matched_both_windows_days"]:
        raise ValueError(f"Lookback window verification changed: {counts}")
    mismatch = main.loc[~main["same_latest"], ["trade_date", "bond_curve_date", "tfut_source_date"]]
    if not ((mismatch["bond_curve_date"] > mismatch["tfut_source_date"]).all()
            and (pd.to_datetime(mismatch["bond_curve_date"]).dt.dayofweek >= 5).all()):
        raise ValueError("Observed mismatch is not the previously audited weekend pattern")

    horizons = [f"tfut_{term}_{lag}" for term in PREFIXES for lag in ("one_day_start", "five_day_start")]
    used_sources = selected.loc[selected["TradingDate"].isin(panel["tfut_source_date"])]
    bad_prices = used_sources["price_source"].eq("missing")
    if bad_prices.any():
        raise ValueError("A price used by the model would require a zero fill")
    ts_initial = used_sources.loc[(used_sources["prefix"] == "TS")
                                  & used_sources["TradingDate"].lt("2019-07-01")]
    input_hashes = {str(path): sha256(path) for path in [
        OFFICIAL_PANEL, legacy_path, price_path, raw_path, old_sru_path, POLICY_PATH,
        REVISION / "data" / "rolling_calendar.csv",
    ]}
    summary = {
        "panel_dates": [dates.iloc[0], dates.iloc[-1]], "panel_rows": len(panel),
        "development_dates": [dates.iloc[POLICY["window"]], dates.iloc[POLICY["window"] + d1 - d0 - 1]],
        "development_rows": d1 - d0,
        "evaluation_rows": len(calendar), "early_oos_rows": len(calendar) - len(main),
        "main_rows": len(main), "rolling_batches": int(calendar["batch"].max()),
        "first_fit": calendar.iloc[0][["fit_start", "fit_end"]].to_dict(),
        "matching_source_counts": counts, "mismatched_latest_rows": len(mismatch),
        "main_volume_missing_by_column": main[list(QUANTITY)].isna().sum().to_dict(),
        "effective_panel_quantity_missing_by_column": panel[list(QUANTITY)].isna().sum().to_dict(),
        "used_futures_price_sources": dict(Counter(used_sources["price_source"])),
        "ts_early_price_sources": dict(Counter(ts_initial["price_source"])),
        "ts_listing_summary": ts_listing_summary(raw, selected),
        "ts_early_actual_zero_close_returns": int(
            ((ts_initial["price_source"] == "close") & ts_initial["ret1"].eq(0)).sum()
        ),
        "futures_prices_reproduced": verified_prices, "news_feature_count": len(NEWS),
        "news_audit": iso_cutoff_audit(), "synthetic_price_fills": 0, "input_sha256": input_hashes,
    }

    write_csv(PANEL, panel.drop(columns=[name for name in panel if name.startswith("lag_yield_")]))
    write_csv(CALENDAR, calendar)
    write_csv(DATA / "source_dates.csv", panel[["trade_date", *date_columns, *horizons,
                                               "same_latest", "same_one_day", "same_both_windows"]])
    write_csv(DATA / "latest_date_mismatches.csv", mismatch)
    write_csv(DATA / "futures_source_audit.csv", used_sources.drop(columns=["MainSign"]))
    write_csv(DATA / "roll_summary_main.csv", roll_summary(main, old))
    summary["common_panel_sha256"] = sha256(PANEL)
    summary["forecast_calendar_sha256"] = sha256(CALENDAR)
    write_json(DATA / "audit.json", summary)
    write_json(DATA / "feature_design.json", design())
    print(f"Prepared {len(panel)} rows and {len(calendar)} forecast dates in {summary['rolling_batches']} batches.", flush=True)
    print(f"Main period: {len(main)} days; matched futures and spot dates: {counts}.", flush=True)


if __name__ == "__main__":
    prepare()
