"""Run and summarize controlled post-opening TabPFN-v2 and Logit feature ablations on the 368-day primary window.

Usage:
  Full run (runs TabPFN-v2/Logit if CSVs are missing, then summarizes):
    python -B run_ablation_tabpfn.py
  Recompute summary from saved TabPFN-v2 daily predictions (computes Logit B_fut11_novol if missing, no PyTorch):
    python -B run_ablation_tabpfn.py --summarize-only

Outputs under results/tabpfn_ablation/:
  - B_spot10_nolevel.csv
  - B_fut11_novol.csv
  - logit_B_fut11_novol.csv
  - ablation_summary.json
"""

import argparse
import sys
import time

import numpy as np
import pandas as pd

from common import DATA, POLICY, RESULTS, REVISION, design, write_csv, write_json
from run_predictions import load_panel
from summarize_results import draw_blocks, paired_interval, probability_scores, read_predictions

sys.path.insert(0, str(REVISION))
from diagnostics import murphy

SPOT_LEVELS = {"yield_1y", "yield_3y", "yield_5y", "yield_7y", "yield_10y"}
FUT_VOL_OI = {"tfut_T_oi_chg1", "tfut_T_vol_z20", "tfut_TF_oi_chg1", "tfut_TF_vol_z20"}


def compute_predictions(panel, calendar, keys, out_dir):
    from run_predictions import fitted_model, make_prediction, output_frame, verify_probabilities

    designs = design()
    ablation_specs = {
        "B_spot10_nolevel": [c for c in designs["B_spot15"] if c not in SPOT_LEVELS],
        "B_fut11_novol": [c for c in designs["B_fut15"] if c not in FUT_VOL_OI],
    }
    assert len(designs["B_spot15"]) - len(ablation_specs["B_spot10_nolevel"]) == 5
    assert len(designs["B_fut15"]) - len(ablation_specs["B_fut11_novol"]) == 4

    main_start_date = POLICY["main_start"]
    main_batches = sorted(calendar.loc[calendar["trade_date"] >= main_start_date, "batch"].unique())
    eval_cal = calendar[calendar["batch"].isin(main_batches)].reset_index(drop=True)

    factory = None
    outcomes = panel["up"].to_numpy()
    fit_count = POLICY["window"]

    for name, cols in ablation_specs.items():
        csv_path = out_dir / f"{name}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path, float_precision="round_trip")
            if len(df) == len(eval_cal) and df["trade_date"].equals(eval_cal["trade_date"]):
                print(f"{name}: verified existing {len(df)} rows", flush=True)
                continue

        if factory is None:
            factory = fitted_model("tabpfn")
        arrays = panel[cols]
        pieces = []
        t0 = time.monotonic()
        for idx, (batch, dates) in enumerate(eval_cal.groupby("batch", sort=False), 1):
            b0 = time.monotonic()
            start = keys[dates["trade_date"].iat[0]]
            fit = slice(start - fit_count, start)
            eval_rows = slice(start, start + len(dates))
            values, _ = make_prediction(
                "tabpfn", factory, cols, arrays.iloc[fit], arrays.iloc[eval_rows], outcomes[fit], False
            )
            verify_probabilities(values, len(dates))
            pieces.append(output_frame(dates, values))
            print(
                f"{name:18s} batch {batch:02d} ({idx:02d}/{len(main_batches)}) "
                f"to {dates['trade_date'].iat[-1]} in {time.monotonic() - b0:.1f}s",
                flush=True,
            )
        write_csv(csv_path, pd.concat(pieces, ignore_index=True))
        print(f"{name} finished in {time.monotonic() - t0:.1f}s", flush=True)


def ensure_logit_fut11(panel, calendar, keys, out_dir):
    from run_predictions import make_prediction, output_frame, verify_probabilities

    csv_path = out_dir / "logit_B_fut11_novol.csv"
    main_start_date = POLICY["main_start"]
    main_batches = sorted(calendar.loc[calendar["trade_date"] >= main_start_date, "batch"].unique())
    eval_cal = calendar[calendar["batch"].isin(main_batches)].reset_index(drop=True)
    if csv_path.exists():
        df = pd.read_csv(csv_path, float_precision="round_trip")
        if len(df) == len(eval_cal) and df["trade_date"].equals(eval_cal["trade_date"]):
            return df
    cols = [c for c in design()["B_fut15"] if c not in FUT_VOL_OI]
    arrays = panel[cols]
    outcomes = panel["up"].to_numpy()
    fit_count = POLICY["window"]
    pieces = []
    for _, dates in eval_cal.groupby("batch", sort=False):
        start = keys[dates["trade_date"].iat[0]]
        fit = slice(start - fit_count, start)
        eval_rows = slice(start, start + len(dates))
        values, _ = make_prediction(
            "logit", None, cols, arrays.iloc[fit], arrays.iloc[eval_rows], outcomes[fit], False
        )
        verify_probabilities(values, len(dates))
        pieces.append(output_frame(dates, values))
    df = pd.concat(pieces, ignore_index=True)
    write_csv(csv_path, df)
    return df


def summarize_ablation(panel, calendar, keys, out_dir):
    data = panel.set_index("trade_date").loc[calendar["trade_date"]].reset_index()
    all_pred = read_predictions(calendar)
    y = data["up"].to_numpy()
    main_start_date = POLICY["main_start"]
    main_start = int(data["trade_date"].searchsorted(main_start_date))
    sl = slice(main_start, len(data))
    sl_early = slice(0, main_start)
    main_dates = data["trade_date"].iloc[sl].reset_index(drop=True)
    obs = y[sl]
    obs_early = y[sl_early]

    draws = {b: draw_blocks(len(obs), b) for b in (10, 20, 40)}
    draws_early = draw_blocks(len(obs_early), 20)

    # 1. Rolling 1,000-day historical up-frequency benchmark (same batch schedule)
    fit_count = POLICY["window"]
    outcomes = panel["up"].to_numpy()
    hist_probs_all = np.empty(len(calendar))
    for _, dates in calendar.groupby("batch", sort=False):
        start = keys[dates["trade_date"].iat[0]]
        hist_probs_all[dates.index.to_numpy()] = float(outcomes[start - fit_count : start].mean())

    # 2. Load primary-window predictions
    p = {
        "hist_freq": hist_probs_all[sl],
        "B0": all_pred["tabpfn"]["B0"][sl],
        "B_spot15": all_pred["tabpfn"]["B_spot15"][sl],
        "B_fut15": all_pred["tabpfn"]["B_fut15"][sl],
        "B_spot4": all_pred["tabpfn"]["B_spot4"][sl],
        "B_fut4": all_pred["tabpfn"]["B_fut4"][sl],
        "B_fut4q": all_pred["tabpfn"]["B_fut4q"][sl],
    }
    for name in ("B_spot10_nolevel", "B_fut11_novol"):
        df = pd.read_csv(out_dir / f"{name}.csv", float_precision="round_trip")
        sub = df[df["trade_date"] >= main_start_date].reset_index(drop=True)
        if not sub["trade_date"].equals(main_dates):
            raise ValueError(f"Date alignment mismatch in {name}")
        p[name] = sub["probability"].to_numpy()

    loss = {k: (v - obs) ** 2 for k, v in p.items()}

    # Logit four-cell volume ablation (C = 0.01)
    logit_fut11_df = ensure_logit_fut11(panel, calendar, keys, out_dir)
    logit_fut11_sub = logit_fut11_df[logit_fut11_df["trade_date"] >= main_start_date].reset_index(drop=True)
    if not logit_fut11_sub["trade_date"].equals(main_dates):
        raise ValueError("Date alignment mismatch in logit_B_fut11_novol")
    loss_logit = {
        g: (all_pred["logit"][g][sl] - obs) ** 2 for g in ("B_spot15", "B_fut15", "B_fut4", "B_fut4q")
    }
    loss_logit["B_fut11_novol"] = (logit_fut11_sub["probability"].to_numpy() - obs) ** 2

    # 3. Non-overlapping early 241-day window (2023-07 to 2024-06)
    loss_early = {g: (all_pred["tabpfn"][g][sl_early] - obs_early) ** 2
                  for g in ("B_spot15", "B_fut15", "B_spot4", "B_fut4")}
    early_241 = {
        "n": int(len(obs_early)),
        "first_date": str(data["trade_date"].iloc[0]),
        "last_date": str(data["trade_date"].iloc[main_start - 1]),
        "full_B_spot_minus_fut": paired_interval(loss_early["B_spot15"] - loss_early["B_fut15"], draws_early),
        "price_B_spot_minus_fut": paired_interval(loss_early["B_spot4"] - loss_early["B_fut4"], draws_early),
    }

    # 4. Roll-switch mask in main 368d (T or TF roll == True)
    fa = pd.read_csv(DATA / "futures_source_audit.csv")
    sd = pd.read_csv(DATA / "source_dates.csv").set_index("trade_date").loc[main_dates].reset_index()
    roll_src = set(fa.loc[fa["prefix"].isin(["T", "TF"]) & (fa["roll"] == True), "TradingDate"])
    is_roll = sd["tfut_source_date"].isin(roll_src).to_numpy()
    not_roll = ~is_roll

    # 5. Risk trigger overlap & leave-one-trigger-day-out sensitivity
    rt = pd.read_csv(RESULTS / "tabpfn" / "risk_trigger_days.csv")
    t_b0 = rt["trigger_rolling_target_10pct_B0"].to_numpy(dtype=bool)
    t_sp = rt["trigger_rolling_target_10pct_B_spot15"].to_numpy(dtype=bool)
    ret_bp = 10000.0 * rt["intraday_log_return"].to_numpy(dtype=float)
    overlap_n = int((t_b0 & t_sp).sum())
    union_idx = np.flatnonzero(t_b0 | t_sp)
    loo_diffs = []
    for idx in union_idx:
        m0 = t_b0.copy()
        m1 = t_sp.copy()
        m0[idx] = False
        m1[idx] = False
        loo_diffs.append(float(ret_bp[m0].std(ddof=1) - ret_bp[m1].std(ddof=1)))
    risk_diag = {
        "rolling_b0_days": int(t_b0.sum()),
        "rolling_spot15_days": int(t_sp.sum()),
        "rolling_overlap_days": overlap_n,
        "rolling_loo_min_bp": float(min(loo_diffs)),
        "rolling_loo_max_bp": float(max(loo_diffs)),
    }

    # Key daily loss-difference arrays
    z_spot10_vs_spot15 = loss["B_spot15"] - loss["B_spot10_nolevel"]
    z_vol_full = loss["B_fut11_novol"] - loss["B_fut15"]
    z_vol_price = loss["B_fut4"] - loss["B_fut4q"]
    z_vol_diff = z_vol_full - z_vol_price
    z_logit_vol_price = loss_logit["B_fut4"] - loss_logit["B_fut4q"]
    z_logit_vol_full = loss_logit["B_fut11_novol"] - loss_logit["B_fut15"]
    z_logit_vol_diff = z_logit_vol_full - z_logit_vol_price
    z_hist_vs_B0 = loss["hist_freq"] - loss["B0"]

    summary = {
        "n_primary": int(len(obs)),
        "n_non_roll_switch": int(not_roll.sum()),
        "n_roll_switch": int(is_roll.sum()),
        "scores": {k: probability_scores(obs, v) for k, v in p.items()},
        "murphy": {k: murphy(obs, v) for k, v in p.items() if k != "hist_freq"},
        "contrasts": {
            "B0_vs_hist_freq": paired_interval(z_hist_vs_B0, draws[20]),
            "spot10_vs_B0": paired_interval(loss["B0"] - loss["B_spot10_nolevel"], draws[20]),
            "spot10_vs_spot15": paired_interval(z_spot10_vs_spot15, draws[20]),
            "spot10_minus_fut15": paired_interval(loss["B_spot10_nolevel"] - loss["B_fut15"], draws[20]),
            "fut11_vs_B0": paired_interval(loss["B0"] - loss["B_fut11_novol"], draws[20]),
            "fut15_vs_fut11_vol_in_full": paired_interval(z_vol_full, draws[20]),
            "vol_diff_full_minus_price": paired_interval(z_vol_diff, draws[20]),
            "spot15_minus_fut11": paired_interval(loss["B_spot15"] - loss["B_fut11_novol"], draws[20]),
            "spot10_minus_fut11": paired_interval(loss["B_spot10_nolevel"] - loss["B_fut11_novol"], draws[20]),
            "tabpfn_minus_logit_full_direct": paired_interval(
                (loss["B_spot15"] - loss["B_fut15"]) - (loss_logit["B_spot15"] - loss_logit["B_fut15"]),
                draws[20],
            ),
            "full_minus_price_direct": paired_interval(
                (loss["B_spot15"] - loss["B_fut15"]) - (loss["B_spot4"] - loss["B_fut4"]),
                draws[20],
            ),
            "fut4q_to_fut15_gain": paired_interval(loss["B_fut4q"] - loss["B_fut15"], draws[20]),
            "spot10_drift_vs_B0": paired_interval(p["B_spot10_nolevel"] - p["B0"], draws[20]),
            "fut11_drift_vs_B0": paired_interval(p["B_fut11_novol"] - p["B0"], draws[20]),
        },
        "block_sensitivity": {
            str(b): {
                "spot10_vs_spot15": paired_interval(z_spot10_vs_spot15, draws[b]),
                "fut15_vs_fut11_vol_in_full": paired_interval(z_vol_full, draws[b]),
                "vol_diff_full_minus_price": paired_interval(z_vol_diff, draws[b]),
            }
            for b in (10, 20, 40)
        },
        "non_roll_switch_sensitivity": {
            "n": int(not_roll.sum()),
            "fut15_vs_fut11_vol_in_full": paired_interval(z_vol_full, draws[20], not_roll),
            "vol_diff_full_minus_price": paired_interval(z_vol_diff, draws[20], not_roll),
            "price_B_volume_increment": paired_interval(z_vol_price, draws[20], not_roll),
        },
        "early_241_nonoverlap": early_241,
        "risk_trigger_diagnostics": risk_diag,
        "logit_vol_ablation": {
            "tabpfn_price_vol_gain": paired_interval(z_vol_price, draws[20]),
            "tabpfn_full_vol_gain": paired_interval(z_vol_full, draws[20]),
            "tabpfn_vol_spec_diff": paired_interval(z_vol_diff, draws[20]),
            "logit_price_vol_gain": paired_interval(z_logit_vol_price, draws[20]),
            "logit_full_vol_gain": paired_interval(z_logit_vol_full, draws[20]),
            "logit_vol_spec_diff": paired_interval(z_logit_vol_diff, draws[20]),
            "tabpfn_minus_logit_vol_spec_diff": paired_interval(z_vol_diff - z_logit_vol_diff, draws[20]),
        },
    }
    write_json(out_dir / "ablation_summary.json", summary)
    lv = summary["logit_vol_ablation"]
    print(f"logit_vol: price={lv['logit_price_vol_gain']['estimate']:+.6f}, full={lv['logit_full_vol_gain']['estimate']:+.6f}, "
          f"diff={lv['logit_vol_spec_diff']['estimate']:+.6f} [{lv['logit_vol_spec_diff']['ci_low']:+.6f}, {lv['logit_vol_spec_diff']['ci_high']:+.6f}] | "
          f"TabPFN-Logit={lv['tabpfn_minus_logit_vol_spec_diff']['estimate']:+.6f} "
          f"[{lv['tabpfn_minus_logit_vol_spec_diff']['ci_low']:+.6f}, {lv['tabpfn_minus_logit_vol_spec_diff']['ci_high']:+.6f}]",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize-only", action="store_true",
                        help="Skip TabPFN-v2 inference and rebuild ablation_summary.json from saved CSVs.")
    args = parser.parse_args()
    out_dir = RESULTS / "tabpfn_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    panel, calendar, keys = load_panel()
    if not args.summarize_only:
        compute_predictions(panel, calendar, keys, out_dir)
    summarize_ablation(panel, calendar, keys, out_dir)


if __name__ == "__main__":
    main()
