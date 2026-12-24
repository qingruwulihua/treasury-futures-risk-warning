"""Run the frozen CSI 300 / ChinaBond expanding-window forecasting experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm


HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_panel(root: Path, config: dict) -> tuple[pd.DataFrame, dict]:
    settings = config["data"]
    calendar = config["calendar"]
    stock_file = root / settings["stock"]
    curve_file = root / settings["curve"]
    stock = pd.read_csv(
        stock_file, usecols=["Indexcd", "Trddt", "Opnindex", "Clsindex"], dtype={"Indexcd": str}
    )
    stock = stock.loc[stock["Indexcd"].eq(settings["index_code"])].rename(
        columns={"Trddt": "forecast_date", "Opnindex": "open", "Clsindex": "close"}
    )
    stock["forecast_date"] = pd.to_datetime(stock["forecast_date"], format="%Y-%m-%d")
    stock = stock.loc[
        stock["forecast_date"].between(calendar["training_start"], calendar["sample_end"])
    ].sort_values("forecast_date", ignore_index=True)
    if not len(stock) or stock["forecast_date"].duplicated().any():
        raise ValueError("Expected one index record per stock trading date.")
    prices = stock[["open", "close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Missing or nonpositive stock index prices.")

    short = settings["short_years"]
    long = settings["long_years"]
    curve = pd.read_csv(curve_file, usecols=["Trddt", "Cvtype", "Yeartomatu", "Yield"],
                        dtype={"Cvtype": str})
    curve = curve.loc[curve["Cvtype"].eq(settings["curve_type"]) & curve["Yeartomatu"].isin([short, long])]
    curve["Trddt"] = pd.to_datetime(curve["Trddt"], format="%Y-%m-%d")
    curve = curve.loc[curve["Trddt"].le(calendar["sample_end"])]
    curve = curve.pivot(index="Trddt", columns="Yeartomatu", values="Yield")
    curve = curve.rename(columns={short: "yield_short_bp", long: "yield_long_bp"})
    curve = curve[["yield_short_bp", "yield_long_bp"]].dropna().mul(100)
    if not len(curve) or not np.isfinite(curve.to_numpy()).all():
        raise ValueError("Expected finite, paired short and long maturity yields.")

    panel = pd.merge_asof(
        stock.drop(columns="Indexcd"),
        curve.rename_axis("curve_date").reset_index().sort_values("curve_date"),
        left_on="forecast_date",
        right_on="curve_date",
        direction="backward",
    )
    features = config["features"]
    daily_stock_return = panel["close"].pct_change()
    daily_yield_change = panel["yield_long_bp"].diff()
    correlation_sessions = features["correlation_sessions"]
    correlation = daily_stock_return.rolling(correlation_sessions).corr(daily_yield_change)
    rate_change = panel["yield_long_bp"].diff(features["rate_change_sessions"])

    realized_features = pd.DataFrame({
        "stock_return": panel["close"].pct_change(features["stock_return_sessions"]),
        "stock_volatility": daily_stock_return.rolling(features["stock_volatility_sessions"]).std(),
        "rate_change_bp": rate_change,
        "slope_bp": panel["yield_long_bp"] - panel["yield_short_bp"],
        "correlation": correlation,
        "interaction_bp": correlation * rate_change,
    })
    panel[realized_features.columns] = realized_features.shift(1)
    panel["stock_known_through"] = panel["forecast_date"].shift(1)
    panel["curve_known_through"] = panel["curve_date"].shift(1)
    panel["stock_session"] = np.arange(len(panel))

    audit = {
        "stock_csv": settings["stock"],
        "stock_sha256": sha256(stock_file),
        "stock_rows": len(stock),
        "stock_start": str(stock["forecast_date"].min().date()),
        "stock_end": str(stock["forecast_date"].max().date()),
        "curve_csv": settings["curve"],
        "curve_sha256": sha256(curve_file),
        "curve_complete_dates": len(curve),
        "curve_start": str(curve.index.min().date()),
        "curve_end": str(curve.index.max().date()),
        "stock_days_with_curve_same_date": int(panel["forecast_date"].eq(panel["curve_date"]).sum()),
        "stock_days_with_older_curve": int(panel["curve_date"].lt(panel["forecast_date"]).sum()),
        "stock_days_with_no_curve": int(panel["curve_date"].isna().sum()),
        "software": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
        },
    }
    return panel, audit


def predict(panel: pd.DataFrame, horizon: int, config: dict) -> pd.DataFrame:
    model_columns = config["models"]
    columns = list(dict.fromkeys(name for model in model_columns.values() for name in model))
    column_ids = {name: i for i, name in enumerate(columns)}
    selected = {
        model: [column_ids[name] for name in inputs] for model, inputs in model_columns.items()
    }
    exploration_start = config["calendar"]["exploration_start"]
    anchor = int(panel.loc[panel["forecast_date"].ge(exploration_start), "stock_session"].iloc[0])
    grid = (panel["stock_session"] - anchor) % horizon == 0
    sample = panel.assign(
        target_end=panel["forecast_date"].shift(-horizon),
        actual_return=panel["open"].shift(-horizon) / panel["open"] - 1,
    ).loc[grid].dropna(subset=[*columns, "target_end"]).reset_index(drop=True)
    if not (
        sample["curve_known_through"].le(sample["stock_known_through"])
        & sample["stock_known_through"].lt(sample["forecast_date"])
        & sample["forecast_date"].lt(sample["target_end"])
    ).all():
        raise ValueError("A feature or target has an inconsistent source date.")

    dates = sample["forecast_date"].to_numpy(dtype="datetime64[ns]")
    ends = sample["target_end"].to_numpy(dtype="datetime64[ns]")
    values = sample[columns].to_numpy(dtype=float)
    targets = sample["actual_return"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite forecasting input.")
    quantiles = config["features"]["state_quantiles"]
    rho_id = column_ids["correlation"]
    rate_id = column_ids["rate_change_bp"]
    product_id = column_ids["interaction_bp"]
    metadata = [
        "forecast_date", "target_end", "stock_known_through", "curve_known_through",
        "stock_session", "actual_return",
    ]
    rows = []
    for i in np.flatnonzero(sample["forecast_date"].ge(exploration_start)):
        # At the pre-open cutoff the open at i has not occurred.
        n = int(np.searchsorted(ends, dates[i], side="left"))
        if n <= len(columns) or not ends[n - 1] < dates[i]:
            raise ValueError("Insufficient fully realized training labels.")
        x_train, y_train = values[:n], targets[:n]
        center = x_train.mean(axis=0)
        scale = x_train.std(axis=0)
        if not (scale > 0).all():
            raise ValueError(f"Constant ex-ante predictor at {dates[i]}.")
        z_train = (x_train - center) / scale
        z_now = (values[i] - center) / scale
        row = sample.loc[i, metadata].to_dict()
        row["training_n"] = n
        row["training_first_origin"] = sample.at[0, "forecast_date"]
        row["training_last_origin"] = sample.at[n - 1, "forecast_date"]
        row["training_last_target_end"] = sample.at[n - 1, "target_end"]
        row["forecast_mean"] = float(y_train.mean())
        row["origin_correlation"] = values[i, rho_id]

        for model, ids in selected.items():
            if not ids:
                continue
            design = np.column_stack((np.ones(n), z_train[:, ids]))
            beta, _, rank, _ = np.linalg.lstsq(design, y_train, rcond=None)
            if rank != design.shape[1]:
                raise ValueError(f"Rank-deficient {model} design at {dates[i]}.")
            row[f"forecast_{model}"] = float(beta[0] + z_now[ids] @ beta[1:])
            if model == "interaction":
                slopes = dict(zip(ids, beta[1:] / scale[ids], strict=True))
                for q, rho in zip(quantiles, np.quantile(x_train[:, rho_id], quantiles), strict=True):
                    suffix = f"q{round(100 * q)}"
                    row[f"training_rho_{suffix}"] = rho
                    row[f"return_bp_per_10bp_yield_{suffix}"] = (
                        100_000 * (slopes[rate_id] + rho * slopes[product_id])
                    )
        rows.append(row)

    forecasts = pd.DataFrame(rows)
    if not len(forecasts) or not forecasts["stock_session"].diff().dropna().eq(horizon).all():
        raise ValueError(f"Origin grid has an unintended gap at horizon {horizon}.")
    return forecasts


def period_rows(forecasts: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    calendar = config["calendar"]
    holdout_start = calendar["holdout_start"]
    holdout_break = calendar["holdout_subperiod_break"]
    holdout = forecasts.loc[forecasts["forecast_date"].ge(holdout_start)]
    return {
        "all": forecasts,
        "exploration": forecasts.loc[forecasts["target_end"].lt(holdout_start)],
        "holdout": holdout,
        "holdout_2021_2022": holdout.loc[holdout["forecast_date"].lt(holdout_break)],
        "holdout_2023_2025": holdout.loc[holdout["forecast_date"].ge(holdout_break)],
    }


def point_estimates(rows: pd.DataFrame, base: str, candidate: str) -> dict:
    actual = rows["actual_return"].to_numpy()
    base_error = actual - rows[f"forecast_{base}"].to_numpy()
    candidate_error = actual - rows[f"forecast_{candidate}"].to_numpy()
    base_mse = float(np.mean(base_error ** 2))
    candidate_mse = float(np.mean(candidate_error ** 2))
    return {
        "n": len(rows), "base_mse": base_mse, "candidate_mse": candidate_mse,
        "rmse_base_bp": 10_000 * math.sqrt(base_mse),
        "rmse_candidate_bp": 10_000 * math.sqrt(candidate_mse),
        "mse_gain_bp2": 100_000_000 * (base_mse - candidate_mse),
        "r2_os": 1 - candidate_mse / base_mse,
    }


def block_indices(n: int, block_length: int, draws: int, seed: int) -> np.ndarray:
    if n < block_length:
        raise ValueError("The evaluation subset is shorter than its bootstrap block.")
    starts = np.random.default_rng(seed).integers(0, n, size=(draws, math.ceil(n / block_length)))
    offsets = np.arange(block_length)
    return ((starts[..., None] + offsets) % n).reshape(draws, -1)[:, :n]


def clark_west(adjusted_gain: np.ndarray, lag: int) -> tuple[float, float]:
    n = len(adjusted_gain)
    mean = adjusted_gain.mean()
    centered = adjusted_gain - mean
    long_run_variance = centered @ centered / n
    for k in range(1, lag + 1):
        covariance = centered[k:] @ centered[:-k] / n
        long_run_variance += 2 * (1 - k / (lag + 1)) * covariance
    if long_run_variance <= 0:
        return math.nan, math.nan
    statistic = mean / math.sqrt(long_run_variance / n)
    return float(statistic), float(norm.sf(statistic))


def inference(rows: pd.DataFrame, base: str, candidate: str, indices: np.ndarray,
              block_length: int, confidence: float) -> dict:
    actual = rows["actual_return"].to_numpy()
    base_prediction = rows[f"forecast_{base}"].to_numpy()
    candidate_prediction = rows[f"forecast_{candidate}"].to_numpy()
    base_loss = (actual - base_prediction) ** 2
    candidate_loss = (actual - candidate_prediction) ** 2
    boot_base = base_loss[indices].mean(axis=1)
    boot_candidate = candidate_loss[indices].mean(axis=1)
    alpha = (1 - confidence) / 2
    r2_ci = np.quantile(1 - boot_candidate / boot_base, [alpha, 1 - alpha])
    gain_ci = np.quantile(100_000_000 * (boot_base - boot_candidate), [alpha, 1 - alpha])
    adjusted_gain = base_loss - candidate_loss + (base_prediction - candidate_prediction) ** 2
    cw_stat, cw_p = clark_west(adjusted_gain, block_length - 1)
    return {
        "block_length": block_length, "draws": len(indices),
        "r2_ci_low": r2_ci[0], "r2_ci_high": r2_ci[1],
        "gain_ci_low_bp2": gain_ci[0], "gain_ci_high_bp2": gain_ci[1],
        "cw_t": cw_stat, "cw_p_one_sided": cw_p, "cw_hac_lag": block_length - 1,
    }


def evaluate(forecasts: pd.DataFrame, horizon: int, config: dict) -> tuple[list, list, list]:
    settings = config["inference"]
    main_block = settings["block_lengths"][str(horizon)]
    main = config["primary"]["comparison"]
    comparisons = config["comparisons"]
    periods = period_rows(forecasts, config)
    metrics, sensitivity, by_year = [], [], []
    for period, rows in periods.items():
        pairs = comparisons | config["exploratory_comparisons"] if period == "exploration" else comparisons
        indices = block_indices(len(rows), main_block, settings["draws"], settings["seed"])
        for name, (base, candidate) in pairs.items():
            metrics.append({
                "horizon": horizon, "period": period, "comparison": name, "base": base,
                "candidate": candidate, "first_origin": rows["forecast_date"].iloc[0],
                "last_origin": rows["forecast_date"].iloc[-1],
                **point_estimates(rows, base, candidate),
                **inference(rows, base, candidate, indices, main_block, settings["confidence"]),
            })

    held_out = periods["holdout"]
    base, candidate = comparisons[main]
    for block in settings["sensitivity_block_lengths"][str(horizon)]:
        indices = block_indices(len(held_out), block, settings["draws"], settings["seed"])
        sensitivity.append({
            "horizon": horizon, "period": "holdout", "comparison": main,
            **point_estimates(held_out, base, candidate),
            **inference(held_out, base, candidate, indices, block, settings["confidence"]),
        })

    for year, rows in forecasts.groupby(forecasts["forecast_date"].dt.year):
        by_year.append({
            "horizon": horizon, "kind": "year", "year": year,
            **point_estimates(rows, base, candidate),
        })
    years = held_out["forecast_date"].dt.year
    for year in sorted(years.unique()):
        by_year.append({
            "horizon": horizon, "kind": "holdout_omit_year", "year": year,
            **point_estimates(held_out.loc[years.ne(year)], base, candidate),
        })
    return metrics, sensitivity, by_year


def run(data_root: Path, protocol: Path, output: Path) -> None:
    config = json.loads(protocol.read_text(encoding="utf-8"))
    panel, audit = load_panel(data_root, config)
    all_metrics, all_sensitivity, all_by_year, predictions, states = [], [], [], {}, []
    audit["protocol_sha256"] = sha256(protocol)
    audit["horizons"] = {}
    for horizon in config["horizons"]:
        frame = predict(panel, horizon, config)
        predictions[horizon] = frame
        metrics, sensitivity, by_year = evaluate(frame, horizon, config)
        all_metrics.extend(metrics)
        all_sensitivity.extend(sensitivity)
        all_by_year.extend(by_year)
        periods = period_rows(frame, config)
        audit["horizons"][str(horizon)] = {
            "first_forecast": str(frame["forecast_date"].iloc[0].date()),
            "last_forecast": str(frame["forecast_date"].iloc[-1].date()),
            "last_target_end": str(frame["target_end"].iloc[-1].date()),
            "first_training_n": int(frame["training_n"].iloc[0]),
            "last_training_n": int(frame["training_n"].iloc[-1]),
            "all_training_ends_strictly_before_forecast": bool(
                frame["training_last_target_end"].lt(frame["forecast_date"]).all()
            ),
            "partition_boundary_crossings": len(frame) - len(periods["exploration"]) - len(periods["holdout"]),
        }
        for period, rows in periods.items():
            states.append({
                "horizon": horizon, "period": period, "n": len(rows),
                **rows.filter(regex=r"^(training_rho|return_bp_per_10bp_yield)").median().to_dict(),
            })

    main = config["primary"]
    relevant = {
        row["period"]: row for row in all_metrics
        if row["horizon"] == main["horizon"] and row["comparison"] == main["comparison"]
    }
    exploration = float(relevant["exploration"]["r2_os"])
    holdout = relevant[main["period"]]
    minimum_loo = float(min(
        row["r2_os"] for row in all_by_year
        if row["horizon"] == main["horizon"] and row["kind"] == "holdout_omit_year"
    ))
    decision = {
        "horizon": main["horizon"], "period": main["period"], "comparison": main["comparison"],
        "exploration_r2_os": exploration, "holdout_r2_os": float(holdout["r2_os"]),
        "holdout_r2_ci": [float(holdout["r2_ci_low"]), float(holdout["r2_ci_high"])],
        "minimum_holdout_omit_year_r2_os": minimum_loo,
        "passes_advance_rule": bool(exploration > 0 and holdout["r2_os"] > 0
                                    and holdout["r2_ci_low"] > 0 and minimum_loo > 0),
    }

    output.mkdir(parents=True, exist_ok=True)
    tables = {
        **{f"predictions_{horizon}d": frame for horizon, frame in predictions.items()},
        "metrics": pd.DataFrame(all_metrics),
        "block_sensitivity": pd.DataFrame(all_sensitivity),
        "yearly_and_leave_one_out": pd.DataFrame(all_by_year),
        "state_slopes": pd.DataFrame(states),
    }
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False, date_format="%Y-%m-%d", float_format="%.15g")
    for name, payload in [("data_audit", audit), ("decision", decision)]:
        (output / f"{name}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(decision, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=HERE.parent)
    parser.add_argument("--protocol", type=Path, default=HERE / "protocol.json")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    arguments = parser.parse_args()
    run(arguments.data_root, arguments.protocol, arguments.out)
