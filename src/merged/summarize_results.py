"""Build paired estimates, date sensitivities and chapter 6 diagnostics from saved forecasts."""

import math
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import GROUPS, MODEL_NAMES, POLICY, RESULTS, REVISION, write_csv, write_json
from run_predictions import checked_existing, load_panel

sys.path.insert(0, str(REVISION))
from diagnostics import BINS, calibrate, cpa, load_panel as old_instruments, murphy
from phase1_stat_tests import brier_grow_evalues, logscore_grow_evalues

A_GROUPS = ("A0", "A_spot15", "A_fut15", "B0", "B_spot15", "B_fut15")
B_GROUPS = ("A0", "A_spot4", "A_fut4", "B0", "B_spot4", "B_fut4", "B_fut4q")


def draw_blocks(length, block):
    rng = np.random.default_rng(POLICY["seed"])
    starts = rng.integers(0, length - block + 1,
                          (POLICY["bootstrap"]["reps"], math.ceil(length / block)))
    return (starts[:, :, None] + np.arange(block)).reshape(len(starts), -1)[:, :length]


def basic_interval(estimate, samples):
    if not len(samples):
        return {"estimate": float(estimate), "ci_low": None, "ci_high": None, "valid_draws": 0}
    low, high = np.quantile(samples, (0.025, 0.975))
    return {"estimate": float(estimate), "ci_low": float(2 * estimate - high),
            "ci_high": float(2 * estimate - low), "valid_draws": len(samples)}


def paired_interval(values, draws, active=None):
    if active is None:
        return basic_interval(values.mean(), values[draws].mean(axis=1))
    masks = active[draws]
    count = masks.sum(axis=1)
    keep = count > 0
    samples = np.sum(np.where(masks, values[draws], 0.0), axis=1)[keep] / count[keep]
    return basic_interval(values[active].mean(), samples)


def read_predictions(calendar):
    available = {}
    for model in MODEL_NAMES:
        expected = RESULTS / model
        available[model] = {
            group: checked_existing(expected / f"{group}.csv", calendar)["probability"].to_numpy()
            for group in GROUPS if (expected / f"{group}.csv").exists()
        }
        if any(len(p) != len(calendar) for p in available[model].values()):
            raise ValueError(f"Partial forecast sequence labeled complete: {model}")
    ensemble = set.intersection(*(set(groups) for groups in available.values()))
    available["ensemble"] = {g: np.mean([available[model][g] for model in MODEL_NAMES], axis=0)
                              for g in GROUPS if g in ensemble}
    return available


def contrasts(loss):
    result = {}
    for n, name in ((15, "full"), (4, "price")):
        for clock in ("A", "B"):
            spot, futures, base = f"{clock}_spot{n}", f"{clock}_fut{n}", f"{clock}0"
            if {base, spot} <= loss.keys():
                result[f"{name}_{clock}_spot_increment"] = loss[base] - loss[spot]
            if {base, futures} <= loss.keys():
                result[f"{name}_{clock}_fut_increment"] = loss[base] - loss[futures]
            if {spot, futures} <= loss.keys():
                diff = loss[spot] - loss[futures]
                if base in loss:
                    identity = (loss[base] - loss[futures]) - (loss[base] - loss[spot])
                    np.testing.assert_allclose(diff, identity, rtol=0, atol=1e-14)
                result[f"{name}_{clock}_spot_minus_fut"] = diff
        for source in ("spot", "fut"):
            pre, post = f"{name}_A_{source}_increment", f"{name}_B_{source}_increment"
            if {pre, post} <= result.keys():
                result[f"{name}_{source}_pre_minus_post"] = result[pre] - result[post]
    if {"B_fut4", "B_fut4q"} <= loss.keys():
        result["price_B_volume_increment"] = loss["B_fut4"] - loss["B_fut4q"]
    return result


def probability_scores(y, p):
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return {"brier": float(np.mean((p - y) ** 2)), "log_loss": float(-np.mean(
        y * np.log(q) + (1 - y) * np.log1p(-q)
    )), "auc": float(roc_auc_score(y, p)), "mean_probability": float(p.mean())}


def state_effects(effects, sru, draws):
    cutoff = np.sort(sru)[len(sru) // 2]
    high = sru >= cutoff
    if high.sum() != 184 or (~high).sum() != 184:
        raise ValueError("SRU groups do not match the agreed equal split")
    records = []
    for name in ("price_B_spot_increment", "price_B_fut_increment", "price_B_spot_minus_fut",
                 "price_B_volume_increment", "full_B_spot_increment", "full_B_fut_increment"):
        if name not in effects:
            continue
        z = effects[name]
        h = high[draws]
        counts = h.sum(axis=1)
        keep = (counts > 0) & (counts < len(z))
        boot = z[draws]
        sample_high = np.where(h, boot, 0.0).sum(axis=1)[keep] / counts[keep]
        sample_low = np.where(~h, boot, 0.0).sum(axis=1)[keep] / (len(z) - counts[keep])
        records.extend([
            {"contrast": name, "sru": "low", "n": int((~high).sum()), "cutoff": cutoff,
             **paired_interval(z, draws, ~high)},
            {"contrast": name, "sru": "high", "n": int(high.sum()), "cutoff": cutoff,
             **paired_interval(z, draws, high)},
            {"contrast": name, "sru": "high_minus_low", "n": len(z), "cutoff": cutoff,
             **basic_interval(z[high].mean() - z[~high].mean(), sample_high - sample_low)},
        ])
    return records


def sample_standard_deviations(returns, trigger):
    count = trigger.sum(axis=1)
    sums = np.where(trigger, returns, 0.0).sum(axis=1)
    squared = np.where(trigger, returns ** 2, 0.0).sum(axis=1)
    out = np.full(len(count), np.nan)
    valid = count >= 2
    variance = (squared[valid] - sums[valid] ** 2 / count[valid]) / (count[valid] - 1)
    out[valid] = np.sqrt(np.maximum(variance, 0))
    return out


def risk_filter(dates, returns, p, main_start, draws):
    settings = POLICY["risk_filter"]
    groups = ("B0", "B_spot15")
    history = settings["history_days"]
    quantile = 1 - settings["target_rate"]
    if main_start < history:
        raise ValueError("Insufficient strictly earlier OOS history for risk filter")
    rolling = {g: np.empty(len(dates) - main_start) for g in groups}
    ledger = []
    for start in range(main_start, len(dates), settings["update_every"]):
        stop = min(start + settings["update_every"], len(dates))
        for g in groups:
            threshold = np.quantile(p[g][start - history:start], quantile, method="linear")
            rolling[g][start - main_start:stop - main_start] = threshold
            ledger.append({"group": g, "update_on": dates[start], "through": dates[stop - 1],
                           "history_first": dates[start - history], "history_last": dates[start - 1],
                           "history_n": history, "threshold": float(threshold)})
    pairs = {"fixed_0.55": {g: p[g][main_start:] > settings["fixed"] for g in groups},
             "rolling_target_10pct": {g: p[g][main_start:] > rolling[g] for g in groups}}
    returns_bp = 10000 * returns[main_start:]
    boot_returns = returns_bp[draws]
    output = {}
    daily = {"trade_date": dates[main_start:], "intraday_log_return": returns[main_start:]}
    for name, trigger in pairs.items():
        count = {g: int(trigger[g].sum()) for g in groups}
        standard = {g: float(returns_bp[trigger[g]].std(ddof=1)) if count[g] >= 2 else None for g in groups}
        boot = {g: sample_standard_deviations(boot_returns, trigger[g][draws]) for g in groups}
        diffs = boot[groups[0]] - boot[groups[1]]
        valid = diffs[np.isfinite(diffs)]
        estimate = standard[groups[0]] - standard[groups[1]] if all(v is not None for v in standard.values()) else None
        interval = basic_interval(estimate, valid) if estimate is not None else {
            "estimate": None, "ci_low": None, "ci_high": None, "valid_draws": 0,
        }
        for g in groups:
            daily[f"trigger_{name}_{g}"] = trigger[g]
        output[name] = {"triggers": count, "realized_trigger_rate": {g: k / len(returns_bp) for g, k in count.items()},
                        "conditional_log_return_sd_bp": standard, "paired_sd_difference_bp": interval,
                        "planned_draws": len(draws), "target_rate":
                        settings["target_rate"] if name == "rolling_target_10pct" else None}
    for g in groups:
        daily[f"rolling_threshold_{g}"] = rolling[g]
    return output, pd.DataFrame(ledger), pd.DataFrame(daily)


def diagnostic(data, predicted, main_start, draws):
    y = data["up"].to_numpy()
    dates = data["trade_date"].tolist()
    primary = slice(main_start, len(data))
    yp = y[primary]
    pp = {g: p[primary] for g, p in predicted.items() if g.startswith("B")}
    d = {"n": len(yp), "positive_share": float(yp.mean()), "murphy": {g: murphy(yp, p) for g, p in pp.items()},
         "drift_vs_B0": {}}
    for group, p in pp.items():
        if group == "B0" or "B0" not in pp:
            continue
        diff = (pp["B0"] - yp) ** 2 - (p - yp) ** 2
        prob_shift = p - pp["B0"]
        d["drift_vs_B0"][group] = {
            "mean_probability_shift": paired_interval(prob_shift, draws),
            "loss_increments_by_outcome": {
                str(a): {"n": int((yp == a).sum()), "point": float(diff[yp == a].mean()),
                         "contribution": float(np.where(yp == a, diff, 0).mean()),
                         "conditional_delta_interval": paired_interval(diff, draws, yp == a)}
                for a in (0, 1)
            },
        }
    d["rolling_platt"] = {}
    for group in ("B_spot15", "B_fut15"):
        if {"B0", group} <= predicted.keys():
            details, _ = calibrate(dates, y, {"B0": predicted["B0"], "B1": predicted[group]})
            d["rolling_platt"][group] = {"B1_group": group, **details}
    return d


def supplemental_inference(panel, prob, begin):
    inst = old_instruments()
    main_days = panel["trade_date"].iloc[begin:].tolist()
    order = [inst["keys"][day] for day in main_days]
    W = inst["W"][order]
    y = panel["up"].iloc[begin:].to_numpy()
    if not np.array_equal(y, inst["y"][order]):
        raise ValueError("Conditional-inference panel label mismatch")
    result = {"instrument_definitions": ["constant", "abs_opening_gap_over_lagged_stock_vol",
                                        "first_release_or_communication", "lagged_10Y_change_volatility"],
              "conditional_null_e_value": "left forecast expected loss <= right forecast expected loss given daily information",
              "comparisons": {}}
    for left, right in [("B_spot4", "B_fut4"), ("B0", "B_spot4"), ("B0", "B_fut4")]:
        if {left, right} <= prob.keys():
            p, q = prob[left][begin:], prob[right][begin:]
            z = (p - y) ** 2 - (q - y) ** 2
            result["comparisons"][f"{left}_minus_{right}"] = {
                "GW": {str(lag): cpa(z, W, lag) for lag in (10, 20)},
                "brier_grow": brier_grow_evalues(y.tolist(), p.tolist(), q.tolist()),
                "logscore_grow": logscore_grow_evalues(y.tolist(), p.tolist(), q.tolist()),
            }
    return result


def summarize():
    if tuple(BINS) != tuple(POLICY["brier_bins"]):
        raise ValueError("Calibration bin definitions changed")
    panel, calendar, _ = load_panel()
    data = panel.set_index("trade_date").loc[calendar["trade_date"]].reset_index()
    all_pred = read_predictions(calendar)
    y = data["up"].to_numpy()
    main_start = int(data["trade_date"].searchsorted(POLICY["main_start"]))
    after_release = int(data["trade_date"].searchsorted(POLICY["post_publication_start"]))
    periods = {"main_368": slice(main_start, len(data)),
               "full_609": slice(0, len(data)),
               "late_126": slice(after_release, len(data))}
    main_indices = periods["main_368"]
    draws = {(period, block): draw_blocks(len(y[sl]), block) for period, sl in periods.items()
             for block in POLICY["bootstrap"]["block_days"]}
    main_boot = draws["main_368", 20]
    metrics, effects = [], []
    for model, pfull in all_pred.items():
        if not pfull:
            continue
        for period, sl in periods.items():
            obs = y[sl]
            p = {g: val[sl] for g, val in pfull.items()}
            metrics.extend({"model": model, "period": period, "group": g, "n": len(obs),
                            **probability_scores(obs, values)} for g, values in p.items())
            est = contrasts({g: (v - obs) ** 2 for g, v in p.items()})
            for comparison, values in est.items():
                for block in POLICY["bootstrap"]["block_days"]:
                    effects.append({
                        "model": model, "period": period, "comparison": comparison,
                        "n": len(obs), "block": block,
                        "is_primary_specification": model == "tabpfn" and period == "main_368"
                        and comparison == "price_B_spot_minus_fut" and block == 20,
                        **paired_interval(values, draws[period, block]),
                    })
        model_dir = RESULTS / model
        model_dir.mkdir(exist_ok=True)
        d = diagnostic(data, pfull, main_start, main_boot)
        write_json(model_dir / "probability_diagnostics.json", d)
        if {"B0", "B_spot15"} <= pfull.keys():
            risk, thresholds, daily = risk_filter(data["trade_date"].tolist(), data["intraday_ret"].to_numpy(),
                                                  pfull, main_start, main_boot)
            write_json(model_dir / "risk_filter.json", risk)
            write_csv(model_dir / "risk_thresholds.csv", thresholds)
            write_csv(model_dir / "risk_trigger_days.csv", daily)
    if not metrics:
        raise ValueError("No completed forecast sequence found")

    scores = pd.DataFrame(metrics)
    write_csv(RESULTS / "forecast_metrics.csv", scores)
    main_scores = scores[scores["period"] == "main_368"]
    write_csv(RESULTS / "table5_A_full_specs.csv", main_scores[main_scores["group"].isin(A_GROUPS)])
    write_csv(RESULTS / "table5_B_matched_prices.csv", main_scores[main_scores["group"].isin(B_GROUPS)])
    effect_rows = pd.DataFrame(effects)
    if len(effect_rows):
        write_csv(RESULTS / "paired_contrasts.csv", effect_rows)
        keep = (effect_rows["period"] == "main_368") & (effect_rows["block"] == 20)
        write_csv(RESULTS / "table5_contrasts_main.csv", effect_rows[keep])
    else:
        write_csv(RESULTS / "paired_contrasts.csv", pd.DataFrame(
            columns=["model", "period", "comparison", "n", "block", "is_primary_specification",
                     "estimate", "ci_low", "ci_high", "valid_draws"]
        ))
    sensitivity = []
    for model, p in all_pred.items():
        base_loss = {g: (v[main_indices] - y[main_indices]) ** 2 for g, v in p.items()}
        main_effect = contrasts(base_loss)
        for compare in ("full_B_spot_minus_fut", "price_B_spot_minus_fut"):
            if compare not in main_effect:
                continue
            for flag in ("same_latest", "same_both_windows"):
                included = data[flag].to_numpy()[main_indices]
                sensitivity.append({"model": model, "comparison": compare, "subset": flag,
                                    "n": int(included.sum()), "block": 20,
                                    **paired_interval(main_effect[compare], main_boot, included)})
    if sensitivity:
        write_csv(RESULTS / "matched_dates_sensitivity.csv", pd.DataFrame(sensitivity))

    tab = all_pred["tabpfn"]
    l_tab = {g: (p[main_indices] - y[main_indices]) ** 2 for g, p in tab.items()}
    state = state_effects(contrasts(l_tab), data["sru_1y"].to_numpy()[main_indices], main_boot)
    if state:
        write_csv(RESULTS / "chapter6_sru_tabpfn.csv", pd.DataFrame(state))
    secondary = supplemental_inference(data, tab, main_start)
    if secondary["comparisons"]:
        write_json(RESULTS / "secondary_inference_tabpfn.json", secondary)
    done = {m: list(p) for m, p in all_pred.items()}
    write_json(RESULTS / "completion_status.json", done)
    print("Complete sequences by model:", {m: len(p) for m, p in all_pred.items()}, flush=True)


if __name__ == "__main__":
    summarize()
