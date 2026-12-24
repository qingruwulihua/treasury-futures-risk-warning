"""Validate saved supplementary forecasts and generate paired comparisons."""

import argparse

import numpy as np
import pandas as pd

from common import MODEL_NAMES, POLICY, RESULTS, write_csv, write_json
from run_extensions import (BLOCK, FUTURES_GROUPS, HIGH_GROUPS, NEW_DIRECTION, OUTPUT,
                            STATE_WINDOW, WARNING_RATES, high_range_labels, main_batches)
from run_predictions import checked_existing, load_panel
from summarize_results import basic_interval, draw_blocks, paired_interval, probability_scores

CONTRASTS = (("B0", "B_spot15"), ("B0", "B_fut15"), ("B_spot15", "B_fut15"))


def complete(path, calendar, outcome="up"):
    if not path.is_file():
        raise FileNotFoundError(f"Expected completed forecast: {path}")
    frame = checked_existing(path, calendar, outcome)
    if len(frame) != len(calendar):
        raise ValueError(f"Incomplete forecast: {path}")
    return frame


def direction_results(calendar, main, draws):
    ablation = RESULTS / "tabpfn_ablation"
    effect, quantity, spot, all_losses = {}, {}, {}, {}
    batches = main_batches(calendar)
    for model in MODEL_NAMES:
        loss = {}
        for group in dict.fromkeys((*HIGH_GROUPS, *FUTURES_GROUPS, "B_spot10_nolevel")):
            if group in NEW_DIRECTION[model]:
                path = OUTPUT / "direction" / model / f"{group}.csv"
                frame = complete(path, batches)
            elif group in ("B_spot10_nolevel", "B_fut11_novol"):
                prefix = "logit_" if model == "logit" else ""
                frame = complete(ablation / f"{prefix}{group}.csv", batches)
            else:
                frame = complete(RESULTS / model / f"{group}.csv", calendar)
                all_losses[model, group] = frame["brier_loss"].to_numpy()
            loss[group] = frame.loc[frame["in_main"], "brier_loss"].to_numpy()
        narrow = loss["B_fut4"] - loss["B_fut4q"]
        broad = loss["B_fut11_novol"] - loss["B_fut15"]
        effect[model] = broad - narrow
        quantity[model] = {
            "narrow": paired_interval(narrow, draws),
            "broad": paired_interval(broad, draws),
            "broad_minus_narrow": paired_interval(effect[model], draws),
            "full_futures_vs_baseline": paired_interval(loss["B0"] - loss["B_fut15"], draws),
        }
        spot[model] = paired_interval(loss["B_spot15"] - loss["B_spot10_nolevel"], draws)
    cross = {
        f"{left}_minus_{right}": paired_interval(effect[left] - effect[right], draws)
        for left, right in (("tabpfn", "gbdt"), ("tabpfn", "logit"), ("gbdt", "logit"))
    }
    q = 0.05 / (2.0 * len(cross))
    cross_bonf = {}
    for left, right in (("tabpfn", "gbdt"), ("tabpfn", "logit"), ("gbdt", "logit")):
        diff_vec = effect[left] - effect[right]
        est = float(diff_vec.mean())
        samples = diff_vec[draws].mean(axis=1)
        lo, hi = np.quantile(samples, (q, 1.0 - q))
        cross_bonf[f"{left}_minus_{right}"] = {
            "estimate": est,
            "ci_low": float(2 * est - hi),
            "ci_high": float(2 * est - lo),
            "valid_draws": int(len(samples)),
            "family_size": len(cross),
        }
    return {"n": int(main.sum()), "quantity": quantity, "quantity_cross_model": cross,
            "quantity_cross_model_bonferroni": cross_bonf,
            "spot_remove_levels": spot}, all_losses


def masked_means(values, mask):
    count = mask.sum(axis=1)
    return np.divide(np.where(mask, values, 0).sum(axis=1), count,
                     out=np.full(len(count), np.nan), where=count > 0)


def state_interval(values, group, draws):
    if not group.any() or group.all():
        raise ValueError("Both groups must appear in the evaluation window")
    selected = values[draws]
    mask = group[draws]
    diff = masked_means(selected, mask) - masked_means(selected, ~mask)
    return {"first_n": int(group.sum()), "other_n": int((~group).sum()),
            "first": paired_interval(values, draws, group),
            "other": paired_interval(values, draws, ~group),
            "first_minus_other": basic_interval(values[group].mean() - values[~group].mean(),
                                                diff[np.isfinite(diff)])}


def states(panel, calendar, main, losses):
    dates = calendar["trade_date"]
    indexed = panel.set_index("trade_date")
    vol = indexed["vol_close_20d"]
    day_vol = vol.loc[dates].to_numpy()
    dynamic_threshold = vol.shift(1).rolling(STATE_WINDOW, min_periods=STATE_WINDOW).median().loc[dates]
    if dynamic_threshold.isna().any() or (~main).sum() != STATE_WINDOW:
        raise ValueError("Missing strictly earlier volatility history")
    fixed = float(np.median(day_vol[~main]))
    news_fields = [f"news_{topic}_documents" for topic in ("growth", "inflation", "operations", "communication")]
    news = indexed.loc[dates, news_fields].sum(axis=1).to_numpy()
    increments = {
        "futures_vs_baseline": losses["tabpfn", "B0"] - losses["tabpfn", "B_fut15"],
        "futures_vs_spot": losses["tabpfn", "B_spot15"] - losses["tabpfn", "B_fut15"],
    }
    result = {"fixed_cutoff": fixed, "rolling_window": STATE_WINDOW, "comparisons": {}}
    groups = [
        ("fixed_low_vol_main", main, day_vol < fixed),
        ("rolling_low_vol_main", main, day_vol < dynamic_threshold.to_numpy()),
        ("rolling_low_vol_early", ~main, day_vol < dynamic_threshold.to_numpy()),
        ("news_more_than_one_main", main, news > 1),
        ("news_more_than_one_early", ~main, news > 1),
    ]
    for name, selected, first in groups:
        draws = draw_blocks(int(selected.sum()), BLOCK)
        result["comparisons"][name] = {
            contrast: state_interval(values[selected], first[selected], draws)
            for contrast, values in increments.items()
        }
    return result


def probability_results(calendar, main, draws):
    event = calendar.loc[main, "high_range"].to_numpy()
    preds, scores, comparisons = {}, {}, {}
    benchmark = calendar.loc[main, "train_event_rate"].to_numpy()
    for model in MODEL_NAMES:
        preds[model] = {
            group: complete(OUTPUT / "high_range" / model / f"{group}.csv", calendar, "high_range")
            ["probability"].to_numpy()
            for group in HIGH_GROUPS
        }
        scores[model] = {group: probability_scores(event, prob[main]) for group, prob in preds[model].items()}
        loss = {group: (event - prob[main]) ** 2 for group, prob in preds[model].items()}
        comparisons[model] = {
            f"{left}_minus_{right}": paired_interval(loss[left] - loss[right], draws)
            for left, right in CONTRASTS
        }
    return {
        "n": len(event),
        "event_days": int(event.sum()),
        "early_event_days": int(calendar.loc[~main, "high_range"].sum()),
        "historical_frequency_brier": float(np.mean((event - benchmark) ** 2)),
        "scores": scores, "comparisons": comparisons,
    }, preds["tabpfn"]


def warnings(calendar, main, predictions, draws):
    days = calendar["trade_date"].tolist()
    n = int((~main).sum())
    settings = POLICY["risk_filter"]
    history, update = settings["history_days"], settings["update_every"]
    if n < history or not np.array_equal(main, np.arange(len(days)) >= n):
        raise ValueError("Warning evaluation needs preceding OOS history")
    events = calendar.loc[main, "high_range"].to_numpy(bool)
    amplitude = calendar.loc[main, "intraday_range"].to_numpy()
    daily = calendar.loc[main, ["trade_date", "high_range", "intraday_range"]].reset_index(drop=True)
    ledger, evaluations = [], {}
    for rate in WARNING_RATES:
        tag = str(int(100 * rate))
        flags, metrics = {}, {}
        for group, probs in predictions.items():
            thresholds = np.empty(len(days) - n)
            for start in range(n, len(days), update):
                end = min(start + update, len(days))
                threshold = float(np.quantile(probs[start-history:start], 1-rate))
                thresholds[start-n:end-n] = threshold
                ledger.append({"target_rate": rate, "group": group, "update_on": days[start],
                               "through": days[end-1], "history_first": days[start-history],
                               "history_last": days[start-1], "threshold": threshold})
            flags[group] = selected = probs[main] > thresholds
            alerted, hits = int(selected.sum()), int((selected & events).sum())
            metrics[group] = {"alerts": alerted, "coverage": float(selected.mean()), "hits": hits,
                              "capture": hits / int(events.sum()), "precision": hits / alerted if alerted else None,
                              "mean_alerted_range": float(amplitude[selected].mean()) if alerted else None}
            daily[f"threshold_{tag}_{group}"] = thresholds
            daily[f"alert_{tag}_{group}"] = selected
        comparisons = {}
        denominators = events[draws].sum(axis=1)
        keep = denominators > 0
        for group in ("B_spot15", "B_fut15"):
            relative = flags[group].astype(int) - flags["B0"].astype(int)
            boot_hits = (relative * events)[draws].sum(axis=1)
            range_diff = (masked_means(amplitude[draws], flags[group][draws])
                          - masked_means(amplitude[draws], flags["B0"][draws]))
            left_range, right_range = metrics[group]["mean_alerted_range"], metrics["B0"]["mean_alerted_range"]
            comparisons[f"{group}_minus_B0"] = {
                "joint_alerts": int((flags[group] & flags["B0"]).sum()),
                "capture_difference": basic_interval(
                    (relative * events).sum() / events.sum(), boot_hits[keep] / denominators[keep]
                ),
                "mean_alerted_range_difference": basic_interval(
                    left_range - right_range, range_diff[np.isfinite(range_diff)]
                ) if left_range is not None and right_range is not None else None,
            }
        evaluations[tag] = {"target_rate": rate, "groups": metrics, "comparisons": comparisons}
        if tag == "10":
            k_eq = int(metrics["B_fut15"]["alerts"])
            eq_hits = {}
            for group, probs in predictions.items():
                top_idx = np.argsort(-probs[main], kind="mergesort")[:k_eq]
                eq_hits[group] = int(events[top_idx].sum())
            evaluations[tag]["retrospective_equal_budget"] = {"k": k_eq, "hits": eq_hits}
    write_csv(OUTPUT / "high_range_alert_days.csv", daily)
    write_csv(OUTPUT / "high_range_alert_thresholds.csv", pd.DataFrame(ledger))
    return evaluations


def inference_sensitivity(calendar, main, losses):
    """Compute MBB(20) basic/percentile, CBB(20) basic, and HAC(10) intervals for the 4 core main-window contrasts."""
    n = int(main.sum())
    L = BLOCK
    mbb_draws = draw_blocks(n, L)
    draws_n = len(mbb_draws)
    seed = POLICY["seed"]
    k = int(np.ceil(n / L))
    rng_cbb = np.random.default_rng(seed)
    starts_cbb = rng_cbb.integers(0, n, size=(draws_n, k))
    cbb_draws = ((starts_cbb[:, :, None] + np.arange(L)[None, None, :]) % n).reshape(draws_n, -1)[:, :n]

    pairs = [
        ("price_B_spot_minus_fut", "B_spot4", "B_fut4"),
        ("full_B_spot_minus_fut", "B_spot15", "B_fut15"),
        ("full_B_spot_increment", "B0", "B_spot15"),
        ("full_B_fut_increment", "B0", "B_fut15"),
    ]
    tab_loss = {
        g: complete(RESULTS / "tabpfn" / f"{g}.csv", calendar)["brier_loss"].to_numpy()
        for g in ("B0", "B_spot4", "B_fut4", "B_spot15", "B_fut15")
    }
    out = {"n": n, "block_length": L, "draws": draws_n, "seed": seed, "hac_lag": 10, "contrasts": {}}
    for key, left, right in pairs:
        d = (tab_loss[left] - tab_loss[right])[main]
        est = float(d.mean())
        mbb_means = d[mbb_draws].mean(axis=1)
        cbb_means = d[cbb_draws].mean(axis=1)
        dc = d - est
        lrv = float(np.dot(dc, dc) / n)
        for lag in range(1, 11):
            w = 1.0 - lag / 11.0
            lrv += 2.0 * w * float(np.dot(dc[lag:], dc[:-lag]) / n)
        se_hac = float(np.sqrt(max(lrv, 0.0) / n))
        z = 1.959963984540054
        item = {
            "estimate": est,
            "mbb_boot_mean": float(mbb_means.mean()),
            "mbb_basic": basic_interval(est, mbb_means),
            "mbb_percentile": {
                "estimate": est,
                "ci_low": float(np.quantile(mbb_means, 0.025)),
                "ci_high": float(np.quantile(mbb_means, 0.975)),
            },
            "cbb_boot_mean": float(cbb_means.mean()),
            "cbb_basic": basic_interval(est, cbb_means),
            "hac_10": {
                "estimate": est,
                "se": se_hac,
                "ci_low": float(est - z * se_hac),
                "ci_high": float(est + z * se_hac),
            },
        }
        if key == "full_B_spot_minus_fut":
            item["edge_diagnostics"] = {
                "first_20_mean": float(d[:L].mean()),
                "last_20_mean": float(d[-L:].mean()),
                "edge_40_share": float((d[:L].sum() + d[-L:].sum()) / d.sum()),
            }
        out["contrasts"][key] = item
    return out


def summarize(direction_only=False):
    panel, calendar, keys = load_panel()
    main = calendar["in_main"].to_numpy()
    draws = draw_blocks(int(main.sum()), BLOCK)
    direction, losses = direction_results(calendar, main, draws)
    result = {"resampling": {"block_length": BLOCK, "draws": len(draws), "seed": POLICY["seed"]},
              "direction_ablations": direction, "volatility_states": states(panel, calendar, main, losses),
              "inference_sensitivity": inference_sensitivity(calendar, main, losses)}
    if direction_only:
        write_json(OUTPUT / "direction_summary.json", result)
        print("Direction ablations and state contrasts verified.", flush=True)
        return
    high, _ = high_range_labels(panel, calendar, keys)
    result["high_range_forecasts"], predictions = probability_results(high, main, draws)
    result["high_range_alerts"] = warnings(high, main, predictions, draws)
    write_json(OUTPUT / "summary.json", result)
    print("Supplementary forecasts and paired diagnostics verified.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction-only", action="store_true")
    summarize(parser.parse_args().direction_only)
