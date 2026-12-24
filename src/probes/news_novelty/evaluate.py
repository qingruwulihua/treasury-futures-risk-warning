"""Assess the incremental Brier score of newspaper novelty on the frozen thesis dates."""

from __future__ import annotations

import json
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from build_features import CONFIG, RESULTS, ROOT, digest


sys.path.insert(0, str(ROOT / "thesis_merged"))
from common import POLICY, RESULTS as THESIS_RESULTS, design, write_csv, write_json
from run_extensions import INDEX, RANGE_QUANTILE, high_range_labels
from run_predictions import checked_existing, fitted_model, load_panel, make_prediction, verify_probabilities
from summarize_results import draw_blocks, paired_interval, probability_scores


def fitted_panel(settings):
    panel, calendar, keys = load_panel()
    extra = pd.read_csv(RESULTS / "news_features.csv", float_precision="round_trip")
    audit = json.loads((RESULTS / "news_audit.json").read_text(encoding="utf-8"))
    expected = {
        "protocol_sha256": digest(CONFIG),
        "panel_sha256": digest(ROOT / settings["data"]["thesis_panel"]),
        "feature_sha256": digest(RESULTS / "news_features.csv"),
    }
    if any(audit[k] != v for k, v in expected.items()):
        raise ValueError("News features do not match the frozen protocol and thesis panel.")
    if not extra["trade_date"].equals(panel["trade_date"]):
        raise ValueError("News features and common panel have inconsistent trade dates.")
    quotes = pd.read_csv(INDEX, usecols=["Indexcd", "Trddt"], dtype=str)
    equity_days = quotes.loc[quotes["Indexcd"].eq("000300"), "Trddt"].sort_values()
    if equity_days.duplicated().any():
        raise ValueError("Duplicate stock date in raw index table.")
    preceding = dict(zip(equity_days.iloc[1:], equity_days.iloc[:-1], strict=True))
    if [preceding[d] for d in panel["trade_date"]] != extra["preceding_stock_session"].tolist():
        raise ValueError("Newspapers are not aligned to the preceding CSI 300 session.")

    dates = settings["calendar"]
    if (RANGE_QUANTILE != dates["label_quantile"]
        or POLICY["window"] != dates["fit_sessions"]
        or POLICY["refit_every"] != dates["refit_sessions"]
        or len(calendar) != dates["expected_evaluation_rows"]
        or int(calendar["in_main"].sum()) != dates["expected_main_rows"]
        or calendar["trade_date"].iloc[0] != dates["earlier_start"]
        or calendar["trade_date"].iloc[-1] != dates["end_inclusive"]
        or not calendar["in_main"].equals(calendar["trade_date"].ge(dates["main_start"]))):
        raise ValueError("The thesis prediction calendar or label settings changed.")
    high, fit_labels = high_range_labels(panel, calendar, keys)
    panel = pd.concat([panel, extra.drop(columns="trade_date")], axis=1, verify_integrity=True)
    return panel, high, keys, fit_labels, audit


def forecast(model, groups, panel, dates, keys, fit_labels):
    factory = fitted_model(model)
    result = dates.copy()
    for group, fields in groups.items():
        values = []
        X = panel[list(fields)]
        for batch, block in dates.groupby("batch", sort=False):
            start = keys[block["trade_date"].iat[0]]
            end = start + len(block)
            if panel["trade_date"].iloc[start:end].tolist() != block["trade_date"].tolist():
                raise ValueError("Prediction rows do not align with the shared market panel.")
            train = X.iloc[start - POLICY["window"]:start]
            evaluate = X.iloc[start:end]
            y = fit_labels[batch]
            output, _ = make_prediction(model, factory, list(fields), train, evaluate, y, False)
            verify_probabilities(output, len(block))
            values.extend(output)
        result[f"p_{group}"] = values
        result[f"brier_{group}"] = (result["high_range"] - result[f"p_{group}"]) ** 2
        print(f"{model} {group}: {len(values)} forecasts", flush=True)

    if "B0" in groups:
        old_path = THESIS_RESULTS / "extensions" / "high_range" / model
        manifest = json.loads((old_path / "run_manifest.json").read_text(encoding="utf-8"))
        if any(version(k) != v for k, v in manifest["packages"].items()):
            raise ValueError("Runtime packages differ from the legacy high-range baseline.")
        old = checked_existing(old_path / "B0.csv", dates, outcome="high_range")
        baseline_gap = float(np.max(np.abs(old["probability"] - result["p_B0"])))
        if baseline_gap > 1e-12 or len(old) != len(result):
            raise ValueError(f"Reproduced B0 disagrees with the legacy forecast for {model}: {baseline_gap}")
    else:
        baseline_gap = None
    complete = panel.set_index("trade_date")["complete_editions"]
    result["complete_editions"] = complete.loc[result["trade_date"]].to_numpy()
    return result, baseline_gap


def periods(predicted):
    return {
        "main_368": predicted.loc[predicted["in_main"]],
        "earlier_241": predicted.loc[~predicted["in_main"]],
        "all_609": predicted,
    }


def estimate_change(rows, left, right, block, *, complete_only=False):
    losses = (rows[f"brier_{left}"] - rows[f"brier_{right}"]).to_numpy()
    active = rows["complete_editions"].to_numpy() if complete_only else None
    earned = paired_interval(losses, draw_blocks(len(rows), block), active=active)
    cohort = rows.loc[rows["complete_editions"]] if complete_only else rows
    return {
        "n": len(cohort), "high_range_days": int(cohort["high_range"].sum()), "block": block,
        "complete_editions_only": complete_only, **earned,
        "relative_brier_improvement": earned["estimate"] / float(cohort[f"brier_{left}"].mean()),
    }


def summarize(model, predicted, group_names, pairs, block):
    metrics, gains = [], []
    for phase, rows in periods(predicted).items():
        actual = rows["high_range"].to_numpy()
        for group in group_names:
            p = rows[f"p_{group}"].to_numpy()
            metrics.append({
                "model": model, "period": phase, "specification": group,
                "n": len(rows), "high_range_days": int(actual.sum()),
                **probability_scores(actual, p),
                "average_precision": float(average_precision_score(actual, p)),
            })
        for left, right in pairs:
            gains.append({
                "model": model, "period": phase, "comparison": f"{left}_minus_{right}",
                **estimate_change(rows, left, right, block),
            })
    return metrics, gains


def run() -> None:
    settings = json.loads(CONFIG.read_text(encoding="utf-8"))
    panel, dates, keys, fit_labels, news = fitted_panel(settings)
    baseline = design()
    conventional = tuple(settings["features"]["conventional"])
    novelty = settings["features"]["novelty"]
    groups = {"B0": baseline["B0"], "B1": baseline["B0"] + conventional,
              "B2": baseline["B0"] + conventional + (novelty,)}
    if len(groups["B0"]) != 52:
        raise ValueError("Expected the 52-feature baseline from the high-range experiment.")

    role = settings["models"]
    primary = role["primary"]
    block = settings["inference"]["block_days"]
    metrics, gains, sensitivity, forecasts, reproduce = [], [], [], {}, {}
    pairs = [("B0", "B1"), ("B1", "B2"), ("B0", "B2")]
    with threadpool_limits(limits=1):
        for model in (primary, role["robustness"]):
            pred, max_gap = forecast(model, groups, panel, dates, keys, fit_labels)
            forecasts[model] = pred
            reproduce[model] = max_gap
            m, g = summarize(model, pred, tuple(groups), pairs, block)
            metrics.extend(m)
            gains.extend(g)
            rows = periods(pred)["main_368"]
            for size in settings["inference"]["sensitivity_blocks"]:
                sensitivity.append({
                    "model": model, "period": "main_368", "comparison": "B1_minus_B2",
                    **estimate_change(rows, "B1", "B2", size),
                })
            sensitivity.append({
                "model": model, "period": "main_368", "comparison": "B1_minus_B2",
                **estimate_change(rows, "B1", "B2", block, complete_only=True),
            })

        fixed = {x["period"]: x for x in gains
                 if x["model"] == primary and x["comparison"] == settings["inference"]["main_comparison"]}
        main, early = fixed[settings["inference"]["main_period"]], fixed["earlier_241"]
        advance = bool(main["estimate"] > 0 and main["ci_low"] > 0 and early["estimate"] > 0)
        timing = main["estimate"] > 0
        if timing:
            before = {"A1": baseline["A0"] + conventional, "A2": baseline["A0"] + conventional + (novelty,)}
            pre, _ = forecast(primary, before, panel, dates, keys, fit_labels)
            m, g = summarize(primary, pre, tuple(before), [("A1", "A2")], block)
            metrics.extend(m)
            gains.extend(g)
            for phase, at_open in periods(forecasts[primary]).items():
                before_open = pre.loc[at_open.index]
                difference = (
                    before_open["brier_A1"] - before_open["brier_A2"]
                    - (at_open["brier_B1"] - at_open["brier_B2"])
                ).to_numpy()
                gains.append({
                    "model": primary, "period": phase, "comparison": "before_open_gain_minus_at_open_gain",
                    "n": len(at_open), "high_range_days": int(at_open["high_range"].sum()),
                    "block": block, "complete_editions_only": False,
                    **paired_interval(difference, draw_blocks(len(difference), block)),
                    "relative_brier_improvement": np.nan,
                })
            forecasts["logit_preopen"] = pre

    for name, frame in forecasts.items():
        write_csv(RESULTS / f"predictions_{name}.csv", frame)
    for name, records in (("metrics", metrics), ("paired_gains", gains), ("sensitivity", sensitivity)):
        write_csv(RESULTS / f"{name}.csv", pd.DataFrame(records))
    decision = {"primary": main, "earlier": early, "passes_advance_rule": advance,
                "preopen_followup_run": timing, "max_legacy_B0_probability_difference": reproduce,
                "incomplete_edition_dates": news["incomplete_issue_dates"]}
    write_json(RESULTS / "decision.json", decision)
    print(json.dumps(decision, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run()
