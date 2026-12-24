"""Run the four development-period GBDTs from the thesis protocol."""

from bisect import bisect_left
from itertools import takewhile
from statistics import mean

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from run_baseline import FEATURE_GROUPS, OUTPUT, REFIT_EVERY, WINDOW, read_rows, write_csv


TREE_COUNT = 100
MAX_DEPTH = 2
LEARNING_RATE = 0.05
MIN_LEAF = 30
SEED = 20261102


def gbdt_predict(train, labels, predict):
    if np.unique(labels).size < 2:
        raise ArithmeticError("Only one class in training window")
    model = GradientBoostingClassifier(
        loss="log_loss",
        learning_rate=LEARNING_RATE,
        n_estimators=TREE_COUNT,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_LEAF,
        subsample=1.0,
        max_features=None,
        n_iter_no_change=None,
        random_state=SEED,
    )
    model.fit(train, labels)
    probabilities = model.predict_proba(predict)[:, 1]
    if not np.isfinite(probabilities).all():
        raise ArithmeticError("Invalid predicted probability")
    return probabilities


def development_predictions():
    panel = list(takewhile(
        lambda r: r["trade_date"] < "2018-01-01", read_rows(OUTPUT / "daily_panel.csv")
    ))
    dates = [row["trade_date"] for row in panel]
    labels = np.array([int(row["up"]) for row in panel], dtype=float)
    first = bisect_left(dates, "2011-01-01")
    if not WINDOW <= first < len(panel):
        raise ValueError("Insufficient history or no development dates")
    design_by_group = {
        group: np.array([[float(row[name]) for name in names] for row in panel])
        for group, names in FEATURE_GROUPS.items()
    }
    predictions = []
    for window_no, i in enumerate(range(first, len(panel), REFIT_EVERY), start=1):
        train = slice(i - WINDOW, i)
        end = min(i + REFIT_EVERY, len(panel))
        evaluate = slice(i, end)
        batch = [{
            "trade_date": dates[j],
            "up": int(labels[j]),
            "fit_start": dates[train.start],
            "fit_end": dates[i - 1],
            "p_history": float(labels[j - 250:j].mean()),
        } for j in range(i, end)]
        for group, design in design_by_group.items():
            reason = ""
            try:
                probabilities = gbdt_predict(design[train], labels[train], design[evaluate])
            except ArithmeticError as error:
                reason = str(error)
                probabilities = [row["p_history"] for row in batch]
            for row, probability in zip(batch, probabilities):
                row[f"p_{group}"] = float(probability)
                row[f"loss_{group}"] = (float(probability) - row["up"]) ** 2
                row[f"fallback_reason_{group}"] = reason
        predictions.extend(batch)
        if window_no in (1, 2) or window_no % 20 == 0:
            print(f"Development refit window {window_no}, through {dates[end - 1]}", flush=True)
    return predictions


def summarize(predictions):
    briers = {"H250": mean((r["p_history"] - r["up"]) ** 2 for r in predictions)}
    briers.update({group: mean(r[f"loss_{group}"] for r in predictions) for group in FEATURE_GROUPS})
    summary = [{
        "comparison": name, "metric": "brier", "value": value, "n_days": len(predictions),
        "fallback_days": sum(bool(r.get(f"fallback_reason_{name}")) for r in predictions),
    } for name, value in briers.items()]
    delta_pre = briers["A0"] - briers["A1"]
    delta_post = briers["B0"] - briers["B1"]
    for name, value in (
        ("delta_pre_A0_minus_A1", delta_pre),
        ("delta_post_B0_minus_B1", delta_post),
        ("delta_pre_minus_delta_post", delta_pre - delta_post),
    ):
        summary.append({
            "comparison": name, "metric": "brier_difference", "value": value,
            "n_days": len(predictions), "fallback_days": "",
        })
    return summary


def main():
    predictions = development_predictions()
    summary = summarize(predictions)
    write_csv("development_gbdt_predictions.csv", predictions)
    write_csv("development_gbdt_brier.csv", summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
