"""Recheck rolling provenance, paired Brier increments and intervals from the exported CSV files."""

import csv
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PRED = HERE / "predictions"
MODELS = ("logit", "gbdt", "tabpfn")
GROUPS = ("A0", "A1", "B0", "B1")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_calendar(path, dates, calendar, window, step):
    rows = read_csv(path)
    if [row["trade_date"] for row in rows] != dates:
        raise ValueError(f"Calendar mismatch in {path.name}")
    for batch in range(0, len(rows), step):
        end = calendar.index(dates[batch])
        expected = (calendar[end - window], calendar[end - 1])
        for row in rows[batch:batch + step]:
            if (row["fit_start"], row["fit_end"]) != expected:
                raise ValueError(f"Invalid training range for {row['trade_date']} in {path.name}")
            if any(row[k] for k in row if k.startswith("fallback_")):
                raise ValueError(f"Prediction fallback in {path.name}")
    return rows


def basic_interval(loss, length, reps, seed, center):
    n = len(loss)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - length + 1, (reps, math.ceil(n / length)))
    full_blocks = n // length
    trailing = n % length
    rolling = np.convolve(loss, np.ones(length), mode="valid")
    simulated = rolling[starts[:, :full_blocks]].sum(axis=1)
    if trailing:
        tails = np.convolve(loss, np.ones(trailing), mode="valid")
        simulated += tails[starts[:, -1]]
    lower, upper = np.quantile(simulated / n, (0.025, 0.975))
    return center, 2 * center - upper, 2 * center - lower


def check_effects(rows, record, bootstrap):
    y = np.array([int(row["up"]) for row in rows])
    if len(y) != record["n"] or not np.isin(y, (0, 1)).all():
        raise ValueError("Unexpected evaluation count or direction label")
    losses = {}
    for g in GROUPS:
        p = np.array([float(row[f"p_{g}"]) for row in rows])
        if not ((0 <= p) & (p <= 1)).all():
            raise ValueError(f"Invalid probability in {g}")
        losses[g] = (y - p) ** 2
        if not math.isclose(math.fsum(losses[g]) / len(y), record["brier"][g], rel_tol=0, abs_tol=1e-13):
            raise ValueError(f"Brier score mismatch in {g}")
    pre = losses["A0"] - losses["A1"]
    post = losses["B0"] - losses["B1"]
    for name, z in (("pre", pre), ("post", post), ("difference", pre - post)):
        center = math.fsum(z) / len(z)
        for length, interval in record["effect"][name].items():
            reproduced = basic_interval(z, int(length), bootstrap["reps"], bootstrap["seed"], center)
            if not np.allclose(reproduced, [interval[k] for k in ("estimate", "low", "high")],
                               rtol=0, atol=1e-12):
                raise ValueError(f"Paired effect or interval mismatch in {name}, length {length}")


def main():
    plan = json.loads((HERE / "protocol.json").read_text())
    summary = json.loads((PRED / "diagnostics.json").read_text())
    calendar = [row["trade_date"] for row in read_csv(HERE / "data" / "rolling_calendar.csv")]
    if calendar != sorted(set(calendar)):
        raise ValueError("The rolling calendar is unordered or has duplicate dates")
    first, end = plan["evaluation"]
    extension = plan["new_dates"][0]
    late = plan["post_publication"][0]
    spans = {"shared": (first, extension), "extension": (extension, end),
             "full": (first, end), "post_release": (late, end)}
    dates = [d for d in calendar if first <= d < end]
    forecasts = {}
    for model in MODELS:
        forecasts[model] = check_calendar(PRED / f"test_{model}_k3.csv", dates, calendar,
                                          plan["window"], plan["refit"])
    check_calendar(PRED / "test_sens_tabpfn_pca_raw.csv", dates, calendar, plan["window"], plan["refit"])
    ensemble = read_csv(PRED / "test_ensemble_k3.csv")
    if [r["trade_date"] for r in ensemble] != dates:
        raise ValueError("Ensemble calendar mismatch")
    for i, row in enumerate(ensemble):
        if any(other[i]["up"] != row["up"] for other in forecasts.values()):
            raise ValueError("Ensemble direction labels differ")
        for g in GROUPS:
            expected = math.fsum(float(other[i][f"p_{g}"]) for other in forecasts.values()) / len(MODELS)
            if not math.isclose(float(row[f"p_{g}"]), expected, rel_tol=0, abs_tol=1e-14):
                raise ValueError(f"Ensemble probability mismatch in {g}")
    forecasts["ensemble"] = ensemble
    for model, rows in forecasts.items():
        for name, (a, b) in spans.items():
            check_effects([r for r in rows if a <= r["trade_date"] < b],
                          summary["main"][model][name], plan["bootstrap"])
    main_effect = summary["main"]["tabpfn"]["extension"]["effect"]["post"]["20"]
    print(f"Verified {len(dates)} trading days, four models/ensembles and all reported main intervals.")
    print("TabPFN-v2 extension, twenty-day blocks:", main_effect)


if __name__ == "__main__":
    main()
