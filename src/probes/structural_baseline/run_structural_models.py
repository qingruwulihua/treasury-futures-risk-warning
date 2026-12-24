"""Generate paired rolling predictions for the RP's structured comparison."""

import argparse
import hashlib
import math
import time
from bisect import bisect_left
from itertools import takewhile
from statistics import mean

import numpy as np

from run_baseline import (
    FEATURE_GROUPS, OUTPUT, REFIT_EVERY, WINDOW, fit_logit, logistic, read_rows,
    standardized_design, write_csv,
)
from run_gbdt import gbdt_predict, summarize


PERIODS = {
    "development": ("2011-01-01", "2018-01-01"),
    "test": ("2018-01-01", "2026-01-01"),
}
SEED = 20261102
WEIGHTS = OUTPUT / "model_weights" / "tabpfn-v2-classifier.ckpt"
WEIGHTS_SHA256 = "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f"


def tabpfn_factory(device, threads):
    import torch
    from tabpfn import TabPFNClassifier

    with WEIGHTS.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("TabPFN checkpoint does not match the pinned release")
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)

    def new_model():
        return TabPFNClassifier(
            model_path=WEIGHTS,
            n_estimators=4,
            balance_probabilities=False,
            device=device,
            random_state=SEED,
            n_jobs=1,
        )

    return new_model


def selected_logit_settings():
    return {
        row["comparison"]: float(row["selected_c"])
        for row in read_rows(OUTPUT / "development_brier.csv")
        if row["comparison"] in FEATURE_GROUPS
    }


def logit_probabilities(train, future, labels, features, c):
    rate = mean(labels)
    if rate in (0, 1):
        raise ArithmeticError("Only one class in training window")
    train_x, future_x = standardized_design(train, future, features)
    columns = list(zip(*train_x))
    initial = [math.log(rate / (1 - rate))] + [0.0] * (len(columns) - 1)
    slopes = fit_logit(train_x, columns, labels, c, initial)
    return [logistic(math.sumprod(x, slopes)) for x in future_x]


def run(model, period, limit=None, device="cpu", threads=4, checkpoint=None):
    begin, end = PERIODS[period]
    panel = list(takewhile(lambda r: r["trade_date"] < end, read_rows(OUTPUT / "daily_panel.csv")))
    dates = [row["trade_date"] for row in panel]
    labels = [int(row["up"]) for row in panel]
    first = bisect_left(dates, begin)
    if first < WINDOW or first >= len(panel):
        raise ValueError("Insufficient history or missing prediction dates")
    if model == "logit":
        numeric_features = dict.fromkeys(name for names in FEATURE_GROUPS.values() for name in names)
        for row in panel:
            row.update({name: float(row[name]) for name in numeric_features})
    group_design = {
        group: np.array([[float(row[name]) for name in features] for row in panel])
        for group, features in FEATURE_GROUPS.items()
    }
    all_labels = np.asarray(labels)
    logit_c = selected_logit_settings() if model == "logit" else {}
    new_tabpfn = tabpfn_factory(device, threads) if model == "tabpfn" else None

    predictions = list(read_rows(OUTPUT / checkpoint)) if checkpoint and (OUTPUT / checkpoint).exists() else []
    if len(predictions) % REFIT_EVERY and len(predictions) != len(panel) - first:
        raise ValueError("Checkpoint ends within a prediction window")
    if [row["trade_date"] for row in predictions] != dates[first:first + len(predictions)]:
        raise ValueError("Checkpoint dates do not match the requested panel")
    numeric_predictions = ["p_history"] + [f"{key}_{group}" for group in FEATURE_GROUPS for key in ("p", "loss")]
    for row in predictions:
        row["up"] = int(row["up"])
        row.update({key: float(row[key]) for key in numeric_predictions})
    batch_invariance_checked = {
        group for group in FEATURE_GROUPS
        if any(not row[f"fallback_reason_{group}"] for row in predictions)
    }
    started = time.monotonic()
    for block, i in enumerate(range(first, len(panel), REFIT_EVERY), start=1):
        if limit is not None and block > limit:
            break
        if i < first + len(predictions):
            continue
        fit = slice(i - WINDOW, i)
        last = min(i + REFIT_EVERY, len(panel))
        predict = slice(i, last)
        batch = [{
            "trade_date": dates[j],
            "up": labels[j],
            "fit_start": dates[fit.start],
            "fit_end": dates[i - 1],
            "p_history": mean(labels[j - 250:j]),
        } for j in range(i, last)]
        for group, features in FEATURE_GROUPS.items():
            design = group_design[group]
            reason = ""
            try:
                if len(set(labels[fit])) < 2:
                    raise ArithmeticError("Only one class in training window")
                if model == "logit":
                    probabilities = logit_probabilities(panel[fit], panel[predict], labels[fit], features, logit_c[group])
                elif model == "gbdt":
                    probabilities = gbdt_predict(design[fit], all_labels[fit], design[predict])
                else:
                    estimator = new_tabpfn()
                    estimator.fit(design[fit], all_labels[fit])
                    positive = int(np.flatnonzero(estimator.classes_ == 1).item())
                    probabilities = estimator.predict_proba(design[predict])[:, positive]
                    if group not in batch_invariance_checked:
                        single = estimator.predict_proba(design[i:i + 1])[0, positive]
                        if not math.isclose(float(single), float(probabilities[0]), abs_tol=1e-5):
                            raise ValueError(f"Batch and single-day TabPFN predictions differ for {group}")
                        batch_invariance_checked.add(group)
                if not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities):
                    raise ArithmeticError("Invalid predicted probability")
            except (ArithmeticError, RuntimeError) as error:
                reason = str(error)
                probabilities = [row["p_history"] for row in batch]
            for row, p in zip(batch, probabilities, strict=True):
                row[f"p_{group}"] = float(p)
                row[f"loss_{group}"] = (float(p) - row["up"]) ** 2
                row[f"fallback_reason_{group}"] = reason
        predictions.extend(batch)
        if checkpoint:
            write_csv(checkpoint, predictions)
        if block in (1, 2) or block % 5 == 0:
            elapsed = time.monotonic() - started
            print(f"{model} {period} window {block}, through {dates[last - 1]}, {elapsed:.1f}s", flush=True)
    if new_tabpfn is not None and batch_invariance_checked != set(FEATURE_GROUPS):
        failed = {
            group: next((r[f"fallback_reason_{group}"] for r in predictions if r[f"fallback_reason_{group}"]), "")
            for group in FEATURE_GROUPS if group not in batch_invariance_checked
        }
        raise RuntimeError(f"TabPFN did not produce predictions for all four groups: {failed}")
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("tabpfn", "logit", "gbdt"))
    parser.add_argument("period", choices=tuple(PERIODS))
    parser.add_argument("--windows", type=int, help="Limit the run to this many update windows.")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Save and resume complete TabPFN test windows.")
    args = parser.parse_args()
    if args.windows is not None and args.windows < 1:
        parser.error("--windows must be positive")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.resume and (args.model != "tabpfn" or args.period != "test" or args.windows is not None):
        parser.error("--resume requires a full TabPFN test")
    prefix = f"{args.period}_{args.model}"
    if args.windows is not None:
        prefix += f"_{args.windows}_windows"
    checkpoint = f"{prefix}_{args.device}_checkpoint.csv" if args.resume else None
    predictions = run(args.model, args.period, args.windows, args.device, args.threads, checkpoint)
    write_csv(f"{prefix}_predictions.csv", predictions)
    brier = summarize(predictions)
    write_csv(f"{prefix}_brier.csv", brier)
    if checkpoint:
        (OUTPUT / checkpoint).unlink(missing_ok=True)
    for row in brier:
        print(row)


if __name__ == "__main__":
    main()
