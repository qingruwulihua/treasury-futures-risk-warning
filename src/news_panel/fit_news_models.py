"""Fit fixed rolling-window probability models on the common news sample."""

import argparse
from bisect import bisect_left
from hashlib import file_digest
import json
import math
from pathlib import Path
from statistics import mean
import sys
import time

import numpy as np

from build_news_panel import DATA, DEV, END, HERE, K1, K2, K3, STRUCT, TEST, read_rows, write_rows

sys.path.insert(0, str(STRUCT))
from run_baseline import BOND_FEATURES, C_VALUES, FEATURE_GROUPS, REFIT_EVERY, WINDOW
from run_gbdt import gbdt_predict
from run_structural_models import logit_probabilities, tabpfn_factory


OUT = HERE / "results"
PANELS = {"official": DATA / "official_news_panel.csv", "media": DATA / "media_news_panel.csv"}
VARIANTS = {"k0": [], "k1": K1, "k2": K1 + K2, "k3": K1 + K2 + K3, "lag": K1 + K2 + K3,
            "without_rare": [key for key in K1 + K2 + K3 if key != "rare_rate_action"],
            "media": K1 + K2 + K3 + [f"media_{theme}" for theme in ("growth", "inflation", "operations", "communication")]}
SEGMENTS = {"development": (DEV, TEST), "test": (TEST, END)}


def sha256(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def get_design(variant, panel):
    additions = tuple(VARIANTS[variant])
    base_design = FEATURE_GROUPS if variant != "lag" else {g: FEATURE_GROUPS[g] for g in ("A1", "B1")}
    feature_names = {}
    for group, names in base_design.items():
        source_names = tuple(f"lag_{name}" if variant == "lag" and name in BOND_FEATURES else name for name in names)
        feature_names[group] = source_names + additions
    numeric = set().union(*feature_names.values())
    for row in panel:
        row.update({key: float(row[key]) for key in numeric})
    arrays = {g: np.array([[row[name] for name in names] for row in panel]) for g, names in feature_names.items()}
    if not all(np.isfinite(matrix).all() for matrix in arrays.values()):
        raise ValueError("Nonfinite feature in prediction design")
    return feature_names, arrays


def frozen_policy(variant):
    file = HERE / "protocol.json"
    freeze = json.loads(file.read_text(encoding="utf-8"))
    key = "media" if variant == "media" else "official"
    if sha256(PANELS[key]) != freeze["input_sha256"][key]:
        raise ValueError(f"Frozen sample checksum does not match {key} data")
    return freeze


def run(model, variant, segment, threads=4, max_windows=None):
    OUT.mkdir(exist_ok=True)
    is_media = variant == "media"
    begin, end = SEGMENTS[segment]
    panel = [r for r in read_rows(PANELS["media" if is_media else "official"]) if r["trade_date"] < end]
    dates = [r["trade_date"] for r in panel]
    if len(dates) != len(set(dates)) or dates != sorted(dates):
        raise ValueError("Expected unique sorted trading dates")
    labels = [int(row["up"]) for row in panel]
    y = np.asarray(labels)
    first = bisect_left(dates, begin)
    if not WINDOW <= first < len(dates):
        raise ValueError("No complete 1000-day past window")
    feature_names, arrays = get_design(variant, panel)
    prefix = f"{segment}_{model}_{variant}"
    if max_windows is not None:
        prefix += f"_{max_windows}_windows"
    output = OUT / (prefix + ".csv")
    checkpoint = OUT / (prefix + ".checkpoint.csv")
    freeze = frozen_policy(variant) if segment == "test" else None
    if output.exists():
        print(f"Already completed {prefix}", flush=True)
        return

    c_search = model == "logit" and segment == "development"
    choices = {g: C_VALUES if c_search else (float(freeze["logit_c"][variant][g]),) if model == "logit" else (None,)
               for g in feature_names}
    new_tabpfn = tabpfn_factory("cpu", threads) if model == "tabpfn" else None
    history = list(read_rows(checkpoint)) if checkpoint.exists() and new_tabpfn else []
    if [r["trade_date"] for r in history] != dates[first:first + len(history)]:
        raise ValueError("Checkpoint dates do not match the expected schedule")
    if len(history) % REFIT_EVERY and len(history) != len(dates) - first:
        raise ValueError("Checkpoint ends within a rolling block")
    batch_check = {g for g in feature_names if any(not r[f"fallback_{g}"] for r in history)}

    started = time.monotonic()
    for step, i in enumerate(range(first, len(dates), REFIT_EVERY), start=1):
        if max_windows is not None and step > max_windows:
            break
        if i < first + len(history):
            continue
        fit = slice(i - WINDOW, i)
        stop = min(i + REFIT_EVERY, len(dates))
        future = slice(i, stop)
        part = [dict(trade_date=dates[j], up=labels[j], fit_start=dates[i - WINDOW], fit_end=dates[i-1],
                     p_history=mean(labels[j - 250:j])) for j in range(i, stop)]
        for group, options in choices.items():
            X = arrays[group]
            for c in options:
                note = ""
                try:
                    if len(set(labels[fit])) != 2:
                        raise ArithmeticError("One-class training window")
                    if model == "logit":
                        forecast = logit_probabilities(panel[fit], panel[future], labels[fit], feature_names[group], c)
                    elif model == "gbdt":
                        forecast = gbdt_predict(X[fit], y[fit], X[future])
                    else:
                        estimator = new_tabpfn()
                        estimator.fit(X[fit], y[fit])
                        col = int(np.flatnonzero(estimator.classes_ == 1).item())
                        forecast = estimator.predict_proba(X[future])[:, col]
                        if group not in batch_check:
                            own = estimator.predict_proba(X[i:i+1])[0, col]
                            if not math.isclose(float(own), float(forecast[0]), abs_tol=1e-5):
                                raise ValueError(f"Grouped inference differs from a one-day forecast in {group}")
                            batch_check.add(group)
                    if not all(math.isfinite(p) and 0 <= p <= 1 for p in forecast):
                        raise ArithmeticError("Probability outside [0,1]")
                except (RuntimeError, ArithmeticError) as error:
                    note = str(error)
                    forecast = [r["p_history"] for r in part]
                suffix = f"{group}_{c:g}" if c_search else group
                for r, p in zip(part, forecast, strict=True):
                    r[f"p_{suffix}"] = float(p)
                    r[f"fallback_{suffix}"] = note
        history.extend(part)
        if new_tabpfn:
            write_rows(checkpoint, history)
        print(f"{prefix} {step}: {dates[stop-1]} ({time.monotonic()-started:.1f}s)", flush=True)

    if new_tabpfn and batch_check != set(feature_names):
        raise RuntimeError("TabPFN did not produce a valid forecast in every information set")
    write_rows(output, history)
    checkpoint.unlink(missing_ok=True)
    if c_search:
        scores = {g: {f"{c:g}": mean((float(r[f"p_{g}_{c:g}"]) - int(r["up"])) ** 2 for r in history)
                      for c in C_VALUES} for g in feature_names}
        selected = {g: min(C_VALUES, key=lambda c: (scores[g][f"{c:g}"], c)) for g in feature_names}
        path = OUT / (prefix + "_grid.json")
        path.write_text(json.dumps({"brier": scores, "selected": selected}, indent=2), encoding="utf-8")
        print(f"{variant} C settings: {selected}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("logit", "gbdt", "tabpfn"))
    parser.add_argument("segment", choices=tuple(SEGMENTS))
    parser.add_argument("variants", nargs="+", choices=tuple(VARIANTS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--windows", type=int)
    args = parser.parse_args()
    if args.windows is not None and (args.windows < 1 or args.segment != "development"):
        parser.error("A partial run is supported for development checks only")
    for variant in args.variants:
        run(args.model, variant, args.segment, args.threads, args.windows)


if __name__ == "__main__":
    main()
