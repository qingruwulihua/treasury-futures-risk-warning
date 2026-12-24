"""Execute the frozen rolling window by model and specification, with resumable batches."""

import argparse
import fcntl
import json
import time
import warnings
from importlib.metadata import version

import numpy as np
import pandas as pd

from common import (
    CALENDAR, DATA, GROUPS, MODEL_NAMES, NEWS, OFFICIAL_PANEL, OLD_TABPFN, ORIGINAL_GROUPS, PANEL,
    POLICY, POLICY_PATH, RESULTS, STRUCTURAL, WEIGHTS, design, sha256, write_csv, write_json,
)
from run_baseline import FEATURE_GROUPS
from run_gbdt import LEARNING_RATE, MAX_DEPTH, MIN_LEAF, SEED, TREE_COUNT, gbdt_predict
from run_structural_models import logit_probabilities, tabpfn_factory


def load_panel():
    audit = json.loads((DATA / "audit.json").read_text(encoding="utf-8"))
    for source, key in ((PANEL, "common_panel_sha256"), (CALENDAR, "forecast_calendar_sha256")):
        if sha256(source) != audit[key]:
            raise ValueError(f"Audit fingerprint mismatch for {source.name}")
    input_hashes = audit["input_sha256"]
    expected_policy = input_hashes.get(POLICY_PATH.name) or input_hashes.get(str(POLICY_PATH))
    if expected_policy is None:
        matches = [v for k, v in input_hashes.items() if k.endswith(f"/{POLICY_PATH.name}") or k == POLICY_PATH.name]
        expected_policy = matches[0] if len(matches) == 1 else None
    if expected_policy != sha256(POLICY_PATH):
        raise ValueError("Prepared data does not match the frozen protocol")
    panel = pd.read_csv(PANEL, float_precision="round_trip")
    calendar = pd.read_csv(CALENDAR)
    keys = {key: i for i, key in enumerate(panel["trade_date"])}
    calendar.insert(1, "up", panel.iloc[[keys[d] for d in calendar["trade_date"]]]["up"].to_numpy())
    for _, batch in calendar.groupby("batch", sort=False):
        position = keys[batch["trade_date"].iat[0]]
        if (not batch["fit_start"].eq(panel.at[position - POLICY["window"], "trade_date"]).all()
                or not batch["fit_end"].eq(panel.at[position - 1, "trade_date"]).all()):
            raise ValueError("Fit dates do not match the frozen window")
    return panel, calendar, keys


def original_predictions(panel, calendar, designs):
    """Allow reuse only where the untouched design and all training inputs are identical."""
    if sha256(OLD_TABPFN) != POLICY["tabpfn"]["old_probabilities_sha256"]:
        raise ValueError("Original TabPFN prediction file does not match the pinned revision")
    original = pd.read_csv(OFFICIAL_PANEL, float_precision="round_trip").set_index("trade_date")
    original = original.loc[panel["trade_date"]].reset_index(drop=True)
    for new, old in ORIGINAL_GROUPS.items():
        fields = list(FEATURE_GROUPS[old] + NEWS)
        if tuple(fields) != designs[new]:
            raise ValueError(f"Feature order changed in {new}")
        pd.testing.assert_frame_equal(panel[["up", *fields]], original[["up", *fields]], check_exact=True)
    old = pd.read_csv(OLD_TABPFN, float_precision="round_trip")
    for field in ("trade_date", "up", "fit_start", "fit_end"):
        if not old[field].equals(calendar[field]):
            raise ValueError(f"Original TabPFN {field} no longer matches")
    for name in ORIGINAL_GROUPS.values():
        if old[f"fallback_{name}"].notna().any():
            raise ValueError(f"Original TabPFN had a fallback in {name}")
        verify_probabilities(old[f"p_{name}"].to_numpy(), len(calendar))
    return old[[f"p_{name}" for name in ORIGINAL_GROUPS.values()]]


def fitted_model(model):
    gbdt = dict(n_estimators=TREE_COUNT, max_depth=MAX_DEPTH, min_samples_leaf=MIN_LEAF,
                learning_rate=LEARNING_RATE)
    if gbdt != POLICY["gbdt"] or SEED != POLICY["seed"]:
        raise ValueError("Legacy model differs from frozen tree settings")
    if model != "tabpfn":
        return None
    settings = POLICY["tabpfn"]
    if sha256(WEIGHTS) != settings["checkpoint_sha256"]:
        raise ValueError("Original model checkpoint no longer matches the frozen hash")
    warnings.filterwarnings("once", message="Running on CPU with more than 200 samples*")
    return tabpfn_factory(settings["device"], settings["torch_threads"])


def verify_probabilities(values, length):
    if values.shape != (length,) or not (np.isfinite(values) & (values >= 0) & (values <= 1)).all():
        raise ValueError("Invalid forecast count or probability")


def make_prediction(model, factory, fields, train, evaluate, y, check):
    if np.unique(y).size != 2:
        raise ValueError("A rolling training window contains only one class")
    # Medians are computed on the fitted window and then carried to its evaluation rows.
    if train.isna().to_numpy().any() or evaluate.isna().to_numpy().any():
        medians = train.median()
        if medians.isna().any():
            raise ValueError("No training data for a model feature")
        train = train.fillna(medians)
        evaluate = evaluate.fillna(medians)
    if model == "logit":
        values = logit_probabilities(train.to_dict("records"), evaluate.to_dict("records"),
                                     y.tolist(), fields, POLICY["logit"]["C"])
        return np.asarray(values), None
    if model == "gbdt":
        return gbdt_predict(train.to_numpy(), y, evaluate.to_numpy()), None

    estimator = factory()
    estimator.fit(train.to_numpy(), y)
    up = np.flatnonzero(estimator.classes_ == 1).item()
    values = estimator.predict_proba(evaluate.to_numpy())[:, up]
    if not check:
        return values.astype(float), None
    own = estimator.predict_proba(evaluate.iloc[:1].to_numpy())[0, up]
    difference = abs(float(own) - float(values[0]))
    if difference > POLICY["tabpfn"]["prediction_batch_absolute_tolerance"]:
        raise ValueError(f"Batch forecast disagrees with a single date by {difference:.6g}")
    return values.astype(float), difference


def output_frame(calendar, probability, outcome="up"):
    result = calendar.copy()
    result["probability"] = probability
    result["brier_loss"] = (result["probability"] - result[outcome]) ** 2
    return result


def checked_existing(path, calendar, outcome="up"):
    frame = pd.read_csv(path, float_precision="round_trip")
    if not frame[calendar.columns].equals(calendar.iloc[:len(frame)]):
        raise ValueError(f"Saved forecast dates, labels or rolling windows changed in {path}")
    verify_probabilities(frame["probability"].to_numpy(), len(frame))
    if not np.allclose(
        frame["brier_loss"], (frame["probability"] - frame[outcome]) ** 2, rtol=0, atol=1e-14
    ):
        raise ValueError(f"Saved Brier losses disagree with probabilities in {path}")
    return frame


def run_group(model, fields, factory, panel, calendar, keys, save_dir, old, group, max_batches,
              *, outcome="up", batch_training_labels=None):
    final = save_dir / f"{group}.csv"
    partial = save_dir / f"{group}.partial.csv"
    details = save_dir / f"{group}.json"
    if final.exists():
        if len(checked_existing(final, calendar, outcome)) != len(calendar) or not details.exists():
            raise ValueError(f"Incomplete group at {final}")
        print(f"{model:6} {group:9} verified completed", flush=True)
        return

    columns = list(fields)
    arrays = panel[columns]
    outcomes = panel["up"].to_numpy() if batch_training_labels is None else None
    history = checked_existing(partial, calendar, outcome) if partial.exists() else None
    done = len(history) if history is not None else 0
    fit_count = POLICY["window"]
    batch_size = POLICY["refit_every"]
    if 0 < done < len(calendar) and done % batch_size != 0:
        raise ValueError("Resume checkpoint stops within a rolling batch")
    meta = json.loads(details.read_text(encoding="utf-8")) if details.exists() else {
        "method": "recomputed", "feature_count": len(columns), "first_batch_classification": {}
    }
    reuse = outcome == "up" and old is not None and group in ORIGINAL_GROUPS and done == 0
    for batch, dates in calendar.groupby("batch", sort=False):
        if max_batches is not None and batch > max_batches:
            break
        if dates.index[-1] < done:
            continue
        started = time.monotonic()
        start = keys[dates["trade_date"].iat[0]]
        fit = slice(start - fit_count, start)
        eval_rows = slice(start, start + len(dates))
        labels = outcomes[fit] if batch_training_labels is None else batch_training_labels[batch]
        values, consistency = make_prediction(
            model, factory, columns, arrays.iloc[fit], arrays.iloc[eval_rows], labels, batch == 1
        )
        verify_probabilities(values, len(dates))
        if batch == 1:
            meta["first_batch_classification"]["single_vs_batch_abs_gap"] = consistency
        if reuse:
            legacy = old[f"p_{ORIGINAL_GROUPS[group]}"].to_numpy()
            gap = float(np.max(np.abs(legacy[:len(dates)] - values)))
            meta["first_batch_classification"]["legacy_max_abs_gap"] = gap
            if gap <= POLICY["tabpfn"]["reuse_absolute_tolerance"]:
                meta["method"] = "original_pinned_run_verified_against_recomputed_first_batch"
                meta["original_sha256"] = POLICY["tabpfn"]["old_probabilities_sha256"]
                write_json(details, meta)
                write_csv(final, output_frame(calendar, legacy))
                print(f"{model:6} {group:9} reused {len(calendar)} verified forecasts; first-batch max gap {gap:.3g}",
                      flush=True)
                return
            reuse = False
            print(f"{model:6} {group:9} original cache differs by {gap:.3g}; using new predictions", flush=True)
        piece = output_frame(dates, values, outcome)
        history = piece if history is None else pd.concat([history, piece], ignore_index=True)
        write_json(details, meta)
        write_csv(partial, history)
        elapsed = time.monotonic() - started
        print(f"{model:6} {group:9} batch {batch:02d}/{calendar['batch'].max()} to {dates['trade_date'].iat[-1]}"
              f" in {elapsed:.1f}s", flush=True)
    if history is not None and len(history) == len(calendar):
        partial.replace(final)


def run(model, groups, max_batches):
    directory = RESULTS / model
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A {model} process is already active") from error
        panel, calendar, keys = load_panel()
        designs = design()
        freeze_file = directory / "run_manifest.json"
        source_files = [
            POLICY_PATH, PANEL, CALENDAR, STRUCTURAL / "run_baseline.py", STRUCTURAL / "run_gbdt.py",
            STRUCTURAL / "run_structural_models.py",
        ]
        packages = ["numpy", "pandas", "scikit-learn"]
        if model == "tabpfn":
            source_files.extend([WEIGHTS, OLD_TABPFN])
            packages.extend(["torch", "tabpfn"])
        freeze = {"files": {p.name: sha256(p) for p in source_files}, "features": designs,
                  "packages": {name: version(name) for name in packages}}
        freeze = json.loads(json.dumps(freeze))
        if freeze_file.exists() and json.loads(freeze_file.read_text(encoding="utf-8")) != freeze:
            raise ValueError(f"Cannot combine predictions from different inputs in {directory}")
        write_json(freeze_file, freeze)
        old = original_predictions(panel, calendar, designs) if model == "tabpfn" else None
        factory = fitted_model(model)
        for group in groups:
            run_group(model, designs[group], factory, panel, calendar, keys, directory, old, group, max_batches)
        completed = sum((directory / f"{group}.csv").exists() for group in GROUPS)
        print(f"{model}: {completed}/{len(GROUPS)} complete sequences.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODEL_NAMES)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--max-batches", type=int, choices=range(1, POLICY["expected_windows"] + 1))
    options = parser.parse_args()
    run(options.model, options.groups, options.max_batches)
