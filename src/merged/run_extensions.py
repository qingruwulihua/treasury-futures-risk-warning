"""Reproduce the supplementary experiments from the frozen thesis panel."""

import argparse
import fcntl
import json
from importlib.metadata import version

import numpy as np
import pandas as pd

from common import CALENDAR, MODEL_NAMES, PANEL, POLICY, POLICY_PATH, QUANTITY, RESULTS, ROOT, WEIGHTS
from common import design, sha256, write_json
from run_predictions import fitted_model, load_panel, run_group

OUTPUT = RESULTS / "extensions"
INDEX = ROOT / "数据库" / "指数文件_CSMAR授权" / "TRD_Index.csv"
HIGH_GROUPS = ("B0", "B_spot15", "B_fut15")
FUTURES_GROUPS = ("B_fut4", "B_fut4q", "B_fut11_novol", "B_fut15")
SPOT_LEVELS = {f"yield_{term}y" for term in (1, 3, 5, 7, 10)}
NEW_DIRECTION = {
    "logit": ("B_spot10_nolevel",),
    "gbdt": ("B_fut11_novol", "B_spot10_nolevel"),
    "tabpfn": (),
}
RANGE_QUANTILE = 0.75
BLOCK = 20
STATE_WINDOW = 241
WARNING_RATES = (0.10, 0.20)


def feature_design():
    groups = design()
    for full, reduced, removed in (
        ("B_fut15", "B_fut11_novol", set(QUANTITY)),
        ("B_spot15", "B_spot10_nolevel", SPOT_LEVELS),
    ):
        if not removed.issubset(groups[full]):
            raise ValueError(f"Missing ablation columns in {full}: {removed.difference(groups[full])}")
        groups[reduced] = tuple(name for name in groups[full] if name not in removed)
    return groups


def high_range_labels(panel, calendar, keys):
    quotes = pd.read_csv(INDEX, dtype={"Indexcd": str, "Trddt": str}, encoding="utf-8-sig")
    quotes = quotes.loc[quotes["Indexcd"].eq("000300")].set_index("Trddt", verify_integrity=True)
    o, h, l, c = quotes.loc[panel["trade_date"], ["Opnindex", "Hiindex", "Loindex", "Clsindex"]].to_numpy().T
    valid = np.isfinite([o, h, l, c]).all() and ((l > 0) & (l <= np.minimum(o, c))
                                                & (h >= np.maximum(o, c))).all()
    if not valid:
        raise ValueError("Invalid index OHLC in the common panel")
    np.testing.assert_allclose(np.log(c / o), panel["intraday_ret"], atol=1e-12, rtol=0)
    amplitude = (h - l) / o
    result = calendar.drop(columns="up").copy()
    result["intraday_range"] = amplitude[[keys[d] for d in result["trade_date"]]]
    fit_labels, threshold, historical_rate = {}, {}, {}
    for batch, rows in result.groupby("batch", sort=False):
        start = keys[rows["trade_date"].iat[0]]
        train = amplitude[start - POLICY["window"]:start]
        if len(train) != POLICY["window"]:
            raise ValueError(f"Incorrect training window for batch {batch}")
        threshold[batch] = np.quantile(train, RANGE_QUANTILE)
        fit_labels[batch] = (train > threshold[batch]).astype(int)
        historical_rate[batch] = fit_labels[batch].mean()
    result["range_threshold"] = result["batch"].map(threshold)
    result["train_event_rate"] = result["batch"].map(historical_rate)
    result["high_range"] = (result["intraday_range"] > result["range_threshold"]).astype(int)
    return result, fit_labels


def main_batches(calendar):
    return calendar.loc[calendar["batch"].isin(calendar.loc[calendar["in_main"], "batch"])].reset_index(drop=True)


def fit(model, panel, calendar, keys, high_groups=HIGH_GROUPS):
    direction = main_batches(calendar)
    high, fit_labels = high_range_labels(panel, calendar, keys)
    groups = feature_design()
    base_manifest = json.loads((RESULTS / model / "run_manifest.json").read_text())
    if any(version(package) != value for package, value in base_manifest["packages"].items()):
        raise ValueError(f"{model} runtime versions differ from the original experiment")
    high_dir = OUTPUT / "high_range" / model
    direction_dir = OUTPUT / "direction" / model
    high_dir.mkdir(parents=True, exist_ok=True)
    direction_dir.mkdir(parents=True, exist_ok=True)
    with (high_dir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {
            "source_sha256": {file.name: sha256(file) for file in (PANEL, CALENDAR, POLICY_PATH, INDEX)},
            "packages": base_manifest["packages"],
            "model": model,
            "range_label": {"formula": "(highest-lowest)/opening", "quantile": RANGE_QUANTILE,
                            "window": POLICY["window"], "refit_every": POLICY["refit_every"]},
            "features": {g: list(groups[g]) for g in (*HIGH_GROUPS, *NEW_DIRECTION[model])},
        }
        if model == "tabpfn":
            manifest["source_sha256"][WEIGHTS.name] = sha256(WEIGHTS)
            manifest["tabpfn"] = POLICY["tabpfn"]
        path = high_dir / "run_manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError(f"Supplementary run differs from the saved inputs for {model}")
        write_json(path, manifest)
        factory = fitted_model(model)
        for group in NEW_DIRECTION[model]:
            run_group(model, groups[group], factory, panel, direction, keys, direction_dir, None, group, None)
        for group in high_groups:
            run_group(model, groups[group], factory, panel, high, keys, high_dir, None, group, None,
                      outcome="high_range", batch_training_labels=fit_labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODEL_NAMES)
    parser.add_argument("--groups", nargs="+", choices=HIGH_GROUPS, default=HIGH_GROUPS)
    args = parser.parse_args()
    fit(args.model, *load_panel(), high_groups=args.groups)
