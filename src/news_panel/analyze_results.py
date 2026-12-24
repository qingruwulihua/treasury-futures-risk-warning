"""Validate forecasts and summarize the frozen paired probability comparisons."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path

import numpy as np

from build_news_panel import DATA, DEV, HERE, INDICATORS, STRUCT, TEST, read_rows, write_rows
from fit_news_models import OUT, REFIT_EVERY, WINDOW


GROUPS = ("A0", "A1", "B0", "B1", "history")
MODELS = ("logit", "gbdt", "tabpfn")
LEVELS = ("k0", "k1", "k2", "k3")
SEED = 20261102
BOOTSTRAP = 5000


def draw_blocks(n, block):
    offsets = np.arange(block)
    generator = np.random.default_rng(SEED)
    starts = generator.integers(0, n - block + 1, size=(BOOTSTRAP, math.ceil(n / block)))
    return (starts[:, :, None] + offsets).reshape(BOOTSTRAP, -1)[:, :n]


def basic(raw, samples, alpha=0.05):
    theta = np.mean(raw)
    low, high = np.quantile(samples, (alpha / 2, 1 - alpha / 2))
    return dict(estimate=float(theta), low=float(2 * theta - high), high=float(2 * theta - low))


def forecasts(path, panel, segment, groups=GROUPS, c=None, structural=False):
    records = list(read_rows(path))
    dates = [r["trade_date"] for r in panel]
    index = {day: i for i, day in enumerate(dates)}
    if structural:
        begin, end = "2018-01-01", "2026-01-01"
    else:
        begin, end = (DEV, TEST) if segment == "development" else (TEST, "2024-07-01")
    expected = [day for day in dates if begin <= day < end]
    if [r["trade_date"] for r in records] != expected:
        raise ValueError(f"Dates or number of observations differ in {path}")
    y = np.array([int(r["up"]) for r in records])
    if not np.array_equal(y, np.array([int(panel[index[d]]["up"]) for d in expected])):
        raise ValueError(f"Labels differ from daily panel in {path}")
    for i, row in enumerate(records):
        block_start = index[expected[i - i % REFIT_EVERY]]
        if row["fit_start"] != dates[block_start - WINDOW] or row["fit_end"] != dates[block_start - 1]:
            raise ValueError(f"Incorrect training window for {row['trade_date']} in {path}")
        j = index[row["trade_date"]]
        reference = sum(int(r["up"]) for r in panel[j-250:j]) / 250
        if float(row["p_history"]) != reference:
            raise ValueError(f"Historical probability differs in {path}")
    probs = {}
    failures = {}
    losses = {}
    for g in groups:
        col = f"{g}_{c[g]:g}" if c is not None and g != "history" else g
        p = np.array([float(r[f"p_{col}"]) for r in records])
        if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
            raise ValueError(f"Unusable predicted probability in {path}")
        probs[g] = p
        failures[g] = sum(bool(r.get(f"fallback_{col}", r.get(f"fallback_reason_{col}", ""))) for r in records)
        losses[g] = (p - y) ** 2
    return dict(dates=expected, y=y, p=probs, loss=losses, failures=failures)


def comparisons(loss):
    pre = loss["A0"] - loss["A1"]
    post = loss["B0"] - loss["B1"]
    return {"delta_pre": pre, "delta_post": post, "D": pre - post}


def summarize(data, model, variant, family, blocks=(20, 10, 40), adjusted=False):
    n = len(data["y"])
    metrics = {}
    for g, p in data["p"].items():
        y = data["y"]
        p0 = np.clip(p, 1e-6, 1 - 1e-6)
        metrics[g] = dict(brier=float(data["loss"][g].mean()),
                          log_loss=float((-y * np.log(p0) - (1-y) * np.log1p(-p0)).mean()),
                          accuracy=float(np.mean((p >= 0.5) == y)), fallback=data["failures"][g], calibration=[])
        for i in range(5):
            mask = (p >= i/5) & ((p < (i+1)/5) if i < 4 else (p <= 1))
            metrics[g]["calibration"].append(dict(k=i+1, n=int(mask.sum()),
                                                  p=float(np.mean(p[mask])) if mask.any() else None,
                                                  y=float(np.mean(y[mask])) if mask.any() else None))
    result = dict(model=model, variant=variant, family=family, n=n, start=data["dates"][0], end=data["dates"][-1],
                  up_rate=float(data["y"].mean()), metrics=metrics, effects={})
    if all(g in data["loss"] for g in GROUPS):
        for label, difference in comparisons(data["loss"]).items():
            result["effects"][label] = {str(length): basic(difference, difference[draw_blocks(n, length)].mean(axis=1),
                                                         0.05 / 3 if adjusted else 0.05) for length in blocks}
    return result


def opening_masks(panel, evaluation):
    history = deque(maxlen=252)
    groups = {}
    for row in panel:
        standard_gap = abs(float(row["opening_gap"])) / float(row["vol_close_20d"])
        if len(history) == 252:
            groups[row["trade_date"]] = standard_gap > np.median(history)
        history.append(standard_gap)
    return np.array([groups[d] for d in evaluation])


def subgroup(data, panel):
    loss = comparisons(data["loss"])["delta_post"]
    mask = opening_masks(panel, data["dates"])
    indices = draw_blocks(len(mask), 20)
    boot_mask = mask[indices]
    values = loss[indices]
    with np.errstate(invalid="ignore", divide="ignore"):
        high_draw = (values * boot_mask).sum(axis=1) / boot_mask.sum(axis=1)
        low_draw = (values * ~boot_mask).sum(axis=1) / (~boot_mask).sum(axis=1)
    difference = high_draw - low_draw
    estimate = float(loss[mask].mean() - loss[~mask].mean())
    interval = basic(np.array([estimate]), difference[np.isfinite(difference)])
    return dict(large=dict(n=int(mask.sum()), **basic(loss[mask], high_draw[np.isfinite(high_draw)])),
                small=dict(n=int((~mask).sum()), **basic(loss[~mask], low_draw[np.isfinite(low_draw)])), gap=interval)


def loss_contrast(a, b, group):
    if a["dates"] != b["dates"]:
        raise ValueError("Cross-configuration differences must use identical dates")
    first = a["loss"][group] if group in GROUPS else comparisons(a["loss"])[group]
    second = b["loss"][group] if group in GROUPS else comparisons(b["loss"])[group]
    difference = first - second
    return basic(difference, difference[draw_blocks(len(difference), 20)].mean(axis=1))


def stage_dates(data):
    return "train" if data < DEV else "development" if data < TEST else "test"


def panel_description(panel):
    description = {}
    for segment in ("train", "development", "test"):
        rows = [r for r in panel if stage_dates(r["trade_date"]) == segment]
        description[segment] = dict(n=len(rows), start=rows[0]["trade_date"], end=rows[-1]["trade_date"],
                                    up_rate=sum(int(r["up"]) for r in rows)/len(rows),
                                    gap_sd=float(np.std([100*float(r["opening_gap"]) for r in rows], ddof=1)),
                                    avg_yield_10=float(np.mean([float(r["yield_10y"]) for r in rows])),
                                    avg_yield_1=float(np.mean([float(r["yield_1y"]) for r in rows])))
    eligible = {r["trade_date"] for r in panel}
    by_segment = defaultdict(Counter)
    for record in read_rows(DATA / "news_evidence_ledger.csv"):
        day = record["trade_date"]
        if day in eligible:
            by_segment[stage_dates(day)][record["event_type"]] += 1
    return dict(panel=description, event_counts=dict(by_segment))


def per_year(data):
    grouped = defaultdict(list)
    for i, day in enumerate(data["dates"]):
        grouped[day[:4]].append(i)
    effects = comparisons(data["loss"])
    return {year: dict(n=len(indices), **{name: float(values[indices].mean()) for name, values in effects.items()})
            for year, indices in grouped.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Allow interim summaries before all models finish")
    option = parser.parse_args()
    panel = list(read_rows(DATA / "official_news_panel.csv"))
    structural = list(read_rows(STRUCT / "daily_panel.csv"))
    protocol = json.loads((HERE / "protocol.json").read_text())
    summary = {"description": panel_description(panel), "structural": [], "development": [], "news": [],
               "sensitivity": [], "annual": {}, "layer_differences": [], "opening": {}}
    required = []
    collected = {}
    for model in MODELS:
        f = STRUCT / f"test_{model}_predictions.csv"
        if f.exists():
            base = forecasts(f, structural, "test", structural=True)
            summary["structural"].append(summarize(base, model, "s", "structural"))
            summary["annual"][model] = per_year(base)
        else:
            required.append(str(f))
        if model != "tabpfn":
            f = OUT / f"development_{model}_k3.csv"
            dev = forecasts(f, panel, "development", c=protocol["logit_c"]["k3"] if model=="logit" else None)
            pilot = summarize(dev, model, "k3", "development", (20,))
            difference = comparisons(dev["loss"])["delta_post"]
            pilot["sd_post"] = float(np.std(difference, ddof=1))
            pilot["acf1_post"] = float(np.corrcoef(difference[:-1], difference[1:])[0,1])
            pilot["anticipated_halfwidth_241"] = ((pilot["effects"]["delta_post"]["20"]["high"]
                                                    - pilot["effects"]["delta_post"]["20"]["low"])/2)*math.sqrt(118/241)
            summary["development"].append(pilot)
        for variant in LEVELS + ("lag", "media", "without_rare"):
            if model == "tabpfn" and variant in ("media", "without_rare"):
                continue
            f = OUT / f"test_{model}_{variant}.csv"
            if not f.exists():
                required.append(str(f))
                continue
            collected[model, variant] = forecasts(f, panel, "test", ("A1", "B1", "history") if variant == "lag" else GROUPS)
    if required and not option.partial:
        raise ValueError(f"Pending predictions: {required}")

    for model in MODELS:
        for variant in LEVELS:
            if (model, variant) in collected:
                results = collected[model, variant]
                summary["news"].append(summarize(results, model, variant, "news", adjusted=model=="tabpfn" and variant=="k3"))
        core = collected.get((model, "k3"))
        if core is None:
            continue
        summary["opening"][model] = subgroup(core, panel)
        for variant in ("lag", "without_rare", "media"):
            item = collected.get((model, variant))
            if item is None:
                continue
            if variant == "lag":
                item = dict(item, loss=dict(core["loss"], **item["loss"]), failures=dict(core["failures"], **item["failures"]),
                            p=dict(core["p"], **item["p"]))
            row = summarize(item, model, variant, "sensitivity", blocks=(20,))
            row["computed_against_k3"] = loss_contrast(core, item, "delta_post")
            summary["sensitivity"].append(row)
        contrasts = [*zip(LEVELS[:-1], LEVELS[1:], strict=True), ("k0", "k3")]
        for a, b in contrasts:
            if (model, a) not in collected or (model, b) not in collected:
                continue
            x, y = collected[model, a], collected[model, b]
            summary["layer_differences"].append(dict(model=model, source=a, target=b,
                                                     b0=loss_contrast(x, y, "B0"),
                                                     post=loss_contrast(x, y, "delta_post")))
    summary["pending"] = required
    target = OUT / ("metrics_partial.json" if option.partial else "metrics.json")
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(summary['news'])} main specifications, {len(summary['sensitivity'])} sensitivity configurations, {len(required)} pending", flush=True)


if __name__ == "__main__":
    main()
