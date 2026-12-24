"""Build the official-only calendar through 2025 without selecting on newspaper coverage."""
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import file_digest
import json
import re
from pathlib import Path
import sys
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
RESULTS = HERE / "predictions"
START = "2018-01-01"
DEV = "2023-01-01"
TEST = "2023-07-01"
EXTENSION = "2024-07-01"
POST_RELEASE = "2025-07-01"
END = "2026-01-01"
sys.path[:0] = [str(ROOT / "thesis_final"), str(ROOT / "thesis_v1")]

import build_news_panel as base
from official_news import official_rows

MACRO_PERIODS = ("pmi", "gdp", "cpi", "ppi")
SEMANTIC_GROUP = ("growth", "inflation", "communication")
_ORIGINAL_PARSE_OPERATIONS = base.parse_operations


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def numerical_ledger(dates, cutoffs):
    fields = ("publisher", "indicator", "reference_period", "actual", "unit",
              "published_at_cst", "source_url", "time_evidence", "local_document", "value_note")
    rows = []
    identities = set()
    for release in sorted(official_rows(), key=lambda item: (item[5], item[1])):
        if release[1] not in base.INDICATORS:
            continue
        stamp = datetime.fromisoformat(release[5])
        day = base.timeline(dates, cutoffs, stamp)
        if not day:
            continue
        key = release[:3]
        if key in identities:
            raise ValueError(f"Duplicate official first release {key}")
        if urlsplit(release[6]).hostname not in ("www.stats.gov.cn", "www.gov.cn", "app.www.gov.cn"):
            raise ValueError(f"Unexpected data source {release[6]}")
        identities.add(key)
        rows.append({"trade_date": day, **dict(zip(fields, release, strict=True))})
    return rows


def parse_revised_operations(html):
    operations, no_action = _ORIGINAL_PARSE_OPERATIONS(html)
    # From the fixed-rate, quantity-tender format, use the accepted amount.
    for row in base.HTML_ROW.findall(html):
        cells = [base.clean(cell).replace(",", "") for cell in base.HTML_COL.findall(row)]
        if len(cells) != 4:
            continue
        term, rate, bid, accepted = cells
        term = re.fullmatch(r"(\d+)天(?:期)?", term)
        rate = re.fullmatch(r"(\d+(?:\.\d+)?)%", rate)
        amount = re.fullmatch(r"(\d+(?:\.\d+)?)亿元", accepted)
        bid = re.fullmatch(r"(\d+(?:\.\d+)?)亿元", bid)
        if term and rate and bid and amount and float(amount[1]) <= float(bid[1]):
            operations.append(("repo", term[1] + "天", float(amount[1]), float(rate[1])))
    return operations, no_action or "逆回购操作量为零" in base.clean(html[:6000])


def records_by_period(evidence, eligible):
    out = defaultdict(Counter)
    for item in evidence:
        day = item["trade_date"]
        if day in eligible:
            bucket = "training" if day < DEV else "development" if day < TEST else "shared" if day < EXTENSION else "extension"
            out[bucket][item["event_type"]] += 1
            out[day[:4]][item["event_type"]] += 1
    return out


def build():
    DATA.mkdir(exist_ok=True)
    prices = [r for r in base.read_rows(base.STRUCT / "daily_panel.csv") if "2017-12-29" <= r["trade_date"] < END]
    dates = [r["trade_date"] for r in prices]
    cutoffs = [datetime.fromisoformat(d + " 09:00") for d in dates]
    if dates != sorted(set(dates)) or dates[-1] != "2025-12-31":
        raise ValueError("Invalid structured trading calendar")
    releases = numerical_ledger(dates, cutoffs)
    base.write_rows(DATA / "official_release_ledger.csv", releases)
    # These settings apply only to this process. The original pipeline stays reproducible.
    base.STAGE, base.END, base.parse_operations = DATA, END, parse_revised_operations
    features = defaultdict(lambda: dict.fromkeys(base.NEWS_FIELDS, 0.0))
    documents = defaultdict(set)
    evidence = []
    base.numeric_releases(features, documents, evidence, dates, cutoffs)
    quality = base.policy_releases(features, documents, evidence, dates, cutoffs)

    curves, curve_dates = base.lag_curves()
    rows = []
    cutoff = dict(zip(dates, cutoffs, strict=True))
    eligible = set(dates[1:])
    for price in prices[1:]:
        day = price["trade_date"]
        if price["stock_history_date"] not in cutoff or price["bond_curve_date"] >= day:
            raise ValueError(f"Unavailable prior information on {day}")
        j = bisect_left(curve_dates, price["bond_curve_date"]) - 1
        assert curve_dates[j] == price["bond_curve_prev_date"]
        earlier = {key: value for m in base.TERMS for key, value in (
            (f"lag_yield_{m}y", curves[curve_dates[j]][m]),
            (f"lag_yield_{m}y_change_1", curves[curve_dates[j]][m] - curves[curve_dates[j-1]][m]),
            (f"lag_yield_{m}y_change_5", curves[curve_dates[j]][m] - curves[curve_dates[j-5]][m]),
        )}
        values = features[day]
        for group in base.THEMES:
            values[f"news_{group}_documents"] = len(documents[day, group])
        for group in SEMANTIC_GROUP:
            count = values[f"text_comparable_{group}"]
            if count:
                values[f"text_novelty_{group}"] /= count
        rows.append(dict(price, **earlier, **values))

    past_stock = {r["trade_date"]:r["stock_history_date"] for r in rows}
    for item in evidence:
        day = item["trade_date"]
        at = datetime.fromisoformat(item["published_at"])
        assert cutoff[past_stock[day]] <= at < cutoff[day]
    count = records_by_period(evidence, eligible)
    for year in ("2024", "2025"):
        for label, name in base.INDICATORS.items():
            expected = 4 if name == "gdp" else 12
            if count[year][label] != expected:
                raise ValueError(f"{year} {name} has {count[year][label]} releases, expected {expected}")

    splits = Counter("training" if r["trade_date"] < DEV else "development" if r["trade_date"] < TEST
                     else "shared" if r["trade_date"] < EXTENSION else "extension" for r in rows)
    old = {r["trade_date"]:r for r in base.read_rows(ROOT / "thesis_final/data/official_news_panel.csv")}
    for new in rows:
        before = old.get(new["trade_date"])
        if before:
            for feature in ("up", *base.NEWS_FIELDS):
                if float(new[feature]) != float(before[feature]):
                    raise ValueError(f"Official feature drift on {new['trade_date']} in {feature}")
    base.write_rows(DATA / "official_news_panel.csv", rows)
    base.write_rows(DATA / "official_evidence.csv", sorted(evidence, key=lambda row: (row["published_at"], row["event_type"])))
    holdout = [r for r in rows if r["trade_date"] >= TEST]
    audit = {
        "splits": dict(splits),
        "dates": {k: [next(r["trade_date"] for r in rows if r["trade_date"] >= begin),
                      next(r["trade_date"] for r in reversed(rows) if r["trade_date"] < end)]
                  for k, begin, end in (("training",START,DEV),("development",DEV,TEST),("shared",TEST,EXTENSION),("extension",EXTENSION,END))},
        "release_counts": dict(count),
        "policy_parsing": dict(quality),
        "policy_format_update": "Use the accepted amount and operation rate from four-column repo tables; identify explicit zero allotment.",
        "coverage": {
            "holdout": len(holdout),
            "2025_h2": sum(r["trade_date"] >= POST_RELEASE for r in holdout),
            "all_news_zero": sum(all(float(r[key]) == 0 for key in base.NEWS_FIELDS) for r in holdout),
            "no_monthly_quarterly_stat": sum(all(r[f"release_{key}_count"] == 0 for key in MACRO_PERIODS) for r in holdout),
            "no_stat_or_communication": sum(r["news_communication_documents"] == 0 and
                                     all(r[f"release_{key}_count"] == 0 for key in MACRO_PERIODS) for r in holdout),
        },
    }
    (DATA / "source_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    print(json.dumps({"splits":splits,"coverage":audit["coverage"],"2025":count["2025"]},ensure_ascii=False),flush=True)


def freeze():
    path = HERE / "protocol.json"
    if path.exists():
        raise ValueError("Existing revision protocol requires checksum-preserving reuse")
    panel = DATA / "official_news_panel.csv"
    plan = {
        "frozen_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "design_status": "revision after observing v1 241-day results; chronological historical out-of-sample test, not live preregistration",
        "training": [START, DEV],
        "development": [DEV, TEST],
        "evaluation": [TEST, END],
        "new_dates": [EXTENSION, END],
        "post_publication": [POST_RELEASE, END],
        "news_cutoff": "09:00 Asia/Shanghai",
        "window": 1000,
        "refit": 21,
        "primary": "TabPFN-v2 common official dates, 34-feature k3, B0 minus B1 Brier loss; primary estimate and 95% interval for 2024-07 to 2025-12",
        "comparisons": ["common-period and expanded pooled estimates", "2025 H2 after model release",
                        "secondary A0-A1 and before-after difference", "same-date Logit and GBDT", "media intersection as v1 supplement"],
        "primary_delta": 0.001,
        "bootstrap": {"reps": 5000, "seed": 20261102, "blocks": [20, 10, 40], "method": "paired moving-block basic"},
        "cpa": {"lags": [10,20], "instruments": ["constant","absolute opening gap / past 20-trading-day stock volatility",
                    "NBS first release event or PBOC committee/report", "past 20 days of 10Y yield movement"], "standardize": "2023H1 development moments"},
        "calibration": {"method": "Platt, L2 C=1; fit separately to B0 and B1",
                        "minimum_history": 84, "maximum_history": 126, "refit": 21},
        "decision": {"levels": [0.45,0.55], "cost_bp": [0,5,10], "risk_free": 0, "benchmark":"index open-to-close proxy with long/cash"},
        "representations": {"factors":"fixed level average, 10Y-1Y slope, 2x5Y-1Y-10Y butterfly, on levels and 1,5-curve differences; PCA-9 fit only on training rows",
              "events": "past 1-3 trading days with exp(-j/2) decay and same-day announcement x standardized opening gap",
              "semantic": "Chinese semantic cosine novelty against latest 4 comparable prior releases; same-date comparisons on unchanged panel",
              "rate_proxy": "include only if timestamps and continuous market coverage are independently verified"},
        "brier_bins":[0.0,0.4,0.45,0.5,0.55,0.6,1.0],
        "input_sha256":{"official":sha(panel)},
        "source_correction":"2025 four-column repo layout parsed before retaining any forecast from the revision.",
        "provenance":{"v1_ledger":sha(ROOT/"thesis_v1/official_release_ledger.csv"),
                      "official_release_ledger":sha(DATA/"official_release_ledger.csv"),
                      "official_evidence":sha(DATA/"official_evidence.csv")},
        "logit_c": {},
    }
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    print("Revision protocol fixed", plan["frozen_at"], plan["input_sha256"]["official"], flush=True)


if __name__ == "__main__":
    build()
    if not (HERE / "protocol.json").exists():
        freeze()
