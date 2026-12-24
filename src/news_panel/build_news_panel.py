"""Build the official-news design on the audited common trading calendar."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from datetime import datetime, timedelta
from html import unescape
import csv
import json
import math
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STAGE = ROOT / "thesis_v1"
STRUCT = ROOT / "structural_baseline"
PBC = ROOT / "人民银行与中国货币网"
NBS = ROOT / "国家统计局"
DATA = HERE / "data"
BEGIN = "2018-01-01"
DEV = "2023-01-01"
TEST = "2023-07-01"
END = "2024-07-01"
TERMS = (1, 3, 5, 7, 10)
INDICATORS = {"制造业PMI": "pmi", "GDP当季同比": "gdp", "CPI同比": "cpi", "PPI同比": "ppi"}
THEMES = ("growth", "inflation", "operations", "communication")
COMMUNICATION = {"货币政策执行报告", "货币政策委员会例会"}
WATCH = {"growth": "经济增长|经济运行|经济回升|有效需求|内需|经济恢复|稳增长",
         "prices": "物价|通胀|通货膨胀|价格水平|价格总水平",
         "jobs": "就业|劳动市场",
         "support": "逆周期调节|加大支持|降准|降息|扩大内需|稳增长|适度宽松"}
K1 = [f"news_{group}_documents" for group in THEMES]
K2 = [f"release_{slug}_{field}" for slug in INDICATORS.values() for field in ("count", "value", "change")]
K2 += ["omo_repo7_log_amount", "omo_repo7_rate", "omo_repo7_rate_change_bp", "omo_mlf_changed_bp",
       "omo_no_operation", "omo_operations_other_term", "omo_missing_extraction", "rare_rate_action"]
K3 = ["text_novelty_growth", "text_novelty_inflation", "text_novelty_communication",
      "text_comparable_growth", "text_comparable_inflation", "text_comparable_communication"]
K3 += [f"policy_change_{key}" for key in WATCH]
NEWS_FIELDS = K1 + K2 + K3
CSV_TIMESTAMP = re.compile(r"20\d\d-\d\d-\d\d \d\d:\d\d(?::\d\d)?")
TAG = re.compile(r"<[^>]*>")
HTML_ROW = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.I | re.S)
HTML_COL = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.I | re.S)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def clean(html):
    return "".join(unescape(TAG.sub("", html)).split())


def paragraphs(html):
    return [x for p in re.findall(r"<p\b[^>]*>(.*?)</p>", html, re.I | re.S) if len(x := clean(p)) >= 12]


def official_content(path, publisher):
    if not path.is_file():
        return "", []
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if publisher == "人民银行":
        m = re.search(r'<div\s+id="zoom"[^>]*>(.*?)(?:</td>|<style)', text, re.S)
        # Operation tables can contain their own table cells in the main area.
        zoom = text.find('id="zoom" class="zoom1"')
        if zoom >= 0:
            end = text.find('<style', zoom)
            return text[zoom:end if end >= 0 else len(text)], paragraphs(m.group(1) if m else text[zoom:])
        return "", []
    start = re.search(r'<div\s+class=["\']?TRS_Editor', text, re.I)
    if not start:
        return "", []
    body = text[start.start():]
    return body, paragraphs(body)[:5]


def parse_operations(html):
    """Read allotments in 100m CNY, keyed by the disclosed tool and tenor."""
    text = clean(html[:6000])
    no_action = bool(re.search(r"不开展(?:公开市场)?(?:逆回购)?操作|未开展(?:公开市场)?(?:逆回购)?操作", text))
    results = []
    for raw in HTML_ROW.findall(html):
        cells = [clean(c).replace(",", "") for c in HTML_COL.findall(raw)]
        if len(cells) != 3:
            continue
        tenor, size, rate = cells
        term = re.fullmatch(r"(\d+)(天|个月|月|年)(?:期)?", tenor)
        amount = re.fullmatch(r"(\d+(?:\.\d+)?)亿元", size)
        interest = re.fullmatch(r"(\d+(?:\.\d+)?)%", rate)
        if term and amount and interest:
            n, unit = term.groups()
            tool = "repo" if unit == "天" else "mlf"
            results.append((tool, n + unit, float(amount[1]), float(interest[1])))
    return results, no_action


def timeline(dates, cutoffs, stamp):
    position = bisect_right(cutoffs, stamp)
    return dates[position] if 0 < position < len(dates) else ""


def tokens(text):
    text = re.sub(r"\d+(?:\.\d+)?", "数", text)
    text = re.sub(r"[^\u4e00-\u9fff]", "", text)
    return {text[i:i + 3] for i in range(len(text) - 2)}


def novelty(new, history):
    if not new or not history:
        return None
    return 1 - max(len(new & old) / len(new | old) for old in history)


def evidence_row(topic, kind, period, stamp, day, source, value="", baseline="", unit="", detail=""):
    return dict(trade_date=day, published_at=stamp.isoformat(sep=" "), topic=topic, event_type=kind,
                reference_period=period, value=value, prior=baseline, unit=unit, source_url=source, evidence=detail)


def numeric_releases(features, documents, evidence, dates, cutoffs):
    history = {}
    grouped_text = defaultdict(lambda: deque(maxlen=4))
    releases = sorted((r for r in read_rows(STAGE / "official_release_ledger.csv") if r["indicator"] in INDICATORS),
                      key=lambda r: (datetime.fromisoformat(r["published_at_cst"]), r["indicator"]))
    for record in releases:
        indicator = record["indicator"]
        slug = INDICATORS[indicator]
        topic = "growth" if slug in ("gdp", "pmi") else "inflation"
        stamp = datetime.fromisoformat(record["published_at_cst"])
        day = timeline(dates, cutoffs, stamp)
        value = float(record["actual"])
        previous = history.get(indicator)
        history[indicator] = value
        if not day:
            continue
        row = features[day]
        row[f"release_{slug}_count"] += 1
        row[f"release_{slug}_value"] = value
        if previous is not None:
            row[f"release_{slug}_change"] = value - previous
        link = record["source_url"]
        documents[day, topic].add(link)
        _, ps = official_content(ROOT / record["local_document"], "国家统计局") if record["local_document"] else ("", [])
        current = tokens("".join(ps)[:1200])
        if current:
            distance = novelty(current, grouped_text[indicator])
            if distance is not None:
                row[f"text_novelty_{topic}"] += distance
                row[f"text_comparable_{topic}"] += 1
            grouped_text[indicator].append(current)
        evidence.append(evidence_row(topic, indicator, record["reference_period"], stamp, day, link, value,
                                     "" if previous is None else previous, record["unit"], record["time_evidence"]))


def policy_releases(features, documents, evidence, dates, cutoffs):
    rate_history = {}
    changed_events = defaultdict(set)
    reference = defaultdict(lambda: deque(maxlen=4))
    previous_policy = {}
    quality = Counter()
    index = [r for r in read_rows(PBC / "文件索引.csv") if r["类别"] in COMMUNICATION | {"公开市场业务交易公告"}
             and CSV_TIMESTAMP.fullmatch(r["网页显示时间"]) and r["网页显示时间"][:10] < END]
    index.sort(key=lambda r: r["网页显示时间"])
    for record in index:
        kind = record["类别"]
        stamp = datetime.fromisoformat(record["网页显示时间"])
        day = timeline(dates, cutoffs, stamp)
        source = record["来源网址"]
        body, ps = official_content(PBC / record["本地相对路径"], "人民银行")
        if kind in COMMUNICATION:
            if not day:
                continue
            row = features[day]
            documents[day, "communication"].add(source)
            text = "".join(ps[:8])[:6000]
            terms = tokens(text)
            distance = novelty(terms, reference[kind])
            if distance is not None:
                row["text_novelty_communication"] += distance
                row["text_comparable_communication"] += 1
            if terms:
                reference[kind].append(terms)
                # Normalize by character count and compare the same document type.
                focus = re.split(r"下一阶段|下阶段", text, maxsplit=1)[-1]
                now = {k: 1000 * len(re.findall(pattern, focus)) / max(len(focus), 1) for k, pattern in WATCH.items()}
                if kind in previous_policy:
                    for key, value in now.items():
                        row[f"policy_change_{key}"] += value - previous_policy[kind][key]
                previous_policy[kind] = now
            else:
                quality["policy_text_missing"] += 1
            evidence.append(evidence_row("communication", kind, stamp.date().isoformat(), stamp, day, source))
            continue

        operations, no_action = parse_operations(body)
        if day:
            row = features[day]
            documents[day, "operations"].add(source)
            quality["omo_documents"] += 1
            if no_action:
                row["omo_no_operation"] += 1
                quality["omo_explicit_no_action"] += 1
            if not operations and not no_action:
                row["omo_missing_extraction"] += 1
                quality["omo_unparsed"] += 1
            if not operations:
                label = "明确无操作" if no_action else "未提取表格事实"
                evidence.append(evidence_row("operations", label, stamp.date().isoformat(), stamp, day, source))
        for tool, tenor, amount, rate in operations:
            previous = rate_history.get((tool, tenor))
            rate_history[tool, tenor] = rate
            if not day:
                continue
            change = 0 if previous is None else round(100 * (rate - previous), 9)
            if tool == "repo" and tenor == "7天":
                row["omo_repo7_log_amount"] += math.log1p(amount)
                row["omo_repo7_rate"] = rate
                row["omo_repo7_rate_change_bp"] += change
            else:
                row["omo_operations_other_term"] += 1
                if tool == "mlf":
                    row["omo_mlf_changed_bp"] += change
            if change and (tool == "mlf" or tenor == "7天"):
                changed_events[(tool, tenor)].add(day)
            evidence.append(evidence_row("operations", tool + "_" + tenor, stamp.date().isoformat(), stamp,
                                         day, source, rate, "" if previous is None else previous, "%",
                                         f"操作量{amount:g}亿元，较同品种期限上次中标利率变动{change:g}bp"))

    positions = {day: i for i, day in enumerate(dates)}
    for series in changed_events.values():
        event_positions = sorted(positions[day] for day in series)
        for p in event_positions:
            if p >= 253 and bisect_left(event_positions, p) - bisect_left(event_positions, p - 252) <= 5:
                features[dates[p]]["rare_rate_action"] += 1
    return quality


def lag_curves():
    candidates = sorted(ROOT.glob("中债国债收益率情况表*/BND_TreasYield.csv"))
    if len(candidates) != 1:
        raise ValueError("Expected one historical Treasury curve source")
    curves = {}
    for row in read_rows(candidates[0]):
        if row["Cvtype"] == "1":
            values = curves.setdefault(row["Trddt"], {})
            if row["Yield"] and float(row["Yeartomatu"]) in TERMS:
                values[int(float(row["Yeartomatu"]))] = float(row["Yield"])
    return curves, sorted(curves)


def build():
    DATA.mkdir(exist_ok=True)
    prices = [r for r in read_rows(STRUCT / "daily_panel.csv") if "2017-12-29" <= r["trade_date"] < END]
    dates = [r["trade_date"] for r in prices]
    cutoffs = [datetime.fromisoformat(d + " 09:00") for d in dates]
    audited = {r["trade_day"] for r in read_rows(STAGE / "news_audit/common_day_readiness.csv") if r["conservative_candidate"] == "1"}
    features = defaultdict(lambda: dict.fromkeys(NEWS_FIELDS, 0.0))
    evidence = []
    documents = defaultdict(set)
    numeric_releases(features, documents, evidence, dates, cutoffs)
    quality = policy_releases(features, documents, evidence, dates, cutoffs)
    curves, curve_dates = lag_curves()
    rows = []
    for base in prices:
        d = base["trade_date"]
        if d not in audited:
            continue
        j = bisect_left(curve_dates, base["bond_curve_date"]) - 1
        lagged = {f"lag_{m}": v for term in TERMS for m, v in [
            (f"yield_{term}y", curves[curve_dates[j]][term]),
            (f"yield_{term}y_change_1", curves[curve_dates[j]][term] - curves[curve_dates[j - 1]][term]),
            (f"yield_{term}y_change_5", curves[curve_dates[j]][term] - curves[curve_dates[j - 5]][term]),
        ]}
        assert curve_dates[j] == base["bond_curve_prev_date"] and curve_dates[j] < d
        values = features[d]
        for group in THEMES:
            values[f"news_{group}_documents"] = len(documents[d, group])
        for group in ("growth", "inflation", "communication"):
            if values[f"text_comparable_{group}"]:
                values[f"text_novelty_{group}"] /= values[f"text_comparable_{group}"]
        rows.append(dict(base, **lagged, **values))
    splits = Counter("train" if r["trade_date"] < DEV else "development" if r["trade_date"] < TEST else "test" for r in rows)
    if splits != {"train": 1143, "development": 118, "test": 241}:
        raise ValueError(f"Unexpected common sample: {splits}")
    by_date = dict(zip(dates, cutoffs, strict=True))
    for e in evidence:
        at = datetime.fromisoformat(e["published_at"])
        day = e["trade_date"]
        assert by_date[prices[dates.index(day)]["stock_history_date"]] <= at < by_date[day]
    write_rows(DATA / "official_news_panel.csv", rows)
    write_rows(DATA / "news_evidence_ledger.csv", sorted(evidence, key=lambda r: (r["published_at"], r["event_type"])))
    stats = {"splits": dict(splits), "records": len(evidence), "records_by_type": dict(Counter(r["event_type"] for r in evidence)),
             "quality": dict(quality), "features": {"k0": [], "k1": K1, "k2": K1 + K2, "k3": NEWS_FIELDS},
             "nonzero_train": {key: sum(r[key] != 0 and r["trade_date"] < DEV for r in rows) for key in NEWS_FIELDS},
             "nonzero_test": {key: sum(r[key] != 0 and r["trade_date"] >= TEST for r in rows) for key in NEWS_FIELDS}}
    (DATA / "news_features.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    build()
