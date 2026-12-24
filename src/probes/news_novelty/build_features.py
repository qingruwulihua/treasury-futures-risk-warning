"""Build date-safe newspaper controls and one novelty feature for each stock session."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIG = HERE / "protocol.json"
RESULTS = HERE / "results"


@dataclass(frozen=True)
class Article:
    edition: date
    text: str


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", html.unescape(text)).lower().split())


def term_regex(phrases: list[str]) -> re.Pattern:
    phrases = sorted({phrase.lower() for phrase in phrases}, key=lambda s: (-len(s), s))
    return re.compile("|".join(re.escape(phrase) for phrase in phrases))


def term_counts(patterns: dict[str, re.Pattern], text: str) -> dict[str, int]:
    return {topic: len(set(regex.findall(text))) for topic, regex in patterns.items()}


def select_topic(title: str, lead: str, patterns: dict[str, re.Pattern], min_lead: int) -> str | None:
    counts = term_counts(patterns, title)
    winner = max(counts, key=counts.__getitem__)
    if counts[winner] > 0:
        return winner
    counts = term_counts(patterns, lead)
    winner = max(counts, key=counts.__getitem__)
    return winner if counts[winner] >= min_lead else None


def token_text(text: str) -> str:
    masked = re.sub(r"\d+(?:[.,]\d+)*", "数", text)
    return re.sub(r"[^\u3400-\u9fffA-Za-z]+", " ", masked).strip()


def scan_editions(path: Path, settings: dict, start: date, last: date):
    rules = settings["text"]
    topics = rules["topic_order"]
    patterns = {topic: term_regex(rules["topic_terms"][topic]) for topic in topics}
    tone_up = term_regex(rules["tone"]["positive"])
    tone_down = term_regex(rules["tone"]["negative"])
    documents = {topic: [] for topic in topics}
    issues = defaultdict(Counter)
    last_date = None
    seen_links, seen_text = set(), set()
    raw, duplicate = 0, 0
    csv.field_size_limit(20_000_000)
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"日期", "标题", "链接", "内容"}.issubset(reader.fieldnames or []):
            raise ValueError("Unexpected newspaper archive columns.")
        for row in reader:
            edition = date(*map(int, row["日期"].strip().replace("-", "/").split("/")))
            if last_date and edition < last_date:
                raise ValueError("Edition dates must be in chronological order.")
            if edition < start:
                continue
            if edition > last:
                break
            if edition != last_date:
                seen_links, seen_text = set(), set()
                last_date = edition

            raw += 1
            title = normalized(row["标题"])
            lead = normalized(row["内容"][:rules["body_chars"]])
            link = row["链接"].strip()
            key = (title, lead)
            if (link and link in seen_links) or key in seen_text:
                duplicate += 1
                continue
            if link:
                seen_links.add(link)
            seen_text.add(key)
            issue = issues[edition]
            issue["all"] += 1
            topic = select_topic(title, lead[:rules["title_fallback_lead_chars"]],
                                 patterns, rules["minimum_lead_topic_hits"])
            if topic is None:
                continue
            text = f"{title} {lead}"
            cleaned = token_text(text)
            if not cleaned:
                raise ValueError("A classified macro article has no usable characters.")
            documents[topic].append(Article(edition, cleaned))
            issue[topic] += 1
            issue["tone_up"] += len(tone_up.findall(text))
            issue["tone_down"] += len(tone_down.findall(text))
    if not issues:
        raise ValueError("No newspaper issues found in the configured interval.")
    counts = {"scoped_source_rows": raw, "same_issue_duplicates_removed": duplicate,
              "scoped_unique_articles": sum(issue["all"] for issue in issues.values())}
    return documents, issues, counts


def measure_novelty(documents: dict, issues: dict, settings: dict, first_signal_date: date) -> dict:
    calendar = settings["calendar"]
    vocabulary_start = date.fromisoformat(calendar["vocabulary_start"])
    vocabulary_end = date.fromisoformat(calendar["vocabulary_end_exclusive"])
    if vocabulary_end > first_signal_date - timedelta(days=calendar["history_days"]):
        raise ValueError("The vocabulary window overlaps the earliest novelty reference pool.")
    reference_days = calendar["history_days"]
    corpus = [a.text for batch in documents.values() for a in batch
              if vocabulary_start <= a.edition < vocabulary_end]
    params = dict(settings["text"]["vectorizer"])
    params["ngram_range"] = tuple(params["ngram_range"])
    vectorizer = TfidfVectorizer(**params)
    vectorizer.fit(corpus)

    scores = Counter()
    for topic, batch in documents.items():
        articles = [a for a in batch if a.edition >= first_signal_date - timedelta(days=reference_days)]
        scores[f"{topic}_eligible"] = sum(a.edition >= first_signal_date for a in articles)
        if not articles:
            continue
        ordinals = np.array([a.edition.toordinal() for a in articles])
        matrix = vectorizer.transform([a.text for a in articles])
        nonempty = matrix.getnnz(axis=1) > 0
        boundaries = np.r_[0, np.flatnonzero(np.diff(ordinals)) + 1, len(ordinals)]
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            edition = articles[left].edition
            if edition < first_signal_date:
                continue
            first = np.searchsorted(ordinals, ordinals[left] - reference_days)
            reference_rows = np.flatnonzero(nonempty[first:left]) + first
            incoming_rows = np.flatnonzero(nonempty[left:right]) + left
            if not len(reference_rows) or not len(incoming_rows):
                continue
            if not (
                (ordinals[reference_rows] >= ordinals[left] - reference_days).all()
                and (ordinals[reference_rows] < ordinals[left]).all()
            ):
                raise ValueError("Novelty comparator is outside its point-in-time range.")
            similarity = matrix[incoming_rows] @ matrix[reference_rows].T
            nearest = similarity.max(axis=1).toarray().ravel()
            novelty = 1 - np.clip(nearest, 0, 1)
            issue = issues[edition]
            issue["novelty_sum"] += float(novelty.sum())
            issue["scored"] += len(novelty)
            issue["reference_count_sum"] += int(len(reference_rows) * len(novelty))
            scores[f"{topic}_compared"] += len(novelty)

    return {"vocabulary_articles": len(corpus), "vocabulary_features": len(vectorizer.vocabulary_),
            "nominal_latest_vocabulary_day": str(vocabulary_end - timedelta(days=1)),
            "scored_macro_articles_by_topic": dict(scores)}


def assemble_features(panel: pd.DataFrame, issues: dict, settings: dict):
    rows, missing_editions = [], set()
    topics = settings["text"]["topic_order"]
    names = [*settings["features"]["conventional"], settings["features"]["novelty"]]
    for current, previous in panel.itertuples(index=False, name=None):
        cutoff, since = date.fromisoformat(current), date.fromisoformat(previous)
        if since >= cutoff:
            raise ValueError(f"Unexpected previous stock date for {current}.")
        days = [since + timedelta(days=j) for j in range((cutoff - since).days)]
        present = [d for d in days if d in issues]
        missing = set(days).difference(present)
        missing_editions.update(missing)
        data = Counter()
        for d in present:
            data.update(issues[d])
        count = sum(data[topic] for topic in topics)
        up, down = data["tone_up"], data["tone_down"]
        compared = data["scored"]
        row = {
            "trade_date": current, "preceding_stock_session": previous,
            "latest_edition_used": str(max(present)) if present else None,
            "expected_edition_days": len(days), "observed_edition_days": len(present),
            "complete_editions": not missing, "macro_articles": count, "novelty_articles": compared,
            "ed_log_article_count": np.log1p(data["all"]),
            "ed_log_macro_count": np.log1p(count),
            **{f"ed_log_{topic}_count": np.log1p(data[topic]) for topic in topics},
            "ed_tone": (up - down) / (1 + up + down),
            "ed_log_tone_hits": np.log1p(up + down),
            "ed_log_average_reference_count": np.log1p(data["reference_count_sum"] / compared) if compared else 0,
            "ed_log_scored_count": np.log1p(compared),
            "ed_mean_novelty": data["novelty_sum"] / compared if compared else np.nan,
        }
        if missing:
            row.update(dict.fromkeys(names, np.nan))
        rows.append(row)
    features = pd.DataFrame(rows)
    latest = features["latest_edition_used"].dropna()
    if not latest.lt(features.loc[latest.index, "trade_date"]).all():
        raise ValueError("An edition date is not strictly prior to prediction.")
    return features, sorted(map(str, missing_editions))


def build() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    panel_path = ROOT / config["data"]["thesis_panel"]
    panel = pd.read_csv(panel_path, usecols=["trade_date", "stock_history_date"])
    panel = panel[["trade_date", "stock_history_date"]]
    if panel["trade_date"].duplicated().any() or not panel["trade_date"].is_monotonic_increasing:
        raise ValueError("The thesis stock dates are not unique and ordered.")
    first_signal = date.fromisoformat(panel["stock_history_date"].min())
    last = date.fromisoformat(panel["trade_date"].max()) - timedelta(days=1)
    source = ROOT / config["data"]["edition_csv"]
    start = date.fromisoformat(config["calendar"]["vocabulary_start"])
    documents, issues, counts = scan_editions(source, config, start, last)
    print(f"Read {counts['scoped_source_rows']:,} source rows, fitting the frozen 2016–2017 text representation.",
          flush=True)
    novelty = measure_novelty(documents, issues, config, first_signal)
    features, gaps = assemble_features(panel, issues, config)
    audit = {
        "source_sha256": digest(source),
        "panel_sha256": digest(panel_path),
        "protocol_sha256": digest(CONFIG),
        "scoped_first_edition": str(min(issues)),
        "scoped_last_edition": str(max(issues)),
        **counts, **novelty,
        "session_rows": len(features),
        "incomplete_issue_dates": gaps,
        "incomplete_stock_sessions": features.loc[~features["complete_editions"], "trade_date"].tolist(),
        "complete_sessions_without_scored_novelty": int(
            (features["complete_editions"] & features["ed_mean_novelty"].isna()).sum()
        ),
        "edition_and_reference_date_checks": "passed",
    }
    RESULTS.mkdir(exist_ok=True)
    temp = RESULTS / "news_features.tmp.csv"
    features.to_csv(temp, index=False, float_format="%.15g")
    temp.replace(RESULTS / "news_features.csv")
    audit["feature_sha256"] = digest(RESULTS / "news_features.csv")
    temp_audit = RESULTS / "news_audit.tmp.json"
    temp_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp_audit.replace(RESULTS / "news_audit.json")
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    build()
