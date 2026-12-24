"""Package the completed manuscript, protocol, evidence, code and forecasts."""

import csv
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


THESIS = Path(__file__).resolve().parent
ROOT = THESIS.parent
RESULTS = THESIS / "results"
OUTPUT = THESIS / "output"

SOURCES = (
    "structural_baseline/run_baseline.py",
    "structural_baseline/run_gbdt.py",
    "structural_baseline/run_structural_models.py",
    "structural_baseline/development_brier.csv",
    "thesis_v1/structural_protocol.md",
    "thesis_v1/score_structural.py",
    "thesis_v1/official_news.py",
    "thesis_v1/audit_media.py",
    "thesis_v1/audit_source_pairs.py",
    "thesis_v1/check_independent_archive.py",
    "thesis_v1/build_news_audit.py",
    "thesis_v1/official_release_ledger.csv",
    "thesis_v1/news_audit/README.md",
    "thesis_v1/news_audit/common_day_readiness.csv",
    "thesis_v1/news_audit/publication_time_audit.csv",
    "thesis_v1/news_audit/publication_evidence.tsv",
    "thesis_v1/news_audit/independent_archive_summary.csv",
    "thesis_final/protocol.json",
    "thesis_final/data/news_evidence_ledger.csv",
    "thesis_final/data/news_features.json",
)
EXTENSIONS = {".tex", ".png", ".pdf"}


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def export_effects(result):
    out = RESULTS / "paired_effects.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        rows = csv.writer(handle)
        rows.writerow(("experiment", "model", "variant", "n", "effect", "block_length",
                       "confidence", "estimate", "low", "high"))
        for key in ("structural", "news", "sensitivity"):
            for spec in result[key]:
                adjusted = key == "news" and spec["model"] == "tabpfn" and spec["variant"] == "k3"
                for name, intervals in spec["effects"].items():
                    for length, ci in intervals.items():
                        rows.writerow((key, spec["model"], spec["variant"], spec["n"], name, length,
                                       1 - 0.05 / (3 if adjusted else 1),
                                       ci["estimate"], ci["low"], ci["high"]))
    return out


def main():
    metrics = RESULTS / "metrics.json"
    result = json.loads(metrics.read_text(encoding="utf-8"))
    if result["pending"] or [len(result[k]) for k in ("structural", "news", "sensitivity")] != [3, 12, 7]:
        raise ValueError("The archive requires all frozen model configurations")
    protocol = json.loads((THESIS / "protocol.json").read_text(encoding="utf-8"))
    for script, expected in protocol["code_sha256"].items():
        if sha(THESIS / script) != expected:
            raise ValueError(f"Frozen script checksum differs for {script}")
    for name, expected in protocol["input_sha256"].items():
        if sha(THESIS / "data" / f"{name}_news_panel.csv") != expected:
            raise ValueError(f"Frozen input checksum differs for {name}")

    files = [ROOT / name for name in SOURCES]
    files.extend(THESIS.glob("*.py"))
    files.extend(THESIS.glob("*.md"))
    files.extend(p for p in (THESIS / "manuscript").rglob("*") if p.suffix in EXTENSIONS)
    files.extend((ROOT / "structural_baseline").glob("test_*_predictions.csv"))
    files.extend(RESULTS / f"test_{row['model']}_{row['variant']}.csv" for row in result["news"] + result["sensitivity"])
    files.extend([metrics, export_effects(result)])
    files.extend(RESULTS.glob("development_logit_*_grid.json"))
    files.extend(RESULTS / f"development_{k}_k3.csv" for k in ("logit", "gbdt"))

    OUTPUT.mkdir(exist_ok=True)
    destination = OUTPUT / "论文源稿与复现材料.zip"
    staging = destination.with_suffix(".tmp")
    manifest = []
    with ZipFile(staging, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(set(files)):
            relative = path.relative_to(ROOT).as_posix()
            archive.write(path, relative)
            manifest.append(f"{sha(path)}  {relative}")
        archive.writestr("SHA256SUMS.txt", "\n".join(manifest) + "\n")
    with ZipFile(staging) as archive:
        corrupt = archive.testzip()
        if corrupt:
            raise ValueError(f"Corrupt archive member {corrupt}")
    staging.replace(destination)
    print(f"{destination.name}: {len(manifest)} verified entries, {destination.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
