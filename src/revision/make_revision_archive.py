"""Create the revision source bundle and verify every archived member."""

import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from verify_predictions import main as check_predictions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / "output" / "论文修订源稿与复现材料.zip"
DATA = HERE / "data"
PRED = HERE / "predictions"
MANUSCRIPT = HERE / "manuscript"
DEPENDENCIES = (
    "structural_baseline/run_baseline.py",
    "structural_baseline/run_gbdt.py",
    "structural_baseline/run_structural_models.py",
    "structural_baseline/development_brier.csv",
    "thesis_v1/structural_protocol.md",
    "thesis_v1/score_structural.py",
    "thesis_v1/official_news.py",
    "thesis_v1/audit_media.py",
    "thesis_v1/audit_publication_times.py",
    "thesis_v1/official_release_ledger.csv",
    "thesis_v1/news_audit/README.md",
    "thesis_v1/news_audit/common_day_readiness.csv",
    "thesis_v1/news_audit/publication_time_audit.csv",
    "thesis_v1/news_audit/publication_evidence.tsv",
    "thesis_final/build_news_panel.py",
    "thesis_final/build_media_controls.py",
    "thesis_final/fit_news_models.py",
    "thesis_final/analyze_results.py",
    "thesis_final/protocol.json",
    "thesis_final/results/development_logit_k3.csv",
    "thesis_final/results/development_gbdt_k3.csv",
    "thesis_final/results/metrics.json",
)
EVIDENCE = ("official_release_ledger.csv", "official_evidence.csv", "source_audit.json",
            "latent_text_evidence.csv", "latent_text_features.csv", "latent_text_audit.json",
            "rolling_calendar.csv")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def export_calendar():
    panel = DATA / "official_news_panel.csv"
    expected = json.loads((HERE / "protocol.json").read_text())["input_sha256"]["official"]
    if digest(panel) != expected:
        raise ValueError("The panel differs from the frozen revision protocol")
    with panel.open(encoding="utf-8-sig", newline="") as source:
        dates = [r["trade_date"] for r in csv.DictReader(source)]
    (DATA / "rolling_calendar.csv").write_text("trade_date\n" + "\n".join(dates) + "\n")


def paths():
    sources = sorted(MANUSCRIPT.glob("*.tex"))
    referenced = set()
    for source in sources:
        referenced.update(re.findall(r"\{((?:tables|figures)/[^{}]+)\}", source.read_text()))
    yield from sources
    yield from (MANUSCRIPT / name for name in sorted(referenced))
    yield MANUSCRIPT / "fudan_wordmark.png"
    yield from sorted(HERE.glob("*.py"))
    yield HERE / "protocol.json"
    yield from (DATA / name for name in EVIDENCE)
    yield from (ROOT / name for name in DEPENDENCIES)
    yield from sorted((ROOT / "structural_baseline").glob("test_*_predictions.csv"))
    yield from sorted((ROOT / "thesis_final" / "results").glob("test_*.csv"))
    for file in sorted(PRED.iterdir()):
        if file.suffix in (".csv", ".json") and not file.stem.endswith((".checkpoint", "_partial")):
            yield file


def main():
    export_calendar()
    check_predictions()
    entries = {path.relative_to(ROOT).as_posix(): path for path in paths()}
    pending = [p.name for p in entries.values() if p.suffix == ".tex" and "待回填" in p.read_text()]
    if pending:
        raise ValueError(f"Draft placeholders remain in {pending}")
    entries["README.md"] = HERE / "复现说明.md"
    hashes = {name: digest(entries[name]) for name in sorted(entries)}
    manifest = "".join(f"{identity}  {name}\n" for name, identity in hashes.items())
    OUTPUT.parent.mkdir(exist_ok=True)
    temp = OUTPUT.with_suffix(".tmp")
    with ZipFile(temp, mode="w", compression=ZIP_DEFLATED, compresslevel=7) as archive:
        for name in hashes:
            archive.write(entries[name], name)
        archive.writestr("SHA256SUMS.txt", manifest)
    with ZipFile(temp) as archive:
        if archive.namelist() != [*hashes, "SHA256SUMS.txt"] or archive.testzip() is not None:
            raise ValueError("The archive layout or CRC is invalid")
        for name, identity in hashes.items():
            if sha256(archive.read(name)).hexdigest() != identity:
                raise ValueError(f"Failed SHA-256 verification for {name}")
    temp.replace(OUTPUT)
    print(f"{OUTPUT} ({len(entries)} files)")


if __name__ == "__main__":
    main()
