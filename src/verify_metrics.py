"""Verify headline high-range alert numbers from the archived summary JSON.

Adapted for this public copy: the original script recomputed alerts from
per-day prediction files, which are not redistributed here. This version
checks the summary statistics shipped in results/merged/.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
summary = json.loads(
    (ROOT / "results/merged/revision_upgrade/summary.json").read_text(encoding="utf-8")
)
stats = summary["high_range_and_economics"]
ablation = stats["b0_ablation"]
stock = ablation["stock"]["scores"]
stock_open = ablation["stock_open"]["scores"]
print(f"High-range AUC (14 equity/calendar features): {stock['auc']:.4f}")
print(f"High-range AUC (+4 opening features, 18 total): {stock_open['auc']:.4f}")
print(
    f"Brier {stock['brier']:.6f} -> {stock_open['brier']:.6f} "
    f"({1 - stock_open['brier'] / stock['brier']:.2%} lower)"
)
for key in ("mbb_basic", "cbb_basic", "hac_10"):
    interval = ablation["stock_open"]["vs_stock"][key]
    print(f"{key} Brier-difference 95% CI [{interval['ci_low']:.6f}, {interval['ci_high']:.6f}]")
    assert interval["ci_low"] > 0, "interval covers zero"

alerts = stats["alerts"]["logit"]["10"]["B0"]
print(
    f"52-feature logit B0 alerts at 10% target coverage: "
    f"{alerts['alerts']} alerts, {alerts['hits']} hits, "
    f"precision {alerts['precision']:.1%}, recall/capture {alerts['capture']:.1%}"
)
assert (alerts["alerts"], alerts["hits"]) == (41, 29)
print("OK: headline numbers match the archived summary.")
