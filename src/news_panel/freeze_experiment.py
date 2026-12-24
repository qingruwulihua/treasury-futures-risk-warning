"""Record the news analysis specification before obtaining held-out predictions."""

from datetime import datetime
import json

from fit_news_models import DATA, HERE, OUT, PANELS, VARIANTS, sha256


def main():
    path = HERE / "protocol.json"
    if path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
    else:
        versions = ("k0", "k1", "k2", "k3", "lag", "without_rare")
        choices = {v: json.loads((OUT / f"development_logit_{v}_grid.json").read_text())["selected"] for v in versions}
        current = {
            "frozen_at_Asia_Shanghai": datetime.now().isoformat(timespec="seconds"),
            "split": {"initial": ["2018-01-01", "2022-12-31"], "development": ["2023-01-01", "2023-06-30"],
                      "holdout": ["2023-07-01", "2024-06-30"]},
            "common_calendar": "Conservative candidate from two-outlet pre-audit, 1143/118/241 dates. Official-source main model.",
            "time": "[09:00 previous trading day, 09:00 current day) Asia/Shanghai; bond record date strictly before stock day.",
            "rolling_window": 1000, "refit_every": 21, "historical_frequency_window": 250,
            "scoring": {"primary": "Brier", "delta_practical": 0.001, "family": ["delta_post", "delta_pre", "D"],
                        "bootstrap_type": "paired moving block basic", "B": 5000, "block_lengths": [20, 10, 40],
                        "family_alpha": 0.05, "seed": 20261102},
            "model": {"primary": "TabPFN-v2.0.9, fixed default classifier checkpoint, 4 ensembles, seed 20261102",
                      "sensitivity": "Logit and GBDT on same days, newspaper counts with date-only conservative availability, bond one-curve lag, remove rare rates",
                      "gbdt": {"trees": 100, "depth": 2, "rate": 0.05, "leaf_minimum": 30}},
            "variants": VARIANTS,
            "input_sha256": {"official": sha256(PANELS["official"])},
            "code_sha256": {name: sha256(HERE / name) for name in ("build_news_panel.py", "fit_news_models.py", "build_media_controls.py")},
            "logit_c": choices,
        }
    grid = OUT / "development_logit_media_grid.json"
    if grid.exists() and "media" not in current["input_sha256"]:
        current["input_sha256"]["media"] = sha256(PANELS["media"])
        current["logit_c"]["media"] = json.loads(grid.read_text())["selected"]
        current["media_frozen_at_Asia_Shanghai"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    print(current["frozen_at_Asia_Shanghai"], current["input_sha256"], flush=True)


if __name__ == "__main__":
    main()
