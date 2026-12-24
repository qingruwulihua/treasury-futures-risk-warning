"""Run the existing rolling predictor on the official-only frozen revision dates."""
import argparse
import json

from build_panel import DATA, DEV, END, HERE, RESULTS, TEST

import fit_news_models as fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("logit", "gbdt", "tabpfn"))
    parser.add_argument("segment", choices=("development", "test"))
    parser.add_argument("variants", nargs="+", choices=("k0", "k1", "k2", "k3", "lag"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    fit.HERE, fit.OUT = HERE, RESULTS
    fit.PANELS["official"] = DATA / "official_news_panel.csv"
    fit.SEGMENTS = {"development": (DEV, TEST), "test": (TEST, END)}
    for variant in args.variants:
        fit.run(args.model, variant, args.segment, args.threads)
    if args.model == "logit" and args.segment == "development":
        protocol = HERE / "protocol.json"
        spec = json.loads(protocol.read_text())
        for variant in args.variants:
            grid = RESULTS / f"development_logit_{variant}_grid.json"
            spec["logit_c"][variant] = json.loads(grid.read_text())["selected"]
        temporary = protocol.with_suffix(".tmp")
        temporary.write_text(json.dumps(spec, ensure_ascii=False, indent=2))
        temporary.replace(protocol)


if __name__ == "__main__":
    main()
