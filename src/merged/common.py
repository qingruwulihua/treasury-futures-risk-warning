"""Frozen settings, original feature definitions and local result paths."""

import ast
import json
import os
import sys
from hashlib import file_digest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
RESULTS = HERE / "results"
REVISION = ROOT / "thesis_revision"
FINTECH = ROOT / "thesis_fintech"
STRUCTURAL = ROOT / "structural_baseline"
POLICY_PATH = HERE / "protocol.json"
POLICY = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
REVISION_POLICY = json.loads((REVISION / "protocol.json").read_text(encoding="utf-8"))

sys.path[:0] = [str(STRUCTURAL), str(ROOT / "thesis_final")]
from build_news_panel import K1, K2, K3
from run_baseline import BOND_FEATURES, FEATURE_GROUPS

MODEL_NAMES = ("logit", "gbdt", "tabpfn")
GROUPS = tuple(POLICY["groups"])
ORIGINAL_GROUPS = {"A0": "A0", "A_spot15": "A1", "B0": "B0", "B_spot15": "B1"}
SPOT_CHANGE = tuple(POLICY["spot_price4_source"])
SPOT4 = tuple(f"negative_{name}" for name in SPOT_CHANGE)
FUTURES4 = tuple(POLICY["futures_price4"])
FUTURES15 = tuple(POLICY["futures_full"])
QUANTITY = tuple(POLICY["futures_volume4"])
NEWS = tuple(K1 + K2 + K3)
OFFICIAL_PANEL = REVISION / "data" / "official_news_panel.csv"
PANEL = DATA / "common_panel.csv"
CALENDAR = DATA / "forecast_calendar.csv"
WEIGHTS = STRUCTURAL / "model_weights" / "tabpfn-v2-classifier.ckpt"
OLD_TABPFN = REVISION / "predictions" / "test_tabpfn_k3.csv"


def design():
    additions = {"0": (), "_spot4": SPOT4, "_fut4": FUTURES4,
                 "_spot15": BOND_FEATURES, "_fut15": FUTURES15, "_fut4q": FUTURES4 + QUANTITY}
    return {group: FEATURE_GROUPS[group[0] + "0"] + additions[group[1:]] + NEWS for group in GROUPS}


def source_constant(path, name):
    """Read a literal assignment without executing the legacy pipeline."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"{name} was not a literal assignment in {path.name}")


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_text(path, value):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(value, encoding="utf-8")
    temp.replace(path)


def write_csv(path, frame):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)
