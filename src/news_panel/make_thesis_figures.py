"""Build the manuscript's vector plots from the checked result tables."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


ROOT = Path(__file__).resolve().parent
DEST = ROOT / "manuscript" / "figures"
WIDTH, HEIGHT = 432, 232
INK = HexColor("#18232c")
GRID = HexColor("#d4dbe0")
SUBTLE = HexColor("#53616c")
BLUE = HexColor("#146481")
ORANGE = HexColor("#9e4c25")
BLACK = HexColor("#17222b")
BAND = HexColor("#edf2f5")


def drawing(name):
    canvas = Canvas(str(DEST / f"{name}.pdf"), pagesize=(WIDTH, HEIGHT), invariant=1)
    canvas.setTitle(name)
    return canvas


def label(c, x, y, value, size=10, align="left", color=INK):
    c.setFont("Helvetica", size)
    c.setFillColor(color)
    draw = {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align]
    draw(x, y, str(value))


def line(c, x1, y1, x2, y2, color, width=0.6, dash=()):
    c.setStrokeColor(color)
    c.setLineWidth(width)
    c.setDash(list(dash))
    c.line(x1, y1, x2, y2)
    c.setDash()


def marker(c, x, y, shape, color, radius=3.2):
    c.setStrokeColor(color)
    c.setFillColor(color)
    if shape == "circle":
        c.circle(x, y, radius, fill=1, stroke=0)
    elif shape == "square":
        c.rect(x - radius, y - radius, 2 * radius, 2 * radius, fill=1, stroke=0)
    else:
        path = c.beginPath()
        path.moveTo(x, y + radius * 1.15)
        path.lineTo(x + radius * 1.05, y - radius * .80)
        path.lineTo(x - radius * 1.05, y - radius * .80)
        path.close()
        c.drawPath(path, fill=1, stroke=0)


def series(c, points, style):
    color, shape, dash = style
    for a, b in zip(points[:-1], points[1:], strict=True):
        line(c, *a, *b, color, 1.25, dash)
    for x, y in points:
        marker(c, x, y, shape, color)


def legend(c, x, y, title, style):
    color, shape, dash = style
    line(c, x, y + 2, x + 21, y + 2, color, 1.15, dash)
    marker(c, x + 10.5, y + 2, shape, color)
    label(c, x + 25, y - 1, title, 9.5)


def range_ticks(values):
    minimum, maximum = min(values), max(values)
    span = max(maximum - minimum, 1)
    step = next(n for n in (0.5, 1, 2, 3, 4, 5, 8, 10, 15, 20, 40, 80, 160, 320, 640)
                if span / n <= 6)
    left = math.floor(minimum / step)
    right = math.ceil(maximum / step)
    return left * step, right * step, [i * step for i in range(left, right + 1)]


def annual_chart(annual):
    years = sorted(annual["logit"])
    left, bottom, right, top = 44, 48, WIDTH - 18, HEIGHT - 40
    styles = {"logit": (BLUE, "circle", ()), "gbdt": (ORANGE, "square", (5, 2)),
              "tabpfn": (BLACK, "triangle", (2, 2))}
    names = {"logit": "Logit", "gbdt": "GBDT", "tabpfn": "TabPFN-v2"}
    low, high, ticks = range_ticks([0] + [1e3 * r["delta_post"] for model in annual.values() for r in model.values()])
    px = lambda i: left + 10 + (right - left - 20) * i / (len(years) - 1)
    py = lambda n: bottom + (n - low) * (top - bottom) / (high - low)
    c = drawing("annual")
    for pos, model in enumerate(styles):
        if model in annual:
            legend(c, 88 + pos * 106, HEIGHT - 16, names[model], styles[model])
    for tick in ticks:
        y = py(tick)
        line(c, left, y, right, y, SUBTLE if tick == 0 else GRID)
        label(c, left - 7, y - 3.2, f"{tick:g}", 9, "right")
    for i, year in enumerate(years):
        label(c, px(i), bottom - 15, year, 9, "center")
    for model, data in annual.items():
        series(c, [(px(i), py(1000 * data[year]["delta_post"])) for i, year in enumerate(years)], styles[model])
    line(c, left, bottom, right, bottom, INK)
    line(c, left, bottom, left, top, INK)
    c.saveState()
    c.translate(11, (top + bottom) / 2)
    c.rotate(90)
    label(c, 0, 0, "Brier increment (x 1,000)", 9, "center")
    c.restoreState()
    label(c, (left + right) / 2, 12, "Evaluation year", 10, "center")
    c.showPage()
    c.save()


def layer_chart(news):
    rows = [(r["variant"], r["effects"]["delta_post"]["20"]) for r in news if r["model"] == "tabpfn"]
    if not rows:
        return
    left, right, bottom, top = 62, WIDTH - 18, 47, HEIGHT - 32
    scaled = [x * 1000 for _, r in rows for x in (r["low"], r["high"])]
    low, high, ticks = range_ticks([-1, 1, *scaled])
    px = lambda n: left + (n - low) * (right - left) / (high - low)
    c = drawing("layers")
    c.setFillColor(BAND)
    c.rect(px(-1), bottom, px(1) - px(-1), top - bottom, fill=1, stroke=0)
    for tick in ticks:
        x = px(tick)
        line(c, x, bottom, x, top, SUBTLE if tick == 0 else GRID)
        label(c, x, bottom - 15, f"{tick:g}", 9, "center")
    layers = {"k0":"k0  Structured", "k1":"k1  Topics", "k2":"k2  Facts", "k3":"k3  Text"}
    for variant, result in rows:
        i = int(variant[-1])
        y = top - (top - bottom) * (i + 0.5) / 4
        label(c, left - 6, y - 3, layers[variant], 8.5, "right")
        low_x, high_x = px(1000 * result["low"]), px(1000 * result["high"])
        color = BLACK if variant == "k3" else BLUE
        line(c, low_x, y, high_x, y, color, 1.2)
        for x in (low_x, high_x):
            line(c, x, y - 4, x, y + 4, color, 1.2)
        marker(c, px(1000 * result["estimate"]), y, "square" if variant=="k3" else "circle", color, 3.5)
    line(c, left, bottom, right, bottom, INK)
    label(c, (left + right) / 2, 13, "Post-opening Treasury increment (Brier units x 1,000)", 9.5, "center")
    c.showPage()
    c.save()


def calibration_chart(news):
    main = next((r for r in news if r["model"] == "tabpfn" and r["variant"] == "k3"), None)
    if main is None:
        return
    left, bottom, side = 62, 47, 155
    px = lambda x: left + x * side
    py = lambda y: bottom + y * side
    c = drawing("calibration")
    for i in range(6):
        tick = i / 5
        line(c, px(tick), bottom, px(tick), bottom + side, GRID)
        line(c, left, py(tick), left + side, py(tick), GRID)
        label(c, px(tick), bottom - 14, f"{tick:.1f}", 9, "center")
        label(c, left - 9, py(tick) - 2.5, f"{tick:.1f}", 9, "right")
    line(c, left, bottom, left + side, bottom + side, SUBTLE, 0.9, (3, 3))
    for group, style, name in (("B0", (BLUE,"circle",()), "B0  Without Treasury yields"),
                               ("B1", (ORANGE,"square",(5,2)), "B1  With Treasury yields")):
        score = main["metrics"][group]["calibration"]
        series(c, [(px(item["p"]), py(item["y"])) for item in score if item["n"]], style)
        legend(c, 245, 150 if group == "B0" else 127, name, style)
    line(c, 245, 106, 266, 106, SUBTLE, .8, (3,3))
    label(c, 270, 103, "Perfect calibration", 9.5)
    line(c, left, bottom, left + side, bottom, INK)
    line(c, left, bottom, left, bottom + side, INK)
    c.saveState()
    c.translate(27, bottom + side / 2)
    c.rotate(90)
    label(c, 0, 0, "Observed upward frequency", 9.5, "center")
    c.restoreState()
    label(c, left + side / 2, 12, "Mean predicted probability", 9.5, "center")
    c.showPage()
    c.save()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    results = json.loads((ROOT / "results" / ("metrics_partial.json" if args.partial else "metrics.json")).read_text())
    DEST.mkdir(exist_ok=True)
    annual_chart(results["annual"])
    layer_chart(results["news"])
    calibration_chart(results["news"])


if __name__ == "__main__":
    main()
