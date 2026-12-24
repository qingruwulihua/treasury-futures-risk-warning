"""Build the thesis's structured panel and run its development-period Logit."""

import csv
import math
from bisect import bisect_left
from datetime import date
from pathlib import Path
from statistics import mean, stdev


OUTPUT = Path(__file__).resolve().parent
STOCK_FILE = OUTPUT.parent / "指数文件_CSMAR授权" / "TRD_Index.csv"
BOND_FILE = (
    OUTPUT.parent / "中债国债收益率_CSMAR授权"
    / "BND_TreasYield.csv"
)
TERMS = (1, 3, 5, 7, 10)
STOCK_FEATURES = (
    "return_close_prev", "return_close_5d", "return_intraday_prev",
    "return_overnight_prev", "mean_intraday_5d", "mean_intraday_20d",
    "vol_close_20d", "vol_close_60d", "range_prev", "days_since_trade",
)
WEEKDAY_FEATURES = ("tuesday", "wednesday", "thursday", "friday")
OPEN_FEATURES = ("opening_gap", "abs_opening_gap", "opening_gap_sq", "gap_x_vol_20d")
BOND_FEATURES = tuple(
    f"yield_{term}y{suffix}" for term in TERMS for suffix in ("", "_change_1", "_change_5")
)
FEATURE_GROUPS = {
    "A0": STOCK_FEATURES + WEEKDAY_FEATURES,
    "A1": STOCK_FEATURES + WEEKDAY_FEATURES + BOND_FEATURES,
    "B0": STOCK_FEATURES + WEEKDAY_FEATURES + OPEN_FEATURES,
    "B1": STOCK_FEATURES + WEEKDAY_FEATURES + OPEN_FEATURES + BOND_FEATURES,
}
C_VALUES = (0.01, 0.1, 1.0, 10.0)
WINDOW = 1000
REFIT_EVERY = 21


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def build_panel():
    prices = {}
    for row in read_rows(STOCK_FILE):
        if row["Indexcd"] != "000300":
            continue
        day = date.fromisoformat(row["Trddt"])
        ohlc = tuple(float(row[key]) for key in ("Opnindex", "Hiindex", "Loindex", "Clsindex"))
        if day in prices or not all(math.isfinite(x) and x > 0 for x in ohlc):
            raise ValueError(f"Duplicate date or invalid OHLC: {day}")
        prices[day] = ohlc

    curves = {}
    for row in read_rows(BOND_FILE):
        if row["Cvtype"] != "1":
            continue
        curve_day = date.fromisoformat(row["Trddt"])
        curve = curves.setdefault(curve_day, {})
        term = float(row["Yeartomatu"])
        if term not in TERMS:
            continue
        if term in curve:
            raise ValueError(f"Duplicate curve point: {curve_day}, {term} years")
        yld = float(row["Yield"]) if row["Yield"].strip() else math.nan
        curve[term] = yld

    trade_dates = sorted(prices)
    curve_dates = sorted(curves)
    opens, highs, lows, closes = zip(*(prices[day] for day in trade_dates))
    log_close = [math.log(p) for p in closes]
    log_open = [math.log(p) for p in opens]
    close_return = [right - left for left, right in zip(log_close, log_close[1:])]
    intraday = [c - o for c, o in zip(log_close, log_open)]
    panel = []
    for i in range(61, len(trade_dates)):
        day = trade_dates[i]
        j = bisect_left(curve_dates, day) - 1
        if j < 5:
            continue
        # Compare successive published-curve dates, including stock-market holidays.
        current_day, previous_day, fifth_day = (
            curve_dates[k] for k in (j, j - 1, j - 5)
        )
        current, previous, fifth = (curves[d] for d in (current_day, previous_day, fifth_day))
        if not all(math.isfinite(c.get(t, math.nan)) for c in (current, previous, fifth) for t in TERMS):
            continue

        prior = trade_dates[i - 1]
        vol_20 = stdev(close_return[i - 21:i - 1])
        vol_60 = stdev(close_return[i - 61:i - 1])
        gap = log_open[i] - log_close[i - 1]
        if day.weekday() >= 5:
            raise ValueError(f"Unexpected stock-market weekend observation: {day}")
        row = {
            "trade_date": day,
            "stock_history_date": prior,
            "bond_curve_date": current_day,
            "bond_curve_prev_date": previous_day,
            "bond_curve_fifth_prev_date": fifth_day,
            "up": int(closes[i] > opens[i]),
        }
        row.update(zip(STOCK_FEATURES, (
            close_return[i - 2], log_close[i - 1] - log_close[i - 6],
            intraday[i - 1], log_open[i - 1] - log_close[i - 2],
            mean(intraday[i - 5:i]), mean(intraday[i - 20:i]),
            vol_20, vol_60, (highs[i - 1] - lows[i - 1]) / closes[i - 2],
            (day - prior).days,
        )))
        row.update(zip(WEEKDAY_FEATURES, (int(day.weekday() == n) for n in range(1, 5))))
        row.update(zip(OPEN_FEATURES, (gap, abs(gap), gap * gap, gap * vol_20)))
        for term in TERMS:
            level = current[term]
            row[f"yield_{term}y"] = level
            row[f"yield_{term}y_change_1"] = level - previous[term]
            row[f"yield_{term}y_change_5"] = level - fifth[term]
        panel.append(row)
    return panel


def logistic(score):
    if score >= 0:
        return 1 / (1 + math.exp(-score))
    e = math.exp(score)
    return e / (1 + e)


def solve_positive_definite(matrix, rhs):
    """Solve the Newton step by Cholesky decomposition."""
    size = len(rhs)
    lower = [[0.0] * size for _ in rhs]
    for i in range(size):
        for j in range(i + 1):
            value = matrix[i][j] - math.sumprod(lower[i][:j], lower[j][:j])
            if i == j:
                if value <= 0:
                    raise ArithmeticError("Hessian is not positive definite")
                lower[i][i] = math.sqrt(value)
            else:
                lower[i][j] = value / lower[j][j]
    forward = []
    for i, value in enumerate(rhs):
        forward.append((value - math.sumprod(lower[i][:i], forward)) / lower[i][i])
    solution = [0.0] * size
    for i in range(size - 1, -1, -1):
        tail = sum(lower[j][i] * solution[j] for j in range(i + 1, size))
        solution[i] = (forward[i] - tail) / lower[i][i]
    return solution


def fit_logit(design, columns, labels, c, start):
    """Minimize summed log loss plus ||slopes||²/(2C). The intercept is free."""
    penalty = 1 / c

    def objective(coefficients, scores):
        wrong_scores = (s if y == 0 else -s for s, y in zip(scores, labels))
        log_loss = sum(max(0.0, s) + math.log1p(math.exp(-abs(s))) for s in wrong_scores)
        slopes = coefficients[1:]
        return log_loss + penalty / 2 * math.sumprod(slopes, slopes)

    beta = start.copy()
    scores = [math.sumprod(x, beta) for x in design]
    for _ in range(30):
        probabilities = [logistic(s) for s in scores]
        residual = [p - y for p, y in zip(probabilities, labels)]
        gradient = [math.sumprod(col, residual) for col in columns]
        for j in range(1, len(beta)):
            gradient[j] += penalty * beta[j]
        if max(map(abs, gradient)) <= 1e-6:
            return beta
        weights = [p * (1 - p) for p in probabilities]
        hessian = []
        for i, col in enumerate(columns):
            weighted = [x * w for x, w in zip(col, weights)]
            hessian.append([math.sumprod(weighted, columns[j]) for j in range(i + 1)])
            if i > 0:
                hessian[i][i] += penalty
        direction = solve_positive_definite(hessian, gradient)
        descent = math.sumprod(direction, gradient)
        value = objective(beta, scores)
        scale = 1.0
        while scale >= 2 ** -16:
            candidate = [b - scale * step for b, step in zip(beta, direction)]
            candidate_scores = [math.sumprod(x, candidate) for x in design]
            if objective(candidate, candidate_scores) <= value - 1e-4 * scale * descent + 1e-10:
                beta, scores = candidate, candidate_scores
                break
            scale /= 2
        else:
            raise ArithmeticError("Line search failed")
    raise ArithmeticError("Newton solver did not converge")


def standardized_design(train, predict, features):
    centers = []
    scales = []
    for name in features:
        values = [row[name] for row in train]
        if name in WEEKDAY_FEATURES:
            centers.append(0)
            scales.append(1)
        else:
            centers.append(mean(values))
            scales.append(stdev(values) or 1.0)

    def transform(rows):
        return [
            [1.0] + [(row[name] - center) / scale for name, center, scale in zip(features, centers, scales)]
            for row in rows
        ]

    return transform(train), transform(predict)


def run_development(panel):
    first = bisect_left([r["trade_date"] for r in panel], date(2011, 1, 1))
    end = bisect_left([r["trade_date"] for r in panel], date(2018, 1, 1))
    if first < WINDOW or first == end:
        raise ValueError("Insufficient history or no development dates")
    predictions = []
    for start in range(first, end, REFIT_EVERY):
        train = panel[start - WINDOW:start]
        dates = panel[start:min(start + REFIT_EVERY, end)]
        labels = [row["up"] for row in train]
        positive_rate = mean(labels)
        output_rows = [
            {
                "trade_date": day["trade_date"], "up": day["up"],
                "fit_start": train[0]["trade_date"], "fit_end": train[-1]["trade_date"],
                "p_history": mean(row["up"] for row in panel[i - 250:i]),
            }
            for i, day in enumerate(dates, start)
        ]
        for group, features in FEATURE_GROUPS.items():
            train_x, new_x = standardized_design(train, dates, features)
            columns = list(zip(*train_x))
            beta = [0.0] * len(columns)
            if 0 < positive_rate < 1:
                beta[0] = math.log(positive_rate / (1 - positive_rate))
            for c in C_VALUES:
                reason = ""
                try:
                    if positive_rate in (0, 1):
                        raise ArithmeticError("Only one class in training window")
                    beta = fit_logit(train_x, columns, labels, c, beta)
                    probabilities = [logistic(math.sumprod(x, beta)) for x in new_x]
                    if not all(math.isfinite(p) for p in probabilities):
                        raise ArithmeticError("Invalid predicted probability")
                except ArithmeticError as error:
                    reason = str(error)
                    probabilities = [row["p_history"] for row in output_rows]
                for row, p in zip(output_rows, probabilities):
                    row[group, c] = (p, reason)
        predictions.extend(output_rows)
    return predictions


def summarize(predictions):
    def brier(key):
        return mean((row[key][0] - row["up"]) ** 2 for row in predictions)

    choices = {
        group: min(C_VALUES, key=lambda c: (brier((group, c)), c)) for group in FEATURE_GROUPS
    }
    briers = {group: brier((group, c)) for group, c in choices.items()}
    history_brier = mean((row["p_history"] - row["up"]) ** 2 for row in predictions)
    delta_pre = briers["A0"] - briers["A1"]
    delta_post = briers["B0"] - briers["B1"]
    summary = [{
        "comparison": "H250", "metric": "brier", "value": history_brier, "selected_c": "",
        "n_days": len(predictions), "fallback_days": "",
    }]
    for group, c in choices.items():
        summary.append({
            "comparison": group, "metric": "brier", "value": briers[group], "selected_c": c,
            "n_days": len(predictions),
            "fallback_days": sum(bool(row[group, c][1]) for row in predictions),
        })
    for name, value in (
        ("delta_pre_A0_minus_A1", delta_pre), ("delta_post_B0_minus_B1", delta_post),
        ("delta_pre_minus_delta_post", delta_pre - delta_post),
    ):
        summary.append({
            "comparison": name, "metric": "brier_difference", "value": value, "selected_c": "",
            "n_days": len(predictions), "fallback_days": "",
        })
    daily = []
    for row in predictions:
        selected = {key: value for key, value in row.items() if isinstance(key, str)}
        for group, c in choices.items():
            p, reason = row[group, c]
            selected[f"p_{group}"] = p
            selected[f"loss_{group}"] = (p - row["up"]) ** 2
            selected[f"fallback_reason_{group}"] = reason
        daily.append(selected)
    return summary, daily


def write_csv(name, rows):
    destination = OUTPUT / name
    temporary = destination.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)


def main():
    panel = build_panel()
    write_csv("daily_panel.csv", panel)
    print(f"Panel: {len(panel)} rows, {panel[0]['trade_date']} to {panel[-1]['trade_date']}", flush=True)
    predictions = run_development(panel)
    summary, daily = summarize(predictions)
    write_csv("development_predictions.csv", daily)
    write_csv("development_brier.csv", summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
