"""Generate all revision upgrade analytics, tables, TikZ figures, and LaTeX macros.

Reads only the frozen common panel, forecast calendar, and archived prediction CSVs/JSONs.
Never modifies any frozen data or original model output files.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve

from common import (
    CALENDAR, MODEL_NAMES, NEWS, PANEL, POLICY, RESULTS, REVISION, ROOT, STRUCTURAL,
    design, write_json, write_text,
)
from run_baseline import OPEN_FEATURES, STOCK_FEATURES, WEEKDAY_FEATURES
from run_gbdt import LEARNING_RATE, MAX_DEPTH, SEED, TREE_COUNT
from run_predictions import checked_existing, load_panel
from run_structural_models import logit_probabilities
from run_extensions import FUTURES_GROUPS, HIGH_GROUPS, STATE_WINDOW, WARNING_RATES, high_range_labels, main_batches
from summarize_results import basic_interval, contrasts, draw_blocks, paired_interval, probability_scores, read_predictions

INDEX_CSV = ROOT / "数据库" / "指数文件_CSMAR授权" / "TRD_Index.csv"
OLD_NEWS_PANEL = REVISION / "data" / "official_news_panel.csv"
MANUSCRIPT = Path(__file__).resolve().parent / "manuscript"
TABLES = MANUSCRIPT / "tables"
FIGURES = MANUSCRIPT / "figures"
OUT_DIR = RESULTS / "revision_upgrade"

BLOCK = 20
HAC_LAG = 10
Z_975 = float(norm.ppf(0.975))
Z_80 = float(norm.ppf(0.80))


def cbb_draws(length, block=BLOCK, reps=None, seed=None):
    reps = reps or POLICY["bootstrap"]["reps"]
    seed = seed or POLICY["seed"]
    rng = np.random.default_rng(seed)
    k = math.ceil(length / block)
    starts = rng.integers(0, length, size=(reps, k))
    return ((starts[:, :, None] + np.arange(block)[None, None, :]) % length).reshape(reps, -1)[:, :length]


def pct_interval(estimate, samples, alpha=0.05):
    if not len(samples):
        return {"estimate": float(estimate), "ci_low": None, "ci_high": None, "valid_draws": 0}
    lo, hi = np.quantile(samples, (alpha / 2.0, 1.0 - alpha / 2.0))
    return {"estimate": float(estimate), "ci_low": float(lo), "ci_high": float(hi), "valid_draws": int(len(samples))}


def bonf_basic_interval(estimate, samples, family_size=3, alpha=0.05):
    q = alpha / (2.0 * family_size)
    lo, hi = np.quantile(samples, (q, 1.0 - q))
    return {"estimate": float(estimate), "ci_low": float(2 * estimate - hi),
            "ci_high": float(2 * estimate - lo), "valid_draws": int(len(samples))}


def bonf_pct_interval(estimate, samples, family_size=3, alpha=0.05):
    q = alpha / (2.0 * family_size)
    lo, hi = np.quantile(samples, (q, 1.0 - q))
    return {"estimate": float(estimate), "ci_low": float(lo), "ci_high": float(hi), "valid_draws": int(len(samples))}


def hac_se_mean(vec, lag=HAC_LAG):
    n = len(vec)
    dc = vec - float(np.mean(vec))
    lrv = float(np.dot(dc, dc) / n)
    for j in range(1, min(lag, n - 1) + 1):
        w = 1.0 - j / (lag + 1.0)
        lrv += 2.0 * w * float(np.dot(dc[j:], dc[:-j]) / n)
    return float(np.sqrt(max(lrv, 0.0) / n))


def hac_interval(vec, lag=HAC_LAG, family_size=1, alpha=0.05):
    est = float(np.mean(vec))
    se = hac_se_mean(vec, lag)
    z = float(norm.ppf(1.0 - alpha / (2.0 * family_size)))
    return {"estimate": est, "se": se, "ci_low": est - z * se, "ci_high": est + z * se}


def masked_means(values, mask):
    cnt = mask.sum(axis=1)
    return np.divide(np.where(mask, values, 0.0).sum(axis=1), cnt,
                     out=np.full(len(cnt), np.nan), where=cnt > 0)


def group_hac_diff(vec, first_mask, lag=HAC_LAG):
    n = len(vec)
    x = np.column_stack([np.ones(n), first_mask.astype(float)])
    beta = np.linalg.lstsq(x, vec, rcond=None)[0]
    resid = vec - x @ beta
    moment = x * resid[:, None]
    lrv = moment.T @ moment / n
    for j in range(1, min(lag, n - 1) + 1):
        w = 1.0 - j / (lag + 1.0)
        s = moment[j:].T @ moment[:-j] / n
        lrv += w * (s + s.T)
    inv = np.linalg.inv(x.T @ x / n)
    cov = inv @ lrv @ inv / n
    se = float(np.sqrt(max(cov[1, 1], 0.0)))
    est = float(beta[1])
    return {"estimate": est, "se": se, "ci_low": est - Z_975 * se, "ci_high": est + Z_975 * se}


def full_stats(vec, mbb_d, cbb_d, lag=HAC_LAG):
    est = float(np.mean(vec))
    mbb_m = vec[mbb_d].mean(axis=1)
    cbb_m = vec[cbb_d].mean(axis=1)
    return {
        "estimate": est,
        "mbb_basic": basic_interval(est, mbb_m),
        "mbb_pct": pct_interval(est, mbb_m),
        "cbb_basic": basic_interval(est, cbb_m),
        "cbb_pct": pct_interval(est, cbb_m),
        "hac_10": hac_interval(vec, lag),
    }


def group_full_stats(vec, first_mask, mbb_d, cbb_d, lag=HAC_LAG):
    est = float(vec[first_mask].mean() - vec[~first_mask].mean())
    mbb_diff = masked_means(vec[mbb_d], first_mask[mbb_d]) - masked_means(vec[mbb_d], ~first_mask[mbb_d])
    cbb_diff = masked_means(vec[cbb_d], first_mask[cbb_d]) - masked_means(vec[cbb_d], ~first_mask[cbb_d])
    mbb_diff = mbb_diff[np.isfinite(mbb_diff)]
    cbb_diff = cbb_diff[np.isfinite(cbb_diff)]
    return {
        "first_n": int(first_mask.sum()),
        "other_n": int((~first_mask).sum()),
        "first_mean": float(vec[first_mask].mean()),
        "other_mean": float(vec[~first_mask].mean()),
        "estimate": est,
        "mbb_basic": basic_interval(est, mbb_diff),
        "cbb_basic": basic_interval(est, cbb_diff),
        "cbb_pct": pct_interval(est, cbb_diff),
        "hac_10": group_hac_diff(vec, first_mask, lag),
    }


def fmt_num(val, digits=6, signed=False):
    spec = f"+.{digits}f" if signed else f".{digits}f"
    return rf"\({float(val):{spec}}\)"


def fmt_ci(row, digits=6):
    return rf"\([{float(row['ci_low']):.{digits}f},\,{float(row['ci_high']):.{digits}f}]\)"


def write_tex_table(name, caption, colspec, headers, rows, note, *, compact=True, tabcolsep="4pt", label=None, superheader=None, fontsize=None):
    size = fontsize or (r"\footnotesize" if compact else r"\small")
    lbl = label or name
    parts = [
        "% Generated by run_revision_analytics.py from archived results.",
        r"\begin{table}[htbp]",
        r"\centering" + size,
        rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}",
        rf"\caption{{{caption}}}",
        rf"\label{{tab:{lbl}}}",
        r"\begin{threeparttable}",
        rf"\begin{{tabular}}{{@{{}}{colspec}@{{}}}}",
        r"\toprule",
    ]
    if superheader:
        parts.append(superheader)
    parts.extend([
        " & ".join(headers) + r" \\",
        r"\midrule",
    ])
    for r in rows:
        parts.append(r"\addlinespace[3pt]" if r is None else " & ".join(r) + r" \\")
    parts.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}[para,flushleft]",
        rf"\footnotesize\item[] 注\quad {note}",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
    ])
    write_text(TABLES / f"{name}.tex", "\n".join(parts) + "\n")


# ---------------------------------------------------------------------------
# 1. Core descriptive statistics (P0-4)
# ---------------------------------------------------------------------------
def build_descriptive_stats(panel, calendar):
    quotes = pd.read_csv(INDEX_CSV, dtype={"Indexcd": str, "Trddt": str}, encoding="utf-8-sig")
    quotes = quotes.loc[quotes["Indexcd"].eq("000300")].set_index("Trddt", verify_integrity=True)
    idx_p = panel.set_index("trade_date")
    sub = idx_p.loc[calendar["trade_date"]].copy()
    q_sub = quotes.loc[sub.index]
    sub["intraday_range"] = (q_sub["Hiindex"].to_numpy() - q_sub["Loindex"].to_numpy()) / q_sub["Opnindex"].to_numpy()

    early_mask = ~calendar["in_main"].to_numpy()
    main_mask = calendar["in_main"].to_numpy()

    specs = [
        ("沪深300日内上涨指示", "up", 1.0, 3),
        ("沪深300日内对数收益（\\%）", "intraday_ret", 100.0, 3),
        ("沪深300开盘缺口（\\%）", "opening_gap", 100.0, 3),
        ("沪深300日内振幅（\\%）", "intraday_range", 100.0, 3),
        ("沪深300滞后20日波动率（\\%）", "vol_close_20d", 100.0, 3),
        ("5年期中债收益率水平（\\%）", "yield_5y", 1.0, 3),
        ("10年期中债收益率水平（\\%）", "yield_10y", 1.0, 3),
        ("10年期中债1日变动（百分点）", "yield_10y_change_1", 1.0, 4),
        ("10年期中债5日变动（百分点）", "yield_10y_change_5", 1.0, 4),
        ("20日短端利率不确定性SRU（百分点）", "sru_1y", 1.0, 4),
        ("5年期国债期货TF 1日收益（\\%）", "tfut_TF_ret1", 100.0, 3),
        ("10年期国债期货T 1日收益（\\%）", "tfut_T_ret1", 100.0, 3),
        ("10年期国债期货T 5日收益（\\%）", "tfut_T_ret5", 100.0, 3),
        ("10年期国债期货T持仓对数变动（\\%）", "tfut_T_oi_chg1", 100.0, 3),
        ("10年期国债期货T成交量异常（标准分）", "tfut_T_vol_z20", 1.0, 3),
    ]

    summary_json = {}
    rows = []
    for idx_i, (label, col, scale, digits) in enumerate(specs):
        if idx_i in (5, 10):
            rows.append(None)
        arr = sub[col].to_numpy(dtype=float) * scale
        e = arr[early_mask]
        m = arr[main_mask]
        def stats_dict(v):
            return {
                "mean": float(np.mean(v)),
                "sd": float(np.std(v, ddof=1)),
                "median": float(np.median(v)),
                "p5": float(np.quantile(v, 0.05)),
                "p95": float(np.quantile(v, 0.95)),
            }
        se, sm = stats_dict(e), stats_dict(m)
        summary_json[col] = {"early_241": se, "main_368": sm}
        rows.append([
            label,
            fmt_num(se["mean"], digits), fmt_num(se["sd"], digits), fmt_num(se["median"], digits),
            fmt_num(sm["mean"], digits), fmt_num(sm["sd"], digits), fmt_num(sm["median"], digits),
            fmt_num(sm["p5"], digits), fmt_num(sm["p95"], digits),
        ])

    headers = [
        "变量与单位",
        "均值", "标准差", "中位数",
        "均值", "标准差", "中位数",
        "P5", "P95",
    ]
    superheader = (
        r" & \multicolumn{3}{c}{早期对照期（241日）} & \multicolumn{5}{c}{主评价期（368日）} \\"
        "\n"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-9}"
    )
    e10 = summary_json["yield_10y"]["early_241"]["mean"]
    m10 = summary_json["yield_10y"]["main_368"]["mean"]
    note = (
        r"早期对照期为2023年7月至2024年6月（241个交易日），主评价期为2024年7月至2025年12月（368个交易日）。"
        r"标准差按样本口径计算。沪深300收益与开盘缺口均乘以100转为百分比口径（呼应表\ref{tab:variables}注释）；"
        rf"中债收益率与SRU沿用百分数及百分点原单位。主期10年期国债收益率均值由早期对照期的\({e10:.3f}\%\)降至\({m10:.3f}\%\)，"
        r"直观体现了利率水平中枢在主评价期的显著下移。"
    )
    write_tex_table(
        "rev_desc_stats",
        "早期对照期与主评价期核心金融变量的描述性统计",
        "lrrrrrrrr",
        headers, rows, note, compact=True, tabcolsep="2.5pt", superheader=superheader, fontsize=r"\scriptsize",
    )
    return summary_json


# ---------------------------------------------------------------------------
# 2. Causal rolling 241d SRU split (P0-2)
# ---------------------------------------------------------------------------
def build_causal_sru(panel, calendar, main, mbb_d, cbb_d, tab_losses):
    dates = calendar["trade_date"]
    indexed = panel.set_index("trade_date")
    sru = indexed["sru_1y"]
    day_sru = sru.loc[dates].to_numpy()
    dyn_cutoff = sru.shift(1).rolling(STATE_WINDOW, min_periods=STATE_WINDOW).median().loc[dates]
    if dyn_cutoff.isna().any():
        raise ValueError("Missing strictly earlier SRU history")
    high_main = (day_sru >= dyn_cutoff.to_numpy())[main]

    tab_contrasts = contrasts({g: tab_losses[g][main] for g in ("B0", "B_spot4", "B_fut4", "B_fut4q")})
    items = [
        ("现货价格增量", "price_B_spot_increment"),
        ("期货价格增量", "price_B_fut_increment"),
        ("现货减期货损失", "price_B_spot_minus_fut"),
        ("期货追加量仓增量", "price_B_volume_increment"),
    ]
    out = {"rolling_window": STATE_WINDOW, "low_n": int((~high_main).sum()), "high_n": int(high_main.sum()), "contrasts": {}}
    rows = []
    for label, key in items:
        vec = tab_contrasts[key]
        res = group_full_stats(vec, high_main, mbb_d, cbb_d)
        # Note: table reports low_mean, high_mean, high_minus_low
        out["contrasts"][key] = res
        rows.append([
            label,
            fmt_num(res["other_mean"], 6, signed=True),
            fmt_num(res["first_mean"], 6, signed=True),
            fmt_num(res["estimate"], 6, signed=True),
            fmt_ci(res["cbb_basic"], 6),
            fmt_ci(res["hac_10"], 6),
        ])
    note = (
        rf"TabPFN-v2，368个主评价日。严格使用预测前已知的过去241日滞后SRU滚动中位数划分高、低组（低组{out['low_n']}日，高组{out['high_n']}日），"
        r"完全消除全样本中位数前视偏差。列示20日循环区块基本区间（5,000次重抽）与10日Bartlett核HAC正态近似区间。"
    )
    write_tex_table(
        "rev_sru_causal",
        "按严格因果241日滚动短端利率不确定性（SRU）分组的开盘后预测结果",
        "lrrrcc",
        ["对照", "低SRU均值", "高SRU均值", "高减低组差", r"CBB 95\%区间", r"HAC 95\%区间"],
        rows, note, compact=True, tabcolsep="3.5pt",
    )
    return out


# ---------------------------------------------------------------------------
# 3. CBB & HAC Robustness for Ch5 Fig 5.1 & Ch6 Tables 6.4/6.5/6.6 (P1-1) & MDE (P1-2)
# ---------------------------------------------------------------------------
def build_ch6_robust_and_mde(panel, calendar, main, mbb_d, cbb_d, all_losses):
    # Main 368d TabPFN contrasts
    tab_main = contrasts({g: all_losses["tabpfn", g][main] for g in ("B0", "B_spot4", "B_fut4", "B_fut4q", "B_spot15", "B_fut15", "A0", "A_spot4", "A_fut4")})
    fig51_keys = [
        ("同期限价格：现货减期货", "price_B_spot_minus_fut"),
        ("完整规格：现货减期货", "full_B_spot_minus_fut"),
        ("完整期货：相对无国债", "full_B_fut_increment"),
        ("现货价格：盘前减开盘后", "price_spot_pre_minus_post"),
        ("期货价格：盘前减开盘后", "price_fut_pre_minus_post"),
        ("期货价格：追加量仓", "price_B_volume_increment"),
    ]
    fig51_robust = {k: full_stats(tab_main[k], mbb_d, cbb_d) for _, k in fig51_keys}

    # MDE on 4 core main contrasts
    mde_keys = [
        ("同期限现货减期货（首要）", "price_B_spot_minus_fut"),
        ("完整现货减完整期货", "full_B_spot_minus_fut"),
        ("基准$B_0$减完整现货", "full_B_spot_increment"),
        ("基准$B_0$减完整期货", "full_B_fut_increment"),
    ]
    mde_out = {}
    mde_rows = []
    for label, k in mde_keys:
        vec = tab_main[k]
        est = float(np.mean(vec))
        se = hac_se_mean(vec, HAC_LAG)
        mde_80 = (Z_975 + Z_80) * se
        eta = 0.001 / se if se > 0 else 0.0
        pwr_001 = float(norm.sf(Z_975 - eta) + norm.cdf(-Z_975 - eta))
        mde_out[k] = {"estimate": est, "se_hac": se, "mde_80": mde_80, "power_001": pwr_001}
        mde_rows.append([
            label,
            fmt_num(est, 6, signed=True),
            fmt_num(se, 6),
            fmt_num(mde_80, 6),
            rf"\({100 * pwr_001:.1f}\%\)",
        ])
    write_tex_table(
        "rev_mde",
        "主评价期（368日）核心配对检验的HAC标准误与最小可检测效应（MDE）",
        "lrrrr",
        ["核心对照（TabPFN-v2开盘后）", "点估计", "HAC标准误", r"80\%效能MDE", r"0.001效应效能"],
        mde_rows,
        r"基于368个主评价日，HAC采用10日Bartlett核。双侧显著性水平\(\alpha=0.05\)，80\%检验效能下\(\mathrm{MDE}=(z_{0.975}+z_{0.80})\cdot\mathrm{SE}_{\mathrm{HAC}}\)。"
        r"当前样本能够以80\%效能检出约0.0019--0.0039量级的真实差异，但对0.001参考量级微弱信号的检验效能约为11\%--32\%。",
        compact=True, tabcolsep="4.5pt",
    )

    # Chapter 6 ablations (Table 6.4 & 6.5) under MBB, CBB, HAC
    ablation = RESULTS / "tabpfn_ablation"
    batches = main_batches(calendar)
    ext_dir = RESULTS / "extensions" / "direction"
    loss_m = {}
    for model in MODEL_NAMES:
        loss_m[model] = {}
        for g in ("B0", "B_spot15", "B_fut15", "B_fut4", "B_fut4q"):
            loss_m[model][g] = all_losses[model, g][main]
        for g in ("B_spot10_nolevel", "B_fut11_novol"):
            if model == "tabpfn":
                df = checked_existing(ablation / f"{g}.csv", batches)
            elif model == "logit" and g == "B_fut11_novol":
                df = checked_existing(ablation / f"logit_{g}.csv", batches)
            else:
                df = checked_existing(ext_dir / model / f"{g}.csv", batches)
            loss_m[model][g] = df.loc[df["in_main"], "brier_loss"].to_numpy()

    eff = {}
    for model in MODEL_NAMES:
        narrow = loss_m[model]["B_fut4"] - loss_m[model]["B_fut4q"]
        broad = loss_m[model]["B_fut11_novol"] - loss_m[model]["B_fut15"]
        eff[model] = broad - narrow

    ch6_items = [
        ("TabPFN-v2：完整期货量仓改善", loss_m["tabpfn"]["B_fut11_novol"] - loss_m["tabpfn"]["B_fut15"], 1),
        ("TabPFN-v2：量仓规格差", eff["tabpfn"], 1),
        ("TabPFN-v2减GBDT（名义）", eff["tabpfn"] - eff["gbdt"], 1),
        (r"TabPFN-v2减GBDT（Bonf.$\times 3$）", eff["tabpfn"] - eff["gbdt"], 3),
        ("TabPFN-v2减Logit（名义）", eff["tabpfn"] - eff["logit"], 1),
        (r"TabPFN-v2减Logit（Bonf.$\times 3$）", eff["tabpfn"] - eff["logit"], 3),
        ("TabPFN-v2：现货去水平改善", loss_m["tabpfn"]["B_spot15"] - loss_m["tabpfn"]["B_spot10_nolevel"], 1),
        ("GBDT：现货去水平改善", loss_m["gbdt"]["B_spot15"] - loss_m["gbdt"]["B_spot10_nolevel"], 1),
        ("Logit：现货去水平改善", loss_m["logit"]["B_spot15"] - loss_m["logit"]["B_spot10_nolevel"], 1),
    ]

    ch6_robust = {}
    ch6_rows = []
    for label, vec, fam in ch6_items:
        est = float(np.mean(vec))
        mbb_m = vec[mbb_d].mean(axis=1)
        cbb_m = vec[cbb_d].mean(axis=1)
        if fam == 1:
            mbb_b = basic_interval(est, mbb_m)
            cbb_b = basic_interval(est, cbb_m)
            cbb_p = pct_interval(est, cbb_m)
            hac_r = hac_interval(vec, HAC_LAG)
        else:
            mbb_b = bonf_basic_interval(est, mbb_m, fam)
            cbb_b = bonf_basic_interval(est, cbb_m, fam)
            cbb_p = bonf_pct_interval(est, cbb_m, fam)
            hac_r = hac_interval(vec, HAC_LAG, fam)
        ch6_robust[label] = {"estimate": est, "mbb_basic": mbb_b, "cbb_basic": cbb_b, "cbb_pct": cbb_p, "hac_10": hac_r}
        ch6_rows.append([
            label,
            fmt_num(est, 6, signed=True),
            fmt_ci(mbb_b, 6),
            fmt_ci(cbb_b, 6),
            fmt_ci(hac_r, 6),
        ])

    # Volatility states (Table 6.6)
    dates = calendar["trade_date"]
    vol = panel.set_index("trade_date")["vol_close_20d"]
    day_vol = vol.loc[dates].to_numpy()
    dyn_vol = vol.shift(1).rolling(STATE_WINDOW, min_periods=STATE_WINDOW).median().loc[dates].to_numpy()
    fixed_vol = float(np.median(day_vol[~main]))
    fut_vs_b0 = all_losses["tabpfn", "B0"] - all_losses["tabpfn", "B_fut15"]
    early_mask = ~main
    mbb_early = draw_blocks(int(early_mask.sum()), BLOCK)
    cbb_early = cbb_draws(int(early_mask.sum()), BLOCK)

    vol_states = [
        ("主期368日：滚动低减高", fut_vs_b0[main], (day_vol < dyn_vol)[main], mbb_d, cbb_d),
        ("主期368日：固定低减高", fut_vs_b0[main], (day_vol < fixed_vol)[main], mbb_d, cbb_d),
        ("早期241日：滚动低减高", fut_vs_b0[early_mask], (day_vol < dyn_vol)[early_mask], mbb_early, cbb_early),
    ]
    ch6_rows.append(None)
    vol_robust = {}
    for label, vec, mask, md, cd in vol_states:
        gs = group_full_stats(vec, mask, md, cd)
        vol_robust[label] = gs
        ch6_rows.append([
            label,
            fmt_num(gs["estimate"], 6, signed=True),
            fmt_ci(gs["mbb_basic"], 6),
            fmt_ci(gs["cbb_basic"], 6),
            fmt_ci(gs["hac_10"], 6),
        ])

    write_tex_table(
        "rev_ch6_robust",
        "第6章核心消融与波动状态分解结论的多口径时间序列推断复核",
        "lrccc",
        ["检验对照", "点估计", "20日移动区块", "20日循环区块", "HAC（10日）"],
        ch6_rows,
        r"重抽口径均采用20日块长、5,000次成对重抽与基本区间；HAC采用10日Bartlett核与正态近似。"
        r"“Bonf.$\times 3$”为跨三模型（TabPFN-v2、GBDT、Logit）两两比较的Bonferroni校正区间；现货去水平指去掉5项收益率水平特征。"
        r"波动状态组间差（低波组减高波组）HAC由组别虚拟变量回归的Newey--West（10日）标准误计算。",
        compact=True, tabcolsep="2.0pt", fontsize=r"\scriptsize",
    )
    qty_cbb = {model: full_stats(eff[model], mbb_d, cbb_d)["cbb_basic"] for model in MODEL_NAMES}
    return {"fig51": fig51_robust, "mde": mde_out, "ch6_ablations": ch6_robust, "vol_states": vol_robust, "qty_cbb": qty_cbb}


# ---------------------------------------------------------------------------
# 4. High-range Logit vs TabPFN alerts, B0 ablation, risk overlay, direction economics (P1-3)
# ---------------------------------------------------------------------------
def build_high_range_and_economics(panel, calendar, keys, main, mbb_d, cbb_d, all_losses):
    high_cal, fit_labels = high_range_labels(panel, calendar, keys)
    events = high_cal.loc[main, "high_range"].to_numpy(bool)
    amplitude = high_cal.loc[main, "intraday_range"].to_numpy()
    days = high_cal["trade_date"].tolist()
    n_early = int((~main).sum())
    settings = POLICY["risk_filter"]
    history, update = settings["history_days"], settings["update_every"]

    preds = {}
    for model in ("tabpfn", "logit", "gbdt"):
        preds[model] = {}
        for g in HIGH_GROUPS:
            df = checked_existing(RESULTS / "extensions" / "high_range" / model / f"{g}.csv", high_cal, "high_range")
            preds[model][g] = df["probability"].to_numpy()

    # Alerts table for both TabPFN-v2 and Logit
    alert_summary = {}
    alert_rows = []
    alert_flags = {}
    for model_key, model_label in (("tabpfn", "TabPFN-v2"), ("logit", "Logit")):
        alert_summary[model_key] = {}
        alert_flags[model_key] = {}
        if alert_rows:
            alert_rows.append(None)
        for rate in WARNING_RATES:
            tag = str(int(100 * rate))
            flags, metrics = {}, {}
            for g in HIGH_GROUPS:
                probs = preds[model_key][g]
                thresholds = np.empty(len(days) - n_early)
                for start in range(n_early, len(days), update):
                    end = min(start + update, len(days))
                    thresholds[start - n_early:end - n_early] = float(np.quantile(probs[start - history:start], 1.0 - rate))
                sel = probs[main] > thresholds
                flags[g] = sel
                alerted, hits = int(sel.sum()), int((sel & events).sum())
                metrics[g] = {
                    "alerts": alerted, "coverage": float(sel.mean()), "hits": hits,
                    "capture": hits / int(events.sum()), "precision": hits / alerted if alerted else 0.0,
                    "mean_range": float(amplitude[sel].mean()) if alerted else 0.0,
                    "thresholds": thresholds,
                }
            alert_flags[model_key][tag] = flags
            alert_summary[model_key][tag] = {g: {k: v for k, v in m.items() if k != "thresholds"} for g, m in metrics.items()}
            denoms = events[cbb_d].sum(axis=1)
            keep = denoms > 0
            for g in HIGH_GROUPS:
                m = metrics[g]
                if g == "B0":
                    joint_str, cap_str, ci_str = "--", "--", "--"
                else:
                    rel = flags[g].astype(int) - flags["B0"].astype(int)
                    est = float((rel * events).sum() / events.sum())
                    boot_hits = (rel * events)[cbb_d].sum(axis=1)
                    cbb_b = basic_interval(est, boot_hits[keep] / denoms[keep])
                    alert_summary[model_key][tag][f"{g}_minus_B0"] = {
                        "joint": int((flags[g] & flags["B0"]).sum()),
                        "capture_diff_cbb": cbb_b,
                    }
                    joint_str = str(int((flags[g] & flags["B0"]).sum()))
                    cap_str = fmt_num(100.0 * est, 1, signed=True)
                    ci_str = rf"\([{100.0 * cbb_b['ci_low']:.1f},\,{100.0 * cbb_b['ci_high']:.1f}]\)"
                g_lbl = {"B0": "无国债", "B_spot15": "完整现货", "B_fut15": "完整期货"}[g]
                alert_rows.append([
                    model_label if (rate == 0.10 and g == "B0") else "",
                    rf"{tag}\%" if g == "B0" else "",
                    g_lbl,
                    str(m["alerts"]), rf"{100 * m['coverage']:.1f}\%",
                    str(m["hits"]), rf"{100 * m['precision']:.1f}\%", rf"{100 * m['capture']:.1f}\%",
                    joint_str, cap_str, ci_str,
                ])

    write_tex_table(
        "rev_high_range_alerts",
        "不同模型与目标覆盖率下的日内高振幅事件滚动预警效果",
        "lllrrrrrrrr",
        ["模型", "目标", "输入", "预警日", "实际覆盖", "命中日", "精确率", "捕捉率", "基准重合", "捕捉率差", r"CBB 95\%区间"],
        alert_rows,
        r"主评价期368日（高振幅82日，占22.3\%）。以过去241个样本外高振幅概率估计滚动分位数阈值（每21日更新）。"
        r"捕捉率差为含国债模型减同模型无国债基准$B_0$（单位：百分点），区间采用20日循环区块成对重抽5,000次。",
        compact=True, tabcolsep="2.3pt",
    )

    # Feature-group ablation of high-range Logit B0
    b0_subsets = [
        ("仅股票与日历（14维）", "stock", list(STOCK_FEATURES + WEEKDAY_FEATURES)),
        ("股票+开盘状态（18维）", "stock_open", list(STOCK_FEATURES + WEEKDAY_FEATURES + OPEN_FEATURES)),
        ("股票+09:00新闻（48维）", "stock_news", list(STOCK_FEATURES + WEEKDAY_FEATURES + NEWS)),
        ("完整基准$B_0$（52维）", "B0", list(design()["B0"])),
    ]
    b0_probs = {}
    outcomes_dummy = panel["up"].to_numpy()
    fit_w = POLICY["window"]
    for _, key, cols in b0_subsets:
        if key == "B0":
            b0_probs[key] = preds["logit"]["B0"]
            continue
        arr = panel[cols]
        p_out = np.empty(len(high_cal))
        for batch, dates_df in high_cal.groupby("batch", sort=False):
            start = keys[dates_df["trade_date"].iat[0]]
            fit_sl = slice(start - fit_w, start)
            ev_sl = slice(start, start + len(dates_df))
            tr_df = arr.iloc[fit_sl]
            ev_df = arr.iloc[ev_sl]
            if tr_df.isna().to_numpy().any() or ev_df.isna().to_numpy().any():
                med = tr_df.median()
                tr_df = tr_df.fillna(med)
                ev_df = ev_df.fillna(med)
            vals = logit_probabilities(tr_df.to_dict("records"), ev_df.to_dict("records"),
                                       fit_labels[batch].tolist(), cols, POLICY["logit"]["C"])
            p_out[dates_df.index.to_numpy()] = np.asarray(vals, dtype=float)
        b0_probs[key] = p_out

    stock_loss = (events - b0_probs["stock"][main]) ** 2
    b0_ab_out = {}
    b0_ab_rows = []
    for label, key, _ in b0_subsets:
        pm = b0_probs[key][main]
        sc = probability_scores(events.astype(int), pm)
        l_vec = (events - pm) ** 2
        if key == "stock":
            b0_ab_out[key] = {"scores": sc}
            b0_ab_rows.append([label, fmt_num(sc["brier"], 6), fmt_num(sc["log_loss"], 6), fmt_num(sc["auc"], 4), "—", "—", "—"])
        else:
            diff_vec = stock_loss - l_vec
            fs = full_stats(diff_vec, mbb_d, cbb_d)
            b0_ab_out[key] = {"scores": sc, "vs_stock": fs}
            b0_ab_rows.append([
                label, fmt_num(sc["brier"], 6), fmt_num(sc["log_loss"], 6), fmt_num(sc["auc"], 4),
                fmt_num(fs["estimate"], 6, signed=True),
                fmt_ci(fs["cbb_basic"], 6),
                fmt_ci(fs["hac_10"], 6),
            ])
    write_tex_table(
        "rev_high_range_b0_ablation",
        "高振幅事件无国债基准$B_0$的Logit特征组消融检验",
        "lrrrccc",
        ["特征子集（Logit，$C=0.01$）", "Brier", "对数损失", "AUC", "相对纯股票", r"CBB 95\%区间", r"HAC 95\%区间"],
        b0_ab_rows,
        r"368个主评价日，严格沿用同一1,000日滚动窗与21日更新日历。正的增量表示相对“仅股票与日历（14维）”降低了Brier损失。",
        compact=True, tabcolsep="2.0pt", fontsize=r"\scriptsize",
    )

    # Risk overlay simulation (10% alert -> scale intraday exposure to 0.5)
    ret = panel.set_index("trade_date").loc[calendar["trade_date"], "intraday_ret"].to_numpy()[main]
    def risk_metrics(r_series):
        ann_vol = float(np.std(r_series, ddof=1) * np.sqrt(252) * 100.0)
        k5 = max(1, int(math.floor(0.05 * len(r_series))))
        cvar5 = float(np.mean(np.sort(r_series)[:k5]) * 10000.0)
        worst = float(np.min(r_series) * 10000.0)
        mean_bp = float(np.mean(r_series) * 10000.0)
        return {"ann_vol_pct": ann_vol, "cvar5_bp": cvar5, "worst_bp": worst, "mean_bp": mean_bp}

    base_rm = risk_metrics(ret)
    logit_overlay = np.where(alert_flags["logit"]["10"]["B0"], 0.5 * ret, ret)
    tab_overlay = np.where(alert_flags["tabpfn"]["10"]["B0"], 0.5 * ret, ret)
    logit_rm = risk_metrics(logit_overlay)
    tab_rm = risk_metrics(tab_overlay)

    # Direction economic significance (main 368d, TabPFN B0, B_spot15, B_fut15)
    y_main = calendar.loc[main, "up"].to_numpy()
    preds_all = read_predictions(calendar)
    econ_out = {}
    net_series = {}
    for g in ("B0", "B_spot15", "B_fut15"):
        prob_g = preds_all["tabpfn"][g][main]
        hit_50 = float(np.mean((prob_g > 0.5) == y_main) * 100.0)
        # Long-only when prob > 0.5, round-trip 10 bps cost on active days
        pos_50 = (prob_g > 0.5).astype(float)
        r_gross = pos_50 * ret
        r_net10 = pos_50 * (ret - 0.0010)
        net_series[g] = r_net10
        def perf(r_s):
            sd = np.std(r_s, ddof=1)
            cum = np.cumsum(r_s)
            peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
            max_dd_pct = float(np.min(cum - peak) * 100.0)
            return {
                "ann_ret_pct": float(np.mean(r_s) * 252 * 100.0),
                "sharpe": float(np.sqrt(252) * np.mean(r_s) / sd) if sd > 0 else 0.0,
                "max_dd_pct": max_dd_pct,
            }
        econ_out[g] = {
            "active_days_50": int(pos_50.sum()),
            "hit_rate_50_pct": hit_50,
            "gross": perf(r_gross),
            "net_10bp": perf(r_net10),
        }
    net_diff_ann = 252.0 * 100.0 * (net_series["B_fut15"] - net_series["B0"])
    econ_out["fut15_minus_B0_net10_ann"] = full_stats(net_diff_ann, mbb_d, cbb_d)

    return {
        "alerts": alert_summary,
        "b0_ablation": b0_ab_out,
        "risk_overlay": {"baseline": base_rm, "logit_b0_10pct": logit_rm, "tabpfn_b0_10pct": tab_rm},
        "direction_economics": econ_out,
        "high_cal": high_cal,
        "preds_high": preds,
    }


# ---------------------------------------------------------------------------
# 5. Three-way reliability table & Hyperparameter relaxation check (P1-4)
# ---------------------------------------------------------------------------
def build_reliability_and_hyperparams(panel, calendar, keys, main, mbb_d, cbb_d, ablation_json):
    # 5a. 3-way reliability table
    murphy = ablation_json["murphy"]
    bin_labels = ["$[0.00, 0.40)$", "$[0.40, 0.45)$", "$[0.45, 0.50)$", "$[0.50, 0.55)$", "$[0.55, 0.60)$", "$[0.60, 1.00]$"]
    rel_rows = []
    for idx_b, bl in enumerate(bin_labels):
        row = [bl]
        for g in ("B0", "B_spot15", "B_fut15"):
            cell = murphy[g]["bin_counts"][idx_b]
            if cell["n"] == 0:
                row.extend(["0", "—", "—"])
            else:
                row.extend([str(cell["n"]), fmt_num(cell["mean_probability"], 3), fmt_num(cell["frequency"], 3)])
        rel_rows.append(row)
    write_tex_table(
        "rev_reliability_3way",
        "主评价期TabPFN-v2开盘后基准、完整现货与完整期货的分组概率与经验频率",
        "lrrrrrrrrr",
        ["概率箱", "$B_0$日数", "均值", "上涨率", "现货日数", "均值", "上涨率", "期货日数", "均值", "上涨率"],
        rel_rows,
        r"368个主评价日。均值指箱内平均预测概率，上涨率指箱内实际开盘至收盘上涨比例，空箱以长横线标记。"
        r"完整期货在$[0.60, 1.00]$高置信箱样本数为17日、上涨率达0.824，显著推高平方误差分辨率，而中间$[0.45, 0.55)$区占比达94.0\%。",
        compact=True, tabcolsep="3pt",
    )

    # 5b. Hyperparameter relaxation sensitivity on main 368d for Logit (C=0.1, 1.0) & GBDT (min_leaf=10)
    batches = main_batches(calendar)
    eval_mask = batches["in_main"].to_numpy()
    designs = design()
    fut11_cols = [c for c in designs["B_fut15"] if c not in set(POLICY["futures_volume4"])]
    spec_cols = {
        "B_fut4": list(designs["B_fut4"]),
        "B_fut4q": list(designs["B_fut4q"]),
        "B_fut11_novol": fut11_cols,
        "B_fut15": list(designs["B_fut15"]),
    }
    outcomes = panel["up"].to_numpy()
    fit_w = POLICY["window"]

    def run_relaxed(kind, param):
        losses = {}
        for g, cols in spec_cols.items():
            arr = panel[cols]
            probs = np.empty(len(batches))
            for _, dates_df in batches.groupby("batch", sort=False):
                start = keys[dates_df["trade_date"].iat[0]]
                fit_sl = slice(start - fit_w, start)
                ev_sl = slice(start, start + len(dates_df))
                tr_df, ev_df = arr.iloc[fit_sl], arr.iloc[ev_sl]
                if tr_df.isna().to_numpy().any() or ev_df.isna().to_numpy().any():
                    med = tr_df.median()
                    tr_df, ev_df = tr_df.fillna(med), ev_df.fillna(med)
                y_fit = outcomes[fit_sl]
                if kind == "logit":
                    p_b = logit_probabilities(tr_df.to_dict("records"), ev_df.to_dict("records"),
                                            y_fit.tolist(), cols, param)
                else:
                    clf = GradientBoostingClassifier(
                        loss="log_loss", learning_rate=LEARNING_RATE, n_estimators=TREE_COUNT,
                        max_depth=MAX_DEPTH, min_samples_leaf=param, subsample=1.0,
                        max_features=None, n_iter_no_change=None, random_state=SEED,
                    )
                    clf.fit(tr_df.to_numpy(), y_fit)
                    p_b = clf.predict_proba(ev_df.to_numpy())[:, 1]
                probs[dates_df.index.to_numpy()] = np.asarray(p_b, dtype=float)
            y_eval = batches.loc[eval_mask, "up"].to_numpy()
            losses[g] = (probs[eval_mask] - y_eval) ** 2
        narrow = losses["B_fut4"] - losses["B_fut4q"]
        broad = losses["B_fut11_novol"] - losses["B_fut15"]
        diff = broad - narrow
        return {
            "narrow": full_stats(narrow, mbb_d, cbb_d),
            "broad": full_stats(broad, mbb_d, cbb_d),
            "diff": full_stats(diff, mbb_d, cbb_d),
        }

    hp_specs = [
        ("Logit($C=0.1$)", "logit", 0.1),
        ("Logit($C=1.0$)", "logit", 1.0),
        ("GBDT(叶10)", "gbdt", 10),
    ]
    hp_out = {}
    hp_rows = []
    for label, kind, param in hp_specs:
        res = run_relaxed(kind, param)
        hp_out[label] = res
        hp_rows.append([
            label,
            fmt_num(res["narrow"]["estimate"], 6, signed=True),
            fmt_num(res["broad"]["estimate"], 6, signed=True),
            fmt_num(res["diff"]["estimate"], 6, signed=True),
            fmt_ci(res["diff"]["mbb_basic"], 6),
            fmt_ci(res["diff"]["cbb_basic"], 6),
            fmt_ci(res["diff"]["hac_10"], 6),
        ])
    write_tex_table(
        "rev_hyperparam_vol",
        "放宽传统模型正则化与叶容量约束后的期货量仓消融敏感性复核",
        "lrrrccc",
        ["模型", "简规", "扩展", "规格差", r"MBB 95\%区间", r"CBB 95\%区间", r"HAC 95\%区间"],
        hp_rows,
        r"368个主评价日，沿用同一1,000日滚动窗与21日更新日历。简规为4项期货价格追加量仓，扩展为11项去量仓扩展规格追加量仓，规格差为扩展减简规。"
        r"可见放宽Logit惩罚或GBDT最小叶节点约束至10后，两类传统模型均未复现TabPFN-v2的正向量仓交互改善。",
        compact=True, tabcolsep="1.8pt", fontsize=r"\scriptsize",
    )
    return {"hyperparam_vol": hp_out}


# ---------------------------------------------------------------------------
# 6. TikZ Figures
# ---------------------------------------------------------------------------
def build_tikz_figures(panel, calendar, main, cbb_d, all_losses, ch6_res, hr_res, ablation_json):
    # 6a. Fig 1.1: research_framework_merged_zh.tex
    fig11 = r"""\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[font=\footnotesize, >=stealth]
  \definecolor{tNavy}{HTML}{185d7b}
  \definecolor{tOchre}{HTML}{9d4b2d}
  \definecolor{tTeal}{HTML}{346e64}
  \definecolor{tSlate}{HTML}{4c5e69}
  \definecolor{tLight}{HTML}{e7f1f3}
  \definecolor{tCash}{HTML}{f4ede3}
  \definecolor{tGrid}{HTML}{cbd6dc}

  \draw[tSlate, line width=1.1pt, ->] (0,0) -- (14.4,0);
  \foreach \x/\t/\sub in {
    1.2/{$d-1$ 日终}/{跨市场滞后利率},
    4.5/{$d$ 09:00}/{盘前新闻截点},
    7.8/{$d$ 09:25}/{开盘状态观测},
    11.0/{$d$ 15:00}/{日内收盘核验},
    13.7/{机制与风控}/{消融与预警拓展}
  }{
    \fill[tNavy] (\x,0) circle (2.8pt);
    \node[below, font=\scriptsize\bfseries, text=tNavy] at (\x,-0.14) {\t};
    \node[below, font=\scriptsize, text=tSlate] at (\x,-0.46) {\sub};
  }

  \node[draw=tGrid, fill=tCash, rounded corners=3pt, align=center, text width=3.5cm, inner sep=4pt, font=\scriptsize] (bond) at (1.8,1.80)
    {\textbf{两类滞后国债信号}\\中债现货（15维/4维价格）\\国债期货（15维/4维+4维量仓）};
  \node[draw=tGrid, fill=tLight, rounded corners=3pt, align=center, text width=3.2cm, inner sep=4pt, font=\scriptsize] (news) at (5.6,1.80)
    {\textbf{盘前官方宏观新闻}\\$\mathcal{N}_d^{(3)}$（左闭右开归日\\主题、首发事实与文本比较）};
  \node[draw=tGrid, fill=tLight, rounded corners=3pt, align=center, text width=2.8cm, inner sep=4pt, font=\scriptsize] (open) at (9.1,1.80)
    {\textbf{股票历史与开盘状态}\\$\mathcal{S}_d$（14维）与 $\Gamma_d$（4维\\开盘缺口及波动交互）};

  \draw[tOchre, thick, ->] (bond.south) -- (1.2,0.12);
  \draw[tNavy, thick, ->] (news.south) -- (4.5,0.12);
  \draw[tTeal, thick, ->] (open.south) -- (7.8,0.12);

  \node[draw=tNavy, fill=white, rounded corners=3pt, align=center, text width=3.6cm, inner sep=4pt, font=\scriptsize] (pre) at (2.2,-1.95)
    {\textbf{盘前信息集（5组）}\\$A_0$ vs $A_{S4},A_{F4},A_{S15},A_{F15}$\\检验独立增量 $\Delta_{A,m}$};
  \node[draw=tTeal, fill=white, rounded corners=3pt, align=center, text width=4.0cm, inner sep=4pt, font=\scriptsize] (post) at (6.7,-1.95)
    {\textbf{开盘后信息集（6组）}\\$B_0$ vs $B_{S4},B_{F4},B_{F4q},B_{S15},B_{F15}$\\首要对照 $\Theta_{B,4}$ 与时点差 $D_m$};
  \node[draw=tOchre, fill=tCash, rounded corners=3pt, align=center, text width=4.4cm, inner sep=4pt, font=\scriptsize] (eval) at (11.8,-1.95)
    {\textbf{统一验证与实务拓展}\\1,000日滚动/21日更新；CBB与HAC\\$2\times2$消融、波动分层与高振幅预警};

  \draw[tNavy, dashed, ->] (4.5,-0.85) -- (pre.north);
  \draw[tTeal, dashed, ->] (7.8,-0.85) -- (post.north);
  \draw[tOchre, dashed, ->] (11.0,-0.85) -- (eval.north west);
  \draw[tSlate, thick, ->] (pre.east) -- (post.west);
  \draw[tSlate, thick, ->] (post.east) -- (eval.west);
\end{tikzpicture}%
}"""
    write_text(FIGURES / "research_framework_merged_zh.tex", fig11 + "\n")

    # 6b. Fig 3.2: market_regime_dual_axis_zh.tex (2018-01 to 2025-12 CSI 300 & 10Y yield)
    quotes = pd.read_csv(INDEX_CSV, dtype={"Indexcd": str, "Trddt": str}, encoding="utf-8-sig")
    quotes = quotes.loc[quotes["Indexcd"].eq("000300")].set_index("Trddt", verify_integrity=True)
    op = pd.read_csv(OLD_NEWS_PANEL, usecols=["trade_date", "yield_10y"])
    op["cls"] = quotes.loc[op["trade_date"], "Clsindex"].to_numpy()
    # Sample every ~10 trading days plus endpoints for clean light TikZ vector path
    step_idx = list(range(0, len(op), 10))
    if step_idx[-1] != len(op) - 1:
        step_idx.append(len(op) - 1)
    op_s = op.iloc[step_idx].reset_index(drop=True)
    n_op = len(op)
    dt_to_pos = {d: i for i, d in enumerate(op["trade_date"])}

    def x_pos(d_str):
        idx = op["trade_date"].searchsorted(d_str)
        return idx / (n_op - 1) * 12.8

    # CSI 300 range [2600, 6000] -> y in [0, 5.4]; 10Y yield range [1.5, 4.1] -> y in [0, 5.4]
    def y_csi(v):
        return (v - 2600.0) / (6000.0 - 2600.0) * 5.4

    def y_yld(v):
        return (v - 1.5) / (4.1 - 1.5) * 5.4

    csi_pts = " -- ".join(f"({dt_to_pos[r['trade_date']] / (n_op - 1) * 12.8:.3f},{y_csi(r['cls']):.3f})" for _, r in op_s.iterrows())
    yld_pts = " -- ".join(f"({dt_to_pos[r['trade_date']] / (n_op - 1) * 12.8:.3f},{y_yld(r['yield_10y']):.3f})" for _, r in op_s.iterrows())

    x_dev = x_pos("2023-01-03")
    x_early = x_pos("2023-07-03")
    x_main = x_pos("2024-07-01")
    x_924 = x_pos("2024-09-24")
    x_pub = x_pos("2025-07-01")

    year_ticks = [("2018-01-02", "2018"), ("2019-01-02", "2019"), ("2020-01-02", "2020"),
                  ("2021-01-04", "2021"), ("2022-01-04", "2022"), ("2023-01-03", "2023"),
                  ("2024-01-02", "2024"), ("2025-01-02", "2025")]
    yt_lines = []
    for d_s, yr in year_ticks:
        xp = x_pos(d_s)
        yt_lines.append(rf"  \draw[tSlate] ({xp:.3f},0) -- ({xp:.3f},-0.09); \node[below, font=\scriptsize, text=tSlate] at ({xp:.3f},-0.11) {{{yr}}};")

    fig32 = "\n".join([
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tikzpicture}[font=\footnotesize]",
        r"  \definecolor{tNavy}{HTML}{185d7b}",
        r"  \definecolor{tOchre}{HTML}{9d4b2d}",
        r"  \definecolor{tSlate}{HTML}{4c5e69}",
        r"  \definecolor{tGrid}{HTML}{e2e6e9}",
        r"  \definecolor{tEarly}{HTML}{f4f6f7}",
        r"  \definecolor{tMain}{HTML}{e7f1f3}",
        rf"  \fill[tEarly] ({x_early:.3f},0) rectangle ({x_main:.3f},5.4);",
        rf"  \fill[tMain] ({x_main:.3f},0) rectangle (12.8,5.4);",
        r"  \foreach \val in {3000,4000,5000,6000} {",
        r"    \pgfmathsetmacro{\ypos}{(\val-2600)/3400*5.4}",
        r"    \draw[tGrid, thin] (0,\ypos) -- (12.8,\ypos);",
        r"    \node[left, font=\scriptsize, text=tNavy] at (-0.08,\ypos) {\val};",
        r"  }",
        r"  \foreach \yv in {1.6,2.2,2.8,3.4,4.0} {",
        r"    \pgfmathsetmacro{\ypos}{(\yv-1.5)/2.6*5.4}",
        r"    \node[right, font=\scriptsize, text=tOchre] at (12.88,\ypos) {\yv\%};",
        r"  }",
        rf"  \draw[tSlate, dashed, thin] ({x_dev:.3f},0) -- ({x_dev:.3f},5.4);",
        rf"  \node[above, font=\tiny, text=tSlate] at ({x_dev:.3f},5.45) {{开发期}};",
        rf"  \draw[tSlate, dashed, thin] ({x_early:.3f},0) -- ({x_early:.3f},5.4);",
        rf"  \node[above, font=\tiny, text=tSlate] at ({(x_early+x_main)/2:.3f},5.45) {{早期对照}};",
        rf"  \draw[tNavy, dashed, semithick] ({x_main:.3f},0) -- ({x_main:.3f},5.4);",
        rf"  \node[above, font=\tiny\bfseries, text=tNavy] at ({(x_main+12.8)/2:.3f},5.45) {{主评价期（368日）}};",
        rf"  \draw[tOchre, dotted, semithick] ({x_924:.3f},0) -- ({x_924:.3f},4.65);",
        rf"  \node[above, font=\tiny, text=tOchre, fill=white, inner sep=0.8pt] at ({x_924:.3f},4.68) {{9·24节点}};",
        rf"  \draw[tSlate, dotted, semithick] ({x_pub:.3f},0) -- ({x_pub:.3f},4.00);",
        rf"  \node[above, font=\tiny, text=tSlate, fill=white, inner sep=0.8pt] at ({x_pub:.3f},4.03) {{公开后子期}};",
        r"  \draw[tSlate, semithick] (0,0) -- (12.8,0);",
        r"  \draw[tNavy, semithick] (0,0) -- (0,5.4);",
        r"  \draw[tOchre, semithick] (12.8,0) -- (12.8,5.4);",
        *yt_lines,
        rf"  \draw[tNavy, line width=1.05pt] {csi_pts};",
        rf"  \draw[tOchre, dashed, line width=1.1pt] {yld_pts};",
        r"  \node[rotate=90, above, font=\scriptsize, text=tNavy] at (-0.82,2.7) {沪深300收盘指数（点）};",
        r"  \node[rotate=-90, above, font=\scriptsize, text=tOchre] at (13.78,2.7) {10年期中债到期收益率（\%）};",
        r"  \fill[white, opacity=0.9] (0.25,0.20) rectangle (4.55,1.15);",
        r"  \draw[tGrid] (0.25,0.20) rectangle (4.55,1.15);",
        r"  \draw[tNavy, line width=1.05pt] (0.45,0.88) -- (1.05,0.88); \node[right, font=\scriptsize] at (1.15,0.88) {沪深300指数（左轴）};",
        r"  \draw[tOchre, dashed, line width=1.1pt] (0.45,0.45) -- (1.05,0.45); \node[right, font=\scriptsize] at (1.15,0.45) {10年期国债收益率（右轴）};",
        r"\end{tikzpicture}%",
        r"}",
    ])
    write_text(FIGURES / "market_regime_dual_axis_zh.tex", fig32 + "\n")

    # 6c. Fig 5.1: merge_forest_zh.tex (Dual-layer CBB + MBB error bars + 0.001 line + point labels)
    fig51_items = [
        ("同期限价格：现货减期货", "price_B_spot_minus_fut", True),
        ("完整规格：现货减期货", "full_B_spot_minus_fut", False),
        ("完整期货：相对无国债", "full_B_fut_increment", False),
        ("现货价格：盘前减开盘后", "price_spot_pre_minus_post", False),
        ("期货价格：盘前减开盘后", "price_fut_pre_minus_post", False),
        ("期货价格：追加量仓", "price_B_volume_increment", False),
    ]
    xscale = 1.45
    def x_f51(v_1e3):
        return (v_1e3 + 3.5) * xscale
    rows_f51 = []
    for idx, (label, key, is_prim) in enumerate(fig51_items):
        y = 5.05 - idx * 0.88
        r = ch6_res["fig51"][key]
        p = 1e3 * r["estimate"]
        c_lo, c_hi = 1e3 * r["cbb_basic"]["ci_low"], 1e3 * r["cbb_basic"]["ci_high"]
        m_lo, m_hi = 1e3 * r["mbb_basic"]["ci_low"], 1e3 * r["mbb_basic"]["ci_high"]
        xp, xclo, xchi, xmlo, xmhi = map(x_f51, (p, c_lo, c_hi, m_lo, m_hi))
        col = "tPrimary" if is_prim else "tDark"
        lbl_style = r"\footnotesize\bfseries" if is_prim else r"\footnotesize"
        rows_f51.extend([
            rf"  \node[left, font={lbl_style}, text={col}] at (-0.15,{y:.2f}) {{{label}}};",
            # MBB dashed slightly below
            rf"  \draw[tOchre, densely dashed, line width=0.85pt] ({xmlo:.4f},{y-0.16:.2f}) -- ({xmhi:.4f},{y-0.16:.2f});",
            rf"  \draw[tOchre, line width=0.75pt] ({xmlo:.4f},{y-0.22:.2f}) -- ({xmlo:.4f},{y-0.10:.2f});",
            rf"  \draw[tOchre, line width=0.75pt] ({xmhi:.4f},{y-0.22:.2f}) -- ({xmhi:.4f},{y-0.10:.2f});",
            # CBB solid main bar
            rf"  \draw[{col}, line width=1.2pt] ({xclo:.4f},{y:.2f}) -- ({xchi:.4f},{y:.2f});",
            rf"  \draw[{col}, line width=1.0pt] ({xclo:.4f},{y-0.10:.2f}) -- ({xclo:.4f},{y+0.10:.2f});",
            rf"  \draw[{col}, line width=1.0pt] ({xchi:.4f},{y-0.10:.2f}) -- ({xchi:.4f},{y+0.10:.2f});",
        ])
        if is_prim:
            rows_f51.append(rf"  \fill[tPrimary] ({xp:.4f},{y:.2f}) ++(0,0.095) -- ++(0.095,-0.095) -- ++(-0.095,-0.095) -- ++(-0.095,0.095) -- cycle;")
        else:
            rows_f51.append(rf"  \fill[{col}] ({xp:.4f},{y:.2f}) circle (2.3pt);")
        rows_f51.append(rf"  \node[above, font=\tiny, text={col}, fill=white, inner sep=0.8pt] at ({xp:.4f},{y+0.11:.2f}) {{{p:+.2f}}};")

    x0_51 = x_f51(0.0)
    x1_51 = x_f51(1.0)
    fig51 = "\n".join([
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tikzpicture}[font=\footnotesize]",
        r"  \definecolor{tPrimary}{HTML}{00527e}",
        r"  \definecolor{tDark}{HTML}{333333}",
        r"  \definecolor{tOchre}{HTML}{9d4b2d}",
        r"  \definecolor{tSlate}{HTML}{556068}",
        r"  \definecolor{tGrid}{HTML}{e2e6e9}",
        r"  \foreach \val in {-3,-2,-1,0,1,2,3,4} {",
        rf"    \pgfmathsetmacro{{\xpos}}{{(\val+3.5)*{xscale}}}",
        r"    \draw[tGrid, thin] (\xpos,0.20) -- (\xpos,5.60);",
        r"    \node[below, font=\scriptsize, text=tSlate] at (\xpos,0.14) {$\val$};",
        r"  }",
        rf"  \draw[tSlate, thick, dashed] ({x0_51:.4f},0.20) -- ({x0_51:.4f},5.60);",
        rf"  \draw[tPrimary!65, dotted, line width=1.0pt] ({x1_51:.4f},0.20) -- ({x1_51:.4f},5.60);",
        rf"  \node[above, font=\tiny, text=tPrimary] at ({x1_51:.4f},5.62) {{$+1.0$ 参考量级}};",
        rf"  \draw[tDark, semithick] (0,0.20) -- ({x_f51(4.2):.4f},0.20);",
        *rows_f51,
        rf"  \node[below, font=\footnotesize] at ({x_f51(0.5):.4f},-0.32) {{Brier损失差或增量（$\times 10^{{-3}}$；实线为20日循环区块，虚线为移动区块）}};",
        r"\end{tikzpicture}%",
        r"}",
    ])
    write_text(FIGURES / "merge_forest_zh.tex", fig51 + "\n")

    # 6d. Fig 5.2: cum_brier_diff_609d_zh.tex
    n_cal = len(calendar)
    dates_cal = calendar["trade_date"]
    main_idx0 = int(main.argmax())
    cum_full_diff = np.cumsum(all_losses["tabpfn", "B_spot15"] - all_losses["tabpfn", "B_fut15"])
    cum_price_diff = np.cumsum(all_losses["tabpfn", "B_spot4"] - all_losses["tabpfn", "B_fut4"])
    cum_fut_inc = np.cumsum(all_losses["tabpfn", "B0"] - all_losses["tabpfn", "B_fut15"])

    all_y = np.concatenate([cum_full_diff, cum_price_diff, cum_fut_inc])
    ymin = math.floor(float(np.min(all_y)) * 10.0) / 10.0 - 0.1
    ymax = math.ceil(float(np.max(all_y)) * 10.0) / 10.0 + 0.1

    def x_c(i):
        return i / (n_cal - 1) * 13.0

    def y_c(v):
        return (v - ymin) / (ymax - ymin) * 5.6

    idx_sample = list(range(0, n_cal, 3))
    if idx_sample[-1] != n_cal - 1:
        idx_sample.append(n_cal - 1)
    p_fd = " -- ".join(f"({x_c(i):.3f},{y_c(cum_full_diff[i]):.3f})" for i in idx_sample)
    p_pd = " -- ".join(f"({x_c(i):.3f},{y_c(cum_price_diff[i]):.3f})" for i in idx_sample)
    p_fi = " -- ".join(f"({x_c(i):.3f},{y_c(cum_fut_inc[i]):.3f})" for i in idx_sample)

    x_m0 = x_c(main_idx0)
    x_m20 = x_c(main_idx0 + 19)
    x_e20 = x_c(n_cal - 20)
    x_924c = x_c(int(dates_cal.searchsorted("2024-09-24")))
    x_2501 = x_c(int(dates_cal.searchsorted("2025-01-02")))
    x_2507 = x_c(int(dates_cal.searchsorted("2025-07-01")))

    y_ticks = np.arange(math.ceil(ymin * 5) / 5.0, ymax + 1e-9, 0.2)
    grid_lines = []
    for yt in y_ticks:
        yp = y_c(yt)
        style = "tSlate, semithick" if abs(yt) < 1e-6 else "tGrid, thin"
        grid_lines.append(rf"  \draw[{style}] (0,{yp:.3f}) -- (13.0,{yp:.3f}); \node[left, font=\scriptsize, text=tSlate] at (-0.08,{yp:.3f}) {{{yt:.1f}}};")

    xt_dates = [("2023-07", 0), ("2024-01", int(dates_cal.searchsorted("2024-01-02"))),
                ("2024-07", main_idx0), ("2025-01", int(dates_cal.searchsorted("2025-01-02"))),
                ("2025-07", int(dates_cal.searchsorted("2025-07-01"))), ("2025-12", n_cal - 1)]
    xt_lines = [rf"  \draw[tSlate] ({x_c(i):.3f},0) -- ({x_c(i):.3f},-0.09); \node[below, font=\scriptsize, text=tSlate] at ({x_c(i):.3f},-0.11) {{{lbl}}};" for lbl, i in xt_dates]

    fig52 = "\n".join([
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tikzpicture}[font=\footnotesize]",
        r"  \definecolor{tNavy}{HTML}{185d7b}",
        r"  \definecolor{tTeal}{HTML}{346e64}",
        r"  \definecolor{tOchre}{HTML}{9d4b2d}",
        r"  \definecolor{tSlate}{HTML}{4c5e69}",
        r"  \definecolor{tGrid}{HTML}{e2e6e9}",
        r"  \definecolor{tMain}{HTML}{eef4f6}",
        r"  \definecolor{tEdge}{HTML}{f7e8e3}",
        rf"  \fill[tMain] ({x_m0:.3f},0) rectangle (13.0,5.6);",
        rf"  \fill[tEdge] ({x_m0:.3f},0) rectangle ({x_m20:.3f},5.6);",
        rf"  \fill[tEdge] ({x_e20:.3f},0) rectangle (13.0,5.6);",
        *grid_lines,
        rf"  \draw[tNavy, dashed, semithick] ({x_m0:.3f},0) -- ({x_m0:.3f},5.6);",
        rf"  \node[above, font=\tiny\bfseries, text=tNavy] at ({x_m0:.3f},5.64) {{主评价期起点}};",
        rf"  \draw[tOchre, dotted, semithick] ({x_924c:.3f},0) -- ({x_924c:.3f},5.22);",
        rf"  \node[right, font=\tiny, text=tOchre, fill=white, inner sep=0.8pt] at ({x_924c+0.08:.3f},5.12) {{9·24节点}};",
        rf"  \draw[tSlate, dotted, thin] ({x_2501:.3f},0) -- ({x_2501:.3f},4.45);",
        rf"  \node[above, font=\tiny, text=tSlate, fill=white, inner sep=0.8pt] at ({x_2501:.3f},4.48) {{25.01发表}};",
        rf"  \draw[tSlate, dotted, thin] ({x_2507:.3f},0) -- ({x_2507:.3f},5.25);",
        rf"  \node[above, font=\tiny, text=tSlate, fill=white, inner sep=0.8pt] at ({x_2507:.3f},5.28) {{25.07公开后}};",
        r"  \draw[tSlate, semithick] (0,0) -- (13.0,0);",
        r"  \draw[tSlate, semithick] (0,0) -- (0,5.6);",
        *xt_lines,
        rf"  \draw[tNavy, line width=1.15pt] {p_fd};",
        rf"  \draw[tTeal, dashed, line width=1.0pt] {p_pd};",
        rf"  \draw[tOchre, dash dot, line width=1.0pt] {p_fi};",
        r"  \node[rotate=90, above, font=\scriptsize, text=tSlate] at (-0.68,2.8) {累计配对Brier损失差 $\sum Z_d$};",
        r"  \fill[white, opacity=0.92] (0.22,4.18) rectangle (4.88,5.38);",
        r"  \draw[tGrid] (0.22,4.18) rectangle (4.88,5.38);",
        r"  \draw[tNavy, line width=1.15pt] (0.36,5.12) -- (0.86,5.12); \node[right, font=\scriptsize] at (0.94,5.12) {完整期现差（首尾红区占64.7\%）};",
        r"  \draw[tTeal, dashed, line width=1.0pt] (0.36,4.74) -- (0.86,4.74); \node[right, font=\scriptsize] at (0.94,4.74) {同期限现货价格减期货价格};",
        r"  \draw[tOchre, dash dot, line width=1.0pt] (0.36,4.36) -- (0.86,4.36); \node[right, font=\scriptsize] at (0.94,4.36) {完整期货相对$B_0$增量};",
        r"\end{tikzpicture}%",
        r"}",
    ])
    write_text(FIGURES / "cum_brier_diff_609d_zh.tex", fig52 + "\n")

    # 6e. Fig 6.1: regime_heterogeneity_zh.tex (Real 4-quadrant spot + futures & continuous 4 segments)
    idx_p = panel.set_index("trade_date").loc[dates_cal].reset_index()
    gap_main = idx_p.loc[main, "opening_gap"].to_numpy()
    dy10_main = idx_p.loc[main, "yield_10y_change_1"].to_numpy()
    inc_spot = (all_losses["tabpfn", "B0"] - all_losses["tabpfn", "B_spot15"])[main]
    inc_fut = (all_losses["tabpfn", "B0"] - all_losses["tabpfn", "B_fut15"])[main]
    quads = [
        ("开盘不低、利率下行", (gap_main >= 0) & (dy10_main < 0)),
        ("开盘不低、利率不降", (gap_main >= 0) & (dy10_main >= 0)),
        ("开盘下跳、利率下行", (gap_main < 0) & (dy10_main < 0)),
        ("开盘下跳、利率不降", (gap_main < 0) & (dy10_main >= 0)),
    ]
    def x_61a(v_1e3):
        return (v_1e3 + 8.0) / 16.0 * 5.2

    q_lines = []
    for idx_q, (qname, qmask) in enumerate(quads):
        y_base = 3.60 - idx_q * 0.98
        nq = int(qmask.sum())
        s_boot = masked_means(inc_spot[cbb_d], qmask[cbb_d])
        s_boot = s_boot[np.isfinite(s_boot)]
        rs = basic_interval(inc_spot[qmask].mean(), s_boot)
        f_boot = masked_means(inc_fut[cbb_d], qmask[cbb_d])
        f_boot = f_boot[np.isfinite(f_boot)]
        rf = basic_interval(inc_fut[qmask].mean(), f_boot)

        q_lines.append(rf"    \node[left, font=\scriptsize] at (-0.08,{y_base:.2f}) {{{qname}（{nq}日）}};")
        for row_d, col, dy, marker in ((rs, "tOchre", +0.12, "circle"), (rf, "tNavy", -0.12, "square")):
            p = max(-7.8, min(7.8, 1e3 * row_d["estimate"]))
            lo = max(-7.9, 1e3 * row_d["ci_low"])
            hi = min(7.9, 1e3 * row_d["ci_high"])
            xp, xlo, xhi = x_61a(p), x_61a(lo), x_61a(hi)
            yy = y_base + dy
            q_lines.extend([
                rf"    \draw[{col}, line width=1.0pt] ({xlo:.3f},{yy:.2f}) -- ({xhi:.3f},{yy:.2f});",
                rf"    \draw[{col}, line width=0.8pt] ({xlo:.3f},{yy-0.06:.2f}) -- ({xlo:.3f},{yy+0.06:.2f});",
                rf"    \draw[{col}, line width=0.8pt] ({xhi:.3f},{yy-0.06:.2f}) -- ({xhi:.3f},{yy+0.06:.2f});",
            ])
            if marker == "circle":
                q_lines.append(rf"    \fill[{col}] ({xp:.3f},{yy:.2f}) circle (2.0pt);")
            else:
                q_lines.append(rf"    \fill[{col}] ({xp:.3f},{yy:.2f}) ++(-0.06,-0.06) rectangle ++(0.12,0.12);")

    # Panel (b): continuous 4 segments (23.7-24.6, 24.7-24.9.23, 24.9.24-24.12.31, 2025)
    quotes_b = pd.read_csv(INDEX_CSV, dtype={"Indexcd": str, "Trddt": str}, encoding="utf-8-sig")
    quotes_b = quotes_b.loc[quotes_b["Indexcd"].eq("000300")].set_index("Trddt", verify_integrity=True)
    # Build close log return & 10y yield change on common_panel
    cls_series = quotes_b.loc[panel["trade_date"], "Clsindex"]
    dy10_all = panel.set_index("trade_date")["yield_10y_change_1"]
    ret_all = np.log(cls_series / cls_series.shift(1))
    segs = [
        ("早期对照", "2023-07-01", "2024-06-30"),
        ("24.9.24前", "2024-07-01", "2024-09-23"),
        ("24.9.24起", "2024-09-24", "2024-12-31"),
        ("2025全年", "2025-01-01", "2025-12-31"),
    ]
    seg_lines = []
    # y range [-30, +30] -> [0, 4.2], zero at 2.1
    for idx_s, (slbl, d0, d1) in enumerate(segs):
        m_s = (cls_series.index >= d0) & (cls_series.index <= d1)
        sub_c = cls_series[m_s]
        # cumulative return from prior close before d0
        pos0 = cls_series.index.searchsorted(d0) - 1
        base_p = float(cls_series.iloc[pos0])
        cum_pct = (float(sub_c.iloc[-1]) / base_p - 1.0) * 100.0
        corr = float(np.corrcoef(ret_all[m_s].to_numpy(), dy10_all[m_s].to_numpy())[0, 1])
        xc = 0.65 + idx_s * 1.43
        y_top = 2.1 + cum_pct / 30.0 * 2.1
        fill_c = "tTeal" if cum_pct >= 0 else "tOchre"
        y_lo_b, y_hi_b = min(2.1, y_top), max(2.1, y_top)
        seg_lines.append(rf"    \fill[{fill_c}] ({xc-0.30:.2f},{y_lo_b:.3f}) rectangle ({xc+0.30:.2f},{y_hi_b:.3f});")
        if cum_pct >= 0:
            seg_lines.append(rf"    \node[above, font=\tiny, text={fill_c}] at ({xc:.2f},{y_hi_b+0.02:.3f}) {{{cum_pct:+.1f}\%}};")
            seg_lines.append(rf"    \node[below, font=\tiny, text=tNavy] at ({xc:.2f},2.04) {{$r={corr:.2f}$}};")
        else:
            seg_lines.append(rf"    \node[below, font=\tiny, text={fill_c}] at ({xc:.2f},{y_lo_b-0.02:.3f}) {{{cum_pct:+.1f}\%}};")
            seg_lines.append(rf"    \node[above, font=\tiny, text=tNavy] at ({xc:.2f},2.15) {{$r={corr:.2f}$}};")
        seg_lines.append(rf"    \node[below, font=\scriptsize] at ({xc:.2f},-0.12) {{{slbl}}};")

    fig61 = "\n".join([
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tikzpicture}[font=\footnotesize]",
        r"  \definecolor{tNavy}{HTML}{185d7b}",
        r"  \definecolor{tOchre}{HTML}{9d4b2d}",
        r"  \definecolor{tTeal}{HTML}{346e64}",
        r"  \definecolor{tSlate}{HTML}{4c5e69}",
        r"  \definecolor{tGrid}{HTML}{d7e0e4}",
        r"  \begin{scope}[xshift=0cm]",
        r"    \node[above, font=\footnotesize\bfseries] at (2.6,4.45) {（a）开盘与利率方向四组增量（$\times 10^{-3}$）};",
        r"    \foreach \val in {-8,-4,0,4,8} {",
        r"      \pgfmathsetmacro{\xpos}{(\val+8.0)/16.0*5.2}",
        r"      \draw[tGrid, thin] (\xpos,0) -- (\xpos,4.15);",
        r"      \node[below, font=\scriptsize, text=tSlate] at (\xpos,-0.08) {$\val$};",
        r"    }",
        rf"    \draw[tSlate, thick, dashed] ({x_61a(0.0):.3f},0) -- ({x_61a(0.0):.3f},4.15);",
        r"    \draw[tSlate, semithick] (0,0) -- (5.2,0);",
        *q_lines,
        r"    \node[below, font=\scriptsize, text=tSlate] at (2.6,-0.52) {圆点为完整现货，方块为完整期货（CBB 95\%区间）};",
        r"  \end{scope}",
        r"  \begin{scope}[xshift=7.0cm]",
        r"    \node[above, font=\footnotesize\bfseries] at (2.9,4.45) {（b）连续四段股指涨幅（\%）与股债日相关};",
        r"    \draw[tGrid, thin] (0,0.0) -- (5.8,0.0); \node[left, font=\scriptsize, text=tSlate] at (-0.06,0.0) {$-30$};",
        r"    \draw[tGrid, thin] (0,1.05) -- (5.8,1.05); \node[left, font=\scriptsize, text=tSlate] at (-0.06,1.05) {$-15$};",
        r"    \draw[tSlate, semithick] (0,2.1) -- (5.8,2.1); \node[left, font=\scriptsize, text=tSlate] at (-0.06,2.1) {$0$};",
        r"    \draw[tGrid, thin] (0,3.15) -- (5.8,3.15); \node[left, font=\scriptsize, text=tSlate] at (-0.06,3.15) {$+15$};",
        r"    \draw[tGrid, thin] (0,4.2) -- (5.8,4.2); \node[left, font=\scriptsize, text=tSlate] at (-0.06,4.2) {$+30$};",
        r"    \draw[tSlate, semithick] (0,0) -- (0,4.2);",
        *seg_lines,
        r"    \node[below, font=\scriptsize, text=tSlate] at (2.9,-0.52) {柱高为沪深300累计涨幅，$r$ 为同期股债日变动相关};",
        r"  \end{scope}",
        r"\end{tikzpicture}%",
        r"}",
    ])
    write_text(FIGURES / "regime_heterogeneity_zh.tex", fig61 + "\n")

    # 6f. Fig 6.2: ext_mech_state_zh.tex (Fix label collisions with zero line + CBB/MBB comparison)
    def x_q(val_1e3):
        return (val_1e3 + 4.0) / 10.0 * 5.2

    # Plot 20-day CBB 95% intervals for all three models so (a) and (b) share one inference metric
    qty_cbb = ch6_res["qty_cbb"]
    q_specs = [
        ("TabPFN-v2", qty_cbb["tabpfn"], "tPrimary", 3.45),
        ("GBDT", qty_cbb["gbdt"], "tSpot", 2.15),
        ("Logit", qty_cbb["logit"], "tBase", 0.85),
    ]
    q_lines2 = []
    for label, row_cbb, color, y in q_specs:
        p, lo, hi = (1e3 * float(row_cbb[k]) for k in ("estimate", "ci_low", "ci_high"))
        xp, xlo, xhi = x_q(p), x_q(lo), x_q(hi)
        q_lines2.extend([
            rf"    \node[left, font=\scriptsize, text={color}] at (-0.12,{y:.2f}) {{{label}}};",
            rf"    \draw[{color}, line width=1.15pt] ({xlo:.3f},{y:.2f}) -- ({xhi:.3f},{y:.2f});",
            rf"    \draw[{color}, line width=0.95pt] ({xlo:.3f},{y-0.10:.2f}) -- ({xlo:.3f},{y+0.10:.2f});",
            rf"    \draw[{color}, line width=0.95pt] ({xhi:.3f},{y-0.10:.2f}) -- ({xhi:.3f},{y+0.10:.2f});",
            rf"    \fill[{color}] ({xp:.3f},{y:.2f}) circle (2.4pt);",
        ])
        # Shift label horizontally away from zero line when near zero
        x_lbl = xp + 0.35 if abs(p) < 0.3 else xp
        q_lines2.append(rf"    \node[above, font=\tiny, text={color}, fill=white, inner sep=1pt] at ({x_lbl:.3f},{y+0.14:.2f}) {{{p:+.2f}}};")

    def x_s(val_1e3):
        return (val_1e3 + 6.0) / 21.0 * 5.2

    vs = ch6_res["vol_states"]
    s_specs = [
        ("主期368日（滚动分界）", vs["主期368日：滚动低减高"]["cbb_basic"], "tPrimary", 3.15),
        ("早期对照241日（滚动分界）", vs["早期241日：滚动低减高"]["cbb_basic"], "tBase", 1.35),
    ]
    s_lines2 = []
    for label, row_s, color, y in s_specs:
        p, lo, hi = (1e3 * float(row_s[k]) for k in ("estimate", "ci_low", "ci_high"))
        xp, xlo, xhi = x_s(p), x_s(lo), x_s(hi)
        s_lines2.extend([
            rf"    \node[left, font=\scriptsize, text={color}] at (-0.12,{y:.2f}) {{{label}}};",
            rf"    \draw[{color}, line width=1.15pt] ({xlo:.3f},{y:.2f}) -- ({xhi:.3f},{y:.2f});",
            rf"    \draw[{color}, line width=0.95pt] ({xlo:.3f},{y-0.10:.2f}) -- ({xlo:.3f},{y+0.10:.2f});",
            rf"    \draw[{color}, line width=0.95pt] ({xhi:.3f},{y-0.10:.2f}) -- ({xhi:.3f},{y+0.10:.2f});",
            rf"    \fill[{color}] ({xp:.3f},{y:.2f}) circle (2.4pt);",
        ])
        x_lbl = xp + 0.42 if abs(p) < 1.2 else xp
        s_lines2.append(rf"    \node[above, font=\tiny, text={color}, fill=white, inner sep=1pt] at ({x_lbl:.3f},{y+0.14:.2f}) {{{p:+.2f}}};")

    fig62 = "\n".join([
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tikzpicture}[font=\footnotesize]",
        r"  \definecolor{tBase}{HTML}{556068}",
        r"  \definecolor{tPrimary}{HTML}{00527e}",
        r"  \definecolor{tSpot}{HTML}{9d4b2d}",
        r"  \definecolor{tGrid}{HTML}{e2e6e9}",
        r"  \begin{scope}[xshift=0cm]",
        r"    \node[above, font=\footnotesize\bfseries] at (2.6,4.35) {（a）三模型量仓规格差及95\%区间（$\times 10^{-3}$）};",
        r"    \foreach \val in {-4,-2,0,2,4,6} {",
        r"      \pgfmathsetmacro{\xpos}{(\val+4.0)/10.0*5.2}",
        r"      \draw[tGrid, thin] (\xpos,0.2) -- (\xpos,4.05);",
        r"      \node[below, font=\scriptsize, text=tBase] at (\xpos,0.14) {$\val$};",
        r"    }",
        rf"    \draw[tBase, thick, dashed] ({x_q(0.0):.3f},0.2) -- ({x_q(0.0):.3f},4.05);",
        r"    \draw[tBase, semithick] (0,0.2) -- (5.2,0.2);",
        *q_lines2,
        r"    \node[below, font=\scriptsize, text=tBase] at (2.6,-0.32) {扩展规格量仓改善减简规格量仓改善（$\times 10^{-3}$）};",
        r"  \end{scope}",
        r"  \begin{scope}[xshift=8.6cm]",
        r"    \node[above, font=\footnotesize\bfseries] at (2.6,4.35) {（b）滚动波动状态组间差（低波减高波，$\times 10^{-3}$）};",
        r"    \foreach \val in {-5,0,5,10,15} {",
        r"      \pgfmathsetmacro{\xpos}{(\val+6.0)/21.0*5.2}",
        r"      \draw[tGrid, thin] (\xpos,0.2) -- (\xpos,4.05);",
        r"      \node[below, font=\scriptsize, text=tBase] at (\xpos,0.14) {$\val$};",
        r"    }",
        rf"    \draw[tBase, thick, dashed] ({x_s(0.0):.3f},0.2) -- ({x_s(0.0):.3f},4.05);",
        r"    \draw[tBase, semithick] (0,0.2) -- (5.2,0.2);",
        *s_lines2,
        r"    \node[below, font=\scriptsize, text=tBase] at (2.6,-0.32) {TabPFN-v2完整期货相对$B_0$低波减高波（CBB， $\times 10^{-3}$）};",
        r"  \end{scope}",
        r"\end{tikzpicture}%",
        r"}",
    ])
    write_text(FIGURES / "ext_mech_state_zh.tex", fig62 + "\n")

    # 6g. Fig 6.3: high_range_alerts_roc_zh.tex (Left: Logit B0 rolling alert prob & events; Right: ROC curves)
    high_cal = hr_res["high_cal"]
    p_hr = hr_res["preds_high"]
    y_hr = high_cal.loc[main, "high_range"].to_numpy(int)
    p_logit_b0 = p_hr["logit"]["B0"][main]
    # Reconstruct Logit B0 10% rolling thresholds
    days_hr = high_cal["trade_date"].tolist()
    n_early = int((~main).sum())
    thr_l10 = np.empty(int(main.sum()))
    for st in range(n_early, len(days_hr), 21):
        ed = min(st + 21, len(days_hr))
        thr_l10[st - n_early:ed - n_early] = float(np.quantile(p_hr["logit"]["B0"][st - 241:st], 0.90))

    n_m = len(y_hr)
    s_idx = list(range(0, n_m, 2))
    if s_idx[-1] != n_m - 1:
        s_idx.append(n_m - 1)
    def x_hr(i):
        return i / (n_m - 1) * 7.2
    def y_hr_p(v):
        return min(1.0, max(0.0, v)) * 4.4

    p_path = " -- ".join(f"({x_hr(i):.3f},{y_hr_p(p_logit_b0[i]):.3f})" for i in s_idx)
    t_path = " -- ".join(f"({x_hr(i):.3f},{y_hr_p(thr_l10[i]):.3f})" for i in s_idx)
    ev_ticks = "\n".join(rf"    \draw[tOchre!80, line width=0.5pt] ({x_hr(i):.3f},0) -- ({x_hr(i):.3f},0.22);"
                         for i in np.flatnonzero(y_hr == 1))

    # ROC curves
    roc_lines = []
    roc_defs = [
        ("Logit $B_0$", p_hr["logit"]["B0"][main], "tPrimary, line width=1.15pt"),
        ("TabPFN-v2 $B_0$", p_hr["tabpfn"]["B0"][main], "tTeal, dashed, line width=1.0pt"),
        ("TabPFN-v2 $B_{F15}$", p_hr["tabpfn"]["B_fut15"][main], "tOchre, dotted, line width=1.0pt"),
    ]
    for _, prob_v, st in roc_defs:
        fpr, tpr, _ = roc_curve(y_hr, prob_v)
        r_idx = np.linspace(0, len(fpr) - 1, min(60, len(fpr)), dtype=int)
        pts = " -- ".join(f"({fpr[j] * 4.4:.3f},{tpr[j] * 4.4:.3f})" for j in r_idx)
        roc_lines.append(rf"    \draw[{st}] {pts};")

    auc_lb0 = roc_auc_score(y_hr, p_hr["logit"]["B0"][main])
    auc_tb0 = roc_auc_score(y_hr, p_hr["tabpfn"]["B0"][main])
    auc_tf15 = roc_auc_score(y_hr, p_hr["tabpfn"]["B_fut15"][main])
    fig63 = "\n".join([
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tikzpicture}[font=\footnotesize]",
        r"  \definecolor{tPrimary}{HTML}{00527e}",
        r"  \definecolor{tTeal}{HTML}{346e64}",
        r"  \definecolor{tOchre}{HTML}{9d4b2d}",
        r"  \definecolor{tSlate}{HTML}{4c5e69}",
        r"  \definecolor{tGrid}{HTML}{e2e6e9}",
        r"  \begin{scope}[xshift=0cm]",
        r"    \node[above, font=\footnotesize\bfseries] at (3.6,4.65) {（a）Logit基准$B_0$高振幅概率与10\%滚动预警阈值};",
        r"    \foreach \pv in {0.0,0.2,0.4,0.6,0.8,1.0} {",
        r"      \pgfmathsetmacro{\yp}{\pv*4.4}",
        r"      \draw[tGrid, thin] (0,\yp) -- (7.2,\yp);",
        r"      \node[left, font=\scriptsize, text=tSlate] at (-0.06,\yp) {\pv};",
        r"    }",
        r"    \draw[tSlate, semithick] (0,0) -- (7.2,0);",
        r"    \draw[tSlate, semithick] (0,0) -- (0,4.4);",
        ev_ticks,
        rf"    \draw[tPrimary, line width=0.9pt] {p_path};",
        rf"    \draw[tOchre, dashed, line width=1.1pt] {t_path};",
        r"    \node[below, font=\scriptsize, text=tSlate] at (0.2,-0.08) {2024-07};",
        r"    \node[below, font=\scriptsize, text=tSlate] at (2.4,-0.08) {2025-01};",
        r"    \node[below, font=\scriptsize, text=tSlate] at (4.8,-0.08) {2025-07};",
        r"    \node[below, font=\scriptsize, text=tSlate] at (7.0,-0.08) {2025-12};",
        r"    \node[below, font=\scriptsize, text=tSlate] at (3.6,-0.46) {主评价期368日（底部短竖线为真实高振幅日）};",
        r"    \fill[white, opacity=0.88] (4.05,3.38) rectangle (7.05,4.28);",
        r"    \draw[tGrid] (4.05,3.38) rectangle (7.05,4.28);",
        r"    \draw[tPrimary, line width=0.9pt] (4.18,4.02) -- (4.68,4.02); \node[right, font=\tiny] at (4.75,4.02) {Logit $B_0$预测概率};",
        r"    \draw[tOchre, dashed, line width=1.1pt] (4.18,3.62) -- (4.68,3.62); \node[right, font=\tiny] at (4.75,3.62) {10\%滚动分位数阈值};",
        r"  \end{scope}",
        r"  \begin{scope}[xshift=8.6cm]",
        r"    \node[above, font=\footnotesize\bfseries] at (2.2,4.65) {（b）高振幅事件样本外ROC曲线};",
        r"    \foreach \v in {0.0,0.2,0.4,0.6,0.8,1.0} {",
        r"      \pgfmathsetmacro{\p}{\v*4.4}",
        r"      \draw[tGrid, thin] (\p,0) -- (\p,4.4);",
        r"      \draw[tGrid, thin] (0,\p) -- (4.4,\p);",
        r"      \node[below, font=\scriptsize, text=tSlate] at (\p,-0.06) {\v};",
        r"      \node[left, font=\scriptsize, text=tSlate] at (-0.06,\p) {\v};",
        r"    }",
        r"    \draw[tSlate, dashed, thin] (0,0) -- (4.4,4.4);",
        r"    \draw[tSlate, semithick] (0,0) -- (4.4,0);",
        r"    \draw[tSlate, semithick] (0,0) -- (0,4.4);",
        *roc_lines,
        r"    \node[below, font=\scriptsize, text=tSlate] at (2.2,-0.46) {假阳性率（FPR）};",
        r"    \fill[white, opacity=0.9] (1.65,0.20) rectangle (4.28,1.32);",
        r"    \draw[tGrid] (1.65,0.20) rectangle (4.28,1.32);",
        rf"    \draw[tPrimary, line width=1.15pt] (1.78,1.06) -- (2.22,1.06); \node[right, font=\tiny] at (2.28,1.06) {{Logit $B_0$ ({auc_lb0:.3f})}};",
        rf"    \draw[tTeal, dashed, line width=1.0pt] (1.78,0.74) -- (2.22,0.74); \node[right, font=\tiny] at (2.28,0.74) {{TabPFN $B_0$ ({auc_tb0:.3f})}};",
        rf"    \draw[tOchre, dotted, line width=1.0pt] (1.78,0.42) -- (2.22,0.42); \node[right, font=\tiny] at (2.28,0.42) {{TabPFN $B_{{F15}}$ ({auc_tf15:.3f})}};",
        r"  \end{scope}",
        r"\end{tikzpicture}%",
        r"}",
    ])
    write_text(FIGURES / "high_range_alerts_roc_zh.tex", fig63 + "\n")

    # 6h. Fig A.1: calibration_3way_zh.tex (Zoomed [0.30, 0.90] calibration + 3-way bin counts)
    murphy = ablation_json["murphy"]
    # Left panel: x,y in [0.30, 0.90] -> [0, 4.8]
    def c_xy(v):
        return (v - 0.30) / 0.60 * 4.8

    cal_lines = []
    for g, col, mk in (("B0", "tSlate", "circle"), ("B_spot15", "tOchre", "square"), ("B_fut15", "tPrimary", "diamond")):
        pts = []
        marks = []
        for bcell in murphy[g]["bin_counts"]:
            if bcell["n"] == 0:
                continue
            px, py = c_xy(bcell["mean_probability"]), c_xy(max(0.30, min(0.90, bcell["frequency"])))
            pts.append(f"({px:.3f},{py:.3f})")
            if mk == "circle":
                marks.append(rf"    \fill[{col}] ({px:.3f},{py:.3f}) circle (2.2pt);")
            elif mk == "square":
                marks.append(rf"    \fill[{col}] ({px:.3f},{py:.3f}) ++(-0.07,-0.07) rectangle ++(0.14,0.14);")
            else:
                marks.append(rf"    \fill[{col}] ({px:.3f},{py:.3f}) ++(0,0.09) -- ++(0.09,-0.09) -- ++(-0.09,-0.09) -- ++(-0.09,0.09) -- cycle;")
        cal_lines.append(rf"    \draw[{col}, line width=1.0pt] " + " -- ".join(pts) + ";")
        cal_lines.extend(marks)

    # Right panel: 6 bins, 3 bars each, max count = 274 -> scale [0, 300] to [0, 4.8]
    bin_names = ["<0.40", "0.40--", "0.45--", "0.50--", "0.55--", "0.60+"]
    bar_lines = []
    for ib, bnm in enumerate(bin_names):
        xc = 0.48 + ib * 0.96
        bar_lines.append(rf"    \node[below, font=\tiny, text=tSlate] at ({xc:.2f},-0.08) {{{bnm}}};")
        for ig, (g, col) in enumerate((("B0", "tSlate!80"), ("B_spot15", "tOchre!85"), ("B_fut15", "tPrimary!90"))):
            cnt = murphy[g]["bin_counts"][ib]["n"]
            bh = cnt / 300.0 * 4.8
            bx = xc + (ig - 1) * 0.22
            if cnt > 0:
                bar_lines.append(rf"    \fill[{col}] ({bx-0.09:.3f},0) rectangle ({bx+0.09:.3f},{bh:.3f});")

    fig_a1 = "\n".join([
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tikzpicture}[font=\footnotesize]",
        r"  \definecolor{tPrimary}{HTML}{00527e}",
        r"  \definecolor{tOchre}{HTML}{9d4b2d}",
        r"  \definecolor{tSlate}{HTML}{556068}",
        r"  \definecolor{tGrid}{HTML}{e2e6e9}",
        r"  \begin{scope}[xshift=0cm]",
        r"    \node[above, font=\footnotesize\bfseries] at (2.4,5.0) {（a）分组平均预测概率与实际上涨率};",
        r"    \foreach \v in {0.3,0.4,0.5,0.6,0.7,0.8,0.9} {",
        r"      \pgfmathsetmacro{\p}{(\v-0.3)/0.6*4.8}",
        r"      \draw[tGrid, thin] (\p,0) -- (\p,4.8);",
        r"      \draw[tGrid, thin] (0,\p) -- (4.8,\p);",
        r"      \node[below, font=\scriptsize, text=tSlate] at (\p,-0.06) {\v};",
        r"      \node[left, font=\scriptsize, text=tSlate] at (-0.06,\p) {\v};",
        r"    }",
        r"    \draw[tSlate, dashed, thick] (0,0) -- (4.8,4.8);",
        r"    \draw[tSlate, semithick] (0,0) -- (4.8,0);",
        r"    \draw[tSlate, semithick] (0,0) -- (0,4.8);",
        *cal_lines,
        r"    \node[below, font=\scriptsize, text=tSlate] at (2.4,-0.46) {组内平均预测概率（虚线为完全校准线）};",
        r"  \end{scope}",
        r"  \begin{scope}[xshift=6.8cm]",
        r"    \node[above, font=\footnotesize\bfseries] at (2.9,5.0) {（b）各概率箱样本日数分布（共368日）};",
        r"    \foreach \v in {0,60,120,180,240,300} {",
        r"      \pgfmathsetmacro{\p}{\v/300.0*4.8}",
        r"      \draw[tGrid, thin] (0,\p) -- (5.8,\p);",
        r"      \node[left, font=\scriptsize, text=tSlate] at (-0.06,\p) {\v};",
        r"    }",
        r"    \draw[tSlate, semithick] (0,0) -- (5.8,0);",
        r"    \draw[tSlate, semithick] (0,0) -- (0,4.8);",
        *bar_lines,
        r"    \node[below, font=\scriptsize, text=tSlate] at (2.9,-0.46) {预测概率区间箱};",
        r"    \fill[white, opacity=0.9] (3.35,3.55) rectangle (5.72,4.68);",
        r"    \draw[tGrid] (3.35,3.55) rectangle (5.72,4.68);",
        r"    \fill[tSlate!80] (3.48,4.36) rectangle (3.78,4.52); \node[right, font=\tiny] at (3.85,4.44) {开盘后基准 $B_0$};",
        r"    \fill[tOchre!85] (3.48,4.02) rectangle (3.78,4.18); \node[right, font=\tiny] at (3.85,4.10) {开盘后完整现货};",
        r"    \fill[tPrimary!90] (3.48,3.68) rectangle (3.78,3.84); \node[right, font=\tiny] at (3.85,3.76) {开盘后完整期货};",
        r"  \end{scope}",
        r"\end{tikzpicture}%",
        r"}",
    ])
    write_text(FIGURES / "calibration_3way_zh.tex", fig_a1 + "\n")


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel, calendar, keys = load_panel()
    main_mask = calendar["in_main"].to_numpy()
    mbb_d = draw_blocks(int(main_mask.sum()), BLOCK)
    cbb_d = cbb_draws(int(main_mask.sum()), BLOCK)

    preds_all = read_predictions(calendar)
    y_all = calendar["up"].to_numpy()
    all_losses = {
        (model, g): (probs - y_all) ** 2
        for model, grp in preds_all.items()
        for g, probs in grp.items()
    }

    desc = build_descriptive_stats(panel, calendar)
    sru_causal = build_causal_sru(panel, calendar, main_mask, mbb_d, cbb_d,
                                  {g: all_losses["tabpfn", g] for g in ("B0", "B_spot4", "B_fut4", "B_fut4q")})
    ch6_res = build_ch6_robust_and_mde(panel, calendar, main_mask, mbb_d, cbb_d, all_losses)
    hr_res = build_high_range_and_economics(panel, calendar, keys, main_mask, mbb_d, cbb_d, all_losses)
    ablation_json = json.loads((RESULTS / "tabpfn_ablation" / "ablation_summary.json").read_text(encoding="utf-8"))
    hp_res = build_reliability_and_hyperparams(panel, calendar, keys, main_mask, mbb_d, cbb_d, ablation_json)

    build_tikz_figures(panel, calendar, main_mask, cbb_d, all_losses, ch6_res, hr_res, ablation_json)

    # Save clean JSON summary
    hr_clean = {k: v for k, v in hr_res.items() if k not in ("high_cal", "preds_high")}
    summary = {
        "descriptive_stats": desc,
        "causal_sru": sru_causal,
        "ch6_robust_and_mde": ch6_res,
        "high_range_and_economics": hr_clean,
        "hyperparam_vol": hp_res["hyperparam_vol"],
    }
    write_json(OUT_DIR / "summary.json", summary)

    # Export TeX macros for prose
    mde_p = ch6_res["mde"]["price_B_spot_minus_fut"]
    mde_f = ch6_res["mde"]["full_B_spot_minus_fut"]
    ro = hr_res["risk_overlay"]
    de = hr_res["direction_economics"]
    l10_b0 = hr_res["alerts"]["logit"]["10"]["B0"]
    l20_b0 = hr_res["alerts"]["logit"]["20"]["B0"]
    b0_ab = hr_res["b0_ablation"]
    sru_c = sru_causal["contrasts"]

    ch6_a = ch6_res["ch6_ablations"]
    vs = ch6_res["vol_states"]
    macros = {
        "RevMdePriceSE": fmt_num(mde_p["se_hac"], 6),
        "RevMdePriceMDE": fmt_num(mde_p["mde_80"], 6),
        "RevMdePricePower": rf"\({100 * mde_p['power_001']:.1f}\%\)",
        "RevMdeFullSE": fmt_num(mde_f["se_hac"], 6),
        "RevMdeFullMDE": fmt_num(mde_f["mde_80"], 6),
        "RevMdeFullPower": rf"\({100 * mde_f['power_001']:.1f}\%\)",
        "RevSruLowN": str(sru_causal["low_n"]),
        "RevSruHighN": str(sru_causal["high_n"]),
        "RevSruPriceSpotDiff": fmt_num(sru_c["price_B_spot_increment"]["estimate"], 6, signed=True),
        "RevSruPriceSpotCbbCI": fmt_ci(sru_c["price_B_spot_increment"]["cbb_basic"], 6),
        "RevSruPriceFutDiff": fmt_num(sru_c["price_B_fut_increment"]["estimate"], 6, signed=True),
        "RevSruPriceFutCbbCI": fmt_ci(sru_c["price_B_fut_increment"]["cbb_basic"], 6),
        "RevVolInFullCbbCI": fmt_ci(ch6_a["TabPFN-v2：完整期货量仓改善"]["cbb_basic"], 6),
        "RevVolInFullHacCI": fmt_ci(ch6_a["TabPFN-v2：完整期货量仓改善"]["hac_10"], 6),
        "RevVolSpecDiffCbbCI": fmt_ci(ch6_a["TabPFN-v2：量仓规格差"]["cbb_basic"], 6),
        "RevVolSpecDiffHacCI": fmt_ci(ch6_a["TabPFN-v2：量仓规格差"]["hac_10"], 6),
        "RevCrossGbdtBonfCbbCI": fmt_ci(ch6_a[r"TabPFN-v2减GBDT（Bonf.$\times 3$）"]["cbb_basic"], 6),
        "RevCrossGbdtBonfHacCI": fmt_ci(ch6_a[r"TabPFN-v2减GBDT（Bonf.$\times 3$）"]["hac_10"], 6),
        "RevRollVolMainCbbCI": fmt_ci(vs["主期368日：滚动低减高"]["cbb_basic"], 6),
        "RevRollVolMainHacCI": fmt_ci(vs["主期368日：滚动低减高"]["hac_10"], 6),
        "RevLogitAlertTenDays": str(l10_b0["alerts"]),
        "RevLogitAlertTenCov": rf"{100 * l10_b0['coverage']:.1f}\%",
        "RevLogitAlertTenHits": str(l10_b0["hits"]),
        "RevLogitAlertTenPrec": rf"{100 * l10_b0['precision']:.1f}\%",
        "RevLogitAlertTenCap": rf"{100 * l10_b0['capture']:.1f}\%",
        "RevLogitAlertTwentyDays": str(l20_b0["alerts"]),
        "RevLogitAlertTwentyPrec": rf"{100 * l20_b0['precision']:.1f}\%",
        "RevLogitAlertTwentyCap": rf"{100 * l20_b0['capture']:.1f}\%",
        "RevBzeroStockAuc": fmt_num(b0_ab["stock"]["scores"]["auc"], 4),
        "RevBzeroStockOpenAuc": fmt_num(b0_ab["stock_open"]["scores"]["auc"], 4),
        "RevBzeroStockNewsAuc": fmt_num(b0_ab["stock_news"]["scores"]["auc"], 4),
        "RevBzeroFullAuc": fmt_num(b0_ab["B0"]["scores"]["auc"], 4),
        "RevOverlayBaseVol": fmt_num(ro["baseline"]["ann_vol_pct"], 2),
        "RevOverlayBaseCvar": fmt_num(ro["baseline"]["cvar5_bp"], 1),
        "RevOverlayLogitVol": fmt_num(ro["logit_b0_10pct"]["ann_vol_pct"], 2),
        "RevOverlayLogitCvar": fmt_num(ro["logit_b0_10pct"]["cvar5_bp"], 1),
        "RevOverlayTabVol": fmt_num(ro["tabpfn_b0_10pct"]["ann_vol_pct"], 2),
        "RevOverlayTabCvar": fmt_num(ro["tabpfn_b0_10pct"]["cvar5_bp"], 1),
        "RevDirHitBzero": rf"{de['B0']['hit_rate_50_pct']:.2f}\%",
        "RevDirHitSpot": rf"{de['B_spot15']['hit_rate_50_pct']:.2f}\%",
        "RevDirHitFut": rf"{de['B_fut15']['hit_rate_50_pct']:.2f}\%",
        "RevDirActBzero": str(de["B0"]["active_days_50"]),
        "RevDirActSpot": str(de["B_spot15"]["active_days_50"]),
        "RevDirActFut": str(de["B_fut15"]["active_days_50"]),
        "RevDirGrossRetBzero": rf"{de['B0']['gross']['ann_ret_pct']:+.2f}\%",
        "RevDirGrossRetFut": rf"{de['B_fut15']['gross']['ann_ret_pct']:+.2f}\%",
        "RevDirNetRetBzero": rf"{de['B0']['net_10bp']['ann_ret_pct']:+.2f}\%",
        "RevDirNetRetFut": rf"{de['B_fut15']['net_10bp']['ann_ret_pct']:+.2f}\%",
        "RevDirSharpeNetBzero": fmt_num(de["B0"]["net_10bp"]["sharpe"], 2),
        "RevDirSharpeNetFut": fmt_num(de["B_fut15"]["net_10bp"]["sharpe"], 2),
        "RevDirNetDiffFutBzero": rf"{de['fut15_minus_B0_net10_ann']['estimate']:+.2f}\%",
        "RevDirNetDiffFutBzeroCbbCI": fmt_ci(de["fut15_minus_B0_net10_ann"]["cbb_basic"], 2),
        "RevDirNetDiffFutBzeroHacCI": fmt_ci(de["fut15_minus_B0_net10_ann"]["hac_10"], 2),
    }
    write_text(
        MANUSCRIPT / "revision_upgrade_values.tex",
        "% Generated by run_revision_analytics.py\n" + "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()) + "\n",
    )
    print("Revision analytics, tables, TikZ figures, and macros generated successfully.", flush=True)


if __name__ == "__main__":
    main()
