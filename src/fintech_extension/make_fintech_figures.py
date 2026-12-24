#!/usr/bin/env python3
"""
Stage 3: Generate 3 publication-resolution SVG + PNG figures matching thesis_revision visual style:
  1. fig_fintech_architecture.{svg,png}  - End-to-end Pre-Opening Alternative Data Audit & Risk-Control Engine
  2. fig_multisource_forest.{svg,png}    - Cross-Model Multi-Source Incremental Brier Forest Plot (incl. TabPFN-v2)
  3. fig_online_monitoring_924.{svg,png} - Online Monitoring Replay around 2024-09-24 Regime Shift (Cum. dBrier, e-value & SRU)
"""
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("<TREASURY_ROOT>")
REV_DIR = ROOT / "thesis_revision"
FIN_DIR = ROOT / "thesis_fintech"
FIG_DIR = FIN_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Exact color palette from thesis_revision/make_figures.py
BLACK = "#172732"
SLATE = "#4c5e69"
GRID = "#d7e0e4"
NAVY = "#185d7b"
OCHRE = "#9d4b2d"
TEAL = "#346e64"
LIGHT = "#e7f1f3"
CASH = "#f4ede3"
SOFT_RED = "#f8ebe6"
FONT = "STHeiti, PingFang SC, Hiragino Sans GB, sans-serif"


def esc(s):
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def svg_wrap(w, h, body):
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>\n'
        f'{body}\n'
        f'</svg>\n'
    )


def render_png(svg_path: Path, size: int = 2400):
    """Attempt SVG->PNG via macOS qlmanage; gracefully skip if sandbox blocks QuickLook XPC."""
    cmd = ["qlmanage", "-t", "-s", str(size), "-o", str(svg_path.parent), str(svg_path)]
    try:
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        produced = svg_path.parent / (svg_path.name + ".png")
        target = svg_path.with_suffix(".png")
        if res.returncode == 0 and produced.exists():
            produced.replace(target)
            return target
    except Exception:
        pass
    return None


def draw_architecture():
    w, h = 2400, 1340
    els = []

    def rect(x, y, rw, rh, fill=LIGHT, stroke=GRID, sw=3, rx=18):
        els.append(f'<rect x="{x}" y="{y}" width="{rw}" height="{rh}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def txt(x, y, s, size=34, color=BLACK, weight="normal", anchor="middle"):
        els.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}" dominant-baseline="middle">{esc(s)}</text>')

    def arrow(x1, y1, x2, y2, color=SLATE, sw=4):
        els.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"/>')
        ang = math.atan2(y2 - y1, x2 - x1)
        p1 = (x2 - 20 * math.cos(ang + 0.45), y2 - 20 * math.sin(ang + 0.45))
        p2 = (x2 - 20 * math.cos(ang - 0.45), y2 - 20 * math.sin(ang - 0.45))
        els.append(f'<polygon points="{x2},{y2} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" fill="{color}"/>')

    # Title banner
    txt(1200, 62, "端到端盘前多源另类数据准入审计与智能风控引擎架构", 48, NAVY, "bold")
    txt(1200, 114, "严格零前视时点约束（09:00 官方截点 · 严格滞后利率与社交情绪 · 09:25 开盘更新）", 28, SLATE)

    # Layer labels on left
    layers = [
        (165, 250, "第一层\n数据接入与\nSchema 审计", NAVY),
        (455, 230, "第二层\n跨模型滚动\n概率推理", TEAL),
        (725, 230, "第三层\n三支柱统计\n准入审计", OCHRE),
        (995, 270, "第四层\n在线监控与\n盘前风控闸门", NAVY),
    ]
    for y, lh, label, col in layers:
        rect(60, y, 250, lh, fill=col, stroke=col, rx=16)
        lines = label.split("\n")
        cy = y + lh / 2
        for i, ln in enumerate(lines):
            txt(185, cy + (i - (len(lines) - 1) / 2) * 44, ln, 32 if i == 0 else 29, "#ffffff", "bold" if i == 0 else "normal")

    # Layer 1 boxes (4 data sources)
    l1_boxes = [
        (350, "官方硬公告（09:00 截点）", "统计局首发 PMI/CPI/PPI/GDP\n央行逆回购 4 列 Schema 修复\n历史语料无穿越 LSA 与词频", LIGHT),
        (855, "宏观利率（严格早于 d 日）", "中债 1/3/5/7/10Y 现货曲线\n2/5/10Y 国债期货主力连续合约\nCieslak–Pang 四结构冲击分解", CASH),
        (1360, "社交情绪流（PostDate < d）", "880 万条雪球日频发帖聚合\n吸收 309 个周末/节假日窗口\n沪深 300 / 中证 800 / 全市场", LIGHT),
        (1865, "指数行情与开盘状态", "沪深 300 历史收益与波动\n09:25 集合竞价开盘缺口 Γ_d\n统一收盘标签 Y_d = 1{C_d > O_d}", CASH),
    ]
    for bx, title, desc, fl in l1_boxes:
        rect(bx, 165, 475, 250, fill=fl, stroke=GRID)
        txt(bx + 237, 212, title, 29, NAVY, "bold")
        for i, ln in enumerate(desc.split("\n")):
            txt(bx + 237, 272 + i * 44, ln, 25, BLACK)
        arrow(bx + 237, 415, bx + 237, 452, SLATE, 4)

    # Layer 2 boxes (Models & Time Wall)
    rect(350, 455, 1990, 230, fill="#f7fafb", stroke=TEAL, sw=3)
    m_boxes = [
        (385, 455, "正则化 Logit 与强收缩 Ridge", "统一惩罚 C = 0.01 · 强 L2 (z = 10)\n高维 RFF 路径 · 动态 ECM-Probit"),
        (870, 455, "梯度提升树（GBDT）", "开发期叶容量选择（叶 5 vs 叶 30）\n事件条件中心化消除零占位共线性"),
        (1355, 455, "表格基础模型（TabPFN-v2）", "1,000 / 750 日上下文贝叶斯推理\n2025H2 126 日发布后时间墙隔离"),
        (1840, 455, "嵌套四格与等权集成", "A0 / A1（盘前）与 B0 / B1（开盘后）\n同日配对比较 · 每 21 日滚动重估"),
    ]
    for bx, _, title, desc in m_boxes:
        rect(bx, 480, 465, 180, fill="#ffffff", stroke=GRID, sw=2)
        txt(bx + 232, 524, title, 27, TEAL, "bold")
        for i, ln in enumerate(desc.split("\n")):
            txt(bx + 232, 578 + i * 40, ln, 23, BLACK)
    for ax in (617, 1102, 1587, 2072):
        arrow(ax, 685, ax, 722, SLATE, 4)

    # Layer 3 boxes (Three-pillar audit)
    a_boxes = [
        (350, "嵌套方差调整（Clark–West）", "剥离大嵌套模型多余参数方差\n检验总体真实信号（期货 p1=0.075）"),
        (855, "条件预测能力（Giacomini–White）", "多状态工具联合 Wald 检验\n两步混合动态切换器（241→368日）"),
        (1360, "任意停时序贯检验（e-value）", "Henzi–Ziegel GROW 鞅过程\n防止滚动回测反复窥视样本失效"),
        (1865, "非对称漂移与叠加审计", "涨跌日分别检验概率漂移方向\n识别多源盲目叠加的方差恶化陷阱"),
    ]
    for bx, title, desc in a_boxes:
        rect(bx, 725, 475, 230, fill=SOFT_RED, stroke=OCHRE, sw=2)
        txt(bx + 237, 780, title, 28, OCHRE, "bold")
        for i, ln in enumerate(desc.split("\n")):
            txt(bx + 237, 845 + i * 44, ln, 24, BLACK)
        arrow(bx + 237, 955, bx + 237, 992, SLATE, 4)

    # Layer 4 boxes (Online monitoring & pre-trade risk gate)
    r_boxes = [
        (350, 635, "在线衰减监测与 SRU 状态开关", "实时追踪序贯 e-value 与 20 日短端利率波动（SRU）\n低 SRU 启用结构冲击信号（CW +2.55‰, p1=0.035）\n高 SRU 与体制切换期（如 9·24）自动触发降权熔断", LIGHT),
        (1020, 635, "多源准入分级判据（ROI 审计）", "无强收缩/基础模型保护时拒绝多源盲目叠加\n（Logit/GBDT 双源叠加 Brier 显著恶化 5.6‰–9.3‰）\n仅允许通过配对损失与校准核验的新数据源入库", CASH),
        (1690, 650, "高置信盘前风控闸门（p_d > 0.55）", "国债信息：触发日波动压降 30%–43%，规避极端回撤\nTabPFN-v2 现货+情绪双源：胜率 67.9%、均收益 +14.2bp\n最差单日回撤由 −446.3bp 收窄至 −222.0bp", LIGHT),
    ]
    for bx, rw, title, desc, fl in r_boxes:
        rect(bx, 995, rw, 270, fill=fl, stroke=NAVY, sw=3)
        txt(bx + rw / 2, 1048, title, 30, NAVY, "bold")
        for i, ln in enumerate(desc.split("\n")):
            txt(bx + rw / 2, 1112 + i * 46, ln, 24, BLACK)

    svg_path = FIG_DIR / "fig_fintech_architecture.svg"
    svg_path.write_text(svg_wrap(w, h, "\n".join(els)), encoding="utf-8")
    png_path = render_png(svg_path, 2400)
    print("Saved:", svg_path, "and", png_path)


def draw_forest():
    emp = json.loads((FIN_DIR / "results" / "stage2_empirical_results.json").read_text())
    tpfn = json.loads((FIN_DIR / "results" / "stage2_tabpfn_results.json").read_text())

    # Assemble rows: (group_header_or_None, label, delta, lo, hi, color, marker_type, note)
    m1 = emp["module1_spot_vs_tfut_1000d"]["main_368d"]
    m2 = emp["module2a_three_source_750d"]["main_368d"]
    tp_m1 = tpfn["module1_tabpfn_tfut_368d_w1000"]
    tp_m2 = tpfn["module2a_tabpfn_368d_w750"]

    rows = [
        ("HEADER", "【模块 1：国债现货 vs 国债期货（368 日主留出期，1,000 日滚动窗）】", 0, 0, 0, NAVY, "", ""),
        ("ITEM", "TabPFN-v2：中债现货曲线（原主规格）", -0.000607, -0.002867, 0.001270, NAVY, "circle", "−0.61"),
        ("ITEM", "TabPFN-v2：国债期货主力合约（p1=0.075）", tp_m1["delta_brier"], tp_m1["ci95_brier"][0], tp_m1["ci95_brier"][1], TEAL, "triangle", "+1.24"),
        ("ITEM", "统一惩罚 Logit：国债期货主力合约", m1["logit"]["B1_tfut"]["delta_brier"], m1["logit"]["B1_tfut"]["ci95_brier"][0], m1["logit"]["B1_tfut"]["ci95_brier"][1], SLATE, "square", "−2.08"),
        ("ITEM", "强收缩 Ridge (z=10)：国债期货主力合约", m1["ridge"]["B1_tfut"]["delta_brier"], m1["ridge"]["B1_tfut"]["ci95_brier"][0], m1["ridge"]["B1_tfut"]["ci95_brier"][1], SLATE, "diamond", "−0.09"),
        ("ITEM", "等权集成：国债期货主力合约", m1["ensemble"]["B1_tfut"]["delta_brier"], m1["ensemble"]["B1_tfut"]["ci95_brier"][0], m1["ensemble"]["B1_tfut"]["ci95_brier"][1], NAVY, "circle", "−2.33"),
        ("HEADER", "【模块 2A：三源信息准入审计与叠加陷阱（368 日主留出期，750 日配对窗）】", 0, 0, 0, NAVY, "", ""),
        ("ITEM", "TabPFN-v2：单加中债现货", tp_m2["B1_spot"]["delta_brier"], tp_m2["B1_spot"]["ci95_brier"][0], tp_m2["B1_spot"]["ci95_brier"][1], NAVY, "circle", "−1.06"),
        ("ITEM", "TabPFN-v2：单加雪球沪深 300 情绪", tp_m2["B1_sent_c300"]["delta_brier"], tp_m2["B1_sent_c300"]["ci95_brier"][0], tp_m2["B1_sent_c300"]["ci95_brier"][1], TEAL, "triangle", "−1.62"),
        ("ITEM", "TabPFN-v2：现货 + 雪球双源叠加（抗过拟合）", tp_m2["B1_spot_sent300"]["delta_brier"], tp_m2["B1_spot_sent300"]["ci95_brier"][0], tp_m2["B1_spot_sent300"]["ci95_brier"][1], TEAL, "circle", "−1.32"),
        ("ITEM", "统一惩罚 Logit：雪球中证 800 情绪", m2["logit"]["B1_sent_c800"]["delta_brier"], m2["logit"]["B1_sent_c800"]["ci95_brier"][0], m2["logit"]["B1_sent_c800"]["ci95_brier"][1], SLATE, "square", "−1.24"),
        ("ITEM", "统一惩罚 Logit：现货 + 雪球双源叠加*", m2["logit"]["B1_spot_sent300"]["delta_brier"], m2["logit"]["B1_spot_sent300"]["ci95_brier"][0], m2["logit"]["B1_spot_sent300"]["ci95_brier"][1], OCHRE, "square", "−5.65*"),
        ("ITEM", "GBDT (叶 5)：现货 + 雪球双源叠加*", m2["gbdt"]["B1_spot_sent300"]["delta_brier"], m2["gbdt"]["B1_spot_sent300"]["ci95_brier"][0], m2["gbdt"]["B1_spot_sent300"]["ci95_brier"][1], OCHRE, "square", "−9.26*"),
        ("ITEM", "等权集成：现货 + 雪球双源叠加*", m2["ensemble"]["B1_spot_sent300"]["delta_brier"], m2["ensemble"]["B1_spot_sent300"]["ci95_brier"][0], m2["ensemble"]["B1_spot_sent300"]["ci95_brier"][1], OCHRE, "diamond", "−3.74*"),
    ]

    w, h = 2400, 1460
    x0, x1 = 910, 2240
    y0, y1 = 150, 1280
    xmin, xmax = -18.0, 6.0

    def sx(v):
        return x0 + (v - xmin) * (x1 - x0) / (xmax - xmin)

    els = []
    els.append(f'<text x="1200" y="64" font-family="{FONT}" font-size="44" font-weight="bold" fill="{BLACK}" text-anchor="middle">跨模型多源另类数据开盘后预测增量与 95% 移动区块置信区间</text>')
    els.append(f'<text x="1200" y="112" font-family="{FONT}" font-size="27" fill="{SLATE}" text-anchor="middle">单位：千分之一 Brier 损失差（正值表示改善；浅蓝阴影为 ±1 实际意义门槛；* 表示 95% 区间整体为负）</text>')

    # Shaded +-1 threshold band
    els.append(f'<rect x="{sx(-1):.1f}" y="{y0}" width="{sx(1)-sx(-1):.1f}" height="{y1-y0}" fill="{LIGHT}"/>')

    # Vertical grid lines
    for tick in (-18, -15, -12, -9, -6, -3, 0, 3, 6):
        xx = sx(tick)
        col = BLACK if tick == 0 else GRID
        sw = 3.5 if tick == 0 else 2
        dash = ' stroke-dasharray="10,8"' if tick == 0 else ""
        els.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        els.append(f'<text x="{xx:.1f}" y="{y1+42}" font-family="{FONT}" font-size="30" fill="{BLACK}" text-anchor="middle">{tick:+d}</text>')
    els.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="{BLACK}" stroke-width="3"/>')
    els.append(f'<text x="{(x0+x1)/2:.1f}" y="{y1+98}" font-family="{FONT}" font-size="33" fill="{BLACK}" text-anchor="middle">开盘后配对 Brier 增量 Δpost（千分之一 Brier 单位）</text>')

    # Plot rows
    step = (y1 - y0 - 40) / len(rows)
    for i, (kind, label, val, lo, hi, col, mk, note) in enumerate(rows):
        yy = y0 + 35 + i * step
        if kind == "HEADER":
            els.append(f'<text x="70" y="{yy:.1f}" font-family="{FONT}" font-size="30" font-weight="bold" fill="{NAVY}" dominant-baseline="middle">{esc(label)}</text>')
            continue
        els.append(f'<text x="{x0-24}" y="{yy:.1f}" font-family="{FONT}" font-size="28" fill="{BLACK}" text-anchor="end" dominant-baseline="middle">{esc(label)}</text>')
        px = sx(val * 1000.0)
        lx = sx(max(lo * 1000.0, xmin))
        hx = sx(min(hi * 1000.0, xmax))
        els.append(f'<line x1="{lx:.1f}" y1="{yy:.1f}" x2="{hx:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="5.5"/>')
        els.append(f'<line x1="{lx:.1f}" y1="{yy-13:.1f}" x2="{lx:.1f}" y2="{yy+13:.1f}" stroke="{col}" stroke-width="4"/>')
        els.append(f'<line x1="{hx:.1f}" y1="{yy-13:.1f}" x2="{hx:.1f}" y2="{yy+13:.1f}" stroke="{col}" stroke-width="4"/>')
        if mk == "circle":
            els.append(f'<circle cx="{px:.1f}" cy="{yy:.1f}" r="11" fill="{col}"/>')
        elif mk == "square":
            els.append(f'<rect x="{px-10:.1f}" y="{yy-10:.1f}" width="20" height="20" fill="{col}"/>')
        elif mk == "triangle":
            els.append(f'<polygon points="{px:.1f},{yy-13:.1f} {px+12:.1f},{yy+10:.1f} {px-12:.1f},{yy+10:.1f}" fill="{col}"/>')
        else:
            els.append(f'<polygon points="{px:.1f},{yy-12:.1f} {px+12:.1f},{yy:.1f} {px:.1f},{yy+12:.1f} {px-12:.1f},{yy:.1f}" fill="{col}"/>')
        # Right value annotation
        els.append(f'<text x="{hx+16:.1f}" y="{yy:.1f}" font-family="{FONT}" font-size="25" font-weight="bold" fill="{col}" dominant-baseline="middle">{esc(note)}</text>')

    svg_path = FIG_DIR / "fig_multisource_forest.svg"
    svg_path.write_text(svg_wrap(w, h, "\n".join(els)), encoding="utf-8")
    png_path = render_png(svg_path, 2400)
    print("Saved:", svg_path, "and", png_path)


def draw_online_monitoring():
    """Replay 609-day online monitoring: Cumulative paired Brier diff, Henzi-Ziegel e-value, and 20d SRU around 2024-09-24."""
    tp_rows = list(csv.DictReader(open(REV_DIR / "predictions" / "test_tabpfn_k3.csv", encoding="utf-8-sig")))
    lg_rows = list(csv.DictReader(open(REV_DIR / "predictions" / "test_sens_logit_shared.csv", encoding="utf-8-sig")))
    panel = {r["trade_date"]: r for r in csv.DictReader(open(REV_DIR / "data" / "official_news_panel.csv", encoding="utf-8-sig"))}

    dates = [r["trade_date"] for r in tp_rows]
    n = len(dates)

    # Compute 20d SRU proxy (rolling std of 1y yield 1d change) strictly causally from panel
    all_dates = sorted(panel.keys())
    y1_d = [float(panel[d].get("yield_1y_change_1", 0.0) or 0.0) for d in all_dates]
    sru_map = {}
    for i, d in enumerate(all_dates):
        win = y1_d[max(0, i - 19): i + 1]
        m = sum(win) / len(win)
        sru_map[d] = math.sqrt(sum((x - m) ** 2 for x in win) / len(win)) * 100.0  # in bps

    sru_series = [sru_map[d] for d in dates]
    sru_med = sorted(sru_series)[len(sru_series) // 2]

    # Cumulative paired Brier diff (B0 - B1) and Henzi-Ziegel GROW e-value trajectory (H0: B1 dominates B0 -> evidence B0 > B1)
    def calc_traj(rows):
        cum = []
        s = 0.0
        xis = [l / 6.0 for l in range(1, 6)]
        lps = [0.0] * 5
        ev = []
        for r in rows:
            y = int(float(r["up"]))
            p0, p1 = float(r["p_B0"]), float(r["p_B1"])
            s += (y - p0) ** 2 - (y - p1) ** 2
            cum.append(s)
            # e-value testing H0: B1 not worse than B0 (large e => drift/degradation alert!)
            m = max(1e-6, min(1.0 - 1e-6, 0.5 * (p0 + p1)))
            if abs(p0 - p1) >= 1e-12:
                for k, xi in enumerate(xis):
                    eta = max(1e-6, min(1.0 - 1e-6, xi * m + (1.0 - xi) * p0))
                    e_t = (eta / m) if y == 1 else ((1.0 - eta) / (1.0 - m))
                    lps[k] += math.log(max(e_t, 1e-15))
            ev.append(sum(math.exp(lp) for lp in lps) / 5.0)
        return cum, ev

    tp_cum, tp_ev = calc_traj(tp_rows)
    lg_cum, lg_ev = calc_traj(lg_rows)

    idx_924 = next(i for i, d in enumerate(dates) if d >= "2024-09-24")
    idx_main = next(i for i, d in enumerate(dates) if d >= "2024-07-01")
    idx_pub = next(i for i, d in enumerate(dates) if d >= "2025-07-01")

    w, h = 2400, 1460
    x0, x1 = 210, 2280
    def sx(i): return x0 + i * (x1 - x0) / (n - 1)

    els = []
    els.append(f'<text x="1200" y="60" font-family="{FONT}" font-size="44" font-weight="bold" fill="{BLACK}" text-anchor="middle">2024 年 9·24 政策体制切换期在线模型监控与 SRU 状态回放（609 日官方留出全期）</text>')
    els.append(f'<text x="1200" y="108" font-family="{FONT}" font-size="26" fill="{SLATE}" text-anchor="middle">浅红背景为高短端利率不确定性状态（20 日 1Y 收益率变动波动率大于中位数 {sru_med:.2f} bp），适合触发国债特征降权熔断</text>')

    # Helper to draw high-SRU vertical bands
    def draw_sru_bands(ya, yb):
        in_band = False
        start = 0
        for i in range(n):
            hi = sru_series[i] > sru_med
            if hi and not in_band:
                start = i
                in_band = True
            elif not hi and in_band:
                els.append(f'<rect x="{sx(start):.1f}" y="{ya}" width="{max(2.0, sx(i)-sx(start)):.1f}" height="{yb-ya}" fill="{SOFT_RED}" opacity="0.75"/>')
                in_band = False
        if in_band:
            els.append(f'<rect x="{sx(start):.1f}" y="{ya}" width="{sx(n-1)-sx(start):.1f}" height="{yb-ya}" fill="{SOFT_RED}" opacity="0.75"/>')

    # --- Panel A: Cumulative paired Brier diff ---
    ya0, ya1 = 175, 700
    draw_sru_bands(ya0, ya1)
    ymin_a, ymax_a = -0.9, 0.6
    def sya(v): return ya1 - (v - ymin_a) * (ya1 - ya0) / (ymax_a - ymin_a)

    els.append(f'<text x="{x0}" y="{ya0-22}" font-family="{FONT}" font-size="31" font-weight="bold" fill="{NAVY}">（a）累计配对 Brier 损失差 ∑(L_B0 − L_B1)（低于 0 表示加入国债累计拖累）</text>')
    for tick in (-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6):
        yy = sya(tick)
        els.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{BLACK if tick==0 else GRID}" stroke-width="{3 if tick==0 else 2}"{" stroke-dasharray=\"8,6\"" if tick==0 else ""}/>')
        els.append(f'<text x="{x0-22}" y="{yy:.1f}" font-family="{FONT}" font-size="27" fill="{BLACK}" text-anchor="end" dominant-baseline="middle">{tick:+.1f}</text>')

    pts_tp = " ".join(f"{sx(i):.1f},{sya(tp_cum[i]):.1f}" for i in range(n))
    pts_lg = " ".join(f"{sx(i):.1f},{sya(lg_cum[i]):.1f}" for i in range(n))
    els.append(f'<polyline points="{pts_tp}" fill="none" stroke="{NAVY}" stroke-width="5"/>')
    els.append(f'<polyline points="{pts_lg}" fill="none" stroke="{TEAL}" stroke-width="4.5" stroke-dasharray="14,8"/>')
    els.append(f'<rect x="{x0}" y="{ya0}" width="{x1-x0}" height="{ya1-ya0}" fill="none" stroke="{BLACK}" stroke-width="2.5"/>')

    # Legend Panel A
    els.append(f'<line x1="1540" y1="215" x2="1610" y2="215" stroke="{NAVY}" stroke-width="5"/>')
    els.append(f'<text x="1625" y="215" font-family="{FONT}" font-size="26" fill="{BLACK}" dominant-baseline="middle">TabPFN-v2 主规格</text>')
    els.append(f'<line x1="1910" y1="215" x2="1980" y2="215" stroke="{TEAL}" stroke-width="4.5" stroke-dasharray="14,8"/>')
    els.append(f'<text x="1995" y="215" font-family="{FONT}" font-size="26" fill="{BLACK}" dominant-baseline="middle">统一惩罚 Logit</text>')

    # --- Panel B: Henzi-Ziegel sequential e-value (evidence of B1 degradation) + SRU ---
    yb0, yb1 = 815, 1300
    draw_sru_bands(yb0, yb1)
    ymax_b = max(2.2, max(max(tp_ev), max(lg_ev)) * 1.15)
    ymin_b = 0.0
    def syb(v): return yb1 - (v - ymin_b) * (yb1 - yb0) / (ymax_b - ymin_b)

    els.append(f'<text x="{x0}" y="{yb0-22}" font-family="{FONT}" font-size="31" font-weight="bold" fill="{OCHRE}">（b）Henzi–Ziegel 任意停时序贯 e-value（检验 H0: 含国债不劣于基准；1.0 为中性基线）</text>')
    for tick in (0.0, 0.5, 1.0, 1.5, 2.0):
        if tick > ymax_b:
            continue
        yy = syb(tick)
        els.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{SLATE if tick==1.0 else GRID}" stroke-width="{3 if tick==1.0 else 2}"{" stroke-dasharray=\"8,6\"" if tick==1.0 else ""}/>')
        els.append(f'<text x="{x0-22}" y="{yy:.1f}" font-family="{FONT}" font-size="27" fill="{BLACK}" text-anchor="end" dominant-baseline="middle">{tick:.1f}</text>')

    pts_ev_tp = " ".join(f"{sx(i):.1f},{syb(tp_ev[i]):.1f}" for i in range(n))
    pts_ev_lg = " ".join(f"{sx(i):.1f},{syb(lg_ev[i]):.1f}" for i in range(n))
    els.append(f'<polyline points="{pts_ev_tp}" fill="none" stroke="{OCHRE}" stroke-width="5"/>')
    els.append(f'<polyline points="{pts_ev_lg}" fill="none" stroke="{TEAL}" stroke-width="4" stroke-dasharray="10,7"/>')
    els.append(f'<rect x="{x0}" y="{yb0}" width="{x1-x0}" height="{yb1-yb0}" fill="none" stroke="{BLACK}" stroke-width="2.5"/>')

    # Legend Panel B
    els.append(f'<line x1="1450" y1="855" x2="1520" y2="855" stroke="{OCHRE}" stroke-width="5"/>')
    els.append(f'<text x="1535" y="855" font-family="{FONT}" font-size="26" fill="{BLACK}" dominant-baseline="middle">TabPFN-v2 序贯 e_t (峰值 {max(tp_ev):.2f})</text>')
    els.append(f'<line x1="1950" y1="855" x2="2020" y2="855" stroke="{TEAL}" stroke-width="4" stroke-dasharray="10,7"/>')
    els.append(f'<text x="2035" y="855" font-family="{FONT}" font-size="26" fill="{BLACK}" dominant-baseline="middle">Logit 序贯 e_t</text>')

    # Key vertical milestones across both panels (staggered to avoid any label overlap)
    for idx_m, lbl, col, dx, dy, anc in [
        (idx_main, "2024-07 主留出起点", SLATE, -12, 34, "end"),
        (idx_924, "2024-09-24 政策切换节点", OCHRE, 12, 74, "start"),
        (idx_pub, "2025-07 模型发表后时间墙", NAVY, 12, 114, "start"),
    ]:
        xm = sx(idx_m)
        els.append(f'<line x1="{xm:.1f}" y1="{ya0}" x2="{xm:.1f}" y2="{ya1}" stroke="{col}" stroke-width="3" stroke-dasharray="8,6"/>')
        els.append(f'<line x1="{xm:.1f}" y1="{yb0}" x2="{xm:.1f}" y2="{yb1}" stroke="{col}" stroke-width="3" stroke-dasharray="8,6"/>')
        els.append(f'<text x="{xm+dx:.1f}" y="{ya0+dy}" font-family="{FONT}" font-size="24" font-weight="bold" fill="{col}" text-anchor="{anc}">{esc(lbl)}</text>')

    # X-axis date ticks
    for target in ("2023-07", "2024-01", "2024-07", "2025-01", "2025-07", "2025-12"):
        match = next((i for i, d in enumerate(dates) if d >= target), n - 1)
        xx = sx(match)
        els.append(f'<text x="{xx:.1f}" y="{yb1+44}" font-family="{FONT}" font-size="28" fill="{BLACK}" text-anchor="middle">{target}</text>')
    els.append(f'<text x="{(x0+x1)/2:.1f}" y="{yb1+100}" font-family="{FONT}" font-size="32" fill="{BLACK}" text-anchor="middle">评价日期（2023 年 7 月至 2025 年 12 月，共 609 个交易日）</text>')

    svg_path = FIG_DIR / "fig_online_monitoring_924.svg"
    svg_path.write_text(svg_wrap(w, h, "\n".join(els)), encoding="utf-8")
    png_path = render_png(svg_path, 2400)
    print("Saved:", svg_path, "and", png_path)


if __name__ == "__main__":
    draw_architecture()
    draw_forest()
    draw_online_monitoring()
