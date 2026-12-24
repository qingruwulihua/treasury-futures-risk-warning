"""Render the combined thesis tables and main figure from the archived results.

The primary sample, model and comparison come from the frozen protocol. Table
notes describe the paired moving-block intervals and the separate legacy
samples. The script only reads the saved summaries and writes TeX/PDF assets.
"""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MANUSCRIPT = ROOT / "manuscript"
TABLES = MANUSCRIPT / "tables"
MODELS = {"tabpfn": "TabPFN-v2", "logit": "Logit", "gbdt": "GBDT", "ensemble": "等权组合"}

GROUP_LABELS = {
    "A0": "无国债", "B0": "无国债",
    "A_spot15": "完整现货", "B_spot15": "完整现货",
    "A_fut15": "完整期货", "B_fut15": "完整期货",
    "A_spot4": "现货价格", "B_spot4": "现货价格",
    "A_fut4": "期货价格", "B_fut4": "期货价格",
    "B_fut4q": "期货价格及量仓",
}

DESIGNS = {
    "full": ("完整规格", ("A0", "A_spot15", "A_fut15", "B0", "B_spot15", "B_fut15")),
    "price": ("同期限价格", ("A0", "A_spot4", "A_fut4", "B0", "B_spot4", "B_fut4", "B_fut4q")),
}

NOTE = r"368个共同主评价日。增量为对照组减扩展组的逐日Brier损失均值。区间采用20日移动区块成对重抽5,000次。"
SIX = "S[table-format=1.6]"
EFFECT = "S[table-format=+1.6]"
FOUR = "S[table-format=1.4]"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def json_data(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tex(path, text):
    path.write_text("% Generated from the archived result files.\n" + text.strip() + "\n", encoding="utf-8")


def effect(row, digits=6):
    return f"{float(row['estimate']):+.{digits}f}"


def interval(row, digits=6):
    low = float(row["ci_low"] if "ci_low" in row else row["low"])
    high = float(row["ci_high"] if "ci_high" in row else row["high"])
    return rf"\([{low:.{digits}f},\,{high:.{digits}f}]\)"


def mathnum(value, digits=6, signed=False):
    spec = f"+.{digits}f" if signed else f".{digits}f"
    return rf"\({float(value):{spec}}\)"


def table(name, caption, columns, headers, rows, note, *, compact=False, tabcolsep=None):
    size = r"\footnotesize" if compact else r"\small"
    sep = tabcolsep if tabcolsep is not None else ("3pt" if compact else "5pt")
    parts = [
        r"\begin{table}[htbp]", r"\centering" + size,
        rf"\setlength{{\tabcolsep}}{{{sep}}}",
        rf"\caption{{{caption}}}", rf"\label{{tab:{name}}}",
        r"\begin{threeparttable}", rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule",
        " & ".join(headers) + r" \\", r"\midrule",
    ]
    for row in rows:
        parts.append(r"\addlinespace[2pt]" if row is None else " & ".join(row) + r" \\")
    parts.extend([
        r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}[para,flushleft]",
        rf"\footnotesize\item[] 注\quad {note}",
        r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}",
    ])
    tex(TABLES / f"{name}.tex", "\n".join(parts))


def score_tables(scores, main):
    keys = {
        "A_spot15": "full_A_spot_increment", "B_spot15": "full_B_spot_increment",
        "A_fut15": "full_A_fut_increment", "B_fut15": "full_B_fut_increment",
        "A_spot4": "price_A_spot_increment", "B_spot4": "price_B_spot_increment",
        "A_fut4": "price_A_fut_increment", "B_fut4": "price_B_fut_increment",
        "B_fut4q": "price_B_volume_increment",
    }
    for design, (title, groups) in DESIGNS.items():
        rows = []
        for g in groups:
            label = "盘前" if g == "A0" else "开盘后" if g == "B0" else ""
            row = scores[("tabpfn", "main_368", g)]
            assert int(row["n"]) == 368
            if g == "B0":
                rows.append(None)
            comparison = main.get(("tabpfn", keys.get(g)))
            rows.append([
                label, GROUP_LABELS[g], f"{float(row['brier']):.6f}", f"{float(row['log_loss']):.6f}",
                f"{float(row['auc']):.4f}", effect(comparison) if comparison else r"\multicolumn{1}{c}{—}",
                interval(comparison) if comparison else "—",
            ])
        note = NOTE + r"同一时点共用无国债基准。Brier和对数损失越低越好，AUC越高表示排序能力越强。"
        if design == "price":
            note += r"末行的对照为开盘后仅含四项期货价格特征的模型。两组只相差四项量仓字段。"
        table(f"merge_{design}_scores", f"TabPFN-v2的{title}预测评分与相对增量",
              f"ll{SIX}{SIX}{FOUR}{EFFECT}c",
              ["时点", "附加信息", "{Brier}", "{对数损失}", "{AUC}", "{增量}", r"95\%区间"],
              rows, note, compact=True)


def paired_tables(main, contrast_rows, ablation=None):
    outcomes = [
        ("完整规格", r"盘前现货损失减期货损失", "full_A_spot_minus_fut"),
        ("", r"开盘后现货损失减期货损失", "full_B_spot_minus_fut"),
        ("", r"现货盘前增量减开盘后增量", "full_spot_pre_minus_post"),
        ("", r"期货盘前增量减开盘后增量", "full_fut_pre_minus_post"),
        ("同期限价格", r"盘前现货损失减期货损失", "price_A_spot_minus_fut"),
        ("", r"{\heiti\bfseries 开盘后现货损失减期货损失}", "price_B_spot_minus_fut"),
        ("", r"现货盘前增量减开盘后增量", "price_spot_pre_minus_post"),
        ("", r"期货盘前增量减开盘后增量", "price_fut_pre_minus_post"),
    ]
    rows = []
    for family, label, k in outcomes:
        if family == "同期限价格":
            rows.append(None)
        row = main[("tabpfn", k)]
        if k == "price_B_spot_minus_fut":
            rows.append([family, label, rf"{{\bfseries {effect(row)}}}", rf"\textbf{{{interval(row)}}}"])
        else:
            rows.append([family, label, effect(row), interval(row)])
    table("merge_contrasts", "TabPFN-v2的现货与期货直接对照及盘前减开盘后差",
          f"ll{EFFECT}c", ["规格", "对照", "{损失差}", r"95\%区间"], rows,
          NOTE + r"现货损失减期货损失为正表示期货损失较低。增量前后差为正表示盘前增量较大。加粗项为唯一首要比较。")

    def stacked(row):
        return rf"\shortstack{{{mathnum(row['estimate'], signed=True)}\\ {interval(row)}}}"

    direct_keys = ["full_A_spot_minus_fut", "full_B_spot_minus_fut",
                   "price_A_spot_minus_fut", "price_B_spot_minus_fut"]
    rows = []
    for model, label in MODELS.items():
        if rows:
            rows.append(None)
        rows.append([label, *(stacked(main[(model, key)]) for key in direct_keys)])
    table("merge_cross_models", "现货与期货直接损失差的跨模型复核", "lcccc",
          ["模型", "完整盘前", "完整开盘后", "同期限盘前", "同期限开盘后"], rows,
          r"各单元格为现货损失减期货损失的估计及95\%区间。正值表示期货损失较低。"
          r"368日共同样本，20日移动区块，成对重抽5,000次。等权组合先逐日平均三种模型的概率，再计算损失。", compact=True)

    sensitivity = {(r["comparison"], r["period"], int(r["block"])): r
                   for r in contrast_rows if r["model"] == "tabpfn"}
    anchored = {(r["comparison"], r["subset"]): r
                for r in csv_rows(RESULTS / "matched_dates_sensitivity.csv") if r["model"] == "tabpfn"}
    full, price = "full_B_spot_minus_fut", "price_B_spot_minus_fut"
    rows = []
    for label, subset in [("全部主评价日", None), ("最近来源日相同", "same_latest"),
                           ("两种跨度起止日均相同", "same_both_windows")]:
        if rows:
            rows.append(None)
        by_spec = [anchored[(k, subset)] if subset else main[("tabpfn", k)] for k in (full, price)]
        rows.append([label, by_spec[0]["n"], *(stacked(r) for r in by_spec)])
    table("merge_dates", "开盘后现货与期货直接比较的日期对齐复核", "lrcc",
          ["评价日条件", "日数", "完整规格", "同期限价格"], rows,
          r"结果均来自TabPFN-v2，逐日差定义为现货损失减期货损失。"
          r"以原368日日序抽取20日区块并携带子样本标记，保留原预测和训练窗。", compact=True)

    rows = []
    for name, period, length in [
        ("主评价期", "main_368", 20), ("主评价期", "main_368", 10), ("主评价期", "main_368", 40),
        ("全样本外期", "full_609", 20), ("模型公开后子期", "late_126", 20),
    ]:
        if rows:
            rows.append(None)
        rs = [sensitivity[(k, period, length)] for k in (full, price)]
        rows.append([name, rs[0]["n"], str(length), *(stacked(r) for r in rs)])
    if ablation is not None and "early_241_nonoverlap" in ablation:
        early = ablation["early_241_nonoverlap"]
        rows.append(None)
        rows.append([
            "早期对照期", str(early["n"]), "20",
            stacked(early["full_B_spot_minus_fut"]),
            stacked(early["price_B_spot_minus_fut"]),
        ])
    table("merge_block_time", "不同窗口和区块长度下开盘后的配对损失差", "lrrcc",
          ["评价窗", "日数", "块长", "完整规格", "同期限价格"], rows,
          r"各窗沿用同一串滚动概率。609日全样本外期包含368日主评价期，126日属于主评价期；早期对照期（2023年7月至2024年6月，241日）与368日主评价期日历不重叠。区间为名义95\%移动区块区间。", compact=True)

    for spec, tag in [("full", "完整规格"), ("price", "同期限价格")]:
        rows = []
        for model, name in MODELS.items():
            if rows:
                rows.append(None)
            for timing, clock in [("盘前", "A"), ("开盘后", "B")]:
                rs = [main[(model, f"{spec}_{clock}_{source}_increment")] for source in ("spot", "fut")]
                rows.append([name if clock == "A" else "", timing, *(stacked(r) for r in rs)])
        table(f"merge_{spec}_by_model", f"{tag}相对无国债基准的跨模型增量", "llcc",
              ["模型", "时点", "加现货", "加期货"], rows, NOTE, compact=True)


def diagnostics_tables(prob, risk, inference):
    details = prob["murphy"]
    rows = []
    for g in ("B0", "B_spot15", "B_fut15"):
        row = details[g]
        rows.append([GROUP_LABELS[g], *(f"{row[k]:.6f}" for k in (
            "raw", "reliability", "resolution", "within_bin_remainder", "sd"
        )), str(row["n_in_40_60"])])
    table("merge_calibration", "开盘后完整规格的Brier分箱诊断", f"l{SIX*5}r",
          ["附加信息", "{Brier}", "{校准误差}", "{分辨率}", "{箱内残差}", "{概率标准差}", "中段日数"],
          rows, r"TabPFN-v2，368个主评价日。三组的固有不确定性相同。中段为预测概率在$[0.4,0.6]$的日期。", compact=True)

    spot = prob["drift_vs_B0"]["B_spot15"]
    fut = prob["drift_vs_B0"]["B_fut15"]
    rows = []
    for label, diag in [("完整现货", spot), ("完整期货", fut)]:
        grouped = diag["loss_increments_by_outcome"]
        for outcome, marker in (("1", "上涨"), ("0", "未上涨")):
            part = grouped[outcome]
            rows.append([label if outcome == "1" else "", marker, str(part["n"]),
                         f"{part['point']:+.6f}", f"{part['contribution']:+.6f}",
                         interval(part["conditional_delta_interval"])])
    table("merge_outcome", "完整规格在实现方向分组中的开盘后增量", f"llr{EFFECT}{EFFECT}c",
          ["附加信息", "实现方向", "日数", "{组内增量}", "{加权贡献}", r"组内95\%区间"], rows,
          r"TabPFN-v2。加权贡献为组内增量乘组别日数占比，两组加权贡献之和等于总体增量。重抽沿368日日序进行。", compact=True)

    states = {(r["contrast"], r["sru"]): r for r in csv_rows(RESULTS / "chapter6_sru_tabpfn.csv")}
    rows = []
    for label, key in [
        ("现货价格增量", "price_B_spot_increment"), ("期货价格增量", "price_B_fut_increment"),
        ("现货减期货损失", "price_B_spot_minus_fut"), ("期货追加量仓增量", "price_B_volume_increment"),
    ]:
        low, high, diff = (states[(key, s)] for s in ("low", "high", "high_minus_low"))
        rows.append([label, effect(low), effect(high), effect(diff), interval(diff)])
    table("merge_sru", "按短端利率不确定性分组的开盘后预测结果", f"l{EFFECT*3}c",
          ["对照", "{低组均值}", "{高组均值}", "{高组减低组}", r"组间差95\%区间"], rows,
          r"TabPFN-v2。使用主评价期20日短端收益率波动的中位阈值作探索性分组，两组各184日。"
          r"区块以完整交易日日序抽取并携带状态标记。", compact=True)

    rows = []
    for label, key in [("固定阈值0.55", "fixed_0.55"), (r"滚动目标10\%", "rolling_target_10pct")]:
        r = risk[key]
        counts, rates, sigma = (r[k] for k in ("triggers", "realized_trigger_rate", "conditional_log_return_sd_bp"))
        diff = r["paired_sd_difference_bp"]
        rows.append([
            label, f"{counts['B0']}（{100*rates['B0']:.2f}\\%）",
            f"{counts['B_spot15']}（{100*rates['B_spot15']:.2f}\\%）",
            f"{sigma['B0']:.2f}", f"{sigma['B_spot15']:.2f}", effect(diff, 2), interval(diff, 2),
        ])
    table("merge_risk", "固定与滚动阈值下的触发率及条件风险", "lccrrrc",
          ["规则", "基准触发", "现货触发", "基准波动", "现货波动", "波动差", r"95\%区间"],
          rows, r"TabPFN-v2，基准为$B_0$，扩展为完整现货。波动用触发日开盘至收盘指数对数收益的样本标准差，单位为基点。"
          r"波动差为基准减现货。两行5,000次成对重抽均有效。", compact=True)

    rows = []
    for label, key in [("现货价格减期货价格损失", "B_spot4_minus_B_fut4"),
                       ("基准减现货价格损失", "B0_minus_B_spot4"),
                       ("基准减期货价格损失", "B0_minus_B_fut4")]:
        r = inference["comparisons"][key]
        rows.append([label, *(f"{r['GW'][lag]['moments']['p']:.3f}" for lag in ("10", "20")),
                     f"{r['brier_grow']['mix_max_e']:.3f}", f"{r['logscore_grow']['mix_max_e']:.3f}"])
    table("merge_gw_seq", "开盘后同期限价格的条件预测与序贯证据复核", "lrrrr",
          ["逐日比较（左减右）", r"GW $p$（10日）", r"GW $p$（20日）",
           r"Brier最大$e$", r"对数评分最大$e$"], rows,
          r"368个TabPFN-v2主评价日。GW报告常数与三个条件矩的联合检验。"
          r"序贯比较的原假设为左侧预测的条件期望损失不高于右侧。5\%阈值对应$e=20$。", compact=True)

    previous = json_data(ROOT.parent / "thesis_revision" / "results" / "phase2_struct_and_targets.json")
    structural = previous["evaluation"]["main_368d"]
    rows = []
    for label, key in [
        ("完整现货相对基准", "up_raw_vs_B0"),
        ("结构冲击相对基准", "up_struct_vs_B0"),
        ("用结构冲击替换完整现货", "up_struct_vs_raw"),
        ("低SRU组的结构冲击增量", "hetero_loSRU_up_struct"),
        ("高SRU组的结构冲击增量", "hetero_hiSRU_up_struct"),
    ]:
        r = structural[key]
        rows.append([label, str(r["n"]), f"{r['bs0']:.6f}", f"{r['bs1']:.6f}",
                     f"{r['delta_bs']:+.6f}", rf"\({r['auc0']:.4f}\to{r['auc1']:.4f}\)"])
    table("merge_structural", "完整现货与结构冲击的原规格补充比较", f"lr{SIX*2}{EFFECT}c",
          ["对照", "日数", "{原组Brier}", "{扩展组Brier}", "{增量}", "AUC变化"], rows,
          r"沿用单独的现货诊断。预测器为统一惩罚的Logit（$C=0.01$），与统一价格对照的TabPFN-v2分开解释。"
          r"增量为表中左侧评分减右侧评分。分组行报告样本均值。", compact=True)


def audit_and_legacy_tables():
    dates = csv_rows(DATA / "latest_date_mismatches.csv")
    table("merge_date_audit", "主评价期现货与期货最近来源日不一致的日期", "lll",
          ["股票交易日", "中债估值日", "期货行情日"],
          [[r[k] for k in ("trade_date", "bond_curve_date", "tfut_source_date")] for r in dates],
          r"8个中债估值日均为周末调休工作日。对应期货来源日更早。")
    rolls = csv_rows(DATA / "roll_summary_main.csv")
    rows = [[r["term"], "切换日" if r["switch"] == "True" else "其他日", r["source_dates"],
             f"{float(r['median_abs_oi_chg1_legacy']):.3f}", f"{float(r['median_abs_oi_chg1_same_contract']):.3f}",
             f"{float(r['vol_z20_median']):.3f}"] for r in rolls]
    table("merge_roll_audit", "主力切换与量仓特征审计", "llrrrr",
          ["合约", "来源日", "日数", "原持仓变动", "同合约持仓变动", "同合约成交量异常"], rows,
          r"持仓列为持仓量对数变动绝对值的组内中位数。成交量列为20条合约内记录标准分的组内中位数。", compact=True)

    legacy_dir = ROOT.parent / "thesis_fintech" / "results"
    source = json_data(legacy_dir / "stage2_empirical_results.json")
    tab = json_data(legacy_dir / "stage2_tabpfn_results.json")["module2a_tabpfn_368d_w750"]
    short = source["module2a_three_source_750d"]["main_368d"]
    legacy_labels = {
        "B1_spot": "完整现货", "B1_tfut": "完整期货", "B1_sent_c300": "雪球沪深300",
        "B1_sent_c800": "雪球中证800", "B1_sent_mkt": "雪球全市场", "B1_spot_sent300": "现货与雪球沪深300",
    }

    def legacy_row(label, key, r):
        return [label, legacy_labels[key], f"{r['delta_brier']:+.6f}",
                interval({"low": r["ci95_brier"][0], "high": r["ci95_brier"][1]}),
                rf"\({r['auc_0']:.4f}\to{r['auc_1']:.4f}\)"]

    rows = [legacy_row("TabPFN-v2", k, r) for k, r in tab.items()]
    for model, keys in [("logit", ("B1_sent_c800", "B1_spot_sent300")),
                        ("gbdt", ("B1_spot_sent300",)),
                        ("ridge", ("B1_sent_c300",)),
                        ("ensemble", ("B1_spot_sent300",))]:
        rows.extend(legacy_row(MODELS.get(model, "Ridge"), k, short[model][k]) for k in keys)
    table("merge_legacy_social", "750日滚动窗下雪球情绪的历史拓展", f"ll{EFFECT}cc",
          ["模型", "附加信息", "{Brier增量}", r"95\%区间", "AUC变化"], rows,
          r"368日主评价日期。原拓展的无国债基准含股票历史、开盘状态及$k_3$官方新闻。"
          r"模型配置、训练历史与正文1,000日统一比较另行记录。等权组合含Logit、GBDT和Ridge。", compact=True)

    held = source["module2b_2026_forward_struct_1000d"]
    assert held["n_days"] == 182
    rows = []
    for model, keys in [("logit", ("B1_spot", "B1_sent_mkt")), ("ridge", ("B1_sent_mkt",)),
                        ("ensemble", ("B1_spot", "B1_tfut", "B1_sent_c300", "B1_sent_mkt"))]:
        rows.extend(legacy_row(MODELS.get(model, "Ridge"), k, held["results"][model][k]) for k in keys)
    table("merge_legacy_2026", "2026年额外时间窗的结构化预测对照", f"ll{EFFECT}cc",
          ["模型", "附加信息", "{Brier增量}", r"95\%区间", "AUC变化"], rows,
          r"2026年1月5日至10月8日共182个交易日，1,000日滚动窗。基准含股票历史和开盘状态，采用无官方新闻的$k_0$。"
          r"等权组合含Logit、GBDT和Ridge。期货为日频完整特征。", compact=True)


def ablation_assets(ablation):
    """Generate the controlled ablation table (Table 6.4) and dual-panel TikZ figure (Figure 6.2)."""
    scores = ablation["scores"]
    murphy = ablation["murphy"]
    c = ablation["contrasts"]
    blk = ablation["block_sensitivity"]
    nr = ablation["non_roll_switch_sensitivity"]

    spec_rows = [
        (r"无国债基准（$B_0$）", "B0"),
        ("完整现货（15项）", "B_spot15"),
        ("现货去水平（10项）", "B_spot10_nolevel"),
        None,
        ("完整期货（15项）", "B_fut15"),
        ("期货去量仓（11项）", "B_fut11_novol"),
    ]
    rows = []
    for item in spec_rows:
        if item is None:
            rows.append(None)
            continue
        label, k = item
        sc, mp = scores[k], murphy[k]
        rows.append([
            label, f"{sc['brier']:.6f}", f"{sc['log_loss']:.6f}", f"{sc['auc']:.4f}",
            f"{mp['reliability']:.6f}", f"{mp['resolution']:.6f}", f"{mp['sd']:.6f}",
        ])
    note = (
        r"368个共同主评价日，沿用同一1,000日滚动窗、21日更新与冻结TabPFN-v2权重。"
        r"现货去水平项保留五个期限的1日及5日收益率变化（去掉5项水平列）；期货去量仓项保留T、TF、TS收益、20日波动率与跨期限收益差（去掉4项量仓列）。"
        rf"20日区块配对Brier差（5,000次重抽）：现货去水平相对完整现货为\({effect(c['spot10_vs_spot15'])}\)（{interval(c['spot10_vs_spot15'])}），"
        rf"相对$B_0$为\({effect(c['spot10_vs_B0'])}\)（{interval(c['spot10_vs_B0'])}），"
        rf"现货去水平减完整期货为\({effect(c['spot10_minus_fut15'])}\)（{interval(c['spot10_minus_fut15'])}）；"
        rf"完整期货保留量仓的边际改善为\({effect(c['fut15_vs_fut11_vol_in_full'])}\)（{interval(c['fut15_vs_fut11_vol_in_full'])}），"
        rf"两种期货规格下量仓改善的直接差分（完整规格减同期限价格规格）为\({effect(c['vol_diff_full_minus_price'])}\)（{interval(c['vol_diff_full_minus_price'])}），"
        rf"完整现货减期货去量仓为\({effect(c['spot15_minus_fut11'])}\)（{interval(c['spot15_minus_fut11'])}）。"
        rf"10日与40日区块复核下，完整期货量仓改善区间分别为{interval(blk['10']['fut15_vs_fut11_vol_in_full'])}与{interval(blk['40']['fut15_vs_fut11_vol_in_full'])}，"
        rf"量仓改善差分分别为{interval(blk['10']['vol_diff_full_minus_price'])}与{interval(blk['40']['vol_diff_full_minus_price'])}；"
        rf"剔除{ablation['n_roll_switch']}个T/TF主力切换日后（{nr['n']}日），两者分别为\({effect(nr['fut15_vs_fut11_vol_in_full'])}\)（{interval(nr['fut15_vs_fut11_vol_in_full'])}）"
        rf"与\({effect(nr['vol_diff_full_minus_price'])}\)（{interval(nr['vol_diff_full_minus_price'])}）。"
    )
    table("merge_ablation", "开盘后TabPFN-v2完整规格的受控特征消融与分箱诊断", f"l{SIX*2}{FOUR}{SIX*3}",
          ["规格", "{Brier}", "{对数损失}", "{AUC}", "{校准误差}", "{分辨率}", "{概率标准差}"],
          rows, note, compact=True)

    # Dual-panel TikZ figure: Left = 3 paired improvements & 95% CIs; Right = Murphy resolution from 0
    def x_left(val_1e3):
        return (val_1e3 + 1.0) / 6.0 * 5.4

    left_items = [
        ("现货去水平改善", c["spot10_vs_spot15"], "tSpot", 3.55),
        ("完整期货量仓改善", c["fut15_vs_fut11_vol_in_full"], "tFut", 2.25),
        ("两规格量仓改善差", c["vol_diff_full_minus_price"], "tPrimary", 0.95),
    ]
    left_lines = []
    for label, row, color, y in left_items:
        p = 1e3 * float(row["estimate"])
        lo = 1e3 * float(row["ci_low"])
        hi = 1e3 * float(row["ci_high"])
        xp, xlo, xhi = x_left(p), x_left(lo), x_left(hi)
        left_lines.extend([
            rf"    \node[left, font=\scriptsize, text={color}] at (-0.12,{y:.2f}) {{{label}}};",
            rf"    \draw[{color}, line width=1.15pt] ({xlo:.3f},{y:.2f}) -- ({xhi:.3f},{y:.2f});",
            rf"    \draw[{color}, line width=0.95pt] ({xlo:.3f},{y-0.11:.2f}) -- ({xlo:.3f},{y+0.11:.2f});",
            rf"    \draw[{color}, line width=0.95pt] ({xhi:.3f},{y-0.11:.2f}) -- ({xhi:.3f},{y+0.11:.2f});",
            rf"    \fill[{color}] ({xp:.3f},{y:.2f}) circle (2.4pt);",
            rf"    \node[above, font=\tiny, text={color}, fill=white, inner sep=0.8pt] at ({xp:.3f},{y+0.12:.2f}) {{{p:+.2f}}};",
        ])

    right_items = [
        (r"无国债基准（$B_0$）", "B0", "tBase!80", "tBase", 3.75),
        ("完整现货（15项）", "B_spot15", "tSpot!85", "tSpot", 2.95),
        ("现货去水平（10项）", "B_spot10_nolevel", "tSpotAbl!90", "tSpot", 2.15),
        ("完整期货（15项）", "B_fut15", "tFut!90", "tFut", 1.35),
        ("期货去量仓（11项）", "B_fut11_novol", "tFutAbl!85", "tFut", 0.55),
    ]
    right_lines = []
    for label, key, fillc, txtc, y in right_items:
        res_1e3 = 1e3 * float(murphy[key]["resolution"])
        xr = res_1e3 / 7.0 * 4.6
        right_lines.extend([
            rf"    \node[left, font=\scriptsize] at (-0.08,{y:.2f}) {{{label}}};",
            rf"    \fill[{fillc}] (0,{y-0.20:.2f}) rectangle ({xr:.3f},{y+0.20:.2f});",
            rf"    \node[right, font=\tiny, text={txtc}, fill=white, inner sep=1pt] at ({xr+0.05:.3f},{y:.2f}) {{{res_1e3:.3f}}};",
        ])

    x0 = x_left(0.0)
    b0_res_x = 1e3 * float(murphy["B0"]["resolution"]) / 7.0 * 4.6
    tikz = "\n".join([
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tikzpicture}[font=\footnotesize]",
        r"  \definecolor{tBase}{HTML}{556068}",
        r"  \definecolor{tPrimary}{HTML}{003d66}",
        r"  \definecolor{tSpot}{HTML}{9d4b2d}",
        r"  \definecolor{tSpotAbl}{HTML}{c87d4b}",
        r"  \definecolor{tFut}{HTML}{00527e}",
        r"  \definecolor{tFutAbl}{HTML}{5a8ea8}",
        r"  \definecolor{tGrid}{HTML}{e2e6e9}",
        r"  \begin{scope}[xshift=0cm]",
        r"    \node[above, font=\footnotesize\bfseries] at (2.7,4.55) {（a）配对Brier改善与95\%区间（$\times 10^{-3}$）};",
        r"    \foreach \val in {-1,0,1,2,3,4,5} {",
        r"      \pgfmathsetmacro{\xpos}{(\val+1.0)/6.0*5.4}",
        r"      \draw[tGrid, thin] (\xpos,0.2) -- (\xpos,4.25);",
        r"      \node[below, font=\scriptsize, text=tBase] at (\xpos,0.14) {$\val$};",
        r"    }",
        rf"    \draw[tBase, thick, dashed] ({x0:.3f},0.2) -- ({x0:.3f},4.25);",
        r"    \draw[tBase, semithick] (0,0.2) -- (5.4,0.2);",
        *left_lines,
        r"    \node[below, font=\scriptsize, text=tBase] at (2.7,-0.32) {虚线为零参考线，正值表示损失下降};",
        r"  \end{scope}",
        r"  \begin{scope}[xshift=8.5cm]",
        r"    \node[above, font=\footnotesize\bfseries] at (2.3,4.55) {（b）Murphy分箱分辨率（$\times 10^{-3}$）};",
        r"    \foreach \val in {0,2,4,6} {",
        r"      \pgfmathsetmacro{\xpos}{\val/7.0*4.6}",
        r"      \draw[tGrid, thin] (\xpos,0.2) -- (\xpos,4.25);",
        r"      \node[below, font=\scriptsize, text=tBase] at (\xpos,0.14) {$\val$};",
        r"    }",
        rf"    \draw[tBase, thick, dashed] ({b0_res_x:.3f},0.2) -- ({b0_res_x:.3f},4.25);",
        r"    \draw[tBase, semithick] (0,0.2) -- (4.6,0.2);",
        *right_lines,
        r"    \node[below, font=\scriptsize, text=tBase] at (2.3,-0.32) {虚线为基准$B_0$分辨率，越高表示区分度越强};",
        r"  \end{scope}",
        r"\end{tikzpicture}%",
        r"}",
    ])
    tex(MANUSCRIPT / "figures" / "merge_ablation_zh.tex", tikz)

    if "logit_vol_ablation" in ablation:
        lv = ablation["logit_vol_ablation"]
        lv_rows = [
            [
                "TabPFN-v2",
                effect(lv["tabpfn_price_vol_gain"]),
                effect(lv["tabpfn_full_vol_gain"]),
                rf"\shortstack{{{mathnum(lv['tabpfn_vol_spec_diff']['estimate'], signed=True)}\\ {interval(lv['tabpfn_vol_spec_diff'])}}}",
            ],
            [
                "Logit",
                effect(lv["logit_price_vol_gain"]),
                effect(lv["logit_full_vol_gain"]),
                rf"\shortstack{{{mathnum(lv['logit_vol_spec_diff']['estimate'], signed=True)}\\ {interval(lv['logit_vol_spec_diff'])}}}",
            ],
        ]
        lv_note = (
            r"368个共同主评价日，1,000日滚动窗、21日更新，Logit统一采用$C=0.01$。"
            r"正值表示加入4项量仓特征后Brier损失下降；右列为11项扩展规格加量仓减4项价格加量仓的同日配对差分及20日区块95\%区间（5,000次重抽）。"
            rf"两模型增益差的直接差分（TabPFN-v2减Logit）为\({effect(lv['tabpfn_minus_logit_vol_spec_diff'])}\)（95\%配对区间{interval(lv['tabpfn_minus_logit_vol_spec_diff'])}）。"
        )
        table(
            "merge_logit_vol_ablation",
            "两种期货输入规格下量仓边际增益的跨模型探索性复核",
            f"l{EFFECT*2}c",
            ["模型", "{4项价格加量仓}", "{11项扩展规格加量仓}", r"增益差及95\%区间"],
            lv_rows, lv_note, compact=True,
        )


def values_for_prose(main, prob, risk, ablation=None):
    names = {
        "MergePrimary": "price_B_spot_minus_fut", "MergeFullDirect": "full_B_spot_minus_fut",
        "MergeFullSpot": "full_B_spot_increment", "MergeFullFut": "full_B_fut_increment",
        "MergePriceSpot": "price_B_spot_increment", "MergePriceFut": "price_B_fut_increment",
        "MergeSpotTiming": "price_spot_pre_minus_post", "MergeFutTiming": "price_fut_pre_minus_post",
        "MergeFullFutTiming": "full_fut_pre_minus_post", "MergeVolume": "price_B_volume_increment",
        "MergePrePriceDirect": "price_A_spot_minus_fut", "MergePreFullDirect": "full_A_spot_minus_fut",
    }
    pairs = {macro: main["tabpfn", key] for macro, key in names.items()}
    pairs["MergeSpotDrift"] = prob["drift_vs_B0"]["B_spot15"]["mean_probability_shift"]
    pairs["MergeFutDrift"] = prob["drift_vs_B0"]["B_fut15"]["mean_probability_shift"]
    pairs["MergeRollingVol"] = risk["rolling_target_10pct"]["paired_sd_difference_bp"]
    pairs["MergeFixedVol"] = risk["fixed_0.55"]["paired_sd_difference_bp"]
    lines = []
    if ablation is not None:
        c = ablation["contrasts"]
        nr = ablation["non_roll_switch_sensitivity"]
        early = ablation["early_241_nonoverlap"]
        rd = ablation["risk_trigger_diagnostics"]
        lines.extend([
            rf"\newcommand{{\MergeHistBrier}}{{{mathnum(ablation['scores']['hist_freq']['brier'], 6, signed=False)}}}",
            rf"\newcommand{{\MergeRiskOverlap}}{{{rd['rolling_overlap_days']}}}",
            rf"\newcommand{{\MergeRiskLooMin}}{{{rd['rolling_loo_min_bp']:.1f}}}",
            rf"\newcommand{{\MergeRiskLooMax}}{{{rd['rolling_loo_max_bp']:.1f}}}",
        ])
        ab_pairs = {
            "MergeBzeroVsHist": c["B0_vs_hist_freq"],
            "MergeCrossModelDiff": c["tabpfn_minus_logit_full_direct"],
            "MergeFullMinusPrice": c["full_minus_price_direct"],
            "MergeFutEightToFifteen": c["fut4q_to_fut15_gain"],
            "MergeSpotNoLevelGain": c["spot10_vs_spot15"],
            "MergeSpotNoLevelVsBzero": c["spot10_vs_B0"],
            "MergeSpotNoLevelVsFut": c["spot10_minus_fut15"],
            "MergeVolInFull": c["fut15_vs_fut11_vol_in_full"],
            "MergeVolSpecDiff": c["vol_diff_full_minus_price"],
            "MergeVolNonRoll": nr["fut15_vs_fut11_vol_in_full"],
            "MergeVolDiffNonRoll": nr["vol_diff_full_minus_price"],
            "MergeEarlyFullDirect": early["full_B_spot_minus_fut"],
            "MergeEarlyPriceDirect": early["price_B_spot_minus_fut"],
        }
        if "logit_vol_ablation" in ablation:
            lv = ablation["logit_vol_ablation"]
            ab_pairs["MergeLogitVolSpecDiff"] = lv["logit_vol_spec_diff"]
            ab_pairs["MergeTabMinusLogitVolDiff"] = lv["tabpfn_minus_logit_vol_spec_diff"]
        pairs.update(ab_pairs)
    for macro, r in pairs.items():
        digits = 2 if macro.endswith("Vol") else 6
        lines.extend([rf"\newcommand{{\{macro}}}{{{mathnum(r['estimate'], digits, signed=not macro.endswith('Vol'))}}}",
                      rf"\newcommand{{\{macro}CI}}{{{interval(r, digits)}}}"])
    tex(MANUSCRIPT / "merged_values.tex", "\n".join(lines))


def forest(main):
    """Generate the Chapter 5 TikZ forest figure (merge_forest_zh.tex) directly from archived results."""
    selections = [
        ("同期限价格：现货减期货", "price_B_spot_minus_fut", True),
        ("完整规格：现货减期货", "full_B_spot_minus_fut", False),
        ("完整期货：相对无国债", "full_B_fut_increment", False),
        ("现货价格：盘前减开盘后", "price_spot_pre_minus_post", False),
        ("期货价格：盘前减开盘后", "price_fut_pre_minus_post", False),
        ("期货价格：追加量仓", "price_B_volume_increment", False),
    ]
    xscale = 1.5
    rows_tex = []
    for idx, (label, key, is_primary) in enumerate(selections):
        y = 4.85 - idx * 0.85
        r = main[("tabpfn", key)]
        p, lo, hi = (1e3 * float(r[k]) for k in ("estimate", "ci_low", "ci_high"))
        xp, xlo, xhi = ((v + 3.0) * xscale for v in (p, lo, hi))
        if is_primary:
            rows_tex.extend([
                rf"  \node[left, font=\footnotesize\bfseries, text=tPrimary] at (-0.18,{y:.2f}) {{{label}}};",
                rf"  \draw[tPrimary, line width=1.2pt] ({xlo:.4f},{y:.2f}) -- ({xhi:.4f},{y:.2f});",
                rf"  \draw[tPrimary, line width=1.0pt] ({xlo:.4f},{y-0.11:.2f}) -- ({xlo:.4f},{y+0.11:.2f});",
                rf"  \draw[tPrimary, line width=1.0pt] ({xhi:.4f},{y-0.11:.2f}) -- ({xhi:.4f},{y+0.11:.2f});",
                rf"  \fill[tPrimary] ({xp:.4f},{y:.2f}) ++(0,0.095) -- ++(0.095,-0.095) -- ++(-0.095,-0.095) -- ++(-0.095,0.095) -- cycle;",
            ])
        else:
            rows_tex.extend([
                rf"  \node[left, font=\footnotesize, text=tDark] at (-0.18,{y:.2f}) {{{label}}};",
                rf"  \draw[tDark, line width=1.05pt] ({xlo:.4f},{y:.2f}) -- ({xhi:.4f},{y:.2f});",
                rf"  \draw[tDark, line width=0.95pt] ({xlo:.4f},{y-0.10:.2f}) -- ({xlo:.4f},{y+0.10:.2f});",
                rf"  \draw[tDark, line width=0.95pt] ({xhi:.4f},{y-0.10:.2f}) -- ({xhi:.4f},{y+0.10:.2f});",
                rf"  \fill[tDark] ({xp:.4f},{y:.2f}) circle (2.3pt);",
            ])
    tikz = "\n".join([
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tikzpicture}[font=\footnotesize]",
        r"  \definecolor{tPrimary}{HTML}{00527e}",
        r"  \definecolor{tDark}{HTML}{333333}",
        r"  \definecolor{tSlate}{HTML}{556068}",
        r"  \definecolor{tGrid}{HTML}{e2e6e9}",
        r"  \def\xscale{1.5}",
        r"  \foreach \val in {-3,-2,-1,0,1,2,3,4} {",
        r"    \pgfmathsetmacro{\xpos}{(\val+3.0)*\xscale}",
        r"    \draw[tGrid, thin] (\xpos,0.25) -- (\xpos,5.35);",
        r"    \node[below, font=\scriptsize, text=tSlate] at (\xpos,0.18) {$\val$};",
        r"  }",
        r"  \draw[tSlate, thick, dashed] (4.500,0.25) -- (4.500,5.35);",
        r"  \draw[tDark, semithick] (0,0.25) -- (10.800,0.25);",
        *rows_tex,
        r"  \node[below, font=\footnotesize] at (5.400,-0.32) {Brier损失差或增量（$\times 10^{-3}$）};",
        r"\end{tikzpicture}%",
        r"}",
    ])
    tex(MANUSCRIPT / "figures" / "merge_forest_zh.tex", tikz)


def extension_assets(result):
    direction = result["direction_ablations"]
    quantity = direction["quantity"]
    spot = direction["spot_remove_levels"]
    model_order = ("tabpfn", "gbdt", "logit")
    rows = []
    for model in model_order:
        row = quantity[model]
        diff = row["broad_minus_narrow"]
        rows.append((MODELS[model], mathnum(row["narrow"]["estimate"], signed=True),
                     mathnum(row["broad"]["estimate"], signed=True),
                     mathnum(diff["estimate"], signed=True), interval(diff),
                     mathnum(spot[model]["estimate"], signed=True), interval(spot[model])))
    direct_gbdt = direction["quantity_cross_model"]["tabpfn_minus_gbdt"]
    direct_logit = direction["quantity_cross_model"]["tabpfn_minus_logit"]
    bonf = direction.get("quantity_cross_model_bonferroni", {})
    bonf_note = ""
    if "tabpfn_minus_gbdt" in bonf and "tabpfn_minus_logit" in bonf:
        bonf_note = (
            rf"对三项跨模型量仓差作Bonferroni敏感性校正后，"
            rf"TabPFN-v2减GBDT为{interval(bonf['tabpfn_minus_gbdt'])}，"
            rf"TabPFN-v2减Logit为{interval(bonf['tabpfn_minus_logit'])}。"
        )
    table("ext_direction_ablations", "期货量仓与现货去水平的跨模型消融",
          "lrrrrrr", ["模型", "简规量仓", "扩展量仓", "量仓差", "量仓差区间", "去水平", "去水平区间"],
          rows, NOTE + rf"量仓差为扩展规格减简化规格。TabPFN-v2减GBDT的量仓差为"
          rf"\({effect(direct_gbdt)}\)（名义95\%区间{interval(direct_gbdt)}），"
          rf"TabPFN-v2减Logit为\({effect(direct_logit)}\)（名义95\%区间{interval(direct_logit)}）。"
          + bonf_note, compact=True, tabcolsep="2pt")

    state = result["volatility_states"]["comparisons"]
    names = (("固定分界，主期", "fixed_low_vol_main"), ("滚动分界，主期", "rolling_low_vol_main"),
             ("滚动分界，早期", "rolling_low_vol_early"), ("新闻分组，主期", "news_more_than_one_main"),
             ("新闻分组，早期", "news_more_than_one_early"))
    rows = []
    for label, key in names:
        row = state[key]["futures_vs_baseline"]
        diff = row["first_minus_other"]
        rows.append((label, str(row["first_n"]), str(row["other_n"]),
                     mathnum(row["first"]["estimate"], signed=True), mathnum(row["other"]["estimate"], signed=True),
                     mathnum(diff["estimate"], signed=True), interval(diff)))
    table("ext_volatility_states", "完整期货相对无国债基准的状态差异",
          "lrrrrrr", ["分组", "第一组日数", "第二组日数", "第一组增量", "第二组增量", "组间差", r"95\%区间"],
          rows, r"TabPFN-v2。波动分组为低波减高波（固定分界取早期对照241日滞后20日波动率中位数；滚动分界取过去241日滚动中位数）。"
          r"新闻分组为条目超过1条减其余日期。在各自完整交易日历上使用20日移动区块成对重抽5,000次。", compact=True)

    # Dual-panel TikZ figure: Left = 3-model quantity spec diff; Right = rolling volatility state diff (Main vs Early)
    def x_q(val_1e3):
        return (val_1e3 + 4.0) / 10.0 * 5.2

    q_items = [
        ("TabPFN-v2", quantity["tabpfn"]["broad_minus_narrow"], "tPrimary", 3.45),
        ("GBDT", quantity["gbdt"]["broad_minus_narrow"], "tSpot", 2.15),
        ("Logit", quantity["logit"]["broad_minus_narrow"], "tBase", 0.85),
    ]
    q_lines = []
    for label, row, color, y in q_items:
        p, lo, hi = (1e3 * float(row[k]) for k in ("estimate", "ci_low", "ci_high"))
        xp, xlo, xhi = x_q(p), x_q(lo), x_q(hi)
        q_lines.extend([
            rf"    \node[left, font=\scriptsize, text={color}] at (-0.12,{y:.2f}) {{{label}}};",
            rf"    \draw[{color}, line width=1.15pt] ({xlo:.3f},{y:.2f}) -- ({xhi:.3f},{y:.2f});",
            rf"    \draw[{color}, line width=0.95pt] ({xlo:.3f},{y-0.11:.2f}) -- ({xlo:.3f},{y+0.11:.2f});",
            rf"    \draw[{color}, line width=0.95pt] ({xhi:.3f},{y-0.11:.2f}) -- ({xhi:.3f},{y+0.11:.2f});",
            rf"    \fill[{color}] ({xp:.3f},{y:.2f}) circle (2.4pt);",
            rf"    \node[above, font=\tiny, text={color}, fill=white, inner sep=0.8pt] at ({xp:.3f},{y+0.12:.2f}) {{{p:+.2f}}};",
        ])

    def x_s(val_1e3):
        return (val_1e3 + 6.0) / 21.0 * 5.2

    s_items = [
        ("主期368日（滚动分界）", state["rolling_low_vol_main"]["futures_vs_baseline"]["first_minus_other"], "tPrimary", 3.15),
        ("早期对照241日（滚动分界）", state["rolling_low_vol_early"]["futures_vs_baseline"]["first_minus_other"], "tBase", 1.35),
    ]
    s_lines = []
    for label, row, color, y in s_items:
        p, lo, hi = (1e3 * float(row[k]) for k in ("estimate", "ci_low", "ci_high"))
        xp, xlo, xhi = x_s(p), x_s(lo), x_s(hi)
        s_lines.extend([
            rf"    \node[left, font=\scriptsize, text={color}] at (-0.12,{y:.2f}) {{{label}}};",
            rf"    \draw[{color}, line width=1.15pt] ({xlo:.3f},{y:.2f}) -- ({xhi:.3f},{y:.2f});",
            rf"    \draw[{color}, line width=0.95pt] ({xlo:.3f},{y-0.11:.2f}) -- ({xlo:.3f},{y+0.11:.2f});",
            rf"    \draw[{color}, line width=0.95pt] ({xhi:.3f},{y-0.11:.2f}) -- ({xhi:.3f},{y+0.11:.2f});",
            rf"    \fill[{color}] ({xp:.3f},{y:.2f}) circle (2.4pt);",
            rf"    \node[above, font=\tiny, text={color}, fill=white, inner sep=0.8pt] at ({xp:.3f},{y+0.12:.2f}) {{{p:+.2f}}};",
        ])

    tikz_ext = "\n".join([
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
        *q_lines,
        r"    \node[below, font=\scriptsize, text=tBase] at (2.6,-0.32) {扩展规格量仓改善减简规格量仓改善};",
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
        *s_lines,
        r"    \node[below, font=\scriptsize, text=tBase] at (2.6,-0.32) {TabPFN-v2完整期货相对$B_0$的低波减高波增量};",
        r"  \end{scope}",
        r"\end{tikzpicture}%",
        r"}",
    ])
    tex(MANUSCRIPT / "figures" / "ext_mech_state_zh.tex", tikz_ext)

    high = result["high_range_forecasts"]
    rows = []
    comparisons = (("B0", "B_spot15", "无国债减现货"), ("B0", "B_fut15", "无国债减期货"),
                   ("B_spot15", "B_fut15", "现货减期货"))
    for model in model_order:
        for left, right, label in comparisons:
            row = high["comparisons"][model][f"{left}_minus_{right}"]
            sc = high["scores"][model]
            rows.append((MODELS[model], label, mathnum(sc[left]["brier"]), mathnum(sc[right]["brier"]),
                         mathnum(sc[left]["auc"], 4), mathnum(sc[right]["auc"], 4),
                         mathnum(row["estimate"], signed=True), interval(row)))
    table("ext_high_range", "高振幅事件的Brier损失、AUC与配对比较", "llrrrrrr",
          ["模型", "对照", "左Brier", "右Brier", "左AUC", "右AUC", "损失差", r"95\%区间"], rows,
          rf"主期{high['n']}日，高振幅{high['event_days']}日（{100 * high['event_days'] / high['n']:.1f}\%）。"
          rf"阈值为当批训练窗振幅的75\%分位数，训练窗历史频率基准的Brier损失为{mathnum(high['historical_frequency_brier'])}。"
          r"损失差为左侧减右侧，正值表示右侧模型损失更低。20日移动区块成对重抽5,000次。", compact=True)

    alert = result["high_range_alerts"]
    rows = []
    for target, row in alert.items():
        for group, cell in row["groups"].items():
            pair = row["comparisons"].get(f"{group}_minus_B0")
            diff = pair["capture_difference"] if pair else None
            rows.append((rf"{target}\%", GROUP_LABELS[group], str(cell["alerts"]),
                         rf"{100 * cell['coverage']:.1f}\%", str(cell["hits"]),
                         rf"{100 * cell['capture']:.1f}\%", str(pair["joint_alerts"]) if pair else "--",
                         mathnum(diff["estimate"] * 100, digits=1, signed=True) if diff else "--",
                         rf"\([{diff['ci_low'] * 100:.1f},\,{diff['ci_high'] * 100:.1f}]\)" if diff else "--"))
    eq = alert["10"].get("retrospective_equal_budget")
    eq_note = ""
    if eq:
        eq_note = (
            rf"若在事后等预算排序诊断中统一取368日内得分最高的{eq['k']}日，"
            rf"无国债、完整现货与完整期货分别命中{eq['hits']['B0']}、{eq['hits']['B_spot15']}与{eq['hits']['B_fut15']}日（非实时规则）。"
        )
    table("ext_high_range_alerts", "不同目标覆盖率下的高振幅事件预警",
          "llrrrrrrr", ["目标", "输入", "预警日", "实际覆盖", "命中日", "捕捉率", "与基准重叠", "捕捉率差", r"95\%区间"],
          rows, r"TabPFN-v2。捕捉率差为含国债模型减无国债模型，单位为百分点。"
          r"以过去241个已归档概率估计阈值，沿日历做20日配对区块重抽。" + eq_note, compact=True)

    probe_csv = ROOT.parent / "treasury_cross_market_probe" / "results" / "metrics.csv"
    if probe_csv.is_file():
        probe_rows = {(int(r["horizon"]), r["period"], r["comparison"]): r for r in csv_rows(probe_csv)}
        period_labels = [("all", "2012--2025全期"), ("exploration", "2012--2020探索期"), ("holdout", "2021--2025留出期")]
        lh_rows = []
        for h in (5, 20):
            for pkey, plabel in period_labels:
                r = probe_rows[(h, pkey, "interaction_vs_stock")]
                r2 = 100.0 * float(r["r2_os"])
                lo = 100.0 * float(r["r2_ci_low"])
                hi = 100.0 * float(r["r2_ci_high"])
                cwp = float(r["cw_p_one_sided"])
                lh_rows.append((
                    f"{h}个交易日" if pkey == "all" else "",
                    plabel, str(r["n"]),
                    rf"\({r2:+.2f}\%\)",
                    rf"\([{lo:+.2f}\%,\,{hi:+.2f}\%]\)",
                    f"{cwp:.3f}",
                ))
        table("ext_long_horizon_spot", "较长持有期下中债现货曲线与联动状态交互规格的线性预测检验",
              "llrrcc", ["持有期", "评价期", "非重叠数", r"$R^2_{\mathrm{OS}}$", r"95\%区间", r"CW单侧$p$"],
              lh_rows,
              r"扩张窗OLS预测未来5日或20日沪深300连续开盘收益，2006--2011年初始化。"
              r"股票基准含滞后5日收益与20日波动率；完整交互规格加入10年收益率20日变动、10年减1年利差、60日股债相关系数及二者交互项。"
              r"$R^2_{\mathrm{OS}}$正值表示相对股票基准均方误差下降。区间为配对循环区块自助法（10,000次，5日块长8、20日块长4）。",
              compact=True)

    inf_sens = result.get("inference_sensitivity")
    if inf_sens:
        ic = inf_sens["contrasts"]
        inf_rows = []
        for label, key in [
            ("同期限现货减期货", "price_B_spot_minus_fut"),
            ("完整现货减完整期货", "full_B_spot_minus_fut"),
            ("基准$B_0$减完整现货", "full_B_spot_increment"),
            ("基准$B_0$减完整期货", "full_B_fut_increment"),
        ]:
            r = ic[key]
            inf_rows.append((
                label,
                mathnum(r["estimate"], signed=True),
                interval(r["mbb_basic"]),
                interval(r["cbb_basic"]),
                interval(r["hac_10"]),
            ))
        edge = ic["full_B_spot_minus_fut"]["edge_diagnostics"]
        inf_note = (
            r"368个共同主评价日，TabPFN-v2开盘后同一批逐日平方损失；首行为唯一首要比较。"
            r"移动区块与循环区块均采用20日块长、5,000次重抽（同种子）及基本区间；HAC采用10日Bartlett核与正态近似。"
            rf"完整规格差值在主窗首尾各20日的均值分别为\({edge['first_20_mean']:+.6f}\)与\({edge['last_20_mean']:+.6f}\)，"
            rf"合计占全期损失差总和的{100 * edge['edge_40_share']:.1f}\%；"
            rf"非循环移动区块对首尾采样权重偏低，重抽均值（\({ic['full_B_spot_minus_fut']['mbb_boot_mean']:+.6f}\)）低于原样本均值，"
            rf"基本区间反射后整体右移（同组重抽2.5\%--97.5\%分位数区间为{interval(ic['full_B_spot_minus_fut']['mbb_percentile'])}）。"
        )
        table("ext_inference_sensitivity", "主评价期核心对照的不同时间序列推断口径敏感性",
              "lrccc", ["TabPFN-v2主窗比较", "点估计", "20日移动区块", "20日循环区块", "HAC（10日）"],
              inf_rows, inf_note, compact=True, tabcolsep="4.5pt")

    roll_main = state["rolling_low_vol_main"]["futures_vs_baseline"]
    roll_early = state["rolling_low_vol_early"]["futures_vs_baseline"]
    macros = {
        "ExtQuantityTabMinusGbdt": mathnum(direct_gbdt["estimate"], signed=True),
        "ExtQuantityTabMinusGbdtCI": interval(direct_gbdt),
        "ExtQuantityTabMinusLogit": mathnum(direct_logit["estimate"], signed=True),
        "ExtQuantityTabMinusLogitCI": interval(direct_logit),
        "ExtQuantityTabMinusGbdtBonfCI": interval(bonf["tabpfn_minus_gbdt"]) if "tabpfn_minus_gbdt" in bonf else "",
        "ExtQuantityTabMinusLogitBonfCI": interval(bonf["tabpfn_minus_logit"]) if "tabpfn_minus_logit" in bonf else "",
        "ExtQuantityGbdtDiff": mathnum(quantity["gbdt"]["broad_minus_narrow"]["estimate"], signed=True),
        "ExtQuantityGbdtDiffCI": interval(quantity["gbdt"]["broad_minus_narrow"]),
        "ExtRangeEventDays": high["event_days"],
        "ExtRangeEventRate": rf"{100 * high['event_days'] / high['n']:.1f}\%",
        "ExtRangeHistBrier": mathnum(high["historical_frequency_brier"]),
        "ExtLowVolMainDifference": mathnum(state["fixed_low_vol_main"]["futures_vs_baseline"]["first_minus_other"]["estimate"], signed=True),
        "ExtLowVolMainDifferenceCI": interval(state["fixed_low_vol_main"]["futures_vs_baseline"]["first_minus_other"]),
        "ExtRollingLowVolMainFirst": mathnum(roll_main["first"]["estimate"], signed=True),
        "ExtRollingLowVolMainOther": mathnum(roll_main["other"]["estimate"], signed=True),
        "ExtRollingLowVolMainDiff": mathnum(roll_main["first_minus_other"]["estimate"], signed=True),
        "ExtRollingLowVolMainDiffCI": interval(roll_main["first_minus_other"]),
        "ExtRollingLowVolEarlyDiff": mathnum(roll_early["first_minus_other"]["estimate"], signed=True),
        "ExtRollingLowVolEarlyDiffCI": interval(roll_early["first_minus_other"]),
        "ExtRangeTopBzero": str(eq["hits"]["B0"]) if eq else "",
        "ExtRangeTopSpot": str(eq["hits"]["B_spot15"]) if eq else "",
        "ExtRangeTopFut": str(eq["hits"]["B_fut15"]) if eq else "",
    }
    if inf_sens:
        f_inf = inf_sens["contrasts"]["full_B_spot_minus_fut"]
        ed = f_inf["edge_diagnostics"]
        macros.update({
            "ExtInfFullCbbCI": interval(f_inf["cbb_basic"]),
            "ExtInfFullHacCI": interval(f_inf["hac_10"]),
            "ExtInfFullPctCI": interval(f_inf["mbb_percentile"]),
            "ExtInfFullMbbMean": mathnum(f_inf["mbb_boot_mean"], signed=True),
            "ExtInfFullFirstMean": mathnum(ed["first_20_mean"], signed=True),
            "ExtInfFullLastMean": mathnum(ed["last_20_mean"], signed=True),
            "ExtInfFullEdgeShare": rf"{100 * ed['edge_40_share']:.1f}\%",
        })
    tex(MANUSCRIPT / "extension_values.tex", "\n".join(
        rf"\newcommand{{\{name}}}{{{value}}}" for name, value in macros.items()
    ))


def main(extensions_only=False):
    extension = RESULTS / "extensions" / "summary.json"
    if extensions_only or extension.exists():
        extension_assets(json_data(extension))
        print("Generated supplementary thesis tables and numerical macros.")
        if extensions_only:
            return
    protocol = json_data(ROOT / "protocol.json")
    state = json_data(RESULTS / "completion_status.json")
    assert all(set(state[model]) == set(protocol["groups"]) for model in MODELS)
    contrasts = csv_rows(RESULTS / "paired_contrasts.csv")
    primary = [r for r in contrasts if r["is_primary_specification"] == "True"]
    assert [(r["model"], r["period"], r["comparison"], int(r["n"]), int(r["valid_draws"]))
            for r in primary] == [("tabpfn", "main_368", "price_B_spot_minus_fut", 368, 5000)]
    base = {(r["model"], r["comparison"]): r for r in contrasts
            if r["period"] == "main_368" and r["block"] == "20"}
    scores = {(r["model"], r["period"], r["group"]): r for r in csv_rows(RESULTS / "forecast_metrics.csv")}
    prob = json_data(RESULTS / "tabpfn" / "probability_diagnostics.json")
    risk = json_data(RESULTS / "tabpfn" / "risk_filter.json")
    inference = json_data(RESULTS / "secondary_inference_tabpfn.json")
    ablation_path = RESULTS / "tabpfn_ablation" / "ablation_summary.json"
    ablation = json_data(ablation_path) if ablation_path.exists() else None
    score_tables(scores, base)
    paired_tables(base, contrasts, ablation)
    diagnostics_tables(prob, risk, inference)
    audit_and_legacy_tables()
    if ablation is not None:
        ablation_assets(ablation)
    values_for_prose(base, prob, risk, ablation)
    forest(base)
    print("Generated thesis tables, numerical macros and the uncertainty figures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extensions-only", action="store_true")
    main(parser.parse_args().extensions_only)
