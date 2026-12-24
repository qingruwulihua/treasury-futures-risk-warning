"""Convert verified summary results to manuscript tables and values."""

from argparse import ArgumentParser
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANUSCRIPT = ROOT / "manuscript"
DEST = MANUSCRIPT / "tables"
NAMES = {"logit": "Logit", "gbdt": "GBDT", "tabpfn": "TabPFN-v2"}
VARIANTS = {"lag": "国债再滞后一条曲线", "without_rare": "移除低频动作变量", "media": "加入两家媒体标题计数"}
SEGMENTS = {"train": "初始训练", "development": "开发", "test": "样本外评价"}
TAGS = {"delta_pre": "$\\Delta_{\\pre}$", "delta_post": "$\\Delta_{\\post}$", "D": "$D$"}
GROUPS = ("A0", "A1", "B0", "B1", "history")


def number(value, decimals=6):
    return f"{value:.{decimals}f}"


def interval(row):
    return f"[{number(row['low'])}, {number(row['high'])}]"


def table(file, layout, headers, rows, note=""):
    end_row = " " + chr(92) * 2
    lines = [rf"\begin{{tabular}}{{@{{}}{layout}@{{}}}}", r"\toprule", " & ".join(headers) + end_row, r"\midrule"]
    lines += [" & ".join(map(str, row)) + end_row for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(r"\tablehint{" + note + "}")
    (DEST / (file + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def headline(data):
    return [NAMES[data["model"]], str(data["n"])] + [number(data["metrics"][g]["brier"]) for g in GROUPS]


def write_description(info):
    table("sample", "lrrr rr", ["区间", "有效日", "上涨比例", "开盘缺口波动", "1年收益率均值", "10年收益率均值"],
          [[SEGMENTS[key], item["n"], number(item["up_rate"]*100,2)+r"\%", number(item["gap_sd"],3),
            number(item["avg_yield_1"],3), number(item["avg_yield_10"],3)] for key, item in info["panel"].items()],
          "开盘缺口波动为100倍对数开盘缺口的样本标准差。到期收益率以百分数计。")
    event = info["event_counts"]
    codes = [("制造业PMI", "制造业PMI"), ("GDP当季同比", "季度GDP同比"), ("CPI同比", "CPI同比"), ("PPI同比", "PPI同比"),
             ("repo_7天", "7天逆回购操作"), ("mlf_1年", "一年期中期借贷便利"), ("明确无操作", "仅记录无操作的公告"),
             ("货币政策执行报告", "货币政策执行报告"), ("货币政策委员会例会", "货币政策委员会例会"),
             ("未提取表格事实", "无主规格操作细目")] 
    table("counts", "lrrr", ["记录类型", "训练期", "开发期", "留出期"],
          [[title] + [event[k].get(key, 0) for k in SEGMENTS] for key,title in codes],
          "按官方事件条目计。同一公告可含多项操作。仅记录无操作指账本只保留该表述的公告。")


def write_effect_tables(results):
    titles = ["模型", "$A0$", "$A1$", "$B0$", "$B1$", "$\\Hfreq$"]
    table("structural_brier", "lrrrrr", titles, [[h[0], *h[2:]] for r in results["structural"] if (h:=headline(r))],
          "结构化样本外评价为2018年1月至2025年12月，1,942个共同预测日。越低越好。")
    table("structural_effects", "llrr", ["模型", "增量", "估计值", "95\\%区间"],
          [[NAMES[r["model"]], TAGS[key], number(v["estimate"]), interval(v)] for r in results["structural"]
           for key, lengths in r["effects"].items() if (v := lengths["20"])], "默认区块长度20日。")
    table("news_brier", "llrrrrr", ["模型", "层级", *titles[1:]],
          [[h[0],"$"+r["variant"]+"$",*h[2:]] for r in results["news"] if (h := headline(r))],
          "全部规格在同一批241个留出日比较。$k0$为结构化基准，$k3$为可用的最丰富官方新闻。")
    primary = next((r for r in results["news"] if r["model"]=="tabpfn" and r["variant"]=="k3"), None)
    table("main", "lrrr", ["指标", "点估计", "约98.33\\%区间", "相对改善"],
          [[TAGS[key],number(v["estimate"]),interval(v),
            ('--' if key == "D" else number(100 * v["estimate"] / primary["metrics"]["B0" if key=="delta_post" else "A0"]["brier"],3)+r"\%")]
           for key in ("delta_post", "delta_pre", "D") if primary and (v:=primary["effects"][key]["20"])],
          "TabPFN-v2，$k3$，块长20日，Bonferroni校正，Brier改变的预设实际意义门槛为0.001。")
    table("model_compare", "llrrr", ["模型", "指标", "点估计", "95\\%区间", "替代日数"],
          [[NAMES[r["model"]], TAGS[key], number(v["estimate"]), interval(v), sum(g["fallback"] for g in r["metrics"].values())]
           for r in results["news"] if r["variant"]=="k3" and r["model"]!="tabpfn"
           for key in ("delta_post", "delta_pre", "D") if (v:=r["effects"][key]["20"])],
           "替代日数按组别预测加总。")
    table("precision", "lrrr", ["模型", "日损失差标准差", "一阶相关", "241日预估区间半宽"],
          [[NAMES[r["model"]], number(r["sd_post"]),number(r["acf1_post"],3),number(r["anticipated_halfwidth_241"])]
           for r in results["development"]], "基于118个开发日及20日区块。半宽以开发期95\\%区间半宽乘$\\sqrt{118/241}$作近似。")
    table("layers", "lrrr r", ["新闻层变化", "$B0$误差减少", "95\\%区间", "$\\Delta_{\\post}$减少", "95\\%区间"],
          [[r["source"]+"--"+r["target"], number(r["b0"]["estimate"]), interval(r["b0"]),
            number(r["post"]["estimate"]), interval(r["post"])] for r in results["layer_differences"] if r["model"]=="tabpfn"],
          "均以较低层减较高层。前三行是相邻层，最后一行是全部新闻与纯结构化基准的比较。")
    return primary


def write_sensitivity(results, target):
    table("sensitivity", "llrrr", ["模型", "规格", "开盘后增量", "95\\%区间", "$k3$减本规格"],
          [[NAMES[r["model"]], VARIANTS[r["variant"]], number(v["estimate"]), interval(v),
            number(r["computed_against_k3"]["estimate"])]
           for r in results["sensitivity"] if (v:=r["effects"]["delta_post"]["20"])],
          "国债再滞后规格复用$k3$无国债预测。最后一列是同一模型$k3$开盘后增量减去本规格增量。")
    table("block", "llrr", ["区块长度", "指标", "估计值", "约98.33\\%区间"],
          [[block, TAGS[key], number(v["estimate"]), interval(v)] for block in (10,20,40)
           for key in ("delta_post","delta_pre","D") if target and (v:=target["effects"][key][str(block)])],
          "块长只改变区间估计。每一规格保留原始点估计。")
    sub = results["opening"].get("tabpfn")
    table("opening", "lrrr", ["开盘幅度", "预测日", "$\\Delta_{\\post}$", "95\\%区间"],
          [[label, v.get("n", "--"), number(v["estimate"]), interval(v)]
           for key,label in (("large","大幅开盘组"),("small","小幅开盘组"),("gap","大组减小组")) if sub and (v:=sub[key])],
          "两组按相对历史波动率的开盘缺口和此前252日的滚动中位数确定。抽样沿完整日期序列执行。")
    table("annual", "rrrrr", ["年份", "样本日", "Logit", "GBDT", "TabPFN-v2"],
          [[year, models.get("logit", {}).get(year, {}).get("n","--"),
            *[number(models[m][year]["delta_post"]) if m in models else "--" for m in NAMES]]
           for year in (str(y) for y in range(2018, 2026)) if (models:=results["annual"])],
          "针对结构化长历史。按预测日所在年份汇总，不对年度点估计作独立显著性宣称。")
    table("calibration", "llrrr", ["组合", "预测范围", "样本日", "平均预测概率", "实际上涨频率"],
          [[g if g != "history" else r"$\Hfreq$", f"{(row['k']-1)/5:.1f}--{row['k']/5:.1f}", row["n"],
            number(row["p"],4) if row["p"] is not None else "--", number(row["y"],4) if row["y"] is not None else "--"]
           for g in ("B0", "B1", "history") for row in (target["metrics"][g]["calibration"] if target else [])],
          "预测区间左闭右开，最后一组包含1。空组保留样本数0。")
    table("additional_scores", "lrrr", ["组合", "Brier损失", "对数损失", "分类命中率"],
          [[g if g != "history" else r"$\Hfreq$", number(m["brier"]), number(m["log_loss"]),number(100*m["accuracy"],2)+r"\%"]
           for g in GROUPS if target and (m:=target["metrics"][g])],
           "正式新闻主规格为TabPFN-v2的$k3$。")


def evidence_type(row, delta=0.001):
    if row["low"] > delta:
        return "improvement"
    if row["high"] < -delta:
        return "deterioration"
    if row["low"] >= -delta and row["high"] <= delta:
        return "small"
    if row["low"] > 0:
        return "positive"
    if row["high"] < 0:
        return "negative"
    return "uncertain"


EVIDENCE_TEXT = {
    "improvement": ("区间下限超过0.001，支持预测误差有实际意义的改善。",
                    "The interval supports an improvement beyond the practical threshold of 0.001."),
    "deterioration": ("区间上限低于负0.001，支持加入国债后预测误差有实际意义的增加。",
                      "The interval supports a deterioration larger than the practical threshold of 0.001."),
    "small": ("区间完整落在预定的实际可忽略范围内。",
              "The interval falls entirely within the prespecified range of practical equivalence."),
    "positive": ("估计区间支持误差下降，达到0.001门槛的证据仍不足。",
                 "The interval supports a reduction in loss. Evidence that the reduction exceeds 0.001 is insufficient."),
    "negative": ("估计区间显示误差上升，其幅度是否超过0.001仍缺少证据。",
                 "The interval supports an increase in loss. Its magnitude relative to 0.001 remains uncertain."),
    "uncertain": ("估计区间包含零，数据对国债开盘后增量的方向支持有限。",
                  "The interval includes zero, leaving the direction of the post-opening increment uncertain."),
}


def primary_values(primary):
    metrics = primary["metrics"]
    effects = primary["effects"]
    pre, post, difference = (effects[k]["20"] for k in ("delta_pre", "delta_post", "D"))
    primary_class = evidence_type(post)
    main_cn, main_en = EVIDENCE_TEXT[primary_class]
    if pre["low"] > 0 and difference["low"] > 0:
        attenuation = "盘前增量及开盘前后差的区间下限均为正，支持开盘后改善衰减。"
    elif difference["high"] < 0:
        attenuation = "开盘前后差的区间上限低于零，开盘后增量在本样本上较高。"
    else:
        attenuation = "盘前增量与前后差的区间未同时支持盘前改善和开盘后增量下降，衰减的证据有限。"
    if primary_class == "small" and pre["low"] > 0.001 and difference["low"] > 0:
        attenuation += "盘前增量下限超过门槛，且开盘后增量处于可忽略范围。"
    descriptions = {"improvement": "支持实际改善", "deterioration": "支持实际恶化", "small": "区间位于可忽略范围",
                    "positive": "支持误差下降", "negative": "支持误差增加", "uncertain": "方向仍不确定"}
    lower = descriptions[evidence_type(post, 0.0005)]
    higher = descriptions[evidence_type(post, 0.002)]
    threshold = f"采用较低的0.0005门槛时，{lower}。采用较高的0.002门槛时，{higher}。"
    block_summary = "对开盘后增量，"
    block_summary += "，".join(f"{n}日块长时区间为{interval(effects['delta_post'][str(n)])}" for n in (10, 40))
    block_summary += "。"
    return dict(PreEffect=number(pre["estimate"]), PostEffect=number(post["estimate"]),
                DifferenceEffect=number(difference["estimate"]), PreInterval=interval(pre),
                PostInterval=interval(post), DifferenceInterval=interval(difference), MainBzero=number(metrics["B0"]["brier"]),
                MainBone=number(metrics["B1"]["brier"]), HistoryBrier=number(metrics["history"]["brier"]),
                MainConclusionCN=main_cn, MainConclusionEN=main_en, AttenuationCN=attenuation, ThresholdCN=threshold,
                BlockSummary=block_summary,
                LossDetails=f"开盘后无国债与有国债两组的对数损失分别为{number(metrics['B0']['log_loss'])}"
                            f"和{number(metrics['B1']['log_loss'])}。")


def supplementary_values(results):
    values = dict(StructuralTabText="待汇总", LayerFindings="待汇总", LagSummary="待汇总", OpeningSummary="待汇总")
    structural = next((r for r in results["structural"] if r["model"] == "tabpfn"), None)
    if structural:
        effect = structural["effects"]["delta_post"]["20"]
        b1 = structural["metrics"]["B1"]["brier"]
        values["StructuralTabText"] = (
            "TabPFN-v2的开盘后有国债Brier损失为" + number(b1)
            + "，对应的国债增量为" + number(effect["estimate"]) + "，区间为" + interval(effect) + "。"
        )
    adjacent = [r for r in results["layer_differences"] if r["model"] == "tabpfn"
                and int(r["target"][-1]) - int(r["source"][-1]) == 1]
    if adjacent:
        change = max(adjacent, key=lambda r: abs(r["post"]["estimate"]))
        post = change["post"]
        direction = "下降" if post["estimate"] > 0 else "上升"
        values["LayerFindings"] = (
            f"在已检验的相邻层中，${change['source']}$到${change['target']}$的开盘后国债增量点估计变化最大，"
            f"{direction}{number(abs(post['estimate']))}。以低层减高层计的95\\%区间为{interval(post)}。"
        )
    lag = next((r for r in results["sensitivity"] if r["model"] == "tabpfn" and r["variant"] == "lag"), None)
    if lag:
        effect = lag["effects"]["delta_post"]["20"]
        comparison = lag["computed_against_k3"]
        values["LagSummary"] = (
            f"TabPFN-v2再滞后一条曲线后的增量为{number(effect['estimate'])}，区间为{interval(effect)}。"
            f"以原规格减替代规格的配对差为{number(comparison['estimate'])}，95\\%区间为{interval(comparison)}。"
        )
    opening = results["opening"].get("tabpfn")
    if opening:
        gap = opening["gap"]
        values["OpeningSummary"] = (
            f"大幅组和小幅组分别有{opening['large']['n']}日和{opening['small']['n']}日。"
            f"大组减小组得到的增量差为{number(gap['estimate'])}，95\\%区间为{interval(gap)}。"
        )
    return values


def write_values(results, primary):
    values = {name: "待汇总" for name in ("PreEffect", "PostEffect", "DifferenceEffect", "PreInterval", "PostInterval",
              "DifferenceInterval", "MainBzero", "MainBone", "HistoryBrier", "MainConclusionCN", "MainConclusionEN",
              "AttenuationCN", "ThresholdCN", "BlockSummary", "LossDetails")}
    if primary:
        values.update(primary_values(primary))
    values.update(supplementary_values(results))
    buf = [r"\newcommand{" + chr(92) + name + "}{" + value + "}" for name, value in values.items()]
    (MANUSCRIPT / "values.tex").write_text("\n".join(buf)+"\n", encoding="utf-8")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    results=json.loads((ROOT / "results" / ("metrics_partial.json" if args.partial else "metrics.json")).read_text())
    DEST.mkdir(exist_ok=True)
    write_description(results["description"])
    primary=write_effect_tables(results)
    write_sensitivity(results,primary)
    write_values(results, primary)
    settings=json.loads((ROOT/"protocol.json").read_text())["logit_c"]
    table("logit_settings", "lrrrr", ["新闻层或复核", "A0", "A1", "B0", "B1"],
          [[VARIANTS.get(layer,layer), *[config.get(g,"--") for g in GROUPS[:4]]] for layer,config in settings.items()],
          "$C$从0.01、0.1、1、10中按开发期Brier选择。")


if __name__=="__main__":
    main()
