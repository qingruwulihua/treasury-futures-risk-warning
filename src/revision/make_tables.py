"""Build the revised manuscript tables from verified prediction summaries."""
from argparse import ArgumentParser
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=HERE/"data"
PRED=HERE/"predictions"
MANUSCRIPT=HERE/"manuscript"
TABLES=MANUSCRIPT/"tables"
DISPLAY={"tabpfn":"TabPFN-v2","logit":"Logit","gbdt":"GBDT","ensemble":"等权组合"}
WINDOWS={"extension":"新增期","full":"全期","shared":"共同期","post_release":"2025年下半年"}
STATES={"10":"开盘不低、利率下行","11":"开盘不低、利率不降","00":"开盘下跳、利率下行","01":"开盘下跳、利率不降"}
EFFECT=r"$\Delta_{\post}$"
M=1_000


def load(path):
    return json.loads(path.read_text())


def value(x,digits=6):
    return f"{x:.{digits}f}" if x is not None else "--"


def interval(record,digits=6):
    return f"[{value(record['low'],digits)}, {value(record['high'],digits)}]"


def percent(x,d=1):
    return "--" if x is None else value(100*x,d)+r"\%"


def table(name,cols,headers,rows,note=""):
    end=" " + chr(92)*2
    lines=[rf"\begin{{tabular}}{{@{{}}{cols}@{{}}}}",r"\toprule"," & ".join(headers)+end,r"\midrule"]
    lines.extend(" & ".join(map(str,row))+end for row in rows)
    if not rows:
        lines.append(r"\multicolumn{" + str(len(headers)) + r"}{c}{样张待回填}"+end)
    lines.extend((r"\bottomrule",r"\end{tabular}"))
    if note:
        lines.append(r"\tablehint{"+note+"}")
    (TABLES/f"{name}.tex").write_text("\n".join(lines)+"\n")


def post(result):
    return result["effect"]["post"]["20"]


def describe(audit):
    split_names={"training":"初始训练","development":"开发","shared":"旧共同期","extension":"新增期"}
    table("rev_sample","lrrr",["过程","首日","末日","交易日"],
          [(name,*audit["dates"][k],audit["splits"][k]) for k,name in split_names.items()]+
          [("官方留出全期",*["2023-07-03","2025-12-31"],audit["coverage"]["holdout"]),
           ("模型公开后子期","2025-07-01","2025-12-31",audit["coverage"]["2025_h2"])])
    event=["制造业PMI","CPI同比","PPI同比","GDP当季同比","repo_7天","明确无操作",
           "货币政策委员会例会","货币政策执行报告","未提取表格事实"]
    names={"repo_7天":"7天期逆回购","未提取表格事实":"操作表未识别"}
    r=audit["release_counts"]
    table("rev_counts","lrrrr",["记录类型","共同期","新增期","2024年全年","2025年全年"],
          [(names.get(k,k),*[r[s].get(k,0) for s in ("shared","extension","2024","2025")]) for k in event],
          "按面板入窗日计记录数。一个交易窗口可包含多份同类或不同类记录。")
    grid=load(HERE/"protocol.json")["logit_c"]
    table("rev_logit_c","lrrrr",["新闻层或规格","$A0$","$A1$","$B0$","$B1$"],
          [(f"$k_{k[-1]}$" if k.startswith("k") else "曲线往前一条",
            *(f"{groups[g]:g}" if g in groups else "--" for g in ("A0","A1","B0","B1")))
           for k,groups in grid.items()],
          "官方独立日历的118日开发期选择。共用惩罚复核在同一信息时点取无国债组的$C$。")


def report_estimates(d):
    main=d["main"]
    table("rev_primary","llrrrrr",["模型","评价期","日数","$B0$","$B1$",EFFECT,r"95\%区间"],
          [(DISPLAY[k],p,row["n"],value(row["brier"]["B0"]),value(row["brier"]["B1"]),value(post(row)["estimate"]),interval(post(row)))
           for pkey,p in WINDOWS.items() for k in DISPLAY if k in main for row in (main[k][pkey],)],
          "主比较为TabPFN-v2的官方新增期。原Logit和GBDT设定用于跨模型基准。")
    rows=[]
    for key,title in WINDOWS.items():
        if "tabpfn" not in main:
            break
        first=main["tabpfn"][key]
        for effect,caption in (("pre",r"$\Delta_{\pre}$"),("post",EFFECT),("difference","$D$")):
            row=first["effect"][effect]["20"]
            rows.append((title,caption,first["n"],value(row["estimate"]),interval(row)))
    table("rev_four","llrrr",["评价期","指标","日数","估计值",r"95\%区间"],rows,
          r"$D=\Delta_{\pre}-\Delta_{\post}$。所有增量正值均对应降低损失。")
    if "tabpfn" not in main:
        return
    E=main["tabpfn"]["extension"]["effect"]["post"]
    table("rev_block","lrr",["区块长度","开盘后增量",r"95\%区间"],
          [(n,value(E[str(n)]["estimate"]),interval(E[str(n)])) for n in (10,20,40)],
          "使用同一批新增日期，点估计不随区块长度变化。")


def report_diagnostics(d):
    table("rev_precision","llrrrr",["模型","样本日","区间半宽","检验功效","零效应MDE","实际门槛MDE"],
          [(DISPLAY[k],n,value(v["half_width"]),percent(v["power_against_zero"]),value(v["mde_80_zero"]),value(v["mde_80_practical"]))
           for k,a in d["precision"].items() for n,v in a["scenarios"].items()],
          r"旧开发期日损失差的HAC近似。功效相对零效应，真值设为0.001。MDE以约80\%功效计算。")
    for table_name,items in (("rev_old_groups",{k:v["groups"] for k,v in d["old"].items()}),
                             ("rev_groups",{k:v["extension"] for k,v in d["groups"].items()})):
        table(table_name,"lrrrrrr",["模型","公告日","增量","常规日","增量","组间差",r"95\%区间"],
              [(DISPLAY[k],z["event_n"],value(z["event"]["estimate"]),z["other_n"],value(z["other"]["estimate"]),
                value(z["contrast"]["estimate"]),interval(z["contrast"]))
               for k,z in items.items()],
              "组间差等于公告日增量减常规日增量。区块抽样保留全体日期的原相邻关系。")
    table("rev_ensemble","lrrrr",["模型","$B0$","$B1$",EFFECT,r"95\%区间"],
          [(DISPLAY[k],value(v["scores"]["brier"]["B0"]),value(v["scores"]["brier"]["B1"]),
            value(post(v["scores"])["estimate"]),interval(post(v["scores"]))) for k,v in d["old"].items()],
          "旧共同241日的预测保持不变。组合在有无国债两侧使用同一组等权权重。")
    table("rev_cpa","lrrrrr",["模型","零矩统计量","零矩$p$","状态斜率$p$","20日零矩$p$","20日状态$p$"],
          [(DISPLAY[k],value(t["10"]["moments"]["statistic"],3),value(t["10"]["moments"]["p"],4),
            value(t["10"]["slopes"]["p"],4),value(t["20"]["moments"]["p"],4),value(t["20"]["slopes"]["p"],4))
           for k,v in d["cpa"].items() for t in (v["extension"],)],
          "默认HAC滞后10日。零矩检验四个工具，状态检验三个斜率。")
    if "tabpfn" in d["cpa"]:
        r=d["cpa"]["tabpfn"]["extension"]["10"]
        table("rev_cpa_coef","lrr",["工具变量","线性投影系数",r"HAC 95\%区间"],
              [(name,value(r["coefficients"][i]),interval({"low":r["lower"][i],"high":r["upper"][i]}))
               for i,name in enumerate(("截距","相对开盘绝对缺口","主要公告日","10年利率变动波动"))])
    tpf=d["murphy"].get("tabpfn",{}).get("extension",{})
    table("rev_murphy","lrrrrrrr",["组别","原评分","校准误差","分辨率","固有不确定性","组内残差","概率标准差","中间日数"],
          [(g,*[value(v[n]) for n in ("raw","reliability","resolution","uncertainty","within_bin_remainder","sd")],v["n_in_40_60"])
           for g,v in tpf.items()],
          "中间日数指概率位于$[0.4,0.6]$的交易日。原评分等于校准误差减分辨率，加固有不确定性与组内残差。")
    bins=(0.00,.40,.45,.50,.55,.60,1.00)
    reliability=[]
    for j,(lo,hi) in enumerate(zip(bins[:-1],bins[1:],strict=True)):
        row=[f"$[{lo:.2f}, {hi:.2f}{']' if hi==1 else ')'}$"]
        for g in ("B0","B1"):
            if g not in tpf:
                break
            cell=tpf[g]["bin_counts"][j]
            row.extend((cell["n"],value(cell.get("mean_probability"),3),value(cell.get("frequency"),3)))
        if len(row)==7:
            reliability.append(row)
    table("rev_reliability","lrrrrrr",["概率箱","$B0$日数","均值","上涨频率","$B1$日数","均值","上涨频率"],
          reliability,"均值指该箱的平均预测概率。空箱以双横线标记。")
    table("rev_platt","llrrrrr",["模型","组别","日数","原评分","校准评分","改善",r"95\%区间"],
          [(DISPLAY[k],g,v["n"],value(v["raw"]["brier"][g]),value(v["calibrated"]["brier"][g]),
            value(gain["estimate"]),interval(gain)) for k,v in d["calibration"].items() for g,gain in v["gain"].items()],
          "在相同的可校准日比较原概率和滚动Platt概率。正值表示校准降低损失。")


def feature_tables(a):
    variants,effects=a["variants"],a["comparisons"]
    names={"logit_k3_original":"各组分别选惩罚","logit_shared":"同组共用惩罚",
           "logit_raw_k2":"事实层原值","logit_center_k2":"事实层中心化","logit_center":"文本层中心化",
           "gbdt_center_leaf5":"最小叶5日","gbdt_center_leaf10":"最小叶10日","gbdt_center_leaf30":"最小叶30日"}
    split=load(PRED/"leaf_grid.json")
    table("rev_encoding","llrrrr",["模型","设定","$B0$","$B1$",EFFECT,r"95\%区间"],
          [(DISPLAY[n.split("_",1)[0]],title,value(s["brier"]["B0"]),value(s["brier"]["B1"]),value(post(s)["estimate"]),interval(post(s)))
           for n,title in names.items() if n in variants for s in (variants[n]["extension"],)])
    table("rev_leaf","lrrr",["最小叶节点","开发$B0$评分","新增期$B0$评分","新增期$B1$评分"],
          [(n,value(v),*[value(s["brier"][g]) for g in ("B0","B1")]) for n,v in split["scores"].items()
           if f"gbdt_center_leaf{n}" in variants for s in (variants[f"gbdt_center_leaf{n}"]["extension"],)],
          f"开发期使用原定118日，最优设置为{split['selected']}日。")
    tag={"level":"经济曲线因子","pca":"滚动主成分","pca_raw":"滚动主成分","decay":"公告衰减",
         "interaction":"公告开盘交互","semantic":"潜在语义"}
    for q,feature_list in (("rev_curves",("level","pca","pca_raw")),("rev_news_rep",("decay","interaction","semantic"))):
        rows=[]
        for key,title in DISPLAY.items():
            for f in feature_list:
                pair=effects.get(f"{key}_{f}")
                if not pair:
                    continue
                p=pair["extension"]
                rows.append((title,tag[f],value(p["B0_reduction"]["estimate"]),value(p["B1_reduction"]["estimate"]),
                             value(p["variation"]["estimate"]),interval(p["variation"])))
        table(q,"llrrrr",["模型","改动","$B0$改善","$B1$改善","国债增量变化",r"变化95\%区间"],rows,
              "同日减去该模型的受控基准。TabPFN的主成分复核只改含国债组。")
    lag=[]
    for model in ("logit","gbdt"):
        for name,tag_name in (("k3","最新可用曲线"),("lag","再向前一条曲线")):
            key="logit_shared" if model=="logit" and name=="k3" else f"{model}_{name}_original"
            s=post(variants[key]["extension"])
            lag.append((DISPLAY[model],tag_name,value(s["estimate"]),interval(s)))
    table("rev_lag","llrr",["模型","曲线日期定义",EFFECT,r"95\%区间"],lag,
          "新增368日。Logit固定$C=0.01$，GBDT固定最小叶节点为30日。")

    audit=load(PRED/"feature_audit.json")
    variable={"release_pmi_count":"制造业PMI","release_gdp_count":"季度GDP","release_cpi_count":"CPI",
              "release_ppi_count":"PPI","repo7_present":"可识别7天逆回购","exec_report":"执行报告","committee":"例会公告"}
    table("rev_sparsity","lrrrr",["事件","训练窗口数","事件少于30日","少于10日","少于5日"],
          [(variable[k],*(r[c] for c in ("n","below30","below10","below5"))) for k,r in audit["leaves"].items()])
    table("rev_centering","lrr",["发布水平","原相关中位数","中心化绝对相关最大值"],
          [(variable.get(k.replace("_value","_count"),"7天逆回购利率"),value(r["raw_correlation_median"]),
            value(r["centered_correlation_abs_max"],12)) for k,r in audit["centering"].items()],
          "在各训练窗计算水平与存在指示的相关。相关系数在常数列上无定义，汇总时略去对应窗。")
    explained=load(PRED/"tabpfn_pca_raw_variance.json")
    table("rev_pca_variance","lrrrr",["曲线变量组","训练窗数","最小","中位","最大"],
          [(label,explained[k]["n"],*(percent(explained[k][q],2) for q in ("min","median","max")))
           for k,label in (("level","曲线水平"),("_change_1","一期差分"),("_change_5","五期差分"))],
          "每一组以训练窗内前3个主成分解释的方差占比计算。")


def report_application(d,a):
    r=d["decision"].get("tabpfn",{}).get("extension",{})
    levels={"low":"低于0.45","neutral":"0.45至0.55","high":"高于0.55"}
    table("rev_thresholds","llrrrr",["组别","预测概率","交易日","上涨比例","方向命中率","日内收益（基点）"],
          [(g,levels[row["level"]],row["days"],percent(row["up"]),
            percent(None if row["up"] is None or row["level"]=="neutral" else
                    row["up"] if row["level"]=="high" else 1-row["up"]),value(row["mean_log_bp"],2))
           for g,rows in r.get("levels",{}).items() for row in rows],
          "命中率在低组按未上涨、高组按上涨计算。日内收益为开盘至收盘的平均指数对数变化。")
    rule={"always":"全日持有代理","B0":"$B0$高置信规则","B1":"$B1$高置信规则"}
    table("rev_returns","lrrrrrr",["规则","触发日","上涨比例","触发日收益","零成本","5基点","10基点"],
          [(rule[k],v["days"],percent(v["win"]),value(v["mean_log_bp"],2),
            *[value(v["sharpe"][str(c)],3) for c in (0,5,10)]) for k,v in r.get("position",{}).items()],
          "触发日收益单位为基点。后三列是计入持现日的年化代理夏普比率，以同日往返成本折算。")
    tag={"2022":"2022年","2024":"2024年","2024_before_policy":"2024年9月24日前","2024_from_policy":"2024年9月24日起","2025":"2025年"}
    table("rev_year_context","lrrrr",["时期","股票日","股指收盘涨幅","10年收益率变化（基点）","同期日相关"],
          [(title,a["market"][k]["n"],value(a["market"][k]["stock_return_percent"],2)+r"\%",
            value(a["market"][k]["yield_change_bp"],2),value(a["market"][k]["joint_daily_correlation"],3))
           for k,title in tag.items()],
          "日相关为收盘至收盘股指收益与当日收盘估值曲线变动的相关，供市场描述。")
    states=a["states"].get("tabpfn",{})
    table("rev_states","lrrr",["开盘和前期收益率状态","日数","开盘后增量",r"95\%区间"],
          [(title,z["event_n"],value(z["event"]["estimate"]),interval(z["event"])) for k,title in STATES.items()
           if (z:=states.get(k))],
          "利率方向用10年期限最后可知的1条曲线差。方向等于零的记录归入非负组。")


def write_values(d,a,partial):
    source=d["main"].get("tabpfn")
    if not source and not partial:
        raise ValueError("Main TabPFN predictions are required for a finished manuscript")
    commands={}
    if source:
        p=source["extension"]
        result=post(p)
        commands.update(RevBSzero=value(p["brier"]["B0"]),RevBSone=value(p["brier"]["B1"]),
                        RevPost=value(result["estimate"]),RevPostCI=interval(result),
                        RevPre=value(p["effect"]["pre"]["20"]["estimate"]),RevD=value(p["effect"]["difference"]["20"]["estimate"]),
                        RevDci=interval(p["effect"]["difference"]["20"]),RevAll=value(post(source["full"])["estimate"]),
                        RevAllCI=interval(post(source["full"])),RevLate=value(post(source["post_release"])["estimate"]),
                        RevLateCI=interval(post(source["post_release"])))
        if result["low"]>.001:
            cn,en="区间下限高于预设门槛，支持达到实际意义的改善。","The lower confidence bound exceeded the prespecified threshold for a practically meaningful improvement."
        elif result["high"]<0:
            cn,en="区间位于零以下，加入国债后该预测程序的平均损失上升。","The interval was below zero, indicating a higher mean loss when Treasury features were added."
        elif result["low"]>0:
            cn,en="区间支持损失下降，实际意义门槛仍落在区间内。","The interval supported a lower loss and still included the practical threshold."
        elif result["high"]<.001:
            cn,en="区间包含零，上限低于预设的实际意义门槛。","The interval included zero, and its upper bound was below the prespecified practical threshold."
        else:
            cn,en="区间包含零，现有样本不足以确认加入国债能够降低预测损失。","The interval included zero, leaving limited evidence that adding Treasury features reduced forecast loss."
        commands.update(RevConclusion=cn,RevConclusionEN=en)
        event=d["groups"]["tabpfn"]["extension"]
        h=d["cpa"]["tabpfn"]["extension"]["10"]
        m=d["murphy"]["tabpfn"]["extension"]
        cal=d["calibration"]["tabpfn"]
        tr=d["decision"]["tabpfn"]["extension"]["position"]
        q=a["comparisons"]["tabpfn_pca_raw"]["extension"]
        ens=d["main"]["ensemble"]["extension"]
        commands.update(
            RevEventN=str(event["event_n"]),RevEvent=value(event["event"]["estimate"]),
            RevOther=value(event["other"]["estimate"]),RevEventDiff=value(event["contrast"]["estimate"]),
            RevEventDiffCI=interval(event["contrast"]),
            RevGW=value(h["moments"]["p"],4),RevSlope=value(h["slopes"]["p"],4),
            RevRel=value(m["B0"]["reliability"]-m["B1"]["reliability"]),
            RevRes=value(m["B1"]["resolution"]-m["B0"]["resolution"]),
            RevRemainder=value(m["B0"]["within_bin_remainder"]-m["B1"]["within_bin_remainder"]),
            RevCenterBzero=str(m["B0"]["n_in_40_60"]),RevCenterBone=str(m["B1"]["n_in_40_60"]),
            RevCalBzero=value(cal["gain"]["B0"]["estimate"]),RevCalBone=value(cal["gain"]["B1"]["estimate"]),
            RevRuleDays=str(tr["B1"]["days"]),RevBaseRuleDays=str(tr["B0"]["days"]),
            RevRuleSharpe=value(tr["B1"]["sharpe"]["5"],3),RevBaseRuleSharpe=value(tr["B0"]["sharpe"]["5"],3),
            RevPca=value(q["B1_reduction"]["estimate"]),RevPcaCI=interval(q["B1_reduction"]),
            RevEnsemble=value(post(ens)["estimate"]),RevEnsembleCI=interval(post(ens)),
            RevEnsembleBzero=value(ens["brier"]["B0"]),RevEnsembleBone=value(ens["brier"]["B1"]))

    keys=("RevBSzero","RevBSone","RevPost","RevPostCI","RevPre","RevD","RevDci","RevAll","RevAllCI",
          "RevLate","RevLateCI","RevConclusion","RevConclusionEN","RevEventN","RevEvent","RevOther",
          "RevEventDiff","RevEventDiffCI","RevGW","RevSlope","RevRel","RevRes","RevRemainder","RevCenterBzero",
          "RevCenterBone","RevCalBzero","RevCalBone","RevRuleDays","RevBaseRuleDays","RevRuleSharpe",
          "RevBaseRuleSharpe","RevPca","RevPcaCI","RevEnsemble","RevEnsembleCI","RevEnsembleBzero","RevEnsembleBone")
    (MANUSCRIPT/"revision_values.tex").write_text("\n".join(
        r"\newcommand{" + chr(92)+ key +"}{"+commands.get(key,"待回填")+"}" for key in keys)+"\n")


def main():
    ap=ArgumentParser()
    ap.add_argument("--partial",action="store_true")
    args=ap.parse_args()
    suffix="_partial.json" if args.partial else ".json"
    d=load(PRED/("diagnostics"+suffix))
    a=load(PRED/("additional"+suffix))
    describe(load(DATA/"source_audit.json"))
    report_estimates(d)
    report_diagnostics(d)
    feature_tables(a)
    report_application(d,a)
    write_values(d,a,args.partial)


if __name__=="__main__":
    main()
