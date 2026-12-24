# `thesis_fintech` 项目任务流程文档（复现与交付指南）

> **项目名称**：面向盘前风控的跨市场另类数据准入审计：基础模型、宏观利率与社交情绪的实证研究  
> **项目目录**：`<TREASURY_ROOT>/thesis_fintech/`  
> **隔离原则**：本项目完全独立于原版 `thesis_final/` 与 `thesis_revision/`，所有新增脚本、特征表、实证结果、图表与新版 LaTeX 稿件均保存在 `thesis_fintech/` 下，原冻结版本零改动。

---

## 一、项目目录结构

```text
thesis_fintech/
├── PROJECT_WORKFLOW.md              # 本文档：完整任务流程与复现手册
├── build_fintech_features.py        # 阶段 1：多源另类数据清洗与零前视特征工程
├── run_fintech_experiments.py       # 阶段 2：Logit / GBDT / Ridge / 集成实证与三支柱推断
├── run_tabpfn_fintech.py            # 阶段 2（本地终端）：TabPFN-v2 国债期货与雪球情绪对照
├── make_fintech_figures.py          # 阶段 3：3 张矢量 SVG 印刷级图表生成脚本
├── fintech_manuscript_upgrade.md    # 阶段 4：金融科技升维文本与 LaTeX 表格汇总包
├── data/
│   ├── tfut_features.csv            # 严格滞后 (< d) 国债期货主力连续合约（2,151 行，2018-2026）
│   ├── xueqiu_sentiment_features.csv# 严格滞后 (PostDate < d) 雪球情绪流（1,454 日，2020-2026）
│   ├── structured_panel_2018_2026.csv# 2018-2026 沪深 300 + 中债结构化续段面板（2,152 行）
│   └── stage1_data_audit.json       # 数据范围、零前视核验与 SHA-256 审计台账
├── results/
│   ├── stage2_empirical_results.json# 模块 1 / 2A / 2B 全部传统模型与集成实证指标
│   ├── stage2_tabpfn_results.json   # 模块 1 / 2A TabPFN-v2 完整实证指标
│   └── module2a_368d_predictions.csv# 模块 2A 368 日主留出期逐日预测概率
├── figures/
│   ├── fig_fintech_architecture.{svg,png}  # 图 1：端到端盘前另类数据准入与风控引擎架构图
│   ├── fig_multisource_forest.{svg,png}    # 图 2：跨模型多源另类数据预测增量森林图
│   └── fig_online_monitoring_924.{svg,png} # 图 3：2024 年 9·24 体制切换期在线监控回放图
└── manuscript/
    ├── thesis.tex                   # 新版主控文件（已更新中英文题目）
    ├── abstracts.tex                # 新版中英文摘要与关键词（已填入全部 TabPFN-v2 数值）
    ├── chapter1.tex ~ chapter7.tex  # 已合入 FinTech 贡献、文献综述、3.6/5.8/6.4.1 新节与 3 张新图
    ├── references.tex               # 已追加 [53]-[59] 共 7 条经核验金融科技/FinAI 文献
    └── figures/                     # 已同步最新 3 张完整宽屏 PNG 图
```

---

## 二、原始输入数据清单与零前视规则

| 数据模块 | 原始文件路径 | 覆盖范围与规模 | 时点截断与防前视规则 |
| :--- | :--- | :--- | :--- |
| **原官方主面板** | `thesis_revision/data/official_news_panel.csv` | `2018-01-02` 至 `2025-12-31`（1,942 日） | 官方新闻严格 `[d- 09:00, d 09:00)`，中债曲线严格 `< d` |
| **国债期货日行情** | `<DATA_ROOT>/国债期货日交易信息表192816613...zip` | `2018-01-02` 至 `2026-11-20`（21,540 条） | 按 `MainSign` 取主力合约，同合约算收益防跳空，严格匹配 `TradingDate < d` |
| **雪球投资者情绪** | `<TREASURY_ROOT>/投资者情绪统计表*.zip`（6 份） | `2020-10-01` 至 `2026-09-30`（8,805,150 行） | 严格汇总 `PostDate ∈ [d-, d-1]`（吸收 309 个周末/节假日窗口），杜绝 `d` 日盘中穿越 |
| **指数权重与调样** | `数据库/指数成分股权重文件*.zip`（2 份）+ `指数取样变更文件*.zip`（3 份） | `2020-01-02` 至 `2026-11-20`（1,668 日） | 仅使用 `Enddt ≤ PostDate` 历史权重，构造中证 800 官方权重、沪深 300 权重近似与全市场三口径 |
| **2026 股债续段** | `数据库/股债日频续段/CSMAR_2026/{CSI300,BND_TreasYield}_2026.csv` | `2026-01-05` 至 `2026-11-17`（210 日） | 与 2018–2025 原面板逐日核对 `up` 100% 一致，182 日与雪球情绪重合用于前瞻外推 |

---

## 三、端到端复现执行流程（Mac 本地终端命令）

所有 Python 计算复用原实验虚拟环境 `PY="<TREASURY_ROOT>/structural_baseline/.venv/bin/python"`。

### 步骤 1：多源另类数据清洗与特征构建
```bash
PY="<TREASURY_ROOT>/structural_baseline/.venv/bin/python"
"$PY" <TREASURY_ROOT>/thesis_fintech/build_fintech_features.py
```
- **验收标准**：检查 `data/stage1_data_audit.json` 中 `tfut_zero_lookahead`、`xueqiu_zero_lookahead`、`overlap_2018_2025_up_exact_match` 均为 `true`。

### 步骤 2：传统模型、强收缩与等权集成实证（模块 1、2A、2B）
```bash
"$PY" <TREASURY_ROOT>/thesis_fintech/run_fintech_experiments.py
```
- **输出**：`results/stage2_empirical_results.json` 与 `results/module2a_368d_predictions.csv`（涵盖移动区块重抽样 5,000 次、Clark–West、Giacomini–White、Henzi–Ziegel 序贯 $e$-value 与 $p_d>0.55$ 风控过滤）。

### 步骤 3：TabPFN-v2 表格基础模型对照（需在本地 Mac 终端运行）
```bash
"$PY" <TREASURY_ROOT>/thesis_fintech/run_tabpfn_fintech.py --threads 4
```
- **说明**：MacBook Air CPU 约需 45–50 分钟（共 6 组规格 × 18 批 = 108 个滚动窗）；输出至 `results/stage2_tabpfn_results.json`。

### 步骤 4：生成矢量 SVG 并导出完整宽屏印刷级 PNG
```bash
"$PY" <TREASURY_ROOT>/thesis_fintech/make_fintech_figures.py

CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DIR="<TREASURY_ROOT>/thesis_fintech/figures"
"$CHROME" --headless=new --hide-scrollbars --window-size=2400,1340 --screenshot="$DIR/fig_fintech_architecture.png" "file://$DIR/fig_fintech_architecture.svg"
"$CHROME" --headless=new --hide-scrollbars --window-size=2400,1460 --screenshot="$DIR/fig_multisource_forest.png" "file://$DIR/fig_multisource_forest.svg"
"$CHROME" --headless=new --hide-scrollbars --window-size=2400,1460 --screenshot="$DIR/fig_online_monitoring_924.png" "file://$DIR/fig_online_monitoring_924.svg"
cp "$DIR"/fig_*.png <TREASURY_ROOT>/thesis_fintech/manuscript/figures/
```
- **避坑提示**：切勿使用 `qlmanage -t` 转换宽屏 SVG（会强制裁成 1:1 正方形），务必使用上述 Chrome 无头截图命令。

### 步骤 5：编译新版 LaTeX 学位论文 PDF
```bash
export PATH="<TinyTeX>/bin:$PATH"
cd <TREASURY_ROOT>/thesis_fintech/manuscript
latexmk -xelatex -halt-on-error -interaction=nonstopmode thesis.tex
```
- **已验证编译结果**：3 轮 `xelatex` 编译通过（`EXIT_CODE=0`），生成 90 页 `thesis.pdf`（2.6 MB），全部 59 条参考文献与 46 个图表/公式交叉引用均无缺失或问号，新增 3 张表格已自动适配版心宽度无溢出。

---

## 四、核心实证结论与审计台账速查（368 日主留出期 & 2026 前瞻）

| 模块 | 关键规格 | $\Delta_{\text{Brier}}$（95% 区间） | CW $p_1$ | 核心风控 / 机制发现 |
| :--- | :--- | :---: | :---: | :--- |
| **模块 1（1,000 日窗）** | TabPFN-v2 + 国债期货 | **+0.001237** `[−0.001230, +0.004250]` | **0.075** | 相对现货由负翻正（10% 边缘显著）；$p>0.55$ 波动由 135.0 降至 **93.8 bp**、最差单日回撤减半 |
| **模块 2A（750 日窗）** | Logit / GBDT 现货+雪球叠加 | **−0.005648** / **−0.009263**（区间全负） | 0.887 / 0.449 | 证实弱信号日频下**盲目多源叠加显著恶化样本外损失** |
| **模块 2A（750 日窗）** | TabPFN-v2 现货+雪球叠加 | **−0.001322** `[−0.003640, +0.001019]` | 0.601 | 展现基础模型抗过拟合韧性；$p>0.55$（$n=28$）胜率升至 **67.9%**、均收益 **+14.23 bp**、5bp 夏普 **+0.370** |
| **模块 2B（2026 前瞻）** | 182 日未见结构化样本（集成） | 现货 −0.002679 / 雪球全市场 −0.000077 | 0.767 / 0.354 | 国债零增量稳健复现；雪球情绪跨模型一致提升排序 AUC（集成 `0.5636 → 0.5736`） |

---

## 五、交稿前人工核对清单

- [ ] 在 `manuscript/thesis.tex` 顶部补填 `\Adviser`（导师姓名与职称）、`\AdviserGroup`（指导小组成员）与 `\SubmitDate`（提交日期），随后重跑步骤 5 重新生成终版 PDF。
- [x] 已使用本地 TinyTeX 运行 `latexmk -xelatex` 编译 `thesis_fintech/manuscript/thesis.tex`，生成 90 页 `thesis.pdf`；目录、插图清单、附表清单、46 个交叉引用与 59 条参考文献 `[1]–[59]` 全部零报错、无问号（`??`）。
- [ ] 在纸质/终版 PDF 末页完成独创性声明与使用授权声明签字。
