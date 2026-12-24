# 新旧论文对比与变更核对清单（`thesis_revision` → `thesis_fintech`）

- **旧版基准 PDF**：`<TREASURY_ROOT>/thesis_revision/manuscript/thesis.pdf`（83 页，1.30 MB，保持只读零改动）
- **新版升级 PDF**：`<TREASURY_ROOT>/thesis_fintech/manuscript/thesis.pdf`（90 页，2.56 MB，已通过 `latexmk -xelatex` 3 轮编译零报错）
- **更新日期**：2026-11-21

---

## 一、宏观指标对比

| 维度 | 旧版论文（`thesis_revision`） | 新版论文（`thesis_fintech`） | 净变化 |
| :--- | :--- | :--- | :--- |
| **中文题目** | 盘前宏观新闻条件下国债信息的预测增量 | 面向盘前风控的跨市场另类数据准入审计：基础模型、宏观利率与社交情绪的实证研究 | 聚焦金融科技另类数据准入与风控 |
| **总页数 / 文件大小** | 83 页 / 1.30 MB | 90 页 / 2.56 MB | **+7 页** / +1.26 MB |
| **摘要+正文中文字符数** | 35,519 字 | 39,093 字 | **+3,574 字** |
| **插图总数（LOF 统计）** | 15 张 | 18 张 | **+3 张**（宽屏印刷级 PNG） |
| **附表总数（LOT 统计）** | 41 张 | 44 张 | **+3 张**（跨市场与前瞻实证表） |
| **参考文献条数** | 52 条（`[1]–[52]`） | 59 条（`[1]–[59]`） | **+7 条**（FinTech/FinAI 文献） |
| **样本时间跨度** | 2018-01-02 至 2025-12-31（1,942 日） | 2018-01-02 至 2026-11-17（2,152 日） | 新增 **2026 年 210 日续段**（182 日雪球重合） |
| **另类数据源** | 中债现货收益率曲线 + 官方盘前新闻 | 中债现货 + **国债期货主力连续合约** + **雪球 880 万条发帖情绪流** + 官方新闻 | 单源利率 → 三源跨市场体系 |

---

## 二、逐文件与逐章节变更清单（含新版 PDF 正文页码）

### 1. 已修改的 9 个 LaTeX 源文件

| 文件 | 变更内容 | 对应新版正文页码 |
| :--- | :--- | :---: |
| `thesis.tex` | 更新中英文论文题目；保持其余宏定义与模板结构不变 | 封面 / 扉页 |
| `abstracts.tex` | 重写中英文摘要与关键词，完整纳入 TabPFN-v2 国债期货边缘正向信号、多源叠加抗过拟合韧性、高置信风控与 2026 前瞻结论 | 摘要页 |
| `chapter1.tex` | 升级研究背景、金融科技问题界定与论文贡献；新增**图 1.2**《端到端盘前多源另类数据准入审计与智能风控引擎架构》 | 第 1–8 页（图 1.2 见第 6 页） |
| `chapter2.tex` | 新增 **2.4.3 节《金融科技另类数据评估与模型风险治理》**，衔接新文献 `[53]–[59]` | 第 12 页 |
| `chapter3.tex` | 新增 **3.6 节《多源另类数据拓展：国债期货与雪球社交媒体情绪》**，阐明国债期货同合约防跳空、雪球 8,805,150 条流式清洗与 309 个周末/节假日窗口吸收、三口径历史权重与零前视规则 | 第 23 页 |
| `chapter5.tex` | 新增 **5.8 节《金融科技多源信息准入审计：国债期货与社交媒体情绪》**，插入**表 5.16**（现货 vs 期货）、**表 5.17**（多源准入与高置信风控）与**图 5.6**（跨模型多源森林图） | 第 44–45 页 |
| `chapter6.tex` | 新增 **6.4.1 节《在线模型监控回放与2026年前瞻时间外验证》**，插入**图 6.6**（2024 年 9·24 体制切换期在线监控与 $e$-value 回放）与**表 6.12**（2026 年 182 日前瞻验证） | 第 57–58 页 |
| `chapter7.tex` | 升级研究结论与实务启示，提炼“多源另类数据准入审计与盘前风控治理”四条金融科技落地建议 | 结论章 |
| `references.tex` | 追加 7 条经核验的金融科技与机器学习实证文献 `[53]–[59]`（区分正式期刊与 arXiv 工作论文） | 参考文献页 |

> **保持原样未改动的 6 个 `.tex` 文件**：`frontmatter.tex`、`chapter4.tex`、`appendices.tex`、`backmatter.tex`、`values.tex`、`revision_values.tex`。

### 2. 新增 3 张插图与 3 张表格定位速查

- **图 1.2**（第 6 页）— `manuscript/figures/fig_fintech_architecture.png`：端到端盘前多源另类数据准入审计与智能风控引擎架构（`2400×1340`）
- **图 5.6**（第 45 页）— `manuscript/figures/fig_multisource_forest.png`：跨模型多源另类数据开盘后预测增量与 95% 移动区块置信区间森林图（`2400×1460`）
- **图 6.6**（第 57 页）— `manuscript/figures/fig_online_monitoring_924.png`：2024 年 9·24 政策体制切换期在线模型监控与 SRU 状态回放图（`2400×1460`）
- **表 5.16**（第 44 页，`tab:m1_spot_vs_tfut`）：主留出期国债现货曲线与国债期货主力合约开盘后预测增量对照（368 日，1,000 日窗）
- **表 5.17**（第 45 页，`tab:m2a_multisource`）：主留出期多源另类数据（国债曲线与雪球社交情绪）准入审计与高置信风控对比（750 日配对窗）
- **表 6.12**（第 58 页，`tab:m2b_2026_forward`）：2026 年前瞻时间外结构化验证结果（2026-01-05 至 2026-10-08，182 日，$k_0$ 基准）

### 3. 新增 7 条参考文献（`[53]–[59]`）

1. `[53]` Dessaint, Foucault, & Frésard (2024), *The Journal of Finance*, 79(3): 2237–2287（另类数据信息质量与资产定价）
2. `[54]` Antweiler & Frank (2004), *The Journal of Finance*, 59(3): 1259–1294（互联网股吧发帖与市场波动/收益）
3. `[55]` Chen, De, Hu, & Hwang (2014), *The Review of Financial Studies*, 27(5): 1367–1403（社交媒体群体智慧与股票预测）
4. `[56]` Gu, Kelly, & Xiu (2020), *The Review of Financial Studies*, 33(5): 2223–2273（机器学习实证资产定价基准）
5. `[57]` Harvey, Liu, & Zhu (2016), *The Review of Financial Studies*, 29(1): 5–68（多重检验与因子伪发现治理）
6. `[58]` Bailey, Borwein, López de Prado, & Zhu (2017), *Journal of Computational Finance*, 20(4): 39–69（回测过拟合概率 PBO）
7. `[59]` Glasserman & Lin (2023), *arXiv Working Paper* `arXiv:2309.17322v1`（大模型金融预测的前瞻偏差与污染风险）

---

## 三、`thesis_fintech/` 完整交付文件清单

- **文档类**
  - `PROJECT_WORKFLOW.md`：端到端 5 步复现命令与数据审计手册
  - `THESIS_DIFF_CHECKLIST.md`：本新旧论文对比与变更核对清单
  - `fintech_manuscript_upgrade.md`：金融科技升维文本与表格汇总草稿
- **代码脚本类**
  - `build_fintech_features.py`：阶段 1 特征工程与零前视核验
  - `run_fintech_experiments.py`：阶段 2 传统模型/强收缩/等权集成实证
  - `run_tabpfn_fintech.py`：阶段 2 TabPFN-v2 本地多线程实证
  - `make_fintech_figures.py`：阶段 3 矢量 SVG 绘图脚本
- **数据与实证结果类**
  - `data/tfut_features.csv`（2,151 行）、`data/xueqiu_sentiment_features.csv`（1,454 行）、`data/structured_panel_2018_2026.csv`（2,152 行）、`data/stage1_data_audit.json`
  - `results/stage2_empirical_results.json`、`results/stage2_tabpfn_results.json`、`results/module2a_368d_predictions.csv`
- **终稿与图表类**
  - `manuscript/thesis.pdf`（90 页已编译终稿）及全部 `.tex` 源码
  - `figures/fig_{fintech_architecture,multisource_forest,online_monitoring_924}.{svg,png}`（已同步至 `manuscript/figures/`）

---

## 四、交稿前人工核对项

- [ ] 打开 `manuscript/thesis.tex` 顶部补填 `\Adviser`、`\AdviserGroup` 与 `\SubmitDate`
- [ ] 运行 `PROJECT_WORKFLOW.md` 步骤 5（TinyTeX `latexmk -xelatex`）重编终版 `thesis.pdf`
- [ ] 目视抽查新版 PDF 第 6 页（图 1.2）、第 44–45 页（表 5.16、表 5.17、图 5.6）与第 57–58 页（图 6.6、表 6.12）的清晰度与分页效果
- [ ] 核对封面、中英文题目、页眉页脚与参考文献 `[53]–[59]` 编号无误，完成末页声明签字
