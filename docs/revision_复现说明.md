# 盘前宏观新闻条件下国债信息的预测增量

修订版将官方新闻留出样本延长至2025年12月31日。原稿共有241个股票交易日，修订后共609日。主要推断使用2024年7月至2025年12月新增的368日，2025年下半年126日用于模型公开后的历史分段复核。两家媒体的补充比较沿用原交集。输入、模型设置与评价日期见 `thesis_revision/protocol.json`。

## 阅读与复算

| 需要核对的内容 | 文件或命令 |
|---|---|
| 排版源稿 | `thesis_revision/manuscript/thesis.tex`。封面变量、七章正文、引文、图表、附录和声明均随包提供 |
| 日期与概率 | `thesis_revision/predictions/test_*_k3.csv`。保留交易日、实现标签、各组概率及实际训练边界。组合是三种主规格概率的等权均值 |
| 主结果及区间 | `thesis_revision/predictions/diagnostics.json`。用 `python thesis_revision/verify_predictions.py` 从概率和二元标签独立重算主要Brier评分和所有区块区间，核对滚动窗口及组合权重 |
| 诊断与表示 | 同目录 `additional.json`、`feature_audit.json`、`tabpfn_pca_raw_variance.json` 及对应概率文件，记录传统模型调参、曲线降维、文本及市场状态对照 |
| 发布时间与内容 | `thesis_revision/data/official_release_ledger.csv`、`official_evidence.csv` 与 `latent_text_evidence.csv` 含实际归日、公开时刻、值、期次、链接及对应的历史语料条数 |
| 旧版可比结果 | `thesis_final/results`、`structural_baseline` 与 `thesis_v1/news_audit` 记录旧新闻试验、长样本与媒体档案。新旧共同日期的模型训练日历有所差异 |
| 文件完整性 | `SHA256SUMS.txt`，可用 `shasum -a 256 -c SHA256SUMS.txt` 检查 |

正的国债增量表示加国债后Brier损失降低。盘前增量是 `A0` 日损失减 `A1`，开盘后增量是 `B0` 减 `B1`。前后差等于盘前减开盘后。恒定0.5的概率得分为0.25。主要区间采用同日配对、20交易日区块、5,000次移动区块重抽样及基本区间。附表另核对10日与40日。

正文可在包含 Times New Roman、Songti SC、Heiti SC 和 Latin Modern Math 的环境直接编译。已有图为印刷分辨率，重新绘图依赖 Pillow 和 `make_figures.py` 指定的中文字体。

```sh
cd thesis_revision/manuscript
latexmk -xelatex -halt-on-error -interaction=nonstopmode thesis.tex
```

## 在原数据目录重新拟合

研究环境是 Python 3.12、NumPy 1.26.4、SciPy 1.15.3、scikit-learn 1.6.1、PyTorch 2.5.1、TabPFN 2.0.9。TabPFN-v2分类权重路径为 `structural_baseline/model_weights/tabpfn-v2-classifier.ckpt`，SHA-256 为 `f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f`。各历史滚动批次按实际数据与软件环境运行。所附概率足以复算主要结果。重新拟合需要校内数据库授权的原始行情与曲线、原项目中的官方网页快照和索引、原媒体共同日期表、以及旧官方面板作为重建核验输入。

| 输入 | 相对于原项目根目录的位置 |
|---|---|
| 沪深300指数日行情 | `指数文件_CSMAR授权/TRD_Index.csv` |
| 中债国债收益率 | `中债国债收益率_CSMAR授权/BND_TreasYield.csv` |
| 国家统计局索引与首发公报 | `国家统计局/2018_国家统计局首发来源索引.csv`、`国家统计局/国家数据数值表/2019-2025_国家统计局官方稿主要数值.csv` 和账本所列网页副本 |
| 人民银行操作、沟通及数值 | `人民银行与中国货币网/文件索引.csv`、`人民银行与中国货币网/金融统计与社融月度首发/2019-2025_金融统计与社融报告数值.csv` 和索引对应快照 |
| 共同日期及旧版本事实比对 | `thesis_v1/news_audit/common_day_readiness.csv` 与 `thesis_final/data/official_news_panel.csv` |

在原项目根目录，使用当时创建的虚拟环境运行。要重新拟合已有预测的规格，应在一个分离工作目录准备相同输入并清空目标预测目录的该规格结果。TabPFN在CPU上按批保存检查点，同一面板与模型配置下可从保存的批次继续。

```sh
PYTHON_EXPERIMENT=structural_baseline/.venv/bin/python
"$PYTHON_EXPERIMENT" structural_baseline/run_baseline.py
"$PYTHON_EXPERIMENT" thesis_final/build_news_panel.py
"$PYTHON_EXPERIMENT" thesis_revision/build_panel.py
"$PYTHON_EXPERIMENT" thesis_revision/build_text_features.py
"$PYTHON_EXPERIMENT" thesis_revision/run_core.py logit development k0 k1 k2 k3 lag
"$PYTHON_EXPERIMENT" thesis_revision/run_core.py gbdt development k3
"$PYTHON_EXPERIMENT" thesis_revision/run_core.py logit test k0 k1 k2 k3 lag
"$PYTHON_EXPERIMENT" thesis_revision/run_core.py gbdt test k0 k1 k2 k3 lag
"$PYTHON_EXPERIMENT" thesis_revision/run_core.py tabpfn test k3 --threads 4
"$PYTHON_EXPERIMENT" thesis_revision/fit_sensitivity.py logit raw_k2 center_k2 shared center level pca decay interaction semantic
"$PYTHON_EXPERIMENT" thesis_revision/fit_sensitivity.py gbdt center level pca decay interaction semantic
"$PYTHON_EXPERIMENT" thesis_revision/fit_sensitivity.py tabpfn pca_raw --threads 3
"$PYTHON_EXPERIMENT" thesis_revision/diagnostics.py
"$PYTHON_EXPERIMENT" thesis_revision/extra_diagnostics.py
"$PYTHON_EXPERIMENT" thesis_revision/make_tables.py
python_with_pillow=/path/to/python
"$python_with_pillow" thesis_revision/make_figures.py
```

## 审阅与规范核对

| 项目 | 所在位置 |
|---|---|
| 选题与方法 | 第1至4章说明应用背景、研究定位、发布时间、新闻归日、四组信息集与条件预测检验 |
| 实证与应用 | 第5至7章报告新增日历、功效、参数复核、概率分解、校准、阈值及经济解释 |
| 复旦排版 | 专业学位封面、指导小组扉页、目录、中英文摘要、插图和附表清单、A4正文、顺序编码引文及条件声明栏 |
| 三万字要求 | 正文第1至7章按汉字核计，页眉、页脚、目录、参考文献与附录在正文页之外 |
| 缺失的数据与作者填写项 | 更高频的利率成交时点仍待核验。语义复核采用仅以历史语料估计的TF–IDF和潜在语义坐标。导师姓名与职称、指导小组、提交日期和签名由作者按学籍与院系要求补齐 |

封面学号沿用郭星宇既有的学业文件记录<STUDENT_ID>，送审前请以学籍系统核定。稿件披露了人工智能辅助文献核验、程序、草拟和排版的范围。申请人须按当期规范独立核定证据、核心论证、创新贡献和人工智能使用声明。
