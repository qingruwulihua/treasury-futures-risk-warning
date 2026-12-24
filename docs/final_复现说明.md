# 盘前宏观新闻条件下国债信息的预测增量

本包包含论文排版源稿、滚动预测与评分程序、逐日预测、官方新闻证据账本、样本筛选记录和两阶段实验的冻结方案。论文PDF单独提供，纸质本按复旦2026年6月规范制作。

## 复算路径

| 目的 | 文件与方法 |
|---|---|
| 审阅论文 | `thesis_final/manuscript/thesis.tex` 含封面字段和全部章节。使用 XeLaTeX 排版，依赖 Times New Roman、宋体和黑体。图与表均已生成，可以直接编译 |
| 核对留出日与概率 | `structural_baseline/test_*_predictions.csv` 与 `thesis_final/results/test_*_*.csv`。逐行保存日期、实现标签、训练首末日期、历史频率和各信息组概率 |
| 复算评分 | 每日 Brier 为 `(up - p_组别)^2`。分别用 `A0 − A1`、`B0 − B1` 的日损失均值计算盘前与开盘后国债增量。前一项减后一项得到前后差。滞后规格沿用同模型 `k3` 的 `A0` 与 `B0` |
| 对照汇总指标 | `thesis_final/results/metrics.json` 含概率评分、区块区间、开盘幅度分组、新闻层差和校准。 `paired_effects.csv` 提供可直接筛选的配对差与区间 |
| 审核新闻出处 | `thesis_final/data/news_evidence_ledger.csv` 为官方公告和宏观数据事件证据。每行给出公开时间、实际预测归日、期次、实际值与前值、链接和原始口径 |
| 检查媒体可用性 | `thesis_v1/news_audit/common_day_readiness.csv` 记录窗口是否保留，`publication_time_audit.csv` 是抽样时点核验。媒体标题补充模型另按自然日结束后可用 |
| 复盘锁定方案 | `thesis_v1/structural_protocol.md` 与 `thesis_final/protocol.json` 记录样本、模型参数、输入校验值和区块抽样规则 |

学校订阅的股指、国债和新闻档案原始导出由有授权的研究者在本地使用。此前保存在项目中的国债原始字段是 `Trddt`、`Cvtype`、`Yeartomatu`、`Yield`，股指字段为 `Indexcd`、`Trddt`、`Opnindex`、`Hiindex`、`Loindex`、`Clsindex`。逐日预测文件保留分数复算所需的二元实现标签与模型概率。复现源稿中的排序和输入路径以原项目目录为基准。

## 在原项目目录重新构造与拟合

使用 Python 3.12。实际运行的软件包为 NumPy 1.26.4、SciPy 1.15.3、scikit-learn 1.6.1、PyTorch 2.5.1、TabPFN 2.0.9。图形由 ReportLab 生成。TabPFN-v2分类权重置于 `structural_baseline/model_weights/tabpfn-v2-classifier.ckpt`，SHA-256 应为 `f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f`。请在准备授权资料的研究环境中安装与权重许可对应的原版程序及模型。CPU执行耗时较长，程序每跑完一批日期保存一次检查点。

下列命令以本地项目的 Python 虚拟环境和公开网页缓存为例。若已经有相符的冻结面板和逐日结果，可以直接进入评分。新闻拟合在正式留出开始时核验输入校验值。复算时比较相应文件校验值与冻结方案。

```sh
structural_baseline/.venv/bin/python structural_baseline/run_baseline.py
structural_baseline/.venv/bin/python structural_baseline/run_structural_models.py logit test
structural_baseline/.venv/bin/python structural_baseline/run_structural_models.py gbdt test
structural_baseline/.venv/bin/python structural_baseline/run_structural_models.py tabpfn test --resume
structural_baseline/.venv/bin/python thesis_v1/score_structural.py logit gbdt tabpfn

structural_baseline/.venv/bin/python thesis_final/build_news_panel.py
structural_baseline/.venv/bin/python thesis_final/build_media_controls.py
structural_baseline/.venv/bin/python thesis_final/fit_news_models.py logit development k0 k1 k2 k3 lag without_rare media
structural_baseline/.venv/bin/python thesis_final/fit_news_models.py gbdt development k0 k3
structural_baseline/.venv/bin/python thesis_final/fit_news_models.py logit test k0 k1 k2 k3 lag without_rare media
structural_baseline/.venv/bin/python thesis_final/fit_news_models.py gbdt test k0 k1 k2 k3 lag without_rare media
structural_baseline/.venv/bin/python thesis_final/fit_news_models.py tabpfn test k3 k0 k2 k1 lag --threads 4
structural_baseline/.venv/bin/python thesis_final/analyze_results.py

python3 thesis_final/make_thesis_tables.py
python3 thesis_final/make_thesis_figures.py
cd thesis_final/manuscript
latexmk -xelatex -halt-on-error -interaction=nonstopmode thesis.tex
```

结构化脚本完整运行后写出统一日表。官方新闻构造使用 `thesis_v1/official_release_ledger.csv` 及其中指向的国家统计局网页缓存、人民银行目录的 `文件索引.csv` 与快照、新闻共同日期表及国债原始曲线。媒体构造还使用年分档的新闻基本信息本地文件。公开来源和文件的关系见两个证据账本及脚本中的读取字段。根据原始网页重建时，应保留已核验的时点版本，网页当前值可能包含其后更新。

## 送审字段

源稿使用郭星宇、学号<STUDENT_ID>、应用统计与上海数学与交叉学科研究院。学号来自已存的个人作业文件，请以学籍系统核对。封面主导师姓名、职称、提交日期及扉页指导小组成员由作者按学籍信息填写。封三的作者签名、导师签名和日期使用规范对应栏。源稿后记披露生成式工具参与内容草拟和程序实现的范围。送审前，申请人据原始证据和复算结果独立完成核心论证、核定创新贡献，并按适用的学校要求完善人工智能使用声明。
