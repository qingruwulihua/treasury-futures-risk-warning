# 正式研究计划

**盘前宏观新闻条件下国债信息的预测增量——基于沪深300日内上涨概率的样本外检验**

2026年11月12日修订。主问题是，在盘前新闻逐步提取到事件事实及文本因子、且当日开盘价已知后，国债信息还能降低多少沪深300日内上涨概率的样本外预测误差。

## 本轮修订

- 正文加入财经媒体、官方机构和券商三类候选材料。训练期聚类发现主题，测试前固定主题名称和映射。结构化事件保留可核实的动作、数值和原句，五类文本因子在对齐后的事件上生成。
- 新闻主比较在同一批原文和交易日上依次使用主题、主题加事件事实、再加五类因子。另按同一提取规则扩大来源，补充比较单列低频事件及印证、更新预期的样本。
- 新闻基准逐套接入四格。最丰富基准下开盘后有无国债的Brier损失差是主检验，原结构化预测用作对照。2025年下半年拟作数据与流程试跑，正式新闻样本和可入模因子按档案及历史时点核验结果在测试前确定。
- 修改前的源文件、PDF及说明见 `归档/2026-11-12_纳入盘前新闻前/`。

## 文件

- `main.tex`：LaTeX主文件；正文、表格、公式与参考文献均包含其中，不依赖外部图片或BibTeX文件。
- `fonts/`：项目中文TrueType字体及来源说明，供内置编译器和PDF预览直接使用。移动或分享源文件时需保留此目录。
- `output/pdf/研究计划_开盘信息与国债预测增量_正式版.pdf`：编译后的正式阅读版。
- `build/`：编译日志与中间文件。
- `tmp/pdfs/`：用于检查分页、公式与表格的渲染图。

## 编译

使用安装了ctex、Fandol字体与本文件所用常见宏包的XeLaTeX，通过latexmk自动稳定引文和交叉引用：

```sh
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build main.tex
cp build/main.pdf output/pdf/研究计划_开盘信息与国债预测增量_正式版.pdf
```

英文采用TeX自带的TeX Gyre Termes与TeX Gyre Cursor，按字体文件名直接加载；中文采用项目`fonts/`中的Fandol派生TrueType字体，保留完整字符覆盖、字宽及宋体与黑体等样式，避免预览器依赖外部CID字符映射。无需安装系统字体，支持编辑器内置Tectonic编译。

## 内容范围

TabPFN-v2在共同新闻样本的所有层次运行四格。L2 Logit和GBDT复核同一共同样本上的无新闻及最丰富新闻基准，结构化历史对照使用三个模型的四格。开盘幅度分组、预期分组与国债时点复核以TabPFN为对象。

GBDT采用scikit-learn的`GradientBoostingClassifier`。四格采用下列固定配置，其余参数使用实际安装版本的默认值并记录版本。

```python
GradientBoostingClassifier(
    loss="log_loss", n_estimators=100, learning_rate=0.05,
    max_depth=2, min_samples_leaf=30, subsample=1.0,
    max_features=None, random_state=20261102,
    n_iter_no_change=None, warm_start=False,
)
```

国债增量和相对改善在同一模型、同一新闻基准及同一信息时点内计算。相对改善以无国债格的Brier损失为分母。最丰富新闻基准下TabPFN的三项主要比较采用Bonferroni调整，其他比较使用共同日期和区块抽样报告点估计及补充区间。

每次窗口更新时GBDT重新训练树，Logit重新估计系数，TabPFN更新历史样本。任何一格训练或预测失败均保留日期，改用预测日前250个有效日的上涨频率，并记录原因及次数。

GBDT方法见正文Friedman (2001)，参数见[scikit-learn官方文档](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html)。前版三模型审阅记录见“三模型精简RP_审阅与修改说明.md”。

研究处于方案阶段。正式新闻样本的档案覆盖、历史可得时点、抽取质量和估计精度仍需核实。
