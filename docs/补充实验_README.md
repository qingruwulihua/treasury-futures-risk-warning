# 国债论文补充实验

扩展实验使用原合并稿的共同面板和沪深 300 日行情。结果包含 3 组方向消融、9 组高振幅预测、波动状态对照和高振幅预警。预测文件记录各批次的训练和预测日期，高振幅预测文件同时记录适用阈值。

在原项目的 thesis_merged 目录内执行以下命令。原项目的授权行情、模型权重、数据和主实验结果用于复算。

    ../structural_baseline/.venv/bin/python -B run_extensions.py logit
    ../structural_baseline/.venv/bin/python -B run_extensions.py gbdt
    ../structural_baseline/.venv/bin/python -B run_extensions.py tabpfn
    ../structural_baseline/.venv/bin/python -B summarize_extensions.py
    ../structural_baseline/.venv/bin/python -B make_manuscript_tables.py --extensions-only

逐日预测与配对汇总位于 results/extensions。论文表格位于 manuscript/tables，正文数值宏位于 manuscript/extension_values.tex。分组比较与预警诊断沿完整交易日历使用 20 日移动区块配对重抽 5,000 次。
