# PK 输出

每次成功运行后，脚本打印结果目录 `pk/results/<模式>-<UTC时间>-<随机后缀>/`，历史运行不覆盖。提交 `prediction.csv` 和 `prediction.csv.meta.json`；`run.json` 仅做本地溯源，记录输入、映射和输出的 SHA-256，以及本地格式检查状态。失败时不生成可提交目录。

`official` 为正式运行，`sample` 与 `rehearsal` 均不可冒充正式成绩。新运行默认不入库；既有公开演练的逐条结果可在仓库根目录 `results/` 查看。
