# 课题三｜BANKING77 离线参赛包

本目录可整体搬到另一台机器，含完整基础权重、训练后决策头、独立对照和公开演练证据。入口 `predict.py` 不读答案、训练 CSV、演练结果或基线。教师正式映射在 `teacher/`。

## PK 当天怎么跑

赛前在联网机器安装 Git LFS，克隆后执行 `git lfs pull`，再运行 `sha256sum -c SHA256SUMS` 确认不是指针文件。基础权重、分词器和训练好的决策头均随仓库发布；校验通过后可断网运行。先激活教师要求的 Python 3.13 环境。

```bash
python scripts/run_pk.py sample --device cpu       # 教师 10 条公开样例
python scripts/run_pk.py rehearsal --device cpu    # 公开 231 条规格演练
# 教师另发正式测试集后，复制到 pk/input/Test_Set.csv，然后：
python scripts/run_pk.py official --device cuda
```

没有 GPU 时按赛场约定改用 `--device cpu`。默认 batch_size=1；如教师更新映射文件，可传 `--mapping 路径`（映射结构必须与头部一致）。脚本不训练、不读取测试答案、不联网，校验通过后才发布 `pk/results/<模式>-<运行编号>/prediction.csv`、`prediction.csv.meta.json` 和溯源清单 `run.json`。正式输入与运行结果默认不随 Git 提交；**仓库没有教师正式 Test_Set**。已有参考结果在 `results/`，报告与答辩在 `docs/`。

## 底层接口（教师直接调用时使用）

进入本目录，激活 Python 3.13 环境（实测 3.13.18）。其他机器按教师验证环境部署 PyTorch 与 `requirements.txt`。`requirements-cpu.lock` 是实测 CPU 锁，不能代替 CUDA 配置。断网安装需预置对应平台的 wheelhouse；本包不含 PyTorch、CUDA 驱动或完整依赖轮子。

```bash
sha256sum -c SHA256SUMS
python predict.py --topic 3 --input teacher/topic3_sample_input.csv \
  --mapping teacher/topic3_banking77_two_level_mapping.json \
  --output my_sample.csv --batch_size 1 --device cpu
python check_pk.py --input teacher/topic3_sample_input.csv --output my_sample.csv \
  --mapping teacher/topic3_banking77_two_level_mapping.json
```

正式赛换成教师的 `id,text` 输入与指定设备；输出 CSV 为 `id,pred_label,confidence,latency_ms` 并带 `.meta.json`。仅在 CUDA 可用时传 `--device cuda`，本机仅实测 CPU。单条计时含分词、编码、打分与设备同步，不含加载，正式跑分优先 batch_size=1。`BANK_THREADS` 控制 CPU 编码线程，默认 5。若拿到官方脚本，按 `teacher/README.md` 验收。当前 `check_pk.py` 为本地复核，不是官方脚本。

## 复现（复制工程到新目录，不要覆盖已交付的证据）

```bash
export OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python features.py --cache ../feature_cache --device cpu
python baseline.py
python train.py --cache ../feature_cache
python evaluate.py --device cpu
python rehearse.py --device cpu
python cross_validate.py --cache ../feature_cache
```

更改数据、层选择、基础模型或截断设置后使用新的空缓存。若教师另发审核清单及固定划分，需要更新 `experiment.corpus()` 和输入并重训、重校准。正式推理不用缓存。调整后需重建校验清单。

## 决策与证据

指定快照 `1720e3e3357cfe1e281542e223f8273b0890ca34`，基础权重 SHA256 `9d628fd971b700382ac6f65920a86f149777b2e748e0c955fb3b19695aa8f204`，`laya==0.4.12`。冻结 Laya 编码器，训练**自定义**两级核决策头（不是原厂通用头微调）；8 选 1 后仅计算被选组的 7–11 项。输入上限 512 tokens；编码批大小 1 或 2，头用闭式正则最小二乘，记录初始/拟合 MSE 和正则目标。独立选模与温度校准。置信度是两级校准概率之积。

- `results/public_metrics.json`、`class_recall.csv`：公开完整测试的主辅指标、每类召回、配对差值区间。
- `results/public_paired.csv`、`public_errors.csv`：逐样本对照与两级错误类型。
- `results/split.json`、`training.json`、`baseline_train.json`：原始行索引、参数选择、损失和温度。
- `results/sample_prediction.csv`、对应元数据、`sample_check.json`：重新加载训练成品后跑教师十条示例。
- `model/head.npz` 和 `model/baseline.joblib`：参赛头与对照模型分开。仅加载可信来源的 joblib 文件。

教师正式映射已使用；正式 231 条 Test_Set、审核训练清单/固定划分和官方评分脚本未在当前材料中找到。不要把公开演练成绩称为正式名次。课程报告末尾须补真实组员及贡献。

**版本与证据边界：** 纯语义首版没有超基线，保留记录在 `results/v1/`。最终头使用三层冻结语义表示与同一次分词的词元和二元组特征，拟合集内估计权重，不调用基线。公开测试是改进后的复测；补充证据见 `results/oof_metrics.json`（原拟合集内的三折折外对照）和 `results/rehearsal231_metrics.json`（公开集抽取每类三条，仅模拟正式规格）。最终公开测试与 231 条演练均在系统隔离网络的环境下运行。

## 来源

BANKING77：Iñigo Casanueva 等，*Efficient Intent Detection with Dual Sentence Encoders* (2020)，PolyAI-LDN/task-specific-datasets 版本 `57ec275d8078af65b7731c2a98be812d844a6d6b`，CC BY 4.0。三份公开源文件未改动；筛除与分层只改训练索引。见 `data/UPSTREAM-README.md` 和 `data/UPSTREAM-LICENSE`。Laya 模型来源 convaiinnovations/laya-multilingual，随附原始模型卡。教师材料来自“发给学生的测试数据示例_6课题/课题3_银行客服意图分类”，仅作课程用途。
