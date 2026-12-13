# 课题三：银行客服请求意图分类（BANKING77） —— 测试数据示例说明

## 1. 本目录文件清单
- `topic3_sample_input.csv`：**正式测试输入样式示例**（10 条英文客服问句；正式 PK 时教师下发同格式文件，共 **231 条**，精确覆盖全部 77 类 × 每类 3 条）
- `topic3_banking77_two_level_mapping.json` & `.csv`：**教师正式两级意图映射表**（第一级 8 个大类，每大类下 7–11 个二级意图，每次判断均 ≤ 20 选项，共 77 类不重不漏）
- `topic3_sample_output.csv` + `topic3_sample_output.csv.meta.json`：**你的程序必须生成的标准输出示例**
- `topic3_sample_answer.csv`：对应参考标准答案（仅用于本示例赛前自测）

## 2. 输入与输出格式预览

**教师测试输入（`topic3_sample_input.csv`，UTF-8 CSV，固定 2 列：`id,text`）**：
```csv
id,text
SAMPLE3_01,"My new plastic debit card just arrived in the post today—where in the app do I enable it for payments?"
SAMPLE3_04,"The hotel emailed confirmation that my deposit was refunded nine days ago, yet the credit still hasn't appeared on my balance."
```

**程序批量输出（`topic3_sample_output.csv`，固定列：`id,pred_label,confidence,latency_ms`）**：
```csv
id,pred_label,confidence,latency_ms
SAMPLE3_01,activate_my_card,0.9350,33.40
SAMPLE3_04,Refund_not_showing_up,0.8540,35.00
SAMPLE3_05,reverted_card_payment?,0.8180,35.60
```
> **重要细节**：
> - `pred_label` 须与 `topic3_banking77_two_level_mapping.json` 中官方 77 类英文名完全一致（注意 `Refund_not_showing_up` 的大写首字母与 `reverted_card_payment?` 末尾问号！）；
> - `confidence` 推荐为两级联合校准概率 $P(\text{Level1}) \times P(\text{Level2}\mid\text{Level1})$，范围 `[0.0, 1.0]`。

## 3. 统一命令行与赛前自检命令（在示例包根目录运行）
```bash
# 1. 统一调用格式示例
python3 predict.py --topic 3 \
    --input 课题3_银行客服意图分类/topic3_sample_input.csv \
    --mapping 课题3_银行客服意图分类/topic3_banking77_two_level_mapping.json \
    --output my_t3_out.csv --batch_size 1 --device cuda

# 2. 一键校验输出格式与 77 类标签合法性
python3 评测脚本与代码模板/eval_classification_pk.py --topic 3 --check-only \
    --input 课题3_银行客服意图分类/topic3_sample_input.csv \
    --mapping 课题3_银行客服意图分类/topic3_banking77_two_level_mapping.json \
    --submissions my_team=my_t3_out.csv

# 3. 用示例答案本地试算 Macro-F1 / 一级路由准确率 / ECE-15
python3 评测脚本与代码模板/eval_classification_pk.py --topic 3 \
    --answer 课题3_银行客服意图分类/topic3_sample_answer.csv \
    --mapping 课题3_银行客服意图分类/topic3_banking77_two_level_mapping.json \
    --submissions my_team=my_t3_out.csv
```
