# NILE Judge 初步元评估：运行手册
 
目标（proposal defense 意见）：不取消人工验证。50 个输出由人工打分，同一批由 judge 打分，**报告两者的分歧率**。
judge 若可靠，再建立更大的人工标注集作为后续参照。
 
- 样本单位 = **单个输出**（一条意图 + 某个系统的 NILE 翻译）。
- 两个维度：**Fidelity、NoHallucination**，各 0/1/2 分 → 50 × 2 = 100 个人工分数。
- **NILE 语法已在前面的 evaluation layer 评过，人工和 judge 都不评语法。**
依赖：`numpy scipy`（必需），`tqdm`（可选），`openai` 或 `anthropic`（真实 judge 才需要）。
所有脚本放在同一目录（它们互相 import），请在该目录下运行。
 
## 文件
 
| 文件 | 作用 |
|---|---|
| `rubric_and_guidelines.md` | 人工标注指南：两个维度的 0/1/2 标准、盲标与重标协议 |
| `nile_criteria.py` | 评价标准、默认步骤、综合分导出规则 |
| `nile_common.py` | 后端（openai / anthropic / mock）、token 差异、槽位抽取 |
| `gen_eval_steps.py` | G-Eval 的 Auto-CoT：生成评估步骤 → 人工审校 → 冻结 |
| `nile_sample.py` | 从 test 集分层抽样 50 个输出，生成盲标注表 |
| `gen_judgment_nile.py` | 运行 judge（每个输出每个维度一次调用） |
| `analyze_agreement.py` | 分歧率（主结果）、κ/QWK、相关性、LLM 偏好审计、分歧明细 |
 
## 数据格式
 
- test 集 `test.jsonl`：`{"id","intent","gold","category"}`（字段名可用 `--*-field` 改）
- 每个系统的输出 `xxx.jsonl`：`{"id","output"}`（5 个系统：zero-shot / few-shot / ICL / CL / fine-tuned）。
  若输出文件里有语法检查结果字段，可用 `--syntax-field` 让抽样只取语法通过的输出（可选）。
## 流程
 
```bash
# 0. Pilot：validation 集约 10 条，仅用于调 prompt 与生成评估步骤，不计入结果
python gen_eval_steps.py --backend ollama --judge-model <OLLAMA模型名> --outdir steps   # 生成
#   → 人工审校 steps/fidelity.txt、steps/hallucination.txt
python gen_eval_steps.py --freeze steps                                          # 冻结（记录 sha256）
 
# 1. 正式抽样（test 集；排除 few-shot/ICL/CL 的示例池；给系统分组用于偏好审计）
python nile_sample.py --test data/test.jsonl \
    --system zero_shot=out/zs.jsonl --system few_shot=out/fs.jsonl --system icl=out/icl.jsonl \
    --system cl=out/cl.jsonl --system finetuned=out/ft.jsonl \
    --group zero_shot=prompted --group few_shot=prompted --group icl=prompted --group cl=prompted --group finetuned=finetuned \
    --n 50 --alloc "From/To Rules=10,From/To Endpoint=10,For Endpoint=8,For Group=7,For Service=7,For Traffic=8" \
    --exclude-ids pools/example_ids.txt --retest-n 20 --outdir eval/main
 
# 2. 人工标注 eval/main/annotation_sheet.csv 的 fidelity / no_hallucination 两列
#    → 另存为 annotation_sheet_filled.csv（标完之前不要跑 judge）
 
# 3. 跑 judge（agent 为主，LLM 为对照，可选）
python gen_judgment_nile.py --key eval/main/sample_key.jsonl --judge-type agent \
    --backend ollama --judge-model <OLLAMA模型名> --steps-dir steps --parallel 4
python gen_judgment_nile.py --key eval/main/sample_key.jsonl --judge-type llm \
    --backend ollama --judge-model <OLLAMA模型名> --steps-dir steps --parallel 4
 
# 4. 7 天后标 retest_sheet.csv → retest_sheet_filled.csv
 
# 5. 分析（第一个 --judge 视为主 judge）
python analyze_agreement.py --sheet eval/main/annotation_sheet_filled.csv --key eval/main/sample_key.jsonl \
    --judge J2_agent=eval/main/judgment_agent_<MODEL>.jsonl \
    --judge J1_llm=eval/main/judgment_llm_<MODEL>.jsonl \
    --retest eval/main/retest_sheet_filled.csv \
    --target-agreement <你预先设定的目标> --outdir eval/main/results
```
 
没有 API 时，可用 `--backend mock --judge-model mock-0.2` 验证流程（mock 只按 token 缺失率/多余率打分，不代表真实 judge）。
 
## 使用本地 Ollama 模型
 
`gen_judgment_nile.py` 和 `gen_eval_steps.py` 都支持 `--backend ollama`，只用标准库，不需要安装额外的包。
`--judge-model` 写成 `ollama list` 里显示的名字（例如 `llama3.1:8b`），要先 `ollama pull` 过。
 
```bash
ollama serve                     # 若 Ollama 已在后台运行则不需要
python gen_judgment_nile.py --key eval/main/sample_key.jsonl --judge-type agent \
    --backend ollama --judge-model llama3.1:8b --steps-dir steps
```
 
| 环境变量 | 默认 | 作用 |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | 服务地址，可写成 `host:port` |
| `OLLAMA_NUM_CTX` | `4096` | 上下文长度（Ollama 自带默认值较小，prompt 可能被截断） |
| `OLLAMA_TIMEOUT` | `600` | 单次请求超时（秒） |
 
采样固定为 `temperature=0`、`seed=0`。推理型模型输出的 `<think>…</think>` 会被自动去掉；`**Score:** 2`、纯数字等回复也能解析。
服务没启动或模型没拉取时，脚本会立刻中止并提示，已完成的结果保留，修复后重跑同一命令会续跑。
 
本地模型的几点提醒：
 
1. **小模型格式不稳。** 如果评分格式解析失败，脚本会让模型重答最多 3 次，仍失败的输出会被记为失败任务（终端有警告）。失败多就换更大的 instruct 模型。
2. **agent 可能退化成普通 LLM judge。** 工具调用靠 prompt 里的 JSON 约定，不是 Ollama 的原生工具调用，小模型常常不调用工具而直接打分。
   看报告里"平均工具调用次数"：如果接近 0，说明 agent 实际没有用工具，J2 与 J1 的比较就没有意义。
3. **记录可复现信息**：论文里写明模型名、`ollama show <模型>` 里的 digest/量化方式、Ollama 版本，以及 `temperature=0, seed=0, num_ctx`。
4. **自我偏好**：如果被评的翻译系统和 judge 是同一个模型或同一家族，偏好审计里要单独标出，必要时换一个不同家族的 judge 做对照。
## 报告怎么读
 
1. **主结果**：Fidelity 与 NoHallucination 各自的分歧率（带 Wilson 区间）、"任一维度不同"的输出占比，旁边是人工 test-retest 参照；
   其后是"是否值得扩大人工标注集"的判断辅助。`--target-agreement` 请在看到结果之前预先设定。
2. **各维度细节**：agreement（全部 / 仅人工判有缺陷）、κ、QWK、混淆矩阵、按类别与系统拆分。
3. **相关性**：样本级 Spearman / Pearson / Kendall τ-b（主看 Spearman）、系统级均分。
4. **LLM 偏好审计**：按系统组比较 judge 与人工均分。
5. **disagreements_<judge>.csv**：每条分歧的详情，建议逐条人工复核。
## 关于 S1 / S2
 
MT-bench 论文的 S1/S2（含/不含平局）针对 A/B 配对的胜负标签。本实验每个样本是单个输出，没有配对，所以不再计算 S1/S2。
对应的两个口径是：agreement（全部输出）与 agreement（仅人工判有缺陷的输出，用来避免大多数输出本来就满分造成的虚高）。
它们是类比，不是论文的原指标。如果以后想要配对形式，可以让同一条意图配 2 个系统输出（25 条意图 × 2 个输出，人工工作量同为 100 个分数），
但那需要重新设计抽样和分析，目前没有实现。
 
## 必须你自己完成的几件事
 
1. **评估步骤要人工审校后再冻结**；评价标准文字（`nile_criteria.py` 的 `CRITERIA`）要用 pilot 的真实样例打磨。
   G-Eval 的消融显示去掉任务介绍与评价标准比去掉 CoT 步骤掉得更多（0.479 vs 0.500，原文 Table 1）。
2. **agent 的工具太弱的话，它和 LLM judge 的差别会很小。** 去掉语法校验后，目前只剩 token 差异和槽位抽取两个工具。
   如果你有能把 NILE 解析成结构化槽位、或判断两个 NILE 是否语义等价的程序，接进 `Judge._tool` 会更有价值。
3. **人和 judge 看 gold 的条件一致**：`--hide-gold` ↔ `--no-gold`。
4. **系统分组**由你定义（哪些算"LLM 生成"、哪些不算），偏好审计依赖它。
## 已知限制
 
- 50 个输出时，区间很宽；本次只是初步评估。
- 人工只有一个人，没有人–人一致率，只有同一个人的 test-retest；κ 在样本小、分布不均衡时不稳定。
- 抽样按类别分层，系统在每个类别里的数量不一定均衡（总数均衡，各 10 个），类别×系统的细分格子样本很小。
- 没有用真实 API 测试过；合成数据只用于验证代码，数值不代表任何真实结论。
 