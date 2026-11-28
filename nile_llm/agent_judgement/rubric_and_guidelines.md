# NILE 翻译质量：人工标注指南（rubric-v3）

版本：rubric-v3（冻结后不得修改；若修改，必须重新标注并重跑 judge）

> 示例是**示意性**的 NILE 风格写法，不一定符合你的真实语法。
> 请用 pilot（validation 上约 10 条）里的真实样例替换"示例"部分，再冻结。

## 0. 这次实验的定位（来自 proposal defense 的意见）

- **不取消人工验证**：50 个输出由你人工打分，**同一批 50 个**再由 judge 打分，报告两者**有多少分歧**。
- 每个输出打**两个分**：Fidelity（0–2）与 NoHallucination（0–2）→ 50 × 2 = **100 个人工分数**。
- **NILE 语法（Syntax）已在前面的 evaluation layer 评过分，这里人工和 judge 都不评语法。**
- 若 judge 被证明可靠，再建立**更大的人工标注集**，并以它作为后续实验的统一参照。本次 50 个只是初步评估，不声称 judge 已充分验证。

## 1. 评分对象与输入

每个样本是**一个输出**：`intent`（自然语言意图）、`gold`（参考 NILE）、`output`（某个系统的翻译，不显示系统名）。
人和 judge 看到的信息必须一致（都给 gold，或都不给）。

## 2. 两个维度

两个维度互不重复：Fidelity 只管"缺了什么/错了什么"，NoHallucination 只管"多了什么"。

### 槽位

- **核心槽位**：操作类型（allow / block / limit / set 等）、方向（from / to）、主要对象（endpoint / group / service / traffic）。
- **次要槽位**：附加条件（时间窗、带宽数值、次要过滤条件）、可选修饰子句、意图名称。

### Fidelity（0–2）：意图要求的内容是否都正确出现

| 分数 | 条件 |
|---|---|
| 2 | 核心与次要槽位全部正确表达 |
| 1 | 核心槽位全对，**恰好一个**次要槽位缺失或错误 |
| 0 | 任一核心槽位错误或缺失，或次要槽位缺失/错误 ≥ 2 个 |

### NoHallucination（0–2）：有没有意图没有的多余内容

| 分数 | 条件 |
|---|---|
| 2 | 没有任何多余内容 |
| 1 | **恰好一个**多余的次要槽位（意图里没有的条件或修饰） |
| 0 | 多余的核心实体或操作，或多余的次要槽位 ≥ 2 个 |

### 什么**不算**缺陷

空白、换行、大小写、引号风格、可交换子句的先后顺序、语义等价的同义写法、意图名称不同（除非意图本身指定了名字），
以及**语法问题**（语法在前一层已评）。gold 是语义参照，不是唯一正确答案。
判断不了等价性时，按**更严格**的一档给分，并写进 `notes`。

### 示例（示意性，请替换）

意图："Block traffic from the guest group to the database service"

| 输出 | Fidelity | NoHallucination | 理由 |
|---|---|---|---|
| 与 gold 语义等价，仅引号风格不同 | 2 | 2 | 无缺陷 |
| 方向写反（from/to 互换） | 0 | 0 或 2 | 核心槽位错；若没有多出意图以外的内容，NoHallucination 仍可为 2 |
| 对象和操作正确，漏了意图要求的时间窗 | 1 | 2 | 一个次要槽位缺失 |
| 对象和操作正确，多写了意图没有的带宽限制 | 2 | 1 | 一个多余的次要槽位 |
| 漏了时间窗，并多写了带宽限制 | 1 | 1 | 一处遗漏，一处多余 |

> 方向写反这类错误，如果输出里出现了意图没有的实体（例如写成了另一个组），NoHallucination 也应相应扣分。

## 3. 综合分（仅用于报告）

报告里另给一个综合分：Fidelity + NoHallucination 之和为 4 → 2，为 3 → 1，其余 → 0。
它由两个维度自动导出，**你不需要单独标**。主指标是逐维度的人机分歧率。

## 4. 标注协议

### 4.1 盲标

- 只看 `intent`、`gold`、`output`；**不看系统名**，**不看任何 judge 输出**。
- `sample_key.jsonl` 含系统名，标注期间不要打开。
- 标注表行序已打乱，按表中顺序标。

### 4.2 操作步骤

1. 每个输出填两个分：`fidelity` 与 `no_hallucination`（0/1/2）。
2. 同一个输出先标 Fidelity，再标 NoHallucination；两个维度各看一遍输出，不要互相迁就。
3. 不确定的行在 `notes` 写原因。
4. 一次最多标 25 行，休息后再继续。
5. 标完保存为 `annotation_sheet_filled.csv`。

### 4.3 重标（test-retest）

间隔至少 7 天后标 `retest_sheet.csv`（约 20 行，行序已重新打乱），重标前不要回看第一次的结果。
重标的分歧率用作"单人标注者内部一致性"，是 judge 分歧率的参照。

### 4.4 流程纪律（防止结果虚高）

| 阶段 | 数据 | 用途 |
|---|---|---|
| Pilot | validation 约 10 条 | 调 judge prompt、完善标准、**生成并审校评估步骤**（`gen_eval_steps.py`）。**不计入结果** |
| 冻结 | — | 冻结评价标准与评估步骤（`gen_eval_steps.py --freeze`），记录版本与日期 |
| 正式 | test 抽样 50 个输出 | **先人工标注，后跑 judge** |
| 报告 | 正式 50 个输出 | 所有数字只来自这一批 |

正式数据一旦跑过 judge，就不能再据此修改 prompt 或步骤；若修改，必须换新样本。

## 5. 疑难情形

| 情形 | 约定 |
|---|---|
| 无法判断等价性 | 按更严格一档，notes 记录 |
| 输出包含多条意图 | 逐条对照；任一条核心槽位错误 → Fidelity 0 |
| 意图本身有歧义，gold 只是其中一种读法 | 输出符合任一合理读法 → 视作正确，notes 记录 |
| 输出带解释文字或代码块标记 | 仅评 NILE 主体；notes 记录 |
| 输出为空或与意图完全无关 | Fidelity 0；NoHallucination 按有无多余内容判，空输出为 2 |

## 6. 论文中应如何描述

- "Single human annotator (the author), blind to system identity and to judge outputs."
- "Syntax was scored in a separate evaluation layer; the judge scores only Fidelity and NoHallucination."
- "Fifty outputs were scored by hand and the same fifty by the judge; we report the disagreement rate." （对应答辩建议）
- 报告 test-retest 一致率，并明确没有人–人一致率。
- 偏好审计（LLM 文本偏好）是 preliminary 分析：单人标注无法区分 judge 偏好与标注噪声。
