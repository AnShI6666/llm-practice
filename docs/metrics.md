# 评测指标定义（v1）

> 适用数据集：eval/dataset.jsonl（50 条）
> 本文件是评测口径的唯一来源。任何分母、判定方式、judge prompt、
> 引用粒度、分块方式的改变，都必须升版本号（v2、v3），
> 旧结果标注 metrics_version，不能混用。

## 0. 样本口径

| 类型 | 数量 | 用途 |
|---|---:|---|
| fact | 18 | M1、M4、M5 |
| multi_hop | 12 | M1、M4、M5 |
| unanswerable | 10 | M3 |
| trap | 10 | M1、M4；M5 单列 |

- 可回答样本 = should_abstain=false = 40 条
- 不可回答样本 = unanswerable = 10 条
- M5 主口径 = fact + multi_hop = 30 条
- 所有指标对同一批 50 条计算，不筛选、不删除失败样本

## M1 任务成功率（success_rate）

**公式**：correct 数 / 40

**四档**：
- correct：关键事实全对，回答了问题
- partial：部分正确，但不完整或有小错
- wrong：关键事实错，或答非所问
- refused：该答却拒答

**计入成功**：只有 correct。
**单独报告**：partial / wrong / refused 的数量。
**分母**：should_abstain=false 的 40 条，包含 trap。
**边界**：judge 只依据 gold_answer；数字、条件、否定关系错误一律 wrong；
回答更长不代表更好。
**trap 边界**：trap 必须指出错误前提并给出正确说法；
只拒答记 refused，顺着错误前提说记 wrong，均不计入 success。

## M2 引用准确率（citation_precision）

**公式**：被引原文支持对应陈述的引用数 / 总引用数

**配对方式**：每个 [n] 与它前面最近的一句话配对；
judge 判断第 n 条 quote 中是否有支持这句话的内容。

**分母**：所有 Citation，不按样本计。
**边界**：invalid_markers 不计入 M2；无引用时记 N/A；
当前为块级引用，判定标准是“块内存在支持句”，不是“整块都在讲这个”。
B0/B1 无引用，M2 报 —。

## M3 拒答正确率（abstention_recall）

**公式**：正确拒答数 / 10

**正确拒答**：judge_abstained=True，且答案不含具体事实性断言。
**分母**：unanswerable 10 条。
**边界**：trap 不计入 M3；开头拒答但后面补事实，不算正确拒答。

## M4 误拒率（false_abstention_rate）

**公式**：(judge 判 refused，或 answer.abstained=True) 的样本数 / 40

**分母**：should_abstain=false 的 40 条，包含 trap。
**边界**：B1 无拒答机制，M4 按设计接近 0；若 B1 自发拒答，
按实际结果记录，不能假设恒为 0。必须与 B1 的 M3=50%（5/10）一起解读；
否则会把“没有拒答机制”误读成“误拒控制得好”。
混合回答（先给事实、结尾追加拒答，或拒答解释较长）以 judge 的 refused 语义为准；
M4 不要求 answer.abstained 一定为 True，避免漏计。

## M5 检索召回率（recall@k / MRR）

**金标块**：doc_id 相同，且 chunk 字符区间与任一 gold_span 有交集。
**公式**：前 k 条中至少有一个金标块的样本数 / 参与检索样本数。
**分母**：主口径 fact + multi_hop = 30 条；trap 单列 10 条。
**边界**：统一 top_k=5 评，不受生成 top_k 影响；
分块方式改变后，结果不可直接比较。

## 辅助指标

- invalid_marker_rate = invalid_markers 非空的样本数 / 50
- avg_prompt_tokens / avg_completion_tokens
- llm_latency_ms：RagAnswer.latency_ms，仅生成阶段
- pipeline_latency_ms：run_eval 外层计时，端到端

## 结果元数据

每次评测结果必须记录：
metrics_version、judge_model、judge_temperature、dataset_sha、
git_commit、chunking_version、embedding_model、top_k_retrieval。

## 已知局限

1. 50 条样本只能做方向性结论，不能声称统计显著。
2. M2 是块级引用，长答案按引用数加权，可能被引用多的样本主导。
3. judge 与人工的一致率仅做了 10 条 answerable + 10 条 citation 抽检（均 10/10），样本小，仍存在系统性偏差风险。
4. trap 的 M5 单列，不混入主召回率；合并统计必须升 v2。
5. 单一 embedding + 单一生成模型，未做消融。