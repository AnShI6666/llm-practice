# 第 9 周检索优化报告（v2）

## 1. 实验设置
- 数据集：eval/dataset.jsonl，30 条可回答样本（fact 18 / multi_hop 12）
- 评测指标：Recall@1 / Recall@3 / Recall@5 / MRR
- rerank：智谱 rerank API，recall_k=20，top_k=5

## 2. Day3：R2 vs R3

| 组 | R@1 | R@3 | R@5 | MRR | rerank 平均延迟 |
|---|---:|---:|---:|---:|------------:|
| R2 Hybrid | 66.7% | 86.7% | 96.7% | 0.784 |           — |
| R3 Hybrid + rerank | 80.0% | 100% | 100% | 0.900 | 779ms/query |

## 3. 结论
- rerank 把 q037 从 top5 外捞回，R@3/R@5 达到 100%，MRR 达到 0.90。
- R2 的 hybrid 本身没有超过 dense（R@5 96.7% vs 100%），这是负结果；
  R3 的提升来自精排，不是混合召回本身。
- 超参在同一批 30 条可回答样本上选定，存在过拟合风险，结论为方向性。