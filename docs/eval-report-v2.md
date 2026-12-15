# 第 9 周优化报告（metrics v1，检索指标已扩展）

> 口径：终版主表使用 `temperature=0.0` 的同一批 50 条样本结果。40 条可回答，10 条不可回答。

## 1. 上一版的问题

第 8 周报告（默认温度单次）的结果：

```text
B0 70% / B1 80% / B2 85%
```

B2 的 6 条非 correct 中，5 条是生成层问题：

```text
OVER_ABSTAIN 3 条
TRAP_NOT_CORRECTED 2 条
CROSS_CHUNK 1 条
```

所以第 9 周先动生成层，而不是继续换 retriever。

注意：v1 是旧温度设置下的单次结果；本轮统一 `temperature=0.0` 后 B0/B1 也发生变化，因此 v1→v2 的差值不能全部归因于代码改动。主要结论看 v2 同一温度下的内部对比。

## 2. 失败归因表

### 2.1 v1 的 B2（分母 6）

| id | type | judge | abstained | gold_rank | 归因 | 依据 |
|---|---|---|---:|---:|---|---|
| q025 | multi_hop | refused | true | 2 | OVER_ABSTAIN | 2 个金标块进 top8，回答仍拒答；未指出贵价水壶不能替代磨豆机/手法 |
| q026 | multi_hop | refused | true | 1 | OVER_ABSTAIN | 4 个金标块进 top8，回答仍拒答；未给咖啡因、午睡、固定起床等建议 |
| q030 | multi_hop | partial | false | 2 | CROSS_CHUNK | 4 个金标块进 top8，回答跨块，但漏“网卡不是主因”的明确纠正和排查顺序 |
| q034 | fact | refused | false | 1 | OVER_ABSTAIN | 金标块 rank #1 已进上下文，先答 18–20℃ 后又追加“未找到相关内容” |
| q046 | trap | refused | true | 2 | TRAP_NOT_CORRECTED | 金标块 rank #2 已进上下文，trap 被拒答；未指出“每天必须提交”是错误前提 |
| q048 | trap | refused | false | 2 | TRAP_NOT_CORRECTED | 金标块 rank #2 已进上下文，trap 被拒答；未指出“主体越小越高级”是错误前提 |

### 2.2 结论

```text
OVER_ABSTAIN：3/6 = 50%
TRAP_NOT_CORRECTED：2/6 = 33.3%
CROSS_CHUNK：1/6 = 16.7%
```

5/6 落在生成层，所以本轮先改 prompt，而不是继续换 retriever。

## 3. 本轮改了什么

1. `prompt v2`：增加错误前提判断、禁止“先答后拒”、加强 trap 纠正。
2. 预算参数：`run_eval.py` 支持 `--b2-top-k`、`--b2-budget-total`、`--b2-strategy`。
3. rerank：`RerankRetriever` 包装器，`recall_k=20`，`top_k` 与 `recall_k` 分离。
4. metrics：新增 `recall@1` / `recall@3`，保留 `recall@5` / MRR。
5. 生成温度：`build_llm()` 固定 `temperature=0.0`，减少单次波动。

三组公平性：B0/B1/B2 共用同一个 `LLMClient` 和同一个 `temperature=0.0`；B0 的 system prompt 要求“准确、简洁、不确定要说明、不要编造”，不是故意弱化的版本。

## 4. 检索层消融

| 组 | 检索策略 | R@1 | R@3 | R@5 | MRR | min_k | 平均检索延迟 | 其中 rerank |
|---|---|---:|---:|---:|---:|---|---:|---:|
| R0 | dense | 70.0% | 96.7% | 100% | 0.842 | 4 | 549 ms | — |
| R1 | BM25 | 53.3% | 70.0% | 73.3% | 0.619 | 不可达（8 条未命中） | 0.21 ms | — |
| R2 | dense + BM25 + RRF | 66.7% | 86.7% | 96.7% | 0.784 | 不可达（q037 未命中） | 592 ms | — |
| R3 | R2 + rerank | 80.0% | 100% | 100% | 0.900 | 2 | 1268 ms | 641 ms |

结论：

- rerank 把 q037 从 top5 外捞回，R@3/R@5 达到 100%，MRR 0.900。
- hybrid 本身没有超过 dense（R@5 96.7% vs 100%），这是负结果；R3 提升来自精排，不是混合召回本身。
- R3 的 min_k=2，意味着这批 30 条可回答样本上 top2 已覆盖全部金标块。

## 5. 生成层变化

`prompt v2` 在最终 B2 上的表现：

```text
trap：10/10 correct
q046/q048：两个陷阱都纠正
B2 最终：36/40 correct，90.0%
```

最终 B2 的 4 条非 correct 全是 multi_hop：

```text
q010 partial：漏 94Mbps 百兆链路判断
q022 partial：把“别同时改水温和研磨度”误写成“别同时改水温和粉水比”
q026 partial：缺咖啡因过晚、作息不规律等可能原因
q030 partial：漏路由器信道、Mesh 节点等排查要点
```

q028 的 M3 失败是规则误判：回答实际上以“资料中没有……”拒答，但 `abstained=false`，M3 没识别出来。这个口径偏保守，不是真的答了。

q021 曾在默认温度下被“纠错规则”误伤；本次 temp0 复跑 q021 为 correct。这个风险仍保留在局限里。

## 6. 端到端对比

> 数据目录：`data/eval_results/v2_temp0/`。`data/eval_results/v2/` 是默认温度下的探索结果，不用于本报告的终版主表。

### 6.1 终版主表（temperature=0.0）

| 指标 | B0 | B1 | B2 |
|---|---:|---:|---:|
| 成功率 | 65.0%（26/40） | 87.5%（35/40） | 90.0%（36/40） |
| 拒答正确率 M3 | 0% | 80% | 90% |
| 误拒率 M4 | 0% | 0% | 0% |
| avg prompt tokens | 49.84 | 567.28 | 1668.68 |
| avg completion tokens | 201.24 | 92.58 | 83.38 |
| avg latency | 1532.16 ms | 733.98 ms | 810.54 ms |
| citation_count | 0 | 0 | 102 |

按题型：

```text
B2：fact 18/18，multi_hop 8/12，trap 10/10
B1：fact 17/18，multi_hop 8/12，trap 10/10
B0：fact 12/18，multi_hop 4/12，trap 10/10
```

B2 相对 B1 只多对了 1 条 fact，整体 +2.5pt = 1 条题；不能宣称 B2 显著优于 B1。

### 6.2 v1 vs v2

```text
v1（默认温度单次）：B0 70.0% / B1 80.0% / B2 85.0%
v2（temp0 单次）：  B0 65.0% / B1 87.5% / B2 90.0%
```

B0 下降、B1 上升，说明单次 50 条样本波动很大；v1/v2 的差值不能全部归因于本轮改动。主要结论看 v2 同温度内部对比。

### 6.3 引用指标

本轮终版没有重跑 citation judge，`citation_precision` 为 null。上一轮 B2 的 91.3%（84/92）仅作参考，不作为本轮终版结论。

## 7. 成本-效果权衡

| 配置 | 成功率 | M3 | M4 | avg prompt | 相对 B2 token | avg latency |
|---|---:|---:|---:|---:|---:|---:|
| B2 top8/8000 | 90.0% | 90% | 0% | 1668.68 | — | 810.54 ms |
| D top8/2000 | 85.0% | 100% | 2.5% | 1504.92 | -9.8% | 879.66 ms |
| E top8/1600 | 87.5% | 100% | 0% | 1024.92 | -38.6% | 909.78 ms |
| B2R top3+rerank | 85.0% | 100% | 2.5% | 944.92 | -43.4% | 879.06 ms |

结论：

- B2 成功率最高（90.0%），默认保留 B2 8000。
- E 只比 B2 少 1 条题（87.5% vs 90.0%），但省 38.6% token，M3 100%，M4 0；作为效率备选保留，不能写成失败方案。
- D 被 E 支配：token 更多、成功率更低、M4 2.5%，淘汰。
- B2R 省 43.4% token，但成功率 85.0%、M4 2.5%，且延迟没有下降（879.06 ms vs 810.54 ms），淘汰。
- B2R 逐条损失：q029 被拒答，q040 变成 partial，q010/q022 仍为 partial；说明 top3 截断 multi-hop 证据，rerank 只能重排、不能补回。

## 8. 没做成的（负结果）

1. D：预算 2000 下 85.0%，M4 2.5%，被 E 支配。
2. E：87.5%，未达到 B2 的 90.0%，但只差 1 条题；成本收益明显。
3. B2R：top3+rerank 85.0%，低于 B2 和 E；rerank 延迟没有下降。
4. q021 的“纠错误伤”风险：默认温度下曾出现，temp0 本次未出现，但规则本身仍有风险。
5. q028：回答实质拒答，但 M3 规则未识别，说明 `abstained` 规则偏保守。

## 9. 局限

- 只有 50 条样本，40 条 answerable；5pt 大约只是 2 条题。
- 同一批样本上调参和选型，存在过拟合风险。
- 终版是 temp0 单次结果；默认温度下曾出现 B2 95% / 87.5% 的波动，说明单次 50 条结果不稳定，不能挑最高值。
- judge 是模型，不是人工真值；人工抽检只有 10 条，样本太小。
- M5 recall@5 是原始检索 top5，不是 rerank 后 top3；M2 引用准确率未在本轮终版重跑。
- 只试了一个 rerank 模型，不能推断其他 reranker 的效果。
