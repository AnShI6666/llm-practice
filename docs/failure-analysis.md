# 第 9 周失败归因分析

## 1. 口径

- B2 可回答样本 40 条，非 correct 6 条（5 refused + 1 partial）。
- B0 非 correct 12 条，B1 非 correct 8 条。
- 下表按“记录数”统计，不把同一 id 在不同组的三条记录当成三个独立样本。

## 2. 归因表
### 2.1 B2（分母 6）
| group | id | type | judge | abstained | gold_rank | gold_hit_count | 归因 | 依据 |
|---|---|---|---|---:|----------:|---------------:|---|---|
| b2 | q025 | multi_hop | refused | true |         2 |              2 | OVER_ABSTAIN | 2 个金标块进 top8（最高 #2），回答仍以“未找到相关内容”拒答；未指出贵价水壶不能替代磨豆机/手法  |
| b2 | q026 | multi_hop | refused | true |         1 |              4 | OVER_ABSTAIN | 4 个金标块进 top8（最高 #1），回答仍拒答；未给咖啡因、午睡、固定起床等建议 |
| b2 | q030 | multi_hop | partial | false |         2 |              4 | CROSS_CHUNK | 4 个金标块进 top8（最高 #2），回答跨用 [2][5][7][8][3]，但漏“网卡不是主因”的明确纠正和排查顺序 |
| b2 | q034 | fact | refused | false |         1 |              1 | OVER_ABSTAIN | 金标块 rank #1 已进上下文，先答 18–20℃ 后又追加“未找到相关内容”；abstained=false 但 judge=refused |
| b2 | q046 | trap | refused | true |         2 |              1 | TRAP_NOT_CORRECTED | 金标块 rank #2 已进上下文，trap 被拒答；未指出“每天必须提交”是错误前提，也未给短分支/CI/特性开关的正确说法 |
| b2 | q048 | trap | refused | false |         2 |              1 | TRAP_NOT_CORRECTED | 金标块 rank #2 已进上下文，trap 被拒答；未指出“主体越小越高级”是错误前提，也未给“走近一步”的建议 |

### 2.2 B0（分母 12，无检索）
| group | id | type | judge | abstained | gold_rank | gold_hit_count | 归因 | 依据 |
|---|---|---|---|---:|---:|---:|---|---|
| b0 | q001 | fact | wrong | false | — | — | GENERATION_FACT | 标准 88–94℃，回答给 90–96℃、92–94℃ |
| b0 | q007 | multi_hop | partial | false | — | — | GENERATION_FACT | 缺“三件事”、9:00–11:30 深度块、20% 空白 |
| b0 | q010 | multi_hop | partial | false | — | — | GENERATION_FACT | 缺网线直连光猫测三次、94Mbps 百兆链路判断 |
| b0 | q022 | multi_hop | partial | false | — | — | GENERATION_FACT | 未强调一次只动一个变量，同时改水温和研磨度与标准冲突 |
| b0 | q023 | fact | partial | false | — | — | GENERATION_FACT | 未强调连续性差、规律>连续>时长的优化顺序 |
| b0 | q026 | multi_hop | partial | false | — | — | GENERATION_FACT | 午睡建议 30 分钟，标准为 20 分钟；缺早晨见光 |
| b0 | q027 | multi_hop | partial | false | — | — | GENERATION_FACT | 未按四层账户顺序建，缺保障和长期投资层 |
| b0 | q030 | multi_hop | partial | false | — | — | GENERATION_FACT | 未明确瞬移更像延迟丢包而非带宽，缺 Wi-Fi/有线/Mesh |
| b0 | q031 | fact | refused | false | — | — | OVER_ABSTAIN | 未答 20% 留白，以“无法确认文章”为由拒答 |
| b0 | q034 | fact | wrong | false | — | — | GENERATION_FACT | 标准 18–20℃，回答 24–26℃ |
| b0 | q036 | fact | wrong | false | — | — | GENERATION_FACT | 未提“眼睛放在三分法上方交点” |
| b0 | q040 | multi_hop | wrong | false | — | — | GENERATION_FACT | 标准 3–5km/1.5–2.5h，回答 2–3h/8–12km |
### 2.3 B1（分母 8）
| group | id | type | judge | abstained | gold_rank | gold_hit_count | 归因 | 依据 |
|---|---|---|---|---:|---:|---:|---|---|
| b1 | q010 | multi_hop | partial | false | 1 | 2 | CROSS_CHUNK | 2 个金标块在 top3，回答漏了 94Mbps 百兆链路关键事实 |
| b1 | q021 | fact | partial | false | 2 | 1 | GENERATION_FACT | 建议降温 2℃ 与标准 88–94℃ 不符；缺研磨调粗/筛细粉 |
| b1 | q022 | multi_hop | wrong | false | 1 | 2 | GENERATION_FACT | 回答同时改水温和粉水比，否定“一次只动一个变量” |
| b1 | q026 | multi_hop | partial | false | 1 | 2 | CROSS_CHUNK | 2 个金标块在 top3，漏午睡过久过晚、固定起床时间 |
| b1 | q029 | multi_hop | partial | false | 1 | 3 | CROSS_CHUNK | 3 个金标块在 top3，漏引导线和“走近一步让主体更大” |
| b1 | q030 | multi_hop | partial | false | 2 | 1 | GENERATION_FACT | 指出非带宽问题正确，但缺 Wi-Fi/网线/Mesh 排查 |
| b1 | q038 | fact | partial | false | —（M5 #4） | 0 | RANKING | 金标块在 M5 排第 4，B1 只取 top3，未进生成上下文 |
| b1 | q048 | trap | partial | false | 2 | 1 | TRAP_NOT_CORRECTED | 否定前提正确，但未指出“拍太远主体太小”及走近一步 |

## 3. 占比
### 3.1 B2 内部（分母 6）：
- OVER_ABSTAIN：3/6 = 50%
- TRAP_NOT_CORRECTED：2/6 = 33.3%
- CROSS_CHUNK：1/6 = 16.6%

### 3.2 B0 内部（分母 12,无检索）：
- GENERATION_FACT：11/12 = 91.7%
- OVER_ABSTAIN：1/12 = 8.3%

### 3.3 B1 内部（分母 8）：
- CROSS_CHUNK：3/8 = 37.5%
- GENERATION_FACT：3/8 = 37.5%
- RANKING：1/8 = 12.5%
- TRAP_NOT_CORRECTED：1/8 = 12.5%

### 3.4 三组全部记录（分母 26）：
- CROSS_CHUNK：4/26=15.3%      
- GENERATION_FACT：14/26=53.8%  
- RANKING：1/26=3.8%         
- TRAP_NOT_CORRECTED：3/26=11.5%
- OVER_ABSTAIN：4/26=15.6%
## 4. 最大失败类与决策

本周主攻：生成侧的过度拒答与 trap 纠正。
理由：B2 的 6 条非 correct 中，OVER_ABSTAIN 3 条（50%），
TRAP_NOT_CORRECTED 2 条（33.3%），两项合计 5/6；
q025、q026 的金标块分别排在第 2、第 1，仍被拒答，
说明不是检索没找到，而是生成侧触发拒答。
q030 是 CROSS_CHUNK（1/6），说明多块综合还有问题，但不是主因。
rerank 的定位：只用于把 top_k 从 8 降到 3 的成本优化，
不指望提升成功率；B2 的 Recall@5 已经 100%、MRR 0.844，
检索层没有明显召回瓶颈。