# 架构与扩容分析

> 方案：第 9 周冻结的 B2（dense top8 + prompt v2 + 8000 token 预算）。
> B2 终版成功率 90.0%，平均延迟 810.54 ms。以下耗时来自单 worker、temperature=0 的离线评测，不是压测数据。

## 1. 架构图

```mermaid
flowchart LR
    subgraph ACCESS[接入层]
        CLI["scripts/ask.py CLI"]
        UI["Streamlit UI :8501"]
        HTTP["curl / 其他 HTTP 客户端"]
    end

    subgraph SERVICE[服务层]
        API["FastAPI :8000<br/>GET /health · POST /ask · POST /index<br/>离线 B2 端到端 810.54 ms"]
    end

    subgraph ORCH[编排层]
        RAG["RAGPipeline<br/>检索 → 预算裁剪 → 生成 → trace"]
        RET["Retriever<br/>query embedding + FAISS<br/>离线检索 549 ms"]
        CTX["ContextBudget<br/>trim_by_budget 8000"]
        GEN["Generator<br/>prompt v2 + citation parse<br/>1 次 chat HTTP"]
    end

    subgraph STORE[存储层]
        IDX["FAISS IndexFlatIP<br/>data/index/faiss.faiss + faiss.pkl<br/>样例 40 块 / 评测 81 块，1024 维"]
        DOCS["data/sample_docs"]
        TRACE["data/traces/*.json"]
    end

    subgraph EXTERNAL[外部依赖]
        ZP["智谱 embedding-3 API"]
        DS["DeepSeek chat API"]
    end

    UI -->|HTTP| API
    HTTP -->|HTTP| API
    CLI --> RAG
    API --> RAG
    RAG -->|retrieve| RET
    RET -->|1 次 embedding HTTP| ZP
    RET -->|top8| IDX
    RAG --> CTX
    RAG --> GEN
    GEN -->|1 次 chat HTTP| DS
    RAG --> TRACE
    DOCS -.->|build_index.py| IDX
```

## 2. 每层职责

| 层 | 组件 | 职责 |
|---|---|---|
| 接入层 | `streamlit_app.py`、`scripts/ask.py`、curl | UI 只通过 HTTP 调 API，不 import `core`；CLI 直接使用 `RAGPipeline`；HTTP 客户端调 `/ask` |
| 服务层 | `app/main.py`、`app/schemas.py`、`app/pipeline.py` | 请求校验、统一错误 JSON、`/health`、`/ask`、`/index`；`lifespan` 只加载一次 pipeline；同步 `def` 端点跑在线程池 |
| 编排层 | `core/rag.py`、`core/retrieval.py`、`core/context.py`、`core/generator.py` | 检索、预算裁剪、prompt 组装、引用解析、拒答判断、trace 写入 |
| 存储层 | `data/sample_docs/`、`data/index/`、`data/traces/` | 样例文档、FAISS 向量与 chunk 元数据、运行 trace |
| 外部依赖 | 智谱 embedding、DeepSeek chat | 每问各 1 次 HTTP；超时/失败由客户端重试，API 统一返回 502 |

## 3. 一次请求的数据流

1. 用户从 Streamlit、CLI 或 HTTP 客户端发送问题。
2. `POST /ask` 把问题交给 `RAGPipeline.answer()`。
3. `Retriever` 调用智谱 embedding API，得到查询向量，再用 FAISS 取 top8 片段。
4. `ContextBudget` 按 8000 token 预算裁剪上下文，保留必要片段。
5. `Generator` 用 prompt v2 调 DeepSeek，解析 `[n]` 引用，并判断是否拒答。
6. API 返回 `answer`、`citations`、`abstained`、`tokens`、`latency`。
7. `RAGPipeline` 把本次检索、生成和配置写入 `data/traces/`。

`POST /index` 是单独路径：用全局锁保证同时只允许一个重建任务；锁冲突返回 409；重建成功后重新加载 pipeline。

## 4. 耗时拆解

| 环节 | 数值 | 说明 |
|---|---:|---|
| B2 离线端到端 | 810.54 ms | 50 题终版评测，不含 API/Streamlit HTTP 开销 |
| 检索（R0 dense，top5） | 549 ms | 包含 1 次 query embedding HTTP + FAISS 检索 |
| Embedding | 每问 1 次 HTTP | 没有单独埋点计时 |
| FAISS 搜索 | 未单独计时 | 评测索引 81 块 × 1024 维，向量本体约 324 KB |
| 生成 | 每问 1 次 chat HTTP | 没有单独埋点计时 |
| 其余耗时 | 约 262 ms 残差 | 包含生成、预算裁剪、prompt 组装、引用解析和本地处理；不是纯 LLM 时间 |
| B2 token | prompt 1668.68 / completion 83.38 | 终版平均 |
| B0 / B1 / B2 延迟 | 1532.16 / 733.98 / 810.54 ms | 同一批 50 题离线评测 |

这里不能把 810.54 ms 写成“API 压测延迟”：它是离线 pipeline 评测值，HTTP 序列化、并发排队和网络往返没有单独计入。

## 5. 扩容分析

### 5.1 已知事实

- 索引向量本体约 324 KB（81 × 1024 × 4 字节）；样例语料是 40 块。内存不是索引层的主要瓶颈，但进程总内存还包括 Python、FAISS、文本和客户端开销。
- 每个请求固定有 2 次上游 HTTP：1 次 embedding + 1 次 chat。
- B2 每次请求约 1668.68 + 83.38 ≈ 1752 token。
- 只有 1 个 worker 的离线数据；10/50/100 并发是推演，不是实测。

### 5.2 1→10→50→100 并发哪里先崩

| 并发 | 最先出问题的位置 | 机制 | 对策 |
|---:|---|---|---|
| 1 | 无 | 单请求顺序执行，实测约 810 ms；瓶颈是两次上游调用 | — |
| 10 | 上游 QPS 配额 | 10 个请求同时产生 20 个上游调用，容易遇到 429 或重试等待；线程池还没满 | 退避、限流、监控 429；不要只加 worker |
| 50 | 线程池排队 + 上游 | FastAPI 同步端点跑在 AnyIO 线程池，默认约 40；50 个请求有 100 个上游调用，开始排队和超时 | 限流、缓存/批量 embedding、调大线程池，再考虑多 worker |
| 100 | 线程池/连接池 + 上游限流 + trace 写入 | 约 200 个上游调用在飞，重试会放大流量；同步 SDK 占线程；trace 同步写磁盘。GIL 对本地 Python 有影响，但等待 HTTP 时线程会释放 GIL，不是首要瓶颈 | 多 worker、AsyncOpenAI、异步 trace 队列、结果/embedding 缓存、预算降级 |
| 进一步 | 成本 | 100 并发 × 1752 token ≈ 17.5 万 token/轮；重试会继续放大 | 用预算策略 E（prompt 约省 38.6%，但成功率 87.5% vs B2 90.0%，只能作为备选） |

### 5.3 面试会追问的三个问题

1. **为什么不用 `async`？**
   当前 pipeline 是同步阻塞的。`def` 端点由 FastAPI 放进线程池执行，不会卡事件循环。若改成 `async def` 却直接调用同步 SDK，反而会阻塞事件循环。真要高并发，需要 `AsyncOpenAI` 和异步检索一起改，目前没做。

2. **多 worker 会重复加载索引吗？**
   会。每个 worker 各自加载约 324 KB 向量，内存可接受；但缓存不共享，trace 每个进程各自写目录。当前没有 Redis 之类的共享缓存。

3. **召回已经 100%，扩容会掉吗？**
   不会因为扩容主动掉召回；掉的是吞吐。上游失败时 API 返回统一 502 错误，不会把失败伪装成正确答案。当前 100% 是离线 top5 检索指标，不代表线上 100% 可用性。

## 6. 部署形态

- `docker compose` 启动两个服务：`api`（8000）和 `ui`（8501）。
- `api` 通过 `env_file: .env` 注入两个 Key；`.env` 不进镜像。
- `api` 挂载 `./data:/app/data`，使用宿主机已经建好的 `data/index`；镜像构建时不建索引，不调用 embedding API。
- `ui` 用 `API_BASE=http://api:8000`，通过 compose 的服务名找到 API。
- 两个服务都使用同一个镜像，但 UI 覆盖了 Streamlit 的 `/_stcore/health` 检查，API 检查 `/health`。

## 7. 诚实标注

> 以上为单 worker 实测 + 多 worker 推演；未做压测（locust/k6）。如要严谨，用 `locust` 压 10/50 并发，记录 p50/p99 与错误率，替换推演数字。

补充限制：

- 810.54 ms 是 50 条离线评测的平均值，不是并发压测的 p50/p99。
- 10/50/100 并发没有实测，没有 429 比例、连接池等待、p99 延迟数据。
- “支持 100 并发”不能写成结论；目前只能说单 worker 可跑通，扩容路径有推演。
- 索引有样例 40 块和评测 81 块两种规模，向量体积不能当作完整进程内存。

## 8. 已知限制

- 没有鉴权、多租户、流式输出和数据库；定位是可演示的本地系统。
- `/index` 使用进程内全局锁，没有任务队列；多 worker 时锁不跨进程。
- trace 同步写磁盘，没有异步队列。
- 没有 embedding 结果缓存，重复问题会重复调用上游。
- 只验证了单 worker；多 worker 的共享缓存和压测未实现。