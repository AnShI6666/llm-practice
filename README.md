# llm-practice

> 一个练习项目：把「调用大模型 → 错误分类与重试 → 文档加载 → 文本分块 → 向量化 → FAISS 检索 → 带引用/可拒答 RAG → 可复现评测与优化」做成**可复用、可测试、可度量**的代码。
>
> **当前进度**：第 1 阶段（配置 / LLM 客户端 / 日志 / 命令行）、第 5 周（Markdown·PDF 解析 + 三种分块策略 + 对比实验）、第 6 周（智谱 `embedding-3` 向量化 + FAISS 索引）、第 7 周（带引用与拒答的端到端 RAG）、第 8 周（50 条评测集 + 三组 baseline + LLM-as-judge）、第 9 周（BM25 + RRF + rerank 消融、prompt v2、预算实验与报告 v2）；第 10 周已完成 FastAPI / Streamlit / Docker / 交付文档。
> **尚未实现**：手搓 Agent / Agent 工具调用（第 11 周起）—— 见[第 9 节](#9-路线图与评测现状)。

## 0. 30 秒看懂现在能做什么

| 能力                                                                   | 命令 / 入口 |
|----------------------------------------------------------------------| --- |
| 问 DeepSeek 一个问题（日志、错误分类、按错误类型重试）                                     | `python main.py "什么是 RAG？"` |
| 把 Markdown / PDF 解析成统一的 `Document`，再切块（fixed / recursive / semantic） | `core/loaders/` + `core/ingest.py` |
| 对 10 篇语料跑分块对比实验（5 个指标）                                               | `python scripts/compare_chunking.py` |
| 用智谱 `embedding-3`（1024 维）建 FAISS 向量索引                                | `python scripts/build_index.py` |
| 带引用、拒答和上下文预算裁剪的 RAG 问答                                               | `python scripts/ask.py "手冲咖啡水温多少合适？"` |
| 用 50 条评测集跑 B0/B1/B2 端到端评测                                            | `python eval/run_eval.py --groups b0,b1,b2` |
| R0–R3 检索消融（dense / BM25 / hybrid / rerank）                           | `python scripts/eval_retrieval.py --retriever hybrid_rerank` |
| 118 个单元测试（全部离线、不消耗 API 额度）                                           | `python -m pytest` |

当前检索消融（30 条可回答样本）：R0 dense 的 Recall@1 70.0%、MRR 0.842；R3 混合检索 + rerank 的 Recall@1 80.0%、MRR 0.900、最小 k=2。完整分析与负结果见 [docs/retrieval-report-v2.md](docs/retrieval-report-v2.md)；**Recall@5 已饱和，不能当作「检索能力达标」的证据**（原因见第 9.3 节）。

## 5 分钟跑起来（从零开始）

> 本机从零验收实际约 10 分钟，卡点与修复见 `docs/quickstart-acceptance.md`。

**环境**：Python 3.13；Docker Desktop（可选）

1. 克隆并安装

   ```powershell
   git clone https://github.com/AnShI6666/llm-practice.git
   cd llm-practice
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   > 如果 PowerShell 禁止执行 `Activate.ps1`，可以直接用 `.\.venv\Scripts\python.exe` 替代后面的 `python`。
   > 如果"cd llm-practice"报错说明目录错了，按你实际 clone 的目录进入
   > 如果"python -m venv .venv" python 命令报“系统找不到指定的路径”，改用：py -3.13 -m venv .venv
2. 配置两个 Key

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```

   `.env` 里填两个值：

   ```ini
   DEEPSEEK_API_KEY=sk-你的DeepSeek密钥
   ZHIPU_API_KEY=你的智谱密钥
   ```

   建索引和检索需要 `ZHIPU_API_KEY`；问答需要 `DEEPSEEK_API_KEY`。

3. 建索引（第一次必须先做）

   ```powershell
   python scripts/build_index.py --corpus data/sample_docs
   ```

   用自带样例语料，生成 `data/index/faiss.faiss` 和 `faiss.pkl`，约 1 分钟。

4. 问答

   ```powershell
   python scripts/ask.py "手冲水温是多少"
   ```

   第一次成功的标志：回答里带 `[1]` 这样的引用编号。

5. （可选）启动服务

   以下命令都在仓库根目录执行；`uvicorn` 需要先在当前终端激活 `.venv`。

   ```powershell
   uvicorn app.main:app --port 8000
   ```

   > 如果没有激活 venv，改用：
   > `.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000`

   浏览器打开 `http://127.0.0.1:8000/docs`。

   或者用 Docker 同时启动 API + UI：

   ```powershell
   docker compose up --build
   ```

   - UI：`http://localhost:8501`
   - API 文档：`http://127.0.0.1:8000/docs`
   - Docker 命令不依赖 venv，但必须在仓库根目录执行。
   - 如果本机已有旧容器占用 8000/8501，先在原项目目录执行 `docker compose down`。
   - 浏览器请访问上面的宿主机地址，不要访问容器内网地址 `api:8000`。

   没有 `.env` 时会提示“配置错误：未找到 DEEPSEEK_API_KEY”；没有索引时会提示“找不到索引，请先运行 scripts/build_index.py”，不会直接抛一长串 traceback。
   全新目录验收记录（实际约 10 分钟、卡点与修复）见 [docs/quickstart-acceptance.md](docs/quickstart-acceptance.md)。
---

## 1. 这个项目解决什么问题

写 RAG 应用时会反复踩同一批坑。本项目把每个坑都收敛成一处可复用的实现：

| 常见问题 | 本项目的处理                                                                              |
| --- |-------------------------------------------------------------------------------------|
| API Key 硬编码、或被误提交 | 只从 `.env` / 环境变量读；`Config`（pydantic）校验格式；`.gitignore` 忽略 `.env`，仓库只有 `.env.example` |
| 报错分不清是配置问题、代码问题还是服务端问题 | 异常层级：`AppError` → `ConfigError` / `LLMError`（下分超时、认证、限流、余额、参数、5xx）                  |
| 无差别重试，把不可恢复的错误也重试到超时 | 只有 `RETRYABLE`（超时 / 限流 / 5xx）才重试；401/400/402 立刻失败                                   |
| 重试风暴、两层重试叠加 | 分级退避 + 随机抖动，并**关闭 OpenAI SDK 自带重试**（`max_retries=0`）                                |
| 向量化接口不稳定、维度悄悄变了 | `EmbeddingClient` 对返回做**数量 + 维度自检**，429/5xx 才重试，4xx 立刻失败                            |
| 不同格式文档各写一套解析 | `DocumentLoader` 抽象基类 + 统一 `Document` 模型（markdown / pdf）                            |
| 分块参数靠拍脑袋 | 三种策略可切换 + 可复现的对比实验 + 指标报告                                                           |
| 「分块看起来不错」但检索效果未知 | 建索引 + 50 条带金标区间和 gold_answer 的评测集 + Recall/MRR 报告                                   |
| 换了分块策略，评测就失效 | 金标用**原文字符区间**标注，与块边界解耦，换策略仍可评测                                                      |
| 改了代码不知道有没有坏 | 118 个 pytest 用例 + `conftest.py` 共享 fixture，全部离线可跑                                   |
| 出问题看不到过程 | 控制台 + 滚动文件日志（`logs/app.log`），格式含模块名与行号                                              |

**定位**：学习项目，重点是把「可复用的地基 + 可量化的实验」做出来，而不是功能完整的问答产品。目前已经打通「检索 → 带引用生成 → 拒答 → 评测 → 失败分析 → 优化消融」的闭环，但仍是 10 篇小语料、50 条小样本上的方向性结论。

---

## 2. 主要功能（当前仓库真实已实现）

| 功能 | 实现位置 | 说明                                                                                                    |
| --- | --- |-------------------------------------------------------------------------------------------------------|
| 配置校验 | `core/config.py`、`core/models.py` → `Config` | 读 `.env`，pydantic 校验：DeepSeek key 前缀与长度、智谱 key、base_url 协议、timeout、重试次数                               |
| 异常层级 | `core/exceptions.py` | `AppError` → `ConfigError` / `LLMError`（超时、认证、限流、余额、参数、5xx、未知）                                        |
| 错误分类 | `core/llm_client.py` → `classify_error()` | 把 SDK / httpx 异常按状态码翻译成项目自己的异常类型                                                                      |
| LLM 调用与重试 | `core/llm_client.py` → `LLMClient.ask()` | 单轮对话、可选 system；默认 30s 超时、最多 4 次尝试；401/400/402 不重试；限流 10/20/40s、其他 1/2/4s，加 0–0.5s 抖动                  |
| 统一日志 | `core/logging_config.py` → `setup_logging()` | 控制台 + `logs/app.log`（5 MB 滚动，保留 3 个备份，UTF-8）                                                          |
| 文档加载 | `core/loaders/` | `MarkdownLoader`（`.md`/`.markdown`，取首个 `# ` 作标题）、`PDFLoader`（`pypdf` 逐页抽取，插入 `<<<PAGE n>>>` 标记并记录页偏移） |
| 固定分块 | `core/chunkers/fixed.py` | 按字符窗口切分，支持 overlap，跳过纯空白块；作为基线策略                                                                      |
| 递归分块 | `core/chunkers/recursive.py` | 按分隔符优先级递归下切（`\n## ` → `\n### ` → `\n\n` → 句末标点 → 逗号 → 字符），切完再做短块合并                                    |
| 语义分块 | `core/chunkers/semantic.py` | 按 Markdown 标题切段，超长段二次切分；无标题时按空行合并成段；填写 `Chunk.section`                                                |
| 短块合并 | `core/chunkers/base.py` → `merge_short_chunks()` | 小于 100 字的块尝试与相邻块合并（上限为 `chunk_size`），减少碎片块                                                            |
| 摄入编排 | `core/ingest.py` → `ingest()` / `pick_loader()` | 自动选 loader + 按策略分发 chunker，返回 `list[Chunk]`                                                           |
| Embedding 客户端 | `core/embedding.py` → `EmbeddingClient` | 智谱 `embedding-3`，默认 1024 维，批量 ≤64 条；维度/数量自检；429/5xx/超时最多尝试 3 次（失败后等待 1、2 秒）                           |
| 向量存储 | `core/vector_store.py` → `VectorStore` | FAISS `IndexFlatIP` + L2 归一化（等价余弦相似度）；`add` / `search` / `save` / `load`；索引与块元数据分两个文件落盘               |
| 检索器 | `core/retrieval.py`、`core/bm25.py`、`core/reranker.py` | dense、BM25、hybrid（RRF）、rerank 包装器；`recall_k` 与 `top_k` 分离                                             |
| 带引用 RAG | `core/rag.py`、`core/generator.py`、`core/prompts.py` | 检索 → 上下文预算裁剪 → prompt → 回答 → 引用解析 / 拒答判定                                                              |
| 上下文预算 | `core/context.py` | 按 score、token budget、floor 三种策略保留检索块；B2 默认 top-8 / 8000 tokens                                        |
| 建索引脚本 | `scripts/build_index.py` | 解析 `data/raw/test_corpus/*.md` → semantic 500/50 切块 → 批量向量化 → 保存 `data/index/faiss.*`，打印块数/耗时/预估成本    |
| 检索评测脚本 | `scripts/eval_retrieval.py` | dense / bm25 / hybrid / hybrid_rerank 四种模式；计算 Recall@1/@3/@5、MRR、延迟                                   |
| 端到端评测 | `eval/run_eval.py` | B0/B1/B2（及 B2 的预算、top-k、rerank 变体）一条命令跑 50 条；可导出 `--out`                                              |
| 评测集 | `eval/dataset.jsonl` | 50 条：fact 18 / multi_hop 12 / unanswerable 10 / trap 10；含 `gold_spans`、`gold_answer`、`should_abstain` |
| LLM-as-judge | `eval/judge.py`、`eval/citation_judge.py` | 固定 `deepseek-chat`，输出 JSON；分别判 answer correctness 和 citation support                                  |
| 失败归因 | `scripts/analyze_failures.py`、`docs/failure-analysis.md` | 把 B0/B1/B2 的失败按 OVER_ABSTAIN / CROSS_CHUNK / TRAP_NOT_CORRECTED 等归类                                   |
| 评测维护脚本 | `scripts/validate_dataset_v2.py`、`retry_failed.py`、`recompute_metrics.py`、`score_citations.py` | 校验 50 条集、补跑失败项、无 API 重算指标、重跑 M2                                                                       |
| 实验报告 | `docs/chunking-report.md`、`docs/retrieval-report-v2.md`、`docs/eval-report-v2.md`、`docs/interview-qa.md` | 分块对比、第 9 周检索消融、端到端评测与负结果、面试问答                                                                         |
| 架构与部署 | `docs/architecture.md`、`docs/quickstart-acceptance.md` | 架构图、扩容分析、5 分钟快速验收记录 |
| 单元测试 | `tests/` + `pyproject.toml` | 118 个用例（21 个测试文件），覆盖配置、异常、重试、RAG、judge、BM25、RRF、rerank、budget 等                                       |
| 命令行入口 | `main.py` | `argparse`：可选问题（默认「用一句话解释什么是大语言模型。」）+ `--system`；成功 0、失败 1、参数错误 2                                     |
| Windows 启动脚本 | `run.bat` | 切 UTF-8、用 `.venv` 解释器运行 `main.py %*`、结束 `pause`                                                       |
| 阶段 1 遗留示例 | `hello_llm.py` | 硬编码问题、只读进程环境变量、无错误处理；保留作最小调用示例                                                                        |

**明确未实现**：流式输出、多轮对话、Agent 工具调用（第 11 周起）；生产级鉴权、任务队列和多用户隔离也不在本演示范围内。

---

## 3. 使用方法

### 3.1 环境要求

- Python **3.10+**（代码用到了 `str | None` 等新语法；本机验证版本 Python 3.13.5）
- **问答**：需要 DeepSeek API Key 与网络
- **建索引 / 检索评测**：额外需要智谱 API Key 与网络（`ZHIPU_API_KEY`）
- **解析、分块、对比实验、单元测试**：全部离线可跑，不需要任何 Key
- Windows / macOS / Linux 均可；`run.bat` 仅 Windows

### 3.2 安装依赖

```bash
py -3.13 -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` 当前包含 12 个依赖：

```text
openai>=1.0.0
python-dotenv>=1.0.0
pydantic>=2.0.0
pypdf>=4.0.0
httpx>=0.27.0
faiss-cpu>=1.7.0
numpy>=1.24.0
pytest>=8.0.0
jieba>=0.42.1
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
streamlit>=1.40.0
```

> 可选开发工具（未写入 requirements）：`pytest-cov`（覆盖率）、`mypy`（类型检查，配置见 `pyproject.toml`）。

### 3.3 配置密钥

```bash
# Windows
copy .env.example .env
# macOS / Linux
# cp .env.example .env
```

编辑 `.env`：

```ini
# 问答（必填）
DEEPSEEK_API_KEY=sk-你的真实密钥

# 向量化（建索引 / 评测必填）
ZHIPU_API_KEY=你的智谱密钥

# 以下均可选
MODEL=deepseek-chat
BASE_URL=https://api.deepseek.com
TIMEOUT=30
MAX_RETRIES=4
```

优先级：**进程环境变量 > `.env`**（`load_dotenv()` 不覆盖已存在的变量）。

### 3.4 命令行问答

```powershell
python main.py                                  # 默认问题
python main.py "什么是 RAG？"                    # 指定问题（含空格要加引号）
python main.py "解释一下 Agent" --system "只用一句话回答"
python main.py --help
```

Windows 也可双击 `run.bat`，或带参调用：`run.bat "什么是 RAG？" --system "只用一句话回答"`。

### 3.5 文档解析与分块（Python API）

```python
from pathlib import Path
from core.ingest import ingest
from core.models import ChunkingConfig

chunks = ingest(
    Path("data/raw/test_corpus/01-时间管理的底层逻辑.md"),
    ChunkingConfig(strategy="semantic", chunk_size=500, overlap=50),
)
print(len(chunks), chunks[0].chunk_id, chunks[0].section)
```

- **支持后缀**：`.md`、`.markdown`、`.pdf`；其他后缀在 `pick_loader()` 抛 `ValueError`
- **`strategy`**：`fixed`（默认）/ `recursive` / `semantic`
- **`chunk_size`**：50–4000，默认 500；**`overlap`**：≥0 且小于 `chunk_size`，默认 50
- `semantic` 与 `recursive` 都会在切完后调用 `merge_short_chunks()` 合并 <100 字的碎块

`Chunk` 关键字段：`chunk_id`（`{doc_id}_{序号:04d}`）、`text`、`start_char`/`end_char`（原文区间）、`section`（仅 semantic 填写）、`page`（PDF 预留、当前未填）、`char_count`、`token_estimate`（中文约 1 字 1 token）。

新增分块策略：继承 `core.chunkers.base.Chunker` 实现 `chunk()`，再把类注册进 `core/ingest.py` 的 `CHUNKERS`。

### 3.6 建立向量索引（第 6 周）

```powershell
python scripts/build_index.py
```

流程：读取 `data/raw/test_corpus/*.md` → `semantic` 500/50 切块 → 按 64 条/批调用智谱 `embedding-3`（1024 维）→ 写入 FAISS → 保存到 `data/index/faiss.faiss` 与 `data/index/faiss.pkl`。

前置条件与退出码：

| 情况 | 输出 | 退出码 |
| --- | --- | --- |
| 正常 | 文档数 / 总块数 / 维度 / 耗时 / 预估成本 | 0 |
| 缺 `ZHIPU_API_KEY` | `错误：请在 .env 中配置 ZHIPU_API_KEY 才能进行向量化。` | 1 |
| 语料目录不存在 | `错误：找不到语料库目录 data/raw/test_corpus` | 1 |
| 向量化失败 | `向量化失败: ...` | 1 |

成本估算按 `智谱 embedding-3：0.5 元 / 100 万 tokens` 计算（脚本内写死）。

### 3.7 检索（Python API）

```python
from pathlib import Path
from core.config import load_config
from core.embedding import EmbeddingClient
from core.vector_store import VectorStore
from core.retrieval import Retriever

cfg = load_config()
store = VectorStore.load(Path("data/index/faiss.index"))      # 同时读 .faiss 与 .pkl
retriever = Retriever(EmbeddingClient(api_key=cfg.zhipu_api_key, dim=1024), store)

for chunk, score in retriever.retrieve("手冲咖啡水温多少合适？", top_k=3):
    print(f"{score:.4f}  {chunk.chunk_id}  {chunk.text[:36]}")
```

`VectorStore.load()` 的路径参数带不带后缀都可以：内部用 `with_suffix(".faiss")` / `with_suffix(".pkl")` 找文件。

### 3.8 检索评测（第 9 周）

```powershell
python scripts/eval_retrieval.py --retriever dense
python scripts/eval_retrieval.py --retriever bm25
python scripts/eval_retrieval.py --retriever hybrid
python scripts/eval_retrieval.py --retriever hybrid_rerank
```

- 读取 `data/index/faiss.index`（不存在会提示先跑 `build_index.py`，退出码 1）
- 读取 `eval/dataset.jsonl`；跳过 unanswerable / trap，实际参与 30 条（fact 18 + multi_hop 12）
- 命中判定：检索块与金标字符区间**有交集**且 `doc_id` 相同（半开区间相交）
- 输出 Recall@1 / @3 / @5、MRR、min_k（100% 召回所需的最小 k）、平均检索延迟、按题型分组和失败样本

### 3.9 评测集维护

| 脚本 | 作用 |
| --- | --- |
| `scripts/validate_dataset_v2.py` | 校验 50 条集的类型计数、`gold_answer`、`should_abstain` 和 `gold_spans` 是否越界 |
| `scripts/analyze_failures.py` | 对 B0/B1/B2 的非 correct 样本生成 `data/experiments/failure_trace.json`，供人工归因 |
| `scripts/retry_failed.py` | 只补跑 `error` 或缺少 judge 的记录，合并后写 `*_retry.json` |
| `scripts/recompute_metrics.py` | 不调用 API，从已有 answers 重算指标 |
| `scripts/score_citations.py` | 对 B2 引用逐条调 citation judge，计算 M2 |
| `scripts/check_prompt_cases.py` | prompt 回归检查（q025/q026/q030/q034/q046/q048） |

评测集中一条样本的结构：

```json
{
  "id": "q001",
  "type": "fact",
  "question": "手冲咖啡一般建议用多少度的水？",
  "gold_doc": "02-手冲咖啡入门指南",
  "gold_spans": [[424, 436]],
  "gold_answer": "建议水温为 88–94 ℃。",
  "should_abstain": false,
  "notes": "核心变量表格"
}
```

### 3.10 运行测试

```bash
python -m pytest          # 完整输出
python -m pytest -q       # 精简输出
```

`pyproject.toml` 已配置 `testpaths = ["tests"]`、`pythonpath = ["."]`、`-v --tb=short`。全部用例都不访问网络：LLM / Embedding 相关测试用 mock，向量库用真实 FAISS 但只喂手工向量。

| 测试文件 | 用例数 | 覆盖内容 |
| --- | --- | --- |
| `tests/test_config.py` | 2 | 缺 key 抛 `ConfigError`、默认模型 |
| `tests/test_models.py` | 9 | key 前缀/空白、timeout 负值、重试边界、base_url 协议、`Chunk` 区间校验 |
| `tests/test_exceptions.py` | 8 | 401/403/400/429/500/502/503 与超时的分类映射 |
| `tests/test_llm_client.py` | 3 | 401 不重试、429 重试到上限、成功只调 1 次 |
| `tests/test_loaders.py` | 4 | markdown 后缀识别、标题提取、文件不存在 |
| `tests/test_chunkers.py` | 3 | 块文本必须等于原文区间、overlap 生效、短块合并 |
| `tests/test_ingest.py` | 4 | loader 选择、未知后缀、未知策略、端到端切块 |
| `tests/test_embedding.py` | 3 | 维度自检、批量顺序、401 不重试 |
| `tests/test_vector_store.py` | 4 | 写入/长度、相似度降序、空库检索、维度不匹配 |
| `tests/test_retrieval.py` | 2 | 区间相交判定、半开边界 |
| `tests/test_bm25.py` | 13 | 分词、IDF、排序、自定义词典 |
| `tests/test_hybrid.py` | 4 | RRF 融合与 top-k |
| `tests/test_reranker.py` | 2 | recall_k/top_k 分离、包装器透传 |
| `tests/test_fusion.py` | 5 | RRF 公式与去重 |
| `tests/test_rag.py` | 2 | 端到端回答与 trace |
| `tests/test_generator.py` | 10 | 引用解析、拒答判定、边界文本 |
| `tests/test_context.py` | 7 | 预算裁剪三种策略 |
| `tests/test_judge.py` | 8 | JSON 解析、重试、判定 schema |
| `tests/test_metrics.py` | 9 | M1–M5 与分组统计 |
| `tests/test_baselines.py` | 8 | B0/B1/B2 接口统一 |

> 118 个用例全部离线通过（本机 `python -m pytest -q` 实测）；其中带 `tmp_path` 的用例依赖可写临时目录。

### 3.11 输出约定

| 通道 | 内容 | 典型用法 |
| --- | --- | --- |
| stdout | 回答（上下各一条 `=` 分隔线）；脚本统计结果 | `python main.py "…" > answer.txt` |
| stderr | 日志（时间、级别、模块:行号） | 不想看日志：`2>$null` |
| 文件 | `logs/app.log`（5 MB × 3 备份） | 事后排查 |
| 退出码 | `0` 成功 / `1` 配置或调用/构建失败 / `2` 参数错误 | 脚本判断成败 |

---

## 4. 输入输出实例

> 以下为 2026-12-15 前后在本机核对过的运行记录；模型回答与检索分数每次会有差异。

### 4.1 命令行问答（成功）

```powershell
python main.py
```

stdout：

```text

========================================
大语言模型是一种通过海量文本数据训练、能够理解和生成自然语言的人工智能模型。
========================================

```

stderr：

```text
2026-11-02 21:07:09 [INFO    ] core.llm_client:114 - 提问：用一句话解释什么是大语言模型。
2026-11-02 21:07:10 [INFO    ] httpx2:1085 - HTTP Request: POST https://api.deepseek.com/chat/completions "HTTP/1.1 200 OK"
2026-11-02 21:07:10 [INFO    ] core.llm_client:125 - 回答成功，长度 38 字符
```

退出码：`0`

### 4.2 Key 无效（401 → 立刻失败，不重试）

```powershell
$env:DEEPSEEK_API_KEY = "sk-invalid-key-for-test"
python main.py "测试 401"
```

```text
❌ 调用失败：认证失败（401）：请检查 DEEPSEEK_API_KEY 是否正确或已过期
```

stderr 里会有一条 `不可重试的错误（LLMAuthError）` 和一个 HTTP 401 请求记录，随后退出码 `1`。

### 4.3 Key 格式非法（配置校验拦截）

```powershell
$env:DEEPSEEK_API_KEY = "not-a-valid-key"
python main.py "测试格式"
```

```text
❌ 配置错误：配置校验失败：1 validation error for Config
api_key
  Value error, API Key 应以 sk- 开头，当前是 not... [type=value_error, input_value='not-a-valid-key', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/value_error
```

退出码：`1`（未发出请求）

### 4.4 没有配置（无 `.env`、无环境变量）

```text
❌ 配置错误：未找到 DEEPSEEK_API_KEY。请在项目根目录创建 .env 文件，内容形如：DEEPSEEK_API_KEY=sk-xxxx
```

退出码：`1`

### 4.5 运行测试

```text
$ python -m pytest -q
platform win32 -- Python 3.13.5, pytest-9.1.1, pluggy-1.7.0
rootdir: <项目根目录>
configfile: pyproject.toml
testpaths: tests
collected 42 items

...
42 passed in 0.99s
```

### 4.6 分块对比实验

```powershell
python scripts/compare_chunking.py
```

输出（节选，完整 15 行见报告）：

```text
成功加载 10 篇文档。

策略         | Size  | Overlap | 总块数    | 平均长    | 截断率    | 平均标题   | 长度标准差
--------------------------------------------------------------------------------
fixed      | 300   | 0       | 62     | 278.0  | 96.8 % | 0.18   | 65.5
fixed      | 500   | 50      | 41     | 458.3  | 97.6 % | 0.24   | 100.0
fixed      | 800   | 0       | 27     | 638.5  | 100.0% | 0.41   | 259.1
semantic   | 300   | 50      | 92     | 193.9  | 30.4 % | 0.11   | 74.5
semantic   | 500   | 50      | 81     | 214.7  | 24.7 % | 0.12   | 95.4
semantic   | 800   | 50      | 79     | 218.2  | 21.5 % | 0.13   | 102.1
recursive  | 300   | 50      | 97     | 177.7  | 85.6 % | 0.10   | 60.7
recursive  | 500   | 50      | 79     | 218.2  | 97.5 % | 0.13   | 87.4
recursive  | 800   | 50      | 72     | 239.4  | 100.0% | 0.14   | 110.6
```

读法：**截断率越低越好**，**平均标题数**越接近 1 说明块内结构越完整。`fixed` 不可用（91%–100% 截断且跨章节拼接），`semantic` 最好（21%–30%），`recursive` 加短块合并后块数下降但仍高度截断。完整 15 行数据见 [docs/chunking-report.md](docs/chunking-report.md)。

### 4.7 解析 + 分块（Python API）

```python
chunks = ingest(
    Path("data/raw/test_corpus/01-时间管理的底层逻辑.md"),
    ChunkingConfig(strategy="semantic", chunk_size=500, overlap=50),
)
print("chunks=", len(chunks))
c = chunks[0]
print("first:", c.chunk_id, "| section=", c.section, "| chars=", c.char_count)
print("range=", c.start_char, "-", c.end_char)
```

```text
chunks= 7
first: 01-时间管理的底层逻辑_0001 | section= 时间管理的底层逻辑：从"管理时间"到"管理注意力" | chars= 68
range= 0 - 68
```

### 4.8 建立索引

```powershell
python scripts/build_index.py
```

```text
正在解析并切块...
开始向量化，共 81 个块...
  进度: 64/81
  进度: 81/81
正在构建 FAISS 索引...
正在保存索引到磁盘...

==============================
文档数: 10
总块数: 81
向量维度: 1024
向量化耗时: 1.6 秒
预估成本: 0.0060 元 (基于 11900 tokens)
索引已保存: data\index\faiss.faiss (及 data\index\faiss.pkl)
==============================
```

退出码：`0`

### 4.9 检索评测

```powershell
python scripts/eval_retrieval.py --retriever dense
```

```text
检索器: dense
开始评测，加载了 50 条样本。

=== Recall@5 总览 ===
全部参与评测数: 30 条 (已排除 unanswerable/trap)
Recall@1: 70.0%  (21/30)
Recall@3: 96.7%  (29/30)
Recall@5: 100.0%  (30/30)
MRR:      0.842
平均检索延迟: 549.00 ms/query
min_k（100% 召回）: 4

=== 按类型分组 ===
fact         Recall@5: 100.0%  (18/18)
multi_hop    Recall@5: 100.0%  (12/12)

=== 失败样本 (未命中) ===
无，全部命中！
```

退出码：`0`。**注意**：Recall@5 为 100% 主要说明评测集太容易（见第 9.3 节），真正有区分度的是 Recall@1、MRR 与 min_k。

### 4.10 检索 API

```text
0.6009  02-手冲咖啡入门指南_0001  # 手冲咖啡入门：从一杯苦涩到一杯干净  > 手冲的乐趣不在于仪式感，而
0.5927  02-手冲咖啡入门指南_0002  ## 二、四个核心变量  手冲只有四个变量在动，理解它们，就理解了全部：
0.5674  05-中国茶六大分类_0004  ## 三、怎么泡：按类给参数  | 类别 | 水温 | 投茶量（盖碗 1
```

（查询「手冲咖啡水温多少合适？」，`top_k=3`；第三名来自「茶」文档，说明单靠向量召回会混入相邻主题。）

### 4.11 帮助与参数错误

```text
usage: main.py [-h] [--system SYSTEM] [question]

问 DeepSeek 一个问题

positional arguments:
  question         要问的问题（默认问什么是大语言模型）

options:
  -h, --help       show this help message and exit
  --system SYSTEM  可选的 system 提示词
```

问题没加引号（`python main.py 什么是 RAG？`）会得到 `main.py: error: unrecognized arguments: RAG？`，退出码 `2`。

---

### 4.12 API：curl 真实返回

启动 API：

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

PowerShell 中先写一个 UTF-8 请求体文件，再用 `curl.exe` 发送：

```powershell
$body = '{"question":"手冲水温是多少？"}'
$path = Join-Path $env:TEMP "llm-practice-ask.json"
[System.IO.File]::WriteAllText($path, $body, [System.Text.UTF8Encoding]::new($false))
curl.exe -s -X POST "http://127.0.0.1:8000/ask" -H "Content-Type: application/json" --data-binary "@$path"
```

真实返回（2026-12-20，样例索引 40 块）：

```json
{"question":"手冲水温是多少？","answer":"手冲水温的常用区间是 88–94 ℃ [1]。水温调高会让萃取更充分，酸味转苦 [1]；水温调低则萃取不足，风味偏酸 [1]。若喝起来太酸，可考虑把水温升高 2 ℃，或把研磨调细 [5]；太苦则降温 2 ℃，或把研磨调粗 [5]。","abstained":false,"citations":[{"marker":1,"chunk_id":"02-手冲咖啡入门指南_0002","doc_id":"02-手冲咖啡入门指南","start_char":287,"end_char":569,"quote":"## 二、四个核心变量\n\n手冲只有四个变量在动，理解它们，就理解了全部：\n\n| 变量 | 常用区间 | 调大的效果 | 调小的效果 |\n| --- | --- | --- | --- |\n| 研磨度 | 中细（白砂糖感） | 更淡、更薄、易苦 | 更浓、更厚、易涩 |\n| 水温 | 88–94 ℃ | 萃取更充分，酸转苦 | 萃取不足，偏酸 |\n| 粉水比 | 1:15 – 1:16 | 更淡 | 更浓 |\n| 时间 | 2:00 – 2:45 | 萃取更多 | 萃取不足 |\n\n**一次只动一个变量**。同时改水温和研磨度，你永远不知道是哪一项起了作用。\n\n"},{"marker":5,"chunk_id":"02-手冲咖啡入门指南_0004","doc_id":"02-手冲咖啡入门指南","start_char":845,"end_char":1070,"quote":"## 四、按味道反向调试\n\n这是最有用的部分。喝到问题，按下面这张表反查：\n\n- **太酸、像柠檬水** → 萃取不足。研磨调细，或水温升高 2 ℃。\n- **太苦、回味发干** → 过度萃取。研磨调粗，或水温降低 2 ℃。\n- **味道很淡、水感重** → 粉量不足或水流太快。加粉，或放慢注水。\n- **又酸又苦、层次混乱** → 萃取不均。注意布粉是否平整，注水是否稳定。\n- **涩、舌面发麻** → 细粉过多或水温过高。筛掉细粉，降温。\n\n"}],"invalid_markers":[],"prompt_tokens":1700,"completion_tokens":84,"latency_ms":2272}
```

## 5. 项目结构

```text
.
├── main.py                     # 命令行入口：日志 → 配置 → 调 LLM → 打印
├── hello_llm.py                # 阶段 1 遗留示例（硬编码问题，只读环境变量）
├── run.bat                     # Windows 一键运行（chcp 65001 + .venv 解释器 + pause）
├── pyproject.toml              # pytest（testpaths/pythonpath/-v）与 mypy 配置
├── requirements.txt            # openai/dotenv/pydantic/pypdf/httpx/faiss-cpu/numpy/pytest
├── LICENSE                     # MIT
├── .env.example                # 环境变量模板（占位密钥需替换）
├── .env                        # 本地真实密钥（被忽略，不提交）
├── .gitignore                  # 忽略 .env、logs/、data/*、缓存、IDE、虚拟环境
├── core/
│   ├── __init__.py
│   ├── config.py               # load_config()：读 .env → pydantic Config
│   ├── models.py               # Config / Document / Chunk / ChunkingConfig / DocumentType
│   ├── exceptions.py           # AppError 异常层级
│   ├── llm_client.py           # classify_error() + LLMClient（超时、分级重试、抖动）
│   ├── logging_config.py       # setup_logging()：控制台 + logs/app.log 滚动
│   ├── embedding.py            # EmbeddingClient：智谱 embedding-3、维度自检、重试
│   ├── vector_store.py         # VectorStore：FAISS IndexFlatIP + L2 归一化 + 落盘
│   ├── retrieval.py            # Retriever / BM25Retriever / HybridRetriever
│   ├── bm25.py                 # 自实现 BM25 + jieba 分词词典
│   ├── reranker.py             # RerankRetriever：recall_k 与 top_k 分离
│   ├── context.py              # 上下文预算：by_score / by_budget / by_budget_with_floor
│   ├── generator.py            # 生成、引用解析、拒答判断
│   ├── rag.py                  # RAGPipeline：检索 → 裁剪 → 生成 → trace
│   ├── prompts.py              # prompt v2：system、上下文、引用与 trap 规则
│   ├── ingest.py               # ingest() / pick_loader()，注册三种分块策略
│   ├── loaders/
│   │   ├── base.py             # DocumentLoader 抽象基类
│   │   ├── markdown.py         # MarkdownLoader：首个 # 标题 + 行数
│   │   └── pdf.py              # PDFLoader：pypdf 逐页抽取 + <<<PAGE n>>> + 页偏移
│   └── chunkers/
│       ├── base.py             # Chunker 抽象基类 + estimate_tokens + merge_short_chunks
│       ├── fixed.py            # 固定窗口 + overlap
│       ├── recursive.py        # 分隔符递归下切 + 短块合并
│       └── semantic.py         # 标题切段 + 超长二次切 + 短块合并
├── scripts/
│   ├── compare_chunking.py     # 分块对比实验（3 策略 × 3 size × overlap）
│   ├── build_index.py          # 建 FAISS 索引（智谱 embedding-3，1024 维）
│   ├── ask.py                  # 命令行 RAG 问答（top-k / budget / trace）
│   ├── eval_retrieval.py       # R0–R3 检索评测：Recall@1/3/5、MRR、min_k、延迟
│   ├── validate_dataset_v2.py  # 校验 50 条评测集
│   ├── analyze_failures.py     # 生成 failure_trace.json
│   ├── retry_failed.py         # 只补跑失败/缺 judge 的记录
│   ├── recompute_metrics.py    # 不调 API 重算指标
│   └── score_citations.py      # 重跑 M2 citation judge
├── eval/                       # 第 8–9 周评测系统
│   ├── dataset.jsonl           # 50 条正式评测集
│   ├── run_eval.py             # B0/B1/B2 端到端评测入口
│   ├── judge.py                # correctness judge
│   ├── citation_judge.py       # citation support judge
│   └── metrics.py              # M1–M5 指标计算
├── docs/
│   ├── chunking-report.md      # 分块策略对比报告
│   ├── retrieval-report-v2.md  # 第 9 周检索消融与负结果
│   └── eval-report-v2.md       # 第 9 周端到端评测报告
├── tests/                      # 21 个测试文件、118 个用例
│   ├── conftest.py             # fixture：fake_llm_client / no_sleep / make_http_error / make_doc / make_config
│   ├── test_config.py          # 2
│   ├── test_models.py          # 9
│   ├── test_exceptions.py      # 8
│   ├── test_llm_client.py      # 3
│   ├── test_loaders.py         # 4
│   ├── test_chunkers.py        # 3
│   ├── test_ingest.py          # 4
│   ├── test_embedding.py       # 3
│   ├── test_vector_store.py    # 4
│   ├── test_retrieval.py       # 2
│   ├── test_bm25.py            # 13
│   ├── test_hybrid.py          # 4
│   ├── test_reranker.py        # 2
│   ├── test_fusion.py          # 5
│   ├── test_rag.py             # 2
│   ├── test_generator.py       # 10
│   ├── test_context.py         # 7
│   ├── test_judge.py           # 8
│   ├── test_metrics.py         # 9
│   └── test_baselines.py       # 8
├── data/                       # 本地数据（除 data/eval_results 外都被忽略）
│   ├── raw/test_corpus/*.md    # 10 篇对比实验语料（被忽略）
│   ├── index/faiss.faiss       # FAISS 索引（被忽略）
│   ├── index/faiss.pkl         # 与索引行号对应的 Chunk 列表（pickle，被忽略）
│   ├── eval_results/           # 评测结果 JSON（已入库，便于复现报告）
│   └── processed/              # 预留输出目录（当前为空）
└── logs/app.log                # 运行日志（被忽略）
```

`.venv/`、`.idea/`、`.pytest_cache/`、`.mypy_cache/`、`.coverage`、`__pycache__/` 都是本机产物，均已被忽略。

---

## 6. 配置项一览

| 变量 | 必填 | 默认值 | 校验规则 / 用途 |
| --- | --- | --- | --- |
| `DEEPSEEK_API_KEY` | 是 | — | 长度 ≥ 10、必须以 `sk-` 开头、首尾空白自动去除（问答用） |
| `ZHIPU_API_KEY` | 建索引/评测时必填 | 空 | 智谱开放平台密钥（embedding 用）；为空时 `build_index.py` 直接报错退出 1 |
| `MODEL` | 否 | `deepseek-chat` | 问答模型名 |
| `BASE_URL` | 否 | `https://api.deepseek.com` | 必须以 `http://` / `https://` 开头，末尾 `/` 自动去掉 |
| `TIMEOUT` | 否 | `30` | 浮点数，0 < 值 ≤ 300；填非数字会被拦下 |
| `MAX_RETRIES` | 否 | `4` | 整数，1 ≤ 值 ≤ 10（LLM 客户端重试次数） |

> Embedding 的模型名（`embedding-3`）、维度（1024）、base_url 与批量大小目前**写死在代码里**，没有对应环境变量。

---

## 7. 错误类型与重试策略

### 7.1 LLM（DeepSeek）

| 异常 | 触发条件 | 是否重试 | 等待 |
| --- | --- | --- | --- |
| `ConfigError` | key 缺失 / 校验不过 | 不发请求 | — |
| `LLMTimeoutError` | 超时 | 是 | 1, 2, 4 秒 + 抖动 |
| `LLMRateLimitError` | HTTP 429 | 是 | 10, 20, 40 秒 + 抖动 |
| `LLMServerError` | HTTP 5xx | 是 | 1, 2, 4 秒 + 抖动 |
| `LLMAuthError` | HTTP 401 / 403 | **否** | — |
| `LLMBadRequestError` | HTTP 400 | **否** | — |
| `LLMInsufficientQuotaError` | HTTP 402 | **否** | — |
| `LLMUnknownError` | 其他未识别异常 | **否** | — |

### 7.2 Embedding（智谱）

| 情况 | 处理 |
| --- | --- |
| 401 / 403 | 立刻抛 `EmbeddingError`（提示检查智谱 Key），不重试 |
| 400 | 立刻抛（提示可能是 `dimensions` 不被支持等参数问题） |
| 429 / 5xx | 最多尝试 3 次，失败后等待 1、2 秒再试 |
| 超时 | 最多尝试 3 次，失败后等待 1、2 秒再试 |
| 返回条数或维度不符 | 立刻抛 `EmbeddingError`（提示检查维度配置），不重试 |

> `EmbeddingError` 定义在 `core/embedding.py`，**没有**并入 `AppError` 体系，这是当前的一处设计不一致。

---

## 8. 常见问题

**控制台中文乱码？**
用 `run.bat`（内部 `chcp 65001`），或先 `chcp 65001`，或设 `$env:PYTHONIOENCODING = "utf-8"`。

**返回 401？**
`.env` 里还是占位符，或 key 已失效。注意 `TIMEOUT`/`MAX_RETRIES` 填错会报「配置校验失败」。

**`build_index.py` 说没有 `ZHIPU_API_KEY`？**
向量化用的是智谱，不是 DeepSeek。去 `.env` 加 `ZHIPU_API_KEY=...`；只做问答可以用 DeepSeek 的 key。

**`eval_retrieval.py` 提示找不到索引？**
先跑 `python scripts/build_index.py` 生成 `data/index/faiss.faiss` 与 `faiss.pkl`。索引被 `.gitignore` 忽略，新克隆的仓库必须自己建。

**Recall@5 是 100%，是不是检索很完美？**
不是。30 条可回答样本、10 篇一主题一文档，top-5 很容易覆盖金标，Recall@5 已饱和。真正有区分度的是 Recall@1、MRR 和 min_k：R0 为 70.0% / 0.842 / 4，R3 为 80.0% / 0.900 / 2。详见 [docs/retrieval-report-v2.md](docs/retrieval-report-v2.md)。

**为什么 top-3 里会混进不相关文档？**
单路向量召回在相近主题（咖啡 / 茶）之间会互相干扰；第 9 周增加了 BM25 + RRF 和 rerank。注意 rerank 只能重排候选，不能补回被 top-k 截掉的证据。

**索引文件能提交到仓库吗？**
不能，`data/index/` 被忽略。索引是由语料与模型决定的派生产物，换 embedding 模型或重新切块后必须重建。

**`faiss.pkl` 可以直接从网上下载来用吗？**
**不要**。它是 pickle 格式，加载任意来源的 pickle 等于执行任意代码；只加载自己 `build_index.py` 生成的文件。

**评测集是 25 条还是 50 条？**
目前 50 条：fact 18、multi_hop 12、unanswerable 10、trap 10，位置在 `eval/dataset.jsonl`。每条有 `gold_spans`、`gold_answer`、`should_abstain`。

**`pytest` 有用例报 `PermissionError`？**
少数用例用 `tmp_path` 写临时目录；在权限受限的沙箱里会被拒，普通终端下 118 个用例全部通过。

**`core/prompts.py` 是空的？**
不是。现在包含 RAG 的 system prompt、引用编号规则、拒答规则和 trap 判断顺序（prompt v2）。

---

## 9. 路线图与评测现状

### 9.1 路线图

| 阶段 | 内容 | 状态    |
| --- | --- |-------|
| 第 1 阶段 | 环境、跑通 API、配置校验、异常分类、重试、日志、命令行 | ✅ 已完成 |
| 第 5 周 | 文档解析与分块（markdown / pdf + 三种策略 + 对比实验 + 报告） | ✅ 已完成 |
| 第 6 周 | 向量化（智谱 embedding-3）+ FAISS 索引 + 检索 + Recall/MRR 报告 | ✅ 已完成 |
| 第 7 周 | 端到端问答 + 引用溯源 + 拒答 | ✅ 已完成 |
| 第 8 周 | 50 条评测集 + B0/B1/B2 基线 + LLM-as-judge | ✅ 已完成 |
| 第 9 周 | BM25 + RRF + rerank 消融、prompt v2、预算实验、报告 v2 | ✅ 已完成 |
| 第 10 周 | FastAPI / Streamlit / Docker / 交付文档 | ✅ 已完成 |
| 第 11 周 | 手搓 agent loop + 工具调用 | ⏳ 未开始 |
| 第 12 周 | workflow vs agent 对照实验 | ⏳ 未开始 |
| 第 13 周 | 全链路 trace 与失败分析 | ⏳ 未开始 |

### 9.2 评测现状（第 9 周终版，temperature=0.0）

| 项 | B0 纯模型 | B1 朴素 RAG | B2 完整系统 |
|---|---:|---:|---:|
| 成功率 | 65.0%（26/40） | 87.5%（35/40） | **90.0%（36/40）** |
| 拒答正确率 M3 | 0.0% | 80.0% | **90.0%** |
| 误拒率 M4 | 0.0% | 0.0% | 0.0% |
| Recall@5 | — | 100% | 100% |
| MRR | — | 0.84375 | 0.84375 |
| 引用准确率 M2 | — | — | null（本轮终版未重跑；上一轮 91.3%，84/92 仅作参考） |
| avg prompt token | 49.84 | 567.28 | 1668.68 |
| avg completion token | 201.24 | 92.58 | 83.38 |
| avg latency | 1532.16 ms | 733.98 ms | 810.54 ms |
| citation_count | 0 | 0 | 102 |

数据集：eval/dataset.jsonl（50 条：fact 18 / multi_hop 12 / unanswerable 10 / trap 10）。
指标定义见 [docs/metrics.md](docs/metrics.md)，完整分析见 [docs/eval-report-v2.md](docs/eval-report-v2.md)。

B2 相对 B1 只多对了 1 条 fact（+2.5pt），**不能宣称 B2 显著优于 B1**；50 条样本的方向性结论为主。

### 9.3 检索策略与消融

| 组 | 检索策略 | R@1 | R@3 | R@5 | MRR | min_k | 平均检索延迟 | 其中 rerank |
|---|---|---:|---:|---:|---|---:|---:|---:|
| R0 | dense | 70.0% | 96.7% | 100% | 0.842 | 4 | 549 ms | — |
| R1 | BM25 | 53.3% | 70.0% | 73.3% | 0.619 | 不可达（8 条未命中） | 0.21 ms | — |
| R2 | dense + BM25 + RRF | 66.7% | 86.7% | 96.7% | 0.784 | 不可达（q037 未命中） | 592 ms | — |
| R3 | R2 + rerank | 80.0% | 100% | 100% | 0.900 | 2 | 1268 ms | 641 ms |

结论：

- rerank 把 q037 从 top5 外捞回，R3 的 R@3/R@5 达到 100%，MRR 0.900；min_k 从 R0 的 4 降到 2。
- hybrid 本身没有超过 dense（R@5 96.7% vs 100%），这是负结果；R3 的提升来自精排，不是混合召回本身。
- 检索层的 R3 不等于生成层的最终方案：在 B2 上固定 top3 + rerank 后成功率为 85.0%，低于 B2 的 90.0%，因此终版保留 B2 top8 / 8000 tokens；详细负结果见 `docs/eval-report-v2.md` 第 7、8 节。

### 9.4 已知限制

- **样本小**：50 条样本、40 条可回答；5pt 大约只是 2 条题，不能做统计显著性结论。
- **同一批样本上调参**：R0–R3 和最终配置都在同一批 30 条可回答样本上比较；RRF `k=60`、`recall_k=20`、`top_k=5` 没有做多档系统搜索，存在过拟合风险。
- **单次温度结果**：终版是 `temperature=0.0` 单次；默认温度下曾出现 B2 95% / 87.5% 的波动，不能挑最高值。
- **judge 不是人工真值**：judge 固定 `deepseek-chat`，人工抽检只有 10 条；M2 在终版未重跑，`citation_precision=null`，旧 91.3%（84/92）仅作参考。
- **M5 口径**：Recall@5 是原始检索 top5，不是 rerank 后的 top3；`abstained` 规则偏保守，q028 实质拒答但 M3 未识别。
- **prompt 风险**：q021 曾在默认温度下被“纠错规则”误伤；prompt v2 的规则不是对所有查询都安全。
- **rerank 成本**：只试了一个智谱 rerank 模型；R3 平均检索延迟 1268 ms，其中 rerank 641 ms；B2R 的延迟没有比 B2 更低。
- **语料与索引**：10 篇一主题一文档，`data/raw`、`data/index` 不入库，新克隆仓库需要重建；`faiss.pkl` 只能加载可信来源。
- **其他**：PDF 页码未打通；`EmbeddingError` 未并入 `AppError`；无流式、无多轮、无 Agent；日志会记录提问原文。

---

## 10. 技术选型与取舍

- **pydantic v2 建模**：配置、文档、块、分块参数统一建模，自动校验 + IDE 补全；后续引用与评测样本可复用同一套模型。
- **pypdf 而不是 pdfplumber**：轻量、纯 Python，普通文本型 PDF 能保留换行与符号；第 5 周只需要文本与页码。多栏排版或扫描件再考虑换（届时需要 OCR 或版面分析）。
- **自研三种分块器 + 短块合并**：代码量小、行为可读、便于写不变量测试（块文本必须等于原文区间）。`merge_short_chunks` 用「<100 字就与下一块合并（不超过 chunk_size）」来压碎片。
- **智谱 `embedding-3`（1024 维）**：支持中文、支持自定义维度；按 64 条/批调用，便于控制请求数。
- **FAISS `IndexFlatIP` + L2 归一化**：归一化后内积等价余弦相似度；当前只有 81 块，精确检索足够，不需要 ANN/HNSW，也避免引入额外近似误差。
- **评测用「字符区间」金标**：不绑定 `chunk_id`，换分块策略仍可复用评测集；命中判定为半开区间相交。
- **关闭 SDK 重试**：只保留项目层的一套退避策略，避免两层重试把一次失败放大成 9 次请求。
- **代理指标 + 诚实声明**：分块阶段用截断率等启发式指标，检索阶段用 Recall/MRR，但两份报告都明确写出「指标饱和 / 不能外推」的局限。
- **RRF 而不是分数加权**：BM25 分数无界、余弦在 [-1,1]，量纲不可比；RRF 只用排名，避免先做归一化。
- **自实现 BM25**：需要中文分词和自定义词典，直接控制 `jieba` 词边界，便于解释和测试；代价是要自己维护停用词和 `k1/b`。
- **rerank 用包装器**：`recall_k` 与 `top_k` 分离，不把 rerank 塞进 Retriever 内部；能单独测“精排收益”。
- **prompt v2**：第 8 周 6 条 B2 失败中 5 条在生成层，因此先改“trap 判断顺序 / 禁止先答后拒”，而不是继续换检索器；代价是 prompt token 增加、存在纠错误伤风险。
- **温度固定 0.0**：同一批 50 条在默认温度下出现明显波动；终版统一温度保证 B0/B1/B2 比较更公平，但单次结果仍不是置信区间。
- **judge 固定模型**：judge 是测量工具，不是待优化对象；固定 `deepseek-chat` + JSON prompt + 重试，减少评分口径漂移。
- **详细决策记录**：见 [DECISIONS.md](DECISIONS.md)。

---

## 11. 许可证

本项目基于 [MIT 许可证](LICENSE) 开源。

---

**文档说明**：本 README 只描述仓库中**已存在**的代码；命令与输出于 2026-12-20 前后在本机核对（`pytest` 118 个用例通过、`mypy .` 71 个文件零错误、`eval_retrieval` 的 R0–R3 结果见 `docs/retrieval-report-v2.md`）。早期第 6 周的分块矩阵以 `docs/chunking-report.md` 和脚本重跑为准。
