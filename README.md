# Agent Backend + Chat UI

本项目当前包含：
- FastAPI 后端入口：`backend/main.py`
- LangGraph Agent：`backend/agent/agent.py`，节点、状态和工具拆分在 `backend/agent/` 下
- 本地 RAG、网页搜索、单细胞分析、多模态问答工具链
- 登录、会话管理、长短期记忆与前端工作台

## 1. 目录说明

- `backend/main.py`：API 入口、SSE 流式输出、会话与工作台接口。
- `backend/agent/agent.py`：LangGraph 图结构入口；`backend/agent/agent_nodes.py`、`agent_state.py`、`agent_tools.py` 保留原脚本名并拆分节点、状态和工具。
- `backend/tools/`：LLM、RAG、Web Search、单细胞分析工具。
- `backend/memory/`：Redis 短期记忆、LangGraph checkpoint、Qdrant 长期记忆、policy/scoring/retrieval/context/audit/user controls。
- `backend/tools/RAG_build_index.py`：重建本地知识库 BM25 + 向量索引。
- `frontend/`：聊天 UI。

## 2. 环境准备

```bash
conda activate agent
pip install -r requirements.txt
```

如果启用了 Redis 短期记忆，需要先确保本机 Redis 可用。最简单的方式是直接启动：

```bash
redis-server
```

## 3. 配置项

通过环境变量按需覆盖默认配置。当前真实运行至少要关注这几组变量：

- Qwen / DashScope OpenAI 兼容接口：
  - `QWEN_API_KEY`
  - `QWEN_BASE_URL`（例如 `https://dashscope.aliyuncs.com/compatible-mode/v1`）
  - `QWEN_MODEL`
  - `QWEN_ROUTER_MODEL`（可选，路由模型覆盖）
  - `QWEN_ANALYSIS_MODEL`（可选，工具与最终回答模型覆盖）
  - `EMBEDDING_MODEL_PATH`
  - `RERANK_MODEL_PATH`
- Web Search：
  - `SERPER_API_KEY`
- 记忆系统：
  - `REDIS_URL`
  - `SHORT_TERM_TTL_SECONDS`
  - `SHORT_TERM_MAX_MESSAGES`
  - `SHORT_TERM_SUMMARY_THRESHOLD`
  - `LONG_TERM_TOP_K`
  - `SEMANTIC_QDRANT_PATH`
  - `SEMANTIC_MEMORY_COLLECTION`
  - `MEMORY_EMBEDDING_MODEL_PATH`
- 行为控制：
  - `AGENT_SHORT_TERM_MAX_MESSAGES`
  - `AGENT_SHORT_TERM_SUMMARY_THRESHOLD`
  - `AGENT_LONG_TERM_TOP_K`
  - `AGENT_ENABLE_PROFILE_MEMORY`
  - `AGENT_ENABLE_SEMANTIC_MEMORY`
  - `AGENT_MULTI_QUERY_COUNT`
  - `AGENT_RAG_CONFIDENCE_THRESHOLD`
  - `AGENT_MAX_GRAPH_STEPS`
  - `AGENT_MAX_LLM_GENERATION_CALLS`
- 知识库上传限制：
  - `AGENT_KNOWLEDGE_UPLOAD_ALLOWED_SUFFIXES`（默认 `.docx,.markdown,.md,.pdf,.txt`）
  - `AGENT_KNOWLEDGE_UPLOAD_MAX_FILES`（默认 `10`）
  - `AGENT_KNOWLEDGE_UPLOAD_MAX_FILE_SIZE_BYTES`（默认 `52428800`）
  - `AGENT_KNOWLEDGE_UPLOAD_TOTAL_QUOTA_BYTES`（默认 `1073741824`）
  - `AGENT_KNOWLEDGE_UPLOAD_LOCK_TIMEOUT_SECONDS`（默认 `10`）

说明：
- Web Search 不再内置默认密钥；未配置 `SERPER_API_KEY` 时会直接报错并返回统一工具错误结果。
- 短期记忆与 LangGraph checkpoint 使用 Redis；长期记忆摘要写入本地 Qdrant，不再依赖关系型数据库。

## 4. 启动服务

```bash
./start.sh
```

开发时如需热重载：

```bash
./start.sh --host 0.0.0.0 --port 8000 --reload
```

默认只会在退出时关闭本次 `./start.sh` 自己启动的 Redis；如果需要连启动前已经存在的 Redis 也一起关闭：

```bash
AGENT_STOP_EXISTING_SERVICES_ON_EXIT=1 ./start.sh
```

浏览器访问：`http://127.0.0.1:8000/`

LLM 通过 `QWEN_BASE_URL` 指向的 OpenAI 兼容接口调用；`start.sh` 不再启动或管理本地 vLLM 进程。当前配置可写入项目根目录 `.env`，也可以在启动前通过环境变量导出。

## 5. 重建本地知识库索引

```bash
python -m backend.tools.RAG_build_index
```

该脚本会：
- 解析 `data/local_knowledge/`
- 生成 `data/local_knowledge_index/bm25.pkl`
- 用 Qdrant 管理 dense 向量：`data/local_knowledge_index/qdrant` / collection `local_knowledge_chunks`
- 刷新 `data/local_knowledge_index/chunks.jsonl`

全局知识库只服务 `data/local_knowledge/`。用户在会话里普通上传的 PDF 只作为会话附件保存，不会自动构建 session RAG index，也不会混进全局知识库。只有当用户明确要求“上传/加入/保存到本地知识库”时，后端才会把该 PDF 复制到 `data/local_knowledge/`；复制后需要重建全局索引，RAG 才能检索到它。

`POST /api/workspace/knowledge/files` 会先执行上传校验：文件数不能超过 `AGENT_KNOWLEDGE_UPLOAD_MAX_FILES`，单文件不能超过 `AGENT_KNOWLEDGE_UPLOAD_MAX_FILE_SIZE_BYTES`，后缀必须在 `AGENT_KNOWLEDGE_UPLOAD_ALLOWED_SUFFIXES` 白名单内，且写入后 `data/local_knowledge/` 总大小不能超过 `AGENT_KNOWLEDGE_UPLOAD_TOTAL_QUOTA_BYTES`。校验和写入在同一个文件锁内执行，避免并发上传绕过目录配额。

Markdown、TXT、代码转 Markdown 等非 PDF RAG 文件仍使用会话临时目录：

```text
data/users/<user_id>/sessions/<session_id>/uploads/
data/users/<user_id>/sessions/<session_id>/tmp/rag_index/
```

也就是说，同一个 session 后续继续提问时，可以复用该 session 的非 PDF 临时 RAG index；没有 session 临时 RAG 文件时，才使用全局 `data/local_knowledge_index/`。

## 6. 工具返回协议

RAG、Web Search、单细胞分析在 Agent 内部统一保存为同一类 `tool_result` dict，至少包含：

```json
{
  "status": "ok",
  "tool_name": "local_knowledge_base",
  "answer": "...",
  "artifacts": [],
  "references": [],
  "metrics": {},
  "meta": {}
}
```

说明：
- `status`：`ok` 或 `error`。
- `tool_name`：例如 `local_knowledge_base`、`web_search`、`single_cell_analysis`。
- `answer`：工具可读摘要或证据文本。
- `artifacts`：PDF、图片、表格裁剪等可下载/可展示产物。
- `references`：RAG chunk、网页链接等引用来源。
- `metrics`：耗时、命中数量、chunk 数量等。
- `meta`：索引目录、检索参数、输入文件等调试信息。

## 7. 会话与记忆

- 登录接口：`POST /api/auth/login`
- 会话列表：`GET /api/users/{user_id}/sessions`
- 会话详情：`GET /api/users/{user_id}/sessions/{session_id}`
- 提交消息：`POST /api/agent/submit`
- 清理短期记忆：`POST /api/users/{user_id}/workspace/memory/clear`
- 查看长期记忆：`GET /api/users/{user_id}/memory`
- 删除单条记忆：`DELETE /api/users/{user_id}/memory/{memory_id}`
- 语义忘记：`POST /api/users/{user_id}/memory/forget`
- 记忆开关：`GET/PUT /api/users/{user_id}/memory/settings`

默认会话目录：

```text
data/users/<user_id>/sessions/<session_id>/
```

## 8. 最小校验

```bash
python -m py_compile backend/main.py backend/agent/agent.py backend/agent/agent_nodes.py backend/memory/manager.py
```

然后至少手工验证：

1. 登录后连续发送两条消息，确认仍在同一会话。
2. 上传图片、PDF、h5ad，确认各自路由正确。
3. 本地知识库无证据时，确认会自动回退到网页搜索。
4. Redis 关闭时，确认记忆层会报清晰错误而不是静默失效。
