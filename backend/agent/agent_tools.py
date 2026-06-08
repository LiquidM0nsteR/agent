from __future__ import annotations

import ast
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from langchain_core.tools import StructuredTool

from .metrics import extract_token_usage
from .agent_state import (
    AgentState,
    BuildRAGIndexInput,
    LocalRAGInput,
    ModelInferenceInput,
    SingleCellAnalysisInput,
    WebSearchInput,
)
from ..tools.LLM import get_chat_model
from ..tools.RAG import build_rag_index, run_rag
from ..tools.SC import run_sc_analysis_query
from ..tools.Web import web_search


_WEB_PARAM_NAMES = ("k", "search_type", "freshness", "gl", "hl", "location")
_SINGLE_CELL_PARAM_NAMES = (
    "h5ad_path",
    "analysis_request",
    "need_batch_correction",
    "need_gene_corr",
    "deep_analysis",
    "gene_list",
    "context_length",
    "n_hvg",
    "cluster_resolution",
    "str_batch",
    "batch_size",
    "gene_corr_thr",
    "gene_corr_topk",
)


def _extract_explicit_argument_text(user_input: str, field_name: str, stop_names: tuple[str, ...]) -> str:
    # 保留用户明确要求“参数写成”的原文，避免 LLM 规整空格或把文本塞进 JSON。
    stop_pattern = "|".join(re.escape(name) for name in stop_names)
    pattern = (
        rf"{re.escape(field_name)}\s*(?:参数)?\s*(?:必须)?\s*"
        rf"(?:(?:写成|使用|设为)\s*(?:：|:)?|=|：|:)\s*"
        rf"(.+?)(?=(?:，|,)\s*(?:{stop_pattern})\s*(?:=|使用|写成|参数|：|:)|。|$)"
    )
    match = re.search(pattern, user_input, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ""


def _parse_json_object(value: Any) -> dict[str, Any]:
    # 参数解析 LLM 偶尔把 JSON 放进 analysis_request，这里把它还原成参数字典。
    text = str(value or "").strip()
    if not text:
        return {}
    candidates = [text]
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def _coerce_gene_list(value: Any) -> list[str]:
    # 将 JSON/Python list 或逗号分隔文本统一成基因名列表。
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value or "").strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            parsed = []
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    return [item.strip().strip("'\"") for item in re.split(r"[,，]", text) if item.strip().strip("'\"")]


def _extract_bool_argument(user_input: str, field_name: str) -> bool | None:
    pattern = rf"{re.escape(field_name)}\s*=\s*(true|false|1|0|yes|no)"
    match = re.search(pattern, user_input, flags=re.IGNORECASE)
    if not match:
        return None
    return match.group(1).lower() in {"true", "1", "yes"}


def _extract_float_argument(user_input: str, field_name: str) -> float | None:
    pattern = rf"{re.escape(field_name)}\s*=\s*([0-9]+(?:\.[0-9]+)?)"
    match = re.search(pattern, user_input, flags=re.IGNORECASE)
    return float(match.group(1)) if match else None


def _normalize_single_cell_arguments(arguments: dict[str, Any], user_input: str) -> dict[str, Any]:
    # 单细胞工具参数以显式字段为准，JSON 草稿只用于补齐缺失字段。
    normalized = dict(arguments or {})
    parsed = _parse_json_object(normalized.get("analysis_request"))
    explicit_request = _extract_explicit_argument_text(user_input, "analysis_request", _SINGLE_CELL_PARAM_NAMES)
    explicit_h5ad = _extract_explicit_argument_text(user_input, "h5ad_path", _SINGLE_CELL_PARAM_NAMES)
    if explicit_h5ad:
        normalized["h5ad_path"] = explicit_h5ad
    if parsed:
        gene_list = _coerce_gene_list(parsed.get("gene_list") or parsed.get("target_genes"))
        if gene_list and not _coerce_gene_list(normalized.get("gene_list")):
            normalized["gene_list"] = gene_list
        for source_key, target_key in (("need_gene_corr", "need_gene_corr"), ("check_gene_correlation", "need_gene_corr"), ("need_batch_correction", "need_batch_correction"), ("deep_analysis", "deep_analysis")):
            if source_key in parsed and bool(parsed[source_key]) and not bool(normalized.get(target_key)):
                normalized[target_key] = True
        if parsed.get("cluster_resolution") is not None and not float(normalized.get("cluster_resolution") or 0.0):
            normalized["cluster_resolution"] = float(parsed["cluster_resolution"])
        if parsed.get("analysis_request"):
            normalized["analysis_request"] = str(parsed["analysis_request"])
    user_gene_list_match = re.search(r"gene_list\s*=\s*(\[[^\]]*\])", user_input, flags=re.IGNORECASE)
    user_gene_list = _coerce_gene_list(user_gene_list_match.group(1)) if user_gene_list_match else []
    if user_gene_list:
        normalized["gene_list"] = user_gene_list
    for field in ("need_gene_corr", "need_batch_correction", "deep_analysis"):
        explicit_bool = _extract_bool_argument(user_input, field)
        if explicit_bool is not None:
            normalized[field] = explicit_bool
    explicit_resolution = _extract_float_argument(user_input, "cluster_resolution")
    if explicit_resolution is not None:
        normalized["cluster_resolution"] = explicit_resolution
    if explicit_request:
        normalized["analysis_request"] = explicit_request
    elif parsed and str(arguments.get("analysis_request") or "").strip().startswith("{"):
        genes = _coerce_gene_list(normalized.get("gene_list"))
        if genes and bool(normalized.get("need_gene_corr")):
            request = f"检查 {', '.join(genes)} 在 scweb 数据中的表达相关性"
            if parsed.get("report_main_cell_clusters") or "主要细胞群" in user_input:
                request += "，并报告主要细胞群信号"
            normalized["analysis_request"] = request
    normalized["gene_list"] = _coerce_gene_list(normalized.get("gene_list"))
    return normalized


def normalize_tool_arguments(tool_name: str, arguments: dict[str, Any], user_input: str) -> dict[str, Any]:
    # 工具调用前做轻量规范化，保证显式用户参数优先于 LLM 的自由改写。
    normalized = dict(arguments or {})
    if tool_name == "web_search":
        explicit_query = _extract_explicit_argument_text(user_input, "query", _WEB_PARAM_NAMES)
        if explicit_query:
            normalized["query"] = explicit_query
    if tool_name == "single_cell_analysis":
        normalized = _normalize_single_cell_arguments(normalized, user_input)
    return normalized


class AgentToolRecorder:
    def __init__(self, max_tool_text_chars: int = 5000) -> None:
        self.max_tool_text_chars = int(max_tool_text_chars)

    def ensure_state_containers(self, state: AgentState) -> None:
        state.setdefault("steps", [])
        state.setdefault("step_records", [])
        state.setdefault("observations", [])
        state.setdefault("tool_results", {})
        state.setdefault("current_tool_results", {})
        state.setdefault("llm_traces", [])
        state.setdefault("retry_count", 0)

    def node_tool_name(self, node: str) -> str:
        mapping = {
            "RAG": "local_knowledge_base",
            "RAGIndex": "build_local_rag_index",
            "WebSearch": "web_search",
            "scAnalysis": "single_cell_analysis",
            "ModelInference": "model_inference",
            "ReActAgent": "function_calling",
            "FinalNode": "direct_llm",
        }
        return mapping.get(node, node)

    def node_tool_key(self, node: str) -> str:
        mapping = {
            "RAG": "rag",
            "RAGIndex": "rag_index",
            "WebSearch": "web_search",
            "scAnalysis": "sc_analysis",
            "ModelInference": "model_inference",
        }
        return mapping.get(node, node)

    def record_step(self, state: AgentState, node: str, detail: str, started_at: float) -> None:
        self.ensure_state_containers(state)
        if node not in state["steps"]:
            state["steps"].append(node)
        state["step_records"].append(
            {
                "node": node,
                "detail": detail,
                "tool_name": self.node_tool_name(node),
                "elapsed_ms": round((time.perf_counter() - started_at) * 1000, 2),
                "turn_id": state["current_turn_id"],
                "metadata": {"turn_id": state["current_turn_id"]},
            }
        )

    def summarize_result(self, result: dict[str, Any]) -> str:
        answer = str(result.get("answer") or result.get("message") or result.get("content") or "")
        normalized = " ".join(answer.split())
        if len(normalized) > 600:
            return normalized[:600].rstrip() + "..."
        return normalized

    def record_tool_result(self, state: AgentState, node: str, result: dict[str, Any]) -> None:
        self.ensure_state_containers(state)
        status = str(result.get("status") or "ok").lower()
        observation = {
            "node": node,
            "ok": status == "ok",
            "error": "" if status == "ok" else str(result.get("message") or ""),
            "tool_name": result.get("tool_name") or self.node_tool_name(node),
            "summary": self.summarize_result(result),
            "turn_id": state["current_turn_id"],
            "metadata": {"turn_id": state["current_turn_id"]},
        }
        key = self.node_tool_key(node)
        state["observations"].append(observation)
        state["tool_results"][key] = result
        state["current_tool_results"][key] = result
        state["current_tool_results_turn_id"] = state["current_turn_id"]

    def record_tool_error(
        self,
        state: AgentState,
        node: str,
        query: str,
        args: dict[str, Any],
        exc: Exception,
        started_at: float,
    ) -> dict[str, Any]:
        tool_name = self.node_tool_name(node)
        result = {
            "status": "error",
            "tool_name": tool_name,
            "query": query,
            "answer": "",
            "message": str(exc),
            "local_answer": "",
            "references": [],
            "artifacts": [],
            "metrics": {"tool_ms": round((time.perf_counter() - started_at) * 1000, 2)},
            "meta": {
                "exception_type": type(exc).__name__,
                "node": node,
                "args": args,
            },
        }
        self.record_step(state, node, f"tool_error={type(exc).__name__}: {exc}", started_at)
        self.record_tool_result(state, node, result)
        return result

    def compact_json(self, data: Any) -> str:
        payload = json.dumps(data, ensure_ascii=False, default=str)
        if len(payload) > self.max_tool_text_chars:
            return payload[: self.max_tool_text_chars - 3] + "..."
        return payload


class AgentToolkit:
    def __init__(self, recorder: AgentToolRecorder | None = None) -> None:
        self.recorder = recorder or AgentToolRecorder()
        self.bound_state: AgentState | None = None

    def bind_state(self, state: AgentState) -> None:
        if not isinstance(state, dict):
            raise RuntimeError("Agent toolkit can only bind a LangGraph state dictionary.")
        state.setdefault("tool_results", {})
        state.setdefault("current_tool_results", {})
        state.setdefault("observations", [])
        self.bound_state = state

    def active_state(self) -> AgentState:
        state = self.bound_state
        if state is None:
            raise RuntimeError("Agent tool called without an active LangGraph state.")
        if not isinstance(state, dict):
            raise RuntimeError("Agent tool context contains an invalid state object.")
        return state

    def build_local_rag_index(self, clean: bool = True) -> str:
        state = self.active_state()
        started = time.perf_counter()
        try:
            result = build_rag_index(
                knowledge_base_path=state.get("knowledge_base_path", ""),
                index_dir=state.get("rag_index_dir", ""),
                clean=bool(clean),
            )
        except Exception as exc:
            result = self.recorder.record_tool_error(state, "RAGIndex", "build local RAG index", {"clean": clean}, exc, started)
            return self.recorder.compact_json(result)
        self.recorder.record_step(state, "RAGIndex", "Built local RAG index.", started)
        self.recorder.record_tool_result(state, "RAGIndex", dict(result))
        return self.recorder.compact_json(result)

    def local_knowledge_base(self, query: str, files: list[str] | None = None) -> str:
        state = self.active_state()
        started = time.perf_counter()
        try:
            result = run_rag(
                query=query,
                knowledge_base_path=state.get("knowledge_base_path", ""),
                index_dir=state.get("rag_index_dir", ""),
                files=list(files or []) or None,
            )
        except Exception as exc:
            result = self.recorder.record_tool_error(state, "RAG", query, {"query": query, "files": list(files or [])}, exc, started)
            return self.recorder.compact_json(result)
        payload = result if isinstance(result, dict) else {"status": "ok", "tool_name": "local_knowledge_base", "answer": str(result)}
        self.recorder.record_step(state, "RAG", f"query={query}", started)
        self.recorder.record_tool_result(state, "RAG", dict(payload))
        return self.recorder.compact_json(payload)

    def search_web(
        self,
        query: str,
        k: int = 6,
        search_type: str = "search",
        freshness: str = "",
        gl: str = "us",
        hl: str = "en",
    ) -> str:
        state = self.active_state()
        started = time.perf_counter()
        args = normalize_tool_arguments("web_search", {"query": query, "k": k, "search_type": search_type, "freshness": freshness, "gl": gl, "hl": hl}, state.get("user_input", ""))
        query = str(args.get("query") or "")
        k = int(args.get("k") or 6)
        search_type = str(args.get("search_type") or "search")
        freshness = str(args.get("freshness") or "")
        gl = str(args.get("gl") or "us")
        hl = str(args.get("hl") or "en")
        try:
            result = web_search(
                query=query,
                k=k,
                search_type=search_type,
                gl=gl,
                hl=hl,
                freshness=freshness or None,
                return_json=True,
                include_raw=False,
            )
        except Exception as exc:
            result = self.recorder.record_tool_error(state, "WebSearch", query, args, exc, started)
            return self.recorder.compact_json(result)
        self.recorder.record_step(state, "WebSearch", f"query={query}", started)
        self.recorder.record_tool_result(state, "WebSearch", dict(result))
        return self.recorder.compact_json(result)

    def single_cell_analysis(
        self,
        h5ad_path: str,
        analysis_request: str,
        need_batch_correction: bool = False,
        need_gene_corr: bool = False,
        deep_analysis: bool = False,
        gene_list: list[str] | None = None,
        context_length: int = 0,
        n_hvg: int = 0,
        cluster_resolution: float = 0.0,
        str_batch: str = "",
        batch_size: int = 0,
        gene_corr_thr: float = 0.0,
        gene_corr_topk: int = 0,
    ) -> str:
        state = self.active_state()
        started = time.perf_counter()
        args = normalize_tool_arguments(
            "single_cell_analysis",
            {
                "h5ad_path": h5ad_path,
                "analysis_request": analysis_request,
                "need_batch_correction": bool(need_batch_correction),
                "need_gene_corr": bool(need_gene_corr),
                "deep_analysis": bool(deep_analysis),
                "gene_list": list(gene_list or []),
                "context_length": int(context_length or 0),
                "n_hvg": int(n_hvg or 0),
                "cluster_resolution": float(cluster_resolution or 0.0),
                "str_batch": str(str_batch or ""),
                "batch_size": int(batch_size or 0),
                "gene_corr_thr": float(gene_corr_thr or 0.0),
                "gene_corr_topk": int(gene_corr_topk or 0),
            },
            state.get("user_input", ""),
        )
        h5ad_path = str(args.get("h5ad_path") or "")
        analysis_request = str(args.get("analysis_request") or "")
        need_batch_correction = bool(args.get("need_batch_correction"))
        need_gene_corr = bool(args.get("need_gene_corr"))
        deep_analysis = bool(args.get("deep_analysis"))
        gene_list = _coerce_gene_list(args.get("gene_list"))
        context_length = int(args.get("context_length") or 0)
        n_hvg = int(args.get("n_hvg") or 0)
        cluster_resolution = float(args.get("cluster_resolution") or 0.0)
        str_batch = str(args.get("str_batch") or "")
        batch_size = int(args.get("batch_size") or 0)
        gene_corr_thr = float(args.get("gene_corr_thr") or 0.0)
        gene_corr_topk = int(args.get("gene_corr_topk") or 0)
        args["gene_list"] = gene_list
        path = Path(h5ad_path).expanduser()
        sc_settings = dict(state.get("workspace_settings", {}) or {})
        sc_settings["single_cell_need_batch_correction"] = need_batch_correction
        sc_settings["single_cell_need_gene_corr"] = need_gene_corr
        sc_settings["single_cell_deep_analysis"] = deep_analysis
        sc_settings["single_cell_gene_list"] = [str(item) for item in gene_list]
        if context_length > 0:
            sc_settings["single_cell_context_length"] = context_length
        if n_hvg > 0:
            sc_settings["single_cell_n_hvg"] = n_hvg
        if cluster_resolution > 0.0:
            sc_settings["single_cell_cluster_resolution"] = cluster_resolution
        if str_batch.strip():
            sc_settings["single_cell_batch_key"] = str_batch.strip()
        if batch_size > 0:
            sc_settings["single_cell_batch_size"] = batch_size
        if gene_corr_thr > 0.0:
            sc_settings["single_cell_gene_corr_thr"] = gene_corr_thr
        if gene_corr_topk > 0:
            sc_settings["single_cell_gene_corr_topk"] = gene_corr_topk
        try:
            payload = SimpleNamespace(
                user_id=state["user_id"],
                session_id=state["session_id"],
                user_text=analysis_request,
                workspace_settings=sc_settings,
                attachments=[
                    {
                        "name": path.name,
                        "kind": "h5ad",
                        "content_type": "application/octet-stream",
                        "path": str(path),
                        "size_bytes": path.stat().st_size,
                    }
                ],
            )
            result = run_sc_analysis_query(payload)
        except Exception as exc:
            result = self.recorder.record_tool_error(state, "scAnalysis", analysis_request, args, exc, started)
            return self.recorder.compact_json(result)
        self.recorder.record_step(state, "scAnalysis", f"h5ad={h5ad_path}; args={args}", started)
        self.recorder.record_tool_result(state, "scAnalysis", dict(result))
        return self.recorder.compact_json(result)

    def model_inference(self, prompt: str, context: str = "") -> str:
        state = self.active_state()
        started = time.perf_counter()
        settings = state.get("workspace_settings") or {}
        try:
            llm = get_chat_model(
                "analysis",
                temperature=float(settings.get("temperature", 0.2)),
                max_tokens=int(settings.get("max_new_tokens", 1024)),
            )
            response = llm.invoke(f"Context:\n{context or '(empty)'}\n\nPrompt:\n{prompt}")
            answer = str(getattr(response, "content", response) or "")
            token_usage = extract_token_usage(response)
            result = {
                "status": "ok",
                "tool_name": "model_inference",
                "query": prompt,
                "answer": answer,
                "message": answer,
                "local_answer": answer,
                "references": [],
                "artifacts": [],
                "metrics": {
                    "tool_ms": round((time.perf_counter() - started) * 1000, 2),
                    "token_usage": token_usage,
                },
                "meta": {},
            }
        except Exception as exc:
            result = self.recorder.record_tool_error(state, "ModelInference", prompt, {"prompt": prompt, "context": context}, exc, started)
            return self.recorder.compact_json(result)
        self.recorder.record_step(state, "ModelInference", "LLM model inference.", started)
        self.recorder.record_tool_result(state, "ModelInference", result)
        return self.recorder.compact_json(result)

    def langchain_tool_registry(self) -> dict[str, StructuredTool]:
        tools = [
            StructuredTool.from_function(
                func=self.build_local_rag_index,
                name="build_local_rag_index",
                description="当本地 RAG 索引缺失或过期时，先构建或重建本地 RAG 索引。",
                args_schema=BuildRAGIndexInput,
            ),
            StructuredTool.from_function(
                func=self.local_knowledge_base,
                name="local_knowledge_base",
                description="从本地知识库文件和上传文档中检索证据。",
                args_schema=LocalRAGInput,
            ),
            StructuredTool.from_function(
                func=self.search_web,
                name="web_search",
                description="通过 Serper 搜索外部、近期或在线信息。",
                args_schema=WebSearchInput,
            ),
            StructuredTool.from_function(
                func=self.single_cell_analysis,
                name="single_cell_analysis",
                description="运行单细胞 h5ad 分析流程并生成报告产物。",
                args_schema=SingleCellAnalysisInput,
            ),
            StructuredTool.from_function(
                func=self.model_inference,
                name="model_inference",
                description="基于给定上下文调用配置的 LLM 做聚焦推理。",
                args_schema=ModelInferenceInput,
            ),
        ]
        return {tool.name: tool for tool in tools}

    def tool_selection_descriptions(self) -> str:
        # 第一步使用：只给 LLM 展示函数名和函数用途，不展示参数 schema。
        rows = []
        for tool in self.langchain_tool_registry().values():
            rows.append(f"- {tool.name}: {tool.description}")
        return "\n".join(rows)

    def selected_tool_parameter_descriptions(self, names: list[str]) -> str:
        # 第二步使用：只给 LLM 展示已选函数的参数 schema，用于生成 arguments JSON。
        tool_by_name = self.langchain_tool_registry()
        sections = []
        for name in names:
            tool = tool_by_name[str(name)]
            args_schema = getattr(tool, "args_schema", None)
            parameters: dict[str, Any] = {}
            if args_schema is not None:
                if hasattr(args_schema, "model_json_schema"):
                    parameters = args_schema.model_json_schema()
                else:
                    parameters = args_schema.schema()
            sections.append(
                json.dumps(
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": parameters,
                    },
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            )
        return "\n\n".join(sections)

    def as_langchain_tools(self, names: list[str] | None = None) -> list[StructuredTool]:
        tool_by_name = self.langchain_tool_registry()
        if names is None:
            return list(tool_by_name.values())
        return [tool_by_name[str(name)] for name in names]
