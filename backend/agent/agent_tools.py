from __future__ import annotations

import json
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
            "ReActAgent": "create_agent",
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
                history=(state.get("memory_context") or {}).get("short_term_messages", []),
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
        args = {"query": query, "k": k, "search_type": search_type, "freshness": freshness, "gl": gl, "hl": hl}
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
        path = Path(h5ad_path).expanduser()
        sc_settings = dict(state.get("workspace_settings", {}) or {})
        sc_settings["single_cell_need_batch_correction"] = bool(need_batch_correction)
        sc_settings["single_cell_need_gene_corr"] = bool(need_gene_corr)
        sc_settings["single_cell_deep_analysis"] = bool(deep_analysis)
        sc_settings["single_cell_gene_list"] = [str(item) for item in list(gene_list or [])]
        if int(context_length or 0) > 0:
            sc_settings["single_cell_context_length"] = int(context_length)
        if int(n_hvg or 0) > 0:
            sc_settings["single_cell_n_hvg"] = int(n_hvg)
        if float(cluster_resolution or 0.0) > 0.0:
            sc_settings["single_cell_cluster_resolution"] = float(cluster_resolution)
        if str(str_batch or "").strip():
            sc_settings["single_cell_batch_key"] = str(str_batch).strip()
        if int(batch_size or 0) > 0:
            sc_settings["single_cell_batch_size"] = int(batch_size)
        if float(gene_corr_thr or 0.0) > 0.0:
            sc_settings["single_cell_gene_corr_thr"] = float(gene_corr_thr)
        if int(gene_corr_topk or 0) > 0:
            sc_settings["single_cell_gene_corr_topk"] = int(gene_corr_topk)
        args = {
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
        }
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
                cache=False,
            )
            response = llm.invoke(f"Context:\n{context or '(empty)'}\n\nPrompt:\n{prompt}")
            answer = str(getattr(response, "content", response) or "")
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

    def as_langchain_tools(self) -> list[StructuredTool]:
        return [
            StructuredTool.from_function(
                func=self.build_local_rag_index,
                name="build_local_rag_index",
                description="Build or rebuild the local RAG index before local retrieval when the index is missing or stale.",
                args_schema=BuildRAGIndexInput,
            ),
            StructuredTool.from_function(
                func=self.local_knowledge_base,
                name="local_knowledge_base",
                description="Retrieve evidence from local knowledge-base files and uploaded documents.",
                args_schema=LocalRAGInput,
            ),
            StructuredTool.from_function(
                func=self.search_web,
                name="web_search",
                description="Search the web for external, recent, or online information through Serper.",
                args_schema=WebSearchInput,
            ),
            StructuredTool.from_function(
                func=self.single_cell_analysis,
                name="single_cell_analysis",
                description="Run the single-cell h5ad analysis pipeline and generate report artifacts.",
                args_schema=SingleCellAnalysisInput,
            ),
            StructuredTool.from_function(
                func=self.model_inference,
                name="model_inference",
                description="Run focused reasoning with the configured LLM over supplied context.",
                args_schema=ModelInferenceInput,
            ),
        ]
