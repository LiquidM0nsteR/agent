from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from langchain_core.messages import HumanMessage
from langchain.agents import create_agent

from .agent_state import AgentState, RouteDecision, ToolRecoveryDecision
from .agent_tools import AgentToolRecorder, AgentToolkit
from .metrics import aggregate_token_usage, extract_token_usage
from ..memory import format_memory_context, get_memory_manager
from .prompts import (
    build_final_prompt,
    build_react_prompt,
    build_react_user_prompt,
    build_router_prompt,
    build_tool_supervisor_prompt,
)
from ..tools.LLM import get_chat_model


EventCallback = Callable[[dict[str, Any]], None]


class AgentGraphNodes:
    def __init__(self, event_callback: EventCallback | None = None) -> None:
        self.event_callback = event_callback
        self.recorder = AgentToolRecorder()
        self.toolkit = AgentToolkit(self.recorder)
        self.memory_manager = get_memory_manager()

    def emit(self, payload: dict[str, Any]) -> None:
        event = dict(payload)
        event.setdefault("status", "thought")
        event.setdefault("node", event.get("kind", "agent"))
        event.setdefault("created_at_ms", round(time.time() * 1000))
        if self.event_callback is not None:
            self.event_callback(event)

    def h5ad_files_from_uploads(self, uploaded_files: list[str]) -> list[str]:
        results = []
        for item in uploaded_files:
            path = Path(str(item)).expanduser()
            if path.suffix.lower() == ".h5ad":
                results.append(str(path))
        return results

    def rag_index_exists(self, state: AgentState) -> bool:
        index_dir = Path(state.get("rag_index_dir") or "")
        expected_files = [index_dir / "chunks.jsonl", index_dir / "bm25.pkl", index_dir / "qdrant"]
        existing = [path.exists() for path in expected_files]
        state["needs_rag_index"] = not all(existing)
        return all(existing)

    def initialize_state(self, state: AgentState) -> AgentState:
        state.setdefault("steps", [])
        state.setdefault("step_records", [])
        state.setdefault("observations", [])
        state.setdefault("tool_results", {})
        state.setdefault("current_tool_results", {})
        state.setdefault("llm_traces", [])
        state.setdefault("retry_count", 0)
        state["h5ad_files"] = self.h5ad_files_from_uploads(state.get("uploaded_files", []))
        state["input_kind"] = "h5ad_upload" if state["h5ad_files"] else "text"
        self.rag_index_exists(state)
        return state

    def memory_node(self, state: AgentState) -> AgentState:
        started = time.perf_counter()
        state = self.initialize_state(state)
        self.emit({"kind": "memory_start", "step": 1, "thought": "Loading Redis window memory and Qdrant long-term memory."})
        memory_context = self.memory_manager.get_context(
            state["user_id"],
            state["session_id"],
            state["user_input"],
            workspace_settings=state.get("workspace_settings") or {},
        )
        state["memory_context"] = memory_context.to_dict()
        self.recorder.record_step(state, "MemoryNode", "Loaded layered memory context.", started)
        return state

    def supervisor_node(self, state: AgentState) -> AgentState:
        started = time.perf_counter()
        memory_text = format_memory_context(state.get("memory_context"))
        settings = state.get("workspace_settings") or {}
        self.emit({"kind": "router_start", "step": 2, "plan": "Calling LLM router with structured output."})
        llm = get_chat_model(
            "router",
            temperature=0.0,
            max_tokens=int(settings.get("router_max_tokens", 16384)),
            cache=False,
        )
        router = llm.with_structured_output(RouteDecision, include_raw=True)
        router_result = router.invoke(
            build_router_prompt(
                user_input=state["user_input"],
                uploaded_files=state.get("uploaded_files", []),
                memory_context=memory_text,
                has_rag_index=not bool(state.get("needs_rag_index", False)),
            )
        )
        decision = router_result.get("parsed")
        if decision is None:
            raise RuntimeError("LLM router did not return a valid structured decision.")
        token_usage = extract_token_usage(router_result.get("raw"))
        state["intent"] = decision.intent
        state["route_reason"] = decision.reason
        state["route_query"] = decision.query
        state["selected_tools"] = decision.selected_tools
        state["llm_traces"].append(
            {
                "label": "SupervisorNode",
                "thought": decision.reason,
                "parsed_node": decision.intent,
                "response": decision.model_dump(),
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                "turn_id": state["current_turn_id"],
                "token_usage": token_usage,
                "metadata": {"turn_id": state["current_turn_id"]},
            }
        )
        self.emit(
            {
                "kind": "router_decision",
                "step": 2,
                "intent": decision.intent,
                "reason": decision.reason,
                "next_node": decision.intent,
                "action_input": {"query": decision.query, "selected_tools": decision.selected_tools},
            }
        )
        self.recorder.record_step(state, "SupervisorNode", f"intent={decision.intent}; reason={decision.reason}", started)
        return state

    def react_node(self, state: AgentState) -> AgentState:
        started = time.perf_counter()
        settings = state.get("workspace_settings") or {}
        memory_text = format_memory_context(state.get("memory_context"))
        self.emit({"kind": "react_start", "step": 3, "tool_name": "create_agent", "thought": "Calling LangChain create_agent."})
        llm = get_chat_model(
            "analysis",
            temperature=float(settings.get("temperature", 0.2)),
            max_tokens=int(settings.get("max_new_tokens", 8192)),
            cache=False,
        )
        react_agent = create_agent(
            model=llm,
            tools=self.toolkit.as_langchain_tools(),
            system_prompt=build_react_prompt(
                supervisor_intent=state.get("intent", ""),
                supervisor_query=state.get("route_query", ""),
                h5ad_files=state.get("h5ad_files", []),
                selected_tools=state.get("selected_tools", []),
                memory_context=memory_text,
                has_rag_index=not bool(state.get("needs_rag_index", False)),
                tool_observations=self.format_tool_observations(state),
                revised_instruction=state.get("revised_instruction", ""),
            ),
        )
        self.toolkit.bind_state(state)
        result = react_agent.invoke(
            {"messages": [HumanMessage(content=build_react_user_prompt(user_input=state["user_input"], h5ad_files=state.get("h5ad_files", [])))]},
            config={"recursion_limit": 20, "configurable": {"thread_id": f"{state['user_id']}:{state['session_id']}:react"}},
        )
        messages = list(result.get("messages") or [])
        token_usage = aggregate_token_usage([extract_token_usage(message) for message in messages])
        state["react_answer"] = str(getattr(messages[-1], "content", "") or "") if messages else ""
        state["llm_traces"].append(
            {
                "label": "ReActAgent",
                "thought": "ReAct completed through create_agent.",
                "parsed_node": state.get("intent", ""),
                "response_preview": state["react_answer"][:1000],
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                "turn_id": state["current_turn_id"],
                "token_usage": token_usage,
                "metadata": {"turn_id": state["current_turn_id"]},
            }
        )
        self.recorder.record_step(state, "ReActAgent", "Function-calling ReAct execution.", started)
        return state

    def tool_supervisor_node(self, state: AgentState) -> AgentState:
        started = time.perf_counter()
        settings = state.get("workspace_settings") or {}
        observations = self.format_tool_observations(state)
        self.emit(
            {
                "kind": "tool_supervisor_start",
                "step": 4,
                "thought": "Calling LLM tool supervisor with structured observations.",
            }
        )
        llm = get_chat_model(
            "router",
            temperature=0.0,
            max_tokens=int(settings.get("router_max_tokens", 16384)),
            cache=False,
        )
        supervisor = llm.with_structured_output(ToolRecoveryDecision, include_raw=True)
        supervisor_result = supervisor.invoke(
            build_tool_supervisor_prompt(
                user_input=state["user_input"],
                intent=state.get("intent", ""),
                route_reason=state.get("route_reason", ""),
                retry_count=int(state.get("retry_count", 0)),
                h5ad_files=state.get("h5ad_files", []),
                tool_observations=observations,
                react_answer=state.get("react_answer", ""),
            )
        )
        decision = supervisor_result.get("parsed")
        if decision is None:
            raise RuntimeError("LLM tool supervisor did not return a valid structured decision.")
        token_usage = extract_token_usage(supervisor_result.get("raw"))
        if decision.action == "retry_react":
            state["retry_count"] = int(state.get("retry_count", 0)) + 1
        state["recovery_action"] = decision.action
        state["recovery_reason"] = decision.reason
        state["revised_instruction"] = decision.revised_instruction
        state["llm_traces"].append(
            {
                "label": "ToolSupervisorNode",
                "thought": decision.reason,
                "parsed_node": decision.action,
                "response": decision.model_dump(),
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                "turn_id": state["current_turn_id"],
                "token_usage": token_usage,
                "metadata": {"turn_id": state["current_turn_id"]},
            }
        )
        self.emit(
            {
                "kind": "tool_supervisor_decision",
                "step": 4,
                "decision": decision.action,
                "reason": decision.reason,
                "next_node": decision.action,
            }
        )
        self.recorder.record_step(state, "ToolSupervisorNode", f"action={decision.action}; reason={decision.reason}", started)
        return state

    def final_node(self, state: AgentState) -> AgentState:
        started = time.perf_counter()
        settings = state.get("workspace_settings") or {}
        memory_text = format_memory_context(state.get("memory_context"))
        tool_evidence = self.collect_tool_evidence(state)
        self.emit({"status": "answer_start", "node": "FinalNode", "label": "Start final answer"})
        llm = get_chat_model(
            "final",
            temperature=float(settings.get("temperature", 0.2)),
            max_tokens=int(settings.get("max_new_tokens", 16384)),
            cache=False,
        )
        response = llm.invoke(
            build_final_prompt(
                user_input=state["user_input"],
                intent=state.get("intent", ""),
                memory_context=memory_text,
                tool_evidence=tool_evidence,
                react_answer=state.get("react_answer", ""),
            )
        )
        answer = str(getattr(response, "content", response) or "")
        token_usage = extract_token_usage(response)
        state["final_answer"] = answer
        state["llm_traces"].append(
            {
                "label": "FinalNode",
                "thought": "Generated final answer from tool evidence and memory.",
                "parsed_node": "FinalNode",
                "response_preview": answer[:1000],
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                "turn_id": state["current_turn_id"],
                "token_usage": token_usage,
                "metadata": {"turn_id": state["current_turn_id"]},
            }
        )
        self.emit({"status": "answer_delta", "node": "FinalNode", "delta": answer})
        self.recorder.record_step(state, "FinalNode", "Generated final answer.", started)
        self.memory_manager.save_turn(
            state["user_id"],
            state["session_id"],
            state["user_input"],
            answer,
            {
                "intent": state.get("intent", ""),
                "turn_id": state["current_turn_id"],
                "steps": state.get("steps", []),
                "workspace_settings": settings,
            },
        )
        return state

    def collect_tool_evidence(self, state: AgentState) -> str:
        chunks = []
        for key, result in (state.get("tool_results") or {}).items():
            if isinstance(result, dict):
                answer = str(result.get("answer") or result.get("message") or result.get("content") or "")
                report_context = str(result.get("report_context") or "")
                if answer:
                    chunks.append(f"[{result.get('tool_name') or key}]\n{answer[:4000]}")
                if report_context:
                    chunks.append(f"[{result.get('tool_name') or key} report]\n{report_context[:3000]}")
        return "\n\n".join(chunks).strip()

    def format_tool_observations(self, state: AgentState) -> str:
        rows = []
        for index, item in enumerate(state.get("observations", []), start=1):
            node = str(item.get("node") or "")
            ok = bool(item.get("ok"))
            tool_name = str(item.get("tool_name") or "")
            summary = str(item.get("summary") or "")
            error = str(item.get("error") or "")
            rows.append(f"[{index}] node={node}; tool={tool_name}; ok={ok}; summary={summary}; error={error}")
        return "\n".join(rows)


def route_after_supervisor(state: AgentState) -> str:
    intent = state.get("intent", "chat")
    route_map = {
        "chat": "FinalNode",
        "rag": "ReActAgent",
        "web_search": "ReActAgent",
        "sc_analysis": "ReActAgent",
        "mixed": "ReActAgent",
    }
    return route_map.get(intent, "ReActAgent")


def route_after_tool_supervisor(state: AgentState) -> str:
    max_retries = int((state.get("workspace_settings") or {}).get("max_tool_retries", 2))
    retry_count = int(state.get("retry_count", 0))
    action = state.get("recovery_action", "final")
    route_map = {
        "retry_react": "ReActAgent" if retry_count <= max_retries else "FinalNode",
        "final": "FinalNode",
    }
    return route_map.get(action, "FinalNode")
