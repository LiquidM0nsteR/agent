from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from .agent_state import AgentState, RouteDecision, ToolArgumentPlan, ToolRecoveryDecision
from .agent_tools import AgentToolRecorder, AgentToolkit, normalize_tool_arguments
from .metrics import aggregate_token_usage, extract_token_usage
from ..memory import format_memory_context, get_memory_manager
from ..util import config
from .prompts import (
    build_final_prompt,
    build_router_prompt,
    build_tool_argument_prompt,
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

    def parsed_structured_result(self, result: Any) -> Any:
        if isinstance(result, dict) and "parsed" in result:
            if result.get("parsing_error") is not None:
                raise result["parsing_error"]
            parsed = result.get("parsed")
            if parsed is None:
                raise RuntimeError("Structured output parser returned no parsed object.")
            return parsed
        return result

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
        self.emit({"kind": "memory_start", "step": 1, "thought": "加载 Redis 短期记忆和 Qdrant 长期记忆。"})
        memory_context = self.memory_manager.get_context(
            state["user_id"],
            state["session_id"],
            state["user_input"],
            workspace_settings=state.get("workspace_settings") or {},
        )
        state["memory_context"] = memory_context.to_dict()
        self.recorder.record_step(state, "MemoryNode", "加载分层记忆上下文。", started)
        return state

    def select_functions_from_descriptions(
        self,
        state: AgentState,
        memory_text: str,
        router_max_tokens: int,
    ) -> tuple[RouteDecision, Any, str]:
        # 第一步：根据函数名称和描述识别要调用的函数，不解析任何参数。
        function_descriptions = self.toolkit.tool_selection_descriptions()
        self.emit(
            {
                "kind": "function_selection_start",
                "phase": "function_selection",
                "step": 2,
                "thought": "第一步：根据函数名称和函数描述选择要调用的函数。",
                "function_descriptions": function_descriptions,
            }
        )
        llm = get_chat_model(
            "router",
            temperature=0.0,
            max_tokens=router_max_tokens,
        )
        router = llm.with_structured_output(RouteDecision, method="json_mode", include_raw=True)
        router_result = router.invoke(
            build_router_prompt(
                user_input=state["user_input"],
                uploaded_files=state.get("uploaded_files", []),
                memory_context=memory_text,
                has_rag_index=not bool(state.get("needs_rag_index", False)),
                function_descriptions=function_descriptions,
            )
        )
        decision = self.parsed_structured_result(router_result)
        return decision, router_result, function_descriptions

    def extract_function_arguments(
        self,
        state: AgentState,
        selected_tools: list[str],
        memory_text: str,
        max_tokens: int,
    ) -> tuple[ToolArgumentPlan, Any, str]:
        # 第二步：只给出已选函数的参数 schema，让 LLM 输出 arguments JSON。
        tool_parameter_descriptions = self.toolkit.selected_tool_parameter_descriptions(selected_tools)
        self.emit(
            {
                "kind": "function_argument_start",
                "phase": "function_parameters",
                "step": 3,
                "thought": "第二步：根据选中函数的参数说明解析 arguments JSON。",
                "selected_tools": selected_tools,
                "tool_parameter_descriptions": tool_parameter_descriptions,
            }
        )
        llm = get_chat_model(
            "router",
            temperature=0.0,
            max_tokens=max_tokens,
        )
        argument_extractor = llm.with_structured_output(ToolArgumentPlan, method="json_mode", include_raw=True)
        argument_result = argument_extractor.invoke(
            build_tool_argument_prompt(
                user_input=state["user_input"],
                supervisor_intent=state.get("intent", ""),
                supervisor_query=state.get("route_query", ""),
                h5ad_files=state.get("h5ad_files", []),
                selected_tools=selected_tools,
                tool_parameter_descriptions=tool_parameter_descriptions,
                memory_context=memory_text,
                has_rag_index=not bool(state.get("needs_rag_index", False)),
                tool_observations=self.format_tool_observations(state),
                revised_instruction=state.get("revised_instruction", ""),
            )
        )
        plan = self.parsed_structured_result(argument_result)
        return plan, argument_result, tool_parameter_descriptions

    def supervisor_node(self, state: AgentState) -> AgentState:
        started = time.perf_counter()
        settings = state.get("workspace_settings") or {}
        router_max_tokens = int(settings.get("router_max_tokens", config.workspace_defaults.int("router_max_tokens", 256)))
        memory_text = format_memory_context(state.get("memory_context"))
        decision, router_result, function_descriptions = self.select_functions_from_descriptions(state, memory_text, router_max_tokens)
        selected_tools = list(decision.selected_tools)
        token_usage = extract_token_usage(router_result.get("raw") if isinstance(router_result, dict) else decision)
        state["intent"] = decision.intent
        state["route_reason"] = decision.reason
        state["route_query"] = decision.query
        state["selected_tools"] = selected_tools
        state["llm_traces"].append(
            {
                "label": "FunctionSelection",
                "thought": decision.reason,
                "parsed_node": decision.intent,
                "response": {**decision.model_dump(), "selected_tools": selected_tools},
                "function_descriptions": function_descriptions,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                "turn_id": state["current_turn_id"],
                "token_usage": token_usage,
                "metadata": {"turn_id": state["current_turn_id"]},
            }
        )
        self.emit(
            {
                "kind": "router_decision",
                "phase": "function_selection",
                "step": 2,
                "intent": decision.intent,
                "reason": decision.reason,
                "next_node": decision.intent,
                "action_input": {"query": decision.query, "selected_tools": selected_tools},
            }
        )
        self.recorder.record_step(state, "SupervisorNode", f"函数识别 intent={decision.intent}; reason={decision.reason}", started)
        return state

    def react_node(self, state: AgentState) -> AgentState:
        started = time.perf_counter()
        settings = state.get("workspace_settings") or {}
        memory_text = format_memory_context(state.get("memory_context"))
        selected_tools = list(state.get("selected_tools") or [])
        max_tokens = int(settings.get("tool_argument_max_tokens", settings.get("router_max_tokens", config.workspace_defaults.int("router_max_tokens", 256))))
        argument_started = time.perf_counter()
        plan, argument_result, tool_parameter_descriptions = self.extract_function_arguments(
            state,
            selected_tools,
            memory_text,
            max_tokens,
        )
        token_usage = extract_token_usage(argument_result.get("raw") if isinstance(argument_result, dict) else plan)
        tool_calls = [
            {"name": str(call.name), "arguments": normalize_tool_arguments(str(call.name), dict(call.arguments or {}), state["user_input"])}
            for call in plan.tool_calls
        ]
        state["llm_traces"].append(
            {
                "label": "FunctionParameterJSON",
                "thought": plan.reason,
                "parsed_node": "FunctionParameterJSON",
                "response": {"reason": plan.reason, "tool_calls": tool_calls},
                "tool_calls": tool_calls,
                "selected_tools": selected_tools,
                "tool_parameter_descriptions": tool_parameter_descriptions,
                "elapsed_ms": round((time.perf_counter() - argument_started) * 1000, 2),
                "turn_id": state["current_turn_id"],
                "token_usage": token_usage,
                "metadata": {"turn_id": state["current_turn_id"]},
            }
        )
        self.emit(
            {
                "kind": "function_argument_result",
                "phase": "function_parameters",
                "step": 3,
                "reason": plan.reason,
                "tool_calls": tool_calls,
            }
        )

        # 第三步：按照第二步输出的 name + arguments JSON 显式调用函数。
        self.toolkit.bind_state(state)
        tool_by_name = {tool.name: tool for tool in self.toolkit.as_langchain_tools(selected_tools)}
        outputs: list[str] = []
        for call in tool_calls:
            tool_name = str(call.get("name") or "")
            arguments = dict(call.get("arguments") or {})
            self.emit(
                {
                    "kind": "function_call_start",
                    "phase": "function_execution",
                    "step": 3,
                    "tool_name": tool_name,
                    "action_input": arguments,
                    "thought": f"调用函数 {tool_name}，参数来自 FunctionParameterJSON。",
                }
            )
            output = tool_by_name[tool_name].invoke(arguments)
            output_text = str(output or "")
            outputs.append(output_text)
            self.emit(
                {
                    "kind": "function_call_result",
                    "phase": "function_execution",
                    "step": 3,
                    "tool_name": tool_name,
                    "output_preview": output_text[:1000],
                }
            )
        state["react_answer"] = "\n\n".join(outputs)
        state["llm_traces"].append(
            {
                "label": "FunctionExecution",
                "thought": "按照 FunctionParameterJSON 的 name 和 arguments 显式调用函数。",
                "parsed_node": state.get("intent", ""),
                "response_preview": state["react_answer"][:1000],
                "tool_calls": tool_calls,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                "turn_id": state["current_turn_id"],
                "metadata": {"turn_id": state["current_turn_id"]},
            }
        )
        self.recorder.record_step(state, "ReActAgent", "函数参数解析并显式执行。", started)
        return state

    def tool_supervisor_node(self, state: AgentState) -> AgentState:
        started = time.perf_counter()
        settings = state.get("workspace_settings") or {}
        router_max_tokens = int(settings.get("router_max_tokens", config.workspace_defaults.int("router_max_tokens", 256)))
        observations = self.format_tool_observations(state)
        self.emit(
            {
                "kind": "tool_supervisor_start",
                "step": 4,
                "thought": "调用工具监督器，根据结构化工具观察结果决定是否重试。",
            }
        )
        llm = get_chat_model(
            "router",
            temperature=0.0,
            max_tokens=router_max_tokens,
        )
        supervisor = llm.with_structured_output(ToolRecoveryDecision, method="json_mode", include_raw=True)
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
        decision = self.parsed_structured_result(supervisor_result)
        token_usage = extract_token_usage(supervisor_result.get("raw") if isinstance(supervisor_result, dict) else decision)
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
            streaming=True,
        )
        prompt = build_final_prompt(
            user_input=state["user_input"],
            intent=state.get("intent", ""),
            memory_context=memory_text,
            tool_evidence=tool_evidence,
            react_answer=state.get("react_answer", ""),
        )
        answer_parts: list[str] = []
        token_usage_records: list[dict[str, Any]] = []
        for chunk in llm.stream(prompt):
            content = getattr(chunk, "content", chunk)
            if isinstance(content, list):
                delta = "".join(str(item.get("text") if isinstance(item, dict) else item or "") for item in content)
            else:
                delta = str(content or "")
            usage = extract_token_usage(chunk)
            if usage.get("available"):
                token_usage_records.append(usage)
            if not delta:
                continue
            answer_parts.append(delta)
            self.emit({"status": "answer_delta", "node": "FinalNode", "delta": delta})
        answer = "".join(answer_parts)
        token_usage = aggregate_token_usage(token_usage_records)
        state["final_answer"] = answer
        state["llm_traces"].append(
            {
                "label": "FinalNode",
                "thought": "根据工具证据和记忆生成最终回答。",
                "parsed_node": "FinalNode",
                "response_preview": answer[:1000],
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                "turn_id": state["current_turn_id"],
                "token_usage": token_usage,
                "metadata": {"turn_id": state["current_turn_id"]},
            }
        )
        self.recorder.record_step(state, "FinalNode", "生成最终回答。", started)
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
    return "FinalNode" if state.get("intent", "chat") == "chat" else "ReActAgent"


def route_after_tool_supervisor(state: AgentState) -> str:
    max_retries = int((state.get("workspace_settings") or {}).get("max_tool_retries", 2))
    retry_count = int(state.get("retry_count", 0))
    if state.get("recovery_action", "final") == "retry_react" and retry_count <= max_retries:
        return "ReActAgent"
    return "FinalNode"
