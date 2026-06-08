from __future__ import annotations

from typing import Any, Callable
from uuid import uuid4

from langgraph.graph import END, StateGraph

from .agent_nodes import AgentGraphNodes, route_after_supervisor, route_after_tool_supervisor
from .agent_state import AgentState
from ..memory import get_memory_manager


EventCallback = Callable[[dict[str, Any]], None]


def build_agent_graph(nodes: AgentGraphNodes) -> Any:
    graph = StateGraph(AgentState)
    graph.add_node("MemoryNode", nodes.memory_node)
    graph.add_node("SupervisorNode", nodes.supervisor_node)
    graph.add_node("ReActAgent", nodes.react_node)
    graph.add_node("ToolSupervisorNode", nodes.tool_supervisor_node)
    graph.add_node("FinalNode", nodes.final_node)
    graph.set_entry_point("MemoryNode")
    graph.add_edge("MemoryNode", "SupervisorNode")
    graph.add_conditional_edges(
        "SupervisorNode",
        route_after_supervisor,
        {
            "ReActAgent": "ReActAgent",
            "FinalNode": "FinalNode",
        },
    )
    graph.add_edge("ReActAgent", "ToolSupervisorNode")
    graph.add_conditional_edges(
        "ToolSupervisorNode",
        route_after_tool_supervisor,
        {
            "ReActAgent": "ReActAgent",
            "FinalNode": "FinalNode",
        },
    )
    graph.add_edge("FinalNode", END)
    return graph.compile(checkpointer=get_memory_manager().get_checkpointer())


def initial_agent_state(
    *,
    user_input: str,
    user_id: str,
    session_id: str,
    uploaded_files: list[str],
    knowledge_base_path: str,
    upload_workdir: str,
    rag_index_dir: str,
    workspace_settings: dict[str, Any],
) -> AgentState:
    turn_id = uuid4().hex
    return {
        "user_input": str(user_input or "").strip(),
        "user_id": str(user_id or "anonymous"),
        "session_id": str(session_id or "manual"),
        "uploaded_files": [str(item) for item in uploaded_files or []],
        "knowledge_base_path": str(knowledge_base_path or ""),
        "upload_workdir": str(upload_workdir or ""),
        "rag_index_dir": str(rag_index_dir or ""),
        "workspace_settings": dict(workspace_settings or {}),
        "current_turn_id": turn_id,
        "steps": [],
        "step_records": [],
        "observations": [],
        "tool_results": {},
        "current_tool_results": {},
        "current_tool_results_turn_id": turn_id,
        "llm_traces": [],
        "retry_count": 0,
    }


def stream_agent(
    *,
    user_input: str,
    user_id: str,
    session_id: str,
    uploaded_files: list[str] | None = None,
    knowledge_base_path: str = "",
    upload_workdir: str = "",
    rag_index_dir: str = "",
    workspace_settings: dict[str, Any] | None = None,
    event_callback: EventCallback | None = None,
):
    nodes = AgentGraphNodes(event_callback=event_callback)
    graph = build_agent_graph(nodes)
    state = initial_agent_state(
        user_input=user_input,
        user_id=user_id,
        session_id=session_id,
        uploaded_files=list(uploaded_files or []),
        knowledge_base_path=knowledge_base_path,
        upload_workdir=upload_workdir,
        rag_index_dir=rag_index_dir,
        workspace_settings=dict(workspace_settings or {}),
    )
    final_state = graph.invoke(
        state,
        config={
            "recursion_limit": 24,
            "configurable": {"thread_id": f"{user_id}:{session_id}"},
        },
    )
    yield ("final_state", final_state)
