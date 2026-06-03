from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import numbers
import os
import re
import shutil
import socket
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "test"
DEFAULT_OUTPUT_DIR = DEFAULT_DATASET_DIR / "results"
DEFAULT_KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "data" / "local_knowledge"
DEFAULT_RAG_INDEX_DIR = PROJECT_ROOT / "data" / "local_knowledge_index"
DEFAULT_THRESHOLDS = {
    "intent_accuracy": 0.80,
    "tool_recall": 0.85,
    "forbidden_tool_violation_rate": 0.0,
    "rag_pipeline_accuracy": 0.90,
    "literature_recall@5": 0.60,
    "literature_recall@10": 0.80,
}
TOOL_NODE_MAP = {"RAG": "rag", "WebSearch": "web_search", "scAnalysis": "sc_analysis"}
RAG_PIPELINE_FIELDS = {
    "bm25": "bm25_executed",
    "vector": "vector_executed",
    "rrf": "rrf_executed",
    "bge_reranker": "reranker_executed",
}


def json_dump(data: Any, *, pretty: bool = False) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2 if pretty else None, default=str)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL line {line_no} in {path}: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"JSONL line {line_no} in {path} must be an object.")
            cases.append(payload)
    return cases


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json_dump(row) + "\n")


def external_error_types() -> tuple[type[BaseException], ...]:
    types: list[type[BaseException]] = [ConnectionError, TimeoutError, OSError]
    try:
        import requests

        types.append(requests.exceptions.RequestException)
    except ImportError:
        pass
    try:
        import httpx

        types.append(httpx.HTTPError)
    except ImportError:
        pass
    try:
        import openai

        types.extend([openai.APIConnectionError, openai.APITimeoutError, openai.APIStatusError])
    except ImportError:
        pass
    return tuple(dict.fromkeys(types))


def load_zh_genes(gene_file: Path, limit: int = 3) -> tuple[list[str], str]:
    if not gene_file.exists():
        return [], f"{gene_file} not found"
    text = gene_file.read_text(encoding="utf-8", errors="ignore")
    zh_genes = list(dict.fromkeys(re.findall(r"\bZH\d{2}G\d{5}\b", text)))
    if zh_genes:
        return zh_genes[:limit], "selected ZH-prefixed genes from gene_id.txt"
    fallback = list(dict.fromkeys(re.findall(r'"([A-Za-z][A-Za-z0-9;._-]{2,})"\s*:', text)))
    return fallback[:limit], "no ZH-prefixed genes found; selected real symbols from gene_id.txt"


def replace_dynamic_values(value: Any, zh_genes: list[str]) -> Any:
    if value == "$ZH_GENES":
        return list(zh_genes)
    if isinstance(value, str):
        return value.replace("<ZH_GENES>", ", ".join(zh_genes))
    if isinstance(value, list):
        return [replace_dynamic_values(item, zh_genes) for item in value]
    if isinstance(value, dict):
        return {key: replace_dynamic_values(item, zh_genes) for key, item in value.items()}
    return value


def load_cases(dataset_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    zh_genes, gene_note = load_zh_genes(PROJECT_ROOT / "data" / "gene_id.txt")
    files = [
        "tool_call_cases.jsonl",
        "literature_recall_cases.jsonl",
        "sc_analysis_cases.jsonl",
        "eval_cases.jsonl",
        "memory_cases.jsonl",
    ]
    cases: list[dict[str, Any]] = []
    for file_name in files:
        for case in read_jsonl(dataset_dir / file_name):
            resolved = replace_dynamic_values(case, zh_genes)
            resolved.setdefault("source_file", file_name)
            cases.append(resolved)
    return cases, {"selected_genes": zh_genes, "gene_selection_note": gene_note}


def socket_open(host: str, port: int, timeout: float = 0.5) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


def choose_mode(mode: str) -> str:
    if mode != "auto":
        return mode
    return "api" if socket_open("127.0.0.1", 8000) else "direct"


def parse_sse_events(raw: bytes) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    event_name = ""
    data_lines: list[str] = []
    for raw_line in raw.decode("utf-8", errors="replace").splitlines():
        line = raw_line.rstrip("\r")
        if not line:
            if data_lines:
                payload = json.loads("\n".join(data_lines))
                events.append({"event": event_name, "data": payload})
            event_name, data_lines = "", []
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
    if data_lines:
        events.append({"event": event_name, "data": json.loads("\n".join(data_lines))})
    return events


def parse_sse_stream(response: Any, started_at: float) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    event_name = ""
    data_lines: list[str] = []

    def flush_event() -> None:
        nonlocal event_name, data_lines
        if data_lines:
            payload = json.loads("\n".join(data_lines))
            events.append({"event": event_name, "data": payload, "received_ms": elapsed_ms(started_at)})
        event_name, data_lines = "", []

    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n") if isinstance(raw_line, bytes) else str(raw_line).rstrip("\r\n")
        if not line:
            flush_event()
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
    flush_event()
    return events


def event_name(event: dict[str, Any]) -> str:
    return str(event.get("event") or event.get("status") or "")


def event_payload(event: dict[str, Any]) -> dict[str, Any]:
    data = event.get("data")
    return dict(data) if isinstance(data, dict) else dict(event)


def event_delta_text(event: dict[str, Any]) -> str:
    payload = event_payload(event)
    return str(payload.get("delta") or "")


def event_received_ms(event: dict[str, Any]) -> float | None:
    value = event.get("received_ms")
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return float(value)
    return None


def estimate_token_count(text: str) -> int:
    if not text:
        return 0
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
    other_tokens = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_\u4e00-\u9fff]", text)
    return len(cjk_chars) + len(other_tokens)


def metric_distribution(values: list[float]) -> dict[str, float]:
    return {
        "avg": mean(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "max": max(values, default=0.0),
    }


def derive_performance_from_events(events: list[dict[str, Any]], total_elapsed_ms: float, answer_text: str = "") -> dict[str, Any]:
    answer_start_ms = next(
        (event_received_ms(event) for event in events if event_name(event) == "answer_start" and event_received_ms(event) is not None),
        None,
    )
    delta_events = [
        event for event in events
        if event_name(event) == "answer_delta" and event_delta_text(event) and event_received_ms(event) is not None
    ]
    first_token_ms = event_received_ms(delta_events[0]) if delta_events else None
    last_token_ms = event_received_ms(delta_events[-1]) if delta_events else None
    delta_text = "".join(event_delta_text(event) for event in delta_events)
    output_text = answer_text or delta_text
    output_tokens = estimate_token_count(output_text)
    output_chars = len(output_text)
    generation_span_ms = 0.0
    if first_token_ms is not None and last_token_ms is not None:
        generation_span_ms = max(0.0, last_token_ms - first_token_ms)
    return {
        "total_elapsed_ms": float(total_elapsed_ms),
        "event_count": len(events),
        "answer_start_ms": answer_start_ms,
        "time_to_first_token_ms": first_token_ms,
        "last_token_ms": last_token_ms,
        "generation_span_ms": generation_span_ms,
        "output_char_count": output_chars,
        "output_token_estimate": output_tokens,
        "stream_output_tokens_per_second": output_tokens / (generation_span_ms / 1000.0) if generation_span_ms else 0.0,
        "end_to_end_output_tokens_per_second": output_tokens / (float(total_elapsed_ms) / 1000.0) if total_elapsed_ms else 0.0,
        "token_count_source": "estimated_from_answer_text" if answer_text else "estimated_from_stream_deltas",
    }


def call_agent_api(case: dict[str, Any], user_id: str, session_id: str) -> dict[str, Any]:
    data = urllib.parse.urlencode({"user_id": user_id, "session_id": session_id, "text": case["query"]}).encode("utf-8")
    request = urllib.request.Request(
        "http://127.0.0.1:8000/api/agent/submit",
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    started_at = time.perf_counter()
    with urllib.request.urlopen(request, timeout=int(case.get("timeout_s") or 1800)) as response:
        events = parse_sse_stream(response, started_at)
    total_elapsed = elapsed_ms(started_at)
    final_events = [event for event in events if event.get("event") == "final"]
    if not final_events:
        raise RuntimeError(f"API response for {case.get('id')} did not contain a final event.")
    final_payload = final_events[-1]["data"]
    trace = build_trace_from_api(final_payload)
    trace["events"] = events
    trace["performance"] = derive_performance_from_events(events, total_elapsed, str(trace.get("answer") or ""))
    return {"mode": "api", "events": events, "final_payload": final_payload, "trace": trace}


def set_agent_api_workspace_settings(user_id: str, settings: dict[str, Any]) -> None:
    if not settings:
        return
    data = json.dumps({"settings": settings}, ensure_ascii=False).encode("utf-8")
    quoted_user = urllib.parse.quote(user_id, safe="")
    request = urllib.request.Request(
        f"http://127.0.0.1:8000/api/users/{quoted_user}/workspace/settings",
        data=data,
        headers={"Content-Type": "application/json"},
        method="PUT",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        response.read()


def call_agent_direct(case: dict[str, Any], user_id: str, session_id: str) -> dict[str, Any]:
    from backend.agent import stream_agent
    from backend.util import current_turn_llm_traces, current_turn_steps, current_turn_tool_results

    workspace_settings = dict(case.get("workspace_settings") or {})
    workspace_settings.setdefault("enable_semantic_memory", False)
    workspace_settings.setdefault("multi_query_count", 1)
    events: list[dict[str, Any]] = []
    final_state: dict[str, Any] = {}
    started_at = time.perf_counter()

    def event_callback(event: dict[str, Any]) -> None:
        payload = dict(event)
        payload["received_ms"] = elapsed_ms(started_at)
        events.append(payload)

    for event in stream_agent(
        user_input=str(case["query"]),
        user_id=user_id,
        session_id=session_id,
        knowledge_base_path=str(case.get("knowledge_base_path") or DEFAULT_KNOWLEDGE_BASE_PATH),
        rag_index_dir=str(case.get("index_dir") or DEFAULT_RAG_INDEX_DIR),
        workspace_settings=workspace_settings,
        event_callback=event_callback,
    ):
        if isinstance(event, tuple) and len(event) == 2 and event[0] == "final_state":
            final_state = dict(event[1] or {})
    tool_results = current_turn_tool_results(final_state)
    steps = current_turn_steps(final_state)
    if not tool_results and isinstance(final_state.get("tool_results"), dict):
        tool_results = dict(final_state["tool_results"])
    if not steps:
        steps = list(final_state.get("steps") or [])
    trace = build_trace_from_state(final_state, tool_results, steps, len(current_turn_llm_traces(final_state)))
    trace["events"] = events
    trace["performance"] = derive_performance_from_events(events, elapsed_ms(started_at), str(trace.get("answer") or ""))
    return {"mode": "direct", "events": events, "final_state": final_state, "trace": trace}


def build_trace_from_api(payload: dict[str, Any]) -> dict[str, Any]:
    agent = payload.get("agent") if isinstance(payload.get("agent"), dict) else {}
    decision = agent.get("decision") if isinstance(agent.get("decision"), dict) else {}
    state = agent.get("state") if isinstance(agent.get("state"), dict) else {}
    tool_result = payload.get("tool_result") if isinstance(payload.get("tool_result"), dict) else {}
    steps = list(state.get("steps") or [])
    meta = tool_result.get("meta") if isinstance(tool_result.get("meta"), dict) else {}
    rag_trace = dict(meta.get("rag_retrieval_trace") or tool_result.get("retrieval_trace") or {})
    web_meta = dict(meta.get("web_search_meta") or {})
    sc_meta = dict(meta.get("sc_analysis_meta") or {})
    tools_called = tools_from_steps(steps)
    action_inputs = extract_tool_action_inputs(decision.get("llm_traces") or [])
    return {
        "intent": decision.get("intent_type") or decision.get("intent") or state.get("intent_type"),
        "tools_called": tools_called,
        "tool_order": tools_called,
        "action_inputs": action_inputs,
        "llm_call_count": int(tool_result.get("metrics", {}).get("llm_call_count") or decision.get("llm_call_count") or 0),
        "rag": {"called": bool(rag_trace or "rag" in tools_called), "action_input": dict(action_inputs.get("rag") or {}), "retrieval_trace": rag_trace, "eval_trace": tool_result.get("eval_trace") or {}, "final_context_chunks": list(tool_result.get("chunks") or [])},
        "web_search": {"called": bool(web_meta or "web_search" in tools_called), "action_input": dict(action_inputs.get("web_search") or {}), "meta": web_meta},
        "sc_analysis": {"called": bool(sc_meta or "sc_analysis" in tools_called), "params": dict(tool_result.get("analysis_params") or {}), "result": dict(tool_result.get("analysis_result") or {})},
        "answer": str(tool_result.get("answer") or ""),
    }


def build_trace_from_state(state: dict[str, Any], tool_results: dict[str, Any], steps: list[str], llm_call_count: int) -> dict[str, Any]:
    rag_result = tool_results.get("rag") if isinstance(tool_results.get("rag"), dict) else {}
    web_result = tool_results.get("web_search") if isinstance(tool_results.get("web_search"), dict) else {}
    sc_result = tool_results.get("sc_analysis") if isinstance(tool_results.get("sc_analysis"), dict) else {}
    rag_meta = rag_result.get("meta") if isinstance(rag_result.get("meta"), dict) else {}
    web_meta = web_result.get("meta") if isinstance(web_result.get("meta"), dict) else {}
    sc_meta = sc_result.get("meta") if isinstance(sc_result.get("meta"), dict) else {}
    action_inputs = extract_tool_action_inputs(state.get("llm_traces") or [])
    return {
        "intent": state.get("intent_type") or state.get("intent"),
        "tools_called": tools_from_steps(steps),
        "tool_order": tools_from_steps(steps, keep_repeats=True),
        "action_inputs": action_inputs,
        "llm_call_count": llm_call_count,
        "rag": {
            "called": bool(rag_result),
            "action_input": dict(action_inputs.get("rag") or {}),
            "retrieval_trace": dict(rag_meta.get("retrieval_trace") or rag_result.get("retrieval_trace") or {}),
            "eval_trace": dict(rag_meta.get("eval_trace") or rag_result.get("eval_trace") or {}),
            "final_context_chunks": list(rag_result.get("chunks") or []),
        },
        "web_search": {"called": bool(web_result), "action_input": dict(action_inputs.get("web_search") or {}), "meta": dict(web_meta), "result": dict(web_result)},
        "sc_analysis": {
            "called": bool(sc_result),
            "params": dict(sc_result.get("analysis_params") or {}),
            "result": dict(sc_result.get("analysis_result") or {}),
            "meta": dict(sc_meta),
            "pdf_report": sc_result.get("pdf_report"),
            "artifacts": list(sc_result.get("artifacts") or []),
        },
        "answer": str(state.get("final_answer") or ""),
    }


def extract_tool_action_inputs(llm_traces: list[Any]) -> dict[str, dict[str, Any]]:
    action_inputs: dict[str, dict[str, Any]] = {}
    for item in llm_traces:
        if not isinstance(item, dict):
            continue
        node = str(item.get("parsed_node") or item.get("action") or "")
        tool = TOOL_NODE_MAP.get(node)
        action_input = item.get("action_input") if isinstance(item.get("action_input"), dict) else {}
        if tool and action_input and tool not in action_inputs:
            action_inputs[tool] = dict(action_input)
    return action_inputs


def tools_from_steps(steps: list[Any], keep_repeats: bool = False) -> list[str]:
    tools: list[str] = []
    for step in steps:
        tool = TOOL_NODE_MAP.get(str(step))
        if tool and (keep_repeats or tool not in tools):
            tools.append(tool)
    return tools


def rag_pipeline_actual(trace: dict[str, Any]) -> dict[str, bool]:
    rag = trace.get("rag") if isinstance(trace.get("rag"), dict) else {}
    raw = rag.get("retrieval_trace") if isinstance(rag.get("retrieval_trace"), dict) else {}
    eval_trace = rag.get("eval_trace") if isinstance(rag.get("eval_trace"), dict) else {}
    return {
        "bm25": bool(raw.get("bm25_executed") or eval_trace.get("bm25", {}).get("called")),
        "vector": bool(raw.get("vector_executed") or eval_trace.get("vector", {}).get("called")),
        "rrf": bool(raw.get("rrf_executed") or eval_trace.get("rrf", {}).get("called")),
        "bge_reranker": bool(raw.get("reranker_executed") or eval_trace.get("reranker", {}).get("called")),
    }


def derive_analysis_type(params: dict[str, Any]) -> str:
    if params.get("deep_analysis"):
        return "deep_analysis"
    if params.get("need_gene_corr") or params.get("gene_list") or params.get("target_genes"):
        return "gene_correlation"
    if params.get("need_batch_correction"):
        return "batch_correction"
    return "basic_sc_analysis"


def path_matches(expected: str, actual: str) -> bool:
    if not expected:
        return True
    if not actual:
        return False
    expected_path = (PROJECT_ROOT.parent / expected).resolve() if not Path(expected).is_absolute() else Path(expected).resolve()
    actual_path = Path(actual).expanduser().resolve()
    return actual_path == expected_path or actual_path.name == expected_path.name or str(actual_path).endswith(str(expected_path))


def _text_contains_all(text: str, expected_parts: Any) -> tuple[bool, list[str]]:
    parts = [str(item) for item in expected_parts] if isinstance(expected_parts, list) else [str(expected_parts)]
    normalized = str(text or "").casefold()
    missing = [part for part in parts if part and part.casefold() not in normalized]
    return not missing, missing


def compare_action_input_params(tool_name: str, expected: dict[str, Any], trace: dict[str, Any]) -> tuple[bool, dict[str, Any], list[str]]:
    tool_trace = trace.get(tool_name) if isinstance(trace.get(tool_name), dict) else {}
    action_input = dict(tool_trace.get("action_input") or trace.get("action_inputs", {}).get(tool_name) or {})
    query = str(action_input.get("query") or "")
    queries = [str(item) for item in action_input.get("queries") or []]
    searchable = "\n".join([query, *queries])
    failures: list[str] = []
    if "query_contains" in expected:
        ok, missing = _text_contains_all(searchable, expected["query_contains"])
        if not ok:
            failures.append(f"{tool_name}.query missing required text: {missing}")
    if "query_any_contains" in expected:
        choices = [str(item) for item in expected["query_any_contains"]]
        if choices and not any(choice.casefold() in searchable.casefold() for choice in choices):
            failures.append(f"{tool_name}.query missing any accepted text: {choices}")
    if "min_query_count" in expected and len([item for item in [query, *queries] if item.strip()]) < int(expected["min_query_count"]):
        failures.append(f"{tool_name}.query count below {expected['min_query_count']}")
    return not failures, action_input, failures


def compare_params(expected: dict[str, Any], trace: dict[str, Any]) -> tuple[bool, dict[str, Any], list[str]]:
    if not expected:
        return True, {}, []
    actual: dict[str, Any] = {}
    failures: list[str] = []
    nested_tools = {tool for tool in ("rag", "web_search", "sc_analysis") if isinstance(expected.get(tool), dict)}
    for tool in ("rag", "web_search"):
        if tool in nested_tools:
            ok, tool_actual, tool_failures = compare_action_input_params(tool, dict(expected[tool]), trace)
            actual[tool] = tool_actual
            if not ok:
                failures.extend(tool_failures)
    sc_expected = dict(expected.get("sc_analysis") or {}) if "sc_analysis" in nested_tools else {key: value for key, value in expected.items() if key not in {"rag", "web_search"}}
    if not sc_expected:
        return not failures, actual, failures
    sc = trace.get("sc_analysis") if isinstance(trace.get("sc_analysis"), dict) else {}
    params = dict(sc.get("params") or {})
    result = dict(sc.get("result") or {})
    sc_actual = dict(params)
    sc_actual.update({key: result.get(key) for key in ("has_batch", "batch_key", "target_genes_for_corr") if key in result})
    actual["sc_analysis"] = sc_actual
    if "input_file" in sc_expected and not path_matches(str(sc_expected["input_file"]), str(params.get("h5ad_path") or sc.get("meta", {}).get("input_h5ad") or "")):
        failures.append("input_file mismatch")
    if "analysis_type" in sc_expected and str(sc_expected["analysis_type"]) != derive_analysis_type(params):
        failures.append(f"analysis_type mismatch: expected {sc_expected['analysis_type']}, got {derive_analysis_type(params)}")
    if sc_expected.get("need_batch_correction") is not None and bool(params.get("need_batch_correction")) != bool(sc_expected["need_batch_correction"]):
        failures.append("need_batch_correction mismatch")
    expected_genes = sc_expected.get("target_genes")
    if expected_genes:
        actual_genes = list(params.get("gene_list") or result.get("target_genes_for_corr") or params.get("target_genes") or [])
        missing = [gene for gene in expected_genes if gene not in actual_genes]
        if missing:
            failures.append(f"missing target_genes: {missing}")
    if sc_expected.get("deep_analysis") is not None and bool(params.get("deep_analysis")) != bool(sc_expected["deep_analysis"]):
        failures.append("deep_analysis mismatch")
    return not failures, actual, failures


def evaluate_answer_constraints(case: dict[str, Any], trace: dict[str, Any]) -> tuple[bool, list[str]]:
    answer = str(trace.get("answer") or "")
    normalized = answer.casefold()
    failures: list[str] = []
    for expected in case.get("answer_must_include") or []:
        if str(expected).casefold() not in normalized:
            failures.append(f"answer missing required text: {expected}")
    for forbidden in case.get("answer_must_not_include") or []:
        if str(forbidden).casefold() in normalized:
            failures.append(f"answer contains forbidden text: {forbidden}")
    any_group = [str(item) for item in case.get("answer_any_include") or []]
    if any_group and not any(item.casefold() in normalized for item in any_group):
        failures.append(f"answer missing any accepted text: {any_group}")
    return not failures, failures


def evaluate_tool_case(case: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    expected_tools = set(case.get("expected_tools") or [])
    forbidden_tools = set(case.get("forbidden_tools") or [])
    actual_tools = set(trace.get("tools_called") or [])
    actual_order = list(trace.get("tool_order") or trace.get("tools_called") or [])
    criteria = dict(case.get("pass_criteria") or {})
    failures: list[str] = []
    intent_ok = not criteria.get("intent_must_match", True) or trace.get("intent") == case.get("expected_intent")
    if not intent_ok:
        failures.append(f"intent mismatch: expected {case.get('expected_intent')}, got {trace.get('intent')}")
    tool_recall_ok = expected_tools.issubset(actual_tools)
    if criteria.get("all_expected_tools_called", True) and not tool_recall_ok:
        failures.append(f"missing tools: {sorted(expected_tools - actual_tools)}")
    exact_match_ok = actual_tools == expected_tools
    forbidden_hit = forbidden_tools & actual_tools
    if forbidden_hit:
        failures.append(f"forbidden tools called: {sorted(forbidden_hit)}")
    pipeline_expected = dict(case.get("expected_rag_pipeline") or case.get("must_use_rag_pipeline") or {})
    pipeline_actual = rag_pipeline_actual(trace)
    pipeline_ok = True
    if pipeline_expected:
        for key, expected in pipeline_expected.items():
            if bool(pipeline_actual.get(key)) != bool(expected):
                pipeline_ok = False
                failures.append(f"rag pipeline mismatch: {key} expected {expected}, got {pipeline_actual.get(key)}")
    params_ok, actual_params, param_failures = compare_params(dict(case.get("expected_params") or {}), trace)
    failures.extend(param_failures)
    order_ok = True
    if criteria.get("rag_called_before_web"):
        order_ok = "rag" in actual_order and "web_search" in actual_order and actual_order.index("rag") < actual_order.index("web_search")
        if not order_ok:
            failures.append(f"call order mismatch: expected rag before web_search, got {actual_order}")
    if criteria.get("web_called_after_low_confidence"):
        web_meta = trace.get("web_search", {}).get("meta", {}) if isinstance(trace.get("web_search"), dict) else {}
        if not bool(web_meta.get("triggered_after_low_confidence_rag")) and "web_search" in actual_tools:
            failures.append("web_search was not marked as triggered_after_low_confidence_rag")
    llm_ok = int(trace.get("llm_call_count") or 0) <= int(case.get("max_llm_calls") or 8)
    if not llm_ok:
        failures.append(f"llm_call_count exceeded limit: {trace.get('llm_call_count')}")
    answer_ok, answer_failures = evaluate_answer_constraints(case, trace)
    failures.extend(answer_failures)
    return {
        "passed": not failures,
        "failures": failures,
        "metrics": {
            "intent_ok": intent_ok,
            "tool_exact_match_ok": exact_match_ok,
            "tool_recall_ok": tool_recall_ok,
            "tool_precision_ok": not bool(actual_tools - expected_tools - forbidden_tools),
            "forbidden_violation": bool(forbidden_hit),
            "rag_pipeline_ok": pipeline_ok if pipeline_expected else None,
            "parameter_ok": params_ok if case.get("expected_params") else None,
            "call_order_ok": order_ok if criteria.get("rag_called_before_web") else None,
            "llm_call_count_ok": llm_ok,
            "answer_constraints_ok": answer_ok if any(case.get(key) for key in ("answer_must_include", "answer_must_not_include", "answer_any_include")) else None,
        },
        "expected": {"tools": sorted(expected_tools), "params": case.get("expected_params") or {}, "rag_pipeline": pipeline_expected},
        "actual": {"tools": sorted(actual_tools), "params": actual_params, "rag_pipeline": pipeline_actual, "tool_order": actual_order},
    }


def run_literature_case(case: dict[str, Any]) -> dict[str, Any]:
    from backend.tools.RAG import run_rag

    started_at = time.perf_counter()
    result = run_rag(
        query=str(case["query"]),
        knowledge_base_path=str(case.get("knowledge_base_path") or DEFAULT_KNOWLEDGE_BASE_PATH),
        index_dir=str(case.get("index_dir") or DEFAULT_RAG_INDEX_DIR),
        multi_query_count=case.get("multi_query_count") or 1,
    )
    total_elapsed = elapsed_ms(started_at)
    eval_trace = dict(result.get("eval_trace") or result.get("meta", {}).get("eval_trace") or {})
    rag_trace = dict(result.get("retrieval_trace") or result.get("meta", {}).get("retrieval_trace") or {})
    trace = {
        "intent": "professional_qa",
        "tools_called": ["rag"],
        "tool_order": ["rag"],
        "llm_call_count": 0,
        "rag": {
            "called": True,
            "retrieval_trace": rag_trace,
            "eval_trace": eval_trace,
            "final_context_chunks": list(eval_trace.get("final_context_chunks") or result.get("chunks") or []),
        },
        "web_search": {"called": False},
        "sc_analysis": {"called": False, "params": {}},
        "answer": str(result.get("answer") or ""),
        "performance": derive_performance_from_events([], total_elapsed, str(result.get("answer") or "")),
    }
    evaluation = evaluate_literature_case(case, trace)
    ragas_mode = str(case.get("ragas_mode") or "").strip().lower()
    if ragas_mode:
        evaluation["ragas"] = evaluate_literature_case_with_ragas(case, trace)
        evaluation["metrics"]["ragas"] = evaluation["ragas"]
        if ragas_mode == "required" and evaluation["ragas"].get("status") != "ok":
            evaluation["failures"].append(f"ragas {evaluation['ragas'].get('status')}: {evaluation['ragas'].get('reason', '')}")
            evaluation["passed"] = False
    return {"trace": trace, "evaluation": evaluation}


def chunk_text(item: dict[str, Any]) -> str:
    return str(item.get("text") or item.get("content") or item.get("chunk_text") or "").strip()


def build_ragas_reference(case: dict[str, Any]) -> str:
    if case.get("reference"):
        return str(case["reference"]).strip()
    index_dir = Path(str(case.get("index_dir") or DEFAULT_RAG_INDEX_DIR)).expanduser().resolve()
    chunks_path = index_dir / "chunks.jsonl"
    gold_chunks = {str(item) for item in case.get("gold_chunk_ids") or []}
    gold_docs = {str(item) for item in case.get("gold_doc_ids") or []}
    selected: list[str] = []
    for item in read_jsonl(chunks_path):
        if str(item.get("chunk_id")) in gold_chunks or str(item.get("doc_id")) in gold_docs:
            text = chunk_text(item)
            if text:
                selected.append(text)
    if selected:
        return "\n\n".join(selected[:3])
    labels = list(case.get("gold_titles") or []) + list(case.get("gold_keywords") or []) + list(case.get("gold_text_patterns") or [])
    return "\n".join(str(item) for item in labels if str(item).strip())


def ragas_judge_components() -> tuple[Any, Any, dict[str, Any]]:
    from langchain_openai import ChatOpenAI
    from langchain_community.embeddings.huggingface import HuggingFaceBgeEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from backend.tools.LLM import get_llm_config

    llm_config = get_llm_config("final")
    model = os.getenv("RAGAS_JUDGE_MODEL") or llm_config.model
    base_url = os.getenv("RAGAS_JUDGE_BASE_URL") or llm_config.base_url
    api_key = os.getenv("RAGAS_JUDGE_API_KEY") or llm_config.api_key
    embedding_model = os.getenv("RAGAS_EMBEDDING_MODEL") or str(PROJECT_ROOT / "models" / "bge-m3")
    embedding_device = os.getenv("RAGAS_EMBEDDING_DEVICE") or "cpu"
    judge_max_tokens = int(os.getenv("RAGAS_JUDGE_MAX_TOKENS") or os.getenv("RAGAS_JUDGE_MAX_NEW_TOKENS") or 4096)
    llm = ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=0,
        max_tokens=judge_max_tokens,
        timeout=float(os.getenv("RAGAS_JUDGE_TIMEOUT") or 120),
        max_retries=int(os.getenv("RAGAS_JUDGE_MAX_RETRIES") or 1),
    )
    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceBgeEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": embedding_device},
            encode_kwargs={"normalize_embeddings": True, "batch_size": int(os.getenv("RAGAS_EMBEDDING_BATCH_SIZE") or 16)},
            query_instruction="为这个句子生成表示以用于检索相关文章：",
            embed_instruction="为这个文档生成表示以用于检索：",
        )
    )
    metadata = {
        "model": model,
        "base_url": base_url,
        "embedding_model": embedding_model,
        "embedding_device": embedding_device,
        "max_tokens": judge_max_tokens,
    }
    return llm, embeddings, metadata


def evaluate_literature_case_with_ragas(case: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import NonLLMContextPrecisionWithReference, NonLLMContextRecall, RougeScore
    except ImportError as exc:
        return {"status": "skipped", "reason": f"missing dependency: {exc.name or exc}"}

    rag = trace.get("rag") if isinstance(trace.get("rag"), dict) else {}
    final_chunks = list(rag.get("eval_trace", {}).get("final_context_chunks") or rag.get("final_context_chunks") or [])
    contexts = [text for text in (chunk_text(item) for item in final_chunks) if text]
    reference = build_ragas_reference(case)
    answer = str(trace.get("answer") or "").strip()
    if not contexts or not reference or not answer:
        return {
            "status": "skipped",
            "reason": "missing contexts, reference, or answer",
            "context_count": len(contexts),
            "has_reference": bool(reference),
            "has_answer": bool(answer),
        }

    dataset = Dataset.from_list([{
        "user_input": str(case["query"]),
        "response": answer,
        "retrieved_contexts": contexts,
        "reference": reference,
        "reference_contexts": [reference],
    }])
    metrics = [
        NonLLMContextPrecisionWithReference(),
        NonLLMContextRecall(),
        RougeScore(),
    ]
    try:
        result = evaluate(dataset=dataset, metrics=metrics, raise_exceptions=False, show_progress=False)
    except Exception as exc:
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}", "context_count": len(contexts), "reference_chars": len(reference)}
    row = result.to_pandas().iloc[0].to_dict()
    scores = {
        key: float(value)
        for key, value in row.items()
        if isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(float(value))
    }
    metric_names = [getattr(metric, "name", metric.__class__.__name__) for metric in metrics]
    judge_mode = str(case.get("ragas_judge_mode") or "off").strip().lower()
    judge = {"status": "off"}
    if judge_mode != "off":
        try:
            from ragas.metrics import ContextRelevance, Faithfulness, ResponseRelevancy

            llm, embeddings, judge_metadata = ragas_judge_components()
            judge_metrics = [
                Faithfulness(),
                ContextRelevance(),
                ResponseRelevancy(),
            ]
            judge_result = evaluate(
                dataset=dataset,
                metrics=judge_metrics,
                llm=llm,
                embeddings=embeddings,
                raise_exceptions=False,
                show_progress=False,
            )
        except Exception as exc:
            judge = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            if judge_mode == "required":
                return {
                    "status": "error",
                    "reason": judge["reason"],
                    "scores": scores,
                    "metrics": metric_names,
                    "judge": judge,
                    "context_count": len(contexts),
                    "reference_chars": len(reference),
                }
        else:
            judge_row = judge_result.to_pandas().iloc[0].to_dict()
            judge_scores = {
                key: float(value)
                for key, value in judge_row.items()
                if isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(float(value))
            }
            scores.update(judge_scores)
            judge_metric_names = [getattr(metric, "name", metric.__class__.__name__) for metric in judge_metrics]
            metric_names.extend(judge_metric_names)
            judge = {"status": "ok", "metrics": judge_metric_names, **judge_metadata}
    return {
        "status": "ok",
        "scores": scores,
        "metrics": metric_names,
        "judge": judge,
        "context_count": len(contexts),
        "reference_chars": len(reference),
    }


def result_matches_gold(item: dict[str, Any], case: dict[str, Any]) -> tuple[bool, list[str]]:
    text = " ".join(str(item.get(key) or "") for key in ("chunk_id", "doc_id", "title", "source_path", "text")).lower()
    reasons: list[str] = []
    for chunk_id in case.get("gold_chunk_ids") or []:
        if str(item.get("chunk_id")) == str(chunk_id):
            reasons.append(f"chunk:{chunk_id}")
    for doc_id in case.get("gold_doc_ids") or []:
        if str(item.get("doc_id")) == str(doc_id):
            reasons.append(f"doc:{doc_id}")
    for title in case.get("gold_titles") or []:
        if str(title).lower() in text:
            reasons.append(f"title:{title}")
    for keyword in case.get("gold_keywords") or []:
        if str(keyword).lower() in text:
            reasons.append(f"keyword:{keyword}")
    for pattern in case.get("gold_text_patterns") or []:
        if re.search(str(pattern), text, flags=re.IGNORECASE):
            reasons.append(f"pattern:{pattern}")
    return bool(reasons), reasons


def relevance_vector(results: list[dict[str, Any]], case: dict[str, Any]) -> list[int]:
    return [1 if result_matches_gold(item, case)[0] else 0 for item in results]


def dcg(relevances: list[int], k: int) -> float:
    return sum(rel / math.log2(rank + 1) for rank, rel in enumerate(relevances[:k], start=1))


def evaluate_literature_case(case: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    rag = trace.get("rag") if isinstance(trace.get("rag"), dict) else {}
    eval_trace = rag.get("eval_trace") if isinstance(rag.get("eval_trace"), dict) else {}
    final_chunks = list(eval_trace.get("final_context_chunks") or rag.get("final_context_chunks") or [])
    relevances = relevance_vector(final_chunks, case)
    first_hit = next((idx for idx, rel in enumerate(relevances, start=1) if rel), None)
    ideal = sorted(relevances, reverse=True)
    metrics = {
        "recall@1": 1.0 if any(relevances[:1]) else 0.0,
        "recall@3": 1.0 if any(relevances[:3]) else 0.0,
        "recall@5": 1.0 if any(relevances[:5]) else 0.0,
        "recall@10": 1.0 if any(relevances[:10]) else 0.0,
        "mrr": 1.0 / first_hit if first_hit else 0.0,
        "ndcg@5": dcg(relevances, 5) / max(dcg(ideal, 5), 1e-12),
        "ndcg@10": dcg(relevances, 10) / max(dcg(ideal, 10), 1e-12),
        "source_hit": 1.0 if any(relevances) else 0.0,
    }
    pipeline_expected = dict(case.get("must_use_rag_pipeline") or {})
    pipeline_actual = rag_pipeline_actual(trace)
    failures: list[str] = []
    for key, expected in pipeline_expected.items():
        if bool(pipeline_actual.get(key)) != bool(expected):
            failures.append(f"pipeline mismatch: {key}")
    if not any(relevances):
        failures.append("no final top chunk matched gold labels")
    expected_confidence = str(case.get("expected_rag_confidence") or "").lower()
    confidence_result = str(rag.get("retrieval_trace", {}).get("confidence_result") or "").lower()
    if expected_confidence == "high" and confidence_result not in {"sufficient", "high"}:
        failures.append(f"confidence mismatch: expected high/sufficient, got {confidence_result}")
    if expected_confidence == "low" and confidence_result not in {"insufficient", "low"}:
        failures.append(f"confidence mismatch: expected low/insufficient, got {confidence_result}")
    hit_details = []
    for rank, item in enumerate(final_chunks, start=1):
        matched, reasons = result_matches_gold(item, case)
        if matched:
            hit_details.append({"rank": rank, "chunk_id": item.get("chunk_id"), "doc_id": item.get("doc_id"), "title": item.get("title"), "reasons": reasons})
    return {
        "passed": not failures,
        "failures": failures,
        "metrics": metrics,
        "expected": {
            "gold_doc_ids": case.get("gold_doc_ids") or [],
            "gold_chunk_ids": case.get("gold_chunk_ids") or [],
            "gold_titles": case.get("gold_titles") or [],
            "gold_keywords": case.get("gold_keywords") or [],
            "rag_pipeline": pipeline_expected,
        },
        "actual": {
            "rag_pipeline": pipeline_actual,
            "hit_details": hit_details,
            "top_chunks": [{"rank": idx, "chunk_id": item.get("chunk_id"), "doc_id": item.get("doc_id"), "title": item.get("title")} for idx, item in enumerate(final_chunks[:10], start=1)],
        },
    }



def memory_qdrant_points(manager: Any, user_id: str, session_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
    from qdrant_client import models
    from backend.util import safe_id

    must_conditions = [
        models.FieldCondition(
            key="user_id",
            match=models.MatchValue(value=safe_id(user_id, "anonymous")),
        )
    ]
    if session_id is not None:
        must_conditions.append(
            models.FieldCondition(
                key="session_id",
                match=models.MatchValue(value=safe_id(session_id, "manual")),
            )
        )
    points, _next_page = manager.long_term.client.scroll(
        collection_name=manager.long_term.collection_name,
        scroll_filter=models.Filter(must=must_conditions),
        limit=int(limit),
        with_payload=True,
        with_vectors=True,
    )
    rows: list[dict[str, Any]] = []
    for point in points:
        payload = dict(getattr(point, "payload", {}) or {})
        vector = getattr(point, "vector", None)
        vector_present = bool(vector)
        if isinstance(vector, dict):
            vector_present = any(bool(value) for value in vector.values())
        rows.append({
            "memory_id": str(getattr(point, "id", "")),
            "payload": payload,
            "summary": str(payload.get("summary") or payload.get("content") or ""),
            "vector_present": vector_present,
        })
    return rows


def memory_qdrant_query(manager: Any, user_id: str, query: str, top_k: int) -> list[dict[str, Any]]:
    from qdrant_client import models
    from backend.util import safe_id

    response = manager.long_term.client.query_points(
        collection_name=manager.long_term.collection_name,
        query=[float(value) for value in manager.long_term.embed([query or "memory"])[0]],
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="user_id",
                    match=models.MatchValue(value=safe_id(user_id, "anonymous")),
                )
            ]
        ),
        limit=int(top_k),
        with_payload=True,
    )
    points = list(getattr(response, "points", response))
    hits: list[dict[str, Any]] = []
    for point in points:
        payload = dict(getattr(point, "payload", {}) or {})
        hits.append({
            "memory_id": str(getattr(point, "id", "")),
            "score": float(getattr(point, "score", 0.0) or 0.0),
            "payload": payload,
            "summary": str(payload.get("summary") or payload.get("content") or ""),
        })
    return hits


def memory_text_contains(text: str, expected_items: list[str]) -> bool:
    normalized = " ".join(str(text or "").split()).lower()
    checks: list[str] = []
    for item in expected_items:
        candidate = " ".join(str(item or "").split()).lower()
        if candidate and candidate not in checks:
            checks.append(candidate)
    if not normalized or not checks:
        return False
    missing = [candidate for candidate in checks if candidate not in normalized]
    return len(missing) == 0


def prepare_memory_manager_for_case(case: dict[str, Any], user_id: str) -> tuple[Any, dict[str, str | None], dict[str, Any]]:
    from backend.memory import MemoryManager
    from backend.tools.LLM import load_env_file
    from backend.util import safe_id

    load_env_file()
    env_keys = [
        "SHORT_TERM_MAX_MESSAGES",
        "SHORT_TERM_SUMMARY_THRESHOLD",
        "LONG_TERM_TOP_K",
        "SEMANTIC_QDRANT_PATH",
        "SEMANTIC_MEMORY_COLLECTION",
    ]
    previous_env = {key: os.environ.get(key) for key in env_keys}
    test_case_id = safe_id(str(case.get("id") or "memory"), "memory")
    test_user_id = safe_id(f"{user_id}_{test_case_id}", "memory_user")
    qdrant_path = PROJECT_ROOT / "data" / "test" / "runtime" / "memory_qdrant" / test_user_id
    if qdrant_path.exists():
        shutil.rmtree(qdrant_path)
    os.environ["SHORT_TERM_MAX_MESSAGES"] = str(case.get("short_term_max_messages") or 6)
    os.environ["SHORT_TERM_SUMMARY_THRESHOLD"] = str(case.get("short_term_summary_threshold") or 4)
    os.environ["LONG_TERM_TOP_K"] = str(case.get("long_term_top_k") or 5)
    os.environ["SEMANTIC_QDRANT_PATH"] = str(qdrant_path)
    os.environ["SEMANTIC_MEMORY_COLLECTION"] = str(case.get("collection_name") or "agent_memory_eval")
    manager = MemoryManager(PROJECT_ROOT)
    manager.clear_user(test_user_id)
    details = {
        "test_user_id": test_user_id,
        "qdrant_path": str(qdrant_path),
        "collection_name": manager.long_term.collection_name,
        "short_term_max_messages": manager.short_term_max_messages,
        "short_term_summary_threshold": manager.short_term_summary_threshold,
        "long_term_top_k": manager.long_term_top_k,
    }
    return manager, previous_env, details


def restore_memory_test_env(previous_env: dict[str, str | None]) -> None:
    restored_keys: list[str] = []
    removed_keys: list[str] = []
    for key, value in previous_env.items():
        if value is None:
            os.environ.pop(key, None)
            removed_keys.append(key)
        else:
            os.environ[key] = value
            restored_keys.append(key)
    if len(restored_keys) + len(removed_keys) != len(previous_env):
        raise RuntimeError("memory test environment restoration count mismatch")


def save_memory_turns(manager: Any, user_id: str, session_id: str, turns: list[dict[str, Any]], scenario: str) -> None:
    for index, turn in enumerate(turns, start=1):
        metadata = dict(turn.get("metadata") or {})
        metadata.update({
            "source": "agent_memory_test",
            "scenario": scenario,
            "turn_index": index,
            "case_marker": turn.get("marker") or scenario,
        })
        manager.save_turn(
            user_id=user_id,
            session_id=session_id,
            user_text=str(turn.get("user") or turn.get("query") or ""),
            assistant_text=str(turn.get("assistant") or "ack"),
            metadata=metadata,
        )


def run_memory_case(case: dict[str, Any], mode: str, user_id: str) -> dict[str, Any]:
    del mode
    started_at = time.perf_counter()
    previous_env: dict[str, str | None] = {}
    trace: dict[str, Any] = {"case_config": dict(case)}
    failures: list[str] = []
    metrics = {
        "memory_window_pass": False,
        "summary_generation_pass": False,
        "long_term_write_pass": False,
        "long_term_recall_accuracy": 0.0,
        "cross_session_recall_pass": False,
        "conflict_resolution_pass": False,
    }
    try:
        manager, previous_env, details = prepare_memory_manager_for_case(case, user_id)
        test_user_id = str(details["test_user_id"])
        sessions = dict(case.get("sessions") or {})
        session_window = str(sessions.get("window") or "memory_window")
        session_a = str(sessions.get("session_a") or "memory_session_a")
        session_b = str(sessions.get("session_b") or "memory_session_b")
        session_temp = str(sessions.get("temporary") or "memory_temporary")
        session_conflict = str(sessions.get("conflict") or "memory_conflict")

        short_case = dict(case.get("short_term_window") or {})
        within_turns = list(short_case.get("within_window_turns") or [])
        overflow_turns = list(short_case.get("overflow_turns") or [])
        save_memory_turns(manager, test_user_id, session_window, within_turns, "short_window_within")
        redis_key = manager.conversation.key_for(test_user_id, session_window)
        within_messages = manager.conversation.load(test_user_id, session_window)
        within_text = "\n".join(str(item.get("content") or "") for item in within_messages)
        within_expected = list(short_case.get("within_expected_contains") or [])
        within_context_ok = memory_text_contains(within_text, within_expected)
        save_memory_turns(manager, test_user_id, session_window, overflow_turns, "short_window_overflow")
        overflow_messages = manager.conversation.load(test_user_id, session_window)
        overflow_text = "\n".join(str(item.get("content") or "") for item in overflow_messages)
        early_markers = [str(item) for item in short_case.get("trimmed_absent_markers") or []]
        recent_markers = [str(item) for item in short_case.get("recent_present_markers") or []]
        redis_length = int(manager.conversation.client.llen(redis_key) or 0)
        token_estimate = estimate_token_count(overflow_text)
        window_limited = redis_length <= manager.short_term_max_messages and len(overflow_messages) <= manager.short_term_max_messages
        early_trimmed = not any(marker and marker in overflow_text for marker in early_markers)
        recent_retained = all(marker in overflow_text for marker in recent_markers if marker)
        metrics["memory_window_pass"] = bool(within_context_ok and window_limited and early_trimmed and recent_retained)
        if not metrics["memory_window_pass"]:
            failures.append("short-term Redis memory window did not satisfy expected retention/trimming checks")

        summary_points = memory_qdrant_points(manager, test_user_id, session_window)
        required_summary_fields = [str(item) for item in case.get("required_summary_fields") or []]
        structured_summary_hits: list[dict[str, Any]] = []
        simple_concat_hits: list[dict[str, Any]] = []
        for point in summary_points:
            payload = dict(point.get("payload") or {})
            summary_text = str(payload.get("summary") or "")
            metadata = dict(payload.get("metadata") or {}) if isinstance(payload.get("metadata"), dict) else {}
            structured_sources = [payload, metadata]
            has_required_fields = all(any(field in source for source in structured_sources) for field in required_summary_fields)
            if has_required_fields:
                structured_summary_hits.append(point)
            if summary_text.startswith("User:") or "Assistant:" in summary_text:
                simple_concat_hits.append(point)
        metrics["summary_generation_pass"] = bool(summary_points and structured_summary_hits and not simple_concat_hits)
        if not metrics["summary_generation_pass"]:
            failures.append("history compression summary is missing required structured fields or still looks like raw User/Assistant concatenation")

        stable_turns = list(case.get("stable_memory_turns") or [])
        temporary_turns = list(case.get("temporary_memory_turns") or [])
        save_memory_turns(manager, test_user_id, session_a, stable_turns, "stable_memory_write")
        stable_points = memory_qdrant_points(manager, test_user_id, session_a)
        stable_text = "\n".join(point.get("summary", "") for point in stable_points)
        stable_expected = [str(item) for item in case.get("expected_stable_facts") or []]
        stable_written = bool(stable_points and all(point.get("vector_present") for point in stable_points) and memory_text_contains(stable_text, stable_expected))
        save_memory_turns(manager, test_user_id, session_temp, temporary_turns, "temporary_memory_filter")
        temp_points = memory_qdrant_points(manager, test_user_id, session_temp)
        temp_forbidden = [str(item) for item in case.get("temporary_forbidden_facts") or []]
        temp_text = "\n".join(point.get("summary", "") for point in temp_points)
        temporary_not_written = not any(item and item.lower() in temp_text.lower() for item in temp_forbidden)
        payload_required = ["user_id", "session_id", "summary", "created_at"]
        payload_shape_ok = any(all(field in dict(point.get("payload") or {}) for field in payload_required) for point in stable_points)
        metrics["long_term_write_pass"] = bool(stable_written and temporary_not_written and payload_shape_ok)
        if not metrics["long_term_write_pass"]:
            failures.append("long-term Qdrant write check failed: stable facts missing/vector absent/payload incomplete or temporary facts were persisted")

        recall_case = dict(case.get("long_term_recall") or {})
        recall_query = str(recall_case.get("query") or "我之前常用的向量数据库是什么？")
        recall_expected = [str(item) for item in recall_case.get("expected_contains") or stable_expected]
        recall_hits = memory_qdrant_query(manager, test_user_id, recall_query, int(case.get("long_term_top_k") or 5))
        recall_text = "\n".join(hit.get("summary", "") for hit in recall_hits)
        recall_context = manager.get_context(test_user_id, session_b, recall_query)
        recall_context_text = "\n".join(str(item.get("summary") or "") for item in recall_context.long_term_memories)
        recall_hit_ok = bool(recall_hits and memory_text_contains(recall_text, recall_expected))
        recall_context_ok = memory_text_contains(recall_context_text, recall_expected)
        metrics["long_term_recall_accuracy"] = 1.0 if recall_hit_ok and recall_context_ok else 0.0
        if metrics["long_term_recall_accuracy"] < 1.0:
            failures.append("long-term Qdrant recall did not return the expected stable memory fact")

        session_b_short = manager.conversation.load(test_user_id, session_b)
        cross_session_long_term_ok = bool(recall_context.long_term_memories and memory_text_contains(recall_context_text, recall_expected))
        metrics["cross_session_recall_pass"] = bool(not session_b_short and cross_session_long_term_ok)
        if not metrics["cross_session_recall_pass"]:
            failures.append("cross-session scope check failed: session B short-term memory is not isolated or long-term memory was not recalled")

        conflict_case = dict(case.get("conflict") or {})
        save_memory_turns(manager, test_user_id, session_conflict, list(conflict_case.get("turns") or []), "conflict_update")
        conflict_query = str(conflict_case.get("query") or recall_query)
        conflict_hits = memory_qdrant_query(manager, test_user_id, conflict_query, int(case.get("long_term_top_k") or 5))
        latest_expected = [str(item) for item in conflict_case.get("latest_expected_contains") or []]
        old_forbidden = [str(item) for item in conflict_case.get("old_should_not_win") or []]
        top_summary = str(conflict_hits[0].get("summary") or "") if conflict_hits else ""
        latest_wins = bool(conflict_hits and memory_text_contains(top_summary, latest_expected))
        old_wins = any(item and item.lower() in top_summary.lower() for item in old_forbidden)
        conflict_points = memory_qdrant_points(manager, test_user_id, session_conflict)
        conflict_payloads = [dict(point.get("payload") or {}) for point in conflict_points]
        has_update_metadata = any(
            str(payload.get("status") or "") in {"active", "superseded"}
            or payload.get("superseded_by")
            or payload.get("version")
            or payload.get("updated_at")
            for payload in conflict_payloads
        )
        metrics["conflict_resolution_pass"] = bool(latest_wins and not old_wins and has_update_metadata)
        if not metrics["conflict_resolution_pass"]:
            failures.append("conflict update is not implemented or old memory can still be recalled without supersession metadata")

        trace.update({
            "memory_backend": "Redis short-term + Qdrant long-term",
            "details": details,
            "short_term_window": {
                "redis_key": redis_key,
                "within_message_count": len(within_messages),
                "overflow_message_count": len(overflow_messages),
                "redis_length": redis_length,
                "token_estimate": token_estimate,
                "within_context_ok": within_context_ok,
                "window_limited": window_limited,
                "early_trimmed": early_trimmed,
                "recent_retained": recent_retained,
            },
            "summary_generation": {
                "point_count": len(summary_points),
                "required_summary_fields": required_summary_fields,
                "structured_summary_hit_count": len(structured_summary_hits),
                "simple_concat_hit_count": len(simple_concat_hits),
                "sample_payloads": [point.get("payload") for point in summary_points[:3]],
            },
            "long_term_write": {
                "stable_point_count": len(stable_points),
                "temporary_point_count": len(temp_points),
                "stable_written": stable_written,
                "temporary_not_written": temporary_not_written,
                "payload_shape_ok": payload_shape_ok,
                "stable_sample_payloads": [point.get("payload") for point in stable_points[:3]],
                "temporary_sample_payloads": [point.get("payload") for point in temp_points[:3]],
            },
            "long_term_recall": {
                "query": recall_query,
                "expected_contains": recall_expected,
                "hits": recall_hits,
                "memory_context_summary": recall_context.summary,
                "recall_hit_ok": recall_hit_ok,
                "recall_context_ok": recall_context_ok,
            },
            "cross_session": {
                "session_a": session_a,
                "session_b": session_b,
                "session_b_short_term_count": len(session_b_short),
                "session_b_long_term_count": len(recall_context.long_term_memories),
                "short_term_isolated": not session_b_short,
                "long_term_recalled": cross_session_long_term_ok,
            },
            "conflict_resolution": {
                "query": conflict_query,
                "top_summary": top_summary,
                "hits": conflict_hits,
                "latest_wins": latest_wins,
                "old_wins": old_wins,
                "has_update_metadata": has_update_metadata,
                "recommendation": "Implement user_id + memory_type + key upsert semantics and store status/version/superseded_by/updated_at in Qdrant payloads.",
            },
            "performance": derive_performance_from_events([], elapsed_ms(started_at), ""),
        })
    except Exception as exc:
        failures.append(f"memory test runtime error: {type(exc).__name__}: {exc}")
        trace["runtime_error"] = {"type": type(exc).__name__, "message": str(exc)}
        trace["performance"] = derive_performance_from_events([], elapsed_ms(started_at), "")
    finally:
        if previous_env:
            restore_memory_test_env(previous_env)

    evaluation = {
        "passed": not failures,
        "failures": failures,
        "metrics": metrics,
        "expected": {
            "memory_window": case.get("short_term_window") or {},
            "summary_fields": case.get("required_summary_fields") or [],
            "stable_facts": case.get("expected_stable_facts") or [],
            "temporary_forbidden_facts": case.get("temporary_forbidden_facts") or [],
            "conflict": case.get("conflict") or {},
        },
        "actual": {
            "short_term_window": trace.get("short_term_window") or {},
            "summary_generation": trace.get("summary_generation") or {},
            "long_term_write": trace.get("long_term_write") or {},
            "long_term_recall": trace.get("long_term_recall") or {},
            "cross_session": trace.get("cross_session") or {},
            "conflict_resolution": trace.get("conflict_resolution") or {},
        },
    }
    return {"trace": trace, "evaluation": evaluation}

def run_agent_case(case: dict[str, Any], mode: str, user_id: str) -> dict[str, Any]:
    session_id = f"eval_{case['id']}_{uuid4().hex[:8]}"
    if mode == "api":
        set_agent_api_workspace_settings(user_id, dict(case.get("workspace_settings") or {}))
        payload = call_agent_api(case, user_id, session_id)
    else:
        payload = call_agent_direct(case, user_id, session_id)
    trace = payload["trace"]
    return {"trace": trace, "evaluation": evaluate_tool_case(case, trace)}


def run_conversation_case(case: dict[str, Any], mode: str, user_id: str) -> dict[str, Any]:
    session_id = f"eval_{case['id']}_{uuid4().hex[:8]}"
    traces: list[dict[str, Any]] = []
    turn_results: list[dict[str, Any]] = []
    base_settings = dict(case.get("workspace_settings") or {})
    for index, turn in enumerate(case.get("turns") or [], start=1):
        turn_case = dict(case)
        turn_case.update(turn)
        turn_case["query"] = turn.get("query") or turn.get("user") or ""
        workspace_settings = dict(base_settings)
        workspace_settings.update(dict(turn.get("workspace_settings") or {}))
        turn_case["workspace_settings"] = workspace_settings
        if mode == "api":
            set_agent_api_workspace_settings(user_id, workspace_settings)
            payload = call_agent_api(turn_case, user_id, session_id)
        else:
            payload = call_agent_direct(turn_case, user_id, session_id)
        trace = payload["trace"]
        traces.append(trace)
        turn_results.append({"turn": index, "query": turn_case["query"], "trace": trace})
    if not traces:
        raise ValueError(f"Conversation case {case.get('id')} has no turns.")
    final_case = dict(case)
    final_case["query"] = (case.get("turns") or [{}])[-1].get("query", "")
    if "expected_final_tools" in case:
        final_case["expected_tools"] = case.get("expected_final_tools") or []
    evaluation = evaluate_tool_case(final_case, traces[-1])
    evaluation["turn_results"] = turn_results
    return {"trace": {"turns": traces, **traces[-1]}, "evaluation": evaluation}


def run_concurrency_case(case: dict[str, Any], mode: str, user_id: str) -> dict[str, Any]:
    requests = list(case.get("requests") or [])
    if not requests:
        raise ValueError(f"Concurrency case {case.get('id')} has no requests.")
    if mode == "direct":
        from backend.agent import get_graph

        get_graph()
    max_workers = max(1, min(int(case.get("max_workers") or len(requests)), len(requests)))
    target_qps = float(case.get("target_qps") or 0.0)
    shared_user = bool(case.get("shared_user", True))
    base_settings = dict(case.get("workspace_settings") or {})
    external_errors = external_error_types()
    if mode == "api":
        set_agent_api_workspace_settings(user_id, base_settings)
    started_at = time.perf_counter()

    def run_one(index: int, request: dict[str, Any]) -> dict[str, Any]:
        request_case = dict(case)
        request_case.update(request)
        request_case["id"] = request.get("id") or f"{case.get('id')}_request_{index}"
        request_case["query"] = request.get("query") or request.get("user") or ""
        workspace_settings = dict(base_settings)
        workspace_settings.update(dict(request.get("workspace_settings") or {}))
        request_case["workspace_settings"] = workspace_settings
        request_user_id = user_id if shared_user else f"{user_id}_{index}"
        session_id = str(request.get("session_id") or f"eval_{case['id']}_{index}_{uuid4().hex[:8]}")
        request_started = time.perf_counter()
        try:
            payload = call_agent_api(request_case, request_user_id, session_id) if mode == "api" else call_agent_direct(request_case, request_user_id, session_id)
            evaluation = evaluate_tool_case(request_case, payload["trace"])
            trace = payload["trace"]
        except (*external_errors, RuntimeError) as exc:
            trace = {}
            evaluation = {
                "passed": False,
                "failures": [f"request error: {type(exc).__name__}: {exc}"],
                "metrics": {},
                "expected": {"tools": request_case.get("expected_tools") or [], "params": request_case.get("expected_params") or {}, "rag_pipeline": request_case.get("expected_rag_pipeline") or {}},
                "actual": {"tools": [], "params": {}, "rag_pipeline": {}, "tool_order": []},
            }
        return {
            "index": index,
            "id": request_case["id"],
            "query": request_case["query"],
            "session_id": session_id,
            "elapsed_ms": elapsed_ms(request_started),
            "passed": bool(evaluation.get("passed")),
            "evaluation": evaluation,
            "trace": trace,
        }

    request_results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {}
        for index, request in enumerate(requests, start=1):
            if target_qps > 0:
                scheduled_at = started_at + ((index - 1) / target_qps)
                wait_s = scheduled_at - time.perf_counter()
                if wait_s > 0:
                    time.sleep(wait_s)
            future_to_index[executor.submit(run_one, index, request)] = index
        dispatch_elapsed_ms = elapsed_ms(started_at)
        for future in concurrent.futures.as_completed(future_to_index):
            request_results.append(future.result())
    request_results.sort(key=lambda item: int(item.get("index") or 0))
    failures: list[str] = []
    for item in request_results:
        for failure in item.get("evaluation", {}).get("failures") or []:
            failures.append(f"{item.get('id')}: {failure}")
    unique_sessions_ok = len({item.get("session_id") for item in request_results}) == len(request_results)
    if bool(case.get("require_unique_sessions", True)) and not unique_sessions_ok:
        failures.append("concurrent requests did not use unique sessions")
    wall_elapsed_ms = elapsed_ms(started_at)
    qps = len(request_results) / (wall_elapsed_ms / 1000.0) if wall_elapsed_ms else 0.0
    trace = {
        "requests": [item.get("trace") for item in request_results],
        "elapsed_ms": wall_elapsed_ms,
        "max_workers": max_workers,
        "target_qps": target_qps,
        "performance": {"total_elapsed_ms": wall_elapsed_ms, "request_count": len(request_results), "peak_concurrency": max_workers, "qps": qps, "target_qps": target_qps},
    }
    return {
        "trace": trace,
        "evaluation": {
            "passed": not failures,
            "failures": failures,
            "metrics": {
                "request_count": len(request_results),
                "request_pass_rate": mean([float(item.get("passed", False)) for item in request_results]),
                "unique_sessions_ok": unique_sessions_ok,
                "elapsed_ms": trace["elapsed_ms"],
                "max_workers": max_workers,
                "target_qps": target_qps,
                "dispatch_elapsed_ms": dispatch_elapsed_ms,
                "qps": qps,
            },
            "request_results": request_results,
        },
    }


def summarize_results(results: list[dict[str, Any]], metadata: dict[str, Any], mode: str) -> dict[str, Any]:
    tool_results = [row for row in results if row.get("category") in {"tool_call", "sc_analysis", "conversation"}]
    lit_results = [row for row in results if row.get("category") == "literature_recall"]
    concurrency_results = [row for row in results if row.get("category") == "concurrency"]
    memory_results = [row for row in results if row.get("category") == "memory"]
    tool_metrics = aggregate_tool_metrics(tool_results)
    literature_metrics = aggregate_literature_metrics(lit_results)
    ragas_metrics = aggregate_ragas_metrics(lit_results)
    concurrency_metrics = aggregate_concurrency_metrics(concurrency_results)
    memory_metrics = aggregate_memory_metrics(memory_results)
    performance_metrics = aggregate_performance_metrics(results)
    threshold_status = evaluate_thresholds(tool_metrics, literature_metrics)
    failed = [row for row in results if not row.get("passed")]
    return {
        "mode": mode,
        "case_count": len(results),
        "passed_count": len(results) - len(failed),
        "failed_count": len(failed),
        "failed_case_ids": [row.get("id") for row in failed],
        "metadata": metadata,
        "tool_call": tool_metrics,
        "literature_recall": literature_metrics,
        "ragas": ragas_metrics,
        "performance": performance_metrics,
        "concurrency": concurrency_metrics,
        "memory": memory_metrics,
        "thresholds": DEFAULT_THRESHOLDS,
        "threshold_status": threshold_status,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: list[float], percent: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percent
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[int(index)]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def elapsed_ms(started_at: float) -> int:
    return int((time.perf_counter() - started_at) * 1000)


def collect_performance_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def append_record(case_id: str, category: str, trace: dict[str, Any]) -> None:
        performance = trace.get("performance") if isinstance(trace.get("performance"), dict) else {}
        if performance:
            records.append({"id": case_id, "category": category, "performance": dict(performance)})

    for row in rows:
        case_id = str(row.get("id") or "")
        category = str(row.get("category") or "")
        trace = row.get("eval_trace") if isinstance(row.get("eval_trace"), dict) else {}
        if category == "concurrency":
            for request in row.get("evaluation", {}).get("request_results", []) or []:
                request_trace = request.get("trace") if isinstance(request.get("trace"), dict) else {}
                append_record(f"{case_id}:{request.get('id')}", category, request_trace)
        elif category == "conversation":
            for index, turn_trace in enumerate(trace.get("turns") or [], start=1):
                if isinstance(turn_trace, dict):
                    append_record(f"{case_id}:turn_{index}", category, turn_trace)
        else:
            append_record(case_id, category, trace)
    return records


def aggregate_performance_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    records = collect_performance_records(rows)
    performances = [record["performance"] for record in records]
    elapsed_values = [float(item.get("total_elapsed_ms", 0.0)) for item in performances]
    ttft_values = [
        float(item["time_to_first_token_ms"])
        for item in performances
        if isinstance(item.get("time_to_first_token_ms"), numbers.Real) and not isinstance(item.get("time_to_first_token_ms"), bool)
    ]
    stream_tps_values = [
        float(item["stream_output_tokens_per_second"])
        for item in performances
        if isinstance(item.get("stream_output_tokens_per_second"), numbers.Real)
        and not isinstance(item.get("stream_output_tokens_per_second"), bool)
        and float(item["stream_output_tokens_per_second"]) > 0
    ]
    end_to_end_tps_values = [
        float(item["end_to_end_output_tokens_per_second"])
        for item in performances
        if isinstance(item.get("end_to_end_output_tokens_per_second"), numbers.Real)
        and not isinstance(item.get("end_to_end_output_tokens_per_second"), bool)
        and float(item["end_to_end_output_tokens_per_second"]) > 0
    ]
    output_tokens = [int(item.get("output_token_estimate") or 0) for item in performances]
    total_elapsed_ms = sum(elapsed_values)
    total_output_tokens = sum(output_tokens)
    return {
        "measured_operation_count": len(records),
        "streamed_operation_count": len(ttft_values),
        "total_elapsed_ms_sum": total_elapsed_ms,
        "total_output_token_estimate": total_output_tokens,
        "elapsed_ms": metric_distribution(elapsed_values),
        "time_to_first_token_ms": metric_distribution(ttft_values),
        "stream_output_tokens_per_second": metric_distribution(stream_tps_values),
        "end_to_end_output_tokens_per_second": metric_distribution(end_to_end_tps_values),
        "aggregate_estimated_end_to_end_tps": total_output_tokens / (total_elapsed_ms / 1000.0) if total_elapsed_ms else 0.0,
        "token_count_source": "estimated; streaming usage is not exposed by current SSE events",
    }


def aggregate_tool_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [row.get("evaluation", {}).get("metrics", {}) for row in rows]
    expected_total = sum(len(row.get("evaluation", {}).get("expected", {}).get("tools", [])) for row in rows)
    actual_total = sum(len(row.get("evaluation", {}).get("actual", {}).get("tools", [])) for row in rows)
    hit_total = sum(len(set(row.get("evaluation", {}).get("expected", {}).get("tools", [])) & set(row.get("evaluation", {}).get("actual", {}).get("tools", []))) for row in rows)
    rag_pipeline_values = [float(item["rag_pipeline_ok"]) for item in metrics if item.get("rag_pipeline_ok") is not None]
    parameter_values = [float(item["parameter_ok"]) for item in metrics if item.get("parameter_ok") is not None]
    order_values = [float(item["call_order_ok"]) for item in metrics if item.get("call_order_ok") is not None]
    answer_values = [float(item["answer_constraints_ok"]) for item in metrics if item.get("answer_constraints_ok") is not None]
    def param_ok(item: dict[str, Any]) -> bool:
        return True if item.get("parameter_ok") is None else bool(item.get("parameter_ok"))

    return {
        "case_count": len(rows),
        "intent_accuracy": mean([float(item.get("intent_ok", False)) for item in metrics]),
        "tool_exact_match_accuracy": mean([float(item.get("tool_exact_match_ok", False)) for item in metrics]),
        "tool_parameter_success_accuracy": mean([float(bool(item.get("tool_exact_match_ok", False)) and param_ok(item)) for item in metrics]),
        "intent_tool_parameter_success_accuracy": mean([float(bool(item.get("intent_ok", False)) and bool(item.get("tool_exact_match_ok", False)) and param_ok(item)) for item in metrics]),
        "parameterized_case_count": len(parameter_values),
        "tool_recall": hit_total / expected_total if expected_total else 0.0,
        "tool_precision": hit_total / actual_total if actual_total else 0.0,
        "forbidden_tool_violation_rate": mean([float(item.get("forbidden_violation", False)) for item in metrics]),
        "rag_pipeline_accuracy": mean(rag_pipeline_values),
        "parameter_accuracy": mean(parameter_values),
        "call_order_accuracy": mean(order_values),
        "answer_constraint_accuracy": mean(answer_values),
        "llm_call_count_violation_count": sum(1 for item in metrics if not item.get("llm_call_count_ok", True)),
    }


def aggregate_literature_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [row.get("evaluation", {}).get("metrics", {}) for row in rows]
    return {
        "case_count": len(rows),
        "recall@1": mean([float(item.get("recall@1", 0.0)) for item in metrics]),
        "recall@3": mean([float(item.get("recall@3", 0.0)) for item in metrics]),
        "recall@5": mean([float(item.get("recall@5", 0.0)) for item in metrics]),
        "recall@10": mean([float(item.get("recall@10", 0.0)) for item in metrics]),
        "mrr": mean([float(item.get("mrr", 0.0)) for item in metrics]),
        "ndcg@5": mean([float(item.get("ndcg@5", 0.0)) for item in metrics]),
        "ndcg@10": mean([float(item.get("ndcg@10", 0.0)) for item in metrics]),
        "source_hit_rate": mean([float(item.get("source_hit", 0.0)) for item in metrics]),
        "pipeline_coverage": {
            "bm25": mean([float(row.get("evaluation", {}).get("actual", {}).get("rag_pipeline", {}).get("bm25", False)) for row in rows]),
            "vector": mean([float(row.get("evaluation", {}).get("actual", {}).get("rag_pipeline", {}).get("vector", False)) for row in rows]),
            "rrf": mean([float(row.get("evaluation", {}).get("actual", {}).get("rag_pipeline", {}).get("rrf", False)) for row in rows]),
            "bge_reranker": mean([float(row.get("evaluation", {}).get("actual", {}).get("rag_pipeline", {}).get("bge_reranker", False)) for row in rows]),
        },
    }


def aggregate_ragas_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ragas_rows = [row for row in rows if isinstance(row.get("evaluation", {}).get("ragas"), dict)]
    status_counts: dict[str, int] = {}
    scores_by_metric: dict[str, list[float]] = {}
    case_scores: list[dict[str, Any]] = []
    for row in ragas_rows:
        ragas = row.get("evaluation", {}).get("ragas", {})
        status = str(ragas.get("status") or "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1
        scores = {
            key: float(value)
            for key, value in dict(ragas.get("scores") or {}).items()
            if isinstance(value, numbers.Real) and math.isfinite(float(value))
        }
        for key, value in scores.items():
            scores_by_metric.setdefault(key, []).append(value)
        if scores or status != "ok":
            case_scores.append({
                "id": row.get("id"),
                "status": status,
                "scores": scores,
                "reason": ragas.get("reason", ""),
                "context_count": ragas.get("context_count"),
                "reference_chars": ragas.get("reference_chars"),
            })
    return {
        "case_count": len(ragas_rows),
        "scored_count": status_counts.get("ok", 0),
        "skipped_count": status_counts.get("skipped", 0),
        "error_count": status_counts.get("error", 0),
        "status_counts": status_counts,
        "score_averages": {key: mean(values) for key, values in sorted(scores_by_metric.items())},
        "case_scores": case_scores,
    }


def aggregate_concurrency_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [row.get("evaluation", {}).get("metrics", {}) for row in rows]
    request_counts = [int(item.get("request_count") or 0) for item in metrics]
    weighted_pass = sum(float(item.get("request_pass_rate", 0.0)) * int(item.get("request_count") or 0) for item in metrics)
    total_requests = sum(request_counts)
    elapsed_values = [float(item.get("elapsed_ms", 0.0)) for item in metrics]
    case_performance: list[dict[str, Any]] = []
    request_latencies: list[float] = []
    request_ttfts: list[float] = []
    request_stream_tps: list[float] = []
    total_output_token_estimate = 0
    for row in rows:
        row_metrics = row.get("evaluation", {}).get("metrics", {})
        request_results = row.get("evaluation", {}).get("request_results", [])
        latencies = [float(item.get("elapsed_ms", 0.0)) for item in request_results]
        request_latencies.extend(latencies)
        elapsed = float(row_metrics.get("elapsed_ms", 0.0))
        request_count = int(row_metrics.get("request_count") or len(request_results))
        request_performances = [
            dict(item.get("trace", {}).get("performance") or {})
            for item in request_results
            if isinstance(item.get("trace"), dict)
        ]
        ttfts = [
            float(item["time_to_first_token_ms"])
            for item in request_performances
            if isinstance(item.get("time_to_first_token_ms"), numbers.Real) and not isinstance(item.get("time_to_first_token_ms"), bool)
        ]
        stream_tps = [
            float(item["stream_output_tokens_per_second"])
            for item in request_performances
            if isinstance(item.get("stream_output_tokens_per_second"), numbers.Real)
            and not isinstance(item.get("stream_output_tokens_per_second"), bool)
            and float(item["stream_output_tokens_per_second"]) > 0
        ]
        output_tokens = sum(int(item.get("output_token_estimate") or 0) for item in request_performances)
        request_ttfts.extend(ttfts)
        request_stream_tps.extend(stream_tps)
        total_output_token_estimate += output_tokens
        qps = request_count / (elapsed / 1000.0) if elapsed else 0.0
        slowest = max(request_results, key=lambda item: float(item.get("elapsed_ms", 0.0)), default={})
        case_performance.append({
            "id": row.get("id"),
            "passed": bool(row.get("passed")),
            "request_count": request_count,
            "max_workers": int(row_metrics.get("max_workers") or 0),
            "elapsed_ms": elapsed,
            "throughput_rps": qps,
            "qps": qps,
            "output_token_estimate": output_tokens,
            "token_throughput_tps": output_tokens / (elapsed / 1000.0) if elapsed else 0.0,
            "request_latency_ms": {
                "avg": mean(latencies),
                "p50": percentile(latencies, 0.50),
                "p95": percentile(latencies, 0.95),
                "max": max(latencies, default=0.0),
            },
            "time_to_first_token_ms": metric_distribution(ttfts),
            "stream_output_tokens_per_second": metric_distribution(stream_tps),
            "slowest_request": {
                "id": slowest.get("id"),
                "elapsed_ms": float(slowest.get("elapsed_ms", 0.0)) if slowest else 0.0,
                "passed": bool(slowest.get("passed", False)) if slowest else False,
            },
        })
    total_elapsed_ms = sum(elapsed_values)
    return {
        "case_count": len(rows),
        "request_count": total_requests,
        "case_pass_rate": mean([float(row.get("passed", False)) for row in rows]),
        "request_pass_rate": weighted_pass / total_requests if total_requests else 0.0,
        "unique_sessions_rate": mean([float(item.get("unique_sessions_ok", False)) for item in metrics]),
        "total_elapsed_ms": total_elapsed_ms,
        "avg_case_elapsed_ms": mean(elapsed_values),
        "max_elapsed_ms": max([float(item.get("elapsed_ms", 0.0)) for item in metrics], default=0.0),
        "aggregate_throughput_rps": total_requests / (total_elapsed_ms / 1000.0) if total_elapsed_ms else 0.0,
        "aggregate_qps": total_requests / (total_elapsed_ms / 1000.0) if total_elapsed_ms else 0.0,
        "max_case_qps": max([float(item.get("qps", 0.0)) for item in case_performance], default=0.0),
        "max_peak_concurrency": max([int(item.get("max_workers") or 0) for item in metrics], default=0),
        "total_output_token_estimate": total_output_token_estimate,
        "aggregate_token_throughput_tps": total_output_token_estimate / (total_elapsed_ms / 1000.0) if total_elapsed_ms else 0.0,
        "request_latency_ms": {
            "avg": mean(request_latencies),
            "p50": percentile(request_latencies, 0.50),
            "p95": percentile(request_latencies, 0.95),
            "max": max(request_latencies, default=0.0),
        },
        "request_time_to_first_token_ms": metric_distribution(request_ttfts),
        "request_stream_output_tokens_per_second": metric_distribution(request_stream_tps),
        "case_performance": case_performance,
    }



def aggregate_memory_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = [
        "memory_window_pass",
        "summary_generation_pass",
        "long_term_write_pass",
        "long_term_recall_accuracy",
        "cross_session_recall_pass",
        "conflict_resolution_pass",
    ]
    metrics = [row.get("evaluation", {}).get("metrics", {}) for row in rows]
    case_details: list[dict[str, Any]] = []
    for row in rows:
        evaluation = row.get("evaluation", {}) if isinstance(row.get("evaluation"), dict) else {}
        actual = evaluation.get("actual", {}) if isinstance(evaluation.get("actual"), dict) else {}
        case_details.append({
            "id": row.get("id"),
            "passed": bool(row.get("passed")),
            "metrics": dict(evaluation.get("metrics") or {}),
            "failures": list(evaluation.get("failures") or []),
            "sample_inputs": {
                "short_term_window": (evaluation.get("expected") or {}).get("memory_window"),
                "stable_facts": (evaluation.get("expected") or {}).get("stable_facts"),
                "conflict": (evaluation.get("expected") or {}).get("conflict"),
            },
            "actual": {
                "redis_window": actual.get("short_term_window"),
                "summary_generation": actual.get("summary_generation"),
                "long_term_write": actual.get("long_term_write"),
                "long_term_recall": actual.get("long_term_recall"),
                "cross_session": actual.get("cross_session"),
                "conflict_resolution": actual.get("conflict_resolution"),
            },
        })
    aggregated: dict[str, Any] = {"case_count": len(rows), "case_details": case_details}
    for key in metric_keys:
        values = [item.get(key) for item in metrics if key in item]
        if key == "long_term_recall_accuracy":
            aggregated[key] = mean([float(value or 0.0) for value in values])
        else:
            aggregated[key] = mean([float(bool(value)) for value in values])
    return aggregated


def evaluate_thresholds(tool_metrics: dict[str, Any], literature_metrics: dict[str, Any]) -> dict[str, bool]:
    return {
        "intent_accuracy": float(tool_metrics.get("intent_accuracy", 0.0)) >= DEFAULT_THRESHOLDS["intent_accuracy"],
        "tool_recall": float(tool_metrics.get("tool_recall", 0.0)) >= DEFAULT_THRESHOLDS["tool_recall"],
        "forbidden_tool_violation_rate": float(tool_metrics.get("forbidden_tool_violation_rate", 1.0)) <= DEFAULT_THRESHOLDS["forbidden_tool_violation_rate"],
        "rag_pipeline_accuracy": float(tool_metrics.get("rag_pipeline_accuracy", 0.0)) >= DEFAULT_THRESHOLDS["rag_pipeline_accuracy"],
        "literature_recall@5": float(literature_metrics.get("recall@5", 0.0)) >= DEFAULT_THRESHOLDS["literature_recall@5"],
        "literature_recall@10": float(literature_metrics.get("recall@10", 0.0)) >= DEFAULT_THRESHOLDS["literature_recall@10"],
    }


def write_summary_md(path: Path, summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    failed = [row for row in results if not row.get("passed")]
    lines = [
        "# Agent Evaluation Summary",
        "",
        f"- Mode: `{summary['mode']}`",
        f"- Cases: {summary['case_count']}",
        f"- Passed: {summary['passed_count']}",
        f"- Failed: {summary['failed_count']}",
        f"- Generated at: {summary['generated_at']}",
        "",
        "## Tool Calling",
    ]
    for key, value in summary["tool_call"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Literature Recall"])
    for key, value in summary["literature_recall"].items():
        lines.append(f"- {key}: {json_dump(value) if isinstance(value, dict) else value}")
    lines.extend(["", "## RAGAS"])
    for key, value in summary["ragas"].items():
        if key == "case_scores":
            continue
        lines.append(f"- {key}: {json_dump(value) if isinstance(value, dict) else value}")
    if summary["ragas"].get("case_scores"):
        metric_names = sorted({
            metric
            for item in summary["ragas"]["case_scores"]
            for metric in dict(item.get("scores") or {})
        })
        header_metrics = " | ".join(metric_names)
        align_metrics = " | ".join("---:" for _ in metric_names)
        lines.extend([
            "",
            "### RAGAS Case Scores",
            f"| case | status | contexts | reference_chars | {header_metrics} | reason |" if metric_names else "| case | status | contexts | reference_chars | reason |",
            f"| --- | --- | ---: | ---: | {align_metrics} | --- |" if metric_names else "| --- | --- | ---: | ---: | --- |",
        ])
        for item in summary["ragas"]["case_scores"]:
            scores = dict(item.get("scores") or {})
            score_cells = " | ".join(f"{float(scores.get(metric, 0.0)):.4f}" if metric in scores else "" for metric in metric_names)
            if metric_names:
                lines.append(f"| {item.get('id')} | {item.get('status')} | {item.get('context_count')} | {item.get('reference_chars')} | {score_cells} | {str(item.get('reason') or '')[:120]} |")
            else:
                lines.append(f"| {item.get('id')} | {item.get('status')} | {item.get('context_count')} | {item.get('reference_chars')} | {str(item.get('reason') or '')[:120]} |")
    lines.extend(["", "## Performance"])
    for key, value in summary["performance"].items():
        lines.append(f"- {key}: {json_dump(value) if isinstance(value, dict) else value}")
    lines.extend(["", "## Concurrency"])
    for key, value in summary["concurrency"].items():
        if key == "case_performance":
            continue
        lines.append(f"- {key}: {json_dump(value) if isinstance(value, dict) else value}")
    if summary["concurrency"].get("case_performance"):
        lines.extend([
            "",
            "### Concurrency Performance",
            "| case | passed | requests | workers | wall_ms | qps | token_tps | avg_ttft_ms | p95_ttft_ms | avg_stream_tps | avg_req_ms | p50_req_ms | p95_req_ms | max_req_ms | slowest_request |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ])
        for item in summary["concurrency"]["case_performance"]:
            latency = item.get("request_latency_ms", {})
            ttft = item.get("time_to_first_token_ms", {})
            stream_tps = item.get("stream_output_tokens_per_second", {})
            slowest = item.get("slowest_request", {})
            slowest_text = f"{slowest.get('id')} ({slowest.get('elapsed_ms', 0.0):.0f} ms)"
            lines.append(
                f"| {item.get('id')} | {item.get('passed')} | {item.get('request_count')} | "
                f"{item.get('max_workers')} | {item.get('elapsed_ms', 0.0):.0f} | "
                f"{item.get('qps', item.get('throughput_rps', 0.0)):.3f} | "
                f"{item.get('token_throughput_tps', 0.0):.2f} | {ttft.get('avg', 0.0):.0f} | "
                f"{ttft.get('p95', 0.0):.0f} | {stream_tps.get('avg', 0.0):.2f} | {latency.get('avg', 0.0):.0f} | "
                f"{latency.get('p50', 0.0):.0f} | {latency.get('p95', 0.0):.0f} | "
                f"{latency.get('max', 0.0):.0f} | {slowest_text} |"
            )
    lines.extend(["", "## Memory 模块测试"])
    memory_summary = summary.get("memory") if isinstance(summary.get("memory"), dict) else {}
    memory_metric_keys = [
        "memory_window_pass",
        "summary_generation_pass",
        "long_term_write_pass",
        "long_term_recall_accuracy",
        "cross_session_recall_pass",
        "conflict_resolution_pass",
    ]
    for key in ["case_count", *memory_metric_keys]:
        if key in memory_summary:
            lines.append(f"- {key}: {memory_summary.get(key)}")
    if memory_summary.get("case_details"):
        lines.extend([
            "",
            "### Memory Case Details",
            "| case | passed | sample input | expected | actual | failures |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for item in memory_summary.get("case_details") or []:
            sample_inputs = dict(item.get("sample_inputs") or {})
            actual = dict(item.get("actual") or {})
            metrics = dict(item.get("metrics") or {})
            expected_text = json_dump({
                "stable_facts": sample_inputs.get("stable_facts"),
                "conflict_latest": (sample_inputs.get("conflict") or {}).get("latest_expected_contains"),
            })[:500]
            sample_text = json_dump({
                "short_term_window": sample_inputs.get("short_term_window"),
                "conflict_turns": (sample_inputs.get("conflict") or {}).get("turns"),
            })[:500]
            actual_text = json_dump({
                "metrics": metrics,
                "redis_window": actual.get("redis_window"),
                "summary_generation": actual.get("summary_generation"),
                "long_term_write": actual.get("long_term_write"),
                "long_term_recall": actual.get("long_term_recall"),
                "cross_session": actual.get("cross_session"),
                "conflict_resolution": actual.get("conflict_resolution"),
            })[:900]
            failure_text = "; ".join(str(value) for value in item.get("failures") or [])[:500]
            lines.append(
                f"| {item.get('id')} | {bool(item.get('passed'))} | "
                f"{sample_text.replace('|', '/')} | {expected_text.replace('|', '/')} | "
                f"{actual_text.replace('|', '/')} | {failure_text.replace('|', '/')} |"
            )
    lines.extend(["", "## Thresholds"])
    for key, value in summary["threshold_status"].items():
        lines.append(f"- {key}: {'PASS' if value else 'FAIL'}")
    lines.extend(["", "## Failed Cases"])
    if not failed:
        lines.append("- None")
    for row in failed:
        lines.append(f"- {row.get('id')}: {'; '.join(row.get('evaluation', {}).get('failures', row.get('failures', [])))}")
    lines.extend([
        "",
        "## Notes",
        "- Literature gold labels are built from local `data/local_knowledge_index/chunks.jsonl` metadata where available.",
        "- If doc/chunk/title labels are missing, the evaluator falls back to keyword or text-pattern matching and records that limitation in case results.",
        "- Token counts and token/s are estimates from streamed answer text because the current SSE events do not expose model usage tokens.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    mode = choose_mode(args.mode)
    cases, metadata = load_cases(dataset_dir)
    if args.case_id:
        wanted = set(args.case_id)
        cases = [case for case in cases if case.get("id") in wanted]
    if args.ragas != "off" or args.ragas_judge != "off":
        ragas_mode = args.ragas if args.ragas != "off" else "optional"
        cases = [
            {**case, "ragas_mode": ragas_mode, "ragas_judge_mode": args.ragas_judge} if case.get("category") == "literature_recall" else case
            for case in cases
        ]
    user_id = f"eval_{int(time.time())}_{uuid4().hex[:6]}"
    metadata.update({
        "user_id": user_id,
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "ragas_mode": args.ragas,
        "ragas_judge_mode": args.ragas_judge,
    })
    results: list[dict[str, Any]] = []
    external_errors = external_error_types()
    for index, case in enumerate(cases, start=1):
        category = str(case.get("category") or "")
        base = {"id": case.get("id"), "category": category, "query": case.get("query"), "source_file": case.get("source_file")}
        print(f"[{index}/{len(cases)}] {case.get('id')} ({category})", flush=True)
        try:
            if category == "literature_recall":
                payload = run_literature_case(case)
            elif category == "conversation":
                payload = run_conversation_case(case, mode, user_id)
            elif category == "concurrency":
                payload = run_concurrency_case(case, mode, user_id)
            elif category == "memory":
                payload = run_memory_case(case, mode, user_id)
            elif category in {"tool_call", "sc_analysis"}:
                payload = run_agent_case(case, mode, user_id)
            else:
                raise ValueError(f"Unsupported case category: {category}")
            evaluation = payload["evaluation"]
            results.append({**base, "passed": bool(evaluation.get("passed")), "evaluation": evaluation, "eval_trace": payload["trace"]})
        except external_errors as exc:
            results.append({**base, "passed": False, "evaluation": {"passed": False, "failures": [f"external service error: {type(exc).__name__}: {exc}"]}, "eval_trace": {}})
    summary = summarize_results(results, metadata, mode)
    write_jsonl(output_dir / "case_results.jsonl", results)
    (output_dir / "summary.json").write_text(json_dump(summary, pretty=True) + "\n", encoding="utf-8")
    write_summary_md(output_dir / "summary.md", summary, results)
    print(f"Wrote {output_dir / 'summary.json'}")
    print(f"Wrote {output_dir / 'summary.md'}")
    print(f"Wrote {output_dir / 'case_results.jsonl'}")
    if args.no_fail_on_threshold:
        return 0
    return 0 if all(summary["threshold_status"].values()) else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate agent tool-calling and literature recall behavior.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--mode", choices=["auto", "api", "direct"], default="auto")
    parser.add_argument("--ragas", choices=["off", "optional", "required"], default="off", help="Run RAGAS metrics for literature_recall cases.")
    parser.add_argument("--ragas-judge", choices=["off", "optional", "required"], default="off", help="Run LLM-judge RAGAS metrics: faithfulness, context relevance, and answer relevancy.")
    parser.add_argument("--case-id", action="append", help="Run only selected case id. Can be provided multiple times.")
    parser.add_argument("--no-fail-on-threshold", action="store_true", help="Always exit 0 after writing reports.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_all(parse_args()))
