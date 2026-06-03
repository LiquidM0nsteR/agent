from __future__ import annotations

import time
from typing import Any

TOKEN_USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "reasoning_tokens",
)


def numeric_token_value(payload: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        raw_value = payload.get(key)
        if raw_value is None:
            continue
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            continue
        if value >= 0:
            return value
    return None


def collect_usage_payloads(response: Any) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    if isinstance(response, dict):
        for key in ("usage_metadata", "token_usage", "usage", "llm_output", "response_metadata", "additional_kwargs"):
            value = response.get(key)
            if isinstance(value, dict):
                payloads.append(value)
        return payloads

    for attr in ("usage_metadata", "response_metadata", "additional_kwargs", "llm_output"):
        value = getattr(response, attr, None)
        if isinstance(value, dict):
            payloads.append(value)

    response_metadata = getattr(response, "response_metadata", None)
    if isinstance(response_metadata, dict):
        for key in ("token_usage", "usage"):
            value = response_metadata.get(key)
            if isinstance(value, dict):
                payloads.append(value)

    additional_kwargs = getattr(response, "additional_kwargs", None)
    if isinstance(additional_kwargs, dict):
        for key in ("token_usage", "usage"):
            value = additional_kwargs.get(key)
            if isinstance(value, dict):
                payloads.append(value)

    return payloads


def extract_token_usage(response: Any) -> dict[str, Any]:
    usage = {
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
        "cached_tokens": None,
        "reasoning_tokens": None,
        "available": False,
    }
    for payload in collect_usage_payloads(response):
        input_tokens = numeric_token_value(payload, ("input_tokens", "prompt_tokens"))
        output_tokens = numeric_token_value(payload, ("output_tokens", "completion_tokens"))
        total_tokens = numeric_token_value(payload, ("total_tokens",))
        cached_tokens = numeric_token_value(payload, ("cached_tokens", "cache_read_input_tokens"))
        reasoning_tokens = numeric_token_value(payload, ("reasoning_tokens",))
        if input_tokens is not None and usage["input_tokens"] is None:
            usage["input_tokens"] = input_tokens
        if output_tokens is not None and usage["output_tokens"] is None:
            usage["output_tokens"] = output_tokens
        if total_tokens is not None and usage["total_tokens"] is None:
            usage["total_tokens"] = total_tokens
        if cached_tokens is not None and usage["cached_tokens"] is None:
            usage["cached_tokens"] = cached_tokens
        if reasoning_tokens is not None and usage["reasoning_tokens"] is None:
            usage["reasoning_tokens"] = reasoning_tokens

    if usage["total_tokens"] is None and usage["input_tokens"] is not None and usage["output_tokens"] is not None:
        usage["total_tokens"] = int(usage["input_tokens"]) + int(usage["output_tokens"])
    usage["available"] = any(usage[key] is not None for key in TOKEN_USAGE_KEYS if key in usage)
    return usage


def aggregate_token_usage(records: list[dict[str, Any]]) -> dict[str, Any]:
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "available": False,
    }
    for record in records:
        if not isinstance(record, dict):
            continue
        token_usage = record.get("token_usage") if "token_usage" in record else record
        if not isinstance(token_usage, dict) or not token_usage.get("available"):
            continue
        totals["available"] = True
        for key in ("input_tokens", "output_tokens", "total_tokens", "cached_tokens", "reasoning_tokens"):
            value = token_usage.get(key)
            if value is None:
                continue
            try:
                totals[key] += int(value)
            except (TypeError, ValueError):
                continue
    return totals


def collect_message_token_records(agent_result: dict[str, Any], tool_result: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for trace in list(agent_result.get("llm_traces") or []):
        if isinstance(trace, dict) and isinstance(trace.get("token_usage"), dict):
            records.append({"source": str(trace.get("label") or "llm"), "token_usage": dict(trace["token_usage"])})

    for result in list((agent_result.get("current_tool_results") or {}).values()):
        if not isinstance(result, dict):
            continue
        metrics = result.get("metrics")
        if isinstance(metrics, dict) and isinstance(metrics.get("token_usage"), dict):
            records.append({"source": str(result.get("tool_name") or "tool"), "token_usage": dict(metrics["token_usage"])})

    metrics = tool_result.get("metrics") if isinstance(tool_result, dict) else None
    if isinstance(metrics, dict) and isinstance(metrics.get("token_usage"), dict):
        records.append({"source": str(tool_result.get("tool_name") or "tool_result"), "token_usage": dict(metrics["token_usage"])})
    return records


def build_message_metrics(
    *,
    agent_result: dict[str, Any],
    tool_result: dict[str, Any],
    request_started_at: float,
    first_answer_delta_at: float | None,
    final_payload_started_at: float,
) -> dict[str, Any]:
    finished_at = time.perf_counter()
    token_records = collect_message_token_records(agent_result, tool_result)
    token_usage = aggregate_token_usage([record["token_usage"] for record in token_records])
    latency = {
        "server_total_ms": round((finished_at - request_started_at) * 1000, 2),
        "agent_execution_ms": round((final_payload_started_at - request_started_at) * 1000, 2),
        "first_answer_delta_ms": round((first_answer_delta_at - request_started_at) * 1000, 2) if first_answer_delta_at is not None else None,
        "completed_at_ms": round(time.time() * 1000),
    }
    return {
        "latency": latency,
        "token_usage": token_usage,
        "token_records": token_records,
        "llm_call_count": len([record for record in token_records if record.get("token_usage", {}).get("available")]),
    }
