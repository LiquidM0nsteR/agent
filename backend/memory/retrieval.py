from __future__ import annotations

import time
from typing import Any

from .controls import MemoryAuditLogger
from .policy import MemoryPolicyConfig, MemoryScorer
from .schemas import MemoryContext, MemoryRetrievalPlan
from .store import QdrantLongTermMemory
from ..tools.LLM import get_chat_model
from ..util import config as app_config


class MemoryContextBuilder:
    def build_summary(self, memories: list[dict[str, Any]]) -> str:
        grouped = self._group_memories(memories)
        sections = []
        for group_name, rows in grouped.items():
            if not rows:
                continue
            sections.append(f"[{group_name}]")
            for item in rows:
                content = " ".join(str(item.get("summary") or item.get("content") or "").split())
                rationale = self._rationale(item)
                qualifier = "可能" if float(item.get("confidence") or 0.0) < 0.7 else ""
                score = float(item.get("retrieve_score") or item.get("score") or 0.0)
                sections.append(f"- {qualifier}{content[:500]} (source: {rationale}; score={score:.3f})")
        return "\n".join(sections).strip()

    def _group_memories(self, memories: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        grouped = {
            "user_preferences": [],
            "project_context": [],
            "workflow_constraints": [],
            "profile_context": [],
            "other_context": [],
        }
        for item in memories:
            memory_type = str(item.get("memory_type") or "")
            if memory_type in {"explicit_user_preference", "inferred_user_preference", "negative_preference"}:
                grouped["user_preferences"].append(item)
            elif memory_type == "long_running_project":
                grouped["project_context"].append(item)
            elif memory_type == "workflow_preference":
                grouped["workflow_constraints"].append(item)
            elif memory_type == "stable_user_profile":
                grouped["profile_context"].append(item)
            else:
                grouped["other_context"].append(item)
        return grouped

    def _rationale(self, item: dict[str, Any]) -> str:
        evidence = item.get("evidence") if isinstance(item.get("evidence"), dict) else {}
        rationale = " ".join(str(evidence.get("short_rationale") or item.get("policy_reason") or item.get("source") or "memory").split())
        memory_id = str(item.get("memory_id") or item.get("id") or "")
        if memory_id:
            return f"{rationale}; id={memory_id[:8]}"
        return rationale


def format_memory_context(context: dict[str, Any] | MemoryContext | None) -> str:
    if context is None:
        return ""
    payload = context.to_dict() if isinstance(context, MemoryContext) else dict(context)
    lines = []
    short_term = payload.get("short_term_messages") or []
    if short_term:
        lines.append("Recent conversation:")
        for item in short_term[-8:]:
            role = str(item.get("role") or "user")
            content = " ".join(str(item.get("content") or "").split())
            if content:
                lines.append(f"- {role}: {content[:500]}")
    summary = str(payload.get("summary") or "").strip()
    if summary:
        lines.append("")
        lines.append("Long-term memory:")
        lines.append(summary[:1800])
    return "\n".join(lines).strip()


class MemoryQueryPlanner:
    def __init__(self, config: MemoryPolicyConfig) -> None:
        self.config = config
        self.enabled = config.boolean("retrieval", "planner_enabled", True)
        self.llm = None
        if self.enabled:
            max_tokens = int(app_config.memory.retrieval_planner_max_tokens)
            llm = get_chat_model("router", temperature=0.0, max_tokens=max_tokens, extra_body={"enable_thinking": False})
            self.llm = llm.with_structured_output(MemoryRetrievalPlan, method="json_mode", include_raw=True)

    def plan(self, query: str) -> MemoryRetrievalPlan:
        query_text = " ".join(str(query or "").split())
        if not query_text:
            return MemoryRetrievalPlan(task_relevance_query="")
        if self.llm is None:
            return MemoryRetrievalPlan(task_relevance_query=query_text)
        prompt = f"""
You are a memory retrieval planner. Return one JSON object matching the schema.
This is semantic query understanding for memory retrieval, not string routing.
Choose only memory types and scopes that could help answer the current request.
Do not request sensitive memories unless the current request explicitly needs them.

User request:
{query_text}
""".strip()
        try:
            result = self.llm.invoke(prompt)
            plan = self.parsed_structured_result(result)
        except Exception:
            return MemoryRetrievalPlan(task_relevance_query=query_text)
        if not plan.task_relevance_query:
            plan.task_relevance_query = query_text
        return plan

    def parsed_structured_result(self, result: Any) -> MemoryRetrievalPlan:
        if isinstance(result, dict) and "parsed" in result:
            if result.get("parsing_error") is not None:
                raise result["parsing_error"]
            return result.get("parsed")
        return result


class MemoryRetriever:
    def __init__(self, store: QdrantLongTermMemory, scorer: MemoryScorer, config: MemoryPolicyConfig, audit: MemoryAuditLogger) -> None:
        self.store = store
        self.scorer = scorer
        self.config = config
        self.audit = audit
        self.planner = MemoryQueryPlanner(config)

    def retrieve(self, user_id: str, session_id: str, query: str, top_k: int, retrieval_enabled: bool) -> list[dict[str, Any]]:
        if not retrieval_enabled:
            self.audit.record_retrieval(user_id, query, [], "memory retrieval disabled")
            return []
        query_text = " ".join(str(query or "").split())
        if not query_text:
            return []
        plan = self.planner.plan(query_text)
        candidate_limit = self.config.integer("retrieval", "candidate_limit", 24)
        raw_hits = self.store.search(user_id, plan.task_relevance_query or query_text, max(candidate_limit, top_k))
        scored_hits = self._score_and_filter(raw_hits, plan, session_id)
        scored_hits.sort(key=lambda item: float(item.get("retrieve_score") or 0.0), reverse=True)
        selected = scored_hits[: int(top_k)]
        for payload in selected:
            memory_id = str(payload.get("memory_id") or payload.get("id") or "")
            if memory_id:
                self.store.touch(memory_id, float(payload.get("retrieve_score") or 0.0))
        self.audit.record_retrieval(user_id, query_text, selected, plan.rationale)
        return selected

    def _score_and_filter(self, raw_hits: list[dict[str, Any]], plan: MemoryRetrievalPlan, session_id: str) -> list[dict[str, Any]]:
        min_score = self.config.number("retrieval", "min_retrieve_score", 0.35)
        now = time.time()
        results = []
        for payload in raw_hits:
            if not self._policy_allows(payload, plan, now):
                continue
            semantic_similarity = float(payload.get("score") or 0.0)
            retrieve_score, factors = self.scorer.retrieve_score(payload, plan, semantic_similarity, session_id)
            if retrieve_score < min_score:
                continue
            enriched = dict(payload)
            enriched["retrieve_score"] = retrieve_score
            enriched["retrieve_factors"] = factors
            enriched["retrieval_plan_rationale"] = plan.rationale
            results.append(enriched)
        return results

    def _policy_allows(self, payload: dict[str, Any], plan: MemoryRetrievalPlan, now: float) -> bool:
        status = str(payload.get("status") or "active")
        sensitivity = str(payload.get("sensitivity_level") or "normal")
        expires_at = float(payload.get("expires_at") or 0.0)
        if status != "active":
            return False
        if expires_at and expires_at <= now:
            return False
        if sensitivity == "forbidden":
            return False
        if sensitivity == "sensitive" and not bool(plan.include_sensitive):
            return False
        if payload.get("confirmation_required") or status == "needs_confirmation":
            return False
        return True
