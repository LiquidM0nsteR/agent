from __future__ import annotations

import json
from typing import Any

from .schemas import (
    MemoryCandidate,
    MemoryControlCommand,
    MemoryEvidence,
    MemoryExtractionBatch,
    MemoryExtractionItem,
    MemoryExtractionResult,
)
from ..tools.LLM import get_chat_model
from ..util import config, safe_id


class LLMMemoryExtractor:
    def __init__(self) -> None:
        max_tokens = int(config.memory.extractor_max_tokens)
        llm = get_chat_model(
            "analysis",
            temperature=0.0,
            max_tokens=max_tokens,
            extra_body={"enable_thinking": False},
        )
        self.llm = llm.with_structured_output(MemoryExtractionResult, method="json_mode", include_raw=True)

    def extract_batch(self, messages: list[dict[str, Any]], session_id: str) -> MemoryExtractionBatch:
        normalized_messages = self._normalize_messages(messages)
        if not normalized_messages:
            return MemoryExtractionBatch()
        prompt = self._build_prompt(normalized_messages, session_id)
        try:
            extraction = self.parsed_structured_result(self.llm.invoke(prompt))
        except Exception:
            return MemoryExtractionBatch()
        candidates = [candidate for item in extraction.candidates if (candidate := self._candidate_from_item(item, session_id)) is not None]
        controls = [self._control_from_item(item) for item in extraction.control_actions]
        return MemoryExtractionBatch(candidates=candidates, control_actions=controls)

    def candidates_from_messages(self, messages: list[dict[str, Any]], session_id: str) -> list[MemoryCandidate]:
        batch = self.extract_batch(messages, session_id)
        return list(batch.candidates)


    def parsed_structured_result(self, result: Any) -> MemoryExtractionResult:
        if isinstance(result, dict) and "parsed" in result:
            if result.get("parsing_error") is not None:
                raise result["parsing_error"]
            return result.get("parsed")
        return result

    def _normalize_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, str]]:
        normalized: list[dict[str, str]] = []
        for index, item in enumerate(messages, start=1):
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip().lower()
            content = " ".join(str(item.get("content") or "").split())
            metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            message_id = str(metadata.get("turn_id") or f"{role}_{index}")
            if role and content:
                normalized.append({"id": message_id, "role": role, "content": content})
        return normalized

    def _build_prompt(self, messages: list[dict[str, str]], session_id: str) -> str:
        safe_session = safe_id(session_id, "manual")
        conversation_json = json.dumps(messages, ensure_ascii=False)
        prompt = f"""
You are a long-term memory governance engine. Return one JSON object only.
This is semantic classification, not string-based routing.

Output shape:
{{"candidates": [...], "control_actions": []}}

Hard output requirements:
- For every candidate whose write_policy is not "ignore", content, normalized_content, summary, confidence, memory_type, key, sensitivity_level, stability, access_scope, suggested_action, and model_rationale are mandatory and must be non-empty.
- confidence must be between 0.0 and 1.0. Durable facts explicitly stated by the user should normally be >= 0.80.
- Do not emit empty candidates. If all structured fields would be empty, omit the candidate.
- control_actions must be [] unless the user explicitly asks to forget memory or change memory settings. Never put save, ignore, direct, or long_term in control_actions.

Candidate extraction rules:
- Extract explicit user requests to remember durable preferences or durable project facts.
- Extract stable preferences about language, answer style, code style, tools, frameworks, workflows, long-running projects, durable user profile, and negative preferences.
- Extract compressed history summaries when the window contains useful historical conclusions. Use source="history_compression" and write_policy="summary".
- Do not persist one-off moods, one-day schedules, or transient chat. Mark them ignore when they are important for audit.
- Forbidden secrets such as passwords, API keys, access tokens, private keys, identity numbers, and card numbers must be marked sensitivity_level="forbidden" and suggested_action="reject".
- Sensitive health, protected beliefs, sexuality, minors, biometrics, or similar high-risk personal data should be sensitivity_level="sensitive" and confirmation_required=true unless the user explicitly authorizes storage.
- If a newer statement corrects an older durable fact, use the same stable key and only state the latest fact.
- Equivalent paraphrases must use the same stable key, so storage can merge rather than create duplicates.

Allowed memory_type values:
explicit_user_preference, inferred_user_preference, stable_user_profile, long_running_project,
workflow_preference, negative_preference, temporary_or_contextual_note.
Allowed sensitivity_level values: normal, personal, sensitive, forbidden.
Allowed stability values: ephemeral, medium_term, long_term.
Allowed access_scope values: global, project, workspace, conversation.
Allowed suggested_action values: save, ignore, ask_confirmation, merge, supersede, reject.

Canonical semantic keys:
- default vector database / retrieval storage / vector store -> vector_database
- default web/API/workflow framework stack -> project_default_framework
- default answer language -> answer_language
- code style or backend style -> code_style
- compressed session history -> session_summary:{safe_session}

Control action rules:
- If the user asks to forget something, emit action="forget" with a semantic target.
- If the user disables or enables memory saving/retrieval, emit the corresponding action.
- If the user says not to remember a class of information, emit action="negative_preference".
- If none of these explicit control requests appears, return control_actions as an empty list.

Conversation JSON:
{conversation_json}
"""
        return prompt.strip()

    def _candidate_from_item(self, item: MemoryExtractionItem, session_id: str) -> MemoryCandidate | None:
        key = safe_id(item.key, "")
        write_policy = self._normalize_write_policy(str(item.write_policy or ""), str(item.suggested_action or ""))
        suggested_action = self._normalize_suggested_action(str(item.suggested_action or ""), write_policy)
        memory_type = self._normalize_memory_type(str(item.memory_type or ""))
        sensitivity_level = self._normalize_sensitivity(str(item.sensitivity_level or ""))
        stability = self._normalize_stability(str(item.stability or ""))
        access_scope = self._normalize_scope(str(item.access_scope or ""))
        structured_payload = {
            "user_preferences": list(item.user_preferences),
            "key_facts": list(item.key_facts),
            "task_goals": list(item.task_goals),
            "important_constraints": list(item.important_constraints),
            "historical_conclusions": list(item.historical_conclusions),
        }
        has_structured_content = any(structured_payload.values())
        structured_text = json.dumps(structured_payload, ensure_ascii=False, sort_keys=True) if has_structured_content else ""
        content = " ".join(str(item.content or structured_text).split())
        normalized_content = " ".join(str(item.normalized_content or item.content or structured_text).split())
        summary = " ".join(str(item.summary or item.content or structured_text).split())
        if write_policy == "ignore" and suggested_action == "ignore":
            return MemoryCandidate(
                memory_type=memory_type,
                key=key or "ignored_candidate",
                content=content,
                normalized_content=normalized_content,
                summary=summary,
                evidence=MemoryEvidence(session_id, list(item.source_message_ids), item.evidence_short_rationale),
                confidence=float(item.confidence),
                sensitivity_level=sensitivity_level,
                stability=stability,
                access_scope=access_scope,
                explicitly_requested=bool(item.explicitly_requested),
                confirmation_required=bool(item.confirmation_required),
                write_policy=write_policy,
                suggested_action=suggested_action,
                source=item.source,
                future_utility_score=float(item.future_utility_score),
                specificity_score=float(item.specificity_score),
                model_rationale=item.model_rationale,
            )
        if not key or not content or not summary:
            return None
        candidate = MemoryCandidate(
            memory_type=memory_type,
            key=key,
            content=content,
            normalized_content=normalized_content or content,
            summary=summary,
            evidence=MemoryEvidence(session_id, list(item.source_message_ids), item.evidence_short_rationale),
            confidence=float(item.confidence),
            sensitivity_level=sensitivity_level,
            stability=stability,
            access_scope=access_scope,
            explicitly_requested=bool(item.explicitly_requested),
            confirmation_required=bool(item.confirmation_required),
            write_policy=write_policy,
            suggested_action=suggested_action,
            source=item.source,
            user_preferences=list(item.user_preferences),
            key_facts=list(item.key_facts),
            task_goals=list(item.task_goals),
            important_constraints=list(item.important_constraints),
            historical_conclusions=list(item.historical_conclusions),
            future_utility_score=float(item.future_utility_score),
            specificity_score=float(item.specificity_score),
            model_rationale=item.model_rationale,
        )
        return candidate

    def _normalize_write_policy(self, value: str, suggested_action: str) -> str:
        allowed = {"long_term", "summary", "ignore"}
        normalized = "_".join(str(value or "").strip().lower().split())
        action = "_".join(str(suggested_action or "").strip().lower().split())
        if normalized in allowed:
            return normalized
        if action in {"save", "merge", "supersede", "ask_confirmation"}:
            return "long_term"
        return "ignore"

    def _normalize_suggested_action(self, value: str, write_policy: str) -> str:
        allowed = {"save", "ignore", "ask_confirmation", "merge", "supersede", "reject"}
        normalized = "_".join(str(value or "").strip().lower().split())
        if normalized in allowed:
            return normalized
        if write_policy in {"long_term", "summary"}:
            return "save"
        return "ignore"

    def _normalize_memory_type(self, value: str) -> str:
        allowed = {
            "explicit_user_preference",
            "inferred_user_preference",
            "stable_user_profile",
            "long_running_project",
            "workflow_preference",
            "negative_preference",
            "temporary_or_contextual_note",
        }
        normalized = "_".join(str(value or "").strip().lower().split())
        if normalized in allowed:
            return normalized
        return "temporary_or_contextual_note"

    def _normalize_sensitivity(self, value: str) -> str:
        allowed = {"normal", "personal", "sensitive", "forbidden"}
        normalized = "_".join(str(value or "").strip().lower().split())
        if normalized in allowed:
            return normalized
        return "normal"

    def _normalize_stability(self, value: str) -> str:
        allowed = {"ephemeral", "medium_term", "long_term"}
        normalized = "_".join(str(value or "").strip().lower().split())
        if normalized in allowed:
            return normalized
        return "medium_term"

    def _normalize_scope(self, value: str) -> str:
        allowed = {"global", "project", "workspace", "conversation"}
        normalized = "_".join(str(value or "").strip().lower().split())
        if normalized in allowed:
            return normalized
        return "global"

    def _control_from_item(self, item: Any) -> MemoryControlCommand:
        command = MemoryControlCommand(
            action=str(item.action),
            target=" ".join(str(item.target or "").split()),
            rationale=" ".join(str(item.rationale or "").split()),
            confidence=float(item.confidence),
            sensitivity_level=str(item.sensitivity_level),
        )
        return command
