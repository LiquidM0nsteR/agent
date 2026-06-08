from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from .controls import MemoryAuditLogger, MemoryControlStore
from .extractor import LLMMemoryExtractor
from .policy import MemoryPolicyEngine, MemoryScorer, load_memory_policy
from .resolver import MemoryResolver
from .retrieval import MemoryContextBuilder, MemoryRetriever
from .schemas import MemoryCandidate, MemoryContext, MemoryControlCommand, MemoryEvidence, MemoryRecord
from .store import LangGraphRedisCheckpointer, QdrantLongTermMemory, RedisConversationMemory
from ..tools.LLM import load_env_file
from ..util import config, safe_id


class MemoryManager:
    def __init__(self, project_root: str | Path | None = None) -> None:
        load_env_file()
        self.project_root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[2]
        self.redis_url = str(os.getenv("REDIS_URL") or config.memory.redis_url).strip()
        if not self.redis_url:
            raise RuntimeError("REDIS_URL is required for short-term memory and LangGraph checkpoints.")
        self.short_term_max_messages = int(os.getenv("SHORT_TERM_MAX_MESSAGES") or config.memory.short_term_max_messages)
        self.short_term_summary_threshold = int(os.getenv("SHORT_TERM_SUMMARY_THRESHOLD") or config.memory.short_term_summary_threshold)
        self.long_term_top_k = int(os.getenv("LONG_TERM_TOP_K") or config.memory.long_term_top_k)
        self.policy_config = load_memory_policy(self.project_root)
        self.scorer = MemoryScorer(self.policy_config)
        self.audit = MemoryAuditLogger(self.project_root, self.policy_config)
        self.policy = MemoryPolicyEngine(self.policy_config, self.scorer)
        self.extractor = LLMMemoryExtractor()
        self.conversation = RedisConversationMemory(self.redis_url, self.short_term_max_messages)
        self.long_term = QdrantLongTermMemory(
            project_root=self.project_root,
            qdrant_path=str(os.getenv("SEMANTIC_QDRANT_PATH") or config.memory.semantic_qdrant_path),
            collection_name=str(os.getenv("SEMANTIC_MEMORY_COLLECTION") or config.memory.semantic_memory_collection),
        )
        self.resolver = MemoryResolver(self.long_term, self.policy_config)
        self.context_builder = MemoryContextBuilder()
        self.controls = MemoryControlStore(self.project_root)
        self.retriever = MemoryRetriever(self.long_term, self.scorer, self.policy_config, self.audit)
        self.checkpointer = LangGraphRedisCheckpointer(self.redis_url).checkpointer

    def get_checkpointer(self) -> Any:
        checkpointer = self.checkpointer
        if checkpointer is None:
            raise RuntimeError("LangGraph Redis checkpointer is not initialized.")
        return checkpointer

    def get_context(
        self,
        user_id: str,
        session_id: str,
        query: str,
        workspace_settings: dict[str, Any] | None = None,
    ) -> MemoryContext:
        short_term = self.conversation.load(user_id, session_id)
        effective_settings = self._effective_memory_settings(user_id, workspace_settings)
        long_term = self.retriever.retrieve(
            user_id=user_id,
            session_id=session_id,
            query=query,
            top_k=self.long_term_top_k,
            retrieval_enabled=bool(effective_settings.get("retrieve_enabled")),
        )
        summary = self.context_builder.build_summary(long_term)
        return MemoryContext(short_term_messages=short_term, long_term_memories=long_term, summary=summary)

    def save_turn(
        self,
        user_id: str,
        session_id: str,
        user_text: str,
        assistant_text: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        payload = dict(metadata or {})
        messages = [
            {"role": "user", "content": str(user_text or ""), "metadata": payload},
            {"role": "assistant", "content": str(assistant_text or ""), "metadata": payload},
        ]
        self.conversation.append(user_id, session_id, messages)
        window_messages = self.conversation.load(user_id, session_id)
        if len(window_messages) < self.short_term_summary_threshold:
            return
        workspace_settings = payload.get("workspace_settings") if isinstance(payload.get("workspace_settings"), dict) else {}
        effective_settings = self._effective_memory_settings(user_id, workspace_settings)
        batch = self.extractor.extract_batch(window_messages, session_id)
        for command in batch.control_actions:
            result = self.apply_control(user_id, command)
            self.audit.record_control(user_id, command, result)
        raw_text = "\n".join(str(item.get("content") or "") for item in window_messages if isinstance(item, dict))
        summary_candidate = self._build_history_summary_candidate(session_id, window_messages, batch.candidates)
        self._process_candidate(user_id, session_id, summary_candidate, payload, raw_text, bool(effective_settings.get("save_enabled")))
        for candidate in batch.candidates:
            self._process_candidate(user_id, session_id, candidate, payload, raw_text, bool(effective_settings.get("save_enabled")))

    def list_memories(self, user_id: str, status: str | None = "active", limit: int = 100) -> list[dict[str, Any]]:
        memories = self.long_term.list_memories(user_id, status=status, limit=limit)
        return memories

    def delete_memory(self, user_id: str, memory_id: str) -> dict[str, Any]:
        payload = self.long_term._existing_payload(memory_id)
        if not payload or str(payload.get("user_id") or "") != safe_id(user_id, "anonymous"):
            return {"status": "not_found", "memory_id": memory_id}
        updated = self.long_term.update_status(memory_id, "deleted")
        return {"status": "deleted" if updated else "not_found", "memory_id": memory_id}

    def confirm_memory(self, user_id: str, memory_id: str) -> dict[str, Any]:
        payload = self.long_term._existing_payload(memory_id)
        if not payload or str(payload.get("user_id") or "") != safe_id(user_id, "anonymous"):
            return {"status": "not_found", "memory_id": memory_id}
        record = MemoryRecord.from_payload(payload)
        record.status = "active"
        record.confirmation_required = False
        record.updated_at = time.time()
        updated = self.long_term.upsert_record(record)
        return {"status": "active", "memory": updated}

    def forget(self, user_id: str, target: str, limit: int = 5) -> dict[str, Any]:
        query = " ".join(str(target or "").split())
        if not query:
            return {"status": "ignored", "deleted_count": 0, "reason": "empty forget target"}
        hits = self.long_term.search(user_id, query, limit)
        deleted = []
        threshold = self.policy_config.number("dedupe", "semantic_supersede_threshold", 0.88)
        for hit in hits:
            memory_id = str(hit.get("memory_id") or hit.get("id") or "")
            if memory_id and float(hit.get("score") or 0.0) >= threshold:
                self.long_term.update_status(memory_id, "deleted")
                deleted.append(memory_id)
        return {"status": "ok", "deleted_count": len(deleted), "memory_ids": deleted}

    def get_user_memory_settings(self, user_id: str) -> dict[str, Any]:
        settings = self.controls.get_settings(user_id)
        return settings

    def update_user_memory_settings(self, user_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        settings = self.controls.update_settings(user_id, updates)
        return settings

    def clear_session(self, user_id: str, session_id: str) -> int:
        cleared = self.conversation.clear_session(user_id, session_id)
        cleared += self.long_term.delete_session(user_id, session_id)
        memory_dir = self.project_root / "data" / "users" / safe_id(user_id) / "sessions" / safe_id(session_id, "manual") / "memory"
        if memory_dir.exists():
            shutil.rmtree(memory_dir)
            cleared += 1
        return cleared

    def clear_user(self, user_id: str) -> int:
        cleared = self.conversation.clear_user(user_id)
        cleared += self.long_term.delete_user(user_id)
        memory_dir = self.project_root / "data" / "users" / safe_id(user_id) / "memory"
        if memory_dir.exists():
            shutil.rmtree(memory_dir)
            cleared += 1
        return cleared

    def apply_control(self, user_id: str, command: MemoryControlCommand) -> dict[str, Any]:
        action = command.action
        if action == "forget":
            return self.forget(user_id, command.target)
        if action == "disable_saving":
            settings = self.update_user_memory_settings(user_id, {"save_enabled": False})
            return {"status": "ok", "settings": settings}
        if action == "enable_saving":
            settings = self.update_user_memory_settings(user_id, {"save_enabled": True})
            return {"status": "ok", "settings": settings}
        if action == "disable_retrieval":
            settings = self.update_user_memory_settings(user_id, {"retrieve_enabled": False})
            return {"status": "ok", "settings": settings}
        if action == "enable_retrieval":
            settings = self.update_user_memory_settings(user_id, {"retrieve_enabled": True})
            return {"status": "ok", "settings": settings}
        if action == "negative_preference":
            settings = self.update_user_memory_settings(user_id, {"negative_preference": command.target})
            return {"status": "ok", "settings": settings}
        return {"status": "ignored", "reason": f"unsupported control action: {action}"}

    def _process_candidate(
        self,
        user_id: str,
        session_id: str,
        candidate: MemoryCandidate,
        metadata: dict[str, Any],
        raw_text: str,
        save_enabled: bool,
    ) -> None:
        direct_payload, similar_hits, redundancy = self.resolver.inspect_existing(user_id, candidate)
        decision = self.policy.evaluate(candidate, raw_text, redundancy, save_enabled)
        resolution = self.resolver.resolve(user_id, candidate, decision, direct_payload, similar_hits)
        self.audit.record_candidate(user_id, resolution.candidate, resolution.decision)
        if resolution.decision.decision not in {"save", "merge", "supersede", "ask_confirmation"}:
            return
        status = "needs_confirmation" if resolution.decision.decision == "ask_confirmation" else "active"
        memory_id = resolution.target_memory_id or self.long_term.point_id_for(user_id, candidate.key)
        record = self._record_from_candidate(user_id, session_id, resolution.candidate, metadata, resolution.decision, memory_id, status)
        self.long_term.upsert_record(record)

    def _build_history_summary_candidate(
        self,
        session_id: str,
        window_messages: list[dict[str, Any]],
        candidates: list[MemoryCandidate],
    ) -> MemoryCandidate:
        safe_session = safe_id(session_id, "manual")
        source_ids: list[str] = []
        for index, item in enumerate(window_messages, start=1):
            metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            message_id = str(metadata.get("turn_id") or f"window_{index}")
            if message_id and message_id not in source_ids:
                source_ids.append(message_id)
        durable_summaries = [candidate.summary for candidate in candidates if candidate.summary and candidate.stability == "long_term"]
        structured = {
            "user_preferences": [item for candidate in candidates for item in candidate.user_preferences][:5],
            "key_facts": durable_summaries[:5] or [f"Compressed recent session window with {len(window_messages)} messages."],
            "task_goals": [item for candidate in candidates for item in candidate.task_goals][:5],
            "important_constraints": [item for candidate in candidates for item in candidate.important_constraints][:5],
            "historical_conclusions": [item for candidate in candidates for item in candidate.historical_conclusions][:5],
        }
        summary_text = json.dumps(structured, ensure_ascii=False, sort_keys=True)
        evidence = MemoryEvidence(
            source_conversation_id=safe_session,
            source_message_ids=source_ids[:20],
            short_rationale="structured compression of the short-term memory window",
        )
        candidate = MemoryCandidate(
            memory_type="temporary_or_contextual_note",
            key=f"session_summary:{safe_session}",
            content=summary_text,
            normalized_content=summary_text,
            summary=summary_text,
            evidence=evidence,
            confidence=0.8,
            sensitivity_level="normal",
            stability="medium_term",
            access_scope="conversation",
            write_policy="summary",
            suggested_action="save",
            source="history_compression",
            key_facts=list(structured["key_facts"]),
            user_preferences=list(structured["user_preferences"]),
            task_goals=list(structured["task_goals"]),
            important_constraints=list(structured["important_constraints"]),
            historical_conclusions=list(structured["historical_conclusions"]),
            future_utility_score=0.4,
            specificity_score=0.6,
            model_rationale="Structured history compression summary generated by the memory pipeline.",
        )
        return candidate

    def _record_from_candidate(
        self,
        user_id: str,
        session_id: str,
        candidate: MemoryCandidate,
        metadata: dict[str, Any],
        decision: Any,
        memory_id: str,
        status: str,
    ) -> MemoryRecord:
        now = time.time()
        record = MemoryRecord(
            id=memory_id,
            user_id=safe_id(user_id, "anonymous"),
            session_id=safe_id(session_id, "manual"),
            memory_type=candidate.memory_type,
            key=candidate.key,
            content=candidate.content,
            normalized_content=candidate.normalized_content,
            summary=candidate.summary,
            evidence=candidate.evidence,
            confidence=float(candidate.confidence),
            sensitivity_level=candidate.sensitivity_level,
            stability=candidate.stability,
            status=status,
            created_at=now,
            updated_at=now,
            access_scope=candidate.access_scope,
            source=candidate.source,
            explicitly_requested=bool(candidate.explicitly_requested),
            confirmation_required=status == "needs_confirmation",
            user_preferences=list(candidate.user_preferences),
            key_facts=list(candidate.key_facts),
            task_goals=list(candidate.task_goals),
            important_constraints=list(candidate.important_constraints),
            historical_conclusions=list(candidate.historical_conclusions),
            metadata=dict(metadata or {}),
            save_score=float(decision.score),
            score_factors=dict(decision.score_factors),
            policy_reason=str(decision.policy_reason),
            model_rationale=candidate.model_rationale,
        )
        return record

    def _effective_memory_settings(self, user_id: str, workspace_settings: dict[str, Any] | None) -> dict[str, Any]:
        user_settings = self.controls.get_settings(user_id)
        workspace = dict(workspace_settings or {})
        semantic_enabled = bool(workspace.get("enable_semantic_memory", True))
        profile_enabled = bool(workspace.get("enable_profile_memory", True))
        settings = {
            "save_enabled": bool(user_settings.get("save_enabled", True)) and (semantic_enabled or profile_enabled),
            "retrieve_enabled": bool(user_settings.get("retrieve_enabled", True)) and semantic_enabled,
        }
        return settings


_MEMORY_MANAGER: MemoryManager | None = None
_MEMORY_MANAGER_LOCK = threading.Lock()


def get_memory_manager() -> MemoryManager:
    global _MEMORY_MANAGER
    if _MEMORY_MANAGER is None:
        with _MEMORY_MANAGER_LOCK:
            if _MEMORY_MANAGER is None:
                _MEMORY_MANAGER = MemoryManager()
    return _MEMORY_MANAGER
