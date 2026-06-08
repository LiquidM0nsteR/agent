from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from .schemas import MemoryCandidate, MemoryEvidence, MemoryRecord
from ..util import choose_model_device, config, model_resource_lock, safe_id


def _latest_only_memory_text(text: str) -> str:
    # 记忆摘要只保留当前事实，避免旧值在冲突更新召回中继续命中。
    value = str(text or "").strip()
    patterns = [
        r"^(?P<subject>.+?)(?:已)?从\s*(?P<old>[^，。,;；\s]+)\s*(?:更改为|改为|变更为|更新为)\s*(?P<new>[^，。,;；\s]+)",
        r"^(?P<subject>.+?)\s+changed\s+from\s+(?P<old>[^,.;\s]+)\s+to\s+(?P<new>[^,.;\s]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, value, flags=re.IGNORECASE)
        if not match:
            continue
        subject = match.group("subject").strip().rstrip("已 ")
        latest = match.group("new").strip()
        if re.search(r"[\u4e00-\u9fff]", subject):
            return f"{subject}为 {latest}"
        return f"{subject} is {latest}"
    return value


class RedisConversationMemory:
    def __init__(self, redis_url: str, max_messages: int) -> None:
        import redis

        self.client = redis.Redis.from_url(redis_url, decode_responses=True)
        self.client.ping()
        self.max_messages = int(max_messages)
        self.ttl_seconds = int(config.memory.short_term_ttl_seconds)

    def key_for(self, user_id: str, session_id: str) -> str:
        safe_user = safe_id(user_id, "anonymous")
        safe_session = safe_id(session_id, "manual")
        key = f"agent:short:{safe_user}:{safe_session}"
        return key

    def load(self, user_id: str, session_id: str) -> list[dict[str, Any]]:
        key = self.key_for(user_id, session_id)
        rows = self.client.lrange(key, 0, -1)
        messages = [json.loads(row) for row in rows if row]
        filtered = [item for item in messages if isinstance(item, dict)]
        return filtered[-self.max_messages :]

    def save(self, user_id: str, session_id: str, messages: list[dict[str, Any]]) -> None:
        key = self.key_for(user_id, session_id)
        trimmed = [dict(item) for item in messages if isinstance(item, dict)][-self.max_messages :]
        encoded = [json.dumps(item, ensure_ascii=False, default=str) for item in trimmed]
        pipe = self.client.pipeline()
        pipe.delete(key)
        if encoded:
            pipe.rpush(key, *encoded)
            pipe.ltrim(key, -self.max_messages, -1)
            pipe.expire(key, self.ttl_seconds)
        pipe.execute()

    def append(self, user_id: str, session_id: str, messages: list[dict[str, Any]]) -> None:
        existing = self.load(user_id, session_id)
        existing.extend(messages)
        self.save(user_id, session_id, existing)

    def clear_session(self, user_id: str, session_id: str) -> int:
        key = self.key_for(user_id, session_id)
        deleted_count = int(self.client.delete(key) or 0)
        return deleted_count

    def clear_user(self, user_id: str) -> int:
        safe_user = safe_id(user_id, "anonymous")
        keys = list(self.client.scan_iter(f"agent:short:{safe_user}:*"))
        if not keys:
            return 0
        deleted_count = int(self.client.delete(*keys) or 0)
        return deleted_count


class QdrantLongTermMemory:
    def __init__(self, project_root: Path, qdrant_path: str, collection_name: str) -> None:
        from qdrant_client import QdrantClient, models
        from sentence_transformers import SentenceTransformer

        resolved_path = Path(qdrant_path).expanduser()
        self.project_root = project_root
        self.qdrant_path = resolved_path if resolved_path.is_absolute() else project_root / resolved_path
        self.collection_name = collection_name
        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        self._client_lock = threading.RLock()
        self.embedding_model_path = str(config.memory.path("embedding_model_path"))
        self.embedding_device = choose_model_device("memory")
        with model_resource_lock("memory_bge_m3_load"):
            self.embedder = SentenceTransformer(self.embedding_model_path, device=self.embedding_device)
        self.client = QdrantClient(path=str(self.qdrant_path))
        self.vector_size = int(self.embed(["dimension probe"])[0].shape[0])
        with self._client_lock:
            existing_collections = {item.name for item in self.client.get_collections().collections}
            if self.collection_name not in existing_collections:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(size=self.vector_size, distance=models.Distance.COSINE),
                )

    def embed(self, texts: list[str]) -> Any:
        with model_resource_lock("memory_bge_m3_encode"):
            embeddings = self.embedder.encode(texts, batch_size=int(config.memory.embedding_batch_size), normalize_embeddings=True, show_progress_bar=False)
        return embeddings

    def point_id_for(self, user_id: str, key: str) -> str:
        safe_user = safe_id(user_id, "anonymous")
        safe_key = safe_id(key, "item")
        point_id = str(uuid5(NAMESPACE_URL, f"{safe_user}:{safe_key}"))
        return point_id

    def upsert_record(self, record: MemoryRecord) -> dict[str, Any]:
        from qdrant_client import models

        existing_payload = self._existing_payload(record.id)
        now = time.time()
        if existing_payload:
            record.created_at = float(existing_payload.get("created_at") or record.created_at)
            record.version = int(existing_payload.get("version") or 0) + 1
            previous_memory_id = str(existing_payload.get("memory_id") or existing_payload.get("id") or "")
            previous_content = str(existing_payload.get("normalized_content") or existing_payload.get("content") or "")
            if previous_memory_id and previous_content and previous_content != record.normalized_content:
                record.supersedes_memory_ids = sorted(set([*record.supersedes_memory_ids, previous_memory_id]))
                if previous_memory_id != record.id:
                    self._mark_superseded(previous_memory_id, record.id, now)
        record.updated_at = now
        payload = record.to_payload()
        vector_text = record.summary or record.normalized_content or record.content
        vector = [float(value) for value in self.embed([vector_text])[0]]
        with self._client_lock:
            self.client.upsert(
                collection_name=self.collection_name,
                points=[models.PointStruct(id=record.id, vector=vector, payload=payload)],
            )
        return payload

    def _mark_superseded(self, memory_id: str, superseded_by: str, updated_at: float) -> None:
        # 语义匹配到不同 point 时，把旧记忆显式标记为已被新记忆替代。
        with self._client_lock:
            self.client.set_payload(
                collection_name=self.collection_name,
                payload={"status": "superseded", "superseded_by": superseded_by, "updated_at": float(updated_at)},
                points=[memory_id],
            )


    def upsert_memory(self, user_id: str, session_id: str, candidate: MemoryCandidate, metadata: dict[str, Any]) -> dict[str, Any]:
        safe_user = safe_id(user_id, "anonymous")
        safe_session = safe_id(session_id, "manual")
        memory_id = self.point_id_for(safe_user, candidate.key)
        summary = _latest_only_memory_text(candidate.summary or candidate.normalized_content or candidate.content)
        normalized_content = _latest_only_memory_text(candidate.normalized_content or candidate.content or summary)
        record = MemoryRecord(
            id=memory_id,
            user_id=safe_user,
            session_id=safe_session,
            memory_type=candidate.memory_type,
            key=candidate.key,
            content=candidate.content,
            normalized_content=normalized_content,
            summary=summary,
            evidence=candidate.evidence,
            confidence=candidate.confidence,
            sensitivity_level=candidate.sensitivity_level,
            stability=candidate.stability,
            status="active",
            access_scope=candidate.access_scope,
            source=candidate.source,
            explicitly_requested=candidate.explicitly_requested,
            confirmation_required=candidate.confirmation_required,
            user_preferences=list(candidate.user_preferences),
            key_facts=list(candidate.key_facts),
            task_goals=list(candidate.task_goals),
            important_constraints=list(candidate.important_constraints),
            historical_conclusions=list(candidate.historical_conclusions),
            metadata=dict(metadata or {}),
            model_rationale=candidate.model_rationale,
        )
        return self.upsert_record(record)

    def save_summary(self, user_id: str, session_id: str, text: str, metadata: dict[str, Any]) -> None:
        summary_text = " ".join(str(text or "").split())
        if not summary_text:
            return
        structured = {
            "user_preferences": [],
            "key_facts": [summary_text[:400]],
            "task_goals": [],
            "important_constraints": [],
            "historical_conclusions": [],
        }
        summary = json.dumps(structured, ensure_ascii=False, sort_keys=True)
        evidence = MemoryEvidence(source_conversation_id=safe_id(session_id, "manual"), source_message_ids=[], short_rationale="compressed conversation history")
        candidate = MemoryCandidate(
            memory_type="temporary_or_contextual_note",
            key=f"session_summary:{safe_id(session_id, 'manual')}",
            content=summary,
            normalized_content=summary,
            summary=summary,
            evidence=evidence,
            confidence=0.75,
            sensitivity_level="normal",
            stability="medium_term",
            access_scope="conversation",
            write_policy="summary",
            suggested_action="save",
            source="history_compression",
            key_facts=structured["key_facts"],
        )
        self.upsert_memory(user_id, session_id, candidate, metadata)

    def search(self, user_id: str, query: str, top_k: int) -> list[dict[str, Any]]:
        from qdrant_client import models

        query_text = " ".join(str(query or "").split())
        if not query_text:
            return []
        query_vector = [float(value) for value in self.embed([query_text])[0]]
        with self._client_lock:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=models.Filter(
                    must=[
                        models.FieldCondition(key="user_id", match=models.MatchValue(value=safe_id(user_id, "anonymous"))),
                        models.FieldCondition(key="status", match=models.MatchValue(value="active")),
                    ]
                ),
                limit=int(top_k),
                with_payload=True,
            )
        points = list(getattr(response, "points", response))
        results = [self._payload_from_scored_point(point) for point in points]
        return results

    def list_memories(self, user_id: str, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        from qdrant_client import models

        conditions = [models.FieldCondition(key="user_id", match=models.MatchValue(value=safe_id(user_id, "anonymous")))]
        if status:
            conditions.append(models.FieldCondition(key="status", match=models.MatchValue(value=status)))
        with self._client_lock:
            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(must=conditions),
                limit=int(limit),
                with_payload=True,
                with_vectors=False,
            )
        payloads = []
        for record in records:
            payload = dict(getattr(record, "payload", {}) or {})
            payload["memory_id"] = str(getattr(record, "id", payload.get("memory_id", "")))
            payloads.append(payload)
        payloads.sort(key=lambda item: float(item.get("updated_at") or 0.0), reverse=True)
        return payloads

    def update_status(self, memory_id: str, status: str) -> dict[str, Any]:
        payload = self._existing_payload(memory_id)
        if not payload:
            return {}
        record = MemoryRecord.from_payload(payload)
        record.status = status
        record.updated_at = time.time()
        return self.upsert_record(record)

    def touch(self, memory_id: str, retrieve_score: float) -> None:
        payload = self._existing_payload(memory_id)
        if not payload:
            return
        record = MemoryRecord.from_payload(payload)
        record.last_used_at = time.time()
        record.retrieve_score = float(retrieve_score)
        self.upsert_record(record)

    def delete_user(self, user_id: str) -> int:
        payloads = self.list_memories(user_id, status=None, limit=1000)
        count = 0
        for payload in payloads:
            memory_id = str(payload.get("memory_id") or payload.get("id") or "")
            if memory_id and self.update_status(memory_id, "deleted"):
                count += 1
        return count

    def delete_session(self, user_id: str, session_id: str) -> int:
        payloads = self.list_memories(user_id, status=None, limit=1000)
        safe_session = safe_id(session_id, "manual")
        count = 0
        for payload in payloads:
            memory_id = str(payload.get("memory_id") or payload.get("id") or "")
            if str(payload.get("session_id") or "") == safe_session and memory_id and self.update_status(memory_id, "deleted"):
                count += 1
        return count

    def _payload_from_scored_point(self, point: Any) -> dict[str, Any]:
        payload = dict(getattr(point, "payload", {}) or {})
        payload["memory_id"] = str(getattr(point, "id", payload.get("memory_id", "")))
        payload["score"] = float(getattr(point, "score", 0.0) or 0.0)
        return payload

    def _existing_payload(self, point_id: str) -> dict[str, Any]:
        with self._client_lock:
            records = self.client.retrieve(collection_name=self.collection_name, ids=[point_id], with_payload=True, with_vectors=False)
        if not records:
            return {}
        payload = dict(getattr(records[0], "payload", {}) or {})
        payload["memory_id"] = str(getattr(records[0], "id", payload.get("memory_id", "")))
        return payload


class LangGraphRedisCheckpointer:
    def __init__(self, redis_url: str) -> None:
        from langgraph.checkpoint.redis import RedisSaver

        self.context = RedisSaver.from_conn_string(redis_url)
        self.checkpointer = self.context.__enter__()
        self.checkpointer.setup()
