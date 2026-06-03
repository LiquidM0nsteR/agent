from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from .policy import MemoryPolicyConfig
from .schemas import MemoryCandidate, MemoryControlCommand, MemoryDecisionResult
from ..util import safe_id


class MemoryControlStore:
    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root)

    def get_settings(self, user_id: str) -> dict[str, Any]:
        path = self._settings_path(user_id)
        if not path.exists():
            return {"save_enabled": True, "retrieve_enabled": True, "updated_at": 0.0, "negative_preferences": []}
        payload = json.loads(path.read_text(encoding="utf-8"))
        settings = payload if isinstance(payload, dict) else {}
        settings.setdefault("save_enabled", True)
        settings.setdefault("retrieve_enabled", True)
        settings.setdefault("updated_at", 0.0)
        settings.setdefault("negative_preferences", [])
        return settings

    def update_settings(self, user_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        settings = self.get_settings(user_id)
        for key in ["save_enabled", "retrieve_enabled"]:
            if key in updates and updates[key] is not None:
                settings[key] = bool(updates[key])
        if updates.get("negative_preference"):
            rows = list(settings.get("negative_preferences") or [])
            rows.append({"content": str(updates["negative_preference"]), "created_at": time.time()})
            settings["negative_preferences"] = rows[-100:]
        settings["updated_at"] = time.time()
        path = self._settings_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        return settings

    def _settings_path(self, user_id: str) -> Path:
        safe_user = safe_id(user_id, "anonymous")
        path = self.project_root / "data" / "users" / safe_user / "memory" / "settings.json"
        return path


class MemoryAuditLogger:
    def __init__(self, project_root: Path, config: MemoryPolicyConfig) -> None:
        self.project_root = Path(project_root)
        self.config = config
        self.max_preview_chars = int(config.number("audit", "max_preview_chars", 160))

    def record_candidate(self, user_id: str, candidate: MemoryCandidate, decision: MemoryDecisionResult) -> None:
        event = {
            "action": "memory_candidate_decision",
            "memory_candidate": self._candidate_snapshot(candidate),
            "decision": decision.decision,
            "score": decision.score,
            "score_factors": decision.score_factors,
            "policy_reason": decision.policy_reason,
            "model_rationale": candidate.model_rationale,
            "source_message_ids": list(candidate.evidence.source_message_ids),
            "timestamp": time.time(),
        }
        self._append(user_id, event)

    def record_control(self, user_id: str, command: MemoryControlCommand, result: dict[str, Any]) -> None:
        event = {
            "action": "memory_control_action",
            "control_action": command.to_dict(),
            "result": dict(result or {}),
            "timestamp": time.time(),
        }
        self._append(user_id, event)

    def record_retrieval(self, user_id: str, query: str, results: list[dict[str, Any]], rationale: str) -> None:
        event = {
            "action": "memory_retrieval",
            "query_hash": self._hash_text(query),
            "query_preview": self._preview(query, sensitivity_level="normal"),
            "result_count": len(results),
            "results": [self._retrieval_snapshot(item) for item in results],
            "model_rationale": rationale,
            "timestamp": time.time(),
        }
        self._append(user_id, event)

    def _candidate_snapshot(self, candidate: MemoryCandidate) -> dict[str, Any]:
        snapshot = {
            "memory_type": candidate.memory_type,
            "key": candidate.key,
            "content_hash": self._hash_text(candidate.content),
            "content_preview": self._preview(candidate.content, candidate.sensitivity_level),
            "sensitivity_level": candidate.sensitivity_level,
            "stability": candidate.stability,
            "confidence": candidate.confidence,
            "access_scope": candidate.access_scope,
            "explicitly_requested": candidate.explicitly_requested,
            "evidence": candidate.evidence.to_dict(),
        }
        return snapshot

    def _retrieval_snapshot(self, payload: dict[str, Any]) -> dict[str, Any]:
        snapshot = {
            "memory_id": str(payload.get("memory_id") or payload.get("id") or ""),
            "memory_type": str(payload.get("memory_type") or ""),
            "retrieve_score": float(payload.get("retrieve_score") or payload.get("score") or 0.0),
            "content_hash": self._hash_text(str(payload.get("content") or "")),
            "content_preview": self._preview(str(payload.get("content") or payload.get("summary") or ""), str(payload.get("sensitivity_level") or "normal")),
        }
        return snapshot

    def _preview(self, value: str, sensitivity_level: str) -> str:
        text = " ".join(str(value or "").split())
        if sensitivity_level in {"sensitive", "forbidden"}:
            digest = self._hash_text(text)
            return f"[redacted:{digest[:12]}]"
        if len(text) <= self.max_preview_chars:
            return text
        return text[: self.max_preview_chars].rstrip() + "..."

    def _hash_text(self, value: str) -> str:
        normalized = " ".join(str(value or "").split())
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return digest

    def _append(self, user_id: str, event: dict[str, Any]) -> None:
        safe_user = safe_id(user_id, "anonymous")
        path = self.project_root / "data" / "users" / safe_user / "memory" / "audit.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
