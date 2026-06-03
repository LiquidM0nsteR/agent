from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schemas import MemoryCandidate, MemoryDecisionResult

@dataclass(slots=True)
class MemoryPolicyConfig:
    raw: dict[str, Any]

    def section(self, name: str) -> dict[str, Any]:
        value = self.raw.get(name)
        if isinstance(value, dict):
            return dict(value)
        return {}

    def number(self, section_name: str, key: str, default: float) -> float:
        section = self.section(section_name)
        value = section.get(key, default)
        if isinstance(value, bool):
            return float(default)
        if isinstance(value, int | float):
            return float(value)
        parsed = float(str(value).strip())
        return parsed

    def boolean(self, section_name: str, key: str, default: bool) -> bool:
        section = self.section(section_name)
        value = section.get(key, default)
        if isinstance(value, bool):
            return value
        normalized = str(value).strip().lower()
        result = normalized in {"1", "true", "yes", "on"}
        return result

    def integer(self, section_name: str, key: str, default: int) -> int:
        section = self.section(section_name)
        value = section.get(key, default)
        if isinstance(value, bool):
            return int(default)
        parsed = int(value)
        return parsed


def load_memory_policy(project_root: str | Path | None = None) -> MemoryPolicyConfig:
    policy_path = Path(__file__).with_name("policy.json")
    payload = json.loads(policy_path.read_text(encoding="utf-8"))
    if project_root is not None:
        payload.setdefault("runtime", {})["project_root"] = str(Path(project_root).resolve())
    return MemoryPolicyConfig(payload)


class MemoryScorer:
    def __init__(self, config: MemoryPolicyConfig) -> None:
        self.config = config
        self.save_weights = config.section("save_score_weights")
        self.retrieve_weights = config.section("retrieve_score_weights")

    def save_score(self, candidate: MemoryCandidate, privacy_risk: float, redundancy: float) -> tuple[float, dict[str, float]]:
        stability_map = {"ephemeral": 0.05, "medium_term": 0.55, "long_term": 1.0}
        factors = {
            "explicitness_score": 1.0 if candidate.explicitly_requested else 0.25,
            "future_utility_score": self._clamp(candidate.future_utility_score),
            "stability_score": stability_map.get(candidate.stability, 0.4),
            "specificity_score": self._clamp(candidate.specificity_score),
            "confidence_score": self._clamp(candidate.confidence),
            "privacy_risk_score": self._clamp(privacy_risk),
            "redundancy_score": self._clamp(redundancy),
        }
        score = 0.0
        for name, value in factors.items():
            score += float(self.save_weights.get(name, 0.0)) * value
        return round(self._clamp(score), 6), factors

    def retrieve_score(self, payload: dict[str, Any], plan: Any, semantic_similarity: float, session_id: str) -> tuple[float, dict[str, float]]:
        now = time.time()
        updated_at = float(payload.get("updated_at") or payload.get("created_at") or now)
        last_used_at = float(payload.get("last_used_at") or 0.0)
        factors = {
            "semantic_similarity": self._clamp(semantic_similarity),
            "task_relevance": self._task_relevance(payload, plan),
            "scope_match": self._scope_match(payload, plan, session_id),
            "explicit_memory_boost": 1.0 if payload.get("explicitly_requested") else 0.0,
            "recency_score": self._time_decay(now - updated_at, half_life_days=60.0),
            "last_used_score": self._time_decay(now - last_used_at, half_life_days=30.0) if last_used_at else 0.0,
            "confidence": self._clamp(float(payload.get("confidence") or 0.0)),
            "sensitivity_penalty": self._sensitivity_penalty(str(payload.get("sensitivity_level") or "normal")),
        }
        score = 0.0
        for name, value in factors.items():
            score += float(self.retrieve_weights.get(name, 0.0)) * value
        return round(self._clamp(score), 6), factors

    def _task_relevance(self, payload: dict[str, Any], plan: Any) -> float:
        relevant_types = set(getattr(plan, "relevant_memory_types", []) or [])
        memory_type = str(payload.get("memory_type") or "")
        if not relevant_types:
            return 0.55
        if memory_type in relevant_types:
            return 1.0
        if memory_type in {"explicit_user_preference", "workflow_preference", "negative_preference"}:
            return 0.65
        return 0.25

    def _scope_match(self, payload: dict[str, Any], plan: Any, session_id: str) -> float:
        allowed_scopes = set(getattr(plan, "access_scopes", []) or [])
        memory_scope = str(payload.get("access_scope") or "global")
        payload_session = str(payload.get("session_id") or "")
        if memory_scope == "conversation" and payload_session == session_id:
            return 1.0
        if allowed_scopes and memory_scope in allowed_scopes:
            return 0.95
        if memory_scope in {"global", "workspace"}:
            return 0.75
        return 0.35

    def _sensitivity_penalty(self, sensitivity: str) -> float:
        penalties = {"normal": 0.0, "personal": 0.35, "sensitive": 0.85, "forbidden": 1.0}
        value = penalties.get(sensitivity, 0.5)
        return value

    def _time_decay(self, age_seconds: float, half_life_days: float) -> float:
        age_days = max(0.0, age_seconds) / 86400.0
        if half_life_days <= 0:
            return 0.0
        value = math.pow(0.5, age_days / half_life_days)
        return self._clamp(value)

    def _clamp(self, value: float) -> float:
        parsed = float(value)
        if parsed < 0.0:
            return 0.0
        if parsed > 1.0:
            return 1.0
        return parsed


@dataclass(slots=True)
class SafetyAssessment:
    sensitivity_level: str
    privacy_risk_score: float
    forbidden: bool = False
    reasons: list[str] = field(default_factory=list)


class MemorySafetyGuard:
    def __init__(self) -> None:
        self.forbidden_patterns = [
            ("secret_assignment", re.compile(r"(?i)\b(password|passwd|api[_-]?key|secret|token|access[_-]?token|私钥|密钥|密码)\b\s*(是|为|:|=|：)\s*[^\s,，。]{4,}")),
            ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
            ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
            ("credit_card_candidate", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
            ("high_entropy_token", re.compile(r"\b[A-Za-z0-9_-]{32,}\b")),
        ]
        self.sensitive_patterns = [
            ("government_id", re.compile(r"(?i)(身份证|ssn|social security|passport)")),
            ("health_or_biometric", re.compile(r"(?i)(病历|诊断|处方|biometric|medical record)")),
            ("protected_belief", re.compile(r"(?i)(政治观点|宗教信仰|sexual orientation|未成年人)")),
        ]

    def assess(self, candidate: MemoryCandidate, raw_text: str) -> SafetyAssessment:
        combined_text = "\n".join([candidate.content, candidate.normalized_content, candidate.summary, raw_text])[:12000]
        forbidden_reasons = [name for name, pattern in self.forbidden_patterns if pattern.search(combined_text)]
        if forbidden_reasons:
            return SafetyAssessment("forbidden", 1.0, True, forbidden_reasons)
        if candidate.sensitivity_level == "forbidden" and candidate.source != "history_compression":
            return SafetyAssessment("forbidden", 1.0, True, ["llm_marked_forbidden"])
        sensitive_reasons = [name for name, pattern in self.sensitive_patterns if pattern.search(combined_text)]
        if sensitive_reasons or candidate.sensitivity_level == "sensitive":
            return SafetyAssessment("sensitive", 0.9, False, sensitive_reasons or ["llm_marked_sensitive"])
        if candidate.sensitivity_level == "personal":
            return SafetyAssessment("personal", 0.45, False, ["llm_marked_personal"])
        return SafetyAssessment("normal", 0.05, False, [])


class MemoryPolicyEngine:
    def __init__(self, config: MemoryPolicyConfig, scorer: MemoryScorer) -> None:
        self.config = config
        self.scorer = scorer
        self.safety = MemorySafetyGuard()

    def evaluate(
        self,
        candidate: MemoryCandidate,
        raw_text: str,
        redundancy_score: float,
        memory_save_enabled: bool,
    ) -> MemoryDecisionResult:
        if not memory_save_enabled:
            return MemoryDecisionResult("ignore", 0.0, {}, "memory saving is disabled by user or workspace settings", candidate.model_rationale, "deleted")
        safety = self.safety.assess(candidate, raw_text)
        candidate.sensitivity_level = safety.sensitivity_level
        score, factors = self.scorer.save_score(candidate, safety.privacy_risk_score, redundancy_score)
        if safety.forbidden:
            return MemoryDecisionResult("reject", score, factors, "forbidden information is never stored", candidate.model_rationale, "deleted")
        if candidate.stability == "ephemeral" and candidate.source != "history_compression":
            return MemoryDecisionResult("ignore", score, factors, "ephemeral information is not stored as long-term memory", candidate.model_rationale, "deleted")
        if safety.sensitivity_level == "sensitive" and self.config.boolean("privacy", "sensitive_requires_confirmation", True):
            return MemoryDecisionResult("ask_confirmation", score, factors, "sensitive information requires explicit confirmation", candidate.model_rationale, "needs_confirmation")
        if candidate.confirmation_required or candidate.suggested_action == "ask_confirmation":
            return MemoryDecisionResult("ask_confirmation", score, factors, "candidate requires user confirmation", candidate.model_rationale, "needs_confirmation")
        if candidate.source == "history_compression" and candidate.write_policy == "summary":
            return MemoryDecisionResult("save", score, factors, "structured conversation summary passed policy", candidate.model_rationale, "active")
        if (
            candidate.stability == "long_term"
            and candidate.confidence >= 0.8
            and safety.sensitivity_level in {"normal", "personal"}
        ):
            return MemoryDecisionResult("save", score, factors, "high-confidence long-term memory passed policy", candidate.model_rationale, "active")
        if candidate.write_policy == "ignore" or candidate.suggested_action == "ignore":
            return MemoryDecisionResult("ignore", score, factors, "candidate was classified as low-value or transient", candidate.model_rationale, "deleted")
        low_confidence = self.config.number("save_thresholds", "low_confidence", 0.55)
        if candidate.confidence < low_confidence and not candidate.explicitly_requested:
            return MemoryDecisionResult("ask_confirmation", score, factors, "low-confidence inferred memory requires confirmation", candidate.model_rationale, "needs_confirmation")
        save_threshold = self.config.number("save_thresholds", "save", 0.62)
        confirm_threshold = self.config.number("save_thresholds", "ask_confirmation", 0.45)
        if score >= save_threshold or candidate.explicitly_requested:
            return MemoryDecisionResult("save", score, factors, "save score passed threshold", candidate.model_rationale, "active")
        if score >= confirm_threshold:
            return MemoryDecisionResult("ask_confirmation", score, factors, "save score requires confirmation", candidate.model_rationale, "needs_confirmation")
        return MemoryDecisionResult("ignore", score, factors, "save score below threshold", candidate.model_rationale, "deleted")
