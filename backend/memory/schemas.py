from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

MemoryType = Literal[
    "explicit_user_preference",
    "inferred_user_preference",
    "stable_user_profile",
    "long_running_project",
    "workflow_preference",
    "negative_preference",
    "temporary_or_contextual_note",
]
SensitivityLevel = Literal["normal", "personal", "sensitive", "forbidden"]
StabilityLevel = Literal["ephemeral", "medium_term", "long_term"]
MemoryStatus = Literal["active", "superseded", "deleted", "needs_confirmation"]
AccessScope = Literal["global", "project", "workspace", "conversation"]
SaveDecision = Literal["save", "ignore", "ask_confirmation", "merge", "supersede", "reject"]
ControlAction = Literal[
    "forget",
    "disable_saving",
    "enable_saving",
    "disable_retrieval",
    "enable_retrieval",
    "negative_preference",
]


@dataclass(slots=True)
class MemoryContext:
    short_term_messages: list[dict[str, Any]] = field(default_factory=list)
    long_term_memories: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "short_term_messages": list(self.short_term_messages),
            "long_term_memories": [dict(item) for item in self.long_term_memories],
            "summary": str(self.summary or ""),
        }


@dataclass(slots=True)
class MemoryEvidence:
    source_conversation_id: str = ""
    source_message_ids: list[str] = field(default_factory=list)
    short_rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_conversation_id": str(self.source_conversation_id or ""),
            "source_message_ids": [str(item) for item in self.source_message_ids if str(item or "")],
            "short_rationale": " ".join(str(self.short_rationale or "").split()),
        }


@dataclass(slots=True)
class MemoryCandidate:
    memory_type: str
    key: str
    content: str
    normalized_content: str
    summary: str
    evidence: MemoryEvidence = field(default_factory=MemoryEvidence)
    confidence: float = 0.0
    sensitivity_level: str = "normal"
    stability: str = "medium_term"
    access_scope: str = "global"
    explicitly_requested: bool = False
    confirmation_required: bool = False
    write_policy: str = "long_term"
    suggested_action: str = "save"
    source: str = "conversation"
    user_preferences: list[str] = field(default_factory=list)
    key_facts: list[str] = field(default_factory=list)
    task_goals: list[str] = field(default_factory=list)
    important_constraints: list[str] = field(default_factory=list)
    historical_conclusions: list[str] = field(default_factory=list)
    future_utility_score: float = 0.5
    specificity_score: float = 0.5
    model_rationale: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def retrieval_text(self) -> str:
        chunks = [self.normalized_content, self.summary, self.content]
        text = "\n".join(" ".join(str(item or "").split()) for item in chunks if str(item or "").strip())
        return text[:4000]

    def payload_fields(self) -> dict[str, Any]:
        return {
            "memory_type": self.memory_type,
            "key": self.key,
            "content": self.content,
            "normalized_content": self.normalized_content,
            "summary": self.summary,
            "evidence": self.evidence.to_dict(),
            "confidence": float(self.confidence),
            "sensitivity_level": self.sensitivity_level,
            "stability": self.stability,
            "access_scope": self.access_scope,
            "explicitly_requested": bool(self.explicitly_requested),
            "confirmation_required": bool(self.confirmation_required),
            "write_policy": self.write_policy,
            "suggested_action": self.suggested_action,
            "source": self.source,
            "user_preferences": list(self.user_preferences),
            "key_facts": list(self.key_facts),
            "task_goals": list(self.task_goals),
            "important_constraints": list(self.important_constraints),
            "historical_conclusions": list(self.historical_conclusions),
            "model_rationale": self.model_rationale,
        }


@dataclass(slots=True)
class MemoryRecord:
    id: str
    user_id: str
    session_id: str
    memory_type: str
    key: str
    content: str
    normalized_content: str
    summary: str
    evidence: MemoryEvidence = field(default_factory=MemoryEvidence)
    confidence: float = 0.0
    sensitivity_level: str = "normal"
    stability: str = "medium_term"
    status: str = "active"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    last_used_at: float = 0.0
    expires_at: float = 0.0
    supersedes_memory_ids: list[str] = field(default_factory=list)
    superseded_by: str = ""
    access_scope: str = "global"
    version: int = 1
    source: str = "conversation"
    explicitly_requested: bool = False
    confirmation_required: bool = False
    user_preferences: list[str] = field(default_factory=list)
    key_facts: list[str] = field(default_factory=list)
    task_goals: list[str] = field(default_factory=list)
    important_constraints: list[str] = field(default_factory=list)
    historical_conclusions: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    save_score: float = 0.0
    retrieve_score: float = 0.0
    score_factors: dict[str, float] = field(default_factory=dict)
    policy_reason: str = ""
    model_rationale: str = ""
    schema_version: int = 2

    def to_payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": int(self.schema_version),
            "id": self.id,
            "memory_id": self.id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "memory_type": self.memory_type,
            "key": self.key,
            "content": self.content,
            "normalized_content": self.normalized_content,
            "summary": self.summary,
            "evidence": self.evidence.to_dict(),
            "confidence": float(self.confidence),
            "sensitivity_level": self.sensitivity_level,
            "stability": self.stability,
            "status": self.status,
            "created_at": float(self.created_at),
            "updated_at": float(self.updated_at),
            "last_used_at": float(self.last_used_at),
            "expires_at": float(self.expires_at),
            "supersedes_memory_ids": list(self.supersedes_memory_ids),
            "superseded_by": self.superseded_by,
            "access_scope": self.access_scope,
            "version": int(self.version),
            "source": self.source,
            "explicitly_requested": bool(self.explicitly_requested),
            "confirmation_required": bool(self.confirmation_required),
            "user_preferences": list(self.user_preferences),
            "key_facts": list(self.key_facts),
            "task_goals": list(self.task_goals),
            "important_constraints": list(self.important_constraints),
            "historical_conclusions": list(self.historical_conclusions),
            "metadata": dict(self.metadata or {}),
            "save_score": float(self.save_score),
            "retrieve_score": float(self.retrieve_score),
            "score_factors": dict(self.score_factors or {}),
            "policy_reason": self.policy_reason,
            "model_rationale": self.model_rationale,
        }
        return payload

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "MemoryRecord":
        evidence_payload = payload.get("evidence") if isinstance(payload.get("evidence"), dict) else {}
        evidence = MemoryEvidence(
            source_conversation_id=str(evidence_payload.get("source_conversation_id") or payload.get("session_id") or ""),
            source_message_ids=list(evidence_payload.get("source_message_ids") or []),
            short_rationale=str(evidence_payload.get("short_rationale") or payload.get("model_rationale") or ""),
        )
        record = cls(
            id=str(payload.get("id") or payload.get("memory_id") or ""),
            user_id=str(payload.get("user_id") or ""),
            session_id=str(payload.get("session_id") or ""),
            memory_type=str(payload.get("memory_type") or "temporary_or_contextual_note"),
            key=str(payload.get("key") or payload.get("memory_id") or ""),
            content=str(payload.get("content") or payload.get("summary") or ""),
            normalized_content=str(payload.get("normalized_content") or payload.get("content") or payload.get("summary") or ""),
            summary=str(payload.get("summary") or payload.get("content") or ""),
            evidence=evidence,
            confidence=float(payload.get("confidence") or 0.0),
            sensitivity_level=str(payload.get("sensitivity_level") or "normal"),
            stability=str(payload.get("stability") or "medium_term"),
            status=str(payload.get("status") or "active"),
            created_at=float(payload.get("created_at") or time.time()),
            updated_at=float(payload.get("updated_at") or time.time()),
            last_used_at=float(payload.get("last_used_at") or 0.0),
            expires_at=float(payload.get("expires_at") or 0.0),
            supersedes_memory_ids=list(payload.get("supersedes_memory_ids") or []),
            superseded_by=str(payload.get("superseded_by") or ""),
            access_scope=str(payload.get("access_scope") or "global"),
            version=int(payload.get("version") or 1),
            source=str(payload.get("source") or "conversation"),
            explicitly_requested=bool(payload.get("explicitly_requested")),
            confirmation_required=bool(payload.get("confirmation_required")),
            user_preferences=list(payload.get("user_preferences") or []),
            key_facts=list(payload.get("key_facts") or []),
            task_goals=list(payload.get("task_goals") or []),
            important_constraints=list(payload.get("important_constraints") or []),
            historical_conclusions=list(payload.get("historical_conclusions") or []),
            metadata=dict(payload.get("metadata") or {}),
            save_score=float(payload.get("save_score") or 0.0),
            retrieve_score=float(payload.get("retrieve_score") or payload.get("score") or 0.0),
            score_factors=dict(payload.get("score_factors") or {}),
            policy_reason=str(payload.get("policy_reason") or ""),
            model_rationale=str(payload.get("model_rationale") or ""),
            schema_version=int(payload.get("schema_version") or 1),
        )
        return record


@dataclass(slots=True)
class MemoryDecisionResult:
    decision: str
    score: float
    score_factors: dict[str, float] = field(default_factory=dict)
    policy_reason: str = ""
    model_rationale: str = ""
    status: str = "active"

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "score": float(self.score),
            "score_factors": dict(self.score_factors),
            "policy_reason": self.policy_reason,
            "model_rationale": self.model_rationale,
            "status": self.status,
        }


@dataclass(slots=True)
class MemoryControlCommand:
    action: str
    target: str
    rationale: str
    confidence: float = 0.0
    sensitivity_level: str = "normal"

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "target": self.target,
            "rationale": self.rationale,
            "confidence": float(self.confidence),
            "sensitivity_level": self.sensitivity_level,
        }


@dataclass(slots=True)
class MemoryExtractionBatch:
    candidates: list[MemoryCandidate] = field(default_factory=list)
    control_actions: list[MemoryControlCommand] = field(default_factory=list)


class MemoryExtractionItem(BaseModel):
    write_policy: str = Field(
        default="ignore",
        description="Persist durable long-term memory, persist compressed history summary, or ignore."
    )
    memory_type: str = Field(default="temporary_or_contextual_note")
    key: str = Field(description="Stable lower_snake_case semantic key for merge/supersede across paraphrases.")
    content: str = Field(default="", description="Canonical memory content. Empty when write_policy is ignore.")
    normalized_content: str = Field(default="", description="Canonical normalized form without dialogue role labels.")
    summary: str = Field(default="", description="Short retrieval text. Empty when write_policy is ignore.")
    evidence_short_rationale: str = Field(default="")
    source_message_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    sensitivity_level: str = Field(default="normal")
    stability: str = Field(default="medium_term")
    access_scope: str = Field(default="global")
    explicitly_requested: bool = False
    confirmation_required: bool = False
    suggested_action: str = "save"
    user_preferences: list[str] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    task_goals: list[str] = Field(default_factory=list)
    important_constraints: list[str] = Field(default_factory=list)
    historical_conclusions: list[str] = Field(default_factory=list)
    source: str = Field(default="conversation")
    future_utility_score: float = Field(default=0.5, ge=0.0, le=1.0)
    specificity_score: float = Field(default=0.5, ge=0.0, le=1.0)
    model_rationale: str = Field(default="")

    @field_validator(
        "user_preferences",
        "key_facts",
        "task_goals",
        "important_constraints",
        "historical_conclusions",
        "source_message_ids",
        mode="before",
    )
    @classmethod
    def normalize_text_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [" ".join(str(item).split()) for item in value if " ".join(str(item).split())]
        if isinstance(value, dict):
            rows = [f"{key}: {item}" for key, item in value.items()]
            return [" ".join(row.split()) for row in rows if " ".join(row.split())]
        text = " ".join(str(value).split())
        return [text] if text else []


class MemoryControlItem(BaseModel):
    action: str
    target: str = Field(default="")
    rationale: str = Field(default="")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    sensitivity_level: str = Field(default="normal")


class MemoryExtractionResult(BaseModel):
    candidates: list[MemoryExtractionItem] = Field(default_factory=list)
    control_actions: list[MemoryControlItem] = Field(default_factory=list)


class MemoryRetrievalPlan(BaseModel):
    relevant_memory_types: list[MemoryType] = Field(default_factory=list)
    access_scopes: list[AccessScope] = Field(default_factory=list)
    include_sensitive: bool = False
    task_relevance_query: str = ""
    rationale: str = ""

    @field_validator("relevant_memory_types", "access_scopes", mode="before")
    @classmethod
    def normalize_plan_lists(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [" ".join(str(item).split()) for item in value if " ".join(str(item).split())]
        text = " ".join(str(value).split())
        return [text] if text else []
