from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .policy import MemoryPolicyConfig
from .schemas import MemoryCandidate, MemoryDecisionResult
from .store import QdrantLongTermMemory


@dataclass(slots=True)
class ResolutionResult:
    candidate: MemoryCandidate
    decision: MemoryDecisionResult
    target_memory_id: str = ""
    existing_payload: dict[str, Any] = field(default_factory=dict)


class MemoryResolver:
    def __init__(self, store: QdrantLongTermMemory, config: MemoryPolicyConfig) -> None:
        self.store = store
        self.config = config
        self.merge_threshold = config.number("dedupe", "semantic_merge_threshold", 0.92)
        self.supersede_threshold = config.number("dedupe", "semantic_supersede_threshold", 0.88)

    def inspect_existing(self, user_id: str, candidate: MemoryCandidate) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
        direct_id = self.store.point_id_for(user_id, candidate.memory_type, candidate.key)
        direct_payload = self.store._existing_payload(direct_id)
        similar_hits = self.store.search(user_id, candidate.retrieval_text(), 5) if candidate.retrieval_text() else []
        redundancy = self._redundancy_score(candidate, direct_payload, similar_hits)
        return direct_payload, similar_hits, redundancy

    def resolve(
        self,
        user_id: str,
        candidate: MemoryCandidate,
        decision: MemoryDecisionResult,
        direct_payload: dict[str, Any],
        similar_hits: list[dict[str, Any]],
    ) -> ResolutionResult:
        if decision.decision not in {"save", "merge", "supersede"}:
            return ResolutionResult(candidate=candidate, decision=decision, existing_payload=direct_payload)
        if direct_payload:
            previous_content = str(direct_payload.get("normalized_content") or direct_payload.get("content") or "")
            if previous_content and previous_content != candidate.normalized_content:
                decision.decision = "supersede"
                candidate.summary = candidate.normalized_content or candidate.content or candidate.summary
                decision.policy_reason = f"{decision.policy_reason}; supersedes existing memory with the same semantic key"
            else:
                decision.decision = "merge"
                decision.policy_reason = f"{decision.policy_reason}; merges duplicate memory with the same semantic key"
            return ResolutionResult(candidate=candidate, decision=decision, target_memory_id=str(direct_payload.get("memory_id") or ""), existing_payload=direct_payload)
        semantic_match = self._best_semantic_match(candidate, similar_hits)
        if semantic_match:
            candidate.key = str(semantic_match.get("key") or candidate.key)
            decision.decision = "merge"
            decision.policy_reason = f"{decision.policy_reason}; merged with semantically similar active memory"
            return ResolutionResult(candidate=candidate, decision=decision, target_memory_id=str(semantic_match.get("memory_id") or ""), existing_payload=semantic_match)
        target_id = self.store.point_id_for(user_id, candidate.memory_type, candidate.key)
        return ResolutionResult(candidate=candidate, decision=decision, target_memory_id=target_id, existing_payload={})

    def _redundancy_score(self, candidate: MemoryCandidate, direct_payload: dict[str, Any], similar_hits: list[dict[str, Any]]) -> float:
        if direct_payload:
            return 1.0
        relevant_scores = []
        for hit in similar_hits:
            if str(hit.get("memory_type") or "") == candidate.memory_type:
                relevant_scores.append(float(hit.get("score") or 0.0))
        if not relevant_scores:
            return 0.0
        return min(1.0, max(relevant_scores))

    def _best_semantic_match(self, candidate: MemoryCandidate, similar_hits: list[dict[str, Any]]) -> dict[str, Any]:
        for hit in similar_hits:
            score = float(hit.get("score") or 0.0)
            same_type = str(hit.get("memory_type") or "") == candidate.memory_type
            if same_type and score >= self.merge_threshold:
                return dict(hit)
        return {}
