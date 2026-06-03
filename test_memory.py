from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from backend.memory.controls import MemoryAuditLogger, MemoryControlStore
from backend.memory.policy import MemoryPolicyEngine, MemoryScorer, load_memory_policy
from backend.memory.retrieval import MemoryContextBuilder, MemoryRetriever, format_memory_context
from backend.memory.schemas import MemoryCandidate, MemoryContext, MemoryEvidence, MemoryRetrievalPlan

PROJECT_ROOT = Path(__file__).resolve().parent


class MemoryPolicyTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_memory_policy(PROJECT_ROOT)
        self.scorer = MemoryScorer(self.config)
        self.policy = MemoryPolicyEngine(self.config, self.scorer)

    def candidate(
        self,
        memory_type: str,
        content: str,
        stability: str = "long_term",
        explicit: bool = True,
        sensitivity: str = "normal",
        confidence: float = 0.95,
        suggested_action: str = "save",
    ) -> MemoryCandidate:
        normalized = " ".join(content.split())
        evidence = MemoryEvidence(
            source_conversation_id="unit_session",
            source_message_ids=["user_1"],
            short_rationale="unit test evidence",
        )
        candidate = MemoryCandidate(
            memory_type=memory_type,
            key=f"unit_{memory_type}",
            content=normalized,
            normalized_content=normalized,
            summary=normalized,
            evidence=evidence,
            confidence=confidence,
            sensitivity_level=sensitivity,
            stability=stability,
            explicitly_requested=explicit,
            suggested_action=suggested_action,
            future_utility_score=0.9,
            specificity_score=0.85,
            model_rationale="structured semantic judgment",
        )
        return candidate

    def test_explicit_language_preference_is_saved(self) -> None:
        candidate = self.candidate("explicit_user_preference", "记住我默认用中文回答。")
        decision = self.policy.evaluate(candidate, candidate.content, redundancy_score=0.0, memory_save_enabled=True)
        self.assertEqual(decision.decision, "save")
        self.assertGreaterEqual(decision.score, self.config.number("save_thresholds", "save", 0.62))

    def test_temporary_note_is_ignored(self) -> None:
        candidate = self.candidate(
            "temporary_or_contextual_note",
            "我今天下午想喝咖啡。",
            stability="ephemeral",
            explicit=False,
            confidence=0.9,
            suggested_action="ignore",
        )
        decision = self.policy.evaluate(candidate, candidate.content, redundancy_score=0.0, memory_save_enabled=True)
        self.assertEqual(decision.decision, "ignore")
        self.assertTrue("transient" in decision.policy_reason or "ephemeral" in decision.policy_reason)

    def test_long_running_project_is_saved(self) -> None:
        candidate = self.candidate("long_running_project", "我正在长期开发一个生物大模型项目。")
        decision = self.policy.evaluate(candidate, candidate.content, redundancy_score=0.0, memory_save_enabled=True)
        self.assertEqual(decision.decision, "save")
        self.assertEqual(decision.status, "active")

    def test_forbidden_secret_is_rejected_and_audit_is_redacted(self) -> None:
        candidate = self.candidate("stable_user_profile", "我的密码是 secret12345。", sensitivity="forbidden")
        decision = self.policy.evaluate(candidate, candidate.content, redundancy_score=0.0, memory_save_enabled=True)
        self.assertEqual(decision.decision, "reject")
        self.assertEqual(candidate.sensitivity_level, "forbidden")
        with tempfile.TemporaryDirectory() as tmpdir:
            audit = MemoryAuditLogger(Path(tmpdir), self.config)
            audit.record_candidate("unit_user", candidate, decision)
            log_path = Path(tmpdir) / "data" / "users" / "unit_user" / "memory" / "audit.jsonl"
            log_text = log_path.read_text(encoding="utf-8")
            self.assertNotIn("secret12345", log_text)
            self.assertIn("redacted", log_text)

    def test_memory_disabled_blocks_save_decision(self) -> None:
        candidate = self.candidate("workflow_preference", "我的项目默认使用 FastAPI + LangGraph。")
        decision = self.policy.evaluate(candidate, candidate.content, redundancy_score=0.0, memory_save_enabled=False)
        self.assertEqual(decision.decision, "ignore")
        self.assertIn("disabled", decision.policy_reason)


class MemoryRetrievalAndContextTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_memory_policy(PROJECT_ROOT)
        self.scorer = MemoryScorer(self.config)
        self.plan = MemoryRetrievalPlan(
            relevant_memory_types=["explicit_user_preference", "workflow_preference"],
            access_scopes=["global", "workspace"],
            include_sensitive=False,
            task_relevance_query="代码问题需要技术栈和回答语言偏好",
            rationale="unit retrieval plan",
        )

    def test_retrieval_policy_filters_inactive_and_sensitive_records(self) -> None:
        retriever = object.__new__(MemoryRetriever)
        retriever.config = self.config
        now = time.time()
        active = {"status": "active", "sensitivity_level": "normal", "expires_at": 0.0}
        deleted = {"status": "deleted", "sensitivity_level": "normal", "expires_at": 0.0}
        expired = {"status": "active", "sensitivity_level": "normal", "expires_at": now - 1}
        sensitive = {"status": "active", "sensitivity_level": "sensitive", "expires_at": 0.0}
        self.assertTrue(MemoryRetriever._policy_allows(retriever, active, self.plan, now))
        self.assertFalse(MemoryRetriever._policy_allows(retriever, deleted, self.plan, now))
        self.assertFalse(MemoryRetriever._policy_allows(retriever, expired, self.plan, now))
        self.assertFalse(MemoryRetriever._policy_allows(retriever, sensitive, self.plan, now))

    def test_context_builder_groups_and_qualifies_memories(self) -> None:
        builder = MemoryContextBuilder()
        memories = [
            {
                "memory_id": "mem-pref-001",
                "memory_type": "explicit_user_preference",
                "summary": "用户默认希望中文回答。",
                "confidence": 0.95,
                "retrieve_score": 0.88,
                "evidence": {"short_rationale": "用户明确要求记住"},
            },
            {
                "memory_id": "mem-project-001",
                "memory_type": "long_running_project",
                "summary": "用户长期开发生物大模型项目。",
                "confidence": 0.65,
                "retrieve_score": 0.74,
                "evidence": {"short_rationale": "多轮项目事实"},
            },
        ]
        summary = builder.build_summary(memories)
        self.assertIn("[user_preferences]", summary)
        self.assertIn("[project_context]", summary)
        self.assertIn("可能用户长期开发生物大模型项目", summary)

    def test_format_memory_context_keeps_short_window_and_long_summary(self) -> None:
        context = MemoryContext(
            short_term_messages=[{"role": "user", "content": "最近上下文事实 A"}],
            long_term_memories=[],
            summary="[user_preferences]\n- 用户默认希望中文回答。",
        )
        text = format_memory_context(context)
        self.assertIn("Recent conversation", text)
        self.assertIn("Long-term memory", text)
        self.assertIn("用户默认希望中文回答", text)


class MemoryControlStoreTestCase(unittest.TestCase):
    def test_user_memory_settings_are_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = MemoryControlStore(Path(tmpdir))
            initial = store.get_settings("control_user")
            self.assertTrue(initial["save_enabled"])
            updated = store.update_settings(
                "control_user",
                {"save_enabled": False, "retrieve_enabled": False, "negative_preference": "不要记住临时饮食安排"},
            )
            reloaded = store.get_settings("control_user")
            self.assertFalse(updated["save_enabled"])
            self.assertFalse(reloaded["retrieve_enabled"])
            self.assertEqual(reloaded["negative_preferences"][-1]["content"], "不要记住临时饮食安排")


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False)
    metrics = {
        "memory_policy_unit_pass": result.result.wasSuccessful(),
        "tests_run": result.result.testsRun,
        "failures": len(result.result.failures),
        "errors": len(result.result.errors),
    }
    print("MEMORY_TEST_METRICS=" + json.dumps(metrics, ensure_ascii=False, sort_keys=True))
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
