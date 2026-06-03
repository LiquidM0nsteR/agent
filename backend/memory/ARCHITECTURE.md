# Long-Term Memory Architecture

## Data Model

Qdrant payload schema v2 stores `id`, `user_id`, `session_id`, `memory_type`, `content`, `normalized_content`, `evidence`, `confidence`, `sensitivity_level`, `stability`, `status`, timestamps, `expires_at`, `supersedes_memory_ids`, `access_scope`, score factors, and audit rationale. The vector itself is stored by Qdrant.

## Pipeline

Conversation turns are first written to Redis short-term memory. When the configured window threshold is reached, the recent window is sent to the LLM extractor. Candidates are not saved directly. They pass through safety policy, configurable scoring, duplicate/conflict resolution, and audit logging before Qdrant upsert.

## Privacy

Forbidden secrets are rejected. Sensitive memories default to `needs_confirmation`. Deleted, forbidden, expired, or unconfirmed records are filtered from retrieval and context injection.

## Compatibility

`backend.memory.MemoryManager`, `get_memory_manager`, `MemoryContext`, and `format_memory_context` are still exported from `backend.memory`.
