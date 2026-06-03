# Memory Module

This package implements long-term memory as a governed pipeline rather than direct dialogue persistence.

## Save Strategy

1. `LLMMemoryExtractor` extracts structured candidates and user control actions from the recent Redis window.
2. `MemoryPolicyEngine` applies privacy and stability rules, computes save decisions, and rejects forbidden data.
3. `MemoryScorer` computes configurable `save_score` from `policy.json` and now lives in `policy.py`.
4. `MemoryResolver` merges duplicates or supersedes conflicting memories by semantic key and embedding similarity.
5. `QdrantLongTermMemory` stores active, deleted, superseded, and confirmation-needed records in Qdrant payload schema v2.
6. `MemoryAuditLogger` writes redacted JSONL audit events for save, reject, merge, supersede, control, and retrieval actions.

## Retrieval Strategy

`MemoryRetriever` and `MemoryContextBuilder` use an LLM retrieval planner for semantic query understanding, retrieves Qdrant candidates, filters by user, status, sensitivity, expiry, confirmation state and scope, then reranks with configurable `retrieve_score`.

## User Controls

The manager supports listing memories, deleting a memory, semantic forget, confirming a pending memory, disabling save, and disabling retrieval. FastAPI exposes these through v2-style `/api/users/{user_id}/memory` endpoints while keeping the old workspace clear API.

## File Layout

The package keeps eight Python modules after consolidation:

- `schemas.py`: dataclasses and Pydantic schemas shared by the memory pipeline.
- `policy.py`: policy config loading, save/retrieve scoring, safety checks, and save decisions.
- `extractor.py`: LLM structured extraction for memory candidates and user control actions.
- `resolver.py`: duplicate merge and conflict supersession decisions.
- `store.py`: Redis short-term memory, Qdrant long-term memory, and LangGraph checkpoint wiring.
- `retrieval.py`: query planning, Qdrant retrieval, reranking, and memory context formatting.
- `controls.py`: user memory settings/control persistence and redacted audit logging.
- `manager.py`: orchestration layer used by the agent and FastAPI APIs.

## Debugging

Audit logs are stored under `data/users/{user_id}/memory/audit.jsonl`. Sensitive or forbidden content is logged as hashes/redacted previews rather than plaintext.
