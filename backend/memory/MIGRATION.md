# Memory Schema Migration

The project previously stored a compact Qdrant payload without policy fields. The new schema is payload version 2.

No MySQL migration is required. Existing Qdrant records are read through `MemoryRecord.from_payload`, which maps old fields to the v2 shape at retrieval time. New writes include `schema_version=2` and all policy, sensitivity, evidence, scope, status, and score fields.

The existing import path is preserved by replacing `backend/memory.py` with the `backend/memory/` package.
