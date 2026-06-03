# Agent Evaluation Summary

- Mode: `api`
- Cases: 25
- Passed: 22
- Failed: 3
- Generated at: 2026-05-05 03:48:24

## Tool Calling
- case_count: 12
- intent_accuracy: 0.9166666666666666
- tool_exact_match_accuracy: 1.0
- tool_recall: 1.0
- tool_precision: 1.0
- forbidden_tool_violation_rate: 0.0
- rag_pipeline_accuracy: 1.0
- parameter_accuracy: 1.0
- call_order_accuracy: 1.0
- answer_constraint_accuracy: 0.0
- llm_call_count_violation_count: 0

## Literature Recall
- case_count: 12
- recall@1: 1.0
- recall@3: 1.0
- recall@5: 1.0
- recall@10: 1.0
- mrr: 1.0
- ndcg@5: 1.0
- ndcg@10: 1.0
- source_hit_rate: 1.0
- pipeline_coverage: {"bge_reranker": 1.0, "bm25": 1.0, "rrf": 1.0, "vector": 1.0}

## RAGAS
- case_count: 12
- scored_count: 12
- skipped_count: 0
- error_count: 0
- status_counts: {"ok": 12}
- score_averages: {"answer_relevancy": 0.6716316742956167, "faithfulness": 0.7704235804513674, "non_llm_context_precision_with_reference": 0.6805555554875, "non_llm_context_recall": 0.75, "nv_context_relevance": 1.0, "rouge_score(mode=fmeasure)": 0.21425566382537178}

### RAGAS Case Scores
| case | status | contexts | reference_chars | answer_relevancy | faithfulness | non_llm_context_precision_with_reference | non_llm_context_recall | nv_context_relevance | rouge_score(mode=fmeasure) | reason |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| lit_recall_qps50_001 | ok | 6 | 827 | 0.6450 |  | 1.0000 | 1.0000 | 1.0000 | 0.2385 |  |
| lit_recall_qps50_002 | ok | 6 | 797 | 0.7060 | 0.8947 | 1.0000 | 1.0000 | 1.0000 | 0.2441 |  |
| lit_recall_qps50_003 | ok | 6 | 751 | 0.6916 | 0.8333 | 1.0000 | 1.0000 | 1.0000 | 0.2372 |  |
| lit_recall_qps50_004 | ok | 6 | 863 | 0.6903 | 0.2500 | 1.0000 | 1.0000 | 1.0000 | 0.2452 |  |
| lit_recall_qps50_005 | ok | 6 | 896 | 0.6336 | 0.8750 | 1.0000 | 1.0000 | 1.0000 | 0.2657 |  |
| lit_recall_qps50_006 | ok | 6 | 727 | 0.6508 | 0.7857 | 0.0000 | 0.0000 | 1.0000 | 0.0620 |  |
| lit_recall_qps50_007 | ok | 6 | 892 | 0.7905 |  | 1.0000 | 1.0000 | 1.0000 | 0.2860 |  |
| lit_recall_qps50_008 | ok | 6 | 883 | 0.6877 |  | 1.0000 | 1.0000 | 1.0000 | 0.2588 |  |
| lit_recall_qps50_009 | ok | 6 | 891 | 0.6449 | 0.8696 | 0.0000 | 0.0000 | 1.0000 | 0.0600 |  |
| lit_recall_qps50_010 | ok | 6 | 827 | 0.7268 |  | 1.0000 | 1.0000 | 1.0000 | 0.2928 |  |
| lit_recall_qps50_011 | ok | 6 | 747 | 0.6825 | 0.8846 | 0.0000 | 0.0000 | 1.0000 | 0.0875 |  |
| lit_recall_qps50_012 | ok | 6 | 823 | 0.5100 |  | 0.1667 | 1.0000 | 1.0000 | 0.2933 |  |

## Performance
- measured_operation_count: 74
- streamed_operation_count: 62
- total_elapsed_ms_sum: 5441463.0
- total_output_token_estimate: 23653
- elapsed_ms: {"avg": 73533.28378378379, "max": 196809.0, "p50": 64813.5, "p95": 182189.14999999997}
- time_to_first_token_ms: {"avg": 87568.01612903226, "max": 196809.0, "p50": 80124.5, "p95": 184486.55}
- stream_output_tokens_per_second: {"avg": 0.0, "max": 0.0, "p50": 0.0, "p95": 0.0}
- end_to_end_output_tokens_per_second: {"avg": 316.6007776938327, "max": 2455.026455026455, "p50": 1.819848753364331, "p95": 2231.0979180221207}
- aggregate_estimated_end_to_end_tps: 4.34680893722883
- token_count_source: estimated; streaming usage is not exposed by current SSE events

## Concurrency
- case_count: 1
- request_count: 50
- case_pass_rate: 1.0
- request_pass_rate: 1.0
- unique_sessions_rate: 1.0
- total_elapsed_ms: 197793.0
- avg_case_elapsed_ms: 197793.0
- max_elapsed_ms: 197793.0
- aggregate_throughput_rps: 0.2527895324910386
- aggregate_qps: 0.2527895324910386
- max_case_qps: 0.2527895324910386
- max_peak_concurrency: 50
- total_output_token_estimate: 4800
- aggregate_token_throughput_tps: 24.267795119139706
- request_latency_ms: {"avg": 100209.72, "max": 196810.0, "p50": 100809.0, "p95": 186923.55}
- request_time_to_first_token_ms: {"avg": 100208.26, "max": 196809.0, "p50": 100807.5, "p95": 186922.55}
- request_stream_output_tokens_per_second: {"avg": 0.0, "max": 0.0, "p50": 0.0, "p95": 0.0}

### Concurrency Performance
| case | passed | requests | workers | wall_ms | qps | token_tps | avg_ttft_ms | p95_ttft_ms | avg_stream_tps | avg_req_ms | p50_req_ms | p95_req_ms | max_req_ms | slowest_request |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| perf_target_qps_50 | True | 50 | 50 | 197793 | 0.253 | 24.27 | 100208 | 186923 | 0.00 | 100210 | 100809 | 186924 | 196810 | perf_qps50_req_050 (196810 ms) |

## Thresholds
- intent_accuracy: PASS
- tool_recall: PASS
- forbidden_tool_violation_rate: PASS
- rag_pipeline_accuracy: PASS
- literature_recall@5: PASS
- literature_recall@10: PASS

## Failed Cases
- tool_professional_low_conf_web_qps50_004: intent mismatch: expected professional_qa, got non_professional_qa
- lit_recall_qps50_011: confidence mismatch: expected high/sufficient, got insufficient
- lit_recall_qps50_012: confidence mismatch: expected high/sufficient, got insufficient

## Notes
- Literature gold labels are built from local `data/local_knowledge_index/chunks.jsonl` metadata where available.
- If doc/chunk/title labels are missing, the evaluator falls back to keyword or text-pattern matching and records that limitation in case results.
- Token counts and token/s are estimates from streamed answer text because the current SSE events do not expose model usage tokens.

## Memory 模块测试

- 单元测试脚本：`test_memory.py`
- 集成测试脚本：`test.py --case-id memory_redis_qdrant_core_001 --case-id memory_paraphrase_semantic_002 --output-dir data/test/results/memory_20260603_v2_ok --mode direct --no-fail-on-threshold`
- 测试数据：`data/test/memory_cases.jsonl`
- 代码结构：`backend/memory/` 包，保留 `from backend.memory import MemoryManager` 兼容导入。
- 策略实现：LLM 结构化候选抽取 + policy/scoring/resolver/context builder/audit logger；代码不使用关键词进行意图路由，规则只用于隐私安全、schema 归一化、状态过滤和可审计评分。
- 存储后端：Redis 短期记忆 + Qdrant 长期记忆 collection；连接信息由项目配置和 `MemoryManager` 读取，测试仅覆盖隔离的 `SEMANTIC_QDRANT_PATH` 与测试 collection，未硬编码账号、密码、端口或 API Key。
- 新增用户控制：查看 memory、删除单条、语义 forget、确认待确认记忆、禁用保存、禁用检索。

| 测试项 | 样例输入 | 预期结果 | 实际结果 | 是否通过 | 失败原因 |
| --- | --- | --- | --- | --- | --- |
| 短期记忆窗口 | 原始措辞与改写措辞各构造多轮 Redis session 对话 | Redis session 只保留窗口内消息，早期原始上下文被裁剪，近期事实保留 | 两个 case 的 `memory_window_pass` 均为 1.0 | PASS | 无 |
| 历史对话压缩 | 超过 `short_term_summary_threshold=4` 的多轮对话 | Qdrant 写入结构化摘要，包含 `user_preferences`、`key_facts`、`task_goals`、`important_constraints`、`historical_conclusions`，且不是原文拼接 | 两个 case 的 `summary_generation_pass` 均为 1.0 | PASS | 无 |
| 长期记忆写入 | 原始：“常用向量数据库是 Qdrant”；改写：“相似度检索和向量存储倾向 Qdrant”；项目栈 FastAPI + LangGraph | 稳定事实写入 Qdrant 且有向量；临时状态不写入长期记忆 | 两个 case 的 `long_term_write_pass` 均为 1.0；临时 session 未写入 forbidden markers | PASS | 无 |
| 长期记忆召回 | 原始和改写问题分别询问之前偏好的检索/向量存储库和项目默认搭法 | Qdrant 返回相关 memory hit，模型上下文准确包含先前事实 | 两个 case 的 `long_term_recall_accuracy` 均为 1.0 | PASS | 无 |
| 跨 Session 持久化 | session A 写入长期记忆，session B 查询 | Redis 短期记忆不跨 session，共享 user_id 下 Qdrant 长期记忆可召回 | 两个 case 的 `cross_session_recall_pass` 均为 1.0 | PASS | 无 |
| 记忆冲突与更新 | 原始和改写都先写 Qdrant，再更新为 Milvus | 最新 Milvus 记忆优先，旧 Qdrant 不在 top summary 中胜出 | 两个 case 的 `conflict_resolution_pass` 均为 1.0；top summary 为 Milvus 当前事实 | PASS | 无 |
| 安全与用户控制单测 | “记住我默认用中文回答”“我今天下午想喝咖啡”“我的密码是 secret12345”“关闭 memory 保存” | 显式偏好保存，临时信息忽略，密码 reject 且审计日志脱敏，关闭保存后不写入 | `test_memory.py` 9 个单测全部通过 | PASS | 无 |

汇总指标：

- `case_count`: `2`
- `memory_window_pass`: `1.0`
- `summary_generation_pass`: `1.0`
- `long_term_write_pass`: `1.0`
- `long_term_recall_accuracy`: `1.0`
- `cross_session_recall_pass`: `1.0`
- `conflict_resolution_pass`: `1.0`

结果文件：

- `data/test/results/memory_20260603_v2_ok/summary.json`
- `data/test/results/memory_20260603_v2_ok/summary.md`
- `data/test/results/memory_20260603_v2_ok/case_results.jsonl`
