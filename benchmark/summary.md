# Benchmark Summary

生成时间：2026-06-08 16:30:15
结果文件：`benchmark/results/agent_data_test_500.json`

## 运行配置

- 数据集目录：`/root/autodl-tmp/agent/data/test`
- 样本数：500
- 运行模式：`api`
- eval_concurrency：16
- timeout：1000 秒
- vLLM tensor_parallel_size：2
- 服务生命周期：本轮由 `start.sh` 统一启动 Redis、vLLM、backend，并在退出时统一停止；结束后 6379/8000/8001 均未监听。

## 服务器环境

| 项目 | 配置 |
| --- | --- |
| gpu | 2 x NVIDIA H20, each 97871 MiB (~95.6 GiB), Driver 590.48.01, MIG Disabled, Persistence On |
| cuda | NVIDIA-SMI CUDA Version 13.1; torch.version.cuda 13.0 |
| nvlink | 每张 H20 报告 18 条 NVLink link，单 link 26.562 GB/s（nvidia-smi nvlink -s） |
| cpu | AMD EPYC 9K84 96-Core Processor; 2 sockets x 32 cores/socket x 2 threads = 128 logical CPUs |
| memory | 1.2 TiB RAM, swap 0B |

## 软件版本

| 软件 | 版本 |
| --- | --- |
| Python | 3.11.11 |
| torch | 2.11.0+cu130 |
| vLLM | 0.22.0 |
| transformers | 5.9.0 |
| fastapi | 0.136.3 |
| uvicorn | 0.48.0 |
| langchain | 1.3.4 |
| langgraph | 1.2.4 |
| langchain-openai | 1.2.2 |
| qdrant-client | 1.18.0 |
| redis | 7.4.0 |
| ragas | 0.4.3 |
| datasets | 4.8.5 |

## 统计口径

- 本文件只呈现合并后的 500 条整体结果。
- `wall_*` 指标仍对应原始 500 条全量运行的墙钟时间；其他 case-level 指标来自合并后的结果记录。
- TTFT 只统计未调用辅助工具或辅助模型的记录，排除 RAG/BGE/Reranker、Web、单细胞分析等工具链带来的端到端等待。

## 总体结果

| 指标 | 数值 |
| --- | ---: |
| 总 case 数 | 500 |
| 通过数 | 487 |
| 失败数 | 13 |
| 通过率 | 97.40% |
| api_incomplete_case_count | 0 |
| api_incomplete_operation_count | 0 |
| oom_case_count | 0 |
| timeout_case_count | 0 |
| qdrant_lock_count | 0 |
| measured_operation_count | 514 |
| streamed_operation_count | 374 |
| total_output_tokens | 421113 |

## Tool Calling 指标

| 指标 | 数值 |
| --- | ---: |
| case_count | 360 |
| intent_accuracy | 1.000000 |
| target_tool_accuracy | 1.000000 |
| route_accuracy | 1.000000 |
| react_route_accuracy | 1.000000 |
| function_name_accuracy | 1.000000 |
| function_call_accuracy | 1.000000 |
| parameter_accuracy | 1.000000 |
| tool_exact_match_accuracy | 1.000000 |
| tool_precision | 1.000000 |
| tool_recall | 1.000000 |
| tool_parameter_success_accuracy | 1.000000 |

## RAG / 文献召回指标

| 指标 | 数值 |
| --- | ---: |
| case_count | 70 |
| recall@1 | 0.985714 |
| recall@3 | 1.000000 |
| recall@5 | 1.000000 |
| recall@10 | 1.000000 |
| mrr | 0.992857 |
| ndcg@5 | 0.994841 |
| ndcg@10 | 0.994841 |
| source_hit_rate | 1.000000 |

| pipeline | 覆盖率 |
| --- | ---: |
| vector | 1.000000 |
| bm25 | 1.000000 |
| rrf | 1.000000 |
| bge_reranker | 1.000000 |

## 长期记忆指标

| 指标 | 数值 |
| --- | ---: |
| case_count | 70 |
| long_term_write_pass | 1.000000 |
| long_term_recall_accuracy | 1.000000 |
| cross_session_recall_pass | 1.000000 |
| memory_window_pass | 1.000000 |
| summary_generation_pass | 1.000000 |
| conflict_resolution_pass | 0.857143 |

## 性能指标

| 指标 | 数值 |
| --- | ---: |
| wall_elapsed_ms | 6521381.000000 |
| wall_samples_per_second | 0.076671 |
| wall_tokens_per_second | 431.797191 |
| total_input_tokens | 2394801 |
| total_output_tokens | 421113 |
| total_tokens | 2815914 |
| average_tokens_per_sample | 5478.431907 |
| measured_operation_count | 514 |
| streamed_operation_count | 374 |
| time_to_first_token_case_count | 106 |
| time_to_first_token_excluded_operation_count | 268 |
| time_to_first_token_excluded_tools | rag=145, web_search=130, sc_analysis=108 |
| time_to_first_token_filter | 仅统计未调用辅助工具或辅助模型的记录 |
| time_to_first_token_ms.avg | 4729.990566 |
| time_to_first_token_ms.p50 | 1199.500000 |
| time_to_first_token_ms.p95 | 7761.000000 |
| time_to_first_token_ms.max | 198514.000000 |
| stream_output_tokens_per_second.avg | 340.939478 |
| stream_output_tokens_per_second.p50 | 196.846480 |
| stream_output_tokens_per_second.p95 | 718.866305 |
| stream_output_tokens_per_second.max | 19543.478261 |

## 阈值状态

| 阈值 | 是否通过 |
| --- | --- |
| intent_accuracy | PASS |
| literature_recall@10 | PASS |
| literature_recall@5 | PASS |
| rag_pipeline_accuracy | FAIL |
| route_accuracy | PASS |
| target_tool_accuracy | PASS |

## 失败分布

| 类别 | 数量 | case_id |
| --- | ---: | --- |
| memory | 10 | `test_memory_0006, test_memory_0012, test_memory_0021, test_memory_0026, test_memory_0030, test_memory_0033, test_memory_0040, test_memory_0046, test_memory_0057, test_memory_0069` |
| rag | 3 | `test_rag_0019, test_rag_0024, test_rag_0052` |

## 主要结论

- Tool Calling 相关指标已全部达到 1.0。
- TTFT 已改为纯主模型口径：106 个样本，avg 4.73s，p50 1.20s，p95 7.76s。
- 3 个 RAG case 仍 FAIL：`test_rag_0019`、`test_rag_0024`、`test_rag_0052`；这批仍是 confidence/判定问题，top 文档命中情况此前已确认，本轮按要求未继续处理。
- memory 剩余 10 个 FAIL，集中在冲突更新相关指标；没有 Qdrant lock、OOM、timeout 或 API incomplete。

## Memory 失败详情

| case_id | 失败指标 | 失败说明 |
| --- | --- | --- |
| `test_memory_0006` | conflict_resolution_pass | conflict update is not implemented or old memory can still be recalled without supersession metadata |
| `test_memory_0012` | conflict_resolution_pass | conflict update is not implemented or old memory can still be recalled without supersession metadata |
| `test_memory_0021` | conflict_resolution_pass | conflict update is not implemented or old memory can still be recalled without supersession metadata |
| `test_memory_0026` | conflict_resolution_pass | conflict update is not implemented or old memory can still be recalled without supersession metadata |
| `test_memory_0030` | conflict_resolution_pass | conflict update is not implemented or old memory can still be recalled without supersession metadata |
| `test_memory_0033` | conflict_resolution_pass | conflict update is not implemented or old memory can still be recalled without supersession metadata |
| `test_memory_0040` | conflict_resolution_pass | conflict update is not implemented or old memory can still be recalled without supersession metadata |
| `test_memory_0046` | conflict_resolution_pass | conflict update is not implemented or old memory can still be recalled without supersession metadata |
| `test_memory_0057` | conflict_resolution_pass | conflict update is not implemented or old memory can still be recalled without supersession metadata |
| `test_memory_0069` | conflict_resolution_pass | conflict update is not implemented or old memory can still be recalled without supersession metadata |


