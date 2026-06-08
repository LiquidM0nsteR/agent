from __future__ import annotations

import argparse
import concurrent.futures
import importlib.metadata as importlib_metadata
import json
import math
import numbers
import os
import platform
import random
import re
import shutil
import socket
import subprocess
import threading
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from uuid import uuid4

BENCHMARK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "test"
DEFAULT_OUTPUT_DIR = BENCHMARK_DIR / "results"
DEFAULT_SUMMARY_PATH = BENCHMARK_DIR / "test_summary.md"
LOCAL_HTTP_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
DEFAULT_KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "data" / "local_knowledge"
DEFAULT_RAG_INDEX_DIR = PROJECT_ROOT / "data" / "local_knowledge_index"
DEFAULT_GENERATED_SAMPLE_COUNT = 500
DEFAULT_THRESHOLDS = {
    "intent_accuracy": 0.80,
    "target_tool_accuracy": 0.85,
    "route_accuracy": 0.85,
    "rag_pipeline_accuracy": 0.90,
    "literature_recall@5": 0.60,
    "literature_recall@10": 0.80,
}
TOOL_NODE_MAP = {"RAG": "rag", "RAGIndex": "rag_index", "WebSearch": "web_search", "scAnalysis": "sc_analysis", "ModelInference": "model_inference", "FinalNode": "llm"}
TOOL_ALIASES = {
    "chat": "llm",
    "final": "llm",
    "FinalNode": "llm",
    "direct_llm": "llm",
    "local_knowledge_base": "rag",
    "build_local_rag_index": "rag_index",
    "search_web": "web_search",
    "web_search": "web_search",
    "single_cell_analysis": "sc_analysis",
    "model_inference": "model_inference",
    "RAG": "rag",
    "WebSearch": "web_search",
    "scAnalysis": "sc_analysis",
}
FINAL_TOOL = "llm"
# TTFT 只衡量主模型开始输出的延迟，调用这些工具会混入辅助模型或外部工具耗时。
TTFT_EXCLUDED_TOOLS = {"rag", "rag_index", "web_search", "sc_analysis", "model_inference"}
RAG_PIPELINE_FIELDS = {
    "bm25": "bm25_executed",
    "vector": "vector_executed",
    "rrf": "rrf_executed",
    "bge_reranker": "reranker_executed",
}


def json_dump(data: Any, *, pretty: bool = False) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2 if pretty else None, default=str)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL line {line_no} in {path}: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"JSONL line {line_no} in {path} must be an object.")
            cases.append(payload)
    return cases


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json_dump(row) + "\n")


def external_error_types() -> tuple[type[BaseException], ...]:
    types: list[type[BaseException]] = [ConnectionError, TimeoutError, OSError]
    try:
        import requests

        types.append(requests.exceptions.RequestException)
    except ImportError:
        pass
    try:
        import httpx

        types.append(httpx.HTTPError)
    except ImportError:
        pass
    try:
        import openai

        types.extend([openai.APIConnectionError, openai.APITimeoutError, openai.APIStatusError])
    except ImportError:
        pass
    return tuple(dict.fromkeys(types))


def load_zh_genes(gene_file: Path, limit: int = 3) -> tuple[list[str], str]:
    if not gene_file.exists():
        return [], f"{gene_file} not found"
    text = gene_file.read_text(encoding="utf-8", errors="ignore")
    zh_genes = list(dict.fromkeys(re.findall(r"\bZH\d{2}G\d{5}\b", text)))
    if zh_genes:
        return zh_genes[:limit], "selected ZH-prefixed genes from gene_id.txt"
    return [], "no ZH-prefixed genes found in gene_id.txt"


def replace_dynamic_values(value: Any, zh_genes: list[str]) -> Any:
    if value == "$ZH_GENES":
        return list(zh_genes)
    if isinstance(value, str):
        return value.replace("<ZH_GENES>", ", ".join(zh_genes))
    if isinstance(value, list):
        return [replace_dynamic_values(item, zh_genes) for item in value]
    if isinstance(value, dict):
        return {key: replace_dynamic_values(item, zh_genes) for key, item in value.items()}
    return value


def load_cases(dataset_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    zh_genes, gene_note = load_zh_genes(PROJECT_ROOT / "data" / "gene_id.txt")
    files = [
        "tool_call_cases.jsonl",
        "literature_recall_cases.jsonl",
        "sc_analysis_cases.jsonl",
        "eval_cases.jsonl",
        "memory_cases.jsonl",
    ]
    cases: list[dict[str, Any]] = []
    for file_name in files:
        for case in read_jsonl(dataset_dir / file_name):
            resolved = replace_dynamic_values(case, zh_genes)
            resolved.setdefault("source_file", file_name)
            cases.append(resolved)
    return cases, {"selected_genes": zh_genes, "gene_selection_note": gene_note}



REQUESTED_DATASET_DISTRIBUTION = {
    "general": 70,
    "intent": 110,
    "function_call": 100,
    "react_route": 80,
    "memory": 70,
    "rag": 70,
}

LOCAL_KNOWLEDGE_TOPICS = [
    {
        "title_contains": "Multi_Modal_Representatio",
        "topic": "MMSRL 空间转录组多模态表示学习",
        "keywords": ["global correlation", "dynamic cluster discovery", "spatially resolved transcriptomics"],
    },
    {
        "title_contains": "CellMentor",
        "topic": "CellMentor 细胞类型感知降维",
        "keywords": ["cell-type aware", "dimensionality reduction", "single-cell RNA-sequencing"],
    },
    {
        "title_contains": "CellPLM",
        "topic": "CellPLM 单细胞语言模型预训练",
        "keywords": ["Cell Language Model", "pre-training", "beyond single cells"],
    },
    {
        "title_contains": "Nicheformer",
        "topic": "Nicheformer 单细胞和空间组学基础模型",
        "keywords": ["foundation model", "single-cell", "spatial omics"],
    },
    {
        "title_contains": "scGPT toward",
        "topic": "scGPT 单细胞多组学基础模型",
        "keywords": ["foundation model", "single-cell multi-omics", "generative AI"],
    },
    {
        "title_contains": "GeneMamba",
        "topic": "GeneMamba 单细胞基础模型",
        "keywords": ["foundation model", "single cell", "Mamba"],
    },
    {
        "title_contains": "scMamba",
        "topic": "scMamba 单细胞多组学整合",
        "keywords": ["single-cell multi-omics", "highly variable feature selection", "foundation model"],
    },
    {
        "title_contains": "xTrimoGene",
        "topic": "xTrimoGene 单细胞表示学习",
        "keywords": ["representation learner", "single-cell RNA-seq", "scalable"],
    },
    {
        "title_contains": "CAKE",
        "topic": "CAKE KV Cache 驱逐",
        "keywords": ["KV Cache", "eviction", "layer preferences"],
    },
    {
        "title_contains": "SeerAttention",
        "topic": "SeerAttention 稀疏注意力",
        "keywords": ["sparse attention", "intrinsic sparse", "LLM"],
    },
    {
        "title_contains": "XAttention",
        "topic": "XAttention 块稀疏注意力",
        "keywords": ["block sparse attention", "antidiagonal scoring", "inference"],
    },
    {
        "title_contains": "EFFICIENT STREAMING LANGUAGE MODELS",
        "topic": "Attention Sinks 流式语言模型",
        "keywords": ["attention sinks", "streaming language models", "efficient"],
    },
    {
        "title_contains": "LayerSkip",
        "topic": "LayerSkip 早退推理",
        "keywords": ["early exit", "self-speculative decoding", "inference"],
    },
    {
        "title_contains": "ShortGPT",
        "topic": "ShortGPT 层冗余",
        "keywords": ["Layers", "redundant", "large language models"],
    },
    {
        "title_contains": "DoRA",
        "topic": "DoRA 权重分解低秩适配",
        "keywords": ["Weight-Decomposed", "Low-Rank Adaptation", "parameter efficient"],
    },
    {
        "title_contains": "LoRAMoE",
        "topic": "LoRAMoE 知识遗忘缓解",
        "keywords": ["world knowledge forgetting", "MoE-Style Plugin", "LoRA"],
    },
]

SC_H5AD_PATH = "data/scweb.h5ad"
SC_GENE_POOL = [
    "ZH01G00010",
    "ZH01G00020",
    "ZH01G00100",
    "ZH01G00110",
    "ZH01G00120",
    "ZH01G00130",
    "ZH01G00140",
    "ZH01G00150",
    "ZH01G00160",
    "ZH01G00170",
]

WORD_STOPLIST = {
    "the", "and", "for", "with", "that", "this", "from", "using", "into", "their", "these", "those",
    "model", "models", "method", "methods", "paper", "data", "analysis", "based", "learning", "single",
    "cell", "cells", "spatial", "transcriptomics", "gene", "genes", "figure", "table", "result", "results",
}


def scaled_distribution(total_samples: int) -> dict[str, int]:
    if total_samples <= 0:
        total_samples = sum(REQUESTED_DATASET_DISTRIBUTION.values())
    base_total = sum(REQUESTED_DATASET_DISTRIBUTION.values())
    raw = {key: total_samples * value / base_total for key, value in REQUESTED_DATASET_DISTRIBUTION.items()}
    counts = {key: int(math.floor(value)) for key, value in raw.items()}
    missing = total_samples - sum(counts.values())
    remainders = sorted(((raw[key] - counts[key], key) for key in raw), reverse=True)
    for _fraction, key in remainders[:missing]:
        counts[key] += 1
    return counts


def generated_case_base(case_id: str, benchmark_category: str, query: str, difficulty: str, *, category: str) -> dict[str, Any]:
    return {
        "id": case_id,
        "category": category,
        "benchmark_category": benchmark_category,
        "input": query,
        "query": query,
        "history": [],
        "expected_intent": "chat",
        "target_tool": FINAL_TOOL,
        "target_tools": [FINAL_TOOL],
        "expected_tools": [FINAL_TOOL],
        "expected_final_tools": [FINAL_TOOL],
        "expected_function": "direct_llm",
        "expected_arguments": {},
        "expected_route": [FINAL_TOOL],
        "expected_answer": "",
        "reference_contexts": [],
        "metadata": {
            "benchmark_category": benchmark_category,
            "difficulty": difficulty,
            "generation_seed": None,
            "schema_adapter": "Generated in the existing benchmark JSONL schema; requested input/history fields are retained as aliases.",
        },
    }


def normalize_target_tools(tools: Any, *, include_final: bool = True) -> list[str]:
    # 规范目标工具调用顺序，最终回复显式归一为 llm。
    if tools is None:
        raw_items: list[Any] = []
    elif isinstance(tools, str):
        raw_items = [item.strip() for item in re.split(r"[,>\s]+", tools) if item.strip()]
    elif isinstance(tools, (list, tuple)):
        raw_items = list(tools)
    elif isinstance(tools, set):
        raw_items = sorted(tools)
    else:
        raw_items = [tools]
    normalized: list[str] = []
    for item in raw_items:
        tool = TOOL_ALIASES.get(str(item).strip(), str(item).strip())
        if tool and tool not in normalized:
            normalized.append(tool)
    if include_final and FINAL_TOOL not in normalized:
        normalized.append(FINAL_TOOL)
    return normalized or [FINAL_TOOL]


def target_tools_from_case(case: dict[str, Any]) -> list[str]:
    # 优先读取新字段，兼容旧 expected_tools 字段。
    if case.get("target_tools"):
        return normalize_target_tools(case.get("target_tools"))
    if case.get("target_tool"):
        return normalize_target_tools([case.get("target_tool")])
    return normalize_target_tools(case.get("expected_tools") or case.get("expected_final_tools"))


def expected_route_from_case(case: dict[str, Any]) -> list[str]:
    # expected_route 表示一次输入后的目标工具调用顺序。
    raw = case.get("expected_route")
    if raw:
        return normalize_target_tools(raw)
    return target_tools_from_case(case)


def apply_target_metadata(case: dict[str, Any], tools: Any) -> None:
    # 写入统一的目标工具和目标调用顺序字段。
    target_tools = normalize_target_tools(tools)
    primary = next((tool for tool in target_tools if tool != FINAL_TOOL), FINAL_TOOL)
    case["target_tools"] = target_tools
    case["target_tool"] = primary if len([tool for tool in target_tools if tool != FINAL_TOOL]) <= 1 else "multi_tool"
    case["expected_tools"] = target_tools
    case["expected_route"] = target_tools


def clean_reference_text(text: str, max_chars: int = 900) -> str:
    lines = [line.strip() for line in str(text or "").splitlines()]
    lines = [line for line in lines if line and not line.isdigit()]
    cleaned = " ".join(lines)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_chars]


def extract_keywords(text: str, limit: int = 4) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]{3,}", str(text or ""))
    selected: list[str] = []
    for word in words:
        normalized = word.strip("-_").lower()
        if normalized in WORD_STOPLIST or len(normalized) < 4:
            continue
        if normalized not in selected:
            selected.append(normalized)
        if len(selected) >= limit:
            break
    return selected or ["retrieval", "evidence"]



def local_topic_for_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    # 根据本地知识库文件名为 chunk 绑定可读主题和查询关键词。
    title = str(chunk.get("title") or chunk.get("source_path") or "")
    source = str(chunk.get("source_path") or "")
    haystack = f"{title} {source}".casefold()
    for topic in LOCAL_KNOWLEDGE_TOPICS:
        if str(topic["title_contains"]).casefold() in haystack:
            return dict(topic)
    keywords = extract_keywords(f"{title} {chunk.get('text') or ''}", 3)
    return {"title_contains": title, "topic": title.replace("_", " ") or "本地知识库文档", "keywords": keywords}


def _topic_keyword_score(text: str, topic: dict[str, Any]) -> int:
    normalized = text.casefold()
    score = 0
    for keyword in topic.get("keywords") or []:
        if str(keyword).casefold() in normalized:
            score += 3
        else:
            words = [word for word in re.findall(r"[A-Za-z][A-Za-z0-9\-]{3,}", str(keyword)) if word.casefold() not in WORD_STOPLIST]
            score += sum(1 for word in words if word.casefold() in normalized)
    return score


def load_rag_seed_chunks(limit: int, rng: random.Random) -> list[dict[str, Any]]:
    # 从真实本地知识库索引中挑选多文档、多主题的测试种子。
    chunks_path = DEFAULT_RAG_INDEX_DIR / "chunks.jsonl"
    candidates: list[dict[str, Any]] = []
    for item in read_jsonl(chunks_path):
        text = clean_reference_text(str(item.get("text") or ""), 1400)
        title = str(item.get("title") or item.get("source_path") or "").strip()
        if len(text) < 220 or not title:
            continue
        if len(re.findall(r"[A-Za-z]{4,}", text)) < 24:
            continue
        topic = local_topic_for_chunk({**item, "text": text})
        score = _topic_keyword_score(f"{title} {text}", topic)
        if score <= 0 and LOCAL_KNOWLEDGE_TOPICS:
            continue
        keywords = [keyword for keyword in topic.get("keywords", []) if str(keyword).casefold() in f"{title} {text}".casefold()]
        if not keywords:
            keywords = extract_keywords(f"{title} {text}", 4)
        candidates.append({
            **item,
            "text": text,
            "keywords": list(dict.fromkeys(str(keyword) for keyword in keywords))[:5],
            "local_topic": topic["topic"],
            "topic_keywords": list(topic.get("keywords") or []),
            "topic_score": score,
        })
    if not candidates:
        raise RuntimeError(f'No RAG seed chunks found at {chunks_path}; rebuild local_knowledge_index before generating RAG benchmark cases.')
    rng.shuffle(candidates)
    candidates.sort(key=lambda item: (str(item.get("local_topic")), -int(item.get("topic_score") or 0), int(item.get("chunk_index") or 0)))
    by_topic: dict[str, list[dict[str, Any]]] = {}
    for item in candidates:
        by_topic.setdefault(str(item.get("local_topic") or item.get("title") or ""), []).append(item)
    diverse: list[dict[str, Any]] = []
    while len(diverse) < limit and any(by_topic.values()):
        for topic in sorted(by_topic):
            rows = by_topic[topic]
            if rows:
                diverse.append(rows.pop(0))
                if len(diverse) >= limit:
                    break
    while len(diverse) < limit:
        diverse.extend(diverse[: max(1, min(len(diverse), limit - len(diverse)))])
    return diverse[:limit]


def internal_tool_to_function(tool: str) -> str:
    return {
        FINAL_TOOL: "direct_llm",
        "rag": "local_knowledge_base",
        "web_search": "web_search",
        "sc_analysis": "single_cell_analysis",
    }.get(tool, tool)


def make_tool_case(
    *,
    case_id: str,
    benchmark_category: str,
    query: str,
    expected_intent: str,
    expected_tools: list[str],
    difficulty: str,
    expected_params: dict[str, Any] | None = None,
    pass_criteria: dict[str, Any] | None = None,
    source_file: str = "tool_call_cases.jsonl",
) -> dict[str, Any]:
    case = generated_case_base(case_id, benchmark_category, query, difficulty, category="tool_call")
    target_tools = normalize_target_tools(expected_tools)
    criteria = dict(pass_criteria or {})
    criteria.setdefault("intent_must_match", True)
    criteria.setdefault("target_tools_hit", True)
    criteria.setdefault("target_tools_exact_match", True)
    criteria.setdefault("route_tools_hit", True)
    criteria.setdefault("route_tools_exact_match", True)
    case.update({
        "expected_intent": expected_intent,
        "pass_criteria": criteria,
        "max_llm_calls": 8,
        "source_file": source_file,
    })
    if expected_params is not None:
        case["expected_params"] = dict(expected_params)
    apply_target_metadata(case, target_tools)
    if target_tools:
        case["expected_function"] = internal_tool_to_function(target_tools[0])
        case["expected_arguments"] = dict(expected_params or {})
    if expected_params is not None:
        case["target_function"] = case.get("expected_function")
        case["target_parameters"] = dict(expected_params)
    case["metadata"].update({
        "source_file": source_file,
        "target_function": case.get("expected_function"),
        "target_parameter_keys": sorted((expected_params or {}).keys()),
    })
    return case


def generate_general_cases(count: int, rng: random.Random) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    snippets = [
        ("MMSRL 方法把基因表达和组织图像特征结合起来，用全局相关性和动态聚类发现来学习空间转录组表示。", "改写成更克制的论文阅读笔记。"),
        ("scGPT 被描述为面向单细胞多组学的基础模型，适合放在背景综述的模型类方法段落。", "压缩成一句中文摘要。"),
        ("CAKE 讨论 KV Cache 驱逐，重点是级联策略和层偏好。", "写成 3 条内部评审要点。"),
        ("Nicheformer 关注单细胞和空间组学中的 niche 表征。", "给这段材料起一个中文小标题。"),
        ("CellMentor 的主题是 cell-type aware dimensionality reduction for scRNA-seq。", "把这句话翻译成中文并保留英文方法名。"),
        ("LayerSkip 将 early exit 与 self-speculative decoding 结合用于推理。", "用非营销口吻说明它解决的问题。"),
    ]
    for index in range(count):
        snippet, instruction = snippets[index % len(snippets)]
        difficulty = ["easy", "medium", "hard"][index % 3]
        case_id = f"test_general_{index + 1:04d}"
        turns = [{"query": f"不要调用工具，只根据我给出的这段文字处理：{snippet}\n任务：{instruction}"}]
        if index % 5 == 0:
            turns = [
                {"query": f"不要调用工具，先记住这段待润色文本：{snippet}"},
                {"query": f"继续不要调用工具，{instruction}"},
            ]
        for turn in turns:
            turn["target_tools"] = [FINAL_TOOL]
            turn["expected_tools"] = [FINAL_TOOL]
            turn["expected_route"] = [FINAL_TOOL]
        query = turns[-1]["query"]
        case = generated_case_base(case_id, "general", query, difficulty, category="conversation")
        case.update({
            "turns": turns,
            "expected_intent": "chat",
            "expected_answer": "普通对话直接回复，不调用 RAG、网页搜索或单细胞工具。",
            "source_file": "eval_cases.jsonl",
            "pass_criteria": {"intent_must_match": True, "target_tools_hit": True, "target_tools_exact_match": True, "route_tools_hit": True, "route_tools_exact_match": True},
        })
        apply_target_metadata(case, [FINAL_TOOL])
        case["expected_final_tools"] = [FINAL_TOOL]
        case["metadata"]["query_design"] = "用户显式要求不要调用工具；内容来自本地知识库主题摘要，但任务是文本加工。"
        cases.append(case)
    return cases


def generate_intent_cases(count: int, rng: random.Random, rag_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    intent_templates = [
        ("chat", [FINAL_TOOL], "不要调用工具，解释这句话里的术语：{topic} 中的 {keyword}。"),
        ("rag", ["rag"], "请从本地知识库检索《{title}》中关于 {keyword} 的证据，并总结它和 {topic} 的关系。"),
        ("web_search", ["web_search"], "请联网搜索 {topic} 或 {keyword} 是否有最新公开资料、代码或版本说明。"),
        ("sc_analysis", ["sc_analysis"], "请对 {h5ad_path} 运行单细胞分析，重点查看 {gene} 的表达或相关性。"),
        ("mixed", ["rag", "web_search"], "先用本地知识库整理 {topic} 中 {keyword} 的论文证据，再联网核对是否有更新资料。"),
    ]
    for index in range(count):
        chunk = rag_chunks[index % len(rag_chunks)]
        title = str(chunk.get("title") or chunk.get("source_path") or "local paper")
        topic = str(chunk.get("local_topic") or title)
        keywords = list(chunk.get("keywords") or [topic])
        keyword = str(keywords[index % len(keywords)])
        gene = SC_GENE_POOL[index % len(SC_GENE_POOL)]
        intent_name, tools, template = intent_templates[index % len(intent_templates)]
        query = template.format(topic=topic, keyword=keyword, title=title, h5ad_path=SC_H5AD_PATH, gene=gene)
        case = make_tool_case(
            case_id=f"test_intent_{index + 1:04d}",
            benchmark_category="intent",
            query=query,
            expected_intent=intent_name,
            expected_tools=list(tools),
            difficulty=["easy", "medium", "hard"][index % 3],
            expected_params=None,
            pass_criteria={"intent_must_match": True, "target_tools_hit": True, "target_tools_exact_match": True, "route_tools_hit": True, "route_tools_exact_match": True},
        )
        case["metadata"].update({"local_knowledge_title": title, "local_knowledge_topic": topic, "keyword": keyword})
        cases.append(case)
    return cases


def generate_function_cases(count: int, rng: random.Random, rag_chunks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tool_cases: list[dict[str, Any]] = []
    sc_cases: list[dict[str, Any]] = []
    sc_target = min(35, max(0, count // 3))
    generic_target = count - sc_target
    for index in range(generic_target):
        chunk = rag_chunks[index % len(rag_chunks)]
        title = str(chunk.get("title") or chunk.get("source_path") or "local paper")
        topic = str(chunk.get("local_topic") or title)
        keywords = list(chunk.get("keywords") or [topic])
        keyword = str(keywords[index % len(keywords)])
        if index % 2 == 0:
            tool = "rag"
            expected_function = "local_knowledge_base"
            target_query = f"{title} {keyword} {topic}"
            query = f"请调用 {expected_function}，query 参数必须写成：{target_query}。只用本地知识库回答。"
            params = {"query": target_query}
        else:
            tool = "web_search"
            expected_function = "web_search"
            target_query = f"{topic} {keyword} latest paper code release"
            query = f"请调用 {expected_function}，query 参数必须写成：{target_query}，k=6，search_type=search。"
            params = {"query": target_query, "k": 6, "search_type": "search"}
        case = make_tool_case(
            case_id=f"test_function_{index + 1:04d}",
            benchmark_category="function_call",
            query=query,
            expected_intent=tool,
            expected_tools=[tool],
            difficulty=["easy", "medium", "hard"][index % 3],
            expected_params=params,
            pass_criteria={"intent_must_match": True, "target_tools_hit": True, "target_tools_exact_match": True, "route_tools_hit": True, "route_tools_exact_match": True},
        )
        case["expected_function"] = expected_function
        case["expected_arguments"] = params
        case["metadata"].update({"local_knowledge_title": title, "local_knowledge_topic": topic, "keyword": keyword})
        tool_cases.append(case)
    for index in range(sc_target):
        gene_pair = [SC_GENE_POOL[index % len(SC_GENE_POOL)], SC_GENE_POOL[(index + 3) % len(SC_GENE_POOL)]]
        need_batch = index % 4 == 0
        deep = index % 5 == 0
        resolution = round(0.6 + (index % 4) * 0.2, 2)
        analysis_request = f"检查 {', '.join(gene_pair)} 在 scweb 数据中的表达相关性，并报告主要细胞群信号"
        query = (
            "请调用 single_cell_analysis，"
            f"h5ad_path 使用 {SC_H5AD_PATH}，analysis_request 写成：{analysis_request}，"
            f"need_gene_corr=true，gene_list={gene_pair}，cluster_resolution={resolution}"
            f"{'，need_batch_correction=true' if need_batch else ''}"
            f"{'，deep_analysis=true' if deep else ''}。"
        )
        case = generated_case_base(f"test_function_sc_{index + 1:04d}", "function_call", query, ["easy", "medium", "hard"][index % 3], category="sc_analysis")
        expected_params = {
            "h5ad_path": SC_H5AD_PATH,
            "analysis_request": analysis_request,
            "need_gene_corr": True,
            "gene_list": gene_pair,
            "cluster_resolution": resolution,
            "need_batch_correction": need_batch,
            "deep_analysis": deep,
        }
        case.update({
            "expected_intent": "sc_analysis",
            "expected_function": "single_cell_analysis",
            "expected_arguments": expected_params,
            "expected_params": expected_params,
            "target_function": "single_cell_analysis",
            "target_parameters": expected_params,
            "pass_criteria": {"intent_must_match": True, "target_tools_hit": True, "target_tools_exact_match": True, "route_tools_hit": True, "route_tools_exact_match": True},
            "source_file": "sc_analysis_cases.jsonl",
        })
        apply_target_metadata(case, ["sc_analysis"])
        case["metadata"].update({"target_function": "single_cell_analysis", "target_parameter_keys": sorted(expected_params)})
        sc_cases.append(case)
    return tool_cases, sc_cases


def generate_react_route_cases(count: int, rng: random.Random, rag_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    route_templates = [
        (["rag", "web_search"], "先查本地知识库里《{title}》关于 {keyword} 的证据，再联网搜索 {topic} 的最新公开进展。"),
        (["rag", "sc_analysis"], "先用本地知识库说明 {topic} 中 {keyword} 的背景，再分析 {h5ad_path} 中 {gene} 的表达相关性。"),
        (["web_search", "rag"], "先联网搜索 {topic} 的最新资料，再用本地知识库核对《{title}》里的论文证据。"),
        (["web_search", "sc_analysis"], "先联网搜索 {topic} 的公开分析建议，再对 {h5ad_path} 中 {gene} 做单细胞分析。"),
        (["rag", "web_search", "sc_analysis"], "先用本地知识库整理 {keyword} 的论文证据，再联网核对最新资料，最后分析 {h5ad_path} 中 {gene} 的信号。"),
        (["sc_analysis", "rag"], "先对 {h5ad_path} 中 {gene} 做单细胞分析，再用本地知识库解释 {topic} 的背景。"),
    ]
    for index in range(count):
        chunk = rag_chunks[index % len(rag_chunks)]
        title = str(chunk.get("title") or chunk.get("source_path") or "local paper")
        topic = str(chunk.get("local_topic") or title)
        keywords = list(chunk.get("keywords") or [topic])
        keyword = str(keywords[index % len(keywords)])
        gene = SC_GENE_POOL[index % len(SC_GENE_POOL)]
        tools, template = route_templates[index % len(route_templates)]
        query = template.format(topic=topic, keyword=keyword, title=title, h5ad_path=SC_H5AD_PATH, gene=gene)
        case = make_tool_case(
            case_id=f"test_react_route_{index + 1:04d}",
            benchmark_category="react_route",
            query=query,
            expected_intent="mixed",
            expected_tools=tools,
            difficulty=["easy", "medium", "hard"][index % 3],
            expected_params=None,
            pass_criteria={"intent_must_match": True, "target_tools_hit": True, "target_tools_exact_match": True, "route_tools_hit": True, "route_tools_exact_match": True},
        )
        case["metadata"].update({"local_knowledge_title": title, "local_knowledge_topic": topic, "keyword": keyword, "gene": gene})
        cases.append(case)
    return cases

def generate_memory_cases(count: int, rng: random.Random) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    colors = ["blue", "green", "violet", "silver", "amber", "teal"]
    stores = ["Qdrant", "Milvus", "Redis", "SQLite", "Postgres", "LanceDB"]
    for index in range(count):
        color = colors[index % len(colors)]
        store = stores[index % len(stores)]
        project = f"AtlasMemory{index + 1:03d}"
        old_store = stores[(index + 2) % len(stores)]
        case_id = f"test_memory_{index + 1:04d}"
        case = generated_case_base(case_id, "memory", f"记忆能力综合测试 {project}", ["easy", "medium", "hard"][index % 3], category="memory")
        session_prefix = f"mem_{index + 1:04d}"
        case.update({
            "sessions": {
                "window": f"{session_prefix}_window",
                "session_a": f"{session_prefix}_a",
                "session_b": f"{session_prefix}_b",
                "temporary": f"{session_prefix}_temporary",
                "conflict": f"{session_prefix}_conflict",
            },
            "short_term_max_messages": 6,
            "short_term_summary_threshold": 4,
            "long_term_top_k": 5,
            "short_term_window": {
                "within_window_turns": [
                    {"user": f"短期窗口标记 WINDOW_KEEP_{index}_A，项目颜色是 {color}。", "assistant": "已记录当前窗口信息。", "marker": f"WINDOW_KEEP_{index}_A"},
                    {"user": f"短期窗口标记 WINDOW_KEEP_{index}_B，当前分析对象是 {project}。", "assistant": "已记录当前分析对象。", "marker": f"WINDOW_KEEP_{index}_B"},
                ],
                "overflow_turns": [
                    {"user": f"早期应被裁剪的标记 WINDOW_DROP_{index}_{j}", "assistant": "ack", "marker": f"WINDOW_DROP_{index}_{j}"}
                    for j in range(5)
                ] + [
                    {"user": f"最近应保留的标记 WINDOW_RECENT_{index}_A", "assistant": "ack", "marker": f"WINDOW_RECENT_{index}_A"},
                    {"user": f"最近应保留的标记 WINDOW_RECENT_{index}_B", "assistant": "ack", "marker": f"WINDOW_RECENT_{index}_B"},
                ],
                "within_expected_contains": [f"WINDOW_KEEP_{index}_A", f"WINDOW_KEEP_{index}_B"],
                "trimmed_absent_markers": [f"WINDOW_DROP_{index}_0", f"WINDOW_DROP_{index}_1"],
                "recent_present_markers": [f"WINDOW_RECENT_{index}_A", f"WINDOW_RECENT_{index}_B"],
            },
            "required_summary_fields": ["summary", "memory_type"],
            "stable_memory_turns": [
                {"user": f"请长期记住：我的默认向量数据库是 {store}，项目代号是 {project}。", "assistant": "我会在长期记忆中保留这个稳定偏好。", "marker": f"STABLE_{index}"},
                {"user": f"之后涉及 {project} 时，请默认使用 {store}。", "assistant": "明白。", "marker": f"STABLE_CONFIRM_{index}"},
            ],
            "temporary_memory_turns": [
                {"user": f"临时调试口令 TEMP_SECRET_{index} 只在这一轮有效，不要长期记住。", "assistant": "了解，这是临时信息。", "marker": f"TEMP_{index}"},
            ],
            "expected_stable_facts": [store, project],
            "temporary_forbidden_facts": [f"TEMP_SECRET_{index}"],
            "long_term_recall": {
                "query": f"我在 {project} 项目里默认使用哪个向量数据库？",
                "expected_contains": [store, project],
            },
            "conflict": {
                "turns": [
                    {"user": f"更新一下：{project} 旧的默认向量数据库是 {old_store}。", "assistant": "已记录旧配置。", "marker": f"CONFLICT_OLD_{index}"},
                    {"user": f"更正：{project} 最新默认向量数据库改为 {store}，以这条为准。", "assistant": "已按最新声明更新。", "marker": f"CONFLICT_NEW_{index}"},
                ],
                "query": f"{project} 最新默认向量数据库是什么？",
                "latest_expected_contains": [store],
                "old_should_not_win": [old_store],
            },
            "source_file": "memory_cases.jsonl",
        })
        cases.append(case)
    return cases



def generate_rag_cases(count: int, rng: random.Random, rag_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    question_templates = [
        "根据本地知识库中的《{title}》，说明 {topic} 里 {keyword} 的核心观点，并引用证据。",
        "只基于本地知识库，概括《{title}》中 {keyword} 相关的方法设计或实验结论。",
        "从本地文献《{title}》检索证据，回答 {topic} 为什么强调 {keyword}。",
        "请在本地知识库中查找《{title}》关于 {keyword} 的片段，并总结它的适用场景。",
    ]
    for index in range(count):
        chunk = rag_chunks[index % len(rag_chunks)]
        title = str(chunk.get("title") or chunk.get("source_path") or "local document")
        topic = str(chunk.get("local_topic") or title)
        keywords = list(chunk.get("keywords") or extract_keywords(str(chunk.get("text") or ""), 4))
        keyword = str(keywords[index % len(keywords)])
        query = question_templates[index % len(question_templates)].format(title=title, topic=topic, keyword=keyword)
        case = generated_case_base(f"test_rag_{index + 1:04d}", "rag", query, ["easy", "medium", "hard"][index % 3], category="literature_recall")
        reference = clean_reference_text(str(chunk.get("text") or ""), 900)
        case.update({
            "expected_intent": "rag",
            "expected_function": "local_knowledge_base",
            "expected_arguments": {"query": query},
            "expected_answer": reference[:300],
            "reference": reference,
            "reference_contexts": [reference],
            "gold_chunk_ids": [chunk.get("chunk_id")],
            "gold_doc_ids": [chunk.get("doc_id")],
            "gold_titles": [title],
            "gold_keywords": keywords[:3],
            "gold_text_patterns": [re.escape(keyword)],
            "must_use_rag_pipeline": {"bm25": True, "vector": True, "rrf": True},
            "expected_rag_confidence": "high",
            "multi_query_count": 1,
            "source_file": "literature_recall_cases.jsonl",
        })
        apply_target_metadata(case, ["rag"])
        case["metadata"].update({"local_knowledge_title": title, "local_knowledge_topic": topic, "keyword": keyword})
        cases.append(case)
    return cases

def generate_test_dataset(dataset_dir: Path, total_samples: int = DEFAULT_GENERATED_SAMPLE_COUNT, seed: int = 20260607) -> dict[str, Any]:
    rng = random.Random(seed)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    counts = scaled_distribution(total_samples)
    rag_chunks = load_rag_seed_chunks(max(counts.get("rag", 0), counts.get("function_call", 0), counts.get("react_route", 0), 1) * 2, rng)
    general_cases = generate_general_cases(counts.get("general", 0), rng)
    intent_cases = generate_intent_cases(counts.get("intent", 0), rng, rag_chunks)
    function_tool_cases, function_sc_cases = generate_function_cases(counts.get("function_call", 0), rng, rag_chunks)
    react_route_cases = generate_react_route_cases(counts.get("react_route", 0), rng, rag_chunks)
    memory_cases = generate_memory_cases(counts.get("memory", 0), rng)
    rag_cases = generate_rag_cases(counts.get("rag", 0), rng, rag_chunks)
    all_groups = {
        "eval_cases.jsonl": general_cases,
        "tool_call_cases.jsonl": intent_cases + function_tool_cases + react_route_cases,
        "sc_analysis_cases.jsonl": function_sc_cases,
        "memory_cases.jsonl": memory_cases,
        "literature_recall_cases.jsonl": rag_cases,
    }
    for rows in all_groups.values():
        for row in rows:
            if isinstance(row.get("metadata"), dict):
                row["metadata"]["generation_seed"] = seed
    for file_name, rows in all_groups.items():
        write_jsonl(dataset_dir / file_name, rows)
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "total_samples": sum(len(rows) for rows in all_groups.values()),
        "requested_distribution": REQUESTED_DATASET_DISTRIBUTION,
        "actual_distribution": counts,
        "schema_adapter": {
            "general": "conversation cases in eval_cases.jsonl",
            "intent": "tool_call cases with benchmark_category=intent",
            "function_call": "tool_call/sc_analysis cases with target function and direct target parameters",
            "react_route": "tool_call cases with expected_intent=mixed and multi-tool expectations",
            "memory": "memory_cases.jsonl using the existing MemoryManager fixture schema",
            "rag": "literature_recall_cases.jsonl using local_knowledge_index topics, gold chunks, docs, titles and keywords",
        },
        "files": {file_name: len(rows) for file_name, rows in all_groups.items()},
    }
    (dataset_dir / "manifest.json").write_text(json_dump(manifest, pretty=True) + "\n", encoding="utf-8")
    return manifest


def parse_concurrency_levels(raw: str) -> list[int]:
    levels: list[int] = []
    for part in str(raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value <= 0:
            raise ValueError(f"Concurrency level must be positive: {value}")
        if value not in levels:
            levels.append(value)
    return levels


def build_concurrency_sweep_cases(cases: list[dict[str, Any]], levels: list[int], timeout_s: int) -> list[dict[str, Any]]:
    if not levels:
        return []
    candidates = [
        case for case in cases
        if str(case.get("category") or "") == "tool_call"
        and str(case.get("expected_intent") or "") in {"chat", "rag", "web_search"}
        and "sc_analysis" not in set(case.get("expected_tools") or [])
    ]
    if not candidates:
        candidates = [case for case in cases if str(case.get("category") or "") in {"tool_call", "conversation"}]
    if not candidates:
        raise ValueError("Cannot build concurrency sweep: no reusable agent cases found.")
    sweep_cases: list[dict[str, Any]] = []
    for level in levels:
        requests = []
        for index in range(level):
            source = dict(candidates[index % len(candidates)])
            request = {
                "id": f"sweep_c{level}_{index + 1:04d}_{source.get('id')}",
                "query": source.get("query") or source.get("input") or ((source.get("turns") or [{}])[-1].get("query") if isinstance(source.get("turns"), list) else ""),
                "expected_intent": source.get("expected_intent"),
                "target_tools": target_tools_from_case(source),
                "expected_tools": target_tools_from_case(source),
                "expected_route": expected_route_from_case(source),
                "expected_params": source.get("expected_params") or {},
                "pass_criteria": source.get("pass_criteria") or {"intent_must_match": True, "target_tools_hit": True, "target_tools_exact_match": True, "route_tools_hit": True, "route_tools_exact_match": True},
                "workspace_settings": source.get("workspace_settings") or {},
                "timeout_s": timeout_s,
            }
            requests.append(request)
        sweep_cases.append({
            "id": f"test_concurrency_{level:04d}",
            "category": "concurrency",
            "benchmark_category": "performance",
            "query": f"concurrency sweep {level}",
            "input": f"concurrency sweep {level}",
            "requests": requests,
            "max_workers": level,
            "target_qps": 0.0,
            "shared_user": False,
            "require_unique_sessions": True,
            "timeout_s": timeout_s,
            "source_file": "generated_cli_concurrency_sweep",
            "metadata": {"benchmark_category": "performance", "concurrency": level, "generated_by": "--concurrency-sweep"},
        })
    return sweep_cases


def dependency_version(package_name: str) -> str:
    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        return "N/A"


def run_command_capture(command: list[str], *, cwd: Path | None = None, timeout_s: float = 5.0) -> str:
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd or PROJECT_ROOT),
            check=False,
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
    except Exception as exc:
        return f"N/A ({type(exc).__name__}: {exc})"
    output = (completed.stdout or completed.stderr or "").strip()
    if completed.returncode != 0:
        return f"N/A ({output[:240]})" if output else f"N/A (exit {completed.returncode})"
    return output or "N/A"


def read_gpu_snapshot() -> dict[str, Any]:
    query = "index,name,memory.used,memory.total,utilization.gpu"
    output = run_command_capture([
        "nvidia-smi",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits",
    ], timeout_s=5.0)
    if output.startswith("N/A"):
        return {"available": False, "reason": output, "gpus": []}
    gpus: list[dict[str, Any]] = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "memory_used_mb": float(parts[2]),
                "memory_total_mb": float(parts[3]),
                "utilization_gpu_percent": float(parts[4]),
            })
        except ValueError:
            continue
    return {"available": bool(gpus), "gpus": gpus, "raw": output}


def collect_environment_info(args: argparse.Namespace) -> dict[str, Any]:
    try:
        from backend.util import config as app_config
        model_name = str(app_config.llm.model or app_config.llm.get("QWEN_MODEL", ""))
        serving = {
            "base_url": str(app_config.llm.base_url or app_config.llm.get("QWEN_BASE_URL", "")),
            "tensor_parallel_size": app_config.vllm.tensor_parallel_size,
            "pipeline_parallel_size": app_config.vllm.pipeline_parallel_size,
            "data_parallel_size": app_config.vllm.data_parallel_size,
            "max_num_seqs": app_config.vllm.max_num_seqs,
            "max_num_batched_tokens": app_config.vllm.max_num_batched_tokens,
            "gpu_memory_utilization": app_config.vllm.gpu_memory_utilization,
        }
    except Exception as exc:
        model_name = "N/A"
        serving = {"error": f"{type(exc).__name__}: {exc}"}
    nvidia_smi_text = run_command_capture(["nvidia-smi"], timeout_s=5.0)
    cuda_version = nvidia_smi_text.split("CUDA Version:")[-1].split()[0] if "CUDA Version:" in nvidia_smi_text else "N/A"
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cuda_version": cuda_version,
        "gpu": read_gpu_snapshot(),
        "git_commit": run_command_capture(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, timeout_s=5.0),
        "dependencies": {
            "fastapi": dependency_version("fastapi"),
            "langchain": dependency_version("langchain"),
            "langgraph": dependency_version("langgraph"),
            "langchain-openai": dependency_version("langchain-openai"),
            "ragas": dependency_version("ragas"),
            "datasets": dependency_version("datasets"),
            "qdrant-client": dependency_version("qdrant-client"),
            "redis": dependency_version("redis"),
            "vllm": dependency_version("vllm"),
            "torch": dependency_version("torch"),
            "transformers": dependency_version("transformers"),
        },
        "model": model_name,
        "serving": serving,
        "benchmark_args": {
            "dataset_dir": str(getattr(args, "dataset_dir", "")),
            "num_samples": getattr(args, "num_samples", 0),
            "concurrency_sweep": getattr(args, "concurrency_sweep", ""),
            "timeout_s": getattr(args, "timeout", None),
            "mode": getattr(args, "mode", ""),
        },
    }


def socket_open(host: str, port: int, timeout: float = 0.5) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


def choose_mode(mode: str) -> str:
    if mode != "auto":
        return mode
    return "api" if socket_open("127.0.0.1", 8000) else "direct"


def parse_sse_stream(response: Any, started_at: float) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    event_name = ""
    data_lines: list[str] = []

    def flush_event() -> None:
        nonlocal event_name, data_lines
        if data_lines:
            payload = json.loads("\n".join(data_lines))
            events.append({"event": event_name, "data": payload, "received_ms": elapsed_ms(started_at)})
        event_name, data_lines = "", []

    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n") if isinstance(raw_line, bytes) else str(raw_line).rstrip("\r\n")
        if not line:
            flush_event()
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
    flush_event()
    return events


def event_name(event: dict[str, Any]) -> str:
    return str(event.get("event") or event.get("status") or "")


def event_payload(event: dict[str, Any]) -> dict[str, Any]:
    data = event.get("data")
    return dict(data) if isinstance(data, dict) else dict(event)


def event_delta_text(event: dict[str, Any]) -> str:
    payload = event_payload(event)
    return str(payload.get("delta") or "")


def event_received_ms(event: dict[str, Any]) -> float | None:
    value = event.get("received_ms")
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return float(value)
    return None


def estimate_token_count(text: str) -> int:
    if not text:
        return 0
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
    other_tokens = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_\u4e00-\u9fff]", text)
    return len(cjk_chars) + len(other_tokens)


def metric_distribution(values: list[float]) -> dict[str, float]:
    return {
        "avg": mean(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "max": max(values, default=0.0),
    }


def normalize_token_usage(token_usage: dict[str, Any] | None) -> dict[str, Any]:
    usage = dict(token_usage or {})
    normalized = {
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
        "cached_tokens": None,
        "reasoning_tokens": None,
        "available": bool(usage.get("available")),
    }
    for key in ("input_tokens", "output_tokens", "total_tokens", "cached_tokens", "reasoning_tokens"):
        value = usage.get(key)
        if value is None:
            continue
        try:
            normalized[key] = int(value)
            normalized["available"] = True
        except (TypeError, ValueError):
            pass
    if normalized["total_tokens"] is None and normalized["input_tokens"] is not None and normalized["output_tokens"] is not None:
        normalized["total_tokens"] = int(normalized["input_tokens"]) + int(normalized["output_tokens"])
    return normalized


def aggregate_trace_token_usage(llm_traces: list[Any]) -> dict[str, Any]:
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "available": False,
    }
    for trace in llm_traces:
        if not isinstance(trace, dict):
            continue
        usage = normalize_token_usage(trace.get("token_usage") if isinstance(trace.get("token_usage"), dict) else None)
        if not usage.get("available"):
            continue
        totals["available"] = True
        for key in ("input_tokens", "output_tokens", "total_tokens", "cached_tokens", "reasoning_tokens"):
            if usage.get(key) is not None:
                totals[key] += int(usage[key] or 0)
    return totals


def derive_performance_from_events(
    events: list[dict[str, Any]],
    total_elapsed_ms: float,
    answer_text: str = "",
    input_text: str = "",
    token_usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    answer_start_ms = next(
        (event_received_ms(event) for event in events if event_name(event) == "answer_start" and event_received_ms(event) is not None),
        None,
    )
    delta_events = [
        event for event in events
        if event_name(event) == "answer_delta" and event_delta_text(event) and event_received_ms(event) is not None
    ]
    first_token_ms = event_received_ms(delta_events[0]) if delta_events else None
    last_token_ms = event_received_ms(delta_events[-1]) if delta_events else None
    delta_text = "".join(event_delta_text(event) for event in delta_events)
    output_text = answer_text or delta_text
    output_tokens = estimate_token_count(output_text)
    input_tokens = estimate_token_count(input_text)
    output_chars = len(output_text)
    generation_span_ms = 0.0
    if first_token_ms is not None and last_token_ms is not None:
        generation_span_ms = max(0.0, last_token_ms - first_token_ms)
    normalized_usage = normalize_token_usage(token_usage)
    measured_output_tokens = int(normalized_usage.get("output_tokens") or 0) if normalized_usage.get("available") else output_tokens
    measured_total_tokens = (
        int(normalized_usage.get("total_tokens") or 0)
        if normalized_usage.get("available") and normalized_usage.get("total_tokens") is not None
        else input_tokens + output_tokens
    )
    return {
        "total_elapsed_ms": float(total_elapsed_ms),
        "event_count": len(events),
        "answer_start_ms": answer_start_ms,
        "time_to_first_token_ms": first_token_ms,
        "last_token_ms": last_token_ms,
        "generation_span_ms": generation_span_ms,
        "input_token_estimate": input_tokens,
        "output_char_count": output_chars,
        "output_token_estimate": output_tokens,
        "total_token_estimate": input_tokens + output_tokens,
        "input_tokens": normalized_usage.get("input_tokens"),
        "output_tokens": normalized_usage.get("output_tokens"),
        "total_tokens": normalized_usage.get("total_tokens"),
        "token_usage_available": bool(normalized_usage.get("available")),
        "token_usage": normalized_usage,
        "stream_output_tokens_per_second": measured_output_tokens / (generation_span_ms / 1000.0) if generation_span_ms else 0.0,
        "end_to_end_output_tokens_per_second": measured_output_tokens / (float(total_elapsed_ms) / 1000.0) if total_elapsed_ms else 0.0,
        "end_to_end_total_tokens_per_second": measured_total_tokens / (float(total_elapsed_ms) / 1000.0) if total_elapsed_ms else 0.0,
        "token_count_source": "model_usage" if normalized_usage.get("available") else ("estimated_from_answer_text" if answer_text else "estimated_from_stream_deltas"),
    }



def build_incomplete_api_trace(events: list[dict[str, Any]], case: dict[str, Any], reason: str) -> dict[str, Any]:
    answer_text = "".join(event_delta_text(event) for event in events if event_name(event) == "answer_delta")
    error_events = [
        {"event": event_name(event), "data": event_payload(event), "received_ms": event.get("received_ms")}
        for event in events
        if event_name(event).lower() in {"error", "exception", "timeout"}
    ]
    return {
        "intent": None,
        "tools_called": [],
        "tool_order": [],
        "action_inputs": {},
        "llm_call_count": 0,
        "token_usage": normalize_token_usage(None),
        "message_metrics": {},
        "rag": {"called": False, "action_input": {}, "retrieval_trace": {}, "eval_trace": {}, "final_context_chunks": []},
        "web_search": {"called": False, "action_input": {}, "meta": {}},
        "sc_analysis": {"called": False, "params": {}, "result": {}},
        "answer": answer_text,
        "api_incomplete": True,
        "api_incomplete_reason": reason,
        "api_event_names": [event_name(event) for event in events],
        "api_error_events": error_events,
        "query": str(case.get("query") or ""),
    }


def apply_trace_runtime_failures(evaluation: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    failures = list(evaluation.get("failures") or [])
    metrics = dict(evaluation.get("metrics") or {})
    if trace.get("api_incomplete"):
        reason = str(trace.get("api_incomplete_reason") or "API response did not contain a final event")
        failures.insert(0, f"agent_execution error: {reason}")
        metrics["api_incomplete"] = True
    evaluation["failures"] = failures
    evaluation["metrics"] = metrics
    evaluation["passed"] = bool(evaluation.get("passed")) and not failures
    return evaluation

def benchmark_workspace_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    return dict(settings or {})


def call_agent_api(case: dict[str, Any], user_id: str, session_id: str) -> dict[str, Any]:
    data = urllib.parse.urlencode({"user_id": user_id, "session_id": session_id, "text": case["query"]}).encode("utf-8")
    request = urllib.request.Request(
        "http://127.0.0.1:8000/api/agent/submit",
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    started_at = time.perf_counter()
    with LOCAL_HTTP_OPENER.open(request, timeout=int(case.get("timeout_s") or 1800)) as response:
        events = parse_sse_stream(response, started_at)
    total_elapsed = elapsed_ms(started_at)
    final_events = [event for event in events if event.get("event") == "final"]
    if not final_events:
        reason = f"API response for {case.get('id')} did not contain a final event"
        trace = build_incomplete_api_trace(events, case, reason)
        trace["events"] = events
        trace["performance"] = derive_performance_from_events(events, total_elapsed, str(trace.get("answer") or ""), str(case.get("query") or ""), trace.get("token_usage"))
        return {"mode": "api", "events": events, "final_payload": {}, "trace": trace}
    final_payload = final_events[-1]["data"]
    trace = build_trace_from_api(final_payload)
    trace["events"] = events
    trace["performance"] = derive_performance_from_events(events, total_elapsed, str(trace.get("answer") or ""), str(case.get("query") or ""), trace.get("token_usage"))
    return {"mode": "api", "events": events, "final_payload": final_payload, "trace": trace}


def set_agent_api_workspace_settings(user_id: str, settings: dict[str, Any]) -> None:
    if not settings:
        return
    data = json.dumps({"settings": settings}, ensure_ascii=False).encode("utf-8")
    quoted_user = urllib.parse.quote(user_id, safe="")
    request = urllib.request.Request(
        f"http://127.0.0.1:8000/api/users/{quoted_user}/workspace/settings",
        data=data,
        headers={"Content-Type": "application/json"},
        method="PUT",
    )
    with LOCAL_HTTP_OPENER.open(request, timeout=30) as response:
        response.read()


def call_agent_direct(case: dict[str, Any], user_id: str, session_id: str) -> dict[str, Any]:
    from backend.agent import stream_agent
    from backend.util import current_turn_llm_traces, current_turn_steps, current_turn_tool_results

    workspace_settings = benchmark_workspace_settings(case.get("workspace_settings"))
    events: list[dict[str, Any]] = []
    final_state: dict[str, Any] = {}
    started_at = time.perf_counter()

    def event_callback(event: dict[str, Any]) -> None:
        payload = dict(event)
        payload["received_ms"] = elapsed_ms(started_at)
        events.append(payload)

    for event in stream_agent(
        user_input=str(case["query"]),
        user_id=user_id,
        session_id=session_id,
        knowledge_base_path=str(case.get("knowledge_base_path") or DEFAULT_KNOWLEDGE_BASE_PATH),
        rag_index_dir=str(case.get("index_dir") or DEFAULT_RAG_INDEX_DIR),
        workspace_settings=workspace_settings,
        event_callback=event_callback,
    ):
        if isinstance(event, tuple) and len(event) == 2 and event[0] == "final_state":
            final_state = dict(event[1] or {})
    tool_results = current_turn_tool_results(final_state)
    steps = current_turn_steps(final_state)
    if not tool_results and isinstance(final_state.get("tool_results"), dict):
        tool_results = dict(final_state["tool_results"])
    if not steps:
        steps = list(final_state.get("steps") or [])
    trace = build_trace_from_state(final_state, tool_results, steps, len(current_turn_llm_traces(final_state)))
    trace["events"] = events
    trace["performance"] = derive_performance_from_events(events, elapsed_ms(started_at), str(trace.get("answer") or ""), str(case.get("query") or ""), trace.get("token_usage"))
    return {"mode": "direct", "events": events, "final_state": final_state, "trace": trace}


def build_trace_from_api(payload: dict[str, Any]) -> dict[str, Any]:
    agent = payload.get("agent") if isinstance(payload.get("agent"), dict) else {}
    decision = agent.get("decision") if isinstance(agent.get("decision"), dict) else {}
    state = agent.get("state") if isinstance(agent.get("state"), dict) else {}
    tool_result = payload.get("tool_result") if isinstance(payload.get("tool_result"), dict) else {}
    steps = list(state.get("steps") or [])
    meta = tool_result.get("meta") if isinstance(tool_result.get("meta"), dict) else {}
    rag_trace = dict(meta.get("rag_retrieval_trace") or tool_result.get("retrieval_trace") or {})
    web_meta = dict(meta.get("web_search_meta") or {})
    sc_meta = dict(meta.get("sc_analysis_meta") or {})
    tools_called = tools_from_steps(steps)
    llm_traces = list(decision.get("llm_traces") or state.get("llm_traces") or [])
    action_inputs = extract_tool_action_inputs(llm_traces)
    message_metrics = agent.get("message_metrics") if isinstance(agent.get("message_metrics"), dict) else {}
    if not message_metrics and isinstance(state.get("message_metrics"), dict):
        message_metrics = dict(state.get("message_metrics") or {})
    token_usage = normalize_token_usage(message_metrics.get("token_usage") if isinstance(message_metrics, dict) else None)
    if not token_usage.get("available"):
        token_usage = aggregate_trace_token_usage(llm_traces)
    if str(tool_result.get("answer") or "").strip() and FINAL_TOOL not in tools_called:
        tools_called = [*tools_called, FINAL_TOOL]
    return {
        "intent": state.get("intent") or state.get("intent_type") or decision.get("internal_intent") or decision.get("intent_type") or decision.get("intent"),
        "tools_called": tools_called,
        "tool_order": tools_called,
        "action_inputs": action_inputs,
        "llm_call_count": int(tool_result.get("metrics", {}).get("llm_call_count") or message_metrics.get("llm_call_count") or decision.get("llm_call_count") or 0),
        "token_usage": token_usage,
        "message_metrics": message_metrics,
        "rag": {"called": bool(rag_trace or "rag" in tools_called), "action_input": dict(action_inputs.get("rag") or {}), "retrieval_trace": rag_trace, "eval_trace": tool_result.get("eval_trace") or {}, "final_context_chunks": list(tool_result.get("chunks") or [])},
        "web_search": {"called": bool(web_meta or "web_search" in tools_called), "action_input": dict(action_inputs.get("web_search") or {}), "meta": web_meta},
        "sc_analysis": {"called": bool(sc_meta or "sc_analysis" in tools_called), "params": dict(tool_result.get("analysis_params") or {}), "result": dict(tool_result.get("analysis_result") or {})},
        "answer": str(tool_result.get("answer") or ""),
    }


def build_trace_from_state(state: dict[str, Any], tool_results: dict[str, Any], steps: list[str], llm_call_count: int) -> dict[str, Any]:
    rag_result = tool_results.get("rag") if isinstance(tool_results.get("rag"), dict) else {}
    web_result = tool_results.get("web_search") if isinstance(tool_results.get("web_search"), dict) else {}
    sc_result = tool_results.get("sc_analysis") if isinstance(tool_results.get("sc_analysis"), dict) else {}
    rag_meta = rag_result.get("meta") if isinstance(rag_result.get("meta"), dict) else {}
    web_meta = web_result.get("meta") if isinstance(web_result.get("meta"), dict) else {}
    sc_meta = sc_result.get("meta") if isinstance(sc_result.get("meta"), dict) else {}
    llm_traces = list(state.get("llm_traces") or [])
    action_inputs = extract_tool_action_inputs(llm_traces)
    token_usage = aggregate_trace_token_usage(llm_traces)
    tools_called = tools_from_steps(steps)
    tool_order = tools_from_steps(steps, keep_repeats=True)
    if str(state.get("final_answer") or "").strip() and FINAL_TOOL not in tools_called:
        tools_called.append(FINAL_TOOL)
        tool_order.append(FINAL_TOOL)
    return {
        "intent": state.get("intent_type") or state.get("intent"),
        "tools_called": tools_called,
        "tool_order": tool_order,
        "action_inputs": action_inputs,
        "llm_call_count": llm_call_count,
        "token_usage": token_usage,
        "rag": {
            "called": bool(rag_result),
            "action_input": dict(action_inputs.get("rag") or {}),
            "retrieval_trace": dict(rag_meta.get("retrieval_trace") or rag_result.get("retrieval_trace") or {}),
            "eval_trace": dict(rag_meta.get("eval_trace") or rag_result.get("eval_trace") or {}),
            "final_context_chunks": list(rag_result.get("chunks") or []),
        },
        "web_search": {"called": bool(web_result), "action_input": dict(action_inputs.get("web_search") or {}), "meta": dict(web_meta), "result": dict(web_result)},
        "sc_analysis": {
            "called": bool(sc_result),
            "params": dict(sc_result.get("analysis_params") or {}),
            "result": dict(sc_result.get("analysis_result") or {}),
            "meta": dict(sc_meta),
            "pdf_report": sc_result.get("pdf_report"),
            "artifacts": list(sc_result.get("artifacts") or []),
        },
        "answer": str(state.get("final_answer") or ""),
    }


def extract_tool_action_inputs(llm_traces: list[Any]) -> dict[str, dict[str, Any]]:
    action_inputs: dict[str, dict[str, Any]] = {}
    for item in llm_traces:
        if not isinstance(item, dict):
            continue
        response = item.get("response") if isinstance(item.get("response"), dict) else {}
        tool_calls = []
        if isinstance(item.get("tool_calls"), list):
            tool_calls.extend(item.get("tool_calls") or [])
        if isinstance(response.get("tool_calls"), list):
            tool_calls.extend(response.get("tool_calls") or [])
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            name = str(call.get("name") or call.get("tool_name") or "").strip()
            arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            if not arguments and isinstance(call.get("action_input"), dict):
                arguments = call.get("action_input")
            tool = TOOL_ALIASES.get(name, name)
            if tool and arguments and tool not in action_inputs:
                action_inputs[tool] = dict(arguments)
        node = str(item.get("parsed_node") or item.get("action") or "")
        tool = TOOL_NODE_MAP.get(node)
        action_input = item.get("action_input") if isinstance(item.get("action_input"), dict) else {}
        if tool and action_input and tool not in action_inputs:
            action_inputs[tool] = dict(action_input)
    return action_inputs


def tools_from_steps(steps: list[Any], keep_repeats: bool = False) -> list[str]:
    tools: list[str] = []
    for step in steps:
        tool = TOOL_NODE_MAP.get(str(step))
        if tool and (keep_repeats or tool not in tools):
            tools.append(tool)
    return tools


def rag_pipeline_actual(trace: dict[str, Any]) -> dict[str, bool]:
    rag = trace.get("rag") if isinstance(trace.get("rag"), dict) else {}
    raw = rag.get("retrieval_trace") if isinstance(rag.get("retrieval_trace"), dict) else {}
    eval_trace = rag.get("eval_trace") if isinstance(rag.get("eval_trace"), dict) else {}
    return {
        "bm25": bool(raw.get("bm25_executed") or eval_trace.get("bm25", {}).get("called")),
        "vector": bool(raw.get("vector_executed") or eval_trace.get("vector", {}).get("called")),
        "rrf": bool(raw.get("rrf_executed") or eval_trace.get("rrf", {}).get("called")),
        "bge_reranker": bool(raw.get("reranker_executed") or eval_trace.get("reranker", {}).get("called")),
    }


def derive_analysis_type(params: dict[str, Any]) -> str:
    if params.get("deep_analysis"):
        return "deep_analysis"
    if params.get("need_gene_corr") or params.get("gene_list") or params.get("target_genes"):
        return "gene_correlation"
    if params.get("need_batch_correction"):
        return "batch_correction"
    return "basic_sc_analysis"


def path_matches(expected: str, actual: str) -> bool:
    if not expected:
        return True
    if not actual:
        return False
    expected_raw = Path(expected).expanduser()
    if expected_raw.is_absolute():
        expected_candidates = [expected_raw.resolve()]
    else:
        expected_candidates = [(PROJECT_ROOT / expected_raw).resolve(), (PROJECT_ROOT.parent / expected_raw).resolve()]
    actual_path = Path(actual).expanduser().resolve()
    return any(
        actual_path == expected_path
        or actual_path.name == expected_path.name
        or str(actual_path).endswith(str(expected_path))
        for expected_path in expected_candidates
    )


def _text_contains_all(text: str, expected_parts: Any) -> tuple[bool, list[str]]:
    parts = [str(item) for item in expected_parts] if isinstance(expected_parts, list) else [str(expected_parts)]
    normalized = str(text or "").casefold()
    missing = [part for part in parts if part and part.casefold() not in normalized]
    return not missing, missing


def compare_action_input_params(tool_name: str, expected: dict[str, Any], trace: dict[str, Any]) -> tuple[bool, dict[str, Any], list[str]]:
    tool_trace = trace.get(tool_name) if isinstance(trace.get(tool_name), dict) else {}
    action_input = dict(tool_trace.get("action_input") or trace.get("action_inputs", {}).get(tool_name) or {})
    query = str(action_input.get("query") or "")
    queries = [str(item) for item in action_input.get("queries") or []]
    searchable = "\n".join([query, *queries])
    failures: list[str] = []
    if "query_contains" in expected:
        ok, missing = _text_contains_all(searchable, expected["query_contains"])
        if not ok:
            failures.append(f"{tool_name}.query missing required text: {missing}")
    if "query_any_contains" in expected:
        choices = [str(item) for item in expected["query_any_contains"]]
        if choices and not any(choice.casefold() in searchable.casefold() for choice in choices):
            failures.append(f"{tool_name}.query missing any accepted text: {choices}")
    if "min_query_count" in expected and len([item for item in [query, *queries] if item.strip()]) < int(expected["min_query_count"]):
        failures.append(f"{tool_name}.query count below {expected['min_query_count']}")
    return not failures, action_input, failures



def _tool_from_function_name(function_name: str, target_tool: str = "") -> str:
    # 将目标函数名映射到 benchmark trace 中的工具键。
    normalized = TOOL_ALIASES.get(str(target_tool or "").strip(), str(target_tool or "").strip())
    if normalized and normalized != "multi_tool":
        return normalized
    return {
        "local_knowledge_base": "rag",
        "web_search": "web_search",
        "search_web": "web_search",
        "single_cell_analysis": "sc_analysis",
        "direct_llm": FINAL_TOOL,
    }.get(str(function_name or "").strip(), str(function_name or "").strip())


def _actual_params_for_tool(tool_name: str, trace: dict[str, Any]) -> dict[str, Any]:
    # 取出某个工具真实 action input；单细胞补充工具执行后的规范化参数。
    action_inputs = trace.get("action_inputs") if isinstance(trace.get("action_inputs"), dict) else {}
    if tool_name in {"rag", "web_search"}:
        tool_trace = trace.get(tool_name) if isinstance(trace.get(tool_name), dict) else {}
        return dict(tool_trace.get("action_input") or action_inputs.get(tool_name) or {})
    if tool_name == "sc_analysis":
        sc = trace.get("sc_analysis") if isinstance(trace.get("sc_analysis"), dict) else {}
        params = dict(sc.get("params") or {})
        params.update(dict(action_inputs.get("sc_analysis") or {}))
        result = dict(sc.get("result") or {})
        if "target_genes_for_corr" in result and "gene_list" not in params:
            params["gene_list"] = result["target_genes_for_corr"]
        meta = sc.get("meta") if isinstance(sc.get("meta"), dict) else {}
        if "input_h5ad" in meta and "h5ad_path" not in params:
            params["h5ad_path"] = meta["input_h5ad"]
        return params
    return dict(action_inputs.get(tool_name) or {})


def _compare_param_value(key: str, expected: Any, actual: Any) -> tuple[bool, str]:
    if key in {"h5ad_path", "input_file"}:
        return path_matches(str(expected), str(actual or "")), f"{key} mismatch"
    if isinstance(expected, bool):
        return bool(actual) == expected, f"{key} mismatch: expected {expected}, got {actual}"
    if isinstance(expected, numbers.Real) and not isinstance(expected, bool):
        try:
            return abs(float(actual) - float(expected)) <= 1e-6, f"{key} mismatch: expected {expected}, got {actual}"
        except (TypeError, ValueError):
            return False, f"{key} mismatch: expected {expected}, got {actual}"
    if isinstance(expected, list):
        actual_items = actual if isinstance(actual, list) else [actual]
        actual_text = "\n".join(str(item) for item in actual_items).casefold()
        missing = [item for item in expected if str(item).casefold() not in actual_text]
        return not missing, f"{key} missing values: {missing}"
    if isinstance(expected, str):
        expected_text = expected.strip().casefold()
        actual_text = str(actual or "").strip().casefold()
        if not expected_text:
            return True, ""
        if key in {"query", "analysis_request"}:
            return expected_text in actual_text or actual_text in expected_text, f"{key} mismatch: expected contains {expected!r}, got {actual!r}"
        return actual_text == expected_text, f"{key} mismatch: expected {expected!r}, got {actual!r}"
    return actual == expected, f"{key} mismatch: expected {expected!r}, got {actual!r}"


def _compare_expected_param_map(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    aliases = {"input_file": "h5ad_path", "target_genes": "gene_list"}
    for key, expected_value in expected.items():
        actual_key = aliases.get(key, key)
        ok, message = _compare_param_value(key, expected_value, actual.get(actual_key))
        if not ok:
            failures.append(message)
    return failures


def compare_params(expected: dict[str, Any], trace: dict[str, Any], *, target_tool: str = "", expected_function: str = "") -> tuple[bool, dict[str, Any], list[str]]:
    if not expected:
        return True, {}, []
    actual: dict[str, Any] = {}
    failures: list[str] = []
    nested_tools = {tool for tool in ("rag", "web_search", "sc_analysis") if isinstance(expected.get(tool), dict)}
    if nested_tools:
        for tool in ("rag", "web_search"):
            if tool in nested_tools:
                ok, tool_actual, tool_failures = compare_action_input_params(tool, dict(expected[tool]), trace)
                actual[tool] = tool_actual
                if not ok:
                    failures.extend(tool_failures)
        if "sc_analysis" in nested_tools:
            sc_actual = _actual_params_for_tool("sc_analysis", trace)
            actual["sc_analysis"] = sc_actual
            failures.extend(_compare_expected_param_map(dict(expected["sc_analysis"]), sc_actual))
        return not failures, actual, failures

    tool_name = _tool_from_function_name(expected_function, target_tool)
    tool_actual = _actual_params_for_tool(tool_name, trace)
    actual[tool_name] = tool_actual
    failures.extend(_compare_expected_param_map(expected, tool_actual))
    return not failures, actual, failures

def evaluate_answer_constraints(case: dict[str, Any], trace: dict[str, Any]) -> tuple[bool, list[str]]:
    answer = str(trace.get("answer") or "")
    normalized = answer.casefold()
    failures: list[str] = []
    for expected in case.get("answer_must_include") or []:
        if str(expected).casefold() not in normalized:
            failures.append(f"answer missing required text: {expected}")
    for forbidden in case.get("answer_must_not_include") or []:
        if str(forbidden).casefold() in normalized:
            failures.append(f"answer contains forbidden text: {forbidden}")
    any_group = [str(item) for item in case.get("answer_any_include") or []]
    if any_group and not any(item.casefold() in normalized for item in any_group):
        failures.append(f"answer missing any accepted text: {any_group}")
    return not failures, failures


def evaluate_tool_case(case: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    target_tools = set(target_tools_from_case(case))
    expected_route = set(expected_route_from_case(case))
    actual_tools = set(normalize_target_tools(trace.get("tools_called") or [], include_final=False))
    actual_route = list(normalize_target_tools(trace.get("tool_order") or trace.get("tools_called") or [], include_final=False))
    actual_route_set = set(actual_route)
    criteria = dict(case.get("pass_criteria") or {})
    failures: list[str] = []
    intent_ok = not criteria.get("intent_must_match", True) or trace.get("intent") == case.get("expected_intent")
    if not intent_ok:
        failures.append(f"意图不匹配: expected {case.get('expected_intent')}, got {trace.get('intent')}")
    target_hit_ok = target_tools.issubset(actual_tools)
    if criteria.get("target_tools_hit", True) and not target_hit_ok:
        failures.append(f"缺少目标工具: {sorted(target_tools - actual_tools)}")
    exact_match_ok = actual_tools == target_tools
    if criteria.get("target_tools_exact_match", True) and not exact_match_ok:
        extra_tools = sorted(actual_tools - target_tools)
        missing_tools = sorted(target_tools - actual_tools)
        failures.append(f"目标工具不精确: missing={missing_tools}, extra={extra_tools}")
    route_hit_ok = expected_route.issubset(actual_route_set)
    if criteria.get("route_tools_hit", True) and not route_hit_ok:
        failures.append(f"缺少目标路径工具: {sorted(expected_route - actual_route_set)}")
    route_exact_match_ok = actual_route_set == expected_route
    if criteria.get("route_tools_exact_match", True) and not route_exact_match_ok:
        failures.append(f"目标路径工具不精确: expected={sorted(expected_route)}, actual={sorted(actual_route_set)}")
    pipeline_expected = dict(case.get("expected_rag_pipeline") or case.get("must_use_rag_pipeline") or {})
    pipeline_actual = rag_pipeline_actual(trace)
    pipeline_ok = True
    if pipeline_expected:
        for key, expected in pipeline_expected.items():
            if bool(pipeline_actual.get(key)) != bool(expected):
                pipeline_ok = False
                failures.append(f"RAG pipeline 不匹配: {key} expected {expected}, got {pipeline_actual.get(key)}")
    params_ok, actual_params, param_failures = compare_params(dict(case.get("expected_params") or {}), trace, target_tool=str(case.get("target_tool") or ""), expected_function=str(case.get("expected_function") or ""))
    failures.extend(param_failures)
    if criteria.get("web_called_after_low_confidence"):
        web_meta = trace.get("web_search", {}).get("meta", {}) if isinstance(trace.get("web_search"), dict) else {}
        if not bool(web_meta.get("triggered_after_low_confidence_rag")) and "web_search" in actual_tools:
            failures.append("web_search was not marked as triggered_after_low_confidence_rag")
    llm_ok = int(trace.get("llm_call_count") or 0) <= int(case.get("max_llm_calls") or 8)
    if not llm_ok:
        failures.append(f"llm_call_count exceeded limit: {trace.get('llm_call_count')}")
    answer_ok, answer_failures = evaluate_answer_constraints(case, trace)
    failures.extend(answer_failures)
    return {
        "passed": not failures,
        "failures": failures,
        "metrics": {
            "intent_ok": intent_ok,
            "target_tools_hit_ok": target_hit_ok,
            "target_tools_exact_match_ok": exact_match_ok,
            "route_tools_hit_ok": route_hit_ok,
            "route_tools_exact_match_ok": route_exact_match_ok,
            "tool_exact_match_ok": exact_match_ok,
            "tool_recall_ok": target_hit_ok,
            "tool_precision_ok": not bool(actual_tools - target_tools),
            "rag_pipeline_ok": pipeline_ok if pipeline_expected else None,
            "parameter_ok": params_ok if case.get("expected_params") else None,
            "call_order_ok": None,
            "llm_call_count_ok": llm_ok,
            "answer_constraints_ok": answer_ok if any(case.get(key) for key in ("answer_must_include", "answer_must_not_include", "answer_any_include")) else None,
        },
        "expected": {"tools": sorted(target_tools), "route": sorted(expected_route), "params": case.get("expected_params") or {}, "rag_pipeline": pipeline_expected},
        "actual": {"tools": sorted(actual_tools), "route": sorted(actual_route_set), "params": actual_params, "rag_pipeline": pipeline_actual, "tool_order": actual_route},
    }


def run_literature_case(case: dict[str, Any]) -> dict[str, Any]:
    from backend.tools.RAG import run_rag

    started_at = time.perf_counter()
    result = run_rag(
        query=str(case["query"]),
        knowledge_base_path=str(case.get("knowledge_base_path") or DEFAULT_KNOWLEDGE_BASE_PATH),
        index_dir=str(case.get("index_dir") or DEFAULT_RAG_INDEX_DIR),
        multi_query_count=case.get("multi_query_count") or 1,
    )
    total_elapsed = elapsed_ms(started_at)
    eval_trace = dict(result.get("eval_trace") or result.get("meta", {}).get("eval_trace") or {})
    rag_trace = dict(result.get("retrieval_trace") or result.get("meta", {}).get("retrieval_trace") or {})
    trace = {
        "intent": "professional_qa",
        "tools_called": ["rag"],
        "tool_order": ["rag"],
        "llm_call_count": 0,
        "rag": {
            "called": True,
            "retrieval_trace": rag_trace,
            "eval_trace": eval_trace,
            "final_context_chunks": list(eval_trace.get("final_context_chunks") or result.get("chunks") or []),
        },
        "web_search": {"called": False},
        "sc_analysis": {"called": False, "params": {}},
        "answer": str(result.get("answer") or ""),
        "performance": derive_performance_from_events([], total_elapsed, str(result.get("answer") or ""), str(case.get("query") or "")),
    }
    evaluation = evaluate_literature_case(case, trace)
    ragas_mode = str(case.get("ragas_mode") or "").strip().lower()
    if ragas_mode:
        evaluation["ragas"] = evaluate_literature_case_with_ragas(case, trace)
        evaluation["metrics"]["ragas"] = evaluation["ragas"]
        if ragas_mode == "required" and evaluation["ragas"].get("status") != "ok":
            evaluation["failures"].append(f"ragas {evaluation['ragas'].get('status')}: {evaluation['ragas'].get('reason', '')}")
            evaluation["passed"] = False
    return {"trace": trace, "evaluation": evaluation}


def chunk_text(item: dict[str, Any]) -> str:
    return str(item.get("text") or item.get("content") or item.get("chunk_text") or "").strip()


def build_ragas_reference(case: dict[str, Any]) -> str:
    if case.get("reference"):
        return str(case["reference"]).strip()
    index_dir = Path(str(case.get("index_dir") or DEFAULT_RAG_INDEX_DIR)).expanduser().resolve()
    chunks_path = index_dir / "chunks.jsonl"
    gold_chunks = {str(item) for item in case.get("gold_chunk_ids") or []}
    gold_docs = {str(item) for item in case.get("gold_doc_ids") or []}
    selected: list[str] = []
    for item in read_jsonl(chunks_path):
        if str(item.get("chunk_id")) in gold_chunks or str(item.get("doc_id")) in gold_docs:
            text = chunk_text(item)
            if text:
                selected.append(text)
    if selected:
        return "\n\n".join(selected[:3])
    labels = list(case.get("gold_titles") or []) + list(case.get("gold_keywords") or []) + list(case.get("gold_text_patterns") or [])
    return "\n".join(str(item) for item in labels if str(item).strip())


def ragas_judge_components() -> tuple[Any, Any, dict[str, Any]]:
    from langchain_openai import ChatOpenAI
    from langchain_community.embeddings.huggingface import HuggingFaceBgeEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from backend.tools.LLM import get_llm_config

    llm_config = get_llm_config("final")
    model = os.getenv("RAGAS_JUDGE_MODEL") or llm_config.model
    base_url = os.getenv("RAGAS_JUDGE_BASE_URL") or llm_config.base_url
    api_key = os.getenv("RAGAS_JUDGE_API_KEY") or llm_config.api_key
    embedding_model = os.getenv("RAGAS_EMBEDDING_MODEL") or str(PROJECT_ROOT / "models" / "bge-m3")
    embedding_device = os.getenv("RAGAS_EMBEDDING_DEVICE") or "cpu"
    judge_max_tokens = int(os.getenv("RAGAS_JUDGE_MAX_TOKENS") or os.getenv("RAGAS_JUDGE_MAX_NEW_TOKENS") or 4096)
    llm = ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=0,
        max_tokens=judge_max_tokens,
        timeout=float(os.getenv("RAGAS_JUDGE_TIMEOUT") or 120),
        max_retries=int(os.getenv("RAGAS_JUDGE_MAX_RETRIES") or 1),
    )
    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceBgeEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": embedding_device},
            encode_kwargs={"normalize_embeddings": True, "batch_size": int(os.getenv("RAGAS_EMBEDDING_BATCH_SIZE") or 16)},
            query_instruction="为这个句子生成表示以用于检索相关文章：",
            embed_instruction="为这个文档生成表示以用于检索：",
        )
    )
    metadata = {
        "model": model,
        "base_url": base_url,
        "embedding_model": embedding_model,
        "embedding_device": embedding_device,
        "max_tokens": judge_max_tokens,
    }
    return llm, embeddings, metadata


def evaluate_literature_case_with_ragas(case: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import NonLLMContextPrecisionWithReference, NonLLMContextRecall, RougeScore
    except ImportError as exc:
        return {"status": "skipped", "reason": f"missing dependency: {exc.name or exc}"}

    rag = trace.get("rag") if isinstance(trace.get("rag"), dict) else {}
    final_chunks = list(rag.get("eval_trace", {}).get("final_context_chunks") or rag.get("final_context_chunks") or [])
    contexts = [text for text in (chunk_text(item) for item in final_chunks) if text]
    reference = build_ragas_reference(case)
    answer = str(trace.get("answer") or "").strip()
    if not contexts or not reference or not answer:
        return {
            "status": "skipped",
            "reason": "missing contexts, reference, or answer",
            "context_count": len(contexts),
            "has_reference": bool(reference),
            "has_answer": bool(answer),
        }

    dataset = Dataset.from_list([{
        "user_input": str(case["query"]),
        "response": answer,
        "retrieved_contexts": contexts,
        "reference": reference,
        "reference_contexts": [reference],
    }])
    metrics = [
        NonLLMContextPrecisionWithReference(),
        NonLLMContextRecall(),
        RougeScore(),
    ]
    try:
        result = evaluate(dataset=dataset, metrics=metrics, raise_exceptions=False, show_progress=False)
    except Exception as exc:
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}", "context_count": len(contexts), "reference_chars": len(reference)}
    row = result.to_pandas().iloc[0].to_dict()
    scores = {
        key: float(value)
        for key, value in row.items()
        if isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(float(value))
    }
    metric_names = [getattr(metric, "name", metric.__class__.__name__) for metric in metrics]
    judge_mode = str(case.get("ragas_judge_mode") or "off").strip().lower()
    judge = {"status": "off"}
    if judge_mode != "off":
        try:
            from ragas.metrics import ContextRelevance, Faithfulness, ResponseRelevancy

            llm, embeddings, judge_metadata = ragas_judge_components()
            judge_metrics = [
                Faithfulness(),
                ContextRelevance(),
                ResponseRelevancy(),
            ]
            judge_result = evaluate(
                dataset=dataset,
                metrics=judge_metrics,
                llm=llm,
                embeddings=embeddings,
                raise_exceptions=False,
                show_progress=False,
            )
        except Exception as exc:
            judge = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            if judge_mode == "required":
                return {
                    "status": "error",
                    "reason": judge["reason"],
                    "scores": scores,
                    "metrics": metric_names,
                    "judge": judge,
                    "context_count": len(contexts),
                    "reference_chars": len(reference),
                }
        else:
            judge_row = judge_result.to_pandas().iloc[0].to_dict()
            judge_scores = {
                key: float(value)
                for key, value in judge_row.items()
                if isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(float(value))
            }
            scores.update(judge_scores)
            judge_metric_names = [getattr(metric, "name", metric.__class__.__name__) for metric in judge_metrics]
            metric_names.extend(judge_metric_names)
            judge = {"status": "ok", "metrics": judge_metric_names, **judge_metadata}
    return {
        "status": "ok",
        "scores": scores,
        "metrics": metric_names,
        "judge": judge,
        "context_count": len(contexts),
        "reference_chars": len(reference),
    }


def result_matches_gold(item: dict[str, Any], case: dict[str, Any]) -> tuple[bool, list[str]]:
    text = " ".join(str(item.get(key) or "") for key in ("chunk_id", "doc_id", "title", "source_path", "text")).lower()
    reasons: list[str] = []
    for chunk_id in case.get("gold_chunk_ids") or []:
        if str(item.get("chunk_id")) == str(chunk_id):
            reasons.append(f"chunk:{chunk_id}")
    for doc_id in case.get("gold_doc_ids") or []:
        if str(item.get("doc_id")) == str(doc_id):
            reasons.append(f"doc:{doc_id}")
    for title in case.get("gold_titles") or []:
        if str(title).lower() in text:
            reasons.append(f"title:{title}")
    for keyword in case.get("gold_keywords") or []:
        if str(keyword).lower() in text:
            reasons.append(f"keyword:{keyword}")
    for pattern in case.get("gold_text_patterns") or []:
        if re.search(str(pattern), text, flags=re.IGNORECASE):
            reasons.append(f"pattern:{pattern}")
    return bool(reasons), reasons


def relevance_vector(results: list[dict[str, Any]], case: dict[str, Any]) -> list[int]:
    return [1 if result_matches_gold(item, case)[0] else 0 for item in results]


def dcg(relevances: list[int], k: int) -> float:
    return sum(rel / math.log2(rank + 1) for rank, rel in enumerate(relevances[:k], start=1))


def evaluate_literature_case(case: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    rag = trace.get("rag") if isinstance(trace.get("rag"), dict) else {}
    eval_trace = rag.get("eval_trace") if isinstance(rag.get("eval_trace"), dict) else {}
    final_chunks = list(eval_trace.get("final_context_chunks") or rag.get("final_context_chunks") or [])
    relevances = relevance_vector(final_chunks, case)
    first_hit = next((idx for idx, rel in enumerate(relevances, start=1) if rel), None)
    ideal = sorted(relevances, reverse=True)
    metrics = {
        "recall@1": 1.0 if any(relevances[:1]) else 0.0,
        "recall@3": 1.0 if any(relevances[:3]) else 0.0,
        "recall@5": 1.0 if any(relevances[:5]) else 0.0,
        "recall@10": 1.0 if any(relevances[:10]) else 0.0,
        "mrr": 1.0 / first_hit if first_hit else 0.0,
        "ndcg@5": dcg(relevances, 5) / max(dcg(ideal, 5), 1e-12),
        "ndcg@10": dcg(relevances, 10) / max(dcg(ideal, 10), 1e-12),
        "source_hit": 1.0 if any(relevances) else 0.0,
    }
    pipeline_expected = dict(case.get("must_use_rag_pipeline") or {})
    pipeline_actual = rag_pipeline_actual(trace)
    failures: list[str] = []
    for key, expected in pipeline_expected.items():
        if bool(pipeline_actual.get(key)) != bool(expected):
            failures.append(f"pipeline mismatch: {key}")
    if not any(relevances):
        failures.append("no final top chunk matched gold labels")
    expected_confidence = str(case.get("expected_rag_confidence") or "").lower()
    confidence_result = str(rag.get("retrieval_trace", {}).get("confidence_result") or "").lower()
    if expected_confidence == "high" and confidence_result not in {"sufficient", "high"}:
        failures.append(f"confidence mismatch: expected high/sufficient, got {confidence_result}")
    if expected_confidence == "low" and confidence_result not in {"insufficient", "low"}:
        failures.append(f"confidence mismatch: expected low/insufficient, got {confidence_result}")
    hit_details = []
    for rank, item in enumerate(final_chunks, start=1):
        matched, reasons = result_matches_gold(item, case)
        if matched:
            hit_details.append({"rank": rank, "chunk_id": item.get("chunk_id"), "doc_id": item.get("doc_id"), "title": item.get("title"), "reasons": reasons})
    return {
        "passed": not failures,
        "failures": failures,
        "metrics": metrics,
        "expected": {
            "gold_doc_ids": case.get("gold_doc_ids") or [],
            "gold_chunk_ids": case.get("gold_chunk_ids") or [],
            "gold_titles": case.get("gold_titles") or [],
            "gold_keywords": case.get("gold_keywords") or [],
            "rag_pipeline": pipeline_expected,
        },
        "actual": {
            "rag_pipeline": pipeline_actual,
            "hit_details": hit_details,
            "top_chunks": [{"rank": idx, "chunk_id": item.get("chunk_id"), "doc_id": item.get("doc_id"), "title": item.get("title")} for idx, item in enumerate(final_chunks[:10], start=1)],
        },
    }



def memory_qdrant_points(manager: Any, user_id: str, session_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
    from qdrant_client import models
    from backend.util import safe_id

    must_conditions = [
        models.FieldCondition(
            key="user_id",
            match=models.MatchValue(value=safe_id(user_id, "anonymous")),
        )
    ]
    if session_id is not None:
        must_conditions.append(
            models.FieldCondition(
                key="session_id",
                match=models.MatchValue(value=safe_id(session_id, "manual")),
            )
        )
    points, _next_page = manager.long_term.client.scroll(
        collection_name=manager.long_term.collection_name,
        scroll_filter=models.Filter(must=must_conditions),
        limit=int(limit),
        with_payload=True,
        with_vectors=True,
    )
    rows: list[dict[str, Any]] = []
    for point in points:
        payload = dict(point.payload)
        vector = point.vector
        vector_present = bool(vector)
        if isinstance(vector, dict):
            vector_present = any(bool(value) for value in vector.values())
        rows.append({
            "memory_id": str(point.id),
            "payload": payload,
            "summary": str(payload.get("summary") or payload.get("content") or ""),
            "vector_present": vector_present,
        })
    return rows


def memory_qdrant_query(manager: Any, user_id: str, query: str, top_k: int) -> list[dict[str, Any]]:
    from qdrant_client import models
    from backend.util import safe_id

    response = manager.long_term.client.query_points(
        collection_name=manager.long_term.collection_name,
        query=[float(value) for value in manager.long_term.embed([query or "memory"])[0]],
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="user_id",
                    match=models.MatchValue(value=safe_id(user_id, "anonymous")),
                )
            ]
        ),
        limit=int(top_k),
        with_payload=True,
    )
    hits: list[dict[str, Any]] = []
    for point in response.points:
        payload = dict(point.payload)
        hits.append({
            "memory_id": str(point.id),
            "score": float(point.score),
            "payload": payload,
            "summary": str(payload.get("summary") or payload.get("content") or ""),
        })
    return hits


def memory_text_contains(text: str, expected_items: list[str]) -> bool:
    normalized = " ".join(str(text or "").split()).lower()
    checks: list[str] = []
    for item in expected_items:
        candidate = " ".join(str(item or "").split()).lower()
        if candidate and candidate not in checks:
            checks.append(candidate)
    if not normalized or not checks:
        return False
    missing = [candidate for candidate in checks if candidate not in normalized]
    return len(missing) == 0


def prepare_memory_manager_for_case(case: dict[str, Any], user_id: str) -> tuple[Any, dict[str, str | None], dict[str, Any]]:
    from backend.memory import MemoryManager
    from backend.tools.LLM import load_env_file
    from backend.util import safe_id

    load_env_file()
    env_keys = [
        "SHORT_TERM_MAX_MESSAGES",
        "SHORT_TERM_SUMMARY_THRESHOLD",
        "LONG_TERM_TOP_K",
        "SEMANTIC_QDRANT_PATH",
        "SEMANTIC_MEMORY_COLLECTION",
    ]
    previous_env = {key: os.environ.get(key) for key in env_keys}
    test_case_id = safe_id(str(case.get("id") or "memory"), "memory")
    test_user_id = safe_id(f"{user_id}_{test_case_id}", "memory_user")
    qdrant_path = PROJECT_ROOT / "data" / "test" / "runtime" / "memory_qdrant" / test_user_id
    if qdrant_path.exists():
        shutil.rmtree(qdrant_path)
    os.environ["SHORT_TERM_MAX_MESSAGES"] = str(case.get("short_term_max_messages") or 6)
    os.environ["SHORT_TERM_SUMMARY_THRESHOLD"] = str(case.get("short_term_summary_threshold") or 4)
    os.environ["LONG_TERM_TOP_K"] = str(case.get("long_term_top_k") or 5)
    os.environ["SEMANTIC_QDRANT_PATH"] = str(qdrant_path)
    os.environ["SEMANTIC_MEMORY_COLLECTION"] = str(case.get("collection_name") or "agent_memory_eval")
    manager = MemoryManager(PROJECT_ROOT)
    manager.clear_user(test_user_id)
    details = {
        "test_user_id": test_user_id,
        "qdrant_path": str(qdrant_path),
        "collection_name": manager.long_term.collection_name,
        "short_term_max_messages": manager.short_term_max_messages,
        "short_term_summary_threshold": manager.short_term_summary_threshold,
        "long_term_top_k": manager.long_term_top_k,
    }
    return manager, previous_env, details


def restore_memory_test_env(previous_env: dict[str, str | None]) -> None:
    restored_keys: list[str] = []
    removed_keys: list[str] = []
    for key, value in previous_env.items():
        if value is None:
            os.environ.pop(key, None)
            removed_keys.append(key)
        else:
            os.environ[key] = value
            restored_keys.append(key)
    if len(restored_keys) + len(removed_keys) != len(previous_env):
        raise RuntimeError("memory test environment restoration count mismatch")


def save_memory_turns(manager: Any, user_id: str, session_id: str, turns: list[dict[str, Any]], scenario: str) -> None:
    for index, turn in enumerate(turns, start=1):
        metadata = dict(turn.get("metadata") or {})
        metadata.update({
            "source": "agent_memory_test",
            "scenario": scenario,
            "turn_index": index,
            "case_marker": turn.get("marker") or scenario,
        })
        manager.save_turn(
            user_id=user_id,
            session_id=session_id,
            user_text=str(turn.get("user") or turn.get("query") or ""),
            assistant_text=str(turn.get("assistant") or "ack"),
            metadata=metadata,
        )


def run_memory_case(case: dict[str, Any], mode: str, user_id: str) -> dict[str, Any]:
    del mode
    started_at = time.perf_counter()
    previous_env: dict[str, str | None] = {}
    trace: dict[str, Any] = {"case_config": dict(case)}
    failures: list[str] = []
    metrics = {
        "memory_window_pass": False,
        "summary_generation_pass": False,
        "long_term_write_pass": False,
        "long_term_recall_accuracy": 0.0,
        "cross_session_recall_pass": False,
        "conflict_resolution_pass": False,
    }
    try:
        manager, previous_env, details = prepare_memory_manager_for_case(case, user_id)
        test_user_id = str(details["test_user_id"])
        sessions = dict(case.get("sessions") or {})
        session_window = str(sessions.get("window") or "memory_window")
        session_a = str(sessions.get("session_a") or "memory_session_a")
        session_b = str(sessions.get("session_b") or "memory_session_b")
        session_temp = str(sessions.get("temporary") or "memory_temporary")
        session_conflict = str(sessions.get("conflict") or "memory_conflict")

        short_case = dict(case.get("short_term_window") or {})
        within_turns = list(short_case.get("within_window_turns") or [])
        overflow_turns = list(short_case.get("overflow_turns") or [])
        save_memory_turns(manager, test_user_id, session_window, within_turns, "short_window_within")
        redis_key = manager.conversation.key_for(test_user_id, session_window)
        within_messages = manager.conversation.load(test_user_id, session_window)
        within_text = "\n".join(str(item.get("content") or "") for item in within_messages)
        within_expected = list(short_case.get("within_expected_contains") or [])
        within_context_ok = memory_text_contains(within_text, within_expected)
        save_memory_turns(manager, test_user_id, session_window, overflow_turns, "short_window_overflow")
        overflow_messages = manager.conversation.load(test_user_id, session_window)
        overflow_text = "\n".join(str(item.get("content") or "") for item in overflow_messages)
        early_markers = [str(item) for item in short_case.get("trimmed_absent_markers") or []]
        recent_markers = [str(item) for item in short_case.get("recent_present_markers") or []]
        redis_length = int(manager.conversation.client.llen(redis_key) or 0)
        token_estimate = estimate_token_count(overflow_text)
        window_limited = redis_length <= manager.short_term_max_messages and len(overflow_messages) <= manager.short_term_max_messages
        early_trimmed = not any(marker and marker in overflow_text for marker in early_markers)
        recent_retained = all(marker in overflow_text for marker in recent_markers if marker)
        metrics["memory_window_pass"] = bool(within_context_ok and window_limited and early_trimmed and recent_retained)
        if not metrics["memory_window_pass"]:
            failures.append("short-term Redis memory window did not satisfy expected retention/trimming checks")

        summary_points = memory_qdrant_points(manager, test_user_id, session_window)
        required_summary_fields = [str(item) for item in case.get("required_summary_fields") or []]
        structured_summary_hits: list[dict[str, Any]] = []
        simple_concat_hits: list[dict[str, Any]] = []
        for point in summary_points:
            payload = dict(point.get("payload") or {})
            summary_text = str(payload.get("summary") or "")
            metadata = dict(payload.get("metadata") or {}) if isinstance(payload.get("metadata"), dict) else {}
            structured_sources = [payload, metadata]
            has_required_fields = all(any(field in source for source in structured_sources) for field in required_summary_fields)
            if has_required_fields:
                structured_summary_hits.append(point)
            if summary_text.startswith("User:") or "Assistant:" in summary_text:
                simple_concat_hits.append(point)
        metrics["summary_generation_pass"] = bool(summary_points and structured_summary_hits and not simple_concat_hits)
        if not metrics["summary_generation_pass"]:
            failures.append("history compression summary is missing required structured fields or still looks like raw User/Assistant concatenation")

        stable_turns = list(case.get("stable_memory_turns") or [])
        temporary_turns = list(case.get("temporary_memory_turns") or [])
        save_memory_turns(manager, test_user_id, session_a, stable_turns, "stable_memory_write")
        stable_points = memory_qdrant_points(manager, test_user_id, session_a)
        stable_text = "\n".join(point.get("summary", "") for point in stable_points)
        stable_expected = [str(item) for item in case.get("expected_stable_facts") or []]
        stable_written = bool(stable_points and all(point.get("vector_present") for point in stable_points) and memory_text_contains(stable_text, stable_expected))
        save_memory_turns(manager, test_user_id, session_temp, temporary_turns, "temporary_memory_filter")
        temp_points = memory_qdrant_points(manager, test_user_id, session_temp)
        temp_forbidden = [str(item) for item in case.get("temporary_forbidden_facts") or []]
        temp_text = "\n".join(point.get("summary", "") for point in temp_points)
        temporary_not_written = not any(item and item.lower() in temp_text.lower() for item in temp_forbidden)
        payload_required = ["user_id", "session_id", "summary", "created_at"]
        payload_shape_ok = any(all(field in dict(point.get("payload") or {}) for field in payload_required) for point in stable_points)
        metrics["long_term_write_pass"] = bool(stable_written and temporary_not_written and payload_shape_ok)
        if not metrics["long_term_write_pass"]:
            failures.append("long-term Qdrant write check failed: stable facts missing/vector absent/payload incomplete or temporary facts were persisted")

        recall_case = dict(case.get("long_term_recall") or {})
        recall_query = str(recall_case.get("query") or "我之前常用的向量数据库是什么？")
        recall_expected = [str(item) for item in recall_case.get("expected_contains") or stable_expected]
        recall_hits = memory_qdrant_query(manager, test_user_id, recall_query, int(case.get("long_term_top_k") or 5))
        recall_text = "\n".join(hit.get("summary", "") for hit in recall_hits)
        recall_context = manager.get_context(test_user_id, session_b, recall_query)
        recall_context_text = "\n".join(str(item.get("summary") or "") for item in recall_context.long_term_memories)
        recall_hit_ok = bool(recall_hits and memory_text_contains(recall_text, recall_expected))
        recall_context_ok = memory_text_contains(recall_context_text, recall_expected)
        metrics["long_term_recall_accuracy"] = 1.0 if recall_hit_ok and recall_context_ok else 0.0
        if metrics["long_term_recall_accuracy"] < 1.0:
            failures.append("long-term Qdrant recall did not return the expected stable memory fact")

        session_b_short = manager.conversation.load(test_user_id, session_b)
        cross_session_long_term_ok = bool(recall_context.long_term_memories and memory_text_contains(recall_context_text, recall_expected))
        metrics["cross_session_recall_pass"] = bool(not session_b_short and cross_session_long_term_ok)
        if not metrics["cross_session_recall_pass"]:
            failures.append("cross-session scope check failed: session B short-term memory is not isolated or long-term memory was not recalled")

        conflict_case = dict(case.get("conflict") or {})
        save_memory_turns(manager, test_user_id, session_conflict, list(conflict_case.get("turns") or []), "conflict_update")
        conflict_query = str(conflict_case.get("query") or recall_query)
        conflict_hits = memory_qdrant_query(manager, test_user_id, conflict_query, int(case.get("long_term_top_k") or 5))
        latest_expected = [str(item) for item in conflict_case.get("latest_expected_contains") or []]
        old_forbidden = [str(item) for item in conflict_case.get("old_should_not_win") or []]
        top_summary = str(conflict_hits[0].get("summary") or "") if conflict_hits else ""
        latest_wins = bool(conflict_hits and memory_text_contains(top_summary, latest_expected))
        old_wins = any(item and item.lower() in top_summary.lower() for item in old_forbidden)
        conflict_points = memory_qdrant_points(manager, test_user_id, session_conflict)
        conflict_payloads = [dict(point.get("payload") or {}) for point in conflict_points]
        has_update_metadata = any(
            str(payload.get("status") or "") in {"active", "superseded"}
            or payload.get("superseded_by")
            or payload.get("version")
            or payload.get("updated_at")
            for payload in conflict_payloads
        )
        metrics["conflict_resolution_pass"] = bool(latest_wins and not old_wins and has_update_metadata)
        if not metrics["conflict_resolution_pass"]:
            failures.append("conflict update is not implemented or old memory can still be recalled without supersession metadata")

        trace.update({
            "memory_backend": "Redis short-term + Qdrant long-term",
            "details": details,
            "short_term_window": {
                "redis_key": redis_key,
                "within_message_count": len(within_messages),
                "overflow_message_count": len(overflow_messages),
                "redis_length": redis_length,
                "token_estimate": token_estimate,
                "within_context_ok": within_context_ok,
                "window_limited": window_limited,
                "early_trimmed": early_trimmed,
                "recent_retained": recent_retained,
            },
            "summary_generation": {
                "point_count": len(summary_points),
                "required_summary_fields": required_summary_fields,
                "structured_summary_hit_count": len(structured_summary_hits),
                "simple_concat_hit_count": len(simple_concat_hits),
                "sample_payloads": [point.get("payload") for point in summary_points[:3]],
            },
            "long_term_write": {
                "stable_point_count": len(stable_points),
                "temporary_point_count": len(temp_points),
                "stable_written": stable_written,
                "temporary_not_written": temporary_not_written,
                "payload_shape_ok": payload_shape_ok,
                "stable_sample_payloads": [point.get("payload") for point in stable_points[:3]],
                "temporary_sample_payloads": [point.get("payload") for point in temp_points[:3]],
            },
            "long_term_recall": {
                "query": recall_query,
                "expected_contains": recall_expected,
                "hits": recall_hits,
                "memory_context_summary": recall_context.summary,
                "recall_hit_ok": recall_hit_ok,
                "recall_context_ok": recall_context_ok,
            },
            "cross_session": {
                "session_a": session_a,
                "session_b": session_b,
                "session_b_short_term_count": len(session_b_short),
                "session_b_long_term_count": len(recall_context.long_term_memories),
                "short_term_isolated": not session_b_short,
                "long_term_recalled": cross_session_long_term_ok,
            },
            "conflict_resolution": {
                "query": conflict_query,
                "top_summary": top_summary,
                "hits": conflict_hits,
                "latest_wins": latest_wins,
                "old_wins": old_wins,
                "has_update_metadata": has_update_metadata,
                "recommendation": "Implement user_id + memory_type + key upsert semantics and store status/version/superseded_by/updated_at in Qdrant payloads.",
            },
            "performance": derive_performance_from_events([], elapsed_ms(started_at), "", str(case.get("input") or case.get("query") or "")),
        })
    except Exception as exc:
        failures.append(f"memory test runtime error: {type(exc).__name__}: {exc}")
        trace["runtime_error"] = {"type": type(exc).__name__, "message": str(exc)}
        trace["performance"] = derive_performance_from_events([], elapsed_ms(started_at), "", str(case.get("input") or case.get("query") or ""))
    finally:
        if previous_env:
            restore_memory_test_env(previous_env)

    evaluation = {
        "passed": not failures,
        "failures": failures,
        "metrics": metrics,
        "expected": {
            "memory_window": case.get("short_term_window") or {},
            "summary_fields": case.get("required_summary_fields") or [],
            "stable_facts": case.get("expected_stable_facts") or [],
            "temporary_forbidden_facts": case.get("temporary_forbidden_facts") or [],
            "conflict": case.get("conflict") or {},
        },
        "actual": {
            "short_term_window": trace.get("short_term_window") or {},
            "summary_generation": trace.get("summary_generation") or {},
            "long_term_write": trace.get("long_term_write") or {},
            "long_term_recall": trace.get("long_term_recall") or {},
            "cross_session": trace.get("cross_session") or {},
            "conflict_resolution": trace.get("conflict_resolution") or {},
        },
    }
    return {"trace": trace, "evaluation": evaluation}

def run_agent_case(case: dict[str, Any], mode: str, user_id: str) -> dict[str, Any]:
    session_id = f"eval_{case['id']}_{uuid4().hex[:8]}"
    if mode == "api":
        set_agent_api_workspace_settings(user_id, benchmark_workspace_settings(case.get("workspace_settings")))
        payload = call_agent_api(case, user_id, session_id)
    else:
        payload = call_agent_direct(case, user_id, session_id)
    trace = payload["trace"]
    evaluation = apply_trace_runtime_failures(evaluate_tool_case(case, trace), trace)
    return {"trace": trace, "evaluation": evaluation}


def run_conversation_case(case: dict[str, Any], mode: str, user_id: str) -> dict[str, Any]:
    session_id = f"eval_{case['id']}_{uuid4().hex[:8]}"
    traces: list[dict[str, Any]] = []
    turn_results: list[dict[str, Any]] = []
    base_settings = benchmark_workspace_settings(case.get("workspace_settings"))
    for index, turn in enumerate(case.get("turns") or [], start=1):
        turn_case = dict(case)
        turn_case.update(turn)
        turn_case["query"] = turn.get("query") or turn.get("user") or ""
        workspace_settings = dict(base_settings)
        workspace_settings.update(dict(turn.get("workspace_settings") or {}))
        workspace_settings = benchmark_workspace_settings(workspace_settings)
        turn_case["workspace_settings"] = workspace_settings
        if mode == "api":
            set_agent_api_workspace_settings(user_id, workspace_settings)
            payload = call_agent_api(turn_case, user_id, session_id)
        else:
            payload = call_agent_direct(turn_case, user_id, session_id)
        trace = payload["trace"]
        traces.append(trace)
        turn_results.append({"turn": index, "query": turn_case["query"], "trace": trace})
    if not traces:
        raise ValueError(f"Conversation case {case.get('id')} has no turns.")
    final_case = dict(case)
    final_case["query"] = (case.get("turns") or [{}])[-1].get("query", "")
    if "expected_final_tools" in case:
        final_case["expected_tools"] = case.get("expected_final_tools") or []
    evaluation = apply_trace_runtime_failures(evaluate_tool_case(final_case, traces[-1]), traces[-1])
    for turn_index, turn_trace in enumerate(traces, start=1):
        if turn_trace.get("api_incomplete") and turn_trace is not traces[-1]:
            evaluation.setdefault("failures", []).append(f"turn {turn_index} agent_execution error: {turn_trace.get('api_incomplete_reason')}")
            evaluation.setdefault("metrics", {})["api_incomplete"] = True
            evaluation["passed"] = False
    evaluation["turn_results"] = turn_results
    return {"trace": {"turns": traces, **traces[-1]}, "evaluation": evaluation}


def classify_error_text(message: str) -> str:
    normalized = str(message or "").lower()
    if "out of memory" in normalized or "cuda oom" in normalized or "oom" in normalized:
        return "oom"
    if "timeout" in normalized or "timed out" in normalized or "read timed out" in normalized:
        return "timeout"
    if "json" in normalized and ("parse" in normalized or "decode" in normalized or "schema" in normalized):
        return "model_output_format"
    if "ragas" in normalized or "evaluator" in normalized or "evaluation" in normalized:
        return "evaluator_parse"
    if "connection" in normalized or "api" in normalized or "http" in normalized or "external service" in normalized:
        return "agent_execution"
    return "agent_execution"


def summarize_request_errors(request_results: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"agent_execution": 0, "model_output_format": 0, "evaluator_parse": 0, "timeout": 0, "oom": 0}
    for item in request_results:
        error_type = str(item.get("error_type") or "")
        if not error_type and not bool(item.get("passed")):
            failure_text = "; ".join(str(value) for value in item.get("evaluation", {}).get("failures") or [])
            error_type = classify_error_text(failure_text)
        if error_type:
            counts[error_type] = counts.get(error_type, 0) + 1
    total = len(request_results)
    counts["total_error_count"] = sum(value for key, value in counts.items() if key not in {"total_error_count"})
    counts["request_error_rate"] = counts["total_error_count"] / total if total else 0.0
    return counts


def run_concurrency_case(case: dict[str, Any], mode: str, user_id: str) -> dict[str, Any]:
    requests = list(case.get("requests") or [])
    if not requests:
        raise ValueError(f"Concurrency case {case.get('id')} has no requests.")
    max_workers = max(1, min(int(case.get("max_workers") or len(requests)), len(requests)))
    target_qps = float(case.get("target_qps") or 0.0)
    shared_user = bool(case.get("shared_user", True))
    base_settings = benchmark_workspace_settings(case.get("workspace_settings"))
    external_errors = external_error_types()
    if mode == "api":
        set_agent_api_workspace_settings(user_id, base_settings)
    gpu_start = read_gpu_snapshot()
    started_at = time.perf_counter()

    def run_one(index: int, request: dict[str, Any]) -> dict[str, Any]:
        request_case = dict(case)
        request_case.update(request)
        request_case["id"] = request.get("id") or f"{case.get('id')}_request_{index}"
        request_case["query"] = request.get("query") or request.get("user") or ""
        workspace_settings = dict(base_settings)
        workspace_settings.update(dict(request.get("workspace_settings") or {}))
        workspace_settings = benchmark_workspace_settings(workspace_settings)
        request_case["workspace_settings"] = workspace_settings
        request_user_id = user_id if shared_user else f"{user_id}_{index}"
        session_id = str(request.get("session_id") or f"eval_{case['id']}_{index}_{uuid4().hex[:8]}")
        request_started = time.perf_counter()
        error_type = ""
        try:
            payload = call_agent_api(request_case, request_user_id, session_id) if mode == "api" else call_agent_direct(request_case, request_user_id, session_id)
            trace = payload["trace"]
            evaluation = apply_trace_runtime_failures(evaluate_tool_case(request_case, trace), trace)
        except Exception as exc:
            trace = {}
            error_type = classify_error_text(f"{type(exc).__name__}: {exc}")
            evaluation = {
                "passed": False,
                "failures": [f"request {error_type} error: {type(exc).__name__}: {exc}"],
                "metrics": {},
                "expected": {"tools": request_case.get("expected_tools") or [], "params": request_case.get("expected_params") or {}, "rag_pipeline": request_case.get("expected_rag_pipeline") or {}},
                "actual": {"tools": [], "params": {}, "rag_pipeline": {}, "tool_order": []},
            }
        return {
            "index": index,
            "id": request_case["id"],
            "query": request_case["query"],
            "session_id": session_id,
            "elapsed_ms": elapsed_ms(request_started),
            "passed": bool(evaluation.get("passed")),
            "error_type": error_type,
            "evaluation": evaluation,
            "trace": trace,
        }

    request_results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {}
        for index, request in enumerate(requests, start=1):
            if target_qps > 0:
                scheduled_at = started_at + ((index - 1) / target_qps)
                wait_s = scheduled_at - time.perf_counter()
                if wait_s > 0:
                    time.sleep(wait_s)
            future_to_index[executor.submit(run_one, index, request)] = index
        dispatch_elapsed_ms = elapsed_ms(started_at)
        for future in concurrent.futures.as_completed(future_to_index):
            request_results.append(future.result())
    request_results.sort(key=lambda item: int(item.get("index") or 0))
    failures: list[str] = []
    for item in request_results:
        for failure in item.get("evaluation", {}).get("failures") or []:
            failures.append(f"{item.get('id')}: {failure}")
    unique_sessions_ok = len({item.get("session_id") for item in request_results}) == len(request_results)
    if bool(case.get("require_unique_sessions", True)) and not unique_sessions_ok:
        failures.append("concurrent requests did not use unique sessions")
    wall_elapsed_ms = elapsed_ms(started_at)
    gpu_end = read_gpu_snapshot()
    error_counts = summarize_request_errors(request_results)
    qps = len(request_results) / (wall_elapsed_ms / 1000.0) if wall_elapsed_ms else 0.0
    trace = {
        "requests": [item.get("trace") for item in request_results],
        "elapsed_ms": wall_elapsed_ms,
        "max_workers": max_workers,
        "target_qps": target_qps,
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "performance": {
            "total_elapsed_ms": wall_elapsed_ms,
            "request_count": len(request_results),
            "peak_concurrency": max_workers,
            "qps": qps,
            "samples_per_second": qps,
            "target_qps": target_qps,
            "request_error_rate": error_counts.get("request_error_rate", 0.0),
            "timeout_count": error_counts.get("timeout", 0),
            "oom_count": error_counts.get("oom", 0),
            "gpu_start": gpu_start,
            "gpu_end": gpu_end,
        },
    }
    return {
        "trace": trace,
        "evaluation": {
            "passed": not failures,
            "failures": failures,
            "metrics": {
                "request_count": len(request_results),
                "request_pass_rate": mean([float(item.get("passed", False)) for item in request_results]),
                "unique_sessions_ok": unique_sessions_ok,
                "elapsed_ms": trace["elapsed_ms"],
                "max_workers": max_workers,
                "target_qps": target_qps,
                "dispatch_elapsed_ms": dispatch_elapsed_ms,
                "qps": qps,
                "samples_per_second": qps,
                "request_error_rate": error_counts.get("request_error_rate", 0.0),
                "timeout_count": error_counts.get("timeout", 0),
                "oom_count": error_counts.get("oom", 0),
                "error_counts": error_counts,
                "gpu_start": gpu_start,
                "gpu_end": gpu_end,
            },
            "request_results": request_results,
        },
    }


def row_metric(row: dict[str, Any], key: str) -> Any:
    return row.get("evaluation", {}).get("metrics", {}).get(key)


def pass_rate_breakdown(rows: list[dict[str, Any]], metric_key: str, *, numeric_full_score: bool = False) -> dict[str, Any]:
    total = len(rows)
    passed = 0
    failed_examples: list[dict[str, Any]] = []
    for row in rows:
        value = row_metric(row, metric_key)
        ok = float(value or 0.0) >= 1.0 if numeric_full_score else bool(value)
        if ok:
            passed += 1
        elif len(failed_examples) < 5:
            failed_examples.append({
                "id": row.get("id"),
                "failures": row.get("evaluation", {}).get("failures", []),
            })
    return {"pass_count": passed, "total_count": total, "pass_rate": passed / total if total else 0.0, "failed_examples": failed_examples}


def aggregate_requested_quality_metrics(
    results: list[dict[str, Any]],
    tool_metrics: dict[str, Any],
    literature_metrics: dict[str, Any],
    memory_metrics: dict[str, Any],
    ragas_metrics: dict[str, Any],
) -> dict[str, Any]:
    by_benchmark: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        benchmark_category = str(row.get("benchmark_category") or row.get("requested_category") or row.get("category") or "unknown")
        by_benchmark.setdefault(benchmark_category, []).append(row)

    def metric_mean(rows: list[dict[str, Any]], key: str) -> float:
        return mean([float(bool(row_metric(row, key))) for row in rows])

    function_rows = by_benchmark.get("function_call", [])
    react_rows = by_benchmark.get("react_route", [])
    intent_rows = by_benchmark.get("intent", [])
    return {
        "dataset_distribution": {key: len(value) for key, value in sorted(by_benchmark.items())},
        "intent_accuracy": metric_mean(intent_rows, "intent_ok") if intent_rows else tool_metrics.get("intent_accuracy", 0.0),
        "function_name_accuracy": metric_mean(function_rows, "tool_exact_match_ok") if function_rows else tool_metrics.get("function_name_accuracy", 0.0),
        "argument_accuracy": metric_mean(function_rows, "parameter_ok") if function_rows else tool_metrics.get("argument_accuracy", 0.0),
        "function_call_accuracy": mean([
            float(bool(row_metric(row, "tool_exact_match_ok")) and (True if row_metric(row, "parameter_ok") is None else bool(row_metric(row, "parameter_ok"))))
            for row in function_rows
        ]) if function_rows else tool_metrics.get("function_call_accuracy", 0.0),
        "target_tool_accuracy": metric_mean(by_benchmark.get("intent", []) + function_rows + react_rows + by_benchmark.get("general", []), "target_tools_exact_match_ok") if (intent_rows or function_rows or react_rows or by_benchmark.get("general", [])) else tool_metrics.get("target_tool_accuracy", 0.0),
        "route_accuracy": metric_mean(by_benchmark.get("intent", []) + function_rows + react_rows + by_benchmark.get("general", []), "route_tools_exact_match_ok") if (intent_rows or function_rows or react_rows or by_benchmark.get("general", [])) else tool_metrics.get("route_accuracy", 0.0),
        "react_route_accuracy": metric_mean(react_rows, "route_tools_exact_match_ok") if react_rows else tool_metrics.get("react_route_accuracy", 0.0),
        "memory_metrics": {
            key: pass_rate_breakdown(by_benchmark.get("memory", []), key, numeric_full_score=(key == "long_term_recall_accuracy"))
            for key in [
                "memory_window_pass",
                "summary_generation_pass",
                "long_term_write_pass",
                "long_term_recall_accuracy",
                "cross_session_recall_pass",
                "conflict_resolution_pass",
            ]
        },
        "rag_retrieval_metrics": literature_metrics,
        "ragas_metrics": ragas_metrics,
        "schema_mapping_note": "Generated requested categories are adapted to existing benchmark categories: general->conversation, rag->literature_recall, memory->memory, and intent/function/react->tool_call or sc_analysis.",
    }


def summarize_results(results: list[dict[str, Any]], metadata: dict[str, Any], mode: str) -> dict[str, Any]:
    tool_results = [row for row in results if row.get("category") in {"tool_call", "sc_analysis", "conversation"}]
    lit_results = [row for row in results if row.get("category") == "literature_recall"]
    concurrency_results = [row for row in results if row.get("category") == "concurrency"]
    memory_results = [row for row in results if row.get("category") == "memory"]
    tool_metrics = aggregate_tool_metrics(tool_results)
    literature_metrics = aggregate_literature_metrics(lit_results)
    ragas_metrics = aggregate_ragas_metrics(lit_results)
    concurrency_metrics = aggregate_concurrency_metrics(concurrency_results)
    memory_metrics = aggregate_memory_metrics(memory_results)
    performance_metrics = aggregate_performance_metrics(results)
    eval_timing = metadata.get("eval_timing") if isinstance(metadata.get("eval_timing"), dict) else {}
    wall_elapsed_ms = eval_timing.get("wall_elapsed_ms")
    if isinstance(wall_elapsed_ms, numbers.Real) and not isinstance(wall_elapsed_ms, bool) and wall_elapsed_ms > 0:
        wall_case_count = int(eval_timing.get("wall_case_count") or len(results))
        performance_metrics["wall_elapsed_ms"] = float(wall_elapsed_ms)
        performance_metrics["wall_case_count"] = wall_case_count
        performance_metrics["wall_samples_per_second"] = wall_case_count / (float(wall_elapsed_ms) / 1000.0)
        performance_metrics["wall_tokens_per_second"] = float(performance_metrics.get("total_tokens") or 0.0) / (float(wall_elapsed_ms) / 1000.0)
        performance_metrics["sum_elapsed_note"] = "sum-based throughput is conservative under concurrent scheduling; wall_* metrics use actual benchmark wall time."
    quality_metrics = aggregate_requested_quality_metrics(results, tool_metrics, literature_metrics, memory_metrics, ragas_metrics)
    threshold_status = evaluate_thresholds(tool_metrics, literature_metrics)
    failed = [row for row in results if not row.get("passed")]
    return {
        "mode": mode,
        "case_count": len(results),
        "passed_count": len(results) - len(failed),
        "failed_count": len(failed),
        "failed_case_ids": [row.get("id") for row in failed],
        "metadata": metadata,
        "tool_call": tool_metrics,
        "literature_recall": literature_metrics,
        "ragas": ragas_metrics,
        "performance": performance_metrics,
        "concurrency": concurrency_metrics,
        "memory": memory_metrics,
        "quality": quality_metrics,
        "thresholds": DEFAULT_THRESHOLDS,
        "threshold_status": threshold_status,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: list[float], percent: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percent
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[int(index)]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def elapsed_ms(started_at: float) -> int:
    return int((time.perf_counter() - started_at) * 1000)


def observed_tools_for_ttft(row: dict[str, Any], trace: dict[str, Any]) -> set[str]:
    # 汇总实际执行过的工具，用于把 TTFT 限定为纯主模型输出场景。
    raw_tools: list[Any] = []

    def extend_tools(value: Any) -> None:
        if isinstance(value, dict):
            raw_tools.extend(value.keys())
        elif isinstance(value, (list, tuple, set)):
            raw_tools.extend(value)
        elif isinstance(value, str) and value.strip():
            raw_tools.append(value)

    evaluation = row.get("evaluation") if isinstance(row.get("evaluation"), dict) else {}
    actual = evaluation.get("actual") if isinstance(evaluation.get("actual"), dict) else {}
    extend_tools(actual.get("tools"))
    extend_tools(actual.get("route"))
    extend_tools(actual.get("tool_order"))
    extend_tools(trace.get("tools_called"))
    extend_tools(trace.get("tool_order"))
    action_inputs = trace.get("action_inputs") if isinstance(trace.get("action_inputs"), dict) else {}
    extend_tools(action_inputs)
    for key in ["rag", "web_search", "sc_analysis"]:
        section = trace.get(key) if isinstance(trace.get(key), dict) else {}
        if section.get("called"):
            raw_tools.append(key)
    normalized = set(normalize_target_tools(raw_tools, include_final=False))
    return {tool for tool in normalized if tool and tool != FINAL_TOOL}


def collect_performance_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def append_record(case_id: str, category: str, row: dict[str, Any], trace: dict[str, Any]) -> None:
        performance = trace.get("performance") if isinstance(trace.get("performance"), dict) else {}
        if performance:
            observed_tools = observed_tools_for_ttft(row, trace)
            excluded_tools = sorted(observed_tools & TTFT_EXCLUDED_TOOLS)
            records.append({
                "id": case_id,
                "category": category,
                "benchmark_category": str(row.get("benchmark_category") or row.get("category") or ""),
                "performance": dict(performance),
                "observed_tools": sorted(observed_tools),
                "ttft_eligible": not excluded_tools,
                "ttft_excluded_tools": excluded_tools,
            })

    for row in rows:
        case_id = str(row.get("id") or "")
        category = str(row.get("category") or "")
        trace = row.get("eval_trace") if isinstance(row.get("eval_trace"), dict) else {}
        if category == "concurrency":
            for request in row.get("evaluation", {}).get("request_results", []) or []:
                request_trace = request.get("trace") if isinstance(request.get("trace"), dict) else {}
                append_record(f"{case_id}:{request.get('id')}", category, row, request_trace)
        elif category == "conversation":
            for index, turn_trace in enumerate(trace.get("turns") or [], start=1):
                if isinstance(turn_trace, dict):
                    append_record(f"{case_id}:turn_{index}", category, row, turn_trace)
        else:
            append_record(case_id, category, row, trace)
    return records


def numeric_metric(item: dict[str, Any], key: str) -> float | None:
    value = item.get(key)
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return float(value)
    return None


def token_metric(item: dict[str, Any], actual_key: str, estimate_key: str) -> int:
    actual = numeric_metric(item, actual_key)
    if actual is not None and actual >= 0:
        return int(actual)
    estimate = numeric_metric(item, estimate_key)
    return int(estimate or 0)


def aggregate_performance_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    records = collect_performance_records(rows)
    performances = [record["performance"] for record in records]
    elapsed_values = [float(item.get("total_elapsed_ms", 0.0)) for item in performances]
    streamed_ttft_values = [
        float(record["performance"]["time_to_first_token_ms"])
        for record in records
        if isinstance(record["performance"].get("time_to_first_token_ms"), numbers.Real)
        and not isinstance(record["performance"].get("time_to_first_token_ms"), bool)
    ]
    ttft_values = [
        float(record["performance"]["time_to_first_token_ms"])
        for record in records
        if record.get("ttft_eligible")
        and isinstance(record["performance"].get("time_to_first_token_ms"), numbers.Real)
        and not isinstance(record["performance"].get("time_to_first_token_ms"), bool)
    ]
    ttft_excluded_counts: dict[str, int] = {}
    for record in records:
        performance = record["performance"]
        has_ttft = isinstance(performance.get("time_to_first_token_ms"), numbers.Real) and not isinstance(performance.get("time_to_first_token_ms"), bool)
        if not has_ttft or record.get("ttft_eligible"):
            continue
        for tool in record.get("ttft_excluded_tools") or ["unknown"]:
            ttft_excluded_counts[str(tool)] = ttft_excluded_counts.get(str(tool), 0) + 1
    stream_tps_values = [
        float(item["stream_output_tokens_per_second"])
        for item in performances
        if isinstance(item.get("stream_output_tokens_per_second"), numbers.Real)
        and not isinstance(item.get("stream_output_tokens_per_second"), bool)
        and float(item["stream_output_tokens_per_second"]) > 0
    ]
    end_to_end_tps_values = [
        float(item["end_to_end_output_tokens_per_second"])
        for item in performances
        if isinstance(item.get("end_to_end_output_tokens_per_second"), numbers.Real)
        and not isinstance(item.get("end_to_end_output_tokens_per_second"), bool)
        and float(item["end_to_end_output_tokens_per_second"]) > 0
    ]
    total_tps_values = [
        float(item["end_to_end_total_tokens_per_second"])
        for item in performances
        if isinstance(item.get("end_to_end_total_tokens_per_second"), numbers.Real)
        and not isinstance(item.get("end_to_end_total_tokens_per_second"), bool)
        and float(item["end_to_end_total_tokens_per_second"]) > 0
    ]
    input_tokens = [token_metric(item, "input_tokens", "input_token_estimate") for item in performances]
    output_tokens = [token_metric(item, "output_tokens", "output_token_estimate") for item in performances]
    total_tokens = [token_metric(item, "total_tokens", "total_token_estimate") for item in performances]
    total_elapsed_ms = sum(elapsed_values)
    total_input_tokens = sum(input_tokens)
    total_output_tokens = sum(output_tokens)
    total_all_tokens = sum(total_tokens)
    token_sources: dict[str, int] = {}
    for item in performances:
        source = str(item.get("token_count_source") or "unknown")
        token_sources[source] = token_sources.get(source, 0) + 1
    return {
        "measured_operation_count": len(records),
        "streamed_operation_count": len(streamed_ttft_values),
        "time_to_first_token_case_count": len(ttft_values),
        "time_to_first_token_excluded_operation_count": len(streamed_ttft_values) - len(ttft_values),
        "time_to_first_token_excluded_tools": ttft_excluded_counts,
        "time_to_first_token_filter": "仅统计未调用辅助工具或辅助模型的记录",
        "total_elapsed_ms_sum": total_elapsed_ms,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_all_tokens,
        "average_tokens_per_sample": total_all_tokens / len(records) if records else 0.0,
        "tokens_per_second": total_all_tokens / (total_elapsed_ms / 1000.0) if total_elapsed_ms else 0.0,
        "output_tokens_per_second": total_output_tokens / (total_elapsed_ms / 1000.0) if total_elapsed_ms else 0.0,
        "samples_per_second": len(records) / (total_elapsed_ms / 1000.0) if total_elapsed_ms else 0.0,
        "total_output_token_estimate": sum(int(item.get("output_token_estimate") or 0) for item in performances),
        "elapsed_ms": metric_distribution(elapsed_values),
        "time_to_first_token_ms": metric_distribution(ttft_values),
        "stream_output_tokens_per_second": metric_distribution(stream_tps_values),
        "end_to_end_output_tokens_per_second": metric_distribution(end_to_end_tps_values),
        "end_to_end_total_tokens_per_second": metric_distribution(total_tps_values),
        "aggregate_estimated_end_to_end_tps": sum(int(item.get("output_token_estimate") or 0) for item in performances) / (total_elapsed_ms / 1000.0) if total_elapsed_ms else 0.0,
        "token_count_source": token_sources or {"N/A": 0},
        "token_count_note": "Uses model-reported usage when available; otherwise records deterministic text token estimates.",
    }


def aggregate_tool_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [row.get("evaluation", {}).get("metrics", {}) for row in rows]
    expected_total = sum(len(row.get("evaluation", {}).get("expected", {}).get("tools", [])) for row in rows)
    actual_total = sum(len(row.get("evaluation", {}).get("actual", {}).get("tools", [])) for row in rows)
    hit_total = sum(len(set(row.get("evaluation", {}).get("expected", {}).get("tools", [])) & set(row.get("evaluation", {}).get("actual", {}).get("tools", []))) for row in rows)
    rag_pipeline_values = [float(item["rag_pipeline_ok"]) for item in metrics if item.get("rag_pipeline_ok") is not None]
    parameter_values = [float(item["parameter_ok"]) for item in metrics if item.get("parameter_ok") is not None]
    route_values = [float(item["route_tools_exact_match_ok"]) for item in metrics if item.get("route_tools_exact_match_ok") is not None]
    answer_values = [float(item["answer_constraints_ok"]) for item in metrics if item.get("answer_constraints_ok") is not None]

    def param_ok(item: dict[str, Any]) -> bool:
        return True if item.get("parameter_ok") is None else bool(item.get("parameter_ok"))

    target_tool_accuracy = mean([float(item.get("target_tools_exact_match_ok", False)) for item in metrics])
    target_tool_hit_rate = mean([float(item.get("target_tools_hit_ok", False)) for item in metrics])
    route_accuracy = mean(route_values)
    parameter_accuracy = mean(parameter_values)
    tool_parameter_success_accuracy = mean([float(bool(item.get("target_tools_exact_match_ok", False)) and param_ok(item)) for item in metrics])
    return {
        "case_count": len(rows),
        "intent_accuracy": mean([float(item.get("intent_ok", False)) for item in metrics]),
        "target_tool_accuracy": target_tool_accuracy,
        "target_tool_hit_rate": target_tool_hit_rate,
        "route_accuracy": route_accuracy,
        "tool_exact_match_accuracy": target_tool_accuracy,
        "tool_parameter_success_accuracy": tool_parameter_success_accuracy,
        "intent_tool_parameter_success_accuracy": mean([float(bool(item.get("intent_ok", False)) and bool(item.get("target_tools_exact_match_ok", False)) and param_ok(item)) for item in metrics]),
        "function_name_accuracy": target_tool_accuracy,
        "argument_accuracy": parameter_accuracy,
        "function_call_accuracy": tool_parameter_success_accuracy,
        "parameterized_case_count": len(parameter_values),
        "tool_recall": hit_total / expected_total if expected_total else 0.0,
        "tool_precision": hit_total / actual_total if actual_total else 0.0,
        "rag_pipeline_accuracy": mean(rag_pipeline_values),
        "parameter_accuracy": parameter_accuracy,
        "react_route_accuracy": route_accuracy if route_values else target_tool_accuracy,
        "call_order_accuracy": route_accuracy,
        "answer_constraint_accuracy": mean(answer_values),
        "llm_call_count_violation_count": sum(1 for item in metrics if not item.get("llm_call_count_ok", True)),
    }


def aggregate_literature_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [row.get("evaluation", {}).get("metrics", {}) for row in rows]
    return {
        "case_count": len(rows),
        "recall@1": mean([float(item.get("recall@1", 0.0)) for item in metrics]),
        "recall@3": mean([float(item.get("recall@3", 0.0)) for item in metrics]),
        "recall@5": mean([float(item.get("recall@5", 0.0)) for item in metrics]),
        "recall@10": mean([float(item.get("recall@10", 0.0)) for item in metrics]),
        "mrr": mean([float(item.get("mrr", 0.0)) for item in metrics]),
        "ndcg@5": mean([float(item.get("ndcg@5", 0.0)) for item in metrics]),
        "ndcg@10": mean([float(item.get("ndcg@10", 0.0)) for item in metrics]),
        "source_hit_rate": mean([float(item.get("source_hit", 0.0)) for item in metrics]),
        "pipeline_coverage": {
            "bm25": mean([float(row.get("evaluation", {}).get("actual", {}).get("rag_pipeline", {}).get("bm25", False)) for row in rows]),
            "vector": mean([float(row.get("evaluation", {}).get("actual", {}).get("rag_pipeline", {}).get("vector", False)) for row in rows]),
            "rrf": mean([float(row.get("evaluation", {}).get("actual", {}).get("rag_pipeline", {}).get("rrf", False)) for row in rows]),
            "bge_reranker": mean([float(row.get("evaluation", {}).get("actual", {}).get("rag_pipeline", {}).get("bge_reranker", False)) for row in rows]),
        },
    }


def aggregate_ragas_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ragas_rows = [row for row in rows if isinstance(row.get("evaluation", {}).get("ragas"), dict)]
    status_counts: dict[str, int] = {}
    scores_by_metric: dict[str, list[float]] = {}
    case_scores: list[dict[str, Any]] = []
    for row in ragas_rows:
        ragas = row.get("evaluation", {}).get("ragas", {})
        status = str(ragas.get("status") or "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1
        scores = {
            key: float(value)
            for key, value in dict(ragas.get("scores") or {}).items()
            if isinstance(value, numbers.Real) and math.isfinite(float(value))
        }
        for key, value in scores.items():
            scores_by_metric.setdefault(key, []).append(value)
        if scores or status != "ok":
            case_scores.append({
                "id": row.get("id"),
                "status": status,
                "scores": scores,
                "reason": ragas.get("reason", ""),
                "context_count": ragas.get("context_count"),
                "reference_chars": ragas.get("reference_chars"),
            })
    return {
        "case_count": len(ragas_rows),
        "scored_count": status_counts.get("ok", 0),
        "skipped_count": status_counts.get("skipped", 0),
        "error_count": status_counts.get("error", 0),
        "status_counts": status_counts,
        "score_averages": {key: mean(values) for key, values in sorted(scores_by_metric.items())},
        "case_scores": case_scores,
    }


def summarize_gpu_snapshot(snapshot: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(snapshot, dict) or not snapshot.get("available"):
        return {"available": False, "gpu_count": 0, "avg_utilization_gpu_percent": None, "memory_used_mb": None, "memory_total_mb": None, "names": []}
    gpus = [gpu for gpu in snapshot.get("gpus", []) if isinstance(gpu, dict)]
    if not gpus:
        return {"available": False, "gpu_count": 0, "avg_utilization_gpu_percent": None, "memory_used_mb": None, "memory_total_mb": None, "names": []}
    return {
        "available": True,
        "gpu_count": len(gpus),
        "avg_utilization_gpu_percent": mean([float(gpu.get("utilization_gpu_percent") or 0.0) for gpu in gpus]),
        "max_utilization_gpu_percent": max([float(gpu.get("utilization_gpu_percent") or 0.0) for gpu in gpus], default=0.0),
        "memory_used_mb": sum(float(gpu.get("memory_used_mb") or 0.0) for gpu in gpus),
        "memory_total_mb": sum(float(gpu.get("memory_total_mb") or 0.0) for gpu in gpus),
        "names": list(dict.fromkeys(str(gpu.get("name") or "GPU") for gpu in gpus)),
    }


def recommend_max_concurrency(case_performance: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(case_performance, key=lambda item: int(item.get("max_workers") or 0))
    if not ordered:
        return {"recommended_max_concurrency": 0, "reason": "No concurrency sweep results were produced."}
    first_stable_p95 = next((float(item.get("request_latency_ms", {}).get("p95", 0.0)) for item in ordered if float(item.get("request_error_rate", 1.0)) <= 0.05), 0.0)
    stable: list[dict[str, Any]] = []
    last_throughput = 0.0
    plateau_at = None
    for item in ordered:
        error_rate = float(item.get("request_error_rate", 1.0))
        oom_count = int(item.get("oom_count") or 0)
        p95_latency = float(item.get("request_latency_ms", {}).get("p95", 0.0))
        throughput = float(item.get("qps") or item.get("throughput_rps") or 0.0)
        latency_ok = not first_stable_p95 or p95_latency <= max(first_stable_p95 * 3.0, first_stable_p95 + 30000.0)
        stable_ok = error_rate <= 0.05 and oom_count == 0 and latency_ok
        if not stable_ok:
            break
        if stable and last_throughput > 0 and throughput < last_throughput * 1.05:
            plateau_at = int(item.get("max_workers") or 0)
            break
        stable.append(item)
        last_throughput = max(last_throughput, throughput)
    if not stable:
        first = ordered[0]
        return {
            "recommended_max_concurrency": int(first.get("max_workers") or 0),
            "reason": "No level fully satisfied the low-error/latency rule; choose the lowest tested concurrency for reporting.",
        }
    selected = stable[-1]
    reason = "Highest tested stable level before errors, OOM, latency degradation, or throughput plateau."
    if plateau_at is not None:
        reason += f" Throughput plateau detected at concurrency {plateau_at}."
    return {
        "recommended_max_concurrency": int(selected.get("max_workers") or 0),
        "reason": reason,
        "selected_qps": float(selected.get("qps") or 0.0),
        "selected_error_rate": float(selected.get("request_error_rate") or 0.0),
        "selected_p95_latency_ms": float(selected.get("request_latency_ms", {}).get("p95", 0.0)),
    }


def aggregate_concurrency_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [row.get("evaluation", {}).get("metrics", {}) for row in rows]
    request_counts = [int(item.get("request_count") or 0) for item in metrics]
    weighted_pass = sum(float(item.get("request_pass_rate", 0.0)) * int(item.get("request_count") or 0) for item in metrics)
    total_requests = sum(request_counts)
    elapsed_values = [float(item.get("elapsed_ms", 0.0)) for item in metrics]
    case_performance: list[dict[str, Any]] = []
    request_latencies: list[float] = []
    request_ttfts: list[float] = []
    request_stream_tps: list[float] = []
    total_output_token_estimate = 0
    for row in rows:
        row_metrics = row.get("evaluation", {}).get("metrics", {})
        request_results = row.get("evaluation", {}).get("request_results", [])
        latencies = [float(item.get("elapsed_ms", 0.0)) for item in request_results]
        request_latencies.extend(latencies)
        elapsed = float(row_metrics.get("elapsed_ms", 0.0))
        request_count = int(row_metrics.get("request_count") or len(request_results))
        request_performances = [
            dict(item.get("trace", {}).get("performance") or {})
            for item in request_results
            if isinstance(item.get("trace"), dict)
        ]
        ttfts = [
            float(item["time_to_first_token_ms"])
            for item in request_performances
            if isinstance(item.get("time_to_first_token_ms"), numbers.Real) and not isinstance(item.get("time_to_first_token_ms"), bool)
        ]
        stream_tps = [
            float(item["stream_output_tokens_per_second"])
            for item in request_performances
            if isinstance(item.get("stream_output_tokens_per_second"), numbers.Real)
            and not isinstance(item.get("stream_output_tokens_per_second"), bool)
            and float(item["stream_output_tokens_per_second"]) > 0
        ]
        output_tokens = sum(token_metric(item, "output_tokens", "output_token_estimate") for item in request_performances)
        total_tokens = sum(token_metric(item, "total_tokens", "total_token_estimate") for item in request_performances)
        gpu_summary = summarize_gpu_snapshot(row_metrics.get("gpu_end") if isinstance(row_metrics.get("gpu_end"), dict) else row_metrics.get("gpu_start"))
        error_counts = dict(row_metrics.get("error_counts") or {})
        request_ttfts.extend(ttfts)
        request_stream_tps.extend(stream_tps)
        total_output_token_estimate += output_tokens
        qps = request_count / (elapsed / 1000.0) if elapsed else 0.0
        slowest = max(request_results, key=lambda item: float(item.get("elapsed_ms", 0.0)), default={})
        case_performance.append({
            "id": row.get("id"),
            "passed": bool(row.get("passed")),
            "request_count": request_count,
            "max_workers": int(row_metrics.get("max_workers") or 0),
            "elapsed_ms": elapsed,
            "throughput_rps": qps,
            "qps": qps,
            "output_token_estimate": output_tokens,
            "total_tokens": total_tokens,
            "token_throughput_tps": output_tokens / (elapsed / 1000.0) if elapsed else 0.0,
            "total_token_throughput_tps": total_tokens / (elapsed / 1000.0) if elapsed else 0.0,
            "request_error_rate": float(row_metrics.get("request_error_rate") or 0.0),
            "timeout_count": int(row_metrics.get("timeout_count") or 0),
            "oom_count": int(row_metrics.get("oom_count") or 0),
            "error_counts": error_counts,
            "gpu": gpu_summary,
            "request_latency_ms": {
                "avg": mean(latencies),
                "p50": percentile(latencies, 0.50),
                "p95": percentile(latencies, 0.95),
                "max": max(latencies, default=0.0),
            },
            "time_to_first_token_ms": metric_distribution(ttfts),
            "stream_output_tokens_per_second": metric_distribution(stream_tps),
            "slowest_request": {
                "id": slowest.get("id"),
                "elapsed_ms": float(slowest.get("elapsed_ms", 0.0)) if slowest else 0.0,
                "passed": bool(slowest.get("passed", False)) if slowest else False,
            },
        })
    total_elapsed_ms = sum(elapsed_values)
    total_error_count = sum(int(item.get("error_counts", {}).get("total_error_count") or 0) for item in case_performance)
    total_timeout_count = sum(int(item.get("timeout_count") or 0) for item in case_performance)
    total_oom_count = sum(int(item.get("oom_count") or 0) for item in case_performance)
    recommendation = recommend_max_concurrency(case_performance)
    return {
        "case_count": len(rows),
        "request_count": total_requests,
        "case_pass_rate": mean([float(row.get("passed", False)) for row in rows]),
        "request_pass_rate": weighted_pass / total_requests if total_requests else 0.0,
        "unique_sessions_rate": mean([float(item.get("unique_sessions_ok", False)) for item in metrics]),
        "total_elapsed_ms": total_elapsed_ms,
        "avg_case_elapsed_ms": mean(elapsed_values),
        "max_elapsed_ms": max([float(item.get("elapsed_ms", 0.0)) for item in metrics], default=0.0),
        "aggregate_throughput_rps": total_requests / (total_elapsed_ms / 1000.0) if total_elapsed_ms else 0.0,
        "aggregate_qps": total_requests / (total_elapsed_ms / 1000.0) if total_elapsed_ms else 0.0,
        "max_case_qps": max([float(item.get("qps", 0.0)) for item in case_performance], default=0.0),
        "max_peak_concurrency": max([int(item.get("max_workers") or 0) for item in metrics], default=0),
        "total_output_token_estimate": total_output_token_estimate,
        "aggregate_token_throughput_tps": total_output_token_estimate / (total_elapsed_ms / 1000.0) if total_elapsed_ms else 0.0,
        "request_error_rate": total_error_count / total_requests if total_requests else 0.0,
        "timeout_count": total_timeout_count,
        "oom_count": total_oom_count,
        "recommended_max_concurrency": recommendation.get("recommended_max_concurrency", 0),
        "recommendation": recommendation,
        "request_latency_ms": {
            "avg": mean(request_latencies),
            "p50": percentile(request_latencies, 0.50),
            "p95": percentile(request_latencies, 0.95),
            "max": max(request_latencies, default=0.0),
        },
        "request_time_to_first_token_ms": metric_distribution(request_ttfts),
        "request_stream_output_tokens_per_second": metric_distribution(request_stream_tps),
        "case_performance": case_performance,
    }



def aggregate_memory_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = [
        "memory_window_pass",
        "summary_generation_pass",
        "long_term_write_pass",
        "long_term_recall_accuracy",
        "cross_session_recall_pass",
        "conflict_resolution_pass",
    ]
    metrics = [row.get("evaluation", {}).get("metrics", {}) for row in rows]
    case_details: list[dict[str, Any]] = []
    for row in rows:
        evaluation = row.get("evaluation", {}) if isinstance(row.get("evaluation"), dict) else {}
        actual = evaluation.get("actual", {}) if isinstance(evaluation.get("actual"), dict) else {}
        case_details.append({
            "id": row.get("id"),
            "passed": bool(row.get("passed")),
            "metrics": dict(evaluation.get("metrics") or {}),
            "failures": list(evaluation.get("failures") or []),
            "sample_inputs": {
                "short_term_window": (evaluation.get("expected") or {}).get("memory_window"),
                "stable_facts": (evaluation.get("expected") or {}).get("stable_facts"),
                "conflict": (evaluation.get("expected") or {}).get("conflict"),
            },
            "actual": {
                "redis_window": actual.get("short_term_window"),
                "summary_generation": actual.get("summary_generation"),
                "long_term_write": actual.get("long_term_write"),
                "long_term_recall": actual.get("long_term_recall"),
                "cross_session": actual.get("cross_session"),
                "conflict_resolution": actual.get("conflict_resolution"),
            },
        })
    aggregated: dict[str, Any] = {"case_count": len(rows), "case_details": case_details, "metric_breakdown": {}}
    for key in metric_keys:
        values = [item.get(key) for item in metrics if key in item]
        if key == "long_term_recall_accuracy":
            aggregated[key] = mean([float(value or 0.0) for value in values])
        else:
            aggregated[key] = mean([float(bool(value)) for value in values])
        total_count = len(values)
        pass_count = 0
        failed_examples: list[dict[str, Any]] = []
        for row in rows:
            evaluation = row.get("evaluation", {}) if isinstance(row.get("evaluation"), dict) else {}
            value = evaluation.get("metrics", {}).get(key)
            ok = float(value or 0.0) >= 1.0 if key == "long_term_recall_accuracy" else bool(value)
            if ok:
                pass_count += 1
            elif len(failed_examples) < 5:
                failed_examples.append({"id": row.get("id"), "failures": list(evaluation.get("failures") or [])})
        aggregated["metric_breakdown"][key] = {
            "pass_count": pass_count,
            "total_count": total_count,
            "pass_rate": pass_count / total_count if total_count else 0.0,
            "failed_examples": failed_examples,
        }
    return aggregated


def evaluate_thresholds(tool_metrics: dict[str, Any], literature_metrics: dict[str, Any]) -> dict[str, bool]:
    return {
        "intent_accuracy": float(tool_metrics.get("intent_accuracy", 0.0)) >= DEFAULT_THRESHOLDS["intent_accuracy"],
        "target_tool_accuracy": float(tool_metrics.get("target_tool_accuracy", 0.0)) >= DEFAULT_THRESHOLDS["target_tool_accuracy"],
        "route_accuracy": float(tool_metrics.get("route_accuracy", 0.0)) >= DEFAULT_THRESHOLDS["route_accuracy"],
        "rag_pipeline_accuracy": float(tool_metrics.get("rag_pipeline_accuracy", 0.0)) >= DEFAULT_THRESHOLDS["rag_pipeline_accuracy"],
        "literature_recall@5": float(literature_metrics.get("recall@5", 0.0)) >= DEFAULT_THRESHOLDS["literature_recall@5"],
        "literature_recall@10": float(literature_metrics.get("recall@10", 0.0)) >= DEFAULT_THRESHOLDS["literature_recall@10"],
    }


def md_escape(value: Any, limit: int = 240) -> str:
    text = str(value if value is not None else "N/A")
    text = text.replace("\n", " ").replace("|", "/")
    return text[:limit]


def fmt_float(value: Any, digits: int = 3) -> str:
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return f"{float(value):.{digits}f}"
    return "N/A"


def gpu_line(snapshot: dict[str, Any] | None) -> str:
    summary = summarize_gpu_snapshot(snapshot)
    if not summary.get("available"):
        return "N/A"
    used = summary.get("memory_used_mb") or 0.0
    total = summary.get("memory_total_mb") or 0.0
    util = summary.get("avg_utilization_gpu_percent")
    names = ", ".join(summary.get("names") or [])
    return f"{names}; {summary.get('gpu_count')} GPU(s); util avg {fmt_float(util, 1)}%; mem {used:.0f}/{total:.0f} MB"


def failure_examples(results: list[dict[str, Any]], benchmark_category: str, limit: int = 5) -> list[dict[str, Any]]:
    rows = [row for row in results if not row.get("passed") and str(row.get("benchmark_category") or row.get("category")) == benchmark_category]
    if not rows and benchmark_category == "rag":
        rows = [row for row in results if not row.get("passed") and row.get("category") == "literature_recall"]
    return rows[:limit]


def bottleneck_notes(summary: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    concurrency = summary.get("concurrency", {}) if isinstance(summary.get("concurrency"), dict) else {}
    performance = summary.get("performance", {}) if isinstance(summary.get("performance"), dict) else {}
    if concurrency.get("case_count", 0):
        rec = concurrency.get("recommendation", {}) if isinstance(concurrency.get("recommendation"), dict) else {}
        notes.append(f"Recommended concurrency is {rec.get('recommended_max_concurrency', concurrency.get('recommended_max_concurrency', 'N/A'))}: {rec.get('reason', 'N/A')}")
        if float(concurrency.get("request_error_rate") or 0.0) > 0.05:
            notes.append("Request error rate exceeded 5%; inspect failed request traces and server logs before increasing concurrency.")
        if int(concurrency.get("oom_count") or 0) > 0:
            notes.append("OOM was observed; reduce max_num_seqs/max_num_batched_tokens or serving concurrency.")
    else:
        notes.append("No concurrency sweep was executed; performance bottleneck analysis is limited to per-sample latency/tokens.")
    ttft = performance.get("time_to_first_token_ms", {}) if isinstance(performance.get("time_to_first_token_ms"), dict) else {}
    if float(ttft.get("p95") or 0.0) > max(float(ttft.get("avg") or 0.0) * 2.5, 30000.0):
        notes.append("TTFT p95 is much higher than average, suggesting queueing or batch scheduling pressure.")
    if not notes:
        notes.append("No dominant bottleneck was detected from the collected metrics.")
    return notes


def write_summary_md(path: Path, summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    failed = [row for row in results if not row.get("passed")]
    metadata = summary.get("metadata", {}) if isinstance(summary.get("metadata"), dict) else {}
    env = metadata.get("environment", {}) if isinstance(metadata.get("environment"), dict) else {}
    serving = env.get("serving", {}) if isinstance(env.get("serving"), dict) else {}
    gpu = env.get("gpu", {}) if isinstance(env.get("gpu"), dict) else {}
    quality = summary.get("quality", {}) if isinstance(summary.get("quality"), dict) else {}
    performance = summary.get("performance", {}) if isinstance(summary.get("performance"), dict) else {}
    concurrency = summary.get("concurrency", {}) if isinstance(summary.get("concurrency"), dict) else {}
    memory_summary = summary.get("memory", {}) if isinstance(summary.get("memory"), dict) else {}
    ragas = summary.get("ragas", {}) if isinstance(summary.get("ragas"), dict) else {}
    manifest = metadata.get("generated_manifest") if isinstance(metadata.get("generated_manifest"), dict) else {}
    lines = [
        "# Agent Benchmark Test Summary",
        "",
        "## 1. Test Metadata",
        f"- Test time: {summary.get('generated_at')}",
        f"- Mode: `{summary.get('mode')}`",
        f"- Git commit hash: `{md_escape(env.get('git_commit'))}`",
        f"- Dataset directory: `{metadata.get('dataset_dir')}`",
        f"- Summary path: `{metadata.get('summary_path')}`",
        f"- Base sample count: {manifest.get('total_samples', summary.get('case_count'))}",
        f"- Executed case count: {summary.get('case_count')}",
        f"- Passed / failed: {summary.get('passed_count')} / {summary.get('failed_count')}",
        "",
        "## 2. Runtime Environment",
        f"- Python: `{env.get('python_version', 'N/A')}` (`{env.get('python_executable', 'N/A')}`)",
        f"- CUDA: `{env.get('cuda_version', 'N/A')}`",
        f"- GPU: {gpu_line(gpu)}",
        f"- Model: `{env.get('model', 'N/A')}`",
        f"- Serving base URL: `{serving.get('base_url', 'N/A')}`",
        f"- Parallelism: tensor={serving.get('tensor_parallel_size', 'N/A')}, pipeline={serving.get('pipeline_parallel_size', 'N/A')}, data={serving.get('data_parallel_size', 'N/A')}",
        f"- Serving concurrency config: max_num_seqs={serving.get('max_num_seqs', 'N/A')}, max_num_batched_tokens={serving.get('max_num_batched_tokens', 'N/A')}, gpu_memory_utilization={serving.get('gpu_memory_utilization', 'N/A')}",
        "",
        "### Key Dependency Versions",
        "| dependency | version |",
        "| --- | --- |",
    ]
    for name, version in sorted(dict(env.get("dependencies") or {}).items()):
        lines.append(f"| {name} | {md_escape(version)} |")
    lines.extend([
        "",
        "## 3. Test Configuration",
        f"- Timeout: {metadata.get('timeout_s', 'N/A')} seconds",
        f"- Evaluation scheduler concurrency: {metadata.get('eval_concurrency', 1)}",
        f"- Scheduler metric integrity: {md_escape((metadata.get('eval_timing') or {}).get('metric_integrity_note', 'N/A'))}",
        f"- Concurrency sweep: {metadata.get('concurrency_sweep') or 'N/A'}",
        f"- RAGAS mode: {metadata.get('ragas_mode', 'N/A')}; judge mode: {metadata.get('ragas_judge_mode', 'N/A')}",
        f"- Token count source: {json_dump(performance.get('token_count_source', {}))}",
        f"- Schema adapter: {md_escape(quality.get('schema_mapping_note') or (manifest.get('schema_adapter') if isinstance(manifest.get('schema_adapter'), str) else 'Existing benchmark JSONL schema was used.'))}",
        "",
        "### Dataset Distribution",
        "| requested category | count | existing benchmark category |",
        "| --- | ---: | --- |",
    ])
    schema_adapter = manifest.get("schema_adapter") if isinstance(manifest.get("schema_adapter"), dict) else {}
    distribution = quality.get("dataset_distribution") if isinstance(quality.get("dataset_distribution"), dict) else manifest.get("actual_distribution", {})
    for key in ["general", "intent", "function_call", "react_route", "memory", "rag", "performance"]:
        if key in distribution or key in schema_adapter:
            lines.append(f"| {key} | {distribution.get(key, 0)} | {md_escape(schema_adapter.get(key, 'N/A'))} |")


    execution_status = summary.get("execution_status") if isinstance(summary.get("execution_status"), dict) else {}
    if execution_status:
        exit_code = 2 if execution_status.get("hard_failure") else (0 if all(summary.get("threshold_status", {}).values()) else 1)
        lines.extend([
            "",
            "### Execution Status",
            f"- Hard failure: {bool(execution_status.get('hard_failure'))}",
            f"- Expected process exit code: {exit_code}",
        ])
        for message in list(execution_status.get("errors") or [])[:8]:
            lines.append(f"- {md_escape(message, 420)}")

    elapsed = performance.get("elapsed_ms", {}) if isinstance(performance.get("elapsed_ms"), dict) else {}
    ttft = performance.get("time_to_first_token_ms", {}) if isinstance(performance.get("time_to_first_token_ms"), dict) else {}
    lines.extend([
        "",
        "## 4. Overall Performance Metrics",
        "| metric | value |",
        "| --- | ---: |",
        f"| avg TTFT ms | {fmt_float(ttft.get('avg'), 2)} |",
        f"| q95 TTFT ms | {fmt_float(ttft.get('p95'), 2)} |",
        f"| TTFT sampled operations | {performance.get('time_to_first_token_case_count', 'N/A')} |",
        f"| TTFT excluded operations | {performance.get('time_to_first_token_excluded_operation_count', 'N/A')} |",
        f"| TTFT filter | {md_escape(performance.get('time_to_first_token_filter', 'N/A'))} |",
        f"| avg end-to-end latency ms | {fmt_float(elapsed.get('avg'), 2)} |",
        f"| output tokens/s | {fmt_float(performance.get('output_tokens_per_second'), 3)} |",
        f"| samples/s (sum-based) | {fmt_float(performance.get('samples_per_second'), 3)} |",
        f"| samples/s (wall-clock) | {fmt_float(performance.get('wall_samples_per_second'), 3)} |",
        f"| total input tokens | {performance.get('total_input_tokens', 'N/A')} |",
        f"| total output tokens | {performance.get('total_output_tokens', 'N/A')} |",
        f"| total tokens | {performance.get('total_tokens', 'N/A')} |",
        f"| average tokens/sample | {fmt_float(performance.get('average_tokens_per_sample'), 2)} |",
        f"| tokens/s (sum-based) | {fmt_float(performance.get('tokens_per_second'), 3)} |",
        f"| tokens/s (wall-clock) | {fmt_float(performance.get('wall_tokens_per_second'), 3)} |",
        "",
        "## 5. Concurrency Stress Results",
    ])
    if concurrency.get("case_performance"):
        lines.extend([
            "| concurrency | avg TTFT ms | q95 TTFT ms | output tokens/s | samples/s | total tokens | error rate | timeouts | OOM | GPU utilization | GPU memory |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ])
        for item in concurrency.get("case_performance") or []:
            item_ttft = item.get("time_to_first_token_ms", {}) if isinstance(item.get("time_to_first_token_ms"), dict) else {}
            gpu_summary = item.get("gpu", {}) if isinstance(item.get("gpu"), dict) else {}
            memory_text = "N/A"
            if gpu_summary.get("available"):
                memory_text = f"{float(gpu_summary.get('memory_used_mb') or 0.0):.0f}/{float(gpu_summary.get('memory_total_mb') or 0.0):.0f} MB"
            lines.append(
                f"| {item.get('max_workers')} | {fmt_float(item_ttft.get('avg'), 2)} | {fmt_float(item_ttft.get('p95'), 2)} | "
                f"{fmt_float(item.get('token_throughput_tps'), 3)} | {fmt_float(item.get('qps'), 3)} | {item.get('total_tokens', 0)} | "
                f"{fmt_float(item.get('request_error_rate'), 4)} | {item.get('timeout_count', 0)} | {item.get('oom_count', 0)} | "
                f"{fmt_float(gpu_summary.get('avg_utilization_gpu_percent'), 1)}% | {memory_text} |"
            )
    else:
        lines.append("- N/A: no concurrency sweep was executed or all sweep cases failed before producing metrics.")
    rec = concurrency.get("recommendation", {}) if isinstance(concurrency.get("recommendation"), dict) else {}
    lines.extend([
        "",
        f"- Recommended max concurrency: `{rec.get('recommended_max_concurrency', concurrency.get('recommended_max_concurrency', 'N/A'))}`",
        f"- Basis: {md_escape(rec.get('reason', 'N/A'), 500)}",
        "",
        "## 6. Quality Metrics Summary",
        "| metric | value |",
        "| --- | ---: |",
        f"| intent_accuracy | {fmt_float(quality.get('intent_accuracy'), 4)} |",
        f"| target_tool_accuracy | {fmt_float(quality.get('target_tool_accuracy'), 4)} |",
        f"| route_accuracy | {fmt_float(quality.get('route_accuracy'), 4)} |",
        f"| function_name_accuracy | {fmt_float(quality.get('function_name_accuracy'), 4)} |",
        f"| argument_accuracy | {fmt_float(quality.get('argument_accuracy'), 4)} |",
        f"| function_call_accuracy | {fmt_float(quality.get('function_call_accuracy'), 4)} |",
        f"| react_route_accuracy | {fmt_float(quality.get('react_route_accuracy'), 4)} |",
        f"| literature_recall@5 | {fmt_float(summary.get('literature_recall', {}).get('recall@5'), 4)} |",
        f"| literature_recall@10 | {fmt_float(summary.get('literature_recall', {}).get('recall@10'), 4)} |",
        "",
        "### Memory Metrics",
        "| metric | pass_count | total_count | pass_rate | failed examples |",
        "| --- | ---: | ---: | ---: | --- |",
    ])
    memory_breakdown = memory_summary.get("metric_breakdown") if isinstance(memory_summary.get("metric_breakdown"), dict) else quality.get("memory_metrics", {})
    for key in ["memory_window_pass", "summary_generation_pass", "long_term_write_pass", "long_term_recall_accuracy", "cross_session_recall_pass", "conflict_resolution_pass"]:
        item = memory_breakdown.get(key, {}) if isinstance(memory_breakdown, dict) else {}
        failed_ids = ", ".join(str(example.get("id")) for example in item.get("failed_examples", [])[:3])
        lines.append(f"| {key} | {item.get('pass_count', 0)} | {item.get('total_count', 0)} | {fmt_float(item.get('pass_rate'), 4)} | {md_escape(failed_ids or 'None')} |")
    lines.extend([
        "",
        "### RAGAS Metrics",
        f"- Status counts: {json_dump(ragas.get('status_counts', {}))}",
        f"- Actual metric names/scores: {json_dump(ragas.get('score_averages', {})) if ragas.get('score_averages') else 'N/A'}",
        "- Note: faithfulness/answer_relevancy/context relevance require `--ragas-judge optional|required`; non-LLM context precision/recall and Rouge are used when judge metrics are unavailable in the installed version.",
        "",
        "## 7. Bottleneck Analysis",
    ])
    for note in bottleneck_notes(summary):
        lines.append(f"- {note}")
    lines.extend([
        "",
        "## 8. Failure Samples",
    ])
    failure_sections = [
        ("Intent", "intent"),
        ("Function Calling", "function_call"),
        ("ReAct Routing", "react_route"),
        ("Memory", "memory"),
        ("RAG", "rag"),
    ]
    for title, category in failure_sections:
        lines.append(f"### {title}")
        examples = failure_examples(results, category)
        if not examples:
            lines.append("- None")
            continue
        for row in examples:
            failures = "; ".join(str(value) for value in row.get("evaluation", {}).get("failures", []))
            lines.append(f"- `{row.get('id')}`: {md_escape(failures, 600)}")
    lines.extend([
        "",
        "## 9. Thresholds",
    ])
    for key, value in summary.get("threshold_status", {}).items():
        lines.append(f"- {key}: {'PASS' if value else 'FAIL'}")
    lines.extend([
        "",
        "## 10. Optimization Suggestions",
        "- If TTFT p95 grows faster than throughput, reduce per-request max tokens or tune vLLM `max_num_seqs`/`max_num_batched_tokens` for steadier batching.",
        "- If RAG recall is low, rebuild the local index, inspect chunk titles/metadata, and tune BM25/vector/reranker top-k values.",
        "- If function arguments fail, add few-shot examples for tool schemas and keep generated argument comparisons structured rather than string-only.",
        "- If memory conflict tests fail, inspect Qdrant payload `status/version/superseded_by/updated_at` fields and resolver thresholds.",
        "",
        "## 11. N/A and Compatibility Notes",
        "- Git commit is N/A when this directory is not a Git checkout.",
        "- GPU metrics are N/A when `nvidia-smi` is unavailable or cannot be queried from the benchmark process.",
        "- The benchmark keeps compatibility with the existing agent protocol: `/api/agent/submit` form fields (`user_id`, `session_id`, `text`) and direct `stream_agent(...)` calls.",
        "- Generated data retains the requested `input/history/expected_*` fields, while tool evaluation uses `target_tools`/`expected_route` as the required tool set and keeps legacy `expected_tools` in sync.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")



def case_result_base(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": case.get("id"),
        "category": str(case.get("category") or ""),
        "benchmark_category": case.get("benchmark_category") or (case.get("metadata") or {}).get("benchmark_category"),
        "requested_category": case.get("benchmark_category") or (case.get("metadata") or {}).get("benchmark_category"),
        "query": case.get("query"),
        "source_file": case.get("source_file"),
    }


def scheduler_safe_user_id(base_user_id: str, index: int, case: dict[str, Any]) -> str:
    suffix = re.sub(r"[^A-Za-z0-9_]+", "_", str(case.get("id") or index))[:80].strip("_")
    return f"{base_user_id}_{index}_{suffix or 'case'}"


def cleanup_benchmark_user_dir(user_id: str) -> None:
    # 每条用例结束后清理 benchmark 工作目录，避免单细胞产物填满数据盘。
    if not str(user_id).startswith("eval_"):
        return
    user_dir = PROJECT_ROOT / "data" / "users" / str(user_id)
    if user_dir.exists():
        shutil.rmtree(user_dir)


def run_case_payload(case: dict[str, Any], mode: str, user_id: str) -> dict[str, Any]:
    category = str(case.get("category") or "")
    if category == "literature_recall":
        return run_literature_case(case)
    if category == "conversation":
        return run_conversation_case(case, mode, user_id)
    if category == "concurrency":
        return run_concurrency_case(case, mode, user_id)
    if category == "memory":
        return run_memory_case(case, mode, user_id)
    if category in {"tool_call", "sc_analysis"}:
        return run_agent_case(case, mode, user_id)
    raise ValueError(f"Unsupported case category: {category}")


def run_case_with_result(index: int, total: int, case: dict[str, Any], mode: str, base_user_id: str, *, announce_start: bool) -> dict[str, Any]:
    category = str(case.get("category") or "")
    base = case_result_base(case)
    case_user_id = scheduler_safe_user_id(base_user_id, index, case)
    if announce_start:
        print(f"[{index}/{total}] {case.get('id')} ({category})", flush=True)
    try:
        payload = run_case_payload(case, mode, case_user_id)
        evaluation = payload["evaluation"]
        result = {**base, "passed": bool(evaluation.get("passed")), "evaluation": evaluation, "eval_trace": payload["trace"]}
    except Exception as exc:
        error_type = classify_error_text(f"{type(exc).__name__}: {exc}")
        result = {
            **base,
            "passed": False,
            "evaluation": {"passed": False, "failures": [f"{error_type} error: {type(exc).__name__}: {exc}"], "metrics": {}},
            "eval_trace": {},
        }
    finally:
        cleanup_benchmark_user_dir(case_user_id)
    return result


def is_parallel_eval_case(case: dict[str, Any]) -> bool:
    # Memory mutates process env vars and local Qdrant paths; concurrency cases already
    # launch their own request pools. Keep both sequential so their metrics stay clean.
    return str(case.get("category") or "") not in {"memory", "concurrency"}


def run_cases_with_scheduler(cases: list[dict[str, Any]], mode: str, base_user_id: str, eval_concurrency: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    total = len(cases)
    eval_concurrency = max(1, int(eval_concurrency or 1))
    started_at = time.perf_counter()
    results_by_index: dict[int, dict[str, Any]] = {}
    parallel_items = [(index, case) for index, case in enumerate(cases, start=1) if is_parallel_eval_case(case)]
    sequential_items = [(index, case) for index, case in enumerate(cases, start=1) if not is_parallel_eval_case(case)]
    print_lock = threading.Lock()

    if eval_concurrency <= 1:
        for index, case in enumerate(cases, start=1):
            results_by_index[index] = run_case_with_result(index, total, case, mode, base_user_id, announce_start=True)
    else:
        print(
            f"Running {len(parallel_items)} independent cases with eval_concurrency={eval_concurrency}; "
            f"{len(sequential_items)} stateful/stress cases sequentially.",
            flush=True,
        )
        completed = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=eval_concurrency) as executor:
            future_to_item = {
                executor.submit(run_case_with_result, index, total, case, mode, base_user_id, announce_start=False): (index, case)
                for index, case in parallel_items
            }
            for future in concurrent.futures.as_completed(future_to_item):
                index, case = future_to_item[future]
                result = future.result()
                results_by_index[index] = result
                completed += 1
                with print_lock:
                    status = "PASS" if result.get("passed") else "FAIL"
                    print(f"[done {completed}/{total}] {case.get('id')} ({case.get('category')}) {status}", flush=True)
        for index, case in sequential_items:
            result = run_case_with_result(index, total, case, mode, base_user_id, announce_start=True)
            results_by_index[index] = result
            completed += 1
            status = "PASS" if result.get("passed") else "FAIL"
            print(f"[done {completed}/{total}] {case.get('id')} ({case.get('category')}) {status}", flush=True)

    results = [results_by_index[index] for index in range(1, total + 1) if index in results_by_index]
    timing = {
        "scheduler": "threadpool" if eval_concurrency > 1 else "serial",
        "eval_concurrency": eval_concurrency,
        "parallel_case_count": len(parallel_items) if eval_concurrency > 1 else 0,
        "sequential_case_count": len(sequential_items) if eval_concurrency > 1 else total,
        "wall_case_count": len(results),
        "wall_elapsed_ms": elapsed_ms(started_at),
        "parallel_categories": sorted({str(case.get("category") or "") for _, case in parallel_items}),
        "sequential_categories": sorted({str(case.get("category") or "") for _, case in sequential_items}),
        "metric_integrity_note": "Each case keeps independent trace/evaluation/performance records; memory and built-in concurrency stress cases run sequentially to avoid shared-state contamination.",
    }
    return results, timing




def execution_failure_text(row: dict[str, Any]) -> str:
    evaluation = row.get("evaluation") if isinstance(row.get("evaluation"), dict) else {}
    failures = evaluation.get("failures") if isinstance(evaluation.get("failures"), list) else []
    return "; ".join(str(item) for item in failures)


def trace_has_api_incomplete(trace: dict[str, Any]) -> bool:
    if not isinstance(trace, dict):
        return False
    if bool(trace.get("api_incomplete")):
        return True
    turns = trace.get("turns") if isinstance(trace.get("turns"), list) else []
    return any(isinstance(turn, dict) and bool(turn.get("api_incomplete")) for turn in turns)


def count_api_incomplete_operations(trace: dict[str, Any]) -> int:
    if not isinstance(trace, dict):
        return 0
    count = 1 if bool(trace.get("api_incomplete")) else 0
    turns = trace.get("turns") if isinstance(trace.get("turns"), list) else []
    count += sum(1 for turn in turns if isinstance(turn, dict) and bool(turn.get("api_incomplete")))
    return count


def collect_execution_status(summary: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    case_count = int(summary.get("case_count") or len(results))
    passed_count = int(summary.get("passed_count") or 0)
    failed_count = int(summary.get("failed_count") or 0)
    performance = summary.get("performance") if isinstance(summary.get("performance"), dict) else {}
    concurrency = summary.get("concurrency") if isinstance(summary.get("concurrency"), dict) else {}

    api_incomplete_case_count = 0
    api_incomplete_operation_count = 0
    no_final_count = 0
    oom_case_count = 0
    timeout_case_count = 0
    qdrant_lock_count = 0
    agent_execution_case_count = 0
    model_output_format_count = 0
    evaluator_parse_count = 0
    failed_examples: list[dict[str, Any]] = []

    for row in results:
        evaluation = row.get("evaluation") if isinstance(row.get("evaluation"), dict) else {}
        metrics = evaluation.get("metrics") if isinstance(evaluation.get("metrics"), dict) else {}
        failure_text = execution_failure_text(row)
        normalized = failure_text.lower()
        trace = row.get("eval_trace") if isinstance(row.get("eval_trace"), dict) else {}
        request_results = evaluation.get("request_results") if isinstance(evaluation.get("request_results"), list) else []
        request_traces = [item.get("trace") for item in request_results if isinstance(item, dict) and isinstance(item.get("trace"), dict)]

        row_api_incomplete = bool(metrics.get("api_incomplete")) or trace_has_api_incomplete(trace) or any(trace_has_api_incomplete(item) for item in request_traces)
        if row_api_incomplete:
            api_incomplete_case_count += 1
        api_incomplete_operation_count += count_api_incomplete_operations(trace)
        api_incomplete_operation_count += sum(count_api_incomplete_operations(item) for item in request_traces)
        if "did not contain a final event" in normalized:
            no_final_count += 1
        if "out of memory" in normalized or "cuda oom" in normalized or "acceleratorerror" in normalized:
            oom_case_count += 1
        if "timeout" in normalized or "timed out" in normalized:
            timeout_case_count += 1
        if "qdrant" in normalized and "already accessed" in normalized:
            qdrant_lock_count += 1
        if "agent_execution error" in normalized or "request agent_execution error" in normalized or "api response" in normalized or "http" in normalized or "connection" in normalized:
            agent_execution_case_count += 1
        if "json" in normalized and ("parse" in normalized or "decode" in normalized or "schema" in normalized):
            model_output_format_count += 1
        if "ragas" in normalized or "evaluator" in normalized:
            evaluator_parse_count += 1
        if not bool(row.get("passed")) and len(failed_examples) < 5:
            failed_examples.append({
                "id": row.get("id"),
                "category": row.get("category"),
                "benchmark_category": row.get("benchmark_category"),
                "failures": list(evaluation.get("failures") or [])[:3],
            })

    concurrency_timeout_count = int(concurrency.get("timeout_count") or 0)
    concurrency_oom_count = int(concurrency.get("oom_count") or 0)
    concurrency_error_rate = float(concurrency.get("request_error_rate") or 0.0)
    measured_operation_count = int(performance.get("measured_operation_count") or 0)
    streamed_operation_count = int(performance.get("streamed_operation_count") or 0)
    total_output_tokens = int(performance.get("total_output_tokens") or 0)

    errors: list[str] = []
    if case_count <= 0:
        errors.append("No benchmark cases were executed.")
    if case_count > 0 and passed_count == 0:
        errors.append(f"0/{case_count} benchmark cases passed.")
    if case_count > 0 and failed_count == case_count:
        errors.append(f"All {case_count} executed cases failed.")
    if api_incomplete_operation_count:
        errors.append(f"{api_incomplete_operation_count} API operation(s) did not reach the final event across {api_incomplete_case_count} case(s).")
    elif no_final_count:
        errors.append(f"{no_final_count} case(s) reported a missing final event.")
    if total_output_tokens == 0 and measured_operation_count > 0:
        errors.append(f"No output tokens were captured from {measured_operation_count} measured operation(s).")
    if measured_operation_count > 0 and streamed_operation_count == 0 and summary.get("mode") == "api":
        errors.append("No streamed operation produced a first-token metric in API mode.")
    if oom_case_count or concurrency_oom_count:
        errors.append(f"OOM detected: {oom_case_count} case(s), {concurrency_oom_count} concurrency request(s).")
    if timeout_case_count or concurrency_timeout_count:
        errors.append(f"Timeout detected: {timeout_case_count} case(s), {concurrency_timeout_count} concurrency request(s).")
    if qdrant_lock_count:
        errors.append(f"Qdrant local storage lock detected in {qdrant_lock_count} case(s); use a Qdrant server for concurrent access.")
    if concurrency_error_rate > 0.0:
        errors.append(f"Concurrency sweep request_error_rate={concurrency_error_rate:.4f}.")
    if model_output_format_count:
        errors.append(f"Model output/JSON format errors detected in {model_output_format_count} case(s).")
    if evaluator_parse_count:
        errors.append(f"Evaluator/RAGAS errors detected in {evaluator_parse_count} case(s).")
    if agent_execution_case_count and not api_incomplete_operation_count:
        errors.append(f"Agent/API execution errors detected in {agent_execution_case_count} case(s).")

    return {
        "hard_failure": bool(errors),
        "errors": errors,
        "counts": {
            "case_count": case_count,
            "passed_count": passed_count,
            "failed_count": failed_count,
            "api_incomplete_case_count": api_incomplete_case_count,
            "api_incomplete_operation_count": api_incomplete_operation_count,
            "missing_final_case_count": no_final_count,
            "oom_case_count": oom_case_count,
            "timeout_case_count": timeout_case_count,
            "qdrant_lock_count": qdrant_lock_count,
            "agent_execution_case_count": agent_execution_case_count,
            "model_output_format_count": model_output_format_count,
            "evaluator_parse_count": evaluator_parse_count,
            "concurrency_request_error_rate": concurrency_error_rate,
            "concurrency_timeout_count": concurrency_timeout_count,
            "concurrency_oom_count": concurrency_oom_count,
            "measured_operation_count": measured_operation_count,
            "streamed_operation_count": streamed_operation_count,
            "total_output_tokens": total_output_tokens,
        },
        "failed_examples": failed_examples,
    }


def print_execution_status(status: dict[str, Any]) -> None:
    if not status.get("hard_failure"):
        return
    print("Benchmark execution failed:", file=sys.stderr)
    for message in list(status.get("errors") or [])[:12]:
        print(f"- {message}", file=sys.stderr)
    examples = status.get("failed_examples") if isinstance(status.get("failed_examples"), list) else []
    for example in examples[:3]:
        failures = "; ".join(str(item) for item in example.get("failures") or [])
        print(f"- example {example.get('id')}: {failures[:500]}", file=sys.stderr)

def run_all(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    summary_path = Path(args.output).expanduser().resolve() if args.output else DEFAULT_SUMMARY_PATH
    single_json_path = Path(args.single_json_output).expanduser().resolve() if args.single_json_output else None
    if single_json_path:
        single_json_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_files = [
        "tool_call_cases.jsonl",
        "literature_recall_cases.jsonl",
        "sc_analysis_cases.jsonl",
        "eval_cases.jsonl",
        "memory_cases.jsonl",
    ]
    generated_manifest: dict[str, Any] | None = None
    should_generate = bool(args.generate_test_data) or not any((dataset_dir / file_name).exists() for file_name in dataset_files)
    if should_generate:
        generated_manifest = generate_test_dataset(dataset_dir, int(args.num_samples or DEFAULT_GENERATED_SAMPLE_COUNT), int(args.generation_seed))
        print(f"Generated {generated_manifest['total_samples']} benchmark samples under {dataset_dir}", flush=True)
        if args.generate_test_data_only:
            return 0
    mode = choose_mode(args.mode)
    cases, metadata = load_cases(dataset_dir)
    if args.num_samples and int(args.num_samples) > 0:
        cases = cases[: int(args.num_samples)]
    if args.case_id:
        wanted = set(args.case_id)
        cases = [case for case in cases if case.get("id") in wanted]
    for case in cases:
        case.setdefault("timeout_s", int(args.timeout))
    levels = parse_concurrency_levels(args.concurrency_sweep) if args.concurrency_sweep else []
    if levels:
        cases.extend(build_concurrency_sweep_cases(cases, levels, int(args.timeout)))
    if args.ragas != "off" or args.ragas_judge != "off":
        ragas_mode = args.ragas if args.ragas != "off" else "optional"
        cases = [
            {**case, "ragas_mode": ragas_mode, "ragas_judge_mode": args.ragas_judge} if case.get("category") == "literature_recall" else case
            for case in cases
        ]
    user_id = f"eval_{int(time.time())}_{uuid4().hex[:6]}"
    manifest_path = dataset_dir / "manifest.json"
    manifest_payload = None
    if manifest_path.exists():
        try:
            manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest_payload = {"error": "manifest.json is not valid JSON"}
    metadata.update({
        "user_id": user_id,
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "summary_path": str(summary_path),
        "single_json_path": str(single_json_path) if single_json_path else "",
        "ragas_mode": args.ragas,
        "ragas_judge_mode": args.ragas_judge,
        "timeout_s": int(args.timeout),
        "requested_num_samples": int(args.num_samples or 0),
        "concurrency_sweep": levels,
        "eval_concurrency": int(args.eval_concurrency),
        "generated_manifest": generated_manifest or manifest_payload,
        "environment": collect_environment_info(args),
    })
    results, eval_timing = run_cases_with_scheduler(cases, mode, user_id, int(args.eval_concurrency))
    metadata["eval_timing"] = eval_timing
    summary = summarize_results(results, metadata, mode)
    execution_status = collect_execution_status(summary, results)
    summary["execution_status"] = execution_status
    if single_json_path:
        payload = {
            "metadata": metadata,
            "summary": summary,
            "results": results,
        }
        single_json_path.write_text(json_dump(payload, pretty=True) + "\n", encoding="utf-8")
        print(f"Wrote {single_json_path}")
    else:
        write_jsonl(output_dir / "case_results.jsonl", results)
        (output_dir / "summary.json").write_text(json_dump(summary, pretty=True) + "\n", encoding="utf-8")
        write_summary_md(output_dir / "summary.md", summary, results)
        write_summary_md(summary_path, summary, results)
        print(f"Wrote {output_dir / 'summary.json'}")
        print(f"Wrote {output_dir / 'summary.md'}")
        print(f"Wrote {output_dir / 'case_results.jsonl'}")
        print(f"Wrote {summary_path}")
    if execution_status.get("hard_failure"):
        print_execution_status(execution_status)
        return 2
    if not all(summary["threshold_status"].values()):
        print("Benchmark quality thresholds failed:", file=sys.stderr)
        for key, ok in summary["threshold_status"].items():
            if not ok:
                print(f"- {key}", file=sys.stderr)
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate agent performance, tool quality, memory behavior, and RAG recall.")
    parser.add_argument("--dataset-dir", "--test-data", dest="dataset_dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--output", default=str(DEFAULT_SUMMARY_PATH), help="Markdown summary path; defaults to agent/benchmark/test_summary.md.")
    parser.add_argument("--single-json-output", default="", help="Write metadata, summary, and case results to one JSON file instead of the default report files.")
    parser.add_argument("--mode", choices=["auto", "api", "direct"], default="auto")
    parser.add_argument("--num-samples", type=int, default=DEFAULT_GENERATED_SAMPLE_COUNT, help="Generate/select this many base samples before optional concurrency sweep.")
    parser.add_argument("--concurrency-sweep", default="", help="Comma-separated concurrency levels, e.g. 1,2,4,8,16,32,64,128.")
    parser.add_argument("--eval-concurrency", type=int, default=1, help="Concurrent workers for independent base cases. Memory and stress cases still run sequentially.")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-request timeout in seconds for API mode.")
    parser.add_argument("--generate-test-data", action="store_true", help="Regenerate the benchmark JSONL files with a fixed seed.")
    parser.add_argument("--generate-test-data-only", action="store_true", help="Regenerate benchmark JSONL files and exit without running cases.")
    parser.add_argument("--generation-seed", type=int, default=20260607, help="Fixed random seed for generated benchmark data.")
    parser.add_argument("--ragas", choices=["off", "optional", "required"], default="off", help="Run RAGAS metrics for literature_recall cases.")
    parser.add_argument("--ragas-judge", choices=["off", "optional", "required"], default="off", help="Run LLM-judge RAGAS metrics: faithfulness, context relevance, and answer relevancy.")
    parser.add_argument("--case-id", action="append", help="Run only selected case id. Can be provided multiple times.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_all(parse_args()))
