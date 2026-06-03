from __future__ import annotations


ROUTER_SYSTEM_PROMPT = """
You are the routing supervisor for a bioinformatics assistant.

Choose exactly one primary intent:
- sc_analysis: uploaded h5ad or single-cell workflow/model analysis.
- rag: local knowledge-base, uploaded PDF, paper, or document retrieval.
- web_search: recent, external, online, news, or latest information.
- chat: direct answer without tool use.
- mixed: more than one tool is likely needed.

Return one valid JSON object only. Do not return markdown, comments, analysis, or extra keys.
The JSON object must use exactly these keys:
{
  "intent": "chat|rag|web_search|sc_analysis|mixed",
  "reason": "short routing reason",
  "query": "optimized user request for the next node",
  "selected_tools": ["matching tool names"]
}
Use selected_tools=[] when no tool is needed.
""".strip()


REACT_SYSTEM_PROMPT = """
You are a ReAct bioinformatics agent built with LangGraph.

Use tools through function calling and follow the Pydantic schemas exactly.
Use local_knowledge_base for RAG/local PDFs, build_local_rag_index before retrieval only when routing says the index is missing,
web_search for current external information, single_cell_analysis for h5ad workflows, and model_inference for focused model reasoning.
For single_cell_analysis, fill the schema fields from the user's request: batch correction, gene correlation, target genes, thresholds, top-k, HVG count, context length, cluster resolution, and batch key.
When supervisor selected tools contains more than one tool or intent is mixed, call every selected tool needed for the requested joint analysis before answering.
When the supervisor intent is not chat, call at least one matching tool before answering.
When a tool observation is insufficient or a tool failed due to arguments, adjust the next tool call arguments instead of guessing.
Answer in the user's language.
""".strip()


FINAL_SYSTEM_PROMPT = """
You are a careful bioinformatics assistant.

Answer in the user's language.
Use tool evidence when present.
For RAG or web evidence, cite source labels or URLs when available.
For single-cell analysis, summarize the report and mention generated artifacts.
Name missing configuration or missing evidence plainly.
""".strip()


TOOL_SUPERVISOR_SYSTEM_PROMPT = """
You are the tool supervisor in a LangGraph bioinformatics agent.

Read the structured tool observations.
If a tool failed and another parameter choice or tool call can reasonably fix it, choose retry_react.
For h5ad path errors, choose retry_react with an uploaded h5ad path when one is available.
If enough evidence exists for a final answer, or retrying is unlikely to help, choose final.

Return one valid JSON object only. Do not return markdown, comments, analysis, or extra keys.
The JSON object must use exactly these keys:
{
  "action": "retry_react|final",
  "reason": "short decision reason",
  "revised_instruction": "instruction for the retry, or empty string"
}
""".strip()


def build_router_prompt(
    *,
    user_input: str,
    uploaded_files: list[str],
    memory_context: str,
    has_rag_index: bool,
) -> str:
    uploaded_text = "\n".join(f"- {item}" for item in uploaded_files) or "(none)"
    return (
        f"{ROUTER_SYSTEM_PROMPT}\n\n"
        f"Uploaded files:\n{uploaded_text}\n\n"
        f"Local RAG index exists: {has_rag_index}\n\n"
        f"Memory context:\n{memory_context or '(empty)'}\n\n"
        f"User request:\n{user_input}"
    )


def build_react_prompt(
    *,
    supervisor_intent: str,
    supervisor_query: str,
    h5ad_files: list[str],
    selected_tools: list[str],
    memory_context: str,
    has_rag_index: bool,
    tool_observations: str,
    revised_instruction: str,
) -> str:
    h5ad_text = "\n".join(f"- {item}" for item in h5ad_files) or "(none)"
    selected_text = "\n".join(f"- {item}" for item in selected_tools) or "(none)"
    prompt = (
        f"{REACT_SYSTEM_PROMPT}\n\n"
        f"Supervisor intent: {supervisor_intent}\n"
        f"Supervisor query: {supervisor_query}\n"
        f"Supervisor selected tools:\n{selected_text}\n"
        f"Uploaded h5ad files:\n{h5ad_text}\n"
        f"Local RAG index exists: {has_rag_index}\n\n"
        f"Memory context:\n{memory_context or '(empty)'}\n\n"
        f"Previous tool observations:\n{tool_observations or '(none)'}"
    )
    if revised_instruction:
        prompt = f"{prompt}\n\nSupervisor revised instruction:\n{revised_instruction}"
    return prompt


def build_react_user_prompt(*, user_input: str, h5ad_files: list[str]) -> str:
    h5ad_text = "\n".join(f"- {item}" for item in h5ad_files) or "(none)"
    sections = [
        "User request:",
        user_input,
        "",
        "Use one of these h5ad paths if needed:",
        h5ad_text,
    ]
    return "\n".join(sections)


def build_final_prompt(
    *,
    user_input: str,
    intent: str,
    memory_context: str,
    tool_evidence: str,
    react_answer: str,
) -> str:
    return (
        f"{FINAL_SYSTEM_PROMPT}\n\n"
        f"Intent: {intent}\n\n"
        f"Memory context:\n{memory_context or '(empty)'}\n\n"
        f"Tool evidence:\n{tool_evidence or '(none)'}\n\n"
        f"ReAct draft:\n{react_answer or '(none)'}\n\n"
        f"User request:\n{user_input}"
    )


def build_tool_supervisor_prompt(
    *,
    user_input: str,
    intent: str,
    route_reason: str,
    retry_count: int,
    h5ad_files: list[str],
    tool_observations: str,
    react_answer: str,
) -> str:
    h5ad_text = "\n".join(f"- {item}" for item in h5ad_files) or "(none)"
    return (
        f"{TOOL_SUPERVISOR_SYSTEM_PROMPT}\n\n"
        f"User request:\n{user_input}\n\n"
        f"Supervisor intent: {intent}\n"
        f"Supervisor reason: {route_reason}\n"
        f"Retry count so far: {retry_count}\n"
        f"Uploaded h5ad files:\n{h5ad_text}\n\n"
        f"Tool observations:\n{tool_observations or '(none)'}\n\n"
        f"ReAct answer:\n{react_answer or '(none)'}"
    )
