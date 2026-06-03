from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    intent: Literal["rag", "web_search", "sc_analysis", "chat", "mixed"] = Field(
        description="Primary user intent for conditional routing."
    )
    reason: str = Field(description="Short reason for the routing decision.")
    query: str = Field(description="Optimized query or analysis request.")
    selected_tools: list[str] = Field(default_factory=list, description="Candidate tools for the next stage.")


class ToolRecoveryDecision(BaseModel):
    action: Literal["retry_react", "final"] = Field(description="Whether to retry ReAct or finish.")
    reason: str = Field(description="Reason based on tool observations and errors.")
    revised_instruction: str = Field(default="", description="Instruction for the next ReAct pass.")


class LocalRAGInput(BaseModel):
    query: str = Field(description="Question to retrieve from local documents or the knowledge base.")
    files: list[str] = Field(default_factory=list, description="Optional file names or paths to filter.")


class BuildRAGIndexInput(BaseModel):
    clean: bool = Field(default=True, description="Whether to rebuild the index from scratch.")


class WebSearchInput(BaseModel):
    query: str = Field(description="Search query.")
    k: int = Field(default=6, ge=1, le=10, description="Number of results to return.")
    search_type: Literal["search", "news", "images", "videos", "places", "scholar"] = Field(
        default="search",
        description="Serper search endpoint.",
    )
    freshness: str = Field(default="", description="Optional freshness filter, such as day/week/month/year/qdr:d.")
    gl: str = Field(default="us", description="Google country code.")
    hl: str = Field(default="en", description="Interface language.")


class SingleCellAnalysisInput(BaseModel):
    h5ad_path: str = Field(description="Absolute path of the uploaded .h5ad file.")
    analysis_request: str = Field(description="Natural language analysis request and biological question.")
    need_batch_correction: bool = Field(default=False, description="Whether the user requests batch correction or batch-effect removal.")
    need_gene_corr: bool = Field(default=False, description="Whether the user requests gene correlation, co-expression, or gene network analysis.")
    deep_analysis: bool = Field(default=False, description="Whether the user requests a deeper report interpretation beyond the standard summary.")
    gene_list: list[str] = Field(default_factory=list, description="Target genes explicitly requested for gene correlation analysis.")
    context_length: int = Field(default=0, ge=0, description="Maximum gene token context length; use 0 to keep workspace default.")
    n_hvg: int = Field(default=0, ge=0, description="Number of highly variable genes; use 0 to keep workspace default.")
    cluster_resolution: float = Field(default=0.0, ge=0.0, description="Leiden clustering resolution; use 0 to keep workspace default.")
    str_batch: str = Field(default="", description="Batch/sample column name requested by the user; empty keeps automatic detection.")
    batch_size: int = Field(default=0, ge=0, description="Inference batch size; use 0 to keep workspace default.")
    gene_corr_thr: float = Field(default=0.0, ge=0.0, le=1.0, description="Strong-edge threshold for gene correlation network; use 0 to keep default.")
    gene_corr_topk: int = Field(default=0, ge=0, description="Top correlated neighbors per gene; use 0 to keep default.")


class ModelInferenceInput(BaseModel):
    prompt: str = Field(description="Prompt for the configured model.")
    context: str = Field(default="", description="Optional retrieved evidence or tool output.")


class AgentState(TypedDict, total=False):
    user_input: str
    user_id: str
    session_id: str
    uploaded_files: list[str]
    h5ad_files: list[str]
    knowledge_base_path: str
    upload_workdir: str
    rag_index_dir: str
    workspace_settings: dict[str, Any]
    memory_context: dict[str, Any]
    intent: str
    input_kind: str
    route_reason: str
    route_query: str
    selected_tools: list[str]
    needs_rag_index: bool
    recovery_action: str
    recovery_reason: str
    revised_instruction: str
    retry_count: int
    current_turn_id: str
    steps: list[str]
    step_records: list[dict[str, Any]]
    observations: list[dict[str, Any]]
    tool_results: dict[str, Any]
    current_tool_results: dict[str, Any]
    current_tool_results_turn_id: str
    llm_traces: list[dict[str, Any]]
    react_answer: str
    final_answer: str
