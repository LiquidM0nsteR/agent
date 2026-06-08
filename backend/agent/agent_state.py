from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field, field_validator


ToolName = Literal[
    "build_local_rag_index",
    "local_knowledge_base",
    "web_search",
    "single_cell_analysis",
    "model_inference",
]


_TOOL_NAME_ALIASES = {
    "rag": "local_knowledge_base",
    "search_web": "web_search",
    "sc_analysis": "single_cell_analysis",
}


def coerce_tool_name(value: Any) -> Any:
    # 接受路由器偶尔输出的内部别名，并映射回真实函数名。
    text = str(value or "").strip()
    return _TOOL_NAME_ALIASES.get(text, text)


class RouteDecision(BaseModel):
    intent: Literal["rag", "web_search", "sc_analysis", "chat", "mixed"] = Field(
        description="用户请求的主意图，用于条件路由。"
    )
    reason: str = Field(description="路由决策的简短原因。")
    query: str = Field(description="优化后的检索问题或分析请求。")
    selected_tools: list[ToolName] = Field(default_factory=list, description="下一阶段要调用的工具名；只有普通聊天才使用空列表。")

    @field_validator("selected_tools", mode="before")
    @classmethod
    def coerce_selected_tools(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        return [coerce_tool_name(item) for item in value]


class PlannedToolCall(BaseModel):
    name: ToolName = Field(description="选中的工具或函数名称。")
    arguments: dict[str, Any] = Field(default_factory=dict, description="符合选中工具参数 schema 的 JSON 参数。")

    @field_validator("name", mode="before")
    @classmethod
    def coerce_name(cls, value: Any) -> Any:
        return coerce_tool_name(value)


class ToolArgumentPlan(BaseModel):
    reason: str = Field(description="参数抽取依据。")
    tool_calls: list[PlannedToolCall] = Field(min_length=1, description="针对选中函数的调用列表和 JSON 参数。")


class ToolRecoveryDecision(BaseModel):
    action: Literal["retry_react", "final"] = Field(description="是否重试工具调用流程或进入最终回答。")
    reason: str = Field(description="基于工具观察结果和错误信息给出的原因。")
    revised_instruction: str = Field(default="", description="下一次工具调用流程的修正指令；无需重试时为空。")


class LocalRAGInput(BaseModel):
    query: str = Field(description="从本地文档或知识库检索的问题。")
    files: list[str] = Field(default_factory=list, description="可选的文件名或路径过滤条件。")


class BuildRAGIndexInput(BaseModel):
    clean: bool = Field(default=True, description="是否从头重建索引。")


class WebSearchInput(BaseModel):
    query: str = Field(description="搜索关键词。")
    k: int = Field(default=6, ge=1, le=10, description="返回结果数量。")
    search_type: Literal["search", "news", "images", "videos", "places", "scholar"] = Field(
        default="search",
        description="Serper 搜索类型。",
    )
    freshness: str = Field(default="", description="可选的新鲜度过滤条件，例如 day/week/month/year/qdr:d。")
    gl: str = Field(default="us", description="Google 国家代码。")
    hl: str = Field(default="en", description="搜索界面语言。")


class SingleCellAnalysisInput(BaseModel):
    h5ad_path: str = Field(description="已上传 .h5ad 文件的绝对路径。")
    analysis_request: str = Field(description="自然语言形式的分析需求和生物学问题。")
    need_batch_correction: bool = Field(default=False, description="用户是否要求批次校正或去除批次效应。")
    need_gene_corr: bool = Field(default=False, description="用户是否要求基因相关性、共表达或基因网络分析。")
    deep_analysis: bool = Field(default=False, description="用户是否要求比标准摘要更深入的报告解读。")
    gene_list: list[str] = Field(default_factory=list, description="用户明确要求做相关性分析的目标基因。")
    context_length: int = Field(default=0, ge=0, description="最大基因 token 上下文长度；0 表示使用工作区默认值。")
    n_hvg: int = Field(default=0, ge=0, description="高变基因数量；0 表示使用工作区默认值。")
    cluster_resolution: float = Field(default=0.0, ge=0.0, description="Leiden 聚类分辨率；0 表示使用工作区默认值。")
    str_batch: str = Field(default="", description="用户指定的批次或样本列名；空字符串表示自动检测。")
    batch_size: int = Field(default=0, ge=0, description="推理 batch size；0 表示使用工作区默认值。")
    gene_corr_thr: float = Field(default=0.0, ge=0.0, le=1.0, description="基因相关网络强边阈值；0 表示使用默认值。")
    gene_corr_topk: int = Field(default=0, ge=0, description="每个基因保留的 top 相关邻居数量；0 表示使用默认值。")


class ModelInferenceInput(BaseModel):
    prompt: str = Field(description="传给配置模型的 prompt。")
    context: str = Field(default="", description="可选的检索证据或工具输出上下文。")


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
