from __future__ import annotations


ROUTER_SYSTEM_PROMPT = """
你是生物信息学助手的函数选择路由器。

第一步只做函数识别：根据用户请求、上传文件、记忆上下文和函数描述，选择后续需要调用的函数名称。
不要解析函数参数；参数 JSON 会在第二步单独生成。

主意图只能选择一个：
- sc_analysis：上传 h5ad 或单细胞工作流/模型分析。
- rag：本地知识库、上传 PDF、论文或文档检索。
- web_search：近期、外部、在线、新闻或最新信息。
- chat：不需要工具，直接由最终回答节点回复。
- mixed：需要多个函数共同完成。

函数名称只能来自“函数描述”部分，selected_tools 只写函数名，不写参数。
如果主意图是 rag，必须包含 local_knowledge_base；当本地 RAG 索引不存在时，也要包含 build_local_rag_index。
只有 chat 才允许 selected_tools 为空。

只返回一个合法 JSON 对象，不要返回 markdown、注释、分析过程、<think> 或额外字段。
JSON 对象必须使用以下字段：
{
  "intent": "chat|rag|web_search|sc_analysis|mixed",
  "reason": "简短路由原因",
  "query": "给下一阶段使用的优化请求",
  "selected_tools": ["函数名称"]
}
""".strip()


TOOL_ARGUMENT_SYSTEM_PROMPT = """
你是函数参数解析器。

第二步只做参数解析：已知第一步选中的函数后，阅读这些函数的参数 schema，输出每个函数要调用时使用的 arguments JSON。
不要重新选择函数，不要回答用户问题，也不要写 markdown。

规则：
- 只能使用“选中函数参数说明”里列出的函数名。
- tool_calls 中每个元素必须包含 name 和 arguments。
- arguments 必须符合对应函数的参数 schema。
- 必须为每个选中函数生成一次调用；多个函数时按“选中函数”列表顺序输出。
- 可选参数如果用户没有要求，可以省略或使用 schema 默认值。
- 如果存在已上传 h5ad 文件，single_cell_analysis 的 h5ad_path 应使用其中一个真实路径。

只返回一个合法 JSON 对象，不要返回 markdown、注释、分析过程、<think> 或额外字段。
JSON 对象必须使用以下字段：
{
  "reason": "参数抽取依据",
  "tool_calls": [
    {"name": "函数名称", "arguments": {"参数名": "参数值"}}
  ]
}
""".strip()


FINAL_SYSTEM_PROMPT = """
你是严谨的生物信息学助手。

用用户的语言回答。
有工具证据时优先使用工具证据。
RAG 或 web 证据需要引用来源标签或 URL。
单细胞分析需要总结报告，并说明生成的产物。
缺少配置或缺少证据时要明确说明。
""".strip()


TOOL_SUPERVISOR_SYSTEM_PROMPT = """
你是 LangGraph 生物信息学 Agent 的工具监督器。

阅读结构化工具观察结果。
如果工具失败，并且换参数或重新调用工具有可能修复，选择 retry_react。
如果 h5ad 路径错误且有可用的上传 h5ad 路径，选择 retry_react 并给出修正指令。
如果已有足够证据进入最终回答，或者重试不太可能有帮助，选择 final。

只返回一个合法 JSON 对象，不要返回 markdown、注释、分析过程、<think> 或额外字段。
JSON 对象必须使用以下字段：
{
  "action": "retry_react|final",
  "reason": "简短决策原因",
  "revised_instruction": "重试指令；不需要重试时为空字符串"
}
""".strip()


def build_router_prompt(
    *,
    user_input: str,
    uploaded_files: list[str],
    memory_context: str,
    has_rag_index: bool,
    function_descriptions: str,
) -> str:
    uploaded_text = "\n".join(f"- {item}" for item in uploaded_files) or "(none)"
    return (
        f"{ROUTER_SYSTEM_PROMPT}\n\n"
        f"函数描述:\n{function_descriptions}\n\n"
        f"已上传文件:\n{uploaded_text}\n\n"
        f"本地 RAG 索引是否存在: {has_rag_index}\n\n"
        f"记忆上下文:\n{memory_context or '(empty)'}\n\n"
        f"用户请求:\n{user_input}"
    )


def build_tool_argument_prompt(
    *,
    user_input: str,
    supervisor_intent: str,
    supervisor_query: str,
    h5ad_files: list[str],
    selected_tools: list[str],
    tool_parameter_descriptions: str,
    memory_context: str,
    has_rag_index: bool,
    tool_observations: str,
    revised_instruction: str,
) -> str:
    h5ad_text = "\n".join(f"- {item}" for item in h5ad_files) or "(none)"
    selected_text = "\n".join(f"- {item}" for item in selected_tools) or "(none)"
    prompt = (
        f"{TOOL_ARGUMENT_SYSTEM_PROMPT}\n\n"
        f"用户原始请求:\n{user_input}\n\n"
        f"第一步识别出的主意图: {supervisor_intent}\n"
        f"第一步优化后的任务说明:\n{supervisor_query}\n\n"
        f"选中函数:\n{selected_text}\n\n"
        f"选中函数参数说明:\n{tool_parameter_descriptions}\n\n"
        f"已上传 h5ad 文件:\n{h5ad_text}\n"
        f"本地 RAG 索引是否存在: {has_rag_index}\n\n"
        f"记忆上下文:\n{memory_context or '(empty)'}\n\n"
        f"已有工具观察结果:\n{tool_observations or '(none)'}"
    )
    if revised_instruction:
        prompt = f"{prompt}\n\n工具监督器修正指令:\n{revised_instruction}"
    return prompt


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
        f"意图: {intent}\n\n"
        f"记忆上下文:\n{memory_context or '(empty)'}\n\n"
        f"工具证据:\n{tool_evidence or '(none)'}\n\n"
        f"工具调用草稿:\n{react_answer or '(none)'}\n\n"
        f"用户请求:\n{user_input}"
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
        f"用户请求:\n{user_input}\n\n"
        f"第一步意图: {intent}\n"
        f"第一步原因: {route_reason}\n"
        f"当前重试次数: {retry_count}\n"
        f"已上传 h5ad 文件:\n{h5ad_text}\n\n"
        f"工具观察结果:\n{tool_observations or '(none)'}\n\n"
        f"工具调用草稿:\n{react_answer or '(none)'}"
    )
