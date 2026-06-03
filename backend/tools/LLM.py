from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_openai import ChatOpenAI

DEFAULT_LLM_INSTANCE_COUNT = int(os.getenv("LLM_INSTANCE_COUNT", "1"))


@dataclass(frozen=True, slots=True)
class LLMConfig:
    api_key: str
    base_url: str
    model: str


def load_env_file(path: str | Path | None = None) -> None:
    project_root = Path(__file__).resolve().parents[2]
    env_path = Path(path).expanduser() if path else project_root / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def get_llm_config(role: str = "default") -> LLMConfig:
    load_env_file()
    role_name = str(role or "default").lower()
    model_by_role = {
        "router": os.getenv("QWEN_ROUTER_MODEL", ""),
        "analysis": os.getenv("QWEN_ANALYSIS_MODEL", ""),
        "final": os.getenv("QWEN_ANALYSIS_MODEL", ""),
    }
    api_key = os.getenv("QWEN_API_KEY", "") or os.getenv("DASHSCOPE_API_KEY", "")
    base_url = os.getenv("QWEN_BASE_URL", "") or os.getenv("DASHSCOPE_BASE_URL", "")
    model = model_by_role.get(role_name, "") or os.getenv("QWEN_MODEL", "")
    missing = []
    if not api_key:
        missing.append("QWEN_API_KEY")
    if not base_url:
        missing.append("QWEN_BASE_URL")
    if not model:
        missing.append("QWEN_MODEL")
    if missing:
        raise RuntimeError(f"Missing LLM configuration: {', '.join(missing)}")
    return LLMConfig(api_key=api_key, base_url=base_url, model=model)


def get_chat_model(
    role: str = "default",
    *,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    cache: bool = False,
    extra_body: dict[str, Any] | None = None,
) -> Any:
    del cache
    config = get_llm_config(role)
    return ChatOpenAI(
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        temperature=float(temperature),
        max_tokens=int(max_tokens),
        extra_body=dict(extra_body or {}),
    )


def initialize_llm_pool(instance_count: int = DEFAULT_LLM_INSTANCE_COUNT) -> int:
    requested_instances = int(instance_count or 1)
    if requested_instances < 1:
        requested_instances = 1
    config = get_llm_config("default")
    if not config.model:
        raise RuntimeError("QWEN_MODEL is required to initialize the LLM pool.")
    return requested_instances
