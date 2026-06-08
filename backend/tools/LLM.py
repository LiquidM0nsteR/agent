from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_openai import ChatOpenAI

from ..util import config as app_config

DEFAULT_LLM_INSTANCE_COUNT = int(app_config.llm.instance_count)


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
        "router": str(app_config.llm.router_model),
        "analysis": str(app_config.llm.analysis_model),
        "final": str(app_config.llm.final_model),
    }
    api_key = str(app_config.llm.api_key or app_config.llm.get("QWEN_API_KEY", ""))
    base_url = str(app_config.llm.base_url or app_config.llm.get("QWEN_BASE_URL", ""))
    model = model_by_role.get(role_name, "") or str(app_config.llm.model or app_config.llm.get("QWEN_MODEL", ""))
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
    temperature: float | None = None,
    max_tokens: int | None = None,
    extra_body: dict[str, Any] | None = None,
    streaming: bool = False,
) -> Any:
    llm_config = get_llm_config(role)
    use_streaming = bool(streaming)
    return ChatOpenAI(
        model=llm_config.model,
        api_key=llm_config.api_key,
        base_url=llm_config.base_url,
        temperature=float(app_config.llm.default_temperature if temperature is None else temperature),
        max_tokens=int(app_config.llm.default_max_tokens if max_tokens is None else max_tokens),
        extra_body=dict(extra_body or {}),
        streaming=use_streaming,
        disable_streaming=not use_streaming,
        stream_usage=use_streaming,
    )


def initialize_llm_pool(instance_count: int = DEFAULT_LLM_INSTANCE_COUNT) -> int:
    requested_instances = int(instance_count or 1)
    if requested_instances < 1:
        requested_instances = 1
    llm_config = get_llm_config("default")
    if not llm_config.model:
        raise RuntimeError("QWEN_MODEL is required to initialize the LLM pool.")
    return requested_instances
