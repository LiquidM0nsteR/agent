from __future__ import annotations

import json
import os
import re
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

H5AD_SUFFIXES = {".h5ad"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
PDF_SUFFIXES = {".pdf"}
TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".docx", ".doc"}


class ConfigSection:
    def __init__(self, data: dict, *, root: Path, dotted_path: str = "") -> None:
        self._data = data
        self._root = root
        self._dotted_path = dotted_path

    def __getattr__(self, name: str):
        if name not in self._data:
            prefix = f"{self._dotted_path}." if self._dotted_path else ""
            raise AttributeError(f"Missing config value: {prefix}{name}")
        value = self._data[name]
        if isinstance(value, dict):
            dotted_path = f"{self._dotted_path}.{name}" if self._dotted_path else name
            return ConfigSection(value, root=self._root, dotted_path=dotted_path)
        return value

    def get(self, name: str, default=None):
        return self._data.get(name, default)

    def items(self):
        return self._data.items()

    def to_dict(self) -> dict:
        return dict(self._data)

    def path(self, name: str, default: str = "") -> Path:
        value = str(self.get(name, default) or default)
        path = Path(value).expanduser()
        return path if path.is_absolute() else self._root / path

    def str(self, name: str, default: str = "") -> str:
        return str(self.get(name, default) or default)

    def int(self, name: str, default: int = 0) -> int:
        return int(self.get(name, default))

    def float(self, name: str, default: float = 0.0) -> float:
        return float(self.get(name, default))

    def bool(self, name: str, default: bool = False) -> bool:
        value = self.get(name, default)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)


class AppConfig(ConfigSection):
    def __init__(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        raw_path = os.getenv("AGENT_CONFIG") or project_root / "config.json"
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = project_root / path
        self.config_path = path
        self.project_root = path.parent
        data = json.loads(path.read_text(encoding="utf-8"))
        super().__init__(data, root=self.project_root)

    def resolve_path(self, value: str | Path) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.project_root / path


config = AppConfig()

_MODEL_RESOURCE_LIMIT = max(1, int(config.model_resource.max_concurrency))
_MODEL_RESOURCE_SEMAPHORE = threading.BoundedSemaphore(_MODEL_RESOURCE_LIMIT)
_MODEL_DEVICE_LOCK = threading.Lock()
_MODEL_DEVICE_COUNTERS: dict[str, int] = {}


def _model_resource_group(resource_name: str) -> str:
    # 将细分资源名归并到配置中的模型设备池。
    name = str(resource_name or "").strip()
    if name.startswith("single_cell"):
        return "single_cell"
    if name.startswith("bge_reranker") or name.startswith("reranker"):
        return "reranker"
    if name.startswith("memory_bge_m3") or name.startswith("memory"):
        return "memory"
    if name.startswith("bge_m3"):
        return "bge_m3"
    return name or "default"


def model_resource_devices(resource_name: str) -> list[str]:
    # 读取模型资源组的设备池，保持配置顺序用于轮询。
    group = _model_resource_group(resource_name)
    pools = config.model_resource.get("device_pools", {}) or {}
    devices = pools.get(group, []) if isinstance(pools, dict) else []
    if not devices:
        devices = config.model_resource.get("default_devices", []) or []
    devices = [str(device).strip() for device in devices if str(device).strip()]
    if not devices:
        raise ValueError(f"model_resource 没有为 {group} 配置可用设备")
    return devices


def choose_model_device(resource_name: str) -> str:
    # 在模型资源组的设备池中轮询分配，避免多卡环境下所有模型落到同一张 GPU。
    group = _model_resource_group(resource_name)
    devices = model_resource_devices(resource_name)
    with _MODEL_DEVICE_LOCK:
        index = _MODEL_DEVICE_COUNTERS.get(group, 0)
        _MODEL_DEVICE_COUNTERS[group] = index + 1
    return devices[index % len(devices)]


@contextmanager
def model_resource_lock(resource_name: str):
    # 本地 GPU/模型资源共享锁，限制 scGPT、BGE-M3、Reranker 等模型的总并发。
    _MODEL_RESOURCE_SEMAPHORE.acquire()
    try:
        yield
    finally:
        _MODEL_RESOURCE_SEMAPHORE.release()


def model_resource_limit() -> int:
    return _MODEL_RESOURCE_LIMIT


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def new_session_id() -> str:
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"


def safe_id(value: str | None, default: str = "anonymous") -> str:
    raw = str(value or "").strip()
    sanitized = "".join(ch for ch in raw if ch.isalnum() or ch in {"-", "_"})
    return sanitized or default


def safe_filename(value: str | None) -> str:
    raw = Path(str(value or "upload.bin")).name.strip() or "upload.bin"
    sanitized = re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", raw, flags=re.UNICODE)
    sanitized = sanitized.strip("._ ")
    return sanitized or "upload.bin"


def safe_relpath(value: str | None) -> Path:
    raw = str(value or "").replace("\\", "/").strip()
    if not raw:
        raise ValueError("path is empty")
    path = Path(raw)
    if path.is_absolute():
        raise ValueError("absolute paths are not allowed")
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("path traversal is not allowed")
    return path


def truncate_text(value: str | None, max_chars: int = 160) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 3)].rstrip() + "..."


def _file_suffix(path_or_name: str | None) -> str:
    return Path(str(path_or_name or "")).suffix.lower()


def is_rag_upload_candidate(item: dict) -> bool:
    kind = str(item.get("kind") or "").lower()
    suffix = _file_suffix(item.get("original_name") or item.get("path"))
    return kind in {"pdf", "text", "markdown"} or suffix in (PDF_SUFFIXES | TEXT_SUFFIXES)


def has_session_rag_sources(uploads_root: str | Path) -> bool:
    root = Path(uploads_root)
    if not root.exists():
        return False
    allowed = PDF_SUFFIXES | TEXT_SUFFIXES
    return any(path.is_file() and path.suffix.lower() in allowed for path in root.rglob("*"))


def build_effective_user_text(user_text: str, saved_files: list[dict]) -> str:
    text = str(user_text or "").strip()
    if not saved_files:
        return text

    lines = [text] if text else []
    lines.append("")
    lines.append("Uploaded files:")
    for item in saved_files:
        name = item.get("original_name") or Path(str(item.get("path") or "")).name
        kind = item.get("kind") or "file"
        path = item.get("path") or ""
        lines.append(f"- {name} (kind={kind}, path={path})")
    return "\n".join(lines).strip()
