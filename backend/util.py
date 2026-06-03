from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from uuid import uuid4

H5AD_SUFFIXES = {".h5ad"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
PDF_SUFFIXES = {".pdf"}
TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".docx", ".doc"}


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
