from __future__ import annotations

import ast
import html
import json
import re
from pathlib import Path
from typing import Any, Iterable, Iterator


HTML_TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and str(value) == "nan":
        return ""
    text = str(value)
    if text.strip().lower() in {"nan", "none", "null"}:
        return ""
    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text)
    return text.strip()


def join_text(value: Any, sep: str = " | ") -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        parsed = parse_maybe_json(value)
        if parsed is not value:
            return join_text(parsed, sep=sep)
        return clean_text(value)
    if isinstance(value, dict):
        pieces = []
        for key, item in value.items():
            item_text = join_text(item, sep=sep)
            if item_text:
                pieces.append(f"{clean_text(key)}: {item_text}")
        return sep.join(pieces)
    if isinstance(value, (list, tuple, set)):
        pieces = [join_text(item, sep=sep) for item in value]
        return sep.join(piece for piece in pieces if piece)
    return clean_text(value)


def parse_maybe_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    if text[0] not in "[{":
        return value
    try:
        return json.loads(text)
    except Exception:
        try:
            return ast.literal_eval(text)
        except Exception:
            return value


def normalize_price(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = clean_text(value)
    if not text:
        return None
    match = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def first_image_url(value: Any) -> str:
    value = parse_maybe_json(value)
    if value is None:
        return ""
    if isinstance(value, str):
        text = value.strip()
        return text if text.startswith(("http://", "https://")) else ""
    if isinstance(value, dict):
        for key in ("hi_res", "large", "variant", "main", "thumb"):
            found = first_image_url(value.get(key))
            if found:
                return found
        for item in value.values():
            found = first_image_url(item)
            if found:
                return found
        return ""
    if isinstance(value, (list, tuple)):
        preferred_keys = ("hi_res", "large", "variant", "main", "thumb")
        for key in preferred_keys:
            for item in value:
                if isinstance(item, dict):
                    found = first_image_url(item.get(key))
                    if found:
                        return found
        for item in value:
            found = first_image_url(item)
            if found:
                return found
    return ""


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def word_chunks(text: str, chunk_size: int = 300, chunk_overlap: int = 40) -> list[str]:
    words = clean_text(text).split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]
    step = max(1, chunk_size - chunk_overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break
    return chunks
