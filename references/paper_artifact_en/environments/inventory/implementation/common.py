#!/usr/bin/env python3
"""Shared deterministic helpers for the inventory-transshipment environment."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


ENV_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ENV_ROOT / "configs"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def object_sha256(value: Any) -> str:
    return text_sha256(canonical_json(value))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(name: str) -> dict[str, Any]:
    return json.loads((CONFIG_ROOT / name).read_text(encoding="utf-8"))


def normalize_text(value: str, *, normalize_numbers: bool = False) -> str:
    lowered = value.lower()
    if normalize_numbers:
        lowered = re.sub(r"\b\d+(?:\.\d+)?\b", "<num>", lowered)
    return " ".join(re.findall(r"[a-z0-9<>]+", lowered))


def hashed_word_ngrams(value: str, width: int = 5) -> set[str]:
    words = normalize_text(value, normalize_numbers=True).split()
    if len(words) < width:
        return {text_sha256(" ".join(words))} if words else set()
    return {
        text_sha256(" ".join(words[index : index + width]))
        for index in range(len(words) - width + 1)
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)
