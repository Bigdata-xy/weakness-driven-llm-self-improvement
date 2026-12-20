#!/usr/bin/env python3
"""Shared deterministic helpers for the independent Job-shop SFT environment."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


ENV_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ENV_ROOT / "configs"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_config(name: str) -> dict[str, Any]:
    value = load_json(CONFIG_ROOT / name)
    if not isinstance(value, dict):
        raise TypeError(f"configuration must be an object: {name}")
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_text(value: str, normalize_numbers: bool = False) -> str:
    text = value.lower()
    if normalize_numbers:
        text = re.sub(r"\b\d+(?:\.\d+)?\b", "<n>", text)
    return re.sub(r"[^a-z0-9<>]+", " ", text).strip()


def hashed_word_ngrams(value: str, n: int = 3) -> set[str]:
    words = normalize_text(value, normalize_numbers=True).split()
    if len(words) < n:
        return set()
    return {
        hashlib.sha256(" ".join(words[index : index + n]).encode("utf-8")).hexdigest()
        for index in range(len(words) - n + 1)
    }


def operation_key(job_id: int, operation_id: int) -> str:
    return f"J{job_id}_O{operation_id}"


def parse_operation_key(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"J(\d+)_O(\d+)", value)
    if match is None:
        raise ValueError(f"invalid operation key: {value}")
    return int(match.group(1)), int(match.group(2))
