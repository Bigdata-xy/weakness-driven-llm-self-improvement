#!/usr/bin/env python3
"""Protected-instance registry and exact leakage gates."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from contextlib import contextmanager
from contextvars import ContextVar

try:
    from .common import (
        CONFIG_ROOT,
        hashed_word_ngrams,
        load_json,
        normalize_text,
        text_sha256,
    )
except ImportError:
    from common import CONFIG_ROOT, hashed_word_ngrams, load_json, normalize_text, text_sha256


DEFAULT_REGISTRY = CONFIG_ROOT / "protected_registry.json"
_ACTIVE_REGISTRY = ContextVar('jobshop_protected_registry', default=None)


@contextmanager
def registry_scope(registry):
    if not isinstance(registry, dict) or not isinstance(registry.get('records'), list):
        raise ValueError('Provide an explicit protected_registry with records')
    token = _ACTIVE_REGISTRY.set(registry)
    try:
        yield
    finally:
        _ACTIVE_REGISTRY.reset(token)


def load_protected_registry(path: Path = DEFAULT_REGISTRY) -> dict[str, Any]:
    current = _ACTIVE_REGISTRY.get()
    if current is not None:
        return current
    if not path.exists():
        raise FileNotFoundError(
            f"protected registry is missing; provide protected_registry to JobShopEnv or an explicit registry path: {path}"
        )
    value = load_json(path)
    if not isinstance(value, dict):
        raise TypeError("protected registry must be an object")
    return value


def audit_question(
    question: str,
    registry: dict[str, Any] | None = None,
    near_duplicate_threshold: float = 0.70,
) -> dict[str, Any]:
    registry = registry or load_protected_registry()
    digests = {
        "raw_sha256": text_sha256(question),
        "normalized_sha256": text_sha256(normalize_text(question)),
        "number_normalized_sha256": text_sha256(
            normalize_text(question, normalize_numbers=True)
        ),
    }
    matched: list[dict[str, str]] = []
    question_ngrams = hashed_word_ngrams(question)
    maximum_similarity = 0.0
    nearest_protected_id: str | None = None
    for record in registry["records"]:
        for digest_name, digest in digests.items():
            if digest in {
                record.get("raw_sha256"),
                record.get("core_sha256"),
                record.get("normalized_sha256"),
                record.get("number_normalized_sha256"),
            }:
                matched.append(
                    {
                        "protected_id": record["protected_id"],
                        "source_group": record["source_group"],
                        "match_type": digest_name,
                    }
                )
        protected_ngrams = set(record.get("number_normalized_3gram_hashes", []))
        union = question_ngrams | protected_ngrams
        similarity = len(question_ngrams & protected_ngrams) / len(union) if union else 0.0
        if similarity > maximum_similarity:
            maximum_similarity = similarity
            nearest_protected_id = record["protected_id"]
    near_duplicate = maximum_similarity >= near_duplicate_threshold
    return {
        "safe": not matched and not near_duplicate,
        "matches": matched,
        "near_duplicate": near_duplicate,
        "near_duplicate_threshold": near_duplicate_threshold,
        "maximum_3gram_jaccard": maximum_similarity,
        "nearest_protected_id": nearest_protected_id,
        "digests": digests,
    }


def audit_instance_id(
    instance_id: str, registry: dict[str, Any] | None = None
) -> dict[str, Any]:
    registry = registry or load_protected_registry()
    protected_ids = {record["source_item_id"] for record in registry["records"]}
    matches = sorted(source_id for source_id in protected_ids if source_id in instance_id)
    return {"safe": not matches, "matches": matches}
