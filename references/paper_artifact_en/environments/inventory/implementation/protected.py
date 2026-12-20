"""Caller-owned hash registry and near-duplicate exclusion."""

from contextlib import contextmanager
from contextvars import ContextVar
from .common import hashed_word_ngrams, normalize_text, text_sha256

_ACTIVE = ContextVar("inventory_protected_registry", default=None)


@contextmanager
def registry_scope(registry):
    if not isinstance(registry, dict) or not isinstance(registry.get("records"), list):
        raise ValueError("Provide an explicit protected_registry with records")
    for row in registry["records"]:
        if not all(
            k in row
            for k in (
                "record_id",
                "question_sha256",
                "normalized_sha256",
                "number_normalized_5gram_hashes",
            )
        ):
            raise ValueError("Malformed protected record")
    token = _ACTIVE.set(registry)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def audit_protected_separation(question, threshold=0.55):
    registry = _ACTIVE.get()
    if registry is None:
        raise ValueError("An explicit protected_registry is required for question construction")
    exact = text_sha256(question)
    normalized = text_sha256(normalize_text(question))
    candidate_ngrams = hashed_word_ngrams(question)
    maximum_overlap = 0.0
    nearest_record = None
    exact_collision = normalized_collision = False
    for row in registry["records"]:
        exact_collision = exact_collision or exact == row["question_sha256"]
        normalized_collision = normalized_collision or normalized == row["normalized_sha256"]
        protected_ngrams = set(row["number_normalized_5gram_hashes"])
        union = candidate_ngrams | protected_ngrams
        overlap = len(candidate_ngrams & protected_ngrams) / len(union) if union else 0.0
        if overlap > maximum_overlap:
            maximum_overlap, nearest_record = overlap, str(row["record_id"])
    errors = []
    if exact_collision:
        errors.append("exact protected-question collision")
    if normalized_collision:
        errors.append("normalized protected-question collision")
    if maximum_overlap >= threshold:
        errors.append(
            f"protected number-normalized 5-gram overlap {maximum_overlap:.4f} >= {threshold:.4f}"
        )
    return dict(
        valid=not errors,
        errors=errors,
        exact_collision=exact_collision,
        normalized_collision=normalized_collision,
        maximum_5gram_jaccard=maximum_overlap,
        nearest_record=nearest_record,
        threshold=threshold,
    )
