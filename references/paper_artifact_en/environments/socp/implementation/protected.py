from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import normalized_surface, numeric_sequence, sha256_text, stable_json


def build_registry(
    protected_data_path: Path,
    artifact_roots: list[Path] | None = None,
) -> dict[str, Any]:
    question_hashes: set[str] = set()
    normalized_hashes: set[str] = set()
    numeric_hashes: set[str] = set()
    answer_hashes: set[str] = set()
    row_count = 0
    for line in protected_data_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row_count += 1
        for field in ("en_question", "en_question_original"):
            text = row.get(field)
            if not text:
                continue
            question_hashes.add(sha256_text(str(text)))
            normalized_hashes.add(sha256_text(normalized_surface(str(text))))
            numeric_hashes.add(sha256_text(stable_json(numeric_sequence(str(text)))))
        for field in ("en_answer", "en_answer_original"):
            if field in row:
                answer_hashes.add(sha256_text(repr(row[field])))
    artifact_hashes: set[str] = set()
    for root in artifact_roots or []:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".txt", ".py"}:
                content = path.read_text(encoding="utf-8", errors="replace")
                if content.strip():
                    artifact_hashes.add(sha256_text(content))
    return {
        "schema_version": "socp_protected_hash_registry_v1",
        "policy": "hashes_only_no_protected_text_parameters_answers_or_trajectories",
        "protected_row_count": row_count,
        "protected_question_sha256": sorted(question_hashes),
        "protected_normalized_surface_sha256": sorted(normalized_hashes),
        "protected_numeric_sequence_sha256": sorted(numeric_hashes),
        "protected_answer_literal_sha256": sorted(answer_hashes),
        "protected_artifact_sha256": sorted(artifact_hashes),
    }


def leakage_report(question: str, assistant: str, registry: dict[str, Any]) -> dict[str, Any]:
    gates = {
        "question_exact_hash_clear": sha256_text(question)
        not in set(registry["protected_question_sha256"]),
        "question_normalized_surface_clear": sha256_text(normalized_surface(question))
        not in set(registry["protected_normalized_surface_sha256"]),
        "question_numeric_sequence_clear": sha256_text(stable_json(numeric_sequence(question)))
        not in set(registry["protected_numeric_sequence_sha256"]),
        "assistant_exact_artifact_hash_clear": (
            not assistant.strip()
            or sha256_text(assistant) not in set(registry["protected_artifact_sha256"])
        ),
    }
    return {**gates, "all_quality_gates_pass": all(gates.values())}
