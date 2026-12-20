"""Neutral language-shell prompting and JSON extraction."""
from __future__ import annotations
import json
import re
from typing import Any

def rewrite_messages(case):
    semantic_context = {'free_t_squared': 'The controller will add a deliberately ambiguous free-threshold squared-cone statement.', 'free_t_squared_reversed': 'The controller will add a deliberate conflict between narrative and displayed cone directions.', 'norm_hard_negative': 'The controller will add an explicit norm-cone statement that must remain unchanged.', 'explicit_t_nonnegative_squared': 'The controller will add an unambiguous nonnegative-threshold squared-cone statement.', 'explicit_standard_norm': 'The controller will add an unambiguous standard norm-cone statement.', 'visible_links_only': 'The controller will state that the printed affine connections are exhaustive.'}[case['instance']['semantic_variant']]
    prompt = 'Create neutral language-shell sentences for a newly generated conic optimization question. A deterministic controller will insert all variables, dimensions, coefficients, equations, domains, and cone relations later. Return exactly one JSON object with exactly these keys: background, variable_transition, objective_transition, equality_transition, affine_link_transition, cone_transition, request_transition. Every value must be one English sentence containing five to thirty-six alphabetic words. Do not include digits, subscripts, brackets, coefficients, equations, answers, code, markdown, or additional keys. You may use generic words such as variables, objective, equalities, affine, conic, and solver. Keep every sentence mathematically neutral; do not state or repair a particular domain, sign, direction, or constraint.\n\nController-only context: ' + semantic_context
    messages = [{'role': 'system', 'content': 'You diversify natural-language operations-research problem statements while preserving an external immutable mathematical specification.'}, {'role': 'user', 'content': prompt}]
    return messages

def extract_json_object(text: str) -> dict[str, Any] | None:
    fenced = re.search('```(?:json)?\\s*(\\{.*?\\})\\s*```', text, re.DOTALL | re.IGNORECASE)
    candidates = [fenced.group(1)] if fenced else []
    (start, end) = (text.find('{'), text.rfind('}'))
    if start >= 0 and end > start:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
    return None
