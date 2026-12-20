"""Inventory public-surface transforms; numerical preservation is not semantic proof."""

import copy
import hashlib
import json
import re


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def inventory_native(package):
    assert package["instance"]["minimum_inventory_policy"] == "lower_bound_surplus_may_remain"
    assert package["instance"]["route_capacity_policy"] == "unbounded"
    record = package["question_record"]
    assert record["natural_need_wording"] and (not record["exact_need_conflict"])
    original = package.get("surface_adapter", {}).get("original_question", package["question"])
    convention = record["shells"]["convention"]
    assert original.count(convention) == 1
    text = original.replace(convention, "").strip()
    assert re.findall("\\d+(?:\\.\\d+)?", text) == re.findall("\\d+(?:\\.\\d+)?", original)
    assert [l for l in original.splitlines() if l.startswith("- ")] == [
        l for l in text.splitlines() if l.startswith("- ")
    ]
    if re.search(
        "\\b(exactly|precisely|at least|slack variable|minimum final inventory)\\b", text, re.I
    ):
        raise ValueError("Additional exact/minimum guidance needs manual semantic review")
    return (
        text,
        {
            "status": "diagnostic_only_under_original_business_interpretation",
            "numeric_rows_preserved": True,
            "training_eligible": False,
            "semantic_equivalence_proven_by_numeric_identity": False,
            "reason": "Tests missing-policy dependence; no claim that removal alone proves unique interpretation.",
        },
    )


def transform(package, profile, seed):
    assert profile in ["explicit", "natural"]
    out = copy.deepcopy(package)
    original = package.get("surface_adapter", {}).get("original_question", package["question"])
    record = package["question_record"]
    assert record.get("natural_need_wording") is True
    assert record.get("exact_need_conflict") is False
    assert record.get("explicit_balance_sentence") is False
    if profile == "explicit":
        question = original
    else:
        convention = record["shells"]["convention"]
        assert original.count(convention) == 1
        question = original.replace(convention, "").strip()
        question = re.sub(
            "\\bminimum required (stock|inventory)(?: level)?\\b",
            "required \\1",
            question,
            flags=re.I,
        )
        question = re.sub(
            "\\brequired minimum (stock|inventory)(?: level)?\\b",
            "required \\1",
            question,
            flags=re.I,
        )
        question = re.sub(
            "\\bminimum (stock|inventory)(?: level)?\\b", "required \\1", question, flags=re.I
        )
        forbidden = [
            "\\bat least\\b",
            "\\bminimum (?:final|inventory|stock)\\b",
            "\\bmust finish\\b",
            "\\bexactly\\b",
            "\\bprecisely\\b",
            "\\bexact (?:amount|quantity|inventory|stock)\\b",
        ]
        assert not any(
            (re.search(x, question, re.I) for x in forbidden)
        ), "Natural surface contains explicit-bound or equality cues"
        policies = [
            "Goods not dispatched stay at their present locations. A shipment may pass through other locations, with each journey charged separately. The routes have no shipping limits.",
            "Unshipped supplies remain where they are stored. The planner can relay supplies through other locations and pays for every leg used. There are no route capacity restrictions.",
            "The listed needs must be covered for the coming period; unused goods are kept in storage. Intermediate transfers are allowed and every leg incurs its listed charge. Route capacity is unrestricted.",
            "A location retains any stock it does not send elsewhere. Goods can travel through intermediate locations, paying the listed charge on each leg. The routes impose no capacity restrictions.",
        ]
        question += "\n\n" + policies[seed % len(policies)]
    source_numbers = re.findall("\\d+(?:\\.\\d+)?", original)
    assert re.findall("\\d+(?:\\.\\d+)?", question) == source_numbers
    assert [s for s in original.splitlines() if s.startswith("- ")] == [
        s for s in question.splitlines() if s.startswith("- ")
    ]
    out["question"] = question
    out["surface_adapter"] = {
        "version": "inventory_natural_v2",
        "profile": profile,
        "original_question": original,
        "original_question_sha256": digest(original),
        "question_sha256": digest(question),
        "numeric_rows_unchanged": True,
        "minimum_semantics_retained": True,
        "exact_need_conflict": False,
        "model_shell_rewrite_preserved": package.get("rewrite", {}).get("provenance")
        == "small_model",
    }
    return out
