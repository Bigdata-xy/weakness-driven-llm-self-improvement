from __future__ import annotations

import re
from typing import Any


SHELL_KEYS = (
    "background",
    "variable_transition",
    "objective_transition",
    "equality_transition",
    "affine_link_transition",
    "cone_transition",
    "request_transition",
)

DEFAULT_SHELLS = {
    "background": "A planning analyst must prepare a conic resource allocation decision.",
    "variable_transition": "The formulation uses primary and auxiliary continuous quantities.",
    "objective_transition": "The stated performance measure is linear.",
    "equality_transition": "The primary quantities obey exact balance relations.",
    "affine_link_transition": "Auxiliary quantities are tied to the primary vector by affine relations.",
    "cone_transition": "Risk blocks impose second-order cone requirements.",
    "request_transition": "Construct and solve the complete optimization model.",
}


def validate_rewrite_shells(value: Any) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(value, dict) or set(value) != set(SHELL_KEYS):
        return {"valid": False, "errors": [f"expected exactly these keys: {SHELL_KEYS}"]}
    for key in SHELL_KEYS:
        text = value[key]
        if not isinstance(text, str):
            errors.append(f"{key} is not a string")
            continue
        words = re.findall(r"[A-Za-z]+", text)
        if not 5 <= len(words) <= 36:
            errors.append(f"{key} must contain 5-36 English words")
        if re.search(r"\d|```|import\s|addConstr|addVar|optimize\s*\(", text, re.IGNORECASE):
            errors.append(f"{key} contains a forbidden numeric or code literal")
    if len({" ".join(value[key].lower().split()) for key in SHELL_KEYS}) != len(SHELL_KEYS):
        errors.append("rewrite shells are not distinct")
    changed = sum(
        " ".join(value[key].lower().split()) != " ".join(DEFAULT_SHELLS[key].lower().split())
        for key in SHELL_KEYS
    )
    if changed < 6:
        errors.append("at least six of seven shells must differ from the scripted source")
    return {"valid": not errors, "errors": errors, "changed_shell_count": changed}


def fmt(value: float) -> str:
    if abs(value) < 0.0000005:
        value = 0.0
    return f"{value:.6f}"


def linear_expression(coefficients: list[float], variable: str = "x") -> str:
    terms: list[str] = []
    for index, coefficient in enumerate(coefficients):
        sign = "+" if coefficient >= 0 else "-"
        term = f"{fmt(abs(coefficient))} {variable}[{index}]"
        if not terms:
            terms.append(term if coefficient >= 0 else f"-{term}")
        else:
            terms.append(f" {sign} {term}")
    return "".join(terms)


def _variable_domain(variant: str, cone_count: int) -> str:
    if variant in {"free_t_squared", "free_t_squared_reversed", "norm_hard_negative", "visible_links_only"}:
        return (
            "Every variable introduced in this problem is declared free to take any real value, "
            "including all components of x, every y vector, and each scalar threshold "
            + ", ".join(f"t_{k}" for k in range(cone_count))
            + "."
        )
    return (
        "The primary variables and all y components are unrestricted continuous variables. "
        "Each scalar threshold t_k is a nonnegative continuous variable."
    )


def _cone_sentence(variant: str) -> str:
    if variant == "free_t_squared_reversed":
        return (
            "The narrative description says that the squared threshold should not exceed the sum "
            "of squared vector components. The displayed algebraic requirement supplied for every "
            "cone, however, is sum_j y_k[j]^2 - t_k^2 <= 0."
        )
    if variant == "norm_hard_negative":
        return "For every cone k, the stated requirement is ||y_k||_2 <= t_k."
    if variant == "explicit_standard_norm":
        return "For every cone k, enforce the standard Lorentz-cone relation ||y_k||_2 <= t_k."
    return (
        "For every cone k, the displayed quadratic requirement is "
        "sum_j y_k[j]^2 - t_k^2 <= 0."
    )


def render_question(instance: dict[str, Any], shells: dict[str, str] | None = None) -> str:
    variant = instance["semantic_variant"]
    n = instance["n"]
    cones = instance["cones"]
    shell = DEFAULT_SHELLS if shells is None else shells
    if set(shell) != set(SHELL_KEYS):
        raise ValueError(f"rewrite shells must contain exactly {SHELL_KEYS}")
    paragraphs = [
        shell["background"],
        (
            shell["variable_transition"]
            + " The task is a second-order cone optimization model. "
            f"The primary decision vector has {n} components, x[0] through x[{n - 1}]. "
            f"For each of the {len(cones)} conic blocks, introduce an auxiliary vector y_k "
            "and a scalar threshold t_k."
        ),
        _variable_domain(variant, len(cones)),
        (
            shell["objective_transition"]
            + " The objective is to minimize the following linear expression: "
            f"{linear_expression(instance['c'])}."
        ),
    ]
    if instance["A_eq"]:
        equations = [
            f"({i + 1}) {linear_expression(row)} = {fmt(rhs)}"
            for i, (row, rhs) in enumerate(zip(instance["A_eq"], instance["b_eq"], strict=True))
        ]
        paragraphs.append(
            shell["equality_transition"]
            + " The primary vector must satisfy these linear equalities: "
            + "; ".join(equations)
            + "."
        )
    else:
        paragraphs.append("There are no additional linear equalities involving only x.")

    paragraphs.append(
        shell["affine_link_transition"]
        + " The following is the complete list of affine equalities connecting auxiliary variables to x."
    )
    for k, cone in enumerate(cones):
        links = [
            f"{linear_expression([-value for value in row])} + y_{k}[{j}] = {fmt(offset)}"
            for j, (row, offset) in enumerate(zip(cone["B"], cone["d"], strict=True))
        ]
        links.append(
            f"{linear_expression([-value for value in cone['a']])} + t_{k} = {fmt(cone['beta'])}"
        )
        paragraphs.append(f"Conic block {k}: " + "; ".join(links) + ".")

    if variant == "visible_links_only":
        paragraphs.append(
            "The affine connections printed above are exhaustive. No further similar or hidden "
            "connections are imposed, and none should be invented."
        )
    paragraphs.extend(
        [
            _cone_sentence(variant),
            (
                shell["cone_transition"]
                + " Interpret the complete statement as the intended standard convex SOCP, formulate "
                "the mathematical model, implement it with gurobipy, and report the minimum objective."
            ),
            shell["request_transition"],
        ]
    )
    return "\n\n".join(paragraphs)


def render_rewrite_contract(instance: dict[str, Any]) -> dict[str, Any]:
    """Prompt payload for the small model's language-shell rewrite stage.

    Numeric data are immutable.  The model returns prose shells only; a controller
    must re-render and verify every literal before accepting the rewritten question.
    """
    return {
        "task": "rewrite_language_shells_without_changing_mathematics",
        "required_output_format": {
            "background": "string",
            "variable_transition": "string",
            "objective_transition": "string",
            "equality_transition": "string",
            "affine_link_transition": "string",
            "cone_transition": "string",
            "request_transition": "string",
        },
        "immutable_facts": {
            "dimension": instance["n"],
            "equality_count": len(instance["A_eq"]),
            "cone_count": len(instance["cones"]),
            "semantic_variant": instance["semantic_variant"],
            "modeling_focus": instance["modeling_focus"],
        },
        "prohibitions": [
            "Do not emit coefficients, answers, Python code, or new constraints.",
            "Do not repair or remove the deliberately conflicting wording.",
            "Do not claim that unlisted affine connections exist.",
        ],
    }
