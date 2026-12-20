from __future__ import annotations

import json
from typing import Any


G1_GLOBAL = """Private modeling checklist (do not quote it in the final response):
1. Reconcile variable-domain prose with the displayed cone relation before writing code.
2. Distinguish a convex Lorentz cone from the two-sheet set produced by squaring a free threshold.
3. When prose and a displayed inequality conflict, identify which interpretation is consistent with the stated standard convex SOCP.
4. Do not invent affine links that the complete statement does not provide.
5. Preserve the model's own natural response and coding style."""


def g2_guidance(instance: dict[str, Any]) -> str:
    variant = instance["semantic_variant"]
    decisions = {
        "free_t_squared": (
            "The literal free-threshold squared inequality contains both signs of t and is nonconvex. "
            "The intended standard SOCP uses the positive Lorentz-cone sheet, so every t_k must be nonnegative."
        ),
        "free_t_squared_reversed": (
            "The narrative direction conflicts with the displayed inequality. Use the displayed relation "
            "as the algebraic source. With an unrestricted threshold its squared form would be a nonconvex two-sheet set, "
            "so select its nonnegative Lorentz-cone sheet because the task is a standard convex SOCP."
        ),
        "norm_hard_negative": (
            "The explicit relation ||y_k||_2 <= t_k already implies t_k >= 0. Preserve that norm relation; "
            "do not reverse it merely because the broad domain sentence calls every variable free."
        ),
        "explicit_t_nonnegative_squared": (
            "The threshold domain is already nonnegative, so the displayed squared inequality is a valid Lorentz-cone encoding."
        ),
        "explicit_standard_norm": (
            "The statement is already an unambiguous Lorentz-cone model. Preserve it without adding a different interpretation."
        ),
        "visible_links_only": (
            "Use exactly the printed affine links. Do not reconstruct a denser hidden matrix. For the squared free-threshold "
            "cone, still choose t_k >= 0 under the standard convex SOCP interpretation."
        ),
    }
    modeling_decisions = {
        "semantic_reconciliation": "Before coding, explicitly classify the literal set, the intended convex SOCP interpretation, and the relation that must be preserved; then compile that decision consistently.",
        "variable_domains": "Declare x and y with lower bound -infinity; enforce nonnegativity only for each threshold t.",
        "affine_signs": "Compile every displayed equality literally. In particular, moving an x term across the equality changes its sign.",
        "auxiliary_coverage": "Create and link every printed y component and every threshold exactly once; omit none and invent none.",
        "cone_grouping": "Keep each y_k vector with its matching t_k and create one quadratic cone constraint per printed block.",
        "dimension_indexing": "Derive every loop bound from that block's own vector dimension and keep k/j indices separate.",
        "objective_and_status": "Preserve minimization, optimize the same model, check for an available solution, and print that model's objective.",
        "response_completeness": "Keep the tagged answer concise but complete: close every tag, provide executable code, optimize it, and print the objective when a solution is available.",
        "scalable_execution": "Use compact data-driven loops, add each required variable and constraint exactly once, avoid redundant output, and keep the generated solver program efficient.",
        "end_to_end": "Audit variable domains, affine signs, component coverage, block grouping, objective sense, and result extraction together.",
    }
    compilation_baseline = (
        "Canonical compilation baseline: declare every primary x and vector auxiliary y unrestricted, "
        "declare every scalar threshold t nonnegative, transcribe every printed affine equality literally, "
        "create every printed component exactly once, and add one correctly grouped cone constraint per block."
    )
    return (
        "Private semantic ledger (no optimum, solution, or code is supplied):\n- "
        + decisions[variant]
        + "\n- "
        + compilation_baseline
        + "\n- Additional modeling focus: "
        + modeling_decisions[instance["modeling_focus"]]
        + "\n- State the decisions briefly in <think>/<model>, then solve the given coefficients yourself."
    )


def g3_guidance(instance: dict[str, Any]) -> str:
    ledger = {
        "x_domain": "unrestricted",
        "y_domain": "unrestricted",
        "t_domain_for_canonical_model": "nonnegative",
        "objective_coefficients": instance["c"],
        "A_eq": instance["A_eq"],
        "b_eq": instance["b_eq"],
        "cones": [
            {"B": cone["B"], "d": cone["d"], "a": cone["a"], "beta": cone["beta"]}
            for cone in instance["cones"]
        ],
        "cone_relation": "sum(y[k][j]^2 for j) <= t[k]^2 with t[k] >= 0",
    }
    return (
        "Private parsed constraint ledger. It contains no objective value, optimizer, reference code, "
        "or implementation scaffold. Build the response in your own style.\n"
        + json.dumps(ledger, ensure_ascii=False, separators=(",", ":"))
    )


def guidance(instance: dict[str, Any], level: str) -> str:
    if level == "G0":
        return ""
    if level == "G1":
        return G1_GLOBAL
    if level == "G2":
        return G1_GLOBAL + "\n\n" + g2_guidance(instance)
    if level == "G3":
        return G1_GLOBAL + "\n\n" + g2_guidance(instance) + "\n\n" + g3_guidance(instance)
    raise ValueError(f"unknown guidance level {level}")
