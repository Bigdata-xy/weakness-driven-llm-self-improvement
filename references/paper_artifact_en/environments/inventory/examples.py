"""Handwritten synthetic programs and model substitutes for software tests only."""

import copy
import json
from pathlib import Path

try:
    from .environment import InventoryEnv, REVIEW_KEYS
    from .implementation import reference
except ImportError:
    from environment import InventoryEnv, REVIEW_KEYS
    from implementation import reference

MODEL = "synthetic-test-model"
SHELLS = {
    "context": "A distribution office is preparing a stock redistribution plan across its service network. Local holdings differ, and the coordinator considers shipments before operations resume.",
    "inventory_intro": "The entries below report the supplies held by every site alongside its anticipated requirements for the next period.",
    "transfer_intro": "Each listed origin has a separate charge for sending one unit to another site. These directional charges apply to the journeys described in the rows below.",
    "objective": "Find a redistribution plan covering the stated needs while making the combined shipment expenditure as small as possible.",
    "convention": "Interpret needs as minimum final inventory, permitting surplus to stay in storage. Use directed per-unit prices in the specified direction. Routing through intermediate sites is allowed, with a charge for every leg and no capacity limit on any route.",
}


class ScriptedModel:
    def __init__(self, responses, name=MODEL):
        self.name = name
        self.responses = iter(responses)
        self.calls = []

    def complete(self, messages, sampling, seed):
        self.calls.append(
            copy.deepcopy(dict(model=self.name, messages=messages, seed=seed, **sampling))
        )
        return next(self.responses)


def rewrite_response():
    return "<rewrite_json>" + json.dumps(SHELLS) + "</rewrite_json>"


def test_registry():
    """Empty only for artificial software-test inputs, not a production exclusion set."""
    return {"records": []}


def specification(
    level="D1",
    seed=100001,
    focus="F0_minimum_inventory_slack",
    profile="explicit",
    mode="P0_combined_inventory_rows",
):
    return dict(
        id=f"example_{level}_{seed}",
        domain="inventory",
        level=level,
        split="example",
        seed=seed,
        model=MODEL,
        controls=dict(
            difficulty=level,
            surface_mode=mode,
            compiler_focus=focus,
            expression_profile=profile,
            natural_need_wording=True,
            explicit_balance_sentence=False,
            exact_need_conflict=False,
        ),
    )


def instance():
    return InventoryEnv(
        ScriptedModel([rewrite_response()]), protected_registry=test_registry()
    ).render_instance(specification())


def program(row):
    return reference.render_reference_response(row["package"]["instance"])


def semantic_review():
    return json.dumps({k: True for k in REVIEW_KEYS})


def dev_set():
    rows = []
    for path in sorted((Path(__file__).resolve().parent / "fixtures/dev").glob("*.json")):
        rows.extend(json.loads(path.read_text()))
    return rows


def observations():
    rows = []
    for index, x in enumerate(dev_set()):
        i = index % 12
        for condition in ("no_aux", "aux"):
            rows.append(
                dict(
                    question_id=x["id"],
                    domain="inventory",
                    level=x["level"],
                    condition=condition,
                    seed=42,
                    model=MODEL,
                    status="validated",
                    raw_accepted=i < (6 if condition == "no_aux" else 10),
                    accepted=i < (3 if condition == "no_aux" else 9),
                    synthetic_test_label=True,
                )
            )
    return rows
