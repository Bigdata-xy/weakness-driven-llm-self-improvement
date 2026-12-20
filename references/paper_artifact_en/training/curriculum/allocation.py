"""Recoverability priority and two-level integer quotas, with no capacity adjustment."""

from __future__ import annotations
from fractions import Fraction
import hashlib
import json
import math

POLICIES = {"plain_execution_aux_joint", "joint_both"}


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def fraction(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not a probability or weight")
    if isinstance(value, Fraction):
        return value
    if not isinstance(value, (int, float, str)):
        raise ValueError("Expected a finite number")
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("Expected a finite number") from exc


def validate_config(config):
    integer(config["budget"], "budget")
    epsilon = fraction(config["epsilon"])
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must lie strictly between zero and one")
    if config["metric_policy"] not in POLICIES:
        raise ValueError("Unknown metric policy")
    integer(config["seed"], "seed")
    integer(config["dev_per_level"], "dev_per_level", 1)
    levels = config["levels"]
    if not isinstance(levels, dict) or not levels:
        raise ValueError("No environments configured")
    for env, strata in levels.items():
        if not isinstance(env, str) or not env or not isinstance(strata, list) or not strata:
            raise ValueError("Invalid environment/strata")
        if any(not isinstance(s, str) or not s for s in strata) or len(set(strata)) != len(strata):
            raise ValueError("Strata must be distinct nonempty strings")


def largest_remainder(weights, total):
    """Hamilton apportionment; exact rational arithmetic and lexicographic ties."""
    integer(total, "total")
    if not weights or any(not isinstance(k, str) for k in weights):
        raise ValueError("Provide nonempty string-keyed weights")
    w = {k: fraction(v) for k, v in weights.items()}
    if min(w.values()) < 0 or sum(w.values()) <= 0:
        raise ValueError("Invalid weight mass")
    targets = {k: total * v / sum(w.values()) for k, v in w.items()}
    result = {k: v.numerator // v.denominator for k, v in targets.items()}
    remaining = total - sum(result.values())
    order = sorted(w, key=lambda k: (-(targets[k] - result[k]), k))
    for k in order[:remaining]:
        result[k] += 1
    assert sum(result.values()) == total
    return result


def validate_index(index, config):
    validate_config(config)
    if not isinstance(index, list):
        raise ValueError("DEV index must be a list")
    known = {}
    for row in index:
        key = (row["domain"], row["id"])
        if key in known:
            raise ValueError("Duplicate DEV identity")
        if (
            row["domain"] not in config["levels"]
            or row["level"] not in config["levels"][row["domain"]]
        ):
            raise ValueError("Unexpected DEV domain or level")
        known[key] = row
    for env, strata in config["levels"].items():
        for level in strata:
            if (
                sum(x["domain"] == env and x["level"] == level for x in index)
                != config["dev_per_level"]
            ):
                raise ValueError("DEV index has the wrong stratum size")
    return known


def aggregate_records(records, index, config, *, evaluation_round, model_id, checkpoint_id):
    """Require one paired, validated observation per fixed DEV item at the fixed seed."""
    known = validate_index(index, config)
    integer(evaluation_round, "evaluation_round")
    if (
        not isinstance(model_id, str)
        or not model_id
        or not isinstance(checkpoint_id, str)
        or not checkpoint_id
    ):
        raise ValueError("Explicit model and checkpoint identities are required")
    expected = {(env, qid, condition) for env, qid in known for condition in ("no_aux", "aux")}
    actual = {}
    for record in records:
        key = (record["domain"], record["question_id"], record["condition"])
        if key not in expected or key in actual:
            raise ValueError("Unexpected or duplicate DEV observation")
        row = known[key[:2]]
        if (
            record["status"] != "validated"
            or record["model"] != model_id
            or record["seed"] != config["seed"]
        ):
            raise ValueError("Observation status, model, or seed mismatch")
        if record["level"] != row["level"]:
            raise ValueError("Observation level mismatch")
        if record.get("checkpoint_id", checkpoint_id) != checkpoint_id:
            raise ValueError("Mixed checkpoint identities")
        if any(type(record.get(k)) is not bool for k in ("raw_accepted", "accepted")):
            raise ValueError("Acceptance flags must be booleans")
        if record["accepted"] and not record["raw_accepted"]:
            raise ValueError("Joint acceptance cannot exceed execution acceptance")
        actual[key] = record
    if set(actual) != expected:
        raise ValueError("Incomplete paired DEV results; allocation is blocked")
    domains = {}
    for env, strata in config["levels"].items():
        cells = {}
        for level in strata:
            ids = [qid for (e, qid), r in known.items() if e == env and r["level"] == level]
            cells[level] = dict(
                n=len(ids),
                raw_correct=sum(actual[env, qid, "no_aux"]["raw_accepted"] for qid in ids),
                aux_correct=sum(actual[env, qid, "aux"]["accepted"] for qid in ids),
                no_aux_joint_correct=sum(actual[env, qid, "no_aux"]["accepted"] for qid in ids),
            )
        domains[env] = {"by_level": cells}
    return dict(
        evaluation_round=evaluation_round,
        model_id=model_id,
        checkpoint_id=checkpoint_id,
        seed=config["seed"],
        dev_index_sha256=digest(index),
        domains=domains,
        synthetic_test=any(r.get("synthetic_test_label", False) for r in records),
    )


def _count(cell, key, n, rate_key=None):
    if key in cell:
        count = integer(cell[key], key)
    elif rate_key and rate_key in cell:
        value = float(fraction(cell[rate_key]) * n)
        if not math.isfinite(value) or abs(value - round(value)) > 1e-8:
            raise ValueError("Rate does not correspond to an integer success count")
        count = int(round(value))
    else:
        raise ValueError(f"Missing required count: {key}")
    if not 0 <= count <= n:
        raise ValueError("Success count outside sample size")
    if rate_key and rate_key in cell and abs(float(fraction(cell[rate_key])) - count / n) > 1e-8:
        raise ValueError("Supplied count and rate disagree")
    return count


def allocate(observation, config):
    validate_config(config)
    t = integer(observation["evaluation_round"], "evaluation_round")
    if observation.get("seed") != config["seed"]:
        raise ValueError("Observation seed differs from protocol")
    for key in ("model_id", "checkpoint_id"):
        if not isinstance(observation.get(key), str) or not observation[key]:
            raise ValueError(f"Missing {key}")
    levels = config["levels"]
    domains = observation["domains"]
    if set(domains) != set(levels):
        raise ValueError("Missing or unexpected environments")
    cells = {}
    means = {}
    epsilon = fraction(config["epsilon"])
    budget = config["budget"]
    for env, strata in levels.items():
        measured = domains[env]["by_level"]
        if set(measured) != set(strata):
            raise ValueError("Missing or unexpected strata")
        cells[env] = {}
        for level in strata:
            c = measured[level]
            n = integer(c["n"], "n", 1)
            if n != config["dev_per_level"]:
                raise ValueError("Wrong number of DEV items")
            raw = _count(c, "raw_correct", n, "raw_p1")
            aux = _count(c, "aux_correct", n, "aux_p1")
            plain = raw
            if config["metric_policy"] == "joint_both":
                plain = _count(c, "no_aux_joint_correct", n, "no_aux_joint_p1")
                if plain > raw:
                    raise ValueError("Joint plain success exceeds execution success")
            p, a = Fraction(plain, n), Fraction(aux, n)
            cells[env][level] = {"plain": p, "aux": a, "gap": max(Fraction(0), a - p)}
        means[env] = sum(c["gap"] for c in cells[env].values()) / len(strata)
    z = sum(means.values())
    joint = {}
    environment = {}
    for env, strata in levels.items():
        joint[env] = {}
        for level in strata:
            exploration = (epsilon if z else Fraction(1)) / (len(levels) * len(strata))
            priority = (1 - epsilon) * cells[env][level]["gap"] / (len(strata) * z) if z else 0
            joint[env][level] = priority + exploration
        environment[env] = sum(joint[env].values())
    env_quota = largest_remainder(environment, budget)
    output = {}
    for env, strata in levels.items():
        quota = largest_remainder(joint[env], env_quota[env])
        out = {}
        for level in strata:
            c = cells[env][level]
            out[level] = dict(
                n=config["dev_per_level"],
                p_plain=float(c["plain"]),
                p_aux=float(c["aux"]),
                positive_gap=float(c["gap"]),
                joint_probability=float(joint[env][level]),
                conditional_probability=float(joint[env][level] / environment[env]),
                quota=quota[level],
            )
        output[env] = dict(
            mean_positive_gap=float(means[env]),
            probability=float(environment[env]),
            quota=env_quota[env],
            by_level=out,
        )
    assert sum(env_quota.values()) == budget
    return dict(
        protocol=config["protocol"],
        evaluation_round=t,
        training_round=t + 1,
        model_id=observation["model_id"],
        checkpoint_id=observation["checkpoint_id"],
        metric_policy=config["metric_policy"],
        budget=budget,
        epsilon=float(epsilon),
        priority_sum=float(z),
        uniform_fallback=not bool(z),
        environments=output,
        observation_sha256=digest(observation),
        config_sha256=digest(config),
        dev_index_sha256=observation.get("dev_index_sha256"),
        quota_unit="accepted_training_examples",
        rounding="two_level_largest_remainder_lexicographic_ties",
        synthetic_test=bool(observation.get("synthetic_test", False)),
    )


def collection_status(decision, accepted_counts):
    """Report deficits without transferring quotas or declaring partial data ready."""
    envs = decision["environments"]
    if set(accepted_counts) != set(envs):
        raise ValueError("Collection environments do not match quotas")
    missing = {}
    total = 0
    for env, entry in envs.items():
        if set(accepted_counts[env]) != set(entry["by_level"]):
            raise ValueError("Collection strata do not match quotas")
        missing[env] = {}
        for level, cell in entry["by_level"].items():
            count = integer(accepted_counts[env][level], "accepted_count")
            total += count
            if count > cell["quota"]:
                raise ValueError("Select exactly the frozen quota, not surplus accepted data")
            missing[env][level] = cell["quota"] - count
    return dict(
        ready=total == decision["budget"],
        accepted=total,
        required=decision["budget"],
        missing=missing,
        quota_transferred=False,
    )
