"""Pure schedule, sample selection and durable artifact utilities."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def validate(config):
    for key in (
        "rounds",
        "updates_per_round",
        "accepted_per_round",
        "effective_batch_size",
        "world_size",
        "micro_batch_size",
        "gradient_accumulation_steps",
        "max_length",
        "lr_warmup_updates",
        "lr_decay_reference_updates",
        "attempts_per_accepted_slot",
    ):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(key)
    if (
        config["world_size"] * config["micro_batch_size"] * config["gradient_accumulation_steps"]
        != config["effective_batch_size"]
    ):
        raise ValueError("Distributed effective batch mismatch")
    if config["updates_per_round"] * config["effective_batch_size"] != config["accepted_per_round"]:
        raise ValueError("One full epoch must use every accepted sample exactly once")
    if config["num_train_epochs"] != 1.0:
        raise ValueError("Each round must train one full epoch")
    if config["replay"]:
        raise ValueError("This loop uses fresh accepted samples without replay")
    if (
        not 0 < config["lr_floor"] <= config["learning_rate"]
        or not 0 < config["lr_round_factor"] < 1
    ):
        raise ValueError("Invalid learning-rate configuration")


def lr_at(step, config):
    if type(step) is not int or step < 0:
        raise ValueError("Invalid global update index")
    return max(
        config["lr_floor"],
        config["learning_rate"]
        * config["lr_round_factor"] ** (step / config["lr_decay_reference_updates"])
        * min(1.0, (step + 1) / config["lr_warmup_updates"]),
    )


def select_exposure(rows, config, round_number):
    """Preserve all accepted samples; only the trainer shuffles their order."""
    validate(config)
    if len(rows) != config["accepted_per_round"]:
        raise ValueError("Accepted quota is incomplete")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sample identities")
    if type(round_number) is not int or not 1 <= round_number <= config["rounds"]:
        raise ValueError("Training round outside configured range")
    return list(rows)


def training_row(instance, result, plain_messages, teacher, writer):
    if result["model"] != teacher or not result["accepted"] or not result["raw_accepted"]:
        raise ValueError("Only jointly verified frozen-teacher responses can train the learner")
    if result["condition"] != "aux":
        raise ValueError("Expected assisted teacher response")
    response = result["response"]
    if any(
        f"<{tag}>" not in response or f"</{tag}>" not in response
        for tag in ("think", "model", "python")
    ):
        raise ValueError("Incomplete self-contained response format")
    if [x["role"] for x in plain_messages] != ["system", "user"]:
        raise ValueError("Expected plain system/user prompt")
    return dict(
        id=instance["id"],
        domain=instance["domain"],
        level=instance["level"],
        math_sha256=instance["math_sha256"],
        writer_model=writer,
        teacher_model=teacher,
        messages=plain_messages + [{"role": "assistant", "content": response}],
        accepted=True,
        private_guidance_removed=True,
    )
