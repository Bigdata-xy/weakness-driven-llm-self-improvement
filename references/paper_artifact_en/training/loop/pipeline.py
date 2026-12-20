"""R0 DEV -> allocation -> learner rewriting -> frozen-teacher answers -> SFT -> DEV."""

import argparse
from contextlib import contextmanager
import importlib.util
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
import urllib.request
from common import ROOT, read, write, digest, validate, select_exposure, training_row

TRAINING = ROOT.parent
ENVIRONMENTS = TRAINING.parent / "environments"
spec = importlib.util.spec_from_file_location(
    "_loop_curriculum",
    TRAINING / "curriculum/__init__.py",
    submodule_search_locations=[str(TRAINING / "curriculum")],
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
curriculum = importlib.import_module("_loop_curriculum.run")
allocation = importlib.import_module("_loop_curriculum.allocation")
CLASSES = {"jobshop": "JobShopEnv", "inventory": "InventoryEnv", "socp": "SOCPEnv", "tsp": "TSPEnv"}
TEACHER = "frozen-r0"


def controls(domain, level):
    if domain == "jobshop":
        return dict(
            difficulty=level,
            conflict_mode="P5_machine_groups",
            compiler_focus=(
                "F1_precedence_chain_completion"
                if level == "D0"
                else "F4_operation_key_consistency"
            ),
            guidance_strength="G3",
            identity_profile_id="I0_canonical_zero_based",
            surface_ordinal=0,
            expression_profile="original",
        )
    if domain == "inventory":
        return dict(
            difficulty=level,
            surface_mode="P0_combined_inventory_rows",
            compiler_focus="F0_minimum_inventory_slack",
            expression_profile="explicit",
            natural_need_wording=True,
            explicit_balance_sentence=False,
            exact_need_conflict=False,
        )
    if domain == "socp":
        return dict(
            difficulty=level,
            semantic_variant="explicit_t_nonnegative_squared",
            modeling_focus="end_to_end",
        )
    if domain == "tsp":
        return dict(n=int(level[1:]))
    raise ValueError("Unknown domain")


@contextmanager
def service(runtime, config, parent, learner, log):
    """Own only this child process group; release its GPUs before SFT."""
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", runtime["port"]))
    command = [
        runtime["python"],
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        runtime["base_model"],
        "--served-model-name",
        TEACHER,
        "--host",
        "127.0.0.1",
        "--port",
        str(runtime["port"]),
        "--tensor-parallel-size",
        str(len(runtime["devices"])),
        "--gpu-memory-utilization",
        str(runtime["gpu_memory_utilization"]),
        "--max-model-len",
        "32768",
        "--enable-lora",
        "--max-lora-rank",
        str(config["lora_rank"]),
    ]
    if parent:
        command += ["--lora-modules", learner + "=" + str(parent / "final_adapter")]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, runtime["devices"]))
    base_url = f"http://127.0.0.1:{runtime['port']}"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        process = subprocess.Popen(
            command, stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        try:
            deadline = time.monotonic() + runtime["service_start_timeout"]
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"Model service exited; inspect {log}")
                try:
                    with urllib.request.urlopen(base_url + "/v1/models", timeout=2) as response:
                        names = {row["id"] for row in json.load(response)["data"]}
                    if {TEACHER, learner} <= names:
                        break
                except (OSError, ValueError, KeyError):
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("Model service readiness timed out")
                time.sleep(2)
            yield base_url
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def protected_dev():
    maths = set()
    questions = set()
    for domain in CLASSES:
        package, _, examples = curriculum.load_environment(ENVIRONMENTS, domain)
        impl = importlib.import_module(package.__name__ + ".environment")
        for row in examples.dev_set():
            p = row["package"]
            key = (
                impl.digest({"domain": "tsp", "mathematics": p["canonical_ir"]["matrix"]})
                if domain == "tsp"
                else impl.math_hash(p)
            )
            maths.add(key)
            questions.add(p["question"])
    return maths, questions


def collect(output, decision, cfg, runtime, base_url, learner, round_number, tokenizer, seen):
    """New coefficients per attempt; no substitution across frozen stratum quotas."""
    if (output / "accepted.json").exists():
        return read(output / "accepted.json")
    rows = []
    protected, questions = protected_dev()
    excluded = set(seen) | protected
    for domain_index, (domain, entry) in enumerate(decision["environments"].items()):
        package, client, _ = curriculum.load_environment(ENVIRONMENTS, domain)
        kwargs = (
            {} if domain == "tsp" else {"protected_registry": read(runtime["registries"][domain])}
        )
        writer = getattr(package, CLASSES[domain])(client.HTTPModel(base_url, learner), **kwargs)
        teacher = getattr(package, CLASSES[domain])(client.HTTPModel(base_url, TEACHER), **kwargs)
        for level_index, (level, cell) in enumerate(entry["by_level"].items()):
            accepted = []
            for attempt in range(cell["quota"] * cfg["attempts_per_accepted_slot"]):
                if len(accepted) == cell["quota"]:
                    break
                path = output / "attempts" / domain / level / f"{attempt:05d}.json"
                if path.exists():
                    audit = read(path)
                else:
                    seed = (
                        cfg["generation_seed"]
                        + round_number * 10000000
                        + domain_index * 1000000
                        + level_index * 100000
                        + attempt
                    )
                    specification = dict(
                        id=f"r{round_number}_{domain}_{level}_{attempt}",
                        domain=domain,
                        level=level,
                        split="train",
                        seed=seed,
                        model=learner,
                        controls=controls(domain, level),
                    )
                    audit = {"specification": specification, "accepted": False}
                    try:
                        instance = writer.render_instance(specification)
                        audit["instance"] = instance
                        if (
                            instance["math_sha256"] in excluded
                            or instance["package"]["question"] in questions
                        ):
                            raise ValueError("Protected or duplicate instance")
                        if domain == "tsp" and not writer._has_lower_cost_subtour(instance):
                            raise ValueError("No lower-cost disconnected cycle cover")
                        result = teacher.collect_verify_response(
                            instance, condition="aux", seed=seed
                        )
                        audit["validation"] = result
                        sample = training_row(
                            instance,
                            result,
                            teacher.make_messages(instance)["no_aux"],
                            TEACHER,
                            learner,
                        )
                        guidance = teacher.guidance(instance)
                        if guidance and guidance in result["response"]:
                            raise ValueError("Private guidance was quoted")
                        ids = tokenizer.apply_chat_template(
                            sample["messages"], tokenize=True, add_generation_prompt=False
                        )
                        if len(ids) > cfg["max_length"]:
                            raise ValueError("Response exceeds maximum length; no truncation")
                        audit.update(accepted=True, sample=sample)
                    except ValueError as exc:
                        audit["rejection"] = str(exc)
                    # Transport errors and unexpected implementation errors propagate, rather than count as failures.
                    write(path, audit)
                if audit["accepted"]:
                    sample = audit["sample"]
                    if sample["math_sha256"] in excluded:
                        raise ValueError("Duplicate persisted accepted instance")
                    excluded.add(sample["math_sha256"])
                    accepted.append(sample)
                    rows.append(sample)
            if len(accepted) != cell["quota"]:
                raise RuntimeError(
                    f'Collection budget exhausted: {domain}/{level} {len(accepted)}/{cell["quota"]}; quota not transferred'
                )
    counts = {
        e: {l: sum(r["domain"] == e and r["level"] == l for r in rows) for l in entry["by_level"]}
        for e, entry in decision["environments"].items()
    }
    if not allocation.collection_status(decision, counts)["ready"]:
        raise RuntimeError("Incomplete collection")
    write(output / "accepted.json", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config.json"))
    parser.add_argument("--runtime", required=True)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually call models and train; otherwise print plan",
    )
    args = parser.parse_args()
    cfg = read(args.config)
    validate(cfg)
    runtime = read(args.runtime)
    alloc_cfg = read(TRAINING / "curriculum/config.json")
    if alloc_cfg["budget"] != cfg["accepted_per_round"]:
        raise ValueError("Collection/allocation budget mismatch")
    if len(runtime["devices"]) != cfg["world_size"]:
        raise ValueError("Device count differs from training world size")
    if not args.execute:
        print(
            json.dumps(
                dict(
                    rounds=cfg["rounds"],
                    updates_per_round=cfg["updates_per_round"],
                    accepted_per_round=cfg["accepted_per_round"],
                    exposed_per_round=cfg["updates_per_round"] * cfg["effective_batch_size"],
                    teacher="R0 for every round",
                    writer="R_t for training R_(t+1)",
                    final_dev=True,
                ),
                indent=2,
            )
        )
        return
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(runtime["base_model"], local_files_only=True)
    output = Path(runtime["output"]).resolve()
    registries = {k: read(v) for k, v in runtime["registries"].items()}
    source_files = {
        str(p.relative_to(TRAINING.parent)): digest(p.read_text())
        for folder in (ROOT, TRAINING / "curriculum", ENVIRONMENTS)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix in (".py", ".json")
    }
    manifest = dict(
        config=cfg,
        runtime=runtime,
        allocation_config=alloc_cfg,
        registries=registries,
        source_files=source_files,
    )
    if (output / "RUN.json").exists():
        if read(output / "RUN.json") != manifest:
            raise ValueError("Run inputs changed; use a new output directory")
    else:
        if output.exists() and list(output.iterdir()):
            raise ValueError("Run output must be empty")
        write(output / "RUN.json", manifest)
    seen = set()
    for t in range(cfg["rounds"] + 1):
        parent = output / f"R{t}/training" if t else None
        if parent and not (parent / "COMPLETE.json").exists():
            raise ValueError("Missing completed learner checkpoint")
        learner = f"learner-r{t}" if t else TEACHER
        measurement = output / f"R{t}/measurement"
        next_round = output / f"R{t+1}"
        result_file = "observation.json" if t == cfg["rounds"] else "decision.json"
        need_measure = not (measurement / result_file).exists()
        need_collect = t < cfg["rounds"] and not (next_round / "data/accepted.json").exists()
        if need_measure or need_collect:
            with service(runtime, cfg, parent, learner, output / f"R{t}/service.log") as base_url:
                if need_measure:
                    curriculum.probe(
                        SimpleNamespace(
                            output=str(measurement),
                            environments=str(ENVIRONMENTS),
                            round=t,
                            model=learner,
                            checkpoint=f"R{t}",
                            base_url=base_url,
                            socp_registry=runtime["registries"]["socp"],
                            evaluate_only=t == cfg["rounds"],
                        ),
                        alloc_cfg,
                    )
                if need_collect:
                    collect(
                        next_round / "data",
                        read(measurement / "decision.json"),
                        cfg,
                        runtime,
                        base_url,
                        learner,
                        t + 1,
                        tokenizer,
                        seen,
                    )
        if t == cfg["rounds"]:
            break
        accepted = read(next_round / "data/accepted.json")
        seen.update(r["math_sha256"] for r in accepted)
        selected = select_exposure(accepted, cfg, t + 1)
        for name, value in [("training.json", selected)]:
            path = next_round / "data" / name
            if path.exists():
                if read(path) != value:
                    raise ValueError("Frozen exposure changed")
            else:
                write(path, value)
        train_output = next_round / "training"
        if not (train_output / "COMPLETE.json").exists():
            command = [
                runtime["python"],
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node",
                str(cfg["world_size"]),
                str(ROOT / "train.py"),
                "--config",
                str(Path(args.config).resolve()),
                "--base",
                runtime["base_model"],
                "--data",
                str(next_round / "data/training.json"),
                "--round",
                str(t + 1),
                "--output",
                str(train_output),
            ]
            if parent:
                command += ["--parent", str(parent)]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, runtime["devices"]))
            with (next_round / "training.log").open("a", encoding="utf-8") as log:
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
