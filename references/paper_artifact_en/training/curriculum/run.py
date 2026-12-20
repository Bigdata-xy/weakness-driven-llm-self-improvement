"""Offline allocation and live paired DEV measurement. No training is launched."""

from __future__ import annotations
import argparse
import hashlib
import importlib.util
import importlib
import json
from pathlib import Path
import sys

if __package__:
    from .allocation import aggregate_records, allocate, validate_index, collection_status
else:
    from allocation import aggregate_records, allocate, validate_index, collection_status

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental replacement of measured results.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def dev_index(environments, config):
    """Read fixed question fixtures without loading solver packages."""
    index = []
    for domain in config["levels"]:
        fixture = Path(environments) / domain / "fixtures"
        if domain == "tsp":
            files = [fixture / "dev.json"]
        elif domain == "socp":
            files = sorted(fixture.glob("dev_*.json"))
        else:
            files = sorted((fixture / "dev").glob("*.json"))
        for file in files:
            for row in read(file):
                question = row["question"] if domain == "tsp" else row["package"]["question"]
                index.append(
                    dict(
                        domain=domain,
                        id=row["id"],
                        level=row["level"],
                        question_sha256=hashlib.sha256(question.encode()).hexdigest(),
                    )
                )
    validate_index(index, config)
    return index


def load_environment(root, domain):
    name = "_curriculum_env_" + domain
    path = Path(root).resolve() / domain
    spec = importlib.util.spec_from_file_location(
        name, path / "__init__.py", submodule_search_locations=[str(path)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return (
        module,
        importlib.import_module(name + ".client"),
        importlib.import_module(name + ".examples"),
    )


def probe(args, config):
    """Sequential, resumable measurement; a partial run never releases a quota."""
    output = Path(args.output)
    index = dev_index(args.environments, config)
    registry = read(args.socp_registry)
    registry_keys = (
        "protected_question_sha256",
        "protected_normalized_surface_sha256",
        "protected_numeric_sequence_sha256",
        "protected_artifact_sha256",
    )
    if any(not isinstance(registry.get(key), list) for key in registry_keys):
        raise ValueError("Invalid SOCP isolation registry")
    environment_files = {}
    for domain in config["levels"]:
        root = Path(args.environments) / domain
        for path in sorted(root.rglob("*")):
            if path.is_file() and (path.suffix == ".py" or path.name == "config.json"):
                environment_files[str(Path(domain) / path.relative_to(root))] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
    header = dict(
        evaluation_round=args.round,
        model_id=args.model,
        checkpoint_id=args.checkpoint,
        seed=config["seed"],
        config=config,
        index=index,
        environment_files=environment_files,
        socp_registry=registry,
    )
    output.mkdir(parents=True, exist_ok=True)
    if (output / "decision.json").exists():
        raise ValueError("This measurement already has a decision; use a new output directory")
    metadata = output / "measurement.json"
    if metadata.exists():
        if read(metadata) != header:
            raise ValueError("Resume metadata differs; use the same checkpoint, config and DEV")
    else:
        if list(output.iterdir()):
            raise ValueError("New measurement requires an empty output directory")
        write(metadata, header)
    records = []
    classes = dict(jobshop="JobShopEnv", inventory="InventoryEnv", socp="SOCPEnv", tsp="TSPEnv")
    expected = {(r["domain"], r["id"]): r for r in index}
    for domain in config["levels"]:
        package, client, examples = load_environment(args.environments, domain)
        model = client.HTTPModel(args.base_url, args.model)
        rows = examples.dev_set()
        kwargs = {"protected_registry": registry} if domain == "socp" else {}
        env = getattr(package, classes[domain])(model, test_set_B=rows, **kwargs)
        for row in rows:
            indexed = expected[(domain, row["id"])]
            if (
                indexed["question_sha256"]
                != hashlib.sha256(row["package"]["question"].encode()).hexdigest()
            ):
                raise ValueError("Loaded DEV differs from the indexed questions")
            for condition in ("no_aux", "aux"):
                key = hashlib.sha256(
                    json.dumps([domain, row["id"], condition]).encode()
                ).hexdigest()
                path = output / "records" / (key + ".json")
                if path.exists():
                    record = read(path)
                else:
                    record = env.collect_verify_response(
                        row, condition=condition, seed=config["seed"]
                    )
                    record["checkpoint_id"] = args.checkpoint
                    write(path, record)
                records.append(record)
                print(
                    f'{len(records)}/{2 * len(index)} {domain} {row["level"]} {condition}',
                    flush=True,
                )
    observation = aggregate_records(
        records,
        index,
        config,
        evaluation_round=args.round,
        model_id=args.model,
        checkpoint_id=args.checkpoint,
    )
    if not (output / "observation.json").exists():
        write(output / "observation.json", observation)
    if getattr(args, "evaluate_only", False):
        return observation
    decision = allocate(observation, config)
    write(output / "decision.json", decision)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config.json"))
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("allocate", help="Allocate from complete per-stratum success counts")
    p.add_argument("--observation", required=True)
    p.add_argument("--output", required=True)
    p = subs.add_parser(
        "from-records", help="Validate paired per-question DEV records and allocate"
    )
    p.add_argument("--records", required=True, help="JSON array of validated observations")
    p.add_argument("--index", required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p = subs.add_parser("index", help="Export the fixed DEV identity and question-hash index")
    p.add_argument("--environments", default=str(ROOT.parent.parent / "environments"))
    p.add_argument("--output", required=True)
    p = subs.add_parser("check-collection")
    p.add_argument("--decision", required=True)
    p.add_argument("--counts", required=True)
    p.add_argument("--output", required=True)
    p = subs.add_parser("probe", help="Call a model, verify paired responses, then allocate")
    p.add_argument("--environments", default=str(ROOT.parent.parent / "environments"))
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--checkpoint", required=True, help="Immutable checkpoint label or weight hash")
    p.add_argument("--socp-registry", required=True)
    p.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Measure without allocating another training round",
    )
    p.add_argument("--round", type=int, required=True)
    p.add_argument(
        "--output", required=True, help="New directory, or identical interrupted measurement"
    )
    args = parser.parse_args()
    config = read(args.config)
    if args.command == "probe":
        probe(args, config)
        return
    if args.command == "index":
        result = dev_index(args.environments, config)
    elif args.command == "allocate":
        result = allocate(read(args.observation), config)
    elif args.command == "check-collection":
        result = collection_status(read(args.decision), read(args.counts))
    else:
        observation = aggregate_records(
            read(args.records),
            read(args.index),
            config,
            evaluation_round=args.round,
            model_id=args.model,
            checkpoint_id=args.checkpoint,
        )
        result = dict(observation=observation, decision=allocate(observation, config))
    write(args.output, result)


if __name__ == "__main__":
    main()
