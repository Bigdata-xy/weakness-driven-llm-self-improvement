#!/usr/bin/env python3
"""Standalone Inventory solve, verify, generate, DEV probe and synthetic demos."""

import argparse
import json
from pathlib import Path
from environment import InventoryEnv
from client import HTTPModel
from implementation.generator import FOCUSES, SURFACE_MODES
from registry import build_registry
import examples


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "operation",
        choices=["solve", "verify", "generate", "probe", "demo", "demo-probe", "registry"],
    )
    p.add_argument("--instance")
    p.add_argument("--response")
    p.add_argument("--dev")
    p.add_argument("--records")
    p.add_argument("--registry", help="Explicit protection registry for new questions")
    p.add_argument("--protected-data", type=Path, help="JSONL containing id and question")
    p.add_argument("--base-url")
    p.add_argument("--model")
    p.add_argument("--difficulty", choices=["D0", "D1", "D2", "D3"], default="D1")
    p.add_argument("--focus", choices=sorted(FOCUSES), default="F0_minimum_inventory_slack")
    p.add_argument("--surface", choices=["explicit", "natural", "business"], default="explicit")
    p.add_argument("--mode", choices=sorted(SURFACE_MODES), default="P0_combined_inventory_rows")
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--question-seed", type=int, default=100001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.base_url and not args.model:
        p.error("--base-url requires --model")
    model = HTTPModel(args.base_url, args.model) if args.base_url else None
    registry = read(args.registry) if args.registry else None
    if args.operation == "registry":
        if not args.protected_data:
            p.error("registry requires --protected-data")
        result = build_registry(
            [
                json.loads(line)
                for line in args.protected_data.read_text().splitlines()
                if line.strip()
            ]
        )
    elif args.operation == "probe":
        if not args.records and model is None:
            p.error("probe requires --records or --base-url and --model")
        env = InventoryEnv(model, test_set_B=read(args.dev) if args.dev else examples.dev_set())
        result = env.capability_estimation(read(args.records) if args.records else None)
    elif args.operation == "demo-probe":
        if args.dev:
            p.error("demo-probe uses bundled DEV only")
        result = dict(
            synthetic_test=True,
            model_evaluation=False,
            statistics=InventoryEnv(None, test_set_B=examples.dev_set()).capability_estimation(
                examples.observations()
            ),
        )
    elif args.operation == "generate":
        if model is None or registry is None:
            p.error("generate requires --base-url, --model and --registry")
        if args.count < 1:
            p.error("--count must be positive")
        env = InventoryEnv(model, protected_registry=registry)
        specs = []
        for i in range(args.count):
            spec = examples.specification(
                args.difficulty, args.question_seed + i * 1000, args.focus, args.surface, args.mode
            )
            spec.update(
                model=args.model,
                split="train",
                id=f"inventory_{args.difficulty}_{args.question_seed+i*1000}",
            )
            specs.append(spec)
        accepted = env.generate_instance(args.seed, len(specs), specs)
        result = dict(
            mode="model_generation",
            new_model_inference=True,
            candidate_count=len(specs),
            accepted_count=len(accepted),
            audit=env.last_generation_audit,
            accepted=[dict(instance=x, response=y, reference=a) for x, y, a in accepted],
        )
    elif args.operation == "demo":
        x = examples.instance()
        model = examples.ScriptedModel([examples.rewrite_response(), examples.program(x)])
        env = InventoryEnv(model, protected_registry=examples.test_registry())
        accepted = env.generate_instance(42, 1, [examples.specification()])
        result = dict(
            mode="synthetic_handwritten_example",
            new_model_inference=False,
            accepted_count=len(accepted),
            audit=env.last_generation_audit,
        )
    else:
        if args.response and not args.instance:
            p.error("real verify requires --instance")
        x = read(args.instance) if args.instance else examples.instance()
        env = InventoryEnv(None)
        if args.operation == "solve":
            result = env.solve(x)
        else:
            response = Path(args.response).read_text() if args.response else examples.program(x)
            result = env.verify(
                x, response, seed=args.seed, model_name=args.model or examples.MODEL
            )
            result["synthetic_test"] = not bool(args.response)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
        print(
            json.dumps({"output": str(args.output), "operation": args.operation, "completed": True})
        )
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
