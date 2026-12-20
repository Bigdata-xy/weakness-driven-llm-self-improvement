# Inventory Transfer Environment

`InventoryEnv` provides mathematical instance generation, controlled model rewriting, reference solving, structural assistance, response validation, candidate collection, and fixed-DEV feedback. This directory supports standalone use.

## Installation and software checks

Use Linux and Python 3.10+ with `gurobipy==13.0.2` and a valid Gurobi license for candidate-program evaluation. Execute generated programs in a dedicated isolated environment.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_checks.py --detached
.venv/bin/python run.py solve
.venv/bin/python run.py verify --output output/verification.json
.venv/bin/python run.py demo --output output/demo.json
.venv/bin/python run.py demo-probe --output output/demo_probe.json
```

`--detached` copies this environment to a temporary directory, clears `PYTHONPATH`, and runs its software checks. `demo` exercises the pipeline using scripted responses and handwritten programs; `demo-probe` exercises statistics with synthetic labels. Reports record functional tests, CLI checks, source hashes, and interpreter and solver versions.

## Problem, assistance, and validation

Each location has initial stock and a minimum ending-stock requirement. Nonnegative directed transfers connect all distinct locations. Transfers can pass through intermediate locations, with cost charged on each directed leg. Ending stock equals initial stock plus inflow minus outflow and must satisfy the location requirement. The objective minimizes total transfer cost.

| Level | Locations | Initially deficient locations | Multi-hop generation probability |
|---|---:|---|---:|
| D0 | 4 | 1–2 | 0.40 |
| D1 | 5 | 2–3 | 0.33 |
| D2 | 6 | 1–4 | 0.67 |
| D3 | 7 | 2–3 | 0.80 |

The generator samples stock and demand in 1–500 and directed costs in 1–50. Defect focuses F0–F6 cover minimum inventory and surplus, balance direction, directed costs, complete arc domains, multi-hop charging, index/cost consistency, and combined modeling. A multi-hop instance is identified by a strict cost improvement over direct surplus-to-deficit transport.

The learner rewrites five natural-language fields; the renderer inserts the fixed mathematical data. Public surfaces are `explicit`, `natural`, and `business`. The business surface uses a six-field semantic check by the current model. Rewriting allows two attempts and checks fields, numerical content, semantic phrases, text differences, and protected data.

GA1 assistance covers inventory balance, lower bounds, directed costs, complete arc domains, and transshipment. F0/F1/F6 add per-location stock-minus-demand ledgers; F2/F5/F6 add arc-key checks; F4 adds transshipment guidance.

Reference solutions use the included integer minimum-cost-flow algorithm. Response validation combines raw execution with a structural branch checking all `n(n-1)` directed flow variables, their costs and lower bounds, and `n` inventory constraints. The validator reconstructs flows, ending stock, and cost. It recognizes continuous and integer flows and specified equivalent constraint rearrangements.

Objective comparisons use relative and absolute tolerance `1e-4`; coefficient checks use absolute tolerance `1e-4`. Each execution branch has a 90-second timeout. Protection registries use normalized hashes and numeric-normalized five-word-shingle similarity with threshold 0.55.

## Fixed DEV and measurement

The fixed DEV set contains 48 questions across D0–D3, with 12 questions per level. Each question receives a plain response and an assisted response with answer seed 42, producing 96 observations.

- `raw_p1`: plain raw-execution pass rate.
- `aux_p1`: assisted joint execution-and-structure pass rate.
- `no_aux_joint_p1`: plain joint pass rate for additional analysis.

Environment-level rates average equally over levels. Curriculum priority uses the positive per-level difference between assisted joint and plain execution rates. DEV supports curriculum feedback; reference solutions are used internally by validation.

## Model service and interfaces

The HTTP client uses a compatible `/v1/chat/completions` service. Authentication is configured through `INVENTORY_API_KEY`. Response sampling uses temperature 0.5, top-p 0.9, repetition penalty 1.02, a maximum of 8,192 tokens, and one answer. Rewriting uses temperature 0.7, top-p 0.9, repetition penalty 1.02, and a maximum of 1,024 tokens.

```bash
.venv/bin/python run.py --help
.venv/bin/python run.py probe --help
.venv/bin/python run.py generate --help
```

Use `probe` with a model service or `--records` with validated per-question records. The Python environment exposes `render_instance`, `solve`, `collect_verify_response`, and `generate_instance`; the latter accepts an explicit candidate plan. The shared training controller handles quota completion, cross-round deduplication, and SFT export.

```bash
.venv/bin/python run.py registry --protected-data protected_questions.jsonl \
  --output inputs/protected_registry.json
```

Protected input records provide `id` and `question` (also accepting `en_question` or `en_question_original`). Supply the resulting registry to generation with `--registry`.

## Files

- `environment.py`: environment interface and validation orchestration.
- `client.py`: HTTP model client.
- `config.json`: prompts, sampling, and runtime configuration.
- `fixtures/`: fixed DEV questions and reference information.
- `examples.py`: deterministic examples and software-test responses.
- `run.py`: command-line entry point.
- `test_environment.py`: functional and interface tests.
- `run_checks.py`: standalone checks and report generation.
- `reports/`: software-check reports.
