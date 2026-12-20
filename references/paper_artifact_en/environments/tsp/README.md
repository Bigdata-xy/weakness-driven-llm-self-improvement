# Symmetric Traveling Salesperson Problems Environment

`TSPEnv` provides mathematical instance generation, controlled model rewriting, reference solving, structural assistance, response validation, candidate collection, and fixed-DEV feedback. This directory supports standalone use.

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

The environment generates symmetric closed TSP instances with four to six cities. Costs are positive integers from 10 to 100, with self-arcs excluded. Standard-library enumeration computes the optimal Hamiltonian tour and the optimal cycle cover.

The generator selects instances whose optimal cycle cover has multiple components and whose relative tour-versus-cover objective gap lies in 0.02–0.62:

```text
gap = (optimal_tour_cost - optimal_cycle_cover_cost) / optimal_tour_cost
```

The current model supplies a neutral organizational background sentence while the renderer preserves the mathematical conditions. Rewriting allows two attempts. Full G3 assistance supplies degree constraints, MTZ relations, response tags, execution order, and symmetric-cost expansion checks.

Raw acceptance executes the original response and compares its objective with the exact reference. Structured acceptance combines response tags, objective checks, MTZ-oriented language and code features, model-size lower bounds, and checks for the targeted cycle-cover defect. This branch uses heuristic structural checks. Joint acceptance is `raw_accepted and structured_accepted`.

Objective comparison uses `abs(observed-reference)/max(abs(reference),1) <= 1e-4`. Each execution branch has an outer timeout of 120 seconds. The raw branch configures one solver thread and a solver time limit of 180 seconds, subject to the outer timeout.

`config.json` contains the full assistance prompt and runtime settings. The `tsp` parameter in the shared prompt file matches this guidance text.

## Fixed DEV and measurement

The fixed DEV set contains 36 questions across N4–N6, with 12 questions per level. Each question receives a plain response and an assisted response with answer seed 42, producing 72 observations.

- `raw_p1`: plain raw-execution pass rate.
- `aux_p1`: assisted joint execution-and-structure pass rate.
- `no_aux_joint_p1`: plain joint pass rate for additional analysis.

Environment-level rates average equally over levels. Curriculum priority uses the positive per-level difference between assisted joint and plain execution rates. DEV supports curriculum feedback; reference solutions are used internally by validation.

## Model service and interfaces

The HTTP client uses a compatible `/v1/chat/completions` service. Authentication is configured through `TSP_API_KEY`. Response sampling uses temperature 0.5, top-p 0.9, repetition penalty 1.02, a maximum of 8,192 tokens, and one answer. Rewriting uses temperature 0.7, top-p 0.9, repetition penalty 1.02, and a maximum of 1,024 tokens.

```bash
.venv/bin/python run.py --help
.venv/bin/python run.py probe --help
.venv/bin/python run.py generate --help
```

Use `probe` with a model service or `--records` with validated per-question records. The Python environment exposes `render_instance`, `solve`, `collect_verify_response`, and `generate_instance`; the latter accepts an explicit candidate plan. The shared training controller handles quota completion, cross-round deduplication, and SFT export.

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
