# Job-shop Scheduling Environment

`JobShopEnv` provides mathematical instance generation, controlled model rewriting, reference solving, structural assistance, response validation, candidate collection, and fixed-DEV feedback. This directory supports standalone use.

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

Operations are identified by zero-based `(job, operation_position)` tuples. Each job follows a precedence chain. Machine-group input expands all unordered same-machine operation pairs; explicit-pair input uses the stated pairs. The objective minimizes makespan.

| Level | Jobs | Operations per job | Durations |
|---|---|---|---|
| D0 | 2 | 2 | 1–4 |
| D1 | 3 | 2 | 1–6 |
| D2 | 3–4 | 2–3 | 1–8 |
| D3 | 2–4 | 3–7 | 1–10 |
| D4 | 4–7 | 2 | 1 |
| D5 | 4–7 | 3–7 | 1–12 |

Generation selects instances within configured composite-complexity bands using operation counts, conflict counts, chain depth, and resource load. Defect focuses F0–F6 cover empty-conflict controls, precedence completion, machine-pair expansion, directional durations/gaps, operation-key consistency, completion-bound coverage, and combined compilation.

The fixed EB surface provides explicit natural-language descriptions. Public surface options are `original`, `business`, and `clarified`; the latter two use machine-group representations. The learner rewrites five language fields while the renderer preserves numerical data and relations.

Full G3 assistance is constructed in `implementation/guidance.py`. It provides operation and relation ledgers, defect-specific checks, data literals, a tight Big-M, and a general executable modeling framework. Reference optimal schedules and values are used by the validator.

Reference optimization uses Gurobi and verifies an optimal schedule. Structural validation checks response tags, variable and constraint counts, objective direction, operation start times, precedence, machine conflicts, and reconstructed makespan. Its audit branch may insert `IntFeasTol=1e-9` for recognized model-construction statements. Raw execution evaluates the original response separately. Joint acceptance requires both branches.

The structural checker recognizes several operation naming and container conventions and applies canonical model-size checks. Objective and schedule comparisons use tolerance `1e-4`; reference schedule verification uses `1e-5`. Each response execution branch has a 180-second timeout.

Protection registries use question and identifier hashes, normalized-text checks, and numeric-normalized trigram similarity with threshold 0.70. Generation checks both initial and rewritten question text.

## Fixed DEV and measurement

The fixed DEV set contains 72 questions across D0–D5, with 12 questions per level. Each question receives a plain response and an assisted response with answer seed 42, producing 144 observations.

- `raw_p1`: plain raw-execution pass rate.
- `aux_p1`: assisted joint execution-and-structure pass rate.
- `no_aux_joint_p1`: plain joint pass rate for additional analysis.

Environment-level rates average equally over levels. Curriculum priority uses the positive per-level difference between assisted joint and plain execution rates. DEV supports curriculum feedback; reference solutions are used internally by validation.

## Model service and interfaces

The HTTP client uses a compatible `/v1/chat/completions` service. Authentication is configured through `JOBSHOP_API_KEY`. Response sampling uses temperature 0.5, top-p 0.9, repetition penalty 1.02, a maximum of 8,192 tokens, and one answer. Rewriting uses temperature 0.7, top-p 0.9, repetition penalty 1.02, and a maximum of 1,024 tokens.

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
