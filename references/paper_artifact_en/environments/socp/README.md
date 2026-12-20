# Second-Order Cone Optimization Environment

`SOCPEnv` provides mathematical instance generation, controlled model rewriting, reference solving, structural assistance, response validation, candidate collection, and fixed-DEV feedback. This directory supports standalone use.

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

The reference problem minimizes `c^T x` subject to `A_eq x = b_eq` and cone blocks `y_k = B_k x + d_k`, `t_k = a_k^T x + beta_k`, and `||y_k||_2 <= t_k`. Primary and affine-vector variables are free; cone thresholds are nonnegative.

| Level | x dimension | Primary equalities | Cone blocks |
|---|---:|---:|---:|
| D1 | 2 | 0 | 2 |
| D2 | 3 | 1 | 3 |
| D3 | 4 | 1 | 3 |
| D4 | 5 | 2 | 4 |

The generator includes a boundedness cone and a sign-sensitive cone. Six variants cover `free_t_squared`, `free_t_squared_reversed`, `visible_links_only`, `norm_hard_negative`, `explicit_t_nonnegative_squared`, and `explicit_standard_norm`. Reference computation uses the standard convex interpretation requested by the question and also calculates a free-threshold squared-model diagnostic. Selected variants require a reference objective gap of at least 0.05.

The learner rewrites seven language fields. The renderer inserts fixed parameters, domains, and relations. Rewriting checks the field set, word lengths, numerical content, uniqueness, variation, protection registry, and mathematical hashes.

G2 assistance combines a modeling checklist with a semantic ledger selected by `semantic_variant` and `modeling_focus`. The complete prompt in `config.json` corresponds to `explicit_t_nonnegative_squared` with `end_to_end` focus.

Raw acceptance checks execution and the reference objective. Structured acceptance checks response format, execution, objective, variable domains, variable counts, linear equalities, cone counts, and protection rules. `strict_accepted` additionally applies semantic-keyword checks; `accepted` combines raw and structured acceptance. The structural checker recognizes its configured canonical model forms.

Objective comparison uses `abs(observed-reference)/max(abs(reference),1) <= 1e-4`. Each response execution branch has a 180-second timeout. Gurobi solves both the convex reference and the nonconvex diagnostic, with optimal status required for reference construction.

For online use, supply a protected-data registry as described by the `registry` command in `run.py`.

## Fixed DEV and measurement

The fixed DEV set contains 48 questions across D1–D4, with 12 questions per level. Each question receives a plain response and an assisted response with answer seed 42, producing 96 observations.

- `raw_p1`: plain raw-execution pass rate.
- `aux_p1`: assisted joint execution-and-structure pass rate.
- `no_aux_joint_p1`: plain joint pass rate for additional analysis.

Environment-level rates average equally over levels. Curriculum priority uses the positive per-level difference between assisted joint and plain execution rates. DEV supports curriculum feedback; reference solutions are used internally by validation.

## Model service and interfaces

The HTTP client uses a compatible `/v1/chat/completions` service. Authentication is configured through `SOCP_API_KEY`. Response sampling uses temperature 0.5, top-p 0.9, repetition penalty 1.02, a maximum of 8,192 tokens, and one answer. Rewriting uses temperature 0.7, top-p 0.9, repetition penalty 1.02, and a maximum of 1,024 tokens.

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
