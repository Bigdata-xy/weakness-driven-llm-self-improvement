# DEV-Driven Recoverability Allocation

This module converts paired fixed-DEV measurements of the current checkpoint into training quotas for the next round. Core allocation uses Python 3.10+ standard-library arithmetic. Online measurement uses the four environments and their model clients.

## Measurement

Default settings are budget `B=128`, exploration fraction `epsilon=0.20`, and seed 42. DEV contains 72 Job-shop, 48 inventory, 48 SOCP, and 36 TSP questions, with 12 per level. Plain and assisted responses produce 408 observations per checkpoint.

Two metric policies are available:

- `plain_execution_aux_joint`: `p` is plain execution pass rate; `a` is assisted joint execution-and-structure pass rate.
- `joint_both`: both rates use joint execution-and-structure acceptance.

Rates are calculated per level before taking their positive difference.

## Allocation

For environment `e`, level `l`, and `L_e` levels:

```text
r[e,l] = max(0, a[e,l] - p[e,l])
mean_r[e] = sum_l r[e,l] / L_e
Z = sum_e mean_r[e]

if Z > 0:
    q[e,l] = (1-epsilon) * r[e,l] / (L_e * Z)
             + epsilon / (E * L_e)
else:
    q[e,l] = 1 / (E * L_e)

q[e] = sum_l q[e,l]
q[l|e] = q[e,l] / q[e]
```

The budget is first allocated across environments, then across levels within each environment. Both stages use the largest-remainder method with lexicographic tie-breaking and exact rational arithmetic. Exploration mass is uniform across environments and then across their levels. The budget counts accepted training samples.

`decision.json` records the evaluation round, next training round, measurement policy, rates, priorities, probabilities, integer quotas, and configuration and observation hashes. Record validation checks completeness, pairing, model identity, seed, and level counts. Collection readiness requires all frozen per-level quotas to be satisfied.

## Commands

Run from this directory:

```bash
python -B test_allocation.py
python -B run.py index --output /tmp/dev_index.json
python -B run.py from-records --records records.json --index /tmp/dev_index.json \
  --round 0 --model MODEL_NAME --checkpoint IMMUTABLE_CHECKPOINT_ID --output allocation.json
python -B run.py allocate --observation observation.json --output decision.json
python -B run.py check-collection --decision decision.json --counts counts.json --output readiness.json
python -B run.py probe --base-url http://127.0.0.1:8000 --model MODEL_NAME \
  --checkpoint IMMUTABLE_CHECKPOINT_ID --round 0 \
  --socp-registry protected_registry.json --output /tmp/measurement_r0
```

Online measurement records each completed response and supports continuation with the same checkpoint and configuration. The caller supplies an immutable checkpoint identifier and maintains the corresponding service weights. Sampling, assistance, and validation settings come from the environments.

Per-question records contain `domain`, `question_id`, `level`, `condition`, `status`, `model`, `seed`, `raw_accepted`, and `accepted`. Conditions are `no_aux` and `aux`; validated records use `status="validated"`. Online records also include `checkpoint_id`. The `joint_both` policy requires the plain-condition joint-acceptance information.

Aggregate observations contain `evaluation_round`, `model_id`, `checkpoint_id`, `seed`, and `domains`. Each domain has a `by_level` mapping with `n`, `raw_correct`, `aux_correct`, and, where applicable, `no_aux_joint_correct`. All configured environments and levels are represented. Collection counts use `{environment: {level: count}}`.

## Files

- `allocation.py`: aggregation, probabilities, integer allocation, and collection checks.
- `run.py`: DEV indexing, online measurement, offline recomputation, and continuation.
- `config.json`: allocation defaults and level definitions.
- `test_allocation.py`: synthetic software tests for allocation and measurement control.
