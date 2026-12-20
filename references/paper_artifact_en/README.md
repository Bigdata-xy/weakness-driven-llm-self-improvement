# Structural Assistance and Dynamic Curriculum Training

This artifact provides four optimization-modeling environments, structural assistance prompts, discovery questions, fixed development sets, a recoverability-based curriculum allocator, and a cyclic LoRA supervised fine-tuning pipeline.

## Contents

| Path | Contents |
|---|---|
| [environments/jobshop/](environments/jobshop/README.md) | Job-shop scheduling, reference optimization, G3 assistance, execution and structural checks |
| [environments/inventory/](environments/inventory/README.md) | Inventory transfer, minimum-cost flow reference solutions, GA1 assistance and validation |
| [environments/socp/](environments/socp/README.md) | Second-order cone optimization, G2 assistance, reference solutions and validation |
| [environments/tsp/](environments/tsp/README.md) | Symmetric traveling salesperson problems, G3 assistance and MTZ-oriented validation |
| [prompts/](prompts/README.md) | Structural assistance text and routing descriptions |
| [data/probe/](data/probe/README.md) | 627 discovery questions with reference objective values |
| [training/curriculum/](training/curriculum/README.md) | Paired DEV measurements and two-stage integer quota allocation |
| [training/loop/](training/loop/README.md) | Fixed-teacher trajectory collection and 15-round LoRA SFT |

Each environment supports standalone execution. Model interaction uses an HTTP chat-completion service; candidate programs are evaluated with Gurobi. Environment requirements and commands are documented in the corresponding README.

## Data

The discovery collection contains 160 Job-shop, 144 inventory transfer, 136 SOCP, and 187 TSP questions. Each record contains `id`, `instruction`, `question`, and `answer`. Model inputs use `instruction` and `question`; scoring uses the reference objective in `answer`.

The fixed DEV sets drive curriculum allocation:

| Environment | Levels | Questions per level | Total |
|---|---|---:|---:|
| Job-shop | D0–D5 | 12 | 72 |
| Inventory | D0–D3 | 12 | 48 |
| SOCP | D1–D4 | 12 | 48 |
| TSP | N4–N6 | 12 | 36 |

Each measurement evaluates the 204 DEV questions under plain and assisted conditions, yielding 408 observations. Reference solutions are used internally by validators. Training collection excludes protected DEV instances and previously accepted mathematical instances.

## Training workflow

```text
Measure current learner R_t on fixed DEV
  → Allocate the next round's quotas
  → Generate mathematical instances and rewrite their wording with R_t
  → Collect assisted responses from fixed teacher R0
  → Validate execution and structure
  → Train on plain questions paired with accepted responses
  → Measure updated learner R_(t+1)
```

The allocator uses positive assisted-minus-plain pass-rate differences, a budget of 128 accepted samples, and an exploration fraction of 0.20. Its default measurement policy pairs plain execution acceptance with assisted joint execution-and-structure acceptance.

The default loop performs 15 rounds with 128 samples and one epoch per round. Four GPUs, one sample per device, and two gradient-accumulation steps give an effective batch size of eight and 16 optimizer updates per round. LoRA uses rank 64, alpha 128, and dropout 0.05. The maximum sequence length is 12,288 tokens; loss is computed over assistant tokens. Adapter parameters, optimizer moments, and the cumulative learning-rate schedule continue across rounds. R15 receives a final DEV measurement.

## Entry points

Run from this directory:

```bash
python -B training/curriculum/test_allocation.py
python -B training/loop/test_loop.py
python -B training/loop/pipeline.py --runtime training/loop/runtime.example.json
```

The first two commands run software tests. The third prints the configured loop plan. To run model collection and training, populate a runtime configuration with model, interpreter, output, device, and registry settings, then pass `--execute`.

Environment `reports/` directories contain software-check reports with test counts, CLI checks, source hashes, and solver versions. Tests use deterministic instances, handwritten programs, and synthetic observations. Candidate-code evaluation runs in a dedicated isolated computing environment with the appropriate solver license.
