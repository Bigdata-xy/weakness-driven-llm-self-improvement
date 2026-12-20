# Fixed-Teacher Cyclic LoRA SFT

The pipeline combines current-learner DEV measurement, dynamic quotas, controlled question rewriting, fixed-teacher response generation, environment validation, and continued LoRA SFT.

## Model roles and round sequence

1. Measure learner `R_t` on fixed DEV under plain and assisted conditions.
2. Freeze per-environment and per-level quotas for 128 accepted samples.
3. Generate mathematical parameters in the environment and rewrite question wording with `R_t`.
4. Generate assisted answers with fixed initial teacher `R0` and apply joint execution-and-structure acceptance.
5. Pair accepted answers with plain questions and train `R_t` to obtain `R_(t+1)`.
6. Measure the updated learner, including a final measurement after R15.

The service exposes the initial base weights as `frozen-r0` and updated adapters as `learner-rN`. The controller starts and releases its inference service around measurement and collection, then uses the configured devices for training.

## Default configuration

| Setting | Value |
|---|---|
| Training rounds | 15, R1–R15 |
| Accepted and trained samples per round | 128 |
| Epochs per round | 1 |
| GPUs / per-device batch / gradient accumulation | 4 / 1 / 2 |
| Effective batch / optimizer updates per round | 8 / 16 |
| LoRA rank / alpha / dropout | 64 / 128 / 0.05 |
| Optimizer | Fused AdamW, weight decay 0.01, gradient norm limit 1 |
| Precision | BF16, TF32, gradient checkpointing |
| Sequence acceptance limit | 12,288 tokens |
| Loss | Assistant completion tokens |
| Cross-round state | Adapter weights, optimizer moments, cumulative learning-rate index |

All 128 accepted samples enter one training epoch. Training order uses `training_seed + round`. The configured total is 1,920 samples and 240 optimizer updates. Learning rate at cumulative update index `s`, starting at zero, is:

```text
lr(s) = max(1e-6, 8e-6 * 0.98^(s/16) * min(1, (s+1)/4))
```

Warmup covers the first four cumulative updates. Each round uses its newly collected dataset.

## Setup and execution

Use Python 3.10+, PyTorch, Transformers, PEFT, Accelerate, vLLM, the environment dependencies, and a valid solver license. Training uses Transformers Trainer and four-process data parallelism; inference uses four-device tensor parallelism.

Copy `runtime.example.json` to a run directory and populate the local base-model path, Python executable, output directory, four GPU identifiers, and Job-shop, inventory, and SOCP protection registries. Keep the base-model directory fixed throughout the run.

```bash
python -B pipeline.py --runtime /path/to/runtime.json
python -B pipeline.py --runtime /path/to/runtime.json --execute
python -B test_loop.py
```

The first command displays the plan. `--execute` runs collection, validation, and training. Run candidate-code evaluation in a dedicated isolated environment. The service binds to localhost by default.

## Collection and state handling

The environment owns numerical data and mathematical relations; the current learner supplies controlled language rewrites. `pipeline.controls` specifies the generation focus for each domain. Default focuses include operation-key consistency for Job-shop (precedence chains at D0), minimum inventory and surplus for inventory, explicitly nonnegative thresholds for SOCP, and positive cycle-cover gaps for TSP.

Collection checks protected DEV hashes and question strings and tracks accepted mathematical hashes across rounds. Each level receives up to 12 candidate attempts per allocated slot. Quotas remain fixed throughout collection, and training starts after all quotas are satisfied. Accepted responses pass response-format, joint validation, and sequence-length checks. Training inputs contain the plain question; validators use assistance and reference information internally.

The run manifest freezes configuration, registry contents, and source hashes. Persisted DEV and collection records support continuation under matching inputs. Completed training checkpoints feed subsequent measurements. Training output directories are created fresh, and completed rounds provide adapters and optimizer state for the next round.

## Output layout

```text
RUN.json
R0/measurement/
R1/data/attempts/
R1/data/accepted.json
R1/data/training.json
R1/training/final_adapter/
R1/training/optimizer.pt
R1/training/COMPLETE.json
R1/measurement/
...
R15/measurement/
```

`test_loop.py` uses synthetic records and model substitutes to check model roles, quota completion, sample exposure, state scheduling, and final measurement.
