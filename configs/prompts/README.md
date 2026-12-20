# Structural Assistance Prompts

`structural_assistance.json` provides four text parameters: `jobshop`, `inventory`, `socp`, and `tsp`. Instance placeholders use single braces. Text includes the response tags and execution-output conventions used by the corresponding prompts.

| Parameter | Application |
|---|---|
| `jobshop` | Simplified structural illustration. The standalone environment constructs full G3 in `environments/jobshop/implementation/guidance.py`, including relation ledgers and a general modeling-code framework. |
| `inventory` | F0 GA1 illustration with a location ledger. The environment routes assistance by defect type: F0/F1/F6 include location ledgers, and other focuses receive their corresponding relation guidance. |
| `socp` | Assistance for the `explicit_t_nonnegative_squared` variant. The environment selects guidance by semantic variant and modeling focus. |
| `tsp` | Full G3 with MTZ relations, response tags, execution order, and symmetric-cost expansion checks. This string matches `environments/tsp/config.json` exactly. |

Instance-specific assistance is derived from problem parameters and relations. Reference optima and solutions are reserved for validation. Environment configuration and guidance implementations specify the runtime assistance.
