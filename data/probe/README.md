# Discovery Probe Collection

`questions.jsonl` contains 627 questions with reference optimal objective values.

| Task | Questions |
|---|---:|
| Job-shop scheduling | 160 |
| Inventory transfer | 144 |
| Second-order cone optimization | 136 |
| Symmetric closed TSP | 187 |
| Total | 627 |

Each JSONL record contains:

- `id`: consecutive integer identifier from 1 to 627.
- `instruction`: task instruction.
- `question`: English problem statement.
- `answer`: numerical reference optimal objective value.

Questions and instructions preserve their source wording. Reference values are matched by question identifier and question-text SHA-256, preserving numerical precision. `manifest.json` records the dataset schema, counts, role, and SHA-256 checksum.

Use `instruction` and `question` as model input and `answer` for scoring under the selected execution and numerical-tolerance protocol. This collection supports capability probing and environment discovery. The 204 fixed environment DEV questions support curriculum feedback. Their question strings are distinct from those in this collection.
