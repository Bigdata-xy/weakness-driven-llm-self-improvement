# Fixed Development Set

This directory contains 48 questions across D1–D4, with 12 per level.

`dev_D1.json`, `dev_D2.json`, and `dev_D3.json` each contain 12 questions. `dev_D4_0.json` and `dev_D4_1.json` together contain 12 questions. Records include identifiers, types, levels, question text, mathematical instances, reference solutions, and double-cone diagnostics.

DEV questions support paired plain/assisted capability measurement and curriculum feedback. Reference values and solutions are reserved for internal validation; assistance is constructed from problem parameters. Training collection checks protected DEV instances.

`../examples.py` constructs deterministic software-test examples and synthetic observations. An online DEV measurement uses the configured model service and produces 96 validated responses.
