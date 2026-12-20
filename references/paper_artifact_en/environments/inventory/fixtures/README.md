# Fixed Development Set

This directory contains 48 questions across D0–D3, with 12 per level.

`dev/D0.json` through `dev/D3.json` each contain 12 questions. Records include public question text, mathematical instances, and reference transfer solutions.

DEV questions support paired plain/assisted capability measurement and curriculum feedback. Reference values and solutions are reserved for internal validation; assistance is constructed from problem parameters. Training collection checks protected DEV instances.

`../examples.py` constructs deterministic software-test examples and synthetic observations. An online DEV measurement uses the configured model service and produces 96 validated responses.
