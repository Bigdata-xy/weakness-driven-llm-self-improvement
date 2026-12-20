# Fixed Development Set

This directory contains 72 questions across D0–D5, with 12 per level.

`dev/` contains four JSON files per level, with three questions per file. Records include public question text, mathematical instances, operation-identity mappings, and reference optimal schedules.

DEV questions support paired plain/assisted capability measurement and curriculum feedback. Reference values and solutions are reserved for internal validation; assistance is constructed from problem parameters. Training collection checks protected DEV instances.

`../examples.py` constructs deterministic software-test examples and synthetic observations. An online DEV measurement uses the configured model service and produces 144 validated responses.
