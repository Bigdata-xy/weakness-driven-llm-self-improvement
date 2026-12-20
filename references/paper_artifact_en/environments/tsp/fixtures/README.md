# Fixed Development Set

This directory contains 36 questions across N4–N6, with 12 per level.

`dev.json` contains the fixed questions, parameters, reference solutions, and message hashes.

DEV questions support paired plain/assisted capability measurement and curriculum feedback. Reference values and solutions are reserved for internal validation; assistance is constructed from problem parameters. Training collection checks protected DEV instances.

`../examples.py` constructs deterministic software-test examples and synthetic observations. An online DEV measurement uses the configured model service and produces 72 validated responses.
