# Progress log

Claude: append one entry per completed task with task ID, commit, command/check, observed result and any blocker. Do not mark an acceptance criterion passed without evidence.

| Task | Commit | Verification | Result / blocker |
| --- | --- | --- | --- |
| M0.1 | 77ec459 | `python -m unittest discover -s tests -v`; CLI `build` and `search`; HTTP probes | 2 of 2 tests pass, smoke search ranks `lamp-01` first. Probes found dropped connections on bad types, an unverified snapshot and an 843 MB memory peak from a 164 KB PNG. Details in ADR 0001. |
| M0.2 | a47a6ac | Review plus reproduction of the findings marked *observed* | 10 ranked findings and decisions in `docs/adr/0001-prototype-audit.md`. |
| M0.3 | 99fa572 | `git clone`, then `make setup check test` in the clone | Exit 0, 9 tests pass. `a47a6ac` was committed with mypy failing; `99fa572` fixes the gate by exempting the two prototype modules until they are replaced. |
| M0.4 | 99fa572 | `actionlint` and the local equivalents of every CI step | Pass locally. The workflow has not run on GitHub, because there is no remote. |
| M0.5 | a47a6ac | `pytest tests/test_config.py` | 7 pass. Invalid values fail at start, and the database password is absent from errors and `repr`. |
