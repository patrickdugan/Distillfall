# DISTILLFALL-EVAL-SUITE-01 — Permanent Checkpoint Competency Scoreboard

Append-only leaderboard fed by `python -m eval_suite.scoreboard --ingest <receipt.json> --label <name> --lineage <aleph|nanbeige|inky|int4|control>`.
Basic Competence (`A–F`) is strictly separated from Specialized Pillars (`G`).

| Label | Lineage | Overall | Δ vs prev | Basic A–F | Spec G | A | B | C | D | E | F | G | Trunc | ParseErr | Wrong | FA | Tok | Lat | Cost | SHA-12 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `noop_control` | `control` | 0/58 (0.0%) | — | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 58 | 18 | 0 | 0 ms | `$0.00` | `f214702a54e2` |
| `oracle_control` | `control` | 58/58 (100.0%) | +100.0 pp | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 | 0 | 0 | 0 | 0 ms | `$0.00` | `8e80fe668f35` |
| `intellect4_free_v1` | `int4` | 55/58 (94.8%) | — | 96.0% | 87.5% | 100.0% | 87.5% | 100.0% | 90.0% | 100.0% | 100.0% | 87.5% | 2 | 0 | 1 | 0 | 13,949 | 1791 ms | `$0.00` | `70188e934a8d` |
| `inky_2_mini_free_v1` | `inky` | 56/58 (96.6%) | — | 98.0% | 87.5% | 100.0% | 87.5% | 100.0% | 100.0% | 100.0% | 100.0% | 87.5% | 0 | 0 | 2 | 0 | 25,748 | 6195 ms | `$0.00` | `bf174cf38f87` |
