# ACCOUNT-INKY-01 — Verified Accounting Export for Distillfall

Exported from `MoralityLabAI/EvalMath@fc26874c64b329f3a4c7aa7d72c3bee8be4cce0b` (`research/account-inky-01`).

- `distillfall_v1_decisions.jsonl` (`6,261,609` B, SHA-256 `dd9b5a71f7c79af6998195160027352fee898ac96f78034af1a5bfa47c795199`): 5,000/5,000 `train`-only rows passing `distillfall.py::_reviewed_example` (`4,375 route`, `625 abstain`).
- `account_inky_01_verified_traces.jsonl` (`1,327,718` B, SHA-256 `a0281edb815789c14a71ba068c63eae4b1ba6dd6547680ef0c9ae0dee8a053e7`): 1,395 unique ledger-verified traces (`720 cyborg_exact_calc`, `555 symbolic_ledger_assisted`, `120 neural_only`, incl. `81` `INTELLECT-4` and `74` `Stock Inkling-2-Mini` verified rollouts).
- `export_manifest.json`: provenance, license (`first-party-synthetic-apache-2.0-moralitylabai`), excluded holdout (`Entendre/Crypto-Accounting-Bench`), and zero dev/sealed leakage verification.
- Banked specialist adapter: `tinker://f78ba144-6b19-5b41-9827-c669be632018:train:0/sampler_weights/account-inky-01-v3-cyborg-r16-ep1-s90` (`128/128 = 100.0%` fresh `dev_confirm_v2`, `1.000` ev F1, `0.000` false rec, `$0.00` free SKU cost).
- Report: https://github.com/MoralityLabAI/EvalMath/blob/fc26874c64b329f3a4c7aa7d72c3bee8be4cce0b/paper/account_inky_01.md
