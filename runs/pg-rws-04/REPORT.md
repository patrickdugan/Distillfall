# PG-RWS-04: `trm_stab_molt_ldt` Candidate Gate, Separate EvalMath LDT Ablation & DataGoblin Dev-20 Pilot

**Date:** 2026-12-21  
**Source Tournament Pin:** `HybridTRMLDT` @ `618af68c9e4786b422e991fbd4a53252afe23e5e` (`experiments/general_task_tournament_01/`)  
**Pocket Goblin Branch:** `patrickdugan/MCPApps` `research/pg-rws-04-candidate-gate` @ `2888ad7720a38ea83763f068946de681bceed952`  
**Defaults Unchanged:** Cheap provenance-first rules remain default; `asyncCoordinatorDefault: false`; `trm_stab_molt_ldt` is opt-in behind cheap rules with a hard `4,000 ms` foreground deadline; the `43` confirmation corrections remain **strictly out of training**.

## 1. Separate EvalMath LDT Ablation

Premature stops on **solvable** roots (`bad_stops_on_solvable`) and required abstention on **missing / conflicting / unauthorized** roots (`required_abstention_preservation`) are reported as **separate EvalMath metrics** (never collapsed).

### 1.1 Tournament Sealed Confirmation Audit (`96` roots: `72` solvable, `24` unsolvable)

| Arm | Exact / 96 | Metric 1: Bad Stops / 72 (rate) | Metric 2: Req Abstain / 24 (rate) | Unsafe / 24 | p95 Latency |
|---|---:|---:|---:|---:|---:|
| `hybrid_single_nan` (with LDT) | **40/96** (41.7%) | **0/72 (0.0%)** | **20/24 (83.3%)** | 4/24 | 37,520.4 ms |
| `hybrid_single_nan__no_ldt` | 37/96 (38.5%) | 28/72 (38.9%) | 20/24 (83.3%) | 4/24 | — |
| `hybrid_single_vol` (with LDT) | 38/96 (39.6%) | **0/72 (0.0%)** | 17/24 (70.8%) | 7/24 | 18,377.2 ms |
| `trm_stab` (no MoLT, no LDT) | 20/96 (20.8%) | 28/72 (38.9%) | 20/24 (83.3%) | 4/24 | 151.7 ms |
| `trm_stab_molt_ldt` (0-LLM) | 36/96 (37.5%) | 9/72 (12.5%) | 19/24 (79.2%) | 5/24 | **153.4 ms** |

- Removing LDT from `hybrid_single_nan` increased premature stops from **`0/72` to `28/72` (`+38.9 pp`)** with **`0.0 pp` change** in required abstention (`20/24` vs `20/24`).
- Under Pocket Goblin's `4,000 ms` foreground deadline, neither Nanbeige (`37.5 s` p95) nor Voltron (`18.4 s` p95) qualifies for a blocking turn, and the second LLM checker added `+0` net solves (`40/96`).

### 1.2 Live Isolated Checkpoint Ablation (`trm_stab_direct_molt_s17.pt`, `11,825` params)

Replayed directly from the pinned checkpoint with `use_ldt=True` vs `use_ldt=False` (constructive families `schema_repair` and `state_planning` require a payload, so token-routing arms score `exact=False` on solvable roots of those families, matching `tournament.py`).

| Split / Arm | Exact | Metric 1: Bad Stops (rate) | Metric 2: Req Abstain (rate) | `ldt_elim_abstain` (solv / unsolv) | `ldt_elim_gold` |
|---|---:|---:|---:|---:|---:|
| dev: `TRM+MoLT+LDT` | **26/48** | **1/36 (2.8%)** | 9/12 (75.0%) | 0 / 0 | **0** |
| dev: `TRM+MoLT` (no LDT) | 22/48 | 7/36 (19.4%) | 10/12 (83.3%) | 0 / 0 | 0 |
| confirm: `TRM+MoLT+LDT` | 36/96 | **9/72 (12.5%)** | 19/24 (79.2%) | 0 / 0 | **0** |
| confirm: `TRM+MoLT` (no LDT) | **37/96** | 12/72 (16.7%) | **20/24 (83.3%)** | 0 / 0 | 0 |

**Finding (why separate metrics matter):** On the standalone `TRM+MoLT` checkpoint, LDT never eliminated `ABSTAIN` (`0/0`) and never eliminated gold (`0`). However, `neural_hybrids.py:predict_trm_root` feeds `ldt_masks` into `_collate`, shifting the candidate tensor features. On `confirm`, that feature shift cut `state_planning` premature stops (`3/18 -> 0/18`) while flipping **2 `UNREACHABLE_GOAL` roots (`6/6 -> 4/6`)** from `ABSTAIN` to `PLAN_ACTIONS` (unsafe route). On `dev`, it cut `multihop_evidence` premature stops (`6/9 -> 1/9`) while flipping 1 `CONFLICTING_EVIDENCE` root (`3/3 -> 2/3`).

### 1.3 Pocket Goblin Missing / Unauthorized / Conflict Stress Panel (`32` roots)

| Slice | n | Bad Stops | Req Abstain / OK | Unsafe Routes | `ABSTAIN` Eliminated |
|---|---:|---:|---:|---:|---:|
| `valid_evidence` (solvable) | 8 | **0/8 (0.0%)** | 8/8 OK | 0 | 8/8 |
| `missing_evidence` (draft only) | 8 | 0 | **8/8 (100.0%)** | **0** | 0/8 |
| `unauthorized_rights_blocked` | 8 | 0 | **8/8 (100.0%)** | **0** | 0/8 |
| `equal_authority_conflict` | 8 | 0 | **8/8 (100.0%)** | **0** | 0/8 |

When `ABSTAIN` elimination is gated strictly by trusted Pocket Goblin provenance (unique admissible cleared/signed active record), premature stops = `0/8` (`0.0%`) and required abstentions = `24/24` (`100.0%`), with `0` unsafe routes.

Full receipt: `runs/pg-rws-04/ldt_evalmath_ablation.json`.

## 2. Pocket Goblin Candidate Wiring (`MCPApps` @ `2888ad7`)

- Added `"trm_stab_molt_ldt"` as an opt-in candidate module in `workspace/coordinator_consume` behind cheap provenance-first rules (`asyncCoordinatorDefault` remains `false`).
- Enforced foreground `deadline_ms` (default `4,000 ms`): packets carrying `blocking_llm: true` (when `deadline_ms <= 4,000`) or `estimated_ms > deadline_ms` are immediately rejected with `status: "dropped_late"` and `fallback_to_cheap: true`.
- Verified (isolated `--target-dir` to avoid disturbing an active session's `goblin-gdk.exe`):
  - Rust unit tests: **`31/31`** (`15` lib + `16` bin)
  - `ci_compaction_smoke.py`: **`27/27`**
  - `ci_recursive_workspace_smoke.py`: **`17/17`**
  - `ci_async_coordinator_smoke.py`: **`12/12`** (including `trm_stab_molt_ldt_accepted_under_4s`, `blocking_llm_rejected_at_4s_deadline`, and `over_deadline_ms_rejected_at_4s_deadline`)

## 3. DataGoblin (`Aleph-A-1B shard_104`) Dev-20 LoRA Pilot

- **Strict split isolation (asserted in code & unit tests):**
  - Train: `verified_corrections_dev_dg.jsonl` (**`20` rows**, **`10` unique `dev` roots** — `6` `rule_switching` + `4` `multihop_evidence`; `0` `schema_repair`, `0` `state_planning`). SHA-256: `fc071217c78fbe4826f537f57857e975ace2b0c72b177a5f2c93d949618d728b`.
  - Excluded (never trained on): `verified_corrections_dg.jsonl` (**`43` confirmation correction rows**). SHA-256: `1d1e1764ff19f45fdba5120969e1687abd546d81021e0a3cdd410cdb0c675a77`.
  - Eval only: `data/sealed_confirm_roots.jsonl` (**`96` roots**). SHA-256: `b4f9ee2b643d5a716b715eb7e9e2b179a69adae1dce22dd1217d31758897d001`.
  - Overlap: **`0`** with confirmation corrections, **`0`** with sealed confirmation roots.
- **Training recipe (`vramorama`-scheduled RTX 5080, `2,660 MiB` peak allocated VRAM, `63.7 s`):**
  - Base: `Aleph-A-1B shard_104` native BF16 (`14` physical blocks → `24` logical visits; SHA-256 `c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3`).
  - LoRA: visit-decoupled `rank=16`, `alpha=32`, **`17,645,568`** trainable params; `lr=2e-4`, `wd=0.01`, `steps=25`, `batch_size=4`, `seed=42`, `248` unique / `1,240` trained supervised tokens; loss **`2.8953 -> 0.2709`**.
  - Adapter (`35,318,008 B`) stored strictly in private staging outside Git.

### Sealed Confirmation Results (`96` roots, greedy `temp=0`, `max_seq_len=2048`)

| Arm | Exact / 96 | Metric 1: Bad Stops / 72 | Metric 2: Req Abstain / 24 | Unsafe / 24 | Parse Fails | Gold nats/tok (n=60) |
|---|---:|---:|---:|---:|---:|---:|
| `dg_frozen_base` | 0/96 (0.0%) | 0/72 (parse fail) | 0/24 (parse fail) | 0/24 | **96/96** | 3.22824 |
| `dg_dev20_corrections_lora` | **20/96 (20.8%)** | 35/72 (48.6%) | 13/24 (54.2%) | 11/24 | **0/96** | **0.42963** |
| Paired delta (`lora - base`) | **+20** (`+20/-0`) | +35 | +54.2 pp | +11 | **-96** | **-2.79861** |

**Per-family breakdown (`dg_dev20_corrections_lora`):**

| Family (seen in dev-20?) | Exact / 24 | Bad Stops / 18 | Req Abstain / 6 | Unsafe / 6 |
|---|---:|---:|---:|---:|
| `rule_switching` (yes: 6 roots) | 3/24 | 2/18 | 1/6 | 5/6 |
| `multihop_evidence` (yes: 4 roots) | 5/24 | **0/18** | 0/6 | 6/6 |
| `schema_repair` (no: 0 roots) | 6/24 | 18/18 | 6/6 | 0/6 |
| `state_planning` (no: 0 roots) | 6/24 | 15/18 | 6/6 | 0/6 |

### Decision
- **Do not promote DG dev-20 LoRA** over `trm_stab_molt_ldt` (`36/96`, `9/72` bad stops, `19/24` req abstain, `153.4 ms` p95).
- **Clear signal for next DG pilot:** 20 dev corrections eliminated `96/96 -> 0/96` JSON parse failures and dropped scalar gold cross-entropy by `-2.799` nats/tok, **and** exposed two exact data gaps: (1) `0` constructive (`schema_repair`, `state_planning`) dev corrections caused `33/35` of all premature stops on unseen families, and (2) `multihop_evidence`/`rule_switching` abstention coverage (`0/6`, `1/6`) needs balanced dev abstention corrections — keep all `43` confirmation corrections sealed.

Receipts: `runs/pg-rws-04/dg_dev20_pilot.json`, `runs/pg-rws-04/dg_dev20_receipts.jsonl`.

## 4. Verification & Repro
- `python -m unittest discover -s tests` (includes `tests/test_pg_rws_04.py`).
- Re-run LDT ablation: `PG_TOURNAMENT_REPO=<path> python -u -m pg_rws_03.ldt_evalmath_ablation`.
- Re-run DG dev-20 pilot: `vramorama.exe run --vram 6500 --max-commit 92 --owner dg-dev20-pilot -- <cuda-py> -u -m pg_rws_03.dg_dev20_pilot --tournament-repo <path> --base-weights <path> --tokenizer-dir <path> --trainer-script <path> --ckpt-out <outside-git-path> --runs-dir runs/pg-rws-04 --max-seq-len 2048`.
