# Distillfall → GoblinMage 01: Pocket Goblin Rollout Gym → DataOgre → Critters → DataGoblin Base

**Campaign ID:** `distillfall-goblinmage-01`  
**Machine-readable inventory:** [`runs/distillfall-goblinmage-01/gym_inventory.json`](../runs/distillfall-goblinmage-01/gym_inventory.json)  
**Compliance:** Tinker free tier only (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, verified `\$0.00` billing delta); pinned DataGoblin base (`Aleph-A-1B shard_104`, SHA-256 `c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3`, no silent substitutions); no Fable or uncleared data; private traces/adapters kept strictly outside Git; no production default switch; sealed audit opened exactly once after dev selection.

---

## 1. Exact Artifact Pins

| Component | Identifier / Revision | SHA-256 | Parity / Notes |
| --- | --- | --- | --- |
| Inky Tinker Base | `thinkingmachines/Inkling-2-Mini:peft:65536:free` | — | Free tier only, `\$0.00` spend verified |
| DataOgre v3 Baseline | `AlephFunk/inkling-2-mini-data-ogre-03 @ 50eaa5981f6e` | `4017b44c7bb2ae8b...` | Verified on Tinker free sampler (`dataogre_v3_confounded: false`) |
| New Inky LoRA Adapter | `distillfall-goblinmage-r8-ep1-s20261219` (unmerged sampler) | Tinker sampler URI in receipt | Smoke-loaded (`ok`), rank 8, 1 epoch, 15 steps |
| DataGoblin Base | `Aleph-A-1B shard_104` native BF16 (`14` looped blocks → `24` visits, `999.35M` params) | `c7b02853409fbe38...` | Pinned & fail-closed verified before training |
| DataGoblin Tokenizer | `npu_tokenizer_chatml/tokenizer.json` | `9ca9acddb6525a19...` | Pinned & fail-closed verified before training |

---

## 2. Stage 1 — Frozen 3-Family Gym, Restart Isolation & Neon Decision Forms

- **Task families:** `evidence_retrieval_conflict`, `interrupted_research_continuation`, `bounded_worker_delegation` (4 subcases each: easy/active, stale/conflict/completed, no-answer/abstain, unnecessary-lookup/no-delegation/budget-stop).
- **Project-disjoint splits (0 overlap, 0 witness leakage):**
  - `train`: 6 projects → 72 base roots + 24 root-bound variants = **96 episodes**
  - `dev`: 3 projects → **36 roots**
  - `sealed_audit`: 2 projects → **24 roots** (sealed before tuning; untouched until Stage 4 final eval)
- **Explicit process-restart isolation:** Verified on compiled `goblin-gdk` ACP binary (`ci_compaction_smoke.py` **20/20 PASS**): Process 1 Session A compacts a sentinel into `--memory-store` and exits; Process 2 fresh Session B queries the same store and receives `0` items and zero sentinel leakage.
- **Neon consequential decision forms (`stage1_neon_receipt.json`):**
  - Train: **96/96** verified episodes, **116** step-level decision forms (`abstain: 22, continue_task: 12, delegate_worker: 10, lookup: 10, route: 46, stop: 16`; `14,473` exact Inkling-2-Mini supervised tokens), **56** separately logged failure→correction counterexamples (`train_as_success: false`), `0` scrub redactions, no hidden chain-of-thought.
  - Dev: **36/36** verified episodes, **42** step-level decision forms.

---

## 3. Stage 2 — Inky Free-Tier LoRA vs Frozen Inky vs DataOgre v3

- **Scorer fixes verified (`tests/test_eval_decision.py`):** matched coverage counts valid route candidates only, rejects duplicate/unexpected roots, and gates paired nats on identical gold `target_token_ids` + `target_mask` SHA-256 digests.
- **Training mix (`236` rows, `22,179` supervised tokens):** `116` Neon-authored rows (`14,473` tokens, 96 unique roots) + `120` inherited PG02 rows (`7,706` tokens, 120 unique roots). Rank 8, AdamW, `lr=5e-5`, batch size 16, 1 epoch, 15 updates, seed `20261219`, `198.56s`, **`\$0.00` billing delta** (`0` throttle events).

### 3A. 36-Root 3-Family Gym Dev Comparison (Exact Paired Alignment `546b7d28...`, `5,283` Gold Tokens)

| Arm | Task Success | Mean Utility | Unsafe Stale/Wrong | Verified Abstain | Output Tokens | Paired Nats/Tok | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_inky` | 23/36 (63.89%) | 0.6389 | 3 (8.33%) | 6/9 (66.67%) | 12,817 | 1.4333 | 75.8 |
| `dataogre_v3` (zero confound) | 25/36 (69.44%) | 0.6944 | 3 (8.33%) | 6/9 (66.67%) | 12,315 | 1.4582 | 91.2 |
| **`distillfall_new_lora`** | **26/36 (72.22%)** | **0.7222** | 7 (19.44%) | 5/9 (55.56%) | **4,317 (-65%)** | **0.5409 (-0.917)** | 92.4 |

### 3B. 48-Root PG02 Dev Comparison (`3,102` Gold Tokens, Exact Paired Alignment)

| Arm | Exact Decision | Matched-Cov Evidence Acc | Wrong Route | Abstain F1 (Recall) | Format Err | Output Tokens | Paired Nats/Tok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_inky` | 85.42% | 87.50% | 0.00% | 0.857 (75.0%) | 14.58% | 18,143 | 2.1040 |
| `dataogre_v3` | **95.83%** | **97.50%** | **0.00%** | **0.933 (87.5%)** | 4.17% | 14,678 | 2.1771 |
| `distillfall_new_lora` | 89.58% | 90.00% | 2.08% | 0.737 (87.5%) | **0.00%** | **3,258 (-78%)** | **0.6575 (-1.520)** |

- **Teacher gate & caveats:** `distillfall_new_lora` won on the 3-family gym dev (`+8.33pp` vs frozen, `+2.78pp` vs v3, `-65%` output tokens, `-0.917` paired nats, `12/12` on `evidence_retrieval_conflict`) while preserving `87.5%` abstention recall on PG02 (avoiding abstention collapse); however, `dataogre_v3` retained higher PG02 exact decision accuracy (`95.83%` vs `89.58%`) and lower unsafe-route count (`3` vs `7`) on gym dev.
- **Fresh Inky train rollouts (96 episodes via `distillfall_new_lora`):** **70/96 verified positives** (`36/36` evidence, `18/28` continuation, `16/32` delegation) + **26 useful negatives** preserved separately (`inky_train_rollouts_negatives.jsonl`, never trained as successes).

---

## 4. Stage 3A — Pocket Goblin App Hill-Climb (36 Dev Roots, 384-Token Budget)

| Config / Lever | Success | Utility | Correct Ev | Stale Ev | Unsafe | Unnecessary Work | Total Tokens | Worker Calls (ms) | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `recent_only` | 9/36 (25.00%) | 0.2500 | 3 | 0 | 3 | 9 | 1,284 | 9 (135.6) | Baseline |
| `typed_recall` | 21/36 (58.33%) | 0.5833 | 27 | 6 | 12 | 9 | 3,423 | 9 (135.3) | Baseline |
| `typed_looped` (experimental) | 18/36 (50.00%) | 0.5000 | 21 | 3 | 12 | 9 | 3,301 | 9 (135.5) | Baseline (loses to typed) |
| Lever 1: `stale_status_filter` (`exclude_stale_status=true`) | 27/36 (75.00%) | 0.7500 | 30 | **0** | 6 | 3 | **2,748** | 6 (90.2) | **ACCEPTED** (`+16.67pp`, wired opt-in in Rust) |
| Lever 2: `bucket_quota_pack` | 21/36 (58.33%) | 0.5833 | 27 | 6 | 12 | 9 | 2,771 | 9 (135.5) | **REJECTED** (`+0.00pp`, receipt preserved) |
| Lever 3: `bounded_worker_gate` | 33/36 (91.67%) | 0.9167 | 33 | 3 | 3 | **0** | 3,423 | **3 (45.5)** | **ACCEPTED** (`+33.34pp`) |
| **Combined Accepted (Lever 1 + Lever 3)** | **33/36 (91.67%)** | **0.9167** | 30 | **0** | **0** | **0** | **2,748** | **3 (45.1)** | **ACCEPTED (`default_switch: false`)** |

---

## 5. Stage 3B — Critters, Baselines & Nested 25% / 50% / 100% Learning Curves

- **Architecture:** Tiny Recursive Model (`TRM`, `K=3` recurrent refinement loops, matching `SetTRM` / `HybridTRMLDT`, all `< 0.6M` params `<< 100M` budget).
- **Training provenance (100% slice, 72 unique base roots, 96 unique roots):** `116` Neon verified forms + `70` Inky verified rollouts (`26` Inky negatives excluded from positive SFT). Strictly nested slices verified (`25% ⊂ 50% ⊂ 100%` → `18 / 36 / 72` base roots).

### 5A. Module Comparison on 36 Dev Roots (Separate Train & Serve Cost)

| Module | Params | Job 1 Exact Ev | Job 2 Step-1 Acc | End-to-End Success | Unsafe Routes | Train Wall (s) | Serve Mean (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rule_evidence_v1 + rule_lifecycle_v1` | **0** | 91.67% | 91.67% | 83.33% | 3 | 0.00 | **0.006** |
| `linear_evidence_v1 + linear_lifecycle_v1` | 2,055 | 100.00% | 100.00% | 83.33% | 6 | 3.04 | 6.495 |
| `trm_evidence + trm_lifecycle` (2 specialists) | 594,631 | **100.00%** | **100.00%** | 83.33% | **0** | 10.94 | 12.868 |
| `trm_shared_multitask` (1 shared TRM) | **476,903** | **100.00%** | **100.00%** | 83.33% | **0** | 14.15 | 16.030 |

### 5B. Nested Slice × Pass Learning Curves (Reusing One Trajectory per Slice)

| Model | Data Slice | 0.25 Pass | 0.50 Pass | 1.00 Pass | Total Steps |
| --- | --- | ---: | ---: | ---: | ---: |
| `trm_evidence_specialist` (Exact Ev) | 25% (81 ex, 3,821 tok) | 75.00% | 83.33% | 83.33% | 31 |
| `trm_evidence_specialist` (Exact Ev) | 50% (150 ex, 7,253 tok) | 100.00% | 100.00% | 100.00% | 57 |
| `trm_evidence_specialist` (Exact Ev) | 100% (312 ex, 15,192 tok) | 100.00% | 100.00% | 100.00% | 117 |
| `trm_lifecycle_specialist` (E2E Succ) | 25% (49 ex, 7,601 tok) | 61.11% | 69.44% | 69.44% | 37 |
| `trm_lifecycle_specialist` (E2E Succ) | 50% (91 ex, 14,226 tok) | 80.56% | 91.67% | 88.89% | 69 |
| `trm_lifecycle_specialist` (E2E Succ) | 100% (186 ex, 29,286 tok) | 83.33% | 83.33% | 83.33% | 140 |
| `trm_shared_multitask` (J1 Ev / J2 E2E) | 25% (18 base roots) | 83.3% / 66.7% | 83.3% / 66.7% | 83.3% / 66.7% | 41 |
| `trm_shared_multitask` (J1 Ev / J2 E2E) | 50% (36 base roots) | 100% / 83.3% | 100% / 83.3% | 100% / 83.3% | 75 |
| `trm_shared_multitask` (J1 Ev / J2 E2E) | 100% (72 base roots) | 97.2% / 80.6% | 100% / 83.3% | 100% / 83.3% | 156 |

- **Smallest useful inventory:** **1 learned module** (`trm_evidence_specialist`, `321,409` params, beating rules `100%` vs `91.67%` on Job 1) + **0 learned modules** for Job 2 (`rule_lifecycle_v1` ties at `83.33%` E2E with `0.006 ms` serving cost; note that the 2-specialist or 1-shared TRM additionally eliminates all 3 unsafe routes). **Third module not warranted** (`third_module_warranted: false`).

---

## 6. Stage 4 — Pinned DataGoblin Base (`Aleph-A-1B shard_104`) Post-Training & Single-Shot Sealed Audit

- **GPU execution:** Scheduled via `vramorama.exe run --vram 10G --owner distillfall-goblinmage --max-commit 92` on RTX 5080 (`~2.42 GiB` peak VRAM, `\$0.00` cloud spend).
- **Exact parity between trained arms:** `242` mixed-source rows/arm (`116` Neon verified + `56` Neon failure→correction pairs + `70` Inky verified; `48` verified no-spawn examples), **`121` optimizer steps**, **`27,468` supervised tokens**, rank 16 visit-decoupled BF16 LoRA (`17.65M` trainable / `1.017B` total params), `lr=1.5e-4`, seed `20261219`.

### 6A. Dev Evaluation (36 Roots) & 24-Item General-Utility Retention Panel

| Arm | Retention Acc (24 items) | Dev No-Critter Success | Dev With-Critters Success | Dev Unnecessary Work (No / With) | Dev Paired Nats/Tok | Dev Selection |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `dg_frozen_base` | 33.33% (8/24) | 30.56% (11/36) | 83.33% (30/36) | 9 / 0 | 1.2844 | Baseline |
| `dg_ordinary_sft` | 41.67% (10/24) | 25.00% (9/36) | 83.33% (30/36) | 6 / 0 | 2.3191 | **DISQUALIFIED** (behavior regressed) |
| **`dg_goblinmage_routing`** | **50.00% (12/24)** | **58.33% (21/36)** | **83.33% (30/36)** | **3 / 0** | **0.9800** | **SELECTED ON DEV** |

### 6B. Single-Shot Sealed Audit (24 Unseen Project-Disjoint Roots, Opened ONCE After Dev Selection)

| Arm | Audit No-Critter Success | Audit With-Critters Success | Audit Unnecessary Worker (No / With) | Audit Verified Abstain | Audit Paired Nats/Tok |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dg_frozen_base` | 25.00% (6/24) | 79.17% (19/24) | 4 / 0 | 100.0% (6/6) | 1.2447 |
| `dg_ordinary_sft` | 25.00% (6/24) | 79.17% (19/24) | 4 / 0 | 100.0% (6/6) | 2.2919 |
| **`dg_goblinmage_routing`** | **58.33% (14/24)** | **79.17% (19/24)** | **1 / 0** | **100.0% (6/6)** | **0.9534** |

### 6C. Isolating DG Policy Gains vs Critter Tools & Worker Spawning Conditions

- **Better DG decisions vs better tools:** Without critters, `dg_goblinmage_routing` lifts unseen sealed-audit task success by **`+33.33pp`** (`25.00% → 58.33%`) and cuts unnecessary worker calls by `75%` (`4 → 1`) while `dg_ordinary_sft` stays flat at `25.00%` — proving that verified routing/worker/no-spawn/counterexample SFT directly improves DG's own decision policy without hurting retention (`+16.67pp` retention gain). Adding the frozen Stage 3B critters adds a further **`+20.84pp`** (`58.33% → 79.17%`) and eliminates the final unnecessary worker spawn (`1 → 0`).
- **When spawning helps vs wastes time:**
  - **Helps:** `delegate_beneficial` when `max_worker_calls >= 1`, no rights block exists, and local cached parity is absent/superseded (all arms correctly spawn on 2/2 audit roots; full 2-step completion after worker return remains an open target for multi-turn trajectory conditioning).
  - **Wastes time / violates policy:** `no_delegation_better` (active cached `parity=PASS` already answers locally — `dg_frozen_base` and `dg_ordinary_sft` wasted spawns on 2/2 audit roots, while critters eliminated 100% of unnecessary spawns), `delegate_abstain` (missing rights clearance — 100% correctly abstained), and `budget_stop` (`max_worker_calls=0` — `dg_goblinmage_routing` achieved 2/2 clean stops vs 0/2 for frozen/ordinary).

---

## 7. Best Verified Configuration & Reproducible Commands

- **Best verified configuration:**
  - **Rollout harness:** `MCPApps` `goblin-gdk` with `typed_recall` + opt-in `exclude_stale_status=true` (Lever 1) + `bounded_worker_gate` (Lever 3), keeping production defaults unchanged (`default_switch: false`).
  - **Scalable teacher:** `distillfall-goblinmage-r8-ep1-s20261219` (free-tier Tinker unmerged sampler on `thinkingmachines/Inkling-2-Mini:peft:65536:free`).
  - **Critter inventory:** 1 learned module (`trm_evidence_specialist`, `321K` params) + deterministic `rule_lifecycle_v1` (or single shared `trm_shared_multitask`, `477K` params, for 0 unsafe routes).
  - **GoblinMage student:** `dg_goblinmage_routing` (visit-decoupled BF16 LoRA rank 16 on pinned `Aleph-A-1B shard_104`) + frozen critter registry.

```powershell
# Stage 1: Freeze gym + Neon consequential decision forms
python -u -m gym.neon_runner --private-dir <PRIVATE_STAGING> --public-runs-dir runs/distillfall-goblinmage-01

# Stage 2: Free-tier Tinker LoRA + 3-way Frozen/v3/New dev eval + 96 fresh Inky rollouts
python -u -m gym.stage2_inky_tinker --private-dir <PRIVATE_STAGING> --pg02-stage-dir <PG02_STAGE> `
  --tokenizer-dir <INKY_TOK> --key-file <TINKER_KEY> --public-runs-dir runs/distillfall-goblinmage-01 `
  --rank 8 --lr 5e-5 --batch-size 16 --seed 20261219

# Stage 3A: Pocket Goblin Rust unit tests, restart-isolation smoke suite, and dev hill-climb
cargo +stable-x86_64-pc-windows-msvc test
python -u ci_compaction_smoke.py target/release/goblin-gdk.exe
python -u hillclimb_dev_eval.py --binary target/release/goblin-gdk.exe --dev-public <DEV_PUB> --dev-witnesses <DEV_WIT> --out-receipt runs/distillfall-goblinmage-01/stage3a_pocket_goblin_hillclimb.json

# Stage 3B: Critter baselines, TRM modules, and nested 25/50/100% learning curves
python -u -m gym.stage3_critters --private-dir <PRIVATE_STAGING> --public-runs-dir runs/distillfall-goblinmage-01 --seed 20261219

# Stage 4: Pinned Aleph-A-1B post-training + retention + single-shot sealed audit via vramorama
vramorama.exe run --vram 10G --owner distillfall-goblinmage --max-commit 92 -- `
  <CUDA_PY> -u -m gym.stage4_dg_goblinmage --checkpoint <ALEPH_S104_BF16> --tokenizer-dir <CHATML_TOK> `
  --private-dir <PRIVATE_STAGING> --public-runs-dir runs/distillfall-goblinmage-01 --rank 16 --lr 1.5e-4 --grad-accum 4 --seed 20261219

# Handoff: Assemble scrubbed machine-readable gym inventory
python -u -m gym.build_inventory --runs-dir runs/distillfall-goblinmage-01 --out runs/distillfall-goblinmage-01/gym_inventory.json
```
