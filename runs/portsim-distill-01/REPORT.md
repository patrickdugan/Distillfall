# PORTSIM-DISTILL-01 — Root-Disjoint Bounded Distillation Pilot

**Status:** **`PREPARED_VALIDATED_GPU_BUSY` (CPU prep, provenance audit, baselines, and 6K packs complete; awaiting RTX 5080 queue; `neural_outcomes = null`, `50` official `tasks/eval.parquet` tasks `SEALED_NEVER_OPENED`).**

When checked via `vramorama`, the RTX 5080 Laptop GPU had `14,412 / 16,003 MiB` in use (`671 MiB` available) with three `9–10 GiB` jobs queued ahead (`nb43-omega-zeta-07`, `d-adapter-03-run`, `dab-nutrition-02-s07`). Per scheduling rules, zero active/queued sessions were disturbed and no unbacked lease was launched.

---

## 1. Immutable Pins

| Artifact | Pin / SHA-256 |
| :--- | :--- |
| `patrickdugan/Distillfall` | `71c46d31e1e30f4f29ebbcbd5012d189003dd657` |
| HF scrubbed snapshot | `AlephFunk/distillfall-fineenvs-portsim-solver-v1` @ `c237f23375baf0484bf64f322b4860f6b98d8682` |
| HF shard (`764` rows, `568,041` sup tok) | `0b2fdf184b9556d547434bd01b358b7aa7b2338d07c5c402c738a148a58f1dd4` |
| Frozen `portsim_solver_v1` (LF blob) | `b0197dcd64fe9ee74a03a1fc4d8befe4c1e3591bc5aae3ec728eff9af61dbde3` (unchanged) |
| Parent `s1_500m_rem_2k_final_step11344` | `cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271` |
| Init `Aleph Scale-04 V2` | `1e386535dd061e4a28fcaf777d15a69d4e7467de0abcaba0ca107165d3225493` |
| Pinned Aleph tokenizer (`tokenizer.json`) | `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` |
| `prompt_corpus/safety.py` | Unchanged byte-for-byte (`git diff --exit-code` `RC=0`) |
| `tasks/eval.parquet` (`50` official tasks) | **`SEALED_NEVER_OPENED`** |

---

## 2. Root-Disjoint Split & Untruncated 6K Packs (`split_manifest.json`)

The `764`-row scrubbed HF snapshot spans **`62` unique `dataset_root`s (`31` `24B` + `31` `36A`)** out of `75` total `train.parquet` roots (`13` roots were dropped entirely by `_PII_RE` in the `286` dropped rows). Stratified deterministic SHA-256 splitting grouped strictly by `dataset_root`:

| Split | Roots (`24B` / `36A`) | Rows | ChatML Prompt Tok | Shifted Sup Tok | Max Tok (`seq_len = 6,144`) | Truncated |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | `50` (`25` / `25`) | `613` | `1,510,732` | `460,990` | `5,397` | **`0`** |
| `val` | `12` (`6` / `6`) | `151` | `362,349` | `107,815` | `5,148` | **`0`** |

- **`root_overlap = 0`**, **`ship_schedule_sig_overlap = 0`**, `764/764` independently re-verified feasible on allowlisted public fields (`ships`, `rules`, `blocks`, `first_section`, `last_section`).

---

## 3. Matched Baselines on the Held-Out 12-Root Validation Set (`n = 151`)

| Arm | Parse Strict | Feasible | Exact Optimal | Mean Gap vs Opt | Median Gap vs Opt | Beats / Ties / Loses Greedy | Inference Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `naive` (upstream) | — | — | — | `2,040.87` | — | — | deterministic |
| `greedy` (upstream) | — | — | — | `732.50` | — | baseline | deterministic |
| `portsim_solver_v1` (teacher) | `151/151` | **`151/151` (`100%`)** | **`30/151` (`19.9%`)** | **`118.34`** | `54.0` | `150 / 0 / 1` (`-614.16` vs greedy) | `132.2 ms` med / `342.2 ms` p95 CPU (`\$0`) |
| `e0` frozen `Aleph Scale-04 V2` | *pending GPU* | — | — | — | — | — | — |
| `portsim_distill_01` `e1` / `e2` | *pending GPU* | — | — | — | — | — | — |

> **Generalization vs. imitation note:** The teacher is suboptimal on **`121 / 151` (`80.1%`)** validation tasks. `portsim_distill_01/evaluate.py` separately measures `exact_opt_on_teacher_suboptimal`, `beats_teacher`, `exact_plan_match_to_teacher`, and per-ship `(berth_hour, section, cranes)` slot agreement against both teacher and CP-SAT reference, plus `parse_strict`, `feasible`, feasible-only `objective_gap`, and `inference_cost` (`gen_tokens`, `wall_ms`, `peak_vram_mib`).

---

## 4. Provenance-Aware Audit of the `286` Dropped Rows (`provenance_recovery_audit_286.json`)

Without modifying or weakening `prompt_corpus/safety.py`:
- **`286 / 286` (`100%`) verified strictly numeric-only** against pinned `FineEnvs/PortSimEnv` `train.parquet` (`0` credential hits, `0` sensitive-context hits, `0` held back; `240,575` supervised tokens across `27` unique roots).
- **Exact matched numeric values:** `{"1120": 316, "1040": 3, "1099": 3}`.
- **Exact upstream provenance:** `derived:ships[].handling_x_std_cranes_x_crane_rate` (`315`), `derived:ships[].workload_x_rules.crane_rate` (`315`), `train_parquet.naive_cost` (`5`), `train_parquet.greedy_cost` (`1`), `train_parquet.optimal_cost` (`1`).
- **Status:** **`included_in_primary_764_pilot = false`** — kept strictly separate so the primary `764`-row pilot remains pure and unconfounded.

---

## 5. Ready-to-Launch Command (via `vramorama`)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File runs\portsim-distill-01\run_portsim_distill_01.ps1 `
  -WorkDir "<WORK_DIR>" `
  -ParentWeights "<PARENT_SAFETENSORS>" `
  -InitAdapter "<SCALE_04_V2_SAFETENSORS>" `
  -TokDir "<ALEPH_TOK_DIR>" `
  -RunnerDir "<ALEPH_SCALE05_BUNDLE_DIR>" `
  -Epochs 2 -MicroBs 1 -GradAccum 8 -MaxNew 1536 `
  -After "owner:dab-nutrition-02-s07"
```

*(Note: `evaluate.py` uses exact uncached greedy decoding across `151` val tasks; if full `e0/e1/e2` generation is slow on RTX 5080, add `--limit` for a quick smoke or batched KV-cache decoding without changing the strict grader.)*
