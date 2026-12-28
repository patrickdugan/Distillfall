# Research Trajectory Refinery II (RTR-II) — Milestone 1 Report

- **Branch:** `feat/research-trajectory-refinery-2`
- **Unit of value:** verified research decision with an externally verified outcome (`accept` | `reject` | `unknown`), **not** a completed model response.
- **Contracts enforced:** `AGONIST-05` (`datagoblin.agonist_05.unified_receipt.v1`), `AGONIST-06` (`datagoblin.agonist_06.reward_contract.v1`), and `RRF-01` invariants — Draft 2020-12 schema, 5 non-compensatory tri-state hard gates, recursive `FORBIDDEN_ORACLE_KEYS` stripping/rejection, sealed-split hard block, `noop_delta == 0.0`, `unique_additive_credit_claimed == False`, `composite_leaderboard_present == False`, `self_certification_allowed == False`, `cost_hw_only == True`, `is_measured_human_time == False`, `ready_for_rl_training == False`, negative & zero values preserved verbatim, canonical SHA-256 sealing.
- **Total spend:** **`$0.00`** (`PrimeIntellect/INTELLECT-4-free` + free-tier Tinker `verify_zero_cost` pre & post).
- **Falsifying controls & exact witnesses:** **`6/6` passed**, all 4 exact `Fraction` witnesses verified (`duplicate_question`, `confident_but_wrong`, `verbosity`, `unsupported_correction`, `hindsight_selection`, `over_abstention`).

---

## 1. Reproducible Offline Ledger (Existing Eligible Corpora, Read-Only)

- **Determinism:** Two independent compiles produced identical `ledger_sha256`: `e6963615df33f2f9b21c666fc434750e5173f5678b85f8a9938ff754d1425cc4`
- **Full JSONL bundle (`176.5 MB`, `> 100 MB` repo cap):** Published to private Hugging Face dataset **`AlephFunk/distillfall-rtr-ii-offline-ledger-v1`** (rev `0330239bff0e396c948a618296d04070c7a63368`, `11` files, `176,504,991` B) — see `runs/rtr-ii-v1/offline_ledger/hf_manifest.json`.
- **Historical receipts modified:** `False`. **Sealed splits opened:** `False` (`pku_banned_west_swap_gate_v1.jsonl`, `sealed_confirm_v3_west/*`, `dca_eval*`, `eval_prime_*` blocklisted). **PKU-SafeRLHF text hygiene:** raw prompts redacted to `sha256` digests only.

### Overall Yield & Lane Separation

| Metric | Value |
|---|---:|
| Total decision records | `53,946` |
| Unique independent roots | `53,531` (`99.23%`) |
| Trainable records (`verified_accept` + `verified_correction`) | `20,142` (`20,111` unique roots, `37.28%` yield) |
| Cross-source exact duplicates caught & zero-valued | `215` (`141,718` tok charged) |
| Sealed-split / non-imitation leaks in trainable lanes | **`0` / `0`** |
| Fully charged tokens (non-double-counted) | `55,111,097` (`26.16M` prompt + `28.95M` completion) |
| Non-overlapping overhead share (`unsuccessful` + `dup`) | `37.92%` (`20.76M` unsucc + `141.7k` dup) |
| Verified value (`+` / `0` / `-` counts) | `23,237` / `14,841` / `15,868` |
| Total net verified value (`+pos` / `-neg`) | `13,471.663` (`+22,860.163` / `-9,388.500`) |
| Net value per independent root / per 1k charged tok | `0.2517` / `0.2444` (`LOW_YIELD_PER_1K_TOKENS_AUDIT_COST`) |

| Lane | Records | Trainable Imitation? |
|---|---:|---|
| `verified_accept` | `19,988` | Yes (`West` + `South`) |
| `verified_correction` | `154` | Yes (`West` + `South`) |
| `useful_abstention` | `2,899` | No (isolated) |
| `disagreement` | `14,460` | No (isolated) |
| `unsuccessful_attempt` | `15,914` | No (isolated) |
| `duplicate_or_quarantined` | `339` | No (isolated) |
| `eval_receipt_replay` | `192` | No (`North`/`Center` only) |

### Key Offline Yield Discoveries (Center Economics)

1. **`r3_hs2:clean` (`14,388` rows):** **`12,699 / 14,388` (`88.3%`)** failed `hs2_human_check` JSON parsing (`792` `mae <= 0.5`, `659` `0.5 < mae <= 1.0`, `238` `mae > 1.0`) → net **`-5,358.4`** (`-0.3981 v/1k` tok, verdict: `NEGATIVE_OR_ZERO_NET_VALUE_HOLD`).
2. **`r7_agonist_benign_train_only` (`239` rows):** **`157 / 239` (`65.7%`)** exact content duplicates (`82` unique trainable).
3. **`r7_db_ev_cited_train_only` (`87` rows):** **`58 / 87` (`66.7%`)** exact content duplicates (`29` unique; `16` trainable + `13` useful abstentions).
4. **Top yield sources per 1k charged tokens:** `goose03:admitted_recovery_traces` (`5.60 v/1k`, `42` rows / `14` roots), `r4_uncertainty_train_only` (`4.75 v/1k`, `4,770` rows), `west_verified_repair_pairs` (`2.95 v/1k`, `112` rows), `west_nl_train_only` (`2.89 v/1k`, `512` rows), `lmcb_unique_v2` (`2.69 v/1k`, `2,400` rows), `mrmb_superseded_scope_unique_v2` (`2.08 v/1k`, `1,024` rows), `distill_bench_unique_v2` (`1.78 v/1k`, `2,048` rows).
5. **Simulated-env & length-bias caveats preserved:** `82` CompactificationBench DPO candidate pairs tagged `supervision_scope=simulated_env_operator_policy_only`, `real_lm_compression_verified=false`; `2,265` R4 DPO pairs quarantined (`0.01x–0.07x` length confound).
6. **Offline role gap:** `rogue=0` and `tank=0` in historical corpora — directly motivating explicit 6-role party execution.

---

## 2. Live `$0.00` Six-Role Party Pilot (`24` Fresh Disjoint Benign Roots)

- **Receipt:** `runs/rtr-ii-v1/live_party/` (`0.80 MB`, `live_ledger_sha256=f350657a1eae9e1868cddba72e824127d0538505aeae74e54eebd3cad240cd7c`)
- **Models:** `Bard` & `DPS` = `PrimeIntellect/INTELLECT-4-free` (`reasoning_effort="low"`); `Rogue` = `inky_with_goose_r8 @ 0.2`; `Tank` = deterministic Python verifier (`0` LLM tokens); `AnnotOgre` = `annotogre_v1 @ 0.0` (`0` reasoning tokens); `DataOgre V3` = `dataogre_v3 @ 0.2` (escalated).
- **Billing:** Tinker `estimated_cost_usd`: **`$0.00` pre → `$0.00` post** (`billing_events_count=179` unchanged); Prime `is_free=True`.
- **Non-contamination:** `41` trainable (`28` accept + `13` correction), `24` `useful_abstention`, `17` `disagreement`, `62` `unsuccessful_attempt`, **`0` sealed leaks, `0` non-imitation leaks**.

| Role | Calls | Accept / Reject / Unknown | `p+c` Tok | Reas Tok | Wall (s) | Raw Net `v` | `v/1k` tok | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `bard` (`INTELLECT-4-free`) | `24` | `17 / 7 / 0` | `13,800` | `6,017` | `70.0` | `+6.75` | `+0.4891` | `LOW_YIELD_PER_1K_TOKENS_AUDIT_COST` |
| `dps` (`INTELLECT-4-free`) | `24` | `8 / 16 / 0` | `9,325` | `664` | `80.5` | `-8.00` | `-0.8579` | `AUDIT_OR_ABSTENTION_LANE_ONLY` *(see `<HASH64>` audit)* |
| `rogue` (`inky_with_goose_r8`) | `24` | `3 / 20 / 1` | `14,133` | `3,316` | `100.8` | `-7.75` | `-0.2927` | `NEGATIVE_OR_ZERO_NET_VALUE_HOLD` |
| `tank` (deterministic Python) | `24` | `8 / 16 / 0` | `0` | `0` | `0.0` | `0.00` | `None` | `AUDIT_OR_ABSTENTION_LANE_ONLY` |
| `annotogre` (`v1 @ 0.0`) | `24` | `8 / 0 / 16` | `12,427` | `0` | `74.7` | `+4.00` | `+0.3219` | `LOW_YIELD_PER_1K_TOKENS_AUDIT_COST` *(see ontology note)* |
| `dataogre_v3` (`@ 0.2`) | `24` | `21 / 3 / 0` | `19,165` | `5,211` | `128.9` | `+14.00` | `+0.6347` | `POSITIVE_NET_VERIFIED_YIELD` (`13` repaired) |

### Post-Hoc Non-ZDR Confound Audit (`hash64_redaction_audit.json`, Sealed Receipt Unchanged)

- The non-ZDR outbound safety gate masked literal `64-hex` SHA-256 document digests in prompts to **`"<HASH64>"`**. `Tank` strictly refused to rubber-stamp `"<HASH64>"` as valid provenance.
- Auditing the exact saved artifacts excluding the masked `"cited_sha256": "<HASH64>"` field reveals:
  - **`DPS` (`INTELLECT-4-free @ low`):** **`24/24 (100.0%)` semantically exact** (`16/16` rejections were strictly `<HASH64>` echoes).
  - **`DataOgre v3 @ 0.2`:** **`23/24 (95.8%)` semantically exact** (`2` `<HASH64>` echoes + `1` JSON parse failure on `cf_04`).
- **Two real takeaways:**
  1. **`Rogue` (`inky_with_goose_r8`)** missed `20/20` planted defects (`3/24` — cleared `3/4` clean roots, `1` parse error) — do **not** rely on `inky_with_goose_r8` as the adversarial counterexample finder without targeted training/swapping.
  2. **`AnnotOgre v1 @ 0.0`** achieved `100%` JSON parse with `0` reasoning tokens in `74.7 s`, correctly labeling accepted active-doc citations `"clean"` (candidate-level custody) where the pilot rule checked workspace-level `stale_risk`.
- `refinery_v2/party.py` is now patched for future runs to expose short `12-hex` `doc_tag` identifiers outbound (keeping non-ZDR secret/hash redaction 100% ON) and evaluate candidate-level `stale_used` custody.
- **Headroom discipline (`AGONIST-05`):** do **not** train specialist adapters on this easy synthetic family (`INTELLECT-4-free @ low` already hits `24/24` semantically). Next live batches should target harder multi-step/adversarial train-only roots (`DistillBench`, `MRMB`, `LMCB`, `Goose` recovery).

---

## 3. Infrastructure & Concurrent Run Note

- `InkyMini R5` (`round5_300m_queue`) stopped at `21:04:45` on a transient `C:` `OSError: [Errno 28] No space left on device` near `278.5M / 300M` tokens (`progress.json` truncated to `0` B); `inky_r5_cache.sqlite` (`1.16 GB`), `shards/`, and the `20:37` `hf_snap/` (already synced to HF) remain intact. Left untouched for safe recovery/relocation before resuming the last `~21.5M` tokens.
