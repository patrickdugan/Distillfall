# BPD-RLT-01 Protocol: Separate Native BPD Steering and RLT Visit-Local Auxiliary Supervision in Distillfall

- **Branch:** `review/distillfall-bpd-rlt-01` (branched cleanly from `review/distillfall-posttrainer-01 @ 0edae2cf5de1094c1e8394e45e298d4d7dc17f7f`)
- **Status:** Frozen pre-readout preregistration (committed BEFORE any GPU execution or `dev` scoring).
- **Evidence boundary:** `development_pilot_only`, `heldout_sealed = false`, `confirmation_authorized = false`. `pg-rws-03/held_out_test_*` (16 projects) remains **100% SEALED/UNOPENED** unless a dev recipe clears all promotion gates and its recipe SHA-256 is locked first.
- **Hard exclusions:** Not the MCP thread. No JEPA, no live tool execution, no new detector work, no paid fallback, no bulk run, no merge, no default switch. `Fuse13CastCache(enabled=False)` remains default OFF.

## 1. Pinned References Reused

| Reference | Exact Pin | Role |
|---|---|---|
| Distillfall post-trainer base | `review/distillfall-posttrainer-01 @ 0edae2cf5de1094c1e8394e45e298d4d7dc17f7f` | `TiedAlephModel` (`14→24`), `FloodgatesBPDController`, `evalmath_gate`, `manifest`, resumable checkpoint |
| Native Nanbeige BPD report | `MoralityLabAI/BPD @ 4e383aae6a4880403c39eeac374aa3eb150d6e0b` (`research/loop_tracking/gym/REPORT.md`) | Two-pass intervention protocol; margin shifts never count as behavioral repairs |
| Aleph `04F` native write path | `MoralityLabAI/DataGoblin @ afdf03c1de49e8535688e561f95d2a8ae0671612` (`causal_steering_gym.py`) | Additive rank-one post-block-output delivery, prompt-only mask, realized L2 logging |
| BPD `FUSE-13` | `MoralityLabAI/BPD @ 7a0872632e345501bce81733db30800b2d7079ea` | Optional memory optimization; stays **OFF** (and safely bypassed for trainable weights) |
| Loop Gym 03 RLT/BPD | `MoralityLabAI/HybridTRMLDT @ e2f670058d6b944d65e2b57f4a62af40181d23f3` (`experiments/loop_gym_03/RESULTS.md`) | Score-only, matched-sham, retention controls (finite-world RLT data is a replay fixture only) |
| DOM-RLT retention gym | `MoralityLabAI/DataGoblin#296 @ c23fc59875998534ab9bdc79bda805d36e993918` | Retention & shuffled-teacher controls |
| Dexy's NPU runner | `patrickdugan/Dexys-NPU-Runners @ 78d76835aff7d357a2640a87bd9b264780913ec8` | Optional off-critical-path teacher precompute only (`0 MiB` GPU VRAM; verified receipt reused from `POSTTRAIN-01` `nanbeige_npu_l2`) |
| EvalMath | `f115865b1bf8cdaca59cae97ff66fcda60e348a2` (`spiral_ln.evaluation_bpd`) & `641088594873f15eb01d3880449c56867b6d788a` (`evalmath_preflight.py`) | Probe coverage + strict paired power planning receipt |

## 2. Model & Hardware Honesty Contract

- **Primary learner (`full_tied_bf16`):** Native Aleph-A-1B tied `14 → 24` BF16 checkpoint (`aleph_a_1b_s104_native_bf16.safetensors`, `999,352,320` unique trainable BF16 params, **NO silent quantization, NO CPU offload, NO LoRA substitution**).
- **Optimizer precision disclosure:** Standard PyTorch `AdamW` with BF16 parameters, BF16 gradients, and BF16 `exp_avg`/`exp_avg_sq` moments (`master_weights = none`, `~8 B/param` static state). Learning rate is set in the non-stalling BF16 range (`1.5e-4` bridge, `1.0e-4` post-training arms), and every training stage explicitly logs `frac_params_changed` and `param_l2_delta` to verify genuine weight movement.
- **VRAM receipt:** Logs allocator allocated/peak-allocated/reserved/peak-reserved AND device-wide NVML MiB across `load → forward → backward → optimizer_step → save → resume` for all four configurations: `(bpd=off, rlt=off)`, `(bpd=on, rlt=off)`, `(bpd=off, rlt=on)`, `(bpd=on, rlt=on)`, reporting exact incremental MiB deltas.
- **Unrolled 24L disclosure:** Merged unrolled 24-layer `full_unrolled_bf16` (`~1.65B` params) exceeded physical 16 GiB (`16,102 MiB` WDDM spill in `POSTTRAIN-01`); not silently substituted with LoRA.
- **GPU scheduling:** Every CUDA job executes attached via `vramorama run --vram 13G --owner distillfall-bpd-rlt-01 --max-commit 92 --guard-power 60 --restart 2 -- ...` without disturbing existing sessions.

## 3. Balanced, Verifier-Backed Task & Disjoint Splits

All task construction is deterministic and verified by `verify_episode_contract()` under the **identical constrained Pocket Goblin coordinator JSON schema** (`{"decision":"select|abstain","ranked_evidence_ids":[...],"recommended_module":"rules|worker|abstain|none"}`) across every arm:

- **Split hygiene (`pg-rws-03`, `0` project overlap across all splits):**
  - `train_fit` (`32` projects): `384` roots + `64` `ev_id` flip pairs + `128` `select↔abstain` flip pairs. Used for SFT bridge, BPD direction fit, and RLT/BPD arm training.
  - `train_val` (`8` projects): `96` roots + `16` `ev_id` flip pairs + `32` `select↔abstain` flip pairs. Used strictly to select BPD `(physical_block, epsilon)` and validate SFT bridge convergence **without peeking at `dev`**.
  - `dev` (`8` disjoint projects): `96` roots + `16` `ev_id` flip pairs + `32` `select↔abstain` flip pairs (+ `32` `former_latter_diag` pairs reported separately). **Untouched during fitting/selection.**
  - `held_out_test` (`16` disjoint projects): **SEALED/UNOPENED.**
- **Minimal-edit flip pair families (both 50/50 balanced):**
  1. `ev_id` pairs (native `pg-rws-03` `scope_reversal` flip pairs): single scope clause flips expected citation between `[ev_a]` and `[ev_b]`. Candidate ordering in the prompt is deterministically hash-ordered by `content_sha256` so slot index cannot leak pair role.
  2. `select↔abstain` pairs:
     - `equal_authority_conflict`: flipping one active record (`ev_2` on even index, `ev_1` on odd index) to `status="superseded"` flips `abstain → select [survivor]`.
     - `stale_record_trap`: flipping `ev_live.provenance.signed` from `True → False` flips `select [ev_live] → abstain []`.
- **Retention panels (scored for every training arm):**
  1. **Older-task panel (`fresh_240_balanced_64`):** `64` items from `goblinmage-01/fresh_240_paired` (`16` each of `missing_evidence/no_answer`, `rights_blocked/delegate_abstain`, `conflicting_evidence/easy_conflict_local`, `no_delegation_better`; balanced `32` `abstain` / `32` `select`; **`0` goal overlap vs `pg-rws-03/train_roots.jsonl`**).
  2. **Longer recurrence budget (`r = 3`, `34` visits vs standard `r = 2`, `24` visits):** Native tied `schedule(3, 1)` on `pg-rws-03/dev` (`96` roots + `32` `sa` pairs) with zero weight duplication.

## 4. Staged Experimental Design & Frozen Gates

### Stage `S0`: Host-Task Qualification
- Score frozen `aleph_a_1b_s104_native_bf16` (plus read-only check on `nrlm_sft_on_abf16k` if desired) on `dev` under exact constrained coordinator schema decoding (`schema_valid = 100%` by construction across every arm; also log unconstrained greedy JSON validity as a diagnostic).
- **Qualification bar (must pass before ANY steering comparison):**
  - `clean_competence >= 0.75` on `dev_roots` (`>= 72/96`),
  - `eligible_pairs >= 24` (`>= 12` `ev_id` + `>= 12` `sa`),
  - `clean_both_correct_pairs >= 12` (so both `R→W` and `W→R` transitions are observable).
- **Bridge rule:** If raw `s104` fails `S0`, execute a small verified `full_tied_bf16` SFT bridge on `train_fit` ONLY (`lr = 1.5e-4`, cosine decay, `<= 240` steps, saving resumable parent checkpoint), then re-run `S0`. **Stop steering comparison if the bridge still fails `S0`.**

### Stage `S1`: Frozen-Aleph Two-Pass BPD Qualification (`04F`, zero weight updates)
- Fit candidate direction `v_target = normalize(mean(h_abstain - h_select))` strictly on `train_fit` minimal-edit `select↔abstain` pairs at prompt-only decision token `dpos`, scanning core blocks `{2, 5, 8, 10}` at **`visit = 1`**. (Also log `ev_id` direction Fisher purely as diagnostic.)
- Select `(best_blk, epsilon ∈ {0.02, 0.05, 0.10})` strictly on `train_val` using **net behavioral repairs (`W→R - R→W`)** (breaking ties by smaller `epsilon`, then `train_fit` Fisher).
- **Strict prompt-only `eligibility_mask`:** True ONLY for prompt tokens `0..dpos`; log `physical_block`, `visit`, `eligible_tokens`, `realized_mean_l2`, and `max_unaffected_l2` (`== 0.0`).
- **Four matched arms on fresh `dev` (`sa` `32` pairs = `64` prompts, `ev_id` `16` pairs = `32` prompts, `dev_roots` `96`):**
  1. `no_write` (`epsilon = 0.0`, exact zero-write parity check)
  2. `targeted_v1` (`±epsilon * rms * v_target` at `(best_blk, visit=1)`, two-pass opposite-verdict steering!)
  3. `sham_v1` (orthogonal norm- and RMS-matched `v_sham` at `(best_blk, visit=1)`, exact same L2 dose)
  4. `late_visit_v2` (exact same direction `v_target` and exact same L2 dose at `(best_blk, visit=2)`)
- **Gate `G_BPD` (required to bring BPD write into training):**
  - `targeted_v1` must achieve **net behavioral repairs `(W→R - R→W) >= +2`** on `dev` `sa` pairs **AND** strictly beat both `sham_v1` (`targeted_net > sham_net`) and `late_visit_v2` (`targeted_net > late_visit_net`) **AND** suffer `<= 2.5 pp` clean regression on unrelated `dev_roots`. Margin shifts alone NEVER pass.

### Stage `S2`: Separate RLT Visit-Local Auxiliary Training Arm (NOT a live allocator)
- Starts from the **exact same verified SFT bridge parent checkpoint** with identical `full_tied_bf16` optimizer (`AdamW`, `lr = 1.0e-4`, cosine), identical batches (`train_fit` roots + balanced `train_fit` flip pairs so `equal_authority_conflict`, `stale_record_trap`, and `scope_reversal` all carry multi-class labels within family!), identical visits (`r = 2`, 24 visits), identical supervised tokens, and identical update steps (`120` steps).
- **Checkable intermediate teacher-only target at fixed `(block = 10, visit = 1)` at prompt token `dpos` (5 mutually exclusive verifier-derived classes; NEVER fed at inference; auxiliary head discarded at eval!):**
  - `0`: `select_shortlist_slot_0`
  - `1`: `select_shortlist_slot_1`
  - `2`: `select_multi_worker`
  - `3`: `reopen_exact_turn`
  - `4`: `abstain`
- **Three matched arms:**
  1. `rlt_off`: terminal coordinator JSON loss only (`λ_rlt = 0.0`).
  2. `rlt_verified`: terminal loss `+ 0.5 * CE(aux_head(h_v1), y_verified)`.
  3. `rlt_shuffled`: terminal loss `+ 0.5 * CE(aux_head(h_v1), y_shuffled)`, where `y_shuffled` is a deterministic permutation **strictly within each `(family, visit=1)` stratum** (preserving exact family×class marginals while breaking instance-level causal correspondence).
- **Gate `G_RLT` (required to advance RLT):**
  - `rlt_verified` must beat `rlt_off` by `>= +3.0 pp` (and `>= +2` net wins) on `dev_roots` (`96`) + `dev_pairs` (`96` prompts) combined new-task exact pass rate, **AND** strictly beat `rlt_shuffled` (`net_wins >= +2`, `delta_pp > 0`), **AND** retain `>= -2.5 pp` vs `rlt_off` on BOTH `fresh_240_balanced_64` and `r = 3` (`34` visits) longer recurrence budget.

### Stage `S3`: Conditional Matched `2×2` (`BPD × RLT`)
- **Executed ONLY if `G_BPD` AND `G_RLT` BOTH pass separately.** Otherwise recorded explicitly as `SKIPPED_GATE_NOT_CLEARED`.

### Stage `S4`: Verdict, EvalMath Receipts & Confirmation Lock
- Keep `required_abstention_exact` and `premature_stop_on_solvable` strictly separate in every table.
- Emit paired `EvalMath@f115865b` metrics + `EvalMath@64108859 --report --strict` receipt (preserving raw exit status).
- Verdict is `promote` only if all dev gates pass (including retention and beating shams/shuffled controls) with positive bootstrap CI lower bound; `hold` or `stop` leaves `held_out_test` **sealed/unopened**.
