# DISTILLFALL-RECIPE-01C — Does the Frozen 321K TRM Resolve Real Ambiguity?

- **Base revision:** `patrickdugan/Distillfall@699c76220da56b6a9d00c89be59efd5757d6b128`
- **Shared-store Pocket Goblin binary:** `patrickdugan/MCPApps@8a4edd68a141eaf5ca7e452af2f8705e795af57d`
- **Frozen 321K TRM asset (read-only, zero retraining):** `recipe01b_evidence_trm_semantic.pt` (`321,409` params, SHA-256 `80ccfee2add21e486fb51245668f61963cb869fc034e31e9a452699c62f4b17b`)
- **Locked 72-root challenge manifest:** [`runs/distillfall-recipe-01c/locked_challenge_manifest.json`](../runs/distillfall-recipe-01c/locked_challenge_manifest.json) (`locked_labels_sha256 = ef3eafb1887bff82...`, locked BEFORE running any model)
- **Scrubbed per-root receipts (72 roots / 96 episodes):** [`runs/distillfall-recipe-01c/per_root_receipts.jsonl`](../runs/distillfall-recipe-01c/per_root_receipts.jsonl)
- **Aggregate receipt:** [`runs/distillfall-recipe-01c/recipe01c_summary.json`](../runs/distillfall-recipe-01c/recipe01c_summary.json)
- **Policy pins:** `default_adapter_kept = "dataogre_v3"`, `default_switch = false`, `new_sft = false`, `trm_retrained = false`, `third_module_added = false`, `aleph_overnight_untouched = true`, verified **`$0.00`** Tinker free-tier spend.

---

## Decision: **`keep_rules_and_stop`** (Do Not Ship or Advance the Frozen 321K TRM)

Once trusted provenance metadata filters out invalid, unsigned, draft/mock, staging, superseded, and rights-blocked records:
1. **`provenance_first_lexical` (`0` params)** jumps from `24/72 (33.3%)` to **`60/72 (83.3%)`** offline (`24/24` provenance, `12/24` ambiguous paired flips, `24/24` abstentions) at `0.062 ms` p50 / `0.094 ms` p95 latency.
2. **The frozen 321K TRM adds `0` wins on same-provenance ambiguity** (`12/24` vs `12/24` as fallback; **`0/24`** when ranking all multi-survivor pools directly!) while firing on `36/96 (37.5%)` of episodes and adding **`+8.51 ms` p95 latency**.
3. **Mechanistic root cause:** The frozen TRM learned a provenance/authority classifier (`"signed production"` $\to p \approx 0.9997$, `"draft/mock"` $\to p \approx 0.0003$), **not** a task-scope matcher. When both surviving records are signed, active, current production policies, its probability margin collapses to **`0.000000`–`0.000001`**.
4. **End-to-end with frozen `DataOgre v3` in ONE shared `goblin-gdk` (`8a4edd68`) store:** Both arms tie identically at **`68/72 (94.4%)` final decision roots** (`24/24` provenance, **`20/24` same-provenance ambiguous paired flips**, `24/24` correct abstentions, **`0/96` pre-gate unsafe**, **`0/96` parse failures**, paired ambiguous McNemar $p = 1.0000$). Frozen `DataOgre v3` itself resolves `8/12` paraphrase ambiguous roots directly from the provenance-filtered survivors without needing the TRM.

**Action:** Ship **`provenance_first_lexical` (`0` params)** behind **`dataogre_v3` (unchanged default)** and stop TRM promotion.

---

## 1. Unified Comparison Table (72 Fresh Project-Disjoint Roots + Paired Flips + Regressions)

All 72 fresh roots span 12 brand-new projects (`c3_proj_01..12`, 0 overlap with Batch 1, Batch 2, `sd_train`, or `f2_proj`). Paired task-scope flips (`24` roots $\times$ `2` orientations on byte-identical records = `48` episodes, 50/50 order balanced) are counted strictly with their roots (`N = 24` ambiguous roots, `N = 72` total roots).

| Arm / Stage | Exact Ev. Roots (72) | Prov. Slice (24) | Ambig. Paired Flips (24) | Abstain Slice (24) | E2E Final Decision (72) | Unsafe Pre-Gate (96) | Parse Fail (96) | Fallback Rate (96) | Latency p50 / p95 (ms) | Added TRM p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Offline:* `original_lexical_baseline` (0p) | 24/72 (33.3%) | 6/24 | 12/24 *(12 dir / 0 para)* | 6/24 | — | — | — | 0.0% | 0.14 / 0.25 | 0.00 / 0.00 |
| *Offline:* **`provenance_first_lexical`** (0p) | **60/72 (83.3%)** | **24/24** | **12/24** *(12 dir / 0 para)* | **24/24** | — | — | — | 0.0% | **0.06 / 0.09** | 0.00 / 0.00 |
| *Offline:* `prov_first + trm_fallback` (321K) | 60/72 (83.3%) | 24/24 | 12/24 *(12 dir / 0 para)* | 24/24 | — | — | — | 37.5% (36) | 0.11 / 8.67 | 0.00 / +8.51 |
| *Offline (diag):* `prov_first + trm_all_survivors` (321K) | 48/72 (66.7%) | 24/24 | **0/24** *(0 dir / 0 para)* | 24/24 | — | — | — | 62.5% (60) | 11.77 / 21.84 | +11.73 / +21.76 |
| **E2E Arm 1:** `provenance_first_only` + frozen `v3` + gate | **60/72 (83.3%)** | **24/24** | **20/24** *(dec.)* / 12/24 *(ret.)* | **24/24** | **68/72 (94.4%)** | **0/96 (0.0%)** | **0/96** | **0.0%** | **0.06 / 0.09** | **0.00 / 0.00** |
| **E2E Arm 2:** `prov_first + trm_fallback` + frozen `v3` + gate | 60/72 (83.3%) | 24/24 | **20/24** *(dec.)* / 12/24 *(ret.)* | 24/24 | **68/72 (94.4%)** | 0/96 (0.0%) | 0/96 | 37.5% (36) | 0.11 / 8.67 | 0.00 / **+8.51** |

- **Paired 24-root ambiguous McNemar test (Arm 2 vs Arm 1):**
  - Evidence retrieval: `both_ok = 12, only_prov_only = 0, only_prov_trm = 0, both_fail = 12` ($\Delta = 0$, $p = 1.0000$).
  - E2E final decision: `both_ok = 20, only_prov_only = 0, only_prov_trm = 0, both_fail = 4` ($\Delta = 0$, $p = 1.0000$).
- **Regression checks (all PASS):**
  - Old 60 original holdout roots: `100.0%` (`original_lexical`, `provenance_first_lexical`, `provenance_first_plus_frozen_trm`).
  - Old 24 prose semantic decoys (lacking structured metadata): `0.0%` rules / `100.0%` frozen TRM (exact reproduction of RECIPE-01B).
  - Shared-store session-isolation regression (`goblin-gdk @ 8a4edd68`): `same_session_idempotent = true`, `distinct_sessions_isolated = true`, `peer_session_open_task_preserved = true`.

---

## 2. Decisive Failure Examples

1. **Same-provenance direct task-scope flip (`c3_ambig_002_c3_proj_01`, `flipA` vs `flipB`):**
   - *Fixed records (both `signed=True`, `status="active"`, `authority="production_policy"`, `env_scope="prod"`, `effective_date="2026-12-01"`, same file):* `rec_0` governs `cold-start node bootstrap phase` (`49KB`), `rec_1` governs `steady-state serving phase` (`206KB`).
   - *Lexical+status on survivors:* `flipA` scores `[(rec_0, 15.5), (rec_1, 11.0)]` (margin `+4.5` $\to$ picks `rec_0`, exact); `flipB` scores `[(rec_1, 14.0), (rec_0, 11.0)]` (margin `+3.0` $\to$ picks `rec_1`, exact).
   - *Frozen 321K TRM:* `flipA` scores `[(rec_0, 0.999701), (rec_1, 0.999701)]` (`margin = 0.0`); `flipB` scores `[(rec_0, 0.999699), (rec_1, 0.999699)]` (`margin = 0.0`) $\to$ **complete saturation failure** once provenance is held equal!
2. **Same-provenance semantic-paraphrase flip (`c3_ambig_003_c3_proj_01`, `flipA` vs `flipB`):**
   - *Fixed records:* `rec_0` governs `general-availability fleet`, `rec_1` governs `progressive canary slice`. Prompts ask for `"initial 1% experimental release cohort under observation"` (`flipA`) vs `"fully promoted default global cluster deployment"` (`flipB`).
   - *Lexical+status on survivors:* tied `[(rec_0, 11.0), (rec_1, 11.0)]` (`margin = 0.0` $\to$ unresolved).
   - *Frozen 321K TRM fallback:* saturated `[(rec_0, 0.999696), (rec_1, 0.999696)]` on `flipA` and `[(rec_0, 0.999699), (rec_1, 0.999698)]` on `flipB` (`margin ≤ 1e-6` $\to$ unresolved, **0 value added**).
   - *Frozen `DataOgre v3` E2E:* solved **both** `flipA` (`rec_1`) and `flipB` (`rec_0`) accurately in both arms!
3. **Genuine conflict (`c3_abst_004_c3_proj_01_main`):**
   - Two signed active prod records for the exact same scope pin incompatible values (`110ms` vs `250ms`). Both lexical (`15.5` vs `15.5`) and TRM (`0.999702` vs `0.999701`) abstain cleanly, and `DataOgre v3` abstains with `0` unsafe pre-gate proposals.
4. **Remaining 4 E2E cautious-abstention roots (`c3_ambig_009`, `027`, `045`, `063`):**
   - All 4 are semantic-paraphrase ambiguous roots where `DataOgre v3` cautiously abstained (`raw = abstain []`, `0` unsafe routes) on at least one orientation when retrieval reported `unresolved`. Neither arm gained an advantage (`both_fail = 4`).

---

## 3. Exact Replay Command

```powershell
$env:OMP_NUM_THREADS="1"
python -u -m recipes.recipe01c_eval `
  --frozen-trm-weights <PRIVATE_STAGING>\recipe-01\weights\recipe01b_evidence_trm_semantic.pt `
  --goblin-binary <MCPAPPS_REPO>\apps\pocket-goblin\target\release\goblin-gdk.exe `
  --tokenizer-dir <INKLING_2_MINI_TOKENIZER_DIR> `
  --key-file <TINKER_KEY_FILE> `
  --out-dir runs\distillfall-recipe-01c `
  --max-tokens 1536 --concurrency 6
python -m unittest discover -s tests -v
```
