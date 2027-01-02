# Banked Mathematics Specialist Card: `inky-math-specialist-c1-120k-r16`

- **Status:** `BANKED_SPECIALIST` (strictly scoped mathematics specialist; **not** a claim of general math mastery)
- **Durable Sampler URI:** `tinker://4a078ee2-c611-57dd-a15b-c94f63dcea8b:train:0/sampler_weights/inky-math-soak-04-arm_c1_concise_120k-r16-s20270104`
- **Base Model & LoRA Spec:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`r=16`, `train_attn=True`, `train_mlp=True`, `train_unembed=True`, strictly independent of MRMB)
- **Provenance:** Resumed from `arm_b_100k` (`SOAK-01`, PR #15) → `arm_c1_concise_multistep_120k` (`SOAK-04`, PR #18 @ `fda4f88604a711abf7f7e3991a0ed14ee6410230`), `$0.0000` measured Tinker spend.
- **Machine-Readable Manifest:** [`adapters/math_specialist_c1_120k/MANIFEST.json`](../adapters/math_specialist_c1_120k/MANIFEST.json)

## Verified Qualification Summary (Fresh Sealed v4, Uniform Decode Cap)

| Decode Cap | Unseen (11) | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl (10) | Lean 4 Kernel (10) | Numerical (30) | Non-Trunc Arith | Mean Tok | vs Frozen (SBC-01) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `960` | **11/11** *(10/11)* | **14/20** *(5/20)* | **0/25** *(6/25)* | **10/10** *(7/10)* | **4/10** *(3/10)* | **19/30** *(11/30)* | **49/49** *(21 cap)* | **460.7** *(822.2)* | **PASS (`+26.98pp`, `p=0.0000`)** |
| `1,536` | **11/11** *(11/11)* | **16/20** *(15/20)* | **0/25** *(4/25)* | **10/10** *(9/10)* | **4/10** *(4/10)* | **26/30** *(23/30)* | **60/60** *(10 cap)* | **528.3** *(1,048.4)* | **PASS (`+7.94pp`, `p=0.0000`)** |

*(Parentheses show `frozen_inky_base` under identical uniform decode caps. Under identical `120K` budget, the 1-to-1 length-matched computeless control `arm_c2_computeless_ctrl_120k` scored `0/20` rewrite pairs and `0/30` numerical at both `960` and `1,536` tokens.)*

## Explicit Scope Limits & Non-Claims

1. **Not general math mastery:** Qualification covers 5 specific structured domains (`statistical_assurance`, `recurrence`, `omega_zeta`, `tensor_geometry`, `compaction`), exact rational multistep derivations, wrong-premise rejection, and Lean 4 tactic completion.
2. **Known misses retained verbatim:**
   - Missed the single-prompt 8-step Kronecker Frobenius smoke test (`100/9` vs `715/72` in `191` tokens via an incorrect Pfaffian/determinant formula).
   - `10/70` arithmetic/rewrite items on Fresh Sealed v4 still hit the `1,536`-token decode cap (though `60/60` non-truncated items were exact).
   - Dev equivalent-rewrite pairs trailed `frozen_inky_base` by 1 pair (`17/20` vs `18/20`), even as Lean 4 improved (`16/25` vs `13/25`).
3. **Composition discipline:** Keep separate from the banked MRMB specialist (`tinker://f7127bd0-3236-522d-bf36-a7d58e850e4b:train:0/sampler_weights/mrmb_inky_r16_bal-s17`) unless a composed candidate passes non-compensatory dual-domain retention gates on fresh unseen Math and MRMB tests without sacrificing either specialist's gains.
