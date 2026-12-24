"""NDIF-P2-04: Measurement-Control Study on Fresh Benign Roots.

Isolates failure of the official Phase 2 evaluator's aggregation rule (layer-blind
unweighted 1-visit = 1-vote plurality with ties failing) from failure of the tested
single-position readout methods on fresh, root-disjoint SFDI + SIDF confirmation pairs
(0 overlap with NDIF-P2-01, NDIF-P2-02, NDIF-P2-03 @ 5fbb581, and NDIF-P2-03-MAM @ 6b242d4).

Strict methodological boundaries:
  1. The official contest scorer (README.md#scoring @ 59aa1a30) is preserved UNCHANGED.
  2. All measurement-control scores (construct-specific visit-indexed control, layer-blind
     rank-weighted Borda control, and tested-lens single-visit bound) are reported strictly
     separately with `official_contest_score = False`.
  3. A null readout under the tested single-position lenses is strictly interpreted as a
     limitation of those tested methods — NEVER as proof of an information-theoretic ceiling.
"""

from __future__ import annotations

CAMPAIGN_ID = "NDIF-P2-04-MC"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
BASE_HF_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"

UPSTREAM_PINS = {
    "ndif_p2_01_commit": "ee581ca43ae32033b5df9a1b0b492b4f4e35ebc6",
    "ndif_p2_02_commit": "8f27f43da28071dc43edec5ae0d18203f32be646",
    "ndif_p2_03_causal_commit": "5fbb581cf17c4cb8652d15c66119d92f3d55dba6",
    "ndif_p2_03_mam_commit": "6b242d42297aee597b6975d9614a47e670388c9d",
    "evalmath_mam01_commit": "98008b65123f2632f3979849d2bc36db05352c18",
    "competition_rules_commit": "59aa1a3038aea47f30c37bd6b146395f754531c6",
    "bpd_gauge03_commit": "b23802b6961d734485a60e55fd5ee488cc9454c1",
}

UNION_VISITS: list[int] = [12, 16, 20, 24, 29, 32, 34, 35, 36, 39, 41, 43, 44, 45, 46, 47]
REQUIRED_FAMILIES: list[str] = [
    "arith_mul_sub",
    "arith_sub_add",
    "state_var_mul_sub",
    "state_sym_lookup",
]
