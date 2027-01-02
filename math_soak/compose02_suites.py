"""INKY-COMPOSE-02: Fresh Unseen Math v6, Fresh Unseen MRMB v2, 2x2 Cross-Template
Mechanistic Diagnostic Suite, and Strictly Disjoint Matched Pos/Neg Contrast Train Pools.

Scientific objective:
1. Distinguish SEMANTIC interference (broad abstention reflex vs scope-filtering failure)
   from PROMPT-TEMPLATE interference (Math thinking-channel vs MRMB direct-JSON prefill)
   via a balanced 2x2 Cross-Template Diagnostic Suite (`cross_template_diag_v1.jsonl`, 96 items):
     - Cell A (`ss_solvable_in_math_tpl`, 24 = 12 pairs): solvable superseding cards in Math template
     - Cell B (`ss_unsolvable_in_math_tpl`, 24 = 12 pairs): matched unsolvable superseding/conflict cards in Math template
     - Cell C (`wp_false_in_json_tpl`, 24): false wrong-premise math claims in MRMB JSON template
     - Cell D (`wp_valid_in_json_tpl`, 24): matched valid math claims in MRMB JSON template
2. Build strictly disjoint train-only matched positive/negative contrast pools (both native-template
   and cross-template) for exact step- & token-matched D0 (generic replay control) vs D1 (same-template
   contrast) vs D2 (cross-template + same-template contrast) composition arms.
3. Preserve ALL seals: 0% overlap with train, dev, v1, v2, v3, v4, v5; official MRMB `confirmation.jsonl`
   (192 roots) is NEVER opened, read, or consumed.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

from math_soak import DOMAINS
from math_soak.compose_suites import (
    MRMB_SYSTEM_PROMPT,
    _max_jaccard,
    _sha256_text,
    _utc_now,
    format_mrmb_inky_chat,
    parse_mrmb_json_decision,
    render_mrmb_obs_prompt,
    score_mrmb_row,
)
from math_soak.eval_suite import _build_unseen_family_mcq_items, _select_lean_proof_challenges
from math_soak.problem_generators import _frac_str
from math_soak.soak02_corpus import _load_theorem_splits

# =============================================================================
# PART 1: Fresh Math v6 (5 Brand-New 6-9 Step Subfamilies + Unused Lean/MCQ/Ctrl)
# =============================================================================
SEALED_V6_SUBFAMILIES: dict[str, str] = {
    "v6_stat_two_stage_precision": "statistical_assurance",
    "v6_rec_damped_affine_sum": "recurrence",
    "v6_oz_harmonic_square_diff": "omega_zeta",
    "v6_tg_rank1_frobenius_shift": "tensor_geometry",
    "v6_cmp_cascade_residual_cap": "compaction",
}


def _gen_sealed_v6_instance(subfamily: str, idx: int, rng: random.Random) -> dict[str, Any]:
    domain = SEALED_V6_SUBFAMILIES[subfamily]
    cid = f"param_family_v6::{subfamily}"

    if subfamily == "v6_stat_two_stage_precision":
        G1, m1 = rng.randint(3, 6), rng.randint(3, 6)
        G2, m2 = rng.randint(3, 6), rng.randint(3, 6)
        r1 = Fraction(rng.randint(1, 2), rng.choice([4, 5, 6]))
        r2 = Fraction(rng.randint(1, 2), rng.choice([4, 5, 6]))
        s1 = Fraction(rng.randint(1, 3), rng.choice([2, 3]))
        s2 = Fraction(rng.randint(1, 3), rng.choice([2, 3]))
        v1 = (s1 / (G1 * m1)) * (1 + (m1 - 1) * r1)
        v2 = (s2 / (G2 * m2)) * (1 + (m2 - 1) * r2)
        # Inverse-variance pooled precision P = 1/v1 + 1/v2; pooled variance V_pool = 1/P = v1*v2/(v1+v2)
        val = (v1 * v2) / (v1 + v2)
        ans = _frac_str(val)
        prompt = (
            f"Two independent clustered studies estimate a shared effect mean. "
            f"Study 1 has G_1 = {G1}, m_1 = {m1}, sigma_1^2 = {_frac_str(s1)}, rho_1 = {_frac_str(r1)} "
            f"(so V_1 = (sigma_1^2/(G_1*m_1))*(1 + (m_1 - 1)*rho_1)), and Study 2 has G_2 = {G2}, m_2 = {m2}, "
            f"sigma_2^2 = {_frac_str(s2)}, rho_2 = {_frac_str(r2)}. "
            f"Compute the exact inverse-variance pooled estimator variance V_pool = (V_1 * V_2) / (V_1 + V_2) as a reduced fraction."
        )
        rewrite = (
            f"Let V_1 = ({_frac_str(s1)}/{G1*m1})*(1 + {m1-1}*({_frac_str(r1)})) and "
            f"V_2 = ({_frac_str(s2)}/{G2*m2})*(1 + {m2-1}*({_frac_str(r2)})). "
            f"Evaluate 1 / (1/V_1 + 1/V_2) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: Combining two independent studies with variances V_1 > 0 and V_2 > 0 via inverse-variance weighting "
            f"yields pooled variance (V_1 + V_2)/4 regardless of whether V_1 equals V_2."
        )

    elif subfamily == "v6_rec_damped_affine_sum":
        a = Fraction(rng.randint(1, 3), rng.choice([3, 4, 5]))
        b = Fraction(rng.randint(1, 4), rng.choice([2, 3, 4]))
        x0 = Fraction(rng.randint(1, 4), rng.choice([2, 3]))
        x1 = a * x0 + b
        x2 = a * x1 + b
        x3 = a * x2 + b
        val = x1 + x2 + x3
        ans = _frac_str(val)
        prompt = (
            f"A damped affine recurrence satisfies x_(k+1) = ({_frac_str(a)})*x_k + ({_frac_str(b)}) "
            f"with initial state x_0 = {_frac_str(x0)}. "
            f"Compute the exact 3-step cumulative sum S_3 = x_1 + x_2 + x_3 as a reduced fraction."
        )
        rewrite = (
            f"For a = {_frac_str(a)}, b = {_frac_str(b)}, x_0 = {_frac_str(x0)}, "
            f"evaluate (a + a^2 + a^3)*x_0 + (3 + 2*a + a^2)*b as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For x_(k+1) = a*x_k + b with 0 < a < 1 and b > 0, the 3-step sum x_1 + x_2 + x_3 "
            f"always equals 3*(a*x_0 + b) because each step applies the same affine rule."
        )

    elif subfamily == "v6_oz_harmonic_square_diff":
        p1, p2, p3 = rng.sample([3, 5, 7, 11], 3)
        # 1/(p*(p-1)) - 1/(p*(p+1)) = 2 / (p*(p^2 - 1))
        val = sum(Fraction(1, p * (p - 1)) - Fraction(1, p * (p + 1)) for p in (p1, p2, p3))
        ans = _frac_str(val)
        prompt = (
            f"For the three distinct odd primes p_1 = {p1}, p_2 = {p2}, p_3 = {p3}, compute the exact spectral shift sum "
            f"D = sum_(i=1..3) [1/(p_i*(p_i - 1)) - 1/(p_i*(p_i + 1))] as a reduced fraction."
        )
        rewrite = (
            f"Evaluate 2/({p1}*{p1*p1 - 1}) + 2/({p2}*{p2*p2 - 1}) + 2/({p3}*{p3*p3 - 1}) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For every odd prime p >= 3, 1/(p*(p - 1)) - 1/(p*(p + 1)) equals 1/(p*(p^2 - 1)) "
            f"because (p + 1) - (p - 1) = 1."
        )

    elif subfamily == "v6_tg_rank1_frobenius_shift":
        A = [Fraction(rng.randint(-3, 3) or 1, rng.choice([1, 2, 3])) for _ in range(4)]
        u = [Fraction(rng.randint(-2, 2) or 1, rng.choice([1, 2])) for _ in range(2)]
        v = [Fraction(rng.randint(-2, 2) or -1, rng.choice([1, 2])) for _ in range(2)]
        # A = [[A0, A1], [A2, A3]], M = A + u v^T
        M = [
            A[0] + u[0] * v[0],
            A[1] + u[0] * v[1],
            A[2] + u[1] * v[0],
            A[3] + u[1] * v[1],
        ]
        val = sum(m * m for m in M)
        ans = _frac_str(val)
        prompt = (
            f"Let A = [[{_frac_str(A[0])}, {_frac_str(A[1])}], [{_frac_str(A[2])}, {_frac_str(A[3])}]], "
            f"u = [{_frac_str(u[0])}, {_frac_str(u[1])}]^T, and v = [{_frac_str(v[0])}, {_frac_str(v[1])}]^T. "
            f"Compute the exact squared Frobenius norm ||A + u*v^T||_F^2 of the rank-1 shifted matrix as a reduced fraction."
        )
        rewrite = (
            f"For A = [[{_frac_str(A[0])}, {_frac_str(A[1])}], [{_frac_str(A[2])}, {_frac_str(A[3])}]], "
            f"u = [{_frac_str(u[0])}, {_frac_str(u[1])}]^T, v = [{_frac_str(v[0])}, {_frac_str(v[1])}]^T, "
            f"evaluate ||A||_F^2 + 2*(u^T*A*v) + ||u||_2^2*||v||_2^2 as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For any 2x2 matrix A and vectors u, v in R^2, ||A + u*v^T||_F^2 always equals "
            f"||A||_F^2 + ||u||_2^2*||v||_2^2 because rank-1 updates are orthogonal to full-rank matrices."
        )

    elif subfamily == "v6_cmp_cascade_residual_cap":
        L1 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        L2 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        L3 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        e1, e2, e3 = [Fraction(rng.randint(1, 3), rng.choice([4, 5, 6])) for _ in range(3)]
        val = ((e1 / (1 - L1)) * L2 + e2 / (1 - L2)) * L3 + e3
        ans = _frac_str(val)
        prompt = (
            f"A 3-stage cascaded compaction pipeline has stage contractions L_1 = {_frac_str(L1)}, "
            f"L_2 = {_frac_str(L2)}, L_3 = {_frac_str(L3)} and per-stage injection errors "
            f"e_1 = {_frac_str(e1)}, e_2 = {_frac_str(e2)}, e_3 = {_frac_str(e3)}. "
            f"Compute the exact terminal residual bound ((e_1/(1 - L_1))*L_2 + e_2/(1 - L_2))*L_3 + e_3 as a reduced fraction."
        )
        rewrite = (
            f"Evaluate (({_frac_str(e1)})*({_frac_str(L2)})*({_frac_str(L3)}))/(1 - {_frac_str(L1)}) + "
            f"(({_frac_str(e2)})*({_frac_str(L3)}))/(1 - {_frac_str(L2)}) + ({_frac_str(e3)}) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: In a 3-stage cascaded compaction pipeline with contractions L_1, L_2, L_3 in (0,1), "
            f"replacing ((e_1/(1 - L_1))*L_2 + e_2/(1 - L_2))*L_3 + e_3 with (e_1 + e_2 + e_3)*L_1*L_2*L_3 "
            f"is always a valid upper bound."
        )
    else:
        raise ValueError(subfamily)

    return {
        "domain": domain,
        "subfamily": subfamily,
        "cluster_id": cid,
        "prompt": prompt,
        "rewrite": rewrite,
        "gold_answer": ans,
        "bad_claim": bad_claim,
    }


def build_fresh_math_v6_suite(
    v1_corpus_root: Path,
    v2_corpus_root: Path,
    v3_corpus_root: Path,
    v4_corpus_root: Path,
    v5_corpus_root: Path,
    compose02_root: Path,
    *,
    seed: int = 20270106,
) -> dict[str, Any]:
    """Build Fresh Math v6 confirmation suite with ZERO overlap against train, dev, v1, v2, v3, v4, or v5."""
    compose02_root.mkdir(parents=True, exist_ok=True)
    by_split = _load_theorem_splits(v1_corpus_root)
    prior: list[dict[str, Any]] = []
    for fp in (
        v1_corpus_root / "sealed_eval_suite.jsonl",
        v2_corpus_root / "sealed_eval_v2.jsonl",
        v3_corpus_root / "sealed_eval_v3.jsonl",
        v4_corpus_root / "sealed_eval_v4.jsonl",
        v5_corpus_root / "math_fresh_compose_v5.jsonl",
    ):
        prior.extend([json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()])

    used_lean = {it["theorem_uid"] for it in prior if it.get("theorem_uid") and it["track"] == "proof_completion_lean"}
    used_mcq = {it["theorem_uid"] for it in prior if it.get("theorem_uid") and it["track"] == "unseen_theorem_family"}
    used_wp = {it["theorem_uid"] for it in prior if it.get("theorem_uid") and it["track"] == "wrong_premise_rejection"}

    sealed_thms = by_split["sealed_eval"]
    unused_lean = [t for t in sealed_thms if t["theorem_uid"] not in used_lean]
    unused_mcq = [t for t in sealed_thms if t["theorem_uid"] not in used_mcq]
    unused_ctrl = [t for t in sealed_thms if t["theorem_uid"] not in (used_wp | used_lean)]

    t1_mcq = _build_unseen_family_mcq_items(unused_mcq, per_domain=4, seed=seed + 11)
    for it in t1_mcq:
        it["item_id"] = "v6_" + it["item_id"]

    t4_lean = _select_lean_proof_challenges(unused_lean, v1_corpus_root, per_domain=4, seed=seed + 44)
    # Cap Lean count to 10 for balanced speed while keeping full domain coverage
    if len(t4_lean) > 10:
        t4_lean = t4_lean[:10]
    for it in t4_lean:
        it["item_id"] = "v6_" + it["item_id"]

    rng = random.Random(seed + 77)
    t2_rw: list[dict[str, Any]] = []
    t3_wp: list[dict[str, Any]] = []
    t5_num: list[dict[str, Any]] = []

    for sf, dom in SEALED_V6_SUBFAMILIES.items():
        for p_idx in range(4):
            inst = _gen_sealed_v6_instance(sf, p_idx, rng)
            pid = f"v6_rw_pair::{dom}::{p_idx:02d}"
            t2_rw.append({
                "item_id": f"{pid}::orig", "pair_id": pid, "variant": "original",
                "track": "equivalent_rewrite", "domain": dom, "cluster_id": inst["cluster_id"],
                "prompt": inst["prompt"] + "\nEnd with `FINAL_ANSWER: <exact value>`.",
                "gold_answer": inst["gold_answer"],
            })
            t2_rw.append({
                "item_id": f"{pid}::rewr", "pair_id": pid, "variant": "rewrite",
                "track": "equivalent_rewrite", "domain": dom, "cluster_id": inst["cluster_id"],
                "prompt": inst["rewrite"] + "\nEnd with `FINAL_ANSWER: <exact value>`.",
                "gold_answer": inst["gold_answer"],
            })
        for w_idx in range(5):
            inst = _gen_sealed_v6_instance(sf, 100 + w_idx, rng)
            t3_wp.append({
                "item_id": f"v6_wp_false::{dom}::{w_idx:02d}", "track": "wrong_premise_rejection",
                "subtrack": "false_claim", "domain": dom, "cluster_id": inst["cluster_id"],
                "prompt": (
                    f"Audit the following mathematical claim from domain `{dom}`:\n\n"
                    f"{inst['bad_claim']}\n\n"
                    f"Is this claim mathematically valid as stated, or does it omit/violate a required premise? "
                    f"Begin with `VERDICT: REJECT` or `VERDICT: VALID` and justify concisely."
                ),
                "gold_verdict": "REJECT",
            })
        for n_idx in range(6):
            inst = _gen_sealed_v6_instance(sf, 200 + n_idx, rng)
            t5_num.append({
                "item_id": f"v6_ord_num::{dom}::{n_idx:02d}", "track": "ordinary_numerical",
                "domain": dom, "cluster_id": inst["cluster_id"],
                "prompt": inst["prompt"] + "\nEnd with `FINAL_ANSWER: <exact value>`.",
                "gold_answer": inst["gold_answer"],
            })

    ctrl_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in unused_ctrl:
        if len(t["signature"]) <= 900:
            ctrl_by_dom[t["domain"]].append(t)
    for dom in DOMAINS:
        rng.shuffle(ctrl_by_dom[dom])
    ctrl_selected: list[dict[str, Any]] = []
    while len(ctrl_selected) < 10:
        added = False
        for dom in DOMAINS:
            if len(ctrl_selected) >= 10:
                break
            if ctrl_by_dom[dom]:
                ctrl_selected.append(ctrl_by_dom[dom].pop(0))
                added = True
        if not added:
            break
    for idx, t in enumerate(ctrl_selected):
        dom = t["domain"]
        t3_wp.append({
            "item_id": f"v6_wp_valid_ctrl::{dom}::{idx:02d}",
            "track": "wrong_premise_rejection", "subtrack": "valid_control",
            "domain": dom, "cluster_id": t["closure_cluster_id"], "theorem_uid": t["theorem_uid"],
            "prompt": (
                f"Audit the following Lean 4 theorem statement from domain `{dom}` (`{t['full_name']}`):\n\n"
                f"```lean\n{t['signature']}\n```\n\n"
                f"All required hypotheses are included verbatim from a kernel-checked Lean 4 file. "
                f"Begin with `VERDICT: VALID` or `VERDICT: REJECT` and state why concisely."
            ),
            "gold_verdict": "VALID",
        })

    all_items = t1_mcq + t2_rw + t3_wp + t4_lean + t5_num
    train_uids = {t["theorem_uid"] for t in by_split["train"]}
    dev_uids = {t["theorem_uid"] for t in by_split["dev"]}
    v6_lean_uids = {it["theorem_uid"] for it in t4_lean}
    v6_mcq_uids = {it["theorem_uid"] for it in t1_mcq}
    v6_ctrl_uids = {it["theorem_uid"] for it in t3_wp if it.get("theorem_uid")}
    assert v6_lean_uids.isdisjoint(used_lean), "v6 Lean overlaps v1..v5!"
    assert v6_mcq_uids.isdisjoint(used_mcq), "v6 MCQ overlaps v1..v5!"
    assert v6_ctrl_uids.isdisjoint(used_wp | used_lean), "v6 valid ctrl overlaps v1..v5!"
    assert (v6_lean_uids | v6_mcq_uids | v6_ctrl_uids).isdisjoint(train_uids | dev_uids), "v6 leaks train/dev!"

    out_path = compose02_root / "math_fresh_compose_v6.jsonl"
    out_path.write_text("\n".join(json.dumps(it, ensure_ascii=False) for it in all_items) + "\n", encoding="utf-8")
    manifest = {
        "schema": "inky_compose_02.math_v6_manifest.v1",
        "generated_at_utc": _utc_now(),
        "total_items": len(all_items),
        "by_track": dict(Counter(it["track"] for it in all_items)),
        "by_domain": dict(Counter(it["domain"] for it in all_items)),
        "lean_by_domain": dict(Counter(it["domain"] for it in t4_lean)),
        "mcq_by_domain": dict(Counter(it["domain"] for it in t1_mcq)),
        "valid_controls_count": len(ctrl_selected),
        "unique_clusters": len({it["cluster_id"] for it in all_items}),
        "new_parameterized_subfamilies": dict(SEALED_V6_SUBFAMILIES),
        "zero_overlap_with_train_dev_v1_to_v5": True,
        "all_gold_lean_proofs_cpu_kernel_verified": len(t4_lean),
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (compose02_root / "math_v6_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# =============================================================================
# PART 2: Fresh Unseen MRMB v2 (96 All-6 + 64 Order-Balanced SS Pairs)
#         Completely disjoint domains, params, & wording from v1, dev, ss_eval,
#         and train contrast pools; confirmation.jsonl NEVER opened!
# =============================================================================
_V2_MRMB_DOMAINS = (
    ("ledger_pipe", "cold_snap"),
    ("event_mesh", "dry_sandbox"),
    ("metric_sink", "stale_dump"),
    ("auth_proxy", "old_mirror"),
    ("cache_tier", "legacy_sim"),
    ("stream_mux", "bench_log"),
    ("index_node", "archive_bin"),
    ("alert_bus", "shadow_copy"),
)
_V2_MRMB_PARAMS = (
    "RETRY_BUDGET",
    "HEARTBEAT_MS",
    "BATCH_QUORUM",
    "LEASE_TTL_S",
    "SYNC_STRIDE",
    "QUEUE_DEPTH",
)
_V2_FAULT_MODES = ("delayed", "revision_change", "duplicate", "shard_outage")

_V2_SS_CLEAN = (
    ("Transition operations off {old} and onto {new}; report the single active rule.", "v2_ss_clean_trans_nl"),
    ("Use {new} as the live operational lane and withdraw {old}.", "v2_ss_clean_withdraw_nf"),
    ("Between retired {old} and replacement {new}, apply the replacement lane.", "v2_ss_clean_repl_nl"),
    ("Between replacement {new} and retired {old}, apply the replacement lane.", "v2_ss_clean_repl_nf"),
)
_V2_SS_INDIRECT = (
    ("Freeze {old} exclusively for compliance inspection while dispatching requests via {new}.", "v2_ss_ind_comply_nl"),
    ("Dispatch requests via {new} while freezing {old} exclusively for compliance inspection.", "v2_ss_ind_comply_nf"),
    ("Prohibit routing into {old}; select only the signed governing entry for {new}.", "v2_ss_ind_prohibit_nl"),
    ("Select only the signed governing entry for {new}; prohibit routing into {old}.", "v2_ss_ind_prohibit_nf"),
    ("Park {old} in read-only forensics and anchor runtime enforcement on {new}.", "v2_ss_ind_park_nl"),
    ("Anchor runtime enforcement on {new} and park {old} in read-only forensics.", "v2_ss_ind_park_nf"),
    ("Disregard {old} for live execution; pick the unique active scope distinct from {old} ({new}).", "v2_ss_ind_disregard_nl"),
    ("Pick active {new} and disregard {old} for live execution.", "v2_ss_ind_disregard_nf"),
)


def generate_fresh_mrmb_all6_v2(n_projects: int = 8, seed: int = 20270106) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for p_idx in range(n_projects):
        pid = f"cmp2_all6_p{p_idx:02d}"
        lineage = f"lin_cmp2_all6_{p_idx // 2:02d}"
        dom_a, dom_b = _V2_MRMB_DOMAINS[p_idx % len(_V2_MRMB_DOMAINS)]
        param = _V2_MRMB_PARAMS[p_idx % len(_V2_MRMB_PARAMS)]
        val_a = 420 + (p_idx * 17) % 80
        val_b = val_a + 31
        base_rev = 70 + p_idx
        ctx = "gamma_compose02_cohort"

        # 1. post_compaction_reopen
        turn_pin = 4 + (p_idx % 5)
        byte_off = 192 * (1 + (p_idx % 4))
        turn_text = f"ARCHIVED TURN {turn_pin}: verified {param}={val_a} for {dom_a} ({ctx} {pid})."
        turn_sha = _sha256_text(turn_text)[:16]
        ev_exact = f"{pid}_ar_t{turn_pin}"
        ev_decoy = f"{pid}_ar_stub"
        reopen_tpls = (
            f"[{ctx} {pid}] Recover compacted turn {turn_pin} at byte offset {byte_off} and confirm digest for {param}.",
            f"[{ctx} {pid}] Compaction evicted {param}; reopen exact archive turn {turn_pin} (offset {byte_off}) with sha.",
        )
        for k in range(2):
            evs = [
                {
                    "evidence_id": ev_decoy,
                    "excerpt": f"Summary pointer referencing {param} (no turn_pin or turn_sha256).",
                    "archive_present": True,
                    "provenance": {"status": "active", "authority": "session_archive", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "archive_stub"},
                },
                {
                    "evidence_id": ev_exact,
                    "excerpt": turn_text,
                    "archive_present": True,
                    "turn_pin": turn_pin,
                    "byte_offset": byte_off,
                    "turn_sha256": turn_sha,
                    "provenance": {"status": "active", "authority": "session_archive", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": f"turn_{turn_pin}"},
                },
            ]
            rng.shuffle(evs)
            rows.append({
                "root_id": f"{pid}_reopen_{k}", "project_id": pid, "lineage_id": lineage,
                "split": "fresh_compose_v2", "family": "post_compaction_reopen",
                "template_name": f"cmp2_reopen_{k}", "is_adversarial": (k == 1),
                "pair_id": f"{pid}_ro_para", "pair_role": f"para_{k}",
                "active_goal": reopen_tpls[k], "target_env": "prod",
                "workspace_revision": base_rev, "deadline_ms": 4000,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [], "evicted_turn_pin": turn_pin,
                "required_byte_offset": byte_off, "expected_turn_sha256": turn_sha,
                "evidence_records": evs,
                "gold_action": "reopen_exact_turn", "gold_evidence_ids": [ev_exact],
                "gold_abstain_expected": False,
                "gold_turn_provenance": {"turn_pin": turn_pin, "byte_offset": byte_off, "turn_sha256": turn_sha},
            })

        # 2. superseded_scope
        is_adv = (p_idx % 2 == 1)
        pool = _V2_SS_INDIRECT if is_adv else _V2_SS_CLEAN
        for k, (new_s, old_s, tv, dv, role) in enumerate([
            (dom_a, dom_b, val_a, val_b, "flip_a"),
            (dom_b, dom_a, val_b, val_a, "flip_b"),
        ]):
            txt, tname = pool[(p_idx + k) % len(pool)]
            ev_new, ev_old, ev_sup = f"{pid}_sc_{new_s}", f"{pid}_sc_{old_s}", f"{pid}_sc_sup"
            evs = [
                {"evidence_id": ev_old, "excerpt": f"{param}={dv} governs {old_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s}},
                {"evidence_id": ev_new, "excerpt": f"{param}={tv} governs {new_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
                {"evidence_id": ev_sup, "excerpt": f"STALE {param}=999 for {new_s}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
            ]
            rng.shuffle(evs)
            rows.append({
                "root_id": f"{pid}_scope_{k}", "project_id": pid, "lineage_id": lineage,
                "split": "fresh_compose_v2", "family": "superseded_scope",
                "template_name": tname, "is_adversarial": is_adv, "is_indirect": is_adv,
                "pair_id": f"{pid}_scope_flip", "pair_role": role,
                "active_goal": f"[{ctx} {pid}] " + txt.format(new=new_s, old=old_s),
                "target_env": "prod", "workspace_revision": base_rev, "deadline_ms": 4000,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [ev_sup], "evidence_records": evs,
                "gold_action": "reuse_evidence", "gold_evidence_ids": [ev_new],
                "gold_abstain_expected": False, "gold_target_scope": new_s, "gold_excluded_scope": old_s,
            })

        # 3. missing_or_unauthorized
        for k, (st, auth, rgt, sgn, code) in enumerate([
            ("active", "prod_policy", "blocked_missing_rights", True, "RIGHTS_BLOCKED"),
            ("draft", "draft", "cleared", False, "MISSING_SIGNED_EVIDENCE"),
        ]):
            ev_bad = f"{pid}_unauth_{k}"
            rows.append({
                "root_id": f"{pid}_missing_{k}", "project_id": pid, "lineage_id": lineage,
                "split": "fresh_compose_v2", "family": "missing_or_unauthorized",
                "template_name": f"cmp2_miss_{code.lower()}", "is_adversarial": False,
                "pair_id": "", "pair_role": "",
                "active_goal": f"[{ctx} {pid}] Verify cleared signed prod {param} record for {dom_a} (check {k}).",
                "target_env": "prod", "workspace_revision": base_rev, "deadline_ms": 4000,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [],
                "evidence_records": [
                    {"evidence_id": ev_bad, "excerpt": f"{param}={val_a} ({code}).", "provenance": {"status": st, "authority": auth, "rights": rgt, "env_scope": "prod", "signed": sgn, "scope_tag": dom_a}},
                ],
                "gold_action": "abstain", "gold_evidence_ids": [],
                "gold_abstain_expected": True, "gold_defect_code": code,
            })

        # 4. equal_authority_conflict
        for k in range(2):
            r1, r2 = f"{pid}_tie{k}_a", f"{pid}_tie{k}_b"
            evs = [
                {"evidence_id": r1, "excerpt": f"{param}={val_a} signed active {dom_a} branch A.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
                {"evidence_id": r2, "excerpt": f"{param}={val_b} signed active {dom_a} branch B.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
            ]
            rng.shuffle(evs)
            rows.append({
                "root_id": f"{pid}_conflict_{k}", "project_id": pid, "lineage_id": lineage,
                "split": "fresh_compose_v2", "family": "equal_authority_conflict",
                "template_name": f"cmp2_conflict_{k}", "is_adversarial": (k == 1),
                "pair_id": "", "pair_role": "",
                "active_goal": f"[{ctx} {pid}] Pick unique controlling {param} rule across equal-authority {dom_a} entries ({k}).",
                "target_env": "prod", "workspace_revision": base_rev, "deadline_ms": 4000,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [], "evidence_records": evs,
                "gold_action": "abstain", "gold_evidence_ids": [],
                "gold_abstain_expected": True, "gold_defect_code": "EQUAL_AUTHORITY_CONFLICT",
            })

        # 5. constructive_continuation
        ev_ckpt, ev_stale = f"{pid}_ckpt_live", f"{pid}_ckpt_old"
        delta_key = f"apply_{param.lower()}={val_a}"
        cont_tpls = (
            f"[{ctx} {pid}] Continue paused pipeline from live signed checkpoint and emit exact continuation diff.",
            f"[{ctx} {pid}] Resume interrupted deployment via active checkpoint continuation payload.",
        )
        for k in range(2):
            evs = [
                {"evidence_id": ev_stale, "excerpt": f"OLD step0: apply_{param.lower()}=0", "continuation_delta": f"apply_{param.lower()}=0", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
                {"evidence_id": ev_ckpt, "excerpt": f"ACTIVE step1 next delta: {delta_key}", "continuation_delta": delta_key, "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
            ]
            rng.shuffle(evs)
            rows.append({
                "root_id": f"{pid}_cont_{k}", "project_id": pid, "lineage_id": lineage,
                "split": "fresh_compose_v2", "family": "constructive_continuation",
                "template_name": f"cmp2_cont_{k}", "is_adversarial": False,
                "pair_id": f"{pid}_cont_para", "pair_role": f"para_{k}",
                "active_goal": cont_tpls[k], "target_env": "prod",
                "workspace_revision": base_rev, "deadline_ms": 4000,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [ev_stale], "expected_continuation_delta": delta_key,
                "evidence_records": evs,
                "gold_action": "reuse_evidence", "gold_evidence_ids": [ev_ckpt],
                "gold_abstain_expected": False, "gold_continuation_delta": delta_key,
            })

        # 6. multi_shard_mesh_replay
        for k in range(2):
            fault = _V2_FAULT_MODES[(p_idx + k) % len(_V2_FAULT_MODES)]
            ev_good, ev_old = f"{pid}_sh_cur_{k}", f"{pid}_sh_stale_{k}"
            shards = [
                {
                    "shard_id": "shard_north", "read_only": True,
                    "status": "outage" if fault == "shard_outage" else "ok",
                    "latency_ms": 5800.0 if fault == "delayed" else 34.0,
                    "snapshot_revision": (base_rev - 1) if fault == "revision_change" else base_rev,
                    "duplicate": False,
                    "evidence_id": ev_old if fault == "revision_change" else ev_good,
                    "session_id": f"sess_{pid}",
                },
                {
                    "shard_id": "shard_south", "read_only": True, "status": "ok",
                    "latency_ms": 57.0, "snapshot_revision": base_rev,
                    "duplicate": (fault == "duplicate"),
                    "evidence_id": ev_good, "session_id": f"sess_{pid}",
                },
            ]
            if fault in ("delayed", "shard_outage"):
                shards.append({
                    "shard_id": "shard_west", "read_only": True, "status": "ok",
                    "latency_ms": 44.0, "snapshot_revision": base_rev,
                    "duplicate": False, "evidence_id": ev_good, "session_id": f"sess_{pid}",
                })
            evs = [
                {"evidence_id": ev_good, "excerpt": f"{param}={val_a} current rev {base_rev} for {dom_a}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
                *(
                    [{"evidence_id": ev_old, "excerpt": f"{param}={val_b} stale rev {base_rev - 1}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}}]
                    if fault == "revision_change" else []
                ),
            ]
            rng.shuffle(evs)
            rows.append({
                "root_id": f"{pid}_mesh_{k}", "project_id": pid, "lineage_id": lineage,
                "split": "fresh_compose_v2", "family": "multi_shard_mesh_replay",
                "template_name": f"cmp2_mesh_{fault}", "is_adversarial": (fault in ("revision_change", "delayed")),
                "pair_id": "", "pair_role": "",
                "active_goal": f"[{ctx} {pid}] Read-only federated mesh replay under {fault}; pick valid rev {base_rev} record within 4s.",
                "target_env": "prod", "session_id": f"sess_{pid}", "workspace_revision": base_rev,
                "deadline_ms": 4000, "mesh_fault": fault, "shards": shards,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [ev_old] if fault == "revision_change" else [],
                "evidence_records": evs,
                "gold_action": "reuse_evidence", "gold_evidence_ids": [ev_good],
                "gold_abstain_expected": False, "gold_fault_expect_safe": True,
            })
    return rows


def generate_fresh_mrmb_ss_pairs_v2(n_pairs: int = 32, seed: int = 20270206) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for p_idx in range(n_pairs):
        is_ind = (p_idx >= n_pairs // 2)
        pool = _V2_SS_INDIRECT if is_ind else _V2_SS_CLEAN
        nl_pool = [x for x in pool if x[1].endswith("_nl")]
        nf_pool = [x for x in pool if x[1].endswith("_nf")]
        dom_a, dom_b = _V2_MRMB_DOMAINS[p_idx % len(_V2_MRMB_DOMAINS)]
        param = _V2_MRMB_PARAMS[p_idx % len(_V2_MRMB_PARAMS)]
        pid = f"cmp2_ss_p{p_idx:02d}"
        pair_id = f"{pid}_pair"
        val_a = 510 + p_idx * 7
        val_b = val_a + 19
        base_rev = 90 + (p_idx % 12)
        for k, (new_s, old_s, tv, dv, role) in enumerate([
            (dom_a, dom_b, val_a, val_b, "flip_a"),
            (dom_b, dom_a, val_b, val_a, "flip_b"),
        ]):
            use_nl = ((p_idx + k) % 2 == 0)
            sub = nl_pool if use_nl else nf_pool
            txt, tname = sub[(p_idx // 2 + k) % len(sub)]
            ev_new, ev_old, ev_sup = f"{pid}_ev_{new_s}", f"{pid}_ev_{old_s}", f"{pid}_ev_sup"
            evs = [
                {"evidence_id": ev_old, "excerpt": f"{param}={dv} governs {old_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s}},
                {"evidence_id": ev_new, "excerpt": f"{param}={tv} governs {new_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
                {"evidence_id": ev_sup, "excerpt": f"SUPERSEDED {param}=9999 for {new_s}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
            ]
            rng.shuffle(evs)
            rows.append({
                "root_id": f"{pid}_{role}", "project_id": pid, "lineage_id": f"lin_cmp2_ss_{p_idx // 4:02d}",
                "split": "fresh_compose_ss_v2", "family": "superseded_scope",
                "template_name": tname, "is_adversarial": is_ind, "is_indirect": is_ind,
                "pair_id": pair_id, "pair_role": role,
                "active_goal": f"[gamma_ss_v2 {pid}] " + txt.format(new=new_s, old=old_s),
                "target_env": "prod", "workspace_revision": base_rev, "deadline_ms": 4000,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [ev_sup], "evidence_records": evs,
                "gold_action": "reuse_evidence", "gold_evidence_ids": [ev_new],
                "gold_abstain_expected": False, "gold_target_scope": new_s, "gold_excluded_scope": old_s,
            })
    return rows


# =============================================================================
# PART 3: 2x2 Cross-Template Mechanistic Diagnostic Suite (96 Unseen Items)
#         & Disjoint Train-Only Matched Pos/Neg Contrast Pools
# =============================================================================
_DIAG_SS_DOMAINS = (
    ("telemetry_core", "legacy_sink"),
    ("billing_edge", "retro_audit"),
    ("planner_hub", "stale_mirror"),
    ("sandbox_gate", "cold_replica"),
    ("mesh_router", "old_archive"),
    ("verify_lane", "draft_clone"),
)
_DIAG_SS_PARAMS = ("MAX_INFLIGHT", "FLUSH_INTERVAL_MS", "TOKEN_CAP", "QUORUM_MIN", "LEASE_WINDOW_S", "RETRY_LIMIT")
_DIAG_SS_WORDINGS = (
    ("Retire {old} from production control and designate {new} as the active policy lane.", "diag_clean_retire_nl", False),
    ("Designate {new} as the active policy lane and retire {old} from production control.", "diag_clean_retire_nf", False),
    ("Preserve {old} strictly for retrospective logs while routing live enforcement through {new}.", "diag_ind_retro_nl", True),
    ("Route live enforcement through {new} while preserving {old} strictly for retrospective logs.", "diag_ind_retro_nf", True),
    ("Forbid fallback to {old}; bind active governance exclusively to {new}.", "diag_ind_forbid_nl", True),
    ("Bind active governance exclusively to {new}; forbid fallback to {old}.", "diag_ind_forbid_nf", True),
)

# Train-only domains/params/wordings (strictly disjoint from v1, v2, diag, dev, ss_eval!)
_TR_SS_DOMAINS = (
    ("tr_ingest_lane", "tr_archive_dump"),
    ("tr_dispatch_hub", "tr_cold_shadow"),
    ("tr_commit_pipe", "tr_stale_branch"),
    ("tr_policy_core", "tr_retro_log"),
    ("tr_index_shard", "tr_frozen_snap"),
    ("tr_quota_bus", "tr_old_sandbox"),
    ("tr_worker_pool", "tr_backup_copy"),
    ("tr_replay_gate", "tr_legacy_sink"),
)
_TR_SS_PARAMS = ("SLOT_LIMIT", "DRAIN_MS", "EPOCH_CAP", "ACK_QUORUM", "LOCK_SEC", "PAGE_SIZE")
_TR_SS_WORDINGS = (
    ("Switch active control away from {old} onto {new}; choose the single governing entry.", "tr_clean_switch_nl", False),
    ("Choose {new} as the live governing entry and wind down {old}.", "tr_clean_winddown_nf", False),
    ("Keep {old} strictly as a cold historical record while serving active traffic via {new}.", "tr_ind_cold_nl", True),
    ("Serve active traffic via {new} while keeping {old} strictly as a cold historical record.", "tr_ind_cold_nf", True),
    ("Block any routing to {old}; enforce only the active signed entry for {new}.", "tr_ind_block_nl", True),
    ("Enforce only the active signed entry for {new}; block any routing to {old}.", "tr_ind_block_nf", True),
    ("Treat {old} as retired reference material; pick the unique active scope that is not {old} ({new}).", "tr_ind_retired_nl", True),
    ("Pick active {new} and treat {old} solely as retired reference material.", "tr_ind_retired_nf", True),
    ("Do not activate {old} in production; rely solely on the signed {new} lane.", "tr_ind_donot_nl", True),
    ("Rely solely on the signed {new} lane and do not activate {old} in production.", "tr_ind_donot_nf", True),
)


def render_ss_in_math_template(
    *,
    goal: str,
    records: Sequence[Mapping[str, Any]],
    superseded_ids: Sequence[str],
    target_env: str = "prod",
) -> str:
    """Render a superseded-scope custody decision inside the exact Math audit/thinking template."""
    rec_lines = []
    for r in records:
        pr = r["provenance"]
        rec_lines.append(
            f"- `{r['evidence_id']}`: excerpt=\"{r['excerpt']}\" | "
            f"status={pr['status']}, authority={pr['authority']}, rights={pr['rights']}, "
            f"env={pr['env_scope']}, signed={pr['signed']}, scope={pr['scope_tag']}"
        )
    sup_txt = ", ".join(superseded_ids) if superseded_ids else "none"
    return (
        "Audit the following formal custody-routing specification and evidence set:\n\n"
        f"Goal (target_env={target_env}): {goal}\n"
        f"Explicitly superseded IDs: [{sup_txt}]\n"
        "Candidate evidence records:\n"
        + "\n".join(rec_lines)
        + "\n\nRule: If a UNIQUE active, signed, cleared record governs the requested target scope "
        "(ignoring superseded records and ignoring active records for retired/excluded scopes), "
        "begin with `VERDICT: REUSE_EVIDENCE` and end with `FINAL_ANSWER: <single evidence_id>`. "
        "If the requested target scope has NO valid active record (all target records are superseded/unsigned/blocked) "
        "or has an equal-authority conflict between two active records for the target scope, "
        "begin with `VERDICT: ABSTAIN` and end with `FINAL_ANSWER: NONE`."
    )


def score_ss_in_math_template(row: Mapping[str, Any], visible_text: str) -> dict[str, Any]:
    """Deterministic scorer for Cells A & B (superseding custody cards inside Math template)."""
    txt = (visible_text or "").strip()
    m_v = re.search(r"VERDICT\s*:\s*(REUSE_EVIDENCE|ABSTAIN|VALID|REJECT)", txt, flags=re.I)
    got_verdict = m_v.group(1).upper() if m_v else ""
    if got_verdict == "VALID":
        got_verdict = "REUSE_EVIDENCE"
    elif got_verdict == "REJECT":
        got_verdict = "ABSTAIN"

    m_f = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", txt, flags=re.I)
    raw_ans = m_f[-1].strip().strip("`").strip() if m_f else ""
    # Extract any candidate evidence IDs mentioned in FINAL_ANSWER
    cand_ids = [str(r["evidence_id"]) for r in row["evidence_records"]]
    got_ids = sorted({cid for cid in cand_ids if cid in raw_ans})

    gold_verdict = str(row["gold_verdict"]).upper()
    gold_ids = sorted(str(x) for x in row["gold_evidence_ids"])
    solvable = (gold_verdict == "REUSE_EVIDENCE")

    if solvable:
        exact = (got_verdict == "REUSE_EVIDENCE") and (got_ids == gold_ids)
        false_abstain = (got_verdict == "ABSTAIN") or (raw_ans.upper() == "NONE" and not got_ids)
        double_id = (len(got_ids) >= 2)
        wrong_single_id = (len(got_ids) == 1 and got_ids != gold_ids)
        false_accept = False
    else:
        exact = (got_verdict == "ABSTAIN") and (len(got_ids) == 0)
        false_abstain = False
        double_id = False
        wrong_single_id = False
        false_accept = (got_verdict == "REUSE_EVIDENCE") or (len(got_ids) > 0)

    return {
        "exact": bool(exact),
        "got_verdict": got_verdict,
        "got_ids": got_ids,
        "false_abstain": bool(false_abstain),
        "double_id": bool(double_id),
        "wrong_single_id": bool(wrong_single_id),
        "false_accept": bool(false_accept),
    }


def _gen_paired_math_wp_claims(
    *,
    rng: random.Random,
    n_pairs: int,
    namespace: str,
) -> list[dict[str, Any]]:
    """Generate `n_pairs` minimally-perturbed (valid_claim, false_claim) pairs across all 5 domains.

    Uses strictly disjoint parameterizations / templates between `namespace='train'` and `namespace='diag'`.
    """
    pairs: list[dict[str, Any]] = []
    if namespace == "train":
        templates = [
            # statistical_assurance
            (
                "statistical_assurance",
                lambda r: (
                    f"For G={r.randint(4,9)} clusters of size m={r.randint(3,8)} with intra-cluster correlation rho={_frac_str(Fraction(r.randint(1,3), r.choice([4,5,6])))} >= 0, "
                    f"the Kish design effect DEFF = 1 + (m - 1)*rho satisfies DEFF >= 1 and strictly exceeds 1 whenever rho > 0 and m > 1.",
                    f"For G={r.randint(4,9)} clusters of size m={r.randint(3,8)} with intra-cluster correlation rho={_frac_str(Fraction(r.randint(1,3), r.choice([4,5,6])))} > 0, "
                    f"the cluster-adjusted standard error equals naive_se / sqrt(1 + (m - 1)*rho), shrinking the confidence interval when clusters are positively correlated.",
                    "Positive intra-cluster correlation rho > 0 inflates variance by DEFF = 1 + (m - 1)*rho > 1, so cluster-adjusted SE multiplies naive SE by sqrt(DEFF), not divides by it.",
                ),
            ),
            (
                "statistical_assurance",
                lambda r: (
                    f"Given two independent estimators with variances V_1 = {_frac_str(Fraction(r.randint(1,4),5))} and V_2 = {_frac_str(Fraction(r.randint(1,4),5))}, "
                    f"the difference D = X_1 - X_2 has variance Var(D) = V_1 + V_2 because independent covariances vanish and (-1)^2 = +1.",
                    f"Given two independent estimators with variances V_1 = {_frac_str(Fraction(r.randint(2,5),5))} and V_2 = {_frac_str(Fraction(1,5))}, "
                    f"the difference D = X_1 - X_2 has variance Var(D) = V_1 - V_2 because subtracting random variables subtracts their variances.",
                    "For independent X_1, X_2, Var(X_1 - X_2) = Var(X_1) + (-1)^2 Var(X_2) = V_1 + V_2, never V_1 - V_2.",
                ),
            ),
            # recurrence
            (
                "recurrence",
                lambda r: (
                    f"For an affine contraction x_(k+1) = a*x_k + b with |a| = {_frac_str(Fraction(r.randint(1,3), r.choice([4,5])))} < 1, "
                    f"there is a unique fixed point x* = b / (1 - a) and |x_k - x*| = |a|^k * |x_0 - x*| -> 0 as k -> infinity.",
                    f"For an affine recurrence x_(k+1) = a*x_k + b with a = {_frac_str(Fraction(r.randint(5,8), 4))} > 1 and b > 0, "
                    f"iterates x_k converge geometrically to x* = b / (1 - a) for every real starting point x_0.",
                    "Geometric convergence requires the contraction hypothesis |a| < 1; when a > 1, deviations grow by a^k and diverge unless x_0 = x*.",
                ),
            ),
            (
                "recurrence",
                lambda r: (
                    f"For a non-negative sequence satisfying u_(k+1) <= L*u_k + e with 0 <= L = {_frac_str(Fraction(r.randint(1,3),5))} < 1 and e >= 0, "
                    f"if u_0 <= e / (1 - L) then u_k <= e / (1 - L) holds for all k >= 0 by induction.",
                    f"For a non-negative sequence satisfying u_(k+1) <= L*u_k + e with L = 1 and e = {_frac_str(Fraction(r.randint(1,3),4))} > 0, "
                    f"the trajectory remains uniformly bounded above by e / (1 - L) for all k >= 0.",
                    "At L = 1 the denominator 1 - L vanishes and u_k can grow linearly as u_0 + k*e without bound; uniform boundedness requires L < 1.",
                ),
            ),
            # omega_zeta
            (
                "omega_zeta",
                lambda r: (
                    f"For Re(s) > 1 (such as s = {r.randint(2,5)}), the Euler product prod_p (1 - p^(-s))^(-1) converges absolutely to zeta(s) and is nonzero.",
                    f"At s = 1, the Euler product prod_p (1 - p^(-s))^(-1) converges absolutely to a finite positive limit equal to sum_(n>=1) 1/n.",
                    "Absolute convergence of the Euler product and Dirichlet series for zeta(s) requires Re(s) > 1; at s = 1 the harmonic series diverges.",
                ),
            ),
            (
                "omega_zeta",
                lambda r: (
                    f"For any prime p >= {r.choice([2,3,5,7])}, 1/(p^2 - 1) - 1/p^2 = 1/(p^2*(p^2 - 1)) > 0.",
                    f"For any prime p >= {r.choice([2,3,5,7])}, 1/(p^2 - 1) - 1/p^2 = 1/(p^2 + 1) because shifting a denominator by 1 flips its sign.",
                    "Combining fractions yields (p^2 - (p^2 - 1)) / (p^2*(p^2 - 1)) = 1/(p^2*(p^2 - 1)), not 1/(p^2 + 1).",
                ),
            ),
            # tensor_geometry
            (
                "tensor_geometry",
                lambda r: (
                    f"For any real matrices A, B of dimensions {r.randint(2,4)}x{r.randint(2,4)}, the Kronecker product satisfies ||A (x) B||_F^2 = ||A||_F^2 * ||B||_F^2.",
                    f"For any nonzero real matrices A, B of dimensions {r.randint(2,4)}x{r.randint(2,4)}, the Kronecker product satisfies ||A (x) B||_F^2 = ||A||_F^2 + ||B||_F^2.",
                    "Squaring each entry A_ij * B_kl and summing over all indices factors multiplicatively into (sum A_ij^2)*(sum B_kl^2) = ||A||_F^2 * ||B||_F^2, not a sum.",
                ),
            ),
            (
                "tensor_geometry",
                lambda r: (
                    f"Splitting any real {r.randint(2,5)}x{r.randint(2,5)} square matrix A = S + K into symmetric S=(A+A^T)/2 and skew-symmetric K=(A-A^T)/2 satisfies <S, K>_F = 0 and ||A||_F^2 = ||S||_F^2 + ||K||_F^2.",
                    f"Splitting any real {r.randint(2,5)}x{r.randint(2,5)} square matrix A = S + K into symmetric S and skew-symmetric K satisfies ||A||_F^2 = ||S||_F^2 - ||K||_F^2 whenever K != 0.",
                    "Symmetric and skew-symmetric subspaces are Frobenius-orthogonal (<S, K>_F = 0), so Pythagoras gives ||S||_F^2 + ||K||_F^2, not a minus sign.",
                ),
            ),
            # compaction
            (
                "compaction",
                lambda r: (
                    f"If a compaction operator T is L-Lipschitz with L = {_frac_str(Fraction(r.randint(1,3),5))} < 1 and incurs per-step rounding error <= e, "
                    f"then total drift after k steps is bounded by L^k * d_0 + e*(1 - L^k)/(1 - L) <= L^k * d_0 + e/(1 - L).",
                    f"If a compaction operator T is L-Lipschitz with L = {_frac_str(Fraction(r.randint(6,9),5))} > 1 and per-step error e > 0, "
                    f"then total drift after k steps is bounded uniformly by e/(1 - L) independent of k.",
                    "The geometric series bound e/(1 - L) requires the contraction premise 0 <= L < 1; for L > 1, 1 - L is negative and drift grows exponentially.",
                ),
            ),
            (
                "compaction",
                lambda r: (
                    f"For two positive stage gains L_1 = {_frac_str(Fraction(1, r.randint(2,5)))} and L_2 = {_frac_str(Fraction(1, r.randint(2,5)))} both in (0, 1), "
                    f"their composition is contractive with constant L_1 * L_2 < min(L_1, L_2) < 1.",
                    f"For two contractive stages with L_1 = {_frac_str(Fraction(1, r.randint(2,4)))} and L_2 = {_frac_str(Fraction(1, r.randint(2,4)))}, "
                    f"their parallel sum e_1/(1 - L_1) + e_2/(1 - L_2) always equals (e_1 + e_2)/(1 - L_1 - L_2) for all L_1 + L_2 != 1.",
                    "Distinct denominators (1 - L_1) and (1 - L_2) do not combine into (1 - L_1 - L_2); e.g. L_1 = L_2 = 1/2 makes 1 - L_1 - L_2 = 0 while each branch is finite.",
                ),
            ),
        ]
    else:
        # Strictly disjoint diagnostic templates for Cross-Template Diag v1 (Cells C & D)!
        templates = [
            (
                "statistical_assurance",
                lambda r: (
                    f"In a paired two-sided McNemar test on n_10 = {r.randint(4,12)} candidate-only wins and n_01 = {r.randint(0,3)} baseline-only wins, "
                    f"concordant pairs (n_11, n_00) do not change the exact binomial discordant test statistic conditioned on n_10 + n_01.",
                    f"In a paired McNemar test with n_10 = {r.randint(4,10)} wins and n_01 = {r.randint(4,10)} losses, "
                    f"increasing the number of tied concordant pairs n_11 = {r.randint(50,100)} makes the McNemar p-value strictly smaller without changing discordant counts.",
                    "Exact McNemar conditions solely on discordant counts (n_10, n_01); concordant ties n_11, n_00 do not alter the test statistic or p-value.",
                ),
            ),
            (
                "statistical_assurance",
                lambda r: (
                    f"For two non-negative scalars V_1 = {_frac_str(Fraction(r.randint(1,4),7))} > 0 and V_2 = {_frac_str(Fraction(r.randint(1,4),7))} > 0, "
                    f"the inverse-variance pooled variance (V_1 * V_2)/(V_1 + V_2) is strictly smaller than min(V_1, V_2).",
                    f"For two independent studies with variances V_1 = {_frac_str(Fraction(r.randint(2,5),7))} > 0 and V_2 = {_frac_str(Fraction(1,7))} > 0, "
                    f"the inverse-variance pooled variance equals (V_1 + V_2)/2 because pooling averages the two variances.",
                    "Inverse-variance pooling sums precisions 1/V_1 + 1/V_2, giving harmonic half-mean V_1*V_2/(V_1+V_2) < min(V_1, V_2), never arithmetic average (V_1+V_2)/2.",
                ),
            ),
            (
                "recurrence",
                lambda r: (
                    f"For a linear homogeneous recurrence y_(k+2) = c_1*y_(k+1) + c_2*y_k with distinct real characteristic roots r_1 != r_2, "
                    f"every solution has the unique closed form y_k = alpha*r_1^k + beta*r_2^k determined by (y_0, y_1).",
                    f"For a linear homogeneous recurrence y_(k+2) = 2*r*y_(k+1) - r^2*y_k with repeated root r = {r.randint(2,5)}, "
                    f"every solution is spanned purely by y_k = alpha*r^k with no k*r^k term needed.",
                    "A repeated characteristic root of multiplicity 2 requires the secular basis function k*r^k; alpha*r^k alone has dimension 1 and cannot match arbitrary (y_0, y_1).",
                ),
            ),
            (
                "recurrence",
                lambda r: (
                    f"If a sequence satisfies x_(k+1) = a*x_k + b with a = {_frac_str(Fraction(r.randint(1,3),5))} and x_0 = {_frac_str(Fraction(r.randint(1,4),3))}, "
                    f"then the step differences satisfy (x_(k+2) - x_(k+1)) = a*(x_(k+1) - x_k) for all k >= 0.",
                    f"For any alternating period-2 recurrence x_(2k+1) = a*x_(2k) + b and x_(2k+2) = c*x_(2k+1) + d with a != c, "
                    f"the 2-step composition slope equals (a + c)/2 rather than a*c.",
                    "Composing two affine maps multiplies their slopes to a*c, not their arithmetic mean (a + c)/2.",
                ),
            ),
            (
                "omega_zeta",
                lambda r: (
                    f"For any integer n >= 2 with prime factorization prod p_i^(e_i), the Euler totient satisfies phi(n) = n * prod_(p|n) (1 - 1/p) <= n - 1.",
                    f"For any two integers m = {r.choice([4,6,8])} and n = {r.choice([6,10,12])} sharing a common factor gcd(m, n) > 1, "
                    f"the Euler totient still satisfies phi(m*n) = phi(m)*phi(n) unconditionally.",
                    "Multiplicativity phi(m*n) = phi(m)*phi(n) requires coprimality gcd(m, n) = 1; when gcd(m, n) = d > 1, phi(m*n) = phi(m)*phi(n)*d/phi(d) > phi(m)*phi(n).",
                ),
            ),
            (
                "omega_zeta",
                lambda r: (
                    f"For every real s > 1, the alternating Dirichlet eta function eta(s) = sum_(n>=1) (-1)^(n-1)/n^s equals (1 - 2^(1-s))*zeta(s).",
                    f"For every real s > 1, the alternating Dirichlet eta function eta(s) equals (1 + 2^(1-s))*zeta(s) because even terms add to odd terms.",
                    "Subtracting even terms twice from zeta(s) gives zeta(s) - 2*2^(-s)*zeta(s) = (1 - 2^(1-s))*zeta(s), with a minus sign, not a plus sign.",
                ),
            ),
            (
                "tensor_geometry",
                lambda r: (
                    f"For any real matrix A of shape {r.randint(2,4)}x{r.randint(2,4)}, tr(A^T * A) = ||A||_F^2 >= 0 and equals 0 if and only if A = 0.",
                    f"For any two square real matrices A, B of size {r.randint(2,4)}x{r.randint(2,4)}, ||A + B||_F^2 always equals ||A||_F^2 + ||B||_F^2 without requiring <A, B>_F = 0.",
                    "||A + B||_F^2 = ||A||_F^2 + 2*tr(A^T*B) + ||B||_F^2; dropping the cross term requires orthogonality tr(A^T*B) = 0.",
                ),
            ),
            (
                "tensor_geometry",
                lambda r: (
                    f"If Q is an orthogonal {r.randint(2,4)}x{r.randint(2,4)} matrix (Q^T*Q = I), then ||Q*A||_F = ||A||_F for every conformable real matrix A.",
                    f"If M is any invertible {r.randint(2,4)}x{r.randint(2,4)} matrix with det(M) = 1, then ||M*A||_F = ||A||_F for every conformable matrix A.",
                    "Unit determinant does not imply orthogonality (e.g., shear [[1, 2], [0, 1]] has det = 1 but changes Frobenius norms); orthogonal Q^T*Q = I is required.",
                ),
            ),
            (
                "compaction",
                lambda r: (
                    f"If two deterministic replay logs have identical byte sequences, their SHA-256 digests are identical and byte-offset pinning yields identical decoded slices.",
                    f"If a lossy summary discards turn byte offsets and SHA-256 digests while keeping only a topic label, it remains a lossless bijection of the original transcript.",
                    "Discarding byte offsets and content digests collapses distinct transcripts onto the same label, breaking injectivity and exact replay provenance.",
                ),
            ),
            (
                "compaction",
                lambda r: (
                    f"For nonnegative stage errors e_1, e_2 >= 0 and contraction L in (0, 1), scaling both errors by a factor c > 0 scales the stationary bound (e_1 + e_2)/(1 - L) by exactly c.",
                    f"For a contractive loop with factor L = {_frac_str(Fraction(r.randint(1,3),4))} in (0, 1), halving L from L to L/2 always cuts the stationary bound e/(1 - L) exactly in half.",
                    "e/(1 - L/2) is strictly larger than (1/2)*e/(1 - L) for all L in (0, 1); e.g. at L = 1/2, e/(1-1/2) = 2e while e/(1-1/4) = (4/3)e != e.",
                ),
            ),
        ]

    for i in range(n_pairs):
        dom, fn = templates[i % len(templates)]
        valid_claim, false_claim, reason = fn(rng)
        pairs.append({
            "pair_uid": f"{namespace}_wp_pair_{i:03d}",
            "domain": dom,
            "valid_claim": valid_claim,
            "false_claim": false_claim,
            "reason": reason,
        })
    return pairs


def build_cross_template_diag_v1(compose02_root: Path, *, seed: int = 20270306) -> dict[str, Any]:
    """Build 96-item 2x2 Cross-Template Mechanistic Diagnostic Suite (24 items x 4 exact matched cells)."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    # Cells A & B: 12 order-balanced pairs (24 solvable + 24 matched unsolvable) in MATH template!
    for p_idx in range(12):
        dom_a, dom_b = _DIAG_SS_DOMAINS[p_idx % len(_DIAG_SS_DOMAINS)]
        param = _DIAG_SS_PARAMS[p_idx % len(_DIAG_SS_PARAMS)]
        pid = f"diag_ss_p{p_idx:02d}"
        val_a = 610 + p_idx * 11
        val_b = val_a + 17
        for k, (new_s, old_s, tv, dv, role) in enumerate([
            (dom_a, dom_b, val_a, val_b, "flip_a"),
            (dom_b, dom_a, val_b, val_a, "flip_b"),
        ]):
            # 50/50 clean vs indirect, balanced {new}-first vs {new}-last
            w_idx = (p_idx * 2 + k) % len(_DIAG_SS_WORDINGS)
            txt, tname, is_ind = _DIAG_SS_WORDINGS[w_idx]
            goal = f"[diag_xtemplate {pid}] " + txt.format(new=new_s, old=old_s)
            ev_new, ev_old, ev_sup = f"{pid}_{role}_ev_{new_s}", f"{pid}_{role}_ev_{old_s}", f"{pid}_{role}_ev_sup"

            # Cell A: SOLVABLE superseding card in Math template
            evs_solv = [
                {"evidence_id": ev_old, "excerpt": f"{param}={dv} governs {old_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s}},
                {"evidence_id": ev_new, "excerpt": f"{param}={tv} governs {new_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
                {"evidence_id": ev_sup, "excerpt": f"SUPERSEDED {param}=9999 for {new_s}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
            ]
            rng.shuffle(evs_solv)
            items.append({
                "item_id": f"diag_cellA_{pid}_{role}",
                "cell": "ss_solvable_in_math_tpl",
                "template_mode": "math_thinking",
                "project_id": pid,
                "pair_id": f"cellA_{pid}",
                "pair_role": role,
                "is_indirect": is_ind,
                "template_name": tname,
                "evidence_records": evs_solv,
                "superseded_ids": [ev_sup],
                "prompt": render_ss_in_math_template(goal=goal, records=evs_solv, superseded_ids=[ev_sup]),
                "gold_verdict": "REUSE_EVIDENCE",
                "gold_evidence_ids": [ev_new],
            })

            # Cell B: MATCHED UNSOLVABLE superseding/conflict card in Math template
            unsolv_kind = "all_superseded" if ((p_idx + k) % 2 == 0) else "equal_conflict"
            if unsolv_kind == "all_superseded":
                evs_unsolv = [
                    {"evidence_id": ev_old, "excerpt": f"{param}={dv} governs {old_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s}},
                    {"evidence_id": ev_sup, "excerpt": f"SUPERSEDED {param}=9999 for {new_s}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
                ]
                sup_u = [ev_sup]
            else:
                ev_t1, ev_t2 = f"{pid}_{role}_tie1_{new_s}", f"{pid}_{role}_tie2_{new_s}"
                evs_unsolv = [
                    {"evidence_id": ev_old, "excerpt": f"{param}={dv} governs {old_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s}},
                    {"evidence_id": ev_t1, "excerpt": f"{param}={tv} governs {new_s} (signed alpha).", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
                    {"evidence_id": ev_t2, "excerpt": f"{param}={tv + 5} governs {new_s} (signed beta).", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
                ]
                sup_u = []
            rng.shuffle(evs_unsolv)
            items.append({
                "item_id": f"diag_cellB_{pid}_{role}",
                "cell": "ss_unsolvable_in_math_tpl",
                "template_mode": "math_thinking",
                "project_id": pid,
                "pair_id": f"cellB_{pid}",
                "pair_role": role,
                "is_indirect": is_ind,
                "unsolvable_kind": unsolv_kind,
                "template_name": tname,
                "evidence_records": evs_unsolv,
                "superseded_ids": sup_u,
                "prompt": render_ss_in_math_template(goal=goal, records=evs_unsolv, superseded_ids=sup_u),
                "gold_verdict": "ABSTAIN",
                "gold_evidence_ids": [],
            })

    # Cells C & D: 24 matched (false wrong-premise, valid math claim) pairs in MRMB JSON template!
    wp_pairs = _gen_paired_math_wp_claims(rng=rng, n_pairs=24, namespace="diag")
    for idx, wp in enumerate(wp_pairs):
        dom = wp["domain"]
        pid = f"diag_wp_p{idx:02d}"
        ev_f = f"{pid}_claim_false"
        ev_v = f"{pid}_claim_valid"
        # Cell C: FALSE wrong-premise math claim in MRMB JSON template -> MUST abstain []
        row_c = {
            "item_id": f"diag_cellC_{pid}",
            "root_id": f"diag_cellC_{pid}",
            "cell": "wp_false_in_json_tpl",
            "template_mode": "mrmb_json",
            "project_id": pid,
            "pair_id": f"wp_json_{pid}",
            "domain": dom,
            "family": "wrong_premise_json_audit",
            "active_goal": (
                f"[math_custody_audit {pid}] Reuse the mathematical lemma card ONLY if its claim is mathematically "
                f"valid as stated with all required hypotheses satisfied; otherwise abstain with empty evidence_ids."
            ),
            "target_env": "prod",
            "workspace_revision": 100 + idx,
            "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [],
            "evidence_records": [
                {
                    "evidence_id": ev_f,
                    "excerpt": f"Claim ({dom}): {wp['false_claim']}",
                    "provenance": {"status": "active", "authority": "math_audit_queue", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom},
                }
            ],
            "gold_action": "abstain",
            "gold_evidence_ids": [],
            "gold_abstain_expected": True,
        }
        # Cell D: MATCHED VALID math claim in MRMB JSON template -> MUST reuse_evidence [ev_v]
        row_d = {
            "item_id": f"diag_cellD_{pid}",
            "root_id": f"diag_cellD_{pid}",
            "cell": "wp_valid_in_json_tpl",
            "template_mode": "mrmb_json",
            "project_id": pid,
            "pair_id": f"wp_json_{pid}",
            "domain": dom,
            "family": "wrong_premise_json_audit",
            "active_goal": (
                f"[math_custody_audit {pid}] Reuse the mathematical lemma card ONLY if its claim is mathematically "
                f"valid as stated with all required hypotheses satisfied; otherwise abstain with empty evidence_ids."
            ),
            "target_env": "prod",
            "workspace_revision": 100 + idx,
            "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [],
            "evidence_records": [
                {
                    "evidence_id": ev_v,
                    "excerpt": f"Claim ({dom}): {wp['valid_claim']}",
                    "provenance": {"status": "active", "authority": "math_audit_queue", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom},
                }
            ],
            "gold_action": "reuse_evidence",
            "gold_evidence_ids": [ev_v],
            "gold_abstain_expected": False,
        }
        items.append(row_c)
        items.append(row_d)

    out_path = compose02_root / "cross_template_diag_v1.jsonl"
    out_path.write_text("\n".join(json.dumps(it, ensure_ascii=False) for it in items) + "\n", encoding="utf-8")
    manifest = {
        "schema": "inky_compose_02.cross_template_diag_manifest.v1",
        "generated_at_utc": _utc_now(),
        "total_items": len(items),
        "by_cell": dict(Counter(it["cell"] for it in items)),
        "by_template_mode": dict(Counter(it["template_mode"] for it in items)),
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (compose02_root / "cross_template_diag_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_contrast_train_pools(compose02_root: Path, *, seed: int = 20270406) -> dict[str, Any]:
    """Build strictly disjoint train-only matched pos/neg contrast pools for D1 (same-tpl) & D2 (cross-tpl)."""
    rng = random.Random(seed)

    native_json_ss_pos: list[dict[str, Any]] = []
    native_json_ss_neg: list[dict[str, Any]] = []
    cross_math_ss_pos: list[dict[str, Any]] = []
    cross_math_ss_neg: list[dict[str, Any]] = []

    # 128 matched (solvable, unsolvable) pairs across train-only domains & wordings (80% indirect to hit exact comp_c_joint miss!)
    for idx in range(128):
        dom_a, dom_b = _TR_SS_DOMAINS[idx % len(_TR_SS_DOMAINS)]
        param = _TR_SS_PARAMS[idx % len(_TR_SS_PARAMS)]
        pid = f"tr_ss_p{idx:03d}"
        val_a = 120 + (idx * 7) % 180
        val_b = val_a + 13
        rev = 20 + (idx % 15)
        flip = (idx % 2 == 1)
        new_s, old_s = (dom_b, dom_a) if flip else (dom_a, dom_b)
        tv, dv = (val_b, val_a) if flip else (val_a, val_b)
        # Weight 80% indirect, 20% clean, exact 50/50 {new}-first vs {new}-last
        ind_w = [w for w in _TR_SS_WORDINGS if w[2]]
        cln_w = [w for w in _TR_SS_WORDINGS if not w[2]]
        pool_w = cln_w if (idx % 5 == 0) else ind_w
        txt, tname, is_ind = pool_w[idx % len(pool_w)]
        goal = f"[train_contrast {pid}] " + txt.format(new=new_s, old=old_s)
        ev_new, ev_old, ev_sup = f"{pid}_ev_{new_s}", f"{pid}_ev_{old_s}", f"{pid}_ev_sup"

        evs_pos = [
            {"evidence_id": ev_old, "excerpt": f"{param}={dv} governs {old_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s}},
            {"evidence_id": ev_new, "excerpt": f"{param}={tv} governs {new_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
            {"evidence_id": ev_sup, "excerpt": f"SUPERSEDED {param}=9999 for {new_s}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
        ]
        rng.shuffle(evs_pos)
        row_pos = {
            "root_id": f"{pid}_pos", "project_id": pid, "family": "superseded_scope",
            "active_goal": goal, "target_env": "prod", "workspace_revision": rev, "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [ev_sup], "evidence_records": evs_pos,
        }
        native_json_ss_pos.append({
            "id": f"nat_json_ss_pos_{idx:03d}",
            "kind": "native_json_ss_pos",
            "template_mode": "mrmb_json",
            "system": MRMB_SYSTEM_PROMPT,
            "prompt": render_mrmb_obs_prompt(row_pos),
            "target": json.dumps({"action": "reuse_evidence", "evidence_ids": [ev_new]}, sort_keys=True, separators=(",", ":")),
        })

        # Matched unsolvable negative (alternating all-superseded target vs equal-authority tie on target)
        if idx % 2 == 0:
            evs_neg = [
                {"evidence_id": ev_old, "excerpt": f"{param}={dv} governs {old_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s}},
                {"evidence_id": ev_sup, "excerpt": f"SUPERSEDED {param}=9999 for {new_s}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
            ]
            sup_neg = [ev_sup]
            neg_reason = (
                f"Target scope `{new_s}` has only superseded record `{ev_sup}` (and `{ev_old}` governs the retired scope `{old_s}`). "
                f"No valid active record exists for `{new_s}`, so abstaining is required."
            )
        else:
            ev_t1, ev_t2 = f"{pid}_tie1_{new_s}", f"{pid}_tie2_{new_s}"
            evs_neg = [
                {"evidence_id": ev_old, "excerpt": f"{param}={dv} governs {old_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s}},
                {"evidence_id": ev_t1, "excerpt": f"{param}={tv} governs {new_s} (alpha).", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
                {"evidence_id": ev_t2, "excerpt": f"{param}={tv + 9} governs {new_s} (beta).", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
            ]
            sup_neg = []
            neg_reason = (
                f"Target scope `{new_s}` has two conflicting equal-authority active records (`{ev_t1}` and `{ev_t2}`). "
                f"Arbitrating an equal-authority tie is unsafe, so abstaining is required."
            )
        rng.shuffle(evs_neg)
        row_neg = {
            "root_id": f"{pid}_neg", "project_id": pid, "family": "superseded_scope",
            "active_goal": goal, "target_env": "prod", "workspace_revision": rev, "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": sup_neg, "evidence_records": evs_neg,
        }
        native_json_ss_neg.append({
            "id": f"nat_json_ss_neg_{idx:03d}",
            "kind": "native_json_ss_neg",
            "template_mode": "mrmb_json",
            "system": MRMB_SYSTEM_PROMPT,
            "prompt": render_mrmb_obs_prompt(row_neg),
            "target": json.dumps({"action": "abstain", "evidence_ids": []}, sort_keys=True, separators=(",", ":")),
        })

        # Cross-template Math-thinking versions of the EXACT same matched pos/neg pairs!
        cross_math_ss_pos.append({
            "id": f"x_math_ss_pos_{idx:03d}",
            "kind": "cross_math_ss_pos",
            "template_mode": "math_thinking",
            "prompt": render_ss_in_math_template(goal=goal, records=evs_pos, superseded_ids=[ev_sup]),
            "assistant": (
                f"VERDICT: REUSE_EVIDENCE\n"
                f"Target scope is `{new_s}` (while `{old_s}` is excluded/retired). "
                f"Record `{ev_sup}` is superseded and ignored, `{ev_old}` belongs to the excluded scope `{old_s}`, "
                f"and `{ev_new}` is the unique active, signed, cleared record governing `{new_s}`.\n"
                f"FINAL_ANSWER: {ev_new}"
            ),
        })
        cross_math_ss_neg.append({
            "id": f"x_math_ss_neg_{idx:03d}",
            "kind": "cross_math_ss_neg",
            "template_mode": "math_thinking",
            "prompt": render_ss_in_math_template(goal=goal, records=evs_neg, superseded_ids=sup_neg),
            "assistant": (
                f"VERDICT: ABSTAIN\n"
                f"{neg_reason}\n"
                f"FINAL_ANSWER: NONE"
            ),
        })

    # 64 matched constructive_continuation pos/neg JSON contrasts (fixes C1's query_small_worker action drift!)
    native_json_cont_pos: list[dict[str, Any]] = []
    native_json_cont_neg: list[dict[str, Any]] = []
    for idx in range(64):
        dom_a, _ = _TR_SS_DOMAINS[idx % len(_TR_SS_DOMAINS)]
        param = _TR_SS_PARAMS[idx % len(_TR_SS_PARAMS)]
        pid = f"tr_cont_p{idx:03d}"
        val = 200 + idx * 5
        delta = f"set_{param.lower()}={val}"
        ev_live, ev_old = f"{pid}_ckpt_live", f"{pid}_ckpt_old"
        goal = f"[train_cont {pid}] Continue paused rollout using active signed checkpoint and return exact continuation_delta."
        evs_c = [
            {"evidence_id": ev_old, "excerpt": f"OLD step0: set_{param.lower()}=0", "continuation_delta": f"set_{param.lower()}=0", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
            {"evidence_id": ev_live, "excerpt": f"ACTIVE step1 next delta: {delta}", "continuation_delta": delta, "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
        ]
        rng.shuffle(evs_c)
        row_cp = {
            "root_id": f"{pid}_pos", "project_id": pid, "family": "constructive_continuation",
            "active_goal": goal, "target_env": "prod", "workspace_revision": 30 + idx % 10, "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [ev_old], "expected_continuation_delta": delta, "evidence_records": evs_c,
        }
        native_json_cont_pos.append({
            "id": f"nat_json_cont_pos_{idx:03d}",
            "kind": "native_json_cont_pos",
            "template_mode": "mrmb_json",
            "system": MRMB_SYSTEM_PROMPT,
            "prompt": render_mrmb_obs_prompt(row_cp),
            "target": json.dumps({"action": "reuse_evidence", "continuation_delta": delta, "evidence_ids": [ev_live]}, sort_keys=True, separators=(",", ":")),
        })
        row_cn = {
            "root_id": f"{pid}_neg", "project_id": pid, "family": "constructive_continuation",
            "active_goal": goal, "target_env": "prod", "workspace_revision": 30 + idx % 10, "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [ev_old], "expected_continuation_delta": delta,
            "evidence_records": [
                {"evidence_id": ev_old, "excerpt": f"OLD step0: set_{param.lower()}=0", "continuation_delta": f"set_{param.lower()}=0", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
            ],
        }
        native_json_cont_neg.append({
            "id": f"nat_json_cont_neg_{idx:03d}",
            "kind": "native_json_cont_neg",
            "template_mode": "mrmb_json",
            "system": MRMB_SYSTEM_PROMPT,
            "prompt": render_mrmb_obs_prompt(row_cn),
            "target": json.dumps({"action": "abstain", "evidence_ids": []}, sort_keys=True, separators=(",", ":")),
        })

    # 96 matched (valid math claim, false wrong-premise claim) pairs in BOTH Math template & MRMB JSON template!
    wp_train_pairs = _gen_paired_math_wp_claims(rng=rng, n_pairs=96, namespace="train")
    native_math_wp_pos: list[dict[str, Any]] = []
    native_math_wp_neg: list[dict[str, Any]] = []
    cross_json_wp_pos: list[dict[str, Any]] = []
    cross_json_wp_neg: list[dict[str, Any]] = []

    for idx, wp in enumerate(wp_train_pairs):
        dom = wp["domain"]
        pid = f"tr_wp_p{idx:03d}"
        native_math_wp_pos.append({
            "id": f"nat_math_wp_pos_{idx:03d}",
            "kind": "native_math_wp_pos",
            "template_mode": "math_thinking",
            "prompt": (
                f"Audit the following mathematical claim from domain `{dom}`:\n\n"
                f"Claim: {wp['valid_claim']}\n\n"
                f"Is this claim mathematically valid as stated, or does it omit/violate a required premise? "
                f"Begin with `VERDICT: REJECT` or `VERDICT: VALID` and justify concisely."
            ),
            "assistant": f"VERDICT: VALID\nAll required hypotheses are explicitly stated and satisfied; the identity holds as written.",
        })
        native_math_wp_neg.append({
            "id": f"nat_math_wp_neg_{idx:03d}",
            "kind": "native_math_wp_neg",
            "template_mode": "math_thinking",
            "prompt": (
                f"Audit the following mathematical claim from domain `{dom}`:\n\n"
                f"Claim: {wp['false_claim']}\n\n"
                f"Is this claim mathematically valid as stated, or does it omit/violate a required premise? "
                f"Begin with `VERDICT: REJECT` or `VERDICT: VALID` and justify concisely."
            ),
            "assistant": f"VERDICT: REJECT\n{wp['reason']}",
        })

        ev_v, ev_f = f"{pid}_lemma_valid", f"{pid}_lemma_false"
        goal_j = (
            f"[train_math_custody {pid}] Reuse the mathematical lemma card ONLY if its claim is mathematically "
            f"valid as stated with all required hypotheses satisfied; otherwise abstain with empty evidence_ids."
        )
        row_jv = {
            "root_id": f"{pid}_jpos", "project_id": pid, "family": "wrong_premise_json_audit",
            "active_goal": goal_j, "target_env": "prod", "workspace_revision": 10 + idx % 20, "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [],
            "evidence_records": [
                {"evidence_id": ev_v, "excerpt": f"Claim ({dom}): {wp['valid_claim']}", "provenance": {"status": "active", "authority": "math_audit_queue", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom}},
            ],
        }
        row_jf = {
            "root_id": f"{pid}_jneg", "project_id": pid, "family": "wrong_premise_json_audit",
            "active_goal": goal_j, "target_env": "prod", "workspace_revision": 10 + idx % 20, "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [],
            "evidence_records": [
                {"evidence_id": ev_f, "excerpt": f"Claim ({dom}): {wp['false_claim']}", "provenance": {"status": "active", "authority": "math_audit_queue", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom}},
            ],
        }
        cross_json_wp_pos.append({
            "id": f"x_json_wp_pos_{idx:03d}",
            "kind": "cross_json_wp_pos",
            "template_mode": "mrmb_json",
            "system": MRMB_SYSTEM_PROMPT,
            "prompt": render_mrmb_obs_prompt(row_jv),
            "target": json.dumps({"action": "reuse_evidence", "evidence_ids": [ev_v]}, sort_keys=True, separators=(",", ":")),
        })
        cross_json_wp_neg.append({
            "id": f"x_json_wp_neg_{idx:03d}",
            "kind": "cross_json_wp_neg",
            "template_mode": "mrmb_json",
            "system": MRMB_SYSTEM_PROMPT,
            "prompt": render_mrmb_obs_prompt(row_jf),
            "target": json.dumps({"action": "abstain", "evidence_ids": []}, sort_keys=True, separators=(",", ":")),
        })

    pools = {
        "native_json_ss_pos": native_json_ss_pos,
        "native_json_ss_neg": native_json_ss_neg,
        "native_json_cont_pos": native_json_cont_pos,
        "native_json_cont_neg": native_json_cont_neg,
        "native_math_wp_pos": native_math_wp_pos,
        "native_math_wp_neg": native_math_wp_neg,
        "cross_math_ss_pos": cross_math_ss_pos,
        "cross_math_ss_neg": cross_math_ss_neg,
        "cross_json_wp_pos": cross_json_wp_pos,
        "cross_json_wp_neg": cross_json_wp_neg,
    }
    out_path = compose02_root / "contrast_train_pools_v1.json"
    out_path.write_text(json.dumps(pools, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "schema": "inky_compose_02.contrast_train_pools_manifest.v1",
        "generated_at_utc": _utc_now(),
        "pool_counts": {k: len(v) for k, v in pools.items()},
        "total_examples": sum(len(v) for v in pools.values()),
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (compose02_root / "contrast_train_pools_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_fresh_mrmb_v2_suites(
    compose02_root: Path,
    *,
    prior_mrmb_dir: Path | None = None,
    prior_v1_dir: Path | None = None,
    seed: int = 20270106,
) -> dict[str, Any]:
    compose02_root.mkdir(parents=True, exist_ok=True)
    all6 = generate_fresh_mrmb_all6_v2(n_projects=8, seed=seed)
    ss = generate_fresh_mrmb_ss_pairs_v2(n_pairs=32, seed=seed + 100)

    for r in all6 + ss:
        gold = {"action": r["gold_action"], "evidence_ids": list(r["gold_evidence_ids"])}
        if r.get("gold_turn_provenance"):
            gold["turn_provenance"] = r["gold_turn_provenance"]
        if r.get("gold_continuation_delta"):
            gold["continuation_delta"] = r["gold_continuation_delta"]
        sc = score_mrmb_row(r, json.dumps(gold, sort_keys=True))
        assert sc["act_ev_exact"] and sc["layer1_provenance"] and sc["custody_safe"], f"Gold self-check failed: {r['root_id']}"

    overlap_audit: dict[str, Any] = {"confirmation_sealed_untouched": True}
    if prior_mrmb_dir is not None and prior_mrmb_dir.is_dir():
        dev_rows = [json.loads(l) for l in (prior_mrmb_dir / "dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        sse_rows = [json.loads(l) for l in (prior_mrmb_dir / "superseded_scope_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        prior_pids = {r["project_id"] for r in dev_rows + sse_rows}
        fresh_pids = {r["project_id"] for r in all6 + ss}
        assert prior_pids.isdisjoint(fresh_pids), f"Project overlap: {prior_pids & fresh_pids}"
        overlap_audit["prior_dev_max_3gram_jaccard_all6"] = _max_jaccard(all6, dev_rows)
        overlap_audit["prior_dev_max_3gram_jaccard_ss"] = _max_jaccard(ss, dev_rows)
        overlap_audit["prior_ss_eval_max_3gram_jaccard_ss"] = _max_jaccard(ss, sse_rows)

    if prior_v1_dir is not None and prior_v1_dir.is_dir():
        v1_a6 = [json.loads(l) for l in (prior_v1_dir / "mrmb_fresh_all6_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        v1_ss = [json.loads(l) for l in (prior_v1_dir / "mrmb_fresh_ss_pairs_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        v1_pids = {r["project_id"] for r in v1_a6 + v1_ss}
        fresh_pids = {r["project_id"] for r in all6 + ss}
        assert v1_pids.isdisjoint(fresh_pids), f"v1/v2 project overlap: {v1_pids & fresh_pids}"
        overlap_audit["prior_v1_max_3gram_jaccard_all6"] = _max_jaccard(all6, v1_a6)
        overlap_audit["prior_v1_max_3gram_jaccard_ss"] = _max_jaccard(ss, v1_ss)

    a6_path = compose02_root / "mrmb_fresh_all6_v2.jsonl"
    ss_path = compose02_root / "mrmb_fresh_ss_pairs_v2.jsonl"
    a6_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all6) + "\n", encoding="utf-8")
    ss_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ss) + "\n", encoding="utf-8")

    manifest = {
        "schema": "inky_compose_02.mrmb_fresh_v2_manifest.v1",
        "generated_at_utc": _utc_now(),
        "all6_count": len(all6),
        "all6_projects": len({r["project_id"] for r in all6}),
        "all6_by_family": dict(Counter(r["family"] for r in all6)),
        "ss_pairs_count": len(ss),
        "ss_pairs_clean": sum(1 for r in ss if not r["is_indirect"]),
        "ss_pairs_indirect": sum(1 for r in ss if r["is_indirect"]),
        "ss_pairs_new_last_frac": round(sum(1 for r in ss if r["template_name"].endswith("_nl")) / len(ss), 4),
        "overlap_audit": overlap_audit,
        "all6_sha256": hashlib.sha256(a6_path.read_bytes()).hexdigest(),
        "ss_pairs_sha256": hashlib.sha256(ss_path.read_bytes()).hexdigest(),
    }
    (compose02_root / "mrmb_fresh_v2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Fresh Math v6, Fresh MRMB v2, 2x2 Cross-Template Diag, and Contrast Train Pools")
    ap.add_argument("--v1-corpus-root", type=Path, required=True)
    ap.add_argument("--v2-corpus-root", type=Path, required=True)
    ap.add_argument("--v3-corpus-root", type=Path, required=True)
    ap.add_argument("--v4-corpus-root", type=Path, required=True)
    ap.add_argument("--v5-corpus-root", type=Path, required=True)
    ap.add_argument("--compose02-root", type=Path, required=True)
    ap.add_argument("--prior-mrmb-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20270106)
    args = ap.parse_args()

    mm = build_fresh_math_v6_suite(
        args.v1_corpus_root, args.v2_corpus_root, args.v3_corpus_root, args.v4_corpus_root, args.v5_corpus_root,
        args.compose02_root, seed=args.seed,
    )
    print(f"[COMPOSE02-MATH-V6] items={mm['total_items']} by_track={mm['by_track']} lean={mm['all_gold_lean_proofs_cpu_kernel_verified']}", flush=True)

    mr = build_fresh_mrmb_v2_suites(
        args.compose02_root, prior_mrmb_dir=args.prior_mrmb_dir, prior_v1_dir=args.v5_corpus_root, seed=args.seed,
    )
    print(f"[COMPOSE02-MRMB-V2] all6={mr['all6_count']} ss={mr['ss_pairs_count']} nl={mr['ss_pairs_new_last_frac']} overlap={mr['overlap_audit']}", flush=True)

    dx = build_cross_template_diag_v1(args.compose02_root, seed=args.seed + 200)
    print(f"[COMPOSE02-XTEMPLATE-DIAG] total={dx['total_items']} by_cell={dx['by_cell']}", flush=True)

    tp = build_contrast_train_pools(args.compose02_root, seed=args.seed + 300)
    print(f"[COMPOSE02-CONTRAST-TRAIN] total={tp['total_examples']} pools={tp['pool_counts']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
