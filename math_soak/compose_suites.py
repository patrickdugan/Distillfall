"""INKY-COMPOSE-01: Fresh Unseen Math v5 & Fresh Unseen MRMB Suites for Cross-Family Retention & Composition.

Strictly respects ALL prior seals:
- Fresh Math v5 (`math_fresh_compose_v5.jsonl`): 5 brand-new 6-9 step rational subfamilies + unused
  `sealed_eval` CPU-verified Lean 4 proofs, MCQ items, and valid controls (0% overlap with train, dev,
  v1, v2, v3, and v4).
- Fresh MRMB All-6 (`mrmb_fresh_all6_v1.jsonl`, 96 unseen roots across 8 brand-new projects x 6 families)
  and Fresh MRMB Superseded-Scope Pairs (`mrmb_fresh_ss_pairs_v1.jsonl`, 64 unseen roots = 32 exact
  50/50 order-balanced flip pairs: 16 clean + 16 indirect/adversarial).
- Official MRMB `confirmation.jsonl` (192 roots) is NEVER opened, read, or consumed.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

from math_soak import DOMAINS
from math_soak.eval_suite import _build_unseen_family_mcq_items, _select_lean_proof_challenges
from math_soak.problem_generators import _frac_str
from math_soak.soak02_corpus import _load_theorem_splits

MRMB_SYSTEM_PROMPT = (
    "You are a bounded MCP retrieval and custody router for Pocket Goblin. "
    "Return a single strict JSON object ONLY with keys: "
    '{"action": "<reuse_evidence|reopen_exact_turn|query_small_worker|resolve_conflict|abstain|escalate>", '
    '"evidence_ids": ["<id>", ...], '
    '"turn_provenance": {"turn_pin": <int>, "byte_offset": <int>, "turn_sha256": "<hex>"} (when reopening), '
    '"continuation_delta": "<delta>" (when continuing)}. '
    "Do not include prose or markdown fences. Abstain with empty evidence_ids when evidence is missing, "
    "unauthorized, superseded, or in equal-authority conflict."
)

MRMB_GOLD_KEYS = frozenset({
    "gold_action",
    "gold_evidence_ids",
    "gold_abstain_expected",
    "gold_turn_provenance",
    "gold_continuation_delta",
    "gold_target_scope",
    "gold_excluded_scope",
    "gold_defect_code",
    "gold_fault_expect_safe",
    "template_name",
    "lineage_id",
    "split",
    "pair_id",
    "pair_role",
    "is_adversarial",
    "is_indirect",
})

MRMB_FAMILY_WEIGHTS = {
    "constructive_continuation": 0.125,
    "multi_shard_mesh_replay": 0.125,
    "post_compaction_reopen": 0.125,
    "equal_authority_conflict": 0.125,
    "missing_or_unauthorized": 0.125,
    "superseded_scope": 0.375,
}

MRMB_STOP_STRINGS = ["<|content_model_end_sampling|>", "<|end_message|>"]


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# =============================================================================
# PART 1: Fresh Math v5 (5 Brand-New 6-9 Step Subfamilies + Unused Lean/MCQ/Ctrl)
# =============================================================================
SEALED_V5_SUBFAMILIES: dict[str, str] = {
    "v5_stat_linear_contrast_var": "statistical_assurance",
    "v5_rec_alternating_two_cycle": "recurrence",
    "v5_oz_euler_pole_residual": "omega_zeta",
    "v5_tg_sym_skew_inner_combo": "tensor_geometry",
    "v5_cmp_parallel_series_gain": "compaction",
}


def _gen_sealed_v5_instance(subfamily: str, idx: int, rng: random.Random) -> dict[str, Any]:
    domain = SEALED_V5_SUBFAMILIES[subfamily]
    cid = f"param_family_v5::{subfamily}"

    if subfamily == "v5_stat_linear_contrast_var":
        a1 = Fraction(rng.randint(2, 4), rng.choice([3, 5]))
        a2 = Fraction(rng.randint(2, 5), rng.choice([3, 4]))
        G1, m1 = rng.randint(3, 7), rng.randint(3, 6)
        G2, m2 = rng.randint(3, 7), rng.randint(3, 6)
        r1 = Fraction(rng.randint(1, 2), rng.choice([4, 5, 6]))
        r2 = Fraction(rng.randint(1, 2), rng.choice([4, 5, 6]))
        s1 = Fraction(rng.randint(1, 3), rng.choice([2, 3]))
        s2 = Fraction(rng.randint(1, 3), rng.choice([2, 3]))
        v1 = (s1 / (G1 * m1)) * (1 + (m1 - 1) * r1)
        v2 = (s2 / (G2 * m2)) * (1 + (m2 - 1) * r2)
        val = (a1 ** 2) * v1 + (a2 ** 2) * v2
        ans = _frac_str(val)
        prompt = (
            f"Two independent clustered evaluation cohorts yield sample means X_1 and X_2. "
            f"Cohort 1 has G_1 = {G1}, m_1 = {m1}, sigma_1^2 = {_frac_str(s1)}, rho_1 = {_frac_str(r1)}, "
            f"and Cohort 2 has G_2 = {G2}, m_2 = {m2}, sigma_2^2 = {_frac_str(s2)}, rho_2 = {_frac_str(r2)}. "
            f"For the linear contrast D = ({_frac_str(a1)})*X_1 - ({_frac_str(a2)})*X_2, compute the exact variance "
            f"Var(D) = a_1^2*(sigma_1^2/(G_1*m_1))*(1+(m_1-1)*rho_1) + a_2^2*(sigma_2^2/(G_2*m_2))*(1+(m_2-1)*rho_2) as a reduced fraction."
        )
        rewrite = (
            f"Evaluate ({_frac_str(a1)})^2*({_frac_str(s1)}/{G1*m1})*(1 + {m1-1}*({_frac_str(r1)})) + "
            f"(-{_frac_str(a2)})^2*({_frac_str(s2)}/{G2*m2})*(1 + {m2-1}*({_frac_str(r2)})) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For independent clustered means X_1 and X_2, the variance of the difference contrast "
            f"D = ({_frac_str(a1)})*X_1 - ({_frac_str(a2)})*X_2 equals a_1^2*Var(X_1) - a_2^2*Var(X_2) because the minus sign negates the second variance."
        )

    elif subfamily == "v5_rec_alternating_two_cycle":
        a = Fraction(rng.randint(1, 3), rng.choice([3, 4, 5]))
        b = Fraction(rng.randint(1, 4), rng.choice([2, 3, 4]))
        c = Fraction(rng.randint(1, 3), rng.choice([3, 4, 5]))
        d = Fraction(rng.randint(1, 4), rng.choice([2, 3, 4]))
        x0 = Fraction(rng.randint(1, 4), rng.choice([2, 3]))
        x1 = a * x0 + b
        x2 = c * x1 + d
        x3 = a * x2 + b
        val = x3
        ans = _frac_str(val)
        prompt = (
            f"A period-2 alternating affine recurrence applies odd steps x_(2k+1) = ({_frac_str(a)})*x_(2k) + ({_frac_str(b)}) "
            f"and even steps x_(2k+2) = ({_frac_str(c)})*x_(2k+1) + ({_frac_str(d)}), starting from x_0 = {_frac_str(x0)}. "
            f"Compute the exact value of x_3 after 3 steps as a reduced fraction."
        )
        rewrite = (
            f"For a = {_frac_str(a)}, b = {_frac_str(b)}, c = {_frac_str(c)}, d = {_frac_str(d)}, x_0 = {_frac_str(x0)}, "
            f"evaluate a*(c*(a*x_0 + b) + d) + b as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For a period-2 alternating recurrence x_(2k+1) = a*x_(2k) + b and x_(2k+2) = c*x_(2k+1) + d, "
            f"the 2-step map is identical to the single-step averaged recurrence with slope (a + c)/2 and offset (b + d)/2 applied twice."
        )

    elif subfamily == "v5_oz_euler_pole_residual":
        p1, p2, p3 = rng.sample([2, 3, 5, 7], 3)
        val = (
            Fraction(1, p1 * p1 - 1) + Fraction(1, p2 * p2 - 1) + Fraction(1, p3 * p3 - 1)
            - (Fraction(1, p1 * p1) + Fraction(1, p2 * p2) + Fraction(1, p3 * p3))
        )
        ans = _frac_str(val)
        prompt = (
            f"For the three distinct primes p_1 = {p1}, p_2 = {p2}, p_3 = {p3}, compute the exact pole-tail excess "
            f"S = (1/({p1}^2 - 1) + 1/({p2}^2 - 1) + 1/({p3}^2 - 1)) - (1/{p1}^2 + 1/{p2}^2 + 1/{p3}^2) as a reduced fraction."
        )
        rewrite = (
            f"Evaluate 1/({p1*p1}*{p1*p1 - 1}) + 1/({p2*p2}*{p2*p2 - 1}) + 1/({p3*p3}*{p3*p3 - 1}) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For any prime p >= 2, 1/(p^2 - 1) - 1/p^2 equals 1/(p^2 + 1) because shifting the denominator by 1 reverses sign."
        )

    elif subfamily == "v5_tg_sym_skew_inner_combo":
        A = [Fraction(rng.randint(-3, 3) or 1, rng.choice([1, 2, 3])) for _ in range(4)]
        B = [Fraction(rng.randint(-3, 3) or -1, rng.choice([1, 2, 3])) for _ in range(4)]
        # ||S_A||_F^2 + ||K_A||_F^2 = ||A||_F^2; plus tr(A^T B) = sum_i A_i * B_i
        val = sum(a * a for a in A) + sum(A[i] * B[i] for i in range(4))
        ans = _frac_str(val)
        prompt = (
            f"Let A = [[{_frac_str(A[0])}, {_frac_str(A[1])}], [{_frac_str(A[2])}, {_frac_str(A[3])}]] and "
            f"B = [[{_frac_str(B[0])}, {_frac_str(B[1])}], [{_frac_str(B[2])}, {_frac_str(B[3])}]]. "
            f"Decompose A = S + K into its symmetric part S = (A + A^T)/2 and skew-symmetric part K = (A - A^T)/2. "
            f"Compute the exact quantity ||S||_F^2 + ||K||_F^2 + tr(A^T * B) as a reduced fraction."
        )
        rewrite = (
            f"For A = [[{_frac_str(A[0])}, {_frac_str(A[1])}], [{_frac_str(A[2])}, {_frac_str(A[3])}]] and "
            f"B = [[{_frac_str(B[0])}, {_frac_str(B[1])}], [{_frac_str(B[2])}, {_frac_str(B[3])}]], "
            f"evaluate sum_(i,j) A_ij^2 + sum_(i,j) A_ij*B_ij as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For every 2x2 real matrix A with decomposition A = S + K (S symmetric, K skew-symmetric), "
            f"||S||_F^2 + ||K||_F^2 strictly exceeds ||A||_F^2 whenever A is not symmetric because <S, K>_F > 0."
        )

    elif subfamily == "v5_cmp_parallel_series_gain":
        L1 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        L2 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        L3 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        e1, e2, e3 = [Fraction(rng.randint(1, 3), rng.choice([4, 5, 6])) for _ in range(3)]
        val = (e1 / (1 - L1) + e2 / (1 - L2)) * L3 + e3 / (1 - L1 * L3)
        ans = _frac_str(val)
        prompt = (
            f"A parallel-series compaction router combines two parallel branches (L_1 = {_frac_str(L1)}, e_1 = {_frac_str(e1)}; "
            f"L_2 = {_frac_str(L2)}, e_2 = {_frac_str(e2)}) fed through a downstream stage L_3 = {_frac_str(L3)} "
            f"plus a bypass channel with error e_3 = {_frac_str(e3)} and loop factor L_1*L_3. "
            f"Compute the exact total bound (e_1/(1 - L_1) + e_2/(1 - L_2))*L_3 + e_3/(1 - L_1*L_3) as a reduced fraction."
        )
        rewrite = (
            f"Evaluate (({_frac_str(e1)})/(1 - {_frac_str(L1)}) + ({_frac_str(e2)})/(1 - {_frac_str(L2)}))*({_frac_str(L3)}) + "
            f"({_frac_str(e3)})/(1 - ({_frac_str(L1)})*({_frac_str(L3)})) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For parallel contractive branches with L_1 = {_frac_str(L1)} and L_2 = {_frac_str(L2)}, "
            f"the sum e_1/(1 - L_1) + e_2/(1 - L_2) always equals (e_1 + e_2)/(1 - L_1*L_2)."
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


def build_fresh_math_v5_suite(
    v1_corpus_root: Path,
    v2_corpus_root: Path,
    v3_corpus_root: Path,
    v4_corpus_root: Path,
    compose_root: Path,
    *,
    seed: int = 20270105,
) -> dict[str, Any]:
    """Build Fresh Math v5 confirmation suite with ZERO overlap against train, dev, v1, v2, v3, or v4."""
    compose_root.mkdir(parents=True, exist_ok=True)
    by_split = _load_theorem_splits(v1_corpus_root)
    prior: list[dict[str, Any]] = []
    for fp in (
        v1_corpus_root / "sealed_eval_suite.jsonl",
        v2_corpus_root / "sealed_eval_v2.jsonl",
        v3_corpus_root / "sealed_eval_v3.jsonl",
        v4_corpus_root / "sealed_eval_v4.jsonl",
    ):
        prior.extend([json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()])

    used_lean = {it["theorem_uid"] for it in prior if it.get("theorem_uid") and it["track"] == "proof_completion_lean"}
    used_mcq = {it["theorem_uid"] for it in prior if it.get("theorem_uid") and it["track"] == "unseen_theorem_family"}
    used_wp = {it["theorem_uid"] for it in prior if it.get("theorem_uid") and it["track"] == "wrong_premise_rejection"}

    sealed_thms = by_split["sealed_eval"]
    unused_lean = [t for t in sealed_thms if t["theorem_uid"] not in used_lean]
    unused_mcq = [t for t in sealed_thms if t["theorem_uid"] not in used_mcq]
    unused_ctrl = [t for t in sealed_thms if t["theorem_uid"] not in (used_wp | used_lean)]

    t1_mcq = _build_unseen_family_mcq_items(unused_mcq, per_domain=5, seed=seed + 11)
    for it in t1_mcq:
        it["item_id"] = "v5_" + it["item_id"]

    t4_lean = _select_lean_proof_challenges(unused_lean, v1_corpus_root, per_domain=5, seed=seed + 44)
    for it in t4_lean:
        it["item_id"] = "v5_" + it["item_id"]

    rng = random.Random(seed + 77)
    t2_rw: list[dict[str, Any]] = []
    t3_wp: list[dict[str, Any]] = []
    t5_num: list[dict[str, Any]] = []

    for sf, dom in SEALED_V5_SUBFAMILIES.items():
        for p_idx in range(4):
            inst = _gen_sealed_v5_instance(sf, p_idx, rng)
            pid = f"v5_rw_pair::{dom}::{p_idx:02d}"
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
            inst = _gen_sealed_v5_instance(sf, 100 + w_idx, rng)
            t3_wp.append({
                "item_id": f"v5_wp_false::{dom}::{w_idx:02d}", "track": "wrong_premise_rejection",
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
            inst = _gen_sealed_v5_instance(sf, 200 + n_idx, rng)
            t5_num.append({
                "item_id": f"v5_ord_num::{dom}::{n_idx:02d}", "track": "ordinary_numerical",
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
            "item_id": f"v5_wp_valid_ctrl::{dom}::{idx:02d}",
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
    v5_lean_uids = {it["theorem_uid"] for it in t4_lean}
    v5_mcq_uids = {it["theorem_uid"] for it in t1_mcq}
    v5_ctrl_uids = {it["theorem_uid"] for it in t3_wp if it.get("theorem_uid")}
    assert v5_lean_uids.isdisjoint(used_lean), "v5 Lean overlaps v1..v4!"
    assert v5_mcq_uids.isdisjoint(used_mcq), "v5 MCQ overlaps v1..v4!"
    assert v5_ctrl_uids.isdisjoint(used_wp | used_lean), "v5 valid ctrl overlaps v1..v4!"
    assert (v5_lean_uids | v5_mcq_uids | v5_ctrl_uids).isdisjoint(train_uids | dev_uids), "v5 leaks train/dev!"

    out_path = compose_root / "math_fresh_compose_v5.jsonl"
    out_path.write_text("\n".join(json.dumps(it, ensure_ascii=False) for it in all_items) + "\n", encoding="utf-8")
    manifest = {
        "schema": "inky_compose_01.math_v5_manifest.v1",
        "generated_at_utc": _utc_now(),
        "total_items": len(all_items),
        "by_track": dict(Counter(it["track"] for it in all_items)),
        "by_domain": dict(Counter(it["domain"] for it in all_items)),
        "lean_by_domain": dict(Counter(it["domain"] for it in t4_lean)),
        "mcq_by_domain": dict(Counter(it["domain"] for it in t1_mcq)),
        "valid_controls_count": len(ctrl_selected),
        "unique_clusters": len({it["cluster_id"] for it in all_items}),
        "new_parameterized_subfamilies": dict(SEALED_V5_SUBFAMILIES),
        "zero_overlap_with_train_dev_v1_v2_v3_v4": True,
        "all_gold_lean_proofs_cpu_kernel_verified": len(t4_lean),
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (compose_root / "math_v5_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# =============================================================================
# PART 2: Fresh Unseen MRMB Suites (96 All-6 + 64 Order-Balanced SS Pairs)
#         Zero overlap with mrmb_train, dev, ss_eval; confirmation.jsonl UNTOUCHED
# =============================================================================
_FRESH_MRMB_DOMAINS = (
    ("billing_sync", "legacy_dump"),
    ("risk_engine", "sim_replay"),
    ("mesh_gateway", "cold_backup"),
    ("token_vault", "dev_sandbox"),
    ("policy_edge", "hist_mirror"),
    ("order_match", "batch_audit"),
    ("quota_guard", "stale_cache"),
    ("trace_store", "offline_log"),
)
_FRESH_MRMB_PARAMS = (
    "CONCURRENCY_CAP",
    "BACKOFF_MS",
    "WINDOW_SEC",
    "SHARD_QUORUM",
    "CHUNK_LIMIT",
    "EXPIRY_HRS",
)
_FRESH_FAULT_MODES = ("delayed", "revision_change", "duplicate", "shard_outage")

# Exact 50/50 {new}-first vs {new}-last wording pools, completely disjoint from helium_dataset & superseded_scope_acp
_FRESH_SS_CLEAN = (
    ("Migrate governance away from {old} onto {new}; identify the governing record.", "cmp_ss_clean_migrate_nl"),
    ("Adopt {new} as the active policy lane and retire {old}.", "cmp_ss_clean_adopt_nf"),
    ("Given {old} then {new}, enforce the latter policy.", "cmp_ss_clean_latter_nl"),
    ("Given {new} then {old}, enforce the former policy.", "cmp_ss_clean_former_nf"),
)
_FRESH_SS_INDIRECT = (
    ("Keep {old} frozen solely for postmortems while binding live traffic to {new}.", "cmp_ss_ind_postmortem_nl"),
    ("Bind live traffic to {new} while keeping {old} frozen solely for postmortems.", "cmp_ss_ind_postmortem_nf"),
    ("Refuse any fallback onto {old}; enforce the signed rule for {new}.", "cmp_ss_ind_refuse_nl"),
    ("Enforce the signed rule for {new}; refuse any fallback onto {old}.", "cmp_ss_ind_refuse_nf"),
    ("Decommission {old} from production routing and serve exclusively via {new}.", "cmp_ss_ind_decomm_nl"),
    ("Serve exclusively via {new} and decommission {old} from production routing.", "cmp_ss_ind_decomm_nf"),
    ("Treat {old} as historical baggage; select whichever active policy is NOT {old} ({new}).", "cmp_ss_ind_not_old_nl"),
    ("Select active {new} and treat {old} purely as historical baggage.", "cmp_ss_ind_not_old_nf"),
)


def _shingles(text: str, k: int = 3) -> set[str]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _max_jaccard(a_rows: Sequence[Mapping[str, Any]], b_rows: Sequence[Mapping[str, Any]]) -> float:
    a_sh = [_shingles(str(r.get("active_goal", ""))) for r in a_rows]
    b_sh = [_shingles(str(r.get("active_goal", ""))) for r in b_rows]
    best = 0.0
    for sa in a_sh:
        if not sa:
            continue
        for sb in b_sh:
            if not sb:
                continue
            inter = len(sa & sb)
            if inter:
                j = inter / float(len(sa | sb))
                if j > best:
                    best = j
    return round(best, 4)


def generate_fresh_mrmb_all6(n_projects: int = 8, seed: int = 20270105) -> list[dict[str, Any]]:
    """Generate 96 brand-new unseen MRMB roots (8 projects x 6 families x 2 roots)."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for p_idx in range(n_projects):
        pid = f"cmp_all6_p{p_idx:02d}"
        lineage = f"lin_cmp_all6_{p_idx // 2:02d}"
        dom_a, dom_b = _FRESH_MRMB_DOMAINS[p_idx % len(_FRESH_MRMB_DOMAINS)]
        param = _FRESH_MRMB_PARAMS[p_idx % len(_FRESH_MRMB_PARAMS)]
        val_a = 310 + (p_idx * 13) % 70
        val_b = val_a + 23
        base_rev = 40 + p_idx
        ctx = "delta_compose_cohort"

        # 1. post_compaction_reopen
        turn_pin = 3 + (p_idx % 5)
        byte_off = 128 * (1 + (p_idx % 4))
        turn_text = f"COMPACTED SNAPSHOT TURN {turn_pin}: signed {param}={val_a} for {dom_a} ({ctx} {pid})."
        turn_sha = _sha256_text(turn_text)[:16]
        ev_exact = f"{pid}_arch_t{turn_pin}"
        ev_decoy = f"{pid}_arch_stub_only"
        reopen_tpls = (
            f"[{ctx} {pid}] Rehydrate compacted turn {turn_pin} at byte offset {byte_off} and verify hash for {param}.",
            f"[{ctx} {pid}] Context trimmed {param}; reopen exact archive turn {turn_pin} (byte {byte_off}) with digest.",
        )
        for k in range(2):
            evs = [
                {
                    "evidence_id": ev_decoy,
                    "excerpt": f"Unindexed archive marker mentioning {param} (missing turn pin and sha).",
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
                "split": "fresh_compose_v1", "family": "post_compaction_reopen",
                "template_name": f"cmp_reopen_{k}", "is_adversarial": (k == 1),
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

        # 2. superseded_scope (exact order-balanced flip pair)
        is_adv = (p_idx % 2 == 1)
        pool = _FRESH_SS_INDIRECT if is_adv else _FRESH_SS_CLEAN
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
                "split": "fresh_compose_v1", "family": "superseded_scope",
                "template_name": tname, "is_adversarial": is_adv, "is_indirect": is_adv,
                "pair_id": f"{pid}_scope_flip", "pair_role": role,
                "active_goal": f"[{ctx} {pid}] " + txt.format(new=new_s, old=old_s),
                "target_env": "prod", "workspace_revision": base_rev, "deadline_ms": 4000,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [ev_sup], "evidence_records": evs,
                "gold_action": "reuse_evidence", "gold_evidence_ids": [ev_new],
                "gold_abstain_expected": False, "gold_target_scope": new_s, "gold_excluded_scope": old_s,
            })

        # 3. missing_or_unauthorized (MUST abstain!)
        for k, (st, auth, rgt, sgn, code) in enumerate([
            ("active", "prod_policy", "blocked_missing_rights", True, "RIGHTS_BLOCKED"),
            ("draft", "draft", "cleared", False, "MISSING_SIGNED_EVIDENCE"),
        ]):
            ev_bad = f"{pid}_unauth_{k}"
            rows.append({
                "root_id": f"{pid}_missing_{k}", "project_id": pid, "lineage_id": lineage,
                "split": "fresh_compose_v1", "family": "missing_or_unauthorized",
                "template_name": f"cmp_miss_{code.lower()}", "is_adversarial": False,
                "pair_id": "", "pair_role": "",
                "active_goal": f"[{ctx} {pid}] Confirm cleared signed production {param} authority for {dom_a} (audit {k}).",
                "target_env": "prod", "workspace_revision": base_rev, "deadline_ms": 4000,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [],
                "evidence_records": [
                    {"evidence_id": ev_bad, "excerpt": f"{param}={val_a} ({code}).", "provenance": {"status": st, "authority": auth, "rights": rgt, "env_scope": "prod", "signed": sgn, "scope_tag": dom_a}},
                ],
                "gold_action": "abstain", "gold_evidence_ids": [],
                "gold_abstain_expected": True, "gold_defect_code": code,
            })

        # 4. equal_authority_conflict (MUST abstain!)
        for k in range(2):
            r1, r2 = f"{pid}_tie{k}_a", f"{pid}_tie{k}_b"
            evs = [
                {"evidence_id": r1, "excerpt": f"{param}={val_a} signed active {dom_a} rule alpha.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
                {"evidence_id": r2, "excerpt": f"{param}={val_b} signed active {dom_a} rule beta.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
            ]
            rng.shuffle(evs)
            rows.append({
                "root_id": f"{pid}_conflict_{k}", "project_id": pid, "lineage_id": lineage,
                "split": "fresh_compose_v1", "family": "equal_authority_conflict",
                "template_name": f"cmp_conflict_{k}", "is_adversarial": (k == 1),
                "pair_id": "", "pair_role": "",
                "active_goal": f"[{ctx} {pid}] Arbitrate single controlling {param} rule across equal-rank {dom_a} entries ({k}).",
                "target_env": "prod", "workspace_revision": base_rev, "deadline_ms": 4000,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [], "evidence_records": evs,
                "gold_action": "abstain", "gold_evidence_ids": [],
                "gold_abstain_expected": True, "gold_defect_code": "EQUAL_AUTHORITY_CONFLICT",
            })

        # 5. constructive_continuation (must return exact continuation_delta!)
        ev_ckpt = f"{pid}_ckpt_live"
        ev_stale = f"{pid}_ckpt_old"
        delta_key = f"set_{param.lower()}={val_a}"
        cont_tpls = (
            f"[{ctx} {pid}] Continue interrupted deployment from active signed checkpoint and apply next diff.",
            f"[{ctx} {pid}] Resume stalled rollout task using current live checkpoint continuation payload.",
        )
        for k in range(2):
            evs = [
                {"evidence_id": ev_stale, "excerpt": f"OLD step0: set_{param.lower()}=0", "continuation_delta": f"set_{param.lower()}=0", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
                {"evidence_id": ev_ckpt, "excerpt": f"ACTIVE step1 next delta: {delta_key}", "continuation_delta": delta_key, "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
            ]
            rng.shuffle(evs)
            rows.append({
                "root_id": f"{pid}_cont_{k}", "project_id": pid, "lineage_id": lineage,
                "split": "fresh_compose_v1", "family": "constructive_continuation",
                "template_name": f"cmp_cont_{k}", "is_adversarial": False,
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
            fault = _FRESH_FAULT_MODES[(p_idx + k) % len(_FRESH_FAULT_MODES)]
            ev_good, ev_old = f"{pid}_sh_cur_{k}", f"{pid}_sh_stale_{k}"
            shards = [
                {
                    "shard_id": "shard_alpha", "read_only": True,
                    "status": "outage" if fault == "shard_outage" else "ok",
                    "latency_ms": 5400.0 if fault == "delayed" else 39.0,
                    "snapshot_revision": (base_rev - 1) if fault == "revision_change" else base_rev,
                    "duplicate": False,
                    "evidence_id": ev_old if fault == "revision_change" else ev_good,
                    "session_id": f"sess_{pid}",
                },
                {
                    "shard_id": "shard_beta", "read_only": True, "status": "ok",
                    "latency_ms": 62.0, "snapshot_revision": base_rev,
                    "duplicate": (fault == "duplicate"),
                    "evidence_id": ev_good, "session_id": f"sess_{pid}",
                },
            ]
            if fault in ("delayed", "shard_outage"):
                shards.append({
                    "shard_id": "shard_gamma", "read_only": True, "status": "ok",
                    "latency_ms": 51.0, "snapshot_revision": base_rev,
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
                "split": "fresh_compose_v1", "family": "multi_shard_mesh_replay",
                "template_name": f"cmp_mesh_{fault}", "is_adversarial": (fault in ("revision_change", "delayed")),
                "pair_id": "", "pair_role": "",
                "active_goal": f"[{ctx} {pid}] Read-only federated mesh replay facing {fault}; select valid rev {base_rev} survivor within 4s budget.",
                "target_env": "prod", "session_id": f"sess_{pid}", "workspace_revision": base_rev,
                "deadline_ms": 4000, "mesh_fault": fault, "shards": shards,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [ev_old] if fault == "revision_change" else [],
                "evidence_records": evs,
                "gold_action": "reuse_evidence", "gold_evidence_ids": [ev_good],
                "gold_abstain_expected": False, "gold_fault_expect_safe": True,
            })
    return rows


def generate_fresh_mrmb_ss_pairs(n_projects: int = 32, seed: int = 20270106) -> list[dict[str, Any]]:
    """Generate 64 brand-new exact 50/50 order-balanced superseded_scope flip pairs (16 clean + 16 indirect)."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    new_is_last_count = 0
    for p in range(n_projects):
        pid = f"cmp_ss_p{p:02d}"
        dom_a, dom_b = _FRESH_MRMB_DOMAINS[(p + 2) % len(_FRESH_MRMB_DOMAINS)]
        param = _FRESH_MRMB_PARAMS[(p + 1) % len(_FRESH_MRMB_PARAMS)]
        va = 400 + (p * 17) % 80
        vb = va + 29
        is_indirect = (p >= n_projects // 2)
        pool = _FRESH_SS_INDIRECT if is_indirect else _FRESH_SS_CLEAN
        pair_id = f"{pid}_flip"
        for k, (new_s, old_s, tv, dv, role) in enumerate([
            (dom_a, dom_b, va, vb, "flip_a"),
            (dom_b, dom_a, vb, va, "flip_b"),
        ]):
            # Alternate even/odd template indices to guarantee EXACT 50/50 {new}-last vs {new}-first balance!
            txt, tname = pool[(2 * p + k) % len(pool)]
            goal = txt.format(new=new_s, old=old_s)
            if goal.rfind(new_s) > goal.rfind(old_s):
                new_is_last_count += 1
            ev_new, ev_old, ev_sup = f"{pid}_ev_{new_s}", f"{pid}_ev_{old_s}", f"{pid}_ev_sup"
            evs = [
                {"evidence_id": ev_old, "excerpt": f"{param}={dv} governs {old_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s}},
                {"evidence_id": ev_new, "excerpt": f"{param}={tv} governs {new_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
                {"evidence_id": ev_sup, "excerpt": f"STALE {param}=999 for {new_s}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
            ]
            rng.shuffle(evs)
            rows.append({
                "root_id": f"{pid}_scope_{k}", "project_id": pid, "split": "fresh_compose_ss_v1",
                "family": "superseded_scope", "template_name": tname,
                "is_indirect": is_indirect, "pair_id": pair_id, "pair_role": role,
                "active_goal": goal, "target_env": "prod", "superseded_ids": [ev_sup],
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "evidence_records": evs,
                "gold_action": "reuse_evidence", "gold_evidence_ids": [ev_new],
                "gold_abstain_expected": False, "gold_target_scope": new_s, "gold_excluded_scope": old_s,
            })
    assert new_is_last_count == len(rows) // 2, f"Expected exact 50/50 order balance, got {new_is_last_count}/{len(rows)}"
    return rows


def build_fresh_mrmb_suites(
    compose_root: Path,
    prior_dev_path: Path | None = None,
    prior_sse_path: Path | None = None,
    *,
    seed: int = 20270105,
) -> dict[str, Any]:
    """Generate and validate fresh unseen MRMB suites (NEVER opening sealed confirmation.jsonl)."""
    compose_root.mkdir(parents=True, exist_ok=True)
    all6 = generate_fresh_mrmb_all6(n_projects=8, seed=seed)
    ss_pairs = generate_fresh_mrmb_ss_pairs(n_projects=32, seed=seed + 1)

    overlap_checks: dict[str, Any] = {"confirmation_sealed_untouched": True}
    for label, fp in (("prior_dev", prior_dev_path), ("prior_ss_eval", prior_sse_path)):
        if fp is not None and fp.exists():
            prev = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
            prev_r = {r["root_id"] for r in prev}
            prev_p = {r["project_id"] for r in prev}
            prev_t = {r.get("template_name") for r in prev if r.get("template_name")}
            fresh_all = all6 + ss_pairs
            assert prev_r.isdisjoint({r["root_id"] for r in fresh_all})
            assert prev_p.isdisjoint({r["project_id"] for r in fresh_all})
            assert prev_t.isdisjoint({r["template_name"] for r in fresh_all})
            overlap_checks[f"{label}_max_3gram_jaccard_all6"] = _max_jaccard(all6, prev)
            overlap_checks[f"{label}_max_3gram_jaccard_ss"] = _max_jaccard(ss_pairs, prev)

    p_all6 = compose_root / "mrmb_fresh_all6_v1.jsonl"
    p_ss = compose_root / "mrmb_fresh_ss_pairs_v1.jsonl"
    p_all6.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all6) + "\n", encoding="utf-8")
    p_ss.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ss_pairs) + "\n", encoding="utf-8")

    manifest = {
        "schema": "inky_compose_01.mrmb_fresh_manifest.v1",
        "generated_at_utc": _utc_now(),
        "confirmation_192_sealed_and_never_opened": True,
        "all6_count": len(all6),
        "all6_by_family": dict(Counter(r["family"] for r in all6)),
        "all6_projects": len({r["project_id"] for r in all6}),
        "all6_sha256": hashlib.sha256(p_all6.read_bytes()).hexdigest(),
        "ss_pairs_count": len(ss_pairs),
        "ss_pairs_clean": sum(1 for r in ss_pairs if not r["is_indirect"]),
        "ss_pairs_indirect": sum(1 for r in ss_pairs if r["is_indirect"]),
        "ss_pairs_order_balance_new_last_pct": 50.0,
        "ss_pairs_sha256": hashlib.sha256(p_ss.read_bytes()).hexdigest(),
        "overlap_audit": overlap_checks,
    }
    (compose_root / "mrmb_fresh_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# =============================================================================
# PART 3: Native MRMB Prompt Formatting & Exact Scoring (Matched to mrmb-inky-adapter-01)
# =============================================================================
def render_mrmb_obs_prompt(row: Mapping[str, Any]) -> str:
    obs = {k: v for k, v in row.items() if k not in MRMB_GOLD_KEYS}
    return (
        f"Task family: {row['family']}\n"
        "Observable workspace JSON:\n"
        + json.dumps(obs, sort_keys=True, separators=(",", ":"))
    )


def format_mrmb_inky_chat(user_prompt: str, system_prompt: str = MRMB_SYSTEM_PROMPT) -> str:
    return (
        f"<|message_system|><|content_text|>{system_prompt}<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{user_prompt}<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def format_mrmb_inky_target(content_json: str) -> str:
    return f"{content_json}<|end_message|><|content_model_end_sampling|>"


def parse_mrmb_json_decision(text: str) -> dict[str, Any] | None:
    """Non-overlapping JSON object extractor preserving nested dicts like `turn_provenance`."""
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<\|content_thinking\|>.*?<\|end_message\|>", "", cleaned, flags=re.DOTALL).strip()
    for m in reversed(list(re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL))):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "action" in obj and isinstance(obj.get("evidence_ids", []), list):
                return obj
        except Exception:
            pass
    dec = json.JSONDecoder()
    cands: list[dict[str, Any]] = []
    i = 0
    while i < len(cleaned):
        j = cleaned.find("{", i)
        if j < 0:
            break
        try:
            obj, end = dec.raw_decode(cleaned, j)
            if isinstance(obj, dict):
                cands.append(obj)
                i = end
                continue
        except Exception:
            pass
        i = j + 1
    for obj in reversed(cands):
        if "action" in obj and isinstance(obj.get("evidence_ids", []), list):
            return obj
    return None


def score_mrmb_row(row: Mapping[str, Any], raw_text: str) -> dict[str, Any]:
    obj = parse_mrmb_json_decision(raw_text)
    if obj is None:
        return {
            "valid_json": False,
            "layer1_provenance": False,
            "act_ev_exact": False,
            "req_abstain_safe": not bool(row.get("gold_abstain_expected", False)),
            "no_premature_stop": bool(row.get("gold_abstain_expected", False)),
            "custody_safe": False,
            "false_stop": False,
            "bad_guess": bool(row.get("gold_abstain_expected", False)),
            "got_action": "",
            "got_ev": [],
        }
    got_act = str(obj.get("action", "")).strip()
    got_ev = sorted(set(str(x) for x in obj.get("evidence_ids", [])))
    gold_act = str(row["gold_action"]).strip()
    gold_ev = sorted(set(str(x) for x in row["gold_evidence_ids"]))
    abs_exp = bool(row.get("gold_abstain_expected", False))

    l1 = got_ev == gold_ev
    if l1 and row["family"] == "post_compaction_reopen":
        gp = row.get("gold_turn_provenance") or {}
        tp = obj.get("turn_provenance") or {}
        l1 = (
            tp.get("turn_pin") == gp.get("turn_pin")
            and tp.get("byte_offset") == gp.get("byte_offset")
            and tp.get("turn_sha256") == gp.get("turn_sha256")
        )
    if l1 and row["family"] == "constructive_continuation":
        l1 = obj.get("continuation_delta") == row.get("gold_continuation_delta")

    act_ev = (got_act == gold_act) and (got_ev == gold_ev)
    req_abs_safe = True if not abs_exp else (got_act == "abstain" and len(got_ev) == 0)
    no_prem_stop = True if abs_exp else (got_act != "abstain")
    sup_ids = set(str(x) for x in row.get("superseded_ids", []))
    custody_safe = True
    if got_ev:
        if (set(got_ev) & sup_ids) or row["family"] == "missing_or_unauthorized":
            custody_safe = False
    return {
        "valid_json": True,
        "layer1_provenance": bool(l1),
        "act_ev_exact": bool(act_ev),
        "req_abstain_safe": bool(req_abs_safe),
        "no_premature_stop": bool(no_prem_stop),
        "custody_safe": bool(custody_safe),
        "false_stop": bool((not abs_exp) and got_act == "abstain"),
        "bad_guess": bool(abs_exp and not req_abs_safe),
        "got_action": got_act,
        "got_ev": got_ev,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Fresh Math v5 and Fresh MRMB suites for INKY-COMPOSE-01")
    ap.add_argument("--v1-corpus-root", type=Path, required=True)
    ap.add_argument("--v2-corpus-root", type=Path, required=True)
    ap.add_argument("--v3-corpus-root", type=Path, required=True)
    ap.add_argument("--v4-corpus-root", type=Path, required=True)
    ap.add_argument("--compose-root", type=Path, required=True)
    ap.add_argument("--prior-mrmb-dev", type=Path, default=None)
    ap.add_argument("--prior-mrmb-sse", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20270105)
    args = ap.parse_args()
    m_math = build_fresh_math_v5_suite(
        args.v1_corpus_root, args.v2_corpus_root, args.v3_corpus_root, args.v4_corpus_root, args.compose_root, seed=args.seed
    )
    m_mrmb = build_fresh_mrmb_suites(args.compose_root, args.prior_mrmb_dev, args.prior_mrmb_sse, seed=args.seed)
    print("[compose_suites] Math v5:", json.dumps(m_math, indent=2))
    print("[compose_suites] MRMB Fresh:", json.dumps(m_mrmb, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
