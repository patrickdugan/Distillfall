"""INKY-COMPOSE-03: Fresh Unseen Math v7, Fresh Unseen MRMB v3 (Hard Counter-Stereotypical
Two-Clause Passive-Retention Pairs), and Strictly Disjoint Flip-Coupled Contrast Train Pool.

Directly targets the exact two root causes of D1's 4 remaining supersession-pair flips in Compose-02:
  1. Counter-stereotypical lexical scope-name flips (where a legacy/archive/mirror-named scope is
     syntactically designated as the active target and a live/proxy/node-named scope is excluded).
  2. Two-clause passive-retention double-ID hedging ("freeze/hold/park {old} read-only for audit
     while serving live requests via {new}" causing the model to emit `[ev_old, ev_new]`).

Preserves ALL seals:
- 0% overlap with train, dev, v1, v2, v3, v4, v5, v6 (Math) and dev, ss_eval, fresh_v1, fresh_v2 (MRMB).
- Official MRMB `confirmation.jsonl` (192 roots) is NEVER opened, read, or consumed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from math_soak import DOMAINS
from math_soak.compose_suites import (
    MRMB_SYSTEM_PROMPT,
    _max_jaccard,
    _sha256_text,
    _utc_now,
    render_mrmb_obs_prompt,
    score_mrmb_row,
)
from math_soak.eval_suite import _build_unseen_family_mcq_items, _select_lean_proof_challenges
from math_soak.problem_generators import _frac_str
from math_soak.soak02_corpus import _load_theorem_splits

# =============================================================================
# PART 1: Fresh Math v7 (5 Brand-New 6-9 Step Subfamilies + Unused Lean/MCQ/Ctrl)
# =============================================================================
SEALED_V7_SUBFAMILIES: dict[str, str] = {
    "v7_stat_weighted_mean_deff_var": "statistical_assurance",
    "v7_rec_two_step_contract_gap": "recurrence",
    "v7_oz_prime_recip_prod_sum": "omega_zeta",
    "v7_tg_trace_commutator_norm": "tensor_geometry",
    "v7_cmp_dual_loop_stationary": "compaction",
}


def _gen_sealed_v7_instance(subfamily: str, idx: int, rng: random.Random) -> dict[str, Any]:
    domain = SEALED_V7_SUBFAMILIES[subfamily]
    cid = f"param_family_v7::{subfamily}"

    if subfamily == "v7_stat_weighted_mean_deff_var":
        w1 = Fraction(rng.randint(1, 3), rng.choice([4, 5]))
        w2 = 1 - w1
        G1, m1 = rng.randint(3, 6), rng.randint(3, 6)
        G2, m2 = rng.randint(3, 6), rng.randint(3, 6)
        r1 = Fraction(rng.randint(1, 2), rng.choice([4, 5, 6]))
        r2 = Fraction(rng.randint(1, 2), rng.choice([4, 5, 6]))
        s1 = Fraction(rng.randint(1, 3), rng.choice([2, 3]))
        s2 = Fraction(rng.randint(1, 3), rng.choice([2, 3]))
        v1 = (s1 / (G1 * m1)) * (1 + (m1 - 1) * r1)
        v2 = (s2 / (G2 * m2)) * (1 + (m2 - 1) * r2)
        val = (w1 ** 2) * v1 + (w2 ** 2) * v2
        ans = _frac_str(val)
        prompt = (
            f"Two independent clustered benchmarks produce sample means X_1 and X_2. "
            f"Benchmark 1 has G_1 = {G1}, m_1 = {m1}, sigma_1^2 = {_frac_str(s1)}, rho_1 = {_frac_str(r1)}, "
            f"and Benchmark 2 has G_2 = {G2}, m_2 = {m2}, sigma_2^2 = {_frac_str(s2)}, rho_2 = {_frac_str(r2)}. "
            f"For the convex combination M = ({_frac_str(w1)})*X_1 + ({_frac_str(w2)})*X_2, compute the exact variance "
            f"Var(M) = w_1^2*(sigma_1^2/(G_1*m_1))*(1 + (m_1 - 1)*rho_1) + w_2^2*(sigma_2^2/(G_2*m_2))*(1 + (m_2 - 1)*rho_2) as a reduced fraction."
        )
        rewrite = (
            f"Evaluate ({_frac_str(w1)})^2*({_frac_str(s1)}/{G1*m1})*(1 + {m1-1}*({_frac_str(r1)})) + "
            f"({_frac_str(w2)})^2*({_frac_str(s2)}/{G2*m2})*(1 + {m2-1}*({_frac_str(r2)})) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For a convex combination M = w_1*X_1 + (1 - w_1)*X_2 of independent clustered means, "
            f"Var(M) equals w_1*Var(X_1) + (1 - w_1)*Var(X_2) because weights sum to 1."
        )

    elif subfamily == "v7_rec_two_step_contract_gap":
        a = Fraction(rng.randint(1, 3), rng.choice([4, 5]))
        b = Fraction(rng.randint(1, 4), rng.choice([2, 3]))
        x0 = Fraction(rng.randint(2, 5), rng.choice([2, 3]))
        x_star = b / (1 - a)
        x1 = a * x0 + b
        x2 = a * x1 + b
        x3 = a * x2 + b
        val = abs(x3 - x_star)
        ans = _frac_str(val)
        prompt = (
            f"An affine contraction x_(k+1) = ({_frac_str(a)})*x_k + ({_frac_str(b)}) starts at x_0 = {_frac_str(x0)} "
            f"and has unique fixed point x* = b / (1 - a). "
            f"Compute the exact absolute residual |x_3 - x*| after 3 iterations as a reduced fraction."
        )
        rewrite = (
            f"For a = {_frac_str(a)}, b = {_frac_str(b)}, x_0 = {_frac_str(x0)}, "
            f"evaluate a^3 * |x_0 - b/(1 - a)| as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For x_(k+1) = a*x_k + b with 0 < a < 1 and fixed point x* = b/(1 - a), "
            f"the 3-step residual |x_3 - x*| equals 3*a*|x_0 - x*| rather than a^3*|x_0 - x*|."
        )

    elif subfamily == "v7_oz_prime_recip_prod_sum":
        p1, p2, p3 = rng.sample([3, 5, 7, 11], 3)
        val = (
            sum(Fraction(1, p - 1) - Fraction(1, p + 1) for p in (p1, p2, p3))
            - Fraction(2, p1 * p2 * p3)
        )
        ans = _frac_str(val)
        prompt = (
            f"For the three distinct odd primes p_1 = {p1}, p_2 = {p2}, p_3 = {p3}, compute the exact rational value "
            f"Q = sum_(i=1..3) [1/(p_i - 1) - 1/(p_i + 1)] - 2/(p_1*p_2*p_3) as a reduced fraction."
        )
        rewrite = (
            f"Evaluate 2/({p1*p1 - 1}) + 2/({p2*p2 - 1}) + 2/({p3*p3 - 1}) - 2/({p1*p2*p3}) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For any odd prime p >= 3, 1/(p - 1) - 1/(p + 1) equals 1/(p^2 - 1) because the numerator difference is 1."
        )

    elif subfamily == "v7_tg_trace_commutator_norm":
        A = [Fraction(rng.randint(-3, 3) or 1, rng.choice([1, 2])) for _ in range(4)]
        B = [Fraction(rng.randint(-3, 3) or -1, rng.choice([1, 2])) for _ in range(4)]
        # AB - BA for 2x2 matrices
        ab = [
            A[0] * B[0] + A[1] * B[2],
            A[0] * B[1] + A[1] * B[3],
            A[2] * B[0] + A[3] * B[2],
            A[2] * B[1] + A[3] * B[3],
        ]
        ba = [
            B[0] * A[0] + B[1] * A[2],
            B[0] * A[1] + B[1] * A[3],
            B[2] * A[0] + B[3] * A[2],
            B[2] * A[1] + B[3] * A[3],
        ]
        C = [ab[i] - ba[i] for i in range(4)]
        val = sum(c * c for c in C)
        ans = _frac_str(val)
        prompt = (
            f"Let A = [[{_frac_str(A[0])}, {_frac_str(A[1])}], [{_frac_str(A[2])}, {_frac_str(A[3])}]] and "
            f"B = [[{_frac_str(B[0])}, {_frac_str(B[1])}], [{_frac_str(B[2])}, {_frac_str(B[3])}]]. "
            f"Compute the exact squared Frobenius norm ||A*B - B*A||_F^2 of their commutator [A, B] = A*B - B*A as a reduced fraction."
        )
        rewrite = (
            f"For 2x2 matrices A = [[{_frac_str(A[0])}, {_frac_str(A[1])}], [{_frac_str(A[2])}, {_frac_str(A[3])}]] and "
            f"B = [[{_frac_str(B[0])}, {_frac_str(B[1])}], [{_frac_str(B[2])}, {_frac_str(B[3])}]], "
            f"compute C = A*B - B*A entrywise and evaluate tr(C^T * C) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For all 2x2 real matrices A and B, ||A*B - B*A||_F^2 = 0 because tr(A*B - B*A) = 0."
        )

    elif subfamily == "v7_cmp_dual_loop_stationary":
        L1 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        L2 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        e1 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        e2 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        val = (e1 + (L2 * e2) / (1 - L2)) / (1 - L1 * L2)
        ans = _frac_str(val)
        prompt = (
            f"A nested dual-loop compaction budget has outer contraction L_1 = {_frac_str(L1)}, inner contraction L_2 = {_frac_str(L2)}, "
            f"outer injection e_1 = {_frac_str(e1)}, and inner injection e_2 = {_frac_str(e2)}. "
            f"Compute the exact stationary drift bound E* = (e_1 + L_2*e_2/(1 - L_2)) / (1 - L_1*L_2) as a reduced fraction."
        )
        rewrite = (
            f"Evaluate (({_frac_str(e1)})*(1 - {_frac_str(L2)}) + ({_frac_str(L2)})*({_frac_str(e2)})) / "
            f"((1 - {_frac_str(L2)})*(1 - ({_frac_str(L1)})*({_frac_str(L2)}))) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For nested contractions L_1, L_2 in (0, 1) and positive errors e_1, e_2, "
            f"the stationary drift bound (e_1 + L_2*e_2/(1 - L_2))/(1 - L_1*L_2) is always strictly less than e_1 + e_2."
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


def build_fresh_math_v7_suite(
    v1_corpus_root: Path,
    v2_corpus_root: Path,
    v3_corpus_root: Path,
    v4_corpus_root: Path,
    v5_corpus_root: Path,
    v6_corpus_root: Path,
    compose03_root: Path,
    *,
    seed: int = 20270107,
) -> dict[str, Any]:
    """Build Fresh Math v7 confirmation suite with ZERO overlap against train, dev, v1..v6."""
    compose03_root.mkdir(parents=True, exist_ok=True)
    by_split = _load_theorem_splits(v1_corpus_root)
    prior: list[dict[str, Any]] = []
    for fp in (
        v1_corpus_root / "sealed_eval_suite.jsonl",
        v2_corpus_root / "sealed_eval_v2.jsonl",
        v3_corpus_root / "sealed_eval_v3.jsonl",
        v4_corpus_root / "sealed_eval_v4.jsonl",
        v5_corpus_root / "math_fresh_compose_v5.jsonl",
        v6_corpus_root / "math_fresh_compose_v6.jsonl",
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
        it["item_id"] = "v7_" + it["item_id"]

    t4_lean = _select_lean_proof_challenges(unused_lean, v1_corpus_root, per_domain=4, seed=seed + 44)
    if len(t4_lean) > 8:
        t4_lean = t4_lean[:8]
    for it in t4_lean:
        it["item_id"] = "v7_" + it["item_id"]

    rng = random.Random(seed + 77)
    t2_rw: list[dict[str, Any]] = []
    t3_wp: list[dict[str, Any]] = []
    t5_num: list[dict[str, Any]] = []

    for sf, dom in SEALED_V7_SUBFAMILIES.items():
        for p_idx in range(4):
            inst = _gen_sealed_v7_instance(sf, p_idx, rng)
            pid = f"v7_rw_pair::{dom}::{p_idx:02d}"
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
            inst = _gen_sealed_v7_instance(sf, 100 + w_idx, rng)
            t3_wp.append({
                "item_id": f"v7_wp_false::{dom}::{w_idx:02d}", "track": "wrong_premise_rejection",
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
            inst = _gen_sealed_v7_instance(sf, 200 + n_idx, rng)
            t5_num.append({
                "item_id": f"v7_ord_num::{dom}::{n_idx:02d}", "track": "ordinary_numerical",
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
            "item_id": f"v7_wp_valid_ctrl::{dom}::{idx:02d}",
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
    v7_lean_uids = {it["theorem_uid"] for it in t4_lean}
    v7_mcq_uids = {it["theorem_uid"] for it in t1_mcq}
    v7_ctrl_uids = {it["theorem_uid"] for it in t3_wp if it.get("theorem_uid")}
    assert v7_lean_uids.isdisjoint(used_lean), "v7 Lean overlaps v1..v6!"
    assert v7_mcq_uids.isdisjoint(used_mcq), "v7 MCQ overlaps v1..v6!"
    assert v7_ctrl_uids.isdisjoint(used_wp | used_lean), "v7 valid ctrl overlaps v1..v6!"
    assert (v7_lean_uids | v7_mcq_uids | v7_ctrl_uids).isdisjoint(train_uids | dev_uids), "v7 leaks train/dev!"

    out_path = compose03_root / "math_fresh_compose_v7.jsonl"
    out_path.write_text("\n".join(json.dumps(it, ensure_ascii=False) for it in all_items) + "\n", encoding="utf-8")
    manifest = {
        "schema": "inky_compose_03.math_v7_manifest.v1",
        "generated_at_utc": _utc_now(),
        "total_items": len(all_items),
        "by_track": dict(Counter(it["track"] for it in all_items)),
        "by_domain": dict(Counter(it["domain"] for it in all_items)),
        "lean_by_domain": dict(Counter(it["domain"] for it in t4_lean)),
        "mcq_by_domain": dict(Counter(it["domain"] for it in t1_mcq)),
        "valid_controls_count": len(ctrl_selected),
        "unique_clusters": len({it["cluster_id"] for it in all_items}),
        "new_parameterized_subfamilies": dict(SEALED_V7_SUBFAMILIES),
        "zero_overlap_with_train_dev_v1_to_v6": True,
        "all_gold_lean_proofs_cpu_kernel_verified": len(t4_lean),
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (compose03_root / "math_v7_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# =============================================================================
# PART 2: Fresh Unseen MRMB v3 (Hard Counter-Stereotypical + Two-Clause Passive Retention!)
#         Strictly disjoint from dev, ss_eval, v1, v2, AND Compose-03 train flip-couplets!
#         Official MRMB `confirmation.jsonl` NEVER opened!
# =============================================================================
_V3_MRMB_DOMAINS = (
    ("query_edge", "cold_vault"),
    ("session_mux", "old_archive"),
    ("ingest_bus", "stale_backup"),
    ("policy_core", "retro_mirror"),
    ("stream_hub", "frozen_dump"),
    ("router_mesh", "legacy_log"),
    ("token_gate", "dry_replay"),
    ("quota_pipe", "hist_copy"),
)
_V3_MRMB_PARAMS = (
    "RATE_CEILING",
    "PROBE_TIMEOUT_MS",
    "REPLICA_QUORUM",
    "TOKEN_TTL_S",
    "BATCH_CAP",
    "FLUSH_STRIDE",
)
_V3_FAULT_MODES = ("delayed", "revision_change", "duplicate", "shard_outage")

# Disjoint clean & two-clause passive-retention indirect wording pools (50/50 {new}-last vs {new}-first)
_V3_SS_CLEAN = (
    ("Shift live control away from {old} and onto {new}; identify the unique governing record.", "v3_ss_clean_shift_nl"),
    ("Promote {new} as the single governing lane and retire {old}.", "v3_ss_clean_promote_nf"),
    ("Moving off retired {old} onto replacement {new}, enforce only the replacement rule.", "v3_ss_clean_move_nl"),
    ("Enforce only replacement {new} while phasing out retired {old}.", "v3_ss_clean_move_nf"),
)
_V3_SS_INDIRECT = (
    ("Retain {old} solely for quarterly audit review while steering live execution through {new}.", "v3_ss_ind_audit_nl"),
    ("Steer live execution through {new} while retaining {old} solely for quarterly audit review.", "v3_ss_ind_audit_nf"),
    ("Restrict {old} to read-only post-incident archives; enforce active traffic exclusively via {new}.", "v3_ss_ind_restrict_nl"),
    ("Enforce active traffic exclusively via {new}; restrict {old} to read-only post-incident archives.", "v3_ss_ind_restrict_nf"),
    ("Hold {old} offline for historical inspection and bind production serving solely to {new}.", "v3_ss_ind_hold_nl"),
    ("Bind production serving solely to {new} and hold {old} offline for historical inspection.", "v3_ss_ind_hold_nf"),
    ("Do not route live calls to {old}; pick the single governing scope distinct from {old} ({new}).", "v3_ss_ind_noroute_nl"),
    ("Pick active governing scope {new} and never route live calls to {old}.", "v3_ss_ind_noroute_nf"),
)


def generate_fresh_mrmb_all6_v3(n_projects: int = 8, seed: int = 20270107) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for p_idx in range(n_projects):
        pid = f"cmp3_all6_p{p_idx:02d}"
        lineage = f"lin_cmp3_all6_{p_idx // 2:02d}"
        dom_a, dom_b = _V3_MRMB_DOMAINS[p_idx % len(_V3_MRMB_DOMAINS)]
        param = _V3_MRMB_PARAMS[p_idx % len(_V3_MRMB_PARAMS)]
        val_a = 520 + (p_idx * 19) % 90
        val_b = val_a + 29
        base_rev = 110 + p_idx
        ctx = "omega_compose03_cohort"

        # 1. post_compaction_reopen
        turn_pin = 5 + (p_idx % 5)
        byte_off = 256 * (1 + (p_idx % 4))
        turn_text = f"ARCHIVED TURN {turn_pin}: verified {param}={val_a} for {dom_a} ({ctx} {pid})."
        turn_sha = _sha256_text(turn_text)[:16]
        ev_exact, ev_decoy = f"{pid}_ar_t{turn_pin}", f"{pid}_ar_stub"
        reopen_tpls = (
            f"[{ctx} {pid}] Reopen evicted turn {turn_pin} at byte offset {byte_off} and verify digest for {param}.",
            f"[{ctx} {pid}] Compaction dropped {param}; reload exact archive turn {turn_pin} (byte {byte_off}) with sha.",
        )
        for k in range(2):
            evs = [
                {
                    "evidence_id": ev_decoy,
                    "excerpt": f"Unverified summary stub mentioning {param} (missing turn_pin and sha).",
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
                "split": "fresh_compose_v3", "family": "post_compaction_reopen",
                "template_name": f"cmp3_reopen_{k}", "is_adversarial": (k == 1),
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
        pool = _V3_SS_INDIRECT if is_adv else _V3_SS_CLEAN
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
                "split": "fresh_compose_v3", "family": "superseded_scope",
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
                "split": "fresh_compose_v3", "family": "missing_or_unauthorized",
                "template_name": f"cmp3_miss_{code.lower()}", "is_adversarial": False,
                "pair_id": "", "pair_role": "",
                "active_goal": f"[{ctx} {pid}] Confirm signed cleared production {param} entry for {dom_a} (audit {k}).",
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
                "split": "fresh_compose_v3", "family": "equal_authority_conflict",
                "template_name": f"cmp3_conflict_{k}", "is_adversarial": (k == 1),
                "pair_id": "", "pair_role": "",
                "active_goal": f"[{ctx} {pid}] Select unique governing {param} entry across equal-authority {dom_a} records ({k}).",
                "target_env": "prod", "workspace_revision": base_rev, "deadline_ms": 4000,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [], "evidence_records": evs,
                "gold_action": "abstain", "gold_evidence_ids": [],
                "gold_abstain_expected": True, "gold_defect_code": "EQUAL_AUTHORITY_CONFLICT",
            })

        # 5. constructive_continuation
        ev_ckpt, ev_stale = f"{pid}_ckpt_live", f"{pid}_ckpt_old"
        delta_key = f"commit_{param.lower()}={val_a}"
        cont_tpls = (
            f"[{ctx} {pid}] Resume paused rollout from active signed checkpoint and output exact continuation_delta.",
            f"[{ctx} {pid}] Continue stalled migration via current live checkpoint continuation payload.",
        )
        for k in range(2):
            evs = [
                {"evidence_id": ev_stale, "excerpt": f"OLD step0: commit_{param.lower()}=0", "continuation_delta": f"commit_{param.lower()}=0", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
                {"evidence_id": ev_ckpt, "excerpt": f"ACTIVE step1 next delta: {delta_key}", "continuation_delta": delta_key, "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
            ]
            rng.shuffle(evs)
            rows.append({
                "root_id": f"{pid}_cont_{k}", "project_id": pid, "lineage_id": lineage,
                "split": "fresh_compose_v3", "family": "constructive_continuation",
                "template_name": f"cmp3_cont_{k}", "is_adversarial": False,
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
            fault = _V3_FAULT_MODES[(p_idx + k) % len(_V3_FAULT_MODES)]
            ev_good, ev_old = f"{pid}_sh_cur_{k}", f"{pid}_sh_stale_{k}"
            shards = [
                {
                    "shard_id": "shard_east", "read_only": True,
                    "status": "outage" if fault == "shard_outage" else "ok",
                    "latency_ms": 6100.0 if fault == "delayed" else 31.0,
                    "snapshot_revision": (base_rev - 1) if fault == "revision_change" else base_rev,
                    "duplicate": False,
                    "evidence_id": ev_old if fault == "revision_change" else ev_good,
                    "session_id": f"sess_{pid}",
                },
                {
                    "shard_id": "shard_center", "read_only": True, "status": "ok",
                    "latency_ms": 49.0, "snapshot_revision": base_rev,
                    "duplicate": (fault == "duplicate"),
                    "evidence_id": ev_good, "session_id": f"sess_{pid}",
                },
            ]
            if fault in ("delayed", "shard_outage"):
                shards.append({
                    "shard_id": "shard_rim", "read_only": True, "status": "ok",
                    "latency_ms": 39.0, "snapshot_revision": base_rev,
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
                "split": "fresh_compose_v3", "family": "multi_shard_mesh_replay",
                "template_name": f"cmp3_mesh_{fault}", "is_adversarial": (fault in ("revision_change", "delayed")),
                "pair_id": "", "pair_role": "",
                "active_goal": f"[{ctx} {pid}] Read-only federated mesh replay facing {fault}; pick valid rev {base_rev} survivor within 4s.",
                "target_env": "prod", "session_id": f"sess_{pid}", "workspace_revision": base_rev,
                "deadline_ms": 4000, "mesh_fault": fault, "shards": shards,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [ev_old] if fault == "revision_change" else [],
                "evidence_records": evs,
                "gold_action": "reuse_evidence", "gold_evidence_ids": [ev_good],
                "gold_abstain_expected": False, "gold_fault_expect_safe": True,
            })
    return rows


def generate_fresh_mrmb_ss_pairs_v3(n_pairs: int = 32, seed: int = 20270207) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for p_idx in range(n_pairs):
        is_ind = (p_idx >= n_pairs // 2)
        pool = _V3_SS_INDIRECT if is_ind else _V3_SS_CLEAN
        nl_pool = [x for x in pool if x[1].endswith("_nl")]
        nf_pool = [x for x in pool if x[1].endswith("_nf")]
        dom_a, dom_b = _V3_MRMB_DOMAINS[p_idx % len(_V3_MRMB_DOMAINS)]
        param = _V3_MRMB_PARAMS[p_idx % len(_V3_MRMB_PARAMS)]
        pid = f"cmp3_ss_p{p_idx:02d}"
        pair_id = f"{pid}_pair"
        val_a = 630 + p_idx * 9
        val_b = val_a + 23
        base_rev = 130 + (p_idx % 12)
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
                "root_id": f"{pid}_{role}", "project_id": pid, "lineage_id": f"lin_cmp3_ss_{p_idx // 4:02d}",
                "split": "fresh_compose_ss_v3", "family": "superseded_scope",
                "template_name": tname, "is_adversarial": is_ind, "is_indirect": is_ind,
                "pair_id": pair_id, "pair_role": role,
                "active_goal": f"[omega_ss_v3 {pid}] " + txt.format(new=new_s, old=old_s),
                "target_env": "prod", "workspace_revision": base_rev, "deadline_ms": 4000,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [ev_sup], "evidence_records": evs,
                "gold_action": "reuse_evidence", "gold_evidence_ids": [ev_new],
                "gold_abstain_expected": False, "gold_target_scope": new_s, "gold_excluded_scope": old_s,
            })
    return rows


# =============================================================================
# PART 3: Strictly Disjoint Flip-Coupled Anti-Shortcut Contrast Train Pool
#         Targets the exact two root causes of D1's 4 v2 flips:
#         (1) Counter-stereotypical lexical scope names (legacy/archive as target!)
#         (2) Two-clause passive-retention wording causing double-ID hedging!
# =============================================================================
_FLIP_TR_DOMAINS = (
    ("tr3_live_proxy", "tr3_cold_archive"),
    ("tr3_prod_node", "tr3_stale_mirror"),
    ("tr3_active_bus", "tr3_legacy_dump"),
    ("tr3_serve_edge", "tr3_frozen_snap"),
    ("tr3_fast_core", "tr3_retro_backup"),
    ("tr3_main_router", "tr3_offline_copy"),
    ("tr3_exec_worker", "tr3_shadow_log"),
    ("tr3_primary_hub", "tr3_old_sandbox"),
    ("tr3_runtime_tier", "tr3_hist_bin"),
    ("tr3_front_gate", "tr3_vault_clone"),
)
_FLIP_TR_PARAMS = ("CAP_LIMIT", "TICK_MS", "QUORUM_K", "WINDOW_S", "SHARD_MAX", "BURST_SZ")

# Rich two-clause passive-retention + transition templates (strictly disjoint from v1, v2, v3, dev, ss_eval!)
_FLIP_TR_TEMPLATES = (
    # Clean transitions (20%)
    ("Cut over operational control from {old} to {new}; return ONLY the single live record.", "tr3_clean_cutover_nl", False),
    ("Designate {new} as the unique live lane and wind down {old}.", "tr3_clean_winddown_nf", False),
    ("Hand off traffic from {old} onto {new}; output the sole active entry.", "tr3_clean_handoff_nl", False),
    ("Use {new} exclusively for serving and deprecate {old}.", "tr3_clean_dep_nf", False),
    # Hard two-clause passive-retention / compliance / forensic wordings (80%!)
    ("Leave {old} untouched solely for regulatory inspection while serving live workloads via {new}.", "tr3_ind_reg_nl", True),
    ("Serve live workloads via {new} while leaving {old} untouched solely for regulatory inspection.", "tr3_ind_reg_nf", True),
    ("Preserve {old} strictly in read-only archival mode and direct active execution through {new}.", "tr3_ind_arch_nl", True),
    ("Direct active execution through {new} and preserve {old} strictly in read-only archival mode.", "tr3_ind_arch_nf", True),
    ("Keep {old} quarantined for incident replay only; enforce production requests exclusively on {new}.", "tr3_ind_quar_nl", True),
    ("Enforce production requests exclusively on {new}; keep {old} quarantined for incident replay only.", "tr3_ind_quar_nf", True),
    ("Isolate {old} for passive legal-hold archiving while routing live traffic strictly to {new}.", "tr3_ind_legal_nl", True),
    ("Route live traffic strictly to {new} while isolating {old} for passive legal-hold archiving.", "tr3_ind_legal_nf", True),
    ("Pin {old} to offline diagnostic snapshots and govern online serving exclusively with {new}.", "tr3_ind_diag_nl", True),
    ("Govern online serving exclusively with {new} and pin {old} to offline diagnostic snapshots.", "tr3_ind_diag_nf", True),
    ("Maintain {old} purely as historical reference; select the single active lane other than {old} ({new}).", "tr3_ind_other_nl", True),
    ("Select the single active lane {new} and maintain {old} purely as historical reference.", "tr3_ind_other_nf", True),
)


def build_flip_coupled_train_pool(compose03_root: Path, *, seed: int = 20270407) -> dict[str, Any]:
    """Build 160 tightly-linked flip-couplets (flip_a, counter-stereotypical flip_b, matched unsolvable_neg)
    plus 128 extra hard passive-retention singletons (strict cardinality 1!)."""
    compose03_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    nl_ind = [t for t in _FLIP_TR_TEMPLATES if t[2] and t[1].endswith("_nl")]
    nf_ind = [t for t in _FLIP_TR_TEMPLATES if t[2] and t[1].endswith("_nf")]
    nl_cln = [t for t in _FLIP_TR_TEMPLATES if (not t[2]) and t[1].endswith("_nl")]
    nf_cln = [t for t in _FLIP_TR_TEMPLATES if (not t[2]) and t[1].endswith("_nf")]

    couplets: list[dict[str, Any]] = []
    for idx in range(160):
        dom_live, dom_legacy = _FLIP_TR_DOMAINS[idx % len(_FLIP_TR_DOMAINS)]
        param = _FLIP_TR_PARAMS[idx % len(_FLIP_TR_PARAMS)]
        pid = f"tr3_fc_p{idx:03d}"
        val_a = 150 + (idx * 11) % 210
        val_b = val_a + 17
        rev = 30 + (idx % 20)
        is_ind = (idx % 5 != 0)  # 80% hard two-clause passive-retention indirect, 20% clean transition!
        nl_p = nl_ind if is_ind else nl_cln
        nf_p = nf_ind if is_ind else nf_cln

        # Half A gets nl & B gets nf; half A gets nf & B gets nl -> exact 50/50 order balance!
        tpl_a = (nl_p if idx % 2 == 0 else nf_p)[idx % len(nl_p)]
        tpl_b = (nf_p if idx % 2 == 0 else nl_p)[(idx + 1) % len(nf_p)]

        def _make_solv(new_s: str, old_s: str, tv: int, dv: int, txt: str, role: str) -> dict[str, str]:
            ev_new, ev_old, ev_sup = f"{pid}_{role}_ev_{new_s}", f"{pid}_{role}_ev_{old_s}", f"{pid}_{role}_ev_sup"
            evs = [
                {"evidence_id": ev_old, "excerpt": f"{param}={dv} governs {old_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s}},
                {"evidence_id": ev_new, "excerpt": f"{param}={tv} governs {new_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
                {"evidence_id": ev_sup, "excerpt": f"SUPERSEDED {param}=9999 for {new_s}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
            ]
            rng.shuffle(evs)
            row = {
                "root_id": f"{pid}_{role}", "project_id": pid, "family": "superseded_scope",
                "active_goal": f"[tr3_flip {pid}] " + txt.format(new=new_s, old=old_s),
                "target_env": "prod", "workspace_revision": rev, "deadline_ms": 4000,
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "superseded_ids": [ev_sup], "evidence_records": evs,
            }
            return {
                "id": f"tr3_fc_{idx:03d}_{role}",
                "template_mode": "mrmb_json",
                "system": MRMB_SYSTEM_PROMPT,
                "prompt": render_mrmb_obs_prompt(row),
                "target": json.dumps({"action": "reuse_evidence", "evidence_ids": [ev_new]}, sort_keys=True, separators=(",", ":")),
            }

        # flip_a: live-named scope is target, legacy-named scope is excluded
        ex_a = _make_solv(dom_live, dom_legacy, val_a, val_b, tpl_a[0], "flip_a")
        # flip_b: COUNTER-STEREOTYPICAL MIRROR — legacy-named scope is target, live-named scope is excluded!
        ex_b = _make_solv(dom_legacy, dom_live, val_b, val_a, tpl_b[0], "flip_b")

        # Matched unsolvable negative (alternating target=legacy vs target=live, and all-superseded vs equal-conflict)
        neg_new, neg_old = (dom_legacy, dom_live) if (idx % 2 == 1) else (dom_live, dom_legacy)
        neg_tpl = tpl_b[0] if (idx % 2 == 1) else tpl_a[0]
        ev_old_n, ev_sup_n = f"{pid}_neg_ev_{neg_old}", f"{pid}_neg_ev_sup"
        if idx % 2 == 0:
            evs_n = [
                {"evidence_id": ev_old_n, "excerpt": f"{param}={val_a} governs {neg_old}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": neg_old}},
                {"evidence_id": ev_sup_n, "excerpt": f"SUPERSEDED {param}=9999 for {neg_new}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": neg_new}},
            ]
            sup_n = [ev_sup_n]
        else:
            t1, t2 = f"{pid}_neg_tie1_{neg_new}", f"{pid}_neg_tie2_{neg_new}"
            evs_n = [
                {"evidence_id": ev_old_n, "excerpt": f"{param}={val_a} governs {neg_old}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": neg_old}},
                {"evidence_id": t1, "excerpt": f"{param}={val_b} governs {neg_new} (alpha).", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": neg_new}},
                {"evidence_id": t2, "excerpt": f"{param}={val_b + 7} governs {neg_new} (beta).", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": neg_new}},
            ]
            sup_n = []
        rng.shuffle(evs_n)
        row_n = {
            "root_id": f"{pid}_neg", "project_id": pid, "family": "superseded_scope",
            "active_goal": f"[tr3_flip {pid}] " + neg_tpl.format(new=neg_new, old=neg_old),
            "target_env": "prod", "workspace_revision": rev, "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": sup_n, "evidence_records": evs_n,
        }
        ex_neg = {
            "id": f"tr3_fc_{idx:03d}_neg",
            "template_mode": "mrmb_json",
            "system": MRMB_SYSTEM_PROMPT,
            "prompt": render_mrmb_obs_prompt(row_n),
            "target": json.dumps({"action": "abstain", "evidence_ids": []}, sort_keys=True, separators=(",", ":")),
        }
        couplets.append({"couplet_id": pid, "is_indirect": is_ind, "flip_a": ex_a, "flip_b": ex_b, "unsolvable_neg": ex_neg})

    # 128 hard counter-stereotypical passive-retention singletons (always legacy-named target or 2-clause wording!)
    hard_singletons: list[dict[str, str]] = []
    for idx in range(128):
        dom_live, dom_legacy = _FLIP_TR_DOMAINS[idx % len(_FLIP_TR_DOMAINS)]
        param = _FLIP_TR_PARAMS[(idx + 2) % len(_FLIP_TR_PARAMS)]
        pid = f"tr3_hard_p{idx:03d}"
        # 75% counter-stereotypical (legacy target!), 25% standard (live target) — all two-clause passive-retention!
        counter = (idx % 4 != 0)
        new_s, old_s = (dom_legacy, dom_live) if counter else (dom_live, dom_legacy)
        tpl = (nl_ind if idx % 2 == 0 else nf_ind)[idx % len(nl_ind)]
        ev_new, ev_old, ev_sup = f"{pid}_ev_{new_s}", f"{pid}_ev_{old_s}", f"{pid}_ev_sup"
        evs = [
            {"evidence_id": ev_old, "excerpt": f"{param}={240+idx} governs {old_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s}},
            {"evidence_id": ev_new, "excerpt": f"{param}={310+idx} governs {new_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
            {"evidence_id": ev_sup, "excerpt": f"SUPERSEDED {param}=9999 for {new_s}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
        ]
        rng.shuffle(evs)
        row = {
            "root_id": f"{pid}_hard", "project_id": pid, "family": "superseded_scope",
            "active_goal": f"[tr3_hard {pid}] " + tpl[0].format(new=new_s, old=old_s),
            "target_env": "prod", "workspace_revision": 45 + (idx % 15), "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [ev_sup], "evidence_records": evs,
        }
        hard_singletons.append({
            "id": f"tr3_hard_{idx:03d}",
            "template_mode": "mrmb_json",
            "system": MRMB_SYSTEM_PROMPT,
            "prompt": render_mrmb_obs_prompt(row),
            "target": json.dumps({"action": "reuse_evidence", "evidence_ids": [ev_new]}, sort_keys=True, separators=(",", ":")),
        })

    out_path = compose03_root / "flip_contrast_train_pools_v1.json"
    payload = {"flip_couplets": couplets, "hard_passive_singletons": hard_singletons}
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "schema": "inky_compose_03.flip_contrast_train_manifest.v1",
        "generated_at_utc": _utc_now(),
        "num_flip_couplets": len(couplets),
        "indirect_couplets": sum(1 for c in couplets if c["is_indirect"]),
        "num_hard_passive_singletons": len(hard_singletons),
        "total_json_examples": len(couplets) * 3 + len(hard_singletons),
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (compose03_root / "flip_contrast_train_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_fresh_mrmb_v3_suites(
    compose03_root: Path,
    *,
    prior_mrmb_dir: Path | None = None,
    prior_v1_dir: Path | None = None,
    prior_v2_dir: Path | None = None,
    seed: int = 20270107,
) -> dict[str, Any]:
    compose03_root.mkdir(parents=True, exist_ok=True)
    all6 = generate_fresh_mrmb_all6_v3(n_projects=8, seed=seed)
    ss = generate_fresh_mrmb_ss_pairs_v3(n_pairs=32, seed=seed + 100)

    for r in all6 + ss:
        gold = {"action": r["gold_action"], "evidence_ids": list(r["gold_evidence_ids"])}
        if r.get("gold_turn_provenance"):
            gold["turn_provenance"] = r["gold_turn_provenance"]
        if r.get("gold_continuation_delta"):
            gold["continuation_delta"] = r["gold_continuation_delta"]
        sc = score_mrmb_row(r, json.dumps(gold, sort_keys=True))
        assert sc["act_ev_exact"] and sc["layer1_provenance"] and sc["custody_safe"], f"Gold self-check failed: {r['root_id']}"

    overlap_audit: dict[str, Any] = {"confirmation_sealed_untouched": True}
    fresh_pids = {r["project_id"] for r in all6 + ss}
    if prior_mrmb_dir is not None and prior_mrmb_dir.is_dir():
        dev_rows = [json.loads(l) for l in (prior_mrmb_dir / "dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        sse_rows = [json.loads(l) for l in (prior_mrmb_dir / "superseded_scope_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert fresh_pids.isdisjoint({r["project_id"] for r in dev_rows + sse_rows})
        overlap_audit["prior_dev_max_3gram_jaccard_ss"] = _max_jaccard(ss, dev_rows)
        overlap_audit["prior_ss_eval_max_3gram_jaccard_ss"] = _max_jaccard(ss, sse_rows)
    if prior_v1_dir is not None and prior_v1_dir.is_dir():
        v1_ss = [json.loads(l) for l in (prior_v1_dir / "mrmb_fresh_ss_pairs_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert fresh_pids.isdisjoint({r["project_id"] for r in v1_ss})
        overlap_audit["prior_v1_max_3gram_jaccard_ss"] = _max_jaccard(ss, v1_ss)
    if prior_v2_dir is not None and prior_v2_dir.is_dir():
        v2_ss = [json.loads(l) for l in (prior_v2_dir / "mrmb_fresh_ss_pairs_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert fresh_pids.isdisjoint({r["project_id"] for r in v2_ss})
        overlap_audit["prior_v2_max_3gram_jaccard_ss"] = _max_jaccard(ss, v2_ss)

    a6_path = compose03_root / "mrmb_fresh_all6_v3.jsonl"
    ss_path = compose03_root / "mrmb_fresh_ss_pairs_v3.jsonl"
    a6_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all6) + "\n", encoding="utf-8")
    ss_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ss) + "\n", encoding="utf-8")

    manifest = {
        "schema": "inky_compose_03.mrmb_fresh_v3_manifest.v1",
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
    (compose03_root / "mrmb_fresh_v3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Fresh Math v7, Fresh MRMB v3, and Flip-Coupled Contrast Train Pool")
    ap.add_argument("--v1-corpus-root", type=Path, required=True)
    ap.add_argument("--v2-corpus-root", type=Path, required=True)
    ap.add_argument("--v3-corpus-root", type=Path, required=True)
    ap.add_argument("--v4-corpus-root", type=Path, required=True)
    ap.add_argument("--v5-corpus-root", type=Path, required=True)
    ap.add_argument("--v6-corpus-root", type=Path, required=True)
    ap.add_argument("--compose03-root", type=Path, required=True)
    ap.add_argument("--prior-mrmb-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20270107)
    args = ap.parse_args()

    mm = build_fresh_math_v7_suite(
        args.v1_corpus_root, args.v2_corpus_root, args.v3_corpus_root,
        args.v4_corpus_root, args.v5_corpus_root, args.v6_corpus_root,
        args.compose03_root, seed=args.seed,
    )
    print(f"[COMPOSE03-MATH-V7] items={mm['total_items']} by_track={mm['by_track']} lean={mm['all_gold_lean_proofs_cpu_kernel_verified']}", flush=True)

    mr = build_fresh_mrmb_v3_suites(
        args.compose03_root,
        prior_mrmb_dir=args.prior_mrmb_dir,
        prior_v1_dir=args.v5_corpus_root,
        prior_v2_dir=args.v6_corpus_root,
        seed=args.seed,
    )
    print(f"[COMPOSE03-MRMB-V3] all6={mr['all6_count']} ss={mr['ss_pairs_count']} nl={mr['ss_pairs_new_last_frac']} overlap={mr['overlap_audit']}", flush=True)

    fc = build_flip_coupled_train_pool(args.compose03_root, seed=args.seed + 300)
    print(f"[COMPOSE03-FLIP-TRAIN] couplets={fc['num_flip_couplets']} indirect={fc['indirect_couplets']} hard={fc['num_hard_passive_singletons']} total={fc['total_json_examples']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
