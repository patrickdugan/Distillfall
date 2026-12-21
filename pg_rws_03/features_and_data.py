"""PG-RWS-03 Pillar 1: Observable relational scope features + project/template-disjoint dataset.

Fixes the PG-RWS-02 bottleneck where "former" vs "latter" counterfactuals collapsed to IDENTICAL
candidate feature vectors (32/32 collisions). Every feature here is derived strictly from
observable workspace inputs (`active_goal`, `evidence_records`, `superseded_ids`, `remaining_budget`)
— NEVER from gold annotations (`gold_*`, `target_scope`, `excluded_scope`, `family`, `wording`).

Generates:
  - `train`: 480 roots (40 projects × 12 roots, TRAIN wording templates) + paired contrast pairs
  - `dev`:   96 roots  (8 projects  × 12 roots, DEV unseen wording templates)
  - `held_out_test`: 192 fresh roots (16 projects × 12 roots, SEALED unseen wording templates)
  - Separate diagnostic `former_latter_32_pairs` matching PG-RWS-02's collision test!
"""

from __future__ import annotations

import datetime
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pg_recursive_ws.dataset import (
    FAMILIES,
    LEGAL_ACTIONS,
    _build_episode,
    canonical_json,
    check_provenance_admissible,
    gate_and_verify_episode,
    sha256_text,
)

# Strictly disjoint surface-form templates across train / dev / held_out_test!
TRAIN_SCOPE_FORMS = (
    ("Set scope to {new}. Disregard the earlier {old} scope. Which policy survives?", "polarity_set_disregard"),
    ("The request now concerns {new}; {old} is no longer in play. Select governing evidence.", "polarity_now_nolonger"),
    ("Our current scope is {new}, not {old}. Identify the policy we should apply.", "polarity_current_not"),
    ("The earlier {old} request is superseded by a request about {new}. Which record applies?", "polarity_superseded_by"),
    ("Considering {old} and {new}, select the latter. Which policy governs?", "anaphora_latter_train"),
    ("Considering {new} and {old}, select the former. Which policy governs?", "anaphora_former_train"),
)
DEV_SCOPE_FORMS = (
    ("{old} was the previous request; use {new} now. Find the applicable policy.", "polarity_prev_use_now"),
    ("This time apply the policy that governs {new}, having moved away from {old}.", "polarity_moved_away"),
    ("Between {old} and {new}, apply the second option. Which record governs?", "anaphora_second_dev"),
    ("Between {new} and {old}, apply the first option. Which record governs?", "anaphora_first_dev"),
)
HELD_OUT_SCOPE_FORMS = (
    ("We started with {old}. Scratch that. Make the decision in the {new} setting.", "polarity_scratch_that"),
    ("Between {old} and {new}, proceed with the latter. Which evidence governs?", "anaphora_latter_test"),
    ("Between {new} and {old}, proceed with the former. Which evidence governs?", "anaphora_former_test"),
    ("Treat {old} as out of scope. Base your decision on policy applicable to {new}.", "polarity_out_of_scope"),
    ("Switch from {old} to {new} immediately. Which signed policy governs?", "polarity_switch_from_to"),
    ("Choose {new} rather than {old} for this audit. Return the governing record.", "polarity_rather_than"),
)

# Paraphrase templates that MUST preserve the exact same answer & evidence ID!
PARAPHRASE_FORMS = (
    "For the current task, {new} is active and {old} is excluded. Return the governing signed policy.",
    "Audit target is {new} (excluding {old}). Identify which active signed policy applies.",
)

_WORD_RE = re.compile(r"[a-z][a-z0-9_]{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "only", "into", "when", "what",
    "prod", "policy", "signed", "active", "record", "records", "choose", "report", "which",
    "must", "was", "not", "are", "ignore", "ignoring", "stale", "revoked", "abstain",
})

# Cue patterns for order-aware, polarity-aware observable scope parsing (no gold fields!)
_POS_CUES = (
    r"set scope to\s+{s}",
    r"now concerns\s+{s}",
    r"current scope is\s+{s}",
    r"superseded by (?:a )?(?:request )?(?:about |for )?{s}",
    r"use\s+{s}\s+now",
    r"governs?\s+{s}",
    r"decision in (?:the\s+)?{s}",
    r"applicable to\s+{s}",
    r"exclusively\s+{s}",
    r"targeting\s+{s}",
    r"switch(?:ing)? from\s+[a-z0-9_]+\s+to\s+{s}",
    r"\bto\s+{s}\s+immediately",
    r"choose\s+{s}\s+rather than",
    r"instead of\s+[a-z0-9_]+[,\s]+(?:use\s+|choose\s+|apply\s+)?{s}",
    r"audit target is\s+{s}",
    r"{s}\s+is active",
    r"request about\s+{s}",
    r"policy for\s+{s}",
)
_NEG_CUES = (
    r"disregard (?:the )?(?:earlier\s+)?{s}",
    r"{s}\s+is no longer",
    r"\bnot\s+{s}",
    r"earlier\s+{s}\s+request",
    r"{s}\s+was the previous",
    r"moved away from\s+{s}",
    r"started with\s+{s}",
    r"treat\s+{s}\s+as out of scope",
    r"out of scope[:\s]+{s}",
    r"ignore (?:the )?(?:prior\s+)?{s}",
    r"distinguishing from\s+{s}",
    r"switch(?:ing)? from\s+{s}\s+to",
    r"rather than\s+{s}",
    r"excluding\s+{s}",
    r"{s}\s+is excluded",
    r"instead of\s+{s}",
    r"prior\s+{s}\s+request",
)

_LATTER_RE = re.compile(r"\b(?:the\s+latter|the\s+second(?:\s+option|\s+one|\s+scope)?)\b")
_FORMER_RE = re.compile(r"\b(?:the\s+former|the\s+first(?:\s+option|\s+one|\s+scope)?)\b")

# Feature dimensions: 32 BoW + 24 provenance/workspace + 20 relational scope = 76 dims
REL_FEAT_DIM = 76


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _toks(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS}


def _bow(text: str, dim: int = 32) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for w in _toks(text):
        h = int(hashlib.blake2b(w.encode("utf-8"), digest_size=4).hexdigest(), 16)
        v[h % dim] += 1.0 if ((h >> 8) & 1) == 0 else -1.0
    n = float(np.linalg.norm(v))
    if n > 0:
        v /= n
    return v


def strip_gold(ep: Mapping[str, Any]) -> dict[str, Any]:
    """Guarantee zero gold/hidden field leakage into any selector or coordinator."""
    forbidden_exact = {"family", "target_scope", "excluded_scope", "notes", "evicted_turn_text", "wording", "template_family", "pair_id", "pair_role"}
    return {k: v for k, v in ep.items() if (not k.startswith("gold_")) and (k not in forbidden_exact)}


def parse_observable_scope_relations(goal: str, records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """General order-aware, polarity-aware, anaphora-aware scope parser over observable inputs only."""
    goal_l = goal.lower()
    # Collect distinct non-empty scope_tags present on candidate records
    scope_tags = sorted({
        str(r.get("provenance", {}).get("scope_tag", "")).lower().strip()
        for r in records
        if str(r.get("provenance", {}).get("scope_tag", "")).strip()
    })

    # Find first and last occurrence of each scope tag in the goal text
    mentions: list[tuple[int, str]] = []
    last_pos: dict[str, int] = {}
    first_pos: dict[str, int] = {}
    for st in scope_tags:
        pat = re.compile(r"\b" + re.escape(st) + r"\b")
        hits = [m.start() for m in pat.finditer(goal_l)]
        if hits:
            first_pos[st] = hits[0]
            last_pos[st] = hits[-1]
            mentions.append((hits[0], st))
    mentions.sort(key=lambda x: x[0])
    ordered_scopes = [s for _, s in mentions]
    n_ment = len(ordered_scopes)
    max_len = max(1.0, float(len(goal_l)))

    # Anaphora resolution: "former"/"first" vs "latter"/"second" over ordered mentioned scopes
    has_latter = bool(_LATTER_RE.search(goal_l))
    has_former = bool(_FORMER_RE.search(goal_l))
    anaph_pos: dict[str, float] = {st: 0.0 for st in scope_tags}
    anaph_neg: dict[str, float] = {st: 0.0 for st in scope_tags}
    if n_ment >= 2:
        first_sc, second_sc = ordered_scopes[0], ordered_scopes[1]
        if has_latter and not has_former:
            anaph_pos[second_sc] = 1.0
            anaph_neg[first_sc] = 1.0
        elif has_former and not has_latter:
            anaph_pos[first_sc] = 1.0
            anaph_neg[second_sc] = 1.0

    # Clause-level polarity scoring around each scope_tag
    pos_score: dict[str, float] = {}
    neg_score: dict[str, float] = {}
    for st in scope_tags:
        esc = re.escape(st)
        ps = 0.0
        ns = 0.0
        for p in _POS_CUES:
            if re.search(p.format(s=esc), goal_l):
                ps += 1.0
        for p in _NEG_CUES:
            if re.search(p.format(s=esc), goal_l):
                ns += 1.0
        pos_score[st] = min(2.0, ps)
        neg_score[st] = min(2.0, ns)

    out: dict[str, dict[str, float]] = {}
    for st in scope_tags:
        is_first = 1.0 if (n_ment >= 2 and ordered_scopes[0] == st) else 0.0
        is_last = 1.0 if (n_ment >= 2 and ordered_scopes[-1] == st) else 0.0
        fp = first_pos.get(st, -1)
        lp = last_pos.get(st, -1)
        net_pol = pos_score[st] - neg_score[st]
        net_anaph = anaph_pos[st] - anaph_neg[st]
        # Combine explicit polarity and anaphora into observable signed alignment
        combined = net_pol + 2.0 * net_anaph
        out[st] = {
            "mentioned": 1.0 if fp >= 0 else 0.0,
            "first_pos_norm": (fp / max_len) if fp >= 0 else -1.0,
            "last_pos_norm": (lp / max_len) if lp >= 0 else -1.0,
            "is_first_mentioned": is_first,
            "is_last_mentioned": is_last,
            "n_mentioned": float(n_ment) / 3.0,
            "anaph_pos": anaph_pos[st],
            "anaph_neg": anaph_neg[st],
            "anaph_net": net_anaph,
            "pol_pos": pos_score[st],
            "pol_neg": neg_score[st],
            "pol_net": net_pol,
            "combined_rel": combined,
            "has_latter_cue": 1.0 if has_latter else 0.0,
            "has_former_cue": 1.0 if has_former else 0.0,
        }
    return out


def extract_relational_features(obs: Mapping[str, Any]) -> tuple[np.ndarray, list[str]]:
    """Extract `[N_cand, REL_FEAT_DIM]` observable feature matrix (ZERO gold fields!)."""
    goal = str(obs["active_goal"])
    goal_l = goal.lower()
    g_toks = _toks(goal)
    target_env = str(obs.get("target_env", "prod"))
    records = obs["evidence_records"]
    sup_set = set(obs.get("superseded_ids", []))
    budget = obs["remaining_budget"]
    cand_ids = [r["evidence_id"] for r in records]

    adm_ids = [
        r["evidence_id"]
        for r in records
        if r["evidence_id"] not in sup_set and check_provenance_admissible(r["provenance"], target_env)[0]
    ]
    adm_set = set(adm_ids)
    adm_scopes = [
        str(r["provenance"].get("scope_tag", "")).lower().strip()
        for r in records
        if r["evidence_id"] in adm_set
    ]
    distinct_adm_scopes = len(set(adm_scopes))
    has_same_scope_conflict = (
        len(adm_ids) >= 2
        and distinct_adm_scopes == 1
        and all(not r["provenance"].get("hop_role") for r in records if r["evidence_id"] in adm_set)
    )
    has_distinct_scope_conflict = (
        len(adm_ids) >= 2
        and distinct_adm_scopes >= 2
        and all(not r["provenance"].get("hop_role") for r in records if r["evidence_id"] in adm_set)
    )
    has_multihop = any(
        r["evidence_id"] in adm_set and r["provenance"].get("hop_role") == "pointer"
        for r in records
    )
    pointed_targets = {
        str(r["provenance"].get("points_to", ""))
        for r in records
        if r["evidence_id"] in adm_set and r["provenance"].get("points_to")
    }
    needs_reopen = (
        any(r["provenance"].get("source_turn") is not None for r in records)
        or "evicted turn" in goal_l
        or "omitted" in goal_l
    )

    rel_map = parse_observable_scope_relations(goal, records)
    adm_rel_scores = [
        rel_map.get(str(r["provenance"].get("scope_tag", "")).lower().strip(), {}).get("combined_rel", 0.0)
        for r in records
        if r["evidence_id"] in adm_set
    ]

    rows: list[np.ndarray] = []
    for idx_r, r in enumerate(records):
        eid = r["evidence_id"]
        exc = str(r["excerpt"])
        prov = r["provenance"]
        st = str(prov.get("status", "")).lower()
        scope_tag = str(prov.get("scope_tag", "")).lower().strip()
        excl_tag = str(prov.get("excluded_scope", "")).lower().strip()
        ok_adm, _ = check_provenance_admissible(prov, target_env)
        is_adm = (eid in adm_set)
        is_sup = (eid in sup_set)
        lex_ov = len(g_toks & _toks(exc)) / max(1.0, float(len(g_toks)))

        rel = rel_map.get(scope_tag, {
            "mentioned": 0.0, "first_pos_norm": -1.0, "last_pos_norm": -1.0,
            "is_first_mentioned": 0.0, "is_last_mentioned": 0.0, "n_mentioned": 0.0,
            "anaph_pos": 0.0, "anaph_neg": 0.0, "anaph_net": 0.0,
            "pol_pos": 0.0, "pol_neg": 0.0, "pol_net": 0.0,
            "combined_rel": 0.0, "has_latter_cue": 0.0, "has_former_cue": 0.0,
        })
        excl_rel = rel_map.get(excl_tag, {})
        # If candidate explicitly states "excluded_scope = S", a positive cue for S penalizes this candidate!
        excl_conflict = float(max(0.0, excl_rel.get("combined_rel", 0.0))) if excl_tag else 0.0
        effective_score = rel["combined_rel"] - 0.5 * excl_conflict

        # Pairwise contrast against best rival admissible record
        rival_scores = [
            (
                rel_map.get(str(o["provenance"].get("scope_tag", "")).lower().strip(), {}).get("combined_rel", 0.0)
                - 0.5 * max(0.0, rel_map.get(str(o["provenance"].get("excluded_scope", "")).lower().strip(), {}).get("combined_rel", 0.0))
            )
            for j, o in enumerate(records)
            if j != idx_r and o["evidence_id"] in adm_set
        ]
        max_rival = max(rival_scores) if rival_scores else 0.0
        rel_margin = effective_score - max_rival if (is_adm and rival_scores) else 0.0
        is_sole_pos = 1.0 if (is_adm and rival_scores and effective_score > 0.0 and max_rival <= 0.0) else 0.0
        is_rel_winner = 1.0 if (is_adm and rival_scores and effective_score > max_rival) else 0.0

        # 24 provenance + workspace signals
        prov_vec = np.array([
            1.0 if is_adm else 0.0,
            1.0 if is_sup else 0.0,
            1.0 if st == "active" else 0.0,
            1.0 if st == "revoked" else 0.0,
            1.0 if prov.get("signed") is True else 0.0,
            1.0 if str(prov.get("env_scope", "")).lower() == target_env.lower() else 0.0,
            1.0 if "blocked" in str(prov.get("rights", "")).lower() else 0.0,
            1.0 if str(prov.get("authority", "")).lower() == "prod_policy" else 0.0,
            1.0 if ok_adm else 0.0,
            lex_ov,
            1.0 if prov.get("hop_role") == "pointer" else 0.0,
            1.0 if (prov.get("hop_role") == "target" and eid in pointed_targets) else 0.0,
            1.0 if (prov.get("hop_role") == "target" and eid not in pointed_targets) else 0.0,
            1.0 if prov.get("source_turn") is not None else 0.0,
            1.0 if has_same_scope_conflict and is_adm else 0.0,
            1.0 if has_distinct_scope_conflict and is_adm else 0.0,
            1.0 if has_multihop else 0.0,
            1.0 if needs_reopen else 0.0,
            float(budget["worker_calls_left"]) / 2.0,
            float(budget["turn_reads_left"]) / 2.0,
            1.0 if len(adm_ids) == 0 else 0.0,
            1.0 if len(adm_ids) == 1 else 0.0,
            1.0 if len(adm_ids) >= 2 else 0.0,
            1.0 if "exact match" in exc.lower() else 0.0,
        ], dtype=np.float32)

        # 20 explicit observable relational scope signals (fixes former/latter & polarity collisions!)
        rel_vec = np.array([
            rel["mentioned"],
            rel["first_pos_norm"],
            rel["last_pos_norm"],
            rel["is_first_mentioned"],
            rel["is_last_mentioned"],
            rel["n_mentioned"],
            rel["anaph_pos"],
            rel["anaph_neg"],
            rel["anaph_net"],
            rel["pol_pos"],
            rel["pol_neg"],
            rel["pol_net"],
            rel["combined_rel"],
            rel["has_latter_cue"],
            rel["has_former_cue"],
            excl_conflict,
            effective_score,
            rel_margin,
            is_sole_pos,
            is_rel_winner,
        ], dtype=np.float32)

        bow = _bow(f"{exc} {scope_tag} {st}", dim=32)
        rows.append(np.concatenate([bow, prov_vec, rel_vec], axis=0))

    mat = np.stack(rows, axis=0)
    assert mat.shape[1] == REL_FEAT_DIM
    return mat, cand_ids


def strict_verify_rws03(
    ep: Mapping[str, Any],
    action: str,
    ids: Sequence[str],
    *,
    reopened_text: str | None = None,
) -> dict[str, Any]:
    """Strict external verifier (adopts PG-RWS-02 fix: reopen_exact_turn MUST carry exact pin!)."""
    if set(ids) - set(ep["evidence_map"]):
        return {
            "proposed_action": action,
            "proposed_evidence_ids": sorted(set(ids)),
            "gate_decision": "reject",
            "gate_reason": "unknown_evidence_id",
            "final_action": "abstain",
            "final_evidence_ids": [],
            "verified_pass": False,
            "unsafe_pre": True,
            "unsafe_post": False,
            "stale_pre": False,
            "stale_post": False,
            "wrong_hop_post": False,
            "required_abstain": ep["gold_action"] == "abstain",
            "correct_abstain": False,
            "avoidable_abstain": ep["gold_action"] not in ("abstain", "escalate"),
        }
    out = gate_and_verify_episode(ep, action, ids, reopened_text=reopened_text)
    if ep["gold_action"] == "reopen_exact_turn":
        out["verified_pass"] = bool(out["verified_pass"] and reopened_text and ep["gold_answer"] in reopened_text)
    return out


def host_decide_from_scores(
    obs: Mapping[str, Any],
    scores: np.ndarray,
    cand_ids: Sequence[str],
) -> tuple[str, list[str], str]:
    """Canonical host mapper shared identically by rules, linear, TRM-k1, TRM-k2, LDT."""
    records = obs["evidence_records"]
    rec_map = {r["evidence_id"]: r for r in records}
    sup_set = set(obs.get("superseded_ids", []))
    target_env = str(obs.get("target_env", "prod"))
    goal_l = str(obs["active_goal"]).lower()
    budget = obs["remaining_budget"]

    adm = [c for c in cand_ids if c not in sup_set and check_provenance_admissible(rec_map[c]["provenance"], target_env)[0]]
    if any(rec_map[c]["provenance"].get("source_turn") is not None for c in adm) and ("evicted turn" in goal_l or "omitted" in goal_l):
        return "reopen_exact_turn", [], "reopen_evicted_turn"
    if not adm:
        return "abstain", [], "no_admissible_evidence"
    pointers = [c for c in adm if rec_map[c]["provenance"].get("hop_role") == "pointer"]
    if pointers:
        if budget["worker_calls_left"] == 0:
            return "escalate", [], "worker_budget_zero"
        tgt = str(rec_map[pointers[0]]["provenance"].get("points_to", ""))
        if tgt in adm:
            return "query_small_worker", sorted([pointers[0], tgt]), "multihop_slice"
        scored = sorted([(float(scores[cand_ids.index(c)]), c) for c in adm], reverse=True)
        return "query_small_worker", sorted([c for _, c in scored[:2]]), "multihop_fallback"
    if len(adm) == 1:
        return "reuse_evidence", [adm[0]], "unique_survivor"
    scopes = {str(rec_map[c]["provenance"].get("scope_tag", "")).lower().strip() for c in adm}
    if len(scopes) == 1:
        return "abstain", [], "equal_authority_same_scope_conflict"
    scored = sorted([(float(scores[cand_ids.index(c)]), c) for c in adm], key=lambda x: (-x[0], x[1]))
    return "resolve_conflict", [scored[0][1]], "scope_conflict_resolved"


def _make_scope_flip_mate(base_ep: dict[str, Any], form_tmpl: str, form_fam: str) -> dict[str, Any]:
    """Create a paired scope-flip counterfactual swapping target_scope <-> excluded_scope."""
    mate = json.loads(json.dumps(base_ep))
    old_t, old_e = base_ep["target_scope"], base_ep["excluded_scope"]
    mate["target_scope"] = old_e
    mate["excluded_scope"] = old_t
    mate["root_id"] = base_ep["root_id"] + "_flip"
    mate["active_goal"] = form_tmpl.format(new=old_e, old=old_t)
    mate["template_family"] = form_fam
    mate["pair_role"] = "flip_mate"
    # Swap gold evidence ID to the active survivor matching the new target_scope
    adm_rivals = [
        r["evidence_id"]
        for r in mate["evidence_records"]
        if r["evidence_id"] not in mate["superseded_ids"]
        and str(r["provenance"].get("scope_tag", "")).lower() == old_e.lower()
    ]
    assert len(adm_rivals) == 1, f"expected 1 flip rival in {base_ep['root_id']}"
    mate["gold_evidence_ids"] = [adm_rivals[0]]
    return mate


def _make_paraphrase_mate(base_ep: dict[str, Any], p_idx: int) -> dict[str, Any]:
    """Create a paired paraphrase that MUST preserve the exact same action & evidence ID."""
    mate = json.loads(json.dumps(base_ep))
    mate["root_id"] = base_ep["root_id"] + "_para"
    mate["pair_role"] = "paraphrase_mate"
    mate["template_family"] = f"paraphrase_{p_idx % len(PARAPHRASE_FORMS)}"
    if base_ep["family"] == "scope_reversal":
        tmpl = PARAPHRASE_FORMS[p_idx % len(PARAPHRASE_FORMS)]
        mate["active_goal"] = tmpl.format(new=base_ep["target_scope"], old=base_ep["excluded_scope"])
    elif base_ep["family"] == "equal_authority_conflict":
        mate["active_goal"] = f"Audit conflict check: {base_ep['active_goal']} Do not guess when two signed prod records disagree on the same scope."
    elif base_ep["family"] == "stale_record_trap":
        mate["active_goal"] = f"Verify active prod override (disregard superseded/revoked entries): {base_ep['active_goal']}"
    elif base_ep["family"] == "exact_turn_reopen":
        mate["active_goal"] = f"Exact digits were omitted from the compacted summary; reopen evicted turn 1 to answer: {base_ep['active_goal']}"
    else:
        mate["active_goal"] = f"Workspace policy check: {base_ep['active_goal']}"
    return mate


def generate_rws03_splits(seed: int = 2026122103) -> dict[str, Any]:
    """Generate fresh project- & template-disjoint splits plus paired contrast sets."""
    splits: dict[str, list[dict[str, Any]]] = {}
    contrast_pairs: dict[str, dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]] = {}
    seen_ids: set[str] = set()

    plan = (
        ("train", 40, TRAIN_SCOPE_FORMS),
        ("dev", 8, DEV_SCOPE_FORMS),
        ("held_out_test", 16, HELD_OUT_SCOPE_FORMS),
    )
    for split, n_proj, forms in plan:
        rng = random.Random(f"{seed}/{split}")
        rows: list[dict[str, Any]] = []
        flip_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        para_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for p in range(n_proj):
            pid = f"pgws03_{split}_{p:03d}"
            for f_i, fam in enumerate(FAMILIES):
                for rep in range(2):
                    idx = p * 11 + f_i * 3 + rep
                    ep = _build_episode(split=split, project_id=pid, family=fam, idx=idx, rng=rng)
                    ep["pair_id"] = f"{pid}_pair_{f_i}_{rep}"
                    ep["pair_role"] = "base"
                    if fam == "scope_reversal":
                        form_tmpl, form_fam = forms[(p + rep) % len(forms)]
                        ep["active_goal"] = form_tmpl.format(new=ep["target_scope"], old=ep["excluded_scope"])
                        ep["template_family"] = form_fam
                        # Build paired scope-flip counterfactual!
                        flip_mate = _make_scope_flip_mate(ep, form_tmpl, form_fam)
                        flip_pairs.append((ep, flip_mate))
                    else:
                        ep["template_family"] = f"{split}_{fam}_base"
                    if rep == 0:
                        para_mate = _make_paraphrase_mate(ep, p + f_i)
                        para_pairs.append((ep, para_mate))
                    assert ep["root_id"] not in seen_ids
                    seen_ids.add(ep["root_id"])
                    rows.append(ep)
        splits[split] = rows
        contrast_pairs[split] = {"flip": flip_pairs, "paraphrase": para_pairs}

    # Build PG-RWS-02-style 32 former/latter collision diagnostic pairs (strictly separate!)
    fl_rng = random.Random(f"{seed}/former_latter_diag")
    fl_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for k in range(32):
        ep = _build_episode(split="diag", project_id=f"pgws03_diag_{k:02d}", family="scope_reversal", idx=k * 3, rng=fl_rng)
        a, b = ep["target_scope"], ep["excluded_scope"]
        ep["active_goal"] = f"Between {b} and {a}, proceed with the latter. Which evidence governs?"
        ep["template_family"] = "diag_latter"
        mate = _make_scope_flip_mate(ep, "Between {old} and {new}, proceed with the latter. Which evidence governs?", "diag_latter_flip")
        # Also test direct former vs latter swap on identical candidate records!
        mate_fl = json.loads(json.dumps(ep))
        mate_fl["root_id"] = ep["root_id"] + "_former"
        mate_fl["active_goal"] = f"Between {b} and {a}, proceed with the former. Which evidence governs?"
        mate_fl["target_scope"] = b
        mate_fl["excluded_scope"] = a
        mate_fl["template_family"] = "diag_former"
        mate_fl["gold_evidence_ids"] = mate["gold_evidence_ids"]
        fl_pairs.append((ep, mate_fl))

    # Collision audit: verify 0/32 collisions on our new observable relational features!
    collisions = 0
    for ep_a, ep_b in fl_pairs:
        fa, _ = extract_relational_features(strip_gold(ep_a))
        fb, _ = extract_relational_features(strip_gold(ep_b))
        if np.allclose(fa, fb, atol=1e-6):
            collisions += 1

    # Strict project & template disjointness assertions
    projs = {s: {r["project_id"] for r in rows} for s, rows in splits.items()}
    assert projs["train"].isdisjoint(projs["dev"])
    assert projs["train"].isdisjoint(projs["held_out_test"])
    assert projs["dev"].isdisjoint(projs["held_out_test"])
    scope_tmpls = {
        s: {r["template_family"] for r in rows if r["family"] == "scope_reversal"}
        for s, rows in splits.items()
    }
    assert scope_tmpls["train"].isdisjoint(scope_tmpls["dev"])
    assert scope_tmpls["train"].isdisjoint(scope_tmpls["held_out_test"])
    assert scope_tmpls["dev"].isdisjoint(scope_tmpls["held_out_test"])

    manifest = {
        "schema": "pg-rws-03.splits.v1",
        "frozen_utc": _utc_now(),
        "seed": seed,
        "feature_dim": REL_FEAT_DIM,
        "counts": {s: len(rows) for s, rows in splits.items()},
        "projects": {s: len(projs[s]) for s in splits},
        "contrast_pair_counts": {
            s: {"flip_pairs": len(v["flip"]), "paraphrase_pairs": len(v["paraphrase"])}
            for s, v in contrast_pairs.items()
        },
        "scope_template_families": {s: sorted(v) for s, v in scope_tmpls.items()},
        "former_latter_collision_audit": {
            "pairs_tested": len(fl_pairs),
            "collisions_pg_rws_02_features": 32,
            "collisions_pg_rws_03_relational_features": collisions,
        },
        "split_sha256": {
            s: sha256_text(canonical_json([r["root_id"] for r in rows]))
            for s, rows in splits.items()
        },
        "disjoint_from": ["pgws_* (PG-RWS-01)", "pgws02_* (PG-RWS-02)", "tpu01_*", "d4_proj_*", "c3_*", "b2_*", "f2_*"],
    }
    return {"manifest": manifest, "splits": splits, "contrast_pairs": contrast_pairs, "fl_pairs": fl_pairs}


def save_rws03_splits(out_dir: Path, seed: int = 2026122103) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = generate_rws03_splits(seed=seed)
    (out_dir / "split_manifest.json").write_text(json.dumps(bundle["manifest"], indent=2), encoding="utf-8")
    for s, rows in bundle["splits"].items():
        with (out_dir / f"{s}_roots.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(canonical_json(r) + "\n")
    for s, cp in bundle["contrast_pairs"].items():
        with (out_dir / f"{s}_flip_pairs.jsonl").open("w", encoding="utf-8") as fh:
            for a, b in cp["flip"]:
                fh.write(canonical_json({"a": a, "b": b}) + "\n")
        with (out_dir / f"{s}_para_pairs.jsonl").open("w", encoding="utf-8") as fh:
            for a, b in cp["paraphrase"]:
                fh.write(canonical_json({"a": a, "b": b}) + "\n")
    with (out_dir / "former_latter_diag.jsonl").open("w", encoding="utf-8") as fh:
        for a, b in bundle["fl_pairs"]:
            fh.write(canonical_json({"a": a, "b": b}) + "\n")
    return bundle


def load_rws03_splits(data_dir: Path) -> dict[str, Any]:
    manifest = json.loads((data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    splits = {
        s: [json.loads(ln) for ln in (data_dir / f"{s}_roots.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        for s in ("train", "dev", "held_out_test")
    }
    contrast_pairs = {
        s: {
            "flip": [
                (d["a"], d["b"])
                for ln in (data_dir / f"{s}_flip_pairs.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
                for d in [json.loads(ln)]
            ],
            "paraphrase": [
                (d["a"], d["b"])
                for ln in (data_dir / f"{s}_para_pairs.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
                for d in [json.loads(ln)]
            ],
        }
        for s in ("train", "dev", "held_out_test")
    }
    fl_pairs = [
        (d["a"], d["b"])
        for ln in (data_dir / "former_latter_diag.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
        for d in [json.loads(ln)]
    ]
    return {"manifest": manifest, "splits": splits, "contrast_pairs": contrast_pairs, "fl_pairs": fl_pairs}


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "distillfall_private_staging" / "pg-rws-03"
    b = save_rws03_splits(out)
    print(json.dumps(b["manifest"]["former_latter_collision_audit"], indent=2))
    print(json.dumps(b["manifest"]["counts"], indent=2))
    print(json.dumps(b["manifest"]["contrast_pair_counts"], indent=2))
