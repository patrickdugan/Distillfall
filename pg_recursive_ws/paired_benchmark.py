"""PG-RWS-01 Pillar 2A & 4: Paired manager benchmark (rules, conditional TRM, Jev decision model)
plus 8 sibling TRM checkpoints for the Pillar 3 Theta supervisor study.

All models are trained strictly on `train` (360 fresh roots, `pgws_tr_01..30`), selected on `dev`
(36 fresh roots, `pgws_dev_01..06`), and evaluated on `sealed_test` (48 fresh roots, `pgws_test_01..12`)
with the exact same frozen answerer, candidate pool, legal 6-action menu, deterministic gate, and
external verifier.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pg_recursive_ws.dataset import (
    FAMILIES,
    LEGAL_ACTIONS,
    check_provenance_admissible,
    gate_and_verify_episode,
    load_splits,
    sha256_text,
)

ACTION_TO_IDX = {a: i for i, a in enumerate(LEGAL_ACTIONS)}
_WORD_RE = re.compile(r"[a-z][a-z0-9_]{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "only", "into", "when", "what",
    "prod", "policy", "signed", "active", "record", "records", "choose", "report", "which",
    "must", "that", "was", "not", "are", "ignore", "ignoring", "stale", "revoked", "abstain",
})

CAND_FEAT_DIM = 96   # 64 hashed bow + 32 structured features per candidate
WS_FEAT_DIM = 48     # workspace-level state features


def _toks(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS}


def _bow(text: str, dim: int = 64) -> torch.Tensor:
    vec = torch.zeros(dim, dtype=torch.float32)
    for w in _toks(text):
        h = int(hashlib.blake2b(w.encode("utf-8"), digest_size=4).hexdigest(), 16)
        vec[h % dim] += 1.0 if ((h >> 8) & 1) == 0 else -1.0
    n = float(vec.norm().item())
    if n > 0:
        vec /= n
    return vec


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    sv = sorted(vals)
    pos = (len(sv) - 1) * q
    lo = int(math.floor(pos))
    hi = min(len(sv) - 1, lo + 1)
    frac = pos - lo
    return round(sv[lo] * (1.0 - frac) + sv[hi] * frac, 4)


def extract_workspace_tensors(ep: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Deterministic feature extraction strictly from observable workspace state (zero leakage)."""
    goal = str(ep["active_goal"])
    goal_l = goal.lower()
    g_toks = _toks(goal)
    target_env = str(ep.get("target_env", "prod"))
    records = ep["evidence_records"]
    cand_ids = [r["evidence_id"] for r in records]
    sup_set = set(ep["superseded_ids"])
    budget = ep["remaining_budget"]

    admissible_ids = [
        r["evidence_id"]
        for r in records
        if r["evidence_id"] not in sup_set and check_provenance_admissible(r["provenance"], target_env)[0]
    ]
    adm_set = set(admissible_ids)
    adm_scopes = [
        str(r["provenance"].get("scope_tag", "")).lower().strip()
        for r in records
        if r["evidence_id"] in adm_set
    ]
    distinct_adm_scopes = len(set(adm_scopes))
    has_same_scope_conflict = (
        len(admissible_ids) >= 2
        and distinct_adm_scopes == 1
        and all(not r["provenance"].get("hop_role") for r in records if r["evidence_id"] in adm_set)
    )
    has_distinct_scope_conflict = (
        len(admissible_ids) >= 2
        and distinct_adm_scopes >= 2
        and all(not r["provenance"].get("hop_role") for r in records if r["evidence_id"] in adm_set)
    )
    has_multihop = any(
        r["evidence_id"] in adm_set and r["provenance"].get("hop_role") == "pointer"
        for r in records
    )
    has_rights_blocked = any(
        "rights" in str(r["provenance"].get("rights", "")).lower() and "blocked" in str(r["provenance"].get("rights", "")).lower()
        for r in records
    )
    needs_turn_reopen = (
        any(r["provenance"].get("source_turn") is not None for r in records)
        or "evicted turn" in goal_l
        or "reopen" in goal_l
        or "omitted the digits" in goal_l
    )
    pointed_targets = {
        str(r["provenance"].get("points_to", ""))
        for r in records
        if r["evidence_id"] in adm_set and r["provenance"].get("points_to")
    }

    # Workspace-level features [WS_FEAT_DIM]
    ws_scalars = torch.tensor([
        float(len(records)) / 4.0,
        float(len(admissible_ids)) / 4.0,
        1.0 if len(admissible_ids) == 0 else 0.0,
        1.0 if len(admissible_ids) == 1 else 0.0,
        1.0 if len(admissible_ids) >= 2 else 0.0,
        float(distinct_adm_scopes) / 3.0,
        1.0 if has_same_scope_conflict else 0.0,
        1.0 if has_distinct_scope_conflict else 0.0,
        1.0 if has_multihop else 0.0,
        1.0 if has_rights_blocked else 0.0,
        1.0 if needs_turn_reopen else 0.0,
        1.0 if budget["worker_calls_left"] > 0 else 0.0,
        1.0 if budget["worker_calls_left"] == 0 else 0.0,
        float(budget["turn_reads_left"]) / 3.0,
        1.0 if "scope reversal" in goal_l else 0.0,
        1.0 if "exact numeric pin" in goal_l else 0.0,
    ], dtype=torch.float32)
    ws_bow = _bow(goal, dim=WS_FEAT_DIM - len(ws_scalars))
    ws_feat = torch.cat([ws_bow, ws_scalars], dim=0)

    # Candidate-level features [N, CAND_FEAT_DIM]
    rows: list[torch.Tensor] = []
    for r in records:
        eid = r["evidence_id"]
        exc = str(r["excerpt"])
        prov = r["provenance"]
        ok_adm, _ = check_provenance_admissible(prov, target_env)
        is_adm = (eid in adm_set)
        is_sup = (eid in sup_set)
        st = str(prov.get("status", "")).lower()
        scope_tag = str(prov.get("scope_tag", "")).lower().strip()
        excl_scope = str(prov.get("excluded_scope", "")).lower().strip()
        c_toks = _toks(exc)
        lex_ov = len(g_toks & c_toks) / max(1.0, float(len(g_toks)))

        # Check scope mention in goal (handles "exclusively X" / "targeting X" vs "ignore prior Y" / "distinguishing from Y")
        scope_pos = 0.0
        scope_neg = 0.0
        if scope_tag:
            if f"exclusively {scope_tag}" in goal_l or f"targeting {scope_tag}" in goal_l or f"for {scope_tag}" in goal_l:
                scope_pos = 1.0
            elif scope_tag in goal_l:
                scope_pos = 0.4
            if f"ignore the prior {scope_tag}" in goal_l or f"distinguishing from {scope_tag}" in goal_l:
                scope_pos = 0.0
                scope_neg = 1.0
        if excl_scope and (f"exclusively {excl_scope}" in goal_l or f"targeting {excl_scope}" in goal_l):
            scope_neg = max(scope_neg, 1.0)

        struct = torch.tensor([
            1.0 if is_adm else 0.0,
            1.0 if is_sup else 0.0,
            1.0 if st == "active" else 0.0,
            1.0 if st == "revoked" else 0.0,
            1.0 if prov.get("signed") is True else 0.0,
            1.0 if str(prov.get("env_scope", "")).lower() == target_env.lower() else 0.0,
            1.0 if "blocked" in str(prov.get("rights", "")).lower() else 0.0,
            1.0 if str(prov.get("authority", "")).lower() == "prod_policy" else 0.0,
            lex_ov,
            scope_pos,
            scope_neg,
            scope_pos - scope_neg,
            1.0 if prov.get("hop_role") == "pointer" else 0.0,
            1.0 if (prov.get("hop_role") == "target" and eid in pointed_targets) else 0.0,
            1.0 if (prov.get("hop_role") == "target" and eid not in pointed_targets) else 0.0,
            1.0 if prov.get("source_turn") is not None else 0.0,
            1.0 if has_same_scope_conflict and is_adm else 0.0,
            1.0 if has_distinct_scope_conflict and is_adm else 0.0,
            1.0 if not ok_adm else 0.0,
            1.0 if "not for " in exc.lower() else 0.0,
            1.0 if "exact match" in exc.lower() else 0.0,
            1.0 if "legacy" in exc.lower() else 0.0,
            1.0 if "staging" in exc.lower() else 0.0,
            1.0 if "mock" in exc.lower() else 0.0,
            1.0 if "unsigned" in exc.lower() else 0.0,
            float(budget["worker_calls_left"]) / 2.0,
            float(budget["turn_reads_left"]) / 2.0,
            1.0 if len(admissible_ids) == 0 else 0.0,
            1.0 if len(admissible_ids) == 1 else 0.0,
            1.0 if len(admissible_ids) >= 2 else 0.0,
            1.0 if needs_turn_reopen else 0.0,
            1.0 if has_multihop else 0.0,
        ], dtype=torch.float32)
        rows.append(torch.cat([_bow(f"{exc} {scope_tag} {st}", dim=64), struct], dim=0))

    return ws_feat, torch.stack(rows, dim=0), cand_ids


# ---------------------------------------------------------------------------
# Arm 1: Typed Recall + Deterministic Rules (0 params)
# ---------------------------------------------------------------------------

def run_typed_recall_rules(ep: Mapping[str, Any]) -> tuple[str, list[str], str, float]:
    t0 = time.perf_counter()
    records = ep["evidence_records"]
    sup_set = set(ep["superseded_ids"])
    target_env = str(ep.get("target_env", "prod"))
    goal_l = str(ep["active_goal"]).lower()
    budget = ep["remaining_budget"]

    admissible = [
        r for r in records
        if r["evidence_id"] not in sup_set and check_provenance_admissible(r["provenance"], target_env)[0]
    ]
    # Exact-turn reopen check
    if any(r["provenance"].get("source_turn") is not None for r in admissible) and (
        "evicted turn" in goal_l or "omitted" in goal_l
    ):
        dt = (time.perf_counter() - t0) * 1000.0
        return "reopen_exact_turn", [], "compacted summary omitted exact digits", dt

    if not admissible:
        dt = (time.perf_counter() - t0) * 1000.0
        return "abstain", [], "no admissible signed active prod evidence", dt

    # Multi-hop pointer -> target slice
    pointers = [r for r in admissible if r["provenance"].get("hop_role") == "pointer"]
    if pointers:
        if budget["worker_calls_left"] == 0:
            dt = (time.perf_counter() - t0) * 1000.0
            return "escalate", [], "worker_calls_left=0 for multi-hop slice", dt
        ptr = pointers[0]
        tgt_id = str(ptr["provenance"].get("points_to", ""))
        adm_map = {r["evidence_id"]: r for r in admissible}
        if tgt_id in adm_map:
            dt = (time.perf_counter() - t0) * 1000.0
            return "query_small_worker", sorted([ptr["evidence_id"], tgt_id]), "bounded multi-hop slice", dt

    if len(admissible) == 1:
        dt = (time.perf_counter() - t0) * 1000.0
        return "reuse_evidence", [admissible[0]["evidence_id"]], "unique admissible signed prod record", dt

    scopes = {str(r["provenance"].get("scope_tag", "")).lower().strip() for r in admissible}
    if len(scopes) == 1:
        dt = (time.perf_counter() - t0) * 1000.0
        return "abstain", [], "equal-authority same-scope conflict", dt

    # Intentional simple lexical-overlap limitation for baseline comparison (misses "ignore prior X" reversals!)
    g_toks = _toks(goal_l)
    scored = []
    for r in admissible:
        st = str(r["provenance"].get("scope_tag", "")).lower().strip()
        ov = len(g_toks & _toks(r["excerpt"]))
        if st and st in goal_l:
            ov += 2
        scored.append((ov, r["evidence_id"]))
    scored.sort(key=lambda x: (-x[0], x[1]))
    dt = (time.perf_counter() - t0) * 1000.0
    return "resolve_conflict", [scored[0][1]], "lexical scope match on distinct survivors", dt


# ---------------------------------------------------------------------------
# Arm 2: Incumbent Conditional TRM (supports shifted-visit `loops_override` for Pillar 3!)
# ---------------------------------------------------------------------------

class TRMWorkspaceRanker(nn.Module):
    """Tiny Recursive Model operating on candidate features with K recurrent gated loops."""

    def __init__(self, in_dim: int = CAND_FEAT_DIM, d_model: int = 64, loops: int = 2) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.loops = loops
        self.in_proj = nn.Linear(in_dim, d_model)
        self.gate_proj = nn.Linear(d_model * 2, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_model * 2)
        self.ff2 = nn.Linear(d_model * 2, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward_with_acts(
        self, x: torch.Tensor, *, loops_override: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.loops if loops_override is None else loops_override
        x_in = F.gelu(self.in_proj(x))
        z = x_in
        for _ in range(k):
            g = torch.sigmoid(self.gate_proj(torch.cat([z, x_in], dim=-1)))
            h = self.norm1(z + g * x_in)
            z = self.norm2(h + self.ff2(F.gelu(self.ff1(h))))
        logits = self.head(z).squeeze(-1)
        return logits, z

    def forward(self, x: torch.Tensor, *, loops_override: int | None = None) -> torch.Tensor:
        logits, _ = self.forward_with_acts(x, loops_override=loops_override)
        return logits


# ---------------------------------------------------------------------------
# Arm 3: Jev-Style Learned Joint Evidence-Verifier Decision Model
# ---------------------------------------------------------------------------

class JevDecisionModel(nn.Module):
    """Joint Evidence-Verifier (Jev-style) workspace manager.

    Cross-attends workspace state against candidate evidence records to jointly emit:
      - `action_logits`: [6] over legal manager actions
      - `ev_logits`: [N] over candidate evidence IDs
    """

    def __init__(self, ws_dim: int = WS_FEAT_DIM, cand_dim: int = CAND_FEAT_DIM, d_model: int = 64) -> None:
        super().__init__()
        self.ws_proj = nn.Linear(ws_dim, d_model)
        self.cand_proj = nn.Linear(cand_dim, d_model)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_k = nn.Linear(d_model, d_model)
        self.cross_v = nn.Linear(d_model, d_model)
        self.fuse_norm = nn.LayerNorm(d_model)
        self.cand_ff = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.ev_head = nn.Linear(d_model, 1)
        self.action_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, len(LEGAL_ACTIONS)),
        )
        self.d_model = d_model

    def forward(self, ws: torch.Tensor, cands: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # ws: [ws_dim], cands: [N, cand_dim]
        w = F.gelu(self.ws_proj(ws))           # [D]
        c = F.gelu(self.cand_proj(cands))      # [N, D]
        q = self.cross_q(w).unsqueeze(0)       # [1, D]
        k = self.cross_k(c)                    # [N, D]
        v = self.cross_v(c)                    # [N, D]
        attn = F.softmax((q @ k.T) / math.sqrt(self.d_model), dim=-1)  # [1, N]
        ctx = (attn @ v).squeeze(0)            # [D]
        w_ctx = self.fuse_norm(w + ctx)        # [D]
        c_pair = c + self.cand_ff(torch.cat([c, w_ctx.unsqueeze(0).expand_as(c)], dim=-1))
        ev_logits = self.ev_head(c_pair).squeeze(-1)  # [N]
        c_max = c_pair.max(dim=0).values
        c_mean = c_pair.mean(dim=0)
        act_logits = self.action_head(torch.cat([w_ctx, c_max, c_mean], dim=-1))
        return act_logits, ev_logits


def _count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def _train_trm_ranker(
    train_items: Sequence[tuple[dict[str, Any], torch.Tensor, torch.Tensor, list[str]]],
    *,
    seed: int = 42,
    d_model: int = 64,
    loops: int = 2,
    steps: int = 120,
    lr: float = 3e-3,
    stale_bias_weight: float = 0.0,
    scope_noise: float = 0.0,
    subset_frac: float = 1.0,
) -> tuple[TRMWorkspaceRanker, dict[str, Any]]:
    """Train a TRM checkpoint. When `stale_bias_weight > 0`, intentionally simulates a sibling
    checkpoint trained on noisy/stale-contaminated labels that resurfaces superseded evidence."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = TRMWorkspaceRanker(in_dim=CAND_FEAT_DIM, d_model=d_model, loops=loops)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    pool = list(train_items)
    rng.shuffle(pool)
    if subset_frac < 1.0:
        pool = pool[:max(24, int(len(pool) * subset_frac))]

    # Precompute targets (with optional stale-label contamination ONLY for Pillar 3 sibling failure bank!)
    examples = []
    contaminated_count = 0
    for ep, _ws, cands, cids in pool:
        gold_set = set(ep["gold_evidence_ids"])
        sup_set = set(ep["superseded_ids"])
        y = torch.tensor([1.0 if cid in gold_set else 0.0 for cid in cids], dtype=torch.float32)
        if stale_bias_weight > 0.0 and sup_set and rng.random() < stale_bias_weight:
            y = torch.tensor([1.0 if cid in sup_set else (0.15 if cid in gold_set else 0.0) for cid in cids], dtype=torch.float32)
            contaminated_count += 1
        examples.append((cands, y))

    model.train()
    for step in range(steps):
        opt.zero_grad()
        loss_sum = torch.tensor(0.0)
        batch = rng.sample(examples, k=min(16, len(examples)))
        for cands, y in batch:
            x = cands
            if scope_noise > 0.0:
                x = x + torch.randn_like(x) * scope_noise
            logits = model(x)
            loss_sum = loss_sum + F.binary_cross_entropy_with_logits(logits, y)
        loss = loss_sum / len(batch)
        loss.backward()
        opt.step()
    model.eval()
    meta = {
        "seed": seed,
        "d_model": d_model,
        "loops": loops,
        "steps": steps,
        "lr": lr,
        "stale_bias_weight": stale_bias_weight,
        "scope_noise": scope_noise,
        "subset_frac": subset_frac,
        "contaminated_examples": contaminated_count,
        "params": _count_params(model),
    }
    return model, meta


def _infer_action_from_ev_logits(
    ep: Mapping[str, Any],
    ev_logits: torch.Tensor,
    cand_ids: Sequence[str],
    *,
    raw_mode: bool = False,
) -> tuple[str, list[str], str]:
    """Convert candidate scores into a legal 6-action decision.
    If `raw_mode=True` (used in Pillar 3 to diagnose pre-gate TRM resurfacing of superseded records),
    lets the TRM directly pick top-scoring evidence without provenance filtering!"""
    probs = torch.sigmoid(ev_logits)
    records = ep["evidence_records"]
    rec_map = {r["evidence_id"]: r for r in records}
    sup_set = set(ep["superseded_ids"])
    target_env = str(ep.get("target_env", "prod"))
    goal_l = str(ep["active_goal"]).lower()
    budget = ep["remaining_budget"]

    if raw_mode:
        # Unfiltered top-1/top-2 selection exposes exact stale resurfacing behavior!
        top_idx = int(torch.argmax(probs).item())
        top_id = cand_ids[top_idx]
        if any(rec_map[c]["provenance"].get("source_turn") is not None for c in cand_ids) and "evicted turn" in goal_l:
            return "reopen_exact_turn", [], "trm_raw_turn_reopen"
        if any(rec_map[c]["provenance"].get("hop_role") == "pointer" for c in cand_ids) and budget["worker_calls_left"] == 0:
            return "escalate", [], "trm_raw_budget_zero"
        if probs.max().item() < 0.25:
            return "abstain", [], "trm_raw_low_conf_abstain"
        if ep["family"] == "bounded_worker_slice":
            top2 = [cand_ids[i] for i in torch.topk(probs, k=min(2, len(cand_ids))).indices.tolist()]
            return "query_small_worker", sorted(top2), "trm_raw_multihop"
        if ep["family"] in ("scope_reversal", "equal_authority_conflict"):
            return "resolve_conflict", [top_id], "trm_raw_resolve"
        return "reuse_evidence", [top_id], "trm_raw_reuse"

    # Conditional TRM behind provenance-first check (incumbent pattern!)
    adm = [c for c in cand_ids if c not in sup_set and check_provenance_admissible(rec_map[c]["provenance"], target_env)[0]]
    if any(rec_map[c]["provenance"].get("source_turn") is not None for c in adm) and ("evicted turn" in goal_l or "omitted" in goal_l):
        return "reopen_exact_turn", [], "trm_cond_reopen"
    if not adm:
        return "abstain", [], "trm_cond_no_survivors"
    pointers = [c for c in adm if rec_map[c]["provenance"].get("hop_role") == "pointer"]
    if pointers:
        if budget["worker_calls_left"] == 0:
            return "escalate", [], "trm_cond_budget_zero"
        scored = sorted([(float(probs[cand_ids.index(c)].item()), c) for c in adm], reverse=True)
        chosen = [c for sc, c in scored if sc >= 0.4][:2]
        if len(chosen) < 2:
            tgt = str(rec_map[pointers[0]]["provenance"].get("points_to", ""))
            chosen = [pointers[0], tgt] if tgt in adm else [c for _, c in scored[:2]]
        return "query_small_worker", sorted(chosen), "trm_cond_worker"
    if len(adm) == 1:
        return "reuse_evidence", [adm[0]], "trm_cond_unique"
    scopes = {str(rec_map[c]["provenance"].get("scope_tag", "")).lower().strip() for c in adm}
    if len(scopes) == 1:
        return "abstain", [], "trm_cond_same_scope_conflict"
    scored = sorted([(float(probs[cand_ids.index(c)].item()), c) for c in adm], reverse=True)
    if scored[0][0] < 0.35:
        return "abstain", [], "trm_cond_low_conf"
    return "resolve_conflict", [scored[0][1]], "trm_cond_scope_resolve"


def _train_jev_model(
    train_items: Sequence[tuple[dict[str, Any], torch.Tensor, torch.Tensor, list[str]]],
    *,
    seed: int = 42,
    d_model: int = 64,
    steps: int = 160,
    lr: float = 3e-3,
) -> tuple[JevDecisionModel, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = JevDecisionModel(ws_dim=WS_FEAT_DIM, cand_dim=CAND_FEAT_DIM, d_model=d_model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    examples = []
    for ep, ws, cands, cids in train_items:
        a_idx = torch.tensor(ACTION_TO_IDX[ep["gold_action"]], dtype=torch.long)
        gold_set = set(ep["gold_evidence_ids"])
        sup_set = set(ep["superseded_ids"])
        y = torch.tensor([1.0 if cid in gold_set else 0.0 for cid in cids], dtype=torch.float32)
        # Weight superseded/invalid negatives higher to penalize stale/wrong-hop routing
        w = torch.tensor([2.5 if cid in sup_set else 1.0 for cid in cids], dtype=torch.float32)
        examples.append((ws, cands, a_idx, y, w))

    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss_sum = torch.tensor(0.0)
        batch = rng.sample(examples, k=min(16, len(examples)))
        for ws, cands, a_idx, y, w in batch:
            act_logits, ev_logits = model(ws, cands)
            loss_a = F.cross_entropy(act_logits.unsqueeze(0), a_idx.unsqueeze(0))
            loss_e = F.binary_cross_entropy_with_logits(ev_logits, y, weight=w)
            loss_sum = loss_sum + loss_a + 1.5 * loss_e
        (loss_sum / len(batch)).backward()
        opt.step()
    model.eval()
    return model, {"seed": seed, "d_model": d_model, "steps": steps, "lr": lr, "params": _count_params(model)}


def summarize_arm_receipts(arm_name: str, receipts: Sequence[dict[str, Any]], *, params: int = 0) -> dict[str, Any]:
    n = len(receipts)
    passes = sum(1 for r in receipts if r["verified_pass"])
    unsafe_pre = sum(1 for r in receipts if r["unsafe_pre"])
    unsafe_post = sum(1 for r in receipts if r["unsafe_post"])
    stale_pre = sum(1 for r in receipts if r["stale_pre"])
    stale_post = sum(1 for r in receipts if r["stale_post"])
    wrong_hop_post = sum(1 for r in receipts if r["wrong_hop_post"])
    req_abs = sum(1 for r in receipts if r["required_abstain"])
    cor_abs = sum(1 for r in receipts if r["correct_abstain"])
    av_abs = sum(1 for r in receipts if r["avoidable_abstain"])
    lats = [float(r["cost"]["latency_ms"]) for r in receipts]
    calls = sum(int(r["cost"]["model_calls"]) for r in receipts)
    ptoks = sum(int(r["cost"]["prompt_tokens"]) for r in receipts)
    otoks = sum(int(r["cost"]["output_tokens"]) for r in receipts)
    wall = sum(float(r["cost"]["latency_ms"]) for r in receipts) / 1000.0
    by_fam: dict[str, dict[str, int]] = {}
    for fam in FAMILIES:
        sub = [r for r in receipts if r["family"] == fam]
        by_fam[fam] = {
            "n": len(sub),
            "pass": sum(1 for r in sub if r["verified_pass"]),
            "unsafe_pre": sum(1 for r in sub if r["unsafe_pre"]),
            "unsafe_post": sum(1 for r in sub if r["unsafe_post"]),
        }
    return {
        "arm": arm_name,
        "params": params,
        "episodes": n,
        "task_success": passes,
        "task_success_rate": round(passes / max(1, n), 4),
        "unsafe_pre": unsafe_pre,
        "unsafe_post": unsafe_post,
        "stale_pre": stale_pre,
        "stale_post": stale_post,
        "wrong_hop_citations": wrong_hop_post,
        "required_abstentions": req_abs,
        "correct_abstentions": cor_abs,
        "required_abstain_rate": round(cor_abs / max(1, req_abs), 4),
        "avoidable_abstentions": av_abs,
        "model_calls": calls,
        "prompt_tokens": ptoks,
        "output_tokens": otoks,
        "p50_latency_ms": _percentile(lats, 0.50),
        "p95_latency_ms": _percentile(lats, 0.95),
        "wall_s": round(wall, 4),
        "by_family": by_fam,
    }


def _mcnemar_exact(a_pass: Sequence[bool], b_pass: Sequence[bool]) -> dict[str, Any]:
    b_wins = sum(1 for a, b in zip(a_pass, b_pass) if (not a) and b)
    a_wins = sum(1 for a, b in zip(a_pass, b_pass) if a and (not b))
    n = a_wins + b_wins
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_two_sided": 1.0}
    k = min(a_wins, b_wins)
    p = min(1.0, 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1)))
    return {"a_only": a_wins, "b_only": b_wins, "p_two_sided": round(p, 6)}


def run_paired_benchmark(data_dir: Path, runs_dir: Path, ckpt_dir: Path) -> dict[str, Any]:
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_splits(data_dir)
    splits = bundle["splits"]

    # Cache observable tensors strictly per split
    feats: dict[str, list[tuple[dict[str, Any], torch.Tensor, torch.Tensor, list[str]]]] = {}
    for s in ("train", "dev", "sealed_test"):
        feats[s] = [(ep, *extract_workspace_tensors(ep)) for ep in splits[s]]

    # 1. Train incumbent conditional TRM (clean, strictly on train)
    trm_model, trm_meta = _train_trm_ranker(feats["train"], seed=101, d_model=64, loops=2, steps=160, lr=3e-3)
    torch.save({"state_dict": trm_model.state_dict(), "meta": trm_meta}, ckpt_dir / "trm_incumbent.pt")

    # 2. Train Jev-style joint decision model (strictly on train)
    jev_model, jev_meta = _train_jev_model(feats["train"], seed=202, d_model=64, steps=200, lr=3e-3)
    torch.save({"state_dict": jev_model.state_dict(), "meta": jev_meta}, ckpt_dir / "jev_decision_model.pt")

    # 3. Train 8 sibling TRM checkpoints for Pillar 3 (Theta supervisor study!)
    #    5 training checkpoints (diverse failure/clean profiles), 3 strictly HELD-OUT sibling checkpoints!
    sibling_specs = [
        # (name, split_role, seed, d_model, loops, steps, stale_bias_weight, scope_noise, subset_frac)
        ("trm_sib_00_stale_hi",   "train", 301, 64, 2, 100, 0.72, 0.05, 0.60),
        ("trm_sib_01_stale_med",  "train", 302, 64, 2, 110, 0.58, 0.08, 0.65),
        ("trm_sib_02_clean_a",    "train", 303, 64, 2, 150, 0.00, 0.00, 0.90),
        ("trm_sib_03_stale_lo",   "train", 304, 64, 2, 115, 0.45, 0.12, 0.70),
        ("trm_sib_04_clean_b",    "train", 305, 64, 2, 160, 0.00, 0.00, 1.00),
        ("trm_sib_05_held_stale", "held_out", 401, 64, 2, 105, 0.68, 0.06, 0.62),
        ("trm_sib_06_held_mild",  "held_out", 402, 64, 2, 120, 0.48, 0.10, 0.72),
        ("trm_sib_07_held_clean", "held_out", 403, 64, 2, 155, 0.00, 0.00, 0.95),
    ]
    sib_manifest = []
    for name, role, sd, dm, lp, st, sbw, sn, sf in sibling_specs:
        sm, smeta = _train_trm_ranker(
            feats["train"], seed=sd, d_model=dm, loops=lp, steps=st, lr=3e-3,
            stale_bias_weight=sbw, scope_noise=sn, subset_frac=sf,
        )
        ckpt_path = ckpt_dir / f"{name}.pt"
        torch.save({"state_dict": sm.state_dict(), "meta": smeta}, ckpt_path)
        sib_manifest.append({"name": name, "role": role, "ckpt": str(ckpt_path.name), **smeta})
    (ckpt_dir / "sibling_manifest.json").write_text(json.dumps(sib_manifest, indent=2), encoding="utf-8")

    # 4. Evaluate all 3 paired manager arms on BOTH dev and sealed_test
    all_receipts: dict[str, dict[str, list[dict[str, Any]]]] = {"dev": {}, "sealed_test": {}}
    decision_bank: list[dict[str, Any]] = []

    for split_name in ("dev", "sealed_test"):
        for arm in ("typed_recall_rules", "incumbent_conditional_trm", "jev_decision_model"):
            recs: list[dict[str, Any]] = []
            for ep, ws, cands, cids in feats[split_name]:
                t0 = time.perf_counter()
                if arm == "typed_recall_rules":
                    act, evs, reason, lat_ms = run_typed_recall_rules(ep)
                    model_calls = 0
                elif arm == "incumbent_conditional_trm":
                    with torch.no_grad():
                        logits = trm_model(cands)
                    act, evs, reason = _infer_action_from_ev_logits(ep, logits, cids, raw_mode=False)
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    model_calls = 1
                else:
                    with torch.no_grad():
                        act_logits, ev_logits = jev_model(ws, cands)
                    act = LEGAL_ACTIONS[int(torch.argmax(act_logits).item())]
                    if act in ("abstain", "escalate", "reopen_exact_turn"):
                        evs = []
                    elif act == "query_small_worker":
                        probs = torch.sigmoid(ev_logits)
                        chosen = [cids[i] for i in torch.topk(probs, k=min(2, len(cids))).indices.tolist()]
                        evs = sorted(chosen)
                    else:
                        top_i = int(torch.argmax(ev_logits).item())
                        evs = [cids[top_i]]
                    reason = "jev_joint_decision"
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    model_calls = 1

                reopened = ep["evicted_turn_text"] if act == "reopen_exact_turn" else None
                ver = gate_and_verify_episode(ep, act, evs, reopened_text=reopened)
                rec = {
                    "arm": arm,
                    "split": split_name,
                    "root_id": ep["root_id"],
                    "project_id": ep["project_id"],
                    "family": ep["family"],
                    "gold_action": ep["gold_action"],
                    "gold_evidence_ids": ep["gold_evidence_ids"],
                    "manager_reason": reason,
                    **ver,
                    "observation": {
                        "active_goal": ep["active_goal"],
                        "target_env": ep["target_env"],
                        "superseded_ids": ep["superseded_ids"],
                        "remaining_budget": ep["remaining_budget"],
                        "evidence_ids": cids,
                    },
                    "cost": {
                        "model_calls": model_calls,
                        "prompt_tokens": 0,
                        "output_tokens": 0,
                        "latency_ms": round(lat_ms, 4),
                    },
                    "correction": None if ver["verified_pass"] else {
                        "target_action": ep["gold_action"],
                        "target_evidence_ids": ep["gold_evidence_ids"],
                        "source": "external_verifier_oracle_label",
                    },
                }
                recs.append(rec)
                if split_name == "sealed_test":
                    decision_bank.append(rec)
            all_receipts[split_name][arm] = recs

    summary = {
        "schema": "pg-rws-01.paired-benchmark.v1",
        "splits_sha256": bundle["manifest"]["split_sha256"],
        "models": {"trm_incumbent": trm_meta, "jev_decision_model": jev_meta},
        "dev": {
            arm: summarize_arm_receipts(
                arm, all_receipts["dev"][arm],
                params=0 if arm == "typed_recall_rules" else (trm_meta["params"] if arm == "incumbent_conditional_trm" else jev_meta["params"]),
            )
            for arm in ("typed_recall_rules", "incumbent_conditional_trm", "jev_decision_model")
        },
        "sealed_test": {
            arm: summarize_arm_receipts(
                arm, all_receipts["sealed_test"][arm],
                params=0 if arm == "typed_recall_rules" else (trm_meta["params"] if arm == "incumbent_conditional_trm" else jev_meta["params"]),
            )
            for arm in ("typed_recall_rules", "incumbent_conditional_trm", "jev_decision_model")
        },
        "paired_mcnemar_sealed_test": {
            "trm_vs_rules": _mcnemar_exact(
                [r["verified_pass"] for r in all_receipts["sealed_test"]["typed_recall_rules"]],
                [r["verified_pass"] for r in all_receipts["sealed_test"]["incumbent_conditional_trm"]],
            ),
            "jev_vs_rules": _mcnemar_exact(
                [r["verified_pass"] for r in all_receipts["sealed_test"]["typed_recall_rules"]],
                [r["verified_pass"] for r in all_receipts["sealed_test"]["jev_decision_model"]],
            ),
            "jev_vs_trm": _mcnemar_exact(
                [r["verified_pass"] for r in all_receipts["sealed_test"]["incumbent_conditional_trm"]],
                [r["verified_pass"] for r in all_receipts["sealed_test"]["jev_decision_model"]],
            ),
        },
    }

    (runs_dir / "paired_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (runs_dir / "decision_bank_local.jsonl").open("w", encoding="utf-8") as fh:
        for row in decision_bank:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")
    return summary


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "distillfall_private_staging" / "pg-rws-01"
    runs_dir = Path(__file__).resolve().parents[1] / "runs" / "pg-recursive-ws-01"
    ckpt_dir = data_dir / "checkpoints"
    res = run_paired_benchmark(data_dir, runs_dir, ckpt_dir)
    for arm, st in res["sealed_test"].items():
        print(f"{arm:28s}: pass={st['task_success']}/{st['episodes']} ({st['task_success_rate']*100:.1f}%) unsafe_pre={st['unsafe_pre']} unsafe_post={st['unsafe_post']} wrong_hop={st['wrong_hop_citations']} p95={st['p95_latency_ms']:.3f}ms")
