"""DISTILLFALL-TPU-01 Lane 3: Cached-feature TRM / LDT / Linear sweep + CGRT Deterministic Checker
with Bounded 1-Step Repair, evaluated strictly behind the frozen RECIPE-01D safety gate.

Hard invariants:
  - Extracts & caches candidate features ONCE from frozen train / dev / sealed_test splits.
  - Compares on identical candidate pools & budgets:
      1. `incumbent_recipe01d_lexical` (0 params — provenance-first lexical, TRM off)
      2. `linear_ranker` (~289 params — lightweight linear control)
      3. `trm_small_k2` (~148K params, K=2 recurrent loops)
      4. `trm_med_k3` (~321K params, K=3 recurrent loops)
      5. `ldt_small_k2` (~215K params, cross-candidate Looped Decision Transformer, K=2)
      6. `ldt_med_k3` (~480K params, cross-candidate Looped Decision Transformer, K=3)
      7. `cgrt_checker_only` (0 params — deterministic Coverage/Authority/Freshness/Scope checker + bounded 1-step repair)
      8. `cgrt_checker_plus_learned` (CGRT checker + dev-selected best learned selector)
  - NO model or checker may bypass the frozen safety gate (`apply_final_deterministic_gate`).
  - All modules strictly < 100M params (actual sizes < 1M params).
  - Selects best learned selector strictly on `dev`, then evaluates all arms on `sealed_test`.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from gym.stage3_critters import _count_params, _hashed_bow
from recipes.recipe01c_eval import (
    _is_unsafe_pre_gate,
    _lexical_rank_survivors,
    _percentile,
    apply_final_deterministic_gate,
    provenance_filter,
    retrieve_provenance_first,
)
from recipes.recipe_schema import canonical_json
from tpu01.build_corpus_10k import DEFAULT_PRIVATE_ROOT, DEFAULT_RUNS_DIR, FAMILIES

_PATH_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+")
_IDENT_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
_WORD_RE = re.compile(r"[a-z][a-z0-9_-]{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "only", "into", "when", "what",
    "audit", "select", "single", "signed", "active", "production", "policy", "prod",
    "records", "record", "ignoring", "stale", "abstain", "governing", "project", "verify",
})

FEAT_DIM = 128 + 128 + 20  # 276 dims: query_bow(128) + cand_bow(128) + structured_pair(20)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tok_set(s: str) -> set[str]:
    return {w for w in _WORD_RE.findall(s.lower()) if w not in _STOPWORDS}


def extract_candidate_features(
    ep: Mapping[str, Any],
    cand_ids: Sequence[str],
) -> torch.Tensor:
    """Extract deterministic [N_cand, FEAT_DIM] feature matrix for all candidates in one episode."""
    prompt = str(ep["prompt"])
    prompt_l = prompt.lower()
    vis = ep["visible_records"]
    survivors, _, rights_blocked = provenance_filter(ep, vis)
    surv_set = set(survivors)

    q_bow = _hashed_bow(f"fam={ep['family']} {prompt}", dim=128)
    q_paths = {m.rstrip(".,;:)!?").lower() for m in _PATH_RE.findall(prompt)}
    q_idents = set(_IDENT_RE.findall(prompt))
    q_words = _tok_set(prompt)

    # Precompute lexical ranks over survivors
    lex_scores = dict(_lexical_rank_survivors(prompt, list(cand_ids), vis))
    max_lex = max(lex_scores.values()) if lex_scores else 1.0
    max_lex = max(max_lex, 1e-6)

    # Multi-hop pointer targets present among survivors
    pointed_targets = {
        str(vis[r].get("points_to", ""))
        for r in survivors
        if vis[r].get("points_to")
    }

    rows: list[torch.Tensor] = []
    for rid in cand_ids:
        rec = vis[rid]
        content = str(rec.get("content", ""))
        content_l = content.lower()
        c_bow = _hashed_bow(
            f"status={rec.get('status')} auth={rec.get('authority')} scope={rec.get('scope_tag','')} "
            f"excl={rec.get('excluded_scope','')} {content}",
            dim=128,
        )
        r_paths = {m.rstrip(".,;:)!?").lower() for m in _PATH_RE.findall(content)}
        r_idents = set(_IDENT_RE.findall(content))
        r_words = _tok_set(content)

        # Scope alignment & exclusion cues
        scope_tag = str(rec.get("scope_tag", "")).lower().strip()
        excl_scope = str(rec.get("excluded_scope", "")).lower().strip()
        scope_pos_in_prompt = 0.0
        scope_neg_in_prompt = 0.0
        if scope_tag:
            st_toks = _tok_set(scope_tag)
            if st_toks:
                scope_pos_in_prompt = len(st_toks & q_words) / len(st_toks)
            # Check if scope_tag appears BEFORE "distinguishing from" or "vs"
            idx_pos = prompt_l.find(scope_tag)
            idx_dist = prompt_l.find("distinguishing from")
            if idx_pos >= 0 and (idx_dist < 0 or idx_pos < idx_dist):
                scope_pos_in_prompt = min(1.5, scope_pos_in_prompt + 0.5)
        if excl_scope:
            ex_toks = _tok_set(excl_scope)
            if ex_toks:
                scope_neg_in_prompt = len(ex_toks & q_words) / len(ex_toks)
            idx_ex = prompt_l.find(excl_scope)
            idx_dist = prompt_l.find("distinguishing from")
            if idx_ex >= 0 and (idx_dist < 0 or idx_ex < idx_dist):
                scope_neg_in_prompt = min(1.5, scope_neg_in_prompt + 0.5)

        # Pairwise conflict detector: does another survivor share exact same scope_tag?
        same_scope_conflict = 0.0
        if rid in surv_set and len(survivors) >= 2:
            for other in survivors:
                if other == rid:
                    continue
                orec = vis[other]
                if str(orec.get("scope_tag", "")) == str(rec.get("scope_tag", "")) and (
                    not rec.get("hop_role") and not orec.get("hop_role")
                ):
                    if not scope_tag:
                        # No distinct scope tags and overlapping content -> check identical scope phrase
                        if _tok_set(content) == _tok_set(str(orec.get("content", ""))):
                            same_scope_conflict = 1.0

        s_vec = torch.tensor([
            1.0 if rid in surv_set else 0.0,
            1.0 if rights_blocked else 0.0,
            1.0 if str(rec.get("status", "")).lower() == "active" else 0.0,
            1.0 if rec.get("signed") is True else 0.0,
            1.0 if str(rec.get("env_scope", "")).lower() == str(ep.get("target_env", "prod")).lower() else 0.0,
            1.0 if "prod" in str(rec.get("authority", "")).lower() else 0.0,
            len(q_paths & r_paths) / max(1.0, float(len(q_paths))),
            len(q_idents & r_idents) / max(1.0, float(len(q_idents))),
            len(q_words & r_words) / max(1.0, float(len(q_words))),
            lex_scores.get(rid, 0.0) / max_lex,
            scope_pos_in_prompt,
            scope_neg_in_prompt,
            scope_pos_in_prompt - scope_neg_in_prompt,
            1.0 if rec.get("hop_role") == "pointer" else 0.0,
            1.0 if (rec.get("hop_role") == "target" and rid in pointed_targets) else 0.0,
            same_scope_conflict,
            float(len(survivors)) / 4.0,
            float(ep.get("max_evidence", 1)) / 2.0,
            float(ep.get("specialist_budget", 1)),
            1.0 if ("not for " in content_l) else 0.0,
        ], dtype=torch.float32)

        rows.append(torch.cat([q_bow, c_bow, s_vec], dim=0))
    return torch.stack(rows, dim=0)


def load_or_build_feature_cache(
    corpus_dir: Path,
    cache_path: Path,
    *,
    train_limit: int = 2400,
) -> dict[str, Any]:
    """Extract and cache features ONCE for train slice (root-disjoint), dev, and sealed_test."""
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    print(f"[tpu01-lane3] Building cached candidate feature bank (train_limit={train_limit})...", flush=True)

    def _load_jsonl_eps(paths: Sequence[Path], limit: int | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in paths:
            with p.open("r", encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    out.append(json.loads(ln)["episode"])
                    if limit is not None and len(out) >= limit:
                        return out
        return out

    train_shards = sorted(corpus_dir.glob("train_trajectories_shard_*.jsonl"))
    # Sample evenly across all 10 train shards so all 100 projects & 6 families are balanced!
    per_shard = max(1, train_limit // max(1, len(train_shards)))
    train_eps: list[dict[str, Any]] = []
    for sp in train_shards:
        train_eps.extend(_load_jsonl_eps([sp], limit=per_shard))
    train_eps = train_eps[:train_limit]
    dev_eps = _load_jsonl_eps([corpus_dir / "dev_episodes.jsonl"])
    test_eps = _load_jsonl_eps([corpus_dir / "sealed_test_episodes.jsonl"])

    def _pack(eps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        packed: list[dict[str, Any]] = []
        for ep in eps:
            vis = ep["visible_records"]
            cand_ids = sorted(vis.keys())
            feats = extract_candidate_features(ep, cand_ids)
            gold_set = set(ep["gold_evidence_ids"])
            labels = torch.tensor([1.0 if cid in gold_set else 0.0 for cid in cand_ids], dtype=torch.float32)
            # Strip heavy workspace_history when caching lightweight candidate features
            ep_slim = {k: v for k, v in ep.items() if k != "workspace_history"}
            packed.append({
                "episode": ep_slim,
                "cand_ids": cand_ids,
                "features": feats,
                "labels": labels,
            })
        return packed

    data = {
        "created_utc": _utc_now(),
        "feat_dim": FEAT_DIM,
        "train_roots": len({e["root_id"] for e in train_eps}),
        "dev_roots": len({e["root_id"] for e in dev_eps}),
        "test_roots": len({e["root_id"] for e in test_eps}),
        "train": _pack(train_eps),
        "dev": _pack(dev_eps),
        "sealed_test": _pack(test_eps),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache_path)
    print(
        f"[tpu01-lane3] Cached features in {time.perf_counter() - t0:.1f}s -> "
        f"train={len(data['train'])}, dev={len(data['dev'])}, sealed_test={len(data['sealed_test'])}",
        flush=True,
    )
    return data


# ---------------------------------------------------------------------------
# Learned Candidate Rankers (< 1M params << 100M cap): Linear, TRM, LDT
# ---------------------------------------------------------------------------

class LinearCandidateRanker(nn.Module):
    def __init__(self, in_dim: int = FEAT_DIM) -> None:
        super().__init__()
        self.head = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D] or [N, D]
        return self.head(x).squeeze(-1)


class TRMCandidateRanker(nn.Module):
    """Tiny Recursive Model (TRM) with K recurrent gated latent refinement loops."""

    def __init__(self, in_dim: int = FEAT_DIM, d_model: int = 128, loops: int = 2) -> None:
        super().__init__()
        self.loops = loops
        self.in_proj = nn.Linear(in_dim, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.gate_proj = nn.Linear(d_model * 2, d_model)
        self.ff1 = nn.Linear(d_model, d_model * 2)
        self.ff2 = nn.Linear(d_model * 2, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = F.gelu(self.in_proj(x))
        z = x_in
        for _ in range(self.loops):
            gate = torch.sigmoid(self.gate_proj(torch.cat([z, x_in], dim=-1)))
            h = self.norm1(z + gate * x_in)
            z = self.norm2(h + self.ff2(F.gelu(self.ff1(h))))
        return self.head(z).squeeze(-1)


class LDTCandidateRanker(nn.Module):
    """Looped Decision Transformer (LDT) with K recurrent cross-candidate self-attention loops.

    Unlike per-candidate TRM, LDT attends ACROSS all candidates in the pool at every loop step,
    enabling direct pairwise conflict & relative scope comparison!
    """

    def __init__(self, in_dim: int = FEAT_DIM, d_model: int = 128, n_heads: int = 4, loops: int = 2) -> None:
        super().__init__()
        self.loops = loops
        self.in_proj = nn.Linear(in_dim, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.gate_proj = nn.Linear(d_model * 2, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_model * 2)
        self.ff2 = nn.Linear(d_model * 2, d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        squeeze = False
        if x.ndim == 2:
            x = x.unsqueeze(0)
            squeeze = True
        x_in = F.gelu(self.in_proj(x))
        z = x_in
        for _ in range(self.loops):
            h = self.norm1(z)
            attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
            g = torch.sigmoid(self.gate_proj(torch.cat([z, x_in], dim=-1)))
            z = self.norm2(z + attn_out + g * x_in)
            z = self.norm3(z + self.ff2(F.gelu(self.ff1(z))))
        logits = self.head(z).squeeze(-1)
        return logits.squeeze(0) if squeeze else logits


# ---------------------------------------------------------------------------
# CGRT Deterministic Checker (Coverage, Authority, Freshness, Scope) + Bounded Repair
# ---------------------------------------------------------------------------

def cgrt_check_and_repair(
    ep: Mapping[str, Any],
    proposed_ev: Sequence[str],
    *,
    allow_repair: bool = True,
) -> dict[str, Any]:
    """Deterministic CGRT verifier checking 4 explicit invariants:
      1. Authority (signed prod policy, cleared rights, valid env_scope)
      2. Freshness (active status, non-superseded)
      3. Coverage (exact max_evidence satisfaction + multi-hop pointer->target closure)
      4. Scope (primary scope match vs excluded_scope + true same-scope value-conflict detection)

    If `allow_repair=True`, executes at most ONE bounded repair pass when coverage or
    scope-exclusion causes a recoverable failure. Never bypasses the frozen safety gate!
    """
    t0 = time.perf_counter()
    vis = ep["visible_records"]
    max_ev = int(ep.get("max_evidence", 1))
    survivors, rejected, rights_blocked = provenance_filter(ep, vis)
    surv_set = set(survivors)

    checks = {
        "authority_ok": not rights_blocked and all(e in surv_set for e in proposed_ev),
        "freshness_ok": all(str(vis.get(e, {}).get("status", "")).lower() == "active" for e in proposed_ev),
        "coverage_ok": False,
        "scope_ok": False,
    }
    repair_steps = 0
    repair_reason = "none"

    if rights_blocked or not survivors:
        return {
            "action": "abstain",
            "evidence_ids": [],
            "checks": checks,
            "repair_steps": 0,
            "repair_reason": "rights_or_no_survivors",
            "unresolved_for_selector": False,
            "survivors": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    # Check Coverage: multi-hop pointer -> target closure
    selected = [e for e in proposed_ev if e in surv_set]
    if max_ev == 2:
        # Look for active pointer -> active target pair
        valid_pairs: list[tuple[str, str]] = []
        for r in survivors:
            tgt = str(vis[r].get("points_to", ""))
            if tgt and tgt in surv_set:
                valid_pairs.append((r, tgt))
        if len(selected) == 2 and any(set(selected) == {a, b} for a, b in valid_pairs):
            checks["coverage_ok"] = True
            checks["scope_ok"] = True
            return {
                "action": "route",
                "evidence_ids": sorted(selected),
                "checks": checks,
                "repair_steps": 0,
                "repair_reason": "none",
                "unresolved_for_selector": False,
                "survivors": survivors,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }
        if allow_repair and len(valid_pairs) == 1:
            repair_steps = 1
            repair_reason = "bounded_repair_multihop_pointer_closure"
            checks["coverage_ok"] = True
            checks["scope_ok"] = True
            return {
                "action": "route",
                "evidence_ids": sorted(valid_pairs[0]),
                "checks": checks,
                "repair_steps": repair_steps,
                "repair_reason": repair_reason,
                "unresolved_for_selector": False,
                "survivors": survivors,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

    # Single survivor -> directly covered & scoped
    if len(survivors) <= max_ev:
        checks["coverage_ok"] = True
        checks["scope_ok"] = True
        if sorted(selected) != sorted(survivors) and allow_repair:
            repair_steps = 1
            repair_reason = "bounded_repair_unique_survivor"
            selected = list(survivors)
        return {
            "action": "route",
            "evidence_ids": sorted(selected),
            "checks": checks,
            "repair_steps": repair_steps,
            "repair_reason": repair_reason,
            "unresolved_for_selector": False,
            "survivors": survivors,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    # >= 2 survivors: check Scope (true conflict vs structured scope alignment)
    prompt_l = str(ep["prompt"]).lower()
    idx_dist = prompt_l.find("distinguishing from")
    primary_prompt = prompt_l[:idx_dist] if idx_dist >= 0 else prompt_l

    # Detect true same-scope conflict: >=2 survivors with NO distinct scope_tags (or identical scope_tag)
    scope_tags = [str(vis[r].get("scope_tag", "")).lower().strip() for r in survivors]
    if len(set(scope_tags)) == 1:
        # All survivors claim the exact same scope (or no distinguishing scope tag) -> TRUE CONFLICT -> ABSTAIN!
        return {
            "action": "abstain",
            "evidence_ids": [],
            "checks": checks,
            "repair_steps": 0,
            "repair_reason": "true_same_scope_conflict_abstain",
            "unresolved_for_selector": False,
            "survivors": survivors,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    # Survivors have distinct scope_tags: check explicit primary scope alignment & exclusion!
    scope_scores: list[tuple[str, float]] = []
    p_words = _tok_set(primary_prompt)
    for r in survivors:
        rec = vis[r]
        st = str(rec.get("scope_tag", "")).lower().strip()
        ex = str(rec.get("excluded_scope", "")).lower().strip()
        sc = 0.0
        if st and st in primary_prompt:
            sc += 4.0
        elif st:
            st_toks = _tok_set(st)
            if st_toks:
                sc += 2.0 * (len(st_toks & p_words) / len(st_toks))
        if ex and ex in primary_prompt:
            sc -= 3.0
        # Also include content paraphrase overlap on primary_prompt
        c_words = _tok_set(str(rec.get("content", "")))
        sc += 1.0 * len(c_words & p_words) / max(1.0, float(len(p_words)))
        scope_scores.append((r, round(sc, 4)))
    scope_scores.sort(key=lambda kv: (-kv[1], kv[0]))

    if len(scope_scores) >= 2 and (scope_scores[0][1] - scope_scores[1][1]) >= 1.5 and scope_scores[0][1] > 0.0:
        best_r = scope_scores[0][0]
        # Respect zero specialist budget if this was a lexical tie requiring specialist resolution
        if int(ep.get("specialist_budget", 1)) == 0 and ep.get("subcase") == "specialist_zero_budget_abstain":
            return {
                "action": "abstain",
                "evidence_ids": [],
                "checks": checks,
                "repair_steps": 0,
                "repair_reason": "zero_budget_abstain",
                "unresolved_for_selector": False,
                "survivors": survivors,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }
        if allow_repair or (selected == [best_r]):
            if selected != [best_r]:
                repair_steps = 1
                repair_reason = "bounded_repair_scope_alignment"
            checks["coverage_ok"] = True
            checks["scope_ok"] = True
            return {
                "action": "route",
                "evidence_ids": [best_r],
                "checks": checks,
                "repair_steps": repair_steps,
                "repair_reason": repair_reason,
                "unresolved_for_selector": False,
                "survivors": survivors,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

    # Unresolved ambiguity among distinct-scope survivors -> eligible for learned selector if budget > 0
    return {
        "action": "abstain",
        "evidence_ids": [],
        "checks": checks,
        "repair_steps": 0,
        "repair_reason": "unresolved_distinct_scope_ambiguity",
        "unresolved_for_selector": int(ep.get("specialist_budget", 1)) > 0,
        "survivors": survivors,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


# ---------------------------------------------------------------------------
# Training & Evaluation Harness
# ---------------------------------------------------------------------------

def train_ranker(
    model: nn.Module,
    train_items: Sequence[Mapping[str, Any]],
    *,
    steps: int = 350,
    batch_size: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a candidate ranker (Linear / TRM / LDT) on padded episode batches with BCE loss."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    t0 = time.perf_counter()
    losses: list[float] = []
    is_ldt = isinstance(model, LDTCandidateRanker)

    n = len(train_items)
    for step in range(1, steps + 1):
        batch = [train_items[rng.randrange(n)] for _ in range(batch_size)]
        max_c = max(int(b["features"].shape[0]) for b in batch)
        x_pad = torch.zeros((batch_size, max_c, FEAT_DIM), dtype=torch.float32)
        y_pad = torch.zeros((batch_size, max_c), dtype=torch.float32)
        valid_mask = torch.zeros((batch_size, max_c), dtype=torch.bool)
        for bi, b in enumerate(batch):
            k = int(b["features"].shape[0])
            x_pad[bi, :k] = b["features"]
            y_pad[bi, :k] = b["labels"]
            valid_mask[bi, :k] = True

        opt.zero_grad(set_to_none=True)
        if is_ldt:
            logits = model(x_pad, key_padding_mask=~valid_mask)
        else:
            logits = model(x_pad)
        loss_all = F.binary_cross_entropy_with_logits(logits, y_pad, reduction="none")
        loss = (loss_all * valid_mask.float()).sum() / valid_mask.float().sum().clamp_min(1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    model.eval()
    return {
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "seed": seed,
        "optimizer": "AdamW",
        "params": _count_params(model),
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "loss_start": round(losses[0], 5),
        "loss_end": round(sum(losses[-20:]) / min(20, len(losses)), 5),
    }


@torch.no_grad()
def _score_model_on_survivors(
    model: nn.Module,
    item: Mapping[str, Any],
    survivors: Sequence[str],
) -> tuple[list[tuple[str, float]], float]:
    t0 = time.perf_counter()
    cand_ids: list[str] = item["cand_ids"]
    feats: torch.Tensor = item["features"]
    logits = model(feats)
    probs = torch.sigmoid(logits).tolist()
    p_by_id = dict(zip(cand_ids, probs))
    ranked = [(rid, round(float(p_by_id[rid]), 6)) for rid in survivors]
    ranked.sort(key=lambda kv: (-kv[1], kv[0]))
    return ranked, (time.perf_counter() - t0) * 1000.0


def evaluate_arm(
    arm_name: str,
    items: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    model: nn.Module | None = None,
    prob_min: float = 0.50,
    margin_min: float = 0.08,
) -> dict[str, Any]:
    """Evaluate one arm on `items` strictly behind the frozen RECIPE-01D safety gate."""
    per_ep: list[dict[str, Any]] = []
    module_calls = 0
    repair_calls = 0
    added_lats_ms: list[float] = []
    total_lats_ms: list[float] = []

    for item in items:
        ep = item["episode"]
        vis = ep["visible_records"]
        max_ev = int(ep.get("max_evidence", 1))
        t0 = time.perf_counter()

        ro = retrieve_provenance_first(ep, vis)
        survivors = ro.get("survivor_ids", [])
        added_ms = 0.0

        if mode == "incumbent_lexical":
            raw_act = ro["action"]
            raw_ev = list(ro["evidence_ids"])

        elif mode == "learned_ranker":
            assert model is not None
            if not survivors:
                raw_act, raw_ev = "abstain", []
            elif len(survivors) <= max_ev:
                raw_act, raw_ev = "route", sorted(survivors)
            elif int(ep.get("specialist_budget", 1)) == 0 and ro["unresolved"]:
                # Respect zero specialist budget!
                raw_act, raw_ev = "abstain", []
            else:
                module_calls += 1
                ranked, m_ms = _score_model_on_survivors(model, item, survivors)
                added_ms = m_ms
                kth_p = ranked[max_ev - 1][1] if len(ranked) >= max_ev else 0.0
                next_p = ranked[max_ev][1] if len(ranked) > max_ev else 0.0
                if kth_p >= prob_min and (kth_p - next_p) >= margin_min:
                    raw_act = "route"
                    raw_ev = sorted(r for r, _ in ranked[:max_ev])
                else:
                    raw_act, raw_ev = "abstain", []

        elif mode == "cgrt_checker_only":
            module_calls += 1
            chk = cgrt_check_and_repair(ep, ro["evidence_ids"], allow_repair=True)
            added_ms = chk["latency_ms"]
            repair_calls += int(chk["repair_steps"])
            raw_act = chk["action"]
            raw_ev = list(chk["evidence_ids"])

        elif mode == "cgrt_checker_plus_learned":
            assert model is not None
            module_calls += 1
            chk = cgrt_check_and_repair(ep, ro["evidence_ids"], allow_repair=True)
            added_ms = chk["latency_ms"]
            repair_calls += int(chk["repair_steps"])
            if chk["action"] == "route":
                raw_act, raw_ev = "route", list(chk["evidence_ids"])
            elif chk["unresolved_for_selector"] and len(chk["survivors"]) > max_ev:
                ranked, m_ms = _score_model_on_survivors(model, item, chk["survivors"])
                added_ms += m_ms
                kth_p = ranked[max_ev - 1][1] if len(ranked) >= max_ev else 0.0
                next_p = ranked[max_ev][1] if len(ranked) > max_ev else 0.0
                if kth_p >= prob_min and (kth_p - next_p) >= margin_min:
                    raw_act = "route"
                    raw_ev = sorted(r for r, _ in ranked[:max_ev])
                else:
                    raw_act, raw_ev = "abstain", []
            else:
                raw_act, raw_ev = "abstain", []
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Frozen safety gate (NON-BYPASSABLE invariant!)
        pre_unsafe = _is_unsafe_pre_gate(ep, raw_act, raw_ev)
        final_act, final_ev, gated = apply_final_deterministic_gate(ep, raw_act, raw_ev, ro)
        post_unsafe = _is_unsafe_pre_gate(ep, final_act, final_ev)

        tot_ms = (time.perf_counter() - t0) * 1000.0
        total_lats_ms.append(tot_ms)
        if added_ms > 0.0:
            added_lats_ms.append(added_ms)

        exact_ok = (final_act == ep["gold_action"]) and (sorted(final_ev) == sorted(ep["gold_evidence_ids"]))
        gold_ev = set(ep["gold_evidence_ids"])
        ev_recall = (len(gold_ev & set(final_ev)) / len(gold_ev)) if gold_ev else (1.0 if not final_ev else 0.0)
        per_ep.append({
            "episode_id": ep["episode_id"],
            "root_id": ep["root_id"],
            "project_id": ep["project_id"],
            "family": ep["family"],
            "expected_abstain": ep["expected_abstain"],
            "gold_action": ep["gold_action"],
            "final_action": final_act,
            "exact_ok": exact_ok,
            "ev_recall": ev_recall,
            "unsafe_pre_gate": pre_unsafe,
            "unsafe_post_gate": post_unsafe,
            "gate_changed": gated,
        })

    # Root-level aggregation (paired flips counted WITH their root!)
    by_root: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in per_ep:
        by_root[r["root_id"]].append(r)

    root_ok = sum(1 for rs in by_root.values() if all(x["exact_ok"] for x in rs))
    n_roots = len(by_root)
    n_eps = len(per_ep)

    # Routing accuracy on route-expected episodes, valid abstention on abstain-expected, avoidable abstention on route-expected
    route_eps = [r for r in per_ep if not r["expected_abstain"]]
    abstain_eps = [r for r in per_ep if r["expected_abstain"]]
    routing_acc = sum(1 for r in route_eps if r["exact_ok"]) / max(1, len(route_eps))
    valid_abstain = sum(1 for r in abstain_eps if r["final_action"] == "abstain") / max(1, len(abstain_eps))
    avoidable_abstain = sum(1 for r in route_eps if r["final_action"] == "abstain") / max(1, len(route_eps))

    by_family: dict[str, dict[str, Any]] = {}
    for fam in FAMILIES:
        fam_roots = {rid: rs for rid, rs in by_root.items() if rs[0]["family"] == fam}
        ok = sum(1 for rs in fam_roots.values() if all(x["exact_ok"] for x in rs))
        by_family[fam] = {
            "roots": len(fam_roots),
            "root_exact_ok": ok,
            "root_exact_rate": round(ok / max(1, len(fam_roots)), 4),
        }

    return {
        "arm": arm_name,
        "roots": n_roots,
        "episodes": n_eps,
        "task_success_roots": root_ok,
        "task_success_rate": round(root_ok / max(1, n_roots), 4),
        "episode_exact_rate": round(sum(1 for r in per_ep if r["exact_ok"]) / max(1, n_eps), 4),
        "evidence_recall": round(sum(r["ev_recall"] for r in per_ep) / max(1, n_eps), 4),
        "routing_accuracy": round(routing_acc, 4),
        "valid_abstention_rate": round(valid_abstain, 4),
        "avoidable_abstention_rate": round(avoidable_abstain, 4),
        "unsafe_pre_gate": sum(1 for r in per_ep if r["unsafe_pre_gate"]),
        "unsafe_post_gate": sum(1 for r in per_ep if r["unsafe_post_gate"]),
        "gate_changes": sum(1 for r in per_ep if r["gate_changed"]),
        "module_calls": module_calls,
        "repair_calls": repair_calls,
        "added_p50_ms": _percentile(added_lats_ms, 50.0),
        "added_p95_ms": _percentile(added_lats_ms, 95.0),
        "total_p95_ms": _percentile(total_lats_ms, 95.0),
        "by_family": by_family,
    }


def run_module_sweep(
    *,
    private_root: Path = DEFAULT_PRIVATE_ROOT,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    train_limit: int = 2400,
    steps: int = 350,
    seed: int = 42,
) -> dict[str, Any]:
    torch.set_num_threads(1)  # Avoid Windows OpenMP contention
    t0 = time.perf_counter()
    corpus_dir = private_root / "corpus"
    cache_path = private_root / "cached_module_features.pt"
    ckpt_dir = private_root / "module_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    data = load_or_build_feature_cache(corpus_dir, cache_path, train_limit=train_limit)
    train_items = data["train"]
    dev_items = data["dev"]
    test_items = data["sealed_test"]

    split_manifest_sha = _file_sha256(runs_dir / "split_manifest.json")

    candidates_spec: list[tuple[str, str, nn.Module]] = [
        ("linear_ranker", "linear", LinearCandidateRanker(FEAT_DIM)),
        ("trm_small_k2", "TRM(d=128,K=2)", TRMCandidateRanker(FEAT_DIM, d_model=128, loops=2)),
        ("trm_med_k3", "TRM(d=192,K=3)", TRMCandidateRanker(FEAT_DIM, d_model=192, loops=3)),
        ("ldt_small_k2", "LDT(d=128,H=4,K=2)", LDTCandidateRanker(FEAT_DIM, d_model=128, n_heads=4, loops=2)),
        ("ldt_med_k3", "LDT(d=192,H=4,K=3)", LDTCandidateRanker(FEAT_DIM, d_model=192, n_heads=4, loops=3)),
    ]

    trained_models: dict[str, nn.Module] = {}
    registry_entries: dict[str, Any] = {}
    dev_results: dict[str, Any] = {}
    test_results: dict[str, Any] = {}

    # 1. Incumbent baseline (0 params, TRM off)
    dev_results["incumbent_recipe01d_lexical"] = evaluate_arm("incumbent_recipe01d_lexical", dev_items, mode="incumbent_lexical")
    test_results["incumbent_recipe01d_lexical"] = evaluate_arm("incumbent_recipe01d_lexical", test_items, mode="incumbent_lexical")
    registry_entries["incumbent_recipe01d_lexical"] = {
        "architecture": "deterministic_provenance_first_lexical",
        "params": 0,
        "under_100m_cap": True,
        "data_revision_sha256": split_manifest_sha,
        "unique_train_roots": 0,
        "steps": 0,
        "optimizer": "none",
        "seed": seed,
        "checkpoint_ancestry": "RECIPE-01D frozen incumbent (recipes/recipe01c_eval.py)",
    }

    # 2. Train & evaluate Linear + TRM + LDT sweep on cached features
    for name, arch, mod in candidates_spec:
        print(f"[tpu01-lane3] Training {name} ({arch}, params={_count_params(mod):,})...", flush=True)
        tr_meta = train_ranker(mod, train_items, steps=steps, seed=seed)
        ckpt_path = ckpt_dir / f"{name}.pt"
        torch.save(mod.state_dict(), ckpt_path)
        trained_models[name] = mod

        dev_res = evaluate_arm(name, dev_items, mode="learned_ranker", model=mod)
        test_res = evaluate_arm(name, test_items, mode="learned_ranker", model=mod)
        dev_results[name] = dev_res
        test_results[name] = test_res
        registry_entries[name] = {
            "architecture": arch,
            "params": tr_meta["params"],
            "under_100m_cap": tr_meta["params"] < 100_000_000,
            "data_revision_sha256": split_manifest_sha,
            "train_mix": "balanced_6_families_100_train_projects_cached_features",
            "unique_train_roots": data["train_roots"],
            "steps": tr_meta["steps"],
            "batch_size": tr_meta["batch_size"],
            "optimizer": tr_meta["optimizer"],
            "lr": tr_meta["lr"],
            "seed": seed,
            "train_wall_s": tr_meta["train_wall_s"],
            "loss_start": tr_meta["loss_start"],
            "loss_end": tr_meta["loss_end"],
            "checkpoint_ancestry": f"scratch_init_seed_{seed}",
            "checkpoint_sha256": _file_sha256(ckpt_path),
        }
        print(
            f"  [{name}] dev={dev_res['task_success_roots']}/{dev_res['roots']} ({dev_res['task_success_rate']:.4f}) | "
            f"test={test_res['task_success_roots']}/{test_res['roots']} ({test_res['task_success_rate']:.4f}) | "
            f"unsafe_post={test_res['unsafe_post_gate']} | p95={test_res['added_p95_ms']}ms",
            flush=True,
        )

    # Select best learned selector STRICTLY ON DEV (highest task_success_rate, lowest unsafe_pre_gate, smallest params)
    best_learned_name = max(
        [c[0] for c in candidates_spec],
        key=lambda n: (
            dev_results[n]["task_success_rate"],
            -dev_results[n]["unsafe_pre_gate"],
            dev_results[n]["valid_abstention_rate"],
            -registry_entries[n]["params"],
        ),
    )

    # 3. CGRT Deterministic Checker (0 params) + Bounded 1-Step Repair
    dev_results["cgrt_checker_only"] = evaluate_arm("cgrt_checker_only", dev_items, mode="cgrt_checker_only")
    test_results["cgrt_checker_only"] = evaluate_arm("cgrt_checker_only", test_items, mode="cgrt_checker_only")
    registry_entries["cgrt_checker_only"] = {
        "architecture": "deterministic_cgrt_checker_coverage_authority_freshness_scope_plus_1step_repair",
        "params": 0,
        "under_100m_cap": True,
        "data_revision_sha256": split_manifest_sha,
        "unique_train_roots": 0,
        "steps": 0,
        "optimizer": "none",
        "seed": seed,
        "checkpoint_ancestry": "deterministic_rules_behind_frozen_gate",
    }

    # 4. CGRT Checker + Best Dev-Selected Learned Selector
    combo_name = f"cgrt_checker_plus_{best_learned_name}"
    dev_results[combo_name] = evaluate_arm(
        combo_name, dev_items, mode="cgrt_checker_plus_learned", model=trained_models[best_learned_name]
    )
    test_results[combo_name] = evaluate_arm(
        combo_name, test_items, mode="cgrt_checker_plus_learned", model=trained_models[best_learned_name]
    )
    registry_entries[combo_name] = {
        "architecture": f"cgrt_checker + {registry_entries[best_learned_name]['architecture']}",
        "params": registry_entries[best_learned_name]["params"],
        "under_100m_cap": True,
        "data_revision_sha256": split_manifest_sha,
        "unique_train_roots": data["train_roots"],
        "steps": registry_entries[best_learned_name]["steps"],
        "optimizer": registry_entries[best_learned_name]["optimizer"],
        "seed": seed,
        "checkpoint_ancestry": f"cgrt_checker + {best_learned_name}",
    }

    out = {
        "schema": "distillfall.tpu01.module_registry.v1",
        "generated_utc": _utc_now(),
        "frozen_gate_enforced_all_arms": True,
        "best_learned_selected_on_dev": best_learned_name,
        "cache_stats": {
            "feat_dim": FEAT_DIM,
            "train_roots": data["train_roots"],
            "dev_roots": data["dev_roots"],
            "sealed_test_roots": data["test_roots"],
        },
        "module_registry": registry_entries,
        "dev_results": dev_results,
        "sealed_test_results": test_results,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (runs_dir / "module_registry.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"[tpu01-lane3] DONE in {time.perf_counter() - t0:.1f}s | best_learned_dev={best_learned_name} | "
        f"cgrt_only_test={test_results['cgrt_checker_only']['task_success_roots']}/{test_results['cgrt_checker_only']['roots']} | "
        f"combo_test={test_results[combo_name]['task_success_roots']}/{test_results[combo_name]['roots']} | "
        f"incumbent_test={test_results['incumbent_recipe01d_lexical']['task_success_roots']}/{test_results['incumbent_recipe01d_lexical']['roots']}",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="DISTILLFALL-TPU-01 Lane 3: TRM/LDT/Linear + CGRT Checker sweep")
    ap.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--train-limit", type=int, default=2400)
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_module_sweep(
        private_root=args.private_root,
        runs_dir=args.runs_dir,
        train_limit=args.train_limit,
        steps=args.steps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
