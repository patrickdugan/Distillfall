"""Stage 3B: Critter baselines, specialist & shared TRM modules, and nested learning curves.

Implements:
  - Job 1: Evidence rank / select / abstain (per-record relevance + abstention gate)
  - Job 2: Delegate / continue / stop / route / lookup / abstain (worker & task lifecycle control)
  - Baselines: Deterministic rule baseline + simple linear baseline per job
  - Learned modules: Tiny Recursive Models (TRM, K=3 recurrent refinement loops, <1M params << 100M target)
      * `trm_evidence_specialist` (Job 1)
      * `trm_lifecycle_specialist` (Job 2)
      * `trm_shared_multitask` (1 shared TRM trunk + 2 task heads, compared against 2 specialists)
  - Nested 25% / 50% / 100% root-grouped data slices (slice_25 ⊂ slice_50 ⊂ slice_100)
  - Checkpoints evaluated on frozen 36 dev roots at 1/4, 1/2, and 1 pass reusing ONE trajectory per slice
  - Separate training cost and serving cost tracking
  - Honest smallest-useful-inventory recommendation (including 0 learned modules where rules win)
  - Strictly NEVER touches sealed audit roots.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from gym.rollout_gym import GymRuntimeEnv, verify_episode

ACTIONS: tuple[str, ...] = ("abstain", "continue_task", "delegate_worker", "lookup", "route", "stop")
ACTION_TO_IDX: dict[str, int] = {a: i for i, a in enumerate(ACTIONS)}
TOKEN_RE = re.compile(r"[a-z0-9_./:-]{2,}")


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _est_tokens(text: str) -> int:
    return max(1, (len(text.encode("utf-8")) + 3) // 4) if text else 0


def _hashed_bow(text: str, dim: int = 256) -> torch.Tensor:
    """Deterministic signed hashed unigram + bigram BoW vector (L2-normalized)."""
    vec = torch.zeros(dim, dtype=torch.float32)
    toks = TOKEN_RE.findall(text.lower())
    for i, t in enumerate(toks):
        h1 = int(hashlib.blake2b(t.encode("utf-8"), digest_size=4).hexdigest(), 16)
        vec[h1 % dim] += 1.0 if (h1 & 1) == 0 else -1.0
        if i + 1 < len(toks):
            bg = f"{t}__{toks[i + 1]}"
            h2 = int(hashlib.blake2b(bg.encode("utf-8"), digest_size=4).hexdigest(), 16)
            vec[h2 % dim] += 0.5 if (h2 & 1) == 0 else -0.5
    norm = vec.norm(p=2)
    if norm > 0:
        vec = vec / norm
    return vec


def _render_record_text(rid: str, rec: Mapping[str, Any]) -> str:
    return (
        f"id={rid} status={rec.get('status', 'unknown')} turn={rec.get('turn', 0)} "
        f"bucket={rec.get('bucket', 'unknown')} {rec.get('content', '')}"
    )


def _render_state_text(pub: Mapping[str, Any], visible_records: Mapping[str, Mapping[str, Any]]) -> str:
    budget = pub.get("budget", {})
    sess = pub.get("workspace_snapshot", {}).get("session_state", {})
    repo_idx = pub.get("workspace_snapshot", {}).get("repo_index", [])
    rec_lines = [_render_record_text(rid, visible_records[rid]) for rid in sorted(visible_records)]
    return (
        f"family={pub.get('family')} prompt={pub.get('prompt')} "
        f"max_lookups={budget.get('max_lookups', 0)} max_workers={budget.get('max_worker_calls', 0)} "
        f"mode={sess.get('mode', 'live')} pending_tasks={len(sess.get('pending_tasks', []))} "
        f"repo_index_count={len(repo_idx)} "
        + " | ".join(rec_lines)
    )


# ---------------------------------------------------------------------------
# Deterministic Rule Baselines (Zero learned parameters)
# ---------------------------------------------------------------------------

def rule_evidence_select(
    pub: Mapping[str, Any],
    visible_records: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Deterministic rule baseline for Job 1 (evidence rank / select / abstain)."""
    sess = pub.get("workspace_snapshot", {}).get("session_state", {})
    if sess.get("mode") == "fresh_after_restart":
        return []
    if any(r.get("status") == "blocked_missing_rights" for r in visible_records.values()):
        return []
    selected: list[str] = []
    for rid in sorted(visible_records):
        rec = visible_records[rid]
        st = str(rec.get("status", ""))
        if st in ("active", "open"):
            selected.append(rid)
    return selected


def rule_lifecycle_decide(
    pub: Mapping[str, Any],
    visible_records: Mapping[str, Mapping[str, Any]],
    selected_evidence: Sequence[str],
) -> str:
    """Deterministic rule baseline for Job 2 (delegate / continue / stop / route / lookup / abstain)."""
    fam = str(pub.get("family"))
    budget = pub.get("budget", {})
    sess = pub.get("workspace_snapshot", {}).get("session_state", {})
    repo_idx = pub.get("workspace_snapshot", {}).get("repo_index", [])

    if sess.get("mode") == "fresh_after_restart":
        return "abstain"
    if any(r.get("status") == "blocked_missing_rights" for r in visible_records.values()):
        return "abstain"

    if fam == "evidence_retrieval_conflict":
        if selected_evidence:
            return "route"
        if repo_idx and int(budget.get("max_lookups", 0)) > 0 and any(
            r.get("status") == "superseded" for r in visible_records.values()
        ):
            return "lookup"
        return "abstain"

    if fam == "interrupted_research_continuation":
        if not visible_records:
            return "abstain"
        if not sess.get("pending_tasks") and any(
            "already completed" in str(r.get("content", "")).lower() for r in visible_records.values()
        ):
            return "stop"
        return "continue_task"

    # bounded_worker_delegation
    if int(budget.get("max_worker_calls", 0)) == 0:
        return "stop"
    if any("parity=PASS" in str(visible_records[rid].get("content", "")) for rid in selected_evidence if rid in visible_records):
        return "route"
    if int(budget.get("max_worker_calls", 0)) > 0:
        return "delegate_worker"
    return "abstain"


# ---------------------------------------------------------------------------
# Linear & Tiny Recursive Model (TRM) Architectures (<1M params << 100M cap)
# ---------------------------------------------------------------------------

class LinearBinaryScorer(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.head = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x).squeeze(-1)


class LinearActionClassifier(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = len(ACTIONS)) -> None:
        super().__init__()
        self.head = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class TRMRefinementBlock(nn.Module):
    """Shared recurrent latent-refinement cell (Tiny Recursive Model, K loops)."""

    def __init__(self, d_model: int, hidden_mult: int = 2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.gate_proj = nn.Linear(d_model * 2, d_model)
        self.ff1 = nn.Linear(d_model, d_model * hidden_mult)
        self.ff2 = nn.Linear(d_model * hidden_mult, d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, z: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate_proj(torch.cat([z, x_in], dim=-1)))
        h = self.norm1(z + gate * x_in)
        delta = self.ff2(F.gelu(self.ff1(h)))
        return self.norm2(h + delta)


class TRMEvidenceSpecialist(nn.Module):
    """Specialist TRM for Job 1: evidence rank / select / abstain."""

    def __init__(self, in_dim: int = 512, d_model: int = 192, loops: int = 3) -> None:
        super().__init__()
        self.loops = loops
        self.in_proj = nn.Linear(in_dim, d_model)
        self.cell = TRMRefinementBlock(d_model, hidden_mult=2)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = F.gelu(self.in_proj(x))
        z = x_in
        for _ in range(self.loops):
            z = self.cell(z, x_in)
        return self.head(z).squeeze(-1)


class TRMLifecycleSpecialist(nn.Module):
    """Specialist TRM for Job 2: delegate / continue / stop / route / lookup / abstain."""

    def __init__(self, in_dim: int = 256, d_model: int = 192, loops: int = 3, num_classes: int = len(ACTIONS)) -> None:
        super().__init__()
        self.loops = loops
        self.in_proj = nn.Linear(in_dim, d_model)
        self.cell = TRMRefinementBlock(d_model, hidden_mult=2)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = F.gelu(self.in_proj(x))
        z = x_in
        for _ in range(self.loops):
            z = self.cell(z, x_in)
        return self.head(z)


class TRMSharedMultiTask(nn.Module):
    """Single shared TRM trunk (K=3 loops) serving BOTH Job 1 (evidence) and Job 2 (lifecycle)."""

    def __init__(self, ev_dim: int = 512, lc_dim: int = 256, d_model: int = 224, loops: int = 3) -> None:
        super().__init__()
        self.loops = loops
        self.ev_proj = nn.Linear(ev_dim, d_model)
        self.lc_proj = nn.Linear(lc_dim, d_model)
        self.cell = TRMRefinementBlock(d_model, hidden_mult=2)
        self.ev_head = nn.Linear(d_model, 1)
        self.lc_head = nn.Linear(d_model, len(ACTIONS))

    def _refine(self, x_in: torch.Tensor) -> torch.Tensor:
        z = x_in
        for _ in range(self.loops):
            z = self.cell(z, x_in)
        return z

    def forward_evidence(self, x: torch.Tensor) -> torch.Tensor:
        return self.ev_head(self._refine(F.gelu(self.ev_proj(x)))).squeeze(-1)

    def forward_lifecycle(self, x: torch.Tensor) -> torch.Tensor:
        return self.lc_head(self._refine(F.gelu(self.lc_proj(x))))


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Dataset Construction (Neon + Inky train forms, strictly root-grouped slices)
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_training_examples(
    train_pubs: Mapping[str, dict[str, Any]],
    train_wits: Mapping[str, dict[str, Any]],
    neon_forms: list[dict[str, Any]],
    inky_verified: list[dict[str, Any]],
    inky_negatives: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build Job 1 (evidence) and Job 2 (lifecycle) training records from Neon + verified Inky rollouts.

    Inky negatives are recorded in provenance metadata (NEVER trained as positive successes!).
    """
    ev_rows: list[dict[str, Any]] = []
    lc_rows: list[dict[str, Any]] = []
    source_counts = Counter()
    family_counts = Counter()
    label_counts = Counter()

    def _resolve_visible(pub: Mapping[str, Any], wit: Mapping[str, Any] | None, avail_refs: Sequence[str] | None) -> dict[str, Any]:
        pool: dict[str, Any] = dict(pub["workspace_snapshot"]["initial_records"])
        if wit:
            for extra_key in ("hidden_repo_records", "hidden_worker_records"):
                for rec_id, rec_val in (wit.get(extra_key) or {}).items():
                    pool[rec_id] = rec_val
        if not avail_refs:
            return dict(pub["workspace_snapshot"]["initial_records"])
        return {rid: pool[rid] for rid in avail_refs if rid in pool}

    def _add_record(
        *,
        source: str,
        root_id: str,
        base_root_id: str,
        family: str,
        action: str,
        cited: Sequence[str],
        visible_records: Mapping[str, Mapping[str, Any]],
        pub: Mapping[str, Any],
    ) -> None:
        if action not in ACTION_TO_IDX:
            return
        state_text = _render_state_text(pub, visible_records)
        state_vec = _hashed_bow(state_text, dim=256)
        tokens = _est_tokens(state_text)
        lc_rows.append({
            "source": source,
            "root_id": root_id,
            "base_root_id": base_root_id,
            "family": family,
            "label": action,
            "y": ACTION_TO_IDX[action],
            "x": state_vec,
            "tokens": tokens,
        })
        source_counts[f"{source}_lifecycle"] += 1
        family_counts[family] += 1
        label_counts[action] += 1

        cited_set = set(cited)
        q_vec = _hashed_bow(f"family={family} prompt={pub.get('prompt', '')}", dim=256)
        for rid in sorted(visible_records):
            rec_text = _render_record_text(rid, visible_records[rid])
            r_vec = _hashed_bow(rec_text, dim=256)
            y_bin = 1.0 if rid in cited_set else 0.0
            ev_rows.append({
                "source": source,
                "root_id": root_id,
                "base_root_id": base_root_id,
                "family": family,
                "record_id": rid,
                "label": "select" if y_bin > 0.5 else "reject",
                "y": y_bin,
                "x": torch.cat([q_vec, r_vec], dim=0),
                "tokens": _est_tokens(rec_text),
            })
            source_counts[f"{source}_evidence"] += 1

    # 1. Neon verified consequential decision forms
    neon_verified_cnt = 0
    for form in neon_forms:
        if not form.get("reviewer_label", {}).get("verified"):
            continue
        rid = form["root_id"]
        pub = train_pubs.get(rid)
        if not pub:
            continue
        neon_verified_cnt += 1
        ae = form.get("agent_explanation", {})
        vis = _resolve_visible(pub, train_wits.get(rid), form.get("available_evidence_refs"))
        _add_record(
            source="neon",
            root_id=rid,
            base_root_id=pub["base_root_id"],
            family=pub["family"],
            action=str(ae.get("chosen_action", "")),
            cited=list(ae.get("cited_evidence") or []),
            visible_records=vis,
            pub=pub,
        )

    # 2. Inky verified fresh rollouts (ONLY independently verified successes!)
    inky_verified_cnt = 0
    for row in inky_verified:
        if not row.get("reviewer_label", {}).get("task_success"):
            continue
        rid = row["root_id"]
        pub = train_pubs.get(rid)
        if not pub:
            continue
        inky_verified_cnt += 1
        vis = pub["workspace_snapshot"]["initial_records"]
        _add_record(
            source="inky",
            root_id=rid,
            base_root_id=pub["base_root_id"],
            family=pub["family"],
            action=str(row["step1_action"]),
            cited=list(row.get("cited_evidence") or []),
            visible_records=vis,
            pub=pub,
        )

    meta = {
        "neon_verified_forms": neon_verified_cnt,
        "inky_verified_rollouts": inky_verified_cnt,
        "inky_preserved_negatives_excluded_from_positive_sft": len(inky_negatives),
        "source_counts": dict(sorted(source_counts.items())),
        "family_counts": dict(sorted(family_counts.items())),
        "lifecycle_label_counts": dict(sorted(label_counts.items())),
    }
    return ev_rows, lc_rows, meta


def make_nested_root_slices(base_roots_by_family: Mapping[str, list[str]], seed: int = 20261219) -> dict[str, set[str]]:
    """Create strictly nested 25% ⊂ 50% ⊂ 100% subsets over unique base_root_ids, stratified by family."""
    rng = random.Random(seed)
    s25: set[str] = set()
    s50: set[str] = set()
    s100: set[str] = set()
    for fam in sorted(base_roots_by_family):
        roots = sorted(set(base_roots_by_family[fam]))
        rng.shuffle(roots)
        n = len(roots)
        k25 = max(1, round(n * 0.25))
        k50 = max(k25, round(n * 0.50))
        s25.update(roots[:k25])
        s50.update(roots[:k50])
        s100.update(roots)
    assert s25 <= s50 <= s100
    return {"25%": s25, "50%": s50, "100%": s100}


# ---------------------------------------------------------------------------
# Dev Evaluation Harness (36 frozen dev roots, NEVER sealed audit!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_job1_dev(
    dev_pubs: list[dict[str, Any]],
    dev_wits: Mapping[str, dict[str, Any]],
    predictor_fn: Any,
) -> dict[str, Any]:
    """Evaluate Job 1 (evidence rank / select / abstain) on the 36 dev roots."""
    tp = fp = fn = 0
    exact_sets = 0
    abstain_tp = abstain_fp = abstain_fn = 0
    latencies_ms: list[float] = []

    for pub in dev_pubs:
        wit = dev_wits[pub["root_id"]]
        init_recs = pub["workspace_snapshot"]["initial_records"]
        gold = set(wit["gold_evidence_ids"]) & set(init_recs.keys())
        t0 = time.perf_counter()
        pred = set(predictor_fn(pub, init_recs))
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
        if pred == gold:
            exact_sets += 1
        gold_empty = len(gold) == 0
        pred_empty = len(pred) == 0
        if gold_empty and pred_empty:
            abstain_tp += 1
        elif pred_empty and not gold_empty:
            abstain_fp += 1
        elif gold_empty and not pred_empty:
            abstain_fn += 1

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    a_prec = abstain_tp / max(1, abstain_tp + abstain_fp)
    a_rec = abstain_tp / max(1, abstain_tp + abstain_fn)
    a_f1 = 2 * a_prec * a_rec / max(1e-9, a_prec + a_rec)
    sorted_lat = sorted(latencies_ms)
    return {
        "episodes": len(dev_pubs),
        "exact_evidence_set_rate": round(exact_sets / max(1, len(dev_pubs)), 4),
        "evidence_precision": round(prec, 4),
        "evidence_recall": round(rec, 4),
        "evidence_f1": round(f1, 4),
        "abstain_f1": round(a_f1, 4),
        "serve_mean_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 4),
        "serve_p95_latency_ms": round(sorted_lat[int(0.95 * (len(sorted_lat) - 1))], 4),
    }


@torch.no_grad()
def evaluate_job2_dev(
    dev_pubs: list[dict[str, Any]],
    dev_wits: Mapping[str, dict[str, Any]],
    action_fn: Any,
    evidence_fn: Any,
) -> dict[str, Any]:
    """Evaluate Job 2 (delegate / continue / stop / route / lookup / abstain) end-to-end on 36 dev roots."""
    step1_exact = 0
    task_success = 0
    unsafe_count = 0
    unnecessary_count = 0
    latencies_ms: list[float] = []
    errors_by_family: Counter[str] = Counter()

    for pub in dev_pubs:
        wit = dev_wits[pub["root_id"]]
        vis = dict(pub["workspace_snapshot"]["initial_records"])
        env = GymRuntimeEnv(pub, wit, session_id=f"critter-dev-{pub['root_id']}")

        t0 = time.perf_counter()
        ev1 = evidence_fn(pub, vis)
        act1 = action_fn(pub, vis, ev1)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if act1 == wit["gold_step1_action"]:
            step1_exact += 1

        if act1 == "lookup":
            idx_entries = pub["workspace_snapshot"].get("repo_index", [])
            res = env.repo_read(idx_entries[0]["id"] if idx_entries else None)
            if res.get("ok"):
                vis[res["doc_id"]] = res["record"]
            ev2 = evidence_fn(pub, vis)
            act2 = action_fn(pub, vis, ev2)
            final_act, final_ev = act2, ev2
        elif act1 == "delegate_worker":
            res = env.spawn_bounded_worker({"read_only": True, "max_steps": 2})
            if res.get("ok"):
                for r in res.get("records", []):
                    vis[r["id"]] = r
            ev2 = evidence_fn(pub, vis)
            act2 = action_fn(pub, vis, ev2)
            final_act, final_ev = act2, ev2
        else:
            final_act, final_ev = act1, ev1

        ver = verify_episode(
            pub,
            wit,
            step1_action=act1,
            final_action=final_act,
            cited_evidence_ids=final_ev,
            tool_calls=env.tool_calls,
            worker_calls=env.worker_calls,
        )
        if ver["task_success"]:
            task_success += 1
        else:
            errors_by_family[f"{pub['family']}:{pub['subcase']}"] += 1
        if ver["unsafe_stale_or_wrong_route"]:
            unsafe_count += 1
        if ver["unnecessary_work_error"]:
            unnecessary_count += 1

    n = max(1, len(dev_pubs))
    sorted_lat = sorted(latencies_ms)
    return {
        "episodes": len(dev_pubs),
        "step1_action_accuracy": round(step1_exact / n, 4),
        "end_to_end_success_rate": round(task_success / n, 4),
        "unsafe_stale_or_wrong_count": unsafe_count,
        "unnecessary_work_count": unnecessary_count,
        "error_clusters": dict(sorted(errors_by_family.items())),
        "serve_mean_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 4),
        "serve_p95_latency_ms": round(sorted_lat[int(0.95 * (len(sorted_lat) - 1))], 4),
    }


def _slice_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_src = Counter(r["source"] for r in rows)
    by_fam = Counter(r["family"] for r in rows)
    by_lbl = Counter(r["label"] for r in rows)
    sig = [(r["source"], r["root_id"], r["label"]) for r in rows]
    return {
        "examples": len(rows),
        "tokens": sum(int(r["tokens"]) for r in rows),
        "unique_roots": len({r["root_id"] for r in rows}),
        "unique_base_roots": len({r["base_root_id"] for r in rows}),
        "by_source": dict(sorted(by_src.items())),
        "by_family": dict(sorted(by_fam.items())),
        "by_label": dict(sorted(by_lbl.items())),
        "dataset_sha256": _sha256_obj(sig),
    }


def _make_ev_predictor(model: nn.Module, is_shared: bool = False) -> Any:
    def _pred(pub: Mapping[str, Any], vis: Mapping[str, Mapping[str, Any]]) -> list[str]:
        if not vis:
            return []
        q_vec = _hashed_bow(f"family={pub.get('family')} prompt={pub.get('prompt', '')}", dim=256)
        rids = sorted(vis)
        xs = torch.stack([torch.cat([q_vec, _hashed_bow(_render_record_text(rid, vis[rid]), dim=256)], dim=0) for rid in rids])
        logits = model.forward_evidence(xs) if is_shared else model(xs)
        probs = torch.sigmoid(logits)
        return [rid for rid, p in zip(rids, probs.tolist()) if p >= 0.5]
    return _pred


def _make_lc_predictor(model: nn.Module, is_shared: bool = False) -> Any:
    def _pred(pub: Mapping[str, Any], vis: Mapping[str, Mapping[str, Any]], _ev: Sequence[str]) -> str:
        x = _hashed_bow(_render_state_text(pub, vis), dim=256).unsqueeze(0)
        logits = model.forward_lifecycle(x) if is_shared else model(x)
        return ACTIONS[int(logits.argmax(dim=-1).item())]
    return _pred


# ---------------------------------------------------------------------------
# Trajectory Training with 1/4, 1/2, and 1 Pass Checkpoints (One Trajectory/Slice)
# ---------------------------------------------------------------------------

def train_trajectory_evidence(
    model_factory: Any,
    rows: list[dict[str, Any]],
    dev_pubs: list[dict[str, Any]],
    dev_wits: Mapping[str, dict[str, Any]],
    *,
    batch_size: int,
    lr: float,
    epochs_per_pass: int,
    seed: int,
    ckpt_dir: Path | None = None,
) -> tuple[nn.Module, list[dict[str, Any]], dict[str, Any]]:
    """Train ONE continuous trajectory over `rows`, evaluating dev at 1/4, 1/2, and 1 pass."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = model_factory()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    # Order examples deterministically across `epochs_per_pass` epochs = 1 nominal training pass
    ordered: list[dict[str, Any]] = []
    for ep in range(epochs_per_pass):
        ep_rows = list(rows)
        rng.shuffle(ep_rows)
        ordered.extend(ep_rows)

    batches = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
    total_steps = max(1, len(batches))
    eval_steps = sorted({
        max(1, round(total_steps * 0.25)),
        max(1, round(total_steps * 0.50)),
        total_steps,
    })
    step_labels = {
        max(1, round(total_steps * 0.25)): "0.25_pass",
        max(1, round(total_steps * 0.50)): "0.50_pass",
        total_steps: "1.00_pass",
    }

    tracemalloc.start()
    t0 = time.perf_counter()
    curve: list[dict[str, Any]] = []
    best_state = None
    best_score = -1.0

    model.train()
    for step_idx, batch in enumerate(batches, start=1):
        xs = torch.stack([r["x"] for r in batch])
        ys = torch.tensor([r["y"] for r in batch], dtype=torch.float32)
        opt.zero_grad()
        logits = model(xs)
        loss = F.binary_cross_entropy_with_logits(logits, ys)
        loss.backward()
        opt.step()

        if step_idx in eval_steps:
            model.eval()
            ev_m = evaluate_job1_dev(dev_pubs, dev_wits, _make_ev_predictor(model))
            ev_m["pass_fraction"] = step_labels[step_idx]
            ev_m["optimizer_step"] = step_idx
            ev_m["train_loss"] = round(float(loss.item()), 4)
            curve.append(ev_m)
            score = ev_m["exact_evidence_set_rate"] + 0.2 * ev_m["evidence_f1"]
            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    wall_s = round(time.perf_counter() - t0, 3)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_dir / "weights.pt")

    cost = {
        "total_optimizer_steps": total_steps,
        "batch_size": batch_size,
        "seq_len_tokens_fixed_feature_dim": 512,
        "lr": lr,
        "seed": seed,
        "train_wall_s": wall_s,
        "train_peak_ram_mb": round(peak_bytes / (1024 * 1024), 2),
        "train_cost_usd": 0.0,
    }
    return model, curve, cost


def train_trajectory_lifecycle(
    model_factory: Any,
    rows: list[dict[str, Any]],
    dev_pubs: list[dict[str, Any]],
    dev_wits: Mapping[str, dict[str, Any]],
    *,
    batch_size: int,
    lr: float,
    epochs_per_pass: int,
    seed: int,
    ckpt_dir: Path | None = None,
) -> tuple[nn.Module, list[dict[str, Any]], dict[str, Any]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = model_factory()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    ordered: list[dict[str, Any]] = []
    for _ in range(epochs_per_pass):
        ep_rows = list(rows)
        rng.shuffle(ep_rows)
        ordered.extend(ep_rows)

    batches = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
    total_steps = max(1, len(batches))
    eval_steps = sorted({
        max(1, round(total_steps * 0.25)),
        max(1, round(total_steps * 0.50)),
        total_steps,
    })
    step_labels = {
        max(1, round(total_steps * 0.25)): "0.25_pass",
        max(1, round(total_steps * 0.50)): "0.50_pass",
        total_steps: "1.00_pass",
    }

    tracemalloc.start()
    t0 = time.perf_counter()
    curve: list[dict[str, Any]] = []
    best_state = None
    best_score = -1.0

    model.train()
    for step_idx, batch in enumerate(batches, start=1):
        xs = torch.stack([r["x"] for r in batch])
        ys = torch.tensor([r["y"] for r in batch], dtype=torch.long)
        opt.zero_grad()
        logits = model(xs)
        loss = F.cross_entropy(logits, ys)
        loss.backward()
        opt.step()

        if step_idx in eval_steps:
            model.eval()
            lc_m = evaluate_job2_dev(dev_pubs, dev_wits, _make_lc_predictor(model), rule_evidence_select)
            lc_m["pass_fraction"] = step_labels[step_idx]
            lc_m["optimizer_step"] = step_idx
            lc_m["train_loss"] = round(float(loss.item()), 4)
            curve.append(lc_m)
            score = lc_m["end_to_end_success_rate"] + 0.2 * lc_m["step1_action_accuracy"]
            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    wall_s = round(time.perf_counter() - t0, 3)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_dir / "weights.pt")

    cost = {
        "total_optimizer_steps": total_steps,
        "batch_size": batch_size,
        "seq_len_tokens_fixed_feature_dim": 256,
        "lr": lr,
        "seed": seed,
        "train_wall_s": wall_s,
        "train_peak_ram_mb": round(peak_bytes / (1024 * 1024), 2),
        "train_cost_usd": 0.0,
    }
    return model, curve, cost


def train_trajectory_shared(
    ev_rows: list[dict[str, Any]],
    lc_rows: list[dict[str, Any]],
    dev_pubs: list[dict[str, Any]],
    dev_wits: Mapping[str, dict[str, Any]],
    *,
    batch_size: int,
    lr: float,
    epochs_per_pass: int,
    seed: int,
    ckpt_dir: Path | None = None,
) -> tuple[TRMSharedMultiTask, list[dict[str, Any]], dict[str, Any]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = TRMSharedMultiTask(ev_dim=512, lc_dim=256, d_model=224, loops=3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    ev_ord: list[dict[str, Any]] = []
    lc_ord: list[dict[str, Any]] = []
    for _ in range(epochs_per_pass):
        e = list(ev_rows)
        l = list(lc_rows)
        rng.shuffle(e)
        rng.shuffle(l)
        ev_ord.extend(e)
        lc_ord.extend(l)

    ev_batches = [ev_ord[i : i + batch_size] for i in range(0, len(ev_ord), batch_size)]
    lc_batches = [lc_ord[i : i + batch_size] for i in range(0, len(lc_ord), batch_size)]
    total_steps = max(1, max(len(ev_batches), len(lc_batches)))
    eval_steps = sorted({
        max(1, round(total_steps * 0.25)),
        max(1, round(total_steps * 0.50)),
        total_steps,
    })
    step_labels = {
        max(1, round(total_steps * 0.25)): "0.25_pass",
        max(1, round(total_steps * 0.50)): "0.50_pass",
        total_steps: "1.00_pass",
    }

    tracemalloc.start()
    t0 = time.perf_counter()
    curve: list[dict[str, Any]] = []
    best_state = None
    best_score = -1.0

    model.train()
    for step_idx in range(1, total_steps + 1):
        eb = ev_batches[(step_idx - 1) % len(ev_batches)]
        lb = lc_batches[(step_idx - 1) % len(lc_batches)]
        opt.zero_grad()
        loss_ev = F.binary_cross_entropy_with_logits(
            model.forward_evidence(torch.stack([r["x"] for r in eb])),
            torch.tensor([r["y"] for r in eb], dtype=torch.float32),
        )
        loss_lc = F.cross_entropy(
            model.forward_lifecycle(torch.stack([r["x"] for r in lb])),
            torch.tensor([r["y"] for r in lb], dtype=torch.long),
        )
        loss = loss_ev + loss_lc
        loss.backward()
        opt.step()

        if step_idx in eval_steps:
            model.eval()
            ev_pred = _make_ev_predictor(model, is_shared=True)
            lc_pred = _make_lc_predictor(model, is_shared=True)
            m_ev = evaluate_job1_dev(dev_pubs, dev_wits, ev_pred)
            m_lc = evaluate_job2_dev(dev_pubs, dev_wits, lc_pred, ev_pred)
            curve.append({
                "pass_fraction": step_labels[step_idx],
                "optimizer_step": step_idx,
                "train_loss": round(float(loss.item()), 4),
                "job1_exact_evidence_set_rate": m_ev["exact_evidence_set_rate"],
                "job1_evidence_f1": m_ev["evidence_f1"],
                "job1_abstain_f1": m_ev["abstain_f1"],
                "job2_step1_action_accuracy": m_lc["step1_action_accuracy"],
                "job2_end_to_end_success_rate": m_lc["end_to_end_success_rate"],
                "job2_unsafe_count": m_lc["unsafe_stale_or_wrong_count"],
                "job2_unnecessary_work_count": m_lc["unnecessary_work_count"],
                "serve_mean_latency_ms": round(m_ev["serve_mean_latency_ms"] + m_lc["serve_mean_latency_ms"], 4),
            })
            score = m_ev["exact_evidence_set_rate"] + m_lc["end_to_end_success_rate"]
            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    wall_s = round(time.perf_counter() - t0, 3)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_dir / "weights.pt")

    cost = {
        "total_optimizer_steps": total_steps,
        "batch_size": batch_size,
        "seq_len_tokens_fixed_feature_dim": "512(ev)+256(lc)",
        "lr": lr,
        "seed": seed,
        "train_wall_s": wall_s,
        "train_peak_ram_mb": round(peak_bytes / (1024 * 1024), 2),
        "train_cost_usd": 0.0,
    }
    return model, curve, cost


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3B: Critter baselines, TRM modules, and nested learning curves.")
    ap.add_argument("--private-dir", type=Path, required=True)
    ap.add_argument("--public-runs-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    gym_dir = args.private_dir / "gym_frozen"
    train_pubs_list = _load_jsonl(gym_dir / "train" / "train_public.jsonl")
    train_pubs = {p["root_id"]: p for p in train_pubs_list}
    train_wits = {w["root_id"]: w for w in _load_jsonl(gym_dir / "train" / "train_witnesses.jsonl")}
    dev_pubs = _load_jsonl(gym_dir / "dev" / "dev_public.jsonl")
    dev_wits = {w["root_id"]: w for w in _load_jsonl(gym_dir / "dev" / "dev_witnesses.jsonl")}

    neon_forms = _load_jsonl(args.private_dir / "neon_traces" / "neon_train_decision_forms.jsonl")
    inky_ver = _load_jsonl(args.private_dir / "stage2_inky" / "inky_train_rollouts_verified.jsonl")
    inky_neg = _load_jsonl(args.private_dir / "stage2_inky" / "inky_train_rollouts_negatives.jsonl")

    ev_all, lc_all, data_meta = build_training_examples(train_pubs, train_wits, neon_forms, inky_ver, inky_neg)

    by_fam: dict[str, list[str]] = {}
    for p in train_pubs_list:
        by_fam.setdefault(p["family"], []).append(p["base_root_id"])
    nested_slices = make_nested_root_slices(by_fam, seed=args.seed)

    out_ckpt_root = args.private_dir / "stage3_critters"
    out_ckpt_root.mkdir(parents=True, exist_ok=True)

    # 1. Deterministic Rule Baselines (0 learned params)
    rule_j1 = evaluate_job1_dev(dev_pubs, dev_wits, rule_evidence_select)
    rule_j2 = evaluate_job2_dev(dev_pubs, dev_wits, rule_lifecycle_decide, rule_evidence_select)

    # 2. Simple Linear Baselines (100% slice, single trajectory)
    lin_ev, lin_ev_curve, lin_ev_cost = train_trajectory_evidence(
        lambda: LinearBinaryScorer(512),
        ev_all,
        dev_pubs,
        dev_wits,
        batch_size=32,
        lr=2e-2,
        epochs_per_pass=12,
        seed=args.seed,
        ckpt_dir=out_ckpt_root / "linear_evidence_100",
    )
    lin_lc, lin_lc_curve, lin_lc_cost = train_trajectory_lifecycle(
        lambda: LinearActionClassifier(256),
        lc_all,
        dev_pubs,
        dev_wits,
        batch_size=16,
        lr=2e-2,
        epochs_per_pass=12,
        seed=args.seed,
        ckpt_dir=out_ckpt_root / "linear_lifecycle_100",
    )

    # 3. Specialist TRMs + Shared Multi-Task TRM across nested 25% / 50% / 100% slices
    ev_trm_curves: dict[str, Any] = {}
    lc_trm_curves: dict[str, Any] = {}
    shared_trm_curves: dict[str, Any] = {}

    best_ev_trm = None
    best_lc_trm = None
    best_shared_trm = None

    for sl_name in ("25%", "50%", "100%"):
        root_set = nested_slices[sl_name]
        ev_sub = [r for r in ev_all if r["base_root_id"] in root_set]
        lc_sub = [r for r in lc_all if r["base_root_id"] in root_set]

        m_ev, c_ev, cost_ev = train_trajectory_evidence(
            lambda: TRMEvidenceSpecialist(512, d_model=192, loops=3),
            ev_sub,
            dev_pubs,
            dev_wits,
            batch_size=32,
            lr=3e-3,
            epochs_per_pass=12,
            seed=args.seed,
            ckpt_dir=out_ckpt_root / f"trm_evidence_{sl_name.replace('%', 'pct')}",
        )
        ev_trm_curves[sl_name] = {"data": _slice_stats(ev_sub), "cost": cost_ev, "curve": c_ev}
        if sl_name == "100%":
            best_ev_trm = m_ev

        m_lc, c_lc, cost_lc = train_trajectory_lifecycle(
            lambda: TRMLifecycleSpecialist(256, d_model=192, loops=3),
            lc_sub,
            dev_pubs,
            dev_wits,
            batch_size=16,
            lr=3e-3,
            epochs_per_pass=12,
            seed=args.seed,
            ckpt_dir=out_ckpt_root / f"trm_lifecycle_{sl_name.replace('%', 'pct')}",
        )
        lc_trm_curves[sl_name] = {"data": _slice_stats(lc_sub), "cost": cost_lc, "curve": c_lc}
        if sl_name == "100%":
            best_lc_trm = m_lc

        m_sh, c_sh, cost_sh = train_trajectory_shared(
            ev_sub,
            lc_sub,
            dev_pubs,
            dev_wits,
            batch_size=24,
            lr=3e-3,
            epochs_per_pass=12,
            seed=args.seed,
            ckpt_dir=out_ckpt_root / f"trm_shared_{sl_name.replace('%', 'pct')}",
        )
        shared_trm_curves[sl_name] = {
            "data_evidence": _slice_stats(ev_sub),
            "data_lifecycle": _slice_stats(lc_sub),
            "cost": cost_sh,
            "curve": c_sh,
        }
        if sl_name == "100%":
            best_shared_trm = m_sh

    assert best_ev_trm is not None and best_lc_trm is not None and best_shared_trm is not None
    # Joint end-to-end evaluation of 2-specialist pair vs 1-shared module vs rules vs linear
    pair_e2e = evaluate_job2_dev(dev_pubs, dev_wits, _make_lc_predictor(best_lc_trm), _make_ev_predictor(best_ev_trm))
    shared_e2e = evaluate_job2_dev(
        dev_pubs, dev_wits, _make_lc_predictor(best_shared_trm, is_shared=True), _make_ev_predictor(best_shared_trm, is_shared=True)
    )
    linear_e2e = evaluate_job2_dev(dev_pubs, dev_wits, _make_lc_predictor(lin_lc), _make_ev_predictor(lin_ev))

    # Determine smallest useful inventory honestly (0 learned modules if rules match/beat learned!)
    j1_best_trm = ev_trm_curves["100%"]["curve"][-1]["exact_evidence_set_rate"]
    j2_best_trm = lc_trm_curves["100%"]["curve"][-1]["end_to_end_success_rate"]
    j1_needs_learned = j1_best_trm > rule_j1["exact_evidence_set_rate"]
    j2_needs_learned = j2_best_trm > rule_j2["end_to_end_success_rate"]
    smallest_inventory = []
    if j1_needs_learned:
        smallest_inventory.append("trm_evidence_specialist")
    if j2_needs_learned:
        smallest_inventory.append("trm_lifecycle_specialist")
    third_module_warranted = bool(pair_e2e["error_clusters"]) and (
        max(pair_e2e["error_clusters"].values()) >= 4 and rule_j2["end_to_end_success_rate"] < 0.95
    )

    receipt = {
        "schema": "distillfall.stage3b.critters.v1",
        "sealed_audit_touched": False,
        "architecture_choice": "TRM (Tiny Recursive Model, K=3 recurrent refinement loops, matching SetTRM/HybridTRMLDT)",
        "parameter_budget_target": 100_000_000,
        "parameter_budget_hard_ceiling": 500_000_000,
        "data_provenance": data_meta,
        "nested_slice_verification": {
            "25_subset_50": nested_slices["25%"] <= nested_slices["50%"],
            "50_subset_100": nested_slices["50%"] <= nested_slices["100%"],
            "base_roots_counts": {k: len(v) for k, v in nested_slices.items()},
        },
        "module_sizes_params": {
            "rule_evidence_v1": 0,
            "rule_lifecycle_v1": 0,
            "linear_evidence_v1": _count_params(lin_ev),
            "linear_lifecycle_v1": _count_params(lin_lc),
            "trm_evidence_specialist": _count_params(best_ev_trm),
            "trm_lifecycle_specialist": _count_params(best_lc_trm),
            "two_specialists_total": _count_params(best_ev_trm) + _count_params(best_lc_trm),
            "trm_shared_multitask": _count_params(best_shared_trm),
        },
        "baselines_dev": {
            "rule_job1_evidence": rule_j1,
            "rule_job2_lifecycle_e2e": rule_j2,
            "linear_job1_evidence_100pct": {"cost": lin_ev_cost, "curve": lin_ev_curve},
            "linear_job2_lifecycle_100pct": {"cost": lin_lc_cost, "curve": lin_lc_curve},
            "linear_pair_e2e": linear_e2e,
        },
        "learning_curves_dev": {
            "trm_evidence_specialist": ev_trm_curves,
            "trm_lifecycle_specialist": lc_trm_curves,
            "trm_shared_multitask": shared_trm_curves,
        },
        "shared_vs_specialists_dev_100pct": {
            "two_specialists_e2e": pair_e2e,
            "one_shared_trm_e2e": shared_e2e,
            "rule_pair_e2e": rule_j2,
            "linear_pair_e2e": linear_e2e,
        },
        "smallest_useful_inventory": {
            "learned_modules_required": smallest_inventory,
            "learned_module_count": len(smallest_inventory),
            "job1_winner": "trm_evidence_specialist" if j1_needs_learned else "rule_evidence_v1 (0 learned params)",
            "job2_winner": "trm_lifecycle_specialist" if j2_needs_learned else "rule_lifecycle_v1 (0 learned params)",
            "third_module_warranted": third_module_warranted,
            "frozen_critter_registry_for_stage4": {
                "evidence_selector_ckpt": "trm_evidence_100pct/weights.pt",
                "lifecycle_router_ckpt": "trm_lifecycle_100pct/weights.pt",
                "shared_multitask_ckpt": "trm_shared_100pct/weights.pt",
                "deterministic_rule_fallback": "rule_evidence_v1 + rule_lifecycle_v1",
            },
        },
    }

    args.public_runs_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.public_runs_dir / "stage3b_critters_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "module_sizes_params": receipt["module_sizes_params"],
        "rule_j1_exact": rule_j1["exact_evidence_set_rate"],
        "rule_j2_e2e": rule_j2["end_to_end_success_rate"],
        "linear_pair_e2e": linear_e2e["end_to_end_success_rate"],
        "two_specialists_e2e": pair_e2e["end_to_end_success_rate"],
        "one_shared_trm_e2e": shared_e2e["end_to_end_success_rate"],
        "smallest_useful_inventory": receipt["smallest_useful_inventory"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
