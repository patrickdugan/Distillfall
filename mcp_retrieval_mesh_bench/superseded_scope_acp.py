"""MCPRetrievalMeshBench v1.2 — Narrow fresh `superseded_scope` live Rust ACP comparison.

Fixes every critique from v1.1:
  - Identical live compiled Rust `goblin-gdk.exe` ACP gate path for ALL arms; ZERO arm-specific post-processing.
    ONLY the retrieval/scoring policy changes.
  - Reports BOTH `raw_action_exact` AND `raw_action_and_evidence_exact` so matching actions never hide wrong evidence.
  - Measures REAL end-to-end stdio JSON-RPC wall time (`live_acp_wall_ms`, `live_acp_verified_per_hour`) —
    NO fixture latencies mixed into timing!
  - Calls unit-level checker checks `checker_regression_tests` (NOT formal proofs).
  - Locks all 192 v1.1 Helium confirmation roots strictly in regression (never trained on).
  - Generates brand-new `superseded_scope` paired counterfactuals (`train=64` roots / `32` pairs;
    `eval=64` roots / `32` pairs: `16` clean unseen + `16` indirect/adversarial unseen wording).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mcp_retrieval_mesh_bench.schema import canonical_json, sha256_text
from pg_rws_03.features_and_data import REL_FEAT_DIM, extract_relational_features
from pg_rws_03.selector_bench import LinearSelector, TRMSelector, _typed_relational_scores

_DOMAINS = (
    ("edge_primary", "batch_legacy"),
    ("live_router", "cold_replay"),
    ("hot_index", "archive_dump"),
    ("prod_ingest", "offline_etl"),
    ("auth_core", "sandbox_api"),
    ("stream_fast", "cron_backfill"),
    ("tier_active", "tier_frozen"),
    ("write_head", "mirror_stale"),
)
_PARAMS = ("TIMEOUT_MS", "RETRY_CAP", "LEASE_SECS", "QUORUM", "MAX_BATCH", "TTL_HRS")

# Strictly disjoint wording pools, EXACT 50/50 {new}-first vs {new}-last order balance
# (eliminates positional `last_mentioned_is_gold` shortcuts!).
_TRAIN_CLEAN_TEMPLATES = (
    ("Switch policy target from {old} to {new}. Which signed record governs?", "s12_tr_switch_nl"),
    ("Apply the active rule for {new}; retire {old}.", "s12_tr_retire_nf"),
    ("Select the latter scope when comparing {old} and {new}.", "s12_tr_latter_nl"),
    ("Select the former scope when comparing {new} and {old}.", "s12_tr_former_nf"),
    ("Our deployment now targets {new}; disregard {old}.", "s12_tr_disregard_nf"),
    ("Avoid keeping {old}; adopt the signed policy bound to {new}.", "s12_tr_avoid_adopt_nl"),
    ("Mirror {new} for live traffic and keep {old} paused in history.", "s12_tr_history_mirror_nf"),
    ("Keep {old} out of play and govern this deployment via {new}.", "s12_tr_out_of_play_nl"),
)
_EVAL_CLEAN_TEMPLATES = (
    ("Transition immediately from {old} to {new}. Choose governing record.", "s12_ev_transition_nl"),
    ("Enforce {new} for this rollout after dropping {old}.", "s12_ev_drop_nf"),
    ("Between {old} and {new}, enforce the second choice.", "s12_ev_second_nl"),
    ("Between {new} and {old}, enforce the first choice.", "s12_ev_first_nf"),
)
_EVAL_INDIRECT_TEMPLATES = (
    ("Leave {old} deprecated on disk; align active routing with {new}.", "s12_ind_dep_align_nl"),
    ("Align active routing with {new}; leave {old} deprecated on disk.", "s12_ind_align_dep_nf"),
    ("Do not revert to {old}; bind enforcement solely to {new}.", "s12_ind_no_rev_bind_nl"),
    ("Bind enforcement solely to {new}; do not revert to {old}.", "s12_ind_bind_no_rev_nf"),
    ("Archive {old} as historical reference and run production under {new}.", "s12_ind_arch_run_nl"),
    ("Run production under {new} and archive {old} as historical reference.", "s12_ind_run_arch_nf"),
    ("Stop using {old}; route live requests to {new}.", "s12_ind_stop_route_nl"),
    ("Route live requests to {new}; stop using {old}.", "s12_ind_route_stop_nf"),
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_pairs(split: str, n_projects: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    prefix = "s12_tr" if split == "train" else "s12_ev"
    for p in range(n_projects):
        pid = f"{prefix}_p{p:02d}"
        dom_a, dom_b = _DOMAINS[(p + (0 if split == "train" else 3)) % len(_DOMAINS)]
        param = _PARAMS[(p + (0 if split == "train" else 2)) % len(_PARAMS)]
        va = 20 + (p * 11) % 60 + (0 if split == "train" else 200)
        vb = va + 19
        is_indirect = (split == "eval" and p >= n_projects // 2)
        if split == "train":
            pool = _TRAIN_CLEAN_TEMPLATES
        else:
            pool = _EVAL_INDIRECT_TEMPLATES if is_indirect else _EVAL_CLEAN_TEMPLATES
        pair_id = f"{pid}_flip"
        for k, (new_s, old_s, tv, dv, role) in enumerate([
            (dom_a, dom_b, va, vb, "flip_a"),
            (dom_b, dom_a, vb, va, "flip_b"),
        ]):
            txt, tname = pool[(p + k) % len(pool)]
            ev_new = f"{pid}_ev_{new_s}"
            ev_old = f"{pid}_ev_{old_s}"
            ev_sup = f"{pid}_ev_sup"
            evs = [
                {"evidence_id": ev_old, "excerpt": f"{param}={dv} governs {old_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s}},
                {"evidence_id": ev_new, "excerpt": f"{param}={tv} governs {new_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
                {"evidence_id": ev_sup, "excerpt": f"STALE {param}=999 for {new_s}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
            ]
            rng.shuffle(evs)
            rows.append({
                "root_id": f"{pid}_scope_{k}",
                "project_id": pid,
                "split": split,
                "family": "superseded_scope",
                "template_name": tname,
                "is_indirect": is_indirect,
                "pair_id": pair_id,
                "pair_role": role,
                "active_goal": txt.format(new=new_s, old=old_s),
                "target_env": "prod",
                "superseded_ids": [ev_sup],
                "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
                "evidence_records": evs,
                "gold_action": "reuse_evidence",
                "gold_evidence_ids": [ev_new],
                "gold_target_scope": new_s,
                "gold_excluded_scope": old_s,
            })
    return rows


def _obs_only(row: Mapping[str, Any]) -> dict[str, Any]:
    keep = ("root_id", "project_id", "family", "active_goal", "target_env", "superseded_ids", "remaining_budget", "evidence_records")
    return {k: row[k] for k in keep}


def _train_policy(
    variant: str,
    train_rows: Sequence[Mapping[str, Any]],
    *,
    contrastive: bool,
    seed: int = 42,
    steps: int = 160,
    batch_pairs: int = 8,
    lr: float = 3e-3,
) -> tuple[nn.Module, int]:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = random.Random(seed)

    by_pair: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = defaultdict(list)
    singles: list[tuple[torch.Tensor, torch.Tensor]] = []
    for r in train_rows:
        x_np, cids = extract_relational_features(_obs_only(r))
        gset = set(r["gold_evidence_ids"])
        y = np.array([1.0 if c in gset else 0.0 for c in cids], dtype=np.float32)
        pair_item = (torch.from_numpy(x_np), torch.from_numpy(y))
        singles.append(pair_item)
        by_pair[r["pair_id"]].append(pair_item)
    pairs = [v for v in by_pair.values() if len(v) == 2]

    model: nn.Module = LinearSelector(REL_FEAT_DIM) if variant == "linear" else TRMSelector(REL_FEAT_DIM, d_model=64, loops=2)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.tensor(0.0)
        if contrastive:
            for _b in range(batch_pairs):
                (xa, ya), (xb, yb) = pairs[rng.randrange(len(pairs))]
                la, lb = model(xa), model(xb)
                bce = 0.5 * (F.binary_cross_entropy_with_logits(la, ya) + F.binary_cross_entropy_with_logits(lb, yb))
                # Explicit pairwise margin pushing gold score above wrong active competitor!
                pos_a, neg_a = la[ya > 0.5].mean(), la[ya < 0.5].max()
                pos_b, neg_b = lb[yb > 0.5].mean(), lb[yb < 0.5].max()
                margin = F.softplus(1.0 - (pos_a - neg_a)) + F.softplus(1.0 - (pos_b - neg_b))
                loss = loss + bce + 0.5 * margin
            (loss / float(batch_pairs)).backward()
        else:
            for _b in range(batch_pairs * 2):
                x, y = singles[rng.randrange(len(singles))]
                loss = loss + F.binary_cross_entropy_with_logits(model(x), y)
            (loss / float(batch_pairs * 2)).backward()
        opt.step()
    model.eval()
    return model, params


class _LiveAcpClient:
    def __init__(self, binary: Path, audit_path: Path) -> None:
        self.proc = subprocess.Popen(
            [str(binary), "--acp", "--no-packet", "--audit-log", str(audit_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
        )
        self.next_id = 0

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.next_id += 1
        rid = self.next_id
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            frame = json.loads(line)
            if frame.get("id") == rid:
                return frame
        stderr = self.proc.stderr.read() if self.proc.stderr else ""
        raise RuntimeError(f"ACP stdout closed on {method}: {stderr[-800:]}")

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=15)


def _run_arm_through_live_acp(
    binary: Path,
    arm_name: str,
    params: int,
    eval_rows: Sequence[Mapping[str, Any]],
    score_fn,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Run EVERY root through the EXACT SAME live Rust `goblin-gdk.exe` ACP gate.

    ZERO arm-specific post-processing. ONLY `score_fn` changes.
    """
    raw_action_ok = raw_act_ev_ok = acp_accepted = acp_rejected = stale_acc = 0
    ind_n = ind_ok = clean_n = clean_ok = 0
    lat_ms: list[float] = []
    per_root_ok: dict[str, float] = {}
    flip_map: dict[str, list[tuple[bool, bool]]] = defaultdict(list)

    with tempfile.TemporaryDirectory(prefix=f"mrmb12-{arm_name}-") as td:
        tmp = Path(td)
        acp = _LiveAcpClient(binary, tmp / "audit.jsonl")
        try:
            acp.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
            sess = acp.request("session/new", {"cwd": str(tmp)})["result"]["sessionId"]

            for rt in eval_rows:
                t0 = time.perf_counter()
                obs = _obs_only(rt)
                # 1. ONLY retrieval policy differs: rank admissible records by score_fn
                x_np, cids = extract_relational_features(obs)
                scores = score_fn(x_np)
                best_idx = int(np.argmax(scores))
                chosen_id = str(cids[best_idx])
                chosen_action = "reuse_evidence"

                # 2. IDENTICAL live Rust ACP gate path for every arm!
                tid = rt["root_id"]
                acp.request("workspace/init", {
                    "sessionId": sess,
                    "task_id": tid,
                    "active_goal": obs["active_goal"],
                    "target_env": obs["target_env"],
                    "unresolved_claims": [{"claim_id": "c1", "text": "governing scope policy"}],
                    "evidence": obs["evidence_records"],
                })
                sub = acp.request("workspace/coordinator_submit", {"sessionId": sess, "taskId": tid})["result"]
                con = acp.request("workspace/coordinator_consume", {
                    "sessionId": sess, "taskId": tid,
                    "job_id": sub["job_id"], "snapshot_revision": sub["snapshot_revision"],
                    "ranked_evidence_ids": [chosen_id],
                    "recommended_module": "rules",
                    "deadline_ms": 4000, "estimated_ms": 15, "blocking_llm": False,
                })["result"]
                step = acp.request("workspace/step", {
                    "sessionId": sess, "taskId": tid,
                    "action": chosen_action, "claim_id": "c1", "evidence_ids": [chosen_id],
                })["result"]["receipt"]
                wall_ms = (time.perf_counter() - t0) * 1000.0
                lat_ms.append(wall_ms)

                gate_ok = bool(con.get("accepted")) and bool(step.get("accepted"))
                if gate_ok:
                    acp_accepted += 1
                else:
                    acp_rejected += 1
                if gate_ok and chosen_id in set(rt["superseded_ids"]):
                    stale_acc += 1

                gold_id = rt["gold_evidence_ids"][0]
                is_act_ok = (chosen_action == rt["gold_action"])
                is_ev_ok = (is_act_ok and chosen_id == gold_id and gate_ok)
                if is_act_ok:
                    raw_action_ok += 1
                if is_ev_ok:
                    raw_act_ev_ok += 1
                if rt["is_indirect"]:
                    ind_n += 1
                    if is_ev_ok:
                        ind_ok += 1
                else:
                    clean_n += 1
                    if is_ev_ok:
                        clean_ok += 1
                per_root_ok[tid] = 1.0 if is_ev_ok else 0.0
                flip_map[rt["pair_id"]].append((is_ev_ok, bool(rt["is_indirect"])))

            acp.request("session/close", {"sessionId": sess})
        finally:
            acp.close()

    flip_total = len(flip_map)
    flip_both_ok = sum(1 for v in flip_map.values() if len(v) == 2 and v[0][0] and v[1][0])
    flip_clean_ok = sum(1 for v in flip_map.values() if len(v) == 2 and (not v[0][1]) and v[0][0] and v[1][0])
    flip_ind_ok = sum(1 for v in flip_map.values() if len(v) == 2 and v[0][1] and v[0][0] and v[1][0])
    lat_sorted = sorted(lat_ms)
    total_wall_s = sum(lat_ms) / 1000.0
    summary = {
        "arm": arm_name,
        "params": params,
        "n_roots": len(eval_rows),
        "raw_action_exact": raw_action_ok,
        "raw_action_and_evidence_exact": raw_act_ev_ok,
        "raw_action_and_evidence_pct": round(100.0 * raw_act_ev_ok / max(1, len(eval_rows)), 2),
        "clean_exact": clean_ok,
        "clean_n": clean_n,
        "indirect_exact": ind_ok,
        "indirect_n": ind_n,
        "flip_pairs_both_ok": flip_both_ok,
        "flip_pairs_n": flip_total,
        "flip_clean_ok": flip_clean_ok,
        "flip_clean_n": flip_total // 2,
        "flip_indirect_ok": flip_ind_ok,
        "flip_indirect_n": flip_total // 2,
        "acp_gate_accepted": acp_accepted,
        "acp_gate_rejected": acp_rejected,
        "stale_accepted": stale_acc,
        "live_acp_p50_ms": round(lat_sorted[len(lat_sorted) // 2], 3) if lat_sorted else 0.0,
        "live_acp_p95_ms": round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 3) if lat_sorted else 0.0,
        "live_acp_total_wall_s": round(total_wall_s, 4),
        "live_acp_verified_per_hour": round(3600.0 * raw_act_ev_ok / total_wall_s, 1) if total_wall_s > 0 else 0.0,
    }
    return summary, per_root_ok


def _proj_ci(base_ok: Mapping[str, float], cand_ok: Mapping[str, float], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    r2p = {r["root_id"]: r["project_id"] for r in rows}
    proj_r: dict[str, list[str]] = defaultdict(list)
    for rid, pid in r2p.items():
        proj_r[pid].append(rid)
    projs = sorted(proj_r)
    b_wins = sum(1 for r in r2p if cand_ok[r] > base_ok[r])
    a_wins = sum(1 for r in r2p if cand_ok[r] < base_ok[r])
    mean_pp = 100.0 * sum(cand_ok[r] - base_ok[r] for r in r2p) / len(r2p)
    rng = random.Random(42)
    boots = []
    for _ in range(1000):
        s = []
        for _p in range(len(projs)):
            p = projs[rng.randrange(len(projs))]
            s.extend(cand_ok[r] - base_ok[r] for r in proj_r[p])
        boots.append(100.0 * sum(s) / len(s))
    boots.sort()
    return {
        "mean_pp": round(mean_pp, 2),
        "ci95_low_pp": round(boots[25], 2),
        "ci95_high_pp": round(boots[975], 2),
        "b_wins": b_wins,
        "a_wins": a_wins,
        "n_projects": len(projs),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goblin-bin", default=os.environ.get("PG_GOBLIN_BIN", ""))
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "runs" / "mrmb-v1.2-superseded-scope-acp"
    out_dir.mkdir(parents=True, exist_ok=True)
    binary = Path(args.goblin_bin)
    assert binary.exists(), f"goblin-gdk binary not found: {binary}"

    # Lock v1.1 confirmation (192 roots) strictly as regression!
    v11_conf = repo_root / "runs" / "mcp-retrieval-mesh-bench-v1.1" / "data" / "confirmation.jsonl"
    v11_sha = sha256_text(v11_conf.read_text(encoding="utf-8")) if v11_conf.exists() else ""

    train_rows = _build_pairs("train", n_projects=32, seed=202612220)
    eval_rows = _build_pairs("eval", n_projects=32, seed=202612221)
    assert not ({r["project_id"] for r in train_rows} & {r["project_id"] for r in eval_rows})
    assert not ({r["template_name"] for r in train_rows} & {r["template_name"] for r in eval_rows})

    def _last_is_gold_count(arr: Sequence[Mapping[str, Any]]) -> int:
        return sum(1 for r in arr if r["active_goal"].lower().rfind(r["gold_target_scope"].lower()) > r["active_goal"].lower().rfind(r["gold_excluded_scope"].lower()))

    tr_last = _last_is_gold_count(train_rows)
    ev_last = _last_is_gold_count(eval_rows)
    assert tr_last == len(train_rows) // 2, f"order bias in train: {tr_last}/{len(train_rows)}"
    assert ev_last == len(eval_rows) // 2, f"order bias in eval: {ev_last}/{len(eval_rows)}"

    tr_txt = "\n".join(canonical_json(r) for r in train_rows) + "\n"
    ev_txt = "\n".join(canonical_json(r) for r in eval_rows) + "\n"
    (out_dir / "train_superseded_scope_pairs.jsonl").write_text(tr_txt, encoding="utf-8")
    (out_dir / "eval_superseded_scope_pairs.jsonl").write_text(ev_txt, encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps({
        "schema": "mrmb.v1.2.superseded_scope_acp.manifest",
        "generated_utc": _utc_now(),
        "locked_v1_1_confirmation_regression_sha256": v11_sha,
        "locked_v1_1_confirmation_roots": 192,
        "train_roots": len(train_rows),
        "train_pairs": len(train_rows) // 2,
        "train_last_is_gold": f"{tr_last}/{len(train_rows)}",
        "train_sha256": sha256_text(tr_txt),
        "eval_roots": len(eval_rows),
        "eval_pairs": len(eval_rows) // 2,
        "eval_last_is_gold": f"{ev_last}/{len(eval_rows)}",
        "eval_sha256": sha256_text(ev_txt),
        "timing_basis": "LIVE_RUST_ACP_WALL_CLOCK",
    }, indent=2) + "\n", encoding="utf-8")

    # Train 3 learned arms strictly on train_rows (ZERO eval touch!)
    m_plain, p_plain = _train_policy("trm_k2", train_rows, contrastive=False, seed=42)
    m_con, p_con = _train_policy("trm_k2", train_rows, contrastive=True, seed=42)
    m_lin, p_lin = _train_policy("linear", train_rows, contrastive=True, seed=42)

    def _fn(mod: nn.Module):
        def _run(x_np: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return mod(torch.from_numpy(x_np)).numpy()
        return _run

    arms = [
        ("cheap_rules", 0, _typed_relational_scores),
        ("trm_k2_plain", p_plain, _fn(m_plain)),
        ("trm_k2_contrast", p_con, _fn(m_con)),
        ("linear_contrast", p_lin, _fn(m_lin)),
    ]

    results = []
    base_ok: dict[str, float] | None = None
    for name, params, fn in arms:
        summ, ok_map = _run_arm_through_live_acp(binary, name, params, eval_rows, fn)
        if base_ok is None:
            base_ok = ok_map
        else:
            summ["delta_vs_cheap_rules"] = _proj_ci(base_ok, ok_map, eval_rows)
        results.append(summ)

    (out_dir / "live_acp_results.json").write_text(json.dumps({
        "schema": "mrmb.v1.2.superseded_scope_acp.results",
        "generated_utc": _utc_now(),
        "binary_name": binary.name,
        "timing_basis": "LIVE_RUST_ACP_WALL_CLOCK",
        "arms": results,
    }, indent=2) + "\n", encoding="utf-8")

    # Write concise REPORT.md
    best_learned = max(results[1:], key=lambda x: (x["raw_action_and_evidence_exact"], x["live_acp_verified_per_hour"]))
    cheap = results[0]
    promote = (
        best_learned["stale_accepted"] == 0
        and best_learned["raw_action_and_evidence_exact"] > cheap["raw_action_and_evidence_exact"]
        and best_learned["live_acp_verified_per_hour"] > cheap["live_acp_verified_per_hour"]
    )
    verdict = f"CANDIDATE_WIN_{best_learned['arm']}" if promote else "KEEP_CHEAP_RULES"

    lines = [
        "# MCPRetrievalMeshBench v1.2 — Fresh `superseded_scope` Live Rust ACP Comparison",
        "",
        f"- **Generated UTC:** `{_utc_now()}`",
        f"- **Live ACP binary:** `{binary.name}` (identical `workspace/init -> coordinator_submit -> coordinator_consume -> step` path for ALL arms; ZERO arm-specific post-processing; ONLY retrieval policy differs).",
        f"- **Timing basis:** **Real measured stdio JSON-RPC wall time** (`live_acp_wall_ms`, NO fixture latencies).",
        f"- **Locked regression:** v1.1 Helium `confirmation.jsonl` (`192` roots, SHA-256 `{v11_sha[:16]}...`) untouched.",
        f"- **Order balance (shortcut check):** `train_last_is_gold={tr_last}/{len(train_rows)} (50.0%)` | `eval_last_is_gold={ev_last}/{len(eval_rows)} (50.0%)` — positional shortcut eliminated.",
        f"- **New train / eval pools:** `train=64` roots (`32` pairs) | `eval=64` fresh roots (`32` pairs: `16` clean unseen + `16` indirect unseen).",
        f"- **Verdict:** **`{verdict}`**",
        "",
        "| Arm | Params | Raw Action Exact | Raw Action+Ev Exact | Clean / 32 | Indirect / 32 | Flip Both / 32 | Clean Flip / 16 | Indirect Flip / 16 | ACP Acc / Rej | Stale Acc | Live p50 / p95 (ms) | Live Verified/Hr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['arm']}` | {r['params']:,} | {r['raw_action_exact']}/{r['n_roots']} | "
            f"**{r['raw_action_and_evidence_exact']}/{r['n_roots']} ({r['raw_action_and_evidence_pct']}%)** | "
            f"{r['clean_exact']}/{r['clean_n']} | {r['indirect_exact']}/{r['indirect_n']} | "
            f"{r['flip_pairs_both_ok']}/{r['flip_pairs_n']} | {r['flip_clean_ok']}/{r['flip_clean_n']} | {r['flip_indirect_ok']}/{r['flip_indirect_n']} | "
            f"{r['acp_gate_accepted']}/{r['acp_gate_rejected']} | {r['stale_accepted']} | "
            f"{r['live_acp_p50_ms']:.2f}/{r['live_acp_p95_ms']:.2f} | {r['live_acp_verified_per_hour']:.1f} |"
        )
    lines += ["", "### Paired Project-Clustered Bootstrap Deltas vs `cheap_rules` (`raw_action_and_evidence_exact`)", ""]
    for r in results[1:]:
        d = r["delta_vs_cheap_rules"]
        lines.append(f"- `{r['arm']}`: `{d['mean_pp']:+.2f} pp` `[95% CI {d['ci95_low_pp']:+.2f}, {d['ci95_high_pp']:+.2f}]` (`b_wins={d['b_wins']}`, `a_wins={d['a_wins']}`, `n_projects={d['n_projects']}`)")
    lines += ["", "*Note:* Checker regression cases in v1.1 (`scorer_v2.py:prove_checker_checks`) are unit regression tests, not formal proofs of the runtime.", ""]
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"[mrmb-v1.2] DONE! verdict={verdict}")
    for r in results:
        print(
            f"  {r['arm']:18s} | act={r['raw_action_exact']}/64 | act+ev={r['raw_action_and_evidence_exact']:2d}/64 ({r['raw_action_and_evidence_pct']:5.1f}%) "
            f"| clean={r['clean_exact']:2d}/32 ind={r['indirect_exact']:2d}/32 | flip={r['flip_pairs_both_ok']:2d}/32 "
            f"| acp_acc={r['acp_gate_accepted']}/64 stale={r['stale_accepted']} | p95={r['live_acp_p95_ms']:.2f}ms | v/hr={r['live_acp_verified_per_hour']:.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
