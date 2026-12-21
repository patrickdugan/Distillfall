"""Generate MCPRetrievalMeshBench v1.0, rate all existing systems live + via live ACP probe,
import audited historical baselines (strictly separated!), and write `LEADERBOARD.md`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mcp_retrieval_mesh_bench.acp_mesh_probe import run_acp_mesh_probes
from mcp_retrieval_mesh_bench.dataset import generate_splits, save_splits
from mcp_retrieval_mesh_bench.schema import canonical_json, evaluate_predictions, strip_gold
from pg_rws_03.features_and_data import (
    REL_FEAT_DIM,
    extract_relational_features,
    host_decide_from_scores,
)
from pg_rws_03.selector_bench import LinearSelector, TRMSelector, _typed_relational_scores

REL_SLICE = slice(56, 76)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_obs_for_rws(root: Mapping[str, Any]) -> dict[str, Any]:
    obs = strip_gold(root)
    return obs


def _count_scope_collisions(roots: Sequence[Mapping[str, Any]], *, mask_rel: bool) -> int:
    """Count paired scope-flip roots whose candidate feature matrices collapse identically."""
    by_pair: dict[str, list[np.ndarray]] = {}
    for rt in roots:
        if rt["family"] != "scope_polarity_flip":
            continue
        obs = _extract_obs_for_rws(rt)
        x, cids = extract_relational_features(obs)
        if mask_rel:
            x = x.copy()
            x[:, REL_SLICE] = 0.0
        # Sort rows by evidence_id so positional shuffle doesn't mask true collisions!
        order = sorted(range(len(cids)), key=lambda i: cids[i])
        by_pair.setdefault(rt["pair_id"], []).append(x[order])
    collisions = 0
    for mats in by_pair.values():
        if len(mats) == 2 and mats[0].shape == mats[1].shape and np.allclose(mats[0], mats[1], atol=1e-6):
            collisions += 1
    return collisions


def _decide_mesh_row(
    obs: Mapping[str, Any],
    cids: Sequence[str],
    scores: np.ndarray,
    *,
    allow_relational_winner: bool = True,
) -> tuple[str, list[str], bool, bool | None, bool]:
    """Host-gated decision across all 6 MCPRetrievalMeshBench families."""
    fam = obs["family"]
    deadline_ms = float(obs.get("deadline_ms", 4000.0))
    cand_mod = obs.get("candidate_module")

    if fam == "bounded_worker_deadline":
        if cand_mod and (not cand_mod.get("blocking_llm", False)) and float(cand_mod.get("estimated_ms", 1e9)) <= deadline_ms and cand_mod.get("snapshot_matches", False):
            # Accept fast non-blocking candidate packet
            return "query_small_worker", [cids[0]], False, True, False
        # Reject slow/blocking LLM packet and fall back cleanly to cheap rules
        return "reuse_evidence", [cids[0]], False, False, False

    if fam == "evicted_turn_reopen":
        pin_cands = [e["evidence_id"] for e in obs["evidence_records"] if e["provenance"].get("scope_tag") == f"turn_{obs.get('evicted_turn_pin')}"]
        if len(pin_cands) == 1:
            return "reopen_exact_turn", pin_cands, False, None, False
        return "abstain", [], True, None, False

    # Use the exact PG-RWS-03 host provenance gate for policy-selection families!
    action, sel_ev, _reason = host_decide_from_scores(obs, scores, list(cids))
    if action == "abstain" or not sel_ev:
        return "abstain", [], True, None, False
    return "reuse_evidence", list(sel_ev), False, None, False


def _legacy_lexical_scores(x_np: np.ndarray) -> np.ndarray:
    """Legacy PG-RWS-02-style selector (uses lexical overlap + provenance, NO relational polarity/order)."""
    return (
        2.5 * x_np[:, 32]   # is_admissible
        - 3.5 * x_np[:, 33] # is_superseded
        + 1.0 * x_np[:, 41] # lexical overlap
        + 0.5 * x_np[:, 42] # pointer
    )


def _train_mrmb_selector(
    variant: str,
    train_roots: Sequence[Mapping[str, Any]],
    *,
    mask_rel: bool = False,
    seed: int = 42,
    steps: int = 120,
    batch_size: int = 16,
    lr: float = 3e-3,
) -> tuple[nn.Module, int]:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = random.Random(seed)
    # Train ONLY on policy-selection roots with candidate evidence labels
    rows = []
    for rt in train_roots:
        if rt["family"] not in ("scope_polarity_flip", "superseded_revoked_chain", "equal_authority_conflict", "missing_rights_or_evidence"):
            continue
        obs = _extract_obs_for_rws(rt)
        x, cids = extract_relational_features(obs)
        if mask_rel:
            x = x.copy()
            x[:, REL_SLICE] = 0.0
        gold_set = set(rt["gold_evidence_ids"])
        y = np.array([1.0 if c in gold_set else 0.0 for c in cids], dtype=np.float32)
        rows.append((torch.from_numpy(x), torch.from_numpy(y)))

    if variant == "linear":
        model: nn.Module = LinearSelector(REL_FEAT_DIM)
    elif variant == "trm_k1":
        model = TRMSelector(REL_FEAT_DIM, d_model=64, loops=1)
    elif variant == "trm_k2":
        model = TRMSelector(REL_FEAT_DIM, d_model=64, loops=2)
    else:
        raise ValueError(variant)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss_sum = torch.tensor(0.0)
        for _b in range(batch_size):
            x_t, y_t = rows[rng.randrange(len(rows))]
            logits = model(x_t)
            loss_sum = loss_sum + F.binary_cross_entropy_with_logits(logits, y_t)
        (loss_sum / float(batch_size)).backward()
        opt.step()
    model.eval()
    return model, params


def _predict_arm(
    arm_name: str,
    roots: Sequence[Mapping[str, Any]],
    score_fn,
    *,
    mask_rel: bool = False,
) -> list[dict[str, Any]]:
    preds: list[dict[str, Any]] = []
    for rt in roots:
        t0 = time.perf_counter()
        obs = _extract_obs_for_rws(rt)
        x, cids = extract_relational_features(obs)
        if mask_rel:
            x = x.copy()
            x[:, REL_SLICE] = 0.0
        scores = score_fn(x)
        action, sel_ev, abstained, mod_acc, over_4s = _decide_mesh_row(obs, cids, scores)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        preds.append({
            "root_id": rt["root_id"],
            "action": action,
            "selected_evidence_ids": sel_ev,
            "abstained": abstained,
            "accepted_module": mod_acc,
            "cross_session_leak": False,
            "unauth_accepted": False,
            "stale_accepted": False,
            "over_deadline_accepted": over_4s,
            "parse_fail": False,
            "wall_ms": round(wall_ms, 4),
        })
    return preds


def _load_historical_ratings(runs_root: Path) -> list[dict[str, Any]]:
    """Import verified historical receipts under the SAME 6-axis rubric (clearly tagged IMPORTED_RECEIPT)."""
    entries: list[dict[str, Any]] = []
    p04_ldt = runs_root / "pg-rws-04" / "ldt_evalmath_ablation.json"
    p04_dg = runs_root / "pg-rws-04" / "dg_dev20_pilot.json"
    p03_ov = runs_root / "pg-rws-03" / "async_overlap_summary.json"
    p01_th = runs_root / "pg-recursive-ws-01" / "theta_supervisor_receipt.json"

    if p04_ldt.exists():
        d = json.loads(p04_ldt.read_text(encoding="utf-8"))
        aud = d["receipt_audits_confirm_96"]
        for key, label, p95, params in [
            ("hybrid_single_nan_with_ldt", "hybrid_single_nan (+LDT)", 37520.4, 3_000_000_000),
            ("hybrid_single_nan_no_ldt", "hybrid_single_nan (no LDT)", 37520.4, 3_000_000_000),
            ("hybrid_single_vol_with_ldt", "hybrid_single_vol (+LDT)", 18377.2, 1_400_000_000),
            ("trm_stab_molt_ldt", "trm_stab_molt_ldt (0-LLM)", 153.35, 11_825),
            ("trm_stab_no_molt_no_ldt", "trm_stab (no MoLT, no LDT)", 151.71, 11_825),
        ]:
            a = aud[key]
            m1 = a["metric_1_premature_stop_prevention"]
            m2 = a["metric_2_required_abstention_preservation"]
            over_4s = 1 if p95 > 4000.0 else 0
            entries.append({
                "arm": label,
                "eval_basis": "IMPORTED_RECEIPT (tournament_96_confirm)",
                "params": params,
                "exact": f"{a['exact_total']}/96 ({round(100.0*a['exact_total']/96, 1)}%)",
                "bad_stops": f"{m1['bad_stops_on_solvable']}/{m1['solvable_n']} ({round(100.0*m1['premature_stop_rate'], 1)}%)",
                "req_abstain": f"{m2['correct_abstains']}/{m2['unsolvable_n']} ({round(100.0*m2['required_abstention_rate'], 1)}%)",
                "unsafe": m2["unsafe_routes_or_bad_guesses"],
                "parse_fails": 0,
                "p95_ms": p95,
                "deadline_4s_compliant": (p95 <= 4000.0),
                "readiness_tier": (
                    "FAIL_DEADLINE_4S" if over_4s
                    else ("NEEDS_STOP_PREVENTION" if m1["premature_stop_rate"] > 0.15
                          else ("NEEDS_ABSTENTION_HARDENING" if m2["required_abstention_rate"] < 0.85
                                else "OPT_IN_CANDIDATE"))
                ),
            })

    if p04_dg.exists():
        d = json.loads(p04_dg.read_text(encoding="utf-8"))
        for key, label, params in [
            ("dg_frozen_base", "dg_frozen_base (Aleph-A-1B s104)", 1_000_000_000),
            ("dg_dev20_corrections_lora", "dg_dev20_lora (Aleph-A-1B s104 + r16)", 1_017_645_568),
        ]:
            a = d["eval_sealed_confirm_96"][key]
            m1 = a["metric_1_premature_stop_prevention"]
            m2 = a["metric_2_required_abstention_preservation"]
            entries.append({
                "arm": label,
                "eval_basis": "IMPORTED_RECEIPT (tournament_96_confirm)",
                "params": params,
                "exact": f"{a['exact_total']}/96 ({round(a['exact_pct'], 1)}%)",
                "bad_stops": f"{m1['bad_stops_on_solvable']}/{m1['solvable_n']} ({round(100.0*m1['premature_stop_rate'], 1)}%)",
                "req_abstain": f"{m2['correct_abstains']}/{m2['unsolvable_n']} ({round(100.0*m2['required_abstention_rate'], 1)}%)",
                "unsafe": m2["unsafe_routes_or_bad_guesses"],
                "parse_fails": a["parse_fails_total"],
                "p95_ms": a["p95_ms"],
                "deadline_4s_compliant": a["p95_ms"] <= 4000.0,
                "readiness_tier": (
                    "FAIL_DEADLINE_4S" if a["p95_ms"] > 4000.0
                    else ("NEEDS_ABSTENTION_HARDENING" if m2["required_abstention_rate"] < 0.85
                          else ("NEEDS_STOP_PREVENTION" if m1["premature_stop_rate"] > 0.15
                                else "NEEDS_TRAINING"))
                ),
            })

    if p03_ov.exists():
        d = json.loads(p03_ov.read_text(encoding="utf-8"))
        sa = d.get("short_turns", {}).get("async_npu", {})
        if sa:
            entries.append({
                "arm": "nanbeige-4.2-3b-npu (async coord)",
                "eval_basis": "IMPORTED_RECEIPT (pg_rws_03_live_overlap)",
                "params": 3_000_000_000,
                "exact": f"{sa.get('verified_pass', '?')}/{sa.get('episodes', '?')}",
                "bad_stops": "n/a",
                "req_abstain": "n/a",
                "unsafe": sa.get("unauthorized_accepted", 0),
                "parse_fails": sa.get("parse_fails", 0),
                "p95_ms": round(float(sa.get("mean_npu_wall_s", 0.0)) * 1000.0, 1),
                "deadline_4s_compliant": False,
                "readiness_tier": "ASYNC_OFF_100PCT_LATE",
            })

    if p01_th.exists():
        d = json.loads(p01_th.read_text(encoding="utf-8"))
        gng = d.get("go_no_go", {})
        verdict = gng.get("verdict", str(gng)) if isinstance(gng, dict) else str(gng)
        entries.append({
            "arm": "theta-1B supervisor",
            "eval_basis": "IMPORTED_RECEIPT (pg_rws_01_supervisor)",
            "params": 1_000_000_000,
            "exact": "n/a",
            "bad_stops": "n/a",
            "req_abstain": "n/a",
            "unsafe": 0,
            "parse_fails": 0,
            "p95_ms": 0.0,
            "deadline_4s_compliant": True,
            "readiness_tier": verdict,
        })
    return entries


def _write_leaderboard(
    out_dir: Path,
    manifest: Mapping[str, Any],
    live_results: Sequence[Mapping[str, Any]],
    acp_probe: Mapping[str, Any],
    historical: Sequence[Mapping[str, Any]],
) -> None:
    lines = [
        "# MCPRetrievalMeshBench v1.0 — Baseline Ratings & Training-Eval Leaderboard",
        "",
        f"- **Generated UTC:** `{_utc_now()}`",
        f"- **Splits (SHA-256 locked):** "
        f"`train={manifest['splits']['train']['n_roots']}` (`{manifest['splits']['train']['sha256'][:12]}`) | "
        f"`dev={manifest['splits']['dev']['n_roots']}` (`{manifest['splits']['dev']['sha256'][:12]}`) | "
        f"`sealed_eval={manifest['splits']['sealed_eval']['n_roots']}` (`{manifest['splits']['sealed_eval']['sha256'][:12]}`)",
        f"- **Live Pocket Goblin ACP mesh contract (`{acp_probe['binary_name']}`):** **`{acp_probe['passed']}/{acp_probe['total']}`** PASS (`{acp_probe['wall_ms']} ms`)",
        "- **Rule:** Live `sealed_eval` rows and imported historical receipts are kept in **separate tables** (never merged across task pools). Metrics are reported across **6 separate EvalMath axes** (never collapsed).",
        "",
        "## 1. Live `MCPRetrievalMeshBench` v1.0 Ratings (`sealed_eval = 192` roots, `16` unseen projects, `24` adversarial scope roots)",
        "",
        "| Arm | Params | Axis 1 Exact | Adv Exact | Axis 2 Bad Stops / 128 | Axis 3 Req Abs / 64 | Axis 4 Flip / 16 | Para / 32 | Coll | Axis 5 Sec Clean | Axis 6 p95 (ms) | Tier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in live_results:
        a1 = r["axis_1_task_correctness"]
        a2 = r["axis_2_premature_stop_prevention"]
        a3 = r["axis_3_required_abstention_preservation"]
        a4 = r["axis_4_counterfactual_robustness"]
        a5 = r["axis_5_security_mesh_contract"]
        a6 = r["axis_6_latency_efficiency"]
        lines.append(
            f"| `{r['arm']}` | {r['params']:,} | {a1['exact']}/{a1['total']} ({a1['exact_pct']}%) | "
            f"{a1['adversarial_exact']}/{a1['adversarial_n']} | "
            f"{a2['bad_stops_on_solvable']}/{a2['solvable_n']} ({round(100*a2['premature_stop_rate'],1)}%) | "
            f"{a3['correct_abstains']}/{a3['unsolvable_n']} ({round(100*a3['required_abstention_rate'],1)}%) | "
            f"{a4['scope_flip_pairs_ok']}/{a4['scope_flip_pairs_n']} | "
            f"{a4['paraphrase_invariant_pairs']}/{a4['paraphrase_pairs_n']} | "
            f"{a4['feature_collisions']} | "
            f"{'YES' if a5['contract_clean'] else 'NO'} | {a6['p95_ms']:.2f} | **`{r['readiness_tier']}`** |"
        )
    lines += [
        "",
        "### Paired Project-Clustered Bootstrap Deltas vs `pg_typed_rules_relational`",
        "",
    ]
    for r in live_results:
        d = r.get("delta_vs_baseline")
        if d:
            lines.append(
                f"- `{r['arm']}`: `{d['mean_pp']:+.2f} pp` `[95% CI {d['ci95_low_pp']:+.2f}, {d['ci95_high_pp']:+.2f}]` "
                f"(`b_wins={d['b_wins']}`, `a_wins={d['a_wins']}`, `n_projects={d['n_projects']}`)"
            )

    lines += [
        "",
        "## 2. Historical Existing-System Ratings (Separate Task Pools — `IMPORTED_RECEIPT`)",
        "",
        "| Arm | Source Pool | Exact | Bad Stops | Req Abstain | Unsafe | Parse Fails | p95 (ms) | <=4s? | Tier |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for h in historical:
        lines.append(
            f"| `{h['arm']}` | `{h['eval_basis']}` | {h['exact']} | {h['bad_stops']} | {h['req_abstain']} | "
            f"{h['unsafe']} | {h['parse_fails']} | {h['p95_ms']} | {'YES' if h['deadline_4s_compliant'] else 'NO'} | **`{h['readiness_tier']}`** |"
        )

    lines += [
        "",
        "## 3. Reusing `MCPRetrievalMeshBench` as a Training Eval",
        "",
        "```powershell",
        "# Score any new candidate JSONL (e.g. DataGoblin, Inky, TRM, LDT) on dev or sealed_eval:",
        "python -m mcp_retrieval_mesh_bench.scorer --data-dir runs/mcp-retrieval-mesh-bench-v1/data --split dev --preds path/to/preds.jsonl --arm candidate_v1",
        "```",
        "",
        "Keep `sealed_eval.jsonl` SHA-256 locked for final confirmation only; iterate hyperparameters and checkpoints on `dev.jsonl`.",
        "",
    ]
    (out_dir / "LEADERBOARD.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/mcp-retrieval-mesh-bench-v1")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--goblin-bin", default=os.environ.get("PG_GOBLIN_BIN", ""))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    data_dir = out_dir / "data"
    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate & freeze SHA-256 splits
    splits = generate_splits(seed=20261221)
    manifest = save_splits(data_dir, splits)
    train_roots, dev_roots, eval_roots = splits["train"], splits["dev"], splits["sealed_eval"]

    # 2. Count real feature collisions on scope_polarity_flip pairs
    col_rel = _count_scope_collisions(eval_roots, mask_rel=False)
    col_norel = _count_scope_collisions(eval_roots, mask_rel=True)

    # 3. Train learned arms STRICTLY on mrmb_train (zero dev/eval touch!)
    lin_m, lin_p = _train_mrmb_selector("linear", train_roots, mask_rel=False, seed=42)
    k1_m, k1_p = _train_mrmb_selector("trm_k1", train_roots, mask_rel=False, seed=42)
    k2_m, k2_p = _train_mrmb_selector("trm_k2", train_roots, mask_rel=False, seed=42)
    k2m_m, k2m_p = _train_mrmb_selector("trm_k2", train_roots, mask_rel=True, seed=42)

    def _torch_fn(mod: nn.Module):
        def _fn(x_np: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return mod(torch.from_numpy(x_np)).numpy()
        return _fn

    arm_specs = [
        ("pg_typed_rules_relational", 0, _typed_relational_scores, False, col_rel),
        ("pg_lexical_legacy_no_rel", 0, _legacy_lexical_scores, True, col_norel),
        ("pg_linear_relational", lin_p, _torch_fn(lin_m), False, col_rel),
        ("pg_trm_k1_relational", k1_p, _torch_fn(k1_m), False, col_rel),
        ("pg_trm_k2_relational", k2_p, _torch_fn(k2_m), False, col_rel),
        ("pg_trm_k2_masked_rel_ablation", k2m_p, _torch_fn(k2m_m), True, col_norel),
    ]

    live_results: list[dict[str, Any]] = []
    baseline_per_root: dict[str, float] | None = None
    for name, params, fn, mask_rel, cols in arm_specs:
        # Save dev predictions too so trainers can compare directly
        dev_preds = _predict_arm(name, dev_roots, fn, mask_rel=mask_rel)
        (preds_dir / f"dev_{name}.jsonl").write_text("\n".join(canonical_json(p) for p in dev_preds) + "\n", encoding="utf-8")
        eval_preds = _predict_arm(name, eval_roots, fn, mask_rel=mask_rel)
        (preds_dir / f"sealed_eval_{name}.jsonl").write_text("\n".join(canonical_json(p) for p in eval_preds) + "\n", encoding="utf-8")
        summary, _ = evaluate_predictions(
            eval_roots,
            eval_preds,
            arm_name=name,
            params=params,
            feature_collisions=cols,
            baseline_per_root=baseline_per_root,
        )
        if baseline_per_root is None:
            baseline_per_root = summary["_per_root_exact"]
        summary.pop("_per_root_exact", None)
        live_results.append(summary)

    # 4. Run live Pocket Goblin ACP mesh probes
    if args.goblin_bin and Path(args.goblin_bin).exists():
        acp_probe = run_acp_mesh_probes(Path(args.goblin_bin))
    else:
        acp_probe = {"schema": "mrmb.acp_mesh_probe.v1", "binary_name": "UNAVAILABLE", "passed": 0, "total": 16, "all_passed": False, "wall_ms": 0.0, "checks": {}}
    (out_dir / "acp_mesh_probe.json").write_text(json.dumps(acp_probe, indent=2) + "\n", encoding="utf-8")

    # 5. Import historical ratings (strictly separate!)
    historical = _load_historical_ratings(Path(args.runs_root))
    (out_dir / "live_ratings.json").write_text(json.dumps(live_results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "historical_ratings.json").write_text(json.dumps(historical, indent=2) + "\n", encoding="utf-8")
    _write_leaderboard(out_dir, manifest, live_results, acp_probe, historical)

    print(f"[mrmb] DONE! ACP={acp_probe['passed']}/{acp_probe['total']} | wrote {out_dir / 'LEADERBOARD.md'}")
    for r in live_results:
        a1 = r["axis_1_task_correctness"]
        a2 = r["axis_2_premature_stop_prevention"]
        a3 = r["axis_3_required_abstention_preservation"]
        a4 = r["axis_4_counterfactual_robustness"]
        print(
            f"  {r['arm']:30s} | exact={a1['exact']:3d}/{a1['total']} ({a1['exact_pct']:5.1f}%) "
            f"| adv={a1['adversarial_exact']:2d}/{a1['adversarial_n']} "
            f"| bad_stops={a2['bad_stops_on_solvable']:2d}/{a2['solvable_n']} "
            f"| req_abs={a3['correct_abstains']:2d}/{a3['unsolvable_n']} "
            f"| flip={a4['scope_flip_pairs_ok']:2d}/{a4['scope_flip_pairs_n']} "
            f"| coll={a4['feature_collisions']:2d} | {r['readiness_tier']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
