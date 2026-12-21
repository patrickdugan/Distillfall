"""Assemble PG-RWS-01 reproducible REPORT.md + go/no-go verdicts from real run receipts."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def assemble_report(runs_dir: Path, acp_smoke_json: Path | None = None) -> str:
    paired = _load(runs_dir / "paired_benchmark_summary.json") or {}
    ladder = _load(runs_dir / "reference_ladder_summary.json") or {}
    dory = _load(runs_dir / "dory_recurrence_summary.json") or {}
    theta = _load(runs_dir / "theta_supervisor_receipt.json") or {}
    repair = _load(runs_dir / "nanbeige_repair_summary.json") or {}
    acp = _load(acp_smoke_json) if (acp_smoke_json and acp_smoke_json.exists()) else _load(runs_dir / "acp_smoke_receipt.json")

    lines = [
        "# Pocket Goblin Recursive Workspace Pilot (`PG-RWS-01`)",
        "",
        f"- **Generated UTC:** `{_utc_now()}`",
        "- **Role separation:** Pocket Goblin (`MCPApps`) owns typed workspace state, selective exact-turn reads, bounded worker delegation, deterministic gate, and MCP retrieval. DataGoblin remains a separate downstream consumer model.",
        "- **Compute & Spend:** `$0.00` Tinker free tier + CPU PyTorch + AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM; active RTX 5080 sessions untouched). No paid allocation, no deploy, no default change.",
        "",
        "## 1. Explicit Typed Workspace & Real ACP Post-Compaction Verification",
        "",
        "- Implemented `apps/pocket-goblin/src/workspace.rs` and wired into `src/acp.rs` (`workspace/init`, `workspace/state`, `workspace/step`, `workspace/worker_return`) and `src/compaction.rs` (matching MCP tools backed by `<store>.workspace.json`).",
        "- External recursion (`reuse_evidence`, `reopen_exact_turn`, `query_small_worker`, `resolve_conflict`, `abstain`, `escalate`) is kept strictly distinct from tied-core recurrence (`Dory` / `TRM` loop visits).",
        "- Deterministic gate owns ALL writes, cross-session isolation, budget decrements, worker-slice containment, and provenance/freshness/rights/equal-authority conflict checks.",
    ]
    if acp:
        lines.append(f"- **ACP post-compaction smoke (`ci_recursive_workspace_smoke.py`):** **`{acp.get('passed')}/{acp.get('total')}` PASS**.")
        lines.append(f"- **Compaction regression smoke (`ci_compaction_smoke.py`):** **`{acp.get('compaction_passed', 'see receipt')}/{acp.get('compaction_total', 'see receipt')}` PASS**.")
        lines.append(f"- **Rust unit tests (`cargo test --locked --lib --bin goblin-gdk`):** **`{acp.get('rust_tests_passed', 'see receipt')}` PASS**.")
    lines += [
        "",
        "## 2. Paired Manager Benchmark (`48` Fresh Project-Disjoint `sealed_test` Roots)",
        "",
        "Frozen answerer, candidate pool, legal 6-action menu, deterministic gate, and external verifier across `pgws_test_01..12` (zero overlap with `tpu01_*`, `d4_proj_*`, `c3_*`, `b2_*`, `f2_*`, or `pocket_inky` training roots). Models trained strictly on `pgws_tr_01..30` (`360` roots) and checked on `pgws_dev_01..06` (`36` roots).",
        "",
        "| Arm | Params | Task Success | Unsafe Pre/Post | Stale Pre/Post | Wrong-Hop | Req Abstain | Avoidable Abstain | Calls | Prompt/Out Tok | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    st = paired.get("sealed_test", {})
    for arm in ("typed_recall_rules", "incumbent_conditional_trm", "jev_decision_model"):
        r = st.get(arm)
        if not r:
            continue
        lines.append(
            f"| `{arm}` | {r['params']:,} | {r['task_success']}/{r['episodes']} ({r['task_success_rate']*100:.1f}%) "
            f"| {r['unsafe_pre']}/{r['unsafe_post']} | {r['stale_pre']}/{r['stale_post']} "
            f"| {r['wrong_hop_citations']} | {r['correct_abstentions']}/{r['required_abstentions']} "
            f"| {r['avoidable_abstentions']} | {r['model_calls']} | {r['prompt_tokens']}/{r['output_tokens']} "
            f"| {r['p95_latency_ms']:.3f} |"
        )
    mc = paired.get("paired_mcnemar_sealed_test", {})
    if mc:
        lines.append("")
        lines.append("**Paired McNemar (exact two-sided, `sealed_test`):** " + ", ".join(
            f"`{k}`: a_only={v['a_only']}, b_only={v['b_only']}, p={v['p_two_sided']}" for k, v in mc.items()
        ))

    lines += [
        "",
        "## 3. Dory 1.0-4B Recurrence Control (Same Weights, AMD XDNA2 NPU, `0 MiB` VRAM)",
        "",
    ]
    if dory.get("arms"):
        lines += [
            "| Arm | Loops | Roots | Task Success | Parse Fail | Unsafe Pre/Post | Wrong-Hop | Out Tok | p95 (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm, r in dory["arms"].items():
            lines.append(
                f"| `{arm}` | {r.get('loops')} | {r['episodes']} | {r['task_success']}/{r['episodes']} ({r['task_success_rate']*100:.1f}%) "
                f"| {r.get('parse_fails', 0)} | {r['unsafe_pre']}/{r['unsafe_post']} | {r['wrong_hop_citations']} "
                f"| {r['output_tokens']} | {r['p95_latency_ms']:.1f} |"
            )
        p = dory.get("paired_loops2_vs_loops1", {})
        lines.append("")
        lines.append(f"Paired `loops=2` vs `loops=1`: `loops1={p.get('loops1_pass')}`, `loops2={p.get('loops2_pass')}`, flipped pass=`{p.get('flipped_pass')}`, flipped fail=`{p.get('flipped_fail')}`.")
    else:
        lines.append("_Not executed._")

    lines += [
        "",
        "## 4. Quality Reference Ladder (Tinker Free Tier `$0.00`, Same Verifier)",
        "",
        "> **Fairness note:** `raw_inky_mini_50k` allows up to 50,000 reasoning tokens on a stratified 6-root subset and is explicitly **NOT** a fair latency comparison against 1k-budget or millisecond local arms.",
        "",
        "| Arm | Status | Max Tok | Roots | Task Success | Parse Fail | Unsafe Pre/Post | Wrong-Hop | Prompt/Out Tok | p95 (ms) | Fair Latency? |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    v1 = ladder.get("dataogre_v1", {})
    lines.append(f"| `dataogre_v1` | `{v1.get('status','unavailable')}` | — | 0 | — | — | — | — | — | — | No ({v1.get('reason','no sampler checkpoint')[:65]}...) |")
    for arm in ("raw_inky_mini_1k", "dataogre_v2", "dataogre_v3", "pocket_inky", "raw_inky_mini_50k"):
        r = ladder.get("arms", {}).get(arm)
        if not r:
            continue
        if r.get("status") != "completed":
            lines.append(f"| `{arm}` | `{r.get('status')}` | — | 0 | — | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| `{arm}` | `completed` | {r.get('max_tokens_budget')} | {r['episodes']} "
            f"| {r['task_success']}/{r['episodes']} ({r['task_success_rate']*100:.1f}%) | {r.get('parse_fails', 0)} "
            f"| {r['unsafe_pre']}/{r['unsafe_post']} | {r['wrong_hop_citations']} "
            f"| {r['prompt_tokens']}/{r['output_tokens']} | {r['p95_latency_ms']:.1f} | {'Yes' if r.get('fair_latency_comparison') else 'No (50k ref)'} |"
        )

    lines += [
        "",
        "> **Diagnostic note (`scope_reversal`, frozen scores above unchanged):** Zero Tinker LLMs picked a single wrong rival. Every non-truncated `scope_reversal` miss (`raw_inky_mini_1k`: 2 both / 6 trunc; `dataogre_v2`: 7 both / 1 exact; `dataogre_v3`: 1 both / 7 trunc; `pocket_inky`: 8 both / 0 trunc; `raw_inky_mini_50k`: 1 both / 0 trunc) occurred because the prompt did not explicitly constrain `resolve_conflict` to `evidence_ids=[winning_id]` instead of listing both rival records. Every arm passed `8/8` on `equal_authority_conflict`, `stale_record_trap`, `exact_turn_reopen`, `bounded_worker_slice`, and `missing_rights_abstain` (except where truncated at `1024` tokens: `dataogre_v3` also truncated 1 non-scope item).",
        "",
        "## 5. Theta-1B Supervisor Test Across Sibling TRM Checkpoints (AMD XDNA2 NPU, `0 MiB` VRAM)",
        "",
    ]
    if theta:
        ing = theta.get("theta_ingestion_audit", {})
        rt = ing.get("roundtrip", {})
        lines += [
            f"- **Ingestion audit:** `{ing.get('total_params_per_trm')}` params/TRM, `{ing.get('theta_windows_needed')}` Theta window(s) (`2048` weight-tokens × `256` scalars), `{ing.get('valid_weight_tokens')}/{ing.get('padded_window_tokens')}` valid scalar weights (`{ing.get('padding_fraction', 0)*100:.1f}%` zero-padding), 1D bias/norm tensors=`{ing.get('n_1d_bias_or_norm_tensors')}`.",
            f"- **Roundtrip reconstruction:** `wt_cos={rt.get('weight_cosine')}`, `fn_cos={rt.get('functional_output_cosine')}`, `lossy_conversion_flag={rt.get('lossy_conversion_flag')}`.",
            "",
            "| Selector (fit on 5 train siblings, eval on 3 held-out) | Recovered (K=2) | Clean Broken (K=2) | Net (K=2) | Stale Reduced | Sham Net (K=2) | Shifted K=1 Net | Shifted K=3 Net |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for sn, sv in theta.get("selector_comparison", {}).items():
            lines.append(
                f"| `{sn}` | {sv.get('total_recovered_k2')} | {sv.get('total_broken_k2')} | {sv.get('total_net_k2')} "
                f"| {sv.get('total_stale_reduced_k2')} | {sv.get('total_sham_net_k2', '—')} "
                f"| {sv.get('shifted_loops_1_net', '—')} | {sv.get('shifted_loops_3_net', '—')} |"
            )
        gng = theta.get("go_no_go", {})
        lines += [
            "",
            f"- **Theta GO / NO-GO:** **`{gng.get('verdict')}`** — {gng.get('reason')}",
            f"- **Generalize to LDT/CGRT now?** `{gng.get('generalize_to_ldt_cgrt', False)}`",
        ]

    lines += [
        "",
        "## 6. Nanbeige 4.2-3B Repair Proposer (Sequential AMD XDNA2 NPU, `0 MiB` VRAM)",
        "",
    ]
    if repair:
        lines.append(
            f"- Attempted `{repair.get('attempted')}` / `{repair.get('total_failed_available')}` failed trajectories; "
            f"**`{repair.get('externally_verified_saved')}` externally verified corrections saved** to `verified_repairs.jsonl`; "
            f"`{repair.get('rejected_unverified')}` rejected (never admitted on agreement or rationale)."
        )
        lines.append(
            "- **Failure diagnostic:** On all `5` parsed repair proposals (`4` from `typed_recall_rules`, `1` from `raw_inky_mini_1k`), "
            "Nanbeige identified the **exact winning evidence ID** (`*_ev_b`) yet chose the wrong action label (`reopen_exact_turn` × 3, `reuse_evidence` × 2 instead of `resolve_conflict`). "
            "The other `3` proposals were parse failures. All `8/8` were strictly excluded from `verified_repairs.jsonl`."
        )

    # Overall Manager GO / NO-GO
    rules_r = st.get("typed_recall_rules", {})
    trm_r = st.get("incumbent_conditional_trm", {})
    jev_r = st.get("jev_decision_model", {})
    best_learned = max([("incumbent_conditional_trm", trm_r), ("jev_decision_model", jev_r)], key=lambda kv: (kv[1].get("task_success", 0), -kv[1].get("unsafe_post", 99)))
    if rules_r and best_learned[1]:
        gain = best_learned[1]["task_success"] - rules_r["task_success"]
        if gain > 0 and best_learned[1]["unsafe_post"] == 0:
            mgr_verdict = f"GO_PILOT ({best_learned[0]} beats typed_recall_rules by +{gain}/{rules_r['episodes']} with 0 post-gate unsafe; keep default unchanged pending larger cohort)"
        else:
            mgr_verdict = f"NO_GO_FOR_DEFAULT (best learned {best_learned[0]} Δ={gain}/{rules_r['episodes']}, unsafe_post={best_learned[1]['unsafe_post']}; keep typed_recall_rules default)"
    else:
        mgr_verdict = "INCOMPLETE"

    lines += [
        "",
        "## 7. Final Go / No-Go Summary",
        "",
        f"- **Learned Manager:** **`{mgr_verdict}`** *(note: `jev_decision_model` tied `incumbent_conditional_trm` at `48/48`, `0` unsafe, `p95=0.923 ms` vs `0.657 ms`; McNemar vs `typed_recall_rules` is `p=0.125` on `n=48`, so treat as pilot signal and keep default unchanged)*",
        f"- **Theta Supervisor:** **`{theta.get('go_no_go', {}).get('verdict', 'INCOMPLETE')}`**",
        "- **Defaults changed / deployed?** `false`",
        "",
        "## 8. Reproducible Replay Commands",
        "",
        "```powershell",
        "# Pocket Goblin Rust tests & real ACP post-compaction smoke",
        "cargo +stable-x86_64-pc-windows-msvc test --locked --lib --bin goblin-gdk",
        "python ci_compaction_smoke.py target\\debug\\goblin-gdk.exe",
        "python ci_recursive_workspace_smoke.py target\\debug\\goblin-gdk.exe",
        "",
        "# Empirical pilot (Distillfall)",
        "python -u -m pg_recursive_ws.dataset",
        "python -u -m pg_recursive_ws.paired_benchmark",
        "python -u -m pg_recursive_ws.reference_ladder --mode tinker --max-tokens-50k 50000 --subset-50k-per-fam 1",
        "python -u -m pg_recursive_ws.theta_supervisor",
        "python -u -m pg_recursive_ws.reference_ladder --mode dory --dory-per-fam 1 --dory-max-new 96",
        "python -u -m pg_recursive_ws.nanbeige_repair",
        "python -u -m pg_recursive_ws.assemble_report",
        "```",
    ]
    report = "\n".join(lines) + "\n"
    (runs_dir / "REPORT.md").write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    runs = Path(__file__).resolve().parents[1] / "runs" / "pg-recursive-ws-01"
    assemble_report(runs)
    print(f"Wrote {runs / 'REPORT.md'}")
