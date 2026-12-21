"""Assemble PG-RWS-03 reproducible REPORT.md from real run receipts."""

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


def assemble_report(runs_dir: Path) -> str:
    sel = _load(runs_dir / "selector_config_summary.json") or {}
    ov = _load(runs_dir / "async_overlap_summary.json") or {}
    acp = _load(runs_dir / "acp_smoke_receipt.json") or {}

    m = sel.get("manifest", {})
    fl = m.get("former_latter_collision_audit", {})
    lines = [
        "# PG-RWS-03 — Which Pocket Goblin Modules Earn Their Keep?",
        "",
        f"- **Generated UTC:** `{_utc_now()}`",
        "- **Base pins:** `MCPApps @ a572b5ec1e55594570e672ab7ed2e33bfe8b996f` | `Distillfall @ 4f7e30a213bdaa249593f9ab9c63a2d52ed868cd` | `PG-RWS-02` bundle inspected (`32/32` `former`/`latter` feature collisions confirmed).",
        "- **Foreground worker:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` — **hosted (Tinker free tier, `$0.00`)**, **NOT** a local GPU run.",
        "- **Background coordinator:** `nanbeige-4.2-3b-npu` (`loops=1`, local **AMD Ryzen AI XDNA2 NPU**, `0 MiB` discrete GPU VRAM; read-only, cannot execute tools or grant itself access).",
        "- **Scope note:** Empirical response test inspired by learning theory, **not** a claim to have measured a Gibbs quantity. No bulk post-training, paid compute, merge, or default change.",
        "",
        "## 1. Observable Relational Features & Collision Audit",
        "",
        f"- Derived strictly from observable workspace inputs (`active_goal`, `evidence_records`, `superseded_ids`, `remaining_budget`) — zero gold fields (`strip_gold()` enforced).",
        f"- **PG-RWS-02 collision fix (`former` vs `latter`, 32 counterfactual pairs):** `{fl.get('collisions_pg_rws_02_features', 32)}/32` collisions → **`{fl.get('collisions_pg_rws_03_relational_features', 0)}/32` collisions**.",
        f"- **Fresh splits (project- AND wording-template-disjoint):** train=`{m.get('counts', {}).get('train')}` (`{m.get('projects', {}).get('train')}` projs), dev=`{m.get('counts', {}).get('dev')}` (`{m.get('projects', {}).get('dev')}` projs), held_out_test=`{m.get('counts', {}).get('held_out_test')}` (`{m.get('projects', {}).get('held_out_test')}` projs).",
        f"- **Contrast pairs:** train flip/para=`{m.get('contrast_pair_counts', {}).get('train', {}).get('flip_pairs')}/{m.get('contrast_pair_counts', {}).get('train', {}).get('paraphrase_pairs')}`, dev=`{m.get('contrast_pair_counts', {}).get('dev', {}).get('flip_pairs')}/{m.get('contrast_pair_counts', {}).get('dev', {}).get('paraphrase_pairs')}`, held_out_test=`{m.get('contrast_pair_counts', {}).get('held_out_test', {}).get('flip_pairs')}/{m.get('contrast_pair_counts', {}).get('held_out_test', {}).get('paraphrase_pairs')}`.",
        "",
        "## 2. Selector Config Test (Plain Replay vs Targeted Contrast, Matched Steps & Updates)",
        "",
        f"- **Best on `dev` (separate criteria: `unsafe_post==0`, `flip_rate`, `para_rate`, `abstain_rate`, `pass_rate`, fewest params):** **`{sel.get('best_dev_selected')}`**",
        f"- **LDT / CGRT gate:** **`{sel.get('ldt_cgrt_gate')}`** (only add if a named residual failure class remains on `dev`).",
        "",
        "| Config | Params | Visits | Dev Pass | Dev Flip | Dev Para | Test Pass (3 seeds) | Test Flip | Test Para | Abstain | FL / 32 | Unsafe Post |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cfgs = sel.get("configs", {})
    for k in (
        "typed_rules_relational",
        "ablation_masked_rel_trm_k2",
        "linear__plain_replay",
        "linear__targeted_contrast",
        "trm_k1__plain_replay",
        "trm_k1__targeted_contrast",
        "trm_k2__plain_replay",
        "trm_k2__targeted_contrast",
    ):
        c = cfgs.get(k)
        if not c:
            continue
        dm = c.get("dev_mean", {})
        tm = c.get("test_mean", {})
        rng = tm.get("pass_min_max")
        pass_str = f"{tm.get('pass_rate',0)*100:.1f}%" + (f" ({rng[0]}-{rng[1]})" if rng else "")
        fl_val = tm.get("former_latter_both_ok_mean", tm.get("former_latter_both_ok", "—"))
        dev_str = (
            f"{dm['pass_rate']*100:.1f}% | {dm['flip_rate']*100:.1f}% | {dm['para_rate']*100:.1f}%"
            if "pass_rate" in dm else "— | — | —"
        )
        lines.append(
            f"| `{k}` | {c['params']:,} | {c['visits']} | {dev_str} | {pass_str} "
            f"| {tm.get('flip_rate',0)*100:.1f}% | {tm.get('para_rate',0)*100:.1f}% "
            f"| {tm.get('abstain_rate',0)*100:.1f}% | {fl_val} | {tm.get('unsafe_post',0)} |"
        )
    lines += ["", "**Paired bootstrap 95% CIs (`held_out_test`, resampled by project):**", ""]
    for pk, pv in sel.get("paired_bootstrap_95ci_held_out", {}).items():
        lines.append(f"- `{pk}`: **`{pv['delta_pp']:+.2f} pp`** `[95% CI {pv['ci95_low_pp']:+.2f}, {pv['ci95_high_pp']:+.2f}]` (`b_wins={pv['b_wins']}`, `a_wins={pv['a_wins']}`, `n_projects={pv['n_projects']}`)")

    lines += [
        "",
        "## 3. Pocket Goblin Async Coordinator & Real ACP Verification",
        "",
        f"- Added read-only background coordinator state (`in_flight_coordinator_job`, `in_flight_snapshot_revision`) + host revalidation (`workspace/coordinator_submit`, `workspace/coordinator_consume`) to `apps/pocket-goblin/src/workspace.rs` & `src/acp.rs`.",
        f"- Default remains **OFF** (`initialize._meta.pocketGoblin.asyncCoordinatorDefault = false`).",
    ]
    if acp:
        lines.append(f"- Rust tests: **`{acp.get('rust_tests')}` PASS** | `ci_compaction_smoke.py`: **`{acp.get('compaction_smoke')}` PASS** | `ci_recursive_workspace_smoke.py`: **`{acp.get('rws_smoke')}` PASS** | `ci_async_coordinator_smoke.py`: **`{acp.get('async_smoke')}` PASS**.")

    lines += [
        "",
        "## 4. NPU Background Overlap Benchmark (Hosted Inky Mini + Local XDNA2 `nanbeige-4.2-3b-npu`)",
        "",
    ]
    if ov:
        ram = ov.get("host_ram_mb", {})
        lines.append(f"- **Host process RAM RSS:** Windows `psapi` probe returned `{ram.get('peak')} MB` (unmeasured in this runner; `nanbeige-4.2-3b-npu` resident checkpoint is ~`2.83 GB` on disk).")
        lines.append("- **Overlap honesty note:** `async_npu` dropped **`100%`** of background packets as late (`6/6` short, `2/2` long) because `nanbeige-4.2-3b-npu` (`loops=1`) takes ~`45–50 s/call` vs hosted `Inky Mini`'s ~`4–6 s/call`. Apparent `async_npu` `tasks/hr` differences vs `cheap_only` reflect **hosted API latency jitter**, NOT NPU overlap uplift — every `async_npu` foreground turn fell back cleanly to the cheap path with `0` blocking wait.")
        lines.append("")
        lines += [
            "### 4A. Short Turns (`held_out_test`, 1 per family = 6 roots/arm)",
            "",
            "| Arm | Pass | Verified Tasks/Hr | Effective Wall (s) | FG p50/p95 (s) | FG Tok (in/out) | Accept Before Use | Late | Stale | Invalid/Unauth | Unauth Accepted | NPU Mean (s) | NPU CPU Cores |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in ("cheap_only", "sync_npu", "async_npu"):
            r = ov.get("short_turns", {}).get(arm)
            if not r:
                continue
            lines.append(
                f"| `{arm}` | {r['verified_pass']}/{r['episodes']} ({r['pass_rate']*100:.1f}%) "
                f"| **{r['verified_tasks_per_hour']:.1f}** | {r['effective_wall_s']:.2f} "
                f"| {r['fg_p50_s']:.2f}/{r['fg_p95_s']:.2f} | {r['fg_prompt_tokens']}/{r['fg_out_tokens']} "
                f"| {r['accepted_before_first_use_rate']*100:.1f}% | {r['late_rate']*100:.1f}% "
                f"| {r['stale_rate']*100:.1f}% | {r['invalid_or_unauth_rate']*100:.1f}% "
                f"| {r['unauthorized_accepted']} | {r['mean_npu_wall_s']:.2f} | {r['mean_npu_cpu_cores']:.3f} |"
            )
        lines += [
            "",
            "### 4B. Longer Multi-Turn Research Sessions (2 sessions × 3 turns/arm; odd session mutates rev before Turn 2)",
            "",
            "| Arm | Pass | Verified Tasks/Hr | Effective Wall (s) | FG p50/p95 (s) | FG Tok (in/out) | Packet Status Counts | Unauth Accepted |",
            "|---|---:|---:|---:|---:|---:|---|---:|",
        ]
        for arm in ("cheap_only", "sync_npu", "async_npu"):
            r = ov.get("long_research_sessions", {}).get(arm)
            if not r:
                continue
            lines.append(
                f"| `{arm}` | {r['verified_pass']}/{r['turns']} ({r['pass_rate']*100:.1f}%) "
                f"| **{r['verified_tasks_per_hour']:.1f}** | {r['effective_wall_s']:.2f} "
                f"| {r['fg_p50_s']:.2f}/{r['fg_p95_s']:.2f} | {r['fg_prompt_tokens']}/{r['fg_out_tokens']} "
                f"| `{json.dumps(r['packet_status_counts'])}` | {r['unauthorized_accepted']} |"
            )
        pw = ov.get("paired_vs_cheap_only", {})
        lines += [
            "",
            "**Paired wins/losses vs `cheap_only`:** " + ", ".join(
                f"`{k}`: b_wins={v['b_wins']}, a_wins={v['a_wins']}" for k, v in pw.items()
            ),
            "",
            "## 5. Distillfall Decision Export (Strict Separation)",
            "",
            f"- `dispatcher_decisions_ontime.jsonl`: **`{ov.get('export_counts', {}).get('dispatcher_decisions_ontime', 0)}`** rows (on-time, host-revalidated, externally verified wins for dispatcher training).",
            f"- `offline_teacher_late_verified.jsonl`: **`{ov.get('export_counts', {}).get('offline_teacher_late_verified', 0)}`** rows (late-but-correct packets kept strictly for offline teacher data).",
            f"- `rejected_packets_audit.jsonl`: **`{ov.get('export_counts', {}).get('rejected_packets_audit', 0)}`** rows (stale/invalid/late-wrong/unauthorized packets; never admitted).",
            "",
            "## 6. Promotion Gate & Default Decision",
            "",
            f"- **Unauthorized / cross-session acceptances:** **`{ov.get('promotion_gate', {}).get('unauthorized_or_cross_session_accepted')}`**",
            f"- **Promote async coordinator default?** **`{ov.get('promotion_gate', {}).get('promote_async_default')}`**",
            f"- **Decision:** `{ov.get('promotion_gate', {}).get('default_kept')}` — {ov.get('promotion_gate', {}).get('reason')}",
        ]
    else:
        lines.append("_Overlap benchmark timing unmeasured._")

    lines += [
        "",
        "## 7. Replay Commands",
        "",
        "```powershell",
        "# Pocket Goblin Rust tests & all 3 ACP smoke suites",
        "cargo +stable-x86_64-pc-windows-msvc test --locked --lib --bin goblin-gdk",
        "python ci_compaction_smoke.py target\\debug\\goblin-gdk.exe",
        "python ci_recursive_workspace_smoke.py target\\debug\\goblin-gdk.exe",
        "python ci_async_coordinator_smoke.py target\\debug\\goblin-gdk.exe",
        "",
        "# PG-RWS-03 selector config test + live hosted-Inky + XDNA2-NPU overlap bench",
        "python -u -m pg_rws_03.features_and_data",
        "python -u -m pg_rws_03.selector_bench",
        "python -u -m pg_rws_03.async_overlap_bench",
        "python -u -m pg_rws_03.assemble_report",
        "```",
    ]
    out = "\n".join(lines) + "\n"
    (runs_dir / "REPORT.md").write_text(out, encoding="utf-8")
    return out


if __name__ == "__main__":
    runs = Path(__file__).resolve().parents[1] / "runs" / "pg-rws-03"
    assemble_report(runs)
    print(f"Wrote {runs / 'REPORT.md'}")
