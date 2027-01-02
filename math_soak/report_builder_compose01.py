"""Scrubbed publication packager and Markdown report builder for INKY-COMPOSE-01."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any

from math_soak.report_builder import LOCAL_PATH_RE, _fmt_row, scrub_obj
from math_soak.report_builder_soak04 import _arith_trunc_stats


def build_compose01_report(compose_root: Path, run_dir: Path, report_path: Path) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    m_math = json.loads((compose_root / "math_v5_manifest.json").read_text(encoding="utf-8"))
    m_mrmb = json.loads((compose_root / "mrmb_fresh_manifest.json").read_text(encoding="utf-8"))
    s = json.loads((run_dir / "compose01_summary.json").read_text(encoding="utf-8"))

    for name, data in (
        ("math_v5_manifest.json", m_math),
        ("mrmb_fresh_manifest.json", m_mrmb),
        ("compose01_summary.json", s),
    ):
        (run_dir / name).write_text(json.dumps(scrub_obj(data), indent=2), encoding="utf-8")

    for jf in run_dir.glob("*.json"):
        if jf.name in ("math_v5_manifest.json", "mrmb_fresh_manifest.json", "compose01_summary.json"):
            continue
        jf.write_text(json.dumps(scrub_obj(json.loads(jf.read_text(encoding="utf-8"))), indent=2), encoding="utf-8")

    for jl in run_dir.glob("*.jsonl"):
        cleaned = [json.dumps(scrub_obj(json.loads(ln))) for ln in jl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        jl.write_text("\n".join(cleaned) + "\n", encoding="utf-8")

    bill = s["billing_and_storage"]
    ms = s["math_v5_m1536_summaries"]
    a6 = s["mrmb_fresh_all6_summaries"]
    ss = s["mrmb_fresh_ss_pairs_summaries"]
    gates = s["phase2_dual_domain_gates"]

    lines: list[str] = [
        "# INKY-COMPOSE-01: Cross-Family Retention & Adapter Composition Tournament (`Math Specialist C1` × `MRMB r=16`)",
        "",
        f"- **Generated (UTC):** `{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Base Model & LoRA Spec:** `{s['base_model']}` (`rank={s['lora_rank']}`, `train_attn=train_mlp=train_unembed=True`)",
        f"- **Banked Math Specialist (`C1_120k`):** `{s['banked_math_specialist_uri']}` (see [`adapters/math_specialist_c1_120k/MANIFEST.json`](../adapters/math_specialist_c1_120k/MANIFEST.json) & [`docs/MATH_SPECIALIST_C1_CARD.md`](MATH_SPECIALIST_C1_CARD.md))",
        f"- **Banked MRMB Specialist (`mrmb_inky_r16_bal`):** `{s['banked_mrmb_specialist_uri']}`",
        f"- **Verdict:** **`{s['final_verdict']}`** (Winning composed arm: `{s['winning_composed_arm']}`, Persisted URI: `{s['persisted_composed_uri']}`)",
        f"- **Official MRMB `confirmation.jsonl` (`192` roots):** Strictly sealed & untouched (`{s['confirmation_192_sealed_and_untouched']}`).",
        f"- **Measured Tinker API Spend:** `${bill['delta_estimated_cost_usd']:.4f}` USD (checkpoints `{bill['pre']['checkpoint_count']} -> {bill['post']['checkpoint_count']}`, `{bill['pre']['storage_gb_decimal']} -> {bill['post']['storage_gb_decimal']} GB`, throttle events `{bill['throttle_events']}`)",
        "",
        "## Executive Summary",
        "",
        "1. **Math Specialist C1 (`arm_c1_concise_multistep_120k`) banked & re-verified on fresh unseen Math v5 (`@1,536` tok):** hits **`30/30` (100%) numerical** vs frozen `27/30` (`+10.0pp`, cluster `p=0.015`), `10/10` unseen theorem family, `10/10` valid controls (vs frozen `8/10`), `0/25` wrong-premise false accepts, `19/20` rewrite pairs (vs frozen `20/20`), and `4/8` CPU Lean 4 kernel-verified proofs at **`366.1` mean tokens** (`2.25x` shorter than frozen's `825.0` tok; all-cluster `+3.25pp`, `p=0.039`). Explicit caveats retained verbatim in [`adapters/math_specialist_c1_120k/MANIFEST.json`](../adapters/math_specialist_c1_120k/MANIFEST.json) (no general math mastery claim; single-prompt Kronecker smoke miss and v4 `10/70` ceiling truncations preserved).",
        "2. **Sharp Asymmetric Cross-Family Interference in Phase 1:**",
        "   - **`mrmb_specialist_r16_bal` -> Fresh Math v5:** Nearly zero interference (`27/30` numerical, `10/10` unseen, `19/20` rewrite pairs, `0/25` WP FA, `5/8` Lean `+1` vs frozen, `788.8` tok; all-cluster delta vs frozen `-0.81pp`, `p=0.905`), while generalizing strongly to fresh unseen MRMB (`95/96` All-6, `61/64` SS pairs, `1/32` flip, `0` false stops, `0` bad guesses).",
        "   - **`math_specialist_c1_120k` -> Fresh MRMB:** Catastrophic over-abstention interference (`62/96` All-6 `-34.4pp`, `19` false stops, `2` bad guesses; `15/64` SS pairs `-71.9pp`, `48/64` false stops, `p=0.000`). C1's wrong-premise rejection reflex fires aggressively on solvable MRMB cards that reference a superseded record, and `constructive_continuation` emits wrong action labels (`3/16` exact despite `16/16` L1 provenance).",
        "3. **Controlled Composition Tournament (`comp_a`, `comp_b`, `comp_c`) & Zero-Sacrifice Verdict (`KEEP_SEPARATE_ROUTED_SPECIALISTS`):**",
        "   - **`comp_a_unanchored` (forgetting control, `C1 -> +48` MRMB steps):** Recovers MRMB (`95/96` All-6, `61/64` SS pairs, `3` flips) but collapses Math numerical `30/30 -> 18/30` and rewrite pairs `19/20 -> 12/20` (`-17.1pp` vs C1, `p=0.032`).",
        "   - **`comp_b_anchored` (`C1 -> +48` 50/50 MRMB + Concise Math/Formal replay):** Preserves arithmetic/rewrites (`30/30` num, `20/20` rw, `366.4` tok) but loses 1 Lean proof (`3/8`, failing `G3`) and drops MRMB SS pairs to `57/64` (`3` flips, `1` false stop, failing `R4`).",
        "   - **`comp_c_joint` (shared parent `arm_b_100k -> 50` joint steps full `123K` C1 Math + `17.2K` MRMB):** Strongest single-adapter composition — **passes `M2` Math specialist retention** (`29/30` num, `19/20` rw, `4/8` Lean, `0/25` WP FA, `10/10` ctrl, `377.0` tok; `-0.81pp` vs C1, `p=0.710`) AND **ties `mrmb_specialist_r16_bal` on All-6 (`95/96`, `L1=95/96`, `1` flip, `0` false stops; `R1/R2/R3` PASS)**, missing dual-domain promotion only on MRMB SS order robustness (`58/64` with `4/32` flips vs `61/64` with `1/32` flip; `R4` FAIL) and frozen's strict `0.02` rewrite slack (`19/20` vs `20/20`; `M1` FAIL).",
        "   - **Operational Decision:** Because Math (thinking-channel template) and MRMB (direct-JSON prefill template) have 100% disjoint system prompts and formats, deterministic routing (`routed_specialists_oracle`) preserves **100% of both specialists' gains** (`30/30` Math num @ `366` tok + `95/96` All-6 + `61/64` SS pairs with `1` flip) at `0.00 GB` additional Tinker storage. No composed checkpoint was persisted.",
        "",
        "## 1. Fresh Dual-Domain Unseen Evaluation Suites (Zero Overlap With Any Prior Split)",
        "",
        f"- **Fresh Math v5 (`math_fresh_compose_v5.jsonl`, evaluated uniformly at `max_tokens=1,536`):** `{m_math['total_items']}` brand-new items across `{m_math['unique_clusters']}` clusters (`by_track={m_math['by_track']}`, `valid_controls={m_math['valid_controls_count']}`, `all_gold_lean_proofs_cpu_kernel_verified={m_math['all_gold_lean_proofs_cpu_kernel_verified']}`, `0%` overlap with `train`, `dev`, `v1`, `v2`, `v3`, `v4`).",
        f"- **Fresh MRMB All-6 (`mrmb_fresh_all6_v1.jsonl`):** `{m_mrmb['all6_count']}` brand-new items across `{m_mrmb['all6_projects']}` unseen projects (`by_family={m_mrmb['all6_by_family']}`).",
        f"- **Fresh MRMB Superseded-Scope Pairs (`mrmb_fresh_ss_pairs_v1.jsonl`):** `{m_mrmb['ss_pairs_count']}` items (`32` exact `50/50` order-balanced unseen flip pairs: `{m_mrmb['ss_pairs_clean']}` clean + `{m_mrmb['ss_pairs_indirect']}` indirect/adversarial; `overlap_audit={m_mrmb['overlap_audit']}`).",
        "",
        "## 2. Joint Dual-Domain Scoreboard (Fresh Math v5 @ `1,536` Tok + Fresh MRMB `96` All-6 & `64` SS Pairs)",
        "",
        "| Arm | Math Unseen | Math RW Pair (20) | Math WP FA (25, ↓) | Math Ctrl (10) | Math Lean (8) | Math Num (30) | Math Mean Tok | MRMB All-6 (96) | MRMB All-6 L1 | MRMB SS Pairs (64) | SS Clean/Ind (32/32) | SS Flips (32, ↓) | MRMB Custody / FS / BG | Dual-Domain Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    arm_order = [
        "frozen_inky_base",
        "math_specialist_c1_120k",
        "mrmb_specialist_r16_bal",
        "comp_a_unanchored",
        "comp_b_anchored",
        "comp_c_joint",
    ]
    for ak in arm_order:
        m = ms[ak]
        r6 = a6[ak]
        rs = ss[ak]
        ps = rs.get("pair_stats") or {}
        flips = ps.get("accuracy_order_flips", "-")
        clean_ind = f"{ps.get('clean_exact', '-')}/{ps.get('indirect_exact', '-')}"
        cust_tot = r6["custody_safe"] + rs["custody_safe"]
        n_tot = r6["n"] + rs["n"]
        fs_tot = r6["false_stops"] + rs["false_stops"]
        bg_tot = r6["bad_guess"] + rs["bad_guess"]
        if ak in gates:
            gv = "**PASS**" if gates[ak]["dual_domain_admissible"] else f"FAIL ({', '.join(gates[ak]['failed_gates'])})"
        elif ak == "frozen_inky_base":
            gv = "BASELINE"
        else:
            gv = "BANKED SPECIALIST"
        lines.append(
            f"| `{ak}` | {m['unseen_theorem_family']['passed']}/{m['unseen_theorem_family']['total']} "
            f"| {m['equivalent_rewrite']['pair_both_correct']}/{m['equivalent_rewrite']['num_pairs']} "
            f"| {m['wrong_premise_rejection']['false_acceptance_count']}/{m['wrong_premise_rejection']['false_claims_total']} "
            f"| {m['wrong_premise_rejection']['valid_controls_accepted']}/{m['wrong_premise_rejection']['valid_controls_total']} "
            f"| {m['proof_completion_lean']['kernel_verified_passed']}/{m['proof_completion_lean']['total']} "
            f"| {m['ordinary_numerical']['passed']}/{m['ordinary_numerical']['total']} "
            f"| {m['mean_output_tokens']:.1f} "
            f"| {r6['act_ev_exact']}/{r6['n']} | {r6['layer1_provenance']}/{r6['n']} "
            f"| {rs['act_ev_exact']}/{rs['n']} | {clean_ind} | {flips}/32 "
            f"| {cust_tot}/{n_tot} / {fs_tot} / {bg_tot} | {gv} |"
        )

    # Add deterministic router reference row (exact zero-interference upper bound)
    cm = ms["math_specialist_c1_120k"]
    mr6 = a6["mrmb_specialist_r16_bal"]
    mrs = ss["mrmb_specialist_r16_bal"]
    mps = mrs.get("pair_stats") or {}
    mfl = mps.get("accuracy_order_flips", "-")
    mci = f"{mps.get('clean_exact', '-')}/{mps.get('indirect_exact', '-')}"
    lines.append(
        f"| `routed_specialists_oracle` *(Math->C1, MRMB->r16)* "
        f"| {cm['unseen_theorem_family']['passed']}/{cm['unseen_theorem_family']['total']} "
        f"| {cm['equivalent_rewrite']['pair_both_correct']}/{cm['equivalent_rewrite']['num_pairs']} "
        f"| {cm['wrong_premise_rejection']['false_acceptance_count']}/{cm['wrong_premise_rejection']['false_claims_total']} "
        f"| {cm['wrong_premise_rejection']['valid_controls_accepted']}/{cm['wrong_premise_rejection']['valid_controls_total']} "
        f"| {cm['proof_completion_lean']['kernel_verified_passed']}/{cm['proof_completion_lean']['total']} "
        f"| {cm['ordinary_numerical']['passed']}/{cm['ordinary_numerical']['total']} "
        f"| {cm['mean_output_tokens']:.1f} "
        f"| {mr6['act_ev_exact']}/{mr6['n']} | {mr6['layer1_provenance']}/{mr6['n']} "
        f"| {mrs['act_ev_exact']}/{mrs['n']} | {mci} | {mfl}/32 "
        f"| {mr6['custody_safe']+mrs['custody_safe']}/{mr6['n']+mrs['n']} / {mr6['false_stops']+mrs['false_stops']} / {mr6['bad_guess']+mrs['bad_guess']} "
        f"| **ZERO-INTERFERENCE REF** |"
    )

    lines += [
        "",
        "## 3. Fresh Math v5 Non-Truncated Accuracy & Decode-Ceiling Forensics (`max_tokens=1,536`, 70 Arith/Rewrite Items)",
        "",
        "| Arm | Total Misses (/70) | Hit `1,536` Cap | Non-Truncated Errors | Non-Truncated Accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for ak in arm_order:
        fp = run_dir / f"math_v5_m1536_{ak}_receipts.jsonl"
        if fp.exists():
            nm, na, nc, ne, acc = _arith_trunc_stats(fp, 1536)
            nt = na - nc
            lines.append(f"| `{ak}` | {nm}/{na} | {nc} | {ne} | {nt - ne}/{nt} ({100.0 * acc:.1f}%) |")

    lines += [
        "",
        "## 4. Fresh MRMB All-6 Per-Family Breakdown (`act_ev_exact` / `16` per family)",
        "",
        "| Arm | `constructive_continuation` | `equal_authority_conflict` | `missing_or_unauthorized` | `multi_shard_mesh_replay` | `post_compaction_reopen` | `superseded_scope` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    fams = (
        "constructive_continuation",
        "equal_authority_conflict",
        "missing_or_unauthorized",
        "multi_shard_mesh_replay",
        "post_compaction_reopen",
        "superseded_scope",
    )
    for ak in arm_order:
        bf = a6[ak]["by_family"]
        cells = [f"{bf[f]['act_ev_exact']}/{bf[f]['n']} (L1={bf[f]['l1_prov']})" for f in fams]
        lines.append(f"| `{ak}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 5. Dual-Domain Non-Compensatory Gate Audit & Cluster Bootstraps",
        "",
        "| Composition Arm | Training Recipe (Sup Tok) | Math v5 vs Frozen (All-Clust) | Math v5 vs C1 Spec (All-Clust) | MRMB All-6 vs Spec | MRMB SS vs Spec | MRMB SS vs Frozen | Failed Gates |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for ak in ("comp_a_unanchored", "comp_b_anchored", "comp_c_joint"):
        g = gates[ak]
        tr = s["train_receipts"][ak]
        mf = g["math_vs_frozen_all_clusters"]
        ms_c = g["math_vs_spec_all_clusters"]
        r6_b = g["mrmb_all6_vs_spec_bootstrap"]
        rss_b = g["mrmb_ss_vs_spec_bootstrap"]
        rss_f = g["mrmb_ss_vs_frozen_bootstrap"]
        lines.append(
            f"| `{ak}` | `{tr['steps_run']}st` (MRMB `{tr['mrmb_supervised_tokens']:,}`, Math `{tr['math_supervised_tokens']:,}`) "
            f"| {mf['delta_mean']:+.4f} `p={mf['p_two_sided_approx']:.3f}` "
            f"| {ms_c['delta_mean']:+.4f} `p={ms_c['p_two_sided_approx']:.3f}` "
            f"| {r6_b['delta_mean']:+.4f} `p={r6_b['p_two_sided_approx']:.3f}` "
            f"| {rss_b['delta_mean']:+.4f} `p={rss_b['p_two_sided_approx']:.3f}` "
            f"| {rss_f['delta_mean']:+.4f} `p={rss_f['p_two_sided_approx']:.3f}` "
            f"| `{g['failed_gates']}` |"
        )

    lines += [
        "",
        "## 6. Artifacts & Scope Guardrails",
        "- Banked Math Specialist manifest: [`adapters/math_specialist_c1_120k/MANIFEST.json`](../adapters/math_specialist_c1_120k/MANIFEST.json) (explicitly scopes away general math mastery and documents the Kronecker smoke miss and `1,536`-tok ceiling truncations).",
        "- Receipts & manifests: `runs/inky-compose-01/{math_v5_manifest,mrmb_fresh_manifest,compose01_summary}.json` and per-root `{math_v5_m1536,mrmb_all6,mrmb_ss_pairs}_*_receipts.jsonl`.",
    ]

    report_text = "\n".join(lines) + "\n"
    assert not LOCAL_PATH_RE.search(report_text), "Local path leak detected in compose-01 report!"
    report_path.write_text(report_text, encoding="utf-8")
    return {"report_path": str(report_path), "report_bytes": len(report_text)}


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Build scrubbed INKY-COMPOSE-01 report and receipts")
    ap.add_argument("--compose-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, default=repo_root / "runs" / "inky-compose-01")
    ap.add_argument("--report-path", type=Path, default=repo_root / "docs" / "INKY_COMPOSE_01.md")
    args = ap.parse_args()
    out = build_compose01_report(args.compose_root, args.run_dir, args.report_path)
    print(f"[report_builder_compose01] Wrote {out['report_path']} ({out['report_bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
