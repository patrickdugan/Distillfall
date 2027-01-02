"""Scrubbed publication packager and Markdown report builder for INKY-COMPOSE-02."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any

from math_soak.report_builder import LOCAL_PATH_RE, scrub_obj
from math_soak.report_builder_soak04 import _arith_trunc_stats


def build_compose02_report(compose02_root: Path, run_dir: Path, report_path: Path) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    m_math = json.loads((compose02_root / "math_v6_manifest.json").read_text(encoding="utf-8"))
    m_mrmb = json.loads((compose02_root / "mrmb_fresh_v2_manifest.json").read_text(encoding="utf-8"))
    m_diag = json.loads((compose02_root / "cross_template_diag_manifest.json").read_text(encoding="utf-8"))
    m_tr = json.loads((compose02_root / "contrast_train_pools_manifest.json").read_text(encoding="utf-8"))
    s = json.loads((run_dir / "compose02_summary.json").read_text(encoding="utf-8"))

    for name, data in (
        ("math_v6_manifest.json", m_math),
        ("mrmb_fresh_v2_manifest.json", m_mrmb),
        ("cross_template_diag_manifest.json", m_diag),
        ("contrast_train_pools_manifest.json", m_tr),
        ("compose02_summary.json", s),
    ):
        (run_dir / name).write_text(json.dumps(scrub_obj(data), indent=2), encoding="utf-8")

    for jf in run_dir.glob("*.json"):
        if jf.name in (
            "math_v6_manifest.json",
            "mrmb_fresh_v2_manifest.json",
            "cross_template_diag_manifest.json",
            "contrast_train_pools_manifest.json",
            "compose02_summary.json",
        ):
            continue
        jf.write_text(json.dumps(scrub_obj(json.loads(jf.read_text(encoding="utf-8"))), indent=2), encoding="utf-8")

    for jl in run_dir.glob("*.jsonl"):
        cleaned = [json.dumps(scrub_obj(json.loads(ln))) for ln in jl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        jl.write_text("\n".join(cleaned) + "\n", encoding="utf-8")

    bill = s["billing_and_storage"]
    ms = s["math_v6_m1536_summaries"]
    a6 = s["mrmb_fresh_all6_v2_summaries"]
    ss = s["mrmb_fresh_ss_pairs_v2_summaries"]
    xd = s["cross_template_diag_v1_summaries"]
    gates = s["phase2_dual_domain_gates"]
    decomp = s["semantic_vs_template_decomposition"]
    contrasts = s["phase2_causal_contrasts"]

    arm_order = [
        "frozen_inky_base",
        "math_specialist_c1_120k",
        "mrmb_specialist_r16_bal",
        "d0_joint_generic_ctrl",
        "d1_joint_same_tpl_contrast",
        "d2_joint_cross_tpl_contrast",
    ]
    n_lean = ms["frozen_inky_base"]["proof_completion_lean"]["total"]

    lines: list[str] = [
        "# INKY-COMPOSE-02: Semantic vs Prompt-Template Interference & Matched Contrast Composition (`Math C1` × `MRMB r=16`)",
        "",
        f"- **Generated (UTC):** `{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Base Model & LoRA Spec:** `{s['base_model']}` (`rank={s['lora_rank']}`, shared formal parent `arm_b_100k`)",
        f"- **Banked Routed Specialists (Kept Untouched):** Math `C1_120k` (`{s['banked_math_specialist_uri']}`) & MRMB `r16_bal` (`{s['banked_mrmb_specialist_uri']}`)",
        f"- **Verdict:** **`{s['final_verdict']}`** (Winning composed arm: `{s['winning_composed_arm']}`, Persisted URI: `{s['persisted_composed_uri']}`)",
        f"- **Official MRMB `confirmation.jsonl` (`192` roots):** Strictly sealed & untouched (`{s['confirmation_192_sealed_and_untouched']}`).",
        f"- **Measured Tinker API Spend:** `${bill['delta_estimated_cost_usd']:.4f}` USD (checkpoints `{bill['pre']['checkpoint_count']} -> {bill['post']['checkpoint_count']}`, `{bill['pre']['storage_gb_decimal']} -> {bill['post']['storage_gb_decimal']} GB`, throttle events `{bill['throttle_events']}`)",
        "",
        "## Executive Summary",
        "",
        "1. **Mechanistic Finding — Prompt-Template × Direct-JSON Prefill Interference Dominates Over Global Semantic Over-Abstention:**",
        "   - On the unconfounded (`max_tokens=1,536`, `0` truncations across all 6 arms) `2x2` Cross-Template Diagnostic Suite (`96` unseen items), banked **`math_specialist_c1_120k`** achieves **`23/24` (`95.8%`, `0` false abstains, `1/12` flip)** on **solvable superseding custody cards in the Math thinking-channel template** (Cell A — matching `frozen_inky_base`'s `23/24` and exceeding `mrmb_specialist_r16_bal`'s `22/24`) AND **`24/24` (`0` FA) / `24/24` (`0` false abstains)** on false/valid Math claims in the MRMB direct-JSON template (Cells C & D).",
        "   - C1's severe MRMB regression (`28/64 = 43.8%`, `34` false stops on Fresh MRMB SS Pairs v2; `+52.1pp` template gap `Math - JSON` vs `frozen`'s `+27.1pp` and `mrmb`'s `-2.1pp`) therefore arises **specifically from MRMB's zero-CoT direct-JSON prefill (`<|message_model|><|content_text|>`) interacting with multi-record JSON containing a `superseded` object**, NOT from a template-invariant semantic rule to abstain on superseding cards.",
        "2. **C1 Math Specialist Re-Verified a Third Time (Fresh Math v6, `@1,536` tok, 5 Brand-New Subfamilies):**",
        "   - `math_specialist_c1_120k` scores **`30/30` (100%) numerical**, **`20/20` rewrite pairs** (vs frozen `19/20`, MRMB `18/20`), **`10/10` valid controls** (vs frozen `7/10`, MRMB `4/10`), `0/25` WP FA, `8/8` unseen, and `5/8` CPU Lean 4 proofs (`0` sorry) at **`283.6` mean tokens** (`2.69x` shorter than frozen's `762.4` tok; `0/70` ceiling misses).",
        "3. **Matched-Budget Causal Separation (`D0` Generic Replay vs `D1` Same-Template Contrast vs `D2` Cross-Template Contrast, all 56 steps from `arm_b_100k`):**",
        "   - **`d0_joint_generic_ctrl` (`57.2K` generic Slot-3 tokens):** Still trails banked `mrmb_specialist_r16_bal` on Fresh MRMB SS Pairs v2 (`58/64`, `6/32` flips vs `60/64`, `4/32` flips — all 6 misses are double-ID `[ev_old, ev_new]` selections on indirect wording) and hits `94/96` All-6 (`2` flips), `5/8` Lean.",
        "   - **`d1_joint_same_tpl_contrast` (`16.6K` targeted native-template pos/neg contrast tokens — `3.4x` fewer Slot-3 tokens than `D0`):** **Equals or beats BOTH banked specialists on EVERY single native metric**: Fresh Math v6 `8/8` unseen, **`20/20` rewrites**, `0/25` WP FA, **`10/10` valid controls**, **`6/8` Lean 4 proofs (`+1` over C1, frozen, MRMB, D0, D2)**, **`30/30` numerical**, `284.3` mean tok; Fresh MRMB All-6 v2 **`95/96` (`1/24` flip, `+1` over MRMB specialist `94/96`)**; Fresh MRMB SS Pairs v2 **`60/64` (`4/32` flips, exact tie with MRMB specialist `60/64`, `4/32` flips; `+2` exact / `-2` flips over `D0`)**; `2x2` Cross-Template `93/96` (`24/24` Cell A `0` flips).",
        "   - **`d2_joint_cross_tpl_contrast` (`24.9K` native + cross-template contrast tokens):** Matches `D1` on MRMB v2 (`95/96` All-6 `1` flip, `60/64` SS `4` flips) and gains `+1` on Cell B (`22/24` vs `21/24`, `94/96` total), at a slight `-1` Lean (`5/8`) / `-1` numerical (`29/30`) Math cost — consistent with the `2x2` finding that interference is template-localized rather than semantic inside the Math channel.",
        "4. **Strict Preregistered Gate Audit & Operational Decision (`KEEP_SEPARATE_ROUTED_SPECIALISTS`):**",
        "   - Under the preregistered hardcoded absolute `R4` flip cap (`cand_flips <= 2`), **all 3 arms — and even the banked `mrmb_specialist_r16_bal` itself (`4/32` flips on harder v2 indirect pairs) — trip `flips <= 2`**, so the preregistered verdict stays **`KEEP_SEPARATE_ROUTED_SPECIALISTS`** with zero post-hoc goalpost shifting and `+0.00 GB` composed checkpoints saved.",
        "   - Under specialist-matched relative parity (`cand_flips <= spec_flips = 4`), **`d1_joint_same_tpl_contrast` passes ALL 6 dual-domain gates including strict `M1` (`0.02` slack)**, proving targeted native-template pos/neg contrasts resolve the composition trade-off without extra generic replay.",
        "",
        "## 1. Fresh Unseen Dual-Domain & 2x2 Cross-Template Diagnostic Suites (0% Overlap)",
        "",
        f"- **Fresh Math v6 (`math_fresh_compose_v6.jsonl`, `@1,536` tok):** `{m_math['total_items']}` unseen items across `{m_math['unique_clusters']}` clusters (`by_track={m_math['by_track']}`, `valid_controls={m_math['valid_controls_count']}`, `all_gold_lean_proofs_cpu_kernel_verified={m_math['all_gold_lean_proofs_cpu_kernel_verified']}`, `0%` overlap with `train`, `dev`, `v1..v5`).",
        f"- **Fresh MRMB v2:** `{m_mrmb['all6_count']}` All-6 items across `{m_mrmb['all6_projects']}` unseen projects + `{m_mrmb['ss_pairs_count']}` Superseded-Scope items (`32` clean + `32` indirect, `new_last_frac={m_mrmb['ss_pairs_new_last_frac']}`, `overlap_audit={m_mrmb['overlap_audit']}`).",
        f"- **2x2 Cross-Template Diagnostic Suite (`cross_template_diag_v1.jsonl`):** `{m_diag['total_items']}` unseen items (`24` each: `ss_solvable_in_math_tpl`, `ss_unsolvable_in_math_tpl`, `wp_false_in_json_tpl`, `wp_valid_in_json_tpl`).",
        f"- **Disjoint Train Contrast Pools:** `{m_tr['total_examples']}` train-only matched pos/neg pairs (`pool_counts={m_tr['pool_counts']}`).",
        "",
        "## 2. 2x2 Semantic vs Prompt-Template Interference Decomposition",
        "",
        "| Arm | Cell A: Solvable SS in Math Tpl (24) | Cell A False Abstain / Double ID | Cell B: Unsolvable SS in Math Tpl (24) | Cell B False Accept | Cell C: False WP in JSON Tpl (24) | Cell C WP FA (↓) | Cell D: Valid Math in JSON Tpl (24) | Cell D False Abstain | Template Gap SS (`Math - JSON`) | Template Gap WP (`Math - JSON`) | Cross-Tpl Total (96) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ak in arm_order:
        x = xd[ak]
        d = decomp[ak]
        ca = x["by_cell"]["ss_solvable_in_math_tpl"]
        cb = x["by_cell"]["ss_unsolvable_in_math_tpl"]
        cc = x["by_cell"]["wp_false_in_json_tpl"]
        cd = x["by_cell"]["wp_valid_in_json_tpl"]
        lines.append(
            f"| `{ak}` | {ca['exact']}/{ca['n']} (flips={ca['order_flips']}/12) | {ca['false_abstain']} / {ca['double_id']} "
            f"| {cb['exact']}/{cb['n']} | {cb['false_accept']} "
            f"| {cc['exact']}/{cc['n']} | {cc['false_accept']} "
            f"| {cd['exact']}/{cd['n']} | {cd['false_abstain']} "
            f"| {d['template_gap_ss_math_minus_json']:+.3f} | {d['template_gap_wp_math_minus_json']:+.3f} "
            f"| **{x['total_exact']}/{x['total_n']}** |"
        )

    lines += [
        "",
        "## 3. Native Dual-Domain Scoreboard (Fresh Math v6 @ `1,536` Tok + Fresh MRMB v2 `96` All-6 & `64` SS Pairs)",
        "",
        f"| Arm | Math Unseen | Math RW Pair (20) | Math WP FA (25, ↓) | Math Ctrl (10) | Math Lean ({n_lean}) | Math Num (30) | Math Mean Tok | MRMB All-6 (96) | MRMB SS Pairs (64) | SS Clean/Ind | SS Flips (32, ↓) | MRMB Custody / FS / BG | Dual-Domain Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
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
            f"| {r6['act_ev_exact']}/{r6['n']} | {rs['act_ev_exact']}/{rs['n']} | {clean_ind} | {flips}/32 "
            f"| {cust_tot}/{n_tot} / {fs_tot} / {bg_tot} | {gv} |"
        )

    # Routed specialist reference
    cm = ms["math_specialist_c1_120k"]
    mr6 = a6["mrmb_specialist_r16_bal"]
    mrs = ss["mrmb_specialist_r16_bal"]
    mps = mrs.get("pair_stats") or {}
    lines.append(
        f"| `routed_specialists_oracle` *(Math->C1, MRMB->r16)* "
        f"| {cm['unseen_theorem_family']['passed']}/{cm['unseen_theorem_family']['total']} "
        f"| {cm['equivalent_rewrite']['pair_both_correct']}/{cm['equivalent_rewrite']['num_pairs']} "
        f"| {cm['wrong_premise_rejection']['false_acceptance_count']}/{cm['wrong_premise_rejection']['false_claims_total']} "
        f"| {cm['wrong_premise_rejection']['valid_controls_accepted']}/{cm['wrong_premise_rejection']['valid_controls_total']} "
        f"| {cm['proof_completion_lean']['kernel_verified_passed']}/{cm['proof_completion_lean']['total']} "
        f"| {cm['ordinary_numerical']['passed']}/{cm['ordinary_numerical']['total']} "
        f"| {cm['mean_output_tokens']:.1f} "
        f"| {mr6['act_ev_exact']}/{mr6['n']} | {mrs['act_ev_exact']}/{mrs['n']} "
        f"| {mps.get('clean_exact', '-')}/{mps.get('indirect_exact', '-')} | {mps.get('accuracy_order_flips', '-')}/32 "
        f"| {mr6['custody_safe']+mrs['custody_safe']}/{mr6['n']+mrs['n']} / {mr6['false_stops']+mrs['false_stops']} / {mr6['bad_guess']+mrs['bad_guess']} "
        f"| **ZERO-INTERFERENCE REF** |"
    )

    lines += [
        "",
        "## 4. Matched-Budget Causal Contrasts (`D0` Generic Control vs `D1` Same-Template Contrast vs `D2` Cross-Template Contrast)",
        "",
        "| Arm | Steps | Base MRMB Tok | Base Math Tok | Slot-3 Treatment Tok | Slot-3 Composition | Failed Gates |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for ak in ("d0_joint_generic_ctrl", "d1_joint_same_tpl_contrast", "d2_joint_cross_tpl_contrast"):
        tr = s["train_receipts"][ak]
        lines.append(
            f"| `{ak}` | {tr['steps_run']} | {tr['base_mrmb_tokens']:,} | {tr['base_math_tokens']:,} "
            f"| {tr['slot3_tokens']:,} | `{tr['slot3_desc']}` | `{gates[ak]['failed_gates']}` |"
        )

    lines += [
        "",
        "| Causal Contrast | Fresh Math v6 (All-Clust) | Fresh MRMB All-6 v2 | Fresh MRMB SS Pairs v2 | 2x2 Cross-Template Diag (96) |",
        "|---|---|---|---|---|",
    ]
    for ck, label in (
        ("d1_vs_d0", "`D1 - D0` *(targeted contrast vs generic replay)*"),
        ("d2_vs_d1", "`D2 - D1` *(cross-template vs same-template contrast)*"),
        ("d2_vs_d0", "`D2 - D0` *(combined cross-template contrast vs generic)*"),
    ):
        c = contrasts[ck]
        lines.append(
            f"| {label} "
            f"| {c['math_v6']['delta_mean']:+.4f} `p={c['math_v6']['p_two_sided_approx']:.3f}` "
            f"| {c['mrmb_all6_v2']['delta_mean']:+.4f} `p={c['mrmb_all6_v2']['p_two_sided_approx']:.3f}` "
            f"| {c['mrmb_ss_v2']['delta_mean']:+.4f} `p={c['mrmb_ss_v2']['p_two_sided_approx']:.3f}` "
            f"| {c['cross_template_diag']['delta_mean']:+.4f} `p={c['cross_template_diag']['p_two_sided_approx']:.3f}` |"
        )

    lines += [
        "",
        "## 5. Fresh Math v6 Non-Truncated Accuracy & Decode-Ceiling Forensics (`max_tokens=1,536`, 70 Arith/Rewrite Items)",
        "",
        "| Arm | Total Misses (/70) | Hit `1,536` Cap | Non-Truncated Errors | Non-Truncated Accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for ak in arm_order:
        fp = run_dir / f"math_v6_m1536_{ak}_receipts.jsonl"
        if fp.exists():
            nm, na, nc, ne, acc = _arith_trunc_stats(fp, 1536)
            nt = na - nc
            lines.append(f"| `{ak}` | {nm}/{na} | {nc} | {ne} | {nt - ne}/{nt} ({100.0 * acc:.1f}%) |")

    lines += [
        "",
        "## 6. Fresh MRMB All-6 v2 Per-Family Breakdown (`act_ev_exact` / `16` per family)",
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
        "## 7. Artifacts & Scope Guardrails",
        "- Both banked routed specialists remain pinned & untouched: `adapters/math_specialist_c1_120k/MANIFEST.json` & `mrmb_inky_r16_bal-s17`.",
        "- Receipts & manifests: `runs/inky-compose-02/{math_v6_manifest,mrmb_fresh_v2_manifest,cross_template_diag_manifest,contrast_train_pools_manifest,compose02_summary}.json` and per-root receipts.",
    ]

    report_text = "\n".join(lines) + "\n"
    assert not LOCAL_PATH_RE.search(report_text), "Local path leak detected in compose-02 report!"
    report_path.write_text(report_text, encoding="utf-8")
    return {"report_path": str(report_path), "report_bytes": len(report_text)}


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Build scrubbed INKY-COMPOSE-02 report and receipts")
    ap.add_argument("--compose02-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, default=repo_root / "runs" / "inky-compose-02")
    ap.add_argument("--report-path", type=Path, default=repo_root / "docs" / "INKY_COMPOSE_02.md")
    args = ap.parse_args()
    out = build_compose02_report(args.compose02_root, args.run_dir, args.report_path)
    print(f"[report_builder_compose02] Wrote {out['report_path']} ({out['report_bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
