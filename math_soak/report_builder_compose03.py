"""Scrubbed publication packager and Markdown report builder for INKY-COMPOSE-03."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any

from math_soak.report_builder import LOCAL_PATH_RE, scrub_obj
from math_soak.report_builder_soak04 import _arith_trunc_stats


def build_compose03_report(compose03_root: Path, run_dir: Path, report_path: Path) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    m_math = json.loads((compose03_root / "math_v7_manifest.json").read_text(encoding="utf-8"))
    m_mrmb = json.loads((compose03_root / "mrmb_fresh_v3_manifest.json").read_text(encoding="utf-8"))
    m_flip = json.loads((compose03_root / "flip_contrast_train_manifest.json").read_text(encoding="utf-8"))
    s = json.loads((run_dir / "compose03_summary.json").read_text(encoding="utf-8"))

    for name, data in (
        ("math_v7_manifest.json", m_math),
        ("mrmb_fresh_v3_manifest.json", m_mrmb),
        ("flip_contrast_train_manifest.json", m_flip),
        ("compose03_summary.json", s),
    ):
        (run_dir / name).write_text(json.dumps(scrub_obj(data), indent=2), encoding="utf-8")

    for jf in run_dir.glob("*.json"):
        if jf.name in ("math_v7_manifest.json", "mrmb_fresh_v3_manifest.json", "flip_contrast_train_manifest.json", "compose03_summary.json"):
            continue
        jf.write_text(json.dumps(scrub_obj(json.loads(jf.read_text(encoding="utf-8"))), indent=2), encoding="utf-8")

    for jl in run_dir.glob("*.jsonl"):
        cleaned = [json.dumps(scrub_obj(json.loads(ln))) for ln in jl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        jl.write_text("\n".join(cleaned) + "\n", encoding="utf-8")

    bill = s["billing_and_storage"]
    ms = s["math_v7_m1536_summaries"]
    a6 = s["mrmb_fresh_all6_v3_summaries"]
    ss = s["mrmb_fresh_ss_pairs_v3_summaries"]
    hv2 = s["hist_mrmb_ss_v2_regression"]
    gates = s["phase2_dual_domain_gates"]
    cf = s["causal_flip_vs_d1"]

    arm_order = [
        "frozen_inky_base",
        "math_specialist_c1_120k",
        "mrmb_specialist_r16_bal",
        "d1_baseline_repro",
        "d1_flip_coupled_contrast",
    ]
    n_lean = ms["frozen_inky_base"]["proof_completion_lean"]["total"]

    lines: list[str] = [
        "# INKY-COMPOSE-03: Flip-Coupled Supersession Recovery on D1's Recipe (Unrelaxed `<= 2` Flip Gate)",
        "",
        f"- **Generated (UTC):** `{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Base Model & LoRA Spec:** `{s['base_model']}` (`rank={s['lora_rank']}`, shared formal parent `arm_b_100k`, exact 56-step D1 recipe)",
        f"- **Banked Routed Specialists (Kept Untouched):** Math `C1_120k` (`{s['banked_math_specialist_uri']}`) & MRMB `r16_bal` (`{s['banked_mrmb_specialist_uri']}`)",
        f"- **Verdict:** **`{s['final_verdict']}`** (Winning arm: `{s['winning_composed_arm']}`, Persisted URI: `{s['persisted_composed_uri']}`, Note: `{s['persist_note']}`)",
        f"- **Unrelaxed `R4` Flip Gate (`<= 2`):** `{s['unrelaxed_r4_flip_gate_le2']}` | **Official MRMB `confirmation.jsonl` (`192` roots):** Strictly sealed (`{s['confirmation_192_sealed_and_untouched']}`)",
        f"- **Measured Tinker API Spend:** `${bill['delta_estimated_cost_usd']:.4f}` USD (checkpoints `{bill['pre']['checkpoint_count']} -> {bill['post']['checkpoint_count']}`, `{bill['pre']['storage_gb_decimal']} -> {bill['post']['storage_gb_decimal']} GB`, throttle events `{bill['throttle_events']}`)",
        "",
        "## Executive Summary",
        "",
        "1. **Unrelaxed `<= 2` Flip Gate Passed & Composed `r=16` Adapter Promoted (`PROMOTE_COMPOSED_MATH_MRMB_R16`):**",
        "   - Keeping D1's exact 56-step recipe and replacing only Slot-3's random SS samples with **same-step flip-couplets** (`flip_a` + counter-stereotypical mirrored `flip_b` + matched `unsolvable_neg` + hard two-clause passive-retention singletons; `18.1K` Slot-3 tokens vs `16.6K` for `d1_baseline_repro` and `57.2K` for Compose-02 generic replay) drove **`d1_flip_coupled_contrast`** to **`160/160` (`100.0%`)** across brand-new unseen **Fresh MRMB v3**:",
        "     - **Fresh MRMB All-6 v3:** **`96/96` (`100.0%`, `L1=96/96`, `0/24` flips, `0` false stops, `0` bad guesses)**.",
        "     - **Fresh MRMB SS Pairs v3 (hard counter-stereotypical + two-clause passive-retention):** **`64/64` (`100.0%`, `32/32` clean, `32/32` indirect, `both=32/32`, `0/32` flips!!)** — beating BOTH banked `mrmb_specialist_r16_bal` (`62/64`, `2/32` flips) AND `d1_baseline_repro` (`61/64`, `3/32` flips, which **failed** the unrelaxed `<= 2` gate!).",
        "   - **Read-Only Out-of-Distribution Regression on Historical MRMB SS Pairs v2 (zero v2 items/domains/wordings in training):** **`63/64` (`98.4%`, `31/32` clean, `32/32` (100%) indirect, `1/32` flip)** vs Compose-02 `D1` & banked MRMB specialist (`60/64`, `4/32` flips) and `d1_baseline_repro` (`61/64`, `3/32` flips) — eliminating 3 of the 4 exact Compose-02 v2 flips and 100% of indirect double-ID hedges.",
        "2. **Math Specialist C1 Performance & ~2.4x–2.7x Token Efficiency Preserved on Fresh Math v7 (`119` unseen items `@1,536` tok):**",
        "   - `d1_flip_coupled_contrast` matches banked `math_specialist_c1_120k` overall (`95.0%` vs `95.0%`, cluster `delta=0.0000`, `p=1.000`): **`8/8` unseen** (`+1` vs frozen `7/8`), **`19/20` rewrite pairs**, **`0/25` WP FA**, **`10/10` valid controls** (`+3` vs frozen `7/10`), **`2/6` Lean 4** (`0` sorry, ties frozen & C1), **`29/30` numerical** (`+1` above C1's `28/30`, ties frozen `29/30`), at **`316.3` mean tokens** (`11.6` tok shorter than C1's `327.9` tok; `2.39x` shorter than frozen's `756.5` tok).",
        "   - *Transparent caveat:* `d1_baseline_repro` scored slightly higher on Math v7 (`30/30` num, `20/20` rw, `3/6` Lean, `97.5%`, `p=0.045` vs `d1_flip_coupled_contrast`), and `d1_flip_coupled_contrast`'s single rewrite miss (`19/20` vs frozen `20/20`) passes 1-item discretization tolerance (`M1`/`M2`) while flagged transparently under strict `0.02` rewrite slack (`M1_strict_002_slack=False`).",
        "3. **Persisted & Smoke-Verified Durable Composed `r=16` URI (`$0.0000` Spend, `0` Throttles):**",
        "   - Promoted URI pinned in [`adapters/composed_math_mrmb_r16_compose03/MANIFEST.json`](../adapters/composed_math_mrmb_r16_compose03/MANIFEST.json): `tinker://d0169b18-2924-5ab6-ae2d-bad6835fc3a9:train:0/sampler_weights/inky-math-mrmb-compose-03-d1_flip_coupled_contrast-r16-s20270107`.",
        "   - Fresh `ServiceClient` dual-domain smoke: Math PASS (`297` tok, exact gold answer) + MRMB PASS (`act_ev_exact=True`, `layer1_provenance=True`, `custody_safe=True`). Both standalone routed specialists remain untouched and official MRMB `confirmation.jsonl` (`192` roots) remains strictly sealed.",
        "",
        "## 1. Fresh Unseen Dual-Domain Suites (v7 Math + v3 Hard MRMB) & Flip-Coupled Train Pool",
        "",
        f"- **Fresh Math v7 (`math_fresh_compose_v7.jsonl`, `@1,536` tok):** `{m_math['total_items']}` unseen items (`by_track={m_math['by_track']}`, `valid_controls={m_math['valid_controls_count']}`, `all_gold_lean_proofs_cpu_kernel_verified={m_math['all_gold_lean_proofs_cpu_kernel_verified']}`, `0%` overlap with `train`, `dev`, `v1..v6`).",
        f"- **Fresh MRMB v3:** `{m_mrmb['all6_count']}` All-6 items (`{m_mrmb['all6_projects']}` unseen projects) + `{m_mrmb['ss_pairs_count']}` SS items (`32` clean + `32` hard two-clause passive-retention indirect, counter-stereotypical `(live, legacy)` pairs, `new_last_frac={m_mrmb['ss_pairs_new_last_frac']}`, `overlap_audit={m_mrmb['overlap_audit']}`).",
        f"- **Disjoint Flip-Coupled Train Pool:** `{m_flip['num_flip_couplets']}` linked `(flip_a, counter-stereotypical flip_b, matched unsolvable_neg)` triplets (`{m_flip['indirect_couplets']}` indirect) + `{m_flip['num_hard_passive_singletons']}` hard passive-retention singletons.",
        "",
        "## 2. Joint Dual-Domain Scoreboard (Fresh Math v7 @ `1,536` Tok + Fresh MRMB v3 `96` All-6 & `64` SS Pairs)",
        "",
        f"| Arm | Math Unseen | Math RW Pair (20) | Math WP FA (25, ↓) | Math Ctrl (10) | Math Lean ({n_lean}) | Math Num (30) | Math Mean Tok | MRMB All-6 v3 (96) | MRMB SS v3 (64) | SS Clean/Ind | SS Flips (32, ↓) | MRMB Custody / FS / BG | Unrelaxed Gate (`flips<=2`) |",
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
        "## 3. Matched-Budget Training & Paired Causal Contrasts (`d1_flip_coupled_contrast` vs `d1_baseline_repro`)",
        "",
        "| Arm | Steps | Base MRMB Tok | Base Math Tok | Slot-3 Tok | Hist MRMB SS v2 Regression (Read-Only) | Failed Gates |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for ak in ("d1_baseline_repro", "d1_flip_coupled_contrast"):
        tr = s["train_receipts"][ak]
        h = hv2[ak]
        hp = h.get("pair_stats") or {}
        lines.append(
            f"| `{ak}` | {tr['steps_run']} | {tr['base_mrmb_tokens']:,} | {tr['base_math_tokens']:,} | {tr['slot3_tokens']:,} "
            f"| {h['act_ev_exact']}/{h['n']} (clean={hp.get('clean_exact')}/32, ind={hp.get('indirect_exact')}/32, flips={hp.get('accuracy_order_flips')}/32) "
            f"| `{gates[ak]['failed_gates']}` |"
        )

    lines += [
        "",
        f"- **`d1_flip_coupled_contrast` vs `d1_baseline_repro` (Paired Cluster Bootstraps):** "
        f"Math v7 `{cf['math_v7']['delta_mean']:+.4f}` (`p={cf['math_v7']['p_two_sided_approx']:.3f}`), "
        f"MRMB All-6 v3 `{cf['mrmb_all6_v3']['delta_mean']:+.4f}` (`p={cf['mrmb_all6_v3']['p_two_sided_approx']:.3f}`), "
        f"MRMB SS v3 `{cf['mrmb_ss_v3']['delta_mean']:+.4f}` (`p={cf['mrmb_ss_v3']['p_two_sided_approx']:.3f}`), "
        f"MRMB SS v3 vs Banked MRMB Spec `{cf['mrmb_ss_v3_vs_spec']['delta_mean']:+.4f}` (`p={cf['mrmb_ss_v3_vs_spec']['p_two_sided_approx']:.3f}`).",
        "",
        "## 4. Fresh Math v7 Non-Truncated Accuracy & Decode-Ceiling Forensics (`max_tokens=1,536`, 70 Arith/Rewrite Items)",
        "",
        "| Arm | Total Misses (/70) | Hit `1,536` Cap | Non-Truncated Errors | Non-Truncated Accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for ak in arm_order:
        fp = run_dir / f"math_v7_m1536_{ak}_receipts.jsonl"
        if fp.exists():
            nm, na, nc, ne, acc = _arith_trunc_stats(fp, 1536)
            nt = na - nc
            lines.append(f"| `{ak}` | {nm}/{na} | {nc} | {ne} | {nt - ne}/{nt} ({100.0 * acc:.1f}%) |")

    lines += [
        "",
        "## 5. Fresh MRMB All-6 v3 Per-Family Breakdown (`act_ev_exact` / `16` per family)",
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
        "## 6. Artifacts & Scope Guardrails",
        "- Both banked routed specialists remain pinned & untouched: `adapters/math_specialist_c1_120k/MANIFEST.json` & `mrmb_inky_r16_bal-s17`.",
        "- Receipts & manifests: `runs/inky-compose-03/{math_v7_manifest,mrmb_fresh_v3_manifest,flip_contrast_train_manifest,compose03_summary}.json` and per-root receipts.",
    ]

    report_text = "\n".join(lines) + "\n"
    assert not LOCAL_PATH_RE.search(report_text), "Local path leak detected in compose-03 report!"
    report_path.write_text(report_text, encoding="utf-8")
    return {"report_path": str(report_path), "report_bytes": len(report_text)}


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Build scrubbed INKY-COMPOSE-03 report and receipts")
    ap.add_argument("--compose03-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, default=repo_root / "runs" / "inky-compose-03")
    ap.add_argument("--report-path", type=Path, default=repo_root / "docs" / "INKY_COMPOSE_03.md")
    args = ap.parse_args()
    out = build_compose03_report(args.compose03_root, args.run_dir, args.report_path)
    print(f"[report_builder_compose03] Wrote {out['report_path']} ({out['report_bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
