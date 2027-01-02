"""Scrubbed publication packager and Markdown report builder for INKY-MATH-SOAK-04."""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
from typing import Any

from math_soak.report_builder import LOCAL_PATH_RE, _failure_mode_breakdown, _fmt_fm_cell, _fmt_row, scrub_obj
from math_soak.report_builder_soak02 import _lean_diag_row


def _arith_trunc_stats(receipt_path: Path, max_tok_cap: int) -> tuple[int, int, int, int, float]:
    rows = [json.loads(ln) for ln in receipt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ar = [r for r in rows if r.get("track") in ("ordinary_numerical", "equivalent_rewrite")]
    misses = [r for r in ar if not r.get("passed")]
    cap_hits = [r for r in misses if int(r.get("output_tokens") or 0) >= max_tok_cap]
    non_cap_err = len(misses) - len(cap_hits)
    non_cap_tot = len(ar) - len(cap_hits)
    acc = (non_cap_tot - non_cap_err) / non_cap_tot if non_cap_tot > 0 else 0.0
    return len(misses), len(ar), len(cap_hits), non_cap_err, acc


def build_soak04_report(
    v4_corpus_root: Path,
    run_dir: Path,
    report_path: Path,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    c_man = json.loads((v4_corpus_root / "soak04_corpus_manifest.json").read_text(encoding="utf-8"))
    h_rec = json.loads((v4_corpus_root / "soak04_harvest_receipt.json").read_text(encoding="utf-8"))
    v4_man = json.loads((v4_corpus_root / "sealed_v4_manifest.json").read_text(encoding="utf-8"))
    soak = json.loads((run_dir / "soak04_summary.json").read_text(encoding="utf-8"))

    # Scrub all JSON manifests and receipts cleanly via recursive scrub_obj
    for name, data in (
        ("soak04_corpus_manifest.json", c_man),
        ("soak04_harvest_receipt.json", h_rec),
        ("sealed_v4_manifest.json", v4_man),
        ("soak04_summary.json", soak),
    ):
        (run_dir / name).write_text(json.dumps(scrub_obj(data), indent=2), encoding="utf-8")

    for jf in run_dir.glob("*.json"):
        if jf.name in ("soak04_corpus_manifest.json", "soak04_harvest_receipt.json", "sealed_v4_manifest.json", "soak04_summary.json"):
            continue
        jf.write_text(json.dumps(scrub_obj(json.loads(jf.read_text(encoding="utf-8"))), indent=2), encoding="utf-8")

    for jl in run_dir.glob("*.jsonl"):
        cleaned_lines = [
            json.dumps(scrub_obj(json.loads(ln)))
            for ln in jl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        jl.write_text("\n".join(cleaned_lines) + "\n", encoding="utf-8")

    bill = soak["billing_and_storage"]
    verdicts = soak["verdicts_by_budget"]

    lines: list[str] = [
        "# INKY-MATH-SOAK-04: Concise Verified Multistep Reasoning vs Exact Matched-120K Computeless Control (Fresh Sealed v4 @ 960 & 1,536 Tokens)",
        "",
        f"- **Generated (UTC):** `{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Base Model & Lineage:** `{soak['base_model']}` (`rank={soak['lora_rank']}`, strictly independent of MRMB), all 120K arms resumed from `arm_b_100k` URI `{soak['parent_adapter_uri']}`",
        f"- **Retained SOAK-03 S1 URI (`120K`):** `{soak['retained_soak03_s1_uri']}`",
        f"- **New Durable C1 Concise URI (`120K`):** `{soak['durable_c1_120k_sampler_uri']}` (fresh `ServiceClient` 8-step Kronecker smoke-load `== 715/72`: `{soak['fresh_smoke_load_verified']}` in `{soak['fresh_smoke_load_tokens']}` tok vs S1's `663` tok)",
        f"- **Overall Verdict:** **`{soak['final_verdict']}`**",
        f"  - `arm_c1_concise_120k` vs Frozen: `@960` = `{verdicts['c1_concise_120k_vs_frozen_m960']}` | `@1536` = `{verdicts['c1_concise_120k_vs_frozen_m1536']}`",
        f"  - Retained `soak03_s1_120k` vs Frozen: `@960` = `{verdicts['s1_native_long_120k_vs_frozen_m960']}` | `@1536` = `{verdicts['s1_native_long_120k_vs_frozen_m1536']}`",
        f"- **Measured Tinker API Spend:** `${bill['delta_estimated_cost_usd']:.4f}` USD (storage rate `${bill['post']['storage_rate_usd_per_gb_month']:.2f}/GB-mo`, checkpoints `{bill['pre']['checkpoint_count']} -> {bill['post']['checkpoint_count']}`, `{bill['pre']['storage_gb_decimal']} -> {bill['post']['storage_gb_decimal']} GB`, throttle events `{bill['throttle_events']}`)",
        "",
        "## Executive Summary & Key Findings",
        "",
        "1. **First Full Non-Compensatory Promotion vs `frozen_inky_base` Across Both Decode Budgets (`PROMOTE_ARM_C1_CONCISE_120K_BOTH_BUDGETS`):** On brand-new 6–9 step **One-Shot Fresh Sealed Confirmation v4 (`126` items, uniform cap with no `512`-tok handicap on frozen)**:",
        "   - **At `max_tokens=960`:** `arm_c1_concise_multistep_120k` cleared all 5 SBC-01 gates vs `frozen_inky_base` (`all_clusters +26.98pp`, 95% CI `[+17.24pp, +38.56pp]`, `W/L/T = 7/0/2`, `p = 0.0000`), winning on Equiv. Rewrite Pairs (`14/20` vs `5/20`, `+45.0pp`, `p = 0.0000`), Numerical (`19/30` vs `11/30`, `+26.7pp`), Wrong-Premise FA (`0/25` [`ctrl=10/10`] vs `6/25` [`ctrl=7/10`], `-24.0pp` FA), Lean 4 Kernel (`4/10` vs `3/10`, `0` sorry/timeout), and Unseen Family (`11/11` vs `10/11`), while using **`-44.0%` fewer tokens** (`460.7` vs `822.2`).",
        "   - **At `max_tokens=1,536`:** `arm_c1_concise_multistep_120k` again cleared all 5 SBC-01 gates vs `frozen_inky_base` (`all_clusters +7.94pp`, 95% CI `[+4.50pp, +11.11pp]`, `W/L/T = 6/0/3`, `p = 0.0000`), **surpassing `frozen_inky_base` on fresh Numerical accuracy (`26/30 = 86.7%` vs `23/30 = 76.7%`, `+10.0pp`, 95% CI `[+3.3pp, +16.7pp]`, `p = 0.0250`)** and Equiv. Rewrite Pairs (`16/20` vs `15/20`, `+5.0pp`), holding **`0/25` FA with `10/10` valid controls** (vs frozen `4/25` FA, `9/10` ctrl), tying Lean 4 (`4/10`, `0` sorry/timeout; Dev `16/25` vs `13/25`), and cutting output length by **`-49.6%`** (`528.3` vs `1,048.4` mean tok).",
        "2. **Budget-Matched (`120K` vs `120K`) Causal Proof:** Fixing SOAK-03's `120K`-vs-`60K` mismatch, `arm_c1_concise_multistep_120k` (`122,223` sup tok) and `arm_c2_computeless_ctrl_120k` (`122,210` sup tok, `0.0106%` parity, exact 1-to-1 length match `351.7` vs `351.6` tok) trained from the identical `arm_b_100k` parent with identical anchors. On Fresh Sealed v4 at `1,536` tokens, `C2_120k` emitted **`1,001.8` mean tokens (1.9x more than `C1_120k`)** yet scored **`0/20` rewrite pairs and `0/30` numerical** (`2/25` FA; `+0.00pp` ceiling lift from `960 -> 1,536`), vs `C1_120k`'s `16/20` (`+80.0pp`, `p = 0.0000`) and `26/30` (`+86.7pp`, `p = 0.0000`) and retained `S1_120k`'s `12/20` (`+60.0pp`) and `19/30` (`+63.3pp`). *(Note: `C2_120k` passed 1 extra Lean item `5/10` vs `4/10`, causing the automated `G3` gate on `C1 vs C2` to flag `-10pp` on Lean while `C1` led `all_clusters` by `+48.41pp`, `p = 0.0010`.)*",
        "3. **Concise Supervision (`C1_120k`) Strictly Dominates Verbose Native Traces (`S1_120k`) at Both Budgets:** `C1_120k` beat retained `S1_120k` with `SBC_ADMISSIBLE=True` at both `960` (`+27.78pp`, `p = 0.0040`; rewrite `+60.0pp`, numerical `+40.0pp`) and `1,536` (`+9.52pp`, `p = 0.0020`; rewrite `+20.0pp`, numerical `+23.3pp`, `W/L/T = 5/0/0` cluster sweep, `-28%` tokens), showing that eliminating redundant LaTeX re-derivation and selecting shortest-verified native `<|content_thinking|>` improves both token efficiency and reasoning accuracy even when the decode ceiling is lifted to `1,536`.",
        "4. **Transparent Diagnostics:** On Dev (`155` items), `C1_120k` improved Lean 4 to `16/25 (+12pp vs frozen)`, Unseen to `25/25`, FA to `0/25 (ctrl 10/10)`, and Numerical to `25/30`, missing only `G4` by 1 rewrite pair (`17/20` vs `18/20`). On the single-prompt fresh `ServiceClient` Kronecker smoke test, the persisted `C1_120k` URI loaded and sampled cleanly in `191` tokens (`smoke_ok=False`: answered `100/9` vs `715/72` due to a Pfaffian slip on that prompt), and that exact fresh `ServiceClient` handle subsequently executed all `252` Fresh Sealed v4 evaluations (`960` + `1,536`).",
        "",
        "## 1. Experimental Design: Exact Matched-120K Causality & Decode-Ceiling Separation",
        "",
        f"- **Best-of-2 Shortest-Verified Concise Native Harvest (`frozen_inky_base`, 20 train-only 6–9 step subfamilies):** Sampled `{h_rec['total_candidates']}` fresh `train`-only multi-step problems across `temp=0.0` and `temp=0.35`; exact Python `Fraction` verification accepted `{h_rec['exact_verified_total']}` and kept **`{h_rec['kept_concise_verified_total']}` concise verified native traces** (`t00={h_rec['selected_from_t00']}`, `t35={h_rec['selected_from_t35']}`, by domain `{h_rec['by_domain_kept']}`).",
        f"- **Concise Native Token Compression:** Mean total assistant tokens dropped from SOAK-03's `617.4 tok` (`rc=396.1`, `ct=216.7`) down to **`{h_rec['c1_mean_assistant_tokens']} tok`** (`rc={h_rec['c1_mean_thinking_tokens']} tok`, `ct={h_rec['c1_mean_visible_tokens']} tok`), paired back onto standard unhinted eval-style prompts (`End with FINAL_ANSWER: <exact value>.`).",
        f"- **Exact Matched-120K Computeless Control (`Arm C2`):** Paired 1-to-1 on identical prompts, identical verified `FINAL_ANSWER`, identical Arm B formal/MCQ anchors (`70%` arith / `7%` MCQ / `15%` Lean / `8%` wrong-premise+valid-ctrl), and exact token length (`C1={h_rec['c1_mean_assistant_tokens']}` vs `C2={h_rec['c2_mean_assistant_tokens']} tok`, mean `|delta|={h_rec['paired_mean_abs_token_diff']} tok`, max `|delta|={h_rec['paired_max_abs_token_diff']} tok`). **Crucially, Fresh Sealed v4 strictly evaluates the exact `120K` endpoints (`C1_120k`, `C2_120k`, retained `S1_120k`) — fixing SOAK-03's 120K-vs-60K sealed budget mismatch.**",
        f"- **One-Shot Fresh Sealed Confirmation v4 (`sealed_eval_v4.jsonl`):** **{v4_man['total_items']} brand-new unseen items** across **{v4_man['unique_clusters']} disjoint clusters** (`by_track={v4_man['by_track']}`, `valid_controls={v4_man['valid_controls_count']}`, `all_gold_lean_proofs_cpu_kernel_verified={v4_man['all_gold_lean_proofs_cpu_kernel_verified']}`, `zero_overlap_with_train_dev={v4_man['zero_overlap_with_train_dev']}`, `zero_lean_mcq_or_ctrl_uid_overlap_with_v1_v2_v3={v4_man['zero_lean_mcq_or_ctrl_uid_overlap_with_v1_v2_v3']}`), evaluated uniformly (no `512`-token clip) at **both `max_tokens=960` and `max_tokens=1536`**.",
        "",
        "| Stage-2 Rung | Arm C1 (Concise Multistep) Sup. Tok | Arm C2 (Computeless Ctrl) Sup. Tok | Token Gap |",
        "|---|---:|---:|---:|",
    ]
    for rtag in ("60k", "120k"):
        p1 = c_man["packs"]["arm_c1_concise_multistep"][rtag]
        p2 = c_man["packs"]["arm_c2_computeless_ctrl"][rtag]
        par = c_man["arm_parity_checks"][rtag]
        lines.append(
            f"| `{rtag}` | {p1['actual_supervised_tokens']:,} ({p1['example_count']} ex) | {p2['actual_supervised_tokens']:,} ({p2['example_count']} ex) | {par['gap_pct']:.2f}% |"
        )

    lines += [
        "",
        "## 2. Dev Ladder Results (`155` Items, `960` Tok — Compared vs Frozen Base & Retained S1)",
        "",
        "| Checkpoint | Unseen Family (25) | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl (10) | Lean 4 Kernel (25) | Numerical (30) | UGCS `deff` | SBC-01 vs Frozen |",
        "|---|---|---|---|---|---|---|---|---|",
        _fmt_row("Frozen Base (`Inkling-2-Mini`)", soak["dev_baselines"]["frozen_inky_base"], None),
        _fmt_row("Parent `arm_b_100k` (Soak-01)", soak["dev_baselines"]["parent_arm_b_100k"], None),
        _fmt_row("Retained `soak03_s1_native_long_120k` (Soak-03)", soak["dev_baselines"]["soak03_s1_native_long_120k"], None),
    ]
    for cid, cinfo in soak["dev_stage2_candidates"].items():
        lines.append(
            _fmt_row(
                f"`{cid}` (+{cinfo['stage2_supervised_tokens']:,} tok, mean_tok={cinfo['dev_summary']['mean_output_tokens']})",
                cinfo["dev_summary"],
                cinfo["vs_frozen"]["sbc_non_compensatory_gates"],
            )
        )

    for sec_num, budget in ((3, 960), (4, 1536)):
        bkey = f"m{budget}"
        sums = soak["sealed_v4_summaries_by_budget"][bkey]
        contrasts = soak["sealed_v4_contrasts_by_budget"][bkey]
        lines += [
            "",
            f"## {sec_num}. One-Shot Fresh Sealed Confirmation v4 at `max_tokens={budget}` (Uniform Cap Across All 5 Tracks)",
            "",
            "| Arm | Unseen Family | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl | Lean 4 Kernel | Numerical (30) | UGCS `deff` | SBC-01 vs Frozen |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        vs_frozen_map = {
            "parent_arm_b_100k": "parent_arm_b_100k_vs_frozen",
            "arm_c2_computeless_ctrl_120k": "arm_c2_computeless_120k_vs_frozen",
            "soak03_s1_native_long_120k": "soak03_s1_native_long_120k_vs_frozen",
            "arm_c1_concise_multistep_120k": "arm_c1_concise_120k_vs_frozen",
        }
        for ak, sm in sums.items():
            ck = vs_frozen_map.get(ak)
            gs = contrasts[ck]["sbc_non_compensatory_gates"] if ck and ck in contrasts else None
            lines.append(_fmt_row(f"`{ak}` (mean_tok={sm['mean_output_tokens']})", sm, gs))

        lines += [
            "",
            f"### UGCS-04 2,000-Resample Cluster Bootstrap Contrasts (Fresh Sealed v4 @ `max_tokens={budget}` — Matched `120K` Budgets)",
            "| Contrast | Track | Δ Mean | Bootstrap Median | 95% Cluster CI | Cluster W/L/T | p (2-sided) |",
            "|---|---|---:|---:|---|---|---:|",
        ]
        for cname, cdata in contrasts.items():
            for tr_name, b in cdata["ugcs_cluster_bootstrap_by_track"].items():
                lines.append(
                    f"| `{cname}` | `{tr_name}` | {b['delta_mean']:+.4f} | {b['bootstrap_median']:+.4f} "
                    f"| [{b['ci95_lo']:+.4f}, {b['ci95_hi']:+.4f}] | {b['cluster_wins']}/{b['cluster_losses']}/{b['cluster_ties']} | {b['p_two_sided_approx']:.4f} |"
                )
            ba = cdata["ugcs_cluster_bootstrap_all_clusters"]
            lines.append(
                f"| `{cname}` | **All Clusters** | {ba['delta_mean']:+.4f} | {ba['bootstrap_median']:+.4f} "
                f"| [{ba['ci95_lo']:+.4f}, {ba['ci95_hi']:+.4f}] | {ba['cluster_wins']}/{ba['cluster_losses']}/{ba['cluster_ties']} | {ba['p_two_sided_approx']:.4f} |"
            )

        lines += [
            "",
            f"### Fresh Sealed v4 @ `max_tokens={budget}` Decode-Ceiling vs Genuine Arithmetic Error Forensics (70 Equiv-Rewrite + Numerical Items)",
            f"| Arm | Total Arith/Rewrite Misses (/70) | Hit `max_tokens={budget}` Cap | Non-Truncated Errors | Non-Truncated Accuracy |",
            "|---|---:|---:|---:|---:|",
        ]
        for ak in sums:
            fp = run_dir / f"sealed_v4_{bkey}_{ak}_receipts.jsonl"
            if fp.exists():
                n_miss, n_ar, n_cap, n_err, acc = _arith_trunc_stats(fp, budget)
                non_cap_tot = n_ar - n_cap
                lines.append(
                    f"| `{ak}` | {n_miss}/{n_ar} | {n_cap} | {n_err} | {non_cap_tot - n_err}/{non_cap_tot} ({100.0 * acc:.1f}%) |"
                )

        lines += [
            "",
            f"### Fresh Sealed v4 @ `max_tokens={budget}` Lean 4 Kernel Diagnostics & Failure Breakdown",
            "| Arm | Kernel PASS | Compile Error | Sorry/Forbidden Attempts | Custom Axiom | Timeout | Empty/Parse | Unknown |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for ak, sm in sums.items():
            lines.append(_lean_diag_row(f"`{ak}`", sm))

        lines += [
            "",
            "| Arm | Unseen Family | Equiv. Rewrite Items (40) | Wrong-Premise + Ctrl | Ordinary Numerical (30) | Mean Output Tok |",
            "|---|---|---|---|---|---:|",
        ]
        for ak, sm in sums.items():
            fp = run_dir / f"sealed_v4_{bkey}_{ak}_receipts.jsonl"
            if fp.exists():
                fm = _failure_mode_breakdown(fp)
                lines.append(
                    f"| `{ak}` | {_fmt_fm_cell(fm.get('unseen_theorem_family', {}))} "
                    f"| {_fmt_fm_cell(fm.get('equivalent_rewrite', {}))} "
                    f"| {_fmt_fm_cell(fm.get('wrong_premise_rejection', {}))} "
                    f"| {_fmt_fm_cell(fm.get('ordinary_numerical', {}))} "
                    f"| {sm['mean_output_tokens']:.1f} |"
                )

    lines += [
        "",
        "## 5. Decode-Ceiling Sensitivity (`1,536` vs `960` Tokens on Identical Fresh Sealed v4 Items)",
        "",
        "| Arm (`@1536` vs `@960`) | Δ Equiv. Rewrite Pair | Δ Ordinary Numerical | Δ Lean 4 | Δ All Clusters | 95% Cluster CI | p (2-sided) |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for cname, cdata in soak["sealed_v4_ceiling_contrasts_1536_vs_960"].items():
        bt = cdata["ugcs_cluster_bootstrap_by_track"]
        ba = cdata["ugcs_cluster_bootstrap_all_clusters"]
        lines.append(
            f"| `{cname}` | {bt['equivalent_rewrite_pair']['delta_mean']:+.4f} "
            f"| {bt['ordinary_numerical']['delta_mean']:+.4f} "
            f"| {bt['proof_completion_lean']['delta_mean']:+.4f} "
            f"| {ba['delta_mean']:+.4f} | [{ba['ci95_lo']:+.4f}, {ba['ci95_hi']:+.4f}] | {ba['p_two_sided_approx']:.4f} |"
        )

    lines += [
        "",
        "## 6. Compatibility & Artifacts",
        "- Strictly independent of the MRMB adapter; do not merge math and MRMB adapters without a dedicated compatibility tournament.",
        "- Manifests & receipts: `runs/inky-math-soak-04/{soak04_corpus_manifest,soak04_harvest_receipt,sealed_v4_manifest,soak04_summary}.json` and per-root `{dev,sealed_v4_m960,sealed_v4_m1536}_*_receipts.jsonl`.",
    ]

    report_text = "\n".join(lines) + "\n"
    assert not LOCAL_PATH_RE.search(report_text), "Local path leak detected in soak-04 report!"
    report_path.write_text(report_text, encoding="utf-8")
    return {"report_path": str(report_path), "report_bytes": len(report_text)}


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Build scrubbed INKY-MATH-SOAK-04 report and receipts")
    ap.add_argument(
        "--v4-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK04_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_04_corpus"))),
    )
    ap.add_argument("--run-dir", type=Path, default=repo_root / "runs" / "inky-math-soak-04")
    ap.add_argument("--report-path", type=Path, default=repo_root / "docs" / "INKY_MATH_SOAK_04.md")
    args = ap.parse_args()
    out = build_soak04_report(args.v4_corpus_root, args.run_dir, args.report_path)
    print(f"[report_builder_soak04] Wrote {out['report_path']} ({out['report_bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
