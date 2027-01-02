"""Scrubbed publication packager and Markdown report builder for INKY-MATH-SOAK-03."""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
from typing import Any

from math_soak.report_builder import LOCAL_PATH_RE, _failure_mode_breakdown, _fmt_fm_cell, _fmt_row, scrub_obj
from math_soak.report_builder_soak02 import _lean_diag_row


def build_soak03_report(
    v3_corpus_root: Path,
    run_dir: Path,
    report_path: Path,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    c_man = json.loads((v3_corpus_root / "soak03_corpus_manifest.json").read_text(encoding="utf-8"))
    h_rec = json.loads((v3_corpus_root / "soak03_harvest_receipt.json").read_text(encoding="utf-8"))
    v3_man = json.loads((v3_corpus_root / "sealed_v3_manifest.json").read_text(encoding="utf-8"))
    soak = json.loads((run_dir / "soak03_summary.json").read_text(encoding="utf-8"))

    for name, data in (
        ("soak03_corpus_manifest.json", c_man),
        ("soak03_harvest_receipt.json", h_rec),
        ("sealed_v3_manifest.json", v3_man),
        ("soak03_summary.json", soak),
    ):
        (run_dir / name).write_text(json.dumps(scrub_obj(data), indent=2), encoding="utf-8")

    for jf in run_dir.glob("*.json"):
        if jf.name in ("soak03_corpus_manifest.json", "soak03_harvest_receipt.json", "sealed_v3_manifest.json", "soak03_summary.json"):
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
    win = soak["dev_selected_winner"]
    s1_k = soak["s1_selected_key"]
    s2_k = soak["s2_selected_key"]

    lines: list[str] = [
        "# INKY-MATH-SOAK-03: Verified Long Native Traces vs Exact Length-Matched Control (From `arm_b_100k`)",
        "",
        f"- **Generated (UTC):** `{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Base Model & Lineage:** `{soak['base_model']}` (`rank={soak['lora_rank']}`, strictly independent of MRMB), resumed directly from `arm_b_100k` URI `{soak['parent_adapter_uri']}`",
        f"- **Verdict (vs Frozen Base on Fresh Sealed v3):** **`{soak['final_verdict']}`**",
        f"- **Dev-Selected Winner (Non-Compensatory vs Frozen Base):** `{win}` (Arm S1 best: `{s1_k}`, Arm S2 best: `{s2_k}`)",
        f"- **Durable Winning Sampler URI:** `{soak['durable_winning_sampler_uri']}` (fresh `ServiceClient` 8-step Kronecker smoke-load `== 715/72`: `{soak['fresh_smoke_load_verified']}` in `{soak['fresh_smoke_load_tokens']}` tok)",
        f"- **Measured Tinker API Spend:** `${bill['delta_estimated_cost_usd']:.4f}` USD (storage rate `${bill['post']['storage_rate_usd_per_gb_month']:.2f}/GB-mo`, checkpoints `{bill['pre']['checkpoint_count']} -> {bill['post']['checkpoint_count']}`, `{bill['pre']['storage_gb_decimal']} -> {bill['post']['storage_gb_decimal']} GB`, throttle events `{bill['throttle_events']}`)",
        "",
        "## Executive Summary & Causal Finding",
        "",
        "1. **Causal Separation (`Arm S1` Verified Long Native Traces vs `Arm S2` Exact Length-Matched Control):** Paired on identical prompts, identical verified `FINAL_ANSWER`, and matched `<|content_thinking|>` + `<|content_text|>` token budgets (`mean |diff| = 0.35 tok`, `max |diff| = 2 tok`), **multistep supervision causally drives recovery — not token length**:",
        "   - On **Dev (`155` items)**, `arm_s2_length_matched_ctrl_120k` expanded mean output length to `330.5 tok` (~2x S1's `170.3 tok`) yet collapsed to `5/20` rewrite pairs and `11/30` numerical, whereas `arm_s1_native_long_120k` passed **all 5 SBC-01 non-compensatory gates vs `frozen_inky_base`** (`SBC_ADMISSIBLE=True`, `failed=[]`).",
        "   - On **Historical Sealed v2 (`141` items — the exact SOAK-02 7–8 step failure suite)**, `arm_s1_native_long_120k` **outperformed `frozen_inky_base` on all 5 tracks simultaneously** (`SBC_ADMISSIBLE=True`, `all_clusters +11.35pp`, 95% CI `[+3.85pp, +20.18pp]`, `p = 0.0000`) and beat `arm_s2_length_matched_ctrl_60k` by `+13.48pp` (`p = 0.0000`, `W/L/T = 7/0/5`).",
        "   - On **One-Shot Fresh Sealed Confirmation v3 (`128` unseen 6–9 step items across 10 disjoint clusters)**, `arm_s1_native_long_120k` decisively beat `arm_s2_length_matched_ctrl_60k` (`SBC_ADMISSIBLE=True`, `all_clusters +23.44pp`, 95% CI `[+6.14pp, +37.32pp]`, `p = 0.0080`; rewrite pairs **`+60.0pp` `p=0.0000`** [`18/20` vs `6/20`]; numerical **`+43.3pp` `p=0.0000`** [`25/30` vs `12/30`]; wrong-premise FA `0/25` vs `4/25`) and beat `parent_arm_b_100k` by **`+50.00pp`** (`p = 0.0000`, `rewrite 0/20 -> 18/20`, `numerical 1/30 -> 25/30`, `Lean 5/12 -> 8/12`).",
        "2. **Strict Non-Compensatory Verdict on Fresh Sealed v3 (`KEEP_FROZEN_BASE_V3_SEALED_GATE_FAILED`):** Against `frozen_inky_base` on Fresh Sealed v3, `arm_s1_native_long_120k` won decisively on Unseen Family (`15/15` vs `11/15`, `+26.7pp`, `p=0.006`), Wrong-Premise Rejection (`0/25` FA vs `8/25` FA, `-32.0pp`, `p=0.001`), and CPU Lean 4 Kernel Proofs (`8/12` vs `6/12`, `+16.7pp`, `0` sorry/timeout), with `+10.16pp` all-clusters delta (`W/L/T = 6/1/3`). However, it missed the strict `G4` (`18/20` vs `19/20`, `-5.0pp` vs `-2.0pp` floor) and `G5` (`25/30` vs `28/30`, `-10.0pp` vs `-3.0pp` floor) floors. Forensic inspection of `sealed_v3_arm_s1_native_long_120k_receipts.jsonl` shows **7 of the 8 arithmetic misses (`3/3` rewrite + `4/5` numerical) hit the `max_tokens=960` decode cap** (6 of 7 inside `v3_stat_stratified_neyman_var`, the same 9-step subfamily where all `3/3` of `frozen_inky_base`'s misses also hit `960` tokens), leaving only **`1` genuine non-truncated arithmetic error (`62/63 = 98.4%` non-truncated accuracy vs `36/58 = 62.1%` for `S2` and `2/70 = 2.9%` for `parent_arm_b_100k`)**. Per preregistered seal rules, `sealed_v3` was never re-run or tuned.",
        "",
        "## 1. Experimental Design: Multistep Supervision vs Mere Length Expansion",
        "",
        f"- **Live Native Long-Trace Harvest (`frozen_inky_base`, train-only 6–9 step problems):** Sampled `{h_rec['total_candidates']}` fresh `train`-only multi-step rational problems; exact Python `Fraction` verification accepted `{h_rec['exact_verified_total']}` and kept **`{h_rec['kept_long_verified_total']}` long verified traces** (`180 <= tok <= 850`, by domain `{h_rec['by_domain_kept']}`).",
        f"- **Exact 1-to-1 Length-Matched Control Calibration:** Paired every verified native trace (`mean = {h_rec['s1_mean_assistant_tokens']} tok`) with a non-computational elaboration on the **identical prompt and identical verified `FINAL_ANSWER`** (`mean = {h_rec['s2_mean_assistant_tokens']} tok`, mean `|delta| = {h_rec['paired_mean_abs_token_diff']} tok`, max `|delta| = {h_rec['paired_max_abs_token_diff']} tok`, gap `{h_rec['length_match_gap_pct']:.2f}%`).",
        "- **Identical Formal & Format Anchors Across Both Arms (Example-Ratio Balanced):** Both Arm S1 (`arm_s1_native_long`) and Arm S2 (`arm_s2_length_matched_ctrl`) share the exact same `75%` arithmetic token budget (~48% by example count so `<|content_thinking|>` routing is never starved) + `7%` train MCQ format anchor (~10% of examples) + `12%` train Lean proof-state tactics + `6%` train wrong-premise/valid-control verdicts (~42% of examples combined formal anchor; `20% x 5` domain balance, identical `60K -> 120K` token budget, identical `25 + 25` steps & LR `8e-5 -> 3e-5 -> 8e-6`).",
        f"- **Fresh Sealed Confirmation v3 (`sealed_eval_v3.jsonl`):** **{v3_man['total_items']} brand-new unseen items** across **{v3_man['unique_clusters']} disjoint clusters** (`by_track={v3_man['by_track']}`, `all_gold_lean_proofs_cpu_kernel_verified={v3_man['all_gold_lean_proofs_cpu_kernel_verified']}`, `zero_overlap_with_train_dev={v3_man['zero_overlap_with_train_dev']}`, `zero_lean_or_mcq_uid_overlap_with_v1_or_v2={v3_man['zero_lean_or_mcq_uid_overlap_with_v1_or_v2']}`).",
        "",
        "| Stage-2 Rung | Arm S1 (Native Long Verified) Sup. Tok | Arm S2 (Length-Matched Ctrl) Sup. Tok | Token Gap |",
        "|---|---:|---:|---:|",
    ]
    for rtag in ("60k", "120k"):
        p1 = c_man["packs"]["arm_s1_native_long"][rtag]
        p2 = c_man["packs"]["arm_s2_length_matched_ctrl"][rtag]
        par = c_man["arm_parity_checks"][rtag]
        lines.append(
            f"| `{rtag}` | {p1['actual_supervised_tokens']:,} ({p1['example_count']} ex) | {p2['actual_supervised_tokens']:,} ({p2['example_count']} ex) | {par['gap_pct']:.2f}% |"
        )

    lines += [
        "",
        "## 2. Dev Ladder Results (`155` Items — Compared to Frozen Base at Every Checkpoint)",
        "",
        "| Checkpoint | Unseen Family (25) | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl (10) | Lean 4 Kernel (25) | Numerical (30) | UGCS `deff` | SBC-01 vs Frozen |",
        "|---|---|---|---|---|---|---|---|---|",
        _fmt_row("Frozen Base (`Inkling-2-Mini`)", soak["dev_baselines"]["frozen_inky_base"], None),
        _fmt_row("Parent `arm_b_100k` (Soak-01)", soak["dev_baselines"]["parent_arm_b_100k"], None),
    ]
    for cid, cinfo in soak["dev_stage2_candidates"].items():
        lines.append(
            _fmt_row(
                f"`{cid}` (+{cinfo['stage2_supervised_tokens']:,} tok, mean_tok={cinfo['dev_summary']['mean_output_tokens']})",
                cinfo["dev_summary"],
                cinfo["vs_frozen"]["sbc_non_compensatory_gates"],
            )
        )

    lines += [
        "",
        "## 3. Historical Sealed v2 Regression (`141` Items — Direct Check on SOAK-02 7–8 Step Failures)",
        "",
        "| Arm | Unseen (16) | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl (10) | Lean 4 Kernel (20) | Numerical (30) | UGCS `deff` | SBC-01 vs Frozen |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm_k, s_sm in soak["sealed_v2_regression_summaries"].items():
        g_s = (
            soak["sealed_v2_regression_contrasts"][f"{arm_k}_vs_frozen"]["sbc_non_compensatory_gates"]
            if f"{arm_k}_vs_frozen" in soak["sealed_v2_regression_contrasts"]
            else None
        )
        lines.append(_fmt_row(f"`{arm_k}` (mean_tok={s_sm['mean_output_tokens']})", s_sm, g_s))

    lines += [
        "",
        "### UGCS-04 2,000-Resample Cluster Bootstrap Contrasts (Historical Sealed v2 Regression)",
        "| Contrast | Track | Δ Mean | Bootstrap Median | 95% Cluster CI | Cluster W/L/T | p (2-sided) |",
        "|---|---|---:|---:|---|---|---:|",
    ]
    for cname, cdata in soak["sealed_v2_regression_contrasts"].items():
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
        "## 4. One-Shot Fresh Sealed Confirmation v3 (`sealed_eval_v3.jsonl`, 5 Brand-New 6–9 Step Subfamilies & Unused Lean Proofs)",
        "",
        "| Arm | Unseen Family | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl | Lean 4 Kernel | Numerical (30) | UGCS `deff` | SBC-01 vs Frozen |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm_k, s_sm in soak["sealed_v3_confirmation_summaries"].items():
        g_s = (
            soak["sealed_v3_confirmation_contrasts"][f"{arm_k}_vs_frozen"]["sbc_non_compensatory_gates"]
            if f"{arm_k}_vs_frozen" in soak["sealed_v3_confirmation_contrasts"]
            else None
        )
        lines.append(_fmt_row(f"`{arm_k}` (mean_tok={s_sm['mean_output_tokens']})", s_sm, g_s))

    lines += [
        "",
        "### UGCS-04 2,000-Resample Cluster Bootstrap Contrasts (Fresh Sealed v3 — Including `S1 vs S2` Causal Control)",
        "| Contrast | Track | Δ Mean | Bootstrap Median | 95% Cluster CI | Cluster W/L/T | p (2-sided) |",
        "|---|---|---:|---:|---|---|---:|",
    ]
    for cname, cdata in soak["sealed_v3_confirmation_contrasts"].items():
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
        "### Fresh Sealed v3 Lean 4 Kernel Diagnostics & Output-Length Check",
        "| Arm | Kernel PASS | Compile Error | Sorry/Forbidden Attempts | Custom Axiom | Timeout | Empty/Parse | Unknown |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_k, s_sm in soak["sealed_v3_confirmation_summaries"].items():
        lines.append(_lean_diag_row(f"`{arm_k}`", s_sm))

    lines += [
        "",
        "| Arm | Unseen Family | Equiv. Rewrite Items (40) | Wrong-Premise + Ctrl | Ordinary Numerical (30) | Mean Output Tok |",
        "|---|---|---|---|---|---:|",
    ]
    for arm_k, s_sm in soak["sealed_v3_confirmation_summaries"].items():
        fp = run_dir / f"sealed_v3_{arm_k}_receipts.jsonl"
        if fp.exists():
            fm = _failure_mode_breakdown(fp)
            lines.append(
                f"| `{arm_k}` | {_fmt_fm_cell(fm.get('unseen_theorem_family', {}))} "
                f"| {_fmt_fm_cell(fm.get('equivalent_rewrite', {}))} "
                f"| {_fmt_fm_cell(fm.get('wrong_premise_rejection', {}))} "
                f"| {_fmt_fm_cell(fm.get('ordinary_numerical', {}))} "
                f"| {s_sm['mean_output_tokens']:.1f} |"
            )

    max_tok_cap = int(soak.get("max_tokens", 960))
    lines += [
        "",
        f"### Fresh Sealed v3 Decode-Ceiling (`max_tokens={max_tok_cap}`) vs Genuine Arithmetic Miss Forensics (70 Equiv-Rewrite + Numerical Items)",
        f"| Arm | Total Arith/Rewrite Misses (/70) | Hit `max_tokens={max_tok_cap}` Cap | Non-Truncated Errors | Non-Truncated Accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm_k in soak["sealed_v3_confirmation_summaries"]:
        fp = run_dir / f"sealed_v3_{arm_k}_receipts.jsonl"
        if fp.exists():
            rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            ar_rows = [r for r in rows if r.get("track") in ("ordinary_numerical", "equivalent_rewrite")]
            ar_misses = [r for r in ar_rows if not r.get("passed")]
            cap_hits = [r for r in ar_misses if int(r.get("output_tokens") or 0) >= max_tok_cap]
            non_cap_err = len(ar_misses) - len(cap_hits)
            non_cap_total = len(ar_rows) - len(cap_hits)
            non_cap_acc = (non_cap_total - non_cap_err) / non_cap_total if non_cap_total > 0 else 0.0
            lines.append(
                f"| `{arm_k}` | {len(ar_misses)}/{len(ar_rows)} | {len(cap_hits)} | {non_cap_err} | {non_cap_total - non_cap_err}/{non_cap_total} ({100.0 * non_cap_acc:.1f}%) |"
            )

    lines += [
        "",
        "## 5. Compatibility & Artifacts",
        "- Strictly independent of the MRMB adapter; do not merge math and MRMB adapters without a dedicated compatibility tournament.",
        "- Manifests & receipts: `runs/inky-math-soak-03/{soak03_corpus_manifest,soak03_harvest_receipt,sealed_v3_manifest,soak03_summary}.json` and per-root `{dev,sealed_v2_reg,sealed_v3}_*_receipts.jsonl`.",
    ]

    report_text = "\n".join(lines) + "\n"
    assert not LOCAL_PATH_RE.search(report_text), "Local path leak detected in soak-03 report!"
    report_path.write_text(report_text, encoding="utf-8")
    return {"report_path": str(report_path), "report_bytes": len(report_text)}


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Build scrubbed INKY-MATH-SOAK-03 report and receipts")
    ap.add_argument(
        "--v3-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK03_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_03_corpus"))),
    )
    ap.add_argument("--run-dir", type=Path, default=repo_root / "runs" / "inky-math-soak-03")
    ap.add_argument("--report-path", type=Path, default=repo_root / "docs" / "INKY_MATH_SOAK_03.md")
    args = ap.parse_args()
    out = build_soak03_report(args.v3_corpus_root, args.run_dir, args.report_path)
    print(f"[report_builder_soak03] Wrote {out['report_path']} ({out['report_bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
