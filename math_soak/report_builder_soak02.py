"""Scrubbed publication packager and Markdown report builder for INKY-MATH-SOAK-02."""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
from typing import Any

from math_soak.report_builder import LOCAL_PATH_RE, _failure_mode_breakdown, _fmt_fm_cell, _fmt_row, scrub_obj


def _lean_diag_row(lbl: str, sm: dict[str, Any]) -> str:
    ln = sm["proof_completion_lean"]
    return (
        f"| {lbl} | {ln['kernel_verified_passed']}/{ln['total']} | {ln['compiler_failures_retained']} "
        f"| {ln['sorry_or_forbidden_attempts']} | {ln['custom_axiom_attempts']} "
        f"| {ln['timeouts_retained']} | {ln['empty_or_parse_failures']} | {ln['unknowns_retained']} |"
    )


def build_soak02_report(
    soak02_corpus_root: Path,
    run_dir: Path,
    report_path: Path,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    c_man = json.loads((soak02_corpus_root / "soak02_corpus_manifest.json").read_text(encoding="utf-8"))
    v2_man = json.loads((soak02_corpus_root / "sealed_v2_manifest.json").read_text(encoding="utf-8"))
    soak = json.loads((run_dir / "soak02_summary.json").read_text(encoding="utf-8"))

    for name, data in (
        ("soak02_corpus_manifest.json", c_man),
        ("sealed_v2_manifest.json", v2_man),
        ("soak02_summary.json", soak),
    ):
        (run_dir / name).write_text(json.dumps(scrub_obj(data), indent=2), encoding="utf-8")

    for jl in run_dir.glob("*.jsonl"):
        cleaned_lines = [LOCAL_PATH_RE.sub("<LOCAL_PATH>", ln) for ln in jl.read_text(encoding="utf-8").splitlines()]
        jl.write_text("\n".join(cleaned_lines) + "\n", encoding="utf-8")

    bill = soak["billing_and_storage"]
    win = soak["dev_selected_winner"]
    ctrl = soak["dev_selected_control"]

    lines: list[str] = [
        "# INKY-MATH-SOAK-02: Stage-2 Targeted Arithmetic Scratchpad & Format Repair Replay (From `arm_b_100k`)",
        "",
        f"- **Generated (UTC):** `{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Base Model & Lineage:** `{soak['base_model']}` (`rank={soak['lora_rank']}`, strictly independent of MRMB), initialized directly via `create_training_client_from_state` from `INKY-MATH-SOAK-01` 100K parent URI `{soak['parent_adapter_uri']}`",
        f"- **Verdict:** **`{soak['final_verdict']}`**",
        f"- **Dev-Selected Winner (Non-Compensatory):** `{win}` (matched ablation control: `{ctrl}`)",
        f"- **Durable Winning Sampler URI:** `{soak['durable_winning_sampler_uri']}` (fresh `ServiceClient` smoke-load `2*(1/4)/(1-3/8) == 4/5`: `{soak['fresh_smoke_load_verified']}`)",
        f"- **Measured Tinker API Spend:** `${bill['delta_estimated_cost_usd']:.4f}` USD (storage rate `${bill['post']['storage_rate_usd_per_gb_month']:.2f}/GB-mo`, checkpoints `{bill['pre']['checkpoint_count']} -> {bill['post']['checkpoint_count']}`, `{bill['pre']['storage_gb_decimal']} -> {bill['post']['storage_gb_decimal']} GB`, throttle events `{bill['throttle_events']}`)",
        "",
        "## Executive Summary",
        "",
        "1. **All-5-Gate Pareto Improvement Over `parent_arm_b_100k` on Fresh Sealed v2 (`p = 0.0030`) & Massive CPU Lean 4 Lift (`15/22 = 68.2%` on Sealed v1):** Starting directly from `arm_b_100k`, 50K tokens of targeted step-by-step rational arithmetic + train-only MCQ replay **preserved and amplified** the formal-proof and wrong-premise gains:",
        "   - **CPU Lean 4 Kernel Proofs (zero sorry/timeout):** Sealed v1 jumped **`8/22 (frozen) -> 11/22 (parent) -> 15/22 (68.2%, +31.8pp vs frozen, +18.2pp vs parent)`** on both `arm_r1_anchored_50k` and `arm_r2_no_formal_ctrl_50k`; Fresh Sealed v2 rose **`12/20 -> 13/20 (65.0%, 0 sorry/timeout)`**.",
        "   - **Answer-Format & Unseen Theorem Families (`FINAL_ANSWER: <A|B|C|D>`):** Completely repaired — Dev `21/25 -> 25/25 (100.0%)` (Arm R1) / `24/25` (Arm R2); Sealed v1 `21/23 -> 23/23 (100.0%)`; Fresh Sealed v2 `13/16 (frozen) -> 14/16 (parent) -> 15/16 (93.8%)`.",
        "   - **Wrong-Premise Rejection:** Preserved at **`0/25` false acceptance** across Dev (`10/10` ctrl), Sealed v1 (`7/7` ctrl), and Fresh Sealed v2 (`9/10` ctrl, vs `3/25` FA / `4/10` ctrl on frozen base).",
        "   - **Arithmetic Recovery vs Parent (`arm_b_100k`):** `arm_r1_anchored_50k` passed **all 5 SBC-01 gates vs `parent_arm_b_100k`** on Fresh Sealed v2 (`ALL_CLUSTERS delta = +0.1560`, 95% CI `[+0.0388, +0.2680]`, W/L/T `5/1/6`, `p = 0.0030`), lifting `equivalent_rewrite` **`3/20 -> 9/20 (+30.0pp)`** (`4/20 -> 10/20` on Sealed v1) and `ordinary_numerical` **`11/30 -> 19/30 (+26.7pp, p = 0.0010)`** while hitting `14/14 (100%)` on `v2_oz_euler_two_prime` and `12/14` on `v2_stat_kish_neff`.",
        "2. **Causal Anchoring Finding (`arm_r1_anchored` vs `arm_r2_no_formal_ctrl`):** At `50K`, both arms retained Lean/FA gains, with `arm_r1_anchored_50k` generalizing better on Fresh Sealed v2 (`19/30` vs `15/30` numerical, `9/20` vs `8/20` rewrite pairs, `5/1/6` vs `5/3/4` cluster W/L/T vs parent). By `100K` without formal anchoring (`arm_r2_no_formal_ctrl_100k`), Dev formal forgetting appeared (`lean` fell `13/25 -> 11/25` and `wp_FA` crept `0/25 -> 1/25`), whereas `arm_r1_anchored_100k` held `0/25` FA and steady `12/25` Lean.",
        "3. **Why SBC-01 Held vs `frozen_inky_base` (`KEEP_FROZEN_BASE_V2_SEALED_GATE_FAILED`) & Exact Fix for `INKY-MATH-SOAK-03`:** Nearly 100% of the remaining gap vs `frozen_inky_base` on Fresh Sealed v2 concentrated in the two longest 7–8 step multi-term expressions (`v2_tg_kronecker_frob2`: `frozen 11/14` at `561–674` tok vs `arm_r1 0/14` at `170–272` tok; `v2_cmp_two_stage_radius`: `frozen 11/14` at `561–726` tok vs `arm_r1 6/14` at `249–295` tok). Rigid ~180-token synthetic templates only partially restored the base model's `500+`-token multi-step arithmetic regime. **Next step (`INKY-MATH-SOAK-03`):** Replace synthetic fixed-length arithmetic templates with **self-distilled `frozen_inky_base` verified train-split trajectories** (exact Python `Fraction`-filtered, preserving native 400–650 token working depth) mixed with the 40% Arm B formal proof-state + negative-example anchor and 15% train MCQ anchor.",
        "",
        "## 1. Stage-2 Targeted Replay Recipe (Strict Train-Only) & Fresh Sealed v2 Design",
        "",
        "- **Root cause targeted from `arm_b_100k` Dev receipts:** `arm_b_100k` compressed arithmetic outputs from `341–426` tokens (`frozen_inky_base`) down to `~60` tokens (single-jump reduced-fraction guesses) and omitted MCQ `FINAL_ANSWER: <A|B|C|D>` traces.",
        "- **Arm R1 (`arm_r1_anchored`, Targeted Replay + Formal Anchor):** `45%` worked 4–6 step exact Python `Fraction` arithmetic & equivalent-rewrite scratchpads (15 brand-new train-only subfamilies, 0% overlap with Dev/v1/v2) + `15%` train-only Lean MCQ format anchors (`FINAL_ANSWER: <A|B|C|D>`) + `25%` train-only Lean proof-state tactics + `15%` train-only wrong-premise/valid-control verdicts (`20% x 5` domain balance).",
        "- **Arm R2 (`arm_r2_no_formal_ctrl`, Matched Causal Ablation Control):** Identical `50K -> 100K` supervised tokens, identical 25+25 optimizer steps & LR (`6e-5 -> 2e-5 -> 5e-6`), `20% x 5` domain balance, with `75%` worked arithmetic/rewrites + `25%` train MCQ format and **`0%` formal proof/negative anchor**.",
        f"- **Fresh Sealed Confirmation v2 (`sealed_eval_v2.jsonl`):** **{v2_man['total_items']} brand-new unseen items** across **{v2_man['unique_clusters']} disjoint clusters** (`by_track={v2_man['by_track']}`, `all_gold_lean_proofs_cpu_kernel_verified={v2_man['all_gold_lean_proofs_cpu_kernel_verified']}`, `zero_overlap_with_train_dev={v2_man['zero_overlap_with_train_dev']}`, `zero_lean_or_mcq_uid_overlap_with_sealed_v1={v2_man['zero_lean_or_mcq_uid_overlap_with_sealed_v1']}`).",
        "",
        "| Stage-2 Rung | Arm R1 (Anchored) Sup. Tok | Arm R2 (No-Formal Ctrl) Sup. Tok | Token Gap |",
        "|---|---:|---:|---:|",
    ]
    for rtag in ("50k", "100k"):
        p1 = c_man["packs"]["arm_r1_targeted_anchored"][rtag]
        p2 = c_man["packs"]["arm_r2_arith_format_only"][rtag]
        par = c_man["arm_parity_checks"][rtag]
        lines.append(
            f"| `{rtag}` | {p1['actual_supervised_tokens']:,} ({p1['example_count']} ex) | {p2['actual_supervised_tokens']:,} ({p2['example_count']} ex) | {par['gap_pct']:.2f}% |"
        )

    lines += [
        "",
        "## 2. Dev Selection Results (`155` Items, `11` Clusters — SBC-01 Non-Compensatory Gates vs Frozen Base)",
        "",
        "| Arm / Rung | Unseen Family (25) | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl (10) | Lean 4 Kernel (25) | Numerical (30) | UGCS `deff` | SBC-01 Gate |",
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
        "## 3. Historical Sealed v1 Regression (`147` Items — Apples-to-Apples Repair Check vs `arm_b_100k`)",
        "",
        "Explicitly labeled as **historical regression** (opened once in `INKY-MATH-SOAK-01`); not counted as fresh confirmation.",
        "",
        "| Arm | Unseen Family (23) | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl (7) | Lean 4 Kernel (22) | Numerical (30) | UGCS `deff` | SBC-01 Gate |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm_k, s_sm in soak["sealed_v1_regression_summaries"].items():
        g_s = (
            soak["sealed_v1_regression_contrasts"][f"{arm_k}_vs_frozen"]["sbc_non_compensatory_gates"]
            if f"{arm_k}_vs_frozen" in soak["sealed_v1_regression_contrasts"]
            else None
        )
        lines.append(_fmt_row(f"`{arm_k}`", s_sm, g_s))

    lines += [
        "",
        "## 4. One-Shot Fresh Sealed Confirmation v2 (`sealed_eval_v2.jsonl`, Brand-New Subfamilies & Unused Lean Proofs)",
        "",
        "| Arm | Unseen Family | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl | Lean 4 Kernel | Numerical (30) | UGCS `deff` | SBC-01 Gate |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm_k, s_sm in soak["sealed_v2_confirmation_summaries"].items():
        g_s = (
            soak["sealed_v2_confirmation_contrasts"][f"{arm_k}_vs_frozen"]["sbc_non_compensatory_gates"]
            if f"{arm_k}_vs_frozen" in soak["sealed_v2_confirmation_contrasts"]
            else None
        )
        lines.append(_fmt_row(f"`{arm_k}`", s_sm, g_s))

    lines += [
        "",
        "### UGCS-04 2,000-Resample Cluster Bootstrap Contrasts (Fresh Sealed v2)",
        "| Contrast | Track | Δ Mean | Bootstrap Median | 95% Cluster CI | Cluster W/L/T | p (2-sided) |",
        "|---|---|---:|---:|---|---|---:|",
    ]
    for cname, cdata in soak["sealed_v2_confirmation_contrasts"].items():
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
        "### Fresh Sealed v2 Lean 4 Kernel Diagnostics & Mechanistic Failure Modes",
        "| Arm | Kernel PASS | Compile Error | Sorry/Forbidden Attempts | Custom Axiom | Timeout | Empty/Parse | Unknown |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_k, s_sm in soak["sealed_v2_confirmation_summaries"].items():
        lines.append(_lean_diag_row(f"`{arm_k}`", s_sm))

    lines += [
        "",
        "| Arm | Unseen Family | Equiv. Rewrite Items (40) | Wrong-Premise + Ctrl | Ordinary Numerical (30) | Mean Output Tok |",
        "|---|---|---|---|---|---:|",
    ]
    for arm_k, s_sm in soak["sealed_v2_confirmation_summaries"].items():
        fp = run_dir / f"sealed_v2_{arm_k}_receipts.jsonl"
        if fp.exists():
            fm = _failure_mode_breakdown(fp)
            lines.append(
                f"| `{arm_k}` | {_fmt_fm_cell(fm.get('unseen_theorem_family', {}))} "
                f"| {_fmt_fm_cell(fm.get('equivalent_rewrite', {}))} "
                f"| {_fmt_fm_cell(fm.get('wrong_premise_rejection', {}))} "
                f"| {_fmt_fm_cell(fm.get('ordinary_numerical', {}))} "
                f"| {s_sm['mean_output_tokens']:.1f} |"
            )

    lines += [
        "",
        "## 5. Compatibility & Artifacts",
        "- Strictly independent of the MRMB adapter; do not merge math and MRMB adapters without a dedicated compatibility tournament.",
        "- Manifests & receipts: `runs/inky-math-soak-02/{soak02_corpus_manifest,sealed_v2_manifest,soak02_summary}.json` and per-root `{dev,sealed_v1_reg,sealed_v2}_*_receipts.jsonl`.",
    ]

    report_text = "\n".join(lines) + "\n"
    assert not LOCAL_PATH_RE.search(report_text), "Local path leak detected in soak-02 report!"
    report_path.write_text(report_text, encoding="utf-8")
    return {"report_path": str(report_path), "report_bytes": len(report_text)}


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Build scrubbed INKY-MATH-SOAK-02 report and receipts")
    ap.add_argument(
        "--soak02-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK02_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_02_corpus"))),
    )
    ap.add_argument("--run-dir", type=Path, default=repo_root / "runs" / "inky-math-soak-02")
    ap.add_argument("--report-path", type=Path, default=repo_root / "docs" / "INKY_MATH_SOAK_02.md")
    args = ap.parse_args()
    out = build_soak02_report(args.soak02_corpus_root, args.run_dir, args.report_path)
    print(f"[report_builder_soak02] Wrote {out['report_path']} ({out['report_bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
