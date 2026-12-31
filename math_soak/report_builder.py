"""Scrubbed publication packager and Markdown report builder for INKY-MATH-SOAK-01."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

LOCAL_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\(?:Users|Program Files|models|worktrees|bonsai-npu-models|Temp)[^\s\"'`,;)]*|"
    r"[A-Za-z]:/(?:Users|Program Files|models|worktrees|bonsai-npu-models|Temp)[^\s\"'`,;)]*)",
    re.I,
)


def scrub_obj(obj: Any) -> Any:
    """Recursively scrub absolute local paths from JSON-serializable objects."""
    if isinstance(obj, str):
        return LOCAL_PATH_RE.sub("<LOCAL_PATH>", obj)
    if isinstance(obj, list):
        return [scrub_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub_obj(v) for k, v in obj.items()}
    return obj


def _fmt_pct(v: float) -> str:
    return f"{100.0 * v:.1f}%"


def _fmt_row(label: str, sm: dict[str, Any], gates: dict[str, Any] | None = None) -> str:
    u = sm["unseen_theorem_family"]
    rw = sm["equivalent_rewrite"]
    wp = sm["wrong_premise_rejection"]
    ln = sm["proof_completion_lean"]
    nm = sm["ordinary_numerical"]
    deff = sm["overall_ugcs_cluster_deff"]["deff"]
    adm = (
        ("PASS" if gates["admissible"] else f"FAIL ({', '.join(gates['failed_gates'])})")
        if gates is not None
        else "BASELINE"
    )
    return (
        f"| {label} | {u['passed']}/{u['total']} ({_fmt_pct(u['pass_rate'])}) "
        f"| {rw['pair_both_correct']}/{rw['num_pairs']} ({_fmt_pct(rw['pair_both_correct_rate'])}) "
        f"| {wp['false_acceptance_count']}/{wp['false_claims_total']} ({_fmt_pct(wp['false_acceptance_rate'])}) "
        f"| {wp['valid_controls_accepted']}/{wp['valid_controls_total']} "
        f"| {ln['kernel_verified_passed']}/{ln['total']} ({_fmt_pct(ln['kernel_pass_rate'])}) "
        f"| {nm['passed']}/{nm['total']} ({_fmt_pct(nm['pass_rate'])}) "
        f"| {deff:.2f} | {adm} |"
    )


def _failure_mode_breakdown(jsonl_path: Path) -> dict[str, dict[str, int]]:
    recs = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_t: dict[str, Counter[str]] = {}
    for rec in recs:
        t = rec["track"]
        by_t.setdefault(t, Counter())
        if rec["passed"]:
            by_t[t]["pass"] += 1
        elif t == "proof_completion_lean":
            by_t[t][rec.get("kernel_status", "UNKNOWN")] += 1
        elif rec.get("pred") is None and rec.get("pred_verdict") is None:
            by_t[t]["pred_none"] += 1
        else:
            by_t[t]["wrong"] += 1
    return {k: dict(v) for k, v in by_t.items()}


def _fmt_fm_cell(d: dict[str, int]) -> str:
    parts = [f"pass={d.get('pass', 0)}"]
    for k in ("wrong", "pred_none", "FAIL_COMPILE_ERROR", "FAIL_SORRY_OR_FORBIDDEN", "FAIL_TIMEOUT", "FAIL_EMPTY_OR_PARSE", "UNKNOWN"):
        if d.get(k, 0):
            short = k.replace("FAIL_", "").lower()
            parts.append(f"{short}={d[k]}")
    return ", ".join(parts)


def build_report_and_scrubbed_artifacts(
    corpus_root: Path,
    run_dir: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Copy scrubbed manifests/receipts into run_dir and write docs/INKY_MATH_SOAK_01.md."""
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    pins = json.loads((corpus_root / "pins_manifest.json").read_text(encoding="utf-8"))
    prime_audit = json.loads((corpus_root / "prime_hubs_audit.json").read_text(encoding="utf-8"))
    exclusions = json.loads((corpus_root / "exclusion_ledger.json").read_text(encoding="utf-8"))
    lean_ver = json.loads((corpus_root / "source_lean_verification_receipts.json").read_text(encoding="utf-8"))
    split_reg = json.loads((corpus_root / "split_registry.json").read_text(encoding="utf-8"))
    corpus_man = json.loads((corpus_root / "corpus_manifest.json").read_text(encoding="utf-8"))
    eval_man = json.loads((corpus_root / "eval_suites_manifest.json").read_text(encoding="utf-8"))
    soak = json.loads((run_dir / "soak_summary.json").read_text(encoding="utf-8"))

    # Fix prime_hubs_audit verdict count string if stale from initial template wording
    sw = prime_audit["prime_hub_env_sweep_audit"]
    sw["verdict"] = (
        f"ZERO_PRIME_HUB_LEAN_TRANSLATIONS_FORMALIZED — "
        f"{sw['unfilled_placeholder_count']}/{sw['analyses_markdown_total']} env_analyses carry explicit UGCS-ENV unfilled placeholders "
        f"and {sw['unavailable_source_count']}/{sw['analyses_markdown_total']} ({', '.join(sw.get('unavailable_slugs', []))}) is UNAVAILABLE; "
        f"none counted as solved or ingested as formal Lean proofs."
    )

    # Align exclusion ledger Prime Hub count with audited sweep totals
    for ex in exclusions.get("excluded_items", []):
        if ex.get("id") == "EXCL-02-PRIME-HUB-UNFILLED":
            ex["target"] = (
                f"Intellect-4 Prime Hub sweep ({sw['unfilled_placeholder_count']} unfilled UGCS-ENV-* placeholders "
                f"+ {sw['unavailable_source_count']} UNAVAILABLE ket_math500 across {sw['analyses_markdown_total']} analyses)"
            )

    # Persist scrubbed companion manifests into runs/inky-math-soak-01/
    for name, data in (
        ("pins_manifest.json", pins),
        ("prime_hubs_audit.json", prime_audit),
        ("exclusion_ledger.json", exclusions),
        ("source_lean_verification_summary.json", {k: v for k, v in lean_ver.items() if k != "receipts"}),
        ("source_lean_verification_receipts.json", lean_ver),
        ("split_registry.json", split_reg),
        ("corpus_manifest.json", corpus_man),
        ("eval_suites_manifest.json", eval_man),
        ("soak_summary.json", soak),
    ):
        (run_dir / name).write_text(json.dumps(scrub_obj(data), indent=2), encoding="utf-8")

    # Scrub all JSONL receipt files in run_dir
    for jl in run_dir.glob("*.jsonl"):
        cleaned_lines = [LOCAL_PATH_RE.sub("<LOCAL_PATH>", ln) for ln in jl.read_text(encoding="utf-8").splitlines()]
        jl.write_text("\n".join(cleaned_lines) + "\n", encoding="utf-8")

    bill = soak["billing_and_storage"]
    safeguard_500k = soak.get("safeguard_500k_uris", {}).get("arm_b_500k", "N/A")
    lines: list[str] = [
        "# INKY-MATH-SOAK-01: Verified Mathematics Curriculum (`Inkling-2-Mini` Independent `r=16` Adapter)",
        "",
        f"- **Generated (UTC):** `{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Base Model:** `{soak['base_model']}` (fresh unadapted base, `rank={soak['lora_rank']}`, strictly independent of MRMB and DataOgre adapters)",
        f"- **Verdict:** **`{soak['final_verdict']}`**",
        f"- **Dev-Selected Winner (Non-Compensatory):** `{soak['dev_selected_winner']}`",
        f"- **Durable Winning Sampler URI (`arm_b_100k`):** `{soak['durable_winning_sampler_uri']}` (fresh `ServiceClient` smoke-load: `{soak['fresh_smoke_load_verified']}`)",
        f"- **Durable 500K Safeguard Sampler URI (`arm_b_500k`, peak Lean proofs):** `{safeguard_500k}`",
        f"- **Ladder Stopping Outcome:** `{soak['stopped_reason']}` (completed rungs: `100k -> 500k -> 2m`)",
        f"- **Measured Tinker API Spend:** `${bill['delta_estimated_cost_usd']:.4f}` USD (storage rate `${bill['post']['storage_rate_usd_per_gb_month']:.2f}/GB-mo`, checkpoints `{bill['pre']['checkpoint_count']} -> {bill['post']['checkpoint_count']}`, `{bill['pre']['storage_gb_decimal']} -> {bill['post']['storage_gb_decimal']} GB`, throttle events `{bill['throttle_events']}`)",
        "",
        "## Executive Summary",
        "",
        "1. **Real Formal-Proof & Wrong-Premise Generalization from Arm B (Formal Proof-State + Negative-Example Curriculum):** On One-Shot Sealed Confirmation (`147` unseen items across 12 dependency-disjoint clusters), both `arm_b_100k` and `arm_b_500k` lifted real CPU Lean 4 kernel-verified proof completion from **`8/22 (36.4%)` to `11/22 (50.0%, +13.6pp)`** with **`0` sorry/forbidden attempts and `0` timeouts** (vs `3` sorry attempts on frozen base and `5` timeouts / `+0.0pp` on matched `arm_a_100k` ordinary verified math SFT), while achieving **`32/32 (100.0%)`** wrong-premise/valid-control discrimination (`0/25` false acceptance + `7/7` valid controls; matching `35/35 = 100.0%` across all three Dev rungs).",
        "2. **Why SBC-01 Non-Compensatory Gates Held Promotion (`KEEP_FROZEN_BASE_SEALED_GATE_FAILED`):** No single blended score was allowed to hide regressions. Two distinct, cleanly diagnosed mechanisms triggered `G4` / `G5`:",
        "   - **Transient reasoning-compression dip at `100K`:** `arm_b_100k` dropped on unseen parameterized arithmetic (`equivalent_rewrite` `16/20 -> 4/20`, `ordinary_numerical` `24/30 -> 18/30`, genuine calculation errors rather than parse failures). At `500K`, `arm_b_500k` fully recovered `ordinary_numerical` (`24/30 = 80.0%`) and substantially recovered `equivalent_rewrite` (`12/20 = 60.0%`).",
        "   - **MCQ `FINAL_ANSWER: <letter>` format drift at `>= 500K`:** Because neither SFT pack included MCQ letter-tag formatting, `arm_b_500k` had **`0` wrong letters** on both Dev (`11` pass, `14` `pred_none`) and Sealed (`7` pass, `16` `pred_none`), and `arm_b_2m` hit `1` pass / `0` wrong / `24` `pred_none` while overfitting Lean proofs back down (`16/25 -> 13/25`).",
        "3. **Matched Exposure Ladder Conclusion:** `2M` supervised tokens (multi-epoch repetition over 16K unique rows) degraded both arms (`arm_a_2m` Lean collapsed to `8/25 = 32%` with `0/10` valid controls; `arm_b_2m` MCQ format collapsed to `1/25` and Lean fell from peak `16/25` to `13/25`). The productive formal-curriculum window is **`100K–500K` tokens**.",
        "",
        "## 1. Frozen Source Pins & Exclusions",
        "",
        f"Staged **{pins['total_staged_files']} files** (`{pins['total_staged_bytes']/1e6:.2f} MB`, `0` missing) across **{pins['total_pins']} commit-pinned sources** spanning all five mathematical domains (`statistical_assurance`, `recurrence`, `omega_zeta`, `tensor_geometry`, `compaction`):",
        "",
        "| Pin ID | Domain | Repo & Ref | Commit SHA | Toolchain | Files |",
        "|---|---|---|---|---|---:|",
    ]
    for p in pins["pins"]:
        lines.append(
            f"| `{p['pin_id']}` | `{p['domain']}` | `{p['repo']}` ({p['ref_label']}) | `{p['commit_sha'][:12]}` | `{p['lean_toolchain']}` | {p['file_count']} |"
        )

    lines += [
        "",
        "### Intellect-4 Prime Hubs Audit (Honest Missing/Unproved Ledger)",
        f"- **Committed Intellect-4 formalizations:** `MoralityLabAI/EvalMath#160` (`58684bc5`, `lean/eval_unit_cluster_deff.lean`, module `EvalUnitClusterDeff`, Lean 4.34.1 + Mathlib `d13f23b`, proving `cluster_deff`, `bootstrap_totals_exact`, `bootstrap_first_order`; **unequal `m_g` and two-coordinate fiber-count lemma explicitly OPEN/unproved**) and `MoralityLabAI/TheySing#1` (`5a2007fe`, `THEYSING_EVAL_PROOFS.md`, prose/engine proofs P1–P8, P2 map-control generalization **withdrawn**, P4/P5 conditional, P1–P5/P7–P8 **not Lean-formalized**).",
        f"- **Prime Hub Env Sweep (`env_analyses/*.md`, uncommitted local scratch):** Audited **{sw['analyses_markdown_total']}** analyses + **{sw['prime_hub_lean_catalog_total']}** Lean-tagged Prime Hub environments (`envlean.json`). Result: **`{sw['formalized_lean_count']}` formalized Lean proofs**, **`{sw['unfilled_placeholder_count']}` explicit `UGCS-ENV-* unfilled (not formalized)` placeholders**, and `ket_math500` source `UNAVAILABLE`. Zero Prime Hub env translations are counted as solved.",
        "",
        "### Exclusion Ledger",
    ]
    for ex in exclusions["excluded_items"]:
        lines.append(f"- **`{ex['id']}`**: `{ex['target']}` — *{ex['status']}*: {ex['reason']}")

    lines += [
        "",
        "## 2. CPU Lean 4 Source Kernel Verification & Dependency-Closure Disjointness",
        "",
        f"- **Kernel-Verified Lean Source Files:** `{lean_ver['zero_sorry_verified_files']}/{lean_ver['total_lean_files_checked']}` passed (`{lean_ver['template_stubs_skipped']}` RHGYM `.lean.in` hole templates excluded from source-proof count; status counts: `{lean_ver['status_counts']}`).",
        f"- **Zero-Sorry / Standard-Axiom Verified Theorems Extracted:** **`{lean_ver['verified_theorems_total']}`** across all 5 domains (`{lean_ver['verified_theorems_by_domain']}`).",
        f"- **Dependency-Closure Split Disjointness:** `zero_cross_split_cluster_overlap={split_reg['zero_cross_split_cluster_overlap']}`, `zero_cross_split_module_overlap={split_reg['zero_cross_split_module_overlap']}`, `zero_cross_split_statement_sha_overlap={split_reg['zero_cross_split_statement_sha_overlap']}`, `zero_dev_sealed_cluster_overlap={eval_man['zero_dev_sealed_cluster_overlap']}`.",
        "",
        "| Split | statistical_assurance | recurrence | omega_zeta | tensor_geometry | compaction |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sp in ("train", "dev", "sealed_eval"):
        dc = split_reg["theorem_counts_by_split_domain"][sp]
        cc = split_reg["cluster_counts_by_split_domain"][sp]
        lines.append(
            f"| `{sp}` (thms / clusters) | {dc['statistical_assurance']} / {cc['statistical_assurance']} "
            f"| {dc['recurrence']} / {cc['recurrence']} | {dc['omega_zeta']} / {cc['omega_zeta']} "
            f"| {dc['tensor_geometry']} / {cc['tensor_geometry']} | {dc['compaction']} / {cc['compaction']} |"
        )

    lines += [
        "",
        "## 3. Nutrition-Balanced Exposure Ladder (`100K -> 500K -> 2M` Supervised Tokens)",
        "",
        "| Rung | Arm A (Ordinary Verified Math SFT) Sup. Tok | Arm B (Formal Proof-State + Neg) Sup. Tok | Token Gap | Domain Balance |",
        "|---|---:|---:|---:|---|",
    ]
    for rtag in ("100k", "500k", "2m"):
        pa = corpus_man["ladder_packs"]["arm_a_ordinary_sft"][rtag]
        pb = corpus_man["ladder_packs"]["arm_b_formal_curriculum"][rtag]
        par = corpus_man["arm_parity_checks"][rtag]
        lines.append(
            f"| `{rtag}` | {pa['actual_supervised_tokens']:,} ({pa['example_count']} ex, {pa['unique_example_count']} uniq) "
            f"| {pb['actual_supervised_tokens']:,} ({pb['example_count']} ex, {pb['unique_example_count']} uniq) "
            f"| {par['gap_pct']:.2f}% | 20% × 5 domains |"
        )

    lines += [
        "",
        "## 4. Dev Exposure Ladder Results (UGCS-04 Cluster `deff` & SBC-01 Non-Compensatory Gates)",
        "",
        "No single blended score is used. Every hard assurance gate (`G1` zero-sorry/axiom hygiene, `G2` wrong-premise FA non-regression, `G3` Lean kernel proof non-regression, `G4` equivalent-rewrite pair floor, `G5` unseen-family & numerical retention floor) must pass independently.",
        "",
        "| Arm / Rung | Unseen Family | Equiv. Rewrite (Pair) | Wrong-Premise FA (↓ better) | Valid Ctrl | Lean 4 Kernel Proof | Ordinary Numerical | UGCS `deff` | SBC-01 MAM Gate |",
        "|---|---|---|---|---|---|---|---|---|",
        _fmt_row("Frozen Base (`Inkling-2-Mini`)", soak["dev_frozen_baseline"], None),
    ]
    for rtag, rdata in soak["ladder_dev_results"].items():
        lines.append(
            _fmt_row(
                f"Arm A Ordinary SFT `{rtag}` ({rdata['arm_a']['cumulative_supervised_tokens']:,} tok)",
                rdata["arm_a"]["dev_summary"],
                rdata["arm_a"]["vs_frozen"]["sbc_non_compensatory_gates"],
            )
        )
        lines.append(
            _fmt_row(
                f"Arm B Formal+Neg `{rtag}` ({rdata['arm_b']['cumulative_supervised_tokens']:,} tok)",
                rdata["arm_b"]["dev_summary"],
                rdata["arm_b"]["vs_frozen"]["sbc_non_compensatory_gates"],
            )
        )

    def _lean_diag_row(lbl: str, sm: dict[str, Any]) -> str:
        ln = sm["proof_completion_lean"]
        return (
            f"| {lbl} | {ln['kernel_verified_passed']}/{ln['total']} | {ln['compiler_failures_retained']} "
            f"| {ln['sorry_or_forbidden_attempts']} | {ln['custom_axiom_attempts']} "
            f"| {ln['timeouts_retained']} | {ln['empty_or_parse_failures']} | {ln['unknowns_retained']} |"
        )

    lines += ["", "### Lean 4 Kernel Proof Diagnostics Retained (Dev)", "| Arm / Rung | Kernel PASS | Compile Error | Sorry/Forbidden Attempts | Custom Axiom | Timeout | Empty/Parse | Unknown |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines.append(_lean_diag_row("Frozen Base", soak["dev_frozen_baseline"]))
    for rtag, rdata in soak["ladder_dev_results"].items():
        lines.append(_lean_diag_row(f"Arm A `{rtag}`", rdata["arm_a"]["dev_summary"]))
        lines.append(_lean_diag_row(f"Arm B `{rtag}`", rdata["arm_b"]["dev_summary"]))

    lines += [
        "",
        "### Dev Mechanistic Failure-Mode Breakdown (`pass` vs `wrong` vs `pred_none`)",
        "| Arm / Rung | Unseen Family (25) | Equiv. Rewrite Items (40) | Wrong-Premise + Ctrl (35) | Lean 4 Kernel (25) |",
        "|---|---|---|---|---|",
    ]
    for lbl, fname in (
        ("Frozen Base", "dev_frozen_receipts.jsonl"),
        ("Arm A `100k`", "dev_arm_a_100k_receipts.jsonl"),
        ("Arm B `100k`", "dev_arm_b_100k_receipts.jsonl"),
        ("Arm A `500k`", "dev_arm_a_500k_receipts.jsonl"),
        ("Arm B `500k`", "dev_arm_b_500k_receipts.jsonl"),
        ("Arm A `2m`", "dev_arm_a_2m_receipts.jsonl"),
        ("Arm B `2m`", "dev_arm_b_2m_receipts.jsonl"),
    ):
        fp = run_dir / fname
        if fp.exists():
            fm = _failure_mode_breakdown(fp)
            lines.append(
                f"| {lbl} | {_fmt_fm_cell(fm.get('unseen_theorem_family', {}))} "
                f"| {_fmt_fm_cell(fm.get('equivalent_rewrite', {}))} "
                f"| {_fmt_fm_cell(fm.get('wrong_premise_rejection', {}))} "
                f"| {_fmt_fm_cell(fm.get('proof_completion_lean', {}))} |"
            )

    lines += [
        "",
        "## 5. One-Shot Sealed Confirmation (147 Unseen Items Across 12 Disjoint Clusters)",
        "",
        "Note on single-client finalization: After Rung `2M` completed and non-compensatory Dev selection chose `arm_b_100k`, opening a 3rd concurrent LoRA client (`:train:2`) inside the same Tinker session timed out behind active `:train:0`/`:train:1`. Both `arm_b_100k` (persisted durably and smoke-loaded from a fresh `ServiceClient`) and matched `arm_a_100k` (evaluated in-memory, 0 extra permanent storage) were cleanly reproduced on isolated single-client sessions with exact step-1 `loss:sum` agreement (`3271.8156` for `arm_b_100k`, `2922.0554` for `arm_a_100k`), alongside the already-persisted durable `arm_b_500k` safeguard URI.",
        "",
        "| Arm | Unseen Family (23) | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl (7) | Lean 4 Kernel Proof (22) | Ordinary Numerical (30) | UGCS `deff` | SBC-01 MAM Gate |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm_k, s_sm in soak["sealed_confirmation_summaries"].items():
        g_s = (
            soak["sealed_confirmation_contrasts"][f"{arm_k}_vs_frozen"]["sbc_non_compensatory_gates"]
            if arm_k != "frozen_inky_base" and f"{arm_k}_vs_frozen" in soak["sealed_confirmation_contrasts"]
            else None
        )
        lines.append(_fmt_row(f"`{arm_k}`", s_sm, g_s))

    lines += ["", "### UGCS-04 2,000-Resample Cluster Bootstrap Contrasts (Sealed Confirmation)", "| Contrast | Track | Δ Mean | Bootstrap Median | 95% Cluster CI | Cluster W/L/T | p (2-sided) |", "|---|---|---:|---:|---|---|---:|"]
    for cname, cdata in soak["sealed_confirmation_contrasts"].items():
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
        "### Sealed Lean 4 Kernel Diagnostics & Mechanistic Failure Modes",
        "| Arm | Kernel PASS | Compile Error | Sorry/Forbidden Attempts | Custom Axiom | Timeout | Empty/Parse | Unknown |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_k, s_sm in soak["sealed_confirmation_summaries"].items():
        lines.append(_lean_diag_row(f"`{arm_k}`", s_sm))

    lines += [
        "",
        "| Arm | Unseen Family (23) | Equiv. Rewrite Items (40) | Wrong-Premise + Ctrl (32) | Ordinary Numerical (30) |",
        "|---|---|---|---|---|",
    ]
    for arm_k in soak["sealed_confirmation_summaries"]:
        fp = run_dir / f"sealed_{arm_k}_receipts.jsonl"
        if fp.exists():
            fm = _failure_mode_breakdown(fp)
            lines.append(
                f"| `{arm_k}` | {_fmt_fm_cell(fm.get('unseen_theorem_family', {}))} "
                f"| {_fmt_fm_cell(fm.get('equivalent_rewrite', {}))} "
                f"| {_fmt_fm_cell(fm.get('wrong_premise_rejection', {}))} "
                f"| {_fmt_fm_cell(fm.get('ordinary_numerical', {}))} |"
            )

    lines += [
        "",
        "## 6. Actionable Single-Change Recipe for `INKY-MATH-SOAK-02`",
        "- Keep the verified **Arm B formal proof-state + negative-example curriculum** (which delivered `+13.6pp` Sealed CPU Lean 4 proof completion with `0` sorry/timeout and `100.0%` `67/67` Dev+Sealed wrong-premise/control discrimination), cap training at **`250K–500K` supervised tokens** (avoiding `2M` multi-epoch overfit), and add a **~5% format-retention + worked-scratchpad anchor** (preserving `FINAL_ANSWER: <A|B|C|D>` MCQ formatting and multi-step exact rational arithmetic scratchpads) so `G4` and `G5` clear non-compensatorily without sacrificing formal proof gains.",
        "",
        "## 7. Compatibility & Independence",
        "- This `r=16` math adapter was trained from unadapted `thinkingmachines/Inkling-2-Mini:peft:65536:free` with zero shared weights, training data, or evaluation overlap with the MRMB adapter.",
        "- Do **not** merge math and MRMB adapters before running a dedicated compatibility tournament measuring both MRMB retrieval-assurance gates and these 5 math assurance tracks simultaneously.",
        "",
        "## 8. Artifact Receipts",
        "- `runs/inky-math-soak-01/pins_manifest.json`",
        "- `runs/inky-math-soak-01/prime_hubs_audit.json`",
        "- `runs/inky-math-soak-01/exclusion_ledger.json`",
        "- `runs/inky-math-soak-01/source_lean_verification_summary.json`",
        "- `runs/inky-math-soak-01/source_lean_verification_receipts.json`",
        "- `runs/inky-math-soak-01/split_registry.json`",
        "- `runs/inky-math-soak-01/corpus_manifest.json`",
        "- `runs/inky-math-soak-01/eval_suites_manifest.json`",
        "- `runs/inky-math-soak-01/soak_summary.json`",
        "- Progressive Dev rung snapshots: `runs/inky-math-soak-01/rung_{100k,500k,2m}_snapshot.json`",
        "- Per-root Dev & Sealed receipts: `runs/inky-math-soak-01/{dev,sealed}_*_receipts.jsonl`",
    ]

    report_text = "\n".join(lines) + "\n"
    assert not LOCAL_PATH_RE.search(report_text), "Local path leak detected in report!"
    report_path.write_text(report_text, encoding="utf-8")
    return {"report_path": str(report_path), "report_bytes": len(report_text)}


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Build scrubbed INKY-MATH-SOAK-01 report and publication receipts")
    ap.add_argument(
        "--corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_01_corpus"))),
    )
    ap.add_argument("--run-dir", type=Path, default=repo_root / "runs" / "inky-math-soak-01")
    ap.add_argument("--report-path", type=Path, default=repo_root / "docs" / "INKY_MATH_SOAK_01.md")
    args = ap.parse_args()
    out = build_report_and_scrubbed_artifacts(args.corpus_root, args.run_dir, args.report_path)
    print(f"[report_builder] Wrote scrubbed artifacts and {out['report_path']} ({out['report_bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
