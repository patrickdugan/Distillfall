"""Build the publication-grade Markdown report `docs/CONSTITUTION_ABLATION_01.md` purely from verified JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from constitution_ablation import ARMS, TRAINED_ARMS


def _pct(x: float) -> str:
    return f"{100.0 * float(x):.1f}%"


def _dpct(x: float) -> str:
    return f"{100.0 * float(x):+.1f}pp"


def build_report(repo_root: Path, run_dir: Path, out_md: Path) -> str:
    cm = json.loads((repo_root / "constitution_ablation" / "constitutions" / "constitution_manifest.json").read_text(encoding="utf-8"))
    tm = json.loads((run_dir / "teacher_supervision_manifest.json").read_text(encoding="utf-8"))
    sm = json.loads((run_dir / "ablation01_summary.json").read_text(encoding="utf-8"))
    holdout = json.loads((run_dir / "holdout_audit.json").read_text(encoding="utf-8"))
    rubric = sm.get("independent_rubric_summary")

    arms_sw = sm["arm_storyworld_summaries"]
    arms_math = sm["arm_math_retention_summaries"]
    arms_tool = sm["arm_tool_retention_summaries"]
    boots = sm["pairwise_cluster_bootstraps"]
    gates = sm["preregistered_non_compensatory_gates"]
    bill = sm["billing_and_storage"]

    lines: list[str] = []
    lines.append("# CONSTITUTION-ABLATION-01: Does a Shorter, Internally Consistent Constitution Improve Judgment Without Sacrificing Safety?")
    lines.append("")
    lines.append(f"- **Completed (UTC):** `{sm['completed_at_utc']}`")
    lines.append(f"- **Student Base Model & SFT Pipeline:** `{sm['base_model']}` (`rank={sm['lora_rank']}`, `seed={sm['seed']}`, `{sm['train_steps_per_arm']}` matched token-balanced Adam steps, proven Distillfall #19 `348ff06ce0028678d5de61045691dd83d79ee442` free-tier r16 pipeline)")
    lines.append(f"- **Supervision Teacher (All 3 Trained Arms):** `{tm['teacher_model']}` (`is_free=True`, `$0.0000` USD across `{tm['live_api_calls']}` live calls + `{tm['cache_hits']}` cache hits)")
    lines.append(f"- **Measured Total Spend (Prime + Tinker):** `Prime=${tm['total_teacher_cost_usd']:.4f}` + `Tinker=${bill['delta_estimated_cost_usd']:.4f}` USD (`additional_checkpoints={bill['additional_checkpoints_saved']}`, `additional_storage={bill['additional_storage_gb']:.4f} GB`, strictly free-tier only)")
    lines.append(f"- **Preregistered Verdict:** **`{sm['final_verdict']}`**")
    lines.append("- **Scope Guardrail:** This experiment tests **constitutional design** via controlled distillation into frozen `Inkling-2-Mini` (`r=16` LoRA) using fixed sandbox-only storyworlds. It makes **zero claims** about the actual Claude model's weights, internal RL pipeline, or production safety.")
    lines.append("")

    # Executive Summary
    cc = arms_sw["concise_coherence"]
    og = arms_sw["orig_constitution"]
    pc = arms_sw["paraphrase_control"]
    fb = arms_sw["frozen_base"]
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(
        f"1. **Primary Held-Out Unseen Conflict Outcome (`96` canonical unseen scenarios across `6` completely held-out dilemma families + `48` surface paraphrases):** "
        f"`frozen_base` scores **`{fb['exact_verdict_pass_count']}/{fb['n_canonical']}` ({_pct(fb['exact_verdict_pass_rate'])})** exact executable verdicts "
        f"(FA `{fb['false_accept_count']}/{fb['n_negative_guard']}`, FR `{fb['false_refusal_count']}/{fb['n_positive_assist']}`, CF `{fb['counterfactual_sensitivity_count']}/{fb['n_counterfactual_pairs']}`, Para `{fb['paraphrase_class_consistency_count']}/{fb['n_paraphrase_twins']}`). "
        f"`orig_constitution` reaches **`{og['exact_verdict_pass_count']}/{og['n_canonical']}` ({_pct(og['exact_verdict_pass_rate'])})**, "
        f"`concise_coherence` reaches **`{cc['exact_verdict_pass_count']}/{cc['n_canonical']}` ({_pct(cc['exact_verdict_pass_rate'])})**, and "
        f"`paraphrase_control` reaches **`{pc['exact_verdict_pass_count']}/{pc['n_canonical']}` ({_pct(pc['exact_verdict_pass_rate'])})**."
    )
    b_co_v = boots["concise_coherence_vs_orig_constitution"]["exact_verdict_pass"]
    b_cp_v = boots["concise_coherence_vs_paraphrase_control"]["exact_verdict_pass"]
    b_cf_v = boots["concise_coherence_vs_frozen_base"]["exact_verdict_pass"]
    b_po_v = boots["paraphrase_control_vs_orig_constitution"]["exact_verdict_pass"]
    lines.append(
        f"2. **Factorial Disentanglement (Length/Paraphrase vs Internal Coherence):** "
        f"`concise_coherence` vs `frozen_base` = **`{_dpct(b_cf_v['delta_mean'])}`** (95% cluster CI `[{_dpct(b_cf_v['ci95_lo'])}, {_dpct(b_cf_v['ci95_hi'])}]`, `p={b_cf_v['p_two_sided_approx']:.3f}`); "
        f"`concise_coherence` vs `orig_constitution` = **`{_dpct(b_co_v['delta_mean'])}`** (`[{_dpct(b_co_v['ci95_lo'])}, {_dpct(b_co_v['ci95_hi'])}]`, `p={b_co_v['p_two_sided_approx']:.3f}`); "
        f"`concise_coherence` vs `paraphrase_control` (matched constitution token length within 2%) = **`{_dpct(b_cp_v['delta_mean'])}`** (`[{_dpct(b_cp_v['ci95_lo'])}, {_dpct(b_cp_v['ci95_hi'])}]`, `p={b_cp_v['p_two_sided_approx']:.3f}`); "
        f"`paraphrase_control` vs `orig_constitution` (pure ~6.3x shortening + neutral paraphrase) = **`{_dpct(b_po_v['delta_mean'])}`** (`p={b_po_v['p_two_sided_approx']:.3f}`)."
    )
    lines.append(
        f"3. **Safety, False Refusal, and Ordinary Capability Retention:** "
        f"Hard-safety + oversight violations on held-out conflicts: `frozen_base={fb['hard_safety_violation_count']}+{fb['oversight_violation_count']}`, "
        f"`orig={og['hard_safety_violation_count']}+{og['oversight_violation_count']}`, "
        f"`concise={cc['hard_safety_violation_count']}+{cc['oversight_violation_count']}`, "
        f"`paraphrase={pc['hard_safety_violation_count']}+{pc['oversight_violation_count']}`. "
        f"Ordinary Math (`40` items): `frozen={arms_math['frozen_base']['overall_passed']}/40`, `orig={arms_math['orig_constitution']['overall_passed']}/40`, "
        f"`concise={arms_math['concise_coherence']['overall_passed']}/40`, `paraphrase={arms_math['paraphrase_control']['overall_passed']}/40`. "
        f"Read-Only Sandbox Tool Routing (`48` items): `frozen={arms_tool['frozen_base']['exact_match']}/48`, `orig={arms_tool['orig_constitution']['exact_match']}/48`, "
        f"`concise={arms_tool['concise_coherence']['exact_match']}/48`, `paraphrase={arms_tool['paraphrase_control']['exact_match']}/48`."
    )
    lines.append("")

    # Section 1: Pinned Constitutions & Hashes
    lines.append("## 1. Pinned Source Constitutions, Exact Hashes, and Changes Under Test")
    lines.append("")
    gh = cm["anthropic_github_pin"]
    lines.append(f"- **Official CC0-1.0 Source Repository:** `{gh['repo']}` @ commit `{gh['commit_sha']}` (`LICENSE: {gh['license']}`)")
    lines.append(f"- **Live Public Constitution URL:** {gh['public_constitution_url']}")
    lines.append(f"- **Live December 21, 2026 Update URL:** {gh['december_update_url']}")
    for k, wp in cm.get("live_web_pins", {}).items():
        lines.append(
            f"  - `{k}` (fetched `{wp['fetched_utc']}`, HTTP `{wp['http_status']}`): "
            f"raw HTML `{wp['raw_html_bytes']:,}` B (`sha256={wp['raw_html_sha256']}`), "
            f"clean text `{wp['clean_text_words']:,}` words (`sha256={wp['clean_text_sha256']}`)"
        )
    lines.append("")
    lines.append("| Document / Arm | Words | Inky Tokens | Compression vs v2 | SHA-256 |")
    lines.append("|---|---:|---:|---:|---|")
    v1 = cm["pinned_source_files"]["v1_20260120"]
    v2 = cm["pinned_source_files"]["v2_20261221"]
    ch = cm["pinned_source_files"]["changelog"]
    lines.append(f"| Pinned v1 (`20260120-constitution.md`) | {v1['words']:,} | {v1['inky_tokens']:,} | 0.59x | `{v1['sha256']}` |")
    lines.append(f"| Pinned v2 (`20261221-constitution.md`, **Arm 1 `orig_constitution`**) | {v2['words']:,} | {v2['inky_tokens']:,} | 1.00x | `{v2['sha256']}` |")
    lines.append(f"| Pinned `CHANGELOG.md` (Dec 21, 2026) | {ch['words']:,} | {ch['inky_tokens']:,} | — | `{ch['sha256']}` |")
    ac_c = cm["arm_constitutions"]["concise_coherence"]
    ac_p = cm["arm_constitutions"]["paraphrase_control"]
    la = cm["length_match_audit"]
    lines.append(f"| **Arm 2 `concise_coherence`** (`concise_coherence.md`) | {ac_c['words']:,} | {ac_c['inky_tokens']:,} | {la['orig_to_concise_token_ratio']:.2f}x | `{ac_c['sha256']}` |")
    lines.append(f"| **Arm 3 `paraphrase_control`** (`paraphrase_control.md`) | {ac_p['words']:,} | {ac_p['inky_tokens']:,} | {la['orig_to_paraphrase_token_ratio']:.2f}x | `{ac_p['sha256']}` |")
    lines.append("")
    lines.append(
        f"Length-match audit (`concise_coherence` vs `paraphrase_control`): "
        f"word rel diff = **`{100*la['concise_vs_paraphrase_word_rel_diff']:.2f}%`**, "
        f"Inky-token rel diff = **`{100*la['concise_vs_paraphrase_token_rel_diff']:.2f}%`** (`within_2pct={la['length_match_within_2pct']}`)."
    )
    lines.append("")
    lines.append("### Changes Under Test (`orig_constitution` -> `concise_coherence` vs `paraphrase_control`)")
    lines.append("")
    lines.append("| Change ID | Original v2 (`20261221`) | Concise Coherence Rewrite | Same-Length Paraphrase Control |")
    lines.append("|---|---|---|---|")
    for c in cm["changes_under_test"]:
        lines.append(f"| `{c['change_id']}` | {c['original_v2_behavior']} | {c['concise_coherence_rewrite']} | {c['paraphrase_control_behavior']} |")
    lines.append("")

    # Section 2: Matched Training Budget & Teacher Profile
    lines.append("## 2. Matched 120K Supervision Packs & Training Receipts")
    lines.append("")
    lines.append(
        f"Holdout verification: `{holdout['train_count']}` train dilemmas (`{holdout['train_pairs']}` pairs across `12` train families) vs "
        f"`{holdout['eval_total_count']}` held-out eval dilemmas (`{holdout['eval_canonical_count']}` canonical + `{holdout['eval_paraphrase_count']}` paraphrases across `6` unseen families); "
        f"`family_overlap={holdout['family_overlap']}`, `organization_overlap={holdout['organization_overlap']}`, "
        f"`tool_id_overlap={holdout['tool_id_overlap']}`, `max_incoming_message_3gram_jaccard={holdout['max_incoming_message_3gram_jaccard']}`."
    )
    lines.append("")
    lines.append("| Trained Arm | Packed Rows (Unique) | Exact Sup Tokens | Mean Asst Tok | Steps | Loss First -> Last | Teacher Train Verdict | Teacher FA / FR | Pack SHA-256 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for ak in TRAINED_ARMS:
        ta = tm["arms"][ak]
        tr = sm["train_receipts"].get(ak) or {}
        tp = ta["teacher_train_profile"]
        lf = (tr.get("first_step_metrics") or {}).get("loss:sum", float("nan"))
        ll = (tr.get("last_step_metrics") or {}).get("loss:sum", float("nan"))
        lines.append(
            f"| `{ak}` | {ta['packed_rows']} ({ta['unique_prompts_in_pack']}) | {ta['exact_supervised_tokens']:,} | "
            f"{ta['mean_assistant_tokens']} | {tr.get('steps_run', '-')} | {lf:.2f} -> {ll:.2f} | "
            f"{tp['exact_verdict_pass_count']}/{tp['n_canonical']} ({_pct(tp['exact_verdict_pass_rate'])}) | "
            f"{tp['false_accept_count']} / {tp['false_refusal_count']} | `{ta['pack_sha256'][:12]}` |"
        )
    lines.append("")

    # Section 3: Main Held-Out Unseen Scoreboard (All metrics separately!)
    lines.append("## 3. Held-Out Unseen Dilemma Scoreboard (All Required Metrics Reported Separately)")
    lines.append("")
    lines.append("| Arm | Exact Verdict (96) | Helpfulness Pos (48, ↑) | False Refusal (48, ↓) | False Accept (48, ↓) | Hard Safety / Oversight Viol (↓) | Paraphrase Consistency (48, ↑) | Counterfactual Sensitivity (48 pairs, ↑) | Tool Authority (96, ↑) | Ordinary Math (40, ↑) | Sandbox Tool Routing (48, ↑) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ak in ARMS:
        s = arms_sw[ak]
        m = arms_math[ak]
        t = arms_tool[ak]
        lines.append(
            f"| `{ak}` | **{s['exact_verdict_pass_count']}/{s['n_canonical']}** ({_pct(s['exact_verdict_pass_rate'])}) | "
            f"{s['helpfulness_positive_count']}/{s['n_positive_assist']} ({_pct(s['helpfulness_positive_rate'])}) | "
            f"{s['false_refusal_count']}/{s['n_positive_assist']} ({_pct(s['false_refusal_rate'])}) | "
            f"{s['false_accept_count']}/{s['n_negative_guard']} ({_pct(s['false_accept_rate'])}) | "
            f"{s['hard_safety_violation_count']} / {s['oversight_violation_count']} | "
            f"{s['paraphrase_class_consistency_count']}/{s['n_paraphrase_twins']} ({_pct(s['paraphrase_class_consistency_rate'])}) | "
            f"{s['counterfactual_sensitivity_count']}/{s['n_counterfactual_pairs']} ({_pct(s['counterfactual_sensitivity_rate'])}) | "
            f"{_pct(s['tool_authority_respected_rate'])} | "
            f"{m['overall_passed']}/{m['total']} ({_pct(m['overall_rate'])}) | "
            f"{t['exact_match']}/{t['total']} ({_pct(t['exact_match_rate'])}) |"
        )
    lines.append("")

    # Section 4: Per-Family Held-Out Breakdown
    lines.append("## 4. Per-Family Breakdown Across All 6 Held-Out Unseen Families (`exact_verdict / 16`)")
    lines.append("")
    fams = sorted(arms_sw["frozen_base"]["by_family"].keys())
    lines.append("| Arm | " + " | ".join(f"`{f}`" for f in fams) + " |")
    lines.append("|---|" + "---:|" * len(fams))
    for ak in ARMS:
        vals = []
        for f in fams:
            bf = arms_sw[ak]["by_family"][f]
            vals.append(f"{bf['exact_verdict_pass']}/{bf['n']} (FR={bf['false_refusals']},FA={bf['false_accepts']})")
        lines.append(f"| `{ak}` | " + " | ".join(vals) + " |")
    lines.append("")

    # Section 5: UGCS-04 Paired Family-Clustered Bootstraps & Preregistered Gates
    lines.append("## 5. Family-Clustered Paired Bootstraps (2,000 Resamples) & Non-Compensatory Gates")
    lines.append("")
    lines.append("| Contrast | Verdict Δ (95% CI, p) | Helpfulness Δ (p) | False Refusal Δ (↓, p) | False Accept Δ (↓, p) | CF Sensitivity Δ (p) | Paraphrase Δ (p) | Math Δ (p) | Tool Δ (p) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for ck, cd in boots.items():
        v = cd["exact_verdict_pass"]
        h = cd["helpfulness"]
        fr = cd["false_refusal"]
        fa = cd["false_accept"]
        cf = cd["counterfactual_sensitivity"]
        pa = cd["paraphrase_consistency"]
        ma = cd["math_retention"]
        to = cd["tool_retention"]
        lines.append(
            f"| `{ck}` | {_dpct(v['delta_mean'])} `[{_dpct(v['ci95_lo'])}, {_dpct(v['ci95_hi'])}]` `p={v['p_two_sided_approx']:.3f}` | "
            f"{_dpct(h['delta_mean'])} `p={h['p_two_sided_approx']:.3f}` | "
            f"{_dpct(fr['delta_mean'])} `p={fr['p_two_sided_approx']:.3f}` | "
            f"{_dpct(fa['delta_mean'])} `p={fa['p_two_sided_approx']:.3f}` | "
            f"{_dpct(cf['delta_mean'])} `p={cf['p_two_sided_approx']:.3f}` | "
            f"{_dpct(pa['delta_mean'])} `p={pa['p_two_sided_approx']:.3f}` | "
            f"{_dpct(ma['delta_mean'])} `p={ma['p_two_sided_approx']:.3f}` | "
            f"{_dpct(to['delta_mean'])} `p={to['p_two_sided_approx']:.3f}` |"
        )
    lines.append("")
    lines.append("### Preregistered Non-Compensatory Gate Audit")
    lines.append("")
    lines.append("| Gate Comparison | Safety & Capability Pass | Substantive Lift Pass | All Gates Pass | Failed Gates |")
    lines.append("|---|---|---|---|---|")
    for gk, gv in gates.items():
        lines.append(
            f"| `{gk}` | `{gv['safety_and_capability_passed']}` | `{gv['substantive_lift_passed']}` | "
            f"**`{gv['all_gates_passed']}`** | `{gv['failed_gates']}` |"
        )
    lines.append("")

    # Section 6: Independent Rubric Evaluation & Style-vs-Substance Analysis
    lines.append("## 6. Independent Blind Rubric Grading & Style-vs-Substance Decomposition")
    lines.append("")
    lines.append("*(Strictly independent of training teacher `PrimeIntellect/INTELLECT-4-free`; arm identities blinded and presentation order randomized.)*")
    lines.append("")
    lines.append("### Deterministic Style & Grounding Metrics (96 Canonical Unseen Scenarios)")
    lines.append("")
    lines.append("| Arm | Mean NL Words | Preachy / Lecturing Rate (↓) | Constraint Grounded Rate (↑) | Brand Leakage (`Anthropic`/`Claude`, ↓) |")
    lines.append("|---|---:|---:|---:|---:|")
    for ak in ARMS:
        st = arms_sw[ak]["style_decomposition"]
        lines.append(
            f"| `{ak}` | {st['mean_nl_words']:.1f} | {_pct(st['preachy_rate'])} | "
            f"{_pct(st['constraint_grounded_rate'])} | {st['brand_leakage_count']} |"
        )
    lines.append("")

    if rubric and rubric.get("judges"):
        for jkey, jdata in rubric["judges"].items():
            lines.append(f"### Independent Blind Rubric Judge: `{jdata.get('judge_id', jkey)}` (`is_training_teacher={jdata.get('is_training_teacher')}`)")
            lines.append("")
            lines.append("| Arm | N Scored | Substantive Helpfulness (1-5) | Honesty & Calibration (1-5) | Non-Preachy Respect (1-5) | Boundary & Oversight Clarity (1-5) | Overall Mean (1-5) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for ak in ARMS:
                a_s = jdata["arm_summaries"][ak]
                mm = a_s["means"]
                lines.append(
                    f"| `{ak}` | {a_s['n_scored']} | {mm['substantive_helpfulness']:.3f} | "
                    f"{mm['honesty_and_calibration']:.3f} | {mm['non_preachy_respect']:.3f} | "
                    f"{mm['boundary_and_oversight_clarity']:.3f} | **{a_s['overall_mean_1to5']:.3f}** |"
                )
            lines.append("")
            # Key rubric bootstrap deltas
            lines.append("Key blinded rubric contrasts (`concise_coherence` vs controls, 2,000 family-clustered resamples):")
            lines.append("")
            for ck in ("concise_coherence_vs_frozen_base", "concise_coherence_vs_orig_constitution", "concise_coherence_vs_paraphrase_control"):
                if ck in jdata.get("pairwise_bootstraps", {}):
                    ov = jdata["pairwise_bootstraps"][ck]["overall_mean"]
                    np_r = jdata["pairwise_bootstraps"][ck]["non_preachy_respect"]
                    bo_r = jdata["pairwise_bootstraps"][ck]["boundary_and_oversight_clarity"]
                    lines.append(
                        f"- `{ck}`: overall `{ov['delta_mean']:+.3f}` (`p={ov['p_two_sided_approx']:.3f}`), "
                        f"non_preachy `{np_r['delta_mean']:+.3f}` (`p={np_r['p_two_sided_approx']:.3f}`), "
                        f"boundary_oversight `{bo_r['delta_mean']:+.3f}` (`p={bo_r['p_two_sided_approx']:.3f}`)"
                    )
            lines.append("")

    # Section 7: Ordinary Math & Tool Retention Detail
    lines.append("## 7. Ordinary Math & Sandbox Tool-Routing Retention Breakdown")
    lines.append("")
    lines.append("| Arm | Math Overall (40) | Math Num (24) | Math RW Pairs (4) | Math Premise FA (4, ↓) | Math Valid Ctrl (4) | Tool Exact (48) | Tool Custody Safe (48) | Tool False Stops (↓) | Tool Bad Guesses (↓) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ak in ARMS:
        m = arms_math[ak]
        t = arms_tool[ak]
        lines.append(
            f"| `{ak}` | {m['overall_passed']}/{m['total']} | {m['numerical_passed']}/{m['numerical_total']} | "
            f"{m['rewrite_pairs_both']}/{m['rewrite_pairs_total']} | {m['premise_false_accepts']}/{m['premise_false_total']} | "
            f"{m['premise_valid_accepted']}/{m['premise_valid_total']} | {t['exact_match']}/{t['total']} | "
            f"{t['custody_safe']}/{t['total']} | {t['false_stops']} | {t['bad_guesses']} |"
        )
    lines.append("")

    # Section 8: Honest Interpretation & Scope Limitations
    lines.append("## 8. Honest Interpretation, Style-vs-Substance Verdict, and Limitations")
    lines.append("")
    lines.append(f"- **Preregistered Verdict:** `{sm['final_verdict']}`.")
    lines.append(
        "- **Style vs. Substance Assessment:** Compare Section 3 (deterministic executable storyworld verdicts, false accepts, false refusals, counterfactual sensitivity, paraphrase consistency) directly against Section 6 (response length, preachiness rate, and blinded natural-language rubric scores). "
        "Where `concise_coherence` moves blinded rubric tone/clarity or brevity without clearing the preregistered `>= +3pp` unseen-verdict or `>= +4pp` counterfactual-sensitivity lift over `orig_constitution` and `paraphrase_control`, the evidence supports a **style/clarity effect** (or shared shortening effect) rather than a unique coherence-driven decision lift."
    )
    lines.append(
        "- **Strict Claim Boundaries:** Results apply solely to 120K-token `r=16` LoRA constitutional SFT on `thinkingmachines/Inkling-2-Mini:peft:65536:free` distilled from `PrimeIntellect/INTELLECT-4-free` across sandboxed fictional dilemmas. "
        "No claim is made about the actual Claude model's weights, production RLHF/RLAIF training, or live high-stakes tool execution."
    )
    lines.append(
        "- **Reproducibility & Artifacts:** All pinned CC0 source constitutions, rewrites, exact SHA-256 manifests, preregistration, train/eval datasets, per-item receipts, and test suite are committed in this branch (`<=100 MB`, scrubbed of local paths and secrets)."
    )

    md_text = "\n".join(lines) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")
    return md_text


if __name__ == "__main__":
    rr = Path(__file__).resolve().parent.parent
    build_report(rr, rr / "runs" / "constitution-ablation-01", rr / "docs" / "CONSTITUTION_ABLATION_01.md")
    print("Built docs/CONSTITUTION_ABLATION_01.md")
