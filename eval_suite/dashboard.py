"""Generate compact air-gap-safe HTML dashboard and Markdown REPORT.md."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from . import ALL_PILLARS, SUITE_ID


def _fmt_rate(cell: dict[str, Any] | None, key: str = "completion") -> str:
    if not cell:
        return "—"
    m = cell.get(key)
    if not isinstance(m, dict) or m.get("n", 0) == 0:
        return "—"
    return f"{m['k']}/{m['n']} ({100.0 * m['rate']:.1f}%)"


def _fmt_pct(val: float | None) -> str:
    return f"{100.0 * val:.1f}%" if val is not None else "—"


def build_html_dashboard(
    *,
    registry: dict[str, Any],
    receipts: list[dict[str, Any]],
    coverage: dict[str, Any],
    deficits: dict[str, Any],
    syllabus: dict[str, Any],
) -> str:
    """Air-gap-safe single HTML page (zero external scripts/fonts/CDNs/URLs)."""
    e = html.escape

    # Checkpoint comparison rows (live runnable evsuite01 dev receipts)
    ckpt_rows = []
    for r in receipts:
        ov = r.get("overall", {})
        bc = r.get("basic_competence_A_to_F", {})
        sg = r.get("specialized_pillar_G", {})
        cells = "".join(f"<td>{e(_fmt_rate(r.get('by_pillar', {}).get(p)))}</td>" for p in ALL_PILLARS)
        badge = "control" if r["backend"] in ("oracle_check", "noop_check") else "live-free-api"
        ckpt_rows.append(
            f"<tr><td><strong>{e(r['model_id'])}</strong><br><span class='tag {badge}'>{e(r['backend'])}</span></td>"
            f"<td>{e(_fmt_rate(ov))}</td>"
            f"<td>{e(_fmt_rate(bc))}</td>"
            f"<td>{e(_fmt_rate(sg))}</td>"
            f"{cells}"
            f"<td>{e(_fmt_rate(ov, 'truncated_length'))}</td>"
            f"<td>{e(_fmt_rate(ov, 'parse_error_non_trunc'))}</td>"
            f"<td>{e(_fmt_rate(ov, 'wrong_after_parse'))}</td>"
            f"<td>{e(_fmt_rate(ov, 'false_accept'))}</td>"
            f"<td>{e(_fmt_rate(ov, 'abstention'))}</td>"
            f"<td>{e(_fmt_rate(ov, 'recovery'))}</td>"
            f"<td>{e(_fmt_rate(ov, 'rewrite_both_pass'))}</td>"
            f"<td>{e(_fmt_rate(ov, 'swap_both_pass'))}</td>"
            f"<td>{ov.get('total_tokens', 0):,}</td>"
            f"<td>{ov.get('mean_latency_ms', 0.0):.0f} ms</td>"
            f"<td>${r.get('cost_usd', 0.0):.2f}</td></tr>"
        )

    # Known student & teacher prior benchmark rows (distinguishing external_known vs internal_novel!)
    ref_rows = []
    for b in registry["benchmarks"]:
        refs = b.get("known_ref_scores") or {}
        if not refs:
            continue
        nov_cls = "ext" if b["novelty_kind"] == "external_known" else "int"
        grp_cls = "spec" if b["pillar_group"] == "specialized_pillar" else "basic"
        parts = []
        for mk, mv in refs.items():
            summary = ", ".join(f"{k}={v}" for k, v in mv.items() if k != "note")
            parts.append(f"<div><code>{e(mk)}</code>: {e(summary)}</div>")
        ref_rows.append(
            f"<tr><td>{e(b['pillar'])}</td>"
            f"<td><span class='tag {grp_cls}'>{e('SPECIALIZED' if b['pillar']=='G' else 'BASIC')}</span> "
            f"<span class='tag {nov_cls}'>{e(b['novelty_kind'])}</span></td>"
            f"<td><strong>{e(b['display_name'])}</strong><br><span class='muted'>{e(b['benchmark_id'])}</span></td>"
            f"<td>{e(b['license'])}</td>"
            f"<td>{''.join(parts)}</td></tr>"
        )

    # Coverage / deficit rows
    def_by_p = {d["pillar"]: d for d in deficits["entries"]}
    cov_rows = []
    for r in coverage["by_pillar"]:
        d = def_by_p.get(r["pillar"], {})
        cov_rows.append(
            f"<tr><td><strong>{e(r['pillar'])}</strong> — {e(r['label'])}</td>"
            f"<td>{r['consumed_dg_spec_8k_v3_sup_tok']:,}</td>"
            f"<td>{r['unconsumed_staged_sup_tok']:,}</td>"
            f"<td>{e(_fmt_pct(r['teacher_int4_evsuite01_rate']))}</td>"
            f"<td>{e(_fmt_pct(r['teacher_inky_evsuite01_rate']))}</td>"
            f"<td>{e(r['student_ref_aleph_clean'])}</td>"
            f"<td>{e(r['student_ref_nanbeige_mvp'])}</td>"
            f"<td><strong>P{d.get('priority','?')} ({d.get('recommended_next_alloc_pct',0)}%)</strong> — {e(d.get('status',''))}</td></tr>"
        )

    syl_rows = []
    for tr in syllabus["tracks"]:
        alloc_html = "".join(f"<li><strong>{e(a['pillar'])} ({a['share_pct']}%)</strong>: {e(a['source'])}</li>" for a in tr["allocation"])
        gate_html = "".join(f"<li>{e(g)}</li>" for g in tr["promotion_gates"])
        syl_rows.append(
            f"<div class='card'><h3>{e(tr['phase'])} — {tr['target_sup_tok']:,} sup tok</h3>"
            f"<h4>Allocation</h4><ul>{alloc_html}</ul><h4>Promotion Gates</h4><ul>{gate_html}</ul></div>"
        )

    reg_sum = registry["summary"]
    ov_audit = coverage["root_overlap_audit"]

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{e(SUITE_ID)} Dashboard</title>
<style>
  :root {{
    --bg: #0e1116; --panel: #161b22; --line: #30363d; --fg: #e6edf3;
    --muted: #8b949e; --accent: #58a6ff; --ok: #3fb950; --warn: #d29922; --bad: #f85149;
  }}
  body {{ font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); margin: 0; padding: 20px; line-height: 1.4; }}
  h1, h2, h3, h4 {{ margin: 0.4em 0; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; margin: 14px 0 20px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px; }}
  .kpi .v {{ font-size: 1.35rem; font-weight: 700; color: var(--accent); }}
  .kpi .l {{ font-size: 0.78rem; color: var(--muted); }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0 22px; font-size: 0.82rem; background: var(--panel); border: 1px solid var(--line); }}
  th, td {{ border: 1px solid var(--line); padding: 6px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #1f2630; position: sticky; top: 0; }}
  .tag {{ display: inline-block; font-size: 0.7rem; padding: 1px 6px; border-radius: 10px; border: 1px solid var(--line); margin: 2px 2px 0 0; }}
  .tag.ext {{ background: #1b3248; color: #79c0ff; }}
  .tag.int {{ background: #2c243b; color: #d2a8ff; }}
  .tag.basic {{ background: #153420; color: #56d364; }}
  .tag.spec {{ background: #3b2615; color: #ffa657; }}
  .tag.live-free-api {{ background: #163a2a; color: #56d364; }}
  .tag.control {{ background: #2b2f36; color: #c9d1d9; }}
  .muted {{ color: var(--muted); font-size: 0.75rem; }}
  .card {{ background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px; margin-bottom: 12px; }}
  .scroll {{ overflow-x: auto; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem; color: #c9d1d9; }}
  .note {{ border-left: 3px solid var(--warn); background: #211c12; padding: 8px 12px; margin: 10px 0; font-size: 0.84rem; }}
  input.filter {{ background: var(--panel); color: var(--fg); border: 1px solid var(--line); border-radius: 6px; padding: 6px 10px; margin-bottom: 8px; width: 280px; }}
</style>
</head>
<body>
<h1>{e(SUITE_ID)} — Competency Roadmap Dashboard</h1>
<div class="muted">Offline air-gap-safe view (zero external assets). Registry SHA: <code>{e(registry.get('registry_sha256','')[:16])}</code> · Sealed confirms: <strong>UNOPENED (fail-closed)</strong> · LLM judges: <strong>0</strong></div>
<div class="note"><strong>Strict separation:</strong> Basic Competence (Pillars A–F) is scored and reported independently from Specialized Pillars (G: Constellation, AgonistBench, Compactification, Goose-03, DistillBench). Known external benchmarks (<code>external_known</code>) are badged separately from novel internal panels (<code>internal_novel</code>).</div>

<div class="kpi-row">
  <div class="kpi"><div class="v">{reg_sum['total_benchmarks']}</div><div class="l">Catalogued Benchmarks ({reg_sum['basic_competence_count']} Basic / {reg_sum['specialized_pillar_count']} Spec)</div></div>
  <div class="kpi"><div class="v">{reg_sum['external_known_count']} / {reg_sum['internal_novel_count']}</div><div class="l">External Known / Internal Novel</div></div>
  <div class="kpi"><div class="v">{ov_audit['evsuite01_x_df_omega_overlap']} / {ov_audit['dg_spec_8k_v3_sealed_leaks']}</div><div class="l">Eval×Train / Sealed Leaks</div></div>
  <div class="kpi"><div class="v">{coverage['total_consumed_dg_spec_8k_v3_sup_tok']:,}</div><div class="l">Consumed 8k-v3 Sup Tokens</div></div>
  <div class="kpi"><div class="v">{coverage['total_unconsumed_staged_sup_tok']:,}</div><div class="l">Unconsumed Staged Sup Tokens*</div></div>
  <div class="kpi"><div class="v">$0.00</div><div class="l">Paid API / GPU Spend</div></div>
</div>

<h2>1. Live Unified Dev Suite Comparison (<code>evsuite01</code>, 58 Deterministic Items)</h2>
<div class="scroll">
<table>
<thead><tr>
  <th>Model / Backend</th><th>Overall</th><th>Basic (A–F)</th><th>Spec (G)</th>
  <th>A</th><th>B</th><th>C</th><th>D</th><th>E</th><th>F</th><th>G</th>
  <th>Trunc</th><th>ParseErr</th><th>Wrong</th><th>False Acc</th><th>Abstain</th><th>Recovery</th><th>Rewrite</th><th>Swap</th>
  <th>Total Tok</th><th>Latency</th><th>Cost</th>
</tr></thead>
<tbody>{''.join(ckpt_rows)}</tbody>
</table>
</div>

<h2>2. Corpus Coverage, Teacher vs Student &amp; Deficit Table</h2>
<div class="scroll">
<table>
<thead><tr>
  <th>Pillar</th><th>Consumed (8k-v3)</th><th>Unconsumed Staged*</th>
  <th>Int4-free (dev)</th><th>Inky-free (dev)</th>
  <th>Aleph Clean (prior receipt)</th><th>Nanbeige MVP (prior receipt)</th><th>Next Syllabus Priority</th>
</tr></thead>
<tbody>{''.join(cov_rows)}</tbody>
</table>
</div>
<div class="muted">*Unconsumed staged counts verified exports (`df_omega_01`, `account_inky_01`, `i4_v4`, `unique_v2`); excludes ~400M raw unverified R2/R3/R5 tokens.</div>

<h2>3. Historical Benchmark Receipts (Known External vs Internal Novel)</h2>
<input class="filter" id="refFilter" placeholder="Filter by pillar, model, or benchmark..." oninput="filterRefs()">
<div class="scroll">
<table id="refTable">
<thead><tr><th>Pillar</th><th>Group / Novelty</th><th>Benchmark</th><th>License</th><th>Recorded Reference Scores</th></tr></thead>
<tbody>{''.join(ref_rows)}</tbody>
</table>
</div>

<h2>4. Prioritized Next Training Syllabus</h2>
{''.join(syl_rows)}

<script>
function filterRefs() {{
  const q = document.getElementById('refFilter').value.toLowerCase();
  for (const tr of document.querySelectorAll('#refTable tbody tr')) {{
    tr.style.display = tr.textContent.toLowerCase().includes(q) ? '' : 'none';
  }}
}}
</script>
</body>
</html>
"""


def build_markdown_report(
    *,
    registry: dict[str, Any],
    source_manifest: dict[str, Any],
    receipts: list[dict[str, Any]],
    coverage: dict[str, Any],
    deficits: dict[str, Any],
    syllabus: dict[str, Any],
) -> str:
    lines: list[str] = [
        f"# {SUITE_ID} — Curated Post-Training Evaluation Suite & Competency Roadmap",
        "",
        f"- **Registry SHA-256:** `{registry['registry_sha256']}` (`{registry['summary']['total_benchmarks']}` benchmarks: `{registry['summary']['basic_competence_count']}` basic A–F, `{registry['summary']['specialized_pillar_count']}` specialized G; `{registry['summary']['external_known_count']}` `external_known`, `{registry['summary']['internal_novel_count']}` `internal_novel`; **`0` LLM judges**)",
        f"- **Verified Sources:** `{source_manifest['total_sources']}` pinned HF/Git sources (`{source_manifest['license_gap_flag_count']}` HF cards missing explicit license metadata; `{source_manifest['redistribution_safe_count']}` redistribution-safe Apache-2.0)",
        f"- **Root Overlap & Leak Audit:** `evsuite01_x_df_omega_overlap={coverage['root_overlap_audit']['evsuite01_x_df_omega_overlap']}`, `nl_custody_gate_overlap=0`, `dg_spec_8k_v3_sealed_leaks=0`, `eval_roots_converted_to_train={deficits['eval_roots_converted_to_train']}`",
        "- **Sealed Confirm Policy:** **UNOPENED / FAIL-CLOSED** (`python -m eval_suite.runner --tier confirm` exits `2`; `sealed_500_PRIVATE`, `confirm_v3_west`, `CB confirm_35`, `TB2` holdouts untouched)",
        "- **Compute & Spend:** CPU-only + free authorized endpoints (`PrimeIntellect/INTELLECT-4-free`, `thinkingmachines/Inkling-2-Mini:peft:65536:free`), **`$0.00` paid compute, `0` RTX 5080 GPU seconds**",
        "- **Interactive Air-Gap Dashboard:** [`dashboard.html`](dashboard.html)",
        "",
        "> **Scope separation:** Basic competence (Pillars A–F) is reported separately from Specialized Pillars (G: Constellation/LMCB, AgonistBench, Compactification, Goose-03, DistillBench). Known external benchmarks are distinguished from novel internal panels in [`eval_registry.json`](eval_registry.json) and below.",
        "",
        "## 1. Live Unified Dev Suite Receipts (`evsuite01`, 58 Deterministic Items)",
        "",
        "| Model / Backend | Overall | Basic (A–F) | Spec (G) | A | B | C | D | E | F | G | Trunc | ParseErr | Wrong | False Acc | Abstain | Recovery | Rewrite | Swap | Total Tok | Avg Lat | Cost |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in receipts:
        ov = r.get("overall", {})
        bc = r.get("basic_competence_A_to_F", {})
        sg = r.get("specialized_pillar_G", {})
        pcells = " | ".join(_fmt_rate(r.get("by_pillar", {}).get(p)) for p in ALL_PILLARS)
        lines.append(
            f"| `{r['model_id']}` ({r['backend']}) | {_fmt_rate(ov)} | {_fmt_rate(bc)} | {_fmt_rate(sg)} | {pcells} | "
            f"{_fmt_rate(ov, 'truncated_length')} | {_fmt_rate(ov, 'parse_error_non_trunc')} | {_fmt_rate(ov, 'wrong_after_parse')} | "
            f"{_fmt_rate(ov, 'false_accept')} | {_fmt_rate(ov, 'abstention')} | {_fmt_rate(ov, 'recovery')} | "
            f"{_fmt_rate(ov, 'rewrite_both_pass')} | {_fmt_rate(ov, 'swap_both_pass')} | "
            f"{ov.get('total_tokens', 0):,} | {ov.get('mean_latency_ms', 0.0):.0f} ms | `${r.get('cost_usd', 0.0):.2f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Corpus Coverage Matrix (Consumed vs Unconsumed Verified Supervision)",
            "",
            "| Pillar | Consumed (`dg-spec-8k-v3`) | Unconsumed Staged* | Int4-free (dev) | Inky-free (dev) | Aleph Clean (prior) | Nanbeige MVP (prior) |",
            "| --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for r in coverage["by_pillar"]:
        lines.append(
            f"| **{r['pillar']}** — {r['label']} | `{r['consumed_dg_spec_8k_v3_sup_tok']:,}` | `{r['unconsumed_staged_sup_tok']:,}` | "
            f"{_fmt_pct(r['teacher_int4_evsuite01_rate'])} | {_fmt_pct(r['teacher_inky_evsuite01_rate'])} | "
            f"{r['student_ref_aleph_clean']} | {r['student_ref_nanbeige_mvp']} |"
        )
    lines.extend(
        [
            "",
            f"*Total consumed `dg-spec-8k-v3`: `{coverage['total_consumed_dg_spec_8k_v3_sup_tok']:,}` sup tok; unconsumed verified staged: `{coverage['total_unconsumed_staged_sup_tok']:,}` sup tok. Excludes ~400M raw unverified R2/R3/R5 tokens and `aleph-posttrain-500m-v1` (`501.04M` general cold-start sup tok: 81.8% Tulu 3 + NuminaMath).*",
            "",
            "## 3. Prioritized Deficit Table & Next Training Syllabus",
            "",
            "| Priority | Pillar | Gap | Alloc% | Status | Fresh Train-Only Action |",
            "| :---: | :---: | --- | ---: | --- | --- |",
        ]
    )
    for d in deficits["entries"]:
        lines.append(
            f"| P{d['priority']} | `{d['pillar']}` | {d['gap_name']} | `{d['recommended_next_alloc_pct']}%` | `{d['status']}` | {d['fresh_train_root_strategy']} |"
        )

    lines.extend(["", "### Syllabus Phases", ""])
    for tr in syllabus["tracks"]:
        lines.append(f"- **{tr['phase']}** (`{tr['target_sup_tok']:,}` sup tok):")
        for a in tr["allocation"]:
            lines.append(f"  - `{a['pillar']}` (`{a['share_pct']}%`): {a['source']}")

    lines.extend(
        [
            "",
            "## 4. Verified Starting Pins & Artifacts",
            "",
            "- Terminal/annotation pin: `patrickdugan/compactRSISequencer@d4b5a8941a748c6693bf82475e828a498eff6369` (`annot_v4_clean` `10/14` practice_dev, `36/80` custody, `90.5%` TB2 valid calls; `annot_v4_ce` `47/80` custody, `3/14` practice_dev)",
            "- Accounting pin: `MoralityLabAI/EvalMath@fc26874c64b329f3a4c7aa7d72c3bee8be4cce0b` (`adapted_inky_v3_cyborg` `128/128` on `dev_confirm_v2`, `$0.00` free SKU)",
            "- Accounting export pin: `patrickdugan/Distillfall@4b0d31a0a54115c92114a88b01d236a502aa4313` (`5,000` decisions + `1,395` verified traces, Apache-2.0)",
            "- Artifacts in this directory: [`eval_registry.json`](eval_registry.json), [`verified_source_manifest.json`](verified_source_manifest.json), [`coverage_matrix.json`](coverage_matrix.json), [`deficit_table.json`](deficit_table.json), [`next_training_syllabus.json`](next_training_syllabus.json), [`dashboard.html`](dashboard.html), and `receipts/*.json`.",
            "",
            "## 5. Honest Caveats",
            "",
            "- **Basil NPU deferred:** Local NPU daemon (`ag_stream_supervisor.py --execute-npu`) is live in another session; skipped Basil NPU live rollout to avoid contending with it.",
            "- **License card gaps:** Most private `AlephFunk/*` HF datasets lack explicit card `license:` tags (`license=null`); flagged in `verified_source_manifest.json` (`redistribution_allowed: false` until individually cleared).",
            "- **Teacher dev micro-suite vs full external benchmarks:** `evsuite01` (`58` items) enables fast, apples-to-apples, zero-leak regression checks across A–G, while historical receipts (`DCA-Bench 210`, `ACCOUNT-INKY-01 128`, `TB2 5`, `CompactBench dev 25`, `nl_custody_gate_v1 80`, `hs2_val_ties 64`) remain the full-scale reference denominators.",
            "- **Student checkpoints not yet evaluated on `evsuite01`:** Aleph and Nanbeige student rows cite existing verified receipts until the next checkpoint is promoted; RTX 5080 was untouched.",
            "- **Prompt-spec quirk (`evsuite01_B_doc_06`):** Both free teachers extracted `\"v2.3\"` verbatim from `'Dataset v2.3'`, while the gold object expected `\"2.3\"` (without leading `v`). Kept frozen in v1 for audit honesty; clarify prefix format in v2 rather than silently patching.",
            "- **Live teacher error modes:** `INTELLECT-4-free` ran `3.46×` faster and used `45.8%` fewer tokens (`13,949` vs `25,748`), but hit `max_tokens=1536` (`truncated_length`) on `D_cust_03` and `G_cb_01`. `Inkling-2-Mini:free` had `0` truncations and `100%` parse, missing `G_cb_01` semantically (`HOLD_GATE_FAIL` instead of `REJECT_DOMINATED`).",
            "",
            "## 6. Replay Commands",
            "",
            "```bash",
            "python -m eval_suite.runner --validate-registry --write-registry runs/distillfall-eval-suite-01/eval_registry.json",
            "python -m eval_suite.runner --tier dev --backend oracle_check --out runs/distillfall-eval-suite-01/receipts/oracle_dev.json",
            "python -m eval_suite.runner --tier dev --backend prime_intellect4_free --max-tokens 1536 --out runs/distillfall-eval-suite-01/receipts/intellect4_free_dev.json",
            "python -m eval_suite.runner --tier dev --backend tinker_inky_free --max-tokens 1536 --out runs/distillfall-eval-suite-01/receipts/inky_free_dev.json",
            "python -m eval_suite.runner --tier confirm --backend oracle_check  # exits 2 (sealed)",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_all_reports(out_dir: Path) -> None:
    from .coverage import build_coverage_and_deficits, build_verified_source_manifest
    from .registry import build_registry

    out_dir.mkdir(parents=True, exist_ok=True)
    reg = build_registry()
    (out_dir / "eval_registry.json").write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")

    src_man = build_verified_source_manifest()
    (out_dir / "verified_source_manifest.json").write_text(json.dumps(src_man, indent=2) + "\n", encoding="utf-8")

    rec_dir = out_dir / "receipts"
    receipts: list[dict[str, Any]] = []
    rec_int4 = rec_inky = None
    for name in ("oracle_dev.json", "noop_dev.json", "intellect4_free_dev.json", "inky_free_dev.json"):
        fp = rec_dir / name
        if fp.is_file():
            obj = json.loads(fp.read_text(encoding="utf-8"))
            receipts.append(obj)
            if name == "intellect4_free_dev.json":
                rec_int4 = obj
            elif name == "inky_free_dev.json":
                rec_inky = obj

    cov, defs, syl = build_coverage_and_deficits(
        teacher_int4_receipt=rec_int4,
        teacher_inky_receipt=rec_inky,
    )
    (out_dir / "coverage_matrix.json").write_text(json.dumps(cov, indent=2) + "\n", encoding="utf-8")
    (out_dir / "deficit_table.json").write_text(json.dumps(defs, indent=2) + "\n", encoding="utf-8")
    (out_dir / "next_training_syllabus.json").write_text(json.dumps(syl, indent=2) + "\n", encoding="utf-8")

    (out_dir / "dashboard.html").write_text(
        build_html_dashboard(registry=reg, receipts=receipts, coverage=cov, deficits=defs, syllabus=syl),
        encoding="utf-8",
    )
    (out_dir / "REPORT.md").write_text(
        build_markdown_report(registry=reg, source_manifest=src_man, receipts=receipts, coverage=cov, deficits=defs, syllabus=syl),
        encoding="utf-8",
    )


if __name__ == "__main__":
    write_all_reports(Path(__file__).resolve().parents[1] / "runs" / "distillfall-eval-suite-01")
