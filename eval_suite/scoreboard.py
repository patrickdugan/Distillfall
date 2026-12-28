"""Permanent checkpoint competency scoreboard paired with DISTILLFALL-EVAL-SUITE-01.

Maintains an append-only SHA-verified JSONL history of `eval_suite.receipt.v1`
runs across Aleph, Nanbeige, Inkling, and INTELLECT-4 checkpoints, strictly
separating Basic Competence (Pillars A-F) from Specialized Pillars (G), and
flagging `live_evsuite01` vs `historical_receipt`.
"""

from __future__ import annotations

import argparse
import datetime
import html
import json
from pathlib import Path
from typing import Any

from . import ALL_PILLARS, SUITE_ID
from .schema import sha256_canonical, validate_receipt

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = REPO_ROOT / "runs" / "distillfall-eval-suite-01"
DEFAULT_HISTORY = DEFAULT_DIR / "scoreboard_history.jsonl"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_metric(cell: dict[str, Any] | None, key: str = "completion") -> tuple[int, int, float] | None:
    if not cell:
        return None
    m = cell.get(key)
    if not isinstance(m, dict) or m.get("n", 0) == 0:
        return None
    return int(m["k"]), int(m["n"]), float(m["rate"])


def receipt_to_row(rec: dict[str, Any], *, label: str, lineage: str, source_tier: str = "live_evsuite01") -> dict[str, Any]:
    errs = validate_receipt(rec)
    if errs:
        raise ValueError(f"Refusing invalid receipt for scoreboard: {errs}")
    ov = rec["overall"]
    bc = rec["basic_competence_A_to_F"]
    sg = rec["specialized_pillar_G"]
    pillars: dict[str, float | None] = {}
    for p in ALL_PILLARS:
        m = _extract_metric(rec["by_pillar"].get(p))
        pillars[p] = round(m[2], 6) if m else None
    ov_m = _extract_metric(ov)
    bc_m = _extract_metric(bc)
    sg_m = _extract_metric(sg)
    fa_m = _extract_metric(ov, "false_accept")
    tr_m = _extract_metric(ov, "truncated_length")
    pe_m = _extract_metric(ov, "parse_error_non_trunc")
    wr_m = _extract_metric(ov, "wrong_after_parse")
    ab_m = _extract_metric(ov, "abstention")
    rc_m = _extract_metric(ov, "recovery")
    rw_m = _extract_metric(ov, "rewrite_both_pass")
    sw_m = _extract_metric(ov, "swap_both_pass")

    row: dict[str, Any] = {
        "recorded_utc": _utc_now(),
        "receipt_created_utc": rec["created_utc"],
        "receipt_sha256": rec["receipt_sha256"],
        "label": label,
        "model_id": rec["model_id"],
        "lineage": lineage,
        "backend": rec["backend"],
        "tier": rec["tier"],
        "source_tier": source_tier,
        "overall_k": ov_m[0] if ov_m else 0,
        "overall_n": ov_m[1] if ov_m else 0,
        "overall_rate": round(ov_m[2], 6) if ov_m else 0.0,
        "basic_AF_rate": round(bc_m[2], 6) if bc_m else None,
        "spec_G_rate": round(sg_m[2], 6) if sg_m else None,
        "pillars": pillars,
        "trunc_k": tr_m[0] if tr_m else 0,
        "parse_err_k": pe_m[0] if pe_m else 0,
        "wrong_k": wr_m[0] if wr_m else 0,
        "false_accept_k": fa_m[0] if fa_m else 0,
        "abstention_rate": round(ab_m[2], 6) if ab_m else None,
        "recovery_rate": round(rc_m[2], 6) if rc_m else None,
        "rewrite_rate": round(rw_m[2], 6) if rw_m else None,
        "swap_rate": round(sw_m[2], 6) if sw_m else None,
        "total_tokens": int(ov.get("total_tokens", 0)),
        "mean_latency_ms": float(ov.get("mean_latency_ms", 0.0)),
        "cost_usd": float(rec.get("cost_usd", 0.0)),
    }
    row["entry_sha256"] = sha256_canonical(row)
    return row


def load_history(history_path: Path) -> list[dict[str, Any]]:
    if not history_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in history_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        out.append(json.loads(ln))
    return out


def append_receipt(history_path: Path, rec: dict[str, Any], *, label: str, lineage: str) -> dict[str, Any]:
    rows = load_history(history_path)
    sha = rec["receipt_sha256"]
    for existing in rows:
        if existing.get("receipt_sha256") == sha and existing.get("label") == label:
            return existing  # idempotent
    row = receipt_to_row(rec, label=label, lineage=lineage)
    # Compute delta vs most recent prior entry on same lineage & tier
    priors = [r for r in rows if r.get("lineage") == lineage and r.get("tier") == row["tier"]]
    if priors:
        prev = priors[-1]
        row["delta_vs_prev_label"] = prev["label"]
        row["delta_overall_pp"] = round(100.0 * (row["overall_rate"] - float(prev["overall_rate"])), 2)
        if row["basic_AF_rate"] is not None and prev.get("basic_AF_rate") is not None:
            row["delta_basic_AF_pp"] = round(100.0 * (row["basic_AF_rate"] - float(prev["basic_AF_rate"])), 2)
    else:
        row["delta_vs_prev_label"] = None
        row["delta_overall_pp"] = None
        row["delta_basic_AF_pp"] = None
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    return row


def _pct(v: float | None) -> str:
    return f"{100.0 * v:.1f}%" if v is not None else "—"


def render_scoreboard_md(rows: list[dict[str, Any]]) -> str:
    lines = [
        f"# {SUITE_ID} — Permanent Checkpoint Competency Scoreboard",
        "",
        "Append-only leaderboard fed by `python -m eval_suite.scoreboard --ingest <receipt.json> --label <name> --lineage <aleph|nanbeige|inky|int4|control>`.",
        "Basic Competence (`A–F`) is strictly separated from Specialized Pillars (`G`).",
        "",
        "| Label | Lineage | Overall | Δ vs prev | Basic A–F | Spec G | A | B | C | D | E | F | G | Trunc | ParseErr | Wrong | FA | Tok | Lat | Cost | SHA-12 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        dp = f"{r['delta_overall_pp']:+.1f} pp" if r.get("delta_overall_pp") is not None else "—"
        ps = " | ".join(_pct((r.get("pillars") or {}).get(p)) for p in ALL_PILLARS)
        lines.append(
            f"| `{r['label']}` | `{r['lineage']}` | {r['overall_k']}/{r['overall_n']} ({_pct(r['overall_rate'])}) | {dp} | "
            f"{_pct(r.get('basic_AF_rate'))} | {_pct(r.get('spec_G_rate'))} | {ps} | "
            f"{r.get('trunc_k', 0)} | {r.get('parse_err_k', 0)} | {r.get('wrong_k', 0)} | {r.get('false_accept_k', 0)} | "
            f"{r.get('total_tokens', 0):,} | {r.get('mean_latency_ms', 0.0):.0f} ms | `${r.get('cost_usd', 0.0):.2f}` | `{r['receipt_sha256'][:12]}` |"
        )
    lines.append("")
    return "\n".join(lines)


def render_scoreboard_html(rows: list[dict[str, Any]]) -> str:
    e = html.escape
    trs = []
    for r in rows:
        dp = f"{r['delta_overall_pp']:+.1f} pp" if r.get("delta_overall_pp") is not None else "—"
        pcells = "".join(f"<td>{e(_pct((r.get('pillars') or {}).get(p)))}</td>" for p in ALL_PILLARS)
        trs.append(
            f"<tr><td><strong>{e(r['label'])}</strong><div class='muted'>{e(r['model_id'])}</div></td>"
            f"<td><span class='tag'>{e(r['lineage'])}</span></td>"
            f"<td>{r['overall_k']}/{r['overall_n']} ({e(_pct(r['overall_rate']))})</td>"
            f"<td>{e(dp)}</td><td>{e(_pct(r.get('basic_AF_rate')))}</td><td>{e(_pct(r.get('spec_G_rate')))}</td>"
            f"{pcells}<td>{r.get('trunc_k',0)}</td><td>{r.get('parse_err_k',0)}</td><td>{r.get('wrong_k',0)}</td>"
            f"<td>{r.get('false_accept_k',0)}</td><td>{r.get('total_tokens',0):,}</td>"
            f"<td>{r.get('mean_latency_ms',0.0):.0f} ms</td><td>${r.get('cost_usd',0.0):.2f}</td>"
            f"<td><code>{e(r['receipt_sha256'][:12])}</code></td></tr>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{e(SUITE_ID)} Scoreboard</title>
<style>
body{{font-family:ui-sans-serif,system-ui,sans-serif;background:#0e1116;color:#e6edf3;margin:0;padding:20px}}
table{{width:100%;border-collapse:collapse;font-size:0.82rem;background:#161b22;border:1px solid #30363d}}
th,td{{border:1px solid #30363d;padding:6px 8px;text-align:left}}th{{background:#1f2630}}
.muted{{color:#8b949e;font-size:0.72rem}}.tag{{background:#1b3248;color:#79c0ff;border-radius:10px;padding:1px 6px;font-size:0.72rem}}
code{{font-family:ui-monospace,monospace;font-size:0.76rem}}
</style></head><body>
<h1>{e(SUITE_ID)} — Permanent Checkpoint Scoreboard</h1>
<div class="muted">Offline air-gap-safe · SHA-256 receipt verified · {len(rows)} entries · Basic A–F separate from Spec G</div>
<table><thead><tr><th>Checkpoint</th><th>Lineage</th><th>Overall</th><th>Δ prev</th><th>Basic A–F</th><th>Spec G</th>
<th>A</th><th>B</th><th>C</th><th>D</th><th>E</th><th>F</th><th>G</th>
<th>Trunc</th><th>ParseErr</th><th>Wrong</th><th>FA</th><th>Tok</th><th>Lat</th><th>Cost</th><th>SHA-12</th></tr></thead>
<tbody>{''.join(trs)}</tbody></table></body></html>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Permanent checkpoint scoreboard for DISTILLFALL-EVAL-SUITE-01")
    ap.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    ap.add_argument("--ingest", type=Path, action="append", default=[], help="Path to receipt JSON")
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--lineage", action="append", default=[])
    ap.add_argument("--render-md", type=Path, default=DEFAULT_DIR / "SCOREBOARD.md")
    ap.add_argument("--render-html", type=Path, default=DEFAULT_DIR / "scoreboard.html")
    args = ap.parse_args(argv)

    for idx, rpath in enumerate(args.ingest):
        rec = json.loads(rpath.read_text(encoding="utf-8"))
        lbl = args.label[idx] if idx < len(args.label) else rpath.stem
        lin = args.lineage[idx] if idx < len(args.lineage) else rec["backend"]
        row = append_receipt(args.history, rec, label=lbl, lineage=lin)
        print(f"[scoreboard] ingested {row['label']} ({row['lineage']}) {row['overall_k']}/{row['overall_n']} sha={row['receipt_sha256'][:12]}")

    rows = load_history(args.history)
    if args.render_md:
        args.render_md.parent.mkdir(parents=True, exist_ok=True)
        args.render_md.write_text(render_scoreboard_md(rows), encoding="utf-8")
    if args.render_html:
        args.render_html.parent.mkdir(parents=True, exist_ok=True)
        args.render_html.write_text(render_scoreboard_html(rows), encoding="utf-8")
    print(f"[scoreboard] rendered {len(rows)} rows -> {args.render_md.name}, {args.render_html.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
