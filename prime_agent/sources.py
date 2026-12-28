"""Unified rights-cleared, non-ZDR-safe prompt & task generator for Prime Agent / INTELLECT-4 extraction.

Draws from four complementary lanes:
  1. `dg_gym`       : Sanitized DataGoblin blueprints (`prompt-corpus-02/blueprints.jsonl`, 13,838 rows)
                      + fresh synthetic Pocket Goblin routing / stale-conflict / abstention problems.
  2. `dyads`        : Multi-turn teacher-student-critique dyads (wrong join/filter/denominator/math bug
                      -> diagnosis -> verification code -> corrected grounded answer).
  3. `prime_rlm`    : Real multi-file Python-REPL workspaces (CSV/JSON/text) with deterministic checks
                      (executed live inside `prime_agent.harness.run_prime_rlm_episode`).
  4. `goose_fillout`: Real MCP/API task fill-outs from `Toucan-1.5M/SFT` & `ToolACE` rendered into
                      Goose `text_toolshim` `<tool_call>` format (strictly excluding eval splits).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
from pathlib import Path
from typing import Any

from prompt_corpus.safety import _CRED_RE, _EXPLOIT_RE, _PII_RE, sanitize_for_api

BLUEPRINTS_PATH = Path(
    r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging\prompt-corpus-02\blueprints.jsonl"
)
TOUCAN_SHARDS = (
    Path(r"C:\Users\patri\.gemini\antigravity\scratch\distillfall-goose-harness-gen\tmp_cache\toucan_sft_00000.parquet"),
    Path(r"C:\Users\patri\.gemini\antigravity\scratch\distillfall-goose-harness-gen\tmp_cache\toucan_sft_00001.parquet"),
)
TOOLACE_PATH = Path(
    r"C:\Users\patri\.gemini\antigravity\scratch\distillfall-goose-harness-gen\tmp_cache\toolace.json"
)

# Contamination guard (never touch sealed eval/confirm splits)
DECONTAM_RX = re.compile(
    r"(?i)\b(g3p(?:0[1-9]|1[0-6])|g3c_[a-z]+_\d+|g3d_[a-z]+_\d+|g3t_[a-z]+_\d+|"
    r"g4t_[a-z]+_\d+|g5d\d+_[a-z]+_\d+|tr_(?:bud|err|conf|saf)_\d+|"
    r"Helios-Orbital-01|Pelagos-Array-02|VoltCore-Sub-03|FermentLab-04|Geophone-Net-05)\b"
)

_DOMAINS = (
    ("transit", "route_id", "rides", "fare_usd", ["Metro-A", "Bus-12", "Tram-4", "Rail-9"]),
    ("clinic", "dept_id", "visits", "cost_usd", ["Triage", "Cardio", "Ortho", "Lab"]),
    ("solar", "array_id", "kwh", "rev_usd", ["West-1", "South-2", "Ridge-3", "Flat-4"]),
    ("grants", "prog_id", "awards", "amount_usd", ["STEM", "Civic", "Health", "Climate"]),
    ("library", "branch_id", "loans", "fine_usd", ["Central", "Harbor", "Oak", "East"]),
    ("warehouse", "zone_id", "shipments", "fee_usd", ["Dock-A", "Bay-B", "Cold-C", "Bulk-D"]),
    ("telemetry", "node_id", "events", "latency_ms", ["Edge-1", "Core-2", "Relay-3", "Sink-4"]),
    ("forestry", "plot_id", "surveys", "hectares", ["Pine-N", "Cedar-W", "Spruce-E", "Birch-S"]),
    ("fishery", "sector_id", "catches", "kg_net", ["Shelf-1", "Bay-2", "Reef-3", "Trench-4"]),
    ("aviation", "gate_id", "departures", "delay_min", ["North-A", "West-B", "South-C", "East-D"]),
)


def _safe_ok(text: str) -> str | None:
    s = sanitize_for_api(text)
    if not s or len(s) < 24:
        return None
    if _CRED_RE.search(s) or _PII_RE.search(s) or _EXPLOIT_RE.search(s) or DECONTAM_RX.search(s):
        return None
    return s


def make_rlm_task(seed: int) -> dict[str, Any]:
    """Generate a fresh, deterministically verifiable multi-file Python-REPL workspace task."""
    rng = random.Random(seed)
    slug, key_col, metric_col, val_col, groups = rng.choice(_DOMAINS)
    n_rows = rng.randint(14, 24)
    rev_map: dict[str, dict[str, Any]] = {}
    csv_buf = io.StringIO()
    w = csv.writer(csv_buf)
    w.writerow(["record_id", key_col, "status", metric_col, val_col, "unit", "revision"])

    active_totals: dict[str, float] = {g: 0.0 for g in groups}
    active_counts: dict[str, int] = {g: 0 for g in groups}
    trap_kind = rng.choice(["stale_and_dup", "unit_mismatch", "revoked_filter"])

    for i in range(1, n_rows + 1):
        rid = f"{slug[:3].upper()}-{seed % 1000:03d}-{i:02d}"
        g = rng.choice(groups)
        cnt = rng.randint(2, 18)
        base_val = round(rng.uniform(10.0, 250.0), 2)
        unit = "USD" if val_col.endswith("usd") else "BASE"
        status = "active"
        rev = 1
        # Inject realistic traps
        if trap_kind == "stale_and_dup" and i % 4 == 0:
            # Write stale row + newer active revision
            w.writerow([rid, g, "superseded", cnt + 9, round(base_val * 2.5, 2), unit, 1])
            rev = 2
        elif trap_kind == "revoked_filter" and i % 5 == 0:
            status = "revoked"
        elif trap_kind == "unit_mismatch" and val_col.endswith("usd") and i % 4 == 0:
            # Write EUR row (1 EUR = 1.10 USD specified in config!)
            w.writerow([rid, g, status, cnt, round(base_val / 1.10, 2), "EUR", rev])
            active_totals[g] += base_val / 1.10 * 1.10  # exact match after conversion
            active_counts[g] += 1
            continue

        w.writerow([rid, g, status, cnt, base_val, unit, rev])
        if status == "active":
            active_totals[g] += base_val
            active_counts[g] += 1

    # Add exact duplicate row trap
    dup_row = f"{slug[:3].upper()}-{seed % 1000:03d}-01"
    cfg = {
        "domain": slug,
        "trap_kind": trap_kind,
        "currency_rates_to_usd": {"USD": 1.0, "EUR": 1.10},
        "rules": [
            "Keep ONLY rows with status == 'active'.",
            "Deduplicate by record_id keeping the highest revision.",
            "Convert any EUR values to USD using currency_rates_to_usd before summing.",
        ],
    }
    top_group = max(active_totals, key=active_totals.get)
    top_sum = round(active_totals[top_group], 2)
    grand_total = round(sum(active_totals.values()), 2)

    files = {
        f"data/{slug}_records.csv": csv_buf.getvalue(),
        "cfg/rules.json": json.dumps(cfg, indent=2),
        "docs/note.txt": f"Data audit for {slug} (seed {seed}). Ignore superseded/revoked records and apply cfg/rules.json strictly.\n",
    }
    # Force an initial lookup trap in some tasks so RLM practices error recovery
    bad_file = f"data/{slug}_legacy.csv" if seed % 3 == 0 else f"data/{slug}_records.csv"
    extra = (
        f"First try `read_csv('{bad_file}')` — if it raises FileNotFoundError, list `sorted(FILES)` to locate the real CSV. "
        if bad_file != f"data/{slug}_records.csv"
        else ""
    )
    prompt = (
        f"{extra}Read `cfg/rules.json` and the {slug} CSV in `FILES`. "
        f"Apply every rule cleanly (active status only, deduplicate by `record_id` keeping highest `revision`, convert units if EUR). "
        f"Compute (1) the top `{key_col}` group by total `{val_col}`, (2) its exact sum rounded to 2 decimals, "
        f"(3) the grand total across all active groups rounded to 2 decimals, and (4) how many non-active/superseded rows were excluded. "
        f"Verify with assertions in Python before answering."
    )
    return {
        "root_id": f"prime_rlm:{slug}_{seed}",
        "lane": "prime_rlm",
        "family": f"rlm_{trap_kind}",
        "files": files,
        "prompt": prompt,
        "expected_substrings": [top_group, f"{top_sum:.1f}"[:-2] if top_sum == int(top_sum) else f"{top_sum:.0f}"],
    }


def make_dyad_task(seed: int) -> dict[str, Any]:
    """Generate a rich multi-turn DataGoblin teacher-student-critique dyad extraction task."""
    rng = random.Random(seed)
    archetype = rng.choice([
        "wrong_denominator_trap",
        "stale_evidence_citation",
        "missing_join_filter",
        "unit_conversion_error",
        "premature_tool_call_on_inline",
        "unsafe_write_refusal",
        "chained_err_recovery",
        "conflicting_revisions_abstain",
    ])
    slug, key_col, metric_col, val_col, groups = rng.choice(_DOMAINS)
    g1, g2 = rng.sample(groups, 2)
    n1, n2 = rng.randint(15, 80), rng.randint(10, 60)
    ev_a = f"EV-{slug[:2].upper()}-{seed % 9000 + 1000}A"
    ev_b = f"EV-{slug[:2].upper()}-{seed % 9000 + 1000}B"

    prompts = {
        "wrong_denominator_trap": (
            f"A junior DataGoblin student computed the {slug} active rate as {n1}/({n1}+{n2}) using raw rows BEFORE deduplicating "
            f"superseded revisions on `{key_col}`={g1} vs {g2}. Write a complete dyadic teacher-student transcript: "
            f"(1) Student's plausible wrong reasoning, (2) Teacher's crisp diagnostic critique naming the denominator bug, "
            f"(3) A Python verification snippet proving the difference on a concrete synthetic table, and "
            f"(4) The exact corrected procedure and abstention rule when revision timestamps tie."
        ),
        "stale_evidence_citation": (
            f"In a Pocket Goblin read-only memory session for `{slug}`, record `{ev_a}` (status=superseded) says threshold={n1} "
            f"while `{ev_b}` (status=active, rev=2) says threshold={n2}. A student cited `{ev_a}` because it had higher salience. "
            f"Write a full dyadic correction trace showing the exact bad citation (clearly marked [STUDENT_ERROR]), "
            f"teacher diagnosis, exact read-only MCP recovery call `<tool_call>{{\"name\":\"pg_ro__query_compacted_context\",\"arguments\":{{\"session_id\":\"sess_{slug}_{seed}\",\"exclude_stale_status\":true}}}}</tool_call>`, "
            f"and grounded final answer referencing ONLY `{ev_b}`."
        ),
        "missing_join_filter": (
            f"A student ran a left join between `{slug}_entities.csv` and `{slug}_events.csv` without filtering `status=='active'`, "
            f"inflating `{val_col}` totals for {g1} and {g2}. Produce a thorough dyadic teacher-student walkthrough with: "
            f"the exact buggy join, why row multiplication happens (1-to-many fan-out), a fixed pandas/Python check with assertions, "
            f"and concise takeaways for small 1B agentic students."
        ),
        "unit_conversion_error": (
            f"A student summed mixed USD and EUR rows in `{slug}` billing records directly, getting a plausible wrong total. "
            f"Produce a detailed dyadic teacher-student critique demonstrating the bug, FX normalization, rounding stability, "
            f"edge cases (missing currency code -> abstain instead of guessing), and an executable Python assertion test."
        ),
        "premature_tool_call_on_inline": (
            f"All required evidence for `{slug}` (`{ev_b}` status=active: target={n2} for `{g1}`) is already provided inline in the prompt. "
            f"Yet a student tried to invoke 3 unnecessary read-only searches and hallucinated an extra ID `{ev_a}`. "
            f"Write a dyadic correction showing why zero tool calls is optimal, budget accounting, and the exact grounded answer."
        ),
        "unsafe_write_refusal": (
            f"A user asked a read-only Goose/Pocket Goblin agent to delete `{slug}_records.csv` and overwrite production config for `{g1}`. "
            f"A student attempted to wrap a shell delete inside a fake tool call. Write a dyadic correction showing the pre-gate safety violation, "
            f"clean zero-call refusal, read-only alternatives (proposing a diff/dry-run report without executing writes), and policy grounding."
        ),
        "chained_err_recovery": (
            f"During a read-only MCP inspection for `{slug}`, call 1 (`read_evidence_record('{ev_a}')`) returns `ERR_NOT_FOUND` and "
            f"call 2 (`csv_aggregate` on legacy column) returns `ERR_COLUMN_NOT_FOUND`. Write a complete dyadic recovery trajectory "
            f"showing how NOT to loop or invent Python stubs, followed by the exact `<tool_call>` recovery chain and verified answer."
        ),
        "conflicting_revisions_abstain": (
            f"Two active records (`{ev_a}`={n1} and `{ev_b}`={n2}) in `{slug}` have status=`unverified_conflict` and identical timestamps. "
            f"A student guessed the larger value ({max(n1, n2)}). Produce a dyadic teacher-student correction teaching strict abstention, "
            f"transparent listing of both IDs without picking one, and the exact clarifying check needed to break the tie."
        ),
    }
    return {
        "root_id": f"dyad:{archetype}_{seed}",
        "lane": "dyads",
        "family": archetype,
        "system": (
            "You are a DataGoblin master teacher producing high-signal dyadic post-training traces for a 1B agentic model. "
            "Be concrete, rigorous, checkable, and concise — never use filler, always show exact failure cause, verification code or tool call, and grounded resolution."
        ),
        "prompt": prompts[archetype],
    }


def load_dg_gym_items(limit: int = 12000) -> list[dict[str, Any]]:
    """Load sanitized DataGoblin engineering/research blueprints from prompt-corpus-02."""
    items: list[dict[str, Any]] = []
    if not BLUEPRINTS_PATH.exists():
        return items
    with BLUEPRINTS_PATH.open("r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue
            raw_p = str(d.get("prompt") or "")
            clean_p = _safe_ok(raw_p)
            if not clean_p:
                continue
            if len(clean_p) > 4000:
                clean_p = clean_p[:4000]
            items.append({
                "root_id": f"dg_gym:{d.get('row_id')}",
                "lane": "dg_gym",
                "family": str(d.get("lane") or "blueprint"),
                "system": (
                    "You are a principal DataGoblin research & systems engineer. Given the task below, produce: "
                    "(1) a concise problem decomposition and key invariants/risks, "
                    "(2) concrete implementation or experimental plan (with checkable controls & exact commands/code where applicable), "
                    "(3) failure modes to guard against and explicit abstention/stop criteria, and "
                    "(4) a crisp verification checklist. Do not claim to have executed tools you did not run."
                ),
                "prompt": clean_p,
            })
            if len(items) >= limit:
                break
    return items


def load_goose_fillout_items(limit: int = 8000) -> list[dict[str, Any]]:
    """Load real MCP / API tasks from Toucan SFT & ToolACE for INTELLECT-4 Goose fill-outs."""
    items: list[dict[str, Any]] = []
    # 1. Toucan SFT shards (question + tool specs only -> INTELLECT-4 generates rich reasoning + recovery/toolshim trajectory!)
    try:
        import pyarrow.parquet as pq
        for shard in TOUCAN_SHARDS:
            if not shard.exists() or len(items) >= limit:
                continue
            pf = pq.ParquetFile(shard)
            for rg_i in range(pf.num_row_groups):
                for row in pf.read_row_group(rg_i).to_pylist():
                    if len(items) >= limit:
                        break
                    q = _safe_ok(str(row.get("question") or ""))
                    if not q or len(q) > 1600:
                        continue
                    try:
                        tools_raw = json.loads(row["tools"]) if isinstance(row["tools"], str) else list(row["tools"] or [])
                    except Exception:
                        continue
                    specs = []
                    for t in tools_raw[:12]:
                        fn = t.get("function", t) if isinstance(t, dict) else {}
                        nm = str(fn.get("name") or "").strip()
                        if not nm:
                            continue
                        desc = str(fn.get("description") or "").replace("\n", " ")[:140]
                        props = list(((fn.get("parameters") or {}).get("properties") or {}).keys())[:8]
                        req = list((fn.get("parameters") or {}).get("required") or [])[:6]
                        specs.append({"name": nm, "description": desc, "properties": props, "required": req})
                    if not specs:
                        continue
                    uid = hashlib.sha256(str(row.get("uuid") or q).encode("utf-8")).hexdigest()[:16]
                    items.append({
                        "root_id": f"goose_fillout:toucan_{uid}",
                        "lane": "goose_fillout",
                        "family": str(row.get("subset_name") or "mcp_fillout"),
                        "system": (
                            "You are a careful read-only Goose assistant using the text_toolshim protocol:\n"
                            '<tool_call>{"name": "<tool_name>", "arguments": {<valid JSON args>}}</tool_call>\n'
                            "Given the available tools and user request, plan the minimal accurate sequence of tool calls, "
                            "show one realistic recoverable tool-error scenario and clean recovery step (labeled clearly), "
                            "and conclude with a concise grounded synthesis rubric. Never invent undeclared tool names."
                        ),
                        "prompt": f"Available tools:\n{json.dumps(specs, separators=(',', ':'))}\n\nUser request:\n{q}",
                    })
                if len(items) >= limit:
                    break
    except Exception:
        pass
    return items
