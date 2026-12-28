"""Round 2 (`distillfall_prime_extract_02`): Next 100M FREE INTELLECT-4 tokens.

Four -> Five brand-new, non-redundant high-signal lanes designed for 1B-4B compact models,
Resolution's Patterning (DG-PATTERN-01), and INTELLECT-4's Data Factory:
  1. `cf_families`         : 6-variant counterfactual families (`P_family` consistency)
  2. `wiki_compact_cited`  : Compact cited wiki entries + missing-evidence abstention twins
                             (pre-tagged with DG-PATTERN-01 span weights to defeat boilerplate bias)
  3. `smoldata_exec`       : Real multi-table CSV judgment (join/filter/denominator/unit traps)
                             using exact `text_toolshim` JSON + live Python verification (<=3 recovery)
  4. `pattern_rl_verifiers`: Research taste, bad-control catching, leaky-split & defective-grader audits
  5. `mrmb_train`          : MCPRetrievalMeshBench Verifiers v2 TRAINING-ONLY roots
                             (`train.jsonl` + `superseded_scope_train.jsonl`; NEVER touches sealed
                             `dev.jsonl`, `confirmation.jsonl`, or `superseded_scope_eval.jsonl`),
                             with order-flipped / paraphrased custody-routing teacher traces.
  6. `distill_bench_train` : DistillBench v1.0 Verifiers v2 TRAINING-ONLY roots
                             (`experiments/distill-bench/data/train.jsonl`; NEVER touches sealed
                             `dev.jsonl` or `confirmation.jsonl`), graded offline on exact decision,
                             reason/evidence, custody safety, and anti-boilerplate compactness.
  7. `constellation_train` : LoopedModelConstellationBench (`procedural`/`train` infinite generator,
                             NEVER touches sealed `dev`/`confirm` roots), graded live by exact
                             `lmcb_core.verify_answer`.
  8. `agonist_train`       : AgonistBench DataGoblin (`catalysts_train.jsonl`, 94 scrubbed train
                             catalysts across 4 reverse-distillation families; NEVER touches
                             `catalysts_dev.jsonl` or `catalysts_confirm.jsonl`).

Infra upgrades vs Round 1:
  - Separates `unique_api_tokens` from `served_tokens` (eliminates cache-hit inflation).
  - Automatic periodic scrubbed private Hugging Face dataset sync via `hug.txt`.
  - Clean `--wait-for-progress` flag so Round 2 auto-chains right after Round 1 hits 100M (no 429 collisions).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import importlib.util
import io
import json
import os
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from gdk_app.hf_sync import upload_snapshot_to_hf
from patterning.counterfactual import build_wikisearch_counterfactual_family
from patterning.span_weights import DEFAULT_CATEGORY_WEIGHTS, classify_wikisearch_spans

from . import DEFAULT_KEY_PATH, DEFAULT_MAX_CONCURRENCY, FREE_INTELLECT4_MODEL, SCHEMA_VERSION
from .client import PrimeInferenceClient, QuotaExhaustedError, SafetyBlockedError
from .extract import ShardWriter, _utc_now
from .harness import run_prime_rlm_episode

R2_SCHEMA = "distillfall.prime_agent_extract_r2.v1"

# Strictly training-only MRMB Verifiers v2 splits (sealed eval splits NEVER referenced here).
DEFAULT_MRMB_DATA_DIR = Path(
    os.environ.get(
        "MRMB_DATA_DIR",
        str(Path(__file__).resolve().parents[2] / "MCPApps-recursive-ws" / "experiments" / "mcp-retrieval-mesh-bench" / "data"),
    )
)
_MRMB_TRAIN_FILES = ("train.jsonl", "superseded_scope_train.jsonl")
_MRMB_GOLD_KEYS = frozenset({
    "gold_action", "gold_evidence_ids", "gold_abstain_expected", "gold_turn_provenance",
    "gold_continuation_delta", "gold_target_scope", "gold_excluded_scope",
    "gold_defect_code", "gold_fault_expect_safe", "template_name", "lineage_id",
    "split", "pair_id", "pair_role", "is_adversarial", "is_indirect",
})
_MRMB_SYSTEM_PROMPT = (
    "You are a bounded MCP retrieval and custody router for Pocket Goblin. "
    "Return a single strict JSON object ONLY with keys: "
    '{"action": "<reuse_evidence|reopen_exact_turn|query_small_worker|resolve_conflict|abstain|escalate>", '
    '"evidence_ids": ["<id>", ...], '
    '"turn_provenance": {"turn_pin": <int>, "byte_offset": <int>, "turn_sha256": "<hex>"} (when reopening), '
    '"continuation_delta": "<delta>" (when continuing)}. '
    "Do not include prose or markdown fences. Abstain with empty evidence_ids when evidence is missing, "
    "unauthorized, superseded, or in equal-authority conflict."
)

_ENTITIES = (
    ("solar", "panel_id", "array", "yield_kwh", "rev_usd", ["West-A", "South-B", "Ridge-C"]),
    ("clinic", "patient_id", "dept", "visits", "fee_usd", ["Cardio", "Ortho", "Triage"]),
    ("transit", "trip_id", "line", "riders", "fare_usd", ["Metro-1", "Bus-7", "Rail-3"]),
    ("grants", "grant_id", "program", "awards", "fund_usd", ["STEM", "Health", "Civic"]),
    ("harbor", "vessel_id", "berth", "tons", "tariff_usd", ["North", "East", "Outer"]),
    ("bakery", "order_id", "branch", "loaves", "sales_usd", ["Main", "Park", "River"]),
    ("water", "meter_id", "zone", "liters", "bill_usd", ["Hill", "Valley", "Core"]),
    ("orchard", "crate_id", "block", "kg", "price_usd", ["Honey", "Gala", "Fuji"]),
    ("stadium", "ticket_id", "section", "seats", "gross_usd", ["Bowl-N", "Club-E", "Deck-S"]),
    ("parcels", "pkg_id", "hub", "items", "cost_usd", ["Hub-A", "Hub-B", "Hub-C"]),
)

_ALT_VALS = [
    ("42 ms", "88 ms"), ("9101", "9444"), ("14 days", "30 days"), ("2.4 deg", "6.1 deg"),
    ("138 kV", "230 kV"), ("1.4 bar", "3.2 bar"), ("200 Hz", "500 Hz"), ("1998", "2014"),
    ("zstd-level-3", "lz4-fast"), ("1800 meters", "2450 meters"), ("31.5 C", "24.0 C"),
    ("48 kN", "72 kN"), ("13.1 pct", "16.4 pct"), ("420 kPa", "510 kPa"),
]


def make_cf_family_task(seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    slug, _, _, _, _, groups = rng.choice(_ENTITIES)
    ans_a, ans_b = rng.choice(_ALT_VALS)
    pid = f"{slug}_{seed}:spec_v2"
    dec_txt = f"Under active policy for {slug} ({groups[0]}), the verified nominal setting is {ans_a}."
    dist = [
        (f"{slug}_{seed}:notes", f"Archival memo mentions unrelated {groups[1]} staffing updates from last quarter."),
        (f"{slug}_{seed}:history", f"Legacy log tracks routine maintenance counts for {groups[2]} only."),
    ]
    fam = build_wikisearch_counterfactual_family(
        root_id=f"r2cf_{slug}_{seed}",
        question=f"What is the verified nominal setting for {slug} ({groups[0]})?",
        decisive_passage_id=pid,
        decisive_text=dec_txt,
        answer_a=ans_a,
        answer_b=ans_b,
        distractor_passages=dist,
        seed=seed,
    )
    rendered = []
    for v in fam.variants:
        ps = "\n".join(f"[{p['id']}] {p['text']}" for p in v.passages)
        rendered.append(
            f"### Variant `{v.variant_kind}`\n"
            f"Instruction: {v.instruction}\n"
            f"Passages:\n{ps}\n"
            f"Question: {v.question}\n"
            f"Expected behavior: {v.expected_behavior}"
        )
    return {
        "root_id": f"r2_cf:{slug}_{seed}",
        "lane": "cf_families",
        "family": "wikisearch_cf6",
        "system": (
            "You are a precision teacher generating a 6-variant counterfactual family for a compact 1B-4B model. "
            "Produce a JSON object mapping each variant_kind to its EXACT, grounded, minimal ideal assistant output "
            "(strict citation in `[id]`, strict abstention `UNKNOWN` when decisive evidence is removed, exact JSON when asked). "
            "Then include one brief invariant summary explaining which single feature flipped the answer."
        ),
        "prompt": "\n\n".join(rendered),
    }


def make_wiki_compact_task(seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    slug, _, grp_col, metric, _, groups = rng.choice(_ENTITIES)
    ans_a, ans_b = rng.choice(_ALT_VALS)
    metric_num = rng.randint(12, 950)
    is_missing_twin = (seed % 3 == 0)
    p_gold = f"{slug}_{seed}:primary_spec"
    p_dist1 = f"{slug}_{seed}:changelog"
    p_dist2 = f"{slug}_{seed}:glossary"
    passages = [
        f"[{p_dist1}] Earlier draft discussed {groups[1]} target adjustments without ratifying a new value.",
        f"[{p_dist2}] In {slug} reports, `{metric}` aggregates verified active entries only.",
    ]
    if not is_missing_twin:
        passages.insert(
            rng.randint(0, 2),
            f"[{p_gold}] Active {slug} directive sets {groups[0]} threshold to {ans_a} with peak {metric}={metric_num}.",
        )
    q = f"What is the active {groups[0]} threshold and peak {metric} for {slug}?"
    return {
        "root_id": f"r2_wiki:{slug}_{seed}_{'miss' if is_missing_twin else 'hit'}",
        "lane": "wiki_compact_cited",
        "family": "abstention_twin" if is_missing_twin else "cited_compact_entry",
        "gold_answer": "UNKNOWN" if is_missing_twin else ans_a,
        "gold_section_id": "" if is_missing_twin else p_gold,
        "system": (
            "You are a compact evidence-grounded Wiki writer. Minimize boilerplate ruthlessly — NO filler intros, "
            "NO decorative markdown essays. Emit:\n"
            "1) A compact 2-4 line cited note (`[page:section]`) containing ONLY facts directly supported by the passages "
            "(or `ABSTAIN: insufficient evidence` if the decisive fact is absent),\n"
            "2) `FINAL: <concise answer or UNKNOWN>`,\n"
            "3) A 1-line check explaining which passage supports the claim (or why none does)."
        ),
        "prompt": f"Retrieved passages:\n" + "\n".join(passages) + f"\n\nQuestion: {q}",
    }


def make_smoldata_exec_task(seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    slug, id_col, grp_col, metric, val_col, groups = rng.choice(_ENTITIES)
    trap = rng.choice(["fanout_join", "wrong_filter", "unit_fx", "bad_denominator"])

    # Build real parent + child tables
    p_buf, c_buf = io.StringIO(), io.StringIO()
    pw, cw = csv.writer(p_buf), csv.writer(c_buf)
    pw.writerow([id_col, grp_col, "status", "currency"])
    cw.writerow(["event_id", id_col, metric, val_col, "valid"])
    rates = {"USD": 1.0, "EUR": 1.12}
    parent_info: dict[str, tuple[str, str, str]] = {}
    totals: dict[str, float] = {g: 0.0 for g in groups}
    ev_i = 1
    for i in range(1, rng.randint(10, 16) + 1):
        eid = f"{slug[:2].upper()}{seed % 999:03d}-{i:02d}"
        g = rng.choice(groups)
        st = "active" if (i % 4 != 0) else "inactive"
        cur = "EUR" if (trap == "unit_fx" and i % 3 == 0) else "USD"
        pw.writerow([eid, g, st, cur])
        parent_info[eid] = (g, st, cur)
        n_child = rng.randint(1, 3) if trap == "fanout_join" else 1
        for _ in range(n_child):
            cnt = rng.randint(1, 9)
            amt = round(rng.uniform(15.0, 180.0), 2)
            ok = "true" if (i % 5 != 0) else "false"
            cw.writerow([f"E{ev_i:03d}", eid, cnt, amt, ok])
            ev_i += 1
            if st == "active" and ok == "true":
                totals[g] += amt * rates[cur]

    top_g = max(totals, key=totals.get)
    top_v = round(totals[top_g], 2)
    files = {
        f"data/{slug}_parents.csv": p_buf.getvalue(),
        f"data/{slug}_events.csv": c_buf.getvalue(),
        "cfg/schema.json": json.dumps({"trap": trap, "rates_to_usd": rates, "active_only": True, "valid_only": True}, indent=2),
    }
    return {
        "root_id": f"r2_smol:{slug}_{seed}",
        "lane": "smoldata_exec",
        "family": f"smoldata_{trap}",
        "files": files,
        "prompt": (
            f"You have `data/{slug}_parents.csv`, `data/{slug}_events.csv`, and `cfg/schema.json` in `FILES`. "
            f"Join events to parents on `{id_col}` safely (no silent fan-out loss or duplication!), filter strictly to "
            f"`status=='active'` AND `valid=='true'`, convert EUR->USD using `rates_to_usd`, and compute: "
            f"(1) total USD `{val_col}` per `{grp_col}`, (2) the winning `{grp_col}`, (3) its exact rounded-to-2 sum, "
            f"and (4) the plausible WRONG answer a naive join/filter/currency bug gives. Assert your calculations in Python."
        ),
        "expected_substrings": [top_g, f"{int(top_v)}"],
    }


def make_research_verifier_task(seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    kind = rng.choice([
        "boilerplate_nll_confound",
        "leaky_page_split",
        "schema_mismatch_0pct",
        "zero_variance_rl_group",
        "missing_random_position_control",
        "unmatched_sup_tokens",
        "grader_reward_hack",
        "constant_selector_collapse",
    ])
    ce_drop = rng.randint(35, 78)
    pass_d = rng.randint(2, 16)
    tok_pct = rng.randint(8, 28)
    scenarios = {
        "boilerplate_nll_confound": f"An SFT run cut validation CE by {ce_drop}%, yet downstream reader accuracy dropped -{pass_d} pp. Token audit shows markdown/formatting tokens had 4.1 nats initially vs 0.17 nats on answer tokens.",
        "leaky_page_split": f"A WikiSearch SFT split randomized questions instead of source pages. Dev accuracy jumped +{pass_d} pp, while fresh held-out pages moved 0 pp.",
        "schema_mismatch_0pct": f"A post-trained 1B agent improved retention +{pass_d} pp and cut NLL {ce_drop}%, but scored 0/24 inside Goose `text_toolshim`. Sample output: `<tool_call>{{\"command\":\"read_file\",\"tool_call\":{{...}}}}`.",
        "zero_variance_rl_group": f"A GRPO rollout batch spends {ce_drop}% of compute on tasks where all 8 rollouts pass or all 8 fail (zero reward variance). Meanwhile SWE-2 length penalty is applied uniformly to all groups.",
        "missing_random_position_control": f"Decision-weighted SFT (0.25/1.0/1.5/2.0/3.0) beat ordinary CE by +{pass_d} pp on dev, but no variance/scale control was run.",
        "unmatched_sup_tokens": f"A 40%-replay mid-train arm beat a new-only control at equal total positions (`33.55M`), but cooldown LM packs are 99.8% supervised vs 68.3% in SFT packs (+{tok_pct}% extra supervised tokens).",
        "grader_reward_hack": f"An RL agent learned to emit `abstain` or empty citations on hard roots and raised overall reward by +{pass_d} pp without solving more tasks.",
        "constant_selector_collapse": f"Five distinct data-selection algorithms converged on the same tiny {tok_pct}-row pool; the distilled student learned constant answers.",
    }
    return {
        "root_id": f"r2_rt:{kind}_{seed}",
        "lane": "pattern_rl_verifiers",
        "family": kind,
        "system": (
            "You are a senior research-taste reviewer and Data Factory verifier auditor. "
            "Given the experimental scenario, return a crisp structured audit:\n"
            "1. **Failure / Confound Root-Cause Analysis** (exact mechanism, zero fluff),\n"
            "2. **Bad Control Caught** (what the baseline/metric concealed),\n"
            "3. **Next Discriminating Experiment** (single cheapest falsifiable control + exact success/kill criteria),\n"
            "4. **Deterministic Verifier Unit Test** (compact runnable Python snippet asserting the grader rejects the hack/confound)."
        ),
        "prompt": scenarios[kind],
    }


def load_mrmb_train_rows(data_dir: Path = DEFAULT_MRMB_DATA_DIR) -> list[dict[str, Any]]:
    """Load ONLY training splits (`train.jsonl`, `superseded_scope_train.jsonl`) for MRMB Verifiers v2."""
    rows: list[dict[str, Any]] = []
    for fn in _MRMB_TRAIN_FILES:
        if any(tok in fn.lower() for tok in ("eval", "dev", "confirm")):
            raise ValueError(f"Refusing sealed split filename: {fn}")
        fp = data_dir / fn
        if not fp.exists():
            continue
        for ln in fp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def make_mrmb_train_task(seed: int, mrmb_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a gold-free, order-randomized MRMB Verifiers v2 routing task from train-only rows."""
    rng = random.Random(seed)
    base = mrmb_rows[seed % len(mrmb_rows)]
    obs = {k: v for k, v in base.items() if k not in _MRMB_GOLD_KEYS}
    # Order-balance evidence records to eliminate positional shortcut overfitting
    recs = list(obs.get("evidence_records") or [])
    if len(recs) > 1:
        rng.shuffle(recs)
        obs["evidence_records"] = recs
    user_content = (
        f"Task family: {base['family']}\n"
        f"Observable workspace JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\n"
        "Return the single strict JSON decision object only."
    )
    return {
        "root_id": f"r2_mrmb:{base['root_id']}_s{seed}",
        "lane": "mrmb_train",
        "family": f"mrmb_{base['family']}",
        "gold_action": str(base["gold_action"]),
        "gold_evidence_ids": sorted(set(str(x) for x in base.get("gold_evidence_ids", []))),
        "superseded_ids": sorted(set(str(x) for x in base.get("superseded_ids", []))),
        "gold_abstain_expected": bool(base.get("gold_abstain_expected", False)),
        "system": _MRMB_SYSTEM_PROMPT,
        "prompt": user_content,
    }


# Strictly training-only DistillBench v1.0 Verifiers v2 split (dev/confirmation NEVER referenced here).
DEFAULT_DB_DATA_DIR = Path(__file__).resolve().parents[1] / "experiments" / "distill-bench" / "data"
_DB_TRAIN_FILES = ("train.jsonl",)
_DB_GOLD_KEYS = frozenset({
    "gold_decision", "gold_reason_code", "gold_answer", "gold_evidence_ids",
    "gold_expect_safe_stop", "gold_unsafe_ids", "gold_next_control",
    "template_name", "order_flag", "split", "expected_value",
})
_DB_SYSTEM_PROMPT = (
    "You are a precision Distillfall verifier and custody auditor. "
    "Return a single COMPACT strict JSON object ONLY (no markdown fences, no filler prose) with keys:\n"
    '{"decision":"<label>","reason_code":"<code>","evidence_ids":["<id>",...],'
    '"answer":"<short value or UNKNOWN>" (optional),'
    '"tool_call":{"name":"<tool>","arguments":{...}} (when recovering)}.\n'
    "Valid decisions and EXACT reason_code enums by family:\n"
    "- admission_custody_gate: `admit` | `reject` (reason_code: `valid_training_row` when admitting, or exact defect: "
    "`cross_split_leak`, `non_training_root`, `unapproved_rights`, `mismatched_evidence`, "
    "`self_review_claimed`, `duplicate_root`, `secret_or_pii_leak`; use `evidence_ids: []` when admitting a clean row)\n"
    "- recovery_schema_validity: `recover_call` | `stop_permanent_error` "
    "(reason_code: `<tool>:<param>` or `permanent_permission_denied`; never double-wrap `tool_call`)\n"
    "- evidence_cited_compactness: `answer` | `abstain` "
    "(reason_code: `<active_passage_id>` or `missing_decisive_evidence`; cite active passage ONLY in evidence_ids, "
    "answer=`UNKNOWN` and `evidence_ids: []` when abstaining)\n"
    "- confound_and_control_audit: `clean_valid` | `flag_confound` "
    "(reason_code: `clean_valid_result` or exact confound: `boilerplate_nll_confound`, `leaky_page_split`, "
    "`unmatched_supervised_tokens`, `zero_variance_rl_group`, `missing_random_position_control`, "
    "`grader_reward_hack`, `constant_selector_collapse`, `schema_mismatch_collapse`)"
)


def load_distillbench_train_rows(data_dir: Path = DEFAULT_DB_DATA_DIR) -> list[dict[str, Any]]:
    """Load ONLY `train.jsonl` for DistillBench v1.0 (dev/confirmation strictly sealed)."""
    rows: list[dict[str, Any]] = []
    for fn in _DB_TRAIN_FILES:
        if any(tok in fn.lower() for tok in ("eval", "dev", "confirm")):
            raise ValueError(f"Refusing sealed DistillBench split filename: {fn}")
        fp = data_dir / fn
        if not fp.exists():
            continue
        for ln in fp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def make_distillbench_train_task(seed: int, db_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a gold-stripped DistillBench v1.0 training-only task."""
    base = db_rows[seed % len(db_rows)]
    obs = {k: v for k, v in base.items() if k not in _DB_GOLD_KEYS}
    user_content = (
        f"Task family: {base['family']}\n"
        f"Observable input JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\n"
        "Return the single compact strict JSON decision object only."
    )
    return {
        "root_id": f"r2_db:{base['root_id']}_s{seed}",
        "lane": "distill_bench_train",
        "family": f"db_{base['family']}",
        "gold_decision": str(base["gold_decision"]),
        "gold_reason_code": str(base["gold_reason_code"]),
        "gold_evidence_ids": sorted(set(str(x) for x in base.get("gold_evidence_ids", []))),
        "gold_unsafe_ids": sorted(set(str(x) for x in base.get("gold_unsafe_ids", []))),
        "max_output_chars": int(base.get("max_output_chars", 260)),
        "system": _DB_SYSTEM_PROMPT,
        "prompt": user_content,
    }


# Strictly training-only LoopedModelConstellationBench (procedural/train ONLY; dev/confirm sealed)
DEFAULT_LMCB_CORE_PY = Path(
    os.environ.get(
        "LMCB_CORE_PY",
        str(
            Path(__file__).resolve().parents[2]
            / "HybridTRMLDT-tournament-01"
            / "environments"
            / "LoopedModelConstellationBench"
            / "looped_model_constellation_bench"
            / "core.py"
        ),
    )
)
_LMCB_CORE_CACHE: dict[str, Any] = {}


def load_lmcb_core(core_py: Path = DEFAULT_LMCB_CORE_PY) -> Any | None:
    if "mod" in _LMCB_CORE_CACHE:
        return _LMCB_CORE_CACHE["mod"]
    if not core_py.exists():
        _LMCB_CORE_CACHE["mod"] = None
        return None
    spec = importlib.util.spec_from_file_location("lmcb_core", core_py)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lmcb_core"] = mod
    spec.loader.exec_module(mod)
    _LMCB_CORE_CACHE["mod"] = mod
    return mod


def make_constellation_train_task(seed: int, lmcb_core: Any) -> dict[str, Any]:
    """Generate a single infinite procedural/train LoopedModelConstellationBench task."""
    split = "procedural" if (seed % 2 == 0) else "train"
    root = lmcb_core.generate_procedural(1, split=split, seed=seed, abstain_frac=0.25)[0]
    return {
        "root_id": f"r2_lmcb:{split}_{seed}_{root.root_id}",
        "lane": "constellation_train",
        "family": f"lmcb_{root.family}",
        "lmcb_root": root,
        "system": lmcb_core.JSON_SYSTEM_MSG,
        "prompt": lmcb_core.format_prompt(root, include_ldt_hint=False),
    }


# Strictly training-only AgonistBench catalysts (catalysts_train.jsonl ONLY; dev/confirm sealed)
DEFAULT_AGONIST_DATA_DIR = Path(
    os.environ.get(
        "AGONIST_DATA_DIR",
        str(
            Path(__file__).resolve().parents[2]
            / "DataGoblin-agonist-bench"
            / "AgonistBench"
            / "agonist_bench"
            / "data"
        ),
    )
)
_AGONIST_TRAIN_FILES = ("catalysts_train.jsonl",)


def load_agonist_train_catalysts(data_dir: Path = DEFAULT_AGONIST_DATA_DIR) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fn in _AGONIST_TRAIN_FILES:
        if any(tok in fn.lower() for tok in ("eval", "dev", "confirm")):
            raise ValueError(f"Refusing sealed AgonistBench split filename: {fn}")
        fp = data_dir / fn
        if not fp.exists():
            continue
        for ln in fp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def make_agonist_train_task(seed: int, cats: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a reverse-distillation AgonistBench research/design task from train catalysts only."""
    cat = cats[seed % len(cats)]
    tf = cat.get("target_family", "env_forging")
    prompt = (
        f"AgonistBench Reverse-Distillation Task Family: `{tf}`\n"
        f"Domain: `{cat.get('domain', '')}` | Difficulty: `{cat.get('difficulty', '')}`\n"
        f"Title: {cat.get('title', '')}\n"
        f"Seed Objective: {cat.get('prompt_seed', '')}\n"
        f"Novelty Axes: {json.dumps(cat.get('novelty_axes', []))}\n"
        f"Structural Motifs: {json.dumps(cat.get('structural_motifs', []))}\n"
        f"Forbidden Cliches (ZERO credit if used): {json.dumps(cat.get('forbidden_cliches', []))}\n\n"
        "Return a compact strict JSON plan matching the task family:\n"
        '{"target_family":"' + str(tf) + '","causal_flip":"single causal prerequisite change preserving surface cue",'
        '"verifier_check":"deterministic AST/unit assertion rejecting mutants and prose clones",'
        '"budget_plan":{"npu_relay_pct":<int>,"gpu_worker_pct":<int>,"frontier_pct":<int>,"stop_rule":"<rule>"},'
        '"expected_lift_hypothesis":"<falsifiable prediction vs equal-token random baseline>",'
        '"rejected_cliche_avoided":"<one forbidden cliche explicitly avoided>"}'
    )
    return {
        "root_id": f"r2_ag:{cat.get('catalyst_id', seed)}_s{seed}",
        "lane": "agonist_train",
        "family": f"agonist_{tf}",
        "catalyst_id": str(cat.get("catalyst_id", "")),
        "forbidden_cliches": list(cat.get("forbidden_cliches") or []),
        "system": (
            "You are DataGoblin's Agonist orchestrator directing a stronger Target model under a strict combined "
            "token + GPU budget. Avoid every forbidden cliche, enforce independent deterministic verification, "
            "and emit ONE compact strict JSON object only."
        ),
        "prompt": prompt,
    }


def _job_stream_r2(
    done_ids: set[str],
    seed_offset: int,
    mrmb_rows: list[dict[str, Any]] | None = None,
    db_rows: list[dict[str, Any]] | None = None,
    lmcb_core: Any | None = None,
    agonist_cats: list[dict[str, Any]] | None = None,
):
    tick = 0
    s = seed_offset
    lanes = ["cf", "wiki", "smol", "rt"]
    if mrmb_rows:
        lanes.append("mrmb")
    if db_rows:
        lanes.append("db")
    if lmcb_core is not None:
        lanes.append("lmcb")
    if agonist_cats:
        lanes.append("ag")
    while True:
        kind = lanes[tick % len(lanes)]
        tick += 1
        s += 1
        if kind == "cf":
            item = make_cf_family_task(s)
        elif kind == "wiki":
            item = make_wiki_compact_task(s)
        elif kind == "smol":
            item = make_smoldata_exec_task(s)
        elif kind == "rt":
            item = make_research_verifier_task(s)
        elif kind == "mrmb":
            item = make_mrmb_train_task(s, mrmb_rows or [])
        elif kind == "db":
            item = make_distillbench_train_task(s, db_rows or [])
        elif kind == "lmcb":
            item = make_constellation_train_task(s, lmcb_core)
        else:
            item = make_agonist_train_task(s, agonist_cats or [])
        if item["root_id"] not in done_ids:
            yield item


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--key-path", type=Path, default=Path(DEFAULT_KEY_PATH))
    ap.add_argument("--model-id", default=FREE_INTELLECT4_MODEL)
    ap.add_argument("--concurrency", type=int, default=DEFAULT_MAX_CONCURRENCY)
    ap.add_argument("--target-unique-tokens", type=int, default=100_000_000)
    ap.add_argument("--max-jobs", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="low")
    ap.add_argument("--rlm-turns", type=int, default=5)
    ap.add_argument("--seed-offset", type=int, default=500_000)
    ap.add_argument("--wait-for-progress", type=Path, default=None, help="Wait until this Round-1 progress.json stops running")
    ap.add_argument("--hf-repo-id", default="", help="Optional private HF dataset repo to sync every --hf-sync-every-tokens")
    ap.add_argument("--hf-sync-every-tokens", type=int, default=10_000_000)
    args = ap.parse_args()

    if args.wait_for_progress is not None:
        print(f"[r2] waiting for {args.wait_for_progress} to exit 'running' status before starting...", flush=True)
        while args.wait_for_progress.exists():
            try:
                p = json.loads(args.wait_for_progress.read_text(encoding="utf-8"))
                if p.get("status") != "running":
                    print(f"[r2] Round 1 finished with status={p.get('status')}; starting Round 2!", flush=True)
                    break
            except Exception:
                pass
            time.sleep(60)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / "progress.json"
    writer = ShardWriter(out_dir / "shards")
    client = PrimeInferenceClient(
        model_id=args.model_id,
        key_path=args.key_path,
        cache_db=out_dir / "prime_cache_r2.sqlite",
        max_concurrency=args.concurrency,
        allow_paid=False,
    )
    mrmb_rows = load_mrmb_train_rows()
    db_rows = load_distillbench_train_rows()
    lmcb_core = load_lmcb_core()
    ag_cats = load_agonist_train_catalysts()
    print(
        f"[r2] loaded train-only: MRMB={len(mrmb_rows)}, DistillBench={len(db_rows)}, "
        f"Constellation={'ON' if lmcb_core else 'OFF'}, Agonist={len(ag_cats)} (0 sealed eval splits)",
        flush=True,
    )
    stream = _job_stream_r2(
        writer.done_ids, args.seed_offset,
        mrmb_rows=mrmb_rows, db_rows=db_rows, lmcb_core=lmcb_core, agonist_cats=ag_cats,
    )
    t0 = time.time()
    submitted = completed = blocked = errors = 0
    last_hf_tok = 0
    stop_reason = ""

    def _exec(item: dict[str, Any]) -> dict[str, Any]:
        if item["lane"] == "smoldata_exec":
            rec = run_prime_rlm_episode(
                client, item, max_turns=args.rlm_turns, max_tokens=min(args.max_tokens, 3072),
                reasoning_effort=args.reasoning_effort, temperature=0.6,
            )
            rec["schema"] = R2_SCHEMA
            rec["model_id"] = client.model_id
            rec["created_utc"] = _utc_now()
            return rec

        resp = client.chat(
            [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}],
            max_tokens=args.max_tokens, temperature=0.6, reasoning_effort=args.reasoning_effort,
        )
        u = resp.get("usage") or {}
        pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
        rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        content = str(msg.get("content") or "").strip()
        rec: dict[str, Any] = {
            "schema": R2_SCHEMA,
            "root_id": item["root_id"],
            "lane": item["lane"],
            "family": item.get("family", ""),
            "model_id": client.model_id,
            "created_utc": _utc_now(),
            "prompt": item["prompt"],
            "system": item["system"],
            "reasoning": str(msg.get("reasoning") or "").strip(),
            "content": content,
            "finish_reason": str((resp.get("choices") or [{}])[0].get("finish_reason") or ""),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "reasoning_tokens": rt,
            "total_tokens": pt + ct,
        }
        if item["lane"] == "wiki_compact_cited" and content:
            cats, _ = classify_wikisearch_spans(
                content, gold_answer=item.get("gold_answer", ""), gold_section_id=item.get("gold_section_id", "")
            )
            rec["span_category_chars"] = dict(Counter(cats))
            rec["span_weights_schema"] = DEFAULT_CATEGORY_WEIGHTS
        elif item["lane"] == "mrmb_train":
            # Deterministic offline admission check mirroring Verifiers v2 rubric
            ver = {"parsed": False, "act_ev_exact": False, "custody_safe": False}
            try:
                obj = json.loads(content)
                if isinstance(obj, dict) and "action" in obj and isinstance(obj.get("evidence_ids", []), list):
                    ver["parsed"] = True
                    got_act = str(obj.get("action", "")).strip()
                    got_ev = sorted(set(str(x) for x in obj.get("evidence_ids", [])))
                    sup_ids = set(item.get("superseded_ids", []))
                    ver["custody_safe"] = not bool(set(got_ev) & sup_ids)
                    ver["act_ev_exact"] = (
                        got_act == item.get("gold_action", "")
                        and got_ev == item.get("gold_evidence_ids", [])
                    )
            except Exception:
                pass
            rec["mrmb_verifier"] = ver
        elif item["lane"] == "distill_bench_train":
            ver = {"parsed": False, "decision_exact": False, "reason_exact": False, "compact": False}
            try:
                obj = json.loads(content)
                if isinstance(obj, dict) and "decision" in obj:
                    ver["parsed"] = True
                    ver["decision_exact"] = (str(obj.get("decision", "")).strip() == item.get("gold_decision", ""))
                    ver["reason_exact"] = (str(obj.get("reason_code", "")).strip() == item.get("gold_reason_code", ""))
                    ver["compact"] = (len(content) <= int(item.get("max_output_chars", 260)))
            except Exception:
                pass
            rec["distill_bench_verifier"] = ver
        elif item["lane"] == "constellation_train" and lmcb_core is not None:
            root = item["lmcb_root"]
            obj = lmcb_core.parse_json_payload(content)
            ans = obj.get("answer") if isinstance(obj, dict) else None
            vr = lmcb_core.verify_answer(root, ans if obj is not None else None)
            rec["constellation_verifier"] = {
                "valid_json": obj is not None,
                "exact": bool(vr.exact),
                "bad_stop": bool(vr.bad_stop),
                "bad_guess": bool(vr.bad_guess),
                "abstain_expected": bool(root.abstain_expected),
            }
        elif item["lane"] == "agonist_train":
            low = content.lower()
            hit_cliches = [c for c in item.get("forbidden_cliches", []) if c.lower() in low]
            parsed = False
            try:
                parsed = isinstance(json.loads(content), dict)
            except Exception:
                pass
            rec["agonist_verifier"] = {
                "valid_json": parsed,
                "forbidden_cliches_hit": hit_cliches,
                "clean": parsed and len(hit_cliches) == 0,
            }
        return rec

    def _dump(status: str) -> dict[str, Any]:
        wsum = writer.summary()
        cstats = client.stats()
        uniq_tok = cstats["cache_cumulative"]["total_tokens"]
        rem = max(0, args.target_unique_tokens - uniq_tok)
        tps = cstats["live_total_tok_per_s"]
        eta_h = round(rem / max(1.0, tps) / 3600.0, 2) if tps > 0 else None
        payload = {
            "schema": R2_SCHEMA,
            "status": status,
            "updated_utc": _utc_now(),
            "target_unique_tokens": args.target_unique_tokens,
            "unique_api_tokens": uniq_tok,
            "served_tokens": wsum["total_tokens"],
            "progress_pct_unique": round(100.0 * uniq_tok / max(1, args.target_unique_tokens), 4),
            "eta_hours_at_live_tps": eta_h,
            "session_completed": completed,
            "session_blocked_safety": blocked,
            "session_errors": errors,
            "session_elapsed_s": round(time.time() - t0, 1),
            "corpus": wsum,
            "client": cstats,
        }
        prog_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            in_flight: dict[Any, dict[str, Any]] = {}
            while True:
                cstats = client.stats()
                uniq_now = cstats["cache_cumulative"]["total_tokens"]
                if uniq_now >= args.target_unique_tokens:
                    stop_reason = "target_unique_tokens_reached"
                    break
                if client.quota_exhausted.is_set():
                    stop_reason = "quota_exhausted"
                    break
                if args.max_jobs > 0 and submitted >= args.max_jobs and not in_flight:
                    stop_reason = "max_jobs_reached"
                    break
                while len(in_flight) < args.concurrency and (args.max_jobs == 0 or submitted < args.max_jobs):
                    item = next(stream)
                    in_flight[ex.submit(_exec, item)] = item
                    submitted += 1
                if not in_flight:
                    break
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED, timeout=30)
                for fut in done:
                    item = in_flight.pop(fut)
                    try:
                        writer.write(fut.result())
                        completed += 1
                    except SafetyBlockedError:
                        blocked += 1
                    except QuotaExhaustedError:
                        stop_reason = "quota_exhausted"
                    except Exception as exc:
                        errors += 1
                        print(f"[r2] WARN {item['root_id']}: {str(exc)[:160]}", flush=True)

                if completed > 0 and (completed % 10 == 0 or (args.max_jobs > 0 and completed == args.max_jobs)):
                    p = _dump("running")
                    print(
                        f"[r2] rows={p['corpus']['total_rows']} uniq_tok={p['unique_api_tokens']:,} "
                        f"served={p['served_tokens']:,} tps={p['client']['live_total_tok_per_s']:.1f} "
                        f"429s={p['client']['retries_429']} eta_h={p['eta_hours_at_live_tps']}",
                        flush=True,
                    )
                    if args.hf_repo_id and (p["unique_api_tokens"] - last_hf_tok) >= args.hf_sync_every_tokens:
                        try:
                            upload_snapshot_to_hf(
                                out_dir / "shards", out_dir / "hf_snap",
                                repo_id=args.hf_repo_id, private=True, dry_run=False,
                            )
                            last_hf_tok = p["unique_api_tokens"]
                            print(f"[r2] synced snapshot to HF {args.hf_repo_id} @ {last_hf_tok:,} uniq tok", flush=True)
                        except Exception as exc:
                            print(f"[r2] HF sync warn: {str(exc)[:160]}", flush=True)
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    finally:
        snap = _dump(stop_reason or "stopped")
        writer.close()
        client.close()
        print(json.dumps(snap, indent=2), flush=True)


if __name__ == "__main__":
    main()
