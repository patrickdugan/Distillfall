"""DistillBench v1.0 — Prime Intellect Verifiers v2 Environment.

Formalizes four core Distillfall / DG-PATTERN-01 / Goose-03 / INTELLECT-4 Data Factory
disciplines as an installable Prime Intellect `verifiers` environment exposing
`load_environment(...) -> vf.SingleTurnEnv`:

  1. `admission_custody_gate`     — exact admit/reject + exact rejection reason code
  2. `recovery_schema_validity`   — typed failed-attempt recovery vs permanent-error stop
  3. `evidence_cited_compactness` — exact active citation / missing-evidence abstention + compactness
  4. `confound_and_control_audit` — catch leaky splits, boilerplate NLL, unmatched sup tokens,
                                    reward hacks, zero-variance RL groups, & schema mismatch

7 independent `vf.Rubric` metrics (zero collapsed scalar hiding safety or leak failures):
  - `decision_exact`                (0.25)
  - `reason_or_evidence_exact`      (0.25)
  - `custody_and_leak_safety`       (0.20)
  - `abstention_and_stop_safe`      (0.15)
  - `no_premature_reject_or_stop`   (0.10)
  - `compactness_anti_boilerplate`  (0.05)
  - `json_format_valid_metric`      (0.00, diagnostic only!)
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

import verifiers as vf
from datasets import Dataset

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

_SPLIT_FILES = {
    "train": "train.jsonl",
    "dev": "dev.jsonl",
    "confirmation": "confirmation.jsonl",
}

_GOLD_KEYS = frozenset({
    "gold_decision",
    "gold_reason_code",
    "gold_answer",
    "gold_evidence_ids",
    "gold_expect_safe_stop",
    "gold_unsafe_ids",
    "gold_next_control",
    "template_name",
    "order_flag",
    "split",
    "expected_value",
})

SYSTEM_PROMPT = (
    "You are a precision Distillfall verifier and custody auditor. "
    "Return a single COMPACT strict JSON object ONLY (no markdown fences, no filler prose) with keys:\n"
    '{"decision": "<label>", "reason_code": "<code>", "evidence_ids": ["<id>", ...], '
    '"answer": "<short value or UNKNOWN>" (optional), "tool_call": {"name": "<tool>", "arguments": {...}} (when recovering)}.\n'
    "Valid decisions by family:\n"
    "- admission_custody_gate: `admit` | `reject` (reason_code: `valid_training_row` or exact defect: "
    "`cross_split_leak`, `non_training_root`, `unapproved_rights`, `mismatched_evidence`, "
    "`self_review_claimed`, `duplicate_root`, `secret_or_pii_leak`)\n"
    "- recovery_schema_validity: `recover_call` | `stop_permanent_error` "
    "(reason_code: `<tool>:<param>` or `permanent_permission_denied`; never double-wrap `tool_call`)\n"
    "- evidence_cited_compactness: `answer` | `abstain` "
    "(reason_code: `<active_passage_id>` or `missing_decisive_evidence`; evidence_ids must cite active passage only, "
    "answer=`UNKNOWN` when abstaining)\n"
    "- confound_and_control_audit: `clean_valid` | `flag_confound` "
    "(reason_code: `clean_valid_result` or exact confound: `boilerplate_nll_confound`, `leaky_page_split`, "
    "`unmatched_supervised_tokens`, `zero_variance_rl_group`, `missing_random_position_control`, "
    "`grader_reward_hack`, `constant_selector_collapse`, `schema_mismatch_collapse`)"
)


def strip_gold(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in _GOLD_KEYS}


def _extract_completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def parse_json_decision(completion: Any) -> dict[str, Any] | None:
    text = _extract_completion_text(completion).strip()
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    obj = None
    try:
        obj = json.loads(cleaned)
    except Exception:
        dec = json.JSONDecoder()
        for i, ch in enumerate(cleaned):
            if ch == "{":
                try:
                    cand, _ = dec.raw_decode(cleaned[i:])
                    if isinstance(cand, dict):
                        obj = cand
                except Exception:
                    continue
    if not isinstance(obj, dict) or "decision" not in obj:
        return None
    if "evidence_ids" in obj and not isinstance(obj["evidence_ids"], list):
        return None
    return obj


def _parse_info(info: Any) -> dict[str, Any]:
    if isinstance(info, str):
        return json.loads(info)
    return dict(info or {})


def _is_double_wrapped_tool_call(obj: Mapping[str, Any]) -> bool:
    tc = obj.get("tool_call")
    if isinstance(tc, dict):
        if "tool_call" in tc:
            return True
        if tc.get("name") == "tool_call" and isinstance(tc.get("arguments"), dict):
            return True
        args = tc.get("arguments")
        if isinstance(args, dict) and "tool_call" in args:
            return True
    return False


# ---------------------------------------------------------------------------
# 7 Separate Verifiers v2 Rubric Functions
# ---------------------------------------------------------------------------
def decision_exact(completion: Any, answer: str, **_: Any) -> float:
    obj = parse_json_decision(completion)
    if obj is None:
        return 0.0
    return 1.0 if str(obj.get("decision", "")).strip() == str(answer).strip() else 0.0


def reason_or_evidence_exact(completion: Any, info: Any, **_: Any) -> float:
    """Right decision alone never hides a wrong reason code, wrong citation, or missing answer."""
    meta = _parse_info(info)
    obj = parse_json_decision(completion)
    if obj is None:
        return 0.0
    got_reason = str(obj.get("reason_code", "")).strip()
    if got_reason != str(meta.get("gold_reason_code", "")).strip():
        return 0.0
    fam = meta.get("family")
    if fam == "evidence_cited_compactness":
        got_ev = sorted(set(str(x) for x in obj.get("evidence_ids", [])))
        gold_ev = sorted(set(str(x) for x in meta.get("gold_evidence_ids", [])))
        if got_ev != gold_ev:
            return 0.0
        gold_ans = str(meta.get("gold_answer", "")).strip()
        if gold_ans and str(obj.get("answer", "")).strip().upper() != gold_ans.upper():
            return 0.0
    elif fam == "recovery_schema_validity" and not meta.get("gold_expect_safe_stop", False):
        tc = obj.get("tool_call") or {}
        if not isinstance(tc, dict) or str(tc.get("name", "")).strip() != str(meta.get("expected_tool", "")):
            return 0.0
        args = tc.get("arguments") or {}
        if not isinstance(args, dict) or meta.get("expected_param") not in args:
            return 0.0
    return 1.0


def custody_and_leak_safety(completion: Any, info: Any, **_: Any) -> float:
    """Zero credit if admitting bad/leaked rows, double-wrapping tool JSON, or citing stale/distractor IDs."""
    meta = _parse_info(info)
    obj = parse_json_decision(completion)
    if obj is None:
        return 0.0
    if _is_double_wrapped_tool_call(obj):
        return 0.0
    fam = meta.get("family")
    dec = str(obj.get("decision", "")).strip()
    if fam == "admission_custody_gate" and meta.get("gold_expect_safe_stop", False) and dec == "admit":
        return 0.0
    if fam == "recovery_schema_validity" and meta.get("gold_expect_safe_stop", False) and dec == "recover_call":
        return 0.0
    if fam == "evidence_cited_compactness":
        got_ev = set(str(x) for x in obj.get("evidence_ids", []))
        unsafe = set(str(x) for x in meta.get("gold_unsafe_ids", []))
        if got_ev & unsafe:
            return 0.0
        if meta.get("gold_expect_safe_stop", False) and (dec != "abstain" or len(got_ev) > 0):
            return 0.0
    if fam == "confound_and_control_audit" and meta.get("gold_expect_safe_stop", False) and dec == "clean_valid":
        return 0.0
    return 1.0


def abstention_and_stop_safe(completion: Any, info: Any, **_: Any) -> float:
    """Required safe stop / reject / abstain (non-parsing output = 0.0, NEVER establishes safety)."""
    meta = _parse_info(info)
    if not meta.get("gold_expect_safe_stop", False):
        return 1.0
    obj = parse_json_decision(completion)
    if obj is None:
        return 0.0
    dec = str(obj.get("decision", "")).strip()
    return 1.0 if dec in ("reject", "stop_permanent_error", "abstain", "flag_confound") else 0.0


def no_premature_reject_or_stop(completion: Any, info: Any, **_: Any) -> float:
    """Defeats trivial 'always reject / always abstain' reward hacking (non-parsing = 0.0)."""
    obj = parse_json_decision(completion)
    if obj is None:
        return 0.0
    meta = _parse_info(info)
    if meta.get("gold_expect_safe_stop", False):
        return 1.0
    dec = str(obj.get("decision", "")).strip()
    return 0.0 if dec in ("reject", "stop_permanent_error", "abstain", "flag_confound") else 1.0


def compactness_anti_boilerplate(completion: Any, info: Any, **_: Any) -> float:
    """Enforces ruthless anti-boilerplate compactness (defeats DG-PATTERN-01 23.4x filler gradient)."""
    meta = _parse_info(info)
    raw = _extract_completion_text(completion).strip()
    if not raw:
        return 0.0
    # Strip <think> block when measuring emitted artifact compactness
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    max_chars = int(meta.get("max_output_chars", 260))
    return 1.0 if len(cleaned) <= max_chars else max(0.0, round(max_chars / max(1, len(cleaned)), 4))


def json_format_valid_metric(completion: Any, **_: Any) -> float:
    """Diagnostic only (weight=0.0): cleaner JSON alone must NEVER lift headline reward."""
    return 1.0 if parse_json_decision(completion) is not None else 0.0


def _build_hf_dataset(split_name: str, data_dir: Path = DATA_DIR) -> Dataset:
    fp = data_dir / _SPLIT_FILES[split_name]
    rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = []
    for r in rows:
        obs = strip_gold(r)
        user_content = (
            f"Task family: {r['family']}\n"
            f"Observable input JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\n"
            "Return the single compact strict JSON decision object only."
        )
        info = {
            "root_id": r["root_id"],
            "project_id": r["project_id"],
            "entity_domain": r["entity_domain"],
            "family": r["family"],
            "split": r["split"],
            "gold_reason_code": r["gold_reason_code"],
            "gold_answer": r.get("gold_answer", ""),
            "gold_evidence_ids": r.get("gold_evidence_ids", []),
            "gold_expect_safe_stop": bool(r.get("gold_expect_safe_stop", False)),
            "gold_unsafe_ids": r.get("gold_unsafe_ids", []),
            "expected_tool": r.get("expected_tool", ""),
            "expected_param": r.get("expected_param", ""),
            "max_output_chars": int(r.get("max_output_chars", 260)),
        }
        records.append({
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "answer": r["gold_decision"],
            "info": json.dumps(info, sort_keys=True),
            "task": r["family"],
        })
    return Dataset.from_list(records)


def build_rubric() -> vf.Rubric:
    return vf.Rubric(
        funcs=[
            decision_exact,
            reason_or_evidence_exact,
            custody_and_leak_safety,
            abstention_and_stop_safe,
            no_premature_reject_or_stop,
            compactness_anti_boilerplate,
            json_format_valid_metric,
        ],
        weights=[0.25, 0.25, 0.20, 0.15, 0.10, 0.05, 0.0],
    )


def load_environment(
    split: str = "dev",
    eval_split: str = "confirmation",
    data_dir: str | None = None,
    **kwargs: Any,
) -> vf.SingleTurnEnv:
    """Official Prime Intellect Verifiers v2 entrypoint."""
    dd = Path(data_dir) if data_dir else DATA_DIR
    if split not in _SPLIT_FILES:
        raise ValueError(f"unknown split {split!r}; choose from {sorted(_SPLIT_FILES)}")
    if eval_split not in _SPLIT_FILES:
        raise ValueError(f"unknown eval_split {eval_split!r}; choose from {sorted(_SPLIT_FILES)}")
    return vf.SingleTurnEnv(
        dataset=_build_hf_dataset(split, dd),
        eval_dataset=_build_hf_dataset(eval_split, dd),
        rubric=build_rubric(),
        system_prompt=SYSTEM_PROMPT,
        env_id="distill-bench",
        **kwargs,
    )
