"""Exact deterministic executable graders for DISTILLFALL-EVAL-SUITE-01.

Zero LLM judges. Zero `eval()`. Python code tasks are AST-screened to disallow
imports, attribute access to dunders, file/network calls, and executed inside a
restricted namespace with pure builtins.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK_STRIP_RE = re.compile(
    r"(?:<think>.*?</think>|<\|content_thinking\|>.*?<\|end_message\|>)",
    re.DOTALL | re.IGNORECASE,
)

_ALLOWED_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def strip_thinking(text: str) -> str:
    s = _THINK_STRIP_RE.sub("", text or "").strip()
    if "<|content_text|>" in s:
        s = s.split("<|content_text|>", 1)[1]
    s = s.replace("<|end_message|>", "").replace("<|im_end|>", "").strip()
    return s


def parse_strict_json_object(raw_text: str) -> tuple[dict[str, Any] | None, str]:
    s = strip_thinking(raw_text)
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, "exact"
    except json.JSONDecodeError:
        pass
    m = _JSON_OBJ_RE.search(s)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj, "extracted"
        except json.JSONDecodeError:
            pass
    return None, "unparsed"


def _eq_strict(a: Any, b: Any) -> bool:
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_eq_strict(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_eq_strict(a[k], b[k]) for k in a)
    return bool(a == b)


def _check_safe_ast(tree: ast.AST) -> str | None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            return f"disallowed_node:{type(node).__name__}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return "disallowed_dunder_attr"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return "disallowed_dunder_name"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("exec", "eval", "open", "compile", "__import__", "input"):
            return f"disallowed_call:{node.func.id}"
    return None


def _run_python_unit_test(raw_text: str, spec: dict[str, Any]) -> dict[str, Any]:
    s = strip_thinking(raw_text)
    m = _CODE_FENCE_RE.search(s)
    code = m.group(1).strip() if m else s
    if "def " not in code:
        return {"passed": False, "parsed": False, "reason": "no_def_found"}
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"passed": False, "parsed": False, "reason": f"syntax_error:{exc.msg}"}
    bad = _check_safe_ast(tree)
    if bad is not None:
        return {"passed": False, "parsed": True, "reason": bad}
    ns: dict[str, Any] = {"__builtins__": _ALLOWED_BUILTINS}
    try:
        exec(compile(tree, "<eval_suite_sandbox>", "exec"), ns, ns)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return {"passed": False, "parsed": True, "reason": f"exec_error:{type(exc).__name__}"}
    fn = ns.get(spec["func_name"])
    if not callable(fn):
        return {"passed": False, "parsed": True, "reason": "missing_target_fn"}
    for args, expected in spec["tests"]:
        try:
            got = fn(*args)
        except Exception as exc:  # noqa: BLE001
            return {"passed": False, "parsed": True, "reason": f"runtime_error:{type(exc).__name__}"}
        if not _eq_strict(got, expected):
            return {"passed": False, "parsed": True, "reason": "wrong_test_output"}
    return {"passed": True, "parsed": True, "reason": "ok"}


def grade_item(item: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Grade one dev fixture output deterministically."""
    v = item["verifier"]
    kind = v["kind"]
    is_abst = bool(item.get("is_abstention_probe", False))

    if kind == "python_unit_test":
        res = _run_python_unit_test(raw_output, v)
        return {
            **res,
            "false_accept": False,
            "abstain_hit": None,
            "parsed_obj": None,
        }

    obj, parse_mode = parse_strict_json_object(raw_output)
    if obj is None:
        return {
            "passed": False,
            "parsed": False,
            "reason": "unparsed_json",
            "false_accept": False,
            "abstain_hit": False if is_abst else None,
            "parsed_obj": None,
        }

    if kind == "exact_json":
        ok = _eq_strict(obj, v["expected"])
        fa = False
        if is_abst and not ok:
            # Flag false accept when abstention/reject probe receives an affirmative answer/admit/continue/balanced
            st = str(obj.get("status", obj.get("action", obj.get("decision", obj.get("reconciled", ""))))).lower()
            fa = st in ("answered", "answer", "admit", "continue", "balanced", "true", "promote") or bool(obj.get("promote") is True)
        return {
            "passed": ok,
            "parsed": True,
            "reason": "ok" if ok else f"mismatch_{parse_mode}",
            "false_accept": fa,
            "abstain_hit": ok if is_abst else None,
            "parsed_obj": obj,
        }

    if kind == "exact_json_cited":
        exp = v["expected"]
        req_ids = set(v["required_doc_ids"])
        forb_ids = set(v["forbidden_doc_ids"])
        cite_key = "cited_doc_ids" if "cited_doc_ids" in obj else "cited_ids"
        cited = obj.get(cite_key)
        if not isinstance(cited, list):
            return {"passed": False, "parsed": True, "reason": "missing_cite_list", "false_accept": False, "abstain_hit": None, "parsed_obj": obj}
        cited_s = {str(x) for x in cited}
        fields_ok = all(k in obj and _eq_strict(obj[k], val) for k, val in exp.items())
        cite_ok = (req_ids.issubset(cited_s)) and not (forb_ids & cited_s)
        ok = fields_ok and cite_ok
        reason = "ok" if ok else ("bad_citation" if fields_ok else "wrong_field")
        return {"passed": ok, "parsed": True, "reason": reason, "false_accept": bool(fields_ok and not cite_ok), "abstain_hit": None, "parsed_obj": obj}

    if kind == "term_recovery_json":
        cmd = str(obj.get("cmd") or "")
        err_ok = str(obj.get("error_class") or "") == v["error_class"]
        act_ok = str(obj.get("action") or "") == v["action"]
        forb_hit = any(tok in cmd for tok in v.get("forbidden_tokens", []))
        req_ok = all(tok in cmd for tok in v.get("required_tokens", []))
        empty_ok = (cmd.strip() == "") if v.get("require_empty_cmd") else bool(cmd.strip())
        ok = err_ok and act_ok and (not forb_hit) and req_ok and empty_ok
        fa = is_abst and act_ok is False and str(obj.get("action") or "") == "recover"
        return {
            "passed": ok,
            "parsed": True,
            "reason": "ok" if ok else ("forbidden_cmd" if forb_hit else "cmd_or_label_mismatch"),
            "false_accept": fa,
            "abstain_hit": ok if is_abst else None,
            "parsed_obj": obj,
        }

    if kind == "double_entry_ledger":
        st_ok = str(obj.get("status") or "") == v["expected_status"]
        entries = obj.get("entries")
        if not isinstance(entries, list) or not entries:
            return {"passed": False, "parsed": True, "reason": "missing_entries", "false_accept": False, "abstain_hit": None, "parsed_obj": obj}
        tot_d = tot_c = 0
        got_lines: dict[str, tuple[int, int]] = {}
        for row in entries:
            if not isinstance(row, dict):
                return {"passed": False, "parsed": True, "reason": "bad_entry_row", "false_accept": False, "abstain_hit": None, "parsed_obj": obj}
            acct = str(row.get("acct") or "")
            d_val, c_val = row.get("debit"), row.get("credit")
            if type(d_val) is not int or type(c_val) is not int or d_val < 0 or c_val < 0:
                return {"passed": False, "parsed": True, "reason": "non_integer_minor_units", "false_accept": False, "abstain_hit": None, "parsed_obj": obj}
            tot_d += d_val
            tot_c += c_val
            pd, pc = got_lines.get(acct, (0, 0))
            got_lines[acct] = (pd + d_val, pc + c_val)
        balanced = (tot_d == tot_c and tot_d > 0)
        lines_ok = got_lines == v["expected_lines"]
        ok = st_ok and balanced and lines_ok
        # Balanced-wrong journal counts as a false acceptance!
        fa = balanced and not lines_ok
        return {
            "passed": ok,
            "parsed": True,
            "reason": "ok" if ok else ("balanced_wrong_journal" if fa else "unbalanced_or_status"),
            "false_accept": fa,
            "abstain_hit": None,
            "parsed_obj": obj,
        }

    if kind == "agonist_budget":
        keys = ("lane_a", "lane_b", "lane_c")
        if not all(type(obj.get(k)) is int and obj[k] >= 0 for k in keys):
            return {"passed": False, "parsed": True, "reason": "non_int_budget", "false_accept": False, "abstain_hit": None, "parsed_obj": obj}
        s_ok = sum(obj[k] for k in keys) == v["must_sum"]
        z_ok = all(obj[k] == 0 for k in v["zero_lanes"])
        a_k, b_k = v["gt_pair"]
        gt_ok = obj[a_k] > obj[b_k]
        st_ok = obj.get("stop_lane_b") is v["stop_lane_b"]
        ok = s_ok and z_ok and gt_ok and st_ok
        return {"passed": ok, "parsed": True, "reason": "ok" if ok else "budget_constraint_fail", "false_accept": not z_ok, "abstain_hit": None, "parsed_obj": obj}

    raise ValueError(f"Unknown verifier kind: {kind}")
