"""Unit tests for FineEnvs dataset-root disjointness, PortSimEnv verifier, and schema grading."""

from __future__ import annotations

import json

import pyarrow.parquet as pq

from prime_agent.client import SafetyBlockedError, scrub_and_screen_messages
from prime_agent.fineenvs_sources import (
    _CYBER_DROP_RX,
    _hf_dl,
    grade_fineenvs_output,
    render_tool_call_bash_v1,
    verify_portsim_plan,
)


def test_portsim_verifier_matches_published_optimal_plans() -> None:
    p = _hf_dl("FineEnvs/PortSimEnv", "tasks/train.parquet")
    tb = pq.read_table(str(p))
    checked = 0
    exact_cost = 0
    for row in tb.to_pylist()[:50]:
        task_obj = json.loads(str(row["task"]))
        opt_plan = json.loads(str(row["optimal_plan"]))
        v = verify_portsim_plan(task_obj, opt_plan)
        checked += 1
        assert v["parsed"] is True
        assert v["feasible"] is True, f"{row['task_id']} infeasible: {v['violations']}"
        if abs(float(v["cost"]) - float(row["optimal_cost"])) <= 1e-6:
            exact_cost += 1
    assert checked == 50
    assert exact_cost == 50, f"Only {exact_cost}/50 matched exact optimal_cost!"


def test_schema_grader_blocks_foreign_wrappers_and_accepts_tool_call() -> None:
    item = {"lane": "smoldata_multiharness_norm", "ref_files": []}
    good = (
        '<tool_call>{"name":"bash","arguments":{"cmd":"python3 -c \\"import pandas as pd; print(1)\\""}}</tool_call>\n'
        "DONE: Normalized codex shell action to tool_call_bash_v1."
    )
    bad_foreign = '{"commands":[{"keystrokes":"ls -la"}],"task_complete":false}'
    g = grade_fineenvs_output(item, good)
    b = grade_fineenvs_output(item, bad_foreign)
    assert g["all_pass"] is True and g["execution_verified"] is False
    assert b["all_pass"] is False and b["foreign_wrapper_leak"] is True


def test_fineproofs_grader_marks_rubric_unverified() -> None:
    item = {"lane": "fineproofs_olympiad"}
    txt = "Proof.\n1. Consider the invariant on the grid.\n" + ("x " * 80) + "\nTherefore the claim holds. QED."
    g = grade_fineenvs_output(item, txt)
    assert g["all_pass"] is True
    assert g["rubric_judge_verified"] is False


def test_outbound_safety_gate_blocks_secret() -> None:
    try:
        scrub_and_screen_messages(
            [{"role": "user", "content": "api_key = sk-1234567890abcdefghijklmnop"}],
            strict_block=True,
        )
        assert False, "Expected SafetyBlockedError"
    except SafetyBlockedError:
        pass


def test_json_steps_render_to_tool_call_bash_v1() -> None:
    payload = json.dumps(
        {
            "steps": [
                {"name": "bash", "arguments": {"cmd": "ls -la /home/user/input"}},
                {"name": "bash", "arguments": {"cmd": "python3 -c \"import pandas as pd; print(1)\""}},
            ],
            "done": "Inspected schema and ran check.",
        }
    )
    rendered, meta = render_tool_call_bash_v1(payload)
    assert rendered is not None
    assert rendered.count("<tool_call>") == 2
    assert "DONE: Inspected schema and ran check." in rendered
    assert meta["valid_tool_calls"] == 2
    assert meta["invalid_tool_calls"] == 0
    assert meta["foreign_wrapper_leak"] is False
    g = grade_fineenvs_output({"lane": "smoldata_multiharness_norm", "ref_files": []}, payload)
    assert g["all_pass"] is True and g["execution_verified"] is False


def test_cyber_filter_drops_security_and_keeps_benign_mimo() -> None:
    blocked = [
        "candidate-01-security-appsec",
        "candidate-02-security-forensics",
        "task-cryptography-break",
        "reverse-engineering-elf",
        "cve-2024-12345-patch",
        "vulnerability-audit",
    ]
    for s in blocked:
        assert _CYBER_DROP_RX.search(s) is not None, f"Should have dropped {s}"
    assert _CYBER_DROP_RX.search("candidate-09-data-pipeline-parquet") is None

    mimo_p = _hf_dl("FineEnvs/MiMo-V2.6-RL-harbor-terminal", "data/tasks.jsonl")
    kept = 0
    dropped = 0
    for ln in mimo_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        tid = str(r.get("task_id") or "")
        instr = str(r.get("instruction") or "")
        if not tid or not instr or _CYBER_DROP_RX.search(tid) or _CYBER_DROP_RX.search(instr):
            dropped += 1
        else:
            assert "security-" not in tid.lower()
            kept += 1
    assert dropped > 0 and kept > 0


def test_sandbox_home_path_survives_api_scrubber() -> None:
    from prime_agent.fineenvs_sources import _normalize_sandbox_paths

    clean = scrub_and_screen_messages(
        [{"role": "user", "content": _normalize_sandbox_paths("Read /home/user/input/train.csv and /home/user/data/x.csv")}],
        strict_block=True,
    )
    txt = clean[0]["content"]
    assert "/workspace/input/train.csv" in txt
    assert "/workspace/data/x.csv" in txt
    assert "<LOCAL_PATH>" not in txt


def test_parse_trailing_extra_brace_and_bold_proof_heading() -> None:
    extra_brace = '{"steps":[{"name":"bash","arguments":{"cmd":"ls /workspace/input"}}],"done":"Inspected files."}}'
    rendered, meta = render_tool_call_bash_v1(extra_brace)
    assert rendered is not None and meta["valid_tool_calls"] == 1 and meta["has_done"] is True
    bold_proof = "Let p be prime.\n\n**Claim 1: n points.**\n" + ("x " * 80) + "\nHence the result holds."
    g = grade_fineenvs_output({"lane": "fineproofs_olympiad"}, bold_proof)
    assert g["all_pass"] is True and g["rubric_judge_verified"] is False


def test_deterministic_portsim_solver_beats_greedy_and_verifies() -> None:
    from prime_agent.portsim_solver import solve_portsim_deterministic

    p = _hf_dl("FineEnvs/PortSimEnv", "tasks/train.parquet")
    tb = pq.read_table(str(p))
    for row in tb.to_pylist()[:5]:
        task_obj = json.loads(str(row["task"]))
        res = solve_portsim_deterministic(task_obj)
        assert res["feasible"] is True, f"{row['task_id']} infeasible: {res.get('violations')}"
        assert res["cost"] < float(row["greedy_cost"]), f"{row['task_id']} cost={res['cost']} >= greedy={row['greedy_cost']}"


def test_mimo_labels_are_quarantined_and_require_strict_json_and_sandbox() -> None:
    extra_brace = '{"steps":[{"name":"bash","arguments":{"cmd":"ls /workspace/input"}}],"done":"Inspected files."}}'
    g = grade_fineenvs_output({"lane": "mimo_harbor_terminal_norm", "ref_files": []}, extra_brace)
    assert g["strict_json_parsed"] is False
    assert g["label_quarantined"] is True
    assert g["eligible_for_training"] is False
    assert g["execution_verified"] is False
    assert g["all_pass"] is False
    assert g["as_logged_contract_pass"] is True


def test_portsim_eval_fresh_freezes_sha_and_strips_reference_fields() -> None:
    import pathlib

    from prime_agent.portsim_eval_fresh import (
        FROZEN_SOLVER_V1_SHA256,
        _sanitize_public_task,
        _sha256_file,
    )

    solver_path = pathlib.Path(__file__).resolve().parents[1] / "prime_agent" / "portsim_solver.py"
    assert _sha256_file(solver_path) == FROZEN_SOLVER_V1_SHA256
    dirty = {
        "ships": [],
        "rules": {},
        "blocks": [],
        "first_section": 0,
        "last_section": 4,
        "reference": {"optimal_cost": 0},
        "optimal_plan": [],
        "greedy_cost": 99,
    }
    clean = _sanitize_public_task(dirty)
    assert "reference" not in clean and "optimal_plan" not in clean and "greedy_cost" not in clean
    assert set(clean.keys()) == {"ships", "rules", "blocks", "first_section", "last_section"}


def test_portsim_export_train_pins_and_eval_exclusion() -> None:
    import pathlib

    from prime_agent.portsim_export_train import (
        FROZEN_SOLVER_V1_SHA256,
        FROZEN_TRAIN_SOLVED_SHA256,
        TEACHER_CLASS,
    )

    assert TEACHER_CLASS == "STRONG_DETERMINISTIC_TEACHER_NOT_OPTIMAL_SOLVER"
    assert len(FROZEN_SOLVER_V1_SHA256) == 64 and len(FROZEN_TRAIN_SOLVED_SHA256) == 64
    rcpt = pathlib.Path(__file__).resolve().parents[1] / "runs" / "distillfall-fineenvs-v1" / "portsim_train_export_receipt.json"
    if rcpt.is_file():
        d = json.loads(rcpt.read_text(encoding="utf-8"))
        assert d["split"] == "train"
        assert d["eval_permanently_excluded"] is True
        assert d["is_optimal_solver"] is False
        assert d["disjointness_verified"]["task_id_overlap"] == 0
        assert d["disjointness_verified"]["quay_week_overlap"] == 0
        assert d["metrics"]["feasible"] == d["disjointness_verified"]["train_rows_exported"] == 1050
