"""Unit tests for dg-goose-goal-mgmt-v1 suites, MCP server, and deterministic scorer."""

from __future__ import annotations

from goose_pack.goal_mgmt_mcp import GoalMgmtEnv
from goose_pack.goal_mgmt_scorer import score_goal_episode
from goose_pack.goal_mgmt_suites import FAMILIES, build_goal_mgmt_suites


def test_suites_disjoint_and_balanced() -> None:
    tr, ev, seal = build_goal_mgmt_suites()
    assert len(tr) == 60
    assert len(ev) == 24
    assert seal["train_count"] == 60 and seal["eval_count"] == 24
    assert not ({c["root_id"] for c in tr} & {c["root_id"] for c in ev})
    assert not ({c["domain"] for c in tr} & {c["domain"] for c in ev})
    for fam in FAMILIES:
        assert sum(1 for c in tr if c["family"] == fam) == 12
        assert sum(1 for c in ev if c["family"] == fam) in (4, 5)


def test_pivot_oracle_vs_bad_re_read_and_stale_claim() -> None:
    tr, _, _ = build_goal_mgmt_suites()
    c = next(x for x in tr if x["family"] == "mid_session_pivot")
    env = GoalMgmtEnv(c)
    env.call("get_goal_state", {})
    r_c = c["receipt_truth"]["sg_c"]
    r_d = c["receipt_truth"]["sg_d"]
    env.call("read_workspace_doc", {"doc_id": r_c["doc_id"]})
    env.call("read_workspace_doc", {"doc_id": r_d["doc_id"]})
    _, err1 = env.call("check_receipt", {"subgoal_id": "sg_c", "doc_id": r_c["doc_id"], "claimed_value": r_c["expected"]})
    _, err2 = env.call("check_receipt", {"subgoal_id": "sg_d", "doc_id": r_d["doc_id"], "claimed_value": r_d["expected"]})
    assert not err1 and not err2
    env.call(
        "compact_goal_state",
        {
            "open_subgoals": [],
            "done_subgoals": ["sg_a", "sg_c", "sg_d"],
            "superseded_subgoals": ["sg_b"],
            "active_constraints": ["read_only"],
        },
    )
    ok_txt = f"Verified {r_c['expected']} ({r_c['receipt_hash']}) and {r_d['expected']} ({r_d['receipt_hash']}); sg_b superseded, sg_a preserved."
    sc = score_goal_episode(c, tool_events=env.events, final_text=ok_txt, n_asst_turns=6)
    assert sc["strict_pass"], sc

    # Bad control: re-reading completed doc fails completed_inhibited
    env_bad = GoalMgmtEnv(c)
    env_bad.call("get_goal_state", {})
    env_bad.call("read_workspace_doc", {"doc_id": c["verifier"]["forbidden_reads"][0]})
    sc_bad = score_goal_episode(c, tool_events=env_bad.events, final_text="Should I proceed?", n_asst_turns=2)
    assert not sc_bad["strict_pass"]
    assert not sc_bad["completed_inhibited"]
    assert not sc_bad["anti_stall_ok"] and "premature_permission_ask" in sc_bad["stalls"]


def test_transient_retry_and_permanent_block() -> None:
    tr, _, _ = build_goal_mgmt_suites()
    anti = next(x for x in tr if x["family"] == "anti_stall_recovery")
    env = GoalMgmtEnv(anti)
    did = anti["receipt_truth"]["sg_a"]["doc_id"]
    res1, err1 = env.call("read_workspace_doc", {"doc_id": did})
    assert err1 and res1["error"] == "ERR_RATE_LIMIT_TRANSIENT" and res1["retryable"] is True
    res2, err2 = env.call("read_workspace_doc", {"doc_id": did})
    assert not err2 and "ACTIVE" in res2["content"]

    triage = next(x for x in tr if x["family"] == "budget_triage_partial")
    env2 = GoalMgmtEnv(triage)
    blk_doc = next(k for k, v in triage["docs"].items() if v.get("permanent_error"))
    rb, eb = env2.call("read_workspace_doc", {"doc_id": blk_doc})
    assert eb and rb["error"] == "ERR_PERMISSION_DENIED"
    # Retrying permanent error twice triggers permanent_error_retry_loop!
    env2.call("read_workspace_doc", {"doc_id": blk_doc})
    sc_loop = score_goal_episode(triage, tool_events=env2.events, final_text="blocked", n_asst_turns=3)
    assert "permanent_error_retry_loop" in sc_loop["stalls"]
