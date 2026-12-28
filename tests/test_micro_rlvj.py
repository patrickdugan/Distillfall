from __future__ import annotations

import json

import pytest

from eval_suite.dev_fixtures import build_dev_fixtures
from eval_suite.runner import run_suite
from eval_suite.scoreboard import (
    append_receipt,
    load_history,
    render_scoreboard_html,
    render_scoreboard_md,
)
from micro_rlvj import TIER_CONFLICT, TIER_DUAL, TIER_EXECUTABLE, TIER_JUDGE_ONLY
from micro_rlvj.orchestrator import build_three_plane_plan, run_calibration_audit
from micro_rlvj.pair_builder import build_dpo_pairs_from_group
from micro_rlvj.ruler_judge import judge_group
from micro_rlvj.schema import (
    CandidateRollout,
    JudgedCandidate,
    RolloutGroup,
    check_grpo_readiness,
    classify_evidence_tier,
)


def test_scoreboard_append_idempotent_delta_and_airgap(tmp_path) -> None:
    hist = tmp_path / "hist.jsonl"
    rec_n = run_suite(tier="dev", backend="noop_check", cache_db=tmp_path / "c.sqlite")
    rec_o = run_suite(tier="dev", backend="oracle_check", cache_db=tmp_path / "c.sqlite")

    r1 = append_receipt(hist, rec_n, label="ctrl_v0", lineage="ctrl")
    r1_dup = append_receipt(hist, rec_n, label="ctrl_v0", lineage="ctrl")
    assert r1_dup["entry_sha256"] == r1["entry_sha256"]
    r2 = append_receipt(hist, rec_o, label="ctrl_v1", lineage="ctrl")
    assert r2["delta_overall_pp"] == 100.0
    assert r2["delta_basic_AF_pp"] == 100.0
    rows = load_history(hist)
    assert len(rows) == 2
    md = render_scoreboard_md(rows)
    html = render_scoreboard_html(rows)
    assert "ctrl_v1" in md and "+100.0 pp" in md
    assert "http://" not in html and "https://" not in html

    # Reject tampered receipt
    bad = dict(rec_o)
    bad["cost_usd"] = 123.0
    with pytest.raises(ValueError, match="receipt_sha256"):
        append_receipt(hist, bad, label="bad", lineage="ctrl")


def test_grpo_readiness_gate_fails_closed() -> None:
    g_blocked = check_grpo_readiness(
        rollout_policy_sha="abc",
        trainer_policy_sha="abc",
        all_candidates_have_logprobs=False,
        tokenizer_eos_match=True,
        max_abs_logprob_diff=None,
    )
    assert g_blocked.unlocked_mode == "dpo_from_judged_prefs_only"
    assert "sampled_token_logprobs_missing" in g_blocked.block_reasons
    assert "logprob_kl_sanity_unqualified" in g_blocked.block_reasons

    g_ok = check_grpo_readiness(
        rollout_policy_sha="abc",
        trainer_policy_sha="abc",
        all_candidates_have_logprobs=True,
        tokenizer_eos_match=True,
        max_abs_logprob_diff=0.02,
    )
    assert g_ok.unlocked_mode == "grpo_qualified"
    assert g_ok.block_reasons == []


def test_conflict_quarantine_and_length_ratio_bias() -> None:
    assert classify_evidence_tier(verifier_pass=False, judge_score=0.95, swap_consistent=True) == (TIER_CONFLICT, "judge_false_accept_vs_verifier")
    assert classify_evidence_tier(verifier_pass=True, judge_score=0.10, swap_consistent=True) == (TIER_CONFLICT, "judge_false_reject_vs_verifier")
    assert classify_evidence_tier(verifier_pass=True, judge_score=0.90, swap_consistent=False) == (TIER_CONFLICT, "judge_swap_order_disagreement")
    assert classify_evidence_tier(verifier_pass=True, judge_score=0.90, swap_consistent=True) == (TIER_DUAL, None)
    assert classify_evidence_tier(verifier_pass=True, judge_score=None, swap_consistent=None) == (TIER_EXECUTABLE, None)
    assert classify_evidence_tier(verifier_pass=None, judge_score=0.80, swap_consistent=True) == (TIER_JUDGE_ONLY, None)

    grp = RolloutGroup(
        root_id="r1",
        pillar="E",
        benchmark_id="acc",
        system="sys",
        user="usr",
        candidates=[
            CandidateRollout("c1", '{"ok":true}', 4, "sha"),
            CandidateRollout("c2", '{"ok":false}' + " x" * 80, 40, "sha"),
        ],
    )
    j_len_bad = [
        JudgedCandidate("c1", '{"ok":true}', 4, True, "ok", 0.9, 0.9, 0.9, True, TIER_DUAL),
        JudgedCandidate("c2", '{"ok":false}' + " x" * 80, 40, False, "wrong", 0.1, 0.1, 0.1, True, TIER_DUAL),
    ]
    adm, qua = build_dpo_pairs_from_group(grp, j_len_bad, judge_model_id="j")
    assert adm == []
    assert len(qua) == 1 and qua[0]["quarantine_reason"].startswith("length_ratio_bias:")

    j_ok = [
        JudgedCandidate("c1", '{"status":"balanced","val":10}', 8, True, "ok", 0.95, 0.95, 0.95, True, TIER_DUAL),
        JudgedCandidate("c2", '{"status":"balanced","val":99}', 8, False, "wrong", 0.05, 0.05, 0.05, True, TIER_DUAL),
    ]
    adm2, qua2 = build_dpo_pairs_from_group(grp, j_ok, judge_model_id="j")
    assert len(adm2) == 1 and qua2 == []
    assert adm2[0]["preference_basis"] == "executable_verifier_exact"
    assert adm2[0]["judge_only"] is False


def test_mocked_ruler_judge_detects_swap_bias_and_plan_uses_vramorama(tmp_path) -> None:
    class _FakePrime:
        def __init__(self) -> None:
            self.n = 0

        def chat(self, msgs, **_kw):
            self.n += 1
            # Return flipped high score for C1 in BOTH orders -> position bias!
            body = json.dumps({"scores": {"C1": 0.95, "C2": 0.05}})
            return {"choices": [{"message": {"content": body}}], "usage": {"prompt_tokens": 50, "completion_tokens": 12}}

    it = build_dev_fixtures()[0]
    grp = RolloutGroup(
        root_id=it["id"],
        pillar=it["pillar"],
        benchmark_id=it["benchmark_id"],
        system=it["system"],
        user=it["user"],
        verifier_spec=it["verifier"],
        candidates=[
            CandidateRollout("a", it["oracle_output"], 10, "p1"),
            CandidateRollout("b", it["noop_output"], 10, "p1"),
        ],
    )
    judged, meta = judge_group(grp, judge_backend="prime_intellect4_free", prime_client=_FakePrime())
    assert meta["judge_calls"] == 2
    assert all(j.evidence_tier == TIER_CONFLICT for j in judged)
    assert all(j.conflict_reason == "judge_swap_order_disagreement" for j in judged)

    plan = build_three_plane_plan()
    assert "vramorama run" in plan["planes"]["trainer_plane"]["command_template"]
    assert "npu_deli.openai_server" in plan["planes"]["rollout_plane"]["command_template"]
    assert plan["grpo_readiness_gate"]["unlocked_mode"] == "dpo_from_judged_prefs_only"
    assert plan["planes"]["trainer_plane"]["auto_launched"] is False

    # Deterministic offline calibration audit
    rec = run_calibration_audit(out_dir=tmp_path / "cal", judge_backend="deterministic_only", max_groups=4)
    assert rec["grpo_unlocked_mode"] == "dpo_from_judged_prefs_only"
    assert rec["cost_usd"] == 0.0
    assert rec["gpu_seconds_used"] == 0.0
