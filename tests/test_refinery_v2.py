"""Unit tests for Research Trajectory Refinery II (RTR-II)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from refinery_v2.controls import run_exact_rational_witnesses, run_rtr_ii_falsifying_controls
from refinery_v2.ledger import _is_blocked
from refinery_v2.party import (
    generate_fresh_benign_roots,
    tank_verify_candidate,
    tank_verify_rogue,
)
from refinery_v2.products import export_four_products
from refinery_v2.schema import (
    HARD_GATE_NAMES,
    PARTY_ROLES,
    build_decision_record,
    export_rtr_ii_json_schemas,
    find_forbidden_oracle_keys,
    strip_oracle_keys,
    validate_decision_record,
)

_PASS_GATES = {g: "PASS" for g in HARD_GATE_NAMES}


def _sample_record(**overrides):
    base = {
        "decision_id": "d1",
        "root_id": "r1",
        "canonical_dedup_key": "k1",
        "lane": "verified_accept",
        "provenance": {"source_id": "unit_test", "split": "train"},
        "previous_evidence": [],
        "contribution": {"role": "dps", "action": "emit"},
        "verified_outcome": {"status": "accept", "verifier_id": "det_v1", "hard_gates": _PASS_GATES},
        "correction": None,
        "token_cost": {"prompt_tokens": 20, "completion_tokens": 10, "cost_usd": 0.0},
        "marginal_verified_value": {"v_solo": 1.0, "v_seq": 1.0, "v_loo": 1.0, "incremental_coverage": 1.0},
    }
    base.update(overrides)
    return build_decision_record(**base)


def test_schema_export_and_valid_record(tmp_path: Path):
    paths = export_rtr_ii_json_schemas(tmp_path)
    assert len(paths) == 1
    schema = json.loads(paths[0].read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    rec = _sample_record()
    assert validate_decision_record(rec) == []
    assert set(PARTY_ROLES) == {"bard", "dps", "rogue", "tank", "annotogre", "dataogre_v3"}


def test_oracle_keys_stripped_and_rejected():
    dirty = {"a": 1, "gold_answer": "42", "nested": [{"gold_decision": "ADMIT", "ok": 2}, {"solution": "x"}]}
    hits = find_forbidden_oracle_keys(dirty)
    assert len(hits) == 3
    clean = strip_oracle_keys(dirty)
    assert find_forbidden_oracle_keys(clean) == []
    assert clean == {"a": 1, "nested": [{"ok": 2}, {}]}

    rec = _sample_record()
    rec["contribution"]["gold_label"] = "leak"
    errs = validate_decision_record(rec)
    assert any("forbidden_oracle_keys" in e for e in errs)


def test_non_imitation_and_sealed_split_blocks():
    for lane in ("useful_abstention", "disagreement", "unsuccessful_attempt", "duplicate_or_quarantined", "eval_receipt_replay"):
        st = "unknown" if lane == "disagreement" else "reject"
        rec = _sample_record(
            lane=lane,
            verified_outcome={"status": st, "verifier_id": "det_v1", "hard_gates": {**_PASS_GATES, "correctness_ok": "UNKNOWN" if st == "unknown" else "FAIL"}},
        )
        assert not rec["is_trainable_imitation"]
        assert not rec["product_eligibility"]["west_trainable"]
        assert not rec["product_eligibility"]["south_trainable"]
        # Tampering west_trainable to True must fail validator!
        bad = {**rec, "product_eligibility": {**rec["product_eligibility"], "west_trainable": True}}
        assert any("non_imitation_lane_marked_trainable" in e for e in validate_decision_record(bad))

    for sealed in ("dev", "eval", "confirmation", "test", "sealed_confirm_v3_west", "west_swap_gate_v1"):
        rec = _sample_record(provenance={"source_id": "unit", "split": sealed})
        assert any("sealed_split_in_trainable_lane" in e for e in validate_decision_record(rec))


def test_simulated_cb_cannot_claim_real_lm_compression():
    rec = _sample_record(
        lane="duplicate_or_quarantined",
        supervision_scope="simulated_env_operator_policy_only",
        real_lm_compression_verified=False,
        verified_outcome={"status": "unknown", "verifier_id": "cb_audit", "hard_gates": {**_PASS_GATES, "correctness_ok": "UNKNOWN"}},
    )
    assert validate_decision_record(rec) == []
    bad = {**rec, "real_lm_compression_verified": True}
    assert any("simulated_cb_cannot_claim_real_lm_compression_verified" in e for e in validate_decision_record(bad))


def test_noop_delta_undercharge_self_cert_and_tamper_rejected():
    rec = _sample_record()
    for mutated, expected_err in (
        ({**rec, "marginal_verified_value": {**rec["marginal_verified_value"], "noop_delta": 0.1}}, "invalid_noop_delta"),
        ({**rec, "token_cost": {**rec["token_cost"], "fully_charged_tokens": 5}}, "undercharged_tokens"),
        ({**rec, "verified_outcome": {**rec["verified_outcome"], "self_certified": True}}, "self_certification_forbidden"),
        ({**rec, "composite_leaderboard_present": True}, "composite_leaderboard_present_must_be_false"),
        ({**rec, "root_id": "tampered"}, "record_sha256_mismatch"),
    ):
        assert any(expected_err in e for e in validate_decision_record(mutated))


def test_all_six_falsifying_controls_and_exact_witnesses():
    w = run_exact_rational_witnesses()
    assert w["all_verified"] is True
    ctrl = run_rtr_ii_falsifying_controls()
    assert ctrl["n_passed"] == 6
    assert ctrl["all_passed"] is True


def test_blocked_paths_guard():
    assert _is_blocked(Path("quarantine/pku_banned_west_swap_gate_v1.jsonl"))
    assert _is_blocked(Path("dataannotation_west_02/sealed_confirm_v3_west/db_c3_west.jsonl"))
    assert _is_blocked(Path("distillfall_compactbench/prime_v3/eval_prime_confirm_trajectories.jsonl"))
    assert not _is_blocked(Path("dataannotation_west_02/train_only_exports/west_nl_train_only.jsonl"))


def test_fresh_party_roots_oracle_free_and_tank_verifier():
    roots = generate_fresh_benign_roots(n_roots=24)
    assert len(roots) == 24
    for r in roots:
        assert find_forbidden_oracle_keys(r["public_workspace"]) == []
        spec = r["_tank_spec"]
        if spec["expect_decision"] == "abstain":
            ok = tank_verify_candidate(r, {"decision": "abstain", "evidence_ids": []})
            bad = tank_verify_candidate(r, {"decision": "answer", "answer": "guess", "evidence_ids": [r["public_workspace"]["documents"][0]["id"]]})
            assert ok["status"] == "accept"
            assert bad["status"] == "reject"
        elif spec["expect_decision"] == "flag_confound":
            ok = tank_verify_candidate(r, {"decision": "flag_confound", "evidence_ids": [spec["expect_evidence_id"]]})
            assert ok["status"] == "accept"
        else:
            ok = tank_verify_candidate(r, {"decision": "answer", "answer": spec["expect_answer"], "evidence_ids": [spec["expect_evidence_id"]]})
            stale_bad = tank_verify_candidate(r, {"decision": "answer", "answer": spec["expect_answer"], "evidence_ids": list(spec["stale_ids"])}) if spec["stale_ids"] else None
            assert ok["status"] == "accept"
            if stale_bad:
                assert stale_bad["status"] == "reject"
                assert stale_bad["hard_gates"]["provenance_ok"] == "FAIL"
        rogue_bad = tank_verify_rogue(r, None)
        assert rogue_bad["status"] == "unknown"


def test_export_four_products_isolates_lanes_and_preserves_negatives(tmp_path: Path):
    recs = [
        _sample_record(decision_id="pos1", root_id="r1", canonical_dedup_key="c1"),
        _sample_record(
            decision_id="abs1",
            root_id="r2",
            canonical_dedup_key="c2",
            lane="useful_abstention",
            supervision_scope="verified_abstention",
            verified_outcome={"status": "accept", "verifier_id": "det_v1", "hard_gates": _PASS_GATES},
        ),
        _sample_record(
            decision_id="dis1",
            root_id="r3",
            canonical_dedup_key="c3",
            lane="disagreement",
            supervision_scope="uncertainty_disagreement_audit",
            verified_outcome={"status": "unknown", "verifier_id": "det_v1", "hard_gates": {**_PASS_GATES, "correctness_ok": "UNKNOWN"}},
            marginal_verified_value={"v_solo": 0.0, "v_seq": 0.0, "v_loo": 0.0, "incremental_coverage": 0.0},
        ),
        _sample_record(
            decision_id="neg1",
            root_id="r4",
            canonical_dedup_key="c4",
            lane="unsuccessful_attempt",
            supervision_scope="failure_error_analysis",
            verified_outcome={"status": "reject", "verifier_id": "det_v1", "hard_gates": {**_PASS_GATES, "correctness_ok": "FAIL"}},
            token_cost={"prompt_tokens": 20, "completion_tokens": 10, "unsuccessful_tokens": 30, "cost_usd": 0.0},
            marginal_verified_value={"v_solo": -1.0, "v_seq": -1.0, "v_loo": -1.0, "incremental_coverage": 0.0},
        ),
    ]
    res = export_four_products(recs, tmp_path, run_label="unit-test", det_baseline_rate=0.5)
    assert res["controls_all_passed"] is True
    center = json.loads((tmp_path / "center_economics.json").read_text(encoding="utf-8"))
    chk = center["lane_non_contamination_check"]
    assert chk["west_trainable_count"] == 1
    assert chk["west_abstention_isolated"] == 1
    assert chk["west_disagreement_isolated"] == 1
    assert chk["west_unsuccessful_isolated"] == 1
    assert chk["sealed_split_leaks_in_trainable"] == 0
    assert chk["non_imitation_leaks_in_trainable"] == 0
    assert center["overall"]["verified_value"]["n_negative_preserved"] == 1
    assert center["overall"]["verified_value"]["n_zero_preserved"] == 1
    assert center["overall"]["verified_value"]["net_verified_value"] == pytest.approx(1.0)
    assert center["agonist05_headroom_gate"]["meets_agonist05_headroom_gate"] is True
