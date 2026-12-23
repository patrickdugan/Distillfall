"""Offline deterministic tests for the Distillfall trajectory compiler and 8K packer."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from posttrain.cli import main as cli_main
from posttrain.repair_queue import SplitGuard
from posttrain.rlvr import assert_on_policy_rlvr_group
from posttrain.trajectory_compiler import (
    FamilyCoveragePolicy,
    assert_no_root_split_leakage,
    assign_root_split,
    compile_distillfall_repair_record,
    compile_generic_trajectory_row,
    compile_openresearcher_row,
    compile_openresearcher_sample_receipt,
    pack_decision_units,
)


def _make_or_row(qid: int, question: str = "Which port did the vessel leave in 1912?", obs_len: int = 800) -> dict:
    return {
        "qid": qid,
        "question": question,
        "answer": "Southampton",
        "status": "success",
        "error": None,
        "attempts": 1,
        "latency_s": 42.0,
        "messages": [
            {"role": "system", "channel": None, "recipient": None, "content": "sys"},
            {"role": "developer", "channel": None, "recipient": None, "content": "dev"},
            {"role": "user", "channel": None, "recipient": None, "content": question},
            {"role": "assistant", "channel": "analysis", "recipient": None, "content": "Search shipping logs."},
            {"role": "assistant", "channel": "analysis", "recipient": "browser.search", "content_type": "code", "content": '{"query": "vessel 1912 departure"}'},
            {"role": "tool", "channel": "analysis", "recipient": "assistant", "name": "browser.search", "content": "R" * obs_len},
            {"role": "assistant", "channel": "analysis", "recipient": None, "content": "Open manifest."},
            {"role": "assistant", "channel": "analysis", "recipient": "browser.open", "content_type": "code", "content": '{"id": 0}'},
            {"role": "tool", "channel": "analysis", "recipient": "assistant", "name": "browser.open", "content": "Southampton " + ("M" * obs_len)},
            {"role": "assistant", "channel": "analysis", "recipient": None, "content": "Found port."},
            {"role": "assistant", "channel": "final", "recipient": None, "content": "Southampton"},
        ],
    }


class TrajectoryCompilerTests(unittest.TestCase):
    def test_openresearcher_splits_into_units_and_separates_self_report_from_verifier(self) -> None:
        row = _make_or_row(qid=11, obs_len=40000)  # Large obs forces bounded evidence window, still fits 8K pack
        units_strict, st_strict = compile_openresearcher_row(row, config_name="seed_42", require_independent_verifier=True)
        self.assertEqual(units_strict, [])
        self.assertEqual(st_strict["candidate_decisions"], 3)
        self.assertEqual(st_strict["skipped_reasons"]["not_independently_verified"], 3)

        units_ver, st_ver = compile_openresearcher_row(
            row,
            config_name="seed_42",
            max_pack_tokens=8192,
            verifier=lambda ctx: (True, f"oracle_ok:{ctx['decision_index']}"),
        )
        self.assertEqual(len(units_ver), 3)
        self.assertEqual(st_ver["emitted_units"], 3)
        self.assertEqual([u.family for u in units_ver], ["deep_research_browser", "deep_research_browser", "deep_research_final"])
        for u in units_ver:
            self.assertEqual(u.root_id, "openresearcher:qid:11")
            self.assertEqual(u.verification_status, "independently_verified")
            self.assertFalse(u.is_on_policy_rlvr)
            self.assertFalse(u.has_teacher_logits)
            self.assertFalse(u.has_activation_traces)
            self.assertLessEqual(u.estimated_total_tokens, 8192)
        self.assertTrue(units_ver[1].evidence_truncated)
        self.assertTrue(units_ver[1].evidence_ids)

        # Quarantined local-file row produces zero units
        bad_row = _make_or_row(qid=0, question="Read /home/sample_user/mirage/data/wikitables/tables/a.xlsx")
        bad_units, bad_st = compile_openresearcher_row(bad_row, config_name="seed_42", require_independent_verifier=False)
        self.assertEqual(bad_units, [])
        self.assertEqual(bad_st["audit_disposition"], "quarantine")

    def test_variants_of_same_root_stay_in_same_split_and_leakage_raises(self) -> None:
        u42, _ = compile_openresearcher_row(_make_or_row(qid=5, obs_len=200), config_name="seed_42", verifier=lambda _: (True, "ok"))
        u43, _ = compile_openresearcher_row(_make_or_row(qid=5, obs_len=200), config_name="seed_43", verifier=lambda _: (True, "ok"))
        self.assertEqual({u.split for u in u42}, {u.split for u in u43})
        assert_no_root_split_leakage(u42 + u43)

        # Manually corrupt split on variant to confirm leakage guard fails closed
        corrupted = u42 + [type(u43[0])(**{**u43[0].to_dict(), "split": "dev" if u42[0].split == "train" else "train"})]
        with self.assertRaises(ValueError):
            assert_no_root_split_leakage(corrupted)

    def test_repair_and_abstention_units_stay_blocked_from_rlvr(self) -> None:
        rep_unit, err = compile_distillfall_repair_record({
            "root_id": "pgrws_01",
            "repair_id": "rep_1",
            "failure_id": "fail_1",
            "family": "compaction_routing",
            "compacted_state": "Goal: verify schema",
            "evidence_ids": ["ev_a", "ev_b"],
            "repaired_action": {"action": "route", "target": "worker_a"},
            "rationale": "Grounded by ev_a.",
            "verifier_passed": True,
            "verifier_receipt_id": "vr_1",
        })
        self.assertIsNone(err)
        assert rep_unit is not None
        self.assertEqual(rep_unit.outcome, "repair")
        self.assertFalse(rep_unit.is_on_policy_rlvr)
        with self.assertRaises(ValueError):
            assert_on_policy_rlvr_group([rep_unit.to_dict()])

        abs_unit, _ = compile_distillfall_repair_record({
            "root_id": "pgrws_02",
            "repair_id": "rep_2",
            "compacted_state": "Goal: missing authorized citation",
            "evidence_ids": [],
            "repaired_action": {"action": "abstain", "reason": "no_authorized_evidence"},
            "verifier_passed": True,
        })
        assert abs_unit is not None
        self.assertEqual(abs_unit.outcome, "abstention")

    def test_generic_adapters_enforce_license_stub_and_eval_gates(self) -> None:
        # AgentInstruct blocked without license override
        ai_units, ai_st = compile_generic_trajectory_row(
            {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]},
            source_dataset="agentinstruct",
            family="agent_react",
            root_id="ai_1",
            verifier=lambda _: (True, "ok"),
        )
        self.assertEqual(ai_units, [])
        self.assertTrue(any("rights_review_required" in k for k in ai_st["skipped_reasons"]))

        # Nemotron empty-input stub dropped
        nem_units, nem_st = compile_generic_trajectory_row(
            {"category": "chat", "messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": "hi"}]},
            source_dataset="nemotron_post_training_v1",
            family="chat",
            root_id="nem_1",
            verifier=lambda _: (True, "ok"),
        )
        self.assertEqual(nem_units, [])
        self.assertTrue(any("empty_user_content_stub" in k for k in nem_st["skipped_reasons"]))

        # Eval task blocked
        ev_units, ev_st = compile_generic_trajectory_row(
            {"task": "alfworld", "messages": [{"role": "user", "content": "go"}, {"role": "assistant", "content": "walk"}]},
            source_dataset="toolace",
            family="tool_calling",
            root_id="ta_1",
            verifier=lambda _: (True, "ok"),
        )
        self.assertEqual(ev_units, [])
        self.assertIn("blocked_eval_task:alfworld", ev_st["skipped_reasons"])

    def test_anti_repetition_and_coverage_gates_and_8k_packing(self) -> None:
        # Build 30 repeated seed variants of a SINGLE root — compiler MUST cap, NOT manufacture coverage!
        units = []
        for s in range(30):
            u, _ = compile_openresearcher_row(
                _make_or_row(qid=99, obs_len=200),
                config_name=f"seed_{s}",
                verifier=lambda _: (True, "ok"),
            )
            units.extend(u)
        pol = FamilyCoveragePolicy(
            min_unique_roots=5,
            min_supervised_tokens=10,
            max_root_repetition=2,
            max_variants_per_root=2,
            min_repair_share=0.2,
        )
        packed = pack_decision_units(
            units,
            max_pack_tokens=8192,
            default_policy=pol,
            downstream_gains_by_family={"deep_research_browser": {"delta_pp": 4.2, "eval_suite": "acbench"}},
        )
        self.assertTrue(packed["root_split_verified"])
        self.assertFalse(packed["all_coverage_gates_passed"])
        self.assertGreater(packed["skipped_counts"].get("variant_cap_exceeded", 0), 0)
        fam_tel = packed["family_telemetry"]["deep_research_browser"]
        self.assertEqual(fam_tel["unique_roots"], 1)
        self.assertLessEqual(fam_tel["max_root_repetition"], 2)
        self.assertLessEqual(fam_tel["max_variants_per_root"], 2)
        self.assertEqual(fam_tel["downstream_gains"]["delta_pp"], 4.2)
        self.assertTrue(any("insufficient_unique_roots" in r for r in packed["coverage_gates"]["deep_research_browser"]["reasons"]))
        self.assertTrue(any("low_repair_share" in r for r in packed["coverage_gates"]["deep_research_browser"]["reasons"]))

        # Verify SplitGuard keeps protected roots out of train packs
        guard = SplitGuard(blocked_root_ids={"openresearcher:qid:99"})
        guarded = pack_decision_units(
            units,
            max_pack_tokens=8192,
            default_policy=FamilyCoveragePolicy(min_unique_roots=1),
            split_guard=guard,
        )
        if assign_root_split("openresearcher:qid:99") == "train":
            self.assertEqual(guarded["packed_units"], 0)
            self.assertGreater(sum(v for k, v in guarded["skipped_counts"].items() if k.startswith("split_guard:")), 0)

    def test_sample_receipt_and_cli_command(self) -> None:
        sample = {"rows": [{"row": _make_or_row(qid=1, obs_len=1500)}, {"row": _make_or_row(qid=2, obs_len=1500)}]}
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "sample.json"
            out_dir = Path(td) / "out"
            sp.write_text(json.dumps(sample), encoding="utf-8")
            rec = compile_openresearcher_sample_receipt(sp, config_name="seed_42", min_unique_roots=10)
            self.assertEqual(rec["raw_candidate_decisions"], 6)
            self.assertEqual(rec["compiled_structural_units"], 6)
            self.assertEqual(rec["strict_independently_verified_units"], 0)
            self.assertFalse(rec["structural_pack_summary"]["all_coverage_gates_passed"])
            self.assertEqual(cli_main(["compile-trajectories", "--sample-json", str(sp), "--out", str(out_dir)]), 0)
            self.assertTrue((out_dir / "trajectory_compile_receipt.json").is_file())


if __name__ == "__main__":
    unittest.main()
