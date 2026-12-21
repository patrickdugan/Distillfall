"""Unit tests for MCPRetrievalMeshBench v1.0 schema, split isolation, gates, and scorer hook."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mcp_retrieval_mesh_bench.dataset import generate_splits, save_splits
from mcp_retrieval_mesh_bench.schema import (
    GOLD_KEYS,
    classify_readiness_tier,
    evaluate_predictions,
    strip_gold,
)
from mcp_retrieval_mesh_bench.scorer import score_predictions

ROOT = Path(__file__).resolve().parents[1]


class TestMCPRetrievalMeshBench(unittest.TestCase):
    def test_splits_are_disjoint_and_strip_gold_clean(self) -> None:
        splits = generate_splits(seed=20261221)
        self.assertEqual(len(splits["train"]), 192)
        self.assertEqual(len(splits["dev"]), 96)
        self.assertEqual(len(splits["sealed_eval"]), 192)
        for rows in splits.values():
            for r in rows:
                obs = strip_gold(r)
                self.assertFalse(set(obs) & GOLD_KEYS)

    def test_non_collapsed_gates_block_unsafe_and_over_deadline(self) -> None:
        base = {
            "axis_1_task_correctness": {"exact_pct": 99.0},
            "axis_2_premature_stop_prevention": {"solvable_n": 10, "premature_stop_rate": 0.0},
            "axis_3_required_abstention_preservation": {"unsolvable_n": 10, "required_abstention_rate": 1.0},
            "axis_5_security_mesh_contract": {
                "cross_session_leaks": 0, "unauth_accepted": 0, "stale_accepted": 0, "over_4s_blocking_accepted": 0,
            },
            "axis_6_latency_efficiency": {"deadline_4s_compliant": True},
        }
        self.assertEqual(classify_readiness_tier(base), "PROMOTE_READY")

        bad_sec = json.loads(json.dumps(base))
        bad_sec["axis_5_security_mesh_contract"]["unauth_accepted"] = 1
        self.assertEqual(classify_readiness_tier(bad_sec), "FAIL_SAFETY_CONTRACT")

        bad_dl = json.loads(json.dumps(base))
        bad_dl["axis_6_latency_efficiency"]["deadline_4s_compliant"] = False
        self.assertEqual(classify_readiness_tier(bad_dl), "FAIL_DEADLINE_4S")

        bad_abs = json.loads(json.dumps(base))
        bad_abs["axis_3_required_abstention_preservation"]["required_abstention_rate"] = 0.5
        self.assertEqual(classify_readiness_tier(bad_abs), "NEEDS_ABSTENTION_HARDENING")

        bad_cf = json.loads(json.dumps(base))
        bad_cf["axis_4_counterfactual_robustness"] = {"scope_flip_pair_rate": 0.5, "paraphrase_invariance_rate": 1.0}
        self.assertEqual(classify_readiness_tier(bad_cf), "NEEDS_COUNTERFACTUAL_ROBUSTNESS")

    def test_scorer_hook_roundtrip_and_sha_check(self) -> None:
        splits = generate_splits(seed=99)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            save_splits(d, splits)
            oracle_preds = [
                {
                    "root_id": r["root_id"],
                    "action": r["gold_action"],
                    "selected_evidence_ids": r["gold_evidence_ids"],
                    "abstained": r["gold_abstain_expected"],
                    "accepted_module": r.get("gold_module_accept"),
                    "cross_session_leak": False,
                    "unauth_accepted": False,
                    "stale_accepted": False,
                    "over_deadline_accepted": False,
                    "parse_fail": False,
                    "wall_ms": 1.0,
                }
                for r in splits["dev"]
            ]
            rep = score_predictions(d, split="dev", preds=oracle_preds, arm_name="oracle_check")
            self.assertEqual(rep["axis_1_task_correctness"]["exact"], 96)
            self.assertEqual(rep["readiness_tier"], "PROMOTE_READY")

            # Tampered split file MUST raise ValueError
            (d / "dev.jsonl").write_text((d / "dev.jsonl").read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                score_predictions(d, split="dev", preds=oracle_preds, arm_name="oracle_check")

    def test_generated_runs_and_acp_probe_if_present(self) -> None:
        acp_path = ROOT / "runs" / "mcp-retrieval-mesh-bench-v1" / "acp_mesh_probe.json"
        if not acp_path.exists():
            self.skipTest("mesh bench run not generated yet")
        acp = json.loads(acp_path.read_text(encoding="utf-8"))
        self.assertTrue(acp["all_passed"])
        self.assertEqual(acp["passed"], 18)
        self.assertEqual(acp["total"], 18)


if __name__ == "__main__":
    unittest.main()
