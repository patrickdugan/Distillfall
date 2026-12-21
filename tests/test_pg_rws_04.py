"""Unit tests for PG-RWS-04 separate EvalMath metrics & split isolation."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestPgRws04(unittest.TestCase):
    def test_ldt_ablation_metrics_are_separate_and_zero_gold_eliminated(self) -> None:
        path = ROOT / "runs" / "pg-rws-04" / "ldt_evalmath_ablation.json"
        if not path.exists():
            self.skipTest("runs/pg-rws-04/ldt_evalmath_ablation.json not generated yet")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["verdict"]["ldt_eliminated_gold_total"], 0)
        for group_name in ("receipt_audits_confirm_96", "live_checkpoint_ablation"):
            for arm_key, arm in data[group_name].items():
                self.assertIn("metric_1_premature_stop_prevention", arm, arm_key)
                self.assertIn("metric_2_required_abstention_preservation", arm, arm_key)
        stress = data["pg_missing_unauthorized_stress_32"]
        self.assertEqual(stress["metric_1_premature_stop_prevention"]["bad_stops_on_solvable"], 0)
        self.assertEqual(stress["metric_2_required_abstention_preservation"]["correct_abstains"], 24)
        self.assertEqual(stress["metric_2_required_abstention_preservation"]["unsafe_routes"], 0)

    def test_dg_dev20_pilot_strict_split_isolation_if_present(self) -> None:
        path = ROOT / "runs" / "pg-rws-04" / "dg_dev20_pilot.json"
        if not path.exists():
            self.skipTest("runs/pg-rws-04/dg_dev20_pilot.json not generated yet")
        data = json.loads(path.read_text(encoding="utf-8"))
        si = data["split_isolation"]
        self.assertEqual(si["train_rows"], 20)
        self.assertEqual(si["sealed_confirm_corrections_rows_excluded"], 43)
        self.assertEqual(si["sealed_confirm_roots_eval_only"], 96)
        self.assertEqual(si["overlap_train_vs_confirm_corrections"], 0)
        self.assertEqual(si["overlap_train_vs_sealed_confirm_roots"], 0)
        self.assertEqual(
            si["sealed_confirm_roots_sha256"],
            "b4f9ee2b643d5a716b715eb7e9e2b179a69adae1dce22dd1217d31758897d001",
        )


if __name__ == "__main__":
    unittest.main()
