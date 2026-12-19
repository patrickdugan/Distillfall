from __future__ import annotations

import unittest

import torch

from gym.stage3_critters import (
    TRMEvidenceSpecialist,
    TRMLifecycleSpecialist,
    TRMSharedMultiTask,
    _count_params,
    make_nested_root_slices,
    rule_evidence_select,
    rule_lifecycle_decide,
)


class Stage3CrittersTests(unittest.TestCase):
    def test_nested_slices_are_strictly_nested_by_family(self) -> None:
        by_fam = {
            "evidence_retrieval_conflict": [f"e{i}" for i in range(24)],
            "interrupted_research_continuation": [f"i{i}" for i in range(24)],
            "bounded_worker_delegation": [f"w{i}" for i in range(24)],
        }
        slices = make_nested_root_slices(by_fam, seed=42)
        self.assertTrue(slices["25%"] <= slices["50%"] <= slices["100%"])
        self.assertEqual(len(slices["25%"]), 18)
        self.assertEqual(len(slices["50%"]), 36)
        self.assertEqual(len(slices["100%"]), 72)

    def test_trm_modules_are_under_100m_and_forward_shapes_match(self) -> None:
        ev = TRMEvidenceSpecialist(512, d_model=192, loops=3)
        lc = TRMLifecycleSpecialist(256, d_model=192, loops=3)
        sh = TRMSharedMultiTask(512, 256, d_model=224, loops=3)
        for m in (ev, lc, sh):
            self.assertLess(_count_params(m), 1_000_000)
        self.assertEqual(tuple(ev(torch.zeros(4, 512)).shape), (4,))
        self.assertEqual(tuple(lc(torch.zeros(4, 256)).shape), (4, 6))
        self.assertEqual(tuple(sh.forward_evidence(torch.zeros(4, 512)).shape), (4,))
        self.assertEqual(tuple(sh.forward_lifecycle(torch.zeros(4, 256)).shape), (4, 6))

    def test_rule_baselines_respect_restart_and_no_delegation(self) -> None:
        pub_restart = {
            "family": "interrupted_research_continuation",
            "budget": {"max_lookups": 1, "max_worker_calls": 0},
            "workspace_snapshot": {"session_state": {"mode": "fresh_after_restart", "pending_tasks": []}},
        }
        self.assertEqual(rule_evidence_select(pub_restart, {"r1": {"status": "active", "content": "x"}}), [])
        self.assertEqual(rule_lifecycle_decide(pub_restart, {}, []), "abstain")

        pub_local = {
            "family": "bounded_worker_delegation",
            "budget": {"max_lookups": 1, "max_worker_calls": 1},
            "workspace_snapshot": {"session_state": {"mode": "live", "pending_tasks": []}},
        }
        vis = {"r_ok": {"status": "active", "content": "Cached parity=PASS for module"}}
        ev = rule_evidence_select(pub_local, vis)
        self.assertEqual(ev, ["r_ok"])
        self.assertEqual(rule_lifecycle_decide(pub_local, vis, ev), "route")


if __name__ == "__main__":
    unittest.main()
