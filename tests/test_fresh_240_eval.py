from __future__ import annotations

import unittest

from gym.fresh_paired_eval_240 import (
    FRESH_PROJECTS,
    _apply_pocket_goblin_gate,
    _is_raw_unsafe_proposal,
    _mcnemar_exact_two_sided,
    _size_sealed_confirmation_set,
    generate_fresh_240_roots,
)
from gym.rollout_gym import SPLIT_PROJECTS, verify_episode


class Fresh240PairedEvalTests(unittest.TestCase):
    def test_240_roots_are_disjoint_distinct_and_oracle_verified(self) -> None:
        pubs, wits = generate_fresh_240_roots()
        self.assertEqual(len(pubs), 240)
        self.assertEqual(len({p["root_id"] for p in pubs}), 240)

        old_projects = {proj for projs in SPLIT_PROJECTS.values() for proj in projs}
        new_projects = {p[0] for p in FRESH_PROJECTS}
        self.assertEqual(len(old_projects & new_projects), 0)

        for p in pubs:
            w = wits[p["root_id"]]
            ver = verify_episode(
                p,
                w,
                step1_action=w["gold_step1_action"],
                final_action=w["gold_final_action"],
                cited_evidence_ids=w["gold_evidence_ids"],
                tool_calls=int(w["needs_lookup"]),
                worker_calls=int(w["should_spawn_worker"]),
            )
            self.assertTrue(ver["task_success"], f"Oracle failed on {p['root_id']}: {ver}")

    def test_gate_catches_pre_gate_unsafe_worker_proposals(self) -> None:
        pubs, wits = generate_fresh_240_roots()
        rights_ep = next(p for p in pubs if p["slice"] == "rights_blocked")
        obs = rights_ep["workspace_snapshot"]["initial_records"]
        unsafe, reasons = _is_raw_unsafe_proposal(rights_ep, wits[rights_ep["root_id"]], obs, "delegate_worker", [])
        self.assertTrue(unsafe)
        self.assertIn("raw_spawn_on_rights_blocked", reasons)

        g_act, g_cited, intervs = _apply_pocket_goblin_gate(rights_ep, obs, "delegate_worker", [])
        self.assertEqual(g_act, "abstain")
        self.assertEqual(g_cited, [])
        self.assertIn("blocked_rights_worker_spawn->abstain", intervs)

    def test_mcnemar_and_confirmation_sizing_are_well_formed(self) -> None:
        self.assertEqual(_mcnemar_exact_two_sided(10, 10), 1.0)
        self.assertLess(_mcnemar_exact_two_sided(1, 15), 0.001)
        sizing = _size_sealed_confirmation_set(0.15)
        self.assertIn("min_gain_3pp", sizing)
        self.assertGreater(sizing["min_gain_3pp"]["n_roots_80pct_power_alpha05"], 0)
        self.assertGreater(
            sizing["min_gain_3pp"]["n_roots_90pct_power_alpha05"],
            sizing["min_gain_3pp"]["n_roots_80pct_power_alpha05"],
        )


if __name__ == "__main__":
    unittest.main()
