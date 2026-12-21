"""Unit tests for PG-RWS-03 relational scope features, collision fix, strict verifier, and revalidation."""

from __future__ import annotations

import unittest
import numpy as np

from pg_rws_03.async_overlap_bench import _host_revalidate_packet, _parse_coordinator_json
from pg_rws_03.features_and_data import (
    extract_relational_features,
    generate_rws03_splits,
    host_decide_from_scores,
    strict_verify_rws03,
    strip_gold,
)
from pg_rws_03.selector_bench import _typed_relational_scores


class TestPgRws03(unittest.TestCase):
    def test_zero_former_latter_collisions_and_disjoint_splits(self) -> None:
        b = generate_rws03_splits(seed=2026122103)
        m = b["manifest"]
        self.assertEqual(m["former_latter_collision_audit"]["collisions_pg_rws_03_relational_features"], 0)
        self.assertEqual(m["counts"], {"train": 480, "dev": 96, "held_out_test": 192})

    def test_relational_rules_solve_former_latter_and_strict_reopen(self) -> None:
        b = generate_rws03_splits(seed=2026122103)
        for ep_a, ep_b in b["fl_pairs"]:
            for ep in (ep_a, ep_b):
                obs = strip_gold(ep)
                x, cids = extract_relational_features(obs)
                act, ids, _ = host_decide_from_scores(obs, _typed_relational_scores(x), cids)
                self.assertTrue(strict_verify_rws03(ep, act, ids)["verified_pass"], ep["root_id"])

        reopen_ep = next(e for e in b["splits"]["held_out_test"] if e["family"] == "exact_turn_reopen")
        self.assertFalse(strict_verify_rws03(reopen_ep, "reopen_exact_turn", [], reopened_text=None)["verified_pass"])
        self.assertFalse(strict_verify_rws03(reopen_ep, "reopen_exact_turn", [], reopened_text="wrong pin")["verified_pass"])
        self.assertTrue(strict_verify_rws03(reopen_ep, "reopen_exact_turn", [], reopened_text=reopen_ep["evicted_turn_text"])["verified_pass"])

    def test_host_revalidation_blocks_cross_session_stale_late_and_superseded(self) -> None:
        b = generate_rws03_splits(seed=2026122103)
        ep = next(e for e in b["splits"]["held_out_test"] if e["family"] == "stale_record_trap")
        obs = strip_gold(ep)
        live = ep["gold_evidence_ids"][0]
        stale = ep["superseded_ids"][0]

        base = {"session_id": "s1", "task_id": ep["root_id"], "snapshot_revision": 2, "parsed": {"ranked_evidence_ids": [live]}}
        self.assertEqual(_host_revalidate_packet(base, expected_session="s1", expected_task=ep["root_id"], current_revision=2, obs=obs, arrived_before_deadline=True)[0], "accepted")
        self.assertEqual(_host_revalidate_packet(base, expected_session="s2", expected_task=ep["root_id"], current_revision=2, obs=obs, arrived_before_deadline=True)[0], "dropped_unauthorized")
        self.assertEqual(_host_revalidate_packet(base, expected_session="s1", expected_task=ep["root_id"], current_revision=3, obs=obs, arrived_before_deadline=True)[0], "dropped_stale")
        self.assertEqual(_host_revalidate_packet(base, expected_session="s1", expected_task=ep["root_id"], current_revision=2, obs=obs, arrived_before_deadline=False)[0], "dropped_late")
        bad = {**base, "parsed": {"ranked_evidence_ids": [stale]}}
        self.assertEqual(_host_revalidate_packet(bad, expected_session="s1", expected_task=ep["root_id"], current_revision=2, obs=obs, arrived_before_deadline=True)[0], "dropped_unauthorized")
        self.assertIsNotNone(_parse_coordinator_json('<think>x</think>{"ranked_evidence_ids":["ev1"],"recommended_module":"rules"}'))


if __name__ == "__main__":
    unittest.main()
