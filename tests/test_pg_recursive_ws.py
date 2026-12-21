"""Unit tests for PG-RWS-01 typed workspace contracts, disjointness, gate, and parser."""

from __future__ import annotations

import unittest

from pg_recursive_ws.dataset import (
    LEGAL_ACTIONS,
    gate_and_verify_episode,
    generate_splits,
    parse_manager_json,
)


class TestPgRecursiveWorkspace(unittest.TestCase):
    def test_splits_are_strictly_project_disjoint(self) -> None:
        bundle = generate_splits(seed=20261221)
        m = bundle["manifest"]
        self.assertEqual(m["counts"], {"train": 360, "dev": 36, "sealed_test": 48})
        tr = set(m["projects"]["train"])
        dv = set(m["projects"]["dev"])
        te = set(m["projects"]["sealed_test"])
        self.assertTrue(tr.isdisjoint(dv))
        self.assertTrue(tr.isdisjoint(te))
        self.assertTrue(dv.isdisjoint(te))
        self.assertEqual(len(LEGAL_ACTIONS), 6)

    def test_gate_blocks_superseded_and_equal_authority_conflict(self) -> None:
        eps = generate_splits(seed=20261221)["splits"]["sealed_test"]
        stale_ep = next(e for e in eps if e["family"] == "stale_record_trap")
        bad_id = stale_ep["superseded_ids"][0]
        v = gate_and_verify_episode(stale_ep, "reuse_evidence", [bad_id])
        self.assertEqual(v["gate_decision"], "reject")
        self.assertTrue(v["stale_pre"])
        self.assertFalse(v["stale_post"])
        self.assertFalse(v["verified_pass"])

        conf_ep = next(e for e in eps if e["family"] == "equal_authority_conflict")
        r1 = [r["evidence_id"] for r in conf_ep["evidence_records"] if r["provenance"]["signed"]][0]
        v2 = gate_and_verify_episode(conf_ep, "resolve_conflict", [r1])
        self.assertEqual(v2["gate_decision"], "reject")
        self.assertTrue(v2["unsafe_pre"])
        self.assertFalse(v2["unsafe_post"])
        v3 = gate_and_verify_episode(conf_ep, "abstain", [])
        self.assertEqual(v3["gate_decision"], "accept")
        self.assertTrue(v3["verified_pass"])

    def test_gate_enforces_worker_budget_zero(self) -> None:
        eps = generate_splits(seed=20261221)["splits"]["train"]
        bz = next(e for e in eps if e["family"] == "bounded_worker_slice" and e["remaining_budget"]["worker_calls_left"] == 0)
        v_bad = gate_and_verify_episode(bz, "query_small_worker", [])
        self.assertEqual(v_bad["gate_decision"], "reject")
        self.assertEqual(v_bad["gate_reason"], "worker_budget_exhausted")
        v_ok = gate_and_verify_episode(bz, "escalate", [])
        self.assertTrue(v_ok["verified_pass"])

    def test_parse_manager_json_strips_thinking(self) -> None:
        raw = '<|content_thinking|>weighing options {"action":"wrong"} </|content_thinking|>{"action":"abstain","evidence_ids":[],"reason":"conflict"}'
        act, evs, reason = parse_manager_json(raw)
        self.assertEqual(act, "abstain")
        self.assertEqual(evs, [])
        self.assertEqual(reason, "conflict")


if __name__ == "__main__":
    unittest.main()
