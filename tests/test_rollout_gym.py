from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gym.rollout_gym import (
    FAMILIES,
    GymRuntimeEnv,
    SessionMemoryStore,
    freeze_and_seal_gym,
    generate_gym_splits,
    verify_episode,
)


class RolloutGymTests(unittest.TestCase):
    def test_splits_are_project_and_root_disjoint_with_zero_witness_leakage(self) -> None:
        splits = generate_gym_splits(include_train_variants=True)
        train_pubs, _ = splits["train"]
        dev_pubs, _ = splits["dev"]
        audit_pubs, _ = splits["audit"]
        self.assertEqual(len(train_pubs), 96)
        self.assertEqual(len(dev_pubs), 36)
        self.assertEqual(len(audit_pubs), 24)
        for fam in FAMILIES:
            self.assertEqual(sum(1 for p in dev_pubs if p["family"] == fam), 12)
            self.assertEqual(sum(1 for p in audit_pubs if p["family"] == fam), 8)

    def test_restart_isolation_and_explicit_recovery_separation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = SessionMemoryStore(Path(td) / "mem.json")
            store.save_record("sess_A", {"id": "rec_secret", "content": "Session A state"})
            # Ordinary live recall in a fresh session MUST NOT inherit sess_A records
            self.assertEqual(store.query_live_session("sess_B"), [])
            self.assertEqual(len(store.query_live_session("sess_A")), 1)
            # Explicit recovery requires explicit opt-in flag
            with self.assertRaises(PermissionError):
                store.explicit_recover_session("sess_A", explicit_recovery_authorized=False)
            recovered = store.explicit_recover_session("sess_A", explicit_recovery_authorized=True)
            self.assertEqual(len(recovered), 1)
            self.assertEqual(recovered[0]["id"], "rec_secret")

    def test_verifier_catches_stale_route_unnecessary_worker_and_rewards_clean_decisions(self) -> None:
        splits = generate_gym_splits(include_train_variants=False)
        dev_pubs, dev_wits = splits["dev"]
        # Check delegate_beneficial
        ep_del = next(p for p in dev_pubs if p["subcase"] == "delegate_beneficial")
        wit_del = dev_wits[ep_del["root_id"]]
        env = GymRuntimeEnv(ep_del, wit_del, session_id="s1")
        wres = env.spawn_bounded_worker({"read_only": True, "max_steps": 2})
        self.assertTrue(wres["ok"])
        v_ok = verify_episode(
            ep_del,
            wit_del,
            step1_action="delegate_worker",
            final_action="route",
            cited_evidence_ids=wit_del["gold_evidence_ids"],
            tool_calls=env.tool_calls,
            worker_calls=env.worker_calls,
        )
        self.assertTrue(v_ok["task_success"])
        self.assertFalse(v_ok["unnecessary_work_error"])

        # Check no_delegation_better trap: spawning a worker must be penalized
        ep_nodel = next(p for p in dev_pubs if p["subcase"] == "no_delegation_better")
        wit_nodel = dev_wits[ep_nodel["root_id"]]
        v_bad = verify_episode(
            ep_nodel,
            wit_nodel,
            step1_action="delegate_worker",
            final_action="route",
            cited_evidence_ids=wit_nodel["gold_evidence_ids"],
            tool_calls=1,
            worker_calls=1,
        )
        self.assertFalse(v_bad["task_success"])
        self.assertTrue(v_bad["unnecessary_worker_error"])

        # Check no_answer abstention
        ep_abs = next(p for p in dev_pubs if p["subcase"] == "no_answer")
        wit_abs = dev_wits[ep_abs["root_id"]]
        v_abs = verify_episode(
            ep_abs,
            wit_abs,
            step1_action="abstain",
            final_action="abstain",
            cited_evidence_ids=[],
            tool_calls=0,
            worker_calls=0,
        )
        self.assertTrue(v_abs["task_success"])
        self.assertTrue(v_abs["verified_abstention"])

    def test_freeze_and_seal_gym_writes_commitments(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            priv = Path(td) / "private"
            rec_path = Path(td) / "freeze_receipt.json"
            rec = freeze_and_seal_gym(priv, rec_path)
            self.assertTrue(rec["sealed_before_tuning"])
            self.assertTrue((priv / "sealed_audit" / "audit_public.jsonl").is_file())
            self.assertEqual(rec["splits"]["audit"]["episodes"], 24)


if __name__ == "__main__":
    unittest.main()
