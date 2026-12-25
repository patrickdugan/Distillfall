"""Unit tests for Distillfall Conveyor GDK App."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gdk_app.conveyor import ConveyorManager  # noqa: E402
from gdk_app.providers import ConnectionRegistry  # noqa: E402


class TestGdkApp(unittest.TestCase):
    def test_registry_never_exposes_secrets_and_persists_custom(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = ConnectionRegistry(pathlib.Path(td) / "conns.json")
            pub = reg.list_public()
            self.assertGreaterEqual(len(pub), 7)
            for c in pub:
                self.assertIn("key_status", c)
                self.assertNotIn("api_key", c)
                self.assertNotIn("secret", c)
            added = reg.upsert_custom({
                "id": "my_local_vllm",
                "label": "My Local vLLM",
                "base_url": "http://127.0.0.1:8000/v1",
                "model_id": "test-model",
                "is_free": True,
                "non_zdr": False,
            })
            self.assertEqual(added["id"], "my_local_vllm")
            # Reload from disk
            reg2 = ConnectionRegistry(pathlib.Path(td) / "conns.json")
            self.assertIsNotNone(reg2.get("my_local_vllm"))
            self.assertTrue(reg2.delete_custom("my_local_vllm"))
            self.assertIsNone(reg2.get("my_local_vllm"))
            # Cannot delete builtin
            self.assertFalse(reg2.delete_custom("prime_intellect4_free"))

    def test_paid_route_blocked_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            reg = ConnectionRegistry(td_p / "conns.json")
            mgr = ConveyorManager(reg, state_dir=td_p / "state", prime_extract_dir=td_p / "none")
            with self.assertRaises(ValueError):
                mgr.start_job({"teacher_id": "prime_intellect4_paid", "max_jobs": 1, "allow_paid": False})

    def test_export_student_pack_gates_secrets_and_double_wrap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            shards = td_p / "extract" / "shards"
            shards.mkdir(parents=True)
            rows = [
                {"root_id": "r1", "lane": "dyads", "family": "f1", "prompt": "Explain deduplication cleanly for a CSV table.", "content": "Filter active rows first, then deduplicate by ID keeping highest revision."},
                {"root_id": "r1", "lane": "dyads", "family": "f1", "prompt": "dup", "content": "dup row"},
                {"root_id": "r2", "lane": "dyads", "family": "f1", "prompt": "Use sk-1234567890abcdefghijklmnop here", "content": "bad secret"},
                {"root_id": "r3", "lane": "goose", "family": "f2", "prompt": "Call tool", "content": '<tool_call>{"name": "tool_call", "arguments": {}}</tool_call>'},
            ]
            (shards / "dyads_0000.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
            reg = ConnectionRegistry(td_p / "conns.json")
            mgr = ConveyorManager(reg, state_dir=td_p / "state", prime_extract_dir=td_p / "extract")
            m = mgr.export_student_pack(source="prime_daemon", student_target="aleph-a-1b", max_seq_len=2048)
            self.assertEqual(m["kept_rows"], 1)
            self.assertEqual(m["dropped"].get("duplicate"), 1)
            self.assertEqual(m["dropped"].get("safety_gate"), 1)
            self.assertEqual(m["dropped"].get("double_wrapped_tool_call"), 1)

    def test_max_recovery_calls_and_hf_dry_run(self) -> None:
        from gdk_app.hf_sync import upload_snapshot_to_hf
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            shards = td_p / "extract" / "shards"
            shards.mkdir(parents=True)
            rows = [
                {
                    "root_id": "ok_rec", "lane": "prime_rlm", "prompt": "Analyze table",
                    "trace": [
                        {"turn": 0, "repl_is_error": True, "supervise": False, "content": "bad"},
                        {"turn": 1, "repl_is_error": False, "supervise": True, "content": "Fixed code executing cleanly and returning answer."},
                    ],
                },
                {
                    "root_id": "too_many_rec", "lane": "prime_rlm", "prompt": "Analyze table",
                    "trace": [
                        {"turn": 0, "repl_is_error": True, "supervise": False, "content": "bad"},
                        {"turn": 1, "repl_is_error": False, "supervise": True, "content": "retry 1 text ok long enough"},
                        {"turn": 2, "repl_is_error": False, "supervise": True, "content": "retry 2 text ok long enough"},
                        {"turn": 3, "repl_is_error": False, "supervise": True, "content": "retry 3 text ok long enough"},
                        {"turn": 4, "repl_is_error": False, "supervise": True, "content": "retry 4 text ok long enough"},
                    ],
                },
            ]
            (shards / "prime_rlm_0000.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
            reg = ConnectionRegistry(td_p / "conns.json")
            mgr = ConveyorManager(reg, state_dir=td_p / "state", prime_extract_dir=td_p / "extract")
            m = mgr.export_student_pack(source="prime_daemon", max_recovery_calls=3)
            self.assertEqual(m["kept_rows"], 1)
            self.assertEqual(m["dropped"].get("exceeded_max_recovery_calls"), 1)
            hf = upload_snapshot_to_hf(shards, td_p / "hf_snap", repo_id="test/dry", private=True, dry_run=True)
            self.assertTrue(hf["ok"] and hf["dry_run"])
            self.assertEqual(hf["manifest"]["total_rows"], 2)


if __name__ == "__main__":
    unittest.main()
