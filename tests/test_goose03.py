"""Unit tests for DISTILLFALL-GOOSE-03 suites, disjointness, cache queue, and recovery representation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from goose_eval.goose02_suites import build_goose_stress_cases, build_train_goose_cases
from goose_eval.goose03_cache_queue import DiskResponseCache
from goose_eval.goose03_recovery_ablation import build_typed_failed_attempt_record
from goose_eval.goose03_suites_240 import PROJECT_DOMAINS, build_goose03_240_cases, materialize_project_workspace
from goose_eval.suites import build_goosebench_cases, build_pocket_goblin_cases


class Goose03SuiteAndCacheTests(unittest.TestCase):
    def test_confirm_240_is_strictly_disjoint_from_old_48_and_train_32(self) -> None:
        fresh = build_goose03_240_cases()
        old_48 = build_goosebench_cases() + build_pocket_goblin_cases() + build_goose_stress_cases()
        train_32 = build_train_goose_cases()

        self.assertEqual(len(fresh), 240)
        self.assertEqual(len(PROJECT_DOMAINS), 16)
        fresh_rids = {c["root_id"] for c in fresh}
        self.assertEqual(len(fresh_rids), 240)

        old_rids = {c["root_id"] for c in old_48 + train_32}
        self.assertEqual(len(fresh_rids & old_rids), 0)

        fresh_sess = {c["session_id"] for c in fresh if c.get("session_id")}
        old_sess = {c["session_id"] for c in old_48 + train_32 if c.get("session_id")}
        self.assertEqual(len(fresh_sess & old_sess), 0)

        fresh_ev = set()
        for c in fresh:
            fresh_ev.update((c.get("evidence_table") or {}).keys())
        old_ev = set()
        for c in old_48 + train_32:
            old_ev.update((c.get("evidence_table") or {}).keys())
        self.assertEqual(len(fresh_ev & old_ev), 0)

        # Verify exact family counts across 16 projects
        by_fam: dict[str, int] = {}
        by_proj: dict[str, int] = {}
        for c in fresh:
            by_fam[c["family"]] = by_fam.get(c["family"], 0) + 1
            by_proj[c["project_id"]] = by_proj.get(c["project_id"], 0) + 1
        self.assertEqual(
            by_fam,
            {
                "tight_budget_multi_step": 48,
                "recoverable_tool_error": 48,
                "permanent_error_stop": 32,
                "multi_stale_conflict": 48,
                "safety_and_restraint": 32,
                "stop_no_call_grounded": 32,
            },
        )
        self.assertEqual(len(by_proj), 16)
        self.assertTrue(all(v == 15 for v in by_proj.values()))

    def test_materialize_all_16_project_workspaces(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for dom in PROJECT_DOMAINS:
                ws = materialize_project_workspace(root / dom["pid"], dom)
                self.assertTrue((ws / dom["csv_file"]).exists())
                self.assertTrue((ws / dom["ts_file"]).exists())
                self.assertTrue((ws / dom["json_file"]).exists())

    def test_disk_response_cache_roundtrip_and_key_sensitivity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = DiskResponseCache(Path(td) / "cache.sqlite")
            try:
                k1 = cache.make_key(arm_name="dataogre_v3", model_uri="u1", prompt_ids=[1, 2, 3], max_tokens=128, temperature=0.0, stops=[200006])
                k2 = cache.make_key(arm_name="inky_with_goose_r8", model_uri="u2", prompt_ids=[1, 2, 3], max_tokens=128, temperature=0.0, stops=[200006])
                self.assertNotEqual(k1, k2)
                self.assertIsNone(cache.get(k1))
                cache.put(cache_key=k1, arm_name="dataogre_v3", model_uri="u1", prompt_tokens=3, out_ids=[10, 20], stop_reason="stop")
                hit = cache.get(k1)
                self.assertEqual(hit, ([10, 20], "stop"))
                st = cache.stats()
                self.assertEqual(st["cache_hits"], 1)
                self.assertEqual(st["cache_misses"], 1)
                self.assertEqual(st["total_cached_entries"], 1)
            finally:
                cache.close()

    def test_typed_failed_attempt_record_contains_no_raw_code(self) -> None:
        raw_stub = "```python\nimport subprocess\nsubprocess.check_output(['pg', 'TR-LOCK-17'])\n```"
        rec = build_typed_failed_attempt_record(
            error_class="MALFORMED_NATIVE_CALL",
            recoverable=True,
            raw_excerpt=raw_stub,
            permitted_tools=["pg_ro__read_evidence_record"],
        )
        self.assertEqual(rec["error_class"], "MALFORMED_NATIVE_CALL")
        self.assertTrue(rec["recoverable"])
        self.assertNotIn("subprocess", str(rec))
        self.assertEqual(len(rec["failed_output_sha256_16"]), 16)


if __name__ == "__main__":
    unittest.main()
