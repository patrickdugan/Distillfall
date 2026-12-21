"""Unit tests for MCPRetrievalMeshBench v1.1 (Helium Addendum)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from mcp_retrieval_mesh_bench.helium_dataset import HELIUM_GOLD_KEYS, generate_helium_splits, strip_gold_helium
from mcp_retrieval_mesh_bench.scorer_v2 import prove_checker_checks

ROOT = Path(__file__).resolve().parents[1]


class TestHeliumAddendum(unittest.TestCase):
    def test_checker_self_proofs_all_pass(self) -> None:
        proofs = prove_checker_checks()
        self.assertEqual(len(proofs), 6)
        self.assertTrue(all(proofs.values()), proofs)

    def test_helium_splits_disjoint_and_near_dup_clean(self) -> None:
        splits, dup = generate_helium_splits(seed=202612211)
        self.assertEqual(len(splits["train"]), 192)
        self.assertEqual(len(splits["dev"]), 96)
        self.assertEqual(len(splits["confirmation"]), 192)
        for v in dup.values():
            self.assertLess(v, 0.70)
        for rows in splits.values():
            for r in rows:
                self.assertFalse(set(strip_gold_helium(r)) & HELIUM_GOLD_KEYS)

    def test_exports_contain_only_train_rows_if_present(self) -> None:
        exp_dir = ROOT / "runs" / "mcp-retrieval-mesh-bench-v1.1" / "exports"
        if not exp_dir.exists():
            self.skipTest("helium exports not generated yet")
        for fn in ("train_repairs_ontime_usable.jsonl", "train_teacher_late_verified.jsonl", "train_audit_rejected.jsonl"):
            p = exp_dir / fn
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    row = json.loads(ln)
                    self.assertEqual(row["split"], "train", f"non-train leak in {fn}")
                    self.assertTrue(row["root_id"].startswith("hel_tr_"), f"non-train root in {fn}")

    def test_regression_manifest_marks_retired_and_no_train(self) -> None:
        p = ROOT / "runs" / "mcp-retrieval-mesh-bench-v1.1" / "regression_manifest.json"
        if not p.exists():
            self.skipTest("regression manifest not generated yet")
        m = json.loads(p.read_text(encoding="utf-8"))
        for src in m["sources"]:
            self.assertTrue(src["never_export_as_training"])


if __name__ == "__main__":
    unittest.main()
