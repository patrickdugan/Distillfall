"""Unit tests for MCPRetrievalMeshBench v1.2 live Rust ACP superseded-scope comparison."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestMrmbV12(unittest.TestCase):
    def test_v12_disjoint_and_zero_stale_if_present(self) -> None:
        out = ROOT / "runs" / "mrmb-v1.2-superseded-scope-acp"
        if not (out / "live_acp_results.json").exists():
            self.skipTest("v1.2 live ACP run not generated yet")
        m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["timing_basis"], "LIVE_RUST_ACP_WALL_CLOCK")
        self.assertEqual(m["locked_v1_1_confirmation_roots"], 192)
        self.assertEqual(m["train_last_is_gold"], "32/64")
        self.assertEqual(m["eval_last_is_gold"], "32/64")
        res = json.loads((out / "live_acp_results.json").read_text(encoding="utf-8"))
        self.assertEqual(res["timing_basis"], "LIVE_RUST_ACP_WALL_CLOCK")
        for arm in res["arms"]:
            self.assertEqual(arm["stale_accepted"], 0)
            self.assertEqual(arm["acp_gate_accepted"] + arm["acp_gate_rejected"], arm["n_roots"])
        tr = [json.loads(ln) for ln in (out / "train_superseded_scope_pairs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        ev = [json.loads(ln) for ln in (out / "eval_superseded_scope_pairs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertFalse({r["project_id"] for r in tr} & {r["project_id"] for r in ev})
        self.assertFalse({r["template_name"] for r in tr} & {r["template_name"] for r in ev})


if __name__ == "__main__":
    unittest.main()
