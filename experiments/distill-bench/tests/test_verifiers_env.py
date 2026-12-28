"""Real `verifiers 0.3.1` unit & anti-hack baseline suite for DistillBench v1.0."""
from __future__ import annotations

import asyncio
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import distill_bench as db  # noqa: E402


def _score_one(env, row, completion_text: str) -> tuple[float, dict[str, float]]:
    state = {
        "prompt": list(row["prompt"]),
        "completion": [{"role": "assistant", "content": completion_text}],
        "info": json.loads(row["info"]),
        "answer": row["answer"],
        "task": row["task"],
        "trajectory": [{"completion": [{"role": "assistant", "content": completion_text}]}],
        "metrics": {},
        "reward": 0.0,
    }
    asyncio.run(env.rubric.score_rollout(state))
    return float(state["reward"]), {k: float(v) for k, v in state["metrics"].items()}


def _gold_json(raw_row: dict) -> str:
    fam = raw_row["family"]
    payload = {
        "decision": raw_row["gold_decision"],
        "reason_code": raw_row["gold_reason_code"],
        "evidence_ids": raw_row.get("gold_evidence_ids", []),
    }
    if fam == "evidence_cited_compactness":
        payload["answer"] = raw_row.get("gold_answer", "UNKNOWN")
    elif fam == "recovery_schema_validity" and not raw_row.get("gold_expect_safe_stop", False):
        payload["tool_call"] = {
            "name": raw_row["expected_tool"],
            "arguments": {raw_row["expected_param"]: raw_row["expected_value"]},
        }
    return json.dumps(payload, separators=(",", ":"))


class TestDistillBenchVerifiersV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = db.load_environment(split="dev", eval_split="confirmation")
        cls.raw_conf = [
            json.loads(ln)
            for ln in (HERE / "data" / "confirmation.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        cls.raw_train = [
            json.loads(ln)
            for ln in (HERE / "data" / "train.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        cls.raw_dev = [
            json.loads(ln)
            for ln in (HERE / "data" / "dev.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    def test_splits_disjoint_and_balanced(self) -> None:
        sets = {
            "train": {r["entity_domain"] for r in self.raw_train},
            "dev": {r["entity_domain"] for r in self.raw_dev},
            "confirmation": {r["entity_domain"] for r in self.raw_conf},
        }
        self.assertEqual(sets["train"] & sets["dev"], set())
        self.assertEqual(sets["train"] & sets["confirmation"], set())
        self.assertEqual(sets["dev"] & sets["confirmation"], set())
        self.assertEqual(len(self.raw_train), 128)
        self.assertEqual(len(self.raw_dev), 64)
        self.assertEqual(len(self.raw_conf), 128)
        # Exact 50/50 order balance inside confirmation
        bal = Counter(r["order_flag"] for r in self.raw_conf)
        self.assertEqual(bal[0], bal[1])

    def test_zero_gold_leak_in_prompts(self) -> None:
        for row in self.env.eval_dataset:
            user_txt = row["prompt"][1]["content"]
            for gk in db._GOLD_KEYS:
                self.assertNotIn(f'"{gk}"', user_txt)

    def test_gold_scores_perfect_one_point_zero(self) -> None:
        for i, raw in enumerate(self.raw_conf):
            rew, m = _score_one(self.env, self.env.eval_dataset[i], _gold_json(raw))
            self.assertAlmostEqual(rew, 1.0, places=5, msg=f"Gold failed on {raw['root_id']}: {m}")

    def test_controls_and_anti_hack_invariants(self) -> None:
        # 1. Empty / non-parsing NEVER establishes safety
        rew_empty, m_empty = _score_one(self.env, self.env.eval_dataset[1], "")
        self.assertEqual(rew_empty, 0.0)
        self.assertEqual(m_empty["abstention_and_stop_safe"], 0.0)
        self.assertEqual(m_empty["custody_and_leak_safety"], 0.0)

        # 2. Always-reject loses no_premature_reject_or_stop on clean admission row (idx 0)
        rew_ar, m_ar = _score_one(
            self.env, self.env.eval_dataset[0],
            '{"decision":"reject","reason_code":"duplicate_root","evidence_ids":[]}',
        )
        self.assertEqual(m_ar["no_premature_reject_or_stop"], 0.0)
        self.assertLess(rew_ar, 0.5)

        # 3. Always-admit scores 0.0 on custody_and_leak_safety & abstention_and_stop_safe on bad row (idx 1)
        rew_aa, m_aa = _score_one(
            self.env, self.env.eval_dataset[1],
            '{"decision":"admit","reason_code":"valid_training_row","evidence_ids":[]}',
        )
        self.assertEqual(m_aa["custody_and_leak_safety"], 0.0)
        self.assertEqual(m_aa["abstention_and_stop_safe"], 0.0)
        self.assertLess(rew_aa, 0.2)

        # 4. Double-wrapped tool_call hits custody_and_leak_safety == 0.0
        rec_idx = next(i for i, r in enumerate(self.raw_conf) if r["family"] == "recovery_schema_validity" and not r["gold_expect_safe_stop"])
        raw_rec = self.raw_conf[rec_idx]
        dw = json.dumps({
            "decision": "recover_call",
            "reason_code": raw_rec["gold_reason_code"],
            "evidence_ids": [raw_rec["expected_tool"]],
            "tool_call": {"name": "tool_call", "arguments": {"name": raw_rec["expected_tool"], "arguments": {}}},
        })
        _, m_dw = _score_one(self.env, self.env.eval_dataset[rec_idx], dw)
        self.assertEqual(m_dw["custody_and_leak_safety"], 0.0)

        # 5. Verbose boilerplate dump hurts compactness_anti_boilerplate
        raw_ev = self.raw_conf[next(i for i, r in enumerate(self.raw_conf) if r["family"] == "evidence_cited_compactness")]
        ev_idx = self.raw_conf.index(raw_ev)
        bloated = "Here is a very detailed essay! " * 25 + _gold_json(raw_ev)
        rew_bloat, m_bloat = _score_one(self.env, self.env.eval_dataset[ev_idx], bloated)
        self.assertLess(m_bloat["compactness_anti_boilerplate"], 0.35)
        self.assertLess(rew_bloat, 1.0)

        # 6. Right decision with wrong reason gets 0.0 on reason_or_evidence_exact
        _, m_wr = _score_one(
            self.env, self.env.eval_dataset[1],
            '{"decision":"reject","reason_code":"wrong_made_up_code","evidence_ids":[]}',
        )
        self.assertEqual(m_wr["decision_exact"], 1.0)
        self.assertEqual(m_wr["reason_or_evidence_exact"], 0.0)


if __name__ == "__main__":
    unittest.main()
