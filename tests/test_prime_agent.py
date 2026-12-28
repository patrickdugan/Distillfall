"""Unit tests for Distillfall's Prime Agent / INTELLECT-4 integration."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prime_agent import FREE_INTELLECT4_MODEL, PAID_INTELLECT4_MODEL  # noqa: E402
from prime_agent.client import (  # noqa: E402
    PrimeInferenceClient,
    PrimeResponseCache,
    SafetyBlockedError,
    scrub_and_screen_messages,
)
from prime_agent.harness import extract_python_block, run_repl_code_safely  # noqa: E402
from prime_agent.sources import make_dyad_task, make_rlm_task  # noqa: E402


class TestPrimeAgent(unittest.TestCase):
    def test_refuses_paid_model_without_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kp = pathlib.Path(td) / "k.txt"
            kp.write_text("dummy-test-key", encoding="utf-8")
            with self.assertRaises(ValueError):
                PrimeInferenceClient(
                    model_id=PAID_INTELLECT4_MODEL,
                    key_path=kp,
                    cache_db=pathlib.Path(td) / "c.sqlite",
                    verify_free_on_init=False,
                )

    def test_non_zdr_safety_blocks_secrets_and_redacts_paths(self) -> None:
        with self.assertRaises(SafetyBlockedError):
            scrub_and_screen_messages([{"role": "user", "content": "here is sk-1234567890abcdefghijklmnop"}])
        with self.assertRaises(SafetyBlockedError):
            scrub_and_screen_messages([{"role": "user", "content": "email me at alice@example.com"}])
        clean = scrub_and_screen_messages([
            {"role": "user", "content": r"Check C:\Users\alice\proj\a.py and http://127.0.0.1:8080/health"}
        ])
        self.assertIn("<LOCAL_PATH>", clean[0]["content"])
        self.assertIn("<LOCAL_URL>", clean[0]["content"])
        self.assertNotIn("alice", clean[0]["content"])

    def test_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = PrimeResponseCache(pathlib.Path(td) / "cache.sqlite")
            k = c.make_key({"model": FREE_INTELLECT4_MODEL, "messages": [{"role": "user", "content": "hi"}]})
            self.assertIsNone(c.get(k))
            c.put(k, FREE_INTELLECT4_MODEL, {"usage": {"prompt_tokens": 10, "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 5}}})
            hit = c.get(k)
            self.assertEqual(hit["usage"]["completion_tokens"], 20)
            self.assertEqual(c.totals()["total_tokens"], 30)
            c.close()

    def test_repl_safety_and_execution(self) -> None:
        out, err = run_repl_code_safely("rows = read_csv('a.csv')\nprint(len(rows))", {"a.csv": "x,y\n1,2\n3,4\n"})
        self.assertFalse(err)
        self.assertEqual(out, "2")
        out2, err2 = run_repl_code_safely("import subprocess\nsubprocess.run(['dir'])", {})
        self.assertTrue(err2)
        self.assertIn("ERR_FORBIDDEN_OP", out2)
        self.assertEqual(extract_python_block("hi\n```python\nprint(1)\n```"), "print(1)")

    def test_procedural_sources_clean(self) -> None:
        t1 = make_rlm_task(42)
        t2 = make_dyad_task(42)
        self.assertIn("files", t1)
        self.assertTrue(t1["root_id"].startswith("prime_rlm:"))
        self.assertTrue(t2["root_id"].startswith("dyad:"))


if __name__ == "__main__":
    unittest.main()
