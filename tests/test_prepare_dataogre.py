from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_dataogre_batch import (
    collapse_prefixes,
    parse_pg02_episode,
    scrub_text,
    split_by_project_family,
    stage_private_batch,
)


def _make_pg02_row(
    *,
    root: str,
    domain: str,
    entity_prefix: str,
    scope: str,
    unit: str,
    task_family: str,
    abstain: str | None = None,
) -> dict:
    entity = f"{entity_prefix}-1-a"
    if abstain is None:
        finish = {"tool": "finish", "answer": 42, "refs": ["r1"], "abstain": None}
    else:
        finish = {"tool": "finish", "answer": None, "refs": ["r1"], "abstain": abstain}
    text = (
        "### system\nPocket Goblin fixture v2.\n"
        f"### user\nConsult the {domain} for {entity}. Use only active records at revision 5 "
        f"in scope {scope} and unit {unit}. Required slots, in order: s1.\n"
        '### assistant\n{"tool":"context_query","slot":"s1","cursor":0,"budget_bytes":512}\n'
        '### tool\n{"slot":"s1","records":[{"ref":"r1","slot":"s1","entity":"' + entity
        + '","revision":5,"scope":"' + scope + '","unit":"' + unit + '","status":"active"},'
        '{"ref":"r2","slot":"s1","entity":"' + entity + '","revision":4,"scope":"' + scope
        + '","unit":"' + unit + '","status":"active"}],"next_cursor":null}\n'
        '### assistant\n{"tool":"read_evidence","ref":"r1"}\n'
        '### tool\n{"record":{"ref":"r1","slot":"s1","entity":"' + entity
        + '","revision":5,"scope":"' + scope + '","unit":"' + unit + '","status":"active","value":42}}\n'
        f"### assistant\n{json.dumps(finish, separators=(',', ':'))}\n"
    )
    return {
        "source": "pg02_data_train-001",
        "root": root,
        "group": root,
        "family": task_family,
        "split": "train",
        "text": text,
    }


class PrepareDataOgreBatchTests(unittest.TestCase):
    def test_privacy_scrub_strips_paths_emails_and_tokens_without_mangling_ids(self) -> None:
        raw = (
            r"Path C:\Users\alice\secret\file.txt and /home/bob/data.jsonl "
            "email alice@example.org key sk-ant-1234567890abcdefghijkl and hf_abcdefghijklmnopqrstuvwxyz "
            "entity item-1-1sk-other stays intact."
        )
        cleaned, counts = scrub_text(raw)
        self.assertNotIn("alice", cleaned)
        self.assertNotIn("bob", cleaned)
        self.assertNotIn("sk-ant-", cleaned)
        self.assertNotIn("hf_", cleaned)
        self.assertIn("item-1-1sk-other", cleaned)
        self.assertEqual(counts["windows_user_path"], 1)
        self.assertEqual(counts["posix_home_path"], 1)
        self.assertEqual(counts["email"], 1)
        self.assertEqual(counts["openai_or_anthropic_key"], 1)
        self.assertEqual(counts["hf_token"], 1)

    def test_collapse_prefixes_keeps_terminal_episode(self) -> None:
        raw_rows = [
            {"source": "pg07_distill_v2_train", "root": "pg07-ep-1", "text": '{"step":0,"history":[]}'},
            {"source": "pg07_distill_v2_train", "root": "pg07-ep-1", "text": '{"step":1,"history":["a"]}'},
            {"source": "pg07_distill_v2_train", "root": "pg07-ep-1", "text": '{"step":2,"history":["a","b"]}'},
            {"source": "pg02_data_train-001", "root": "pg02/train/1", "text": "single"},
        ]
        collapsed, stats = collapse_prefixes(raw_rows)
        self.assertEqual(len(collapsed), 2)
        self.assertEqual(stats["prefixes_collapsed"], 2)
        self.assertEqual(stats["multi_prefix_roots"], 1)
        self.assertEqual(stats["max_prefixes_per_root"], 3)
        ep1 = next(r for r in collapsed if r["root"] == "pg07-ep-1")
        self.assertIn('"step":2', ep1["text"])

    def test_end_to_end_private_staging_isolation_and_lineage_join(self) -> None:
        domains = [
            ("financial ledger", "account", "ledger", "cents"),
            ("experiment registry", "model", "experiment", "steps"),
            ("lab notebook", "sample", "assay", "mg"),
        ]
        rows = []
        idx = 0
        for domain, epref, scope, unit in domains:
            for tf, abst in (("stale", None), ("missing", "missing")):
                idx += 1
                rows.append(_make_pg02_row(
                    root=f"pg02/train/{idx}",
                    domain=domain,
                    entity_prefix=epref,
                    scope=scope,
                    unit=unit,
                    task_family=tf,
                    abstain=abst,
                ))
        # Add prefix chain rows from pg07 to verify collapse runs prior to split
        rows.append({"source": "pg07_distill_v2_train", "root": "pg07-train-0", "text": '{"step":0}'})
        rows.append({"source": "pg07_distill_v2_train", "root": "pg07-train-0", "text": '{"step":1,"history":["x"]}'})

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "train-000.jsonl"
            shard.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            priv = root / "private_stage"
            receipt = stage_private_batch([shard], priv, per_family_per_task=2, tokenizer_dir=None)

            self.assertFalse(receipt["training_ready"])
            self.assertEqual(receipt["prefix_collapse"]["prefixes_collapsed"], 1)
            self.assertEqual(receipt["distillfall_summary"]["admitted"], {"rows": 2, "roots": 2, "by_action": {"route": 1, "abstain": 1}})
            self.assertEqual(receipt["distillfall_summary"]["mixed_split_families"], 0)
            self.assertTrue(receipt["distillfall_summary"]["lineage_join_enforced"])
            self.assertEqual(receipt["project_family_splits"]["cross_split_family_overlap"], 0)

            # Verify Fable shards and non-train splits are excluded from staged_train
            excluded_ids = {e["id"] for e in receipt["isolation"]["dataflow_excluded"]}
            self.assertIn("fable5-traces-sft", excluded_ids)
            self.assertIn("fable-5-coding-and-debugging-traces", excluded_ids)
            self.assertIn("pcb-fable-runs-local", excluded_ids)
            self.assertIn("pg-bonsai07-random-audit", excluded_ids)

            staged_files = {p.name for p in (priv / "staged_train").iterdir()}
            self.assertEqual(staged_files, {"pg_bonsai07_train_approved.jsonl", "manifest.json"})
            self.assertTrue((priv / "operator_private" / "review_ledger.jsonl").is_file())
            self.assertTrue((priv / "operator_private" / "random_audit.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
