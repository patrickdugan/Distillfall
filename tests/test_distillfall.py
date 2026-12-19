from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from distillfall import build

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "fixtures"
REVIEW = FIXTURE / "review.synthetic.jsonl"
CANDIDATES = FIXTURE / "candidates.synthetic.jsonl"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DistillfallTests(unittest.TestCase):
    def test_fixture_filters_and_emits_data_goblin_wire_rows(self) -> None:
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "draft"
            result = build(CANDIDATES, REVIEW, digest(REVIEW), out)
            self.assertEqual(result["admitted"], {"rows": 2, "roots": 2, "by_action": {"route": 1, "abstain": 1}})
            self.assertEqual(result["mixed_split_families"], 1)
            self.assertFalse(result["training_ready"])
            self.assertEqual(
                result["rejected"],
                dict.fromkeys(
                    ["review_mismatch", "self_review", "duplicate_root", "rights_not_approved",
                     "non_train", "family_split_collision", "invalid_candidate", "unknown_root"],
                    1,
                ),
            )
            target = out / "candidates_for_curate.jsonl"
            rows = [json.loads(line) for line in target.read_text().splitlines()]
            self.assertEqual({row["root_id"] for row in rows}, {"ref-routing", "ref-abstain"})
            for row in rows:
                self.assertFalse(row["training_ready"])
                self.assertEqual(row["split"], "train")
                self.assertEqual(row["distillfall"]["review_sha256"], digest(REVIEW))
            reasons = [json.loads(line) for line in (out / "excluded.jsonl").read_text().splitlines()]
            self.assertTrue(all(set(row) == {"reason", "candidate_sha256"} for row in reasons))
            for filename, want in result["outputs"].items():
                self.assertEqual(digest(out / filename), want)

    def test_review_pin_and_duplicate_review_fail_closed(self) -> None:
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "draft"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                build(CANDIDATES, REVIEW, "0" * 64, out)
            self.assertFalse(out.exists())
            duplicate = Path(tmp) / "duplicate.jsonl"
            duplicate.write_bytes(REVIEW.read_bytes() + REVIEW.read_bytes())
            with self.assertRaisesRegex(ValueError, "duplicate root"):
                build(CANDIDATES, duplicate, digest(duplicate), out)
            self.assertFalse(out.exists())

    def test_no_audit_lane_promotion_and_no_output_overwrite(self) -> None:
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "draft"
            audit = Path(tmp) / "mislabeled-audit.jsonl"
            rows = REVIEW.read_text().splitlines()
            row = json.loads(rows[0])
            row["sample_lane"] = "random_audit"
            rows[0] = json.dumps(row)
            audit.write_text("\n".join(rows) + "\n")
            with self.assertRaisesRegex(ValueError, "random-audit"):
                build(CANDIDATES, audit, digest(audit), out)
            out.mkdir()
            with self.assertRaises(FileExistsError):
                build(CANDIDATES, REVIEW, digest(REVIEW), out)

    def test_missing_review_evidence_is_not_a_training_label(self) -> None:
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "draft"
            bad = Path(tmp) / "bad-review.jsonl"
            rows = REVIEW.read_text().splitlines()
            row = json.loads(rows[0])
            row["evidence_ids"] = ["missing"]
            rows[0] = json.dumps(row)
            bad.write_text("\n".join(rows) + "\n")
            with self.assertRaisesRegex(ValueError, "incomplete approved training review"):
                build(CANDIDATES, bad, digest(bad), out)
            self.assertFalse(out.exists())

    def test_replay_is_byte_identical(self) -> None:
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            build(CANDIDATES, REVIEW, digest(REVIEW), a)
            build(CANDIDATES, REVIEW, digest(REVIEW), b)
            self.assertEqual({p.name: digest(p) for p in a.iterdir()}, {p.name: digest(p) for p in b.iterdir()})

    def test_teacher_identity_is_not_supervised_content(self) -> None:
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            proposal = {
                "root_id": "ref-routing",
                "teacher_id": "teacher-direct",
                "action": "route",
                "evidence_ids": ["current"],
            }
            direct, relay, together = (work / name for name in ("direct.jsonl", "relay.jsonl", "both.jsonl"))
            direct.write_text(json.dumps(proposal) + "\n", encoding="utf-8")
            relay.write_text(json.dumps({**proposal, "teacher_id": "teacher-relay"}) + "\n", encoding="utf-8")
            together.write_bytes(direct.read_bytes() + relay.read_bytes())

            rows = []
            for name, candidates in (("a", direct), ("b", relay)):
                out = work / name
                build(candidates, REVIEW, digest(REVIEW), out)
                rows.append(json.loads((out / "candidates_for_curate.jsonl").read_bytes()))
            self.assertEqual(rows[0]["messages"], rows[1]["messages"])
            self.assertNotEqual(rows[0]["distillfall"]["teacher_id"], rows[1]["distillfall"]["teacher_id"])

            combined = build(together, REVIEW, digest(REVIEW), work / "both")
            self.assertEqual(combined["admitted"]["rows"], 1)
            self.assertEqual(combined["rejected"], {"duplicate_root": 1})

    def test_staged_manifest_lineage_join_enforced(self) -> None:
        from dataflow import file_hash, stage_data

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            src = work / "src"
            src.mkdir()
            shard = src / "approved.jsonl"
            shard.write_text('{"root_id":"ref-routing"}\n', encoding="utf-8")
            shard_sha = file_hash(shard)

            lock = work / "lock.json"
            lock.write_text(
                json.dumps(
                    {
                        "schema": "distillfall.sources.v1",
                        "entries": [
                            {
                                "id": "synthetic-routing-fixture-v1",
                                "file": shard.name,
                                "rights": "approved",
                                "split": "train",
                                "source_uri": "example:synthetic",
                                "rights_ref": "repo:synthetic-distillfall-fixture",
                                "review_ref": "review:synthetic-v1",
                                "sha256": shard_sha,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            staged_dir = work / "staged"
            stage_data(lock, file_hash(lock), src, staged_dir)
            staged_manifest = staged_dir / "manifest.json"
            staged_sha = file_hash(staged_manifest)

            # Build a review ledger matching the staged shard digest + a mismatched digest row
            rows = [json.loads(line) for line in REVIEW.read_text(encoding="utf-8").splitlines() if line.strip()]
            rows[0]["source_sha256"] = shard_sha
            rows[0]["review_ref"] = "review:synthetic-v1"
            # Leave rows[1] (ref-abstain) with its original mismatched source_sha256
            review_joined = work / "review_joined.jsonl"
            review_joined.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            # Bad staged manifest SHA fails closed
            with self.assertRaisesRegex(ValueError, "staged manifest"):
                build(
                    CANDIDATES,
                    review_joined,
                    digest(review_joined),
                    work / "bad_pin",
                    staged_manifest_path=staged_manifest,
                    staged_manifest_sha256="0" * 64,
                )
            self.assertFalse((work / "bad_pin").exists())

            # Matching row admits; mismatched source_sha256 is rejected as lineage_mismatch
            out = work / "joined"
            result = build(
                CANDIDATES,
                review_joined,
                digest(review_joined),
                out,
                staged_manifest_path=staged_manifest,
                staged_manifest_sha256=staged_sha,
            )
            self.assertEqual(result["admitted"], {"rows": 1, "roots": 1, "by_action": {"route": 1}})
            self.assertEqual(result["rejected"].get("lineage_mismatch"), 1)
            self.assertEqual(result["input_sha256"]["staged_manifest"], staged_sha)
            admitted_row = json.loads((out / "candidates_for_curate.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(admitted_row["distillfall"]["staged_manifest_sha256"], staged_sha)
            self.assertEqual(admitted_row["distillfall"]["review_ref"], "review:synthetic-v1")

    def test_cli_smoke(self) -> None:
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "draft"
            done = subprocess.run(
                [
                    sys.executable, "-m", "distillfall", "--review", str(REVIEW),
                    "--review-sha256", digest(REVIEW), "--candidates", str(CANDIDATES),
                    "--out", str(out),
                ],
                cwd=REPO,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(json.loads(done.stdout)["admitted"]["roots"], 2)
            self.assertFalse(json.loads((out / "manifest.json").read_text())["training_ready"])
