"""Synthetic checks for the public decision layer, independent of WikiSearch."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import qualification as q
import qualification_stats as stats
from qualification_demo import decision, fixture


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.plan, self.ex, self.panel, _, self.run = fixture()
        self.plan["draws"] = 1000
        self.lock = self.freeze()
        self.expected = q.pin(self.lock)
        self.run["lock_sha256"] = self.expected
        self.obs = {r["root_id"]: r for r in self.run["rows"]}

    def freeze(self):
        return q.freeze(self.plan, self.ex, self.panel)

    def grade(self):
        return q.evaluate(
            self.plan, self.ex, self.panel, self.lock, self.expected, self.run
        )

    def refreeze(self):
        self.lock = self.freeze()
        self.expected = q.pin(self.lock)
        self.run["lock_sha256"] = self.expected

    def row(self, arm, i=0):
        return self.obs[self.panel[i]["arms"][arm]["root_id"]]

    def test_custody(self):
        for key, value in (
            ("family_id", "archive"),
            ("body_sha256", self.ex["bodies"][0]),
            ("split", "train"),
            ("split", "test"),
            ("split", "sealed"),
            ("question_form", "Retired WORDING, for ~!"),
        ):
            with (
                self.subTest(key=key),
                patch.dict(self.panel[0], {key: value}),
                self.assertRaises(ValueError),
            ):
                self.freeze()
        with (
            patch.dict(self.panel[1], {"case_id": self.panel[0]["case_id"]}),
            self.assertRaises(ValueError),
        ):
            self.freeze()
        with (
            patch.dict(self.panel[0]["arms"]["plain"], {"retrieved": ["archive"]}),
            self.assertRaises(ValueError),
        ):
            self.freeze()
        with (
            patch.dict(
                self.panel[0]["arms"]["positive"], {"form": "Retired wording for @"}
            ),
            self.assertRaises(ValueError),
        ):
            self.freeze()

    def test_budget_and_balance(self):
        with patch.dict(self.plan, {"max_calls": 229}), self.assertRaises(ValueError):
            self.freeze()
        self.assertEqual(self.lock["nonempty_inputs"], 230)
        with (
            patch.dict(self.plan, {"quotas": {"dispatch": 41}}),
            self.assertRaises(ValueError),
        ):
            self.freeze()
        for t in (
            {"unknown": 0},
            {"gain": float("nan")},
            {"min_supported": True},
            {"gain": -1},
        ):
            with (
                patch.dict(self.plan, {"thresholds": t}),
                self.assertRaises(ValueError),
            ):
                self.freeze()

    def test_pair_integrity(self):
        arms = self.panel[0]["arms"]
        for data in (
            {"input": "missing word"},
            {"input": arms["positive"]["input"]},
            {"form": ""},
            {"root_id": arms["scan"]["root_id"]},
            {"action": "route", "evidence_ids": ["ticket"]},
        ):
            with patch.dict(arms["swap"], data), self.assertRaises(ValueError):
                self.freeze()
        with (
            patch.dict(arms["other"], {"input": arms["witness"]["input"]}),
            self.assertRaises(ValueError),
        ):
            self.freeze()

    def test_immutable_plan_and_grader(self):
        for obj, data in (
            (self.plan, {"max_calls": 900}),
            (self.lock, {"families": 2}),
            (self.run, {"lock_sha256": q.pin("other")}),
            (self.ex, {"families": ["new"]}),
            (self.panel[0], {"question": "Edited?"}),
            (self.run["systems"], {"prior": q.pin("other")}),
        ):
            with patch.dict(obj, data), self.assertRaises(ValueError):
                self.grade()
        with (
            patch.object(q, "code_pin", return_value=q.pin("changed")),
            self.assertRaises(ValueError),
        ):
            self.grade()
        self.expected = "0" * 64
        with self.assertRaises(ValueError):
            self.grade()

    def test_exact_grid(self):
        rows = self.run["rows"]
        for changed in (rows[:-1], rows + [rows[0]], rows[1:] + [rows[1]]):
            with patch.dict(self.run, {"rows": changed}), self.assertRaises(ValueError):
                self.grade()
        old = self.grade()
        rows.reverse()
        new = self.grade()
        self.assertEqual(new["routes"], old["routes"])
        self.assertNotEqual(new["run_sha256"], old["run_sha256"])

    def test_forced_and_generated_stay_distinct(self):
        self.row("positive")["candidate"] = decision(False)
        self.row("witness")["candidate"] = decision(False)
        r = self.grade()
        self.assertEqual(r["forced"]["pair"]["candidate"]["success"], 40)
        self.assertEqual(r["generated"]["pair"]["candidate"]["success"], 39)
        self.assertEqual(r["generated"]["witness_retention"]["kept"], 39)
        self.row("positive")["forced"]["candidate"]["evidence_ids"] = ["other"]
        with self.assertRaises(ValueError):
            self.grade()

    def test_filter_and_stops(self):
        with (
            patch.dict(self.row("plain")["prior"], {"evidence_ids": ["invented"]}),
            self.assertRaises(ValueError),
        ):
            self.grade()
        self.row("plain")["stopped"] = False
        self.row("scan")["stopped"] = False
        self.assertEqual(self.grade()["termination"]["success"], 39)

    def test_empty_is_not_an_answer(self):
        r = self.grade()["routes"]["scan"]
        self.assertEqual((r["empty"], r["visible_refusal"]["candidate"]["n"]), (10, 10))
        self.assertEqual(r["refusal"]["candidate"]["success"], 20)
        self.assertEqual(r["task"]["candidate"]["passes"]["success"], 16)
        self.assertEqual(r["policy"]["candidate"]["success"], 36)
        self.assertEqual(r["nats"]["tokens"], 60)
        self.row("scan", 2)["prior"] = decision(True)
        with self.assertRaises(ValueError):
            self.grade()

    def test_no_supported_cases(self):
        for c in self.panel:
            a = c["arms"]["scan"]
            a.update(decision(False), input="")
            self.obs[a["root_id"]].update({s: decision(False) for s in q.SYSTEMS})
        self.refreeze()
        r = self.grade()
        self.assertFalse(r["checks"]["scan_size"])
        self.assertFalse(r["checks"]["scan_accuracy"])
        self.assertIsNone(
            r["routes"]["scan"]["supported_accuracy"]["candidate"]["estimate"]
        )
        self.assertIsNone(
            r["routes"]["scan"]["visible_refusal"]["candidate"]["wilson95"]
        )
        self.assertEqual(r["decision"], "HOLD_WRITER")

    def test_loss_cannot_override_behavior(self):
        r = self.grade()
        m = r["routes"]["plain"]
        self.assertEqual(m["nats"]["delta"], -0.5)
        self.assertTrue(m["loss_down_task_down"])
        self.assertEqual(m["matched_coverage"]["candidate"]["actual_routed_count"], 16)
        self.assertFalse(r["checks"]["plain_accuracy"])
        self.assertEqual(r["decision"], "HOLD_WRITER")
        self.assertFalse(r["training_ready"])
        for value in (
            "private-root",
            "private-source",
            "private-case",
            "Team 0",
            "assign",
            "neighbor-",
        ):
            self.assertNotIn(value, json.dumps(r))

    def test_invalid_loss_and_alignment(self):
        a = self.row("plain")["candidate"]
        for data in (
            {"target_tokens": 3},
            {"target_mask": [0, 2, 1]},
            {"nll_nats": float("inf")},
            {"target_tokens_sha256": "0" * 64},
            {"route_confidence": float("nan")},
        ):
            with patch.dict(a, data), self.assertRaises(ValueError):
                self.grade()
        a["target_mask"] = [1, 0, 1]
        r = self.grade()
        self.assertEqual(r["routes"]["plain"]["nats"]["reason"], "target_mismatch")
        self.assertFalse(r["checks"]["plain_alignment"])

    def test_macro_vs_token_weighting(self):
        for side in ("prior", "candidate"):
            self.row("plain")[side].update(target_tokens=3, target_mask=[1, 1, 1])
        self.assertAlmostEqual(
            self.grade()["routes"]["plain"]["nats"]["delta"], -40 / 81
        )

    def test_review_only_even_if_all_pass(self):
        for c in self.panel:
            for k in self.plan["routes"]:
                r = self.obs[c["arms"][k]["root_id"]]
                r["candidate"] = r["prior"].copy()
        report = self.grade()
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(report["decision"], "READY_FOR_INDEPENDENT_REVIEW")
        self.assertFalse(report["training_ready"])

    def test_generated_only(self):
        self.plan["forced"] = False
        self.refreeze()
        for r in self.run["rows"]:
            r.pop("forced", None)
        report = self.grade()
        self.assertNotIn("forced", report)
        self.assertEqual(
            report["generated"]["pair"]["prior_to_candidate"]["fail_pass"], 14
        )

    def test_clusters_and_small_samples(self):
        m = stats.paired([1, 0, 0, 1], [0, 1, 1, 1], [1, 1, 2, 2], 1000)
        self.assertEqual(
            [m[k] for k in ("pass_pass", "pass_fail", "fail_pass", "fail_fail")],
            [1, 1, 2, 0],
        )
        self.assertEqual((m["clusters"], m["discordant_clusters"]), (2, 2))
        self.assertEqual(m["ci95"], [0, 0.5])
        self.assertIsNone(stats.paired([0, 0], [1, 1], [1, 1], 1000)["ci95"])
        self.panel[2]["arms"]["plain"]["retrieved"].append(self.panel[0]["family_id"])
        self.assertEqual(
            len(set(stats.components(self.panel, self.plan["routes"]))), 19
        )

    def test_support_minimum_counts_independent_families(self):
        self.panel[0]["family_id"] = self.panel[2]["family_id"]
        self.refreeze()
        report = self.grade()
        self.assertEqual(report["routes"]["plain"]["supported"], 20)
        self.assertEqual(report["routes"]["plain"]["supported_families"], 19)
        self.assertFalse(report["checks"]["plain_size"])
        self.assertEqual(
            report["routes"]["plain"]["task_transitions"]["prior_to_candidate"][
                "pass_fail"
            ],
            4,
        )

    def test_cli_and_replay(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            path = Path(temp)
            flags = []
            for key, x in (
                ("plan", self.plan),
                ("excluded", self.ex),
                ("panel", self.panel),
                ("run", self.run),
            ):
                (path / key).write_text(json.dumps(x), encoding="utf8")
                if key != "run":
                    flags.extend(["--" + key, str(path / key)])
            freeze = ["freeze", *flags, "--out", str(path / "lock")]
            q.main(freeze)
            with self.assertRaises(SystemExit):
                q.main(freeze)
            flags.extend(
                [
                    "--run",
                    str(path / "run"),
                    "--lock",
                    str(path / "lock"),
                    "--lock-sha256",
                    self.expected,
                ]
            )
            q.main(["score", *flags, "--out", str(path / "report")])
            verify = ["verify", *flags, "--report", str(path / "report")]
            q.main(verify)
            (path / "report").write_text("{}", encoding="utf8")
            with self.assertRaises(SystemExit):
                q.main(verify)
            (path / "plan").write_text('{"key":0,"key":1}', encoding="utf8")
            with self.assertRaises(ValueError):
                q.read(path / "plan")
