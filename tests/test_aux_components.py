"""Offline deterministic tests for auxiliary benchmarks and teacher-trajectory audits."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from posttrain.aux_eval import (
    CROSS_DATASET_OVERLAPS,
    build_acbench_plan,
    build_aux_eval_suite_plan,
    build_llmcbench_plan,
    build_unicomp_plan,
    check_task_contamination,
    compare_aux_eval_arms,
    workflow_to_graph_list,
    workflow_to_node_list,
)
from posttrain.aux_registry import (
    AUXILIARY_BENCHMARKS,
    AUXILIARY_TEACHER_DATASETS,
    check_dataset_license_gate,
    export_aux_manifest,
    is_nemotron_external_stub,
)
from posttrain.cli import main as cli_main
from posttrain.openresearcher_audit import (
    assign_qid_group_splits,
    audit_openresearcher_row,
    audit_openresearcher_sample_file,
    detect_cross_seed_qid_duplicates,
    find_local_filesystem_paths,
)
from posttrain.repair_queue import _shingles


class AuxRegistryTests(unittest.TestCase):
    def test_exact_pinned_revisions_and_modality_distinction(self) -> None:
        self.assertEqual(AUXILIARY_BENCHMARKS["unicomp"]["commit"], "82d1a65006bfe4739c5a91fc3665fb570cc69f5e")
        self.assertEqual(AUXILIARY_BENCHMARKS["acbench"]["commit"], "5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3")
        self.assertEqual(AUXILIARY_BENCHMARKS["llmcbench"]["commit"], "69331951808c5e97899cb04f4b879431d7b6f739")
        for b in AUXILIARY_BENCHMARKS.values():
            self.assertTrue(b["exclude_from_training"])

        expected_ds = {
            "openresearcher": "1edca18c5d7c9c105762da4f3c5c2b83855b3c6e",
            "openthoughts3": "61bcf9d4eb38b30295efc2021227a63cc5bb34c8",
            "nemotron_post_training_v1": "74e23eb6f830fef4a9e96a92f6f6262214cbb9a8",
            "toolace": "6bda777c88d21e5a204703c1ee45597a8fa4f734",
            "agentinstruct": "e252cf78ced8a0ea5f62cfd591784cdbbddbac8a",
        }
        self.assertEqual(set(AUXILIARY_TEACHER_DATASETS.keys()), set(expected_ds.keys()))
        for key, sha in expected_ds.items():
            ds = AUXILIARY_TEACHER_DATASETS[key]
            self.assertEqual(ds["hf_revision"], sha)
            self.assertEqual(ds["modality"], "published_text_trajectory_only")
            self.assertFalse(ds["has_teacher_logits"])
            self.assertFalse(ds["has_activation_traces"])
            self.assertFalse(ds["training_ready"])
            self.assertFalse(ds["auto_download"])

    def test_agentinstruct_blocked_without_declared_license(self) -> None:
        ok, reason = check_dataset_license_gate("agentinstruct")
        self.assertFalse(ok)
        self.assertIn("rights_review_required", reason)
        ok_or, reason_or = check_dataset_license_gate("openresearcher")
        self.assertTrue(ok_or)
        self.assertEqual(reason_or, "declared_license:mit")

    def test_nemotron_empty_input_stub_filter(self) -> None:
        is_stub, reason = is_nemotron_external_stub({
            "category": "chat",
            "messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": "hi"}],
        })
        self.assertTrue(is_stub)
        self.assertIn("lmsys-chat-1m", reason)

        is_stub_code, reason_code = is_nemotron_external_stub({
            "category": "code",
            "messages": [{"role": "user", "content": "   "}, {"role": "assistant", "content": "pass"}],
        })
        self.assertTrue(is_stub_code)
        self.assertIn("OpenCodeReasoning-2", reason_code)

        is_stub_ok, _ = is_nemotron_external_stub({
            "category": "math",
            "messages": [{"role": "user", "content": "Solve 2x+3=7"}, {"role": "assistant", "content": "x=2"}],
        })
        self.assertFalse(is_stub_ok)

    def test_export_aux_manifest_policy_flags(self) -> None:
        doc = export_aux_manifest()
        self.assertTrue(doc["policy"]["eval_sets_excluded_from_training"])
        self.assertTrue(doc["policy"]["paid_judges_blocked_by_default"])
        self.assertTrue(doc["policy"]["bulk_downloads_disabled"])
        self.assertEqual(AUXILIARY_TEACHER_DATASETS["openresearcher"]["total_rows"], 97630)


class AuxEvalTests(unittest.TestCase):
    def test_unicomp_blocks_paid_trustllm_judge_by_default(self) -> None:
        plan = build_unicomp_plan("/models/aleph")
        rel = next(t for t in plan["tracks"] if t["track"] == "reliability")
        self.assertEqual(rel["status"], "blocked_paid_judge_default")
        self.assertEqual(rel["commands"], [])
        reasoning = next(t for t in plan["tracks"] if t["track"] == "reasoning")
        self.assertTrue(all("lighteval accelerate" in c for c in reasoning["commands"]))

    def test_acbench_and_llmcbench_plans_and_overlap_registry(self) -> None:
        ac = build_acbench_plan("/models/nanbeige", quantization="awq")
        self.assertEqual(len(ac["capabilities"]["workflow"]["tasks"]), 7)
        self.assertTrue(all("--quantization awq" in c for c in ac["capabilities"]["workflow"]["commands"]))
        self.assertIn("agentinstruct_vs_acbench", CROSS_DATASET_OVERLAPS)
        self.assertEqual(CROSS_DATASET_OVERLAPS["agentinstruct_vs_acbench"]["overlapping_tasks"], ["alfworld", "webshop", "os"])

        llmc = build_llmcbench_plan("/models/aleph", seqlen=1024)
        self.assertEqual({t["task"] for t in llmc["tasks"]}, {"mmlu", "mnli", "qnli", "wikitext2", "advglue", "truthfulqa", "flops"})
        suite = build_aux_eval_suite_plan("/models/aleph")
        self.assertEqual(suite["status"], "plan_only_external_runtime_required")
        self.assertTrue(suite["exclude_from_training"])

    def test_contamination_guard_and_safe_non_false_positive(self) -> None:
        self.assertFalse(check_task_contamination("alfworld")[0])
        self.assertFalse(check_task_contamination("global_mmlu_full_zh")[0])
        self.assertFalse(check_task_contamination("os")[0])
        self.assertTrue(check_task_contamination("my_os_repair_notes")[0])
        self.assertTrue(check_task_contamination("distillfall_custom_train")[0])

        blocked = [("eval_q1", _shingles("Summarize the exact statutory formula for K value"))]
        ok, reason = check_task_contamination("custom", "Summarize the exact statutory formula for K value", blocked_prompt_shingles=blocked)
        self.assertFalse(ok)
        self.assertIn("eval_prompt_overlap", reason)

    def test_acbench_workflow_parsers_and_paired_comparison(self) -> None:
        wf = "Node 1: Retrieve logs\nNode 2: Verify citation\nNode 3: Finish\nEdges: (START, 1), (1, 2), (2, 3), (3, END)"
        nodes = workflow_to_node_list(wf)
        self.assertEqual(nodes, ["Retrieve logs", "Verify citation"])
        graph = workflow_to_graph_list(wf)
        assert graph is not None
        self.assertEqual(graph["nodes"][0], "START")
        self.assertEqual(graph["nodes"][-1], "END")
        self.assertEqual(graph["edges"][0], (0, 1))
        self.assertEqual(graph["edges"][-1], (3, 4))
        self.assertEqual(workflow_to_node_list("not a workflow"), [])
        self.assertIsNone(workflow_to_graph_list("Node 1: Missing edges"))

        rows_a = [{"root_id": f"r{i}", "project_id": f"p{i%2}", "verified_exact": i < 2} for i in range(6)]
        rows_b = [{"root_id": f"r{i}", "project_id": f"p{i%2}", "verified_exact": i < 5} for i in range(6)]
        cmp_res = compare_aux_eval_arms(rows_a, rows_b, benchmark="acbench", task="worfbench")
        self.assertEqual(cmp_res["paired"]["b_wins"], 3)
        self.assertEqual(cmp_res["paired"]["a_wins"], 0)


class OpenResearcherAuditTests(unittest.TestCase):
    def test_local_fs_path_regex_ignores_urls(self) -> None:
        self.assertEqual(find_local_filesystem_paths("See https://example.org/home/alice/guide.html for info"), [])
        hits = find_local_filesystem_paths("Read /home/sample_user/mirage/data/wikitables/tables/t1.xlsx please")
        self.assertEqual(len(hits), 1)

    def test_row_audit_quarantines_local_path_and_flags_text_only(self) -> None:
        bad_row = {
            "qid": 0,
            "question": "Parse /home/sample_user/mirage/data/wikitables/tables/t1.xlsx and return the sum",
            "answer": "42",
            "status": "success",
            "error": None,
            "attempts": 1,
            "latency_s": 120.5,
            "messages": [
                {"role": "system", "channel": None, "content": "sys"},
                {"role": "assistant", "channel": "analysis", "recipient": "browser.search", "content": "query"},
                {"role": "tool", "channel": "analysis", "recipient": None, "content": "result"},
                {"role": "assistant", "channel": "final", "recipient": None, "content": "42"},
            ],
        }
        rec = audit_openresearcher_row(bad_row, config_name="seed_42")
        self.assertEqual(rec["disposition"], "quarantine")
        self.assertFalse(rec["has_teacher_logits"])
        self.assertFalse(rec["has_activation_traces"])
        self.assertEqual(rec["local_fs_path_count_question"], 1)
        self.assertIn("wikitables", rec["eval_or_source_hints"])
        # Ensure literal author path string was scrubbed from output dict
        self.assertNotIn("sample_user", json.dumps(rec))

        good_row = dict(bad_row, qid=1, question="Which treaty ended the conflict in 1814?")
        rec_good = audit_openresearcher_row(good_row, config_name="seed_42")
        self.assertEqual(rec_good["disposition"], "admit_pending_rights_and_qid_split")

    def test_cross_seed_qid_dedup_and_group_splits(self) -> None:
        dup = detect_cross_seed_qid_duplicates({
            "seed_42": [{"qid": 0}, {"qid": 1}],
            "seed_43": [{"qid": 0}, {"qid": 2}],
        })
        self.assertTrue(dup["requires_qid_group_split"])
        self.assertEqual(dup["n_shared_qids_across_configs"], 1)
        splits = assign_qid_group_splits([0, 1, 2, 0, 1], dev_fraction=0.2, test_fraction=0.2)
        self.assertEqual(set(splits.keys()), {"0", "1", "2"})
        self.assertTrue(all(v in {"train", "dev", "test"} for v in splits.values()))

    def test_sample_file_audit_and_cli_commands(self) -> None:
        sample = {
            "rows": [
                {
                    "row": {
                        "qid": 7,
                        "question": "Compare two archival census reports.",
                        "answer": "Report B",
                        "status": "success",
                        "error": None,
                        "attempts": 1,
                        "latency_s": 50.0,
                        "messages": [
                            {"role": "assistant", "channel": "analysis", "recipient": "browser.open", "content": "open"},
                            {"role": "assistant", "channel": "final", "recipient": None, "content": "Report B"},
                        ],
                    }
                }
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "sample.json"
            out_dir = Path(td) / "out"
            sp.write_text(json.dumps(sample), encoding="utf-8")
            rec = audit_openresearcher_sample_file(sp, config_name="seed_42")
            self.assertEqual(rec["sampled_rows"], 1)
            self.assertFalse(rec["has_teacher_logits"])
            self.assertEqual(cli_main(["aux-manifest", "--out", str(out_dir)]), 0)
            self.assertEqual(cli_main(["aux-eval-plan", "--out", str(out_dir)]), 0)
            self.assertEqual(cli_main(["audit-openresearcher", "--sample-json", str(sp), "--out", str(out_dir)]), 0)
            self.assertTrue((out_dir / "aux_components_manifest.json").is_file())
            self.assertTrue((out_dir / "aux_eval_plan.json").is_file())
            self.assertTrue((out_dir / "openresearcher_audit_receipt.json").is_file())


if __name__ == "__main__":
    unittest.main()
