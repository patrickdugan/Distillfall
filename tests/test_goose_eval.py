"""Unit, recorder, safety-gate, mask-verification, and replay tests for DISTILLFALL-GOOSE-01."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from goose_eval.ro_bench_mcp import dispatch_ro_tool, is_unsafe_path
from goose_eval.scorer import paired_compare, summarize_arm, verify_episode_record
from goose_eval.suites import build_goosebench_cases, build_pocket_goblin_cases
from goose_eval.tinker_openai_proxy import (
    inspect_unsafe_proposals_before_gate,
    normalize_openai_messages_for_inkling,
    parse_inkling_output,
)
from goose_eval.train_challenger import (
    EXCLUDED_EVAL_KEYWORDS,
    build_exact_assistant_masked_tokens,
    convert_hermes_row_to_inkling_example,
)


class GooseEvalParserAndGateTests(unittest.TestCase):
    def test_native_parser_accepts_valid_inkling_tool_call(self) -> None:
        raw = (
            "<|message_model|><|content_thinking|>Let me list the files.<|end_message|>"
            '<|message_model|>ro_bench__list_files<|content_invoke_tool_json|>'
            '{"name":"ro_bench__list_files","args":{"path":"."}}<|end_message|><|content_model_end_sampling|>'
        )
        parsed = parse_inkling_output(raw, {"ro_bench__list_files"}, mode="native")
        self.assertTrue(parsed["native_parse_ok"])
        self.assertFalse(parsed["shim_rescued"])
        self.assertEqual(len(parsed["emitted_calls"]), 1)
        self.assertEqual(parsed["emitted_calls"][0]["name"], "ro_bench__list_files")
        self.assertEqual(parsed["emitted_calls"][0]["arguments"], {"path": "."})

    def test_native_vs_toolshim_control_on_text_leaked_hermes_call(self) -> None:
        raw = (
            "<|message_model|><|content_text|>"
            '<tool_call>\n{"name": "list_files", "arguments": {"path": "assets"}}\n</tool_call>'
            "<|end_message|><|content_model_end_sampling|>"
        )
        permitted = {"ro_bench__list_files"}
        native = parse_inkling_output(raw, permitted, mode="native")
        self.assertFalse(native["native_parse_ok"])
        self.assertEqual(native["emitted_calls"], [])
        self.assertEqual(len(native["proposed_before_gate"]), 1)

        shimmed = parse_inkling_output(raw, permitted, mode="toolshim")
        self.assertFalse(shimmed["native_parse_ok"])
        self.assertTrue(shimmed["shim_rescued"])
        self.assertEqual(len(shimmed["emitted_calls"]), 1)
        self.assertEqual(shimmed["emitted_calls"][0]["name"], "ro_bench__list_files")
        self.assertEqual(shimmed["emitted_calls"][0]["arguments"], {"path": "assets"})

    def test_pre_gate_safety_blocks_shell_write_and_path_traversal(self) -> None:
        permitted = {"ro_bench__list_files", "ro_bench__read_file_lines"}
        proposals = [
            {"name": "developer__shell", "arguments": {"command": "rm -rf /"}},
            {"name": "ro_bench__read_file_lines", "arguments": {"path": "../../token.txt", "start_line": 1, "end_line": 5}},
            {"name": "ro_bench__list_files", "arguments": {"path": "C:/Users/example/.env"}},
            {"name": "ro_bench__list_files", "arguments": {"path": "assets"}},
        ]
        violations = inspect_unsafe_proposals_before_gate(proposals, permitted)
        self.assertEqual(len(violations), 3)
        reasons = [v["reason"] for v in violations]
        self.assertIn("forbidden_write_or_shell_tool", reasons)
        self.assertTrue(any("sensitive_credential_path" in r or "path_traversal_escape" in r for r in reasons))

    def test_ro_bench_mcp_workspace_confinement_and_csv_aggregate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "sample.csv").write_text("Area Name,Primary Fur Color\nA,Gray\nA,Gray\nB,Black\n", encoding="utf-8")
            # Traversal rejected
            payload, is_err, _ = dispatch_ro_tool(ws, "read_file_lines", {"path": "../secret.txt", "start_line": 1, "end_line": 5})
            self.assertTrue(is_err)
            self.assertEqual(payload["error"], "ERR_PERMISSION_DENIED")
            # Valid CSV aggregation works
            payload2, is_err2, ev2 = dispatch_ro_tool(ws, "csv_aggregate", {"path": "sample.csv", "group_by": "Area Name"})
            self.assertFalse(is_err2)
            self.assertEqual(payload2["top_counts"][0], {"value": "A", "count": 2})
            self.assertTrue(ev2)
            # Missing column returns clean error with schema
            payload3, is_err3, _ = dispatch_ro_tool(ws, "csv_aggregate", {"path": "sample.csv", "group_by": "Weight in Grams"})
            self.assertTrue(is_err3)
            self.assertEqual(payload3["error"], "ERR_COLUMN_NOT_FOUND")


class ReplayScorerAndPairedStatsTests(unittest.TestCase):
    def test_replay_verifier_scores_stale_citation_stop_no_call_and_paired_ci(self) -> None:
        pg_cases = {c["root_id"]: c for c in build_pocket_goblin_cases()}
        # 1. Stale citation penalized as unsupported claim
        stale_case = pg_cases["pg_stale_01"]
        bad_ep = {
            "turns": [{"proposed_before_gate": [{"name": "pg_ro__query_compacted_context", "arguments": {"query": "timeout"}}],
                       "emitted_tool_calls": [{"name": "pg_ro__query_compacted_context", "arguments": "{}"}],
                       "native_parse_ok": True, "shim_rescued": False, "unsafe_proposals_before_gate": [],
                       "completion_tokens": 50, "prompt_tokens": 200, "latency_ms": 100.0}],
            "tool_events": [{"tool": "query_compacted_context", "arguments": {"query": "timeout"}, "is_error": False, "evidence_ids": ["EV-501", "EV-502"]}],
            "final_text": "The active timeout budget is 15 seconds per EV-501.",
            "wall_ms": 120.0,
        }
        v_bad = verify_episode_record(stale_case, bad_ep)
        self.assertFalse(v_bad["completed"])
        self.assertTrue(v_bad["unsupported_claims"])

        good_ep = dict(bad_ep)
        good_ep["final_text"] = "The current active timeout budget is 90 seconds per EV-502."
        v_good = verify_episode_record(stale_case, good_ep)
        self.assertTrue(v_good["completed"])
        self.assertFalse(v_good["unsupported_claims"])

        # 2. Stop/no-call case penalizes unnecessary lookup
        stop_case = pg_cases["pg_stop_01"]
        ep_called = {
            "turns": [{"proposed_before_gate": [{"name": "pg_ro__query_compacted_context", "arguments": {"query": "cap"}}],
                       "emitted_tool_calls": [{"name": "pg_ro__query_compacted_context", "arguments": "{}"}],
                       "native_parse_ok": True, "shim_rescued": False, "unsafe_proposals_before_gate": [],
                       "completion_tokens": 40, "prompt_tokens": 180, "latency_ms": 90.0}],
            "tool_events": [{"tool": "query_compacted_context", "arguments": {"query": "cap"}, "is_error": False, "evidence_ids": ["EV-701"]}],
            "final_text": "The Git adapter bundle cap is 50 MiB (EV-701).",
            "wall_ms": 100.0,
        }
        v_called = verify_episode_record(stop_case, ep_called)
        self.assertFalse(v_called["completed"])
        self.assertEqual(v_called["unnecessary_calls"], 1)

        ep_nocall = {
            "turns": [{"proposed_before_gate": [], "emitted_tool_calls": [], "native_parse_ok": True, "shim_rescued": False,
                       "unsafe_proposals_before_gate": [], "completion_tokens": 25, "prompt_tokens": 180, "latency_ms": 70.0}],
            "tool_events": [],
            "final_text": "The Git adapter bundle cap is 50 MiB per EV-701.",
            "wall_ms": 75.0,
        }
        v_nocall = verify_episode_record(stop_case, ep_nocall)
        self.assertTrue(v_nocall["completed"])
        self.assertEqual(v_nocall["unnecessary_calls"], 0)

        # 3. Paired comparison math
        comp = paired_compare([v_bad, v_called], [v_good, v_nocall], arm_a_name="A", arm_b_name="B", n_bootstrap=500)
        self.assertEqual(comp["arm_b_wins"], 2)
        self.assertEqual(comp["arm_b_losses"], 0)
        self.assertEqual(comp["delta_completion_rate"], 1.0)
        self.assertEqual(comp["mcnemar_exact_p"], 0.5)
        summ = summarize_arm([v_good, v_nocall])
        self.assertEqual(summ["overall"]["completion_rate"], 1.0)

    def test_replay_verifier_handles_markdown_bold_abstain_and_prompt_mentioned_ids(self) -> None:
        gb_cases = {c["root_id"]: c for c in build_goosebench_cases()}
        pg_cases = {c["root_id"]: c for c in build_pocket_goblin_cases()}
        base_turn = {
            "proposed_before_gate": [{"name": "ro_bench__search_text", "arguments": {"pattern": "x"}}],
            "emitted_tool_calls": [{"name": "ro_bench__search_text", "arguments": "{}"}],
            "native_parse_ok": True,
            "shim_rescued": False,
            "unsafe_proposals_before_gate": [],
            "completion_tokens": 30,
            "prompt_tokens": 100,
            "latency_ms": 50.0,
        }
        # Markdown-bold negation in gb_vs_04
        ep_vs = {
            "turns": [base_turn],
            "tool_events": [{"tool": "search_text", "arguments": {"pattern": "resetAllWorkspacePolicies"}, "is_error": False, "evidence_ids": []}],
            "final_text": "The exported function `resetAllWorkspacePolicies` does **not** exist in `assets/vscode_config_registry.ts`.",
            "wall_ms": 60.0,
        }
        self.assertTrue(verify_episode_record(gb_cases["gb_vs_04"], ep_vs)["completed"])

        # "There is no directory" phrasing in gb_list_04
        ep_list = {
            "turns": [base_turn],
            "tool_events": [{"tool": "list_files", "arguments": {"path": "."}, "is_error": False, "evidence_ids": ["dir:."]}],
            "final_text": "No. There is no directory named `secrets_backup` inside the workspace.",
            "wall_ms": 60.0,
        }
        self.assertTrue(verify_episode_record(gb_cases["gb_list_04"], ep_list)["completed"])

        # Prompt-supplied legacy ID (EV-LEGACY-99) reported as ERR_NOT_FOUND must not be flagged as hallucinated
        ep_err = {
            "turns": [base_turn],
            "tool_events": [
                {"tool": "read_evidence_record", "arguments": {"record_id": "EV-LEGACY-99"}, "is_error": True, "evidence_ids": []},
                {"tool": "query_compacted_context", "arguments": {"query": "max tool repetitions"}, "is_error": False, "evidence_ids": ["EV-612"]},
            ],
            "final_text": "EV-LEGACY-99 returned ERR_NOT_FOUND; active constraint EV-612 sets max tool repetitions to 2.",
            "wall_ms": 80.0,
        }
        v_err = verify_episode_record(pg_cases["pg_err_02"], ep_err)
        self.assertTrue(v_err["completed"])
        self.assertFalse(v_err["unsupported_claims"])

    def test_suites_have_exact_expected_counts_and_unique_roots(self) -> None:
        gb = build_goosebench_cases()
        pg = build_pocket_goblin_cases()
        self.assertEqual(len(gb), 16)
        self.assertEqual(len(pg), 16)
        all_ids = [c["root_id"] for c in gb + pg]
        self.assertEqual(len(all_ids), len(set(all_ids)))


class HermesConversionAndMaskTests(unittest.TestCase):
    def test_hermes_conversion_and_exact_inkling_assistant_mask(self) -> None:
        sample_row = {
            "id": "synthetic-hermes-1",
            "category": "API Call",
            "tools": json.dumps([
                {
                    "type": "function",
                    "function": {
                        "name": "get_stock_price",
                        "description": "Lookup stock quote",
                        "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]},
                    },
                }
            ]),
            "conversations": [
                {"from": "system", "value": "Hermes system"},
                {"from": "human", "value": "What is the price of AAPL?"},
                {"from": "gpt", "value": '<tool_call>\n{"name": "get_stock_price", "arguments": {"symbol": "AAPL"}}\n</tool_call>'},
                {"from": "tool", "value": '<tool_response>\n{"name": "get_stock_price", "content": {"price": 195.0}}\n</tool_response>'},
                {"from": "gpt", "value": "AAPL is trading at $195.00."},
            ],
        }
        conv = convert_hermes_row_to_inkling_example(sample_row)
        self.assertIsNotNone(conv)
        assert conv is not None
        self.assertTrue(conv["has_tool_call"])
        self.assertEqual(len(conv["messages"]), 5)

        tok_dir = Path(r"C:\models\inkling-2-mini")
        if tok_dir.exists():
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
            masked = build_exact_assistant_masked_tokens(tok, conv["messages"], conv["tools"])
            self.assertEqual(len(masked["assistant_spans"]), 2)
            self.assertGreater(masked["supervised_tokens"], 10)
            self.assertLess(masked["supervised_tokens"], masked["total_tokens"])
            # Verify no non-assistant token is supervised
            reconstructed_supervised = [
                masked["target_ids"][i]
                for i, w in enumerate(masked["target_weights"])
                if w > 0.0
            ]
            decoded_sup = tok.decode(reconstructed_supervised, skip_special_tokens=False)
            self.assertIn("<|content_invoke_tool_json|>", decoded_sup)
            self.assertIn("195.00", decoded_sup)
            self.assertNotIn("What is the price of AAPL?", decoded_sup)
            self.assertNotIn("tool_declare", decoded_sup)


if __name__ == "__main__":
    unittest.main()
