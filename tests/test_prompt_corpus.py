"""Synthetic unit tests for prompt_corpus parser, safety gate, schema, and free-tier queue guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prompt_corpus.inky_queue import build_queue_items, load_completed_job_ids, verify_free_route
from prompt_corpus.parser import (
    CorpusIndexer,
    parse_agy_transcript_stream,
    parse_claude_session_stream,
    parse_codex_session_stream,
)
from prompt_corpus.safety import classify_prompt, sanitize_for_api
from prompt_corpus.schema import FREE_INKY_MODEL_ID, validate_manifest_row


def test_codex_parser_filters_boilerplate_and_assistant():
    lines = [
        json.dumps({"type": "session_meta", "payload": {"id": "sess-codex-1"}}),
        json.dumps(
            {
                "type": "response_item",
                "ordinal": 1,
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "<codex_internal_context>sys</codex_internal_context>"}],
                },
            }
        ),
        json.dumps(
            {
                "type": "response_item",
                "ordinal": 2,
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "# AGENTS.md instructions\n<INSTRUCTIONS>rules</INSTRUCTIONS>"}],
                },
            }
        ),
        json.dumps(
            {
                "type": "response_item",
                "ordinal": 3,
                "payload": {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "Developer note"}],
                },
            }
        ),
        json.dumps(
            {
                "type": "response_item",
                "ordinal": 4,
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Assistant reply"}],
                },
            }
        ),
        json.dumps(
            {
                "type": "response_item",
                "ordinal": 5,
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Explain how Rust ownership prevents data races in concurrent iterators.",
                        }
                    ],
                },
            }
        ),
        json.dumps(
            {
                "type": "response_item",
                "ordinal": 6,
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Can you give a short example of that?"}],
                },
            }
        ),
    ]
    turns = list(
        parse_codex_session_stream(
            iter(lines),
            source_kind="codex_session",
            source_file_sha256="abc123",
            source_relpath="rollout.jsonl",
            fallback_session_id="fallback",
        )
    )
    assert len(turns) == 2
    assert turns[0].session_id == "sess-codex-1"
    assert "Rust ownership" in turns[0].text
    assert "short example" in turns[1].text


def test_claude_parser_filters_meta_sidechain_and_tool_results():
    lines = [
        json.dumps(
            {
                "type": "user",
                "sessionId": "sess-cl-1",
                "uuid": "u1",
                "isMeta": True,
                "message": {"role": "user", "content": "Injected meta text"},
            }
        ),
        json.dumps(
            {
                "type": "user",
                "sessionId": "sess-cl-1",
                "uuid": "u2",
                "isSidechain": True,
                "message": {"role": "user", "content": "Subagent prompt should be skipped"},
            }
        ),
        json.dumps(
            {
                "type": "user",
                "sessionId": "sess-cl-1",
                "uuid": "u3",
                "message": {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]},
            }
        ),
        json.dumps(
            {
                "type": "user",
                "sessionId": "sess-cl-1",
                "uuid": "u4",
                "message": {
                    "role": "user",
                    "content": "Compare merge sort and timsort stability and worst-case memory usage.",
                },
            }
        ),
    ]
    turns = list(
        parse_claude_session_stream(
            iter(lines),
            source_kind="claude_project",
            source_file_sha256="def456",
            source_relpath="claude.jsonl",
            fallback_session_id="fb",
        )
    )
    assert len(turns) == 1
    assert turns[0].turn_id == "u4"
    assert "merge sort" in turns[0].text


def test_agy_parser_extracts_user_request_only():
    lines = [
        json.dumps(
            {
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "step_index": 0,
                "content": (
                    "<USER_REQUEST>\nSummarize the differences between B-trees and LSM-trees for write-heavy workloads.\n"
                    "</USER_REQUEST>\n<ADDITIONAL_METADATA>time</ADDITIONAL_METADATA>"
                ),
            }
        ),
        json.dumps({"type": "PLANNER_RESPONSE", "source": "MODEL", "content": "ignored"}),
        json.dumps({"type": "USER_INPUT", "source": "SYSTEM", "content": "ignored"}),
    ]
    turns = list(
        parse_agy_transcript_stream(
            iter(lines),
            source_kind="agy_transcript",
            source_file_sha256="ghi789",
            source_relpath="t.jsonl",
            session_id="agy-1",
        )
    )
    assert len(turns) == 1
    assert "ADDITIONAL_METADATA" not in turns[0].text
    assert turns[0].text.startswith("Summarize the differences")


def test_safety_gate_holds_sensitive_and_clears_safe():
    ok = classify_prompt(
        "Design a clean Python unit test strategy for a deterministic JSONL parser with streaming I/O.",
        is_head=True,
    )
    assert ok.status == "cleared"
    assert ok.lane == "head_primary"

    assert "credential_or_secret" in classify_prompt(
        "Please rotate this API key sk-1234567890abcdefghij in the config file.", is_head=True
    ).reasons
    assert "pii_or_client_data" in classify_prompt(
        "Review Basche 2024 Form 5471 tax return deductions for client filing.", is_head=True
    ).reasons
    assert "private_code_or_local_path" in classify_prompt(
        "This is from our private repo and is confidential NDA material.", is_head=True
    ).reasons
    # Local path and SHA-256 digest are sanitized in blueprints rather than hard-blocking benign prompts
    benign_with_path = r"Read C:\Users\alice\Documents\notes.md and verify sha256 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef."
    assert classify_prompt(benign_with_path, is_head=True).status == "cleared"
    sanitized = sanitize_for_api(benign_with_path)
    assert "<LOCAL_PATH>" in sanitized
    assert "<HASH64>" in sanitized
    assert "alice" not in sanitized
    assert "0123456789abcdef" not in sanitized
    assert "exploit_or_intrusion" in classify_prompt(
        "Write a buffer overflow exploit with a reverse shell payload for this service.", is_head=True
    ).reasons
    assert "cryptanalysis" in classify_prompt(
        "Implement Pollard's rho discrete log attack to break this elliptic curve key.", is_head=True
    ).reasons
    assert "third_party_model_output" in classify_prompt(
        "Claude said: here is a complete implementation of the module, please verify it.", is_head=True
    ).reasons
    assert "non_self_contained_followup" in classify_prompt("Yes, go ahead and push it.", is_head=False).reasons


def test_indexer_dedup_provenance_and_resume(tmp_path: Path):
    out = tmp_path / "staging"
    indexer = CorpusIndexer(out)

    f1 = tmp_path / "s1.jsonl"
    f1.write_text(
        "\n".join(
            [
                json.dumps({"type": "session_meta", "payload": {"id": "sess-A"}}),
                json.dumps(
                    {
                        "type": "response_item",
                        "ordinal": 1,
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": "Compare SQLite WAL mode versus rollback journal mode for concurrent readers.",
                                }
                            ],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "response_item",
                        "ordinal": 2,
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "Fix it now."}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    f2 = tmp_path / "s2.jsonl"
    # Mirror of the head prompt in another session
    f2.write_text(
        "\n".join(
            [
                json.dumps({"type": "session_meta", "payload": {"id": "sess-B"}}),
                json.dumps(
                    {
                        "type": "response_item",
                        "ordinal": 1,
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": "Compare SQLite WAL mode versus rollback journal mode for concurrent readers.",
                                }
                            ],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with (
        indexer.manifest_path.open("a", encoding="utf-8") as mf,
        indexer.blueprints_path.open("a", encoding="utf-8") as bf,
        indexer.processed_path.open("a", encoding="utf-8") as pf,
    ):
        indexer.index_file(f1, source_kind="codex_session", manifest_fh=mf, blueprint_fh=bf, processed_fh=pf)
        indexer.index_file(f2, source_kind="codex_session", manifest_fh=mf, blueprint_fh=bf, processed_fh=pf)

    rows = [json.loads(line) for line in indexer.manifest_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    for r in rows:
        validate_manifest_row(r)
    assert rows[0]["is_head"] is True
    assert rows[0]["safety_status"] == "cleared"
    assert rows[1]["is_head"] is False
    assert rows[1]["parent_head_id"] == rows[0]["row_id"]
    assert "non_self_contained_followup" in rows[1]["hold_reasons"]
    assert rows[2]["duplicate_of"] == rows[0]["row_id"]
    assert "duplicate_exact_prompt" in rows[2]["hold_reasons"]

    # Resume skips already-processed files
    indexer2 = CorpusIndexer(out)
    with (
        indexer2.manifest_path.open("a", encoding="utf-8") as mf,
        indexer2.blueprints_path.open("a", encoding="utf-8") as bf,
        indexer2.processed_path.open("a", encoding="utf-8") as pf,
    ):
        emitted = indexer2.index_file(
            f1, source_kind="codex_session", manifest_fh=mf, blueprint_fh=bf, processed_fh=pf
        )
    assert emitted == 0
    assert indexer2.counts["files_skipped_resumed"] == 1


def test_inky_queue_free_route_guard_and_stable_job_ids(tmp_path: Path):
    verify_free_route(FREE_INKY_MODEL_ID, paid_fallback_allowed=False)
    with pytest.raises(ValueError):
        verify_free_route("thinkingmachines/Inkling-2-Mini", paid_fallback_allowed=False)
    with pytest.raises(ValueError):
        verify_free_route(FREE_INKY_MODEL_ID, paid_fallback_allowed=True)

    bp = tmp_path / "blueprints.jsonl"
    bp.write_text(
        json.dumps(
            {
                "row_id": "r1",
                "is_head": True,
                "parent_head_id": None,
                "lane": "head_primary",
                "prompt": "Explain idempotency keys in HTTP APIs.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    items1 = build_queue_items(bp, lanes=("head_primary",))
    items2 = build_queue_items(bp, lanes=("head_primary",))
    assert len(items1) == 1
    assert items1[0]["job_id"] == items2[0]["job_id"]

    rec = tmp_path / "receipts.jsonl"
    rec.write_text(json.dumps({"job_id": items1[0]["job_id"], "status": "completed"}) + "\n", encoding="utf-8")
    assert items1[0]["job_id"] in load_completed_job_ids(rec)
