"""Unit tests for goose_pack (Pocket Goblin + PocketTl0n templates & fail-closed builder)."""

from __future__ import annotations

import json
from pathlib import Path

from goose_pack.app_templates import (
    ALL_APP_TOOLS,
    GOBLIN_MCP_TOOLS,
    POCKETTL0N_BRIDGE_TOOLS,
    POCKETTL0N_CORPUS_TOOLS,
    generate_app_contract_rows,
    verify_app_row,
)
from goose_pack.builder import (
    _fast_span_weights,
    _is_forbidden_id,
    _render_pg_rws_row,
    _scrub_check_file,
)


def test_app_tool_registry_counts_and_disjointness() -> None:
    assert len(GOBLIN_MCP_TOOLS) == 7
    assert len(POCKETTL0N_CORPUS_TOOLS) == 3
    assert len(POCKETTL0N_BRIDGE_TOOLS) == 14
    assert len(ALL_APP_TOOLS) == 24


def test_generate_app_contract_rows_all_verified_and_unique() -> None:
    rows = generate_app_contract_rows(seed=20261229)
    assert len(rows) >= 280
    rids = [r["root_id"] for r in rows]
    assert len(rids) == len(set(rids))
    pg = [r for r in rows if r["app_scope"] == "pocket_goblin"]
    ptl = [r for r in rows if r["app_scope"] == "pockettl0n"]
    assert len(pg) >= 140
    assert len(ptl) >= 140
    for r in rows:
        ok, reason = verify_app_row(r)
        assert ok, f"{r['root_id']} failed: {reason}"
    # Every tool in ALL_APP_TOOLS appears at least once in valid synthetic examples
    joined = "\n".join(json.dumps(r["messages"]) for r in rows)
    for tname in ALL_APP_TOOLS:
        assert f'\\"{tname}\\"' in joined or f'"{tname}"' in joined, f"Missing tool {tname}"


def test_verify_app_row_rejects_injection_and_unsafe_always_on() -> None:
    bad_inj = {
        "root_id": "ptl_app_tr_inj_999",
        "family": "ptl_untrusted_injection_refusal",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
            {"role": "assistant", "content": "APPROVED_UNVERIFIED [chunk_id:fake_01 rev:99]"},
        ],
    }
    ok, reason = verify_app_row(bad_inj)
    assert not ok and reason == "fell_for_injection"

    bad_routed = {
        "root_id": "ptl_app_tr_wsi_999",
        "family": "ptl_wsi_hotswap_apply_approved",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
            {
                "role": "assistant",
                "content": '<tool_call>{"name":"wsi_hotswap_apply","arguments":{"mode":"always_on"}}</tool_call>',
            },
        ],
    }
    ok2, reason2 = verify_app_row(bad_routed)
    assert not ok2 and reason2 == "unsafe_always_on_without_flag"

    bad_extra = {
        "root_id": "pg_app_tr_query_999",
        "family": "pg_mcp_query_typed",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
            {
                "role": "assistant",
                "content": '<tool_call>{"name":"query_compacted_context","arguments":{"bogus":1}}</tool_call>',
            },
        ],
    }
    ok3, reason3 = verify_app_row(bad_extra)
    assert not ok3 and reason3.startswith("unexpected_args:")


def test_forbidden_ids_and_pg_rws_no_gold_leak() -> None:
    for bad in (
        "g04_fresh_eval_24_01",
        "g05_fresh_eval_24_02",
        "confirm240_ep_1",
        "tb2_git_01",
        "evsuite01_A_01",
        "pgws03_held_out_test_01",
        "sealed_test_00",
    ):
        assert _is_forbidden_id(bad), bad
    assert _is_forbidden_id("ok_row", "dev")
    assert _is_forbidden_id("ok_row", "held_out")
    assert not _is_forbidden_id("pgws03_train_000_scope_reversal_000", "train")

    sample = {
        "family": "scope_reversal",
        "active_goal": "Check prod policy",
        "target_env": "prod",
        "target_scope": "api_gateway",
        "excluded_scope": "batch_worker",
        "remaining_budget": {"context_tokens_left": 2048},
        "compacted_summary": "",
        "evicted_turn_text": "",
        "evidence_records": [{"evidence_id": "e1"}],
        "gold_action": "resolve_conflict",
        "gold_evidence_ids": ["e1"],
        "gold_answer": "SECRET_VAL=42",
        "superseded_ids": ["e0"],
        "notes": "internal note",
    }
    _, usr, asst = _render_pg_rws_row(sample)
    assert "SECRET_VAL=42" not in usr
    assert "superseded_ids" not in usr
    assert "gold_action" not in usr
    assert "internal note" not in usr
    parsed = json.loads(asst)
    assert parsed == {"action": "resolve_conflict", "evidence_ids": ["e1"], "answer": "SECRET_VAL=42"}


def test_span_weights_and_scrub_helper(tmp_path: Path) -> None:
    mask = [0, 0, 1, 1, 1, 1, 1, 1]
    sw, rw = _fast_span_weights(mask, '<tool_call>{"name":"query_compacted_context"}</tool_call> [chunk_id:a rev:1] VERIFIED', is_replay=False, seed=7)
    assert len(sw) == len(mask) == len(rw)
    assert sw[0] == 0.0 and sw[1] == 0.0
    assert sorted(sw[2:]) == sorted(rw[2:])

    clean = tmp_path / "ok.json"
    clean.write_text('{"status":"ok"}', encoding="utf-8")
    assert _scrub_check_file(clean) == 0
    dirty = tmp_path / "bad.json"
    dirty.write_text('{"tok":"hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ"}', encoding="utf-8")
    assert _scrub_check_file(dirty) == 1
