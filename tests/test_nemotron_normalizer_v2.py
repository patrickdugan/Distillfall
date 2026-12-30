"""Unit tests for `goose_pack.nemotron_normalizer_v2` (non-destructive heredoc chunking, think-JSON, interactive FP fix)."""

from __future__ import annotations

import json
import re
from typing import Any

from goose_pack.nemotron_normalizer_v2 import (
    expand_command_non_destructive,
    is_interactive_shell_command,
    normalize_terminus2_conversation_v2,
    parse_terminus2_json_v2,
)
from goose_pack.tb_30m_v2_builder import _T2_LEAK_RX


class _ApproxTok:
    """Fast deterministic char-based tokenizer proxy (1 token ~= 3 chars) for pure unit tests."""

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        n = max(1, (len(s) + 2) // 3)
        return [1] * n


def _reconstruct_heredoc_file(cmds: list[str]) -> str:
    """Simulate bash `cat > path << 'EOF'` / `cat >> path << 'EOF'` and verify exact byte preservation."""
    buf = ""
    rx = re.compile(r"cat\s+(>>?)\s+\S+\s+<<-?\s*['\"]?([A-Za-z0-9_]+)['\"]?\n(.*)\n\2$", re.DOTALL)
    for c in cmds:
        m = rx.search(c)
        if not m:
            continue
        op, _, body = m.group(1), m.group(2), m.group(3)
        if op == ">":
            buf = body + "\n"
        else:
            buf += body + "\n"
    return buf


def test_interactive_filter_ignores_heredoc_comments() -> None:
    py_script = (
        "cat > /app/sales.py << 'EOF'\n"
        "# Determine top 3 products with more than 5 units and less than 100\n"
        "top = ['a', 'b', 'c']\n"
        "print('top result:', top)\n"
        "EOF"
    )
    assert is_interactive_shell_command(py_script) is False
    assert is_interactive_shell_command("vim /app/foo.py") is True
    assert is_interactive_shell_command("ls && top -b -n 1") is True
    assert is_interactive_shell_command("less /app/log.txt") is True
    assert is_interactive_shell_command("C-c") is True


def test_parse_json_inside_think_block() -> None:
    raw = (
        "<think>\nWe found the bug.\n"
        '{"analysis":"fix modulo","commands":[{"keystrokes":"python3 /app/fix.py\\n","duration":0.2}],"task_complete":false}\n'
        "</think>\n\n"
    )
    obj, rec = parse_terminus2_json_v2(raw)
    assert obj is not None and rec is True
    assert obj["commands"][0]["keystrokes"] == "python3 /app/fix.py\n"


def test_heredoc_chunking_is_byte_exact_and_under_240_tok() -> None:
    tok = _ApproxTok()
    lines = [f"x_{i:02d} = {i} * 2  # compute top value #{i}" for i in range(45)]
    orig_body = "\n".join(lines)
    cmd = f"cd /app && cat > process.py << 'EOF'\n{orig_body}\nEOF && python3 process.py"
    cmds, chunked = expand_command_non_destructive(cmd, tok, max_asst_turn_tok=240, max_chunks=10)
    assert cmds is not None and chunked is True
    # Prefix `cd /app` and suffix `cd /app && python3 process.py` preserved
    assert cmds[0] == "cd /app"
    assert cmds[-1] == "cd /app && python3 process.py"
    # File bytes reconstructed identically!
    assert _reconstruct_heredoc_file(cmds) == orig_body + "\n"
    for c in cmds:
        tc = "<tool_call>" + json.dumps({"name": "bash", "arguments": {"cmd": c}}, separators=(",", ":")) + "</tool_call>"
        assert len(tok.encode(tc)) + 4 <= 240
        assert not _T2_LEAK_RX.search(tc)


def test_skips_empty_wait_polls_and_preserves_done_eos() -> None:
    tok = _ApproxTok()
    convs: list[dict[str, Any]] = [
        {"role": "user", "content": "Task Description:\nFix /app/demo.py and verify output.\nCurrent terminal state:"},
        {
            "role": "assistant",
            "content": "<think>\n" + json.dumps({"commands": [{"keystrokes": "python3 /app/demo.py\n"}], "task_complete": False}) + "\n</think>",
        },
        {"role": "user", "content": "New Terminal Output:\nrunning..."},
        {"role": "assistant", "content": json.dumps({"commands": [{"keystrokes": "", "duration": 5.0}], "task_complete": False})},
        {"role": "user", "content": "New Terminal Output:\nOK"},
        {"role": "assistant", "content": json.dumps({"analysis": "Verified demo.py passed.", "commands": [], "task_complete": True})},
    ]
    msgs, reason, meta = normalize_terminus2_conversation_v2(convs, tok)
    assert reason == "PASS" and msgs is not None
    assert meta["recovered_from_think"] == 1
    assert meta["skipped_empty_polls"] == 1
    assert msgs[-1]["role"] == "assistant" and msgs[-1]["content"].startswith("DONE: ")
    for m in msgs:
        if m["role"] == "assistant":
            assert "<think>" not in m["content"] and "</think>" not in m["content"]
            assert not _T2_LEAK_RX.search(m["content"])
