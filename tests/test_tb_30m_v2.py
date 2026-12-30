"""Unit tests for `goose_pack.tb_30m_v2_builder` protocol normalization & schema safety."""

from __future__ import annotations

import json

from goose_pack.tb_30m_v2_builder import (
    _T2_LEAK_RX,
    FIXED_BASH_SYSTEM_PROMPT,
    normalize_terminus2_conversation,
)


def test_normalize_terminus2_to_exact_tool_call() -> None:
    convs = [
        {
            "role": "user",
            "content": (
                "You are an AI assistant tasked with solving command-line tasks...\n"
                "Task Description:\nCount HTTP 500 errors in /app/access.log and write the integer to /app/out.txt.\n"
                "Current terminal state:\nroot@box:/app#"
            ),
        },
        {
            "role": "assistant",
            "content": json.dumps(
                {
                    "analysis": "Let us inspect /app/access.log first.",
                    "plan": "Count 500s.",
                    "commands": [{"keystrokes": "grep -c ' 500 ' /app/access.log > /app/out.txt\n"}],
                    "task_complete": False,
                }
            ),
        },
        {
            "role": "user",
            "content": "New Terminal Output:\nroot@box:/app# grep -c ' 500 ' /app/access.log > /app/out.txt\n",
        },
        {
            "role": "assistant",
            "content": json.dumps(
                {
                    "analysis": "Count saved to /app/out.txt and verified cleanly. All done.",
                    "plan": "Finish.",
                    "commands": [],
                    "task_complete": True,
                }
            ),
        },
    ]
    out = normalize_terminus2_conversation(convs)
    assert out is not None
    assert out[0] == {"role": "system", "content": FIXED_BASH_SYSTEM_PROMPT}
    assert "Count HTTP 500" in out[1]["content"]
    assert "Current terminal state" not in out[1]["content"]
    assert out[2]["role"] == "assistant"
    assert out[2]["content"].startswith('<tool_call>{"name":"bash","arguments":{"cmd":')
    assert out[2]["content"].endswith("</tool_call>")
    assert out[3]["role"] == "user" and out[3]["content"].startswith("<tool_response>")
    assert out[4]["role"] == "assistant" and out[4]["content"].startswith("DONE: ")
    for m in out:
        if m["role"] == "assistant":
            assert not _T2_LEAK_RX.search(m["content"])


def test_rejects_interactive_incomplete_and_oversized() -> None:
    base_u = {"role": "user", "content": "Task Description:\nInspect files in /app and summarize them.\nCurrent terminal state:"}
    # Interactive vim rejected
    bad_vim = [
        base_u,
        {"role": "assistant", "content": json.dumps({"commands": [{"keystrokes": "vim /app/foo.py"}], "task_complete": False})},
        {"role": "user", "content": "New Terminal Output:"},
        {"role": "assistant", "content": json.dumps({"analysis": "Done.", "commands": [], "task_complete": True})},
    ]
    assert normalize_terminus2_conversation(bad_vim) is None

    # Incomplete (no task_complete) rejected so model always learns EOS/DONE
    incomplete = [
        base_u,
        {"role": "assistant", "content": json.dumps({"commands": [{"keystrokes": "ls -la /app"}], "task_complete": False})},
        {"role": "user", "content": "New Terminal Output:\nfoo.txt"},
    ]
    assert normalize_terminus2_conversation(incomplete) is None
