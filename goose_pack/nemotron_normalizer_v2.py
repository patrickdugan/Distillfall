"""Non-destructive AST/heredoc-aware `terminus-2` -> `<tool_call>` bash normalizer (v2).

Fixes the 4 root-cause false-rejection bugs measured on `nvidia/Nemotron-Terminal-Corpus`
(which caused `tb_30m_v2_builder` to reject 98.8% of Nemotron rows, leaving `ot_v1_bash_norm`
at 79.0% of external terminal supervised tokens in `Scale-04 v2`):

  1. **Heredoc-aware interactive command filter:** checks `vim`/`nano`/`less`/`more`/`top`/`htop`
     ONLY at shell command positions outside heredoc bodies (previously Python comments like
     `# Determine top product` or `top = [...]` were falsely rejected).
  2. **JSON-inside-`<think>` extraction:** when text after `</think>` is empty or non-JSON,
     recovers the last valid JSON dict containing `"commands"` or `"task_complete"` inside
     `<think>...</think>` without ever leaking `<think>` tags into output.
  3. **Atomic multi-command splitting & empty wait-poll skipping:** splits batched `commands`
     arrays sequentially instead of rejecting `len > 8` or `&&`-overflowing past `760` chars,
     and skips `{"keystrokes": "", "duration": ...}` polling turns.
  4. **Non-destructive line-boundary heredoc chunking (`max_asst_turn_tok <= 240`):** splits long
     `cat > <path> << 'EOF'...EOF` writes into byte-preserving `>` + `>>` chunks so every single
     `<tool_call>` turn stays strictly inside deployment `max_new=256` without losing bytes!

All safety gates (`security/*` exclusion, TB2/TBLite/eval blocklists, zero `terminus-2` keys,
zero `<think>` leaks, mandatory `DONE:` EOS stop) remain strictly enforced.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from goose_pack.tb_30m_v2_builder import (
    FIXED_BASH_SYSTEM_PROMPT,
    MAX_ASST_TURN_TOKENS,
    MAX_OBS_CHARS,
    _T2_LEAK_RX,
    _clean_observation,
    _first_sentence,
)

MAX_TASK_DESC_CHARS = 6000
MAX_HEREDOC_CHUNKS = 10
MAX_NON_HEREDOC_CMD_CHARS = 760
MAX_ATOMIC_CMDS_PER_STEP = 16

_THINK_BLOCK_RX = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_THINK_STRIP_RX = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

# Fast linear-time heredoc body stripper (avoids regex backtracking on large scripts)
_HEREDOC_OPEN_RX = re.compile(r"<<-?[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1[^\n]*\n")


def strip_heredoc_bodies(cmd_str: str) -> str:
    """Replace heredoc bodies with empty placeholders in O(N) time for command-position inspection."""
    if "<<" not in cmd_str:
        return cmd_str
    parts: list[str] = []
    pos = 0
    n = len(cmd_str)
    while pos < n:
        m = _HEREDOC_OPEN_RX.search(cmd_str, pos)
        if not m:
            parts.append(cmd_str[pos:])
            break
        parts.append(cmd_str[pos : m.end()])
        delim = m.group(2)
        body_start = m.end()
        # Find closing delimiter on its own line
        line_pos = body_start
        closed_at = -1
        while line_pos < n:
            nl = cmd_str.find("\n", line_pos)
            line_end = n if nl < 0 else nl
            if cmd_str[line_pos:line_end].strip() == delim:
                parts.append(cmd_str[line_pos:line_end])
                closed_at = line_end
                break
            if nl < 0:
                break
            line_pos = nl + 1
        if closed_at < 0:
            parts.append(cmd_str[body_start:])
            break
        pos = closed_at
    return "".join(parts)


_CAT_HDR_RX = re.compile(
    r"(?:^|&&|;|\n)[ \t]*cat[ \t]+(?:"
    r"(?P<redir1>>>?)[ \t]*(?P<path1>[^ \t\n;&|]+)[ \t]+<<-?[ \t]*(?P<q1>['\"]?)(?P<delim1>[A-Za-z_][A-Za-z0-9_]*)(?P=q1)"
    r"|"
    r"<<-?[ \t]*(?P<q2>['\"]?)(?P<delim2>[A-Za-z_][A-Za-z0-9_]*)(?P=q2)[ \t]*(?P<redir2>>>?)[ \t]*(?P<path2>[^ \t\n;&|]+)"
    r")[ \t]*\n"
)


def _parse_single_heredoc_write(cmd_str: str) -> dict[str, str] | None:
    """Linear-time parser for `prefix cat > path << 'EOF'\\nbody\\nEOF suffix`."""
    if "<<" not in cmd_str or "cat " not in cmd_str:
        return None
    m = _CAT_HDR_RX.search(cmd_str)
    if not m:
        return None
    delim = m.group("delim1") or m.group("delim2")
    redir = m.group("redir1") or m.group("redir2") or ">"
    path = m.group("path1") or m.group("path2") or ""
    quote = m.group("q1") if m.group("delim1") else (m.group("q2") or "")
    prefix_raw = cmd_str[: m.start()].rstrip()
    # Keep trailing separator if matched `&&`, `;`, or `\n` at start of m.group(0)
    sep_match = re.match(r"^[ \t]*(&&|;|\n)", m.group(0))
    if sep_match:
        prefix_raw = (prefix_raw + " " + sep_match.group(1)).strip()
    elif prefix_raw:
        return None
    body_start = m.end()
    n = len(cmd_str)
    line_pos = body_start
    while line_pos < n:
        nl = cmd_str.find("\n", line_pos)
        line_end = n if nl < 0 else nl
        line_text = cmd_str[line_pos:line_end].strip()
        if line_text == delim or re.match(rf"^{re.escape(delim)}[ \t]*(?:&&|;)", line_text):
            body = cmd_str[body_start : line_pos - 1] if line_pos > body_start else ""
            tail_same_line = line_text[len(delim) :].strip()
            tail_next = cmd_str[line_end:].strip()
            after_delim = (tail_same_line + ("\n" + tail_next if tail_next else "")).strip()
            return {
                "prefix": prefix_raw,
                "redir": redir,
                "path": path,
                "quote": quote,
                "delim": delim,
                "body": body,
                "suffix": after_delim,
            }
        if nl < 0:
            break
        line_pos = nl + 1
    return None


# Interactive/control sequences checked strictly outside heredoc bodies.
_CTRL_BAD_RX = re.compile(r"(?:\bC-c\b|\bC-d\b|\bC-z\b|\bEscape\b)")
_INTERACTIVE_CMD_POS_RX = re.compile(
    r"(?:^|[;&|()]|\n)[ \t]*(?:sudo[ \t]+)?(?:vim|nvim|nano|emacs|less|more|top|htop|man|watch)(?=[ \t]|$)"
)

_CD_PREFIX_RX = re.compile(r"(?:^|&&|;)[ \t]*cd[ \t]+([^;&|\n]+)")
_SHELL_SPLIT_AND_RX = re.compile(r"[ \t]*&&[ \t]*")


def _extract_last_t2_dict(text: str) -> dict[str, Any] | None:
    """Scan `text` using JSONDecoder.raw_decode to return the last dict with commands/task_complete."""
    dec = json.JSONDecoder(strict=False)
    found: dict[str, Any] | None = None
    i = 0
    n = len(text)
    while i < n:
        pos = text.find("{", i)
        if pos < 0:
            break
        try:
            obj, end = dec.raw_decode(text, pos)
            if isinstance(obj, dict) and ("commands" in obj or "task_complete" in obj):
                found = obj
            i = max(pos + 1, end)
        except json.JSONDecodeError:
            i = pos + 1
    return found


def parse_terminus2_json_v2(raw: str) -> tuple[dict[str, Any] | None, bool]:
    """Return `(parsed_dict, recovered_from_think)`. Never leaks `<think>` tags."""
    s_full = raw or ""
    after = _THINK_STRIP_RX.sub("", s_full).strip()
    if after.startswith("```"):
        after = re.sub(r"^```(?:json)?\s*|\s*```$", "", after).strip()
    if after:
        try:
            obj = json.loads(after, strict=False)
            if isinstance(obj, dict) and ("commands" in obj or "task_complete" in obj):
                return obj, False
        except json.JSONDecodeError:
            obj = _extract_last_t2_dict(after)
            if obj is not None:
                return obj, False

    # Fallback: valid terminus-2 JSON placed inside `<think>...</think>`!
    think_blocks = _THINK_BLOCK_RX.findall(s_full)
    for blk in reversed(think_blocks):
        obj = _extract_last_t2_dict(blk)
        if obj is not None:
            return obj, True
    return None, False


def is_interactive_shell_command(cmd_str: str) -> bool:
    """Check interactive/control sequences strictly outside heredoc file contents."""
    shell_only = strip_heredoc_bodies(cmd_str)
    if _CTRL_BAD_RX.search(shell_only):
        return True
    if _INTERACTIVE_CMD_POS_RX.search(shell_only):
        return True
    return False


def _pick_safe_delim(body: str, orig_delim: str, quote: str) -> str:
    lines = {ln.strip() for ln in body.splitlines()}
    if orig_delim not in lines:
        return f"{quote}{orig_delim}{quote}"
    for cand in ("__DG_EOF__", "__DG_EOF_2__", "PYEOF_DG", "ENDOFFILE_DG"):
        if cand not in lines:
            return f"{quote}{cand}{quote}"
    return f"{quote}__DG_EOF_999__{quote}"


def _tc_json(cmd_str: str) -> str:
    return (
        "<tool_call>"
        + json.dumps({"name": "bash", "arguments": {"cmd": cmd_str}}, ensure_ascii=False, separators=(",", ":"))
        + "</tool_call>"
    )


def _tc_fits(cmd_str: str, tok: Any, max_asst_turn_tok: int) -> bool:
    tc = _tc_json(cmd_str)
    if _T2_LEAK_RX.search(tc) or "<think>" in tc or "</think>" in tc:
        return False
    # Add +4 tokens margin for `<|im_end|>\n` (usually 2 tokens).
    return (len(tok.encode(tc, add_special_tokens=False)) + 4) <= max_asst_turn_tok


def expand_command_non_destructive(
    cmd_str: str,
    tok: Any,
    *,
    max_asst_turn_tok: int = MAX_ASST_TURN_TOKENS,
    max_chunks: int = MAX_HEREDOC_CHUNKS,
    _depth: int = 0,
) -> tuple[list[str] | None, bool]:
    """Expand a shell command into byte-equivalent `<tool_call>` commands each `<= max_asst_turn_tok`.

    Uses O(N) heredoc parsing + binary-search line-boundary chunking (`O(log lines)` tok calls/chunk).
    Returns `(list_of_commands_or_None, was_heredoc_chunked)`.
    """
    if _depth > 4:
        return None, False
    cmd = cmd_str.replace("\r\n", "\n").strip()
    if not cmd or is_interactive_shell_command(cmd):
        return None, False

    if len(cmd) <= MAX_NON_HEREDOC_CMD_CHARS and _tc_fits(cmd, tok, max_asst_turn_tok):
        return [cmd], False

    hd = _parse_single_heredoc_write(cmd)
    if hd is None:
        # Fast fail if non-heredoc command is obviously impossible without splitting
        if "<<" in cmd or "\n" in cmd or "'" in cmd or '"' in cmd:
            return None, False
        parts = [p.strip() for p in _SHELL_SPLIT_AND_RX.split(cmd) if p.strip()]
        if len(parts) <= 1 or len(parts) > MAX_ATOMIC_CMDS_PER_STEP:
            return None, False
        if all(_tc_fits(p, tok, max_asst_turn_tok) and not is_interactive_shell_command(p) for p in parts):
            return parts, False
        return None, False

    redir = hd["redir"]
    path = hd["path"]
    quote = hd["quote"]
    delim = hd["delim"]
    body = hd["body"]
    prefix_raw = hd["prefix"]
    suffix_raw = hd["suffix"]

    prefix_cmds: list[str] = []
    cd_part = ""
    if prefix_raw:
        if not re.search(r"(?:&&|;|\n)$", prefix_raw):
            return None, False
        cleaned_pref = re.sub(r"(?:&&|;|\n)+$", "", prefix_raw).strip()
        if cleaned_pref:
            cd_hits = _CD_PREFIX_RX.findall(cleaned_pref)
            if cd_hits and not path.startswith("/"):
                cd_part = f"cd {cd_hits[-1].strip()} && "
            if _tc_fits(cleaned_pref, tok, max_asst_turn_tok):
                prefix_cmds.append(cleaned_pref)
            else:
                return None, False

    suffix_cmds: list[str] = []
    if suffix_raw:
        cleaned_suf = re.sub(r"^(?:&&|;|\n)+", "", suffix_raw).strip()
        if cleaned_suf:
            if cd_part and not cleaned_suf.startswith("cd "):
                cleaned_suf = cd_part + cleaned_suf
            if len(cleaned_suf) <= MAX_NON_HEREDOC_CMD_CHARS and _tc_fits(cleaned_suf, tok, max_asst_turn_tok):
                suffix_cmds.append(cleaned_suf)
            else:
                sub_suf, _ = expand_command_non_destructive(
                    cleaned_suf,
                    tok,
                    max_asst_turn_tok=max_asst_turn_tok,
                    max_chunks=max(2, max_chunks - 2),
                    _depth=_depth + 1,
                )
                if sub_suf is None:
                    return None, False
                suffix_cmds.extend(sub_suf)

    # Check if the single unsplit heredoc fits verbatim when prefix/suffix split out
    lines = body.split("\n")
    safe_delim_tok = _pick_safe_delim(body, delim, quote)
    bare_delim = safe_delim_tok.strip("'\"")
    cand_prefix = cd_part if (not path.startswith("/") and cd_part) else ""

    def _mk_chunk(lo: int, hi: int, is_first: bool) -> str:
        op = redir if is_first else ">>"
        return f"{cand_prefix}cat {op} {path} << {safe_delim_tok}\n" + "\n".join(lines[lo:hi]) + f"\n{bare_delim}"

    chunks: list[str] = []
    pos = 0
    n_lines = len(lines)
    # Prefix char sums for fast char-length upper bound (<= max_asst_turn_tok * 5 chars)
    char_lim = max_asst_turn_tok * 6
    while pos < n_lines:
        is_first = len(chunks) == 0
        # Find max hi <= n_lines staying under coarse char_lim first
        acc = 0
        max_hi = pos
        while max_hi < n_lines and (acc <= char_lim or max_hi == pos):
            acc += len(lines[max_hi]) + 1
            max_hi += 1
        lo_k, hi_k = pos + 1, max_hi
        best = pos
        while lo_k <= hi_k:
            mid = (lo_k + hi_k) // 2
            if _tc_fits(_mk_chunk(pos, mid, is_first), tok, max_asst_turn_tok):
                best = mid
                lo_k = mid + 1
            else:
                hi_k = mid - 1
        if best == pos:
            return None, False
        chunks.append(_mk_chunk(pos, best, is_first))
        if len(chunks) > max_chunks:
            return None, False
        pos = best

    out_cmds = prefix_cmds + chunks + suffix_cmds
    return out_cmds, (len(chunks) > 1)


def _extract_task_desc_v2(raw_user0: str) -> str:
    txt = raw_user0 or ""
    idx = txt.find("Task Description:")
    if idx >= 0:
        txt = txt[idx + len("Task Description:") :]
    cut = txt.find("Current terminal state:")
    if cut >= 0:
        txt = txt[:cut]
    return txt.strip()


def normalize_terminus2_conversation_v2(
    convs: list[dict[str, Any]],
    tok: Any,
    *,
    max_asst_turn_tok: int = MAX_ASST_TURN_TOKENS,
    max_chunks: int = MAX_HEREDOC_CHUNKS,
    max_task_desc_chars: int = MAX_TASK_DESC_CHARS,
    stats: Counter[str] | None = None,
) -> tuple[list[dict[str, str]] | None, str, dict[str, Any]]:
    """Convert a `terminus-2` trace into exact Aleph `<tool_call>` ChatML turns (v2).

    Returns `(msgs_or_None, reason_tag, metadata)`.
    """
    if not convs or len(convs) < 3:
        return None, "too_few_turns", {}
    task_desc = _extract_task_desc_v2(str(convs[0].get("content") or ""))
    if len(task_desc) < 20 or len(task_desc) > max_task_desc_chars:
        return None, "task_desc_len", {}

    out: list[dict[str, str]] = [
        {"role": "system", "content": FIXED_BASH_SYSTEM_PROMPT},
        {"role": "user", "content": task_desc},
    ]
    n_bash_calls = 0
    saw_done = False
    n_recovered_think = 0
    n_chunked_cmds = 0
    n_skipped_empty_polls = 0
    pending_synthetic_ack = False

    def _emit_tool_calls(cmd_list: list[str], final_obs_later: bool) -> None:
        nonlocal n_bash_calls, pending_synthetic_ack
        for idx_c, cmd_s in enumerate(cmd_list):
            if pending_synthetic_ack:
                ack = {"rc": 0, "stdout": "", "stderr": "", "blocked": False}
                out.append(
                    {
                        "role": "user",
                        "content": f"<tool_response>{json.dumps(ack, ensure_ascii=False, separators=(',', ':'))}</tool_response>",
                    }
                )
                pending_synthetic_ack = False
            tc_str = _tc_json(cmd_s)
            if _T2_LEAK_RX.search(tc_str) or "<think>" in tc_str or "</think>" in tc_str:
                raise ValueError("Sanitization invariant violated")
            out.append({"role": "assistant", "content": tc_str})
            n_bash_calls += 1
            if idx_c < len(cmd_list) - 1 or not final_obs_later:
                pending_synthetic_ack = True

    i = 1
    while i < len(convs):
        m = convs[i]
        role = str(m.get("role") or m.get("from") or "").lower()
        content = str(m.get("content") or m.get("value") or "")
        if role in ("assistant", "gpt"):
            obj, rec_think = parse_terminus2_json_v2(content)
            if obj is None:
                return None, "json_parse_fail", {}
            if rec_think:
                n_recovered_think += 1
            cmds_raw = obj.get("commands") or []
            if cmds_raw:
                non_empty_cmds: list[str] = []
                for c in cmds_raw:
                    if not isinstance(c, dict):
                        return None, "cmd_not_dict", {}
                    ks = str(c.get("keystrokes") or "").replace("\r\n", "\n").strip()
                    if not ks:
                        n_skipped_empty_polls += 1
                        continue
                    non_empty_cmds.append(ks)
                if not non_empty_cmds:
                    # Pure wait-poll step (`{'keystrokes': '', 'duration': 5.0}`) — skip cleanly!
                    i += 1
                    continue
                if len(non_empty_cmds) > MAX_ATOMIC_CMDS_PER_STEP:
                    return None, "too_many_cmds", {}

                # Check if next message is a user observation so we attach it after the final atomic call.
                has_next_obs = (
                    i + 1 < len(convs)
                    and str(convs[i + 1].get("role") or convs[i + 1].get("from") or "").lower() in ("user", "human")
                )

                # Expand each raw command into byte-preserving <=240-tok `<tool_call>` commands
                expanded_all: list[str] = []
                for ks in non_empty_cmds:
                    # Keep short pairs batched only when both are simple non-heredoc commands and fit easily.
                    exp, was_ch = expand_command_non_destructive(
                        ks, tok, max_asst_turn_tok=max_asst_turn_tok, max_chunks=max_chunks
                    )
                    if exp is None:
                        reason = "interactive_cmd" if is_interactive_shell_command(ks) else "cmd_unsplit_gt_240"
                        return None, reason, {}
                    if was_ch:
                        n_chunked_cmds += 1
                    expanded_all.extend(exp)

                # Coalesce adjacent tiny non-heredoc commands so atomic traces stay concise (<= 240 tok).
                coalesced: list[str] = []
                for ec in expanded_all:
                    if (
                        coalesced
                        and "<<" not in coalesced[-1]
                        and "<<" not in ec
                        and "\n" not in coalesced[-1]
                        and "\n" not in ec
                        and len(coalesced[-1]) + len(ec) + 4 <= 220
                    ):
                        merged = f"{coalesced[-1]} && {ec}"
                        if _tc_fits(merged, tok, max_asst_turn_tok) and not is_interactive_shell_command(merged):
                            coalesced[-1] = merged
                            continue
                    coalesced.append(ec)

                try:
                    _emit_tool_calls(coalesced, final_obs_later=has_next_obs)
                except ValueError:
                    return None, "t2_leak", {}
            elif obj.get("task_complete"):
                if pending_synthetic_ack:
                    ack = {"rc": 0, "stdout": "", "stderr": "", "blocked": False}
                    out.append(
                        {
                            "role": "user",
                            "content": f"<tool_response>{json.dumps(ack, ensure_ascii=False, separators=(',', ':'))}</tool_response>",
                        }
                    )
                    pending_synthetic_ack = False
                summary = _first_sentence(str(obj.get("analysis") or obj.get("plan") or "Task verified complete."))
                done_msg = f"DONE: {summary}"
                if _T2_LEAK_RX.search(done_msg) or "<tool_call>" in done_msg or "<think>" in done_msg:
                    return None, "done_leak", {}
                if (len(tok.encode(done_msg, add_special_tokens=False)) + 4) > max_asst_turn_tok:
                    done_msg = "DONE: Task completed and verified."
                out.append({"role": "assistant", "content": done_msg})
                saw_done = True
                break
            else:
                return None, "no_cmds_not_done", {}
        elif role in ("user", "human"):
            if out[-1]["role"] != "assistant" or not out[-1]["content"].startswith("<tool_call>"):
                i += 1
                continue
            obs_txt, rc = _clean_observation(content)
            resp_payload = {"rc": rc, "stdout": obs_txt[:MAX_OBS_CHARS], "stderr": "", "blocked": False}
            out.append(
                {
                    "role": "user",
                    "content": f"<tool_response>{json.dumps(resp_payload, ensure_ascii=False, separators=(',', ':'))}</tool_response>",
                }
            )
            pending_synthetic_ack = False
        i += 1

    if n_bash_calls < 1:
        return None, "no_bash", {}
    if not saw_done:
        return None, "no_task_complete", {}

    if stats is not None:
        if n_recovered_think:
            stats["recovered_from_think"] += 1
        if n_chunked_cmds:
            stats["heredoc_chunked_rows"] += 1
        if n_skipped_empty_polls:
            stats["skipped_empty_poll_rows"] += 1

    meta = {
        "n_bash_calls": n_bash_calls,
        "recovered_from_think": n_recovered_think,
        "heredoc_chunked_cmds": n_chunked_cmds,
        "skipped_empty_polls": n_skipped_empty_polls,
    }
    return out, "PASS", meta
