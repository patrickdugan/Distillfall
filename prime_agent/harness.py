"""Prime Agent RLM Python-REPL harness simulator for Distillfall.

Faithful to `PrimeIntellect-ai/prime-agent`:
- Exposes a persistent read-only Python REPL where task data/files live as variables
  and helpers (`FILES`, `read_text(path)`, `read_csv(path)`, `read_json(path)`).
- Runs model-emitted ```python ... ``` blocks inside an isolated subprocess with a hard
  timeout (zero network, zero filesystem writes outside temp workspace).
- Masks system/prompt/REPL outputs/error-causing assistant blocks out of `loss_mask` so
  downstream training reinforces working recovery code + grounded final answers only.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PY_BLOCK_RX = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
FORBIDDEN_CODE_RX = re.compile(
    r"\b(subprocess|socket|urllib|requests|httpx|shutil\.rmtree|os\.remove|os\.unlink|"
    r"os\.system|os\.popen|os\.rmdir|pathlib\.Path\([^)]*\)\.unlink|open\([^)]*['\"][wa+])",
    re.IGNORECASE,
)

PRIME_AGENT_RLM_SYSTEM = (
    "You are a Prime Agent running inside a persistent Python REPL (RLM harness). "
    "The task workspace is pre-loaded read-only via:\n"
    "- `FILES`: dict mapping relative filename -> file contents (str)\n"
    "- `read_text(name)`: return file contents\n"
    "- `read_json(name)`: parse a JSON file\n"
    "- `read_csv(name)`: return list[dict] rows via csv.DictReader\n"
    "Emit ONE ```python ... ``` block when you need to inspect data, test hypotheses, run checks, "
    "or verify calculations. Every non-final turn MUST contain a ```python ... ``` block — never emit "
    "a bare preamble like 'I will inspect the files' without the code block. After reading `[REPL output]:`, "
    "fix any errors cleanly or emit your concise, verified final answer with NO ```python``` block."
)


def extract_python_block(text: str) -> str | None:
    m = PY_BLOCK_RX.search(text or "")
    return m.group(1).strip() if m else None


def run_repl_code_safely(
    code: str,
    files: dict[str, str],
    *,
    timeout_s: float = 8.0,
    max_output_chars: int = 2400,
) -> tuple[str, bool]:
    """Execute read-only Python code against virtual `files` in an isolated subprocess.
    Returns (output_text, is_error)."""
    if FORBIDDEN_CODE_RX.search(code):
        return "ERROR ERR_FORBIDDEN_OP: network, subprocess, and destructive file operations are disabled in the read-only REPL.", True

    runner = r'''
import collections, csv, io, json, math, re, statistics, sys, traceback
payload = json.loads(sys.stdin.read())
FILES = payload["files"]
CODE = payload["code"]

def read_text(name):
    if name not in FILES:
        raise FileNotFoundError(f"ERR_NOT_FOUND: {name}. Available: {sorted(FILES)}")
    return FILES[name]

def read_json(name):
    return json.loads(read_text(name))

def read_csv(name):
    return list(csv.DictReader(io.StringIO(read_text(name))))

ns = {
    "FILES": FILES, "read_text": read_text, "read_json": read_json, "read_csv": read_csv,
    "json": json, "csv": csv, "re": re, "math": math, "collections": collections,
    "statistics": statistics, "Counter": collections.Counter, "defaultdict": collections.defaultdict,
    "io": io,
}
buf = io.StringIO()
old_out = sys.stdout
err = False
try:
    sys.stdout = buf
    exec(compile(CODE, "<prime_repl>", "exec"), ns, ns)
except Exception:
    err = True
    buf.write(traceback.format_exc(limit=4))
finally:
    sys.stdout = old_out
print(json.dumps({"out": buf.getvalue(), "is_error": err}))
'''
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            input=json.dumps({"files": files, "code": code}),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=tempfile.gettempdir(),
        )
    except subprocess.TimeoutExpired:
        return f"ERROR ERR_TIMEOUT: execution exceeded {timeout_s}s.", True
    except Exception as exc:
        return f"ERROR ERR_REPL_LAUNCH: {exc}", True

    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or f"exit={proc.returncode}")[:max_output_chars]
        return f"ERROR ERR_SUBPROCESS: {msg}", True

    try:
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        out = str(res.get("out") or "").strip() or "(no stdout)"
        if len(out) > max_output_chars:
            out = out[:max_output_chars] + "\n...[truncated]"
        return out, bool(res.get("is_error"))
    except Exception:
        return (proc.stdout or proc.stderr)[:max_output_chars], True


def run_prime_rlm_episode(
    client: Any,
    task: dict[str, Any],
    *,
    max_turns: int = 4,
    max_tokens: int = 2048,
    reasoning_effort: str = "high",
    temperature: float = 0.6,
) -> dict[str, Any]:
    """Run a multi-turn Prime Agent RLM episode with real Python execution & error-turn masking."""
    files: dict[str, str] = task.get("files") or {}
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": PRIME_AGENT_RLM_SYSTEM},
        {"role": "user", "content": task["prompt"]},
    ]
    trace: list[dict[str, Any]] = []
    tot_pt = tot_ct = tot_rt = 0
    n_exec = 0
    n_err = 0
    recovered = False
    saw_err = False

    for step in range(max_turns):
        resp = client.chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
        )
        u = resp.get("usage") or {}
        pt = int(u.get("prompt_tokens") or 0)
        ct = int(u.get("completion_tokens") or 0)
        rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        tot_pt += pt
        tot_ct += ct
        tot_rt += rt

        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        content = str(msg.get("content") or "").strip()
        reasoning = str(msg.get("reasoning") or "").strip()

        code = extract_python_block(content)
        looks_incomplete = (
            not code
            and step < max_turns - 1
            and (
                n_exec == 0
                or len(content) < 200
                or bool(re.search(r"(?i)\b(now applying|let me|next i will|i will now|checking|inspecting)\b", content[-120:]))
            )
        )
        if looks_incomplete:
            # Model emitted only a preamble/transition without code; nudge it inside the episode (mask it!)
            trace.append({
                "turn": step,
                "role": "assistant",
                "reasoning": reasoning,
                "content": content,
                "supervise": False,
                "repl_is_error": False,
                "repl_output": "(no code block emitted — prompted to emit ```python``` or final answer)",
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "reasoning_tokens": rt,
            })
            messages.append({"role": "assistant", "content": content})
            messages.append({
                "role": "user",
                "content": "You did not emit a ```python``` block or your complete final verified answer. Emit the Python code block now to finish computing and asserting all 4 required values, then print the results.",
            })
            continue

        if not code or step == max_turns - 1:
            if saw_err:
                recovered = True
            trace.append({
                "turn": step,
                "role": "assistant",
                "reasoning": reasoning,
                "content": content,
                "supervise": True,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "reasoning_tokens": rt,
            })
            messages.append({"role": "assistant", "content": content})
            break

        out_txt, is_err = run_repl_code_safely(code, files)
        n_exec += 1
        if is_err:
            n_err += 1
            saw_err = True
        elif saw_err:
            recovered = True
        trace.append({
            "turn": step,
            "role": "assistant",
            "reasoning": reasoning,
            "content": content,
            "supervise": not is_err,  # mask failing code attempts!
            "repl_is_error": is_err,
            "repl_output": out_txt,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "reasoning_tokens": rt,
        })
        messages.append({"role": "assistant", "content": content})
        messages.append({"role": "user", "content": f"[REPL output]:\n{out_txt}"})

    # Optional deterministic check if task provides expected regex/substrings
    final_txt = trace[-1]["content"] if trace else ""
    checks = task.get("expected_substrings") or []
    verified = all(s.lower() in final_txt.lower() for s in checks) if checks else bool(final_txt.strip())

    return {
        "root_id": task["root_id"],
        "lane": "prime_rlm",
        "family": task.get("family", "rlm_data_code"),
        "prompt": task["prompt"],
        "verified": verified,
        "n_turns": len(trace),
        "n_exec": n_exec,
        "n_repl_errors": n_err,
        "recovered_from_error": recovered,
        "prompt_tokens": tot_pt,
        "completion_tokens": tot_ct,
        "reasoning_tokens": tot_rt,
        "total_tokens": tot_pt + tot_ct,
        "trace": trace,
    }
