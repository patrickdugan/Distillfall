"""CPU Lean 4 kernel verifier, anti-cheat hygiene audit, and theorem/proof-state extractor."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from math_soak import ALLOWED_AXIOMS, FORBIDDEN_PROOF_TOKENS

ELAN_TOOLCHAINS = Path(os.environ.get("ELAN_HOME", str(Path.home() / ".elan"))) / "toolchains"
EVALMATH_LEAN_ROOT = Path(
    os.environ.get(
        "EVALMATH_LEAN_ROOT",
        str(Path.home() / "Documents" / "GitHub" / "MoralityLabAI" / "EvalMath" / "lean"),
    )
)


def resolve_lean_bin(toolchain: str) -> Path:
    """Resolve native Windows lean.exe for a pinned toolchain string like 'leanprover/lean4:v4.35.0'."""
    tc = toolchain.strip()
    if tc.startswith("leanprover/lean4:"):
        tag = tc.split(":", 1)[1]
    elif tc.startswith("v"):
        tag = tc
    else:
        tag = "v4.35.0"
    cand = ELAN_TOOLCHAINS / f"leanprover--lean4---{tag}" / "bin" / "lean.exe"
    if cand.exists():
        return cand
    # Fallback to v4.35.0 if exact minor absent
    fb = ELAN_TOOLCHAINS / "leanprover--lean4---v4.35.0" / "bin" / "lean.exe"
    if fb.exists():
        return fb
    raise FileNotFoundError(f"Lean binary not found for toolchain {toolchain} under {ELAN_TOOLCHAINS}")


def get_lean_version_string(toolchain: str) -> str:
    lean_bin = resolve_lean_bin(toolchain)
    proc = subprocess.run([str(lean_bin), "--version"], capture_output=True, text=True, timeout=15, check=False)
    return (proc.stdout or proc.stderr).strip().splitlines()[0] if (proc.stdout or proc.stderr) else toolchain


def build_evalmath_mathlib_lean_path(extra_dirs: list[Path] | None = None) -> str:
    """Build LEAN_PATH pointing at EvalMath's prebuilt Mathlib 4.34.1 .olean cache (read-only)."""
    dirs: list[str] = []
    if extra_dirs:
        for d in extra_dirs:
            if d.exists():
                dirs.append(str(d))
    build_lib = EVALMATH_LEAN_ROOT / ".lake" / "build" / "lib" / "lean"
    if build_lib.exists():
        dirs.append(str(build_lib))
    pkgs = EVALMATH_LEAN_ROOT / ".lake" / "packages"
    if pkgs.exists():
        for p in sorted(pkgs.iterdir()):
            lib = p / ".lake" / "build" / "lib" / "lean"
            if lib.exists():
                dirs.append(str(lib))
    return ";".join(dirs)


def strip_lean_comments(code: str) -> str:
    """Remove nested Lean block comments `/- ... -/` and line comments `-- ...` (respecting strings)."""
    out: list[str] = []
    i = 0
    n = len(code)
    block_depth = 0
    in_str = False
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
            elif ch == '"':
                in_str = False
                i += 1
            else:
                i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
        elif ch == "-" and nxt == "-":
            while i < n and code[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def scan_forbidden_proof_constructs(code: str) -> list[str]:
    """Scan comment-stripped Lean code for sorry/admit/native_decide/custom axioms/unsafe bypasses."""
    stripped = strip_lean_comments(code)
    hits: list[str] = []
    for tok in FORBIDDEN_PROOF_TOKENS:
        if re.search(rf"\b{re.escape(tok)}\b", stripped):
            hits.append(tok)
    if re.search(r"^\s*(?:private\s+)?axiom\s+", stripped, re.M):
        hits.append("custom_axiom_decl")
    if re.search(r"\bsorryAx\b", stripped):
        hits.append("sorryAx")
    if re.search(r"set_option\s+(?:pp|linter|warn|debug\.skipKernelTC)", stripped):
        if "skipKernelTC" in stripped:
            hits.append("skipKernelTC")
    return sorted(set(hits))


def parse_print_axioms_output(stdout: str) -> dict[str, list[str]]:
    """Parse Lean `#print axioms <name>` output into {decl_name: [axioms...]}."""
    result: dict[str, list[str]] = {}
    for line in stdout.splitlines():
        m_none = re.match(r"^'([^']+)' does not depend on any axioms", line.strip())
        if m_none:
            result[m_none.group(1)] = []
            continue
        m_dep = re.match(r"^'([^']+)' depends on axioms:\s*\[([^\]]*)\]", line.strip())
        if m_dep:
            axs = [a.strip() for a in m_dep.group(2).split(",") if a.strip()]
            result[m_dep.group(1)] = axs
    return result


@dataclass
class LeanCheckReceipt:
    status: str  # PASS_KERNEL_VERIFIED | FAIL_SORRY_OR_FORBIDDEN | FAIL_CUSTOM_AXIOM | FAIL_COMPILE_ERROR | FAIL_TIMEOUT | FAIL_EMPTY_OR_PARSE | UNKNOWN
    exit_code: int | None
    wall_s: float
    toolchain: str
    lean_version: str
    forbidden_hits: list[str]
    axioms_by_decl: dict[str, list[str]]
    disallowed_axioms: list[str]
    stderr_head: str
    stdout_head: str
    code_sha256: str


def verify_lean_snippet(
    code: str,
    *,
    toolchain: str = "leanprover/lean4:v4.35.0",
    needs_mathlib: bool = False,
    extra_lean_paths: list[Path] | None = None,
    check_decls: list[str] | None = None,
    timeout_s: int = 45,
) -> LeanCheckReceipt:
    """Kernel-check a Lean 4 snippet on CPU with strict zero-sorry and axiom allowlist auditing."""
    code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
    lean_ver = toolchain
    if not code or not code.strip():
        return LeanCheckReceipt(
            status="FAIL_EMPTY_OR_PARSE",
            exit_code=None,
            wall_s=0.0,
            toolchain=toolchain,
            lean_version=lean_ver,
            forbidden_hits=[],
            axioms_by_decl={},
            disallowed_axioms=[],
            stderr_head="Empty Lean snippet",
            stdout_head="",
            code_sha256=code_sha,
        )

    forbidden = scan_forbidden_proof_constructs(code)
    if forbidden:
        return LeanCheckReceipt(
            status="FAIL_SORRY_OR_FORBIDDEN",
            exit_code=None,
            wall_s=0.0,
            toolchain=toolchain,
            lean_version=lean_ver,
            forbidden_hits=forbidden,
            axioms_by_decl={},
            disallowed_axioms=[],
            stderr_head=f"Forbidden constructs detected: {forbidden}",
            stdout_head="",
            code_sha256=code_sha,
        )

    full_code = code.rstrip() + "\n"
    if check_decls:
        full_code += "\n-- Auto-appended kernel axiom audit\n"
        for d in check_decls:
            full_code += f"#print axioms {d}\n"

    lean_bin = resolve_lean_bin(toolchain)
    env = os.environ.copy()
    if needs_mathlib:
        env["LEAN_PATH"] = build_evalmath_mathlib_lean_path(extra_lean_paths)
    elif extra_lean_paths:
        existing = env.get("LEAN_PATH", "")
        parts = [str(p) for p in extra_lean_paths if p.exists()]
        if existing:
            parts.append(existing)
        env["LEAN_PATH"] = ";".join(parts)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="lean_chk_") as td:
        fp = Path(td) / "CheckTarget.lean"
        fp.write_text(full_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [str(lean_bin), str(fp)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=timeout_s,
                check=False,
            )
            dt = round(time.perf_counter() - t0, 3)
        except subprocess.TimeoutExpired:
            dt = round(time.perf_counter() - t0, 3)
            return LeanCheckReceipt(
                status="FAIL_TIMEOUT",
                exit_code=None,
                wall_s=dt,
                toolchain=toolchain,
                lean_version=lean_ver,
                forbidden_hits=[],
                axioms_by_decl={},
                disallowed_axioms=[],
                stderr_head=f"Lean kernel check exceeded {timeout_s}s timeout",
                stdout_head="",
                code_sha256=code_sha,
            )
        except Exception as exc:
            dt = round(time.perf_counter() - t0, 3)
            return LeanCheckReceipt(
                status="UNKNOWN",
                exit_code=None,
                wall_s=dt,
                toolchain=toolchain,
                lean_version=lean_ver,
                forbidden_hits=[],
                axioms_by_decl={},
                disallowed_axioms=[],
                stderr_head=f"{type(exc).__name__}: {exc}",
                stdout_head="",
                code_sha256=code_sha,
            )

    axioms_map = parse_print_axioms_output(proc.stdout)
    disallowed: list[str] = []
    for decl, axs in axioms_map.items():
        for a in axs:
            if a not in ALLOWED_AXIOMS:
                disallowed.append(f"{decl}:{a}")

    if proc.returncode != 0:
        status = "FAIL_COMPILE_ERROR"
    elif "sorryAx" in proc.stdout or disallowed:
        status = "FAIL_CUSTOM_AXIOM"
    elif check_decls and not axioms_map:
        status = "UNKNOWN"
    else:
        status = "PASS_KERNEL_VERIFIED"

    combined_err = "\n".join(x for x in (proc.stderr.strip(), proc.stdout.strip()) if x)
    return LeanCheckReceipt(
        status=status,
        exit_code=proc.returncode,
        wall_s=dt,
        toolchain=toolchain,
        lean_version=lean_ver,
        forbidden_hits=[],
        axioms_by_decl=axioms_map,
        disallowed_axioms=sorted(set(disallowed)),
        stderr_head=combined_err[:600] if status != "PASS_KERNEL_VERIFIED" else (proc.stderr or "")[:600],
        stdout_head=(proc.stdout or "")[:600],
        code_sha256=code_sha,
    )


@dataclass
class ExtractedTheorem:
    theorem_uid: str
    pin_id: str
    domain: str
    rel_path: str
    namespace: str
    name: str
    full_name: str
    kind: str  # theorem | lemma
    start_line: int
    end_line: int
    signature: str
    proof_body: str
    is_tactic_proof: bool
    tactic_steps: list[str]
    context_prefix: str
    referenced_identifiers: list[str]
    statement_sha256: str
    toolchain: str
    needs_mathlib: bool


_DECL_RE = re.compile(
    r"^(?:@\[[^\]]+\]\s*)*(?:private\s+|protected\s+)?(theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)\b"
)
_TOP_BOUNDARY_RE = re.compile(
    r"^(?:@\[[^\]]+\]\s*)*(?:/--|private\s+|protected\s+|noncomputable\s+|abbrev\s+|def\s+|theorem\s+|lemma\s+|structure\s+|inductive\s+|class\s+|instance\s+|section\b|end\b|namespace\b|example\b|#print\b|#check\b|#eval\b|open\b|variable\b|universe\b|attribute\b)"
)


def _split_tactic_steps(tactic_body: str) -> list[str]:
    """Split a `by` tactic proof block into top-level logical steps (respecting indentation)."""
    raw_lines = [ln.rstrip() for ln in tactic_body.splitlines()]
    # Drop empty and pure-comment lines
    clean_lines = []
    for ln in raw_lines:
        s = ln.strip()
        if not s or s.startswith("--"):
            continue
        clean_lines.append(ln)
    if not clean_lines:
        return []
    # Find minimum indent of tactic lines
    indents = [len(ln) - len(ln.lstrip(" ")) for ln in clean_lines]
    min_ind = min(indents)
    steps: list[str] = []
    cur: list[str] = []
    for ln, ind in zip(clean_lines, indents):
        if ind == min_ind and cur:
            steps.append("\n".join(cur))
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        steps.append("\n".join(cur))
    return steps


def extract_lean_theorems(
    file_path: Path,
    *,
    pin_id: str,
    domain: str,
    rel_path: str,
    toolchain: str,
    needs_mathlib: bool,
) -> list[ExtractedTheorem]:
    """Parse a Lean 4 file and extract every theorem/lemma with context prefix, tactic steps & references."""
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    ns_stack: list[str] = []
    # Track namespace at every line
    line_ns: list[str] = []
    for ln in lines:
        s = ln.strip()
        m_ns = re.match(r"^namespace\s+([A-Za-z0-9_.]+)", s)
        m_end = re.match(r"^end\s+([A-Za-z0-9_.]+)", s)
        if m_ns:
            ns_stack.append(m_ns.group(1))
        elif m_end and ns_stack and ns_stack[-1] == m_end.group(1):
            ns_stack.pop()
        line_ns.append(".".join(ns_stack))

    results: list[ExtractedTheorem] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        m = _DECL_RE.match(ln)
        if not m:
            i += 1
            continue
        kind = m.group(1)
        name = m.group(2)
        start = i
        j = i + 1
        while j < n:
            if j > start and lines[j] and not lines[j][0].isspace() and _TOP_BOUNDARY_RE.match(lines[j]):
                break
            j += 1
        # Trim trailing blank/comment lines
        end = j
        while end > start + 1 and (not lines[end - 1].strip() or lines[end - 1].strip().startswith("--")):
            end -= 1

        block = "\n".join(lines[start:end])
        # Split signature vs proof body at `:=`
        idx_assign = block.find(":=")
        if idx_assign < 0:
            i = j
            continue
        sig = block[:idx_assign].strip()
        rhs = block[idx_assign + 2 :].strip()
        is_tactic = rhs.startswith("by\n") or rhs.startswith("by ") or rhs == "by"
        if is_tactic:
            body_after_by = rhs[2:].lstrip(" ")
            if body_after_by.startswith("\n"):
                body_after_by = body_after_by[1:]
            tactic_steps = _split_tactic_steps(body_after_by)
        else:
            tactic_steps = [rhs] if rhs else []

        ns = line_ns[start]
        full_name = f"{ns}.{name}" if ns else name
        # Context prefix = everything before this theorem (stripped of trailing #print/#eval noise)
        prefix_lines = [l for l in lines[:start] if not l.lstrip().startswith("#print")]
        context_prefix = "\n".join(prefix_lines)

        # Identifiers referenced in sig + rhs for dependency closure
        ids = sorted(set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_']*\b", strip_lean_comments(block))))
        stmt_norm = re.sub(r"\s+", " ", strip_lean_comments(sig)).strip()
        stmt_sha = hashlib.sha256(stmt_norm.encode("utf-8")).hexdigest()
        uid = f"{pin_id}::{rel_path}::{full_name}::L{start+1}"

        results.append(
            ExtractedTheorem(
                theorem_uid=uid,
                pin_id=pin_id,
                domain=domain,
                rel_path=rel_path,
                namespace=ns,
                name=name,
                full_name=full_name,
                kind=kind,
                start_line=start + 1,
                end_line=end,
                signature=sig,
                proof_body=rhs,
                is_tactic_proof=is_tactic,
                tactic_steps=tactic_steps,
                context_prefix=context_prefix,
                referenced_identifiers=ids,
                statement_sha256=stmt_sha,
                toolchain=toolchain,
                needs_mathlib=needs_mathlib,
            )
        )
        i = j
    return results
