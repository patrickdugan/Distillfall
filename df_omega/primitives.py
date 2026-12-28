"""Independently checkable semantic class definitions via task-primitive composition.

Each training record is mapped strictly from OBSERVABLE task fields (never gold/eval
labels or hidden test metadata) to a canonical primitive composition tuple.
Legitimate rewrite diversity (entity swaps, phrasing changes, A/B swaps, retry
phrasings) stays in the pool with distinct `item_id` / `content_sha256`, while
`class_id` groups equivalent compositions so distinct classes are counted once.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

_SHELL_OP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("file_read", re.compile(r"\b(?:cat|head|tail|sed\s+-n|awk|less|wc)\b")),
    ("file_edit", re.compile(r"(?:>>?|\b(?:tee|sed\s+-i|patch|mv|cp|mkdir|touch)\b)")),
    ("search_grep", re.compile(r"\b(?:grep|rg|find|locate|ls)\b")),
    ("pipeline", re.compile(r"\|")),
    ("python_exec", re.compile(r"\b(?:python3?|pytest|pip)\b")),
    ("data_parse", re.compile(r"\b(?:jq|csv|json|sqlite3|pandas|duckdb|sort|uniq|cut)\b")),
    ("test_verify", re.compile(r"\b(?:assert|pytest|sha256sum|md5sum|diff|cmp|unittest)\b")),
    ("git_ops", re.compile(r"\bgit\s+(?:status|diff|log|show|grep|checkout|commit)\b")),
    ("archive_ops", re.compile(r"\b(?:tar|gzip|zstd|unzip|zip|bzip2|xz)\b")),
)

_TOOL_CALL_RE = re.compile(r'<tool_call>|\{"name"\s*:\s*"[A-Za-z0-9_]+"')
_CODE_PROOF_RE = re.compile(r"\b(?:theorem|lemma|def\s+|class\s+|import\s+|return\s+|function\s+|for\s+\w+\s+in)\b")
_MATH_RE = re.compile(r"(?:\\frac|\\sum|\\int|\\sqrt|===|>=|<=|\bproof\b|\bmod\b|\^\d)", re.IGNORECASE)
_EVIDENCE_RE = re.compile(r'(?:"evidence_ids?"\s*:\s*\[[^\]]+"|\[[A-Za-z0-9_.\-]+:[A-Za-z0-9_.\-]+\]|\bEV-[A-Za-z0-9\-]+)')
_ABSTAIN_RE = re.compile(r'"(?:decision|action)"\s*:\s*"(?:abstain|unknown)"|"answer"\s*:\s*"(?:abstain|unknown|insufficient)', re.IGNORECASE)
_DECISION_VAL_RE = re.compile(r'"(?:decision|action|choice|answer)"\s*:\s*"([^"]{1,32})"')
_JSON_OBJ_RE = re.compile(r"^\s*\{.*\}\s*$", re.DOTALL)


def _len_bucket(n_tokens: int) -> str:
    if n_tokens < 24:
        return "xs"
    if n_tokens < 96:
        return "s"
    if n_tokens < 256:
        return "m"
    if n_tokens < 640:
        return "l"
    return "xl"


def _prompt_bucket(char_len: int) -> str:
    if char_len < 400:
        return "ps"
    if char_len < 1600:
        return "pm"
    if char_len < 4000:
        return "pl"
    return "pxl"


def _count_bucket(n: int) -> str:
    if n <= 0:
        return "0"
    if n <= 2:
        return "1-2"
    if n <= 5:
        return "3-5"
    return "6+"


def canonical_root_id(raw_root: str, source_id: str) -> str:
    """Strip repeat/turn/swap suffixes so related items share one separation root."""
    s = str(raw_root or "").strip()
    if not s:
        return f"{source_id}:anon"
    # Strip synthetic repeat suffixes like __rep2, _rep3
    s = re.sub(r"(?:__rep|_rep)\d+$", "", s)
    # Strip swap orientation suffixes
    s = re.sub(r"(?:_swap_[ab]|_flip_[ab]|__swap[01]|_orig|_rev)$", "", s, flags=re.IGNORECASE)
    # Strip Agonist turn index suffix _t0, :t0
    if "agb-" in s or "agonist" in source_id:
        s = re.sub(r"[:_]t\d+$", "", s)
    # Map west repair pairs back to shared lineage root prefix
    if s.startswith("w02_rp_"):
        s = "w02_tr_" + s[7:]
    return s


@dataclass(frozen=True)
class PrimitiveSignature:
    """Deterministic, independently verifiable primitive composition signature."""

    class_id: str
    stratum: str
    domain_primitive: str
    primitive_tuple: tuple[str, ...]
    coarse_primitive: str
    rewrite_sig: str


def _derive_tuple(
    *,
    stratum: str,
    source_id: str,
    is_replay: bool,
    family_hint: str,
    prompt_text: str,
    assistant_text: str,
    n_prompt_chars: int,
    n_sup_tokens: int,
    n_tool_calls: int = 0,
    recovered: bool = False,
    compacted: bool = False,
    abstain_flag: bool = False,
    swap_orient: str = "",
) -> tuple[str, str, tuple[str, ...]]:
    fam = re.sub(r"[^a-z0-9_]+", "_", (family_hint or "general").lower()).strip("_")[:32] or "general"
    asst = assistant_text or ""
    prmp = prompt_text or ""
    # Observable structural primitives only
    prims: list[str] = [f"stratum={stratum}"]

    if is_replay:
        domain = f"replay:{fam}"
        prims.append(f"replay_kind={fam}")
        prims.append(f"len={_len_bucket(n_sup_tokens)}")
        if _CODE_PROOF_RE.search(prmp + " " + asst):
            prims.append("has_code_or_proof=1")
        else:
            prims.append("has_code_or_proof=0")
        if _MATH_RE.search(prmp + " " + asst):
            prims.append("has_math=1")
        else:
            prims.append("has_math=0")
        coarse = domain
        return domain, coarse, tuple(sorted(prims))

    if stratum in ("terminal_bash", "tool_error_recovery", "terminal_tool_replay"):
        domain = f"term:{fam}"
        prims.append(f"fam={fam}")
        tc_eff = n_tool_calls if n_tool_calls > 0 else len(_TOOL_CALL_RE.findall(asst))
        prims.append(f"tools={_count_bucket(tc_eff)}")
        prims.append(f"recovered={1 if recovered else 0}")
        prims.append(f"compacted={1 if compacted else 0}")
        ops = sorted(op for op, rx in _SHELL_OP_PATTERNS if rx.search(asst))
        if ops:
            for op in ops[:4]:
                prims.append(f"op={op}")
        else:
            prims.append("op=none")
        prims.append(f"sup_len={_len_bucket(n_sup_tokens)}")
        coarse = f"term:{stratum}"
        return domain, coarse, tuple(sorted(prims))

    # Annotation / judgment / verifier structured reasoning domains
    domain = f"annot:{fam}"
    prims.append(f"fam={fam}")
    is_json = bool(_JSON_OBJ_RE.match(asst.strip()))
    prims.append(f"schema={'json' if is_json else 'text'}")
    has_ev = bool(_EVIDENCE_RE.search(asst))
    prims.append(f"ev_cite={1 if has_ev else 0}")
    is_abst = bool(abstain_flag or _ABSTAIN_RE.search(asst))
    prims.append(f"abstain={1 if is_abst else 0}")

    m_dec = _DECISION_VAL_RE.search(asst)
    if m_dec:
        dv = re.sub(r"[^a-z0-9_]+", "_", m_dec.group(1).lower()).strip("_")[:18] or "val"
        # Collapse concrete entity/answer tokens (e.g., V1/V2/numbers) to coarse kind so
        # legitimate entity rewrites share one semantic class!
        if dv in ("admit", "reject", "abstain", "unknown", "answer", "reuse_evidence", "defer", "revise", "stop"):
            dec_kind = dv
        elif dv in ("a", "b", "tie", "resp_0", "resp_1"):
            dec_kind = f"choice_{dv}"
        elif dv.isdigit() or re.match(r"^[+-]?\d", dv):
            dec_kind = "numeric_ans"
        else:
            dec_kind = "label_ans"
    else:
        dec_kind = "freeform"
    prims.append(f"dec={dec_kind}")
    if swap_orient:
        # Legitimate A/B swap pairs represent opposite orientations of one task primitive
        prims.append("swap_invariant=1")
    prims.append(f"prompt_len={_prompt_bucket(n_prompt_chars)}")
    prims.append(f"sup_len={_len_bucket(n_sup_tokens)}")
    coarse = f"annot:{stratum}"
    return domain, coarse, tuple(sorted(prims))


def assign_primitive_signature(record: dict[str, Any]) -> PrimitiveSignature:
    """Assign an independently checkable `PrimitiveSignature` from observable fields only."""
    stratum = str(record["stratum"])
    source_id = str(record["source_id"])
    is_replay = bool(record["is_replay"])
    prmp = str(record.get("observable_prompt") or "")
    asst = str(record.get("observable_assistant") or "")
    domain, coarse, ptuple = _derive_tuple(
        stratum=stratum,
        source_id=source_id,
        is_replay=is_replay,
        family_hint=str(record.get("family_hint") or ""),
        prompt_text=prmp,
        assistant_text=asst,
        n_prompt_chars=int(record.get("n_prompt_chars") or len(prmp)),
        n_sup_tokens=int(record["n_sup"]),
        n_tool_calls=int(record.get("n_tool_calls") or 0),
        recovered=bool(record.get("recovered") or False),
        compacted=bool(record.get("compacted") or False),
        abstain_flag=bool(record.get("abstain_expected") or False),
        swap_orient=str(record.get("swap_orient") or ""),
    )
    canon = json.dumps(
        {"domain": domain, "primitives": list(ptuple)},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    class_id = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]
    norm_vis = " ".join((prmp + "\n---\n" + asst).lower().split())
    rewrite_sig = hashlib.sha256(norm_vis.encode("utf-8")).hexdigest()[:16]
    return PrimitiveSignature(
        class_id=class_id,
        stratum=stratum,
        domain_primitive=domain,
        primitive_tuple=ptuple,
        coarse_primitive=coarse,
        rewrite_sig=rewrite_sig,
    )


def verify_primitive_signature(record: dict[str, Any], sig: PrimitiveSignature) -> bool:
    """Independently recompute and verify that `sig` matches observable task primitives."""
    recomputed = assign_primitive_signature(record)
    return (
        recomputed.class_id == sig.class_id
        and recomputed.primitive_tuple == sig.primitive_tuple
        and recomputed.domain_primitive == sig.domain_primitive
        and recomputed.coarse_primitive == sig.coarse_primitive
    )
