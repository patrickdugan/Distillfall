"""Audit & schema-hygiene adapter for `OpenResearcher/OpenResearcher-Dataset`.

Important scientific distinction:
  OpenResearcher provides published GPT-OSS-120B **text trajectories** (Harmony message format
  with `analysis`/`final` channels and browser tool observations). It does NOT contain teacher
  logits, token logprobs, or mechanistic hidden-state activations.

Controls enforced:
  1. Cross-seed `qid` deduplication & root-level split lock (`seed_42..seed_57` share exact `qid`s).
  2. Negative-lookbehind local filesystem path detector distinguishing genuine author paths
     (e.g., `/home/<user>/...`, `/Users/<user>/...`, `C:\\...`) from harmless `https://.../home/...` URLs.
  3. Status/error gating (`status == "success"` and `error is None`).
  4. Explicit mechanistic-trace absence check (`has_teacher_logits=False`, `has_activation_traces=False`).
  5. Evaluation contamination check against ACBench/UniComp/LLMCBench/DeepResearch eval families.
  6. Scrubbed aggregate receipt emission (never commits raw 100K-450K char episode text or author paths).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from .aux_eval import check_task_contamination
from .aux_registry import AUXILIARY_TEACHER_DATASETS

# Matches local filesystem paths NOT preceded by URL scheme/domain characters (avoids `https://.../home/...`).
_LOCAL_FS_RE = re.compile(
    r"(?<![A-Za-z0-9:/._-])"
    r"(?:/home/[A-Za-z0-9._-]+/[^\s\"'<>`\\]+|/Users/[A-Za-z0-9._-]+/[^\s\"'<>`\\]+|[A-Za-z]:\\[^\s\"'<>`]+)"
)
_MECH_KEYS = frozenset({"logprobs", "logits", "hidden_states", "activations", "top_logprobs"})
_KNOWN_EVAL_SOURCE_HINTS = (
    "browsecomp",
    "gaia",
    "webwalkerqa",
    "xbench",
    "wikitables",
    "mirage",
    "alfworld",
    "webshop",
    "mmlu",
    "gsm8k",
    "gpqa",
)


def find_local_filesystem_paths(text: str) -> list[str]:
    """Return local filesystem paths in `text`, ignoring web URLs containing `/home/` or `/Users/`."""
    if not text:
        return []
    return _LOCAL_FS_RE.findall(text)


def _summarize_path_hints(paths: Sequence[str]) -> list[str]:
    """Convert raw paths to scrubbed category hints (never store usernames or full host paths)."""
    hints: set[str] = set()
    for p in paths:
        pl = p.lower()
        ext = Path(p.rstrip(".,);:\"'")).suffix.lower() or "no_ext"
        if "wikitables" in pl or "mirage" in pl:
            hints.add(f"author_home_mirage_wikitables:{ext}")
        elif pl.startswith("/home/") or pl.startswith("/users/"):
            hints.add(f"author_home_path:{ext}")
        else:
            hints.add(f"windows_local_path:{ext}")
    return sorted(hints)


def _has_mechanistic_fields(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k).lower() in _MECH_KEYS and v is not None:
                return True
            if _has_mechanistic_fields(v):
                return True
    elif isinstance(obj, list):
        for item in obj:
            if _has_mechanistic_fields(item):
                return True
    return False


def audit_openresearcher_row(
    row: Mapping[str, Any],
    *,
    config_name: str = "unknown",
    max_seq_chars_window: int = 32768,
    blocked_prompt_shingles: Sequence[tuple[str, set[tuple[str, ...]]]] = (),
) -> dict[str, Any]:
    """Audit a single OpenResearcher row without retaining raw episode text or author local paths."""
    qid = row.get("qid")
    question = str(row.get("question") or "")
    answer = str(row.get("answer") or "")
    messages = row.get("messages") or []
    status = str(row.get("status") or "").lower()
    error = row.get("error")
    latency_s = row.get("latency_s")
    attempts = row.get("attempts")

    roles = Counter(str(m.get("role")) for m in messages if isinstance(m, Mapping))
    channels = Counter(str(m.get("channel")) for m in messages if isinstance(m, Mapping))
    recipients = sorted({str(m.get("recipient")) for m in messages if isinstance(m, Mapping) and m.get("recipient")})

    q_fs_paths = find_local_filesystem_paths(question)
    msg_fs_paths: list[str] = []
    for m in messages:
        if isinstance(m, Mapping):
            msg_fs_paths.extend(find_local_filesystem_paths(json.dumps(m.get("content", ""), ensure_ascii=False)))

    all_fs = q_fs_paths + msg_fs_paths
    blob_len = len(json.dumps(dict(row), ensure_ascii=False))
    has_mech = _has_mechanistic_fields(row)

    # Check eval/source overlap hints
    q_low = question.lower()
    source_hints = sorted({h for h in _KNOWN_EVAL_SOURCE_HINTS if h in q_low})
    for p in all_fs:
        pl = p.lower()
        for h in _KNOWN_EVAL_SOURCE_HINTS:
            if h in pl:
                source_hints.append(h)
    source_hints = sorted(set(source_hints))

    clean_ok, contam_reason = check_task_contamination(
        "",
        question,
        blocked_prompt_shingles=blocked_prompt_shingles,
    )

    reasons: list[str] = []
    if status != "success":
        reasons.append(f"non_success_status:{status or 'missing'}")
    if error is not None:
        reasons.append("row_has_error")
    if not question.strip():
        reasons.append("empty_question")
    if not answer.strip():
        reasons.append("empty_answer")
    if not messages:
        reasons.append("empty_messages")
    if q_fs_paths:
        reasons.append("question_references_local_file")
    elif msg_fs_paths:
        reasons.append("messages_reference_local_file")
    if not clean_ok:
        reasons.append(contam_reason)

    if any(r.startswith(("non_success_status", "row_has_error", "empty_")) for r in reasons):
        disposition = "reject"
    elif any(r.startswith(("question_references_local_file", "messages_reference_local_file", "eval_prompt_overlap", "blocked_eval_task")) for r in reasons):
        disposition = "quarantine"
    else:
        disposition = "admit_pending_rights_and_qid_split"

    return {
        "config": config_name,
        "qid": qid,
        "question_sha256_16": hashlib.sha256(question.encode("utf-8")).hexdigest()[:16] if question else None,
        "status": status,
        "has_error": error is not None,
        "attempts": attempts,
        "latency_s": round(float(latency_s), 2) if isinstance(latency_s, (int, float)) else None,
        "n_messages": len(messages),
        "json_chars": blob_len,
        "exceeds_window_chars": blob_len > max_seq_chars_window,
        "roles": dict(sorted(roles.items())),
        "channels": dict(sorted(channels.items())),
        "recipients": recipients,
        "has_teacher_logits": has_mech,
        "has_activation_traces": has_mech,
        "local_fs_path_count_question": len(q_fs_paths),
        "local_fs_path_count_messages": len(msg_fs_paths),
        "scrubbed_path_hints": _summarize_path_hints(all_fs),
        "eval_or_source_hints": source_hints,
        "disposition": disposition,
        "reasons": reasons,
    }


def detect_cross_seed_qid_duplicates(records_by_config: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Detect shared `qid` roots across different seed configs (`seed_42..seed_57`)."""
    qid_to_cfgs: dict[str, set[str]] = {}
    for cfg, rows in records_by_config.items():
        for r in rows:
            qid = r.get("qid")
            if qid is not None:
                qid_to_cfgs.setdefault(str(qid), set()).add(cfg)
    shared = {q: sorted(cfgs) for q, cfgs in sorted(qid_to_cfgs.items()) if len(cfgs) > 1}
    return {
        "n_configs": len(records_by_config),
        "n_unique_qids": len(qid_to_cfgs),
        "n_shared_qids_across_configs": len(shared),
        "shared_qids_sample": dict(list(shared.items())[:10]),
        "requires_qid_group_split": len(shared) > 0,
    }


def assign_qid_group_splits(
    qids: Sequence[int | str],
    *,
    dev_fraction: float = 0.05,
    test_fraction: float = 0.05,
) -> dict[str, str]:
    """Deterministically assign each unique `qid` to train/dev/test so seeds never leak."""
    if dev_fraction < 0 or test_fraction < 0 or (dev_fraction + test_fraction) >= 1.0:
        raise ValueError("Invalid split fractions")
    mapping: dict[str, str] = {}
    for q in sorted({str(x) for x in qids}):
        bucket = int(hashlib.sha256(f"openresearcher_qid:{q}".encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
        if bucket < test_fraction:
            mapping[q] = "test"
        elif bucket < (test_fraction + dev_fraction):
            mapping[q] = "dev"
        else:
            mapping[q] = "train"
    return mapping


def audit_openresearcher_sample_file(
    sample_path: Path,
    *,
    config_name: str = "seed_42",
    cross_seed_qids: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    blocked_prompt_shingles: Sequence[tuple[str, set[tuple[str, ...]]]] = (),
) -> dict[str, Any]:
    """Audit a downloaded datasets-server sample JSON file and emit a scrubbed summary receipt."""
    raw = json.loads(sample_path.read_text(encoding="utf-8"))
    if isinstance(raw, Mapping) and "rows" in raw:
        items = [x["row"] if isinstance(x, Mapping) and "row" in x else x for x in raw["rows"]]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Unsupported OpenResearcher sample JSON layout")

    row_audits = [
        audit_openresearcher_row(
            r,
            config_name=config_name,
            blocked_prompt_shingles=blocked_prompt_shingles,
        )
        for r in items
    ]
    disp_counts = Counter(a["disposition"] for a in row_audits)
    all_recipients = sorted({rc for a in row_audits for rc in a["recipients"]})
    n = len(row_audits)
    spec = AUXILIARY_TEACHER_DATASETS["openresearcher"]

    receipt: dict[str, Any] = {
        "schema": "distillfall.openresearcher_audit.v1",
        "dataset": spec["hf_repo"],
        "hf_revision": spec["hf_revision"],
        "declared_license": spec["declared_license"],
        "total_dataset_rows": spec["total_rows"],
        "configs_count": len(spec["configs"]),
        "download_gib": spec["download_gib"],
        "uncompressed_gib": spec["uncompressed_gib"],
        "modality": spec["modality"],
        "has_teacher_logits": any(a["has_teacher_logits"] for a in row_audits),
        "has_activation_traces": any(a["has_activation_traces"] for a in row_audits),
        "training_ready": False,
        "sampled_config": config_name,
        "sampled_rows": n,
        "disposition_counts": dict(sorted(disp_counts.items())),
        "rows_with_local_fs_paths": sum(1 for a in row_audits if (a["local_fs_path_count_question"] + a["local_fs_path_count_messages"]) > 0),
        "rows_exceeding_32k_chars": sum(1 for a in row_audits if a["exceeds_window_chars"]),
        "min_messages": min((a["n_messages"] for a in row_audits), default=0),
        "max_messages": max((a["n_messages"] for a in row_audits), default=0),
        "min_json_chars": min((a["json_chars"] for a in row_audits), default=0),
        "max_json_chars": max((a["json_chars"] for a in row_audits), default=0),
        "observed_recipients": all_recipients,
        "row_summaries": row_audits,
        "scrubbed_note": "No raw episode text, answers, or author host paths are stored in this receipt.",
    }
    if cross_seed_qids is not None:
        receipt["cross_seed_duplication"] = detect_cross_seed_qid_duplicates(cross_seed_qids)
    return receipt
