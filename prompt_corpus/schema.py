"""Schema definitions, reason codes, and deterministic ID helpers for prompt-corpus indexing."""

from __future__ import annotations

import hashlib
import re
from typing import Any

MANIFEST_SCHEMA_VERSION = "distillfall.prompt_corpus.manifest_row.v1"
BLUEPRINT_SCHEMA_VERSION = "distillfall.prompt_corpus.blueprint.v1"
RECEIPT_SCHEMA_VERSION = "distillfall.prompt_corpus.inky_receipt.v1"
AGGREGATE_SCHEMA_VERSION = "distillfall.prompt_corpus.aggregate_manifest.v1"

FREE_INKY_MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

# Standardized rejection / hold reason codes (sorted when emitted).
HOLD_REASONS: tuple[str, ...] = (
    "ambiguous_or_too_short",
    "attachment_or_file_ref",
    "credential_or_secret",
    "cryptanalysis",
    "duplicate_exact_prompt",
    "duplicate_mirrored_session",
    "empty_or_boilerplate",
    "existing_worker_overlap",
    "exploit_or_intrusion",
    "non_self_contained_followup",
    "pasted_agent_output",
    "pii_or_client_data",
    "private_code_or_local_path",
    "third_party_model_output",
)

# Output label strictly distinguishes candidate proposals from verified Goose traces.
CANDIDATE_LABEL = "candidate_task_decision"


_WS_RE = re.compile(r"\s+")


def normalize_prompt_text(text: str) -> str:
    """Normalize whitespace and line endings for exact-copy deduplication."""
    return _WS_RE.sub(" ", (text or "").replace("\r\n", "\n").strip())


def stable_hash(value: str) -> str:
    """Return full lowercase hex SHA-256 of UTF-8 encoded string."""
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def make_row_id(
    source_kind: str,
    source_file_sha256: str,
    session_id: str,
    turn_id: str,
    turn_position: int,
) -> str:
    return stable_hash(
        f"row|{source_kind}|{source_file_sha256}|{session_id}|{turn_id}|{turn_position}"
    )[:24]


def make_job_id(row_id: str, lane: str, model_id: str, variant_index: int = 0) -> str:
    return stable_hash(f"job|{row_id}|{lane}|{model_id}|{variant_index}")[:24]


def validate_manifest_row(row: dict[str, Any]) -> None:
    required = (
        "schema",
        "row_id",
        "prompt_sha256",
        "raw_sha256",
        "source_kind",
        "source_file_sha256",
        "session_id",
        "turn_id",
        "turn_position",
        "is_head",
        "parent_head_id",
        "duplicate_of",
        "safety_status",
        "hold_reasons",
        "lane",
    )
    missing = [k for k in required if k not in row]
    if missing:
        raise ValueError(f"Manifest row missing required keys: {missing}")
    if row["safety_status"] not in ("cleared", "held"):
        raise ValueError(f"Invalid safety_status: {row['safety_status']!r}")
    if row["is_head"] and row["parent_head_id"] is not None:
        raise ValueError("Head row must have parent_head_id=None")
    if not row["is_head"] and not row["parent_head_id"]:
        raise ValueError("Follow-up row must link to a non-empty parent_head_id")
