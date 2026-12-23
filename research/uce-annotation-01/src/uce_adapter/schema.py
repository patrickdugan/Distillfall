"""Immutable digest helpers and strict runtime schema validation (zero external deps)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

ADAPTER_VERSION = "0.1.0"
UCE_ANNOTATION_SCHEMA = "distillfall.uce_annotation.v1"
SHARD_SIDECAR_SCHEMA = "distillfall.shard_uce_sidecar.v1"
BYOK_MANIFEST_SCHEMA = "distillfall.byok_export_manifest.v1"

HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
HEX40_RE = re.compile(r"^[a-f0-9]{40}$")
HEX16_RE = re.compile(r"^[a-f0-9]{16}$")
CONTRIB_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")

NON_CERTIFYING_FLAGS: dict[str, bool] = {
    "certifies_correctness": False,
    "certifies_rights": False,
    "certifies_safety": False,
    "certifies_provenance": False,
}

ALLOWED_VISIBILITIES = {"private_local", "consortium_aggregate", "acl_shared", "public_cc_by"}
ALLOWED_COVERAGE_STATUS = {"observed_full", "observed_sample", "unavailable_raw_text"}


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_json(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze_existing_labels(labels: dict[str, Any] | None) -> tuple[dict[str, Any], str]:
    frozen = copy.deepcopy(labels) if labels is not None else {}
    if not isinstance(frozen, dict):
        raise TypeError("existing_labels must be a dict or None")
    return frozen, sha256_json(frozen)


def _require_hex(val: Any, regex: re.Pattern[str], field: str) -> None:
    if not isinstance(val, str) or not regex.fullmatch(val):
        raise ValueError(f"{field} must match {regex.pattern}, got {val!r}")


def _require_non_neg_int(val: Any, field: str) -> None:
    if type(val) is not int or val < 0:
        raise ValueError(f"{field} must be a non-negative integer, got {val!r}")


def _require_prob(val: Any, field: str) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"{field} must be finite in [0, 1], got {val!r}")


def validate_annotation_record(rec: dict[str, Any], *, text: str | None = None) -> None:
    """Validate one distillfall.uce_annotation.v1 record and optional offset/digest integrity."""
    if not isinstance(rec, dict):
        raise ValueError("annotation record must be a dict")
    if rec.get("schema") != UCE_ANNOTATION_SCHEMA:
        raise ValueError(f"invalid schema: {rec.get('schema')!r}")

    required = {
        "schema", "record_id", "source_ref", "source_sha256", "text_sha256",
        "char_length", "token_count", "model_pin", "preprocessing", "threshold",
        "top_k", "chunks", "document_concepts", "existing_labels_preserved",
        "existing_labels_sha256", "certification_flags",
    }
    missing = required - set(rec)
    if missing:
        raise ValueError(f"missing required fields: {sorted(missing)}")
    allowed = required | {"calibration_ref"}
    extra = set(rec) - allowed
    if extra:
        raise ValueError(f"unexpected fields: {sorted(extra)}")

    _require_hex(rec["source_sha256"], HEX64_RE, "source_sha256")
    _require_hex(rec["text_sha256"], HEX64_RE, "text_sha256")
    _require_hex(rec["existing_labels_sha256"], HEX64_RE, "existing_labels_sha256")
    _require_non_neg_int(rec["char_length"], "char_length")
    _require_non_neg_int(rec["token_count"], "token_count")
    _require_prob(rec["threshold"], "threshold")

    top_k = rec["top_k"]
    if type(top_k) is not int or not (1 <= top_k <= 128):
        raise ValueError(f"top_k must be int in [1, 128], got {top_k!r}")

    # Hard non-certification invariant.
    cflags = rec["certification_flags"]
    if cflags != NON_CERTIFYING_FLAGS:
        raise ValueError(
            "certification_flags must be strictly False for correctness, rights, safety, and provenance"
        )

    # Verify frozen existing labels digest.
    if not isinstance(rec["existing_labels_preserved"], dict):
        raise ValueError("existing_labels_preserved must be a dict")
    if sha256_json(rec["existing_labels_preserved"]) != rec["existing_labels_sha256"]:
        raise ValueError("existing_labels_sha256 mismatch (existing labels tampered or corrupted)")

    # Validate model_pin.
    mp = rec["model_pin"]
    if not isinstance(mp, dict):
        raise ValueError("model_pin must be a dict")
    mp_req = {
        "repo_id", "revision", "encoder_sha256", "embedder_sha256", "labels_sha256",
        "num_features", "adapter_version", "dtype_embedder", "dtype_head", "device",
    }
    if set(mp) != mp_req:
        raise ValueError(f"model_pin keys mismatch: got {sorted(mp)}")
    _require_hex(mp["revision"], HEX40_RE, "model_pin.revision")
    _require_hex(mp["encoder_sha256"], HEX64_RE, "model_pin.encoder_sha256")
    _require_hex(mp["embedder_sha256"], HEX64_RE, "model_pin.embedder_sha256")
    _require_hex(mp["labels_sha256"], HEX64_RE, "model_pin.labels_sha256")
    if mp["dtype_head"] != "float32":
        raise ValueError("model_pin.dtype_head must be float32")
    num_features = mp["num_features"]
    if type(num_features) is not int or num_features < 1:
        raise ValueError("model_pin.num_features must be positive int")

    # Validate preprocessing.
    pp = rec["preprocessing"]
    if not isinstance(pp, dict) or pp.get("pooling") != "max_across_chunks":
        raise ValueError("preprocessing.pooling must be 'max_across_chunks'")
    if type(pp.get("max_seq_length")) is not int or not (1 <= pp["max_seq_length"] <= 8192):
        raise ValueError("invalid preprocessing.max_seq_length")

    # Validate chunks and offsets.
    chunks = rec["chunks"]
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("chunks must be a non-empty list")
    char_len = rec["char_length"]
    for idx, ch in enumerate(chunks):
        if ch.get("chunk_index") != idx:
            raise ValueError(f"chunk_index mismatch at {idx}: {ch.get('chunk_index')!r}")
        cs, ce = ch["char_start"], ch["char_end"]
        ts, te = ch["token_start"], ch["token_end"]
        _require_non_neg_int(cs, f"chunks[{idx}].char_start")
        _require_non_neg_int(ce, f"chunks[{idx}].char_end")
        _require_non_neg_int(ts, f"chunks[{idx}].token_start")
        _require_non_neg_int(te, f"chunks[{idx}].token_end")
        if cs > ce or ce > char_len:
            raise ValueError(f"invalid char span [{cs}, {ce}] for char_length={char_len}")
        if ts > te:
            raise ValueError(f"invalid token span [{ts}, {te}]")
        _require_hex(ch["chunk_sha256"], HEX64_RE, f"chunks[{idx}].chunk_sha256")
        if text is not None:
            piece = text[cs:ce]
            if sha256_text(piece) != ch["chunk_sha256"]:
                raise ValueError(f"chunks[{idx}].chunk_sha256 does not match text[{cs}:{ce}]")
        cids, scs, act = ch["concept_ids"], ch["scores"], ch["active_concept_ids"]
        if len(cids) != len(scs) or len(cids) > top_k:
            raise ValueError(f"chunks[{idx}] concept_ids/scores length mismatch or exceeds top_k")
        if cids != sorted(set(cids)):
            raise ValueError(f"chunks[{idx}].concept_ids must be strictly sorted unique ints")
        for cid, sc in zip(cids, scs):
            if type(cid) is not int or not (0 <= cid < num_features):
                raise ValueError(f"invalid concept_id {cid!r}")
            _require_prob(sc, f"chunks[{idx}].scores")
        score_map = dict(zip(cids, scs))
        expected_act = [c for c in cids if score_map[c] > rec["threshold"]]
        if act != expected_act:
            raise ValueError(f"chunks[{idx}].active_concept_ids inconsistent with threshold {rec['threshold']}")

    if text is not None:
        if len(text) != char_len:
            raise ValueError(f"char_length mismatch: {len(text)} != {char_len}")
        if sha256_text(text) != rec["text_sha256"]:
            raise ValueError("text_sha256 mismatch")

    # Validate document_concepts.
    dc = rec["document_concepts"]
    d_ids, d_scs, d_act, d_best = dc["concept_ids"], dc["scores"], dc["active_concept_ids"], dc["best_chunk_index"]
    if not (len(d_ids) == len(d_scs) == len(d_best)) or len(d_ids) > top_k:
        raise ValueError("document_concepts array length mismatch or exceeds top_k")
    if d_ids != sorted(set(d_ids)):
        raise ValueError("document_concepts.concept_ids must be strictly sorted unique ints")
    d_map = dict(zip(d_ids, d_scs))
    if d_act != [c for c in d_ids if d_map[c] > rec["threshold"]]:
        raise ValueError("document_concepts.active_concept_ids inconsistent with threshold")
    for b in d_best:
        if type(b) is not int or not (0 <= b < len(chunks)):
            raise ValueError(f"invalid best_chunk_index {b!r}")

    cal = rec.get("calibration_ref")
    if cal is not None:
        if not isinstance(cal, dict):
            raise ValueError("calibration_ref must be dict or None")
        if "cal_split_sha256" in cal:
            _require_hex(cal["cal_split_sha256"], HEX64_RE, "calibration_ref.cal_split_sha256")


def validate_shard_sidecar(sidecar: dict[str, Any]) -> None:
    if sidecar.get("schema") != SHARD_SIDECAR_SCHEMA:
        raise ValueError(f"invalid shard sidecar schema: {sidecar.get('schema')!r}")
    _require_hex(sidecar["base_index_sha256"], HEX64_RE, "base_index_sha256")
    _require_hex(sidecar["model_revision"], HEX40_RE, "model_revision")
    _require_hex(sidecar["labels_sha256"], HEX64_RE, "labels_sha256")
    if sidecar.get("coverage_status") not in ALLOWED_COVERAGE_STATUS:
        raise ValueError(f"invalid coverage_status: {sidecar.get('coverage_status')!r}")
    if sidecar.get("association_disclaimer") != "observational_hypothesis_only_not_causal_attribution":
        raise ValueError("missing mandatory observational association disclaimer")


def validate_byok_manifest(manifest: dict[str, Any]) -> None:
    if manifest.get("schema") != BYOK_MANIFEST_SCHEMA:
        raise ValueError(f"invalid BYOK manifest schema: {manifest.get('schema')!r}")
    cid = manifest.get("contributor_id", "")
    if not isinstance(cid, str) or not CONTRIB_ID_RE.fullmatch(cid):
        raise ValueError(f"invalid contributor_id: {cid!r}")
    if type(manifest.get("consent_epoch")) is not int or manifest["consent_epoch"] < 1:
        raise ValueError("consent_epoch must be int >= 1")
    if manifest.get("reviewer_confirmed") is not True:
        raise ValueError("reviewer_confirmed must be True before export")
    if manifest.get("raw_text_included") is not False:
        raise ValueError("raw_text_included must be False (never export raw private traces)")
    if manifest.get("secrets_scan_passed") is not True:
        raise ValueError("secrets_scan_passed must be True")
    _require_hex(manifest["model_revision"], HEX40_RE, "model_revision")
    _require_hex(manifest["labels_sha256"], HEX64_RE, "labels_sha256")
    ar = manifest["access_rights"]
    if ar.get("visibility") not in ALLOWED_VISIBILITIES:
        raise ValueError(f"invalid visibility: {ar.get('visibility')!r}")
    if ar.get("revocable") is not True:
        raise ValueError("access_rights.revocable must be True")
    # Verify manifest_sha256 over payload without manifest_sha256 itself.
    expected_sha = manifest.get("manifest_sha256")
    _require_hex(expected_sha, HEX64_RE, "manifest_sha256")
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if sha256_json(payload) != expected_sha:
        raise ValueError("manifest_sha256 mismatch")
    for e in manifest["entries"]:
        _require_hex(e["doc_sha256"], HEX64_RE, "entry.doc_sha256")
        _require_hex(e["relaxed_text_sha256"], HEX64_RE, "entry.relaxed_text_sha256")
        _require_hex(e["simhash64_hex"], HEX16_RE, "entry.simhash64_hex")
        _require_hex(e["lineage_group_hash"], HEX64_RE, "entry.lineage_group_hash")
        if e.get("certifies_nothing") is not True:
            raise ValueError("entry.certifies_nothing must be True")
        if len(e["concept_ids"]) != len(e["quantized_scores_u8"]) or len(e["concept_ids"]) > 128:
            raise ValueError("entry concept_ids/quantized_scores_u8 length mismatch")
        if any(type(q) is not int or not (0 <= q <= 255) for q in e["quantized_scores_u8"]):
            raise ValueError("quantized_scores_u8 entries must be ints in [0, 255]")
