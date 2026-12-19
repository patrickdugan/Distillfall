"""Distillfall: turn independently reviewed routing decisions into draft SFT rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCHEMA = "datagoblin.distillfall.v1"
MAX_BYTES = 32 * 1024 * 1024
MAX_ROWS = 20_000
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
SHA = re.compile(r"[a-f0-9]{64}")
CANDIDATE_FIELDS = {"root_id", "teacher_id", "action", "evidence_ids"}
ACTIONS = {"route", "abstain"}
SPLITS = {"train", "dev", "calibration", "test", "sealed"}
LANES = {"hard_case", "random_audit"}


def canonical(value: Any) -> str:
    """Use the existing DataGoblin wire representation for portable receipts."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _identifier(value: Any) -> bool:
    return isinstance(value, str) and ID.fullmatch(value) is not None


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 8_192


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {value}")


def _rows(raw: bytes, name: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=_pairs, parse_constant=_constant)
        except ValueError as exc:
            raise ValueError(f"{name} row {number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{name} row {number}: expected a JSON object")
        result.append(row)
        if len(result) > MAX_ROWS:
            raise ValueError(f"{name}: row limit exceeded")
    return result


def _read(path: Path) -> bytes:
    with path.open("rb") as source:
        data = source.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("input byte limit exceeded")
    return data


def _answer(row: dict[str, Any]) -> tuple[str, tuple[str, ...]] | None:
    action, ids = row.get("action"), row.get("evidence_ids")
    if not _identifier(action) or action not in ACTIONS:
        return None
    if not isinstance(ids, list) or any(not _identifier(x) for x in ids):
        return None
    if len(ids) > 16 or len(set(ids)) != len(ids) or (action == "route") != bool(ids):
        return None
    return action, tuple(sorted(ids))


def _evidence(row: dict[str, Any]) -> dict[str, str] | None:
    records = row.get("evidence")
    if not isinstance(records, dict) or not 1 <= len(records) <= 32:
        return None
    if any(not _identifier(key) or not _text(value) for key, value in records.items()):
        return None
    return records


def _reviewed_example(row: dict[str, Any]) -> bool:
    records = _evidence(row)
    answer = _answer(row)
    return (
        records is not None
        and answer is not None
        and all(key in records for key in answer[1])
        and _identifier(row.get("reviewer_id"))
        and _identifier(row.get("source_id"))
        and _text(row.get("rights_ref"))
        and _text(row.get("prompt"))
        and _text(row.get("reason"))
        and isinstance(row.get("source_sha256"), str)
        and SHA.fullmatch(row["source_sha256"]) is not None
    )


def _dump_rows(path: Path, rows: list[dict[str, Any]]) -> str:
    payload = "".join(canonical(row) + "\n" for row in rows).encode("utf-8")
    path.write_bytes(payload)
    return _digest(payload)


def _load_staged_sources(manifest_path: Path, manifest_sha256: str) -> dict[str, dict[str, str]]:
    """Pin an operator-approved dataflow staged-sources manifest and index approved train shards."""
    raw = _read(manifest_path)
    if not SHA.fullmatch(manifest_sha256) or _digest(raw) != manifest_sha256:
        raise ValueError("staged manifest does not match its operator-supplied SHA-256")
    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_constant)
    except ValueError as exc:
        raise ValueError("staged manifest: invalid JSON") from exc
    if not isinstance(doc, dict) or doc.get("schema") != "distillfall.staged-sources.v1":
        raise ValueError("staged manifest: invalid schema")
    files = doc.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("staged manifest: no approved staged files")
    approved: dict[str, dict[str, str]] = {}
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError("staged manifest: invalid file entry")
        sid = entry.get("id")
        sha = entry.get("sha256")
        rights_ref = entry.get("rights_ref")
        review_ref = entry.get("review_ref")
        split = entry.get("split")
        if (
            not _identifier(sid)
            or sid in approved
            or split != "train"
            or not isinstance(sha, str)
            or SHA.fullmatch(sha) is None
            or not _text(rights_ref)
            or not _text(review_ref)
        ):
            raise ValueError("staged manifest: incomplete or duplicate approved train entry")
        approved[sid] = {
            "sha256": sha,
            "rights_ref": rights_ref,
            "review_ref": review_ref,
        }
    return approved


def build(
    candidates_path: Path,
    review_path: Path,
    review_sha256: str,
    out: Path,
    *,
    staged_manifest_path: Path | None = None,
    staged_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Require the operator's pinned review and custody ledger, separate from proposer input."""
    if (staged_manifest_path is None) != (staged_manifest_sha256 is None):
        raise ValueError("staged manifest path and SHA-256 must be provided together")
    staged_sources: dict[str, dict[str, str]] | None = None
    if staged_manifest_path is not None and staged_manifest_sha256 is not None:
        staged_sources = _load_staged_sources(staged_manifest_path, staged_manifest_sha256)

    trusted_bytes = _read(review_path)
    if not SHA.fullmatch(review_sha256) or _digest(trusted_bytes) != review_sha256:
        raise ValueError("review ledger does not match its operator-supplied SHA-256")
    reviewed = _rows(trusted_bytes, "review ledger")
    custody: dict[str, dict[str, Any]] = {}
    splits_by_family: dict[str, set[str]] = defaultdict(set)
    for row in reviewed:
        root, family = row.get("root_id"), row.get("family_id")
        split, lane = row.get("split"), row.get("sample_lane")
        if not all(_identifier(x) for x in (root, family, split, lane)):
            raise ValueError("review ledger: invalid root, family, split, or sample lane")
        if split not in SPLITS or lane not in LANES or root in custody:
            raise ValueError("review ledger: unknown split/lane or duplicate root")
        if lane == "random_audit" and split == "train":
            raise ValueError("review ledger: random-audit rows must not be in train")
        custody[root] = row
        splits_by_family[family].add(split)
        if split == "train" and row.get("rights_status") == "approved" and not _reviewed_example(row):
            raise ValueError("review ledger: incomplete approved training review")
    blocked_families = {family for family, splits in splits_by_family.items() if "train" in splits and len(splits) > 1}

    proposer_bytes = _read(candidates_path)
    proposals = _rows(proposer_bytes, "candidates")
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    by_action: Counter[str] = Counter()
    evidence_rows: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for row in proposals:
        root, teacher = row.get("root_id"), row.get("teacher_id")
        reference = custody.get(root) if _identifier(root) else None
        answer = _answer(row)
        reason = None
        if set(row) != CANDIDATE_FIELDS or not _identifier(root) or not _identifier(teacher) or answer is None:
            reason = "invalid_candidate"
        elif reference is None:
            reason = "unknown_root"
        elif reference["split"] != "train":
            reason = "non_train"
        elif reference["family_id"] in blocked_families:
            reason = "family_split_collision"
        elif reference.get("rights_status") != "approved":
            reason = "rights_not_approved"
        elif teacher == reference["reviewer_id"]:
            reason = "self_review"
        elif _answer(reference) != answer:
            reason = "review_mismatch"
        elif root in seen:
            reason = "duplicate_root"
        elif staged_sources is not None:
            staged = staged_sources.get(reference["source_id"])
            ref_review = reference.get("review_ref")
            if (
                staged is None
                or staged["sha256"] != reference["source_sha256"]
                or staged["rights_ref"] != reference["rights_ref"]
                or (ref_review is not None and ref_review != staged["review_ref"])
            ):
                reason = "lineage_mismatch"
        if reason is not None:
            counts[reason] += 1
            # No prompt, label, source pathname, or free-form teacher output in reject receipts.
            excluded.append({"reason": reason, "candidate_sha256": _digest(canonical(row).encode("utf-8"))})
            continue

        assert reference is not None and answer is not None
        seen.add(root)
        action, evidence_ids = answer
        by_action[action] += 1
        prompt = canonical({"task": reference["prompt"], "evidence": reference["evidence"]})
        completion = canonical({"action": action, "evidence_ids": evidence_ids, "reason": reference["reason"]})
        meta: dict[str, Any] = {
            "teacher_id": teacher,
            "reviewer_id": reference["reviewer_id"],
            "review_sha256": review_sha256,
            "source_id": reference["source_id"],
            "source_sha256": reference["source_sha256"],
            "rights_ref": reference["rights_ref"],
            "sample_lane": "hard_case",
        }
        if staged_manifest_sha256 is not None and staged_sources is not None:
            meta["staged_manifest_sha256"] = staged_manifest_sha256
            meta["review_ref"] = staged_sources[reference["source_id"]]["review_ref"]
        evidence_rows.append(
            {
                "root_id": root,
                "family_id": reference["family_id"],
                "split": "train",
                "source_rights_review_required": False,
                "training_ready": False,
                "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}],
                "distillfall": meta,
            }
        )

    out.mkdir(parents=True, exist_ok=False)
    input_sha256: dict[str, str] = {"review": review_sha256, "candidates": _digest(proposer_bytes)}
    if staged_manifest_sha256 is not None:
        input_sha256["staged_manifest"] = staged_manifest_sha256
    manifest = {
        "schema": SCHEMA,
        "training_ready": False,
        "input_sha256": input_sha256,
        "input_rows": {"review": len(reviewed), "candidates": len(proposals)},
        "admitted": {"rows": len(evidence_rows), "roots": len(seen), "by_action": dict(by_action)},
        "rejected": dict(counts),
        "mixed_split_families": len(blocked_families),
        "outputs": {
            "candidates_for_curate.jsonl": _dump_rows(out / "candidates_for_curate.jsonl", evidence_rows),
            "excluded.jsonl": _dump_rows(out / "excluded.jsonl", excluded),
        },
    }
    # A run without its final manifest is incomplete, not training input.
    (out / "manifest.json").write_bytes((canonical(manifest) + "\n").encode("utf-8"))
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--review-sha256", required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--staged-manifest", type=Path, default=None)
    parser.add_argument("--staged-manifest-sha256", default=None)
    args = parser.parse_args(argv)
    try:
        manifest = build(
            args.candidates,
            args.review,
            args.review_sha256,
            args.out,
            staged_manifest_path=args.staged_manifest,
            staged_manifest_sha256=args.staged_manifest_sha256,
        )
    except (OSError, ValueError) as exc:
        print(canonical({"error": "distillfall_error", "detail": str(exc)}), file=sys.stderr)
        return 2
    print(canonical({"admitted": manifest["admitted"], "rejected": manifest["rejected"], "training_ready": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
