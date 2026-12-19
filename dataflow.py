"""Stage approved DataOgre inputs and small, unmerged adapter releases locally."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from distillfall import canonical

SHA256 = re.compile(r"[a-f0-9]{64}")
REVISION = re.compile(r"[a-f0-9]{40}")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
BASE_MODEL = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
ADAPTER_FILES = {"adapter_config.json", "adapter_model.safetensors"}
MAX_ADAPTER_BYTES = 50 * 1024 * 1024
MAX_SOURCE_BYTES = 1024 * 1024 * 1024


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _approved_lock(path: Path, pin: str, kind: str) -> list[Any]:
    with path.open("rb") as f:
        raw = f.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("operator lock is too large")
    if not SHA256.fullmatch(pin) or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("operator lock SHA-256 mismatch")
    lock = json.loads(raw)
    if not isinstance(lock, dict) or lock.get("schema") != f"distillfall.{kind}.v1":
        raise ValueError("invalid lock schema")
    entries = lock.get("entries")
    if not isinstance(entries, list) or not entries or len(entries) > 64:
        raise ValueError("lock must contain one to 64 entries")
    return entries


def _name(x: Any) -> bool:
    return isinstance(x, str) and NAME.fullmatch(x) is not None


def _record(x: Any) -> bool:
    return isinstance(x, str) and 1 <= len(x.strip()) <= 512


def _path(root: Path, filename: Any) -> Path:
    if not _name(filename):
        raise ValueError("artifact name must be a plain filename")
    path = root / filename
    if path.is_symlink() or not path.is_file():
        raise ValueError("artifact must be a local regular file, not a symlink")
    return path


def _verify(path: Path, sha: Any, cap: int) -> tuple[int, str]:
    if not isinstance(sha, str) or not SHA256.fullmatch(sha):
        raise ValueError("expected artifact SHA-256 is required")
    size = path.stat().st_size
    if not 0 < size <= cap:
        raise ValueError("artifact exceeds size cap or is empty")
    seen = file_hash(path)
    if seen != sha:
        raise ValueError("artifact SHA-256 mismatch")
    return size, seen


def _copy(entries: list[tuple[Path, dict[str, Any]]], out: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    # Validation precedes directory creation. A missing manifest means an interrupted stage.
    out.mkdir(parents=True, exist_ok=False)
    receipt_files = []
    for source, row in entries:
        target = out / source.name
        with target.open("xb") as dest, source.open("rb") as src:
            shutil.copyfileobj(src, dest)
        _verify(target, row["sha256"], row["bytes"])
        if target.stat().st_size != row["bytes"]:
            raise ValueError("staged size changed")
        receipt_files.append(row)
    result = {**manifest, "files": receipt_files}
    (out / "manifest.json").write_bytes((canonical(result) + "\n").encode())
    return result


def stage_data(lock: Path, pin: str, source_root: Path, out: Path) -> dict[str, Any]:
    """Copy only approved, rights-cleared training candidates into a private work directory."""
    entries: list[tuple[Path, dict[str, Any]]] = []
    excluded: list[dict[str, Any]] = []
    seen: set[str] = set()
    used = 0
    for row in _approved_lock(lock, pin, "sources"):
        if not isinstance(row, dict) or not _name(row.get("id")) or row["id"] in seen:
            raise ValueError("invalid or duplicate source id")
        seen.add(row["id"])
        if row.get("rights") != "approved" or row.get("split") != "train":
            excluded.append({"id": row["id"], "reason": "not_approved_train"})
            continue
        if not all(_record(row.get(key)) for key in ("source_uri", "rights_ref", "review_ref")):
            raise ValueError("approved source needs provenance, rights and review references")
        path = _path(source_root, row.get("file"))
        if path.suffix not in {".jsonl", ".parquet"} or any(path.name == p.name for p, _ in entries):
            raise ValueError("only unique JSONL or Parquet training shards are staged")
        size, sha = _verify(path, row.get("sha256"), MAX_SOURCE_BYTES - used)
        used += size
        info = {k: row[k] for k in ("id", "source_uri", "rights_ref", "review_ref", "split")}
        entries.append((path, {**info, "file": path.name, "sha256": sha, "bytes": size}))
    return _copy(entries, out, {
        "schema": "distillfall.staged-sources.v1", "operator_lock_sha256": pin,
        "training_ready": False, "excluded": excluded,
    })


def _adapter_only(path: Path) -> None:
    """Inspect a standard SafeTensors header without deserializing weights."""
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 1 <= size <= 2 * 1024 * 1024:
            raise ValueError("invalid or oversized SafeTensors header")
        header = json.loads(f.read(size))
    if not isinstance(header, dict):
        raise ValueError("invalid SafeTensors header")
    names = set(header) - {"__metadata__"}
    if not names or any(".lora_A." not in name and ".lora_B." not in name for name in names):
        raise ValueError("adapter capsule accepts LoRA A/B tensors only, not full or merged weights")
    intervals: list[tuple[int, int]] = []
    for name in names:
        item = header[name]
        offsets = item.get("data_offsets") if isinstance(item, dict) else None
        shape = item.get("shape") if isinstance(item, dict) else None
        width = {"F16": 2, "BF16": 2, "F32": 4}.get(item.get("dtype")) if isinstance(item, dict) else None
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(type(v) is int for v in offsets):
            raise ValueError("invalid adapter offsets")
        if not isinstance(shape, list) or len(shape) != 2 or not all(type(v) is int and v > 0 for v in shape):
            raise ValueError("adapter must contain positive matrix shapes")
        start, end = offsets
        if width is None or start < 0 or end - start != shape[0] * shape[1] * width:
            raise ValueError("invalid LoRA matrix byte extent")
        intervals.append((start, end))
    at = 0
    for start, end in sorted(intervals):
        if start != at:
            raise ValueError("overlapping or noncontiguous adapter tensors")
        at = end
    if at != path.stat().st_size - (8 + size):
        raise ValueError("adapter has missing or unaccounted tensor bytes")


def stage_adapter(lock: Path, pin: str, source_root: Path, out: Path) -> dict[str, Any]:
    """Stage only signed-off PEFT files; never include base or GGUF weights."""
    rows = _approved_lock(lock, pin, "adapter-release")
    if len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("one adapter release per lock")
    row = rows[0]
    if row.get("distribution") != "approved" or not all(
        _record(row.get(key)) for key in ("rights_ref", "training_manifest_ref")
    ):
        raise ValueError("adapter publication and training lineage must be cleared")
    base, revision = row.get("base_model"), row.get("base_revision")
    if not isinstance(base, str) or not BASE_MODEL.fullmatch(base):
        raise ValueError("exact owner/model base is required")
    if not isinstance(revision, str) or not REVISION.fullmatch(revision):
        raise ValueError("full base model revision is required")
    files = row.get("files")
    if not isinstance(files, dict) or set(files) != ADAPTER_FILES:
        raise ValueError("only adapter_config.json and adapter_model.safetensors may be released")
    verified: list[tuple[Path, dict[str, Any]]] = []
    used = 0
    for name in sorted(files):
        path = _path(source_root, name)
        size, sha = _verify(path, files[name], MAX_ADAPTER_BYTES - used)
        used += size
        verified.append((path, {"file": name, "sha256": sha, "bytes": size}))
    config = json.loads((source_root / "adapter_config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("peft_type") != "LORA" or config.get("base_model_name_or_path") != base:
        raise ValueError("PEFT LoRA config does not match the pinned base model")
    if config.get("revision") not in (None, revision):
        raise ValueError("adapter config disagrees with pinned base revision")
    _adapter_only(source_root / "adapter_model.safetensors")
    return _copy(verified, out, {
        "schema": "distillfall.staged-adapter.v1", "operator_lock_sha256": pin,
        "base_model": base, "base_revision": revision, "rights_ref": row["rights_ref"],
        "training_manifest_ref": row["training_manifest_ref"], "runtime_load_verified": False,
    })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("data", "adapter"))
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        stage = stage_data if args.mode == "data" else stage_adapter
        result = stage(args.lock, args.lock_sha256, args.source_root, args.out)
    except (OSError, ValueError, TypeError) as exc:
        print(canonical({"error": "stage_error", "detail": str(exc)}), file=sys.stderr)
        return 2
    print(canonical({"schema": result["schema"], "staged_files": len(result["files"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
