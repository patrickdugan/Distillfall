"""Streaming corpus parser for Codex, Claude Code, Drive tars, and Antigravity transcripts.

Extracts ONLY genuine user requests:
- First genuine user request per session -> head (is_head=True, parent_head_id=None)
- All subsequent genuine user prompts -> follow-ups linked to parent_head_id
- Excludes assistant turns, tool results, system/developer blocks, and injected wrappers
- Deduplicates mirrored sessions and exact prompt copies while preserving provenance
- Writes resumable manifest JSONL and API-safe blueprint JSONL outside Git
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

try:
    import zstandard as zstd
except ImportError:  # pragma: no cover
    zstd = None

from .safety import classify_prompt, is_boilerplate, sanitize_for_api
from .schema import (
    BLUEPRINT_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    make_row_id,
    normalize_prompt_text,
    stable_hash,
)

_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*([\s\S]*?)\s*</USER_REQUEST>", re.IGNORECASE)
_META_BLOCK_RE = re.compile(
    r"<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE|EPHEMERAL_MESSAGE)>[\s\S]*?"
    r"</(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE|EPHEMERAL_MESSAGE)>",
    re.IGNORECASE,
)


def win_long_path(path: str | Path) -> str:
    """Apply Windows \\\\?\\ prefix when needed to avoid MAX_PATH errors."""
    s = str(path)
    if os.name == "nt" and not s.startswith("\\\\?\\") and len(s) >= 240:
        return "\\\\?\\" + os.path.abspath(s)
    return s


def file_sha256_head_tail(path: str | Path, *, full_limit_bytes: int = 64 * 1024 * 1024) -> str:
    """Compute full SHA-256 for files <= full_limit_bytes; deterministic sampled hash for huge files."""
    lp = win_long_path(path)
    size = os.path.getsize(lp)
    h = hashlib.sha256()
    with open(lp, "rb") as fh:
        if size <= full_limit_bytes:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        else:
            h.update(f"sampled:{size}:".encode("ascii"))
            h.update(fh.read(2 << 20))
            fh.seek(size // 2)
            h.update(fh.read(2 << 20))
            fh.seek(max(0, size - (2 << 20)))
            h.update(fh.read(2 << 20))
    return h.hexdigest()


@dataclass(frozen=True)
class RawUserTurn:
    source_kind: str
    source_file_sha256: str
    source_relpath: str
    session_id: str
    turn_id: str
    timestamp: str | None
    text: str


def _extract_codex_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("input_text", "text"):
                txt = item.get("text")
                if isinstance(txt, str) and txt:
                    parts.append(txt)
        return "\n".join(parts)
    return ""


def _open_jsonl_stream(path: str | Path) -> Iterator[str]:
    lp = win_long_path(path)
    if str(path).lower().endswith(".zst"):
        if zstd is None:
            raise RuntimeError("zstandard is required to stream .zst files")
        dctx = zstd.ZstdDecompressor()
        with open(lp, "rb") as raw_fh:
            with dctx.stream_reader(raw_fh) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
                for line in text_stream:
                    yield line
    else:
        with open(lp, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                yield line


def parse_codex_session_stream(
    lines: Iterator[str],
    *,
    source_kind: str,
    source_file_sha256: str,
    source_relpath: str,
    fallback_session_id: str,
) -> Iterator[RawUserTurn]:
    """Stream genuine user turns from a Codex rollout JSONL."""
    session_id = fallback_session_id
    for idx, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        t = obj.get("type")
        payload = obj.get("payload")
        if t == "session_meta" and isinstance(payload, dict):
            sid = payload.get("id") or payload.get("session_id")
            if isinstance(sid, str) and sid.strip():
                session_id = sid.strip()
            continue
        if t == "response_item" and isinstance(payload, dict):
            if payload.get("type") != "message" or payload.get("role") != "user":
                continue
            text = _extract_codex_text(payload.get("content")).strip()
            if not text or is_boilerplate(text):
                continue
            turn_id = str(payload.get("id") or obj.get("ordinal") or idx)
            yield RawUserTurn(
                source_kind=source_kind,
                source_file_sha256=source_file_sha256,
                source_relpath=source_relpath,
                session_id=session_id,
                turn_id=turn_id,
                timestamp=obj.get("timestamp"),
                text=text,
            )


def _extract_claude_text(message: Any) -> tuple[str, bool]:
    """Return (text, has_tool_result_only_or_present)."""
    if not isinstance(message, dict):
        return "", False
    if message.get("role") not in (None, "user"):
        return "", False
    content = message.get("content")
    if isinstance(content, str):
        return content, False
    if isinstance(content, list):
        has_tool_result = False
        text_parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            bt = block.get("type")
            if bt == "tool_result":
                has_tool_result = True
            elif bt == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
        return "\n".join(text_parts), has_tool_result
    return "", False


def parse_claude_session_stream(
    lines: Iterator[str],
    *,
    source_kind: str,
    source_file_sha256: str,
    source_relpath: str,
    fallback_session_id: str,
) -> Iterator[RawUserTurn]:
    """Stream genuine user turns from a Claude Code project JSONL."""
    session_id = fallback_session_id
    for idx, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("type") != "user":
            continue
        if obj.get("isMeta") or obj.get("isCompactSummary") or obj.get("isSidechain"):
            # Skip injected meta messages, compact summaries, and sidechain subagents.
            continue
        sid = obj.get("sessionId")
        if isinstance(sid, str) and sid.strip():
            session_id = sid.strip()
        text, has_tool_result = _extract_claude_text(obj.get("message"))
        if has_tool_result:
            continue
        text = text.strip()
        if not text or is_boilerplate(text):
            continue
        turn_id = str(obj.get("uuid") or obj.get("promptId") or idx)
        yield RawUserTurn(
            source_kind=source_kind,
            source_file_sha256=source_file_sha256,
            source_relpath=source_relpath,
            session_id=session_id,
            turn_id=turn_id,
            timestamp=obj.get("timestamp"),
            text=text,
        )


def parse_agy_transcript_stream(
    lines: Iterator[str],
    *,
    source_kind: str,
    source_file_sha256: str,
    source_relpath: str,
    session_id: str,
) -> Iterator[RawUserTurn]:
    """Stream genuine user requests from an Antigravity transcript.jsonl."""
    for idx, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("type") != "USER_INPUT" or obj.get("source") != "USER_EXPLICIT":
            continue
        raw = obj.get("content")
        if not isinstance(raw, str):
            continue
        m = _USER_REQUEST_RE.search(raw)
        text = m.group(1).strip() if m else _META_BLOCK_RE.sub("", raw).strip()
        if not text or is_boilerplate(text):
            continue
        turn_id = str(obj.get("step_index") if obj.get("step_index") is not None else idx)
        yield RawUserTurn(
            source_kind=source_kind,
            source_file_sha256=source_file_sha256,
            source_relpath=source_relpath,
            session_id=session_id,
            turn_id=turn_id,
            timestamp=obj.get("created_at"),
            text=text,
        )


def load_existing_worker_overlap_hashes(
    staging_root: Path,
) -> tuple[set[str], set[str]]:
    """Collect root_ids and normalized prompt hashes from goose-dataogre-01 and recipe-01."""
    overlap_ids: set[str] = set()
    overlap_hashes: set[str] = set()

    recipe_dir = staging_root / "recipe-01"
    if recipe_dir.exists():
        for p in recipe_dir.glob("*.jsonl"):
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    for k in ("root_id", "episode_id", "parent_root_id"):
                        v = obj.get(k)
                        if isinstance(v, str) and v:
                            overlap_ids.add(v)
                    for nested in ("prospective_record", "post_result_record"):
                        rec = obj.get(nested)
                        if isinstance(rec, dict):
                            for tk in ("prompt", "task", "question", "user_prompt"):
                                tv = rec.get(tk)
                                if isinstance(tv, str) and tv.strip():
                                    overlap_hashes.add(stable_hash(normalize_prompt_text(tv)))

    goose_dir = staging_root / "goose-dataogre-01" / "sources"
    if goose_dir.exists():
        for p in goose_dir.rglob("*.jsonl"):
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    for tk in ("prompt", "task", "question", "user_prompt"):
                        tv = obj.get(tk)
                        if isinstance(tv, str) and tv.strip():
                            overlap_hashes.add(stable_hash(normalize_prompt_text(tv)))

    return overlap_ids, overlap_hashes


class CorpusIndexer:
    """Resumable streaming indexer writing manifest.jsonl + blueprints.jsonl + aggregate counts."""

    def __init__(
        self,
        out_dir: Path,
        *,
        overlap_ids: set[str] | None = None,
        overlap_hashes: set[str] | None = None,
    ) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = out_dir / "manifest.jsonl"
        self.blueprints_path = out_dir / "blueprints.jsonl"
        self.processed_path = out_dir / "processed_sources.jsonl"
        self.overlap_ids = overlap_ids or set()
        self.overlap_hashes = overlap_hashes or set()

        self.processed_files: set[str] = set()
        self.seen_prompt_hashes: dict[str, str] = {}  # prompt_sha256 -> canonical row_id
        self.session_heads: dict[str, str] = {}  # session_id -> head row_id
        self.session_turn_counts: dict[str, int] = {}  # session_id -> next turn_position
        self.seen_session_prompts: set[tuple[str, str]] = set()  # (session_id, prompt_sha256)

        self.counts: Counter[str] = Counter()
        self.source_counts: Counter[str] = Counter()
        self.hold_reason_counts: Counter[str] = Counter()
        self.cleared_by_lane: Counter[str] = Counter()
        self._load_resume_state()

    def _load_resume_state(self) -> None:
        if self.processed_path.exists():
            with self.processed_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    try:
                        obj = json.loads(line)
                        key = obj.get("source_key")
                        if isinstance(key, str):
                            self.processed_files.add(key)
                    except Exception:
                        continue
        if self.manifest_path.exists():
            with self.manifest_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    sid = row.get("session_id")
                    rid = row.get("row_id")
                    ph = row.get("prompt_sha256")
                    if sid and row.get("is_head") and sid not in self.session_heads:
                        self.session_heads[sid] = rid
                    if sid:
                        pos = int(row.get("turn_position", 0))
                        self.session_turn_counts[sid] = max(
                            self.session_turn_counts.get(sid, 0), pos + 1
                        )
                    if ph and row.get("duplicate_of") is None and ph not in self.seen_prompt_hashes:
                        self.seen_prompt_hashes[ph] = rid
                    if sid and ph:
                        self.seen_session_prompts.add((sid, ph))

    def index_turns(
        self,
        turns: Iterator[RawUserTurn],
        *,
        source_key: str,
        source_kind: str,
        manifest_fh,
        blueprint_fh,
        processed_fh,
    ) -> int:
        if source_key in self.processed_files:
            self.counts["files_skipped_resumed"] += 1
            return 0

        emitted = 0
        sessions_in_file: set[str] = set()
        for turn in turns:
            sessions_in_file.add(turn.session_id)
            norm = normalize_prompt_text(turn.text)
            if not norm:
                self.counts["turns_rejected_empty"] += 1
                continue

            raw_sha = stable_hash(turn.text)
            prompt_sha = stable_hash(norm)
            sid = turn.session_id
            turn_pos = self.session_turn_counts.get(sid, 0)
            is_head = turn_pos == 0 and sid not in self.session_heads
            row_id = make_row_id(
                turn.source_kind,
                turn.source_file_sha256,
                sid,
                turn.turn_id,
                turn_pos,
            )
            parent_head_id = None if is_head else self.session_heads[sid]

            if is_head:
                self.session_heads[sid] = row_id
            self.session_turn_counts[sid] = turn_pos + 1

            # Deduplication while preserving provenance
            duplicate_of: str | None = None
            dup_reasons: list[str] = []
            if (sid, prompt_sha) in self.seen_session_prompts:
                duplicate_of = self.seen_prompt_hashes.get(prompt_sha, row_id)
                dup_reasons.append("duplicate_mirrored_session")
            elif prompt_sha in self.seen_prompt_hashes:
                duplicate_of = self.seen_prompt_hashes[prompt_sha]
                dup_reasons.append("duplicate_exact_prompt")
            else:
                self.seen_prompt_hashes[prompt_sha] = row_id
            self.seen_session_prompts.add((sid, prompt_sha))

            overlap = (sid in self.overlap_ids) or (prompt_sha in self.overlap_hashes)
            verdict = classify_prompt(
                turn.text,
                is_head=is_head,
                existing_worker_overlap=overlap,
            )

            all_reasons = sorted(set(verdict.reasons) | set(dup_reasons))
            if duplicate_of is not None:
                safety_status = "held"
                lane = "held"
            else:
                safety_status = verdict.status
                lane = verdict.lane

            manifest_row = {
                "schema": MANIFEST_SCHEMA_VERSION,
                "row_id": row_id,
                "prompt_sha256": prompt_sha,
                "raw_sha256": raw_sha,
                "source_kind": turn.source_kind,
                "source_file_sha256": turn.source_file_sha256,
                "session_id": sid,
                "turn_id": turn.turn_id,
                "turn_position": turn_pos,
                "timestamp": turn.timestamp,
                "is_head": is_head,
                "parent_head_id": parent_head_id,
                "duplicate_of": duplicate_of,
                "char_len": len(turn.text),
                "safety_status": safety_status,
                "hold_reasons": all_reasons,
                "lane": lane,
            }
            manifest_fh.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")

            if safety_status == "cleared" and duplicate_of is None:
                bp = {
                    "schema": BLUEPRINT_SCHEMA_VERSION,
                    "row_id": row_id,
                    "prompt_sha256": prompt_sha,
                    "is_head": is_head,
                    "parent_head_id": parent_head_id,
                    "lane": lane,
                    "prompt": sanitize_for_api(turn.text),
                }
                blueprint_fh.write(json.dumps(bp, ensure_ascii=False) + "\n")
                self.cleared_by_lane[lane] += 1
                self.counts["rows_cleared"] += 1
            else:
                self.counts["rows_held"] += 1
                for r in all_reasons:
                    self.hold_reason_counts[r] += 1

            self.counts["rows_total"] += 1
            self.counts["heads_total" if is_head else "followups_total"] += 1
            if duplicate_of is None:
                self.counts["heads_deduped" if is_head else "followups_deduped"] += 1
            else:
                self.counts["rows_deduped_away"] += 1
            self.source_counts[source_kind] += 1
            emitted += 1

        self.processed_files.add(source_key)
        processed_fh.write(
            json.dumps(
                {
                    "source_key": source_key,
                    "source_kind": source_kind,
                    "sessions": len(sessions_in_file),
                    "turns_emitted": emitted,
                }
            )
            + "\n"
        )
        processed_fh.flush()
        self.counts["files_read"] += 1
        self.counts["sessions_read"] += len(sessions_in_file)
        return emitted

    def index_file(
        self,
        path: Path,
        *,
        source_kind: str,
        manifest_fh,
        blueprint_fh,
        processed_fh,
    ) -> int:
        source_key = f"{source_kind}|{path}"
        if source_key in self.processed_files:
            self.counts["files_skipped_resumed"] += 1
            return 0
        sha = file_sha256_head_tail(path)
        fallback_sid = path.stem.replace(".jsonl", "")
        lines = _open_jsonl_stream(path)
        if source_kind in ("codex_session", "codex_archive"):
            turns = parse_codex_session_stream(
                lines,
                source_kind=source_kind,
                source_file_sha256=sha,
                source_relpath=path.name,
                fallback_session_id=fallback_sid,
            )
        elif source_kind == "claude_project":
            turns = parse_claude_session_stream(
                lines,
                source_kind=source_kind,
                source_file_sha256=sha,
                source_relpath=path.name,
                fallback_session_id=fallback_sid,
            )
        elif source_kind == "agy_transcript":
            session_id = path.parent.parent.parent.name
            turns = parse_agy_transcript_stream(
                lines,
                source_kind=source_kind,
                source_file_sha256=sha,
                source_relpath=f"{session_id}/transcript.jsonl",
                session_id=session_id,
            )
        else:
            raise ValueError(f"Unsupported source_kind: {source_kind!r}")
        return self.index_turns(
            turns,
            source_key=source_key,
            source_kind=source_kind,
            manifest_fh=manifest_fh,
            blueprint_fh=blueprint_fh,
            processed_fh=processed_fh,
        )

    def index_tar_archive(
        self,
        tar_path: Path,
        *,
        source_kind: str,
        manifest_fh,
        blueprint_fh,
        processed_fh,
    ) -> int:
        """Stream any .jsonl or .jsonl.zst session files directly inside a tar/tar.gz archive."""
        source_key = f"{source_kind}|{tar_path}"
        if source_key in self.processed_files:
            self.counts["files_skipped_resumed"] += 1
            return 0
        sha = file_sha256_head_tail(tar_path)
        total = 0
        mode = "r|gz" if tar_path.name.lower().endswith(".gz") else "r|"
        with tarfile.open(win_long_path(tar_path), mode) as tf:
            for member in tf:
                if not member.isfile():
                    continue
                nl = member.name.lower()
                if not (nl.endswith(".jsonl") or nl.endswith(".jsonl.zst")):
                    continue
                if "subagents/" in nl or "tool-results/" in nl:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                if nl.endswith(".zst"):
                    if zstd is None:
                        continue
                    dctx = zstd.ZstdDecompressor()
                    reader = dctx.stream_reader(fobj)
                    text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
                else:
                    text_stream = io.TextIOWrapper(fobj, encoding="utf-8", errors="replace")
                member_key = f"{source_kind}|{tar_path}::{member.name}"
                fallback_sid = Path(member.name).stem.replace(".jsonl", "")
                if "claude" in source_kind:
                    turns = parse_claude_session_stream(
                        text_stream,
                        source_kind=source_kind,
                        source_file_sha256=sha,
                        source_relpath=Path(member.name).name,
                        fallback_session_id=fallback_sid,
                    )
                else:
                    turns = parse_codex_session_stream(
                        text_stream,
                        source_kind=source_kind,
                        source_file_sha256=sha,
                        source_relpath=Path(member.name).name,
                        fallback_session_id=fallback_sid,
                    )
                total += self.index_turns(
                    turns,
                    source_key=member_key,
                    source_kind=source_kind,
                    manifest_fh=manifest_fh,
                    blueprint_fh=blueprint_fh,
                    processed_fh=processed_fh,
                )
        self.processed_files.add(source_key)
        processed_fh.write(
            json.dumps(
                {
                    "source_key": source_key,
                    "source_kind": source_kind,
                    "archive_turns_emitted": total,
                }
            )
            + "\n"
        )
        processed_fh.flush()
        return total

    def summary(self) -> dict[str, Any]:
        return {
            "counts": dict(sorted(self.counts.items())),
            "by_source_kind": dict(sorted(self.source_counts.items())),
            "cleared_by_lane": dict(sorted(self.cleared_by_lane.items())),
            "hold_reasons": dict(sorted(self.hold_reason_counts.items())),
        }
