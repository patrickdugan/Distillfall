"""CLI entrypoint for Distillfall prompt-corpus indexing and free-tier Inky Mini queueing."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .inky_queue import run_batch
from .parser import CorpusIndexer, load_existing_worker_overlap_hashes, win_long_path
from .schema import AGGREGATE_SCHEMA_VERSION, FREE_INKY_MODEL_ID


def _discover_local_sources() -> list[tuple[str, Path]]:
    home = Path.home()
    sources: list[tuple[str, Path]] = []

    # 1. Codex sessions (.jsonl and .jsonl.zst)
    codex_dir = home / ".codex" / "sessions"
    if codex_dir.exists():
        for p in sorted(codex_dir.rglob("*")):
            if p.is_file() and (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.zst")):
                sources.append(("codex_session", p))

    # 2. Claude Code projects (.jsonl, excluding subagents/ and tool-results/)
    claude_dir = home / ".claude" / "projects"
    if claude_dir.exists():
        lp_root = win_long_path(claude_dir)
        claude_paths: list[Path] = []
        for dp, dn, fn in os.walk(lp_root):
            dpl = dp.lower()
            if "subagents" in dpl or "tool-results" in dpl:
                continue
            for f in fn:
                if f.endswith(".jsonl"):
                    claude_paths.append(Path(os.path.join(dp, f)))
        for p in sorted(claude_paths, key=str):
            sources.append(("claude_project", p))

    # 3. Antigravity transcripts (transcript.jsonl)
    agy_dir = home / ".gemini" / "antigravity" / "brain"
    if agy_dir.exists():
        for p in sorted(agy_dir.glob("*/.system_generated/logs/transcript.jsonl")):
            if p.is_file():
                sources.append(("agy_transcript", p))

    return sources


def cmd_index(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    staging_root = Path(args.staging_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    overlap_ids, overlap_hashes = load_existing_worker_overlap_hashes(staging_root)
    print(
        f"[overlap] loaded {len(overlap_ids)} worker IDs and {len(overlap_hashes)} prompt hashes",
        flush=True,
    )

    indexer = CorpusIndexer(out_dir, overlap_ids=overlap_ids, overlap_hashes=overlap_hashes)
    sources = _discover_local_sources()
    print(f"[discover] {len(sources)} local source files", flush=True)

    # Optional Drive offloaded jsonl files (non-VM, non-weight)
    drive_archive_stats: dict[str, int] = {"tars_inventoried": 0, "tars_indexed": 0}
    if args.include_drive_dir:
        for d in args.include_drive_dir:
            dp = Path(d)
            if not dp.exists():
                continue
            for p in sorted(dp.rglob("*.jsonl")):
                if p.is_file():
                    sources.append(("codex_archive", p))

    with (
        indexer.manifest_path.open("a", encoding="utf-8") as mf,
        indexer.blueprints_path.open("a", encoding="utf-8") as bf,
        indexer.processed_path.open("a", encoding="utf-8") as pf,
    ):
        for i, (kind, path) in enumerate(sources, 1):
            try:
                indexer.index_file(
                    path,
                    source_kind=kind,
                    manifest_fh=mf,
                    blueprint_fh=bf,
                    processed_fh=pf,
                )
            except Exception as exc:
                indexer.counts["file_errors"] += 1
                print(f"[warn] {kind} failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            if i % 250 == 0 or i == len(sources):
                c = indexer.counts
                print(
                    f"[progress {i}/{len(sources)}] rows={c['rows_total']} "
                    f"cleared={c['rows_cleared']} held={c['rows_held']} "
                    f"deduped={c['rows_deduped_away']} wall={time.monotonic() - t0:.1f}s",
                    flush=True,
                )

    summary = {
        "schema": AGGREGATE_SCHEMA_VERSION,
        "wall_s": round(time.monotonic() - t0, 2),
        "overlap_ids_checked": len(overlap_ids),
        "overlap_hashes_checked": len(overlap_hashes),
        "drive_archives": drive_archive_stats,
        **indexer.summary(),
    }
    agg_path = out_dir / "aggregate_summary.json"
    agg_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    lanes = tuple(x.strip() for x in args.lanes.split(",") if x.strip())
    result = run_batch(
        Path(args.blueprints),
        Path(args.receipts),
        key_file=Path(args.key_file),
        model_id=FREE_INKY_MODEL_ID,
        lanes=lanes,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        limit=args.limit,
        batch_size=args.batch_size,
    )
    out = Path(args.summary_out) if args.summary_out else None
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Distillfall prompt-corpus indexer & free Inky queue")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Stream and index full local prompt corpus")
    p_idx.add_argument(
        "--staging-root",
        default=r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging",
    )
    p_idx.add_argument(
        "--out-dir",
        default=r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging\prompt-corpus-01",
    )
    p_idx.add_argument("--include-drive-dir", action="append", default=[])
    p_idx.set_defaults(func=cmd_index)

    p_gen = sub.add_parser("generate", help="Run resumable free-tier Inky Mini generations")
    p_gen.add_argument(
        "--blueprints",
        default=r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging\prompt-corpus-01\blueprints.jsonl",
    )
    p_gen.add_argument(
        "--receipts",
        default=r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging\prompt-corpus-01\receipts.jsonl",
    )
    p_gen.add_argument("--key-file", default=r"C:\Users\patri\OneDrive\Desktop\tinker.txt.txt")
    p_gen.add_argument("--lanes", default="head_primary")
    p_gen.add_argument("--concurrency", type=int, default=4)
    p_gen.add_argument("--max-tokens", type=int, default=256)
    p_gen.add_argument("--batch-size", type=int, default=50)
    p_gen.add_argument("--limit", type=int, default=None)
    p_gen.add_argument("--summary-out", default=None)
    p_gen.set_defaults(func=cmd_generate)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
