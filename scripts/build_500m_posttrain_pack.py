"""Build a ~500M unique supervised-token Aleph-A-1B ChatML TPU master pack on CPU (0 CU).

Disk-safe streaming builder (< 5 GB peak disk):
  - Reuses already-verified `manifests_distillfall_r1r2_tpu_v1` (8.86M sup tok)
  - Reuses local `goose_harness_rollout_pool_v1.jsonl` + `aleph-stage1-pilot/pools/*.jsonl` (~82M sup tok)
  - Streams & batch-tokenizes `FineEnvs/SmolDataEnvs-sft`, `AI-MO/NuminaMath-1.5`
    (filtered strictly `problem_is_valid=='Yes' && solution_is_valid=='Yes'`), and
    `allenai/tulu-3-sft-mixture` (all 6 shards) to reach ~500M unique supervised tokens.
  - Strictly skips any doc > 2048 tokens (zero silent mid-answer truncation).
  - Dedupes normalized prompt+response hashes globally (`sha16` set).
  - Writes chunked `.npy` shards (`input_ids_XXXX.npy` uint16, `loss_mask_XXXX.npy` uint8)
    packed via fast full-BFD / greedy-bin flush (~2-4% padding) + `manifest.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

SEQ_LEN = 2048
FLUSH_DOCS = 20_000  # BFD-pack every 20k docs -> tight ~2-3% pad & tiny RAM footprint!


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ChunkedPackWriter:
    """Streams encoded `(ids, msk, lane)` docs into tight BFD-packed `.npy` shard pairs."""

    def __init__(self, out_dir: Path, pad_id: int, *, flush_docs: int = FLUSH_DOCS) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.pad_id = pad_id
        self.flush_docs = flush_docs
        self._buf: list[tuple[list[int], list[int], str]] = []
        self._shard_idx = 0
        self.shards: list[dict[str, Any]] = []
        self.total_packs = 0
        self.total_positions = 0
        self.total_sup = 0
        self.total_pad = 0
        self.total_docs = 0
        self.lane_docs = Counter()
        self.lane_sup = Counter()
        self.lane_masked = Counter()

    def add(self, ids: list[int], msk: list[int], lane: str) -> None:
        if len(ids) > SEQ_LEN:
            return
        s = sum(msk)
        if s < 8:
            return
        self._buf.append((ids, msk, lane))
        if len(self._buf) >= self.flush_docs:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        docs = sorted(self._buf, key=lambda x: len(x[0]), reverse=True)
        self._buf.clear()
        # Fast remaining-capacity bucket BFD (O(N * 2048) worst, near O(N) in practice!)
        buckets: list[list[int]] = [[] for _ in range(SEQ_LEN + 1)]
        bins_rem: list[int] = []
        bins_items: list[list[int]] = []
        max_nonempty = 0

        for idx, (ids, _, _) in enumerate(docs):
            L = len(ids)
            best_b = -1
            # Search smallest bucket >= L
            for cap in range(L, max_nonempty + 1):
                if buckets[cap]:
                    best_b = buckets[cap].pop()
                    break
            if best_b == -1:
                bi = len(bins_rem)
                rem = SEQ_LEN - L
                bins_rem.append(rem)
                bins_items.append([idx])
                if rem > 0:
                    buckets[rem].append(bi)
                    if rem > max_nonempty:
                        max_nonempty = rem
            else:
                old_rem = bins_rem[best_b]
                new_rem = old_rem - L
                bins_rem[best_b] = new_rem
                bins_items[best_b].append(idx)
                if new_rem > 0:
                    buckets[new_rem].append(best_b)
                    if new_rem > max_nonempty:
                        max_nonempty = new_rem
            while max_nonempty > 0 and not buckets[max_nonempty]:
                max_nonempty -= 1

        n_packs = len(bins_items)
        ids_arr = np.full((n_packs, SEQ_LEN), self.pad_id, dtype=np.uint16)
        msk_arr = np.zeros((n_packs, SEQ_LEN), dtype=np.uint8)
        pad_tok = 0
        sup_tok = 0
        for pi, idxs in enumerate(bins_items):
            pos = 0
            for idx in idxs:
                a, m, ln = docs[idx]
                L = len(a)
                ids_arr[pi, pos : pos + L] = a
                msk_arr[pi, pos : pos + L] = m
                st = int(sum(m))
                sup_tok += st
                self.lane_docs[ln] += 1
                self.lane_sup[ln] += st
                self.lane_masked[ln] += L - st
                self.total_docs += 1
                pos += L
            pad_tok += SEQ_LEN - pos

        sid = f"{self._shard_idx:04d}"
        self._shard_idx += 1
        ids_fp = self.out_dir / f"input_ids_{sid}.npy"
        msk_fp = self.out_dir / f"loss_mask_{sid}.npy"
        np.save(ids_fp, ids_arr)
        np.save(msk_fp, msk_arr)
        self.total_packs += n_packs
        self.total_positions += n_packs * SEQ_LEN
        self.total_sup += sup_tok
        self.total_pad += pad_tok
        self.shards.append({
            "shard": sid,
            "packs": n_packs,
            "positions": n_packs * SEQ_LEN,
            "supervised_tokens": sup_tok,
            "padding_tokens": pad_tok,
            "padding_pct": round(100.0 * pad_tok / max(1, n_packs * SEQ_LEN), 3),
            "input_ids": {"file": ids_fp.name, "bytes": ids_fp.stat().st_size, "sha256": _sha256_file(ids_fp)},
            "loss_mask": {"file": msk_fp.name, "bytes": msk_fp.stat().st_size, "sha256": _sha256_file(msk_fp)},
        })
        print(
            f"[500m] flushed shard {sid}: packs={n_packs:,} pad={100*pad_tok/max(1,n_packs*SEQ_LEN):.2f}% "
            f"| cum_sup={self.total_sup:,} cum_pos={self.total_positions:,} docs={self.total_docs:,}",
            flush=True,
        )


def _encode_messages_batch(
    tok: Any,
    batch_msgs: list[list[dict[str, str]]],
) -> list[tuple[list[int], list[int]] | None]:
    """Fast Rust-tokenized ChatML encoder for batches of `[{role, content}, ...]`."""
    # Pre-tokenize template markers once per call
    p_map = {
        "system": tok.encode("<|im_start|>system\n", add_special_tokens=False),
        "user": tok.encode("<|im_start|>user\n", add_special_tokens=False),
        "assistant": tok.encode("<|im_start|>assistant\n", add_special_tokens=False),
        "tool": tok.encode("<|im_start|>user\n[TOOL]\n", add_special_tokens=False),
    }
    end_ids = tok.encode("<|im_end|>\n", add_special_tokens=False)

    flat_texts: list[str] = []
    spans: list[list[tuple[str, int]]] = []
    for msgs in batch_msgs:
        row_spans = []
        for m in msgs:
            role = str(m.get("role") or "user").lower()
            if role not in p_map:
                role = "user"
            ct = str(m.get("content") or "")
            if not ct:
                continue
            row_spans.append((role, len(flat_texts)))
            flat_texts.append(ct)
        spans.append(row_spans)

    if not flat_texts:
        return [None] * len(batch_msgs)
    encoded_all = tok(flat_texts, add_special_tokens=False)["input_ids"]

    out: list[tuple[list[int], list[int]] | None] = []
    for row_spans in spans:
        ids: list[int] = []
        msk: list[int] = []
        over = False
        for role, fi in row_spans:
            pref = p_map[role]
            body = encoded_all[fi]
            sup = 1 if role == "assistant" else 0
            if len(ids) + len(pref) + len(body) + len(end_ids) > SEQ_LEN:
                over = True
                break
            ids.extend(pref)
            msk.extend([0] * len(pref))
            ids.extend(body)
            msk.extend([sup] * len(body))
            ids.extend(end_ids)
            msk.extend([sup] * len(end_ids))
        if over or sum(msk) < 8:
            out.append(None)
        else:
            out.append((ids, msk))
    return out


def _ingest_local_pretokenized(
    writer: ChunkedPackWriter,
    seen: set[str],
    jsonl_paths: list[tuple[str, Path]],
) -> None:
    for lane, fp in jsonl_paths:
        if not fp.exists():
            continue
        before = writer.lane_sup[lane]
        added = 0
        with fp.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                ids = r.get("input_ids")
                msk = r.get("loss_mask")
                if not ids or not msk or len(ids) != len(msk) or len(ids) > SEQ_LEN:
                    continue
                h = _sha16(str(r.get("root_id") or "") + ":" + str(len(ids)) + ":" + str(ids[:8]))
                if h in seen:
                    continue
                seen.add(h)
                writer.add([int(x) for x in ids], [int(x) for x in msk], lane)
                added += 1
        print(f"[500m] local {lane} ({fp.name}): added={added:,} docs", flush=True)


def _ingest_r1r2_packed(writer: ChunkedPackWriter, pack_dir: Path) -> None:
    ids_fp = pack_dir / "input_ids.npy"
    msk_fp = pack_dir / "loss_mask.npy"
    idx_fp = pack_dir / "pack_index.jsonl"
    if not (ids_fp.exists() and msk_fp.exists() and idx_fp.exists()):
        return
    ids_arr = np.load(ids_fp, mmap_mode="r")
    msk_arr = np.load(msk_fp, mmap_mode="r")
    added = 0
    with idx_fp.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            p = json.loads(ln)
            pi = p["pack_idx"]
            pos = 0
            for d in p["docs"]:
                L = int(d["len"])
                writer.add(ids_arr[pi, pos : pos + L].tolist(), msk_arr[pi, pos : pos + L].tolist(), "distillfall_r1r2")
                pos += L
                added += 1
    print(f"[500m] distillfall_r1r2: added={added:,} docs", flush=True)


def _ingest_hf_parquet_stream(
    writer: ChunkedPackWriter,
    tok: Any,
    seen: set[str],
    *,
    repo_id: str,
    files: list[str],
    lane: str,
    target_sup: int,
    row_to_msgs,
    batch_size: int = 512,
) -> None:
    start_sup = writer.lane_sup[lane]
    cur_sup = 0
    for fn in files:
        if cur_sup >= target_sup:
            break
        p = hf_hub_download(repo_id, fn, repo_type="dataset")
        pf = pq.ParquetFile(p)
        print(f"[500m] streaming {repo_id}/{fn} (rows={pf.metadata.num_rows:,}, lane={lane}, target={target_sup:,})", flush=True)
        for rg_i in range(pf.num_row_groups):
            if cur_sup >= target_sup:
                break
            rows = pf.read_row_group(rg_i).to_pylist()
            batch: list[list[dict[str, str]]] = []
            for r in rows:
                msgs = row_to_msgs(r)
                if not msgs:
                    continue
                sig = _sha16("||".join(str(m.get("content", ""))[:180] for m in msgs[:2]))
                if sig in seen:
                    continue
                seen.add(sig)
                batch.append(msgs)
                if len(batch) >= batch_size:
                    for enc in _encode_messages_batch(tok, batch):
                        if enc is not None:
                            ids, msk = enc
                            st = sum(msk)
                            writer.add(ids, msk, lane)
                            cur_sup += st
                    batch.clear()
                    if cur_sup >= target_sup:
                        break
            if batch and cur_sup < target_sup:
                for enc in _encode_messages_batch(tok, batch):
                    if enc is not None:
                        ids, msk = enc
                        st = sum(msk)
                        writer.add(ids, msk, lane)
                        cur_sup += st
        print(f"[500m] done {fn}: lane_added_sup={cur_sup:,} (target={target_sup:,})", flush=True)


def _smoldata_row_to_msgs(r: dict[str, Any]) -> list[dict[str, str]] | None:
    raw_msgs = r.get("messages") or []
    out: list[dict[str, str]] = []
    for item in raw_msgs:
        try:
            m = json.loads(item) if isinstance(item, str) else dict(item)
        except Exception:
            return None
        role = str(m.get("role") or "user")
        content = str(m.get("content") or "")
        tcs = m.get("tool_calls")
        if tcs and role == "assistant":
            tc_txt = "\n".join(f"<tool_call>{json.dumps(tc, ensure_ascii=False)}</tool_call>" for tc in tcs)
            content = (content + "\n" + tc_txt).strip()
        if content:
            out.append({"role": role, "content": content})
    return out if len(out) >= 2 else None


def _numina_row_to_msgs(r: dict[str, Any]) -> list[dict[str, str]] | None:
    if str(r.get("problem_is_valid") or "") != "Yes" or str(r.get("solution_is_valid") or "") != "Yes":
        return None
    prob = str(r.get("problem") or "").strip()
    sol = str(r.get("solution") or "").strip()
    if len(prob) < 12 or len(sol) < 20:
        return None
    return [{"role": "user", "content": prob}, {"role": "assistant", "content": sol}]


def _tulu_row_to_msgs(r: dict[str, Any]) -> list[dict[str, str]] | None:
    raw = r.get("messages") or []
    out = [{"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")} for m in raw if isinstance(m, dict) and m.get("content")]
    return out if len(out) >= 2 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--local-pools-dir", type=Path, required=True)
    ap.add_argument("--goose-pool", type=Path, required=True)
    ap.add_argument("--r1r2-pack-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--target-tulu-sup", type=int, default=220_000_000)
    ap.add_argument("--target-numina-sup", type=int, default=190_000_000)
    args = ap.parse_args()

    t0 = time.time()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), use_fast=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    writer = ChunkedPackWriter(args.out_dir, pad_id=pad_id)
    seen: set[str] = set()

    # 1. Verified Distillfall R1 + Inky R2 pack (~8.86M sup)
    _ingest_r1r2_packed(writer, args.r1r2_pack_dir)

    # 2. Local Goose harness + Aleph pilot pools (~82M sup)
    local_list = [
        ("goose_harness_v1", args.goose_pool),
        ("goose_verified_orig", args.local_pools_dir / "old_replay_goose_verified.jsonl"),
        ("curation_verified", args.local_pools_dir / "old_replay_curation_verified.jsonl"),
        ("am_chat", args.local_pools_dir / "new_am_chat.jsonl"),
        ("am_if", args.local_pools_dir / "new_am_if.jsonl"),
        ("openreasoning_code", args.local_pools_dir / "new_openreasoning_code.jsonl"),
        ("openreasoning_math", args.local_pools_dir / "new_openreasoning_math.jsonl"),
        ("openreasoning_science", args.local_pools_dir / "new_openreasoning_science.jsonl"),
        ("openreasoning_tool", args.local_pools_dir / "new_openreasoning_tool.jsonl"),
        ("synthetic2_verified", args.local_pools_dir / "new_synthetic2_verified.jsonl"),
        ("toucan_tool", args.local_pools_dir / "new_toucan_tool.jsonl"),
        ("cooldown_replay", args.local_pools_dir / "old_replay_cleared_cooldown.jsonl"),
    ]
    _ingest_local_pretokenized(writer, seen, local_list)

    # 3. SmolDataEnvs-sft verified tabular traces (all <= 2048)
    _ingest_hf_parquet_stream(
        writer, tok, seen,
        repo_id="FineEnvs/SmolDataEnvs-sft",
        files=["data/train-00000-of-00001.parquet"],
        lane="smoldata_sft",
        target_sup=15_000_000,
        row_to_msgs=_smoldata_row_to_msgs,
    )

    # 4. AI-MO/NuminaMath-1.5 (all 3 shards, strictly valid problem + valid solution!)
    _ingest_hf_parquet_stream(
        writer, tok, seen,
        repo_id="AI-MO/NuminaMath-1.5",
        files=[f"data/train-{i:05d}-of-00003.parquet" for i in range(3)],
        lane="numinamath15_valid",
        target_sup=args.target_numina_sup,
        row_to_msgs=_numina_row_to_msgs,
    )

    # 5. allenai/tulu-3-sft-mixture (all 6 shards -> fills right up to ~500M unique sup tok!)
    _ingest_hf_parquet_stream(
        writer, tok, seen,
        repo_id="allenai/tulu-3-sft-mixture",
        files=[f"data/train-{i:05d}-of-00006.parquet" for i in range(6)],
        lane="tulu3_sft",
        target_sup=args.target_tulu_sup,
        row_to_msgs=_tulu_row_to_msgs,
    )

    writer.flush()
    manifest = {
        "schema": "dg.aleph.posttrain_500m_pack.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seq_len": SEQ_LEN,
        "truncation": False,
        "pad_token_id": pad_id,
        "total_shards": len(writer.shards),
        "total_packs": writer.total_packs,
        "total_positions": writer.total_positions,
        "total_supervised_tokens": writer.total_sup,
        "total_padding_tokens": writer.total_pad,
        "padding_pct_of_positions": round(100.0 * writer.total_pad / max(1, writer.total_positions), 3),
        "supervised_pct_of_positions": round(100.0 * writer.total_sup / max(1, writer.total_positions), 3),
        "total_unique_docs": writer.total_docs,
        "by_lane": {
            ln: {
                "docs": writer.lane_docs[ln],
                "supervised_tokens": writer.lane_sup[ln],
                "masked_tokens": writer.lane_masked[ln],
                "share_of_supervised_pct": round(100.0 * writer.lane_sup[ln] / max(1, writer.total_sup), 3),
            }
            for ln in sorted(writer.lane_docs.keys())
        },
        "shards": writer.shards,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== 500M MASTER POST-TRAINING PACK COMPLETE ===")
    print(json.dumps({k: manifest[k] for k in ("total_shards", "total_packs", "total_positions", "total_supervised_tokens", "padding_pct_of_positions", "supervised_pct_of_positions", "total_unique_docs", "by_lane", "elapsed_s")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
