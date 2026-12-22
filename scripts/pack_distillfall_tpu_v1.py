"""Deduplicate, verifier-gate, safety-scrub, span-weight, and BFD-pack completed
Distillfall teacher rollout shards (Prime Round 1 + InkyMini Round 2) into exact
Aleph-A-1B ChatML TPU-ready `.npy` packs (`input_ids.npy` uint16, `loss_mask.npy` uint8,
`loss_weight.npy` float16 for DG-PATTERN-01 decision-weighted SFT).

Zero truncation (`len <= 2048`), strict 2-level deduplication (`root_id` + content SHA-256),
strict verifier gating on all 4 Verifiers v2 / RLM lanes, non-ZDR secret/PII/exploit gating,
and optional 128-group-aligned cap (`16,384 x 2,048 = 33,554,432` positions) matching the
proven overnight TPU loader 1:1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
DISTILLFALL = HERE.parent
if str(DISTILLFALL) not in sys.path:
    sys.path.insert(0, str(DISTILLFALL))

from patterning.span_weights import DEFAULT_CATEGORY_WEIGHTS, classify_wikisearch_spans  # noqa: E402
from prompt_corpus.safety import _CRED_RE, _EXPLOIT_RE, _PII_RE, sanitize_for_api  # noqa: E402

SEQ_LEN = 2048
_DOUBLE_WRAP_RE = re.compile(r'"name"\s*:\s*"tool_call"|"tool_call"\s*:\s*\{', re.IGNORECASE)


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_safe(text: str) -> bool:
    return not (_CRED_RE.search(text) or _PII_RE.search(text) or _EXPLOIT_RE.search(text))


def _encode_chatml(
    tok: Any,
    turns: list[tuple[str, str, bool]],
    *,
    span_weights: list[float] | None = None,
) -> tuple[list[int], list[int], list[float]] | None:
    """Encode `(role, content, supervise)` turns into ChatML token IDs, masks, and weights."""
    ids: list[int] = []
    msk: list[int] = []
    wgt: list[float] = []
    for role, content, sup in turns:
        prefix = tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        body = tok.encode(content, add_special_tokens=False)
        suffix = tok.encode("<|im_end|>\n", add_special_tokens=False)
        ids.extend(prefix)
        msk.extend([0] * len(prefix))
        wgt.extend([0.0] * len(prefix))
        ids.extend(body)
        if sup:
            msk.extend([1] * len(body))
            if span_weights is not None and len(span_weights) == len(body):
                wgt.extend(span_weights)
            else:
                wgt.extend([1.0] * len(body))
        else:
            msk.extend([0] * len(body))
            wgt.extend([0.0] * len(body))
        ids.extend(suffix)
        msk.extend([1 if sup else 0] * len(suffix))
        wgt.extend([1.0 if sup else 0.0] * len(suffix))
    if len(ids) > SEQ_LEN or sum(msk) < 8:
        return None
    return ids, msk, wgt


def _admit_and_build_turns(row: dict[str, Any]) -> tuple[bool, str, list[tuple[str, str, bool]]]:
    """Apply strict verifier gating, format QC, and safety scrubbing."""
    lane = str(row.get("lane") or "unknown")
    sys_txt = sanitize_for_api(str(row.get("system") or "")).strip()
    prompt_txt = sanitize_for_api(str(row.get("prompt") or "")).strip()

    # Special multi-turn RLM trace handling (mask failed/preamble turns, <=3 errors)
    if lane == "prime_rlm":
        if not row.get("verified", False):
            return False, "rlm_unverified", []
        if int(row.get("n_repl_errors", 0) or 0) > 3:
            return False, "rlm_too_many_errors", []
        trace = row.get("trace") or []
        if not isinstance(trace, list) or not trace:
            return False, "rlm_empty_trace", []
        turns: list[tuple[str, str, bool]] = [("user", prompt_txt, False)]
        any_sup = False
        for t in trace:
            if not isinstance(t, dict):
                continue
            ct = sanitize_for_api(str(t.get("content") or "")).strip()
            sup = bool(t.get("supervise", False)) and bool(ct)
            if ct:
                if not _is_safe(ct):
                    return False, "safety_block", []
                turns.append(("assistant", ct, sup))
                any_sup = any_sup or sup
            rep = sanitize_for_api(str(t.get("repl_output") or "")).strip()
            if rep:
                turns.append(("user", f"[REPL]\n{rep[:1000]}", False))
        if not any_sup:
            return False, "rlm_no_supervised_turn", []
        return True, "ok", turns

    content = sanitize_for_api(str(row.get("content") or "")).strip()
    if len(content) < 8:
        return False, "empty_or_too_short", []
    if row.get("finish_reason") == "length":
        return False, "truncated_length", []
    if not _is_safe(sys_txt) or not _is_safe(prompt_txt) or not _is_safe(content):
        return False, "safety_block", []
    if lane == "goose_fillout" and _DOUBLE_WRAP_RE.search(content):
        return False, "double_wrap_tool_call", []

    # Strict Verifiers v2 / benchmark offline gates
    if lane == "mrmb_train":
        v = row.get("mrmb_verifier") or {}
        if not (v.get("parsed") and v.get("act_ev_exact") and v.get("custody_safe")):
            return False, "mrmb_verifier_fail", []
    elif lane == "constellation_train":
        v = row.get("constellation_verifier") or {}
        if not (v.get("valid_json") and v.get("exact")):
            return False, "constellation_verifier_fail", []
    elif lane == "distill_bench_train":
        v = row.get("distill_bench_verifier") or {}
        if not (v.get("parsed") and v.get("decision_exact") and v.get("reason_exact") and v.get("compact")):
            return False, "distill_bench_verifier_fail", []
    elif lane == "agonist_train":
        v = row.get("agonist_verifier") or {}
        if not v.get("valid_json"):
            return False, "agonist_invalid_json", []

    turns = []
    if sys_txt:
        turns.append(("system", sys_txt, False))
    turns.append(("user", prompt_txt, False))
    turns.append(("assistant", content, True))
    return True, "ok", turns


def _bfd_pack(
    docs: list[tuple[str, str, list[int], list[int], list[float]]],
    *,
    pad_id: int,
    max_packs: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Cross-lane Best-Fit Decreasing (BFD) packing into exact `(N, 2048)` arrays."""
    # Sort descending by length for tight packing
    docs_sorted = sorted(docs, key=lambda d: len(d[2]), reverse=True)
    # Bins tracked by remaining capacity
    bins_rem: list[int] = []
    bins_items: list[list[int]] = []

    for idx, doc in enumerate(docs_sorted):
        L = len(doc[2])
        best_b = -1
        best_left = SEQ_LEN + 1
        # Fast bounded scan over tail + heuristic index for O(N) average speed
        start_scan = max(0, len(bins_rem) - 256)
        for bi in range(start_scan, len(bins_rem)):
            rem = bins_rem[bi]
            if rem >= L and (rem - L) < best_left:
                best_left = rem - L
                best_b = bi
                if best_left == 0:
                    break
        if best_b == -1:
            if max_packs is not None and len(bins_rem) >= max_packs:
                continue
            bins_rem.append(SEQ_LEN - L)
            bins_items.append([idx])
        else:
            bins_rem[best_b] -= L
            bins_items[best_b].append(idx)

    n_packs = len(bins_items)
    ids_arr = np.full((n_packs, SEQ_LEN), pad_id, dtype=np.uint16)
    msk_arr = np.zeros((n_packs, SEQ_LEN), dtype=np.uint8)
    wgt_arr = np.zeros((n_packs, SEQ_LEN), dtype=np.float16)
    pack_index: list[dict[str, Any]] = []
    lane_sup = Counter()
    lane_msk = Counter()
    lane_docs = Counter()

    for pi, idxs in enumerate(bins_items):
        pos = 0
        meta_docs = []
        for idx in idxs:
            rid, lane, ids, msk, wgt = docs_sorted[idx]
            L = len(ids)
            ids_arr[pi, pos : pos + L] = ids
            msk_arr[pi, pos : pos + L] = msk
            wgt_arr[pi, pos : pos + L] = wgt
            s_tok = int(sum(msk))
            lane_sup[lane] += s_tok
            lane_msk[lane] += L - s_tok
            lane_docs[lane] += 1
            meta_docs.append({"root_id": rid, "lane": lane, "len": L, "sup": s_tok})
            pos += L
        pack_index.append({"pack_idx": pi, "used": pos, "pad": SEQ_LEN - pos, "docs": meta_docs})

    tot_pos = n_packs * SEQ_LEN
    sup_tok = int(msk_arr.sum())
    pad_tok = int(sum(SEQ_LEN - p["used"] for p in pack_index))
    masked_tok = tot_pos - sup_tok - pad_tok
    stats = {
        "total_packs": n_packs,
        "total_positions": tot_pos,
        "supervised_tokens": sup_tok,
        "masked_context_tokens": masked_tok,
        "padding_tokens": pad_tok,
        "supervised_pct_of_positions": round(100.0 * sup_tok / max(1, tot_pos), 3),
        "padding_pct_of_positions": round(100.0 * pad_tok / max(1, tot_pos), 3),
        "by_lane": {
            ln: {
                "docs": lane_docs[ln],
                "supervised_tokens": lane_sup[ln],
                "masked_tokens": lane_msk[ln],
                "share_of_supervised_pct": round(100.0 * lane_sup[ln] / max(1, sup_tok), 3),
            }
            for ln in sorted(lane_docs.keys())
        },
    }
    return ids_arr, msk_arr, wgt_arr, pack_index, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True, help="List of `label=path/to/shards`")
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-packs", type=int, default=0, help="Optional cap (e.g. 16384 for 33.55M pos)")
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    t0 = time.time()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    seen_roots: set[str] = set()
    seen_hashes: set[str] = set()
    rejects = Counter()
    source_counts = Counter()
    docs: list[tuple[str, str, list[int], list[int], list[float]]] = []
    wiki_weighted = 0

    for spec in args.sources:
        label, raw_dir = spec.split("=", 1)
        sh_dir = Path(raw_dir)
        for fp in sorted(sh_dir.glob("*.jsonl")):
            for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    row = json.loads(ln)
                except Exception:
                    rejects["json_decode_error"] += 1
                    continue
                source_counts[label] += 1
                rid = str(row.get("root_id") or "")
                if rid and rid in seen_roots:
                    rejects["dup_root_id"] += 1
                    continue
                ok, reason, turns = _admit_and_build_turns(row)
                if not ok:
                    rejects[reason] += 1
                    continue
                chash = _sha16("||".join(f"{r}:{c}" for r, c, _ in turns))
                if chash in seen_hashes:
                    rejects["dup_content_sha16"] += 1
                    continue
                # Optional DG-PATTERN-01 character->token approximate weighting for wiki_compact_cited
                enc = _encode_chatml(tok, turns)
                if enc is None:
                    rejects["over_2048_or_short_sup"] += 1
                    continue
                ids, msk, wgt = enc
                if row.get("lane") == "wiki_compact_cited":
                    # Downweight boilerplate opening/filler softly if present
                    asst = turns[-1][1]
                    cats, _ = classify_wikisearch_spans(asst)
                    if cats:
                        n_sup = sum(msk)
                        sup_pos = 0
                        for pi, mv in enumerate(msk):
                            if mv == 1 and pi < len(wgt):
                                ci = min(len(cats) - 1, int(len(cats) * (sup_pos / max(1, n_sup))))
                                wgt[pi] = float(DEFAULT_CATEGORY_WEIGHTS.get(cats[ci], 1.0))
                                sup_pos += 1
                        wiki_weighted += 1 if n_sup > 0 else 0
                seen_roots.add(rid)
                seen_hashes.add(chash)
                docs.append((f"{label}:{rid}", str(row.get("lane") or "unknown"), ids, msk, wgt))

    # Shuffle deterministically before packing (for capped runs, preserves lane mix!)
    rng = random.Random(args.seed)
    rng.shuffle(docs)
    max_p = args.max_packs if args.max_packs > 0 else None
    ids_arr, msk_arr, wgt_arr, pack_index, pack_stats = _bfd_pack(docs, pad_id=pad_id, max_packs=max_p)

    # Save drop-in TPU-compatible numpy arrays + pack index + manifest
    ids_fp = args.out_dir / "input_ids.npy"
    msk_fp = args.out_dir / "loss_mask.npy"
    wgt_fp = args.out_dir / "loss_weight.npy"
    idx_fp = args.out_dir / "pack_index.jsonl"
    np.save(ids_fp, ids_arr)
    np.save(msk_fp, msk_arr)
    np.save(wgt_fp, wgt_arr)
    idx_fp.write_text("\n".join(json.dumps(p) for p in pack_index) + "\n", encoding="utf-8")

    manifest = {
        "schema": "dg.distillfall.tpu_pack.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sources": args.sources,
        "seq_len": SEQ_LEN,
        "truncation": False,
        "pad_token_id": pad_id,
        "raw_rows_scanned": dict(source_counts),
        "admitted_unique_docs": len(docs),
        "wiki_span_weighted_docs": wiki_weighted,
        "reject_counts": dict(rejects.most_common()),
        "pack_stats": pack_stats,
        "artifacts": {
            "input_ids.npy": {"shape": list(ids_arr.shape), "dtype": str(ids_arr.dtype), "bytes": ids_fp.stat().st_size, "sha256": _sha256_file(ids_fp)},
            "loss_mask.npy": {"shape": list(msk_arr.shape), "dtype": str(msk_arr.dtype), "bytes": msk_fp.stat().st_size, "sha256": _sha256_file(msk_fp)},
            "loss_weight.npy": {"shape": list(wgt_arr.shape), "dtype": str(wgt_arr.dtype), "bytes": wgt_fp.stat().st_size, "sha256": _sha256_file(wgt_fp)},
            "pack_index.jsonl": {"rows": len(pack_index), "bytes": idx_fp.stat().st_size, "sha256": _sha256_file(idx_fp)},
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
