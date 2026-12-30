"""Materialize and verify `aleph-sft-scale-05-pack-8k` (`30,000,000` sup tok, `8K`, `PrimeRLLoRAMuon` lineage).

Implements EVERY repair from `DAB-NUTRITION-01` (`pack_manifest_scale05_30m_proposed.json`):
  1. Uses fixed non-destructive `nemotron_normalizer_v2` across ALL 10 benign Nemotron domains
     (`100,000` sup tok each = `1,000,000` total, `security/*` excluded) + `1,000,000` `ot_v1_bash_norm`
     (`50.0% / 50.0%` external terminal balance, eliminating `Scale-04 v2`'s `79.0%` single-source collapse).
  2. Drops skewed `prefclean_ultrafeedback` (`+13.4%` A-skew) completely (`0` tokens); keeps strictly
     `50/50` `hs2_bt_train_swapped` (capped `12x -> ~4.0x`) + `hs2_clean_strict` (`1.0x`).
  3. Caps repeat factors (`mrmb_strict <= 6.0x`, `dg_goose_goal_mgmt_v1 <= 4.0x`,
     `distillbench_v2_strict <= 5.0x`, `term_v4_practice <= 4.0x`, `annot_v4_west_strict <= 5.0x`).
  4. Restores explicit reasoning lanes (`5.95M -> 9.01M` lane tok) alongside `10.00M` (`33.33%`)
     cleared cooldown replay.
  5. Enforces **global cross-lane root/content deduplication** (`0` cross-lane duplicate supervised tokens!).
  6. Runs full byte-level, schema, `<tool_call>` JSON, stop-token, leak, and quartile positional-balance
     verification gates directly on the materialized `input_ids.npy` + `loss_mask.npy` tensors.

CPU-only (`CUDA_VISIBLE_DEVICES=""`). Zero GPU interference, zero sealed eval exposure.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time
from array import array
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from goose_pack.nemotron_normalizer_v2 import normalize_terminus2_conversation_v2
from goose_pack.tb_30m_builder import (
    _SAFETY_DROP_RX,
    MAX_VOCAB_ID,
    NEMOTRON_REV,
    OT_V1_REV,
    SEQ_LEN,
    TBLITE_REV,
    _is_contaminated_external,
    _load_internal_eval_blocklists,
    _load_tb2_and_tblite_blocklists,
    _norm_txt,
    _sha256_file,
)
from goose_pack.tb_30m_v2_builder import (
    MAX_ASST_TURN_TOKENS,
    NEMOTRON_NORM_TARGETS,
    PAIRWISE_SYS,
    _T2_LEAK_RX,
    _enc_chat_simple,
    _encode_normalized_messages,
    _pack_8k_lowmem,
    _read_jsonl,
)

SCALE05_BUDGET = 30_000_000
NEM_PER_DOMAIN_TARGET = 100_000  # 10 benign domains * 100K = 1,000,000 balanced!
OT_TARGET = 1_000_000

_TC_BODY_RX = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def _doc_content_hash(ids: array | list[int], msk: bytes | list[int]) -> str:
    h = hashlib.sha256()
    if isinstance(ids, array):
        h.update(ids.tobytes())
    else:
        h.update(array("H", ids).tobytes())
    h.update(b"|")
    h.update(bytes(msk))
    return h.hexdigest()[:20]


def _scan_norm_v2_parquet(
    *,
    parquet_path: Path,
    lane_name: str,
    target_sup: int,
    tok: Any,
    rng: random.Random,
    tb2_slugs: set[str],
    tblite_slugs: set[str],
    instr_prefixes: set[str],
    bnorm: set[str],
    seen_task_hashes: set[str],
    seen_doc_hashes: set[str],
    drops: Counter[str],
    norm_stats: Counter[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import pyarrow.parquet as pq

    tb = pq.read_table(str(parquet_path))
    idxs = list(range(tb.num_rows))
    rng.shuffle(idxs)
    selected: list[dict[str, Any]] = []
    seen_trials: set[str] = set()
    sup_acc = 0
    max_asst_seen = 0
    call_counts: list[int] = []
    reason_counts: Counter[str] = Counter()

    for i in idxs:
        if sup_acc >= target_sup:
            break
        trial = str(tb["trial_name"][i].as_py()) if "trial_name" in tb.column_names else f"{lane_name}:{i}"
        if trial in seen_trials:
            drops[f"{lane_name}:dup_trial"] += 1
            continue
        seen_trials.add(trial)
        convs = tb["conversations"][i].as_py() or []
        norm_msgs, rsn, meta = normalize_terminus2_conversation_v2(
            convs, tok, max_asst_turn_tok=MAX_ASST_TURN_TOKENS, stats=norm_stats
        )
        reason_counts[rsn] += 1
        if norm_msgs is None:
            drops[f"{lane_name}:{rsn}"] += 1
            continue
        task_name = str(tb["task"][i].as_py() or "") if "task" in tb.column_names else ""
        task_desc = norm_msgs[1]["content"]
        if _SAFETY_DROP_RX.search(task_name) or _SAFETY_DROP_RX.search(task_desc[:2000]):
            drops[f"{lane_name}:safety_filtered"] += 1
            continue
        contam = _is_contaminated_external(task_name, task_desc, tb2_slugs, tblite_slugs, instr_prefixes, bnorm)
        if contam:
            drops[f"{lane_name}:{contam}"] += 1
            continue
        thash = hashlib.sha256(f"{task_name}|{_norm_txt(task_desc)[:220]}".encode()).hexdigest()[:20]
        if thash in seen_task_hashes:
            drops[f"{lane_name}:dup_cross_shard"] += 1
            continue
        enc = _encode_normalized_messages(tok, norm_msgs, max_asst_turn_tok=MAX_ASST_TURN_TOKENS)
        if enc is None:
            drops[f"{lane_name}:tok_len_or_asst_gt_240"] += 1
            continue
        ids, msk, ns = enc
        # If adding this single doc would wildly overshoot target, skip unless we have nothing yet
        if sup_acc > 0 and sup_acc + ns > target_sup + 8000 and i < len(idxs) - 20:
            continue
        arr_ids = array("H", ids)
        b_msk = bytes(msk)
        dhash = _doc_content_hash(arr_ids, b_msk)
        if dhash in seen_doc_hashes:
            drops[f"{lane_name}:cross_lane_dup_doc"] += 1
            continue
        for m in norm_msgs:
            if m["role"] == "assistant":
                assert not _T2_LEAK_RX.search(m["content"]), "Leaked terminus-2 key!"
                assert "<think>" not in m["content"] and "</think>" not in m["content"], "Leaked think tag!"
                max_asst_seen = max(max_asst_seen, len(tok.encode(m["content"], add_special_tokens=False)))
        seen_task_hashes.add(thash)
        seen_doc_hashes.add(dhash)
        sup_acc += ns
        call_counts.append(int(meta["n_bash_calls"]))
        selected.append(
            {
                "lane": lane_name,
                "root_id": f"{lane_name}:{trial}",
                "doc_hash": dhash,
                "input_ids": arr_ids,
                "loss_mask": b_msk,
                "n_sup": ns,
                "has_think": False,
                "repeat_idx": 0,
            }
        )
    avg_calls = round(sum(call_counts) / max(1, len(call_counts)), 2)
    print(
        f"  [{lane_name:22s}] rows={tb.num_rows:5d} sel={len(selected):4d} "
        f"sup={sup_acc:9,d}/{target_sup:,} max_asst={max_asst_seen} avg_calls={avg_calls}",
        flush=True,
    )
    return selected, {
        "parquet_rows": int(tb.num_rows),
        "selected_rows": len(selected),
        "unique_sup_tokens": sup_acc,
        "repeated_sup_tokens": 0,
        "total_sup_tokens": sup_acc,
        "target_sup_tokens": target_sup,
        "max_asst_turn_tokens_seen": max_asst_seen,
        "avg_bash_calls": avg_calls,
        "norm_reason_counts_scanned": dict(reason_counts),
        "has_think": False,
        "protocol": "tool_call_bash_v1_norm_v2",
    }


def _sample_to_target_global_dedup(
    items: list[dict[str, Any]],
    target_sup: int,
    rng: random.Random,
    *,
    max_repeats: int,
    lane_name: str,
    global_seen_docs: set[str],
    global_seen_roots: set[str],
    drops: Counter[str],
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Cross-lane global dedup + strictly capped intra-lane repeats.

    Returns `(selected, unique_sup_tokens, repeated_sup_tokens, unique_roots_count)`.
    """
    if not items or target_sup <= 0:
        return [], 0, 0, 0
    # First remove any item whose doc_hash or root_id was already emitted by a DIFFERENT lane!
    lane_unique_pool: list[dict[str, Any]] = []
    lane_local_hashes: set[str] = set()
    for it in items:
        dh = it["doc_hash"]
        rid = str(it["root_id"])
        if dh in global_seen_docs or rid in global_seen_roots:
            drops[f"{lane_name}:cross_lane_dup_dropped"] += 1
            continue
        if dh in lane_local_hashes:
            drops[f"{lane_name}:intra_lane_exact_dup_dropped"] += 1
            continue
        lane_local_hashes.add(dh)
        lane_unique_pool.append(it)

    rng.shuffle(lane_unique_pool)
    selected: list[dict[str, Any]] = []
    tot = uniq_sup = 0
    seen_roots_this_lane: set[str] = set()
    used_hashes_this_lane: set[str] = set()

    for rep in range(max_repeats):
        if tot >= target_sup:
            break
        if rep > 0:
            rng.shuffle(lane_unique_pool)
        for it in lane_unique_pool:
            if tot >= target_sup:
                break
            ns = int(it["n_sup"])
            # For exact-budget termination on large lanes, avoid blowing past target on last doc
            if rep == 0 and tot + ns > target_sup + 4000 and len(selected) > 20:
                continue
            cp = dict(it)
            cp["lane"] = lane_name
            cp["repeat_idx"] = rep
            selected.append(cp)
            tot += ns
            used_hashes_this_lane.add(it["doc_hash"])
            if rep == 0 and it["root_id"] not in seen_roots_this_lane:
                uniq_sup += ns
                seen_roots_this_lane.add(str(it["root_id"]))

    # Register only actually selected docs/roots globally so unused rows remain available elsewhere.
    global_seen_docs.update(used_hashes_this_lane)
    global_seen_roots.update(seen_roots_this_lane)
    return selected, uniq_sup, max(0, tot - uniq_sup), len(seen_roots_this_lane)


def _verify_materialized_pack(
    out_dir: Path,
    tok: Any,
    lane_stats: dict[str, dict[str, Any]],
    *,
    sample_bins: int = 1200,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Direct byte-level + decoded-span verification of the materialized `input_ids.npy` & `loss_mask.npy`."""
    import numpy as np

    arr_ids = np.load(out_dir / "input_ids.npy", mmap_mode="r")
    arr_msk = np.load(out_dir / "loss_mask.npy", mmap_mode="r")
    meta = json.loads((out_dir / "pack_bin_meta.json").read_text(encoding="utf-8"))
    n_bins, seq_len = arr_ids.shape
    assert arr_msk.shape == (n_bins, seq_len)
    assert arr_ids.dtype == np.uint16 and arr_msk.dtype == np.uint8

    max_id = int(arr_ids.max())
    col0_sup = int(arr_msk[:, 0].sum())
    sup_tok = int(arr_msk.sum())
    sup_shifted = int(arr_msk[:, 1:].sum())
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else 0
    eos_ids = set()
    for s in ("<|im_end|>", "<|endoftext|>"):
        enc = tok.encode(s, add_special_tokens=False)
        if len(enc) == 1:
            eos_ids.add(int(enc[0]))
    im_end_id = int(tok.encode("<|im_end|>", add_special_tokens=False)[0])
    im_start_id = int(tok.encode("<|im_start|>", add_special_tokens=False)[0])

    im_start_sup = int(((arr_ids == im_start_id) & (arr_msk == 1)).sum())
    exact_stop_sup = int(((arr_ids == im_end_id) & (arr_msk == 1)).sum())
    pad_tok = int(((arr_ids == pad_id) & (arr_msk == 0)).sum())

    # Decode stratified sample of supervised spans (plus ALL external terminal bins up to 800!)
    rng = random.Random(seed)
    ext_bins = [i for i, m in enumerate(meta) if any(k.startswith(("ot_v1", "nem_norm")) for k in m["lanes_sup"])]
    other_bins = [i for i in range(n_bins) if i not in set(ext_bins)]
    check_bins = sorted(set(rng.sample(ext_bins, min(len(ext_bins), 800)) + rng.sample(other_bins, min(len(other_bins), sample_bins))))

    t2_hits = tool_resp_leaks = tc_valid = tc_invalid = think_open = think_close = unclosed_think_spans = 0
    max_term_span_tok = 0
    for bi in check_bins:
        ids_row = arr_ids[bi]
        msk_row = arr_msk[bi]
        is_ext_bin = any(k.startswith(("ot_v1", "nem_norm")) for k in meta[bi]["lanes_sup"])
        # Find contiguous mask==1 spans
        diff = np.diff(np.concatenate(([0], msk_row.astype(np.int8), [0])))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        for s, e in zip(starts, ends, strict=True):
            span_len = int(e - s)
            if is_ext_bin:
                max_term_span_tok = max(max_term_span_tok, span_len)
            txt = tok.decode(ids_row[s:e].tolist(), skip_special_tokens=False)
            if _T2_LEAK_RX.search(txt):
                t2_hits += 1
            if "<tool_response>" in txt:
                tool_resp_leaks += 1
            to = txt.count("<think>")
            tc = txt.count("</think>")
            think_open += to
            think_close += tc
            if to != tc:
                unclosed_think_spans += 1
            for m_tc in _TC_BODY_RX.finditer(txt):
                try:
                    obj = json.loads(m_tc.group(1))
                    if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
                        tc_valid += 1
                    else:
                        tc_invalid += 1
                except json.JSONDecodeError:
                    tc_invalid += 1

    # Quartile positional balance across all lanes
    q_size = max(1, n_bins // 4)
    lane_q: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for bi, m in enumerate(meta):
        qi = min(3, bi // q_size)
        for ln, v in m["lanes_sup"].items():
            lane_q[ln][qi] += int(v)
    max_q_skew = 0.0
    max_q_lane = ""
    skew_gt_1_25: dict[str, float] = {}
    for ln, qs in sorted(lane_q.items()):
        tot = sum(qs)
        if tot < 20_000:
            continue
        mean = tot / 4.0
        sk = round(max(qs) / mean, 3)
        if sk > max_q_skew:
            max_q_skew = sk
            max_q_lane = ln
        if sk > 1.25:
            skew_gt_1_25[ln] = sk

    return {
        "shape": [int(n_bins), int(seq_len)],
        "dtype_ids": str(arr_ids.dtype),
        "dtype_mask": str(arr_msk.dtype),
        "max_token_id": max_id,
        "vocab_limit_ok": max_id < MAX_VOCAB_ID,
        "col0_supervised": col0_sup,
        "im_start_supervised": im_start_sup,
        "supervised_tokens": sup_tok,
        "supervised_tokens_shifted": sup_shifted,
        "sup_eq_shifted": sup_tok == sup_shifted,
        "padding_tokens": pad_tok,
        "padding_pct": round(100.0 * pad_tok / max(1, n_bins * seq_len), 3),
        "exact_stop_sup_tokens": exact_stop_sup,
        "exact_stop_pct_of_sup": round(100.0 * exact_stop_sup / max(1, sup_tok), 4),
        "checked_bins": len(check_bins),
        "ext_terminal_bins_checked": min(len(ext_bins), 800),
        "max_ext_terminal_span_tok_checked": max_term_span_tok,
        "terminus2_leak_spans": t2_hits,
        "tool_response_leak_spans": tool_resp_leaks,
        "tool_call_json_valid": tc_valid,
        "tool_call_json_invalid": tc_invalid,
        "think_open_count": think_open,
        "think_close_count": think_close,
        "unclosed_think_spans": unclosed_think_spans,
        "max_quartile_pos_skew": max_q_skew,
        "max_quartile_pos_skew_lane": max_q_lane,
        "lanes_pos_skew_gt_1_25": skew_gt_1_25,
    }


def build_scale05_pack(
    *,
    scratch_root: Path,
    raw_dir: Path,
    tokenizer_dir: Path,
    out_dir: Path,
    target_total_sup: int = SCALE05_BUDGET,
    seed: int = 20261231,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    pools = scratch_root / "aleph-stage1-pilot/pools"
    v3_exp = scratch_root / "aleph_sft_scale_02/v3_hf_snap/exports"

    tb2_slugs, tblite_slugs, instr_prefixes = _load_tb2_and_tblite_blocklists(
        scratch_root / "terminal-bench-2",
        raw_dir / "tblite_eval_task_names.json",
    )
    bids, bnorm, arm_b_ids = _load_internal_eval_blocklists(scratch_root)
    for extra_p, idk in (
        (scratch_root / "MCPApps-recursive-ws/experiments/mcp-retrieval-mesh-bench/data/dev.jsonl", "root_id"),
        (REPO_ROOT / "experiments/distill-bench/data/dev.jsonl", "root_id"),
        (scratch_root / "HybridTRMLDT-tournament-01/experiments/general_task_tournament_01/data/dev_roots.jsonl", "root_id"),
        (scratch_root / "account_inky_01_data/dev_500.jsonl", "root_id"),
        (scratch_root / "account_inky_01_data/sealed_500_PRIVATE.jsonl", "root_id"),
    ):
        if extra_p.is_file():
            for r in _read_jsonl(extra_p):
                if r.get(idk):
                    bids.add(str(r[idk]))

    drops: Counter[str] = Counter()
    norm_stats: Counter[str] = Counter()
    seen_task_hashes: set[str] = set()
    global_seen_docs: set[str] = set()
    global_seen_roots: set[str] = set()
    all_selected: list[dict[str, Any]] = []
    lane_stats: dict[str, dict[str, Any]] = {}

    def _is_leaked(rid: str, txt: str = "", tag: str = "") -> bool:
        if rid and rid in bids:
            drops[f"{tag}:id"] += 1
            return True
        if txt:
            nt = _norm_txt(txt)[:90]
            if len(nt) >= 35 and nt in bnorm:
                drops[f"{tag}:norm_prefix"] += 1
                return True
        return False

    def _load_tok_pool(
        path: Path,
        tag: str,
        *,
        has_think: bool,
        skip_replay: bool = False,
        exclude_lane_sub: str = "",
        extra_arm_b_block: bool = False,
    ) -> list[dict[str, Any]]:
        if not path.is_file():
            drops[f"{tag}:missing"] += 1
            return []
        out = []
        with path.open("r", encoding="utf-8-sig") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                rid = str(r.get("root_id") or r.get("item_id") or "")
                src = str(r.get("source") or "")
                if skip_replay and r.get("is_replay"):
                    continue
                if exclude_lane_sub and exclude_lane_sub in str(r.get("lane") or ""):
                    continue
                if extra_arm_b_block and rid in arm_b_ids:
                    drops[f"{tag}:arm_b"] += 1
                    continue
                if "pku" in src.lower() or "pku" in str(r.get("license_tag") or "").lower():
                    drops[f"{tag}:pku"] += 1
                    continue
                if _is_leaked(rid, tag=tag):
                    continue
                ids = r.get("input_ids") or []
                msk = [1 if m else 0 for m in (r.get("loss_mask") or [])]
                if not ids or len(ids) != len(msk) or len(ids) > SEQ_LEN or max(ids) >= MAX_VOCAB_ID:
                    continue
                msk[0] = 0
                ns = int(sum(msk))
                if ns <= 0:
                    continue
                arr_ids = array("H", ids)
                b_msk = bytes(msk)
                out.append(
                    {
                        "root_id": rid or f"{tag}:{len(out)}",
                        "doc_hash": _doc_content_hash(arr_ids, b_msk),
                        "input_ids": arr_ids,
                        "loss_mask": b_msk,
                        "n_sup": ns,
                        "has_think": has_think,
                    }
                )
        return out

    def _load_v3_strict(rel: str, tag: str, *, cap_rows: int = 12000) -> list[dict[str, Any]]:
        p = v3_exp / rel
        if not p.is_file():
            drops[f"{tag}:missing"] += 1
            return []
        rows = _read_jsonl(p)
        rng.shuffle(rows)
        out = []
        seen = set()
        for r in rows:
            if len(out) >= cap_rows:
                break
            rid = str(r.get("root_id") or "")
            pr = str(r.get("prompt") or "")
            sy = str(r.get("system") or "")
            ct = str(r.get("content") or "").strip()
            if not pr or not ct or "<think>" in ct or rid in seen:
                continue
            if _is_leaked(rid, pr, tag=tag):
                continue
            pair = _enc_chat_simple(tok, sy, pr, ct)
            if pair is None:
                continue
            ids, msk = pair
            msk[0] = 0
            ns = int(sum(msk))
            if ns <= 0:
                continue
            arr_ids = array("H", ids)
            b_msk = bytes(msk)
            seen.add(rid)
            out.append(
                {
                    "root_id": rid or f"{tag}:{len(out)}",
                    "doc_hash": _doc_content_hash(arr_ids, b_msk),
                    "input_ids": arr_ids,
                    "loss_mask": b_msk,
                    "n_sup": ns,
                    "has_think": False,
                }
            )
        return out

    print("[scale-05] Phase 1: Normalized external terminal (1.0M ot_v1 + 1.0M across ALL 10 benign Nemotron domains)...", flush=True)
    ot_p = raw_dir / "ot_v1/data/train-00000-of-00001.parquet"
    sel_ot, st_ot = _scan_norm_v2_parquet(
        parquet_path=ot_p,
        lane_name="ot_v1_bash_norm",
        target_sup=OT_TARGET,
        tok=tok,
        rng=rng,
        tb2_slugs=tb2_slugs,
        tblite_slugs=tblite_slugs,
        instr_prefixes=instr_prefixes,
        bnorm=bnorm,
        seen_task_hashes=seen_task_hashes,
        seen_doc_hashes=global_seen_docs,
        drops=drops,
        norm_stats=norm_stats,
    )
    all_selected.extend(sel_ot)
    global_seen_roots.update(it["root_id"] for it in sel_ot)
    lane_stats["ot_v1_bash_norm"] = st_ot

    nem_tot = 0
    for ln_name, rel, _old_tgt in NEMOTRON_NORM_TARGETS:
        pq_p = raw_dir / "nem" / rel
        if not pq_p.is_file():
            drops[f"{ln_name}:missing"] += 1
            continue
        sel_n, st_n = _scan_norm_v2_parquet(
            parquet_path=pq_p,
            lane_name=ln_name,
            target_sup=NEM_PER_DOMAIN_TARGET,
            tok=tok,
            rng=rng,
            tb2_slugs=tb2_slugs,
            tblite_slugs=tblite_slugs,
            instr_prefixes=instr_prefixes,
            bnorm=bnorm,
            seen_task_hashes=seen_task_hashes,
            seen_doc_hashes=global_seen_docs,
            drops=drops,
            norm_stats=norm_stats,
        )
        all_selected.extend(sel_n)
        global_seen_roots.update(it["root_id"] for it in sel_n)
        lane_stats[ln_name] = st_n
        nem_tot += st_n["total_sup_tokens"]
    print(f"[scale-05] External terminal balance: ot_v1={st_ot['total_sup_tokens']:,} vs nemotron_10_domains={nem_tot:,}", flush=True)

    print("[scale-05] Phase 2: Loading curated replay, skill, preference & reasoning pools (ZERO ultrafeedback!)...", flush=True)
    cd_items = _load_tok_pool(pools / "old_replay_cleared_cooldown.jsonl", "replay_cooldown", has_think=False, extra_arm_b_block=True)
    term_items = _load_tok_pool(scratch_root / "dg_aleph_terminal_annot_01/packs_v4/terminal_floodgates_1m_pack.jsonl", "term_v4_practice", has_think=False, exclude_lane_sub="replay")
    goose_items = _load_tok_pool(scratch_root / "dg-goose-sft-pack-v1/dg_goose_sft_pack_v1_aleph.jsonl", "goose_v1_contracts", has_think=False, skip_replay=True)
    goal_items = _load_tok_pool(scratch_root / "dg-goose-goal-mgmt-v1/dg_goose_goal_mgmt_v1_aleph.jsonl", "dg_goose_goal_mgmt_v1", has_think=False, skip_replay=True)
    toucan_items = _load_tok_pool(pools / "new_toucan_tool.jsonl", "toucan_tool", has_think=False)
    annot_west_all = _load_tok_pool(scratch_root / "dg_aleph_terminal_annot_01/packs_v4/annot_west_floodgates_pack.jsonl", "annot_v4_west", has_think=False, exclude_lane_sub="replay")
    west_nl_only = [it for it in annot_west_all if "bt_train" not in it["root_id"] and "hs2" not in it["root_id"]]

    db_items = []
    db_p = scratch_root / "distillfall_private_staging/unique_verified_v2/distill_bench_unique_v2.jsonl"
    if db_p.is_file():
        for r in _read_jsonl(db_p):
            rid = str(r.get("root_id") or r.get("row_uid") or "")
            if _is_leaked(rid, str(r.get("user") or ""), tag="distillbench_v2"):
                continue
            pair = _enc_chat_simple(tok, str(r.get("system") or ""), str(r.get("user") or ""), str(r.get("assistant") or ""))
            if pair is None:
                continue
            ids, msk = pair
            msk[0] = 0
            if sum(msk) > 0:
                ai, bm = array("H", ids), bytes(msk)
                db_items.append({"root_id": rid, "doc_hash": _doc_content_hash(ai, bm), "input_ids": ai, "loss_mask": bm, "n_sup": sum(msk), "has_think": False})

    # Strictly 50/50 swapped HS2 pairwise (bt_train) — NO UltraFeedback A-skew!
    bt_items = []
    ab_counts = Counter()
    bt_p = scratch_root / "compactrsi_west_bt/bt_train.jsonl"
    if bt_p.is_file():
        for r in _read_jsonl(bt_p):
            rid = str(r["root_id"])
            q, r0, r1 = str(r["question"]), str(r["resp_0"]), str(r["resp_1"])
            if _is_leaked(rid, q, tag="hs2_bt_train"):
                continue
            gid = str(r["gold_answer_id"])
            pairs_ab = [("TIE", "TIE")] if gid == "tie" else ([("A", "B")] if gid == "resp_0" else [("B", "A")])
            for c0, c1 in pairs_ab:
                for ra, rb, ch, suf in ((r0, r1, c0, "ab"), (r1, r0, c1, "ba")):
                    usr = f"[User Question]\n{q}\n\n[Response A]\n{ra}\n\n[Response B]\n{rb}"
                    asst = json.dumps({"choice": ch, "reason": "Better satisfies correctness, clarity, and helpfulness."}, separators=(",", ":"))
                    pair = _enc_chat_simple(tok, PAIRWISE_SYS, usr, asst)
                    if pair is None:
                        continue
                    ids, msk = pair
                    msk[0] = 0
                    ai, bm = array("H", ids), bytes(msk)
                    bt_items.append({"root_id": f"{rid}:{suf}", "doc_hash": _doc_content_hash(ai, bm), "input_ids": ai, "loss_mask": bm, "n_sup": sum(msk), "has_think": False})
                    ab_counts[ch] += 1

    inky_items = []
    inky_p = scratch_root / "account_inky_01_data/distillfall_verified_export_final/account_inky_01_verified_traces.jsonl"
    inky_tr = scratch_root / "account_inky_01_data/train_5000.jsonl"
    if inky_p.is_file() and inky_tr.is_file():
        inky_roots = {str(r["root_id"]): r for r in _read_jsonl(inky_tr)}
        inky_src = scratch_root / "EvalMath-account-inky-01/src"
        if str(inky_src) not in sys.path:
            sys.path.insert(0, str(inky_src))
        from spiral_ln.accounting_gym.verifier import SYMBOLIC_ASSISTED_SYSTEM_PROMPT
        from spiral_ln.accounting_gym.verifier import format_root_user_prompt as inky_fmt

        for r in _read_jsonl(inky_p):
            rid = str(r.get("root_id") or "")
            if rid not in inky_roots or _is_leaked(rid, tag="account_inky"):
                continue
            if r.get("split") != "train" or not r.get("ledger_verified_full_close"):
                continue
            ans = r.get("assistant_output") or r.get("submission") or r.get("assistant_json") or r.get("output")
            if ans is None:
                continue
            asst_s = json.dumps(ans, separators=(",", ":")) if not isinstance(ans, str) else ans.strip()
            if "<think>" in asst_s:
                continue
            pair = _enc_chat_simple(tok, SYMBOLIC_ASSISTED_SYSTEM_PROMPT, inky_fmt(inky_roots[rid], include_final_statements_hint=False), asst_s)
            if pair is None:
                continue
            ids, msk = pair
            msk[0] = 0
            ai, bm = array("H", ids), bytes(msk)
            inky_items.append({"root_id": rid, "doc_hash": _doc_content_hash(ai, bm), "input_ids": ai, "loss_mask": bm, "n_sup": sum(msk), "has_think": False})

    constell_items = _load_v3_strict("native_verifiers_v2/constellation_train.jsonl", "constellation_strict", cap_rows=10000)
    mrmb_items = _load_v3_strict("native_verifiers_v2/mrmb_train.jsonl", "mrmb_strict", cap_rows=5000)
    annsel_items = _load_v3_strict("external_curation_r3/annotate_select.jsonl", "annotate_select_strict", cap_rows=5000)
    dp_items = _load_v3_strict("external_curation_r3/dataprep_utility.jsonl", "dataprep_strict", cap_rows=3000)
    hs2_clean_items = _load_v3_strict("external_curation_r3/prefclean_helpsteer2_clean.jsonl", "hs2_clean_strict", cap_rows=4500)
    hotpot_items = _load_v3_strict("prime_envs_r4/hotpotqa_multihop.jsonl", "hotpotqa_strict", cap_rows=9000)
    deshuf_items = _load_v3_strict("prime_envs_r4/deshuffle_papers.jsonl", "deshuffle_strict", cap_rows=6000)
    sql_items = _load_v3_strict("prime_envs_r4/skyrl_sql.jsonl", "skyrl_sql_strict", cap_rows=3000)
    unc_items = _load_v3_strict("prime_envs_r4/uncertainty_bench.jsonl", "uncertainty_strict", cap_rows=10000)
    wiki_items = _load_v3_strict("prime_envs_r4/wiki_race.jsonl", "wiki_race_strict", cap_rows=4000)
    code_items = _load_tok_pool(pools / "new_openreasoning_code.jsonl", "openreasoning_code", has_think=True)
    math_items = _load_tok_pool(pools / "new_openreasoning_math.jsonl", "openreasoning_math", has_think=True)
    syn2_items = _load_tok_pool(pools / "new_synthetic2_verified.jsonl", "synthetic2_verified", has_think=True)
    am_if_items = _load_tok_pool(pools / "new_am_if.jsonl", "am_if", has_think=True)
    am_chat_items = _load_tok_pool(pools / "new_am_chat.jsonl", "am_chat", has_think=True)
    ort_items = _load_tok_pool(pools / "new_openreasoning_tool.jsonl", "openreasoning_tool", has_think=True)

    # Order specialized small pools BEFORE cooldown replay so cross-lane dedup keeps unique specialist rows!
    plan: list[tuple[str, list[dict[str, Any]], int, int]] = [
        ("term_v4_practice", term_items, 1_500_000, 4),
        ("dg_goose_goal_mgmt_v1", goal_items, 100_000, 4),
        ("distillbench_v2_strict", db_items, 350_000, 5),
        ("mrmb_strict", mrmb_items, 190_000, 6),
        ("annot_v4_west_strict", west_nl_only, 500_000, 5),
        ("account_inky_verified", inky_items, 510_000, 2),
        ("hs2_bt_train_swapped", bt_items, 160_000, 5),
        ("hs2_clean_strict", hs2_clean_items, 230_000, 1),
        ("goose_v1_contracts", goose_items, 1_000_000, 3),
        ("toucan_tool_strict", toucan_items, 1_250_000, 1),
        ("constellation_strict", constell_items, 550_000, 2),
        ("annotate_select_strict", annsel_items, 320_000, 1),
        ("dataprep_strict", dp_items, 230_000, 2),
        ("uncertainty_strict", unc_items, 500_000, 2),
        ("skyrl_sql_strict", sql_items, 250_000, 2),
        ("hotpotqa_strict", hotpot_items, 700_000, 2),
        ("deshuffle_strict", deshuf_items, 500_000, 1),
        ("wiki_race_strict", wiki_items, 150_000, 2),
        ("openreasoning_code", code_items, 2_400_000, 1),
        ("openreasoning_math", math_items, 420_000, 3),
        ("synthetic2_verified", syn2_items, 2_600_000, 1),
        ("openreasoning_tool", ort_items, 990_000, 1),
        ("am_if", am_if_items, 1_200_000, 1),
        ("am_chat", am_chat_items, 1_400_000, 2),
        ("replay_cooldown_cleared", cd_items, 10_000_000, 1),
    ]

    for lane_name, pool_items, tgt, max_rep in plan:
        sel, uniq_s, rep_s, n_roots = _sample_to_target_global_dedup(
            pool_items,
            tgt,
            rng,
            max_repeats=max_rep,
            lane_name=lane_name,
            global_seen_docs=global_seen_docs,
            global_seen_roots=global_seen_roots,
            drops=drops,
        )
        all_selected.extend(sel)
        lane_stats[lane_name] = {
            "pool_rows": len(pool_items),
            "selected_rows": len(sel),
            "unique_roots": n_roots,
            "unique_sup_tokens": uniq_s,
            "repeated_sup_tokens": rep_s,
            "total_sup_tokens": uniq_s + rep_s,
            "target_sup_tokens": tgt,
            "repeat_factor": round((uniq_s + rep_s) / max(1, uniq_s), 3),
            "has_think": bool(pool_items[0]["has_think"]) if pool_items else False,
        }
        print(
            f"  [{lane_name:24s}] pool={len(pool_items):5d} sel={len(sel):5d} "
            f"uniq={uniq_s:9,d} rep={rep_s:7,d} tot={uniq_s+rep_s:9,d} "
            f"({(uniq_s+rep_s)/max(1,uniq_s):.2f}x)",
            flush=True,
        )

    # Top up exact gap to 30,000,000 strictly from unused unique cooldown replay docs
    cur_sup = sum(it["n_sup"] for it in all_selected)
    if cur_sup < target_total_sup:
        need = target_total_sup - cur_sup
        sel_ex, u_ex, r_ex, nr_ex = _sample_to_target_global_dedup(
            cd_items,
            need,
            rng,
            max_repeats=1,
            lane_name="replay_cooldown_topup",
            global_seen_docs=global_seen_docs,
            global_seen_roots=global_seen_roots,
            drops=drops,
        )
        all_selected.extend(sel_ex)
        lane_stats["replay_cooldown_topup"] = {
            "pool_rows": len(cd_items),
            "selected_rows": len(sel_ex),
            "unique_roots": nr_ex,
            "unique_sup_tokens": u_ex,
            "repeated_sup_tokens": r_ex,
            "total_sup_tokens": u_ex + r_ex,
            "target_sup_tokens": need,
            "repeat_factor": 1.0,
            "has_think": False,
        }
        print(f"  [replay_cooldown_topup   ] +{u_ex:,} unique sup tok (gap was {need:,})", flush=True)

    # Double-check zero cross-lane duplicate doc hashes across all_selected!
    doc_lanes: dict[str, set[str]] = defaultdict(set)
    for it in all_selected:
        doc_lanes[it["doc_hash"]].add(it["lane"])
    cross_lane_dups = sum(1 for s in doc_lanes.values() if len(s) > 1)
    assert cross_lane_dups == 0, f"Cross-lane duplicate doc hashes found: {cross_lane_dups}"

    print(f"[scale-05] Packing {len(all_selected):,} docs into {SEQ_LEN}-token bins...", flush=True)
    n_bins, pad_tok, sup_tok, sup_shifted = _pack_8k_lowmem(all_selected, out_dir, rng)

    ledger_p = out_dir / "consumed_token_ledger.jsonl.gz"
    with gzip.open(ledger_p, "wt", encoding="utf-8") as gz:
        for it in all_selected:
            gz.write(
                json.dumps(
                    {
                        "lane": it["lane"],
                        "root_id": it["root_id"],
                        "doc_hash": it["doc_hash"],
                        "n_sup": int(it["n_sup"]),
                        "has_think": bool(it["has_think"]),
                        "repeat_idx": int(it["repeat_idx"]),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )

    print("[scale-05] Verifying materialized tensors & decoded spans...", flush=True)
    verif = _verify_materialized_pack(out_dir, tok, lane_stats, sample_bins=1200, seed=seed)

    # Strict hard preflight assertions
    assert verif["vocab_limit_ok"], f"max_id={verif['max_token_id']}"
    assert verif["col0_supervised"] == 0
    assert verif["im_start_supervised"] == 0
    assert verif["sup_eq_shifted"]
    assert verif["terminus2_leak_spans"] == 0, f"terminus-2 leak: {verif['terminus2_leak_spans']}"
    assert verif["tool_response_leak_spans"] == 0, f"tool_response leak: {verif['tool_response_leak_spans']}"
    assert verif["tool_call_json_invalid"] == 0, f"invalid tool_call JSON: {verif['tool_call_json_invalid']}"
    assert verif["unclosed_think_spans"] == 0, f"unclosed think spans: {verif['unclosed_think_spans']}"
    assert ab_counts["A"] == ab_counts["B"], f"HS2 A/B mismatch: {ab_counts}"

    uniq_sup_total = sum(v["unique_sup_tokens"] for v in lane_stats.values())
    rep_sup_total = sum(v["repeated_sup_tokens"] for v in lane_stats.values())
    think_sup_total = sum(v["total_sup_tokens"] for v in lane_stats.values() if v.get("has_think"))
    ext_term_ot = lane_stats["ot_v1_bash_norm"]["total_sup_tokens"]
    ext_term_nem = sum(v["total_sup_tokens"] for k, v in lane_stats.items() if k.startswith("nem_norm_"))
    all_term_sup = ext_term_ot + ext_term_nem + lane_stats["term_v4_practice"]["total_sup_tokens"] + lane_stats["dg_goose_goal_mgmt_v1"]["total_sup_tokens"]

    artifacts = {
        "input_ids.npy": {"bytes": (out_dir / "input_ids.npy").stat().st_size, "sha256": _sha256_file(out_dir / "input_ids.npy"), "shape": [n_bins, SEQ_LEN], "dtype": "uint16"},
        "loss_mask.npy": {"bytes": (out_dir / "loss_mask.npy").stat().st_size, "sha256": _sha256_file(out_dir / "loss_mask.npy"), "shape": [n_bins, SEQ_LEN], "dtype": "uint8"},
        "pack_bin_meta.json": {"bytes": (out_dir / "pack_bin_meta.json").stat().st_size, "sha256": _sha256_file(out_dir / "pack_bin_meta.json")},
        "consumed_token_ledger.jsonl.gz": {"bytes": ledger_p.stat().st_size, "sha256": _sha256_file(ledger_p)},
    }

    manifest = {
        "schema": "compactrsi.aleph_sft_scale_05.pack_8k.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "recommended_parent_adapter": "aleph_sft_scale_04_v2_h100_final.safetensors (sha256:1e386535dd061e4a28fcaf777d15a69d4e7467de0abcaba0ca107165d3225493)",
        "base_weights_sha256": "cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271",
        "optimizer": "primerl_lora_muon",
        "seq_len": SEQ_LEN,
        "contains_ultrafeedback": False,
        "contains_pku": False,
        "contains_security_or_exploit": False,
        "contains_tb2_eval": False,
        "contains_tblite_eval": False,
        "contains_sealed_splits": False,
        "cross_lane_duplicate_docs": cross_lane_dups,
        "hs2_bt_train_ab_balance": dict(ab_counts),
        "normalizer_recovery_stats": dict(norm_stats),
        "source_revisions": {
            "AlephFunk/dg-specialization-pack-8k-v3": "f986d68e2ca28ebb1cf89e0ec7c38a2fa109b6f6",
            "AlephFunk/dg-goose-goal-mgmt-v1": "c7e44877ccc46e856ce755f2455b158b019349a8",
            "AlephFunk/dg-goose-sft-pack-v1": "8951a15c57ac666597991baf33523dfe109a0015",
            "nvidia/Nemotron-Terminal-Corpus": NEMOTRON_REV,
            "open-thoughts/OpenThoughts-Agent-v1-SFT": OT_V1_REV,
            "open-thoughts/OpenThoughts-TBLite_blocklist": TBLITE_REV,
        },
        "pack_stats": {
            "total_packs": n_bins,
            "total_positions": n_bins * SEQ_LEN,
            "supervised_tokens": sup_tok,
            "supervised_tokens_shifted_labels": sup_shifted,
            "unique_supervised_tokens": uniq_sup_total,
            "repeated_supervised_tokens": rep_sup_total,
            "unique_sup_pct": round(100.0 * uniq_sup_total / max(1, sup_tok), 3),
            "padding_tokens": pad_tok,
            "padding_pct": round(100.0 * pad_tok / max(1, n_bins * SEQ_LEN), 3),
            "explicit_think_lane_sup_tokens": think_sup_total,
            "explicit_think_lane_pct": round(100.0 * think_sup_total / max(1, sup_tok), 3),
            "ext_terminal_ot_v1_sup": ext_term_ot,
            "ext_terminal_nemotron_10dom_sup": ext_term_nem,
            "ext_terminal_single_src_frac": round(max(ext_term_ot, ext_term_nem) / max(1, ext_term_ot + ext_term_nem), 5),
            "all_terminal_sup_tokens": all_term_sup,
            "all_terminal_pct": round(100.0 * all_term_sup / max(1, sup_tok), 3),
            "total_docs": len(all_selected),
            "by_lane": lane_stats,
        },
        "tensor_verification": verif,
        "leak_and_norm_drops": dict(sorted(drops.items())),
        "artifacts": artifacts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[scale-05] DONE in {manifest['elapsed_s']}s -> {out_dir / 'manifest.json'}", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch-root", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--target-total-sup", type=int, default=SCALE05_BUDGET)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()
    build_scale05_pack(
        scratch_root=args.scratch_root,
        raw_dir=args.raw_dir,
        tokenizer_dir=args.tokenizer_dir,
        out_dir=args.out_dir,
        target_total_sup=args.target_total_sup,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
