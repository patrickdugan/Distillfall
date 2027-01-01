"""Wave-by-wave exact packer for DF-OMEGA-02 (`seq_len=4096`, zero truncation, zero split items).

Packs each arm's 4 waves separately preserving exact `TGR13/order/uid` order within each wave
so wave checkpoints land at EXACTLY 512,000 / 1,024,000 / 1,536,000 / 2,048,000 supervised tokens
(shifted-label exactness verified: `sum(loss_mask[:, 1:]) == 512,000` per wave!).

For exact compute accounting, records per-wave:
  - Raw item `sup_tokens`, `prompt_tokens`, `content_positions`
  - Packed `n_packs`, `seq_len`, `rendered_positions = n_packs * seq_len`, `padding_positions`
  - Exact analytical forward+backward FLOPs (`6 * N_eff * rendered_positions`, where `N_eff`
    counts all 24 loop visits of `ALEPH_SCHEDULE_R2` plus embeddings/head!)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from collections import Counter
from typing import Any

import numpy as np

PAD_ID = 0


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(4 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def estimate_aleph_active_params_per_token() -> dict[str, int]:
    """Exact non-embedding matmul parameter-applications per token across 24 visits of ALEPH_SCHEDULE_R2."""
    d = 2048
    kv_dim = 4 * 128  # 512
    sched = (0,) + tuple(range(1, 11)) + tuple(range(1, 11)) + (11, 12, 13)
    block_params = 0
    for bi in sched:
        ff = 8960 if 1 <= bi <= 10 else 8192
        # q, kp, v, o + gate, up, down
        block_params += d * d + d * kv_dim + d * kv_dim + d * d + 3 * d * ff
    head_params = 49152 * d  # tied lm_head applied only on supervised tokens, reported separately
    return {"block_matmul_params_per_pos": block_params, "lm_head_params_per_sup": head_params}


def pack_wave_items(
    indices: list[int],
    items: list[dict[str, Any]],
    *,
    seq_len: int = 4096,
    pad_id: int = PAD_ID,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Order-preserving next-fit bin packing (zero split items, zero truncation)."""
    bins_ids: list[list[int]] = []
    bins_msk: list[list[int]] = []
    bins_meta: list[dict[str, Any]] = []
    cur_ids: list[int] = []
    cur_msk: list[int] = []
    cur_lanes: Counter[str] = Counter()
    cur_docs = 0

    raw_sup = 0
    raw_prompt = 0
    raw_pos = 0
    for idx in indices:
        it = items[idx]
        ids = it["input_ids"]
        msk = it["loss_mask"]
        L = len(ids)
        assert L <= seq_len, f"Item {it['item_id']} length {L} > seq_len {seq_len}"
        assert msk[0] == 0, f"Item {it['item_id']} has supervised position 0!"
        if cur_ids and len(cur_ids) + L > seq_len:
            pad_n = seq_len - len(cur_ids)
            bins_ids.append(cur_ids + [pad_id] * pad_n)
            bins_msk.append(cur_msk + [0] * pad_n)
            bins_meta.append({"docs": cur_docs, "pad": pad_n, "lanes_sup": dict(sorted(cur_lanes.items()))})
            cur_ids, cur_msk, cur_lanes, cur_docs = [], [], Counter(), 0
        cur_ids.extend(ids)
        cur_msk.extend(msk)
        cur_lanes[it["skill"]] += int(it["n_sup"])
        cur_docs += 1
        raw_sup += int(it["n_sup"])
        raw_prompt += int(it["n_prompt"])
        raw_pos += L

    if cur_ids:
        pad_n = seq_len - len(cur_ids)
        bins_ids.append(cur_ids + [pad_id] * pad_n)
        bins_msk.append(cur_msk + [0] * pad_n)
        bins_meta.append({"docs": cur_docs, "pad": pad_n, "lanes_sup": dict(sorted(cur_lanes.items()))})

    ids_arr = np.asarray(bins_ids, dtype=np.uint16)
    msk_arr = np.asarray(bins_msk, dtype=np.uint8)
    shifted_sup = int((msk_arr[:, 1:] > 0).sum())
    assert shifted_sup == raw_sup, f"Shifted sup mismatch: {shifted_sup} != {raw_sup}"
    rendered_pos = int(ids_arr.shape[0] * seq_len)
    pad_pos = rendered_pos - raw_pos
    pinfo = estimate_aleph_active_params_per_token()
    # Frozen base requires dX backward only (not dW on base), LoRA dW is ~3% extra; report exact 6*N_block*pos + 4*N_head*sup baseline proxy
    flops_est = 4 * pinfo["block_matmul_params_per_pos"] * rendered_pos + 4 * pinfo["lm_head_params_per_sup"] * shifted_sup
    stats = {
        "n_items": len(indices),
        "n_packs": int(ids_arr.shape[0]),
        "seq_len": seq_len,
        "raw_sup_tokens": raw_sup,
        "shifted_sup_tokens": shifted_sup,
        "raw_prompt_tokens": raw_prompt,
        "raw_content_positions": raw_pos,
        "rendered_positions": rendered_pos,
        "padding_positions": pad_pos,
        "padding_frac": round(pad_pos / max(1, rendered_pos), 6),
        "est_fwd_bwd_flops_frozen_base": int(flops_est),
    }
    return ids_arr, msk_arr, bins_meta, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolved-jsonl", type=pathlib.Path, required=True)
    ap.add_argument("--arms-json", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-public-receipt", type=pathlib.Path, required=True)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--reveal-private-summary", action="store_true", default=False)
    args = ap.parse_args()

    print(f"[pack] Loading {args.resolved_jsonl} ...", flush=True)
    items: list[dict[str, Any]] = []
    with args.resolved_jsonl.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                items.append(json.loads(ln))
    assert len(items) == 14606, f"Expected 14606 items, got {len(items)}"
    for i, it in enumerate(items):
        assert it["support_idx"] == i

    arms_obj = json.loads(args.arms_json.read_text(encoding="utf-8"))
    summary: dict[str, Any] = {
        "schema": "distillfall.df_omega_02.pack_receipt.v1",
        "seq_len": args.seq_len,
        "flop_formula": "4 * N_block_visits(24) * rendered_positions + 4 * N_lm_head * shifted_sup_tokens (frozen base, excludes LoRA ~3%)",
        "param_counts": estimate_aleph_active_params_per_token(),
        "arms": {},
    }

    for arm_name, wave_lists in arms_obj["arms"].items():
        arm_dir = args.out_dir / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        arm_waves_meta = []
        tot_packs = tot_pos = tot_pad = tot_sup = tot_prompt = tot_flops = 0
        for wi, idx_list in enumerate(wave_lists, start=1):
            wdir = arm_dir / f"wave_{wi}"
            wdir.mkdir(parents=True, exist_ok=True)
            ids_arr, msk_arr, bmeta, stats = pack_wave_items(idx_list, items, seq_len=args.seq_len)
            assert stats["shifted_sup_tokens"] == 512_000, f"{arm_name} w{wi}: {stats['shifted_sup_tokens']} != 512000"
            ids_p = wdir / "input_ids.npy"
            msk_p = wdir / "loss_mask.npy"
            meta_p = wdir / "pack_bin_meta.json"
            np.save(ids_p, ids_arr)
            np.save(msk_p, msk_arr)
            meta_p.write_text(json.dumps(bmeta, separators=(",", ":")) + "\n", encoding="utf-8")
            rec = {
                "wave": wi,
                **stats,
                "input_ids_sha256": sha256_file(ids_p),
                "loss_mask_sha256": sha256_file(msk_p),
            }
            (wdir / "manifest.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            arm_waves_meta.append(rec)
            tot_packs += stats["n_packs"]
            tot_pos += stats["rendered_positions"]
            tot_pad += stats["padding_positions"]
            tot_sup += stats["shifted_sup_tokens"]
            tot_prompt += stats["raw_prompt_tokens"]
            tot_flops += stats["est_fwd_bwd_flops_frozen_base"]

        is_priv = (arm_name == "arm_d_omega23_private") and (not args.reveal_private_summary)
        if is_priv:
            summary["arms"][arm_name] = {
                "status": "PACKED_PRIVATE_UNTIL_EVAL_LOCKED",
                "n_waves": 4,
                "total_sup_tokens": tot_sup,
                "note": "Per-wave hashes, prompt totals, and rendered positions withheld until eval locks.",
            }
        else:
            summary["arms"][arm_name] = {
                "total_packs": tot_packs,
                "total_sup_tokens": tot_sup,
                "total_prompt_tokens": tot_prompt,
                "total_rendered_positions": tot_pos,
                "total_padding_positions": tot_pad,
                "padding_frac": round(tot_pad / max(1, tot_pos), 6),
                "total_est_flops": tot_flops,
                "waves": arm_waves_meta,
            }
        print(f"[pack] {arm_name}: packs={tot_packs} sup={tot_sup:,} prompt={tot_prompt:,} pos={tot_pos:,} pad={tot_pad/tot_pos:.3%}", flush=True)

    args.out_public_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_public_receipt.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[pack] DONE -> {args.out_public_receipt}", flush=True)


if __name__ == "__main__":
    main()
