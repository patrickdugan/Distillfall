"""Matched 4-wave RTX 5080 trainer for DF-OMEGA-02.

Reuses the exact validated `silico_train_scale05_h100.py` architecture and optimizer:
  - Frozen tied 14-block `ALEPH_SCHEDULE_R2` base (`s1_500m_rem_2k_final_step11344`)
  - Init adapter: frozen `Aleph Scale-04 V2` (`1e386535dd061e4a28fcaf777d15a69d4e7467de0abcaba0ca107165d3225493`)
  - `FP32MasterLoRA` (rank=16, alpha=32.0) + `PrimeRLLoRAMuon` (beta=0.95, ns_steps=5, update_rms=0.18)
  - Cosine LR keyed to EXACT `sup_seen / 2,048,000` so all 4 arms receive identical LR at every token milestone
  - Saves LoRA checkpoint + SHA-256 + exact compute metrics after every wave (`w1`, `w2`, `w3`, `w4`)
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import signal
import sys
import time
from collections import Counter
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

RUNNER_S05 = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\aleph_sft_scale_05\silico_bundle")
if str(RUNNER_S05) not in sys.path:
    sys.path.insert(0, str(RUNNER_S05))

from silico_train_scale05_h100 import (
    EXPECTED_INIT_SHA,
    EXPECTED_PARENT_SHA,
    PrimeRLLoRAMuon,
    TiedAlephModel,
    ce_sum_chunked,
    sha256_file,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_aleph_model(
    parent_weights: pathlib.Path,
    init_adapter: pathlib.Path,
    *,
    seq_len: int,
    grad_checkpoint: bool,
    device: torch.device,
) -> TiedAlephModel:
    sd = load_file(str(parent_weights), device="cpu")
    model = TiedAlephModel(max_seq_len=seq_len, grad_checkpoint=grad_checkpoint)
    with torch.no_grad():
        model.embed.copy_(sd["embed.weight"])
        model.norm.copy_(sd["norm.weight"])
        for i in range(14):
            blk = model.blocks[i]
            for a in ("n1", "n2", "q", "kp", "v", "o", "gate", "up", "down"):
                getattr(blk, a).copy_(sd[f"blocks.{i}.{a}.weight"])
    del sd
    model.loras.load_state_dict(load_file(str(init_adapter), device="cpu"), strict=True)
    return model.to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-id", required=True)
    ap.add_argument("--arm-pack-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--parent-weights", type=pathlib.Path, required=True)
    ap.add_argument("--init-adapter", type=pathlib.Path, required=True)
    ap.add_argument("--micro-bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--ce-chunk", type=int, default=2048)
    ap.add_argument("--grad-checkpoint", action="store_true", default=False)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-sup", type=int, default=64_000)
    ap.add_argument("--total-sup-horizon", type=int, default=2_048_000)
    ap.add_argument("--update-rms", type=float, default=0.18)
    ap.add_argument("--muon-beta", type=float, default=0.95)
    ap.add_argument("--ns-steps", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--max-steps-bench", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20270102)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)

    p_sha = sha256_file(args.parent_weights)
    i_sha = sha256_file(args.init_adapter)
    assert p_sha == EXPECTED_PARENT_SHA, f"Parent SHA mismatch: {p_sha}"
    assert i_sha == EXPECTED_INIT_SHA, f"Init S04-V2 SHA mismatch: {i_sha}"

    wave_manifests = []
    for wi in (1, 2, 3, 4):
        wdir = args.arm_pack_dir / f"wave_{wi}"
        wm = json.loads((wdir / "manifest.json").read_text(encoding="utf-8"))
        ids_p = wdir / "input_ids.npy"
        msk_p = wdir / "loss_mask.npy"
        assert sha256_file(ids_p) == wm["input_ids_sha256"], f"ids sha mismatch wave {wi}"
        assert sha256_file(msk_p) == wm["loss_mask_sha256"], f"msk sha mismatch wave {wi}"
        wave_manifests.append((wi, wdir, wm))
    seq_len = int(wave_manifests[0][2]["seq_len"])
    assert all(int(wm["seq_len"]) == seq_len for _, _, wm in wave_manifests)
    assert sum(int(wm["shifted_sup_tokens"]) for _, _, wm in wave_manifests) == args.total_sup_horizon

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = _load_aleph_model(
        args.parent_weights,
        args.init_adapter,
        seq_len=seq_len,
        grad_checkpoint=args.grad_checkpoint,
        device=device,
    )
    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trainable = [p for _, p in named_trainable]
    opt = PrimeRLLoRAMuon(
        named_trainable,
        lr=args.lr,
        update_rms=args.update_rms,
        muon_beta=args.muon_beta,
        ns_steps=args.ns_steps,
        weight_decay=0.0,
    )

    def _lr_at_sup(sup_x: int) -> float:
        if sup_x <= args.warmup_sup:
            return args.lr * (max(1, sup_x) / max(1, args.warmup_sup))
        prog = min(1.0, max(0.0, (sup_x - args.warmup_sup) / max(1, args.total_sup_horizon - args.warmup_sup)))
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    packs_per_step = args.micro_bs * args.grad_accum
    ckpt_p = args.out_dir / "latest_ckpt.pt"
    cur_wave_idx = 0  # 0..3
    cursor = 0
    step = 0
    sup_seen = 0
    pos_seen = 0
    prior_wall_s = 0.0
    loss_log: list[dict[str, Any]] = []
    wave_receipts: list[dict[str, Any]] = []
    wave_wall_accum = 0.0
    wave_steps_accum = 0
    wave_pos_accum = 0
    wave_sup_accum = 0
    wave_domain_sup: Counter[str] = Counter()

    if ckpt_p.is_file() and args.max_steps_bench <= 0:
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        assert ck["init_adapter_sha256"] == i_sha and ck["parent_weights_sha256"] == p_sha
        model.loras.load_state_dict(ck["lora_state"], strict=True)
        opt.load_state_dict(ck["opt_state"])
        cur_wave_idx = int(ck["cur_wave_idx"])
        cursor = int(ck["cursor"])
        step = int(ck["step"])
        sup_seen = int(ck["sup_seen"])
        pos_seen = int(ck["pos_seen"])
        prior_wall_s = float(ck.get("total_wall_s", 0.0))
        loss_log = list(ck["loss_log"])
        wave_receipts = list(ck["wave_receipts"])
        wave_wall_accum = float(ck.get("wave_wall_accum", 0.0))
        wave_steps_accum = int(ck.get("wave_steps_accum", 0))
        wave_pos_accum = int(ck.get("wave_pos_accum", 0))
        wave_sup_accum = int(ck.get("wave_sup_accum", 0))
        wave_domain_sup = Counter(ck.get("wave_domain_sup", {}))
        print(f"[df-o2:{args.arm_id}] RESUMED wave={cur_wave_idx+1} cursor={cursor} step={step} sup={sup_seen:,}", flush=True)

    stop_flag = {"requested": False, "reason": ""}

    def _sig(signum: int, _f: Any) -> None:
        stop_flag["requested"] = True
        stop_flag["reason"] = f"signal_{signum}"

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    t_start = time.monotonic()
    t_wave_seg = t_start
    sup_start, pos_start = sup_seen, pos_seen

    def _save_ckpt() -> None:
        if args.max_steps_bench > 0:
            return
        tmp = ckpt_p.with_suffix(".pt.tmp")
        torch.save(
            {
                "cur_wave_idx": cur_wave_idx,
                "cursor": cursor,
                "step": step,
                "sup_seen": sup_seen,
                "pos_seen": pos_seen,
                "total_wall_s": prior_wall_s + (time.monotonic() - t_start),
                "lora_state": {k: v.detach().cpu().clone() for k, v in model.loras.state_dict().items()},
                "opt_state": opt.state_dict(),
                "loss_log": loss_log,
                "wave_receipts": wave_receipts,
                "wave_wall_accum": wave_wall_accum + (time.monotonic() - t_wave_seg),
                "wave_steps_accum": wave_steps_accum,
                "wave_pos_accum": wave_pos_accum,
                "wave_sup_accum": wave_sup_accum,
                "wave_domain_sup": dict(wave_domain_sup),
                "parent_weights_sha256": p_sha,
                "init_adapter_sha256": i_sha,
            },
            tmp,
        )
        tmp.replace(ckpt_p)

    print(
        f"[df-o2:{args.arm_id}] START seq_len={seq_len} mbs={args.micro_bs} ga={args.grad_accum} "
        f"gc={args.grad_checkpoint} lr={args.lr} warmup_sup={args.warmup_sup:,} horizon={args.total_sup_horizon:,}",
        flush=True,
    )

    while cur_wave_idx < 4 and not stop_flag["requested"]:
        wi, wdir, wm = wave_manifests[cur_wave_idx]
        ids_arr = np.load(wdir / "input_ids.npy", mmap_mode="r")
        msk_arr = np.load(wdir / "loss_mask.npy", mmap_mode="r")
        bin_meta = json.loads((wdir / "pack_bin_meta.json").read_text(encoding="utf-8"))
        n_packs = int(ids_arr.shape[0])

        while cursor < n_packs and not stop_flag["requested"]:
            end_c = min(n_packs, cursor + packs_per_step)
            cur_start, cursor = cursor, end_c
            step += 1
            wave_steps_accum += 1
            msk_step = np.asarray(msk_arr[cur_start:end_c], dtype=np.uint8)
            b_sup = int((msk_step[:, 1:] > 0).sum())
            b_pos = int((end_c - cur_start) * seq_len)

            lr_now = _lr_at_sup(sup_seen + b_sup)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)

            b_loss_sum = 0.0
            for mb0 in range(cur_start, end_c, args.micro_bs):
                mb1 = min(end_c, mb0 + args.micro_bs)
                inp_np = np.asarray(ids_arr[mb0:mb1], dtype=np.int64)
                msk_np = np.asarray(msk_arr[mb0:mb1], dtype=np.uint8)
                lbl_np = np.where(msk_np[:, 1:] > 0, inp_np[:, 1:], -100)
                inp_t = torch.from_numpy(inp_np).to(device, non_blocking=True)
                lbl_t = torch.from_numpy(lbl_np).to(device, non_blocking=True)
                hid = model.forward_hidden(inp_t)[:, :-1, :]
                ls, ns = ce_sum_chunked(model, hid, lbl_t, chunk=args.ce_chunk)
                if ns > 0 and b_sup > 0:
                    (ls / float(b_sup)).backward()
                    b_loss_sum += float(ls.detach().item())

            gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            if not math.isfinite(b_loss_sum) or not math.isfinite(gn):
                cursor = cur_start
                step -= 1
                wave_steps_accum -= 1
                _save_ckpt()
                raise RuntimeError(f"Non-finite at wave={wi} step={step+1} loss={b_loss_sum} gn={gn}")

            opt.step()
            sup_seen += b_sup
            pos_seen += b_pos
            wave_sup_accum += b_sup
            wave_pos_accum += b_pos
            for pi in range(cur_start, end_c):
                for ln, val in bin_meta[pi].get("lanes_sup", {}).items():
                    wave_domain_sup[ln] += int(val)

            if args.max_steps_bench > 0 and step >= args.max_steps_bench:
                dt_b = max(1e-3, time.monotonic() - t_start)
                peak_mib = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
                print(
                    f"BENCH_DONE arm={args.arm_id} steps={step} mbs={args.micro_bs} gc={args.grad_checkpoint} "
                    f"pos={pos_seen:,} sup={sup_seen:,} pos/s={pos_seen/dt_b:.1f} sup/s={sup_seen/dt_b:.1f} peak_mib={peak_mib:.1f}",
                    flush=True,
                )
                return

            if step == 1 or step % args.log_every == 0 or cursor >= n_packs:
                dt = max(1e-3, time.monotonic() - t_start)
                sr = (sup_seen - sup_start) / dt
                pr = (pos_seen - pos_start) / dt
                mean_ce = b_loss_sum / max(1, b_sup)
                eta_m = max(0, args.total_sup_horizon - sup_seen) / max(1.0, sr) / 60.0
                rec = {
                    "wave": wi,
                    "step": step,
                    "sup_seen": sup_seen,
                    "pos_seen": pos_seen,
                    "lr": round(lr_now, 8),
                    "raw_ce": round(mean_ce, 5),
                    "gn": round(gn, 4),
                    "sup_per_s": round(sr, 1),
                    "pos_per_s": round(pr, 1),
                }
                loss_log.append(rec)
                print(
                    f"[df-o2:{args.arm_id}] w{wi} s={step:3d} ({cursor:3d}/{n_packs}) "
                    f"sup={sup_seen:,} ce={mean_ce:.4f} gn={gn:.3f} lr={lr_now:.2e} pos/s={pr:.0f} eta={eta_m:.1f}m",
                    flush=True,
                )

            if step % args.save_every == 0 and cursor < n_packs:
                _save_ckpt()

        if cursor >= n_packs:
            w_wall = wave_wall_accum + (time.monotonic() - t_wave_seg)
            ad_p = args.out_dir / f"{args.arm_id}_w{wi}.safetensors"
            save_file({k: v.detach().cpu().contiguous() for k, v in model.loras.state_dict().items()}, str(ad_p))
            ad_sha = sha256_file(ad_p)
            wr = {
                "wave": wi,
                "adapter_filename": ad_p.name,
                "adapter_sha256": ad_sha,
                "adapter_bytes": ad_p.stat().st_size,
                "wave_steps": wave_steps_accum,
                "cum_steps": step,
                "wave_sup_tokens": wave_sup_accum,
                "cum_sup_tokens": sup_seen,
                "wave_rendered_positions": wave_pos_accum,
                "cum_rendered_positions": pos_seen,
                "wave_prompt_tokens": int(wm["raw_prompt_tokens"]),
                "wave_padding_positions": int(wm["padding_positions"]),
                "wave_est_flops": int(wm["est_fwd_bwd_flops_frozen_base"]),
                "wave_wall_s": round(w_wall, 2),
                "cum_wall_s": round(prior_wall_s + (time.monotonic() - t_start), 2),
                "wave_domain_sup": dict(sorted(wave_domain_sup.items())),
                "end_raw_ce": loss_log[-1]["raw_ce"] if loss_log else None,
            }
            wave_receipts.append(wr)
            print(
                f"[df-o2:{args.arm_id}] WAVE_{wi}_SAVED sha={ad_sha[:16]} sup={sup_seen:,} pos={pos_seen:,} wall={w_wall:.1f}s",
                flush=True,
            )
            cur_wave_idx += 1
            cursor = 0
            wave_wall_accum = 0.0
            wave_steps_accum = 0
            wave_pos_accum = 0
            wave_sup_accum = 0
            wave_domain_sup = Counter()
            t_wave_seg = time.monotonic()
            _save_ckpt()

    completed = cur_wave_idx >= 4
    dt_s = max(1e-3, time.monotonic() - t_start)
    receipt = {
        "schema": "distillfall.df_omega_02.train_receipt.v1",
        "arm_id": args.arm_id,
        "completed": completed,
        "parent_weights_sha256": p_sha,
        "init_adapter_sha256": i_sha,
        "optimizer": "primerl_lora_muon",
        "lora_rank": 16,
        "lora_alpha": 32.0,
        "seq_len": seq_len,
        "micro_bs": args.micro_bs,
        "grad_accum": args.grad_accum,
        "grad_checkpoint": args.grad_checkpoint,
        "lr_peak": args.lr,
        "min_lr_ratio": args.min_lr_ratio,
        "warmup_sup": args.warmup_sup,
        "total_sup_horizon": args.total_sup_horizon,
        "update_rms": args.update_rms,
        "muon_beta": args.muon_beta,
        "ns_steps": args.ns_steps,
        "seed": args.seed,
        "total_steps": step,
        "total_sup_tokens": sup_seen,
        "total_rendered_positions": pos_seen,
        "total_est_flops": sum(int(w["wave_est_flops"]) for w in wave_receipts),
        "total_prompt_tokens": sum(int(w["wave_prompt_tokens"]) for w in wave_receipts),
        "total_padding_positions": sum(int(w["wave_padding_positions"]) for w in wave_receipts),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2),
        "total_wall_s": round(prior_wall_s + dt_s, 2),
        "session_pos_per_s": round((pos_seen - pos_start) / dt_s, 1),
        "session_sup_per_s": round((sup_seen - sup_start) / dt_s, 1),
        "waves": wave_receipts,
        "loss_log": loss_log,
        "stop_reason": stop_flag["reason"],
        "created_utc": _utc_now(),
    }
    (args.out_dir / f"{args.arm_id}_train_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"DF_O2_TRAIN_DONE arm={args.arm_id} completed={completed} sup={sup_seen:,} "
        f"pos={pos_seen:,} wall={receipt['total_wall_s']}s peak_mib={receipt['peak_reserved_mib']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
