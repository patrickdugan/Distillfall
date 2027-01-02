"""Bounded Aleph/CGRT LoRA pilot trainer for PORTSIM-DISTILL-01.

Reuses `silico_train_scale05_h100.py` (`TiedAlephModel`, `ALEPH_SCHEDULE_R2`, `FP32MasterLoRA`,
`PrimeRLLoRAMuon`, BF16 forward/backward, FP32 masters) starting from frozen `Aleph Scale-04 V2`
(`1e386535...`) on frozen parent `s1_500m_rem_2k_final_step11344` (`cca5dc2d...`).
Supervises ONLY canonical JSON berth plan tokens + `<|im_end|>` (`loss_mask` == 0 on system/prompt/pad).
Evaluates held-out root-disjoint `val` NLL after every epoch, saves epoch adapters + resumable checkpoint.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import pathlib
import signal
import sys
import time
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

_runner_env = os.environ.get("ALEPH_SCALE05_RUNNER_DIR", "")
if _runner_env and _runner_env not in sys.path:
    sys.path.insert(0, _runner_env)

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


def _load_model(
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


@torch.no_grad()
def _eval_nll(
    model: TiedAlephModel,
    ids_arr: np.ndarray,
    msk_arr: np.ndarray,
    *,
    micro_bs: int,
    ce_chunk: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    n = int(ids_arr.shape[0])
    loss_sum = 0.0
    sup_sum = 0
    for i in range(0, n, micro_bs):
        j = min(n, i + micro_bs)
        inp_np = np.asarray(ids_arr[i:j], dtype=np.int64)
        msk_np = np.asarray(msk_arr[i:j], dtype=np.uint8)
        # Trim batch right padding to max active length for fast exact eval
        active_len = int(max((np.where(msk_np[k] > 0)[0].max() + 1) if (msk_np[k] > 0).any() else 2 for k in range(j - i)))
        inp_np = inp_np[:, :active_len]
        msk_np = msk_np[:, :active_len]
        lbl_np = np.where(msk_np[:, 1:] > 0, inp_np[:, 1:], -100)
        inp_t = torch.from_numpy(inp_np).to(device, non_blocking=True)
        lbl_t = torch.from_numpy(lbl_np).to(device, non_blocking=True)
        hid = model.forward_hidden(inp_t)[:, :-1, :]
        ls, ns = ce_sum_chunked(model, hid, lbl_t, chunk=ce_chunk)
        loss_sum += float(ls.item())
        sup_sum += int(ns)
    model.train()
    mean_nll = loss_sum / max(1, sup_sum)
    return {"val_nll": round(mean_nll, 5), "val_sup_tokens": sup_sum, "val_ppl": round(math.exp(min(20.0, mean_nll)), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--parent-weights", type=pathlib.Path, required=True)
    ap.add_argument("--init-adapter", type=pathlib.Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--micro-bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--ce-chunk", type=int, default=2048)
    ap.add_argument("--grad-checkpoint", action="store_true", default=True)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-frac", type=float, default=0.08)
    ap.add_argument("--update-rms", type=float, default=0.18)
    ap.add_argument("--muon-beta", type=float, default=0.95)
    ap.add_argument("--ns-steps", type=int, default=5)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20270102)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)

    p_sha = sha256_file(args.parent_weights)
    i_sha = sha256_file(args.init_adapter)
    assert p_sha == EXPECTED_PARENT_SHA, f"Parent SHA mismatch: {p_sha}"
    assert i_sha == EXPECTED_INIT_SHA, f"Init S04-V2 SHA mismatch: {i_sha}"

    tr_dir = args.work_dir / "packs" / "train"
    va_dir = args.work_dir / "packs" / "val"
    tr_man = json.loads((tr_dir / "manifest.json").read_text(encoding="utf-8"))
    va_man = json.loads((va_dir / "manifest.json").read_text(encoding="utf-8"))
    assert sha256_file(tr_dir / "input_ids.npy") == tr_man["input_ids_sha256"]
    assert sha256_file(tr_dir / "loss_mask.npy") == tr_man["loss_mask_sha256"]
    assert sha256_file(va_dir / "input_ids.npy") == va_man["input_ids_sha256"]
    assert sha256_file(va_dir / "loss_mask.npy") == va_man["loss_mask_sha256"]

    tr_ids = np.load(tr_dir / "input_ids.npy", mmap_mode="r")
    tr_msk = np.load(tr_dir / "loss_mask.npy", mmap_mode="r")
    va_ids = np.load(va_dir / "input_ids.npy", mmap_mode="r")
    va_msk = np.load(va_dir / "loss_mask.npy", mmap_mode="r")
    n_train = int(tr_ids.shape[0])
    seq_len = int(tr_ids.shape[1])

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = _load_model(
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

    packs_per_step = args.micro_bs * args.grad_accum
    steps_per_epoch = math.ceil(n_train / packs_per_step)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, round(total_steps * args.warmup_frac))

    def _lr_at(s: int) -> float:
        if s <= warmup_steps:
            return args.lr * (s / warmup_steps)
        prog = min(1.0, max(0.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    # Resume support
    ckpt_p = args.out_dir / "latest_ckpt.pt"
    epoch_idx = 0
    cursor = 0
    step = 0
    sup_seen = 0
    pos_seen = 0
    prior_wall_s = 0.0
    loss_log: list[dict[str, Any]] = []
    epoch_receipts: list[dict[str, Any]] = []
    val_e0: dict[str, Any] | None = None

    if ckpt_p.is_file():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        assert ck["parent_weights_sha256"] == p_sha and ck["init_adapter_sha256"] == i_sha
        model.loras.load_state_dict(ck["lora_state"], strict=True)
        opt.load_state_dict(ck["opt_state"])
        epoch_idx = int(ck["epoch_idx"])
        cursor = int(ck["cursor"])
        step = int(ck["step"])
        sup_seen = int(ck["sup_seen"])
        pos_seen = int(ck["pos_seen"])
        prior_wall_s = float(ck["total_wall_s"])
        loss_log = list(ck["loss_log"])
        epoch_receipts = list(ck["epoch_receipts"])
        val_e0 = ck.get("val_e0")
        print(f"[portsim-distill] RESUMED ep={epoch_idx+1} cursor={cursor} step={step}/{total_steps}", flush=True)
    else:
        val_e0 = _eval_nll(model, va_ids, va_msk, micro_bs=args.micro_bs, ce_chunk=args.ce_chunk, device=device)
        print(f"[portsim-distill] e0 frozen Scale-04 V2 val_nll={val_e0['val_nll']} ppl={val_e0['val_ppl']}", flush=True)

    stop_flag = {"requested": False, "reason": ""}

    def _sig(signum: int, _f: Any) -> None:
        stop_flag["requested"] = True
        stop_flag["reason"] = f"signal_{signum}"

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    t_start = time.monotonic()

    def _save_ckpt() -> None:
        tmp = ckpt_p.with_suffix(".pt.tmp")
        torch.save(
            {
                "epoch_idx": epoch_idx,
                "cursor": cursor,
                "step": step,
                "sup_seen": sup_seen,
                "pos_seen": pos_seen,
                "total_wall_s": prior_wall_s + (time.monotonic() - t_start),
                "lora_state": {k: v.detach().cpu().clone() for k, v in model.loras.state_dict().items()},
                "opt_state": opt.state_dict(),
                "loss_log": loss_log,
                "epoch_receipts": epoch_receipts,
                "val_e0": val_e0,
                "parent_weights_sha256": p_sha,
                "init_adapter_sha256": i_sha,
            },
            tmp,
        )
        tmp.replace(ckpt_p)

    model.train()
    while epoch_idx < args.epochs and not stop_flag["requested"]:
        rng = np.random.default_rng(args.seed + epoch_idx)
        perm = rng.permutation(n_train)
        while cursor < n_train and not stop_flag["requested"]:
            end_c = min(n_train, cursor + packs_per_step)
            idxs = perm[cursor:end_c]
            cur_start, cursor = cursor, end_c
            step += 1

            msk_step = np.asarray(tr_msk[idxs], dtype=np.uint8)
            b_sup = int((msk_step[:, 1:] > 0).sum())
            lr_now = _lr_at(step)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)

            b_loss_sum = 0.0
            b_pos = 0
            for mb0 in range(0, len(idxs), args.micro_bs):
                mb_idx = idxs[mb0 : mb0 + args.micro_bs]
                inp_np = np.asarray(tr_ids[mb_idx], dtype=np.int64)
                msk_np = np.asarray(tr_msk[mb_idx], dtype=np.uint8)
                # Trim right padding tightly to active sequence length -> ~2x faster exact compute!
                active_len = int(max((np.where(msk_np[k] > 0)[0].max() + 1) if (msk_np[k] > 0).any() else 2 for k in range(len(mb_idx))))
                inp_np = inp_np[:, :active_len]
                msk_np = msk_np[:, :active_len]
                b_pos += int(inp_np.size)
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
                _save_ckpt()
                raise RuntimeError(f"Non-finite at ep={epoch_idx+1} step={step+1} loss={b_loss_sum} gn={gn}")

            opt.step()
            sup_seen += b_sup
            pos_seen += b_pos

            if step == 1 or step % args.log_every == 0 or cursor >= n_train:
                mean_ce = b_loss_sum / max(1, b_sup)
                dt = max(1e-3, time.monotonic() - t_start)
                rec = {
                    "epoch": epoch_idx + 1,
                    "step": step,
                    "total_steps": total_steps,
                    "sup_seen": sup_seen,
                    "pos_seen": pos_seen,
                    "lr": round(lr_now, 8),
                    "train_ce": round(mean_ce, 5),
                    "gn": round(gn, 4),
                    "elapsed_s": round(prior_wall_s + dt, 1),
                }
                loss_log.append(rec)
                print(
                    f"[portsim-distill] e{epoch_idx+1} s={step:3d}/{total_steps} ({cursor:3d}/{n_train}) "
                    f"ce={mean_ce:.4f} gn={gn:.3f} lr={lr_now:.2e} pos={pos_seen:,}",
                    flush=True,
                )

            if step % args.save_every == 0 and cursor < n_train:
                _save_ckpt()

        if cursor >= n_train:
            ep = epoch_idx + 1
            ad_p = args.out_dir / f"portsim_distill_01_e{ep}.safetensors"
            save_file({k: v.detach().cpu().contiguous() for k, v in model.loras.state_dict().items()}, str(ad_p))
            ad_sha = sha256_file(ad_p)
            ve = _eval_nll(model, va_ids, va_msk, micro_bs=args.micro_bs, ce_chunk=args.ce_chunk, device=device)
            ep_rec = {
                "epoch": ep,
                "step": step,
                "sup_seen": sup_seen,
                "pos_seen": pos_seen,
                "adapter_filename": ad_p.name,
                "adapter_sha256": ad_sha,
                **ve,
            }
            epoch_receipts.append(ep_rec)
            print(f"[portsim-distill] EPOCH {ep} DONE val_nll={ve['val_nll']} ppl={ve['val_ppl']} sha={ad_sha[:12]}", flush=True)
            epoch_idx += 1
            cursor = 0
            _save_ckpt()

    total_wall = round(prior_wall_s + (time.monotonic() - t_start), 2)
    peak_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1)
    receipt = {
        "schema": "distillfall.portsim_distill_01.train_receipt.v1",
        "created_utc": _utc_now(),
        "status": "complete" if epoch_idx >= args.epochs else f"interrupted:{stop_flag['reason']}",
        "parent_weights_sha256": p_sha,
        "init_adapter_sha256": i_sha,
        "train_manifest_sha256": sha256_file(tr_dir / "manifest.json"),
        "val_manifest_sha256": sha256_file(va_dir / "manifest.json"),
        "hyperparams": {
            "epochs": args.epochs,
            "micro_bs": args.micro_bs,
            "grad_accum": args.grad_accum,
            "grad_checkpoint": args.grad_checkpoint,
            "lr": args.lr,
            "min_lr_ratio": args.min_lr_ratio,
            "warmup_steps": warmup_steps,
            "total_steps": total_steps,
            "update_rms": args.update_rms,
            "muon_beta": args.muon_beta,
            "ns_steps": args.ns_steps,
            "seed": args.seed,
        },
        "val_e0_frozen_scale04_v2": val_e0,
        "epochs": epoch_receipts,
        "sup_seen_total": sup_seen,
        "pos_seen_total": pos_seen,
        "total_wall_s": total_wall,
        "peak_vram_mib": peak_mib,
        "loss_log": loss_log,
    }
    (args.out_dir / "train_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "loss_log"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
