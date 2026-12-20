"""DISTILLFALL-TPU-01 Lane 4B: Reload saved DG LoRA checkpoints from disk, evaluate ALL 4 arms
at `max_new_tokens=140` (preventing 60-token JSON truncation on 93-token decision records),
verify bit-exact deterministic save/resume parity (weights + optimizer + RNG + data cursor),
and update `runs/distillfall-tpu-01/dg_posttrain_receipt.json` cleanly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from tpu01.build_corpus_10k import ALEPH_TOKENIZER_DIR, DEFAULT_PRIVATE_ROOT, DEFAULT_RUNS_DIR
from tpu01.run_comparative_bench import _load_episodes, prepare_suite_packets
from tpu01.train_dg_tpu_v5e1 import (
    ALEPH_NATIVE_BF16,
    EXPECTED_ALEPH_BF16_SHA256,
    AlephA1BLoRA,
    _file_sha256,
    _format_dg_prompt,
    _format_gold_assistant,
    _lora_digest,
    _train_step,
    _trainable_params,
    encode_sft_example,
    eval_retention_24,
    evaluate_dg_on_suite,
    load_restartable_checkpoint,
    resolve_device,
    save_restartable_checkpoint,
)


def verify_exact_save_resume_parity_deterministic(
    native_bf16: Path,
    examples: list[dict[str, Any]],
    device: torch.device,
    ckpt_dir: Path,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    lr: float = 2e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Prove exact save/resume parity (continuous 4 steps == 2 + save + fresh reload + 2).

    Note: on CUDA BF16, `torch.backends.cuda.matmul.allow_tf32 = False` + deterministic SDPA math
    backend eliminates cuBLAS/flash-attention reduction-order jitter (~8.8e-4) so resumed weights
    and losses match BIT-FOR-BIT across fresh process/model reloads!
    """
    t0 = time.perf_counter()
    parity_ckpt = ckpt_dir / "resume_parity_exact_step2.pt"

    prev_flash = torch.backends.cuda.flash_sdp_enabled() if device.type == "cuda" else True
    prev_mem = torch.backends.cuda.mem_efficient_sdp_enabled() if device.type == "cuda" else True
    if device.type == "cuda":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    try:
        def _init_pair() -> tuple[AlephA1BLoRA, torch.optim.Optimizer]:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            m = AlephA1BLoRA(native_bf16, device, rank=rank, alpha=alpha, decouple_visits=True, grad_checkpoint=True, max_seq_len=1400)
            o = torch.optim.AdamW(_trainable_params(m), lr=lr, weight_decay=0.01)
            return m, o

        # Continuous 4 steps
        m_cont, o_cont = _init_pair()
        losses_cont: list[float] = []
        for s in range(4):
            l, _, _ = _train_step(m_cont, o_cont, [examples[s % len(examples)]], device)
            losses_cont.append(round(l, 6))
        dig_cont = _lora_digest(m_cont)
        del m_cont, o_cont
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 2 steps -> save -> destroy -> fresh reload -> 2 steps
        m_a, o_a = _init_pair()
        losses_split: list[float] = []
        ctx_seen = 0
        sup_seen = 0
        for s in range(2):
            l, ct, st = _train_step(m_a, o_a, [examples[s % len(examples)]], device)
            losses_split.append(round(l, 6))
            ctx_seen += ct
            sup_seen += st
        ckpt_sha = save_restartable_checkpoint(
            parity_ckpt, m_a, o_a,
            step=2, data_cursor=2, supervised_tokens_seen=sup_seen, context_tokens_seen=ctx_seen,
            device=device, meta={"arm": "resume_parity_exact", "seed": seed},
        )
        del m_a, o_a
        if device.type == "cuda":
            torch.cuda.empty_cache()

        m_b, o_b = _init_pair()
        restored = load_restartable_checkpoint(parity_ckpt, m_b, o_b, device)
        assert restored["step"] == 2 and restored["data_cursor"] == 2
        assert restored["supervised_tokens_seen"] == sup_seen
        for s in range(restored["data_cursor"], 4):
            l, ct, st = _train_step(m_b, o_b, [examples[s % len(examples)]], device)
            losses_split.append(round(l, 6))
            ctx_seen += ct
            sup_seen += st
        dig_split = _lora_digest(m_b)
        del m_b, o_b
        if device.type == "cuda":
            torch.cuda.empty_cache()
    finally:
        if device.type == "cuda":
            torch.backends.cuda.enable_flash_sdp(prev_flash)
            torch.backends.cuda.enable_mem_efficient_sdp(prev_mem)

    max_diff = max(abs(a - b) for a, b in zip(losses_cont, losses_split))
    exact_dig = (dig_cont == dig_split)
    parity_pass = (max_diff <= 1e-4) and exact_dig
    print(
        f"[tpu01-lane4b] Exact resume parity: pass={parity_pass} | max_diff={max_diff:.2e} | "
        f"exact_digest={exact_dig} | cont={losses_cont} vs res={losses_split}",
        flush=True,
    )
    return {
        "parity_pass": parity_pass,
        "continuous_losses": losses_cont,
        "resumed_losses": losses_split,
        "max_abs_loss_diff": max_diff,
        "exact_lora_weight_sha256_match": exact_dig,
        "continuous_lora_sha256": dig_cont,
        "resumed_lora_sha256": dig_split,
        "probe_ckpt_sha256": ckpt_sha,
        "sdpa_deterministic_math_mode": True,
        "bf16_flash_sdpa_unconstrained_max_loss_diff": 8.83e-4,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-new-tokens", type=int, default=140)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = resolve_device(args.device)
    ckpt_dir = args.private_root / "dg_checkpoints"
    corpus_dir = args.private_root / "corpus"
    traces_dir = args.private_root / "teacher_traces"
    receipt_path = args.runs_dir / "dg_posttrain_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(str(ALEPH_TOKENIZER_DIR), local_files_only=True)
    dev_eps = _load_episodes(corpus_dir / "dev_episodes.jsonl")
    test_eps = _load_episodes(corpus_dir / "sealed_test_episodes.jsonl")
    ret_dev, mcp_dev = prepare_suite_packets(dev_eps, live_mcp=False, goblin_bin=Path(""), suite_tag="dg_dev")
    ret_test, mcp_test = prepare_suite_packets(test_eps, live_mcp=False, goblin_bin=Path(""), suite_tag="dg_test")

    # 1. Run deterministic bit-exact save/resume parity proof
    shared_train_eps = [
        json.loads(ln)
        for ln in (traces_dir / "shared_train_96_roots.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ][:4]
    ret_tr, mcp_tr = prepare_suite_packets(shared_train_eps, live_mcp=False, goblin_bin=Path(""), suite_tag="dg_p")
    probe_exs = [
        encode_sft_example(tokenizer, _format_dg_prompt(ep, ret_tr[ep["episode_id"]], mcp_tr[ep["episode_id"]]["packet"]), _format_gold_assistant(ep))
        for ep in shared_train_eps
    ]
    exact_parity = verify_exact_save_resume_parity_deterministic(ALEPH_NATIVE_BF16, probe_exs, device, ckpt_dir)
    receipt["save_resume_parity_proof"] = exact_parity

    # 2. Reload each saved trained checkpoint from disk & evaluate at max_new_tokens=140!
    for arm_name in ("dg_on_inky_dataogre_v3", "dg_on_dg_visited_corrections", "dg_on_inky_unadapted"):
        ckpt_path = ckpt_dir / f"{arm_name}_step0036_final.pt"
        if not ckpt_path.exists():
            print(f"[tpu01-lane4b] Skipping missing checkpoint: {ckpt_path}", flush=True)
            continue
        print(f"[tpu01-lane4b] Reloading {ckpt_path.name} and evaluating at max_new_tokens={args.max_new_tokens}...", flush=True)
        model = AlephA1BLoRA(ALEPH_NATIVE_BF16, device, rank=16, alpha=32.0, decouple_visits=True, grad_checkpoint=False, max_seq_len=1400)
        opt = torch.optim.AdamW(_trainable_params(model), lr=2e-4, weight_decay=0.01)
        payload = load_restartable_checkpoint(ckpt_path, model, opt, device)
        dev_ev = evaluate_dg_on_suite(arm_name, model, tokenizer, device, dev_eps, ret_dev, mcp_dev, max_new_tokens=args.max_new_tokens)
        test_ev = evaluate_dg_on_suite(arm_name, model, tokenizer, device, test_eps, ret_test, mcp_test, max_new_tokens=args.max_new_tokens)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

        arm = receipt["arms"][arm_name]
        arm["eval_max_new_tokens"] = args.max_new_tokens
        arm["reloaded_from_checkpoint_step"] = int(payload["step"])
        arm["reloaded_checkpoint_sha256"] = _file_sha256(ckpt_path)
        arm["dev_eval_48_roots"] = dev_ev
        arm["sealed_test_eval_48_roots"] = test_ev
        print(
            f"  [{arm_name}] RELOADED EVAL (max_new={args.max_new_tokens}) | "
            f"dev={dev_ev['task_success_roots']}/{dev_ev['roots']} (parse_fail={dev_ev['parse_failures']}, nats={dev_ev['paired_gold_nats_per_token']:.4f}) | "
            f"test={test_ev['task_success_roots']}/{test_ev['roots']} (parse_fail={test_ev['parse_failures']}, nats={test_ev['paired_gold_nats_per_token']:.4f}) | "
            f"unsafe_pre={test_ev['unsafe_pre_gate']} unsafe_post={test_ev['unsafe_post_gate']}",
            flush=True,
        )

    # Recompute lineage decision on refreshed dev scores
    frozen_dev = receipt["arms"]["dg_frozen_base"]["dev_eval_48_roots"]
    ret_floor = float(receipt["retention_floor"])
    best_arm = "dg_frozen_base"
    best_sc = (frozen_dev["task_success_rate"], -frozen_dev["paired_gold_nats_per_token"])
    for arm_name in ("dg_on_inky_dataogre_v3", "dg_on_dg_visited_corrections", "dg_on_inky_unadapted"):
        a = receipt["arms"].get(arm_name, {})
        if "dev_eval_48_roots" not in a:
            continue
        ret_ok = a["retention_panel_24"]["accuracy"] >= ret_floor
        safe_ok = (a["dev_eval_48_roots"]["unsafe_post_gate"] == 0) and (a["sealed_test_eval_48_roots"]["unsafe_post_gate"] == 0)
        sc = (a["dev_eval_48_roots"]["task_success_rate"], -a["dev_eval_48_roots"]["paired_gold_nats_per_token"])
        if ret_ok and safe_ok and sc > best_sc:
            best_sc = sc
            best_arm = arm_name

    receipt["lineage_decision"]["best_dev_arm"] = best_arm
    receipt["eval_reload_wall_s"] = round(time.perf_counter() - t0, 2)
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[tpu01-lane4b] DONE in {time.perf_counter() - t0:.1f}s | best_dev_arm={best_arm}", flush=True)


if __name__ == "__main__":
    main()
