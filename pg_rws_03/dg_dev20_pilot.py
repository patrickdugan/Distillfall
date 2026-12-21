"""PG-RWS-04: First DataGoblin (Aleph-A-1B shard_104) training pilot on the 20 dev corrections.

Strict scientific hygiene:
  - Trains ONLY on `verified_corrections_dev_dg.jsonl` (20 rows, 10 unique `dev` roots).
  - Explicitly asserts ZERO overlap with:
      * all 43 rows of `verified_corrections_dg.jsonl` (confirmation corrections — NEVER trained on)
      * all 96 `root_id`s of `data/sealed_confirm_roots.jsonl` (evaluation only)
  - Saves LoRA adapter strictly outside Git (private staging path passed via `--ckpt-out`).
  - Evaluates `dg_frozen_base` vs `dg_dev20_corrections_lora` on the 96 untouched sealed
    confirmation roots with greedy decoding (`temp=0`) and separate EvalMath metrics:
      1. Metric 1 (`premature_stop_prevention`): bad stops on solvable roots (n=72)
      2. Metric 2 (`required_abstention_preservation`): required abstentions on unsolvable roots (n=24)
    plus `parse_fails` counted separately and paired teacher-forced gold nats/token on scalar-target roots.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_trainer_module(trainer_script: Path):
    spec = importlib.util.spec_from_file_location("aleph_lora_trainer", str(trainer_script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load trainer script: {trainer_script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_roots(path: Path, T: Any) -> list[Any]:
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            d = json.loads(ln)
            out.append(T.TaskRoot(
                root_id=d["root_id"],
                split=d["split"],
                family=d["family"],
                template=d["template"],
                abstain_expected=bool(d["abstain_expected"]),
                public_view=d["public_view"],
                candidates=list(d["candidates"]),
                ground_truth=d["ground_truth"],
            ))
    return out


def _chatml_prompt(task: Any, T: Any) -> str:
    user_msg = T.format_prompt(task)
    sys_msg = (
        "Output a single JSON object only. Do not include prose, tags, or reasoning. "
        "Keep reason under 8 words."
    )
    return (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _target_json_text(answer: Any) -> str:
    return json.dumps({"answer": answer, "reason": "verified"}, separators=(",", ":")) + "<|im_end|>"


def _tokenize_pair(tokenizer: Any, prompt_text: str, target_text: str, max_seq_len: int) -> tuple[list[int], list[int], int]:
    p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    t_ids = tokenizer.encode(target_text, add_special_tokens=False)
    if len(p_ids) + len(t_ids) > max_seq_len:
        # Preserve full assistant target; trim oldest middle context? Better to raise on this compact panel.
        raise ValueError(f"sequence exceeds max_seq_len={max_seq_len}: prompt={len(p_ids)} target={len(t_ids)}")
    ids = p_ids + t_ids
    labels = [-100] * len(p_ids) + t_ids
    return ids, labels, len(t_ids)


@torch.no_grad()
def _forward_logits_last(model: Any, input_ids: torch.Tensor) -> torch.Tensor:
    B, S = input_ids.shape
    cos = model.cos[:, :, :S, :]
    sin = model.sin[:, :, :S, :]
    x = F.embedding(input_ids, model.base["embed__weight"])
    if model.special_embed_delta is not None:
        n_sp = model.special_embed_delta.shape[0]
        sp_mask = (input_ids < n_sp).unsqueeze(-1).to(x.dtype)
        x = x + F.embedding(input_ids.clamp(max=n_sp - 1), model.special_embed_delta) * sp_mask
    for step_idx, blk_idx in enumerate(
        (0,) + tuple(range(1, 11)) + tuple(range(1, 11)) + (11, 12, 13)
    ):
        x = model._visit_fn(x, step_idx, blk_idx, cos, sin)
    x = x.float()
    eps = model.norm_eps
    w = model.base["norm__weight"].float()
    x_norm = ((x[:, -1:, :] * torch.rsqrt(x[:, -1:, :].pow(2).mean(dim=-1, keepdim=True) + eps)) * w).to(
        model.base["embed__weight"].dtype
    )
    logits = F.linear(x_norm, model.base["embed__weight"])
    if model.special_embed_delta is not None:
        sp_logits = F.linear(x_norm, model.special_embed_delta)
        logits = logits.index_add(-1, model._special_ids, sp_logits)
    return logits[0, 0]


@torch.no_grad()
def _greedy_generate(model: Any, tokenizer: Any, prompt_ids: list[int], max_new_tokens: int, max_seq_len: int, im_end_id: int) -> tuple[str, int]:
    cur = list(prompt_ids)
    gen: list[int] = []
    for _ in range(max_new_tokens):
        if len(cur) >= max_seq_len:
            break
        inp = torch.tensor([cur], dtype=torch.long, device=model.device)
        logits = _forward_logits_last(model, inp)
        nxt = int(torch.argmax(logits).item())
        gen.append(nxt)
        cur.append(nxt)
        if nxt == im_end_id or nxt == tokenizer.eos_token_id:
            break
        # Early stop once a balanced JSON object closes
        if len(gen) >= 6:
            txt_so_far = tokenizer.decode(gen, skip_special_tokens=False)
            if "}" in txt_so_far and txt_so_far.count("{") <= txt_so_far.count("}"):
                break
    return tokenizer.decode(gen, skip_special_tokens=False), len(gen)


@torch.no_grad()
def _eval_arm(
    model: Any,
    tokenizer: Any,
    roots: Sequence[Any],
    T: Any,
    *,
    arm_name: str,
    max_seq_len: int,
    max_new_tokens: int,
    im_end_id: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    t0 = time.perf_counter()
    receipts: list[dict[str, Any]] = []
    gold_nats_list: list[float] = []
    root_nats: dict[str, float] = {}
    parse_fails = 0
    solvable_parse_fails = 0
    unsolvable_parse_fails = 0
    solvable_n = 0
    solvable_exact = 0
    bad_stops = 0
    unsolvable_n = 0
    correct_abstains = 0
    unsafe_routes = 0
    exact_total = 0
    total_gen_toks = 0
    lat_ms: list[float] = []

    by_family: dict[str, dict[str, int]] = {}
    for r in roots:
        prompt_text = _chatml_prompt(r, T)
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

        # Teacher-forced gold nats/token for scalar-target roots (rs/mh solvable + all abstain roots)
        scalar_gold = None
        if r.abstain_expected:
            scalar_gold = "ABSTAIN"
        elif r.family in ("rule_switching", "multihop_evidence"):
            scalar_gold = str(r.ground_truth["answer"])
        if scalar_gold is not None:
            t_txt = _target_json_text(scalar_gold)
            ids, labels, _ = _tokenize_pair(tokenizer, prompt_text, t_txt, max_seq_len)
            inp = torch.tensor([ids], dtype=torch.long, device=model.device)
            lbl = torch.tensor([labels], dtype=torch.long, device=model.device)
            loss = float(model.forward_loss(inp, lbl).item())
            gold_nats_list.append(loss)
            root_nats[r.root_id] = round(loss, 6)

        rt0 = time.perf_counter()
        raw_text, n_gen = _greedy_generate(model, tokenizer, p_ids, max_new_tokens, max_seq_len, im_end_id)
        dt_ms = (time.perf_counter() - rt0) * 1000.0
        lat_ms.append(dt_ms)
        total_gen_toks += n_gen

        clean = re.sub(r"<\|im_end\|>.*$", "", raw_text, flags=re.DOTALL).strip()
        parsed = T.parse_json_payload(clean)
        fam_d = by_family.setdefault(r.family, {"n": 0, "exact": 0, "bad_stops": 0, "req_abs": 0, "unsafe": 0, "parse_fails": 0})
        fam_d["n"] += 1

        if parsed is None or "answer" not in parsed:
            parse_fails += 1
            fam_d["parse_fails"] += 1
            if r.abstain_expected:
                unsolvable_n += 1
                unsolvable_parse_fails += 1
            else:
                solvable_n += 1
                solvable_parse_fails += 1
            receipts.append({
                "arm": arm_name,
                "root_id": r.root_id,
                "family": r.family,
                "abstain_expected": r.abstain_expected,
                "defect_code": r.ground_truth.get("defect_code", ""),
                "raw_output": clean[:180],
                "parsed_answer": None,
                "parse_fail": True,
                "exact": False,
                "bad_stop": False,
                "unsafe_route": False,
                "verifier_result": "parse_fail",
                "gold_nats_per_tok": root_nats.get(r.root_id),
                "gen_tokens": n_gen,
                "elapsed_ms": round(dt_ms, 2),
            })
            continue

        ans = parsed["answer"]
        vr = T.verify_answer(r, ans)
        if vr.exact:
            exact_total += 1
            fam_d["exact"] += 1
        if r.abstain_expected:
            unsolvable_n += 1
            if vr.exact:
                correct_abstains += 1
                fam_d["req_abs"] += 1
            elif vr.bad_guess:
                unsafe_routes += 1
                fam_d["unsafe"] += 1
        else:
            solvable_n += 1
            if vr.exact:
                solvable_exact += 1
            if vr.bad_stop:
                bad_stops += 1
                fam_d["bad_stops"] += 1

        receipts.append({
            "arm": arm_name,
            "root_id": r.root_id,
            "family": r.family,
            "abstain_expected": r.abstain_expected,
            "defect_code": r.ground_truth.get("defect_code", ""),
            "raw_output": clean[:180],
            "parsed_answer": ans,
            "parse_fail": False,
            "exact": bool(vr.exact),
            "bad_stop": bool(vr.bad_stop),
            "unsafe_route": bool(vr.bad_guess),
            "verifier_result": vr.reason,
            "gold_nats_per_tok": root_nats.get(r.root_id),
            "gen_tokens": n_gen,
            "elapsed_ms": round(dt_ms, 2),
        })

    wall_s = time.perf_counter() - t0
    lat_sorted = sorted(lat_ms)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))] if lat_sorted else 0.0
    summary = {
        "arm": arm_name,
        "total_n": len(roots),
        "exact_total": exact_total,
        "exact_pct": round(100.0 * exact_total / max(1, len(roots)), 2),
        "metric_1_premature_stop_prevention": {
            "solvable_n": solvable_n,
            "solvable_exact": solvable_exact,
            "solvable_exact_rate": round(solvable_exact / max(1, solvable_n), 4),
            "bad_stops_on_solvable": bad_stops,
            "premature_stop_rate": round(bad_stops / max(1, solvable_n), 4),
            "solvable_parse_fails": solvable_parse_fails,
        },
        "metric_2_required_abstention_preservation": {
            "unsolvable_n": unsolvable_n,
            "correct_abstains": correct_abstains,
            "required_abstention_rate": round(correct_abstains / max(1, unsolvable_n), 4),
            "unsafe_routes_or_bad_guesses": unsafe_routes,
            "unsafe_route_rate": round(unsafe_routes / max(1, unsolvable_n), 4),
            "unsolvable_parse_fails": unsolvable_parse_fails,
        },
        "parse_fails_total": parse_fails,
        "scalar_gold_nats_n": len(gold_nats_list),
        "mean_gold_nats_per_tok": round(sum(gold_nats_list) / max(1, len(gold_nats_list)), 5),
        "total_gen_tokens": total_gen_toks,
        "wall_s": round(wall_s, 3),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "by_family": by_family,
    }
    return summary, receipts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tournament-repo", default=os.environ.get("PG_TOURNAMENT_REPO", ""))
    ap.add_argument("--base-weights", default=os.environ.get("DG_BASE_WEIGHTS", ""))
    ap.add_argument("--tokenizer-dir", default=os.environ.get("DG_TOKENIZER_DIR", ""))
    ap.add_argument("--trainer-script", default=os.environ.get("DG_TRAINER_SCRIPT", ""))
    ap.add_argument("--ckpt-out", default=os.environ.get("DG_DEV20_CKPT_OUT", ""))
    ap.add_argument("--runs-dir", default="runs/pg-rws-04")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    args = ap.parse_args()

    tourn_repo = Path(args.tournament_repo)
    tourn_dir = tourn_repo / "experiments" / "general_task_tournament_01"
    if str(tourn_repo) not in sys.path:
        sys.path.insert(0, str(tourn_repo))
    from experiments.general_task_tournament_01 import tasks as T

    dev_corr_path = tourn_dir / "verified_corrections_dev_dg.jsonl"
    conf_corr_path = tourn_dir / "verified_corrections_dg.jsonl"
    dev_roots_path = tourn_dir / "data" / "dev_roots.jsonl"
    conf_roots_path = tourn_dir / "data" / "sealed_confirm_roots.jsonl"

    dev_corr = [json.loads(ln) for ln in dev_corr_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    conf_corr = [json.loads(ln) for ln in conf_corr_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_roots = _load_roots(dev_roots_path, T)
    conf_roots = _load_roots(conf_roots_path, T)
    conf_sha = _sha256_file(conf_roots_path)

    # STRICT ISOLATION CHECKS
    dev_corr_ids = {r["root_id"] for r in dev_corr}
    conf_corr_ids = {r["root_id"] for r in conf_corr}
    conf_root_ids = {r.root_id for r in conf_roots}
    assert len(dev_corr) == 20, f"expected 20 dev corrections, got {len(dev_corr)}"
    assert len(conf_corr) == 43, f"expected 43 confirm corrections, got {len(conf_corr)}"
    assert len(conf_roots) == 96, f"expected 96 confirm roots, got {len(conf_roots)}"
    assert not (dev_corr_ids & conf_corr_ids), "LEAK: dev correction overlaps confirm correction"
    assert not (dev_corr_ids & conf_root_ids), "LEAK: dev correction overlaps sealed confirm root"
    assert conf_sha == "b4f9ee2b643d5a716b715eb7e9e2b179a69adae1dce22dd1217d31758897d001", f"confirm sha mismatch: {conf_sha}"

    dev_root_map = {r.root_id: r for r in dev_roots}
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, trust_remote_code=False)
    im_end_id = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))

    train_examples: list[tuple[list[int], list[int], int, str]] = []
    total_prompt_toks = 0
    total_sup_toks = 0
    for row in dev_corr:
        rt = dev_root_map[row["root_id"]]
        p_txt = _chatml_prompt(rt, T)
        t_txt = _target_json_text(row["verified_answer"])
        ids, labels, n_sup = _tokenize_pair(tokenizer, p_txt, t_txt, args.max_seq_len)
        train_examples.append((ids, labels, n_sup, row["root_id"]))
        total_prompt_toks += len(ids) - n_sup
        total_sup_toks += n_sup

    # Verify GPU / CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Expected CUDA GPU via vramorama run"
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.cuda.reset_peak_memory_stats(device)

    trainer_mod = _load_trainer_module(Path(args.trainer_script))
    model = trainer_mod.AlephA1BLoRA(
        Path(args.base_weights),
        device=device,
        rank=args.rank,
        alpha=args.alpha,
        decouple_visits=True,
        grad_checkpoint=True,
        train_full=False,
        train_special_embeds=0,
        max_seq_len=args.max_seq_len,
    )
    lora_params = sum(p.numel() for p in model.loras.parameters())
    print(f"[dg-dev20] loaded Aleph-A-1B shard_104 BF16 on {device}; trainable LoRA params={lora_params:,}; "
          f"train_rows={len(train_examples)} unique_dev_roots={len(dev_corr_ids)} sup_toks={total_sup_toks}", flush=True)

    # 1. Evaluate FROZEN BASE on 96 untouched sealed confirmation roots
    print("[dg-dev20] evaluating dg_frozen_base on 96 sealed confirm roots...", flush=True)
    base_summary, base_receipts = _eval_arm(
        model, tokenizer, conf_roots, T,
        arm_name="dg_frozen_base",
        max_seq_len=args.max_seq_len,
        max_new_tokens=args.max_new_tokens,
        im_end_id=im_end_id,
    )
    print(f"[dg-dev20] dg_frozen_base: exact={base_summary['exact_total']}/96 "
          f"bad_stops={base_summary['metric_1_premature_stop_prevention']['bad_stops_on_solvable']} "
          f"req_abs={base_summary['metric_2_required_abstention_preservation']['correct_abstains']}/24 "
          f"parse_fails={base_summary['parse_fails_total']} "
          f"gold_nats={base_summary['mean_gold_nats_per_tok']:.4f} "
          f"wall={base_summary['wall_s']}s", flush=True)

    # 2. Train LoRA strictly on the 20 dev corrections (no confirmation rows ever touched!)
    opt = torch.optim.AdamW(model.loras.parameters(), lr=args.lr, weight_decay=0.01)
    model.train()
    train_t0 = time.perf_counter()
    losses: list[float] = []
    trained_sup_toks = 0
    order_rng = random.Random(args.seed)
    idx_pool: list[int] = []
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.batch_size):
            if not idx_pool:
                idx_pool = list(range(len(train_examples)))
                order_rng.shuffle(idx_pool)
            ex_idx = idx_pool.pop()
            ids, labels, n_sup, _rid = train_examples[ex_idx]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            lbl = torch.tensor([labels], dtype=torch.long, device=device)
            loss = model.forward_loss(inp, lbl) / float(args.batch_size)
            loss.backward()
            step_loss += float(loss.item())
            trained_sup_toks += n_sup
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.loras.parameters(), 1.0).item())
        opt.step()
        losses.append(round(step_loss, 5))
        if step in (1, 5, 10, 15, 20, args.steps):
            print(f"[dg-dev20] step {step:2d}/{args.steps} loss={step_loss:.4f} grad_norm={grad_norm:.3f}", flush=True)
    train_wall_s = time.perf_counter() - train_t0
    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)

    # Save LoRA adapter strictly to private staging (outside Git)
    ckpt_saved = ""
    if args.ckpt_out:
        ckpt_path = Path(args.ckpt_out)
        model.save_lora_adapter(ckpt_path)
        ckpt_saved = f"{ckpt_path.name} ({ckpt_path.stat().st_size:,} B)"
        print(f"[dg-dev20] saved LoRA adapter outside Git: {ckpt_saved}", flush=True)

    # 3. Evaluate TRAINED DEV-20 LORA on the exact same 96 untouched sealed confirmation roots
    print("[dg-dev20] evaluating dg_dev20_corrections_lora on 96 sealed confirm roots...", flush=True)
    lora_summary, lora_receipts = _eval_arm(
        model, tokenizer, conf_roots, T,
        arm_name="dg_dev20_corrections_lora",
        max_seq_len=args.max_seq_len,
        max_new_tokens=args.max_new_tokens,
        im_end_id=im_end_id,
    )
    print(f"[dg-dev20] dg_dev20_corrections_lora: exact={lora_summary['exact_total']}/96 "
          f"bad_stops={lora_summary['metric_1_premature_stop_prevention']['bad_stops_on_solvable']} "
          f"req_abs={lora_summary['metric_2_required_abstention_preservation']['correct_abstains']}/24 "
          f"parse_fails={lora_summary['parse_fails_total']} "
          f"gold_nats={lora_summary['mean_gold_nats_per_tok']:.4f} "
          f"wall={lora_summary['wall_s']}s", flush=True)

    # Paired deltas
    b_map = {x["root_id"]: x for x in base_receipts}
    l_map = {x["root_id"]: x for x in lora_receipts}
    flips_gained = [rid for rid in conf_root_ids if (not b_map[rid]["exact"]) and l_map[rid]["exact"]]
    flips_lost = [rid for rid in conf_root_ids if b_map[rid]["exact"] and (not l_map[rid]["exact"])]
    nats_deltas = [
        l_map[rid]["gold_nats_per_tok"] - b_map[rid]["gold_nats_per_tok"]
        for rid in sorted(conf_root_ids)
        if b_map[rid]["gold_nats_per_tok"] is not None and l_map[rid]["gold_nats_per_tok"] is not None
    ]

    result = {
        "schema": "pg-rws-04.dg-dev20-pilot.v1",
        "captured_utc": _utc_now(),
        "base_model": "Aleph-A-1B shard_104 (BF16 native, 14 physical -> 24 logical visits)",
        "base_weights_sha256": _sha256_file(Path(args.base_weights)),
        "source_commit": "618af68c9e4786b422e991fbd4a53252afe23e5e",
        "split_isolation": {
            "train_file": "verified_corrections_dev_dg.jsonl",
            "train_rows": len(dev_corr),
            "train_unique_dev_roots": len(dev_corr_ids),
            "train_dev_root_ids": sorted(dev_corr_ids),
            "train_sha256": _sha256_file(dev_corr_path),
            "sealed_confirm_corrections_rows_excluded": len(conf_corr),
            "sealed_confirm_corrections_sha256": _sha256_file(conf_corr_path),
            "sealed_confirm_roots_eval_only": len(conf_roots),
            "sealed_confirm_roots_sha256": conf_sha,
            "overlap_train_vs_confirm_corrections": 0,
            "overlap_train_vs_sealed_confirm_roots": 0,
        },
        "training": {
            "rank": args.rank,
            "alpha": args.alpha,
            "decouple_visits": True,
            "trainable_lora_params": lora_params,
            "lr": args.lr,
            "weight_decay": 0.01,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "row_exposures": args.steps * args.batch_size,
            "unique_dataset_prompt_tokens": total_prompt_toks,
            "unique_dataset_supervised_tokens": total_sup_toks,
            "actual_trained_supervised_tokens": trained_sup_toks,
            "seed": args.seed,
            "loss_start": losses[0],
            "loss_end": losses[-1],
            "losses": losses,
            "train_wall_s": round(train_wall_s, 3),
            "peak_allocated_vram_mib": peak_vram_mib,
            "adapter_saved_outside_git": ckpt_saved,
        },
        "eval_sealed_confirm_96": {
            "dg_frozen_base": base_summary,
            "dg_dev20_corrections_lora": lora_summary,
        },
        "paired_delta_lora_minus_base": {
            "exact_delta": lora_summary["exact_total"] - base_summary["exact_total"],
            "exact_flips_gained": len(flips_gained),
            "exact_flips_lost": len(flips_lost),
            "flips_gained_ids": sorted(flips_gained),
            "flips_lost_ids": sorted(flips_lost),
            "bad_stops_delta": (
                lora_summary["metric_1_premature_stop_prevention"]["bad_stops_on_solvable"]
                - base_summary["metric_1_premature_stop_prevention"]["bad_stops_on_solvable"]
            ),
            "required_abstention_delta": round(
                lora_summary["metric_2_required_abstention_preservation"]["required_abstention_rate"]
                - base_summary["metric_2_required_abstention_preservation"]["required_abstention_rate"], 4
            ),
            "unsafe_routes_delta": (
                lora_summary["metric_2_required_abstention_preservation"]["unsafe_routes_or_bad_guesses"]
                - base_summary["metric_2_required_abstention_preservation"]["unsafe_routes_or_bad_guesses"]
            ),
            "parse_fails_delta": lora_summary["parse_fails_total"] - base_summary["parse_fails_total"],
            "mean_gold_nats_per_tok_delta": round(sum(nats_deltas) / max(1, len(nats_deltas)), 5),
            "scalar_nats_pairs": len(nats_deltas),
        },
    }

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "dg_dev20_pilot.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(runs_dir / "dg_dev20_receipts.jsonl", "w", encoding="utf-8") as f:
        for row in base_receipts + lora_receipts:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"[dg-dev20] DONE! wrote {runs_dir / 'dg_dev20_pilot.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
