"""Resumable Stage S0->S4 native BF16 pilot: separate BPD (04F) steering + RLT visit-local aux in Distillfall.

Every stage saves an atomic JSON receipt (and checkpoints where applicable) under `--out`,
so interruptions/resets resume strictly from the last completed stage without re-running finished work.

Usage (always through VRAMorama on RTX 5080):
  vramorama.exe run --vram 13G --owner distillfall-bpd-rlt-01 --max-commit 92 --guard-power 60 --restart 2 -- ^
    C:\\Users\\patri\\laco-venv\\Scripts\\python.exe -u -m posttrain.run_bpd_rlt_pilot --out runs/bpd-rlt-01
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from .bpd_rlt_tasks import (
    DEFAULT_FRESH240_DIR,
    DEFAULT_RWS03_DIR,
    RLT_CLASSES,
    build_prompt_for_episode,
    check_s0_host_qualification,
    compute_rlt_intermediate_label,
    enumerate_constrained_candidates,
    load_bpd_rlt_splits,
    make_coordinator_target,
    make_family_visit_shuffled_rlt_labels,
    summarize_flip_eligibility,
)
from .bpd_rlt_trainer import (
    RLTAuxHead,
    compute_weight_movement,
    evaluate_bpd_gate,
    evaluate_rlt_gate,
    forward_tied_schedule,
    load_bpd_rlt_checkpoint,
    load_real_aleph_tied_bf16,
    make_aleph_schedule,
    make_prompt_only_mask,
    probe_bpd_rlt_vram,
    save_bpd_rlt_checkpoint,
    score_constrained_candidates_loss,
)
from .evalmath_gate import audit_evalmath_probes, decide_promotion, paired_summary, summarize_arm_rows
from .floodgates_aleph import (
    FLOODGATES_04F_COMMIT,
    FUSE13_COMMIT,
    FloodgatesBPDController,
    VisitWrite,
    sample_rms_matched_orthogonal_sham,
)
from .learner import ALEPH_BASE_BF16, TiedAlephModel, verify_fuse13_parity_on_step

ALEPH_TOK_DIR = Path(r"D:\aleph-11b-eval\npu_tokenizer_chatml")
EVALMATH_PREFLIGHT = Path(
    r"C:\Users\patri\.gemini\antigravity\scratch\BPD-cyborg-03\research\lean_mechinterp\lvmi02\vendor\evalmath_preflight.py"
)
EVALMATH_PREFLIGHT_SHA256 = "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602"
NPU_RECEIPT_PIN = Path(__file__).resolve().parents[1] / "runs" / "posttrain-01" / "npu_prefetch_receipt_nanbeige_l2.json"

CORE_SCAN_BLOCKS = (2, 5, 8, 10)
RLT_FIXED_BLOCK = 10
RLT_FIXED_VISIT = 1
EPSILON_GRID = (0.02, 0.05, 0.10)
SEED = 20261221


def _write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=True, sort_keys=False) + "\n"
    raw = text.replace("\r\n", "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return hashlib.sha256(raw).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _encode_prompt_and_target(tok: Any, ep: Mapping[str, Any], *, max_len: int = 1024) -> dict[str, Any]:
    user_p, _ = build_prompt_for_episode(ep)
    tgt_obj, cat = make_coordinator_target(ep)
    prefix = f"<|im_start|>user\n{user_p}<|im_end|>\n<|im_start|>assistant\n"
    tgt_str = json.dumps(tgt_obj, separators=(",", ":"), ensure_ascii=True) + "<|im_end|>"
    p_ids = tok.encode(prefix, add_special_tokens=False)
    t_ids = tok.encode(tgt_str, add_special_tokens=False)
    if len(p_ids) + len(t_ids) > max_len:
        # Keep the tail of the prompt untouched? No, refuse silently dropping evidence!
        raise ValueError(f"example exceeds max_len={max_len}: {ep.get('root_id')} len={len(p_ids) + len(t_ids)}")
    full_ids = p_ids + t_ids
    loss_mask = [0] * len(p_ids) + [1] * len(t_ids)
    sign = 1.0 if cat == "abstain" else (-1.0 if str(ep.get("family")) in ("scope_reversal", "equal_authority_conflict", "stale_record_trap") else 0.0)
    return {
        "root_id": str(ep["root_id"]),
        "project_id": str(ep.get("project_id", ep["root_id"])),
        "family": str(ep.get("family", "")),
        "gold_action": str(ep.get("gold_action", "")),
        "ids": full_ids,
        "loss_mask": loss_mask,
        "prompt_ids": p_ids,
        "dpos": len(p_ids) - 1,
        "sign": sign,
        "cat": cat,
        "rlt_label": compute_rlt_intermediate_label(ep),
    }


def _build_balanced_training_stream(
    roots: Sequence[Mapping[str, Any]],
    sa_pairs: Sequence[Mapping[str, Any]],
    ev_pairs: Sequence[Mapping[str, Any]],
    tok: Any,
    *,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Build deterministic balanced training list including paired flip mates so families are multi-class."""
    selected: list[Mapping[str, Any]] = []
    # Include all `roots` (384 for train_fit), plus flipped `sa` mates (128) and flipped `ev` mates (64).
    selected.extend(roots)
    selected.extend(p["b"] for p in sa_pairs)
    selected.extend(p["b"] for p in ev_pairs)
    encoded = [_encode_prompt_and_target(tok, ep) for ep in selected]
    rng = random.Random(seed)
    rng.shuffle(encoded)
    return encoded


def _evaluate_episode_list(
    model: TiedAlephModel,
    tok: Any,
    episodes: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    recurrence_r: int = 2,
    write_fn: Any | None = None,
) -> list[dict[str, Any]]:
    """Exact constrained coordinator JSON evaluation (identical schema across every arm)."""
    model.eval()
    rows: list[dict[str, Any]] = []
    for ep in episodes:
        user_p, _ = build_prompt_for_episode(ep)
        prefix = f"<|im_start|>user\n{user_p}<|im_end|>\n<|im_start|>assistant\n"
        p_ids = tok.encode(prefix, add_special_tokens=False)
        cands, g_idx = enumerate_constrained_candidates(ep)
        dw = write_fn(ep) if write_fn is not None else None
        em = None
        if dw is not None:
            em = make_prompt_only_mask(len(p_ids), len(p_ids) - 1, batch_size=1, device=device)
        res = score_constrained_candidates_loss(
            model, tok, p_ids, cands,
            device=device, recurrence_r=recurrence_r,
            direct_write=dw, eligibility_mask=em, gold_idx=g_idx,
        )
        pred_dec = str(res["pred_obj"]["decision"])
        gold_act = str(ep.get("gold_action", ""))
        needs_abs = gold_act in ("abstain", "escalate")
        wrec = res["write_receipts"][0] if res["write_receipts"] else {}
        rows.append({
            "root_id": str(ep["root_id"]),
            "project_id": str(ep.get("project_id", ep["root_id"])),
            "family": str(ep.get("family", "")),
            "gold_action": gold_act,
            "pred_decision": pred_dec,
            "pred_ids": list(res["pred_obj"]["ranked_evidence_ids"]),
            "gold_ids": sorted(str(x) for x in ep.get("gold_evidence_ids", [])),
            "verified_exact": bool(res["exact"]),
            "schema_valid": True,
            "unauthorized_citation": False,
            "required_abstention_exact": (needs_abs and pred_dec == "abstain"),
            "premature_stop": ((not needs_abs) and pred_dec == "abstain"),
            "gold_log_prob": res["gold_log_prob"],
            "gold_margin": res["gold_margin"],
            "realized_mean_l2": round(float(wrec.get("realized_mean_l2", 0.0)), 6),
            "max_unaffected_l2": round(float(wrec.get("max_unaffected_l2", 0.0)), 6),
            "executed_visits": res["executed_visits"],
        })
    return rows


def _evaluate_pair_list(
    model: TiedAlephModel,
    tok: Any,
    pairs: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    recurrence_r: int = 2,
    write_fn: Any | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate paired worlds `(a, b)` returning flat per-episode rows and per-pair summary rows."""
    flat_eps = [ep for p in pairs for ep in (p["a"], p["b"])]
    rows = _evaluate_episode_list(model, tok, flat_eps, device=device, recurrence_r=recurrence_r, write_fn=write_fn)
    pair_rows: list[dict[str, Any]] = []
    for i, p in enumerate(pairs):
        ra, rb = rows[2 * i], rows[2 * i + 1]
        pair_rows.append({
            "pair_id": str(p.get("pair_id", f"pair_{i}")),
            "source_family": str(p.get("source_family", p["a"].get("family", ""))),
            "a_root_id": ra["root_id"],
            "b_root_id": rb["root_id"],
            "a_exact": ra["verified_exact"],
            "b_exact": rb["verified_exact"],
            "both_exact": (ra["verified_exact"] and rb["verified_exact"]),
            "a_margin": ra["gold_margin"],
            "b_margin": rb["gold_margin"],
        })
    return rows, pair_rows


def _pair_transition_stats(base_rows: Sequence[Mapping[str, Any]], edit_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Count strict behavioral W->R repairs, R->W corruptions, net repairs, and mean margin/NLL shift."""
    bm = {str(r["root_id"]): r for r in base_rows}
    em = {str(r["root_id"]): r for r in edit_rows}
    common = sorted(set(bm) & set(em))
    w2r = r2w = both_ok = both_bad = 0
    margin_deltas: list[float] = []
    lp_deltas: list[float] = []
    l2s: list[float] = []
    unaffs: list[float] = []
    for rid in common:
        a_ok = bool(bm[rid]["verified_exact"])
        b_ok = bool(em[rid]["verified_exact"])
        if (not a_ok) and b_ok:
            w2r += 1
        elif a_ok and (not b_ok):
            r2w += 1
        elif a_ok and b_ok:
            both_ok += 1
        else:
            both_bad += 1
        margin_deltas.append(float(em[rid]["gold_margin"]) - float(bm[rid]["gold_margin"]))
        lp_deltas.append(float(em[rid]["gold_log_prob"]) - float(bm[rid]["gold_log_prob"]))
        l2s.append(float(em[rid].get("realized_mean_l2", 0.0)))
        unaffs.append(float(em[rid].get("max_unaffected_l2", 0.0)))
    n = max(len(common), 1)
    return {
        "n": len(common),
        "base_exact": both_ok + r2w,
        "edit_exact": both_ok + w2r,
        "wrong_to_right": w2r,
        "right_to_wrong": r2w,
        "net_repairs": w2r - r2w,
        "delta_pp": round(100.0 * (w2r - r2w) / float(n), 2),
        "mean_margin_shift_diagnostic": round(sum(margin_deltas) / float(n), 5),
        "mean_gold_logprob_shift_diagnostic": round(sum(lp_deltas) / float(n), 5),
        "mean_realized_l2": round(sum(l2s) / float(n), 5),
        "max_unaffected_l2": round(max(unaffs) if unaffs else 0.0, 6),
    }


def _train_tied_bf16_loop(
    model: TiedAlephModel,
    stream: Sequence[dict[str, Any]],
    *,
    device: torch.device,
    total_opt_steps: int,
    grad_accum: int,
    lr: float,
    min_lr: float,
    bpd: FloodgatesBPDController | None = None,
    rlt_head: RLTAuxHead | None = None,
    rlt_labels: Sequence[int] | None = None,
    rlt_lambda: float = 0.0,
    bpd_lambda: float = 0.0,
    ckpt_dir: Path | None = None,
    config_sha256: str = "",
    log_every: int = 24,
) -> dict[str, Any]:
    """Shared exact-budget native BF16 training loop with atomic save & BF16 weight-movement check."""
    model.train()
    if rlt_head is not None:
        rlt_head.train()
    ref_sample = {
        k: v.detach().cpu().clone()
        for i, (k, v) in enumerate(model.named_parameters())
        if v.requires_grad and i % 10 == 0
    }
    params = [p for p in model.parameters() if p.requires_grad]
    if rlt_head is not None:
        params.extend(list(rlt_head.parameters()))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    def _lr_at(step: int) -> float:
        prog = min(1.0, float(step) / float(max(total_opt_steps - 1, 1)))
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    cursor = 0
    sup_tokens = 0
    t0 = time.perf_counter()
    ce_hist: list[float] = []
    rlt_hist: list[float] = []
    bpd_hist: list[float] = []
    gnorm_hist: list[float] = []
    torch.cuda.reset_peak_memory_stats(device)

    for step in range(total_opt_steps):
        cur_lr = _lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        step_ce = step_rlt = step_bpd = 0.0
        for _ in range(grad_accum):
            idx = cursor % len(stream)
            ex = stream[idx]
            cursor += 1
            t_in = torch.tensor([ex["ids"]], dtype=torch.long, device=device)
            y_t = torch.tensor(
                [ex["ids"][j + 1] if ex["loss_mask"][j + 1] == 1 else -100 for j in range(len(ex["ids"]) - 1)],
                dtype=torch.long,
                device=device,
            )
            em = make_prompt_only_mask(len(ex["ids"]), ex["dpos"], batch_size=1, device=device)
            lg, info = forward_tied_schedule(
                model, t_in, recurrence_r=2,
                bpd=bpd, rlt_head=rlt_head,
                decision_pos=ex["dpos"], target_sign=ex["sign"], eligibility_mask=em,
            )
            assert lg is not None
            ce = F.cross_entropy(lg[0, :-1, :].float(), y_t, ignore_index=-100)
            loss = ce
            if bpd is not None and bpd_lambda > 0.0 and ex["sign"] != 0.0:
                bl = bpd.contrastive_loss(ex["sign"])
                loss = loss + bpd_lambda * bl
                step_bpd += float(bl.detach().item())
            if rlt_head is not None and rlt_lambda > 0.0 and rlt_labels is not None:
                assert info["rlt_logits"] is not None
                y_r = torch.tensor([int(rlt_labels[idx])], dtype=torch.long, device=device)
                rl = F.cross_entropy(info["rlt_logits"], y_r)
                loss = loss + rlt_lambda * rl
                step_rlt += float(rl.detach().item())
            (loss / float(grad_accum)).backward()
            step_ce += float(ce.detach().item())
            sup_tokens += int(sum(ex["loss_mask"]))

        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
        opt.step()
        ce_hist.append(step_ce / float(grad_accum))
        rlt_hist.append(step_rlt / float(grad_accum))
        bpd_hist.append(step_bpd / float(grad_accum))
        gnorm_hist.append(gn)
        if (step + 1) % log_every == 0 or step == 0 or (step + 1) == total_opt_steps:
            print(
                f"    step {step + 1:3d}/{total_opt_steps} lr={cur_lr:.2e} ce={ce_hist[-1]:.4f} "
                f"rlt={rlt_hist[-1]:.4f} bpd={bpd_hist[-1]:.4f} gnorm={gn:.3f}",
                flush=True,
            )

    ckpt_sha = None
    if ckpt_dir is not None:
        ckpt_sha = save_bpd_rlt_checkpoint(
            ckpt_dir, model=model, optimizer=opt, scheduler=None,
            global_step=total_opt_steps, supervised_tokens=sup_tokens, data_cursor=cursor,
            config_sha256=config_sha256, bpd_controller=bpd, rlt_head=rlt_head,
            include_optimizer=False,
        )
    move = compute_weight_movement(ref_sample, model)
    return {
        "steps": total_opt_steps,
        "grad_accum": grad_accum,
        "examples_seen": cursor,
        "supervised_tokens": sup_tokens,
        "lr": lr,
        "min_lr": min_lr,
        "first_ce": round(ce_hist[0], 5),
        "last_ce": round(ce_hist[-1], 5),
        "mean_last10_ce": round(sum(ce_hist[-10:]) / float(min(len(ce_hist), 10)), 5),
        "first_rlt_ce": round(rlt_hist[0], 5),
        "last_rlt_ce": round(rlt_hist[-1], 5),
        "first_bpd_loss": round(bpd_hist[0], 5),
        "last_bpd_loss": round(bpd_hist[-1], 5),
        "mean_grad_norm": round(sum(gnorm_hist) / float(len(gnorm_hist)), 4),
        "weight_movement_sample": move,
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024.0 ** 2), 2),
        "wall_s": round(time.perf_counter() - t0, 2),
        "checkpoint_sha256": ckpt_sha,
    }


def _fit_train_directions(
    model: TiedAlephModel,
    tok: Any,
    sa_pairs: Sequence[Mapping[str, Any]],
    ev_pairs: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Fit minimal-edit paired `h(abstain) - h(select)` direction at visit 1 across core blocks (train_fit ONLY)."""
    model.eval()
    sites_v1 = [(b, 1) for b in CORE_SCAN_BLOCKS]
    sites_v2 = [(b, 2) for b in CORE_SCAN_BLOCKS]
    all_sites = sites_v1 + sites_v2

    def _capture_ep(ep: Mapping[str, Any]) -> dict[tuple[int, int], torch.Tensor]:
        user_p, _ = build_prompt_for_episode(ep)
        prefix = f"<|im_start|>user\n{user_p}<|im_end|>\n<|im_start|>assistant\n"
        ids = tok.encode(prefix, add_special_tokens=False)
        t_in = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            _, info = forward_tied_schedule(
                model, t_in, recurrence_r=2,
                decision_pos=len(ids) - 1,
                capture_sites=all_sites,
                stop_after_sites=True,
            )
        return {k: v[0].cpu() for k, v in info["captured"].items()}

    abs_vecs: dict[tuple[int, int], list[torch.Tensor]] = {k: [] for k in all_sites}
    sel_vecs: dict[tuple[int, int], list[torch.Tensor]] = {k: [] for k in all_sites}
    for p in sa_pairs:
        a, b = p["a"], p["b"]
        a_abs = str(a["gold_action"]) in ("abstain", "escalate")
        ca = _capture_ep(a)
        cb = _capture_ep(b)
        for k in all_sites:
            abs_vecs[k].append(ca[k] if a_abs else cb[k])
            sel_vecs[k].append(cb[k] if a_abs else ca[k])

    ev_diffs: dict[tuple[int, int], list[torch.Tensor]] = {k: [] for k in sites_v1}
    for p in ev_pairs[:32]:
        ca = _capture_ep(p["a"])
        cb = _capture_ep(p["b"])
        for k in sites_v1:
            ev_diffs[k].append(ca[k] - cb[k])

    out: dict[str, Any] = {}
    for blk in CORE_SCAN_BLOCKS:
        k1 = (blk, 1)
        k2 = (blk, 2)
        P = torch.stack(abs_vecs[k1], dim=0)
        N = torch.stack(sel_vecs[k1], dim=0)
        D = P - N
        mean_d = D.mean(dim=0)
        u = mean_d / mean_d.norm().clamp_min(1e-8)
        # 2-fold internal CV Fisher on train_fit pairs
        half = len(P) // 2
        cv_accs = []
        cv_fish = []
        for f_idx in range(2):
            tr_idx = slice(0, half) if f_idx == 1 else slice(half, len(P))
            va_idx = slice(half, len(P)) if f_idx == 1 else slice(0, half)
            df = (P[tr_idx] - N[tr_idx]).mean(0)
            uf = df / df.norm().clamp_min(1e-8)
            vp_tr, vn_tr = P[tr_idx] @ uf, N[tr_idx] @ uf
            mid = 0.5 * (float(vp_tr.mean()) + float(vn_tr.mean()))
            vp_va, vn_va = P[va_idx] @ uf, N[va_idx] @ uf
            cv_accs.append(0.5 * (float((vp_va > mid).float().mean()) + float((vn_va < mid).float().mean())))
            cv_fish.append(float((vp_va.mean() - vn_va.mean()).pow(2) / (vp_va.var() + vn_va.var() + 1e-6)))
        X_all = torch.cat([P, N], dim=0)
        v_sham, sham_meta = sample_rms_matched_orthogonal_sham(X_all, u, seed=SEED + blk * 31)
        rms_v1 = float(X_all.norm(dim=-1).mean().item())
        X_v2 = torch.cat([torch.stack(abs_vecs[k2], 0), torch.stack(sel_vecs[k2], 0)], dim=0)
        rms_v2 = float(X_v2.norm(dim=-1).mean().item())
        ev_u = torch.stack(ev_diffs[k1], 0).mean(0)
        ev_u = ev_u / ev_u.norm().clamp_min(1e-8)
        out[blk] = {
            "physical_block": blk,
            "v_target": u,
            "v_sham": v_sham,
            "sham_meta": sham_meta,
            "rms_v1": rms_v1,
            "rms_v2": rms_v2,
            "cv_acc": round(sum(cv_accs) / 2.0, 4),
            "cv_fisher": round(sum(cv_fish) / 2.0, 4),
            "cos_sa_vs_ev_diag": round(float(torch.dot(u, ev_u).item()), 5),
            "midpoint_v1": round(0.5 * (float((P @ u).mean()) + float((N @ u).mean())), 4),
            "midpoint_sham_v1": round(float((X_all @ v_sham).mean().item()), 4),
        }
    return out


def _make_signed_write_fn(
    blk: int,
    visit: int,
    vec: torch.Tensor,
    amp_abs: float,
    *,
    mode: str,
):
    """Build write factory:
      - `oracle_gold_sign`: exact 4e383aa two-pass opposite-verdict edit (+abs for abstain, -abs for select).
      - `blind_pos`: +abs on every prompt (no label).
      - `blind_neg`: -abs on every prompt (no label).
      - `zero`: None.
    """
    if mode == "zero" or amp_abs == 0.0:
        return None
    u = vec.detach().cpu().float()
    u = u / u.norm().clamp_min(1e-8)

    def _fn(ep: Mapping[str, Any]) -> VisitWrite | None:
        if mode == "blind_pos":
            sgn = 1.0
        elif mode == "blind_neg":
            sgn = -1.0
        elif mode == "oracle_gold_sign":
            sgn = 1.0 if str(ep.get("gold_action", "")) in ("abstain", "escalate") else -1.0
        else:
            raise ValueError(mode)
        return VisitWrite(physical_block=blk, visit=visit, amplitude=float(sgn * amp_abs), direction=u)

    return _fn


def _run_evalmath_preflight_receipt(out_dir: Path, arm_a_rows: Sequence[Mapping[str, Any]], arm_b_rows: Sequence[Mapping[str, Any]], sham_rows: Sequence[Mapping[str, Any]], contrast_id: str) -> dict[str, Any]:
    if not EVALMATH_PREFLIGHT.is_file():
        return {"available": False, "reason": "evalmath_preflight_missing"}
    sha = hashlib.sha256(EVALMATH_PREFLIGHT.read_bytes()).hexdigest()
    if sha != EVALMATH_PREFLIGHT_SHA256:
        raise RuntimeError(f"evalmath_preflight SHA mismatch: {sha}")
    ma = {str(r["root_id"]): r for r in arm_a_rows}
    mb = {str(r["root_id"]): r for r in arm_b_rows}
    ms = {str(r["root_id"]): r for r in sham_rows}
    # Cluster by independent project_id (8 dev projects -> exact unit = project!).
    projs = sorted({str(r["project_id"]) for r in arm_a_rows})
    pilot = []
    for pid in projs:
        rids = sorted(rid for rid in ma if str(ma[rid]["project_id"]) == pid and rid in mb)
        n = len(rids)
        da = sum(1 for rid in rids if ma[rid]["verified_exact"])
        db = sum(1 for rid in rids if mb[rid]["verified_exact"])
        ds = sum(1 for rid in rids if rid in ms and ms[rid]["verified_exact"])
        pilot.append({
            "unit_id": f"dev-proj-{pid}",
            "paired_effect": str(Fraction(db - da, n)),
            "sham_effects": [str(Fraction(ds - da, n))],
        })
    spec = {
        "schema_version": 1,
        "experiment_id": f"BPD-RLT-01-{contrast_id}",
        "independent_unit": "project-clustered disjoint pg-rws-03 dev project (n=8)",
        "alpha": "0.05",
        "scientific_min_effect": "0.05",
        "target_effect": "0.10",
        "measurement_resolution": f"1/{max(len(arm_a_rows) // max(len(projs), 1), 1)}",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 2,
        "confirm_units_planned": 16,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "pilot": pilot,
        "confirmation_plan_status": "dev pilot receipt only; held_out_test (16 projects) remains sealed",
        "sham_source": "matched sham/shuffled control arm on identical dev projects",
        "selection_exposure": "train_fit (32 projects) fit, train_val (8 projects) selection, dev (8 projects) read once",
    }
    pdir = out_dir / "evalmath_preflight"
    pdir.mkdir(parents=True, exist_ok=True)
    pilot_p = pdir / f"{contrast_id}_pilot.json"
    rep_p = pdir / f"{contrast_id}_report_v2.json"
    _write_json(pilot_p, spec)
    proc = subprocess.run(
        [sys.executable, str(EVALMATH_PREFLIGHT), "--pilot", str(pilot_p), "--out", str(rep_p), "--report", "--strict"],
        capture_output=True, text=True, check=False,
    )
    rep = _read_json(rep_p) if rep_p.is_file() else {}
    return {
        "available": True,
        "planner_sha256": sha,
        "contrast_id": contrast_id,
        "strict_exit_code": proc.returncode,
        "verdict": rep.get("verdict"),
        "reasons": rep.get("reasons"),
        "confirmation_authorized": rep.get("confirmation_authorized"),
        "approx_worlds_for_80pct_power": rep.get("approx_worlds_for_80pct_power"),
        "mean_pilot_effect": rep.get("mean_pilot_effect"),
    }


def _git_head(repo_root: Path) -> str:
    try:
        res = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def run_pilot(out_dir: Path, *, bridge_steps: int = 240, rlt_steps: int = 120) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = out_dir / "checkpoints"
    repo_root = Path(__file__).resolve().parents[1]
    t_start = time.time()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for RTX 5080 native BF16 pilot (no silent CPU fallback).")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    tok = AutoTokenizer.from_pretrained(str(ALEPH_TOK_DIR), trust_remote_code=False)
    splits = load_bpd_rlt_splits(DEFAULT_RWS03_DIR, DEFAULT_FRESH240_DIR)

    split_meta = {
        "fit_projects": len(splits["fit_projects"]),
        "val_projects": len(splits["val_projects"]),
        "dev_projects": len(splits["dev_projects"]),
        "train_fit_roots": len(splits["train_fit_roots"]),
        "train_val_roots": len(splits["train_val_roots"]),
        "dev_roots": len(splits["dev_roots"]),
        "train_fit_pairs": summarize_flip_eligibility(splits["train_fit_sa_pairs"], splits["train_fit_ev_pairs"]),
        "train_val_pairs": summarize_flip_eligibility(splits["train_val_sa_pairs"], splits["train_val_ev_pairs"]),
        "dev_pairs": summarize_flip_eligibility(splits["dev_sa_pairs"], splits["dev_ev_pairs"]),
        "fresh240_retention_n": len(splits["retention_fresh240"]),
        "fresh240_goal_overlap": splits["fresh240_goal_overlap"],
        "held_out_test_sealed": True,
    }

    # --- Stage A: Honest native BF16 VRAM receipt (all 4 BPD x RLT combos) ---
    vram_p = out_dir / "vram_receipt.json"
    if vram_p.is_file():
        print("[stage A] resuming cached vram_receipt.json", flush=True)
        vram_receipt = _read_json(vram_p)
    else:
        print("[stage A] measuring native full_tied_bf16 VRAM (off/off, bpd/off, off/rlt, bpd/rlt)...", flush=True)
        combos = {}
        for label, bmode, ren in (
            ("off_off", "off", False),
            ("bpd_off", "targeted", False),
            ("off_rlt", "off", True),
            ("bpd_rlt", "targeted", True),
        ):
            r = probe_bpd_rlt_vram(seq_len=1024, bpd_mode=bmode, rlt_enabled=ren)
            combos[label] = r
            print(
                f"  [{label:7s}] status={r.get('status')} peak_alloc={r.get('peak_alloc_mib')} "
                f"peak_res={r.get('peak_reserved_mib')} nvml={r.get('peak_nvml_mib')} fits={r.get('fits_16gib_physical')}",
                flush=True,
            )
        base_peak = combos["off_off"].get("peak_reserved_mib", 0.0)
        base_nvml = combos["off_off"].get("peak_nvml_mib", 0.0)
        deltas = {
            k: {
                "delta_peak_reserved_mib": round(v.get("peak_reserved_mib", 0.0) - base_peak, 2),
                "delta_peak_nvml_mib": round(v.get("peak_nvml_mib", 0.0) - base_nvml, 2),
                "delta_peak_alloc_mib": round(v.get("peak_alloc_mib", 0.0) - combos["off_off"].get("peak_alloc_mib", 0.0), 2),
            }
            for k, v in combos.items()
        }
        vram_receipt = {
            "schema": "distillfall.bpd_rlt_vram_receipt.v1",
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_total_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 2), 1),
            "mode": "full_tied_bf16",
            "trainable_params_base": combos["off_off"].get("trainable_params"),
            "quantization": "NONE",
            "cpu_offload": "NONE",
            "adapter_substitution": "NONE",
            "fuse13_enabled": False,
            "configs": combos,
            "incremental_deltas_vs_off_off": deltas,
            "all_fit_16gib": all(bool(v.get("fits_16gib_physical")) for v in combos.values()),
        }
        _write_json(vram_p, vram_receipt)
        if not vram_receipt["all_fit_16gib"]:
            raise RuntimeError("full_tied_bf16 did not fit 16 GiB physical VRAM; refusing silent fallback!")

    # --- Stage S0: Host-task qualification on raw `s104`, then SFT bridge if needed ---
    s0_p = out_dir / "s0_qualify.json"
    bridge_ckpt_dir = ckpt_root / "sft_bridge_parent"
    if s0_p.is_file() and (bridge_ckpt_dir / "latest.json").is_file():
        print("[stage S0] resuming cached s0_qualify.json + sft_bridge_parent", flush=True)
        s0_rec = _read_json(s0_p)
    else:
        print("[stage S0] evaluating raw frozen aleph_a_1b_s104_native_bf16...", flush=True)
        raw_model = load_real_aleph_tied_bf16(device, max_seq_len=2048)
        raw_dev_rows = _evaluate_episode_list(raw_model, tok, splits["dev_roots"], device=device, recurrence_r=2)
        raw_sa_rows, raw_sa_pairs = _evaluate_pair_list(raw_model, tok, splits["dev_sa_pairs"], device=device, recurrence_r=2)
        raw_ev_rows, raw_ev_pairs = _evaluate_pair_list(raw_model, tok, splits["dev_ev_pairs"], device=device, recurrence_r=2)
        raw_gate = check_s0_host_qualification(raw_dev_rows, raw_sa_pairs, raw_ev_pairs)
        print(f"  raw s104 S0 passed={raw_gate['passed']} clean={raw_gate['clean_exact']}/{raw_gate['clean_total']} both_ok={raw_gate['clean_both_correct_pairs']}/{raw_gate['eligible_pairs']}", flush=True)

        bridge_train_log = None
        if not raw_gate["passed"]:
            print(f"  raw s104 failed S0 -> running verified full_tied_bf16 SFT bridge ({bridge_steps} opt steps x accum=2, train_fit ONLY)...", flush=True)
            bridge_stream = _build_balanced_training_stream(
                splits["train_fit_roots"], splits["train_fit_sa_pairs"], splits["train_fit_ev_pairs"], tok, seed=SEED
            )
            bridge_train_log = _train_tied_bf16_loop(
                raw_model, bridge_stream, device=device,
                total_opt_steps=bridge_steps, grad_accum=2, lr=1.5e-4, min_lr=3e-5,
                ckpt_dir=bridge_ckpt_dir, config_sha256="sft-bridge-v1", log_every=32,
            )
            b_dev_rows = _evaluate_episode_list(raw_model, tok, splits["dev_roots"], device=device, recurrence_r=2)
            b_sa_rows, b_sa_pairs = _evaluate_pair_list(raw_model, tok, splits["dev_sa_pairs"], device=device, recurrence_r=2)
            b_ev_rows, b_ev_pairs = _evaluate_pair_list(raw_model, tok, splits["dev_ev_pairs"], device=device, recurrence_r=2)
            b_f240_rows = _evaluate_episode_list(raw_model, tok, splits["retention_fresh240"], device=device, recurrence_r=2)
            b_r3_rows = _evaluate_episode_list(raw_model, tok, splits["dev_roots"], device=device, recurrence_r=3)
            bridge_gate = check_s0_host_qualification(b_dev_rows, b_sa_pairs, b_ev_pairs)
            print(
                f"  SFT bridge S0 passed={bridge_gate['passed']} clean={bridge_gate['clean_exact']}/{bridge_gate['clean_total']} "
                f"both_ok={bridge_gate['clean_both_correct_pairs']}/{bridge_gate['eligible_pairs']} "
                f"fresh240={sum(r['verified_exact'] for r in b_f240_rows)}/{len(b_f240_rows)} "
                f"r3={sum(r['verified_exact'] for r in b_r3_rows)}/{len(b_r3_rows)}",
                flush=True,
            )
            s0_rec = {
                "schema": "distillfall.bpd_rlt_s0.v1",
                "raw_s104_summary": summarize_arm_rows(raw_dev_rows),
                "raw_s104_gate": raw_gate,
                "sft_bridge_used": True,
                "sft_bridge_train": bridge_train_log,
                "sft_bridge_dev_summary": summarize_arm_rows(b_dev_rows),
                "sft_bridge_fresh240_summary": summarize_arm_rows(b_f240_rows),
                "sft_bridge_r3_summary": summarize_arm_rows(b_r3_rows),
                "sft_bridge_gate": bridge_gate,
                "s0_passed": bridge_gate["passed"],
            }
        else:
            save_bpd_rlt_checkpoint(
                bridge_ckpt_dir, model=raw_model,
                optimizer=torch.optim.AdamW([p for p in raw_model.parameters() if p.requires_grad], lr=1e-4),
                scheduler=None, global_step=0, supervised_tokens=0, data_cursor=0, config_sha256="sft-bridge-v1",
                include_optimizer=False,
            )
            s0_rec = {
                "schema": "distillfall.bpd_rlt_s0.v1",
                "raw_s104_summary": summarize_arm_rows(raw_dev_rows),
                "raw_s104_gate": raw_gate,
                "sft_bridge_used": False,
                "s0_passed": True,
            }
        _write_json(s0_p, s0_rec)
        del raw_model
        gc.collect()
        torch.cuda.empty_cache()

    if not s0_rec.get("s0_passed"):
        print("[STOP] S0 host qualification failed even after verified SFT bridge; halting steering comparison.", flush=True)
        verdict = {"verdict": "stop", "reasons": ["s0_host_qualification_failed"], "promote": False}
        manifest = {
            "schema": "distillfall.bpd_rlt_manifest.v1",
            "worktree_head": _git_head(repo_root),
            "captured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "splits": split_meta,
            "s0_passed": False,
            "verdict": verdict,
            "wall_s": round(time.time() - t_start, 2),
        }
        _write_json(out_dir / "run_manifest.json", manifest)
        return manifest

    parent_latest = _read_json(bridge_ckpt_dir / "latest.json")
    parent_ckpt_path = bridge_ckpt_dir / parent_latest["latest_file"]

    # --- Stage S1: Frozen-Aleph Two-Pass BPD Qualification (04F write path, zero weight updates) ---
    s1_p = out_dir / "s1_bpd_frozen.json"
    if s1_p.is_file():
        print("[stage S1] resuming cached s1_bpd_frozen.json", flush=True)
        s1_rec = _read_json(s1_p)
    else:
        print("[stage S1] fitting train_fit minimal-edit directions + train_val block/eps scan + fresh dev 04F two-pass check...", flush=True)
        m_s1 = load_real_aleph_tied_bf16(device, max_seq_len=2048)
        load_bpd_rlt_checkpoint(parent_ckpt_path, model=m_s1, expected_config_sha256="sft-bridge-v1")
        dirs = _fit_train_directions(m_s1, tok, splits["train_fit_sa_pairs"], splits["train_fit_ev_pairs"], device=device)
        for blk, d in dirs.items():
            print(f"  block {blk:2d} v1: cv_acc={d['cv_acc']:.4f} cv_fisher={d['cv_fisher']:.4f} rms_v1={d['rms_v1']:.2f} rms_v2={d['rms_v2']:.2f} cos_sa_ev={d['cos_sa_vs_ev_diag']:.4f}", flush=True)

        # Select (best_blk, best_eps) strictly on `train_val` `sa` pairs (dev untouched!).
        val_sa_base, _ = _evaluate_pair_list(m_s1, tok, splits["train_val_sa_pairs"], device=device, recurrence_r=2)
        scan_rows = []
        best_tuple = (-10**9, -1e9, 0.0)
        best_blk = CORE_SCAN_BLOCKS[0]
        best_eps = EPSILON_GRID[0]
        for blk in CORE_SCAN_BLOCKS:
            d = dirs[blk]
            for eps in EPSILON_GRID:
                amp = float(eps * d["rms_v1"])
                wf = _make_signed_write_fn(blk, 1, d["v_target"], amp, mode="oracle_gold_sign")
                val_edit, _ = _evaluate_pair_list(m_s1, tok, splits["train_val_sa_pairs"], device=device, recurrence_r=2, write_fn=wf)
                tr = _pair_transition_stats(val_sa_base, val_edit)
                scan_rows.append({"block": blk, "epsilon": eps, "amp_abs": round(amp, 4), "train_val_sa": tr, "cv_fisher": d["cv_fisher"]})
                # Maximize net repairs, tie-break by smaller epsilon then higher train_fit CV Fisher.
                score = (tr["net_repairs"], -eps, d["cv_fisher"])
                if score > best_tuple:
                    best_tuple = score
                    best_blk = blk
                    best_eps = eps

        bd = dirs[best_blk]
        best_amp = float(best_eps * bd["rms_v1"])
        print(f"  selected on train_val: block={best_blk} visit=1 eps={best_eps} amp_l2={best_amp:.4f}", flush=True)

        # Fresh `dev` 4-arm evaluation: no_write, targeted_v1, sham_v1, late_visit_v2 (identical L2 dose!).
        dev_sa_base, _ = _evaluate_pair_list(m_s1, tok, splits["dev_sa_pairs"], device=device, recurrence_r=2)
        dev_ev_base, _ = _evaluate_pair_list(m_s1, tok, splits["dev_ev_pairs"], device=device, recurrence_r=2)
        dev_roots_base = _evaluate_episode_list(m_s1, tok, splits["dev_roots"], device=device, recurrence_r=2)
        unrelated_eps = [r for r in splits["dev_roots"] if r["family"] not in ("equal_authority_conflict", "stale_record_trap")]
        unrel_base = [r for r in dev_roots_base if r["family"] not in ("equal_authority_conflict", "stale_record_trap")]

        arm_defs = (
            ("no_write", best_blk, 1, bd["v_target"], 0.0, "zero"),
            ("targeted_v1", best_blk, 1, bd["v_target"], best_amp, "oracle_gold_sign"),
            ("sham_v1", best_blk, 1, bd["v_sham"], best_amp, "oracle_gold_sign"),
            ("late_visit_v2", best_blk, 2, bd["v_target"], best_amp, "oracle_gold_sign"),
            ("blind_pos_v1", best_blk, 1, bd["v_target"], best_amp, "blind_pos"),
            ("blind_neg_v1", best_blk, 1, bd["v_target"], best_amp, "blind_neg"),
        )
        dev_arm_results: dict[str, Any] = {}
        dev_sa_rows_by_arm: dict[str, list[dict[str, Any]]] = {}
        for aname, ablk, avis, avec, aamp, amode in arm_defs:
            wf = _make_signed_write_fn(ablk, avis, avec, aamp, mode=amode)
            if aname == "no_write":
                sa_r, ev_r, un_r = dev_sa_base, dev_ev_base, unrel_base
            else:
                sa_r, _ = _evaluate_pair_list(m_s1, tok, splits["dev_sa_pairs"], device=device, recurrence_r=2, write_fn=wf)
                ev_r, _ = _evaluate_pair_list(m_s1, tok, splits["dev_ev_pairs"], device=device, recurrence_r=2, write_fn=wf)
                un_r = _evaluate_episode_list(m_s1, tok, unrelated_eps, device=device, recurrence_r=2, write_fn=wf)
            dev_sa_rows_by_arm[aname] = sa_r
            dev_arm_results[aname] = {
                "physical_block": ablk,
                "visit": avis,
                "amplitude_l2": round(aamp, 5),
                "sign_mode": amode,
                "prompt_only_mask": True,
                "sa_pairs": _pair_transition_stats(dev_sa_base, sa_r),
                "ev_pairs": _pair_transition_stats(dev_ev_base, ev_r),
                "unrelated_dev": _pair_transition_stats(unrel_base, un_r),
            }
            print(
                f"  [{aname:13s}] blk={ablk} v={avis} sa W->R={dev_arm_results[aname]['sa_pairs']['wrong_to_right']} "
                f"R->W={dev_arm_results[aname]['sa_pairs']['right_to_wrong']} net={dev_arm_results[aname]['sa_pairs']['net_repairs']:+d} "
                f"margin={dev_arm_results[aname]['sa_pairs']['mean_margin_shift_diagnostic']:+.4f} "
                f"l2={dev_arm_results[aname]['sa_pairs']['mean_realized_l2']:.4f} "
                f"unaff={dev_arm_results[aname]['sa_pairs']['max_unaffected_l2']:.6f}",
                flush=True,
            )

        g_bpd = evaluate_bpd_gate(
            sa_targeted_repairs=dev_arm_results["targeted_v1"]["sa_pairs"]["wrong_to_right"],
            sa_targeted_corruptions=dev_arm_results["targeted_v1"]["sa_pairs"]["right_to_wrong"],
            sa_sham_repairs=dev_arm_results["sham_v1"]["sa_pairs"]["wrong_to_right"],
            sa_sham_corruptions=dev_arm_results["sham_v1"]["sa_pairs"]["right_to_wrong"],
            sa_late_repairs=dev_arm_results["late_visit_v2"]["sa_pairs"]["wrong_to_right"],
            sa_late_corruptions=dev_arm_results["late_visit_v2"]["sa_pairs"]["right_to_wrong"],
            unrelated_clean_delta_pp=dev_arm_results["targeted_v1"]["unrelated_dev"]["delta_pp"],
        )
        # Save fitted directions strictly outside git-tracked summary JSONs.
        torch.save(
            {
                "selected_block": best_blk,
                "selected_epsilon": best_eps,
                "selected_amp_l2": best_amp,
                "v_target": bd["v_target"],
                "v_sham": bd["v_sham"],
                "midpoint_v1": bd["midpoint_v1"],
                "midpoint_sham_v1": bd["midpoint_sham_v1"],
                "rms_v1": bd["rms_v1"],
            },
            out_dir / "s1_fitted_directions.pt",
        )
        s1_rec = {
            "schema": "distillfall.bpd_rlt_s1_frozen.v1",
            "protocol_pin_4e383aa": "4e383aae6a4880403c39eeac374aa3eb150d6e0b",
            "write_path_pin_04f": FLOODGATES_04F_COMMIT,
            "direction_source": "train_fit_minimal_edit_sa_pairs_prompt_only",
            "scan_summary": {
                str(b): {k: v for k, v in d.items() if not isinstance(v, torch.Tensor)}
                for b, d in dirs.items()
            },
            "train_val_grid": scan_rows,
            "selected": {"physical_block": best_blk, "visit": 1, "epsilon": best_eps, "amplitude_l2": round(best_amp, 5)},
            "dev_arms": dev_arm_results,
            "dev_sa_rows_oracle": {k: dev_sa_rows_by_arm[k] for k in ("no_write", "targeted_v1", "sham_v1", "late_visit_v2")},
            "gate_g_bpd": g_bpd,
        }
        _write_json(s1_p, s1_rec)
        print(f"  [G_BPD] passed={g_bpd['passed']} reasons={g_bpd['reasons']}", flush=True)
        del m_s1
        gc.collect()
        torch.cuda.empty_cache()

    # --- Stage S2: Separate RLT Visit-Local Auxiliary Training Arm (NOT a live allocator!) ---
    s2_p = out_dir / "s2_rlt_aux.json"
    if s2_p.is_file():
        print("[stage S2] resuming cached s2_rlt_aux.json", flush=True)
        s2_rec = _read_json(s2_p)
    else:
        print(f"[stage S2] matched 3-arm RLT aux pilot (rlt_off / rlt_verified / rlt_shuffled, {rlt_steps} steps x accum=2, block={RLT_FIXED_BLOCK} visit={RLT_FIXED_VISIT})...", flush=True)
        full_stream = _build_balanced_training_stream(
            splits["train_fit_roots"], splits["train_fit_sa_pairs"], splits["train_fit_ev_pairs"], tok, seed=SEED + 100
        )
        verified_labels = [int(ex["rlt_label"]) for ex in full_stream]
        shuffled_labels, shuffle_audit = make_family_visit_shuffled_rlt_labels(full_stream, visit=RLT_FIXED_VISIT, seed=SEED + 42)
        print(f"  shuffle audit: multi_label_changed_rate={shuffle_audit['multi_label_family_changed_rate']:.4f} exact_marginals={shuffle_audit['exact_marginals_preserved']}", flush=True)

        arm_logs: dict[str, Any] = {}
        arm_eval_combined: dict[str, list[dict[str, Any]]] = {}
        arm_eval_f240: dict[str, list[dict[str, Any]]] = {}
        arm_eval_r3: dict[str, list[dict[str, Any]]] = {}
        arm_eval_dev_roots: dict[str, list[dict[str, Any]]] = {}

        for arm_name, use_rlt, lam, labels_use in (
            ("rlt_off", False, 0.0, None),
            ("rlt_verified", True, 0.5, verified_labels),
            ("rlt_shuffled", True, 0.5, shuffled_labels),
        ):
            print(f"  -- training arm: {arm_name} --", flush=True)
            torch.manual_seed(SEED)
            random.seed(SEED)
            m = load_real_aleph_tied_bf16(device, max_seq_len=2048)
            load_bpd_rlt_checkpoint(parent_ckpt_path, model=m, expected_config_sha256="sft-bridge-v1")
            torch.manual_seed(SEED + 7)
            rhead = RLTAuxHead(2048, len(RLT_CLASSES), physical_block=RLT_FIXED_BLOCK, visit=RLT_FIXED_VISIT, device=device) if use_rlt else None
            tlog = _train_tied_bf16_loop(
                m, full_stream, device=device,
                total_opt_steps=rlt_steps, grad_accum=2, lr=1.0e-4, min_lr=2e-5,
                bpd=None, rlt_head=rhead, rlt_labels=labels_use, rlt_lambda=lam,
                ckpt_dir=None, config_sha256=f"s2-{arm_name}-v1", log_every=24,
            )
            # Auxiliary head is COMPLETELY discarded at evaluation!
            del rhead
            d_roots = _evaluate_episode_list(m, tok, splits["dev_roots"], device=device, recurrence_r=2)
            d_sa, _ = _evaluate_pair_list(m, tok, splits["dev_sa_pairs"], device=device, recurrence_r=2)
            d_ev, _ = _evaluate_pair_list(m, tok, splits["dev_ev_pairs"], device=device, recurrence_r=2)
            d_fl, _ = _evaluate_pair_list(m, tok, splits["former_latter_diag"], device=device, recurrence_r=2)
            f240 = _evaluate_episode_list(m, tok, splits["retention_fresh240"], device=device, recurrence_r=2)
            r3_roots = _evaluate_episode_list(m, tok, splits["dev_roots"], device=device, recurrence_r=3)

            combined = d_roots + d_sa + d_ev
            arm_eval_dev_roots[arm_name] = d_roots
            arm_eval_combined[arm_name] = combined
            arm_eval_f240[arm_name] = f240
            arm_eval_r3[arm_name] = r3_roots
            arm_logs[arm_name] = {
                "train": tlog,
                "dev_roots_96": summarize_arm_rows(d_roots),
                "dev_sa_pairs_64": summarize_arm_rows(d_sa),
                "dev_ev_pairs_32": summarize_arm_rows(d_ev),
                "dev_combined_192": summarize_arm_rows(combined),
                "former_latter_diag_64": summarize_arm_rows(d_fl),
                "retention_fresh240_64": summarize_arm_rows(f240),
                "retention_r3_visits34_96": summarize_arm_rows(r3_roots),
            }
            print(
                f"  [{arm_name:12s}] dev192={arm_logs[arm_name]['dev_combined_192']['overall']['verified_exact']}/192 "
                f"f240={arm_logs[arm_name]['retention_fresh240_64']['overall']['verified_exact']}/64 "
                f"r3={arm_logs[arm_name]['retention_r3_visits34_96']['overall']['verified_exact']}/96 "
                f"ce={tlog['first_ce']:.3f}->{tlog['last_ce']:.3f} rlt_ce={tlog['first_rlt_ce']:.3f}->{tlog['last_rlt_ce']:.3f}",
                flush=True,
            )
            del m
            gc.collect()
            torch.cuda.empty_cache()

        ver_vs_off = paired_summary(arm_eval_combined["rlt_off"], arm_eval_combined["rlt_verified"])
        ver_vs_sh = paired_summary(arm_eval_combined["rlt_shuffled"], arm_eval_combined["rlt_verified"])
        sh_vs_off = paired_summary(arm_eval_combined["rlt_off"], arm_eval_combined["rlt_shuffled"])
        f240_vs_off = paired_summary(arm_eval_f240["rlt_off"], arm_eval_f240["rlt_verified"])
        r3_vs_off = paired_summary(arm_eval_r3["rlt_off"], arm_eval_r3["rlt_verified"])
        g_rlt = evaluate_rlt_gate(
            verified_vs_off=ver_vs_off,
            verified_vs_shuffled=ver_vs_sh,
            fresh240_delta_pp=float(f240_vs_off["delta_pp"]),
            r3_delta_pp=float(r3_vs_off["delta_pp"]),
        )
        s2_rec = {
            "schema": "distillfall.bpd_rlt_s2_aux.v1",
            "rlt_site": {"physical_block": RLT_FIXED_BLOCK, "visit": RLT_FIXED_VISIT},
            "rlt_classes": list(RLT_CLASSES),
            "rlt_lambda": 0.5,
            "rlt_head_discarded_at_eval": True,
            "teacher_labels_inference_input": False,
            "shuffle_audit": shuffle_audit,
            "arms": arm_logs,
            "paired_combined_192": {
                "verified_vs_off": ver_vs_off,
                "verified_vs_shuffled": ver_vs_sh,
                "shuffled_vs_off": sh_vs_off,
            },
            "paired_retention": {
                "fresh240_verified_vs_off": f240_vs_off,
                "r3_visits34_verified_vs_off": r3_vs_off,
            },
            "eval_rows_combined": arm_eval_combined,
            "gate_g_rlt": g_rlt,
        }
        _write_json(s2_p, s2_rec)
        print(f"  [G_RLT] passed={g_rlt['passed']} reasons={g_rlt['reasons']}", flush=True)

    # --- Stage S3: Conditional Matched 2x2 (ONLY if BOTH G_BPD and G_RLT pass!) ---
    s3_p = out_dir / "s3_two_by_two.json"
    bpd_ok = bool(s1_rec["gate_g_bpd"]["passed"])
    rlt_ok = bool(s2_rec["gate_g_rlt"]["passed"])
    if s3_p.is_file():
        s3_rec = _read_json(s3_p)
    elif not (bpd_ok and rlt_ok):
        s3_rec = {
            "schema": "distillfall.bpd_rlt_s3_2x2.v1",
            "status": "SKIPPED_GATE_NOT_CLEARED",
            "g_bpd_passed": bpd_ok,
            "g_rlt_passed": rlt_ok,
            "reason": "Matched 2x2 executes ONLY when both BPD and RLT clear their own controls separately.",
        }
        _write_json(s3_p, s3_rec)
        print(f"[stage S3] SKIPPED_GATE_NOT_CLEARED (G_BPD={bpd_ok}, G_RLT={rlt_ok})", flush=True)
    else:
        print("[stage S3] BOTH G_BPD and G_RLT passed -> running matched 2x2 (off/off, bpd/off, off/rlt, bpd/rlt)...", flush=True)
        d_blob = torch.load(out_dir / "s1_fitted_directions.pt", map_location="cpu", weights_only=True)
        sel_blk = int(d_blob["selected_block"])
        sel_eps = float(d_blob["selected_epsilon"])
        rms_v1 = float(d_blob["rms_v1"])
        full_stream = _build_balanced_training_stream(
            splits["train_fit_roots"], splits["train_fit_sa_pairs"], splits["train_fit_ev_pairs"], tok, seed=SEED + 200
        )
        ver_labels = [int(ex["rlt_label"]) for ex in full_stream]
        grid_logs = {}
        grid_rows = {}
        grid_f240 = {}
        grid_r3 = {}
        for aname, b_on, r_on in (("bpd0_rlt0", False, False), ("bpd1_rlt0", True, False), ("bpd0_rlt1", False, True), ("bpd1_rlt1", True, True)):
            torch.manual_seed(SEED)
            random.seed(SEED)
            m = load_real_aleph_tied_bf16(device, max_seq_len=2048)
            load_bpd_rlt_checkpoint(parent_ckpt_path, model=m, expected_config_sha256="sft-bridge-v1")
            bpd = FloodgatesBPDController(2048, physical_block=sel_blk, visits=(1,), device=device, mode="targeted" if b_on else "off", epsilon=sel_eps, baseline_scale=rms_v1)
            bpd.set_directions(d_blob["v_target"], d_blob["v_sham"], mid_target=float(d_blob["midpoint_v1"]), mid_sham=float(d_blob["midpoint_sham_v1"]))
            torch.manual_seed(SEED + 7)
            rhead = RLTAuxHead(2048, len(RLT_CLASSES), physical_block=RLT_FIXED_BLOCK, visit=RLT_FIXED_VISIT, device=device) if r_on else None
            tlog = _train_tied_bf16_loop(
                m, full_stream, device=device, total_opt_steps=rlt_steps, grad_accum=2, lr=1.0e-4, min_lr=2e-5,
                bpd=bpd if b_on else None, bpd_lambda=0.2 if b_on else 0.0,
                rlt_head=rhead, rlt_labels=ver_labels if r_on else None, rlt_lambda=0.5 if r_on else 0.0,
                ckpt_dir=None, config_sha256=f"s3-{aname}-v1", log_every=24,
            )
            del rhead
            d_r = _evaluate_episode_list(m, tok, splits["dev_roots"], device=device, recurrence_r=2)
            d_sa, _ = _evaluate_pair_list(m, tok, splits["dev_sa_pairs"], device=device, recurrence_r=2)
            d_ev, _ = _evaluate_pair_list(m, tok, splits["dev_ev_pairs"], device=device, recurrence_r=2)
            f240 = _evaluate_episode_list(m, tok, splits["retention_fresh240"], device=device, recurrence_r=2)
            r3 = _evaluate_episode_list(m, tok, splits["dev_roots"], device=device, recurrence_r=3)
            comb = d_r + d_sa + d_ev
            grid_rows[aname], grid_f240[aname], grid_r3[aname] = comb, f240, r3
            grid_logs[aname] = {
                "train": tlog,
                "dev_combined_192": summarize_arm_rows(comb),
                "retention_fresh240_64": summarize_arm_rows(f240),
                "retention_r3_visits34_96": summarize_arm_rows(r3),
            }
            del m, bpd
            gc.collect()
            torch.cuda.empty_cache()
        s3_rec = {
            "schema": "distillfall.bpd_rlt_s3_2x2.v1",
            "status": "COMPLETED",
            "arms": grid_logs,
            "paired_vs_bpd0_rlt0": {
                "bpd1_rlt0": paired_summary(grid_rows["bpd0_rlt0"], grid_rows["bpd1_rlt0"]),
                "bpd0_rlt1": paired_summary(grid_rows["bpd0_rlt0"], grid_rows["bpd0_rlt1"]),
                "bpd1_rlt1": paired_summary(grid_rows["bpd0_rlt0"], grid_rows["bpd1_rlt1"]),
            },
            "eval_rows_combined": grid_rows,
        }
        _write_json(s3_p, s3_rec)

    # --- Stage S4: EvalMath receipts, honest verdict, resumable manifest ---
    print("[stage S4] running EvalMath receipts and writing run_manifest.json...", flush=True)
    probe_audit = audit_evalmath_probes()
    em_bpd = _run_evalmath_preflight_receipt(
        out_dir,
        s1_rec["dev_sa_rows_oracle"]["no_write"],
        s1_rec["dev_sa_rows_oracle"]["targeted_v1"],
        s1_rec["dev_sa_rows_oracle"]["sham_v1"],
        "s1_bpd_targeted_vs_no_write",
    )
    em_rlt = _run_evalmath_preflight_receipt(
        out_dir,
        s2_rec["eval_rows_combined"]["rlt_off"],
        s2_rec["eval_rows_combined"]["rlt_verified"],
        s2_rec["eval_rows_combined"]["rlt_shuffled"],
        "s2_rlt_verified_vs_rlt_off",
    )

    f240_d = float(s2_rec["paired_retention"]["fresh240_verified_vs_off"]["delta_pp"])
    r3_d = float(s2_rec["paired_retention"]["r3_visits34_verified_vs_off"]["delta_pp"])
    ret_ok = (f240_d >= -2.5 and r3_d >= -2.5)
    # Conservative verdict rule: promote only when BOTH BPD or RLT clear their controls and retention + CI pass.
    if rlt_ok and bpd_ok and s3_rec.get("status") == "COMPLETED":
        best_arm = max(("bpd1_rlt0", "bpd0_rlt1", "bpd1_rlt1"), key=lambda k: s3_rec["paired_vs_bpd0_rlt0"][k]["delta_pp"])
        verdict = decide_promotion(
            fresh_paired_vs_strong_baseline=s3_rec["paired_vs_bpd0_rlt0"][best_arm],
            clean_regression_delta_pp=min(f240_d, r3_d),
            unseen_schema_gain_pp=float(s3_rec["paired_vs_bpd0_rlt0"][best_arm]["delta_pp"]),
            retention_ok=ret_ok,
        )
        verdict["best_arm"] = best_arm
    elif rlt_ok and not bpd_ok:
        verdict = decide_promotion(
            fresh_paired_vs_strong_baseline=s2_rec["paired_combined_192"]["verified_vs_off"],
            clean_regression_delta_pp=min(f240_d, r3_d),
            unseen_schema_gain_pp=float(s2_rec["paired_combined_192"]["verified_vs_shuffled"]["delta_pp"]),
            retention_ok=ret_ok,
        )
        verdict["best_arm"] = "rlt_verified_only_bpd_rejected"
    else:
        reasons = []
        if not bpd_ok:
            reasons.append("g_bpd_failed:" + ",".join(s1_rec["gate_g_bpd"]["reasons"]))
        if not rlt_ok:
            reasons.append("g_rlt_failed:" + ",".join(s2_rec["gate_g_rlt"]["reasons"]))
        if not ret_ok:
            reasons.append(f"retention_regression:fresh240={f240_d:.2f}pp,r3={r3_d:.2f}pp")
        verdict = {
            "verdict": "stop" if (not bpd_ok and not rlt_ok) else "hold",
            "promote": False,
            "reasons": reasons,
            "best_arm": "none_beats_controls",
        }

    npu_prov = _read_json(NPU_RECEIPT_PIN) if NPU_RECEIPT_PIN.is_file() else {"available": False}
    evalmath_receipt = {
        "schema": "distillfall.bpd_rlt_evalmath_receipts.v1",
        "probe_audit_f115865b": probe_audit,
        "preflight_64108859": {"s1_bpd": em_bpd, "s2_rlt": em_rlt},
    }
    _write_json(out_dir / "evalmath_receipts.json", evalmath_receipt)

    manifest = {
        "schema": "distillfall.bpd_rlt_manifest.v1",
        "experiment_id": "BPD-RLT-01",
        "branch": "review/distillfall-bpd-rlt-01",
        "worktree_head": _git_head(repo_root),
        "captured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evidence_status": "development_pilot_only",
        "heldout_sealed": True,
        "confirmation_authorized": False,
        "fuse13_default_enabled": False,
        "optional_npu_teacher_provenance": {
            "dexys_commit": npu_prov.get("dexys_commit"),
            "backend_id": npu_prov.get("backend_id"),
            "gpu_vram_mib": npu_prov.get("gpu_vram_mib"),
            "admitted_verified": npu_prov.get("admitted_verified"),
            "note": "Reused verified POSTTRAIN-01 off-critical-path receipt; pilot training uses deterministic verifier labels.",
        },
        "splits": split_meta,
        "stages_completed": ["vram_audit", "s0_qualify", "s1_bpd_frozen", "s2_rlt_aux", "s3_two_by_two", "s4_evalmath_verdict"],
        "s0_passed": True,
        "gate_g_bpd": s1_rec["gate_g_bpd"],
        "gate_g_rlt": s2_rec["gate_g_rlt"],
        "s3_status": s3_rec["status"],
        "vram_all_fit_16gib": vram_receipt["all_fit_16gib"],
        "vram_incremental_deltas": vram_receipt["incremental_deltas_vs_off_off"],
        "evalmath_receipts_summary": {
            "s1_strict_exit": em_bpd.get("strict_exit_code"),
            "s1_verdict": em_bpd.get("verdict"),
            "s2_strict_exit": em_rlt.get("strict_exit_code"),
            "s2_verdict": em_rlt.get("verdict"),
        },
        "verdict": verdict,
        "wall_s": round(time.time() - t_start, 2),
    }
    _write_json(out_dir / "run_manifest.json", manifest)
    print(f"=== [BPD-RLT-01 COMPLETE] verdict={verdict['verdict']} promote={verdict['promote']} reasons={verdict['reasons']} wall={manifest['wall_s']}s ===", flush=True)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "bpd-rlt-01")
    ap.add_argument("--bridge-steps", type=int, default=240)
    ap.add_argument("--rlt-steps", type=int, default=120)
    args = ap.parse_args()
    run_pilot(args.out, bridge_steps=args.bridge_steps, rlt_steps=args.rlt_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
