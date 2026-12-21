"""BPD-RLT-02: Scope-reversal-only paired correction vs matched RLT follow-up on full_tied_bf16 Aleph.

Strictly keeps:
  - BPD writes OFF (`bpd = None` everywhere).
  - FUSE-13 OFF (`Fuse13CastCache(enabled=False)`).
  - `pg-rws-03/held_out_test_*` SEALED/UNOPENED.
  - Exact verified `sft_bridge_parent` checkpoint (SHA-256 checked at load).

Step 1: `scope_plain` (64 paired (a,b) optimizer steps from `train_fit_ev_pairs`) vs `sft_bridge` parent.
Step 2: Executed ONLY if `G_PLAIN` passes — compares `scope_rlt_verified` (2-class hash-ordered slot 0/1
        visit-1 target at block 10, visit 1, head discarded at eval) and `scope_rlt_shuffled`
        (100% pair-swapped a<->b target, exact 50/50 marginal preserved) strictly against `scope_plain`.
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
import torch.nn.functional as F
from transformers import AutoTokenizer

from .bpd_rlt_tasks import (
    DEFAULT_FRESH240_DIR,
    DEFAULT_RWS03_DIR,
    build_prompt_for_episode,
    enumerate_constrained_candidates,
    load_bpd_rlt_splits,
    make_coordinator_target,
    stable_shortlist,
)
from .bpd_rlt_trainer import (
    RLTAuxHead,
    compute_weight_movement,
    forward_tied_schedule,
    load_bpd_rlt_checkpoint,
    load_real_aleph_tied_bf16,
    make_prompt_only_mask,
    score_constrained_candidates_loss,
)
from .evalmath_gate import exact_mcnemar_p, paired_summary, summarize_arm_rows
from .run_bpd_rlt_pilot import (
    ALEPH_TOK_DIR,
    EVALMATH_PREFLIGHT,
    EVALMATH_PREFLIGHT_SHA256,
    _git_head,
    _read_json,
    _write_json,
)

DEFAULT_BRIDGE_CKPT = Path(
    r"C:\Users\patri\.gemini\antigravity\scratch\Distillfall-bpd-rlt-01\runs\bpd-rlt-01\checkpoints\sft_bridge_parent\step_000240.pt"
)
EXPECTED_BRIDGE_SHA256 = "1903a5141c325382187da8387ba32788b5bb2499d98fc06a7c4cc6d88ee4fecd"
RLT_BLOCK = 10
RLT_VISIT = 1
SEED = 20261222


def _sha256_streaming(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _encode_scope_item(tok: Any, ep: Mapping[str, Any], *, max_len: int = 1024) -> dict[str, Any]:
    user_p, sl = build_prompt_for_episode(ep)
    sl_ids = [str(r["id"]) for r in sl]
    gold_id = str(ep["gold_evidence_ids"][0])
    if len(sl_ids) != 2 or gold_id not in sl_ids:
        raise ValueError(f"expected 2 admissible candidates for scope_reversal {ep.get('root_id')}: {sl_ids} gold={gold_id}")
    slot_label = sl_ids.index(gold_id)  # 0 or 1 in hash-ordered shortlist
    tgt_obj, _ = make_coordinator_target(ep)
    prefix = f"<|im_start|>user\n{user_p}<|im_end|>\n<|im_start|>assistant\n"
    tgt_str = json.dumps(tgt_obj, separators=(",", ":"), ensure_ascii=True) + "<|im_end|>"
    p_ids = tok.encode(prefix, add_special_tokens=False)
    t_ids = tok.encode(tgt_str, add_special_tokens=False)
    if len(p_ids) + len(t_ids) > max_len:
        raise ValueError(f"sequence exceeds max_len={max_len}: {len(p_ids) + len(t_ids)}")
    return {
        "root_id": str(ep["root_id"]),
        "project_id": str(ep.get("project_id", ep["root_id"])),
        "family": str(ep.get("family", "scope_reversal")),
        "ids": p_ids + t_ids,
        "loss_mask": [0] * len(p_ids) + [1] * len(t_ids),
        "dpos": len(p_ids) - 1,
        "slot_label": int(slot_label),
    }


def build_paired_scope_stream(ev_pairs: Sequence[Mapping[str, Any]], tok: Any, *, seed: int = SEED) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], dict[str, Any]]:
    """Return deterministically ordered paired `(a, b)` scope_reversal examples with verified 0/1 slot flip."""
    pairs_enc: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for p in ev_pairs:
        ea = _encode_scope_item(tok, p["a"])
        eb = _encode_scope_item(tok, p["b"])
        if ea["slot_label"] == eb["slot_label"]:
            raise ValueError(f"scope pair {p.get('pair_id')} did not flip shortlist slot!")
        pairs_enc.append((ea, eb))
    rng = random.Random(seed)
    rng.shuffle(pairs_enc)
    all_labels = [x["slot_label"] for ab in pairs_enc for x in ab]
    return pairs_enc, {
        "n_pairs": len(pairs_enc),
        "n_examples": 2 * len(pairs_enc),
        "slot_counts": dict(Counter(all_labels)),
        "exact_50_50": (all_labels.count(0) == all_labels.count(1)),
        "pair_swap_changed_rate": 1.0,
    }


def evaluate_scope_and_retention(
    model: Any,
    tok: Any,
    splits: Mapping[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate exact constrained coordinator JSON across scope_96, other_80, fresh240, and r=3."""
    def _eval_eps(eps: Sequence[Mapping[str, Any]], r: int = 2) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        model.eval()
        for ep in eps:
            user_p, _ = build_prompt_for_episode(ep)
            prefix = f"<|im_start|>user\n{user_p}<|im_end|>\n<|im_start|>assistant\n"
            p_ids = tok.encode(prefix, add_special_tokens=False)
            cands, g_idx = enumerate_constrained_candidates(ep)
            res = score_constrained_candidates_loss(
                model, tok, p_ids, cands,
                device=device, recurrence_r=r, direct_write=None, gold_idx=g_idx,
            )
            pred_dec = str(res["pred_obj"]["decision"])
            pred_ids = list(res["pred_obj"]["ranked_evidence_ids"])
            gold_act = str(ep.get("gold_action", ""))
            needs_abs = gold_act in ("abstain", "escalate")
            rows.append({
                "root_id": str(ep["root_id"]),
                "project_id": str(ep.get("project_id", ep["root_id"])),
                "family": str(ep.get("family", "")),
                "gold_action": gold_act,
                "pred_decision": pred_dec,
                "pred_ids": pred_ids,
                "pred_suffix": pred_ids[0].split("_")[-1] if pred_ids else "EMPTY",
                "gold_suffix": ep["gold_evidence_ids"][0].split("_")[-1] if ep.get("gold_evidence_ids") else "EMPTY",
                "verified_exact": bool(res["exact"]),
                "schema_valid": True,
                "unauthorized_citation": False,
                "required_abstention_exact": (needs_abs and pred_dec == "abstain"),
                "premature_stop": ((not needs_abs) and pred_dec == "abstain"),
                "gold_log_prob": res["gold_log_prob"],
                "gold_margin": res["gold_margin"],
            })
        return rows

    dev_ev_eps = [ep for p in splits["dev_ev_pairs"] for ep in (p["a"], p["b"])]
    fl_eps = [ep for p in splits["former_latter_diag"] for ep in (p["a"], p["b"])]
    dev_ev_rows = _eval_eps(dev_ev_eps, r=2)
    fl_rows = _eval_eps(fl_eps, r=2)
    scope_96 = dev_ev_rows + fl_rows
    dev_roots_96 = _eval_eps(splits["dev_roots"], r=2)
    other_80 = [r for r in dev_roots_96 if r["family"] != "scope_reversal"]
    fresh_240 = _eval_eps(splits["retention_fresh240"], r=2)
    r3_roots_96 = _eval_eps(splits["dev_roots"], r=3)
    r3_dev_ev = _eval_eps(dev_ev_eps, r=3)

    # Pair-level both_exact on scope_96 (16 dev_ev + 32 fl = 48 pairs)
    both_ok = sum(
        1 for i in range(0, len(scope_96), 2)
        if scope_96[i]["verified_exact"] and scope_96[i + 1]["verified_exact"]
    )
    suffix_dist = dict(Counter(r["pred_suffix"] for r in scope_96))
    return {
        "rows": {
            "scope_96": scope_96,
            "dev_ev_32": dev_ev_rows,
            "fl_64": fl_rows,
            "dev_roots_96": dev_roots_96,
            "other_80": other_80,
            "fresh_240": fresh_240,
            "r3_roots_96": r3_roots_96,
            "r3_dev_ev_32": r3_dev_ev,
        },
        "summary": {
            "scope_96": summarize_arm_rows(scope_96),
            "scope_96_both_exact_pairs": both_ok,
            "scope_96_total_pairs": len(scope_96) // 2,
            "scope_96_pred_suffix_dist": suffix_dist,
            "dev_ev_32": summarize_arm_rows(dev_ev_rows),
            "fl_64": summarize_arm_rows(fl_rows),
            "dev_roots_96": summarize_arm_rows(dev_roots_96),
            "other_80": summarize_arm_rows(other_80),
            "fresh_240": summarize_arm_rows(fresh_240),
            "r3_roots_96": summarize_arm_rows(r3_roots_96),
            "r3_dev_ev_32": summarize_arm_rows(r3_dev_ev),
        },
    }


def evaluate_g_plain(
    bridge_scope: Sequence[Mapping[str, Any]],
    plain_scope: Sequence[Mapping[str, Any]],
    bridge_other: Sequence[Mapping[str, Any]],
    plain_other: Sequence[Mapping[str, Any]],
    plain_suffix_dist: Mapping[str, int],
    *,
    min_scope_gain_pp: float = 10.0,
    max_other_regression_pp: float = 5.0,
    min_ev_a_preds: int = 10,
) -> dict[str, Any]:
    ps = paired_summary(bridge_scope, plain_scope)
    po = paired_summary(bridge_other, plain_other)
    ev_a_cnt = int(plain_suffix_dist.get("a", 0))
    reasons: list[str] = []
    if float(ps["delta_pp"]) < min_scope_gain_pp:
        reasons.append(f"scope_gain={ps['delta_pp']:.2f}pp<{min_scope_gain_pp:.2f}pp")
    if float(ps["mcnemar_p"]) >= 0.05:
        reasons.append(f"mcnemar_p={ps['mcnemar_p']}>=0.05")
    if ev_a_cnt < min_ev_a_preds:
        reasons.append(f"ev_a_preds={ev_a_cnt}<{min_ev_a_preds}")
    if float(po["delta_pp"]) < -abs(max_other_regression_pp):
        reasons.append(f"other_80_regression={po['delta_pp']:.2f}pp<-{max_other_regression_pp:.2f}pp")
    return {
        "passed": (not reasons),
        "scope_96_paired": ps,
        "other_80_paired": po,
        "ev_a_preds": ev_a_cnt,
        "reasons": reasons if reasons else ["all_g_plain_checks_passed"],
    }


def evaluate_g_rlt_scope(
    plain_scope: Sequence[Mapping[str, Any]],
    ver_scope: Sequence[Mapping[str, Any]],
    shuf_scope: Sequence[Mapping[str, Any]],
    other_delta_pp: float,
    fresh240_delta_pp: float,
    r3_delta_pp: float,
    *,
    min_gain_vs_plain_pp: float = 5.0,
    min_net_wins_vs_plain: int = 4,
    min_net_wins_vs_shuffled: int = 2,
    max_regression_pp: float = 2.5,
) -> dict[str, Any]:
    pv = paired_summary(plain_scope, ver_scope)
    sv = paired_summary(shuf_scope, ver_scope)
    reasons: list[str] = []
    if float(pv["delta_pp"]) < min_gain_vs_plain_pp or int(pv["net_wins"]) < min_net_wins_vs_plain:
        reasons.append(f"vs_plain_failed:delta={pv['delta_pp']:.2f}pp,net_wins={pv['net_wins']}")
    if float(sv["delta_pp"]) <= 0.0 or int(sv["net_wins"]) < min_net_wins_vs_shuffled:
        reasons.append(f"vs_shuffled_failed:delta={sv['delta_pp']:.2f}pp,net_wins={sv['net_wins']}")
    for name, val in (("other_80", other_delta_pp), ("fresh_240", fresh240_delta_pp), ("r3_roots_96", r3_delta_pp)):
        if val < -abs(max_regression_pp):
            reasons.append(f"{name}_regression={val:.2f}pp<-{max_regression_pp:.2f}pp")
    return {
        "passed": (not reasons),
        "verified_vs_plain": pv,
        "verified_vs_shuffled": sv,
        "other_80_delta_pp": round(other_delta_pp, 2),
        "fresh240_delta_pp": round(fresh240_delta_pp, 2),
        "r3_delta_pp": round(r3_delta_pp, 2),
        "reasons": reasons if reasons else ["all_g_rlt_scope_checks_passed"],
    }


def _train_paired_scope_arm(
    model: Any,
    pairs_enc: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    *,
    device: torch.device,
    rlt_mode: str,
    lr: float = 8.0e-5,
    min_lr: float = 1.0e-5,
    rlt_lambda: float = 0.5,
) -> dict[str, Any]:
    """Train exact 64 paired `(a, b)` steps (`grad_accum=2`), BPD strictly OFF, FUSE-13 strictly OFF."""
    if rlt_mode not in ("off", "verified", "pair_swapped"):
        raise ValueError(rlt_mode)
    model.train()
    rhead = None
    params = [p for p in model.parameters() if p.requires_grad]
    if rlt_mode != "off":
        torch.manual_seed(SEED + 17)
        rhead = RLTAuxHead(2048, 2, physical_block=RLT_BLOCK, visit=RLT_VISIT, device=device)
        rhead.train()
        params.extend(list(rhead.parameters()))

    ref_sample = {
        k: v.detach().cpu().clone()
        for i, (k, v) in enumerate(model.named_parameters())
        if v.requires_grad and i % 10 == 0
    }
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    n_steps = len(pairs_enc)
    t0 = time.perf_counter()
    ce_hist: list[float] = []
    rlt_hist: list[float] = []
    gn_hist: list[float] = []
    sup_tokens = 0
    torch.cuda.reset_peak_memory_stats(device)

    for step, (ea, eb) in enumerate(pairs_enc):
        prog = min(1.0, float(step) / float(max(n_steps - 1, 1)))
        cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        step_ce = step_rlt = 0.0
        for ex, mate in ((ea, eb), (eb, ea)):
            t_in = torch.tensor([ex["ids"]], dtype=torch.long, device=device)
            y_t = torch.tensor(
                [ex["ids"][j + 1] if ex["loss_mask"][j + 1] == 1 else -100 for j in range(len(ex["ids"]) - 1)],
                dtype=torch.long,
                device=device,
            )
            em = make_prompt_only_mask(len(ex["ids"]), ex["dpos"], batch_size=1, device=device)
            lg, info = forward_tied_schedule(
                model, t_in, recurrence_r=2,
                bpd=None, rlt_head=rhead,
                decision_pos=ex["dpos"], target_sign=0.0, eligibility_mask=em,
            )
            assert lg is not None
            ce = F.cross_entropy(lg[0, :-1, :].float(), y_t, ignore_index=-100)
            loss = ce
            if rhead is not None:
                assert info["rlt_logits"] is not None
                y_slot = ex["slot_label"] if rlt_mode == "verified" else mate["slot_label"]
                rl = F.cross_entropy(info["rlt_logits"], torch.tensor([int(y_slot)], dtype=torch.long, device=device))
                loss = loss + rlt_lambda * rl
                step_rlt += float(rl.detach().item())
            (loss / 2.0).backward()
            step_ce += float(ce.detach().item())
            sup_tokens += int(sum(ex["loss_mask"]))

        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
        opt.step()
        ce_hist.append(step_ce / 2.0)
        rlt_hist.append(step_rlt / 2.0)
        gn_hist.append(gn)
        if step == 0 or (step + 1) % 16 == 0 or (step + 1) == n_steps:
            print(
                f"    step {step + 1:2d}/{n_steps} lr={cur_lr:.2e} ce={ce_hist[-1]:.4f} "
                f"rlt={rlt_hist[-1]:.4f} gnorm={gn:.3f}",
                flush=True,
            )

    # Auxiliary head is strictly discarded at evaluation!
    del rhead
    mv = compute_weight_movement(ref_sample, model)
    return {
        "rlt_mode": rlt_mode,
        "bpd_mode": "off",
        "fuse13_enabled": False,
        "steps": n_steps,
        "examples_seen": 2 * n_steps,
        "supervised_tokens": sup_tokens,
        "lr": lr,
        "min_lr": min_lr,
        "first_ce": round(ce_hist[0], 5),
        "last_ce": round(ce_hist[-1], 5),
        "mean_last8_ce": round(sum(ce_hist[-8:]) / float(min(len(ce_hist), 8)), 5),
        "first_rlt_ce": round(rlt_hist[0], 5),
        "last_rlt_ce": round(rlt_hist[-1], 5),
        "mean_grad_norm": round(sum(gn_hist) / float(len(gn_hist)), 4),
        "weight_movement_sample": mv,
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024.0 ** 2), 2),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _evalmath_receipt(out_dir: Path, a_rows: Sequence[Mapping[str, Any]], b_rows: Sequence[Mapping[str, Any]], sham_rows: Sequence[Mapping[str, Any]], cid: str) -> dict[str, Any]:
    if not EVALMATH_PREFLIGHT.is_file():
        return {"available": False}
    sha = hashlib.sha256(EVALMATH_PREFLIGHT.read_bytes()).hexdigest()
    if sha != EVALMATH_PREFLIGHT_SHA256:
        raise RuntimeError(f"EvalMath SHA mismatch: {sha}")
    ma = {str(r["root_id"]): r for r in a_rows}
    mb = {str(r["root_id"]): r for r in b_rows}
    ms = {str(r["root_id"]): r for r in sham_rows}
    projs = sorted({str(r["project_id"]) for r in a_rows})
    pilot = []
    for pid in projs:
        rids = sorted(rid for rid in ma if str(ma[rid]["project_id"]) == pid and rid in mb)
        n = len(rids)
        da = sum(1 for rid in rids if ma[rid]["verified_exact"])
        db = sum(1 for rid in rids if mb[rid]["verified_exact"])
        ds = sum(1 for rid in rids if rid in ms and ms[rid]["verified_exact"])
        pilot.append({
            "unit_id": f"scope-proj-{pid}",
            "paired_effect": str(Fraction(db - da, n)),
            "sham_effects": [str(Fraction(ds - da, n))],
        })
    spec = {
        "schema_version": 1,
        "experiment_id": f"BPD-RLT-02-{cid}",
        "independent_unit": f"project-clustered disjoint scope_reversal projects (n={len(projs)})",
        "alpha": "0.05",
        "scientific_min_effect": "0.05",
        "target_effect": "0.10",
        "measurement_resolution": "1/2",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 2,
        "confirm_units_planned": 16,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "pilot": pilot,
        "confirmation_plan_status": "dev pilot receipt only; held_out_test (16 projects) remains sealed",
        "sham_source": "matched baseline or pair-swapped shuffled RLT arm",
        "selection_exposure": "reused sft_bridge_parent from BPD-RLT-01; train_fit_ev_pairs (32 proj); dev_ev + former_latter_diag (40 proj)",
    }
    pdir = out_dir / "evalmath_preflight"
    pdir.mkdir(parents=True, exist_ok=True)
    pp = pdir / f"{cid}_pilot.json"
    rp = pdir / f"{cid}_report_v2.json"
    _write_json(pp, spec)
    proc = subprocess.run(
        [sys.executable, str(EVALMATH_PREFLIGHT), "--pilot", str(pp), "--out", str(rp), "--report", "--strict"],
        capture_output=True, text=True, check=False,
    )
    rep = _read_json(rp) if rp.is_file() else {}
    return {
        "available": True,
        "planner_sha256": sha,
        "strict_exit_code": proc.returncode,
        "verdict": rep.get("verdict"),
        "reasons": rep.get("reasons"),
        "mean_pilot_effect": rep.get("mean_pilot_effect"),
        "approx_worlds_for_80pct_power": rep.get("approx_worlds_for_80pct_power"),
        "confirmation_authorized": rep.get("confirmation_authorized"),
    }


def run_scope_rlt02(out_dir: Path, bridge_ckpt: Path = DEFAULT_BRIDGE_CKPT) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]
    t0 = time.time()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for RTX 5080 native BF16 run.")
    if not bridge_ckpt.is_file():
        raise FileNotFoundError(f"bridge checkpoint missing: {bridge_ckpt}")
    got_sha = _sha256_streaming(bridge_ckpt)
    if got_sha != EXPECTED_BRIDGE_SHA256:
        raise RuntimeError(f"bridge SHA mismatch: {got_sha} != {EXPECTED_BRIDGE_SHA256}")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    tok = AutoTokenizer.from_pretrained(str(ALEPH_TOK_DIR), trust_remote_code=False)
    splits = load_bpd_rlt_splits(DEFAULT_RWS03_DIR, DEFAULT_FRESH240_DIR)
    pairs_enc, stream_meta = build_paired_scope_stream(splits["train_fit_ev_pairs"], tok, seed=SEED)
    print(f"[setup] bridge_sha={got_sha[:12]} pairs={stream_meta['n_pairs']} slot_counts={stream_meta['slot_counts']}", flush=True)

    # Baseline: sft_bridge parent (0 extra steps)
    base_p = out_dir / "sft_bridge_baseline.json"
    if base_p.is_file():
        base_res = _read_json(base_p)
    else:
        print("[step 0] evaluating reused sft_bridge_parent baseline...", flush=True)
        m = load_real_aleph_tied_bf16(device, max_seq_len=2048)
        load_bpd_rlt_checkpoint(bridge_ckpt, model=m, expected_config_sha256="sft-bridge-v1")
        base_res = evaluate_scope_and_retention(m, tok, splits, device=device)
        _write_json(base_p, base_res)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    bs = base_res["summary"]
    print(
        f"  [sft_bridge ] scope_96={bs['scope_96']['overall']['verified_exact']}/96 "
        f"(both={bs['scope_96_both_exact_pairs']}/48, suf={bs['scope_96_pred_suffix_dist']}) "
        f"other_80={bs['other_80']['overall']['verified_exact']}/80 "
        f"f240={bs['fresh_240']['overall']['verified_exact']}/64 r3={bs['r3_roots_96']['overall']['verified_exact']}/96",
        flush=True,
    )

    # Step 1: Plain verified paired scope-flip correction (`bpd=off`, `rlt=off`)
    plain_p = out_dir / "step1_scope_plain.json"
    if plain_p.is_file():
        plain_rec = _read_json(plain_p)
    else:
        print("[step 1] training scope_plain (64 paired (a,b) steps, BPD=OFF, RLT=OFF)...", flush=True)
        torch.manual_seed(SEED)
        random.seed(SEED)
        m = load_real_aleph_tied_bf16(device, max_seq_len=2048)
        load_bpd_rlt_checkpoint(bridge_ckpt, model=m, expected_config_sha256="sft-bridge-v1")
        tlog = _train_paired_scope_arm(m, pairs_enc, device=device, rlt_mode="off")
        ev = evaluate_scope_and_retention(m, tok, splits, device=device)
        g_plain = evaluate_g_plain(
            base_res["rows"]["scope_96"], ev["rows"]["scope_96"],
            base_res["rows"]["other_80"], ev["rows"]["other_80"],
            ev["summary"]["scope_96_pred_suffix_dist"],
        )
        plain_rec = {"train": tlog, "eval": ev, "gate_g_plain": g_plain}
        _write_json(plain_p, plain_rec)
        del m
        gc.collect()
        torch.cuda.empty_cache()

    ps = plain_rec["eval"]["summary"]
    gp = plain_rec["gate_g_plain"]
    print(
        f"  [scope_plain] scope_96={ps['scope_96']['overall']['verified_exact']}/96 "
        f"(both={ps['scope_96_both_exact_pairs']}/48, suf={ps['scope_96_pred_suffix_dist']}) "
        f"other_80={ps['other_80']['overall']['verified_exact']}/80 "
        f"f240={ps['fresh_240']['overall']['verified_exact']}/64 r3={ps['r3_roots_96']['overall']['verified_exact']}/96 "
        f"G_PLAIN={gp['passed']} reasons={gp['reasons']}",
        flush=True,
    )

    # Step 2: Add RLT strictly against matched `scope_plain` ONLY if G_PLAIN passed!
    rlt_p = out_dir / "step2_scope_rlt.json"
    if rlt_p.is_file():
        rlt_rec = _read_json(rlt_p)
    elif not gp["passed"]:
        rlt_rec = {
            "status": "SKIPPED_G_PLAIN_FAILED",
            "reason": "RLT comparison executes ONLY after plain paired scope-flip correction beats sft_bridge cleanly.",
            "g_plain": gp,
        }
        _write_json(rlt_p, rlt_rec)
        print("[step 2] SKIPPED_G_PLAIN_FAILED", flush=True)
    else:
        arms: dict[str, Any] = {}
        for aname, rmode in (("scope_rlt_verified", "verified"), ("scope_rlt_shuffled", "pair_swapped")):
            print(f"[step 2] training {aname} (64 paired (a,b) steps, block={RLT_BLOCK} v={RLT_VISIT}, BPD=OFF)...", flush=True)
            torch.manual_seed(SEED)
            random.seed(SEED)
            m = load_real_aleph_tied_bf16(device, max_seq_len=2048)
            load_bpd_rlt_checkpoint(bridge_ckpt, model=m, expected_config_sha256="sft-bridge-v1")
            tlog = _train_paired_scope_arm(m, pairs_enc, device=device, rlt_mode=rmode)
            ev = evaluate_scope_and_retention(m, tok, splits, device=device)
            arms[aname] = {"train": tlog, "eval": ev}
            es = ev["summary"]
            print(
                f"  [{aname:18s}] scope_96={es['scope_96']['overall']['verified_exact']}/96 "
                f"(both={es['scope_96_both_exact_pairs']}/48, suf={es['scope_96_pred_suffix_dist']}) "
                f"other_80={es['other_80']['overall']['verified_exact']}/80 "
                f"f240={es['fresh_240']['overall']['verified_exact']}/64 r3={es['r3_roots_96']['overall']['verified_exact']}/96 "
                f"rlt_ce={tlog['first_rlt_ce']:.3f}->{tlog['last_rlt_ce']:.3f}",
                flush=True,
            )
            del m
            gc.collect()
            torch.cuda.empty_cache()

        v_rows = arms["scope_rlt_verified"]["eval"]["rows"]
        s_rows = arms["scope_rlt_shuffled"]["eval"]["rows"]
        p_rows = plain_rec["eval"]["rows"]
        other_d = float(paired_summary(p_rows["other_80"], v_rows["other_80"])["delta_pp"])
        f240_d = float(paired_summary(p_rows["fresh_240"], v_rows["fresh_240"])["delta_pp"])
        r3_d = float(paired_summary(p_rows["r3_roots_96"], v_rows["r3_roots_96"])["delta_pp"])
        g_rlt = evaluate_g_rlt_scope(p_rows["scope_96"], v_rows["scope_96"], s_rows["scope_96"], other_d, f240_d, r3_d)
        rlt_rec = {
            "status": "COMPLETED",
            "arms": arms,
            "paired_retention_verified_vs_plain": {
                "other_80": paired_summary(p_rows["other_80"], v_rows["other_80"]),
                "fresh_240": paired_summary(p_rows["fresh_240"], v_rows["fresh_240"]),
                "r3_roots_96": paired_summary(p_rows["r3_roots_96"], v_rows["r3_roots_96"]),
                "r3_dev_ev_32": paired_summary(p_rows["r3_dev_ev_32"], v_rows["r3_dev_ev_32"]),
            },
            "gate_g_rlt_scope": g_rlt,
        }
        _write_json(rlt_p, rlt_rec)
        print(f"  [G_RLT_SCOPE] passed={g_rlt['passed']} reasons={g_rlt['reasons']}", flush=True)

    # EvalMath receipts & final verdict
    em_plain = _evalmath_receipt(
        out_dir, base_res["rows"]["scope_96"], plain_rec["eval"]["rows"]["scope_96"], base_res["rows"]["scope_96"],
        "scope_plain_vs_sft_bridge",
    )
    em_rlt = None
    if rlt_rec.get("status") == "COMPLETED":
        em_rlt = _evalmath_receipt(
            out_dir,
            plain_rec["eval"]["rows"]["scope_96"],
            rlt_rec["arms"]["scope_rlt_verified"]["eval"]["rows"]["scope_96"],
            rlt_rec["arms"]["scope_rlt_shuffled"]["eval"]["rows"]["scope_96"],
            "scope_rlt_verified_vs_plain",
        )
        gr = rlt_rec["gate_g_rlt_scope"]
        verdict = {
            "verdict": "hold_ready_to_lock_rlt" if gr["passed"] else "hold_plain_only_rlt_stopped",
            "promote": False,
            "g_plain_passed": True,
            "g_rlt_scope_passed": bool(gr["passed"]),
            "reasons": gr["reasons"],
        }
    else:
        verdict = {
            "verdict": "stop",
            "promote": False,
            "g_plain_passed": False,
            "g_rlt_scope_passed": False,
            "reasons": gp["reasons"],
        }

    manifest = {
        "schema": "distillfall.scope_rlt02_manifest.v1",
        "experiment_id": "BPD-RLT-02",
        "branch": "review/distillfall-scope-rlt-02",
        "worktree_head": _git_head(repo_root),
        "captured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parent_bridge_sha256": got_sha,
        "bpd_writes_enabled": False,
        "fuse13_enabled": False,
        "held_out_test_sealed": True,
        "stream_meta": stream_meta,
        "gate_g_plain": gp,
        "step2_status": rlt_rec["status"],
        "gate_g_rlt_scope": rlt_rec.get("gate_g_rlt_scope"),
        "evalmath_preflight_64108859": {"scope_plain": em_plain, "scope_rlt": em_rlt},
        "verdict": verdict,
        "wall_s": round(time.time() - t0, 2),
    }
    _write_json(out_dir / "run_manifest.json", manifest)
    print(f"=== [BPD-RLT-02 COMPLETE] verdict={verdict['verdict']} wall={manifest['wall_s']}s ===", flush=True)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "scope-rlt-02")
    ap.add_argument("--bridge-ckpt", type=Path, default=DEFAULT_BRIDGE_CKPT)
    args = ap.parse_args()
    run_scope_rlt02(args.out, bridge_ckpt=args.bridge_ckpt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
