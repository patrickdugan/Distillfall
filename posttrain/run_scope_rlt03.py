"""BPD-RLT-03: Decision-token-only scope-reversal paired retry vs matched RLT on full_tied_bf16 Aleph.

Exact delta vs BPD-RLT-02 (#12):
  - Supervises ONLY the single differing decision token (target idx 36: token 81='a' vs 82='b',
    asserted unique per pair).
  - Scores full-vocab decision-token CE AND binary a-vs-b CE directly against ln(2) = 0.693147
    on BOTH `train_fit` (training dynamics) and `scope_96` (fresh dev_ev_32 + former_latter_diag_64).
  - Gates on `both_exact >= 18/48` + `scope_96 >= +15 pp` (p < 0.05) + retention intact (`other_80`,
    `fresh_240`, `r=3`), leaving BPD OFF, FUSE-13 OFF, and `held_out_test` SEALED.
  - Runs Step 2 RLT strictly against the matched decision-token plain control ONLY if G_PLAIN_DECTOK passes.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import random
import time
from collections import Counter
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
from .evalmath_gate import paired_summary, summarize_arm_rows
from .pgrws_adapter import parse_coordinator_json
from .run_bpd_rlt_pilot import ALEPH_TOK_DIR, _git_head, _read_json, _write_json
from .run_scope_rlt02 import (
    DEFAULT_BRIDGE_CKPT,
    EXPECTED_BRIDGE_SHA256,
    RLT_BLOCK,
    RLT_VISIT,
    SEED,
    _evalmath_receipt,
    _sha256_streaming,
)

LN2 = math.log(2.0)


def build_dectok_paired_stream(
    ev_pairs: Sequence[Mapping[str, Any]],
    tok: Any,
    *,
    seed: int = SEED,
    max_len: int = 1024,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], dict[str, Any]]:
    """Build paired `(a, b)` scope_reversal examples with loss_mask == 1 ONLY on the single differing token."""
    pairs_enc: list[tuple[dict[str, Any], dict[str, Any]]] = []
    diff_positions: set[int] = set()
    ab_tok_ids: set[tuple[int, int]] = set()
    for p in ev_pairs:
        encs = []
        t_seqs = []
        for side in ("a", "b"):
            ep = p[side]
            user_p, sl = build_prompt_for_episode(ep)
            sl_ids = [str(r["id"]) for r in sl]
            gold_id = str(ep["gold_evidence_ids"][0])
            if len(sl_ids) != 2 or gold_id not in sl_ids:
                raise ValueError(f"bad shortlist for {ep.get('root_id')}: {sl_ids}")
            slot_label = sl_ids.index(gold_id)
            tgt_obj, _ = make_coordinator_target(ep)
            prefix = f"<|im_start|>user\n{user_p}<|im_end|>\n<|im_start|>assistant\n"
            tgt_str = json.dumps(tgt_obj, separators=(",", ":"), ensure_ascii=True) + "<|im_end|>"
            p_ids = tok.encode(prefix, add_special_tokens=False)
            t_ids = tok.encode(tgt_str, add_special_tokens=False)
            if len(p_ids) + len(t_ids) > max_len:
                raise ValueError(f"len {len(p_ids) + len(t_ids)} > {max_len}")
            t_seqs.append(t_ids)
            encs.append({
                "root_id": str(ep["root_id"]),
                "project_id": str(ep.get("project_id", ep["root_id"])),
                "family": str(ep.get("family", "scope_reversal")),
                "p_ids": p_ids,
                "t_ids": t_ids,
                "ids": p_ids + t_ids,
                "dpos": len(p_ids) - 1,
                "slot_label": int(slot_label),
                "gold_suffix": gold_id.split("_")[-1],
            })
        ta, tb = t_seqs[0], t_seqs[1]
        if len(ta) != len(tb):
            raise ValueError(f"target length mismatch on pair {p.get('pair_id')}: {len(ta)} vs {len(tb)}")
        diffs = [i for i, (x, y) in enumerate(zip(ta, tb)) if x != y]
        if len(diffs) != 1:
            raise ValueError(f"expected strictly 1 differing target token on {p.get('pair_id')}, got {diffs}")
        d_idx = diffs[0]
        diff_positions.add(d_idx)
        ab_tok_ids.add((ta[d_idx], tb[d_idx]))
        if encs[0]["slot_label"] == encs[1]["slot_label"]:
            raise ValueError(f"slot did not flip on {p.get('pair_id')}")
        for ex, mate_t in ((encs[0], tb), (encs[1], ta)):
            lm = [0] * len(ex["p_ids"]) + [1 if i == d_idx else 0 for i in range(len(ex["t_ids"]))]
            assert sum(lm) == 1
            ex["loss_mask"] = lm
            ex["dec_tgt_idx"] = d_idx
            ex["dec_gold_tok"] = ex["t_ids"][d_idx]
            ex["dec_other_tok"] = mate_t[d_idx]
            ex["dec_logit_pos"] = len(ex["p_ids"]) + d_idx - 1
        pairs_enc.append((encs[0], encs[1]))

    rng = random.Random(seed)
    rng.shuffle(pairs_enc)
    slot_counts = dict(Counter(x["slot_label"] for ab in pairs_enc for x in ab))
    return pairs_enc, {
        "n_pairs": len(pairs_enc),
        "n_examples": 2 * len(pairs_enc),
        "diff_positions": sorted(diff_positions),
        "ab_token_id_pairs": [list(t) for t in sorted(ab_tok_ids)],
        "slot_counts": slot_counts,
        "exact_50_50": (slot_counts.get(0, 0) == slot_counts.get(1, 0)),
        "ln2_chance_ce": round(LN2, 6),
    }


def _score_dectok_ce(model: Any, items: Sequence[Mapping[str, Any]], *, device: torch.device) -> dict[str, Any]:
    """Direct single-decision-token full-vocab CE and binary a-vs-b CE vs ln(2) = 0.693147."""
    model.eval()
    full_ces: list[float] = []
    bin_ces: list[float] = []
    exact = 0
    with torch.no_grad():
        for ex in items:
            t_in = torch.tensor([ex["ids"]], dtype=torch.long, device=device)
            lg, _ = forward_tied_schedule(model, t_in, recurrence_r=2, direct_write=None)
            assert lg is not None
            row = lg[0, int(ex["dec_logit_pos"]), :].float()
            g_id = int(ex["dec_gold_tok"])
            o_id = int(ex["dec_other_tok"])
            f_ce = float(F.cross_entropy(row.unsqueeze(0), torch.tensor([g_id], dtype=torch.long, device=device)).item())
            pair_lg = torch.stack([row[g_id], row[o_id]]).unsqueeze(0)
            b_ce = float(F.cross_entropy(pair_lg, torch.tensor([0], dtype=torch.long, device=device)).item())
            full_ces.append(f_ce)
            bin_ces.append(b_ce)
            if float(row[g_id].item()) > float(row[o_id].item()):
                exact += 1
    n = max(len(items), 1)
    mean_f = sum(full_ces) / float(n)
    mean_b = sum(bin_ces) / float(n)
    return {
        "n": len(items),
        "mean_full_vocab_ce": round(mean_f, 5),
        "mean_binary_ab_ce": round(mean_b, 5),
        "ln2_reference": round(LN2, 5),
        "full_ce_minus_ln2": round(mean_f - LN2, 5),
        "binary_ce_minus_ln2": round(mean_b - LN2, 5),
        "binary_acc": round(exact / float(n), 4),
        "binary_exact": exact,
    }


def _check_greedy_schema_drift(model: Any, tok: Any, eps: Sequence[Mapping[str, Any]], *, device: torch.device, max_new: int = 56) -> dict[str, Any]:
    """Quick unconstrained greedy JSON validity check ensuring the 46 unsupervised tokens didn't drift."""
    model.eval()
    im_end = tok.encode("<|im_end|>", add_special_tokens=False)[0]
    ok = 0
    total = 0
    samples = []
    with torch.no_grad():
        for ep in eps:
            user_p, _ = build_prompt_for_episode(ep)
            ids = tok.encode(f"<|im_start|>user\n{user_p}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
            gen = list(ids)
            for _ in range(max_new):
                t_in = torch.tensor([gen], dtype=torch.long, device=device)
                lg, _ = forward_tied_schedule(model, t_in, recurrence_r=2, direct_write=None)
                assert lg is not None
                nxt = int(lg[0, -1, :].argmax().item())
                if nxt == im_end:
                    break
                gen.append(nxt)
            text = tok.decode(gen[len(ids):], skip_special_tokens=False)
            parsed = parse_coordinator_json(text)
            valid = parsed is not None
            ok += int(valid)
            total += 1
            if len(samples) < 3:
                samples.append({"root_id": str(ep["root_id"]), "valid": valid, "raw": text[:160]})
    return {"schema_valid": ok, "total": total, "rate": round(ok / float(max(total, 1)), 4), "samples": samples}


def evaluate_all_dectok(
    model: Any,
    tok: Any,
    splits: Mapping[str, Any],
    train_items: Sequence[Mapping[str, Any]],
    scope_items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
) -> dict[str, Any]:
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

    both_ok = sum(
        1 for i in range(0, len(scope_96), 2)
        if scope_96[i]["verified_exact"] and scope_96[i + 1]["verified_exact"]
    )
    dev_ev_both = sum(1 for i in range(0, len(dev_ev_rows), 2) if dev_ev_rows[i]["verified_exact"] and dev_ev_rows[i + 1]["verified_exact"])
    fl_both = sum(1 for i in range(0, len(fl_rows), 2) if fl_rows[i]["verified_exact"] and fl_rows[i + 1]["verified_exact"])
    train_dectok = _score_dectok_ce(model, train_items, device=device)
    scope_dectok = _score_dectok_ce(model, scope_items, device=device)
    greedy_chk = _check_greedy_schema_drift(model, tok, splits["dev_roots"][:8], device=device)
    return {
        "rows": {
            "scope_96": scope_96,
            "dev_ev_32": dev_ev_rows,
            "fl_64": fl_rows,
            "dev_roots_96": dev_roots_96,
            "other_80": other_80,
            "fresh_240": fresh_240,
            "r3_roots_96": r3_roots_96,
        },
        "summary": {
            "scope_96": summarize_arm_rows(scope_96),
            "scope_96_both_exact_pairs": both_ok,
            "dev_ev_both_exact_pairs": dev_ev_both,
            "fl_both_exact_pairs": fl_both,
            "scope_96_total_pairs": len(scope_96) // 2,
            "scope_96_pred_suffix_dist": dict(Counter(r["pred_suffix"] for r in scope_96)),
            "train_fit_dectok_ce": train_dectok,
            "scope_96_dectok_ce": scope_dectok,
            "greedy_schema_drift_8": greedy_chk,
            "dev_ev_32": summarize_arm_rows(dev_ev_rows),
            "fl_64": summarize_arm_rows(fl_rows),
            "dev_roots_96": summarize_arm_rows(dev_roots_96),
            "other_80": summarize_arm_rows(other_80),
            "fresh_240": summarize_arm_rows(fresh_240),
            "r3_roots_96": summarize_arm_rows(r3_roots_96),
        },
    }


def evaluate_g_plain_dectok(
    bridge_scope: Sequence[Mapping[str, Any]],
    plain_scope: Sequence[Mapping[str, Any]],
    plain_both_exact: int,
    bridge_other: Sequence[Mapping[str, Any]],
    plain_other: Sequence[Mapping[str, Any]],
    bridge_f240: Sequence[Mapping[str, Any]],
    plain_f240: Sequence[Mapping[str, Any]],
    bridge_r3: Sequence[Mapping[str, Any]],
    plain_r3: Sequence[Mapping[str, Any]],
    *,
    min_both_exact: int = 18,
    min_scope_gain_pp: float = 15.0,
    max_retention_regression_pp: float = 5.0,
) -> dict[str, Any]:
    ps = paired_summary(bridge_scope, plain_scope)
    po = paired_summary(bridge_other, plain_other)
    pf = paired_summary(bridge_f240, plain_f240)
    pr = paired_summary(bridge_r3, plain_r3)
    reasons: list[str] = []
    if plain_both_exact < min_both_exact:
        reasons.append(f"both_exact={plain_both_exact}<{min_both_exact}")
    if float(ps["delta_pp"]) < min_scope_gain_pp:
        reasons.append(f"scope_gain={ps['delta_pp']:.2f}pp<{min_scope_gain_pp:.2f}pp")
    if float(ps["mcnemar_p"]) >= 0.05:
        reasons.append(f"mcnemar_p={ps['mcnemar_p']}>=0.05")
    for name, p in (("other_80", po), ("fresh_240", pf), ("r3_roots_96", pr)):
        if float(p["delta_pp"]) < -abs(max_retention_regression_pp):
            reasons.append(f"{name}_regression={p['delta_pp']:.2f}pp<-{max_retention_regression_pp:.2f}pp")
    return {
        "passed": (not reasons),
        "both_exact_pairs": int(plain_both_exact),
        "scope_96_paired": ps,
        "other_80_paired": po,
        "fresh_240_paired": pf,
        "r3_roots_96_paired": pr,
        "reasons": reasons if reasons else ["all_g_plain_dectok_checks_passed"],
    }


def evaluate_g_rlt_dectok(
    plain_scope: Sequence[Mapping[str, Any]],
    ver_scope: Sequence[Mapping[str, Any]],
    shuf_scope: Sequence[Mapping[str, Any]],
    plain_both: int,
    ver_both: int,
    other_delta_pp: float,
    fresh240_delta_pp: float,
    r3_delta_pp: float,
    *,
    min_gain_pp: float = 5.0,
    min_net_wins_plain: int = 4,
    min_net_wins_shuf: int = 2,
    max_regression_pp: float = 2.5,
) -> dict[str, Any]:
    pv = paired_summary(plain_scope, ver_scope)
    sv = paired_summary(shuf_scope, ver_scope)
    reasons: list[str] = []
    if float(pv["delta_pp"]) < min_gain_pp or int(pv["net_wins"]) < min_net_wins_plain:
        reasons.append(f"vs_plain_failed:delta={pv['delta_pp']:.2f}pp,net_wins={pv['net_wins']}")
    if ver_both <= plain_both:
        reasons.append(f"both_exact_not_improved:{ver_both}<={plain_both}")
    if float(sv["delta_pp"]) <= 0.0 or int(sv["net_wins"]) < min_net_wins_shuf:
        reasons.append(f"vs_shuffled_failed:delta={sv['delta_pp']:.2f}pp,net_wins={sv['net_wins']}")
    for name, val in (("other_80", other_delta_pp), ("fresh_240", fresh240_delta_pp), ("r3_roots_96", r3_delta_pp)):
        if val < -abs(max_regression_pp):
            reasons.append(f"{name}_regression={val:.2f}pp<-{max_regression_pp:.2f}pp")
    return {
        "passed": (not reasons),
        "verified_vs_plain": pv,
        "verified_vs_shuffled": sv,
        "both_exact_delta": int(ver_both - plain_both),
        "other_80_delta_pp": round(other_delta_pp, 2),
        "fresh240_delta_pp": round(fresh240_delta_pp, 2),
        "r3_delta_pp": round(r3_delta_pp, 2),
        "reasons": reasons if reasons else ["all_g_rlt_dectok_checks_passed"],
    }


def _train_dectok_arm(
    model: Any,
    pairs_enc: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    *,
    device: torch.device,
    rlt_mode: str,
    lr: float = 8.0e-5,
    min_lr: float = 1.0e-5,
    rlt_lambda: float = 0.5,
) -> dict[str, Any]:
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
    bin_hist: list[float] = []
    rlt_hist: list[float] = []
    gn_hist: list[float] = []
    torch.cuda.reset_peak_memory_stats(device)

    for step, (ea, eb) in enumerate(pairs_enc):
        prog = min(1.0, float(step) / float(max(n_steps - 1, 1)))
        cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        step_ce = step_bin = step_rlt = 0.0
        for ex, mate in ((ea, eb), (eb, ea)):
            t_in = torch.tensor([ex["ids"]], dtype=torch.long, device=device)
            em = make_prompt_only_mask(len(ex["ids"]), ex["dpos"], batch_size=1, device=device)
            lg, info = forward_tied_schedule(
                model, t_in, recurrence_r=2,
                bpd=None, rlt_head=rhead,
                decision_pos=ex["dpos"], target_sign=0.0, eligibility_mask=em,
            )
            assert lg is not None
            # Single decision token full-vocab CE (sum(loss_mask) == 1)!
            row = lg[0, int(ex["dec_logit_pos"]), :].float()
            g_id = int(ex["dec_gold_tok"])
            o_id = int(ex["dec_other_tok"])
            ce = F.cross_entropy(row.unsqueeze(0), torch.tensor([g_id], dtype=torch.long, device=device))
            bce = F.cross_entropy(torch.stack([row[g_id], row[o_id]]).unsqueeze(0), torch.tensor([0], dtype=torch.long, device=device))
            loss = ce
            if rhead is not None:
                assert info["rlt_logits"] is not None
                y_slot = ex["slot_label"] if rlt_mode == "verified" else mate["slot_label"]
                rl = F.cross_entropy(info["rlt_logits"], torch.tensor([int(y_slot)], dtype=torch.long, device=device))
                loss = loss + rlt_lambda * rl
                step_rlt += float(rl.detach().item())
            (loss / 2.0).backward()
            step_ce += float(ce.detach().item())
            step_bin += float(bce.detach().item())

        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
        opt.step()
        ce_hist.append(step_ce / 2.0)
        bin_hist.append(step_bin / 2.0)
        rlt_hist.append(step_rlt / 2.0)
        gn_hist.append(gn)
        if step == 0 or (step + 1) % 16 == 0 or (step + 1) == n_steps:
            print(
                f"    step {step + 1:2d}/{n_steps} lr={cur_lr:.2e} dectok_ce={ce_hist[-1]:.4f} "
                f"bin_ce={bin_hist[-1]:.4f} (ln2={LN2:.3f}) rlt={rlt_hist[-1]:.4f} gnorm={gn:.3f}",
                flush=True,
            )

    del rhead
    mv = compute_weight_movement(ref_sample, model)
    return {
        "rlt_mode": rlt_mode,
        "bpd_mode": "off",
        "fuse13_enabled": False,
        "loss_scope": "single_decision_token_idx36_only",
        "steps": n_steps,
        "examples_seen": 2 * n_steps,
        "supervised_tokens": 2 * n_steps,
        "lr": lr,
        "min_lr": min_lr,
        "ln2_reference": round(LN2, 5),
        "first_dectok_ce": round(ce_hist[0], 5),
        "last_dectok_ce": round(ce_hist[-1], 5),
        "mean_last8_dectok_ce": round(sum(ce_hist[-8:]) / float(min(len(ce_hist), 8)), 5),
        "first_bin_ce": round(bin_hist[0], 5),
        "last_bin_ce": round(bin_hist[-1], 5),
        "mean_last8_bin_ce": round(sum(bin_hist[-8:]) / float(min(len(bin_hist), 8)), 5),
        "first_rlt_ce": round(rlt_hist[0], 5),
        "last_rlt_ce": round(rlt_hist[-1], 5),
        "mean_grad_norm": round(sum(gn_hist) / float(len(gn_hist)), 4),
        "weight_movement_sample": mv,
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024.0 ** 2), 2),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def run_scope_rlt03(out_dir: Path, bridge_ckpt: Path = DEFAULT_BRIDGE_CKPT) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]
    t0 = time.time()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for RTX 5080 native BF16 run.")
    got_sha = _sha256_streaming(bridge_ckpt)
    if got_sha != EXPECTED_BRIDGE_SHA256:
        raise RuntimeError(f"bridge SHA mismatch: {got_sha} != {EXPECTED_BRIDGE_SHA256}")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    tok = AutoTokenizer.from_pretrained(str(ALEPH_TOK_DIR), trust_remote_code=False)
    splits = load_bpd_rlt_splits(DEFAULT_RWS03_DIR, DEFAULT_FRESH240_DIR)
    train_pairs_enc, stream_meta = build_dectok_paired_stream(splits["train_fit_ev_pairs"], tok, seed=SEED)
    dev_pairs_enc, _ = build_dectok_paired_stream(splits["dev_ev_pairs"], tok, seed=SEED)
    fl_pairs_enc, _ = build_dectok_paired_stream(splits["former_latter_diag"], tok, seed=SEED)
    train_items = [x for ab in train_pairs_enc for x in ab]
    scope_items = [x for ab in (dev_pairs_enc + fl_pairs_enc) for x in ab]
    print(f"[setup] bridge_sha={got_sha[:12]} diff_pos={stream_meta['diff_positions']} toks={stream_meta['ab_token_id_pairs']} ln2={LN2:.5f}", flush=True)

    # Step 0: sft_bridge baseline with direct decision-token CE vs ln(2)
    base_p = out_dir / "sft_bridge_baseline.json"
    if base_p.is_file():
        base_res = _read_json(base_p)
    else:
        print("[step 0] evaluating sft_bridge_parent baseline (decision-token CE vs ln(2))...", flush=True)
        m = load_real_aleph_tied_bf16(device, max_seq_len=2048)
        load_bpd_rlt_checkpoint(bridge_ckpt, model=m, expected_config_sha256="sft-bridge-v1")
        base_res = evaluate_all_dectok(m, tok, splits, train_items, scope_items, device=device)
        _write_json(base_p, base_res)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    bs = base_res["summary"]
    print(
        f"  [sft_bridge  ] scope={bs['scope_96']['overall']['verified_exact']}/96 both={bs['scope_96_both_exact_pairs']}/48 "
        f"tr_ce={bs['train_fit_dectok_ce']['mean_full_vocab_ce']:.4f} sc_ce={bs['scope_96_dectok_ce']['mean_full_vocab_ce']:.4f} "
        f"other={bs['other_80']['overall']['verified_exact']}/80 f240={bs['fresh_240']['overall']['verified_exact']}/64 "
        f"r3={bs['r3_roots_96']['overall']['verified_exact']}/96 greedy={bs['greedy_schema_drift_8']['schema_valid']}/8",
        flush=True,
    )

    # Step 1: decision-token-only plain control (`BPD = OFF`, `RLT = OFF`)
    plain_p = out_dir / "step1_scope_dectok_plain.json"
    if plain_p.is_file():
        plain_rec = _read_json(plain_p)
    else:
        print("[step 1] training scope_dectok_plain (64 paired steps, single decision token idx=36, BPD=OFF, RLT=OFF)...", flush=True)
        torch.manual_seed(SEED)
        random.seed(SEED)
        m = load_real_aleph_tied_bf16(device, max_seq_len=2048)
        load_bpd_rlt_checkpoint(bridge_ckpt, model=m, expected_config_sha256="sft-bridge-v1")
        tlog = _train_dectok_arm(m, train_pairs_enc, device=device, rlt_mode="off")
        ev = evaluate_all_dectok(m, tok, splits, train_items, scope_items, device=device)
        gp = evaluate_g_plain_dectok(
            base_res["rows"]["scope_96"], ev["rows"]["scope_96"], ev["summary"]["scope_96_both_exact_pairs"],
            base_res["rows"]["other_80"], ev["rows"]["other_80"],
            base_res["rows"]["fresh_240"], ev["rows"]["fresh_240"],
            base_res["rows"]["r3_roots_96"], ev["rows"]["r3_roots_96"],
        )
        plain_rec = {"train": tlog, "eval": ev, "gate_g_plain_dectok": gp}
        _write_json(plain_p, plain_rec)
        del m
        gc.collect()
        torch.cuda.empty_cache()

    ps = plain_rec["eval"]["summary"]
    gp = plain_rec["gate_g_plain_dectok"]
    print(
        f"  [dectok_plain] scope={ps['scope_96']['overall']['verified_exact']}/96 both={ps['scope_96_both_exact_pairs']}/48 "
        f"(dev_ev={ps['dev_ev_both_exact_pairs']}/16 fl={ps['fl_both_exact_pairs']}/32) suf={ps['scope_96_pred_suffix_dist']} "
        f"tr_ce={ps['train_fit_dectok_ce']['mean_full_vocab_ce']:.4f} sc_ce={ps['scope_96_dectok_ce']['mean_full_vocab_ce']:.4f} "
        f"other={ps['other_80']['overall']['verified_exact']}/80 f240={ps['fresh_240']['overall']['verified_exact']}/64 "
        f"r3={ps['r3_roots_96']['overall']['verified_exact']}/96 greedy={ps['greedy_schema_drift_8']['schema_valid']}/8 "
        f"G_PLAIN_DECTOK={gp['passed']} reasons={gp['reasons']}",
        flush=True,
    )

    # Step 2: RLT strictly against matched `scope_dectok_plain` ONLY if G_PLAIN_DECTOK passed!
    rlt_p = out_dir / "step2_scope_dectok_rlt.json"
    if rlt_p.is_file():
        rlt_rec = _read_json(rlt_p)
    elif not gp["passed"]:
        rlt_rec = {
            "status": "SKIPPED_G_PLAIN_DECTOK_FAILED",
            "reason": "RLT skipped because decision-token-only plain control still could not bind scope with retention intact.",
            "gate_g_plain_dectok": gp,
        }
        _write_json(rlt_p, rlt_rec)
        print("[step 2] SKIPPED_G_PLAIN_DECTOK_FAILED", flush=True)
    else:
        arms: dict[str, Any] = {}
        for aname, rmode in (("scope_dectok_rlt_verified", "verified"), ("scope_dectok_rlt_shuffled", "pair_swapped")):
            print(f"[step 2] training {aname} (64 paired steps, single decision token + RLT block={RLT_BLOCK} v={RLT_VISIT}, BPD=OFF)...", flush=True)
            torch.manual_seed(SEED)
            random.seed(SEED)
            m = load_real_aleph_tied_bf16(device, max_seq_len=2048)
            load_bpd_rlt_checkpoint(bridge_ckpt, model=m, expected_config_sha256="sft-bridge-v1")
            tlog = _train_dectok_arm(m, train_pairs_enc, device=device, rlt_mode=rmode)
            ev = evaluate_all_dectok(m, tok, splits, train_items, scope_items, device=device)
            arms[aname] = {"train": tlog, "eval": ev}
            es = ev["summary"]
            print(
                f"  [{aname:25s}] scope={es['scope_96']['overall']['verified_exact']}/96 both={es['scope_96_both_exact_pairs']}/48 "
                f"tr_ce={es['train_fit_dectok_ce']['mean_full_vocab_ce']:.4f} sc_ce={es['scope_96_dectok_ce']['mean_full_vocab_ce']:.4f} "
                f"other={es['other_80']['overall']['verified_exact']}/80 f240={es['fresh_240']['overall']['verified_exact']}/64 "
                f"r3={es['r3_roots_96']['overall']['verified_exact']}/96 greedy={es['greedy_schema_drift_8']['schema_valid']}/8",
                flush=True,
            )
            del m
            gc.collect()
            torch.cuda.empty_cache()

        v_ev, s_ev, p_ev = arms["scope_dectok_rlt_verified"]["eval"], arms["scope_dectok_rlt_shuffled"]["eval"], plain_rec["eval"]
        other_d = float(paired_summary(p_ev["rows"]["other_80"], v_ev["rows"]["other_80"])["delta_pp"])
        f240_d = float(paired_summary(p_ev["rows"]["fresh_240"], v_ev["rows"]["fresh_240"])["delta_pp"])
        r3_d = float(paired_summary(p_ev["rows"]["r3_roots_96"], v_ev["rows"]["r3_roots_96"])["delta_pp"])
        gr = evaluate_g_rlt_dectok(
            p_ev["rows"]["scope_96"], v_ev["rows"]["scope_96"], s_ev["rows"]["scope_96"],
            p_ev["summary"]["scope_96_both_exact_pairs"], v_ev["summary"]["scope_96_both_exact_pairs"],
            other_d, f240_d, r3_d,
        )
        rlt_rec = {"status": "COMPLETED", "arms": arms, "gate_g_rlt_dectok": gr}
        _write_json(rlt_p, rlt_rec)
        print(f"  [G_RLT_DECTOK] passed={gr['passed']} reasons={gr['reasons']}", flush=True)

    em_plain = _evalmath_receipt(
        out_dir, base_res["rows"]["scope_96"], plain_rec["eval"]["rows"]["scope_96"], base_res["rows"]["scope_96"],
        "dectok_plain_vs_sft_bridge",
    )
    em_rlt = None
    if rlt_rec.get("status") == "COMPLETED":
        em_rlt = _evalmath_receipt(
            out_dir,
            plain_rec["eval"]["rows"]["scope_96"],
            rlt_rec["arms"]["scope_dectok_rlt_verified"]["eval"]["rows"]["scope_96"],
            rlt_rec["arms"]["scope_dectok_rlt_shuffled"]["eval"]["rows"]["scope_96"],
            "dectok_rlt_verified_vs_plain",
        )
        gr = rlt_rec["gate_g_rlt_dectok"]
        verdict = {
            "verdict": "hold_ready_for_confirmation_review" if gr["passed"] else "hold_plain_binds_rlt_stopped",
            "promote": False,
            "g_plain_dectok_passed": True,
            "g_rlt_dectok_passed": bool(gr["passed"]),
            "reasons": gr["reasons"],
        }
    else:
        verdict = {
            "verdict": "stop",
            "promote": False,
            "g_plain_dectok_passed": False,
            "g_rlt_dectok_passed": False,
            "reasons": gp["reasons"],
        }

    manifest = {
        "schema": "distillfall.scope_rlt03_manifest.v1",
        "experiment_id": "BPD-RLT-03",
        "branch": "review/distillfall-scope-rlt-03",
        "worktree_head": _git_head(repo_root),
        "captured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parent_bridge_sha256": got_sha,
        "bpd_writes_enabled": False,
        "fuse13_enabled": False,
        "held_out_test_sealed": True,
        "stream_meta": stream_meta,
        "gate_g_plain_dectok": gp,
        "step2_status": rlt_rec["status"],
        "gate_g_rlt_dectok": rlt_rec.get("gate_g_rlt_dectok"),
        "evalmath_preflight_64108859": {"dectok_plain": em_plain, "dectok_rlt": em_rlt},
        "verdict": verdict,
        "wall_s": round(time.time() - t0, 2),
    }
    _write_json(out_dir / "run_manifest.json", manifest)
    print(f"=== [BPD-RLT-03 COMPLETE] verdict={verdict['verdict']} wall={manifest['wall_s']}s ===", flush=True)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "scope-rlt-03")
    ap.add_argument("--bridge-ckpt", type=Path, default=DEFAULT_BRIDGE_CKPT)
    args = ap.parse_args()
    run_scope_rlt03(args.out, bridge_ckpt=args.bridge_ckpt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
