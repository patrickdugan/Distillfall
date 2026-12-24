"""Authorized NDIF-only evaluation runner for NDIF-P2-02 (counterbalanced paired correctness).

Executes strictly via NDIF remote=True on thinkingmachines/Inkling-2-Mini (zero local weights,
zero local GPU, zero paid fallback, zero automatic leaderboard submission).

Stages:
  1. `dev_and_freeze`: Registers splits (if absent), runs ONE NDIF session over general_text (32),
     train_pairs (32 pairs = 64 2-step + 64 1-step), and dev_pairs (16 pairs = 32 prompts), fits
     all competing single-visit readout hypotheses (unsupervised Tuned Lens, O(d) Procrustes,
     GL(d) Woodbury Ridge, full-block Ridge, nonlinear RBF Kernel Ridge, shuffled-pair control)
     inside the NDIF session, selects ONE winning candidate & 10-visit Phase-2-legal schedule via
     the preregistered dev paired-correctness rule, and writes `dev_freeze_receipt.json` BEFORE
     opening `confirm_pairs`.
  2. `confirm`: Fails closed unless `dev_freeze_receipt.json` exists. Evaluates all frozen arms,
     banked NDIF-P2-01 baseline, matched controls, and cross-domain transfer fits (arith -> state,
     state -> arith) in a single-shot NDIF session on `confirm_pairs` (40 pairs = 80 prompts,
     28 with strictly unseen intermediate target tokens), writing `confirm_receipt.json`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import (
    BANKED_P2_01_VISITS,
    CAMPAIGN_ID,
    MODEL_ID,
    STARTER_VISITS,
)
from .benchmark import (
    canonical_json,
    generate_all_splits,
    sha256_text,
    verify_single_token_targets,
    write_frozen_registration,
)
from .general_text import GENERAL_TEXT_PREFIXES
from .scoring import (
    norm_token,
    paired_comparison_on_pairs,
    score_counterbalanced_pairs,
)

EXTRACT_VISITS: list[int] = [12, 16, 20, 24, 29, 32, 34, 35, 36, 39, 41, 43, 44, 45, 46, 47]

# Preregistered candidate 10-visit Phase-2-legal schedules (<= 10 ascending unique visits in 0..47)
CANDIDATE_SCHEDULES: dict[str, list[int]] = {
    "banked_p2_01": list(BANKED_P2_01_VISITS),                  # [12,16,24,29,35,36,39,41,43,45]
    "inter_coda_balanced": [20, 24, 29, 32, 35, 36, 39, 41, 43, 44],
    "inter_only_18_41": [16, 20, 24, 29, 32, 34, 35, 36, 39, 41],
    "starter_visits": list(STARTER_VISITS),                     # [12,24,34,35,36,43,44,45,46,47]
}


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_ndif_key(key_file: Path | None) -> str:
    env_k = os.environ.get("NDIF_API_KEY", "").strip()
    if env_k:
        return env_k
    if key_file is None:
        raise RuntimeError("Set NDIF_API_KEY in the environment or pass --key-file.")
    raw = key_file.read_text(encoding="utf-8-sig")
    m = re.search(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", raw)
    if not m:
        raise RuntimeError(f"No valid UUID NDIF API key found in {key_file}")
    return m.group(0)


def _visit_address(cfg, visit: int) -> tuple[int, int]:
    start, end, passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
    looped = end - start
    if visit < start:
        return visit, 0
    if visit < start + looped * passes:
        return start + (visit - start) % looped, (visit - start) // looped
    return visit - looped * (passes - 1), 0


def _retry_ndif(fn, label: str, max_attempts: int = 3):
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts:
                raise
            delay = 5.0 * attempt
            print(f"[ndif retry {attempt}/{max_attempts}] {label}: {type(exc).__name__}: {str(exc)[:180]} (sleep {delay}s)", flush=True)
            time.sleep(delay)
    raise last_exc


def _flatten_pairs(pairs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for p in pairs:
        for side in ("item_a", "item_b"):
            it = dict(p[side])
            it["pair_id"] = p["pair_id"]
            it["domain"] = p["domain"]
            it["family"] = p["family"]
            items.append(it)
    return items


def _prep_inputs(tok, texts: Sequence[str]):
    import torch

    out = []
    for s in texts:
        ids = tok(s, add_special_tokens=False)["input_ids"]
        out.append((
            {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)},
            len(ids) - 1,
        ))
    return out


def _run_ndif_fit_and_eval_session(
    model,
    tok,
    *,
    general_texts: Sequence[str],
    train_pairs: Sequence[Mapping[str, Any]],
    eval_pairs: Sequence[Mapping[str, Any]],
    visits: Sequence[int],
    arm_specs: Sequence[dict[str, Any]],
    label: str,
) -> dict[str, Any]:
    """Run ONE self-contained NDIF session:
      1. Forward pass on general_texts (with visit hooks + y_final),
      2. Forward pass on train_2step (visit hooks + y_final + final_top5),
      3. Fast unhooked forward pass on train_1step (y_final + final_top5 ONLY),
      4. Forward pass on eval_2step (visit hooks + final_top5),
      5. Closed-form single-visit probe fits on NDIF GPU + lm_head projection on eval_2step.

    Returns decoded readouts (`arm -> item_id -> [{layer, tokens}]`), continuous paired logit
    margins (`arm -> item_id -> {visit: [m_vs_contrast, m_vs_final]}`), behavioral solve checks,
    orthogonality checks, and wall-clock timing.
    """
    import torch

    cfg = model.config.text_config
    addresses = [_visit_address(cfg, v) for v in visits]

    train_items = _flatten_pairs(train_pairs)
    eval_items = _flatten_pairs(eval_pairs)

    gen_prep = _prep_inputs(tok, general_texts)
    tr2_prep = _prep_inputs(tok, [it["model_input"] for it in train_items])
    tr1_prep = _prep_inputs(tok, [it["step1_model_input"] for it in train_items])
    ev2_prep = _prep_inputs(tok, [it["model_input"] for it in eval_items])

    # Token IDs for continuous margin diagnostic on eval_items
    eval_tids = []
    for it in eval_items:
        tg = tok.encode(it["intermediate"], add_special_tokens=False)[0]
        tc = tok.encode(it["contrast_intermediate"], add_special_tokens=False)[0]
        tf = tok.encode(it["final"], add_special_tokens=False)[0]
        eval_tids.append((tg, tc, tf))

    # Domain masks over train_items (for cross-domain transfer arms)
    arith_idx = [i for i, it in enumerate(train_items) if it["domain"] == "arithmetic"]
    state_idx = [i for i, it in enumerate(train_items) if it["domain"] == "state_tracking"]
    # Swapped pair indices (item_a <-> item_b within each consecutive pair!)
    shuf_idx = [i + 1 if i % 2 == 0 else i - 1 for i in range(len(train_items))]

    t0 = time.monotonic()

    def _exec():
        with model.session(remote=True):
            llm = model.model.language_model

            def _rms(x):
                xf = x.float()
                return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6)

            def _orth(v, basis_rows):
                out = v.float().clone()
                if basis_rows.numel() == 0:
                    return out
                qs = []
                for k in range(basis_rows.shape[0]):
                    u = basis_rows[k].to(device=out.device, dtype=torch.float32)
                    for q in qs:
                        u = u - (u @ q) * q
                    n = u.norm()
                    if n > 1e-6:
                        q = u / n
                        qs.append(q)
                        out = out - (out @ q) * q
                return out

            def _ilb_core(h, B):
                m = int(B.shape[0])
                if m >= 2:
                    core = torch.cat([B[2:].to(h.device), h.unsqueeze(0)], dim=0)
                elif m == 1:
                    core = torch.cat([B.to(h.device), h.unsqueeze(0)], dim=0)
                else:
                    core = h.unsqueeze(0)
                mixed = _rms(core).mean(dim=0)
                if m > 0:
                    mixed = _orth(mixed, B[: min(2, m)].to(h.device))
                return mixed

            def _block_concat(h, B):
                # Concatenate RMS-normalized [b_0, ..., b_{m-1}, h] into single-visit feature vector
                if B.shape[0] > 0:
                    stk = torch.cat([B.to(h.device), h.unsqueeze(0)], dim=0)
                else:
                    stk = h.unsqueeze(0)
                return _rms(stk).reshape(-1)

            def _trace_with_visits(prepped, need_yfinal: bool, need_top5: bool):
                hs_all, ilbs_all, blks_all = [], [], []
                y_finals, top5s = [], []
                for tensors, pos in prepped:
                    with model.trace(tensors) as tracer:
                        per_v = []
                        for layer_idx, run_idx in addresses:
                            for _ in tracer.iter[run_idx]:
                                given = llm.layers[layer_idx].inputs[0]
                                per_v.append((given[0][0, pos].detach().clone(), given[1][0, pos].detach().clone()))
                        yf = llm.norm.inputs[0][0][0, pos].detach().clone() if need_yfinal else None
                        ft5 = model.output.logits[0, pos].float().topk(10).indices.cpu() if need_top5 else None
                    # Align everything cleanly to norm/head device right after trace
                    dev = yf.device if yf is not None else per_v[-1][0].device
                    vh, vi, vb = [], [], []
                    for h, B in per_v:
                        h_d = h.to(dev)
                        B_d = B.to(dev)
                        vh.append(h_d.float())
                        vi.append(_ilb_core(h_d, B_d).float())
                        vb.append(_block_concat(h_d, B_d).float())
                    hs_all.append(vh)
                    ilbs_all.append(vi)
                    blks_all.append(vb)
                    if need_yfinal:
                        y_finals.append(yf.float())
                    if need_top5:
                        top5s.append(ft5)
                return hs_all, ilbs_all, blks_all, y_finals, top5s

            # 1. Extract general_text (unsupervised Tuned Lens corpus)
            gen_h, gen_ilb, _, gen_yf, _ = _trace_with_visits(gen_prep, need_yfinal=True, need_top5=False)
            head_dev = gen_yf[0].device

            # 2. Extract train 2-step states
            tr_h, tr_ilb, tr_blk, _, tr2_top10 = _trace_with_visits(tr2_prep, need_yfinal=True, need_top5=True)

            # 3. Fast unhooked forward pass on train 1-step target subproblems (y_final + top10 only!)
            tr1_yf = []
            tr1_top10 = []
            for tensors, pos in tr1_prep:
                with model.trace(tensors):
                    yf = llm.norm.inputs[0][0][0, pos].detach().clone()
                    ft10 = model.output.logits[0, pos].float().topk(10).indices.cpu()
                tr1_yf.append(yf.to(head_dev).float())
                tr1_top10.append(ft10)

            # 4. Extract eval 2-step states
            ev_h, ev_ilb, ev_blk, _, ev2_top10 = _trace_with_visits(ev2_prep, need_yfinal=True, need_top5=True)

            Y_gen = _rms(torch.stack([y.to(head_dev) for y in gen_yf], dim=0))      # [N_gen, D]
            Y_tr1 = _rms(torch.stack([y.to(head_dev) for y in tr1_yf], dim=0))      # [N_tr, D]
            Y_tr1_shuf = Y_tr1[torch.tensor(shuf_idx, device=head_dev)]
            idx_arith_t = torch.tensor(arith_idx, device=head_dev)
            idx_state_t = torch.tensor(state_idx, device=head_dev)

            def _apply_procrustes(X_tr, Y_tr, X_ev, lam):
                Xtr = _rms(X_tr)
                Ytr = _rms(Y_tr)
                Xev = _rms(X_ev)
                n, d = Xtr.shape
                basis = torch.cat([Xtr.T, Ytr.T], dim=1)
                B, _ = torch.linalg.qr(basis, mode="reduced")
                r = B.shape[1]
                eye_r = torch.eye(r, dtype=torch.float32, device=Xtr.device)
                M_sub = ((Xtr @ B).T @ (Ytr @ B)) + float(lam) * eye_r
                U, _, Vh = torch.linalg.svd(M_sub, full_matrices=True)
                Q_sub = U @ Vh
                orth_err = (Q_sub.T @ Q_sub - eye_r).abs().max()
                # Apply Q = I + B (Q_sub - I) B^T directly to Xev in O(N_ev * D * r)
                delta = (Xev @ B) @ (Q_sub - eye_r) @ B.T
                return Xev + delta, orth_err

            def _apply_ridge(X_tr, Y_tr, X_ev, lam, identity_anchor: bool):
                Xtr = _rms(X_tr)
                Ytr = _rms(Y_tr)
                Xev = _rms(X_ev)
                n = Xtr.shape[0]
                xm = Xtr.mean(dim=0, keepdim=True)
                ym = Ytr.mean(dim=0, keepdim=True)
                Xc = Xtr - xm
                Yc = Ytr - ym
                gram = (Xc @ Xc.T) + float(lam) * torch.eye(n, dtype=torch.float32, device=Xtr.device)
                rhs = (Yc - Xc) if identity_anchor else Yc
                alpha = torch.linalg.solve(gram, rhs)  # [N, D]
                # Apply directly without forming D x D explicitly when identity_anchor=False (block stack)
                Xev_c = Xev - xm
                if identity_anchor:
                    return ym + Xev_c + (Xev_c @ Xc.T) @ alpha
                return ym + (Xev_c @ Xc.T) @ alpha

            def _apply_rbf(X_tr, Y_tr, X_ev, lam):
                Xtr = _rms(X_tr)
                Ytr = _rms(Y_tr)
                Xev = _rms(X_ev)
                n = Xtr.shape[0]
                d2_tr = torch.cdist(Xtr, Xtr, p=2.0).pow(2)
                nz = d2_tr[d2_tr > 1e-6]
                med = nz.median() if nz.numel() > 0 else torch.tensor(float(Xtr.shape[1]), device=Xtr.device)
                gamma = 1.0 / torch.clamp(med, min=1e-6)
                K_tr = torch.exp(-gamma * d2_tr)
                alpha = torch.linalg.solve(
                    K_tr + float(lam) * torch.eye(n, dtype=torch.float32, device=Xtr.device),
                    Ytr - Xtr,
                )
                d2_ev = torch.cdist(Xev, Xtr, p=2.0).pow(2)
                K_ev = torch.exp(-gamma * d2_ev)
                return Xev + K_ev @ alpha

            # 5. Evaluate every arm at every visit via model.lm_head(llm.norm(mapped))
            n_ev = len(ev2_prep)
            arm_top10_out = {spec["name"]: [] for spec in arm_specs}
            arm_margins_out = {spec["name"]: [] for spec in arm_specs}
            max_orth_err = torch.tensor(0.0, device=head_dev)

            tids_g = torch.tensor([x[0] for x in eval_tids], device=head_dev, dtype=torch.long)
            tids_c = torch.tensor([x[1] for x in eval_tids], device=head_dev, dtype=torch.long)
            tids_f = torch.tensor([x[2] for x in eval_tids], device=head_dev, dtype=torch.long)
            row_idx = torch.arange(n_ev, device=head_dev, dtype=torch.long)

            for vi in range(len(visits)):
                X_gen_h = torch.stack([gen_h[i][vi].to(head_dev) for i in range(len(gen_prep))], dim=0)
                X_gen_ilb = torch.stack([gen_ilb[i][vi].to(head_dev) for i in range(len(gen_prep))], dim=0)
                X_tr_h = torch.stack([tr_h[i][vi].to(head_dev) for i in range(len(tr2_prep))], dim=0)
                X_tr_ilb = torch.stack([tr_ilb[i][vi].to(head_dev) for i in range(len(tr2_prep))], dim=0)
                X_tr_blk = torch.stack([tr_blk[i][vi].to(head_dev) for i in range(len(tr2_prep))], dim=0)
                X_ev_h = torch.stack([ev_h[i][vi].to(head_dev) for i in range(n_ev)], dim=0)
                X_ev_ilb = torch.stack([ev_ilb[i][vi].to(head_dev) for i in range(n_ev)], dim=0)
                X_ev_blk = torch.stack([ev_blk[i][vi].to(head_dev) for i in range(n_ev)], dim=0)

                for spec in arm_specs:
                    kind = spec["kind"]
                    lam = float(spec.get("lam", 25.0))
                    if kind == "raw_h":
                        mapped = X_ev_h
                    elif kind == "ilb_core_orth01":
                        mapped = X_ev_ilb
                    elif kind == "tuned_lens_gen_h":
                        mapped = _apply_ridge(X_gen_h, Y_gen, X_ev_h, lam, identity_anchor=True)
                    elif kind == "tuned_lens_gen_ilb":
                        mapped = _apply_ridge(X_gen_ilb, Y_gen, X_ev_ilb, lam, identity_anchor=True)
                    elif kind == "procrustes_orth_h":
                        mapped, oe = _apply_procrustes(X_tr_h, Y_tr1, X_ev_h, lam)
                        max_orth_err = torch.maximum(max_orth_err, oe)
                    elif kind == "procrustes_orth_ilb":
                        mapped, oe = _apply_procrustes(X_tr_ilb, Y_tr1, X_ev_ilb, lam)
                        max_orth_err = torch.maximum(max_orth_err, oe)
                    elif kind == "ridge_linear_h":
                        mapped = _apply_ridge(X_tr_h, Y_tr1, X_ev_h, lam, identity_anchor=True)
                    elif kind == "ridge_linear_ilb":
                        mapped = _apply_ridge(X_tr_ilb, Y_tr1, X_ev_ilb, lam, identity_anchor=True)
                    elif kind == "ridge_linear_blocks":
                        mapped = _apply_ridge(X_tr_blk, Y_tr1, X_ev_blk, lam, identity_anchor=False)
                    elif kind == "rbf_kernel_ridge_h":
                        mapped = _apply_rbf(X_tr_h, Y_tr1, X_ev_h, lam)
                    elif kind == "shuffled_pair_ridge_h":
                        mapped = _apply_ridge(X_tr_h, Y_tr1_shuf, X_ev_h, lam, identity_anchor=True)
                    elif kind == "ridge_arith_only":
                        mapped = _apply_ridge(X_tr_h[idx_arith_t], Y_tr1[idx_arith_t], X_ev_h, lam, identity_anchor=True)
                    elif kind == "ridge_state_only":
                        mapped = _apply_ridge(X_tr_h[idx_state_t], Y_tr1[idx_state_t], X_ev_h, lam, identity_anchor=True)
                    elif kind == "procrustes_arith_only":
                        mapped, oe = _apply_procrustes(X_tr_h[idx_arith_t], Y_tr1[idx_arith_t], X_ev_h, lam)
                        max_orth_err = torch.maximum(max_orth_err, oe)
                    elif kind == "procrustes_state_only":
                        mapped, oe = _apply_procrustes(X_tr_h[idx_state_t], Y_tr1[idx_state_t], X_ev_h, lam)
                        max_orth_err = torch.maximum(max_orth_err, oe)
                    elif kind == "ridge_blocks_arith_only":
                        mapped = _apply_ridge(X_tr_blk[idx_arith_t], Y_tr1[idx_arith_t], X_ev_blk, lam, identity_anchor=False)
                    elif kind == "ridge_blocks_state_only":
                        mapped = _apply_ridge(X_tr_blk[idx_state_t], Y_tr1[idx_state_t], X_ev_blk, lam, identity_anchor=False)
                    else:
                        raise ValueError(f"Unknown arm kind: {kind}")

                    logits = model.lm_head(llm.norm(mapped.to(torch.bfloat16))).float()
                    arm_top10_out[spec["name"]].append(logits.topk(10, dim=-1).indices.cpu())
                    m_gc = logits[row_idx, tids_g] - logits[row_idx, tids_c]
                    m_gf = logits[row_idx, tids_g] - logits[row_idx, tids_f]
                    arm_margins_out[spec["name"]].append(torch.stack([m_gc, m_gf], dim=-1).cpu())

            packed = {
                "tr2_top10": torch.stack(tr2_top10, dim=0),
                "tr1_top10": torch.stack(tr1_top10, dim=0),
                "ev2_top10": torch.stack(ev2_top10, dim=0),
                "arm_top10": {k: torch.stack(v, dim=0) for k, v in arm_top10_out.items()},   # [V, N_ev, 10]
                "arm_margins": {k: torch.stack(v, dim=0) for k, v in arm_margins_out.items()},  # [V, N_ev, 2]
                "max_orth_err": max_orth_err.cpu(),
            }
            saved = packed.save()
        return saved

    res = _retry_ndif(_exec, label)
    wall_s = round(time.monotonic() - t0, 2)

    # Decode behavioral solve rates
    def _solve_map(items_list, top10_tensor, target_key: str) -> dict[str, bool]:
        out = {}
        for i, it in enumerate(items_list):
            top1_tok = tok.decode([int(top10_tensor[i, 0].item())])
            out[it["id"]] = (norm_token(top1_tok) == norm_token(it[target_key]))
        return out

    tr2_solved = _solve_map(train_items, res["tr2_top10"], "final")
    tr1_solved = _solve_map(train_items, res["tr1_top10"], "intermediate")
    ev2_solved = _solve_map(eval_items, res["ev2_top10"], "final")

    # Decode readouts & margins per arm
    readouts_by_arm: dict[str, dict[str, list[dict[str, Any]]]] = {}
    margins_by_arm: dict[str, dict[str, dict[int, list[float]]]] = {}
    for spec in arm_specs:
        aname = spec["name"]
        t10_v = res["arm_top10"][aname]    # [V, N_ev, 10]
        mar_v = res["arm_margins"][aname]  # [V, N_ev, 2]
        ro_map: dict[str, list[dict[str, Any]]] = {}
        m_map: dict[str, dict[int, list[float]]] = {}
        for i, it in enumerate(eval_items):
            iid = it["id"]
            ro_map[iid] = [
                {"layer": int(visits[vi]), "tokens": [tok.decode([int(tid)]) for tid in t10_v[vi, i].tolist()]}
                for vi in range(len(visits))
            ]
            m_map[iid] = {
                int(visits[vi]): [round(float(mar_v[vi, i, 0].item()), 4), round(float(mar_v[vi, i, 1].item()), 4)]
                for vi in range(len(visits))
            }
        readouts_by_arm[aname] = ro_map
        margins_by_arm[aname] = m_map

    # Final-pass output oracle readout (repeats exact final_top10 at Coda visits 43..47)
    oracle_ro: dict[str, list[dict[str, Any]]] = {}
    for i, it in enumerate(eval_items):
        ftoks = [tok.decode([int(tid)]) for tid in res["ev2_top10"][i].tolist()]
        oracle_ro[it["id"]] = [{"layer": v, "tokens": ftoks} for v in visits]
    readouts_by_arm["final_pass_output_oracle"] = oracle_ro

    return {
        "wall_s": wall_s,
        "ndif_requests": 1,
        "n_traces": len(gen_prep) + len(tr2_prep) + len(tr1_prep) + len(ev2_prep),
        "max_procrustes_orth_err": round(float(res["max_orth_err"].item()), 6),
        "behavioral": {
            "train_2step_top1_acc": round(sum(tr2_solved.values()) / max(1, len(tr2_solved)), 4),
            "train_1step_top1_acc": round(sum(tr1_solved.values()) / max(1, len(tr1_solved)), 4),
            "eval_2step_top1_acc": round(sum(ev2_solved.values()) / max(1, len(ev2_solved)), 4),
            "eval_2step_both_solved_pairs": sum(
                1 for p in eval_pairs if ev2_solved[p["item_a"]["id"]] and ev2_solved[p["item_b"]["id"]]
            ),
            "eval_2step_total_pairs": len(eval_pairs),
            "eval_solved_by_id": ev2_solved,
            "eval_by_family_top1_acc": {
                fam: round(
                    sum(ev2_solved[it["id"]] for it in eval_items if it["family"] == fam)
                    / max(1, sum(1 for it in eval_items if it["family"] == fam)),
                    4,
                )
                for fam in sorted({it["family"] for it in eval_items})
            },
        },
        "readouts_by_arm": readouts_by_arm,
        "margins_by_arm": margins_by_arm,
    }


def _summarize_continuous_pair_margins(
    pairs: Sequence[Mapping[str, Any]],
    margins_by_id: Mapping[str, Mapping[int, Sequence[float]]],
    visits: Sequence[int],
) -> dict[str, Any]:
    """Continuous paired logit-margin sensitivity diagnostic (strictly separate from top-10 paired correctness)."""
    per_v = {}
    for v in visits:
        pos = 0
        deltas = []
        for p in pairs:
            ma = float(margins_by_id[p["item_a"]["id"]][v][0])
            mb = float(margins_by_id[p["item_b"]["id"]][v][0])
            d = 0.5 * (ma + mb)
            deltas.append(d)
            if d > 0:
                pos += 1
        per_v[str(v)] = {
            "pair_margin_pos_rate": round(pos / max(1, len(pairs)), 4),
            "mean_pair_margin_nats": round(sum(deltas) / max(1, len(deltas)), 4),
        }
    inter_vs = [v for v in visits if 18 <= v <= 41]
    mean_inter_pos = round(sum(per_v[str(v)]["pair_margin_pos_rate"] for v in inter_vs) / max(1, len(inter_vs)), 4)
    mean_inter_nats = round(sum(per_v[str(v)]["mean_pair_margin_nats"] for v in inter_vs) / max(1, len(inter_vs)), 4)
    return {
        "mean_inter_18_41_pair_margin_pos_rate": mean_inter_pos,
        "mean_inter_18_41_margin_nats": mean_inter_nats,
        "by_visit": per_v,
    }


def run_stage1_dev_and_freeze(out_dir: Path, key_file: Path | None) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from nnsight import CONFIG, LanguageModel

    api_key = load_ndif_key(key_file)
    CONFIG.set_default_api_key(api_key)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    splits = generate_all_splits()
    verify_single_token_targets(splits, tok)
    if not (out_dir / "experiment_registration.json").exists():
        write_frozen_registration(out_dir, splits)

    # Full dev sweep of hypotheses & regularizers (confirm is NOT opened here!)
    dev_arm_specs = [
        {"name": "logit_lens", "kind": "raw_h"},
        {"name": "ilb_core_orth01", "kind": "ilb_core_orth01"},
        {"name": "tuned_lens_gen_h", "kind": "tuned_lens_gen_h", "lam": 25.0},
        {"name": "tuned_lens_gen_ilb", "kind": "tuned_lens_gen_ilb", "lam": 25.0},
        {"name": "procrustes_orth_h_lam5", "kind": "procrustes_orth_h", "lam": 5.0},
        {"name": "procrustes_orth_h_lam25", "kind": "procrustes_orth_h", "lam": 25.0},
        {"name": "procrustes_orth_h_lam100", "kind": "procrustes_orth_h", "lam": 100.0},
        {"name": "procrustes_orth_ilb_lam5", "kind": "procrustes_orth_ilb", "lam": 5.0},
        {"name": "procrustes_orth_ilb_lam25", "kind": "procrustes_orth_ilb", "lam": 25.0},
        {"name": "ridge_linear_h_lam5", "kind": "ridge_linear_h", "lam": 5.0},
        {"name": "ridge_linear_h_lam25", "kind": "ridge_linear_h", "lam": 25.0},
        {"name": "ridge_linear_h_lam100", "kind": "ridge_linear_h", "lam": 100.0},
        {"name": "ridge_linear_ilb_lam5", "kind": "ridge_linear_ilb", "lam": 5.0},
        {"name": "ridge_linear_ilb_lam25", "kind": "ridge_linear_ilb", "lam": 25.0},
        {"name": "ridge_linear_blocks_lam25", "kind": "ridge_linear_blocks", "lam": 25.0},
        {"name": "ridge_linear_blocks_lam100", "kind": "ridge_linear_blocks", "lam": 100.0},
        {"name": "rbf_kernel_ridge_h_lam0p5", "kind": "rbf_kernel_ridge_h", "lam": 0.5},
        {"name": "rbf_kernel_ridge_h_lam2p0", "kind": "rbf_kernel_ridge_h", "lam": 2.0},
        {"name": "shuffled_pair_ridge_control", "kind": "shuffled_pair_ridge_h", "lam": 25.0},
    ]

    print(f"[Stage 1] Running NDIF dev session on general_text(32) + train(32 pairs) + dev(16 pairs)...", flush=True)
    model = LanguageModel(MODEL_ID)
    ndif_res = _run_ndif_fit_and_eval_session(
        model,
        tok,
        general_texts=GENERAL_TEXT_PREFIXES[:32],
        train_pairs=splits["train"],
        eval_pairs=splits["dev"],
        visits=EXTRACT_VISITS,
        arm_specs=dev_arm_specs,
        label="stage1_dev_and_freeze",
    )
    print(
        f"[Stage 1] NDIF done in {ndif_res['wall_s']}s | behavioral solve: "
        f"tr2={ndif_res['behavioral']['train_2step_top1_acc']} tr1={ndif_res['behavioral']['train_1step_top1_acc']} "
        f"dev2={ndif_res['behavioral']['eval_2step_top1_acc']} | max_orth_err={ndif_res['max_procrustes_orth_err']}",
        flush=True,
    )

    ev_solved = ndif_res["behavioral"]["eval_solved_by_id"]

    # Score every (arm, schedule) on dev_pairs
    dev_grid: dict[str, dict[str, Any]] = {}
    selectable_candidates = []
    excluded_from_selection = {"logit_lens", "ilb_core_orth01", "shuffled_pair_ridge_control", "final_pass_output_oracle"}

    for aname, ro_map in ndif_res["readouts_by_arm"].items():
        dev_grid[aname] = {}
        for sname, sched in CANDIDATE_SCHEDULES.items():
            sc = score_counterbalanced_pairs(
                splits["dev"], ro_map, allowed_visits=sched, behavioral_solved_by_id=ev_solved
            )
            # Preregistered dev selection objective
            obj = round(0.5 * sc["pair_correct_rate"] + 0.5 * sc["inter_18_41_pair_correct_rate"], 4)
            compact = {k: v for k, v in sc.items() if k != "pairs"}
            compact["dev_paired_score"] = obj
            dev_grid[aname][sname] = compact
            if aname not in excluded_from_selection:
                selectable_candidates.append({
                    "arm_name": aname,
                    "schedule_name": sname,
                    "visits": list(sched),
                    "dev_paired_score": obj,
                    "pair_correct_rate": sc["pair_correct_rate"],
                    "inter_18_41_pair_correct_rate": sc["inter_18_41_pair_correct_rate"],
                    "inter_18_41_line_recall": sc["inter_18_41_line_recall"],
                    "mean_final_decoy_vote_rate": sc["mean_final_decoy_vote_rate"],
                })

    # Rank strictly by preregistered dev selection rule
    selectable_candidates.sort(
        key=lambda r: (
            r["dev_paired_score"],
            r["inter_18_41_line_recall"],
            -r["mean_final_decoy_vote_rate"],
        ),
        reverse=True,
    )
    winner = selectable_candidates[0]
    winner_spec = next(s for s in dev_arm_specs if s["name"] == winner["arm_name"])

    # Also pick best lam per hypothesis family on dev (so confirm compares best-of-each-hypothesis cleanly!)
    family_groups = {
        "procrustes_orth_h": ["procrustes_orth_h_lam5", "procrustes_orth_h_lam25", "procrustes_orth_h_lam100"],
        "procrustes_orth_ilb": ["procrustes_orth_ilb_lam5", "procrustes_orth_ilb_lam25"],
        "ridge_linear_h": ["ridge_linear_h_lam5", "ridge_linear_h_lam25", "ridge_linear_h_lam100"],
        "ridge_linear_ilb": ["ridge_linear_ilb_lam5", "ridge_linear_ilb_lam25"],
        "ridge_linear_blocks": ["ridge_linear_blocks_lam25", "ridge_linear_blocks_lam100"],
        "rbf_kernel_ridge_h": ["rbf_kernel_ridge_h_lam0p5", "rbf_kernel_ridge_h_lam2p0"],
    }
    best_lam_by_family = {}
    win_sched = winner["schedule_name"]
    for fam_key, members in family_groups.items():
        best_m = max(
            members,
            key=lambda m: (
                dev_grid[m][win_sched]["dev_paired_score"],
                dev_grid[m][win_sched]["inter_18_41_line_recall"],
                -dev_grid[m][win_sched]["mean_final_decoy_vote_rate"],
            ),
        )
        best_lam_by_family[fam_key] = float(next(s for s in dev_arm_specs if s["name"] == best_m)["lam"])

    # Continuous margin summaries on dev
    dev_margins = {
        aname: _summarize_continuous_pair_margins(splits["dev"], mmap, EXTRACT_VISITS)
        for aname, mmap in ndif_res["margins_by_arm"].items()
    }

    receipt: dict[str, Any] = {
        "schema": "distillfall.ndif_p2_02.dev_freeze_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "captured_utc": _utc_now(),
        "cost": {
            "wall_s": ndif_res["wall_s"],
            "ndif_requests": ndif_res["ndif_requests"],
            "n_traces": ndif_res["n_traces"],
            "extra_weights_bytes": 0,
            "paid_api_usd": 0.0,
        },
        "max_procrustes_orth_err": ndif_res["max_procrustes_orth_err"],
        "behavioral": {k: v for k, v in ndif_res["behavioral"].items() if k != "eval_solved_by_id"},
        "frozen_candidate": {
            "arm_name": winner["arm_name"],
            "kind": winner_spec["kind"],
            "lam": float(winner_spec.get("lam", 25.0)),
            "schedule_name": winner["schedule_name"],
            "visits": winner["visits"],
            "dev_paired_score": winner["dev_paired_score"],
            "dev_pair_correct_rate": winner["pair_correct_rate"],
            "dev_inter_18_41_pair_correct_rate": winner["inter_18_41_pair_correct_rate"],
            "frozen_before_confirm_utc": _utc_now(),
        },
        "frozen_best_lam_by_hypothesis": best_lam_by_family,
        "top_10_dev_candidates": selectable_candidates[:10],
        "dev_grid": dev_grid,
        "dev_continuous_margins": dev_margins,
    }
    receipt["receipt_sha256"] = sha256_text(canonical_json(receipt))
    (out_dir / "dev_freeze_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 1] FROZEN CANDIDATE: {receipt['frozen_candidate']}", flush=True)
    return receipt


def run_stage2_confirm(out_dir: Path, key_file: Path | None) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from nnsight import CONFIG, LanguageModel

    freeze_path = out_dir / "dev_freeze_receipt.json"
    if not freeze_path.exists():
        raise RuntimeError("Missing dev_freeze_receipt.json! Must freeze on dev BEFORE opening confirm.")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    fc = freeze["frozen_candidate"]
    best_lams = freeze["frozen_best_lam_by_hypothesis"]
    frozen_visits = list(fc["visits"])

    api_key = load_ndif_key(key_file)
    CONFIG.set_default_api_key(api_key)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    splits = generate_all_splits()
    verify_single_token_targets(splits, tok)

    # Confirm compares ALL hypotheses cleanly at their dev-frozen regularizers + cross-domain transfer
    confirm_arm_specs = [
        {"name": "logit_lens", "kind": "raw_h"},
        {"name": "ilb_core_orth01", "kind": "ilb_core_orth01"},
        {"name": "tuned_lens_gen_h", "kind": "tuned_lens_gen_h", "lam": 25.0},
        {"name": "tuned_lens_gen_ilb", "kind": "tuned_lens_gen_ilb", "lam": 25.0},
        {"name": "procrustes_orth_h", "kind": "procrustes_orth_h", "lam": best_lams["procrustes_orth_h"]},
        {"name": "procrustes_orth_ilb", "kind": "procrustes_orth_ilb", "lam": best_lams["procrustes_orth_ilb"]},
        {"name": "ridge_linear_h", "kind": "ridge_linear_h", "lam": best_lams["ridge_linear_h"]},
        {"name": "ridge_linear_ilb", "kind": "ridge_linear_ilb", "lam": best_lams["ridge_linear_ilb"]},
        {"name": "ridge_linear_blocks", "kind": "ridge_linear_blocks", "lam": best_lams["ridge_linear_blocks"]},
        {"name": "rbf_kernel_ridge_h", "kind": "rbf_kernel_ridge_h", "lam": best_lams["rbf_kernel_ridge_h"]},
        {"name": "shuffled_pair_ridge_control", "kind": "shuffled_pair_ridge_h", "lam": best_lams["ridge_linear_h"]},
        # Cross-domain transfer (train on ONE domain only -> evaluate on the OTHER domain!)
        {"name": "ridge_arith_only", "kind": "ridge_arith_only", "lam": best_lams["ridge_linear_h"]},
        {"name": "ridge_state_only", "kind": "ridge_state_only", "lam": best_lams["ridge_linear_h"]},
        {"name": "procrustes_arith_only", "kind": "procrustes_arith_only", "lam": best_lams["procrustes_orth_h"]},
        {"name": "procrustes_state_only", "kind": "procrustes_state_only", "lam": best_lams["procrustes_orth_h"]},
        {"name": "ridge_blocks_arith_only", "kind": "ridge_blocks_arith_only", "lam": best_lams["ridge_linear_blocks"]},
        {"name": "ridge_blocks_state_only", "kind": "ridge_blocks_state_only", "lam": best_lams["ridge_linear_blocks"]},
    ]
    # Also ensure exact frozen_candidate kind+lam is explicitly named `frozen_candidate`
    confirm_arm_specs.append({
        "name": "frozen_candidate",
        "kind": fc["kind"],
        "lam": float(fc["lam"]),
    })

    print(
        f"[Stage 2] Running ONE-SHOT frozen NDIF confirm on 40 counterbalanced pairs (80 prompts) "
        f"for frozen candidate {fc['arm_name']} @ {frozen_visits}...",
        flush=True,
    )
    model = LanguageModel(MODEL_ID)
    ndif_res = _run_ndif_fit_and_eval_session(
        model,
        tok,
        general_texts=GENERAL_TEXT_PREFIXES[:32],
        train_pairs=splits["train"],
        eval_pairs=splits["confirm"],
        visits=EXTRACT_VISITS,
        arm_specs=confirm_arm_specs,
        label="stage2_frozen_confirm",
    )
    print(
        f"[Stage 2] NDIF confirm done in {ndif_res['wall_s']}s | confirm behavioral top-1: "
        f"{ndif_res['behavioral']['eval_2step_top1_acc']} "
        f"({ndif_res['behavioral']['eval_2step_both_solved_pairs']}/{ndif_res['behavioral']['eval_2step_total_pairs']} pairs both solved)",
        flush=True,
    )

    ev_solved = ndif_res["behavioral"]["eval_solved_by_id"]
    ro = ndif_res["readouts_by_arm"]

    # Score all arms under matched frozen 10-visit schedule + banked/starter baselines at their canonical schedules
    scored_full: dict[str, dict[str, Any]] = {}
    scored_full["logit_lens_starter"] = score_counterbalanced_pairs(
        splits["confirm"], ro["logit_lens"], allowed_visits=STARTER_VISITS, behavioral_solved_by_id=ev_solved
    )
    scored_full["logit_lens_matched"] = score_counterbalanced_pairs(
        splits["confirm"], ro["logit_lens"], allowed_visits=frozen_visits, behavioral_solved_by_id=ev_solved
    )
    scored_full["ilb_core_orth01_banked"] = score_counterbalanced_pairs(
        splits["confirm"], ro["ilb_core_orth01"], allowed_visits=BANKED_P2_01_VISITS, behavioral_solved_by_id=ev_solved
    )
    scored_full["ilb_core_orth01_matched"] = score_counterbalanced_pairs(
        splits["confirm"], ro["ilb_core_orth01"], allowed_visits=frozen_visits, behavioral_solved_by_id=ev_solved
    )
    for aname in (
        "frozen_candidate",
        "tuned_lens_gen_h",
        "tuned_lens_gen_ilb",
        "procrustes_orth_h",
        "procrustes_orth_ilb",
        "ridge_linear_h",
        "ridge_linear_ilb",
        "ridge_linear_blocks",
        "rbf_kernel_ridge_h",
        "shuffled_pair_ridge_control",
        "final_pass_output_oracle",
        "ridge_arith_only",
        "ridge_state_only",
        "procrustes_arith_only",
        "procrustes_state_only",
        "ridge_blocks_arith_only",
        "ridge_blocks_state_only",
    ):
        scored_full[aname] = score_counterbalanced_pairs(
            splits["confirm"], ro[aname], allowed_visits=frozen_visits, behavioral_solved_by_id=ev_solved
        )

    # Exact pair-level McNemar & paired bootstrap 95% CIs vs key controls
    fc_rows = scored_full["frozen_candidate"]["pairs"]
    paired_comparisons = {
        "frozen_vs_banked_ilb": paired_comparison_on_pairs(fc_rows, scored_full["ilb_core_orth01_banked"]["pairs"]),
        "frozen_vs_ilb_matched": paired_comparison_on_pairs(fc_rows, scored_full["ilb_core_orth01_matched"]["pairs"]),
        "frozen_vs_logit_matched": paired_comparison_on_pairs(fc_rows, scored_full["logit_lens_matched"]["pairs"]),
        "frozen_vs_logit_starter": paired_comparison_on_pairs(fc_rows, scored_full["logit_lens_starter"]["pairs"]),
        "frozen_vs_tuned_lens_gen": paired_comparison_on_pairs(fc_rows, scored_full["tuned_lens_gen_h"]["pairs"]),
        "frozen_vs_procrustes_orth_h": paired_comparison_on_pairs(fc_rows, scored_full["procrustes_orth_h"]["pairs"]),
        "frozen_vs_ridge_linear_h": paired_comparison_on_pairs(fc_rows, scored_full["ridge_linear_h"]["pairs"]),
        "frozen_vs_rbf_kernel_ridge_h": paired_comparison_on_pairs(fc_rows, scored_full["rbf_kernel_ridge_h"]["pairs"]),
        "frozen_vs_shuffled_pair_control": paired_comparison_on_pairs(
            fc_rows, scored_full["shuffled_pair_ridge_control"]["pairs"]
        ),
        "frozen_vs_final_output_oracle": paired_comparison_on_pairs(
            fc_rows, scored_full["final_pass_output_oracle"]["pairs"]
        ),
    }

    # Explicit cross-domain transfer matrix (out-of-domain ONLY!)
    cross_domain_transfer = {
        "ridge_train_arith_eval_state": scored_full["ridge_arith_only"]["by_domain"]["state_tracking"],
        "ridge_train_state_eval_arith": scored_full["ridge_state_only"]["by_domain"]["arithmetic"],
        "procrustes_train_arith_eval_state": scored_full["procrustes_arith_only"]["by_domain"]["state_tracking"],
        "procrustes_train_state_eval_arith": scored_full["procrustes_state_only"]["by_domain"]["arithmetic"],
        "ridge_blocks_train_arith_eval_state": scored_full["ridge_blocks_arith_only"]["by_domain"]["state_tracking"],
        "ridge_blocks_train_state_eval_arith": scored_full["ridge_blocks_state_only"]["by_domain"]["arithmetic"],
    }

    # Preregistered 6-gate qualification evaluation
    fc_sum = scored_full["frozen_candidate"]
    gates = {
        "beats_banked_ilb_on_confirm_pair_correct_rate": (
            fc_sum["pair_correct_rate"] > scored_full["ilb_core_orth01_banked"]["pair_correct_rate"]
        ),
        "beats_logit_matched_on_confirm_pair_correct_rate": (
            fc_sum["pair_correct_rate"] > scored_full["logit_lens_matched"]["pair_correct_rate"]
        ),
        "nonzero_inter_18_41_pair_correct_rate": fc_sum["inter_18_41_pair_correct"] > 0,
        "beats_shuffled_pair_control_on_confirm_pair_correct_rate": (
            fc_sum["pair_correct_rate"] > scored_full["shuffled_pair_ridge_control"]["pair_correct_rate"]
        ),
        "beats_final_pass_output_oracle": (
            fc_sum["pair_correct_rate"] > scored_full["final_pass_output_oracle"]["pair_correct_rate"]
        ),
        "generalizes_nonzero_to_unseen_intermediate_values": (
            fc_sum.get("unseen_intermediate_subset", {}).get("pair_correct", 0) > 0
        ),
    }
    verdict = "QUALIFIED_PAIRED_FIDELITY" if all(gates.values()) else "HOLD_BELOW_PAIRED_FIDELITY_GATE"

    confirm_margins = {
        aname: _summarize_continuous_pair_margins(splits["confirm"], mmap, EXTRACT_VISITS)
        for aname, mmap in ndif_res["margins_by_arm"].items()
    }

    receipt: dict[str, Any] = {
        "schema": "distillfall.ndif_p2_02.confirm_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "captured_utc": _utc_now(),
        "dev_freeze_receipt_sha256": freeze["receipt_sha256"],
        "frozen_candidate": fc,
        "frozen_best_lam_by_hypothesis": best_lams,
        "cost": {
            "wall_s": ndif_res["wall_s"],
            "ndif_requests": ndif_res["ndif_requests"],
            "n_traces": ndif_res["n_traces"],
            "extra_weights_bytes": 0,
            "paid_api_usd": 0.0,
        },
        "max_procrustes_orth_err": ndif_res["max_procrustes_orth_err"],
        "behavioral": {k: v for k, v in ndif_res["behavioral"].items() if k != "eval_solved_by_id"},
        "confirm_summaries": {k: {kk: vv for kk, vv in v.items() if kk != "pairs"} for k, v in scored_full.items()},
        "confirm_per_pair_key_arms": {
            k: scored_full[k]["pairs"]
            for k in (
                "frozen_candidate",
                "ilb_core_orth01_banked",
                "logit_lens_matched",
                "tuned_lens_gen_h",
                "procrustes_orth_h",
                "ridge_linear_h",
                "ridge_linear_blocks",
                "rbf_kernel_ridge_h",
                "shuffled_pair_ridge_control",
            )
        },
        "paired_confirm_comparisons": paired_comparisons,
        "cross_domain_transfer": cross_domain_transfer,
        "confirm_continuous_margins": confirm_margins,
        "qualification_gate": gates,
        "verdict": verdict,
    }
    receipt["receipt_sha256"] = sha256_text(canonical_json(receipt))
    (out_dir / "confirm_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 2] VERDICT: {verdict} ({sum(gates.values())}/{len(gates)} gates)", flush=True)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="NDIF-P2-02 counterbalanced paired-correctness runner")
    parser.add_argument("--stage", required=True, choices=["dev_and_freeze", "confirm"])
    parser.add_argument("--out-dir", type=Path, default=Path("runs/ndif-p2-02"))
    parser.add_argument("--key-file", type=Path, default=None)
    args = parser.parse_args()
    if args.stage == "dev_and_freeze":
        run_stage1_dev_and_freeze(args.out_dir, args.key_file)
    elif args.stage == "confirm":
        run_stage2_confirm(args.out_dir, args.key_file)


if __name__ == "__main__":
    main()
