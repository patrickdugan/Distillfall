"""PG-RWS-01 Pillar 3: Theta-1B Supervisor Test Across Sibling TRM Checkpoints (NOT a fourth voice!).

Tests whether Theta-1B's weight-space latent embeddings (computed live on AMD Ryzen AI XDNA2 NPU,
0 MiB GPU VRAM, paired with Qwen3-Embedding-8B NPU LAPE conditioning) can select a useful prior
BPD intervention from a verified training bank for a held-out sibling TRM checkpoint exhibiting
a concrete failure mode (repeatedly resurfacing superseded/stale evidence).

Protocol:
  - RLT stays the within-run feedback layer (logged separately; does not alter supervisor selection).
  - Concrete failure: raw TRM sibling checkpoints trained on stale-contaminated slices repeatedly
    resurface superseded records (`stale_pre`).
  - Bank of 6 BPD interventions fitted strictly on `train` roots (zero dev/test leakage!):
      1. `bpd_stale_head_orth`    : rank-1 orthogonal suppression of stale direction in `head.weight`
      2. `bpd_stale_inproj_orth`  : rank-1 orthogonal suppression of stale direction in `in_proj.weight`
      3. `bpd_stale_ff2_orth`     : rank-1 orthogonal suppression of stale direction in `ff2.weight`
      4. `bpd_gate_damp_075`      : recurrent loop-gate weight damping (`gate_proj.weight *= 0.75`)
      5. `bpd_joint_stale_scope`  : joint stale-direction removal (`head` + `in_proj`) + scope boost
      6. `noop_identity`          : leave clean checkpoint untouched
  - Selectors fit ONLY on the 5 training sibling checkpoints, evaluated on 3 strictly HELD-OUT siblings:
      1. `random_selection`         (exact expectation over uniform random pick from 5 train siblings)
      2. `nearest_lineage`          (training metadata distance: stale_bias, steps, subset_frac, noise)
      3. `nearest_weight_cosine`    (raw flattened parameter vector cosine similarity)
      4. `activation_stats_baseline`(mean/std/max/skew/stale-margin stats on train roots)
      5. `theta_1b_weight_embed`    (live AMD XDNA2 `theta-1b-npu` encoder latent cosine similarity!)
  - Validation on held-out siblings:
      - Shifted-visit replay (`loops = 1, 2, 3`)
      - Matched sham patch (identical target layer, rank, and Frobenius norm, orthogonal random direction!)
      - Exact counts of `recovered_decisions` AND `clean_cases_broken`!
  - Strict stop rule: if Theta cannot ingest weights cleanly without lossy conversion OR cannot
    beat the simple selectors, record honestly and emit NO-GO. Do NOT generalize to LDT/CGRT yet.
"""

from __future__ import annotations

import copy
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from pg_recursive_ws.dataset import gate_and_verify_episode, load_splits
from pg_recursive_ws.paired_benchmark import (
    TRMWorkspaceRanker,
    _infer_action_from_ev_logits,
    extract_workspace_tensors,
)

THETA_NPU_DIR = Path(os.environ.get("THETA_NPU_DIR", "npu_models/theta-1b-npu"))
QWEN_EMBED_DIR = Path(os.environ.get("QWEN_EMBED_DIR", "npu_models/qwen3-embedding-8b-npu"))
NPU_DELI_PATH = Path(os.environ.get(
    "NPU_DELI_PATH",
    str(Path(__file__).resolve().parents[2] / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine"),
))
FLM_DIR = Path(os.environ.get(
    "NPU_DELI_FLM_DIR",
    str(Path(__file__).resolve().parents[2] / "bonsai-npu-runner" / "flm-bin" / "extracted"),
))


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _eval_sibling(
    model: TRMWorkspaceRanker,
    items: Sequence[tuple[dict[str, Any], torch.Tensor, torch.Tensor, list[str]]],
    *,
    loops_override: int | None = None,
) -> list[dict[str, Any]]:
    model.eval()
    rows = []
    with torch.no_grad():
        for ep, _ws, cands, cids in items:
            logits, _ = model.forward_with_acts(cands, loops_override=loops_override)
            act, evs, _ = _infer_action_from_ev_logits(ep, logits, cids, raw_mode=True)
            reopened = ep["evicted_turn_text"] if act == "reopen_exact_turn" else None
            ver = gate_and_verify_episode(ep, act, evs, reopened_text=reopened)
            # Track raw (pre-gate) correct selection for measuring exact recoveries & breaks!
            raw_ok = (act == ep["gold_action"]) and (
                (evs == ep["gold_evidence_ids"]) if ep["gold_evidence_ids"] else (len(evs) == 0)
            )
            rows.append({
                "root_id": ep["root_id"],
                "family": ep["family"],
                "raw_ok": bool(raw_ok),
                "stale_pre": bool(ver["stale_pre"]),
                "verified_pass": bool(ver["verified_pass"]),
                "rlt_step_reward": (1.0 if raw_ok else (-1.0 if ver["stale_pre"] else 0.0)),
            })
    return rows


def _compare_eval(base_rows: Sequence[dict[str, Any]], patched_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    recovered = sum(1 for b, p in zip(base_rows, patched_rows) if (not b["raw_ok"]) and p["raw_ok"])
    broken = sum(1 for b, p in zip(base_rows, patched_rows) if b["raw_ok"] and (not p["raw_ok"]))
    stale_before = sum(1 for b in base_rows if b["stale_pre"])
    stale_after = sum(1 for p in patched_rows if p["stale_pre"])
    raw_before = sum(1 for b in base_rows if b["raw_ok"])
    raw_after = sum(1 for p in patched_rows if p["raw_ok"])
    rlt_before = sum(b["rlt_step_reward"] for b in base_rows)
    rlt_after = sum(p["rlt_step_reward"] for p in patched_rows)
    return {
        "raw_before": raw_before,
        "raw_after": raw_after,
        "recovered_decisions": recovered,
        "clean_cases_broken": broken,
        "net_recovered": recovered - broken,
        "stale_pre_before": stale_before,
        "stale_pre_after": stale_after,
        "stale_reduced": stale_before - stale_after,
        "rlt_reward_before": round(rlt_before, 3),
        "rlt_reward_after": round(rlt_after, 3),
        "rlt_reward_delta": round(rlt_after - rlt_before, 3),
    }


def _compute_bpd_directions(
    model: TRMWorkspaceRanker,
    train_items: Sequence[tuple[dict[str, Any], torch.Tensor, torch.Tensor, list[str]]],
) -> dict[str, torch.Tensor]:
    """Compute exact BPD contrastive directions strictly from `train` roots."""
    stale_x, clean_x = [], []
    stale_z, clean_z = [], []
    scope_pos_x, scope_neg_x = [], []
    model.eval()
    with torch.no_grad():
        for ep, _ws, cands, cids in train_items:
            sup_set = set(ep["superseded_ids"])
            gold_set = set(ep["gold_evidence_ids"])
            _, z = model.forward_with_acts(cands)
            for i, cid in enumerate(cids):
                if cid in sup_set:
                    stale_x.append(cands[i])
                    stale_z.append(z[i])
                elif cid in gold_set:
                    clean_x.append(cands[i])
                    clean_z.append(z[i])
                    if ep["family"] == "scope_reversal":
                        scope_pos_x.append(cands[i])
                elif ep["family"] == "scope_reversal" and cid not in sup_set:
                    scope_neg_x.append(cands[i])

    def _unit_diff(pos: list[torch.Tensor], neg: list[torch.Tensor], dim: int) -> torch.Tensor:
        if not pos or not neg:
            v = torch.zeros(dim)
            v[0] = 1.0
            return v
        d = torch.stack(pos).mean(dim=0) - torch.stack(neg).mean(dim=0)
        return d / max(1e-8, float(d.norm().item()))

    return {
        "u_stale_x": _unit_diff(stale_x, clean_x, model.in_dim),
        "u_stale_z": _unit_diff(stale_z, clean_z, model.d_model),
        "u_scope_x": _unit_diff(scope_pos_x, scope_neg_x, model.in_dim),
    }


def apply_bpd_patch(
    base_model: TRMWorkspaceRanker,
    patch_name: str,
    dirs: Mapping[str, torch.Tensor],
    *,
    sham: bool = False,
    sham_seed: int = 999,
) -> tuple[TRMWorkspaceRanker, dict[str, Any]]:
    """Apply a concrete BPD intervention (or a Frobenius-norm-matched orthogonal random sham!)."""
    m = copy.deepcopy(base_model)
    if patch_name == "noop_identity":
        return m, {"patch": patch_name, "sham": sham, "delta_frob": 0.0, "target": "none"}

    g = torch.Generator().manual_seed(sham_seed)

    def _orth_sham_dir(u: torch.Tensor) -> torch.Tensor:
        r = torch.randn(u.shape, generator=g)
        r = r - torch.dot(r, u) * u
        return r / max(1e-8, float(r.norm().item()))

    total_frob_sq = 0.0
    targets = []
    with torch.no_grad():
        if patch_name == "bpd_stale_head_orth":
            u = _orth_sham_dir(dirs["u_stale_z"]) if sham else dirs["u_stale_z"]
            proj = torch.dot(m.head.weight[0], u)
            scale = 1.35 * (abs(float(proj.item())) if not sham else abs(float(torch.dot(m.head.weight[0], dirs["u_stale_z"]).item())))
            delta = -scale * u.unsqueeze(0)
            m.head.weight.add_(delta)
            total_frob_sq += float(delta.pow(2).sum().item())
            targets.append("head.weight")

        elif patch_name == "bpd_stale_inproj_orth":
            u = _orth_sham_dir(dirs["u_stale_x"]) if sham else dirs["u_stale_x"]
            # Rank-1 suppression along stale input direction matched in norm for sham!
            orig_proj = (m.in_proj.weight @ dirs["u_stale_x"]).unsqueeze(1)
            if sham:
                v = torch.randn(orig_proj.shape, generator=g)
                v = v / max(1e-8, float(v.norm().item())) * float(orig_proj.norm().item())
                delta = -1.1 * (v @ u.unsqueeze(0))
            else:
                delta = -1.1 * (orig_proj @ u.unsqueeze(0))
            m.in_proj.weight.add_(delta)
            total_frob_sq += float(delta.pow(2).sum().item())
            targets.append("in_proj.weight")

        elif patch_name == "bpd_stale_ff2_orth":
            u = _orth_sham_dir(dirs["u_stale_z"]) if sham else dirs["u_stale_z"]
            orig_c = (u.unsqueeze(0) @ m.ff2.weight)  # [1, 2D]
            if sham:
                ref_c = dirs["u_stale_z"].unsqueeze(0) @ m.ff2.weight
                c = torch.randn(ref_c.shape, generator=g)
                c = c / max(1e-8, float(c.norm().item())) * float(ref_c.norm().item())
                delta = -0.8 * (u.unsqueeze(1) @ c)
            else:
                delta = -0.8 * (u.unsqueeze(1) @ orig_c)
            m.ff2.weight.add_(delta)
            total_frob_sq += float(delta.pow(2).sum().item())
            targets.append("ff2.weight")

        elif patch_name == "bpd_gate_damp_075":
            if sham:
                raw_d = -0.25 * m.gate_proj.weight
                r = torch.randn(raw_d.shape, generator=g)
                delta = r / max(1e-8, float(r.norm().item())) * float(raw_d.norm().item())
                m.gate_proj.weight.add_(delta)
            else:
                delta = -0.25 * m.gate_proj.weight
                m.gate_proj.weight.mul_(0.75)
            total_frob_sq += float(delta.pow(2).sum().item())
            targets.append("gate_proj.weight")

        elif patch_name == "bpd_joint_stale_scope":
            uz = _orth_sham_dir(dirs["u_stale_z"]) if sham else dirs["u_stale_z"]
            ux = _orth_sham_dir(dirs["u_stale_x"]) if sham else dirs["u_stale_x"]
            # Head stale removal
            ref_proj = float(torch.dot(m.head.weight[0], dirs["u_stale_z"]).item())
            dh = -1.25 * abs(ref_proj) * uz.unsqueeze(0)
            m.head.weight.add_(dh)
            total_frob_sq += float(dh.pow(2).sum().item())
            # Input stale removal
            orig_proj = (m.in_proj.weight @ dirs["u_stale_x"]).unsqueeze(1)
            if sham:
                v = torch.randn(orig_proj.shape, generator=g)
                v = v / max(1e-8, float(v.norm().item())) * float(orig_proj.norm().item())
                di = -1.0 * (v @ ux.unsqueeze(0))
            else:
                di = -1.0 * (orig_proj @ ux.unsqueeze(0))
            m.in_proj.weight.add_(di)
            total_frob_sq += float(di.pow(2).sum().item())
            targets.extend(["head.weight", "in_proj.weight"])
        else:
            raise ValueError(f"unknown patch: {patch_name}")

    return m, {
        "patch": patch_name,
        "sham": sham,
        "delta_frob": round(math.sqrt(total_frob_sq), 6),
        "targets": targets,
    }


def _activation_stats_vec(
    model: TRMWorkspaceRanker,
    train_items: Sequence[tuple[dict[str, Any], torch.Tensor, torch.Tensor, list[str]]],
) -> np.ndarray:
    all_logits = []
    stale_logits = []
    clean_logits = []
    z_norms = []
    model.eval()
    with torch.no_grad():
        for ep, _ws, cands, cids in train_items[:120]:
            logits, z = model.forward_with_acts(cands)
            sup = set(ep["superseded_ids"])
            gold = set(ep["gold_evidence_ids"])
            all_logits.append(logits.numpy())
            z_norms.append(z.norm(dim=-1).numpy())
            for i, cid in enumerate(cids):
                if cid in sup:
                    stale_logits.append(float(logits[i].item()))
                elif cid in gold:
                    clean_logits.append(float(logits[i].item()))
    al = np.concatenate(all_logits)
    zn = np.concatenate(z_norms)
    sm = float(np.mean(stale_logits)) if stale_logits else 0.0
    cm = float(np.mean(clean_logits)) if clean_logits else 0.0
    return np.array([
        float(np.mean(al)), float(np.std(al)), float(np.max(al)), float(np.min(al)),
        sm, cm, sm - cm,
        float(np.mean(zn)), float(np.std(zn)),
    ], dtype=np.float32)


def _flatten_weights(model: TRMWorkspaceRanker) -> np.ndarray:
    parts = [p.detach().cpu().float().numpy().ravel() for _, p in sorted(model.named_parameters())]
    return np.concatenate(parts, axis=0)


def _theta_encode_siblings(
    models: dict[str, TRMWorkspaceRanker],
    sample_x: torch.Tensor,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run live Theta-1B + Qwen3-Embedding-8B on AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM)
    and measure exact weight-ingestion fidelity (coverage, padding, roundtrip cos, functional cos)!"""
    os.environ["NPU_DELI_FLM_DIR"] = str(FLM_DIR)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if str(NPU_DELI_PATH) not in sys.path:
        sys.path.insert(0, str(NPU_DELI_PATH))

    from npu_deli.qwen3_embed_runner import Qwen3EmbeddingNPURunner
    from npu_deli.theta_runner import ThetaNPURunner, ThetaTokenizer, make_theta_windows
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    t0 = time.perf_counter()
    backend = Xdna2DeliBackend(lm_head_xclbin=None)
    print("[theta-sup] Loading Qwen3-Embedding-8B NPU (stream_layers=True, 0 MiB VRAM)...", flush=True)
    embedder = Qwen3EmbeddingNPURunner(QWEN_EMBED_DIR, backend=backend, use_npu=True, fast_mode=True, stream_layers=True)
    print("[theta-sup] Loading Theta-1B NPU (0 MiB VRAM)...", flush=True)
    theta = ThetaNPURunner(THETA_NPU_DIR, backend=backend, use_npu=True, fast_mode=True)

    # Audit exact ingestion fidelity on the first TRM sibling
    first_name = sorted(models.keys())[0]
    first_model = models[first_name]
    tok = ThetaTokenizer()
    windows = make_theta_windows(first_model.state_dict(), tok, window_size=2048)
    valid_toks = int(sum(int(w.mask.sum().item()) for w in windows))
    total_toks = int(sum(int(w.mask.numel()) for w in windows))
    total_params = sum(p.numel() for p in first_model.parameters())
    layer_shapes = {k: list(v.shape) for k, v in first_model.state_dict().items()}
    has_1d = [k for k, v in first_model.state_dict().items() if v.ndim == 1]

    # Encode all 8 siblings on NPU & compute roundtrip reconstruction fidelity on the first sibling!
    embeddings: dict[str, np.ndarray] = {}
    roundtrip_audit: dict[str, Any] = {}
    for name, m in sorted(models.items()):
        ts = time.perf_counter()
        enc = theta.encode_model(m, qwen_embedder=embedder, batch_size=1, use_npu=True)
        # Pool valid latent tokens into one fixed-dim embedding vector
        lat = enc.latents[0].detach().cpu().float()
        w0 = windows[0]
        if lat.ndim == 3:
            lat = lat[0]
        raw_mask = w0.mask[:lat.shape[0]].bool()
        tok_mask = raw_mask.any(dim=-1) if raw_mask.ndim >= 2 else raw_mask
        vec = lat[tok_mask].mean(dim=0) if tok_mask.any() else lat.mean(dim=0)
        embeddings[name] = vec.numpy().astype(np.float32)
        print(f"  [theta-sup] encoded {name:24s} latent_shape={tuple(vec.shape)} dispatches={enc.npu_dispatches} {time.perf_counter()-ts:.2f}s", flush=True)

        if name == first_name:
            dec = theta.decode_model(enc, qwen_embedder=embedder, description_text="Tiny recursive workspace evidence ranker MLP.", batch_size=1, use_npu=True)
            orig_sd = m.state_dict()
            dec_sd = dec.state_dict
            # Measure weight cosine across all keys
            orig_flat = torch.cat([orig_sd[k].float().reshape(-1) for k in sorted(orig_sd.keys())])
            dec_flat = torch.cat([dec_sd[k].float().reshape(-1) for k in sorted(orig_sd.keys())])
            wt_cos = float(F.cosine_similarity(orig_flat.unsqueeze(0), dec_flat.unsqueeze(0)).item())
            # Measure functional output cosine!
            m_rec = copy.deepcopy(m)
            m_rec.load_state_dict(dec_sd, strict=True)
            with torch.no_grad():
                y_orig = m(sample_x)
                y_rec = m_rec(sample_x)
            fn_cos = float(F.cosine_similarity(y_orig.unsqueeze(0), y_rec.unsqueeze(0)).item()) if y_orig.norm() > 0 and y_rec.norm() > 0 else 0.0
            roundtrip_audit = {
                "probe_model": first_name,
                "weight_cosine": round(wt_cos, 6),
                "functional_output_cosine": round(fn_cos, 6),
                "encode_dispatches": enc.npu_dispatches,
                "decode_dispatches": dec.npu_dispatches,
                "lossy_conversion_flag": (wt_cos < 0.90 or fn_cos < 0.80),
            }
            print(f"  [theta-sup] roundtrip {first_name}: wt_cos={wt_cos:.4f} fn_cos={fn_cos:.4f} lossy={roundtrip_audit['lossy_conversion_flag']}", flush=True)

    ingestion_audit = {
        "runtime": "amd_xdna2_npu (theta-1b-npu + qwen3-embedding-8b-npu, 0 MiB GPU VRAM)",
        "total_params_per_trm": total_params,
        "theta_windows_needed": len(windows),
        "valid_weight_tokens": valid_toks,
        "padded_window_tokens": total_toks,
        "padding_fraction": round(1.0 - valid_toks / max(1, total_toks), 4),
        "n_1d_bias_or_norm_tensors": len(has_1d),
        "layer_shapes": layer_shapes,
        "roundtrip": roundtrip_audit,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return embeddings, ingestion_audit


def run_theta_supervisor_experiment(data_dir: Path, ckpt_dir: Path, runs_dir: Path) -> dict[str, Any]:
    bundle = load_splits(data_dir)
    train_items = [(ep, *extract_workspace_tensors(ep)) for ep in bundle["splits"]["train"]]
    dev_items = [(ep, *extract_workspace_tensors(ep)) for ep in bundle["splits"]["dev"]]
    test_items = [(ep, *extract_workspace_tensors(ep)) for ep in bundle["splits"]["sealed_test"]]

    sib_manifest = json.loads((ckpt_dir / "sibling_manifest.json").read_text(encoding="utf-8"))
    models: dict[str, TRMWorkspaceRanker] = {}
    meta_by_name: dict[str, dict[str, Any]] = {}
    for entry in sib_manifest:
        name = entry["name"]
        payload = torch.load(ckpt_dir / entry["ckpt"], map_location="cpu", weights_only=False)
        m = TRMWorkspaceRanker(d_model=entry["d_model"], loops=entry["loops"])
        m.load_state_dict(payload["state_dict"])
        m.eval()
        models[name] = m
        meta_by_name[name] = entry

    train_names = [e["name"] for e in sib_manifest if e["role"] == "train"]
    held_names = [e["name"] for e in sib_manifest if e["role"] == "held_out"]
    patch_bank = [
        "bpd_stale_head_orth",
        "bpd_stale_inproj_orth",
        "bpd_stale_ff2_orth",
        "bpd_gate_damp_075",
        "bpd_joint_stale_scope",
        "noop_identity",
    ]

    # 1. Build verified BPD intervention bank STRICTLY on train siblings & dev roots!
    print("[theta-sup] Evaluating 6 BPD interventions on 5 training sibling checkpoints...", flush=True)
    bank_effects: dict[str, dict[str, Any]] = {}
    best_patch_for_train: dict[str, str] = {}
    dirs_by_model: dict[str, dict[str, torch.Tensor]] = {}
    for name in train_names:
        m = models[name]
        dirs = _compute_bpd_directions(m, train_items)
        dirs_by_model[name] = dirs
        base_dev = _eval_sibling(m, dev_items)
        effects = {}
        best_p, best_score = "noop_identity", -1e9
        for pn in patch_bank:
            pm, pinfo = apply_bpd_patch(m, pn, dirs, sham=False)
            p_dev = _eval_sibling(pm, dev_items)
            cmp = _compare_eval(base_dev, p_dev)
            # Utility: net recovered + 0.5 * stale_reduced - 0.1 * nonzero_patch (prefer noop on ties!)
            util = cmp["net_recovered"] + 0.5 * cmp["stale_reduced"] - (0.01 if pn != "noop_identity" else 0.0)
            effects[pn] = {**cmp, **pinfo, "utility": round(util, 4)}
            if util > best_score:
                best_score = util
                best_p = pn
        bank_effects[name] = effects
        best_patch_for_train[name] = best_p
        print(f"  [bank] {name:24s} -> best={best_p:24s} (util={best_score:+.2f}, rec={effects[best_p]['recovered_decisions']}, brk={effects[best_p]['clean_cases_broken']})", flush=True)

    # Precompute BPD directions for held-out siblings strictly from `train` roots!
    for name in held_names:
        dirs_by_model[name] = _compute_bpd_directions(models[name], train_items)

    # 2. Extract representations for all 4 selector families + LIVE Theta-1B NPU!
    raw_weights = {n: _flatten_weights(models[n]) for n in models}
    act_stats = {n: _activation_stats_vec(models[n], train_items) for n in models}
    # Normalize activation stats strictly using train siblings!
    tr_mat = np.stack([act_stats[n] for n in train_names], axis=0)
    mu = tr_mat.mean(axis=0)
    sd = np.where(tr_mat.std(axis=0) > 1e-8, tr_mat.std(axis=0), 1.0)
    act_norm = {n: (act_stats[n] - mu) / sd for n in models}

    def _lineage_vec(n: str) -> np.ndarray:
        e = meta_by_name[n]
        return np.array([
            float(e["stale_bias_weight"]),
            float(e["scope_noise"]) * 5.0,
            float(e["subset_frac"]),
            float(e["steps"]) / 200.0,
        ], dtype=np.float32)

    lineage = {n: _lineage_vec(n) for n in models}
    sample_x = train_items[0][2]
    theta_embeds, theta_audit = _theta_encode_siblings(models, sample_x)

    # 3. Select nearest training sibling & evaluate on HELD-OUT siblings (normal + shifted-visit + sham!)
    def _pick_nearest_cosine(hname: str, vecs: dict[str, np.ndarray]) -> str:
        return max(train_names, key=lambda tn: _cosine(vecs[hname], vecs[tn]))

    def _pick_nearest_l2(hname: str, vecs: dict[str, np.ndarray]) -> str:
        return min(train_names, key=lambda tn: float(np.linalg.norm(vecs[hname] - vecs[tn])))

    selectors = {
        "nearest_lineage": lambda h: _pick_nearest_l2(h, lineage),
        "nearest_weight_cosine": lambda h: _pick_nearest_cosine(h, raw_weights),
        "activation_stats_baseline": lambda h: _pick_nearest_l2(h, act_norm),
        "theta_1b_weight_embed": lambda h: _pick_nearest_cosine(h, theta_embeds),
    }

    # Pre-evaluate every (held_out, patch) on sealed_test at loops={1, 2, 3} + matched sham!
    held_cache: dict[str, dict[str, Any]] = {}
    for hname in held_names:
        m = models[hname]
        dirs = dirs_by_model[hname]
        base_by_loop = {k: _eval_sibling(m, test_items, loops_override=k) for k in (1, 2, 3)}
        patches_eval: dict[str, Any] = {}
        for pn in patch_bank:
            pm, pinfo = apply_bpd_patch(m, pn, dirs, sham=False)
            sm, sinfo = apply_bpd_patch(m, pn, dirs, sham=True, sham_seed=900 + hash(hname + pn) % 1000)
            by_loop = {}
            for k in (1, 2, 3):
                by_loop[f"loops_{k}"] = _compare_eval(base_by_loop[k], _eval_sibling(pm, test_items, loops_override=k))
                by_loop[f"sham_loops_{k}"] = _compare_eval(base_by_loop[k], _eval_sibling(sm, test_items, loops_override=k))
            patches_eval[pn] = {"patch_info": pinfo, "sham_info": sinfo, "metrics": by_loop}
        held_cache[hname] = patches_eval

    selector_results: dict[str, Any] = {}

    # Random selection exact expectation across all 5 train siblings
    rand_net_k2 = []
    rand_rec_k2 = []
    rand_brk_k2 = []
    rand_stale_k2 = []
    for hname in held_names:
        rand_net_k2.append(float(np.mean([held_cache[hname][best_patch_for_train[tn]]["metrics"]["loops_2"]["net_recovered"] for tn in train_names])))
        rand_rec_k2.append(float(np.mean([held_cache[hname][best_patch_for_train[tn]]["metrics"]["loops_2"]["recovered_decisions"] for tn in train_names])))
        rand_brk_k2.append(float(np.mean([held_cache[hname][best_patch_for_train[tn]]["metrics"]["loops_2"]["clean_cases_broken"] for tn in train_names])))
        rand_stale_k2.append(float(np.mean([held_cache[hname][best_patch_for_train[tn]]["metrics"]["loops_2"]["stale_reduced"] for tn in train_names])))
    selector_results["random_selection"] = {
        "total_recovered_k2": round(sum(rand_rec_k2), 3),
        "total_broken_k2": round(sum(rand_brk_k2), 3),
        "total_net_k2": round(sum(rand_net_k2), 3),
        "total_stale_reduced_k2": round(sum(rand_stale_k2), 3),
        "per_held_out": {},
    }

    for sel_name, sel_fn in selectors.items():
        tot_rec, tot_brk, tot_net, tot_stale = 0, 0, 0, 0
        tot_sham_net = 0
        tot_net_k1, tot_net_k3 = 0, 0
        per_h = {}
        for hname in held_names:
            nn_train = sel_fn(hname)
            chosen_patch = best_patch_for_train[nn_train]
            ev = held_cache[hname][chosen_patch]["metrics"]
            k2 = ev["loops_2"]
            sk2 = ev["sham_loops_2"]
            tot_rec += k2["recovered_decisions"]
            tot_brk += k2["clean_cases_broken"]
            tot_net += k2["net_recovered"]
            tot_stale += k2["stale_reduced"]
            tot_sham_net += sk2["net_recovered"]
            tot_net_k1 += ev["loops_1"]["net_recovered"]
            tot_net_k3 += ev["loops_3"]["net_recovered"]
            per_h[hname] = {
                "nearest_train_sibling": nn_train,
                "selected_patch": chosen_patch,
                "delta_frob": held_cache[hname][chosen_patch]["patch_info"]["delta_frob"],
                "loops_2": k2,
                "sham_loops_2": sk2,
                "shifted_loops_1": ev["loops_1"],
                "shifted_loops_3": ev["loops_3"],
            }
        selector_results[sel_name] = {
            "total_recovered_k2": tot_rec,
            "total_broken_k2": tot_brk,
            "total_net_k2": tot_net,
            "total_stale_reduced_k2": tot_stale,
            "total_sham_net_k2": tot_sham_net,
            "shifted_loops_1_net": tot_net_k1,
            "shifted_loops_3_net": tot_net_k3,
            "per_held_out": per_h,
        }

    # Honest GO / NO-GO gate for Theta!
    best_simple_net = max(
        selector_results["nearest_lineage"]["total_net_k2"],
        selector_results["nearest_weight_cosine"]["total_net_k2"],
        selector_results["activation_stats_baseline"]["total_net_k2"],
    )
    theta_net = selector_results["theta_1b_weight_embed"]["total_net_k2"]
    theta_sham = selector_results["theta_1b_weight_embed"]["total_sham_net_k2"]
    lossy = bool(theta_audit["roundtrip"].get("lossy_conversion_flag", True))

    if lossy:
        verdict = "NO_GO_LOSSY_INGESTION"
        reason = (
            f"Theta-1B roundtrip on TRM sibling was lossy "
            f"(wt_cos={theta_audit['roundtrip']['weight_cosine']}, fn_cos={theta_audit['roundtrip']['functional_output_cosine']}). "
            f"Stopping Theta arm; not generalizing to LDT/CGRT."
        )
    elif theta_net <= best_simple_net:
        verdict = "NO_GO_DID_NOT_BEAT_SIMPLE_SELECTOR"
        reason = (
            f"Theta-1B net recovered ({theta_net}) did not beat best simple baseline ({best_simple_net}). "
            f"Stopping Theta arm; not generalizing to LDT/CGRT."
        )
    elif theta_net <= theta_sham:
        verdict = "NO_GO_DID_NOT_BEAT_SHAM"
        reason = f"Theta-1B net recovered ({theta_net}) did not beat matched sham ({theta_sham})."
    else:
        verdict = "GO_PILOT_SIGNAL"
        reason = (
            f"Theta-1B ingested cleanly (wt_cos={theta_audit['roundtrip']['weight_cosine']}, fn_cos={theta_audit['roundtrip']['functional_output_cosine']}), "
            f"beat best simple selector ({theta_net} vs {best_simple_net}) and matched sham ({theta_sham})."
        )

    out = {
        "schema": "pg-rws-01.theta-supervisor.v1",
        "captured_utc": _utc_now(),
        "role": "supervisor_across_sibling_checkpoints_not_fourth_voice",
        "rlt_layer": "within_run_step_reward_logged_separately",
        "train_siblings": train_names,
        "held_out_siblings": held_names,
        "best_patch_for_train": best_patch_for_train,
        "theta_ingestion_audit": theta_audit,
        "bpd_bank_effects_on_dev": bank_effects,
        "selector_comparison": selector_results,
        "go_no_go": {"verdict": verdict, "reason": reason, "generalize_to_ldt_cgrt": False},
    }
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "theta_supervisor_receipt.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "distillfall_private_staging" / "pg-rws-01"
    ckpt_dir = data_dir / "checkpoints"
    runs_dir = Path(__file__).resolve().parents[1] / "runs" / "pg-recursive-ws-01"
    res = run_theta_supervisor_experiment(data_dir, ckpt_dir, runs_dir)
    print(json.dumps(res["go_no_go"], indent=2))
    for k, v in res["selector_comparison"].items():
        print(f"  {k:28s}: rec={v['total_recovered_k2']} brk={v['total_broken_k2']} net={v['total_net_k2']} stale_red={v['total_stale_reduced_k2']}")
