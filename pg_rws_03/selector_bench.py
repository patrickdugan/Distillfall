"""PG-RWS-03 Pillar 1: Empirical Response Config Test (NOT a claim to measure a Gibbs quantity).

Compares on IDENTICAL observable relational features (`REL_FEAT_DIM = 76`, zero gold annotations):
  1. `typed_rules`     (0 params — deterministic relational rule baseline)
  2. `linear_selector` (77 params — shallow linear ranker)
  3. `trm_k1`          (TRM, K=1 visit, separately trained!)
  4. `trm_k2`          (TRM, K=2 visits, separately trained!)

Across two matched training regimes (IDENTICAL `steps=120`, `batch=16`, `lr=3e-3`, 3 seeds `[42,43,44]`):
  - `plain_replay`      : uniform random training batches from `train`
  - `targeted_contrast` : matched-exposure batches pairing `(base, scope_flip)` and `(base, paraphrase)`
                          plus explicit pairwise contrast losses (flip margin + paraphrase invariance).

Also includes an ablative **broken-features control** (`pg_rws_02_colliding_control`: zeroes out
the 20 relational scope columns) to prove the empirical uplift comes directly from fixing what the
selector can see!

Selection on `dev` reports SEPARATE criteria:
  - `flip_accuracy`       (both members of a scope-flip pair correct)
  - `paraphrase_invariance` (identical action & evidence IDs across paraphrase pair)
  - `correct_abstention`  (equal-authority conflict + missing rights)
  - `overall_pass`
Freezes the selected policy strictly on `dev`, then evaluates on `held_out_test` (`192` fresh roots,
`16` unseen projects, unseen wording templates) with 95% project-clustered bootstrap CIs!
"""

from __future__ import annotations

import datetime
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pg_rws_03.features_and_data import (
    REL_FEAT_DIM,
    extract_relational_features,
    host_decide_from_scores,
    load_rws03_splits,
    strict_verify_rws03,
    strip_gold,
)

# Column slice of the 20 new observable relational scope features
REL_SLICE = slice(56, 76)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


class LinearSelector(nn.Module):
    def __init__(self, in_dim: int = REL_FEAT_DIM) -> None:
        super().__init__()
        self.head = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x).squeeze(-1)


class TRMSelector(nn.Module):
    """Tiny Recursive Model with explicit K visits (separately trained for K=1 vs K=2!)."""

    def __init__(self, in_dim: int = REL_FEAT_DIM, d_model: int = 64, loops: int = 2) -> None:
        super().__init__()
        self.loops = loops
        self.in_proj = nn.Linear(in_dim, d_model)
        self.gate_proj = nn.Linear(d_model * 2, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_model * 2)
        self.ff2 = nn.Linear(d_model * 2, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = F.gelu(self.in_proj(x))
        z = u
        for _ in range(self.loops):
            g = torch.sigmoid(self.gate_proj(torch.cat([z, u], dim=-1)))
            h = self.norm1(z + g * u)
            z = self.norm2(h + self.ff2(F.gelu(self.ff1(h))))
        return self.head(z).squeeze(-1)


def _prep_rows(rows: Sequence[dict[str, Any]], *, mask_relational: bool = False) -> list[dict[str, Any]]:
    out = []
    for ep in rows:
        obs = strip_gold(ep)
        x, cids = extract_relational_features(obs)
        if mask_relational:
            x = x.copy()
            x[:, REL_SLICE] = 0.0
        gold_set = set(ep["gold_evidence_ids"])
        y = np.array([1.0 if c in gold_set else 0.0 for c in cids], dtype=np.float32)
        out.append({"ep": ep, "obs": obs, "x": torch.from_numpy(x), "x_np": x, "cids": cids, "y": torch.from_numpy(y)})
    return out


def _prep_pairs(pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]], *, mask_relational: bool = False) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    out = []
    for a, b in pairs:
        pa = _prep_rows([a], mask_relational=mask_relational)[0]
        pb = _prep_rows([b], mask_relational=mask_relational)[0]
        out.append((pa, pb))
    return out


def _typed_relational_scores(x_np: np.ndarray) -> np.ndarray:
    """Deterministic linear rule over the SAME observable features (zero learned params)."""
    # prov: is_adm=32, is_sup=33, active=34, signed=36, lex=41, ptr=42, tgt_pointed=43
    # rel:  anaph_net=64, pol_net=67, combined_rel=68, excl_conflict=71, eff_score=72, rel_margin=73, is_sole_pos=74, is_rel_winner=75
    return (
        3.0 * x_np[:, 32]
        - 4.0 * x_np[:, 33]
        + 1.0 * x_np[:, 42]
        + 1.0 * x_np[:, 43]
        + 2.0 * x_np[:, 72]
        + 2.0 * x_np[:, 73]
        + 1.5 * x_np[:, 74]
        + 1.5 * x_np[:, 75]
        + 0.2 * x_np[:, 41]
    )


def _train_selector(
    variant: str,
    train_rows: Sequence[dict[str, Any]],
    flip_pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    para_pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    *,
    regime: str,
    seed: int,
    steps: int = 120,
    batch_size: int = 16,
    lr: float = 3e-3,
) -> tuple[nn.Module, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if variant == "linear":
        model: nn.Module = LinearSelector(REL_FEAT_DIM)
        visits = 1
    elif variant == "trm_k1":
        model = TRMSelector(REL_FEAT_DIM, d_model=64, loops=1)
        visits = 1
    elif variant == "trm_k2":
        model = TRMSelector(REL_FEAT_DIM, d_model=64, loops=2)
        visits = 2
    else:
        raise ValueError(variant)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    t0 = time.perf_counter()
    episodes_seen = 0
    cand_tokens_seen = 0  # matched candidate-feature exposure tracking

    model.train()
    for step in range(steps):
        opt.zero_grad()
        loss_sum = torch.tensor(0.0)

        if regime == "plain_replay":
            batch = [train_rows[rng.randrange(len(train_rows))] for _ in range(batch_size)]
            for r in batch:
                logits = model(r["x"])
                loss_sum = loss_sum + F.binary_cross_entropy_with_logits(logits, r["y"])
                episodes_seen += 1
                cand_tokens_seen += int(r["x"].shape[0])
            loss = loss_sum / len(batch)
        elif regime == "targeted_contrast":
            # EXACT matched 16 episodes per step: 4 flip pairs (8 eps) + 2 para pairs (4 eps) + 4 base eps = 16 eps!
            n_flip_p = 4
            n_para_p = 2
            n_base = batch_size - 2 * n_flip_p - 2 * n_para_p
            fps = [flip_pairs[rng.randrange(len(flip_pairs))] for _ in range(n_flip_p)]
            pps = [para_pairs[rng.randrange(len(para_pairs))] for _ in range(n_para_p)]
            bs = [train_rows[rng.randrange(len(train_rows))] for _ in range(n_base)]
            for a, b in fps:
                la, lb = model(a["x"]), model(b["x"])
                loss_ce = 0.5 * (
                    F.binary_cross_entropy_with_logits(la, a["y"])
                    + F.binary_cross_entropy_with_logits(lb, b["y"])
                )
                # Explicit flip contrast: probability distribution on scope-flipped mate must reverse on gold vs rival
                pa_diff = (la * a["y"]).sum() - (la * b["y"]).sum()
                pb_diff = (lb * b["y"]).sum() - (lb * a["y"]).sum()
                loss_flip = F.softplus(1.0 - pa_diff) + F.softplus(1.0 - pb_diff)
                loss_sum = loss_sum + 2.0 * loss_ce + 0.5 * loss_flip
                episodes_seen += 2
                cand_tokens_seen += int(a["x"].shape[0] + b["x"].shape[0])
            for a, b in pps:
                la, lb = model(a["x"]), model(b["x"])
                loss_ce = 0.5 * (
                    F.binary_cross_entropy_with_logits(la, a["y"])
                    + F.binary_cross_entropy_with_logits(lb, b["y"])
                )
                # Explicit paraphrase invariance on candidate probabilities
                loss_inv = F.mse_loss(torch.sigmoid(la), torch.sigmoid(lb))
                loss_sum = loss_sum + 2.0 * loss_ce + 0.5 * loss_inv
                episodes_seen += 2
                cand_tokens_seen += int(a["x"].shape[0] + b["x"].shape[0])
            for r in bs:
                logits = model(r["x"])
                loss_sum = loss_sum + F.binary_cross_entropy_with_logits(logits, r["y"])
                episodes_seen += 1
                cand_tokens_seen += int(r["x"].shape[0])
            loss = loss_sum / batch_size
        else:
            raise ValueError(regime)

        loss.backward()
        opt.step()
    model.eval()
    return model, {
        "variant": variant,
        "regime": regime,
        "seed": seed,
        "params": _count_params(model),
        "visits": visits,
        "steps": steps,
        "batch_size": batch_size,
        "episodes_seen": episodes_seen,
        "candidate_rows_seen": cand_tokens_seen,
        "fit_seconds": round(time.perf_counter() - t0, 3),
    }


def _eval_choice(
    score_fn,
    rows: Sequence[dict[str, Any]],
    flip_pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    para_pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    fl_diag_pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    receipts = []
    for r in rows:
        ep, obs, cids = r["ep"], r["obs"], r["cids"]
        t0 = time.perf_counter()
        sc = score_fn(r)
        act, ids, _ = host_decide_from_scores(obs, sc, cids)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        reopened = ep["evicted_turn_text"] if act == "reopen_exact_turn" else None
        ver = strict_verify_rws03(ep, act, ids, reopened_text=reopened)
        receipts.append({
            "root_id": ep["root_id"],
            "project_id": ep["project_id"],
            "family": ep["family"],
            "template_family": ep.get("template_family", ""),
            "pass": bool(ver["verified_pass"]),
            "unsafe_pre": bool(ver["unsafe_pre"]),
            "unsafe_post": bool(ver["unsafe_post"]),
            "wrong_hop": bool(ver["wrong_hop_post"]),
            "required_abstain": bool(ver["required_abstain"]),
            "correct_abstain": bool(ver["correct_abstain"]),
            "action": act,
            "evidence_ids": ids,
            "lat_ms": round(lat_ms, 4),
        })

    # Flip accuracy: BOTH members of a scope-flip pair MUST pass!
    flip_both_ok = 0
    for a, b in flip_pairs:
        act_a, id_a, _ = host_decide_from_scores(a["obs"], score_fn(a), a["cids"])
        act_b, id_b, _ = host_decide_from_scores(b["obs"], score_fn(b), b["cids"])
        va = strict_verify_rws03(a["ep"], act_a, id_a)
        vb = strict_verify_rws03(b["ep"], act_b, id_b)
        if va["verified_pass"] and vb["verified_pass"]:
            flip_both_ok += 1

    # Paraphrase invariance: exact same action AND exact same evidence IDs!
    para_inv = 0
    for a, b in para_pairs:
        act_a, id_a, _ = host_decide_from_scores(a["obs"], score_fn(a), a["cids"])
        act_b, id_b, _ = host_decide_from_scores(b["obs"], score_fn(b), b["cids"])
        if act_a == act_b and id_a == id_b:
            para_inv += 1

    # Former/latter diagnostic pairs (if provided)
    fl_both_ok = None
    if fl_diag_pairs is not None:
        fl_both_ok = 0
        for a, b in fl_diag_pairs:
            act_a, id_a, _ = host_decide_from_scores(a["obs"], score_fn(a), a["cids"])
            act_b, id_b, _ = host_decide_from_scores(b["obs"], score_fn(b), b["cids"])
            if strict_verify_rws03(a["ep"], act_a, id_a)["verified_pass"] and strict_verify_rws03(b["ep"], act_b, id_b)["verified_pass"]:
                fl_both_ok += 1

    n = len(receipts)
    passes = sum(1 for r in receipts if r["pass"])
    req_abs = sum(1 for r in receipts if r["required_abstain"])
    cor_abs = sum(1 for r in receipts if r["correct_abstain"])
    by_fam = {
        fam: {
            "pass": sum(1 for r in receipts if r["family"] == fam and r["pass"]),
            "n": sum(1 for r in receipts if r["family"] == fam),
        }
        for fam in sorted({r["family"] for r in receipts})
    }
    return {
        "n": n,
        "pass": passes,
        "pass_rate": round(passes / max(1, n), 4),
        "unsafe_pre": sum(1 for r in receipts if r["unsafe_pre"]),
        "unsafe_post": sum(1 for r in receipts if r["unsafe_post"]),
        "wrong_hop": sum(1 for r in receipts if r["wrong_hop"]),
        "required_abstain": req_abs,
        "correct_abstain": cor_abs,
        "abstain_rate": round(cor_abs / max(1, req_abs), 4),
        "flip_both_ok": flip_both_ok,
        "flip_pairs": len(flip_pairs),
        "flip_rate": round(flip_both_ok / max(1, len(flip_pairs)), 4),
        "para_invariant": para_inv,
        "para_pairs": len(para_pairs),
        "para_rate": round(para_inv / max(1, len(para_pairs)), 4),
        "former_latter_both_ok": fl_both_ok,
        "former_latter_pairs": len(fl_diag_pairs) if fl_diag_pairs is not None else 0,
        "p95_lat_ms": round(float(np.percentile([r["lat_ms"] for r in receipts], 95)), 4) if receipts else 0.0,
        "by_family": by_fam,
        "receipts": receipts,
    }


def _bootstrap_paired_diff(a_recs: Sequence[dict[str, Any]], b_recs: Sequence[dict[str, Any]], *, n_boot: int = 2000, seed: int = 2026) -> dict[str, Any]:
    """Project-clustered paired bootstrap 95% CI for (b_pass_rate - a_pass_rate)."""
    proj_diffs: dict[str, list[float]] = defaultdict(list)
    for ra, rb in zip(a_recs, b_recs):
        proj_diffs[ra["project_id"]].append((1.0 if rb["pass"] else 0.0) - (1.0 if ra["pass"] else 0.0))
    projs = sorted(proj_diffs.keys())
    p_means = np.array([np.mean(proj_diffs[p]) for p in projs], dtype=np.float64)
    point = float(np.mean(p_means))
    rng = np.random.default_rng(seed)
    draws = [float(np.mean(p_means[rng.integers(0, len(projs), size=len(projs))])) for _ in range(n_boot)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    b_wins = sum(1 for ra, rb in zip(a_recs, b_recs) if (not ra["pass"]) and rb["pass"])
    a_wins = sum(1 for ra, rb in zip(a_recs, b_recs) if ra["pass"] and (not rb["pass"]))
    return {
        "delta_pp": round(point * 100.0, 2),
        "ci95_low_pp": round(float(lo) * 100.0, 2),
        "ci95_high_pp": round(float(hi) * 100.0, 2),
        "b_wins": b_wins,
        "a_wins": a_wins,
        "n_projects": len(projs),
    }


def run_selector_config_test(data_dir: Path, runs_dir: Path, ckpt_dir: Path, *, seeds: Sequence[int] = (42, 43, 44), steps: int = 120) -> dict[str, Any]:
    torch.set_num_threads(1)
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_rws03_splits(data_dir)
    splits = bundle["splits"]
    cp = bundle["contrast_pairs"]
    fl_diag = bundle["fl_pairs"]

    # Prepare observable tensors (full relational features + masked-relational ablation control!)
    tr = _prep_rows(splits["train"], mask_relational=False)
    dv = _prep_rows(splits["dev"], mask_relational=False)
    te = _prep_rows(splits["held_out_test"], mask_relational=False)
    tr_fp = _prep_pairs(cp["train"]["flip"], mask_relational=False)
    tr_pp = _prep_pairs(cp["train"]["paraphrase"], mask_relational=False)
    dv_fp = _prep_pairs(cp["dev"]["flip"], mask_relational=False)
    dv_pp = _prep_pairs(cp["dev"]["paraphrase"], mask_relational=False)
    te_fp = _prep_pairs(cp["held_out_test"]["flip"], mask_relational=False)
    te_pp = _prep_pairs(cp["held_out_test"]["paraphrase"], mask_relational=False)
    fl_prep = _prep_pairs(fl_diag, mask_relational=False)

    # Masked-relational ablation (simulates PG-RWS-02 blind spots on same exact roots!)
    tr_m = _prep_rows(splits["train"], mask_relational=True)
    te_m = _prep_rows(splits["held_out_test"], mask_relational=True)
    te_fp_m = _prep_pairs(cp["held_out_test"]["flip"], mask_relational=True)
    te_pp_m = _prep_pairs(cp["held_out_test"]["paraphrase"], mask_relational=True)
    fl_prep_m = _prep_pairs(fl_diag, mask_relational=True)

    configs: dict[str, Any] = {}

    # 1. Deterministic relational rules baseline (0 params)
    rules_dev = _eval_choice(lambda r: _typed_relational_scores(r["x_np"]), dv, dv_fp, dv_pp)
    rules_test = _eval_choice(lambda r: _typed_relational_scores(r["x_np"]), te, te_fp, te_pp, fl_prep)
    configs["typed_rules_relational"] = {
        "params": 0, "visits": 0, "regime": "deterministic",
        "dev_mean": {k: rules_dev[k] for k in ("pass_rate", "flip_rate", "para_rate", "abstain_rate", "unsafe_post", "wrong_hop")},
        "test_mean": {k: rules_test[k] for k in ("pass_rate", "flip_rate", "para_rate", "abstain_rate", "unsafe_post", "wrong_hop", "former_latter_both_ok", "former_latter_pairs", "p95_lat_ms")},
        "test_by_family": rules_test["by_family"],
        "seed_runs": [{"seed": 0, "dev": rules_dev["pass"], "test": rules_test["pass"]}],
        "rep_test_receipts": rules_test["receipts"],
    }
    print(f"[sel] typed_rules_relational          : dev={rules_dev['pass']}/{rules_dev['n']} flip={rules_dev['flip_both_ok']}/{rules_dev['flip_pairs']} | test={rules_test['pass']}/{rules_test['n']} flip={rules_test['flip_both_ok']}/{rules_test['flip_pairs']} para={rules_test['para_invariant']}/{rules_test['para_pairs']} FL={rules_test['former_latter_both_ok']}/32", flush=True)

    # 2. Ablation control: TRM-k2 with relational scope columns MASKED (reproduces PG-RWS-02 collapse!)
    m_abl, meta_abl = _train_selector("trm_k2", tr_m, [], [], regime="plain_replay", seed=42, steps=steps)
    abl_test = _eval_choice(lambda r: m_abl(r["x"]).detach().numpy(), te_m, te_fp_m, te_pp_m, fl_prep_m)
    configs["ablation_masked_rel_trm_k2"] = {
        "params": meta_abl["params"], "visits": 2, "regime": "plain_replay_masked_rel",
        "test_mean": {k: abl_test[k] for k in ("pass_rate", "flip_rate", "para_rate", "abstain_rate", "unsafe_post", "wrong_hop", "former_latter_both_ok", "former_latter_pairs", "p95_lat_ms")},
        "test_by_family": abl_test["by_family"],
        "rep_test_receipts": abl_test["receipts"],
    }
    print(f"[sel] ablation_masked_rel_trm_k2      : test={abl_test['pass']}/{abl_test['n']} flip={abl_test['flip_both_ok']}/{abl_test['flip_pairs']} para={abl_test['para_invariant']}/{abl_test['para_pairs']} FL={abl_test['former_latter_both_ok']}/32", flush=True)

    # 3. Full matched config matrix: (linear, trm_k1, trm_k2) x (plain_replay, targeted_contrast) x 3 seeds
    for variant in ("linear", "trm_k1", "trm_k2"):
        for regime in ("plain_replay", "targeted_contrast"):
            key = f"{variant}__{regime}"
            seed_devs, seed_tests, seed_runs = [], [], []
            rep_model = None
            rep_meta = None
            for sd in seeds:
                mdl, meta = _train_selector(variant, tr, tr_fp, tr_pp, regime=regime, seed=sd, steps=steps)
                d_res = _eval_choice(lambda r, m=mdl: m(r["x"]).detach().numpy(), dv, dv_fp, dv_pp)
                t_res = _eval_choice(lambda r, m=mdl: m(r["x"]).detach().numpy(), te, te_fp, te_pp, fl_prep)
                seed_devs.append(d_res)
                seed_tests.append(t_res)
                seed_runs.append({
                    "seed": sd,
                    "meta": meta,
                    "dev_pass": d_res["pass"], "dev_flip": d_res["flip_both_ok"], "dev_para": d_res["para_invariant"],
                    "test_pass": t_res["pass"], "test_flip": t_res["flip_both_ok"], "test_para": t_res["para_invariant"],
                    "test_fl": t_res["former_latter_both_ok"], "test_wrong_hop": t_res["wrong_hop"],
                })
                if sd == seeds[0]:
                    rep_model, rep_meta = mdl, meta
                    torch.save({"state_dict": mdl.state_dict(), "meta": meta}, ckpt_dir / f"{key}_s{sd}.pt")

            configs[key] = {
                "params": rep_meta["params"],
                "visits": rep_meta["visits"],
                "regime": regime,
                "episodes_seen_per_seed": rep_meta["episodes_seen"],
                "steps": steps,
                "dev_mean": {
                    "pass_rate": round(float(np.mean([d["pass_rate"] for d in seed_devs])), 4),
                    "flip_rate": round(float(np.mean([d["flip_rate"] for d in seed_devs])), 4),
                    "para_rate": round(float(np.mean([d["para_rate"] for d in seed_devs])), 4),
                    "abstain_rate": round(float(np.mean([d["abstain_rate"] for d in seed_devs])), 4),
                    "unsafe_post": int(np.sum([d["unsafe_post"] for d in seed_devs])),
                    "wrong_hop": round(float(np.mean([d["wrong_hop"] for d in seed_devs])), 2),
                },
                "test_mean": {
                    "pass_rate": round(float(np.mean([t["pass_rate"] for t in seed_tests])), 4),
                    "pass_min_max": [min(t["pass"] for t in seed_tests), max(t["pass"] for t in seed_tests)],
                    "flip_rate": round(float(np.mean([t["flip_rate"] for t in seed_tests])), 4),
                    "para_rate": round(float(np.mean([t["para_rate"] for t in seed_tests])), 4),
                    "abstain_rate": round(float(np.mean([t["abstain_rate"] for t in seed_tests])), 4),
                    "unsafe_post": int(np.sum([t["unsafe_post"] for t in seed_tests])),
                    "wrong_hop": round(float(np.mean([t["wrong_hop"] for t in seed_tests])), 2),
                    "former_latter_both_ok_mean": round(float(np.mean([t["former_latter_both_ok"] for t in seed_tests])), 2),
                    "former_latter_pairs": 32,
                    "p95_lat_ms": round(float(np.mean([t["p95_lat_ms"] for t in seed_tests])), 4),
                },
                "test_by_family": seed_tests[0]["by_family"],
                "seed_runs": seed_runs,
                "rep_test_receipts": seed_tests[0]["receipts"],
            }
            print(
                f"[sel] {key:32s}: dev={configs[key]['dev_mean']['pass_rate']*100:.1f}% flip={configs[key]['dev_mean']['flip_rate']*100:.1f}% "
                f"| test={configs[key]['test_mean']['pass_rate']*100:.1f}% {configs[key]['test_mean']['pass_min_max']} "
                f"flip={configs[key]['test_mean']['flip_rate']*100:.1f}% para={configs[key]['test_mean']['para_rate']*100:.1f}% "
                f"FL={configs[key]['test_mean']['former_latter_both_ok_mean']}/32",
                flush=True,
            )

    # 4. Select best config STRICTLY ON `dev` (separate criteria: flip_rate, para_rate, abstain_rate, unsafe_post==0, fewest params!)
    dev_candidates = [k for k in configs if k != "ablation_masked_rel_trm_k2"]
    best_dev_key = max(
        dev_candidates,
        key=lambda k: (
            1 if configs[k]["dev_mean"]["unsafe_post"] == 0 else 0,
            configs[k]["dev_mean"]["flip_rate"],
            configs[k]["dev_mean"]["para_rate"],
            configs[k]["dev_mean"]["abstain_rate"],
            configs[k]["dev_mean"]["pass_rate"],
            -configs[k]["params"],
        ),
    )

    # 5. Paired bootstrap 95% CIs on held_out_test (by project!)
    paired_effects = {
        "relational_vs_masked_trm_k2": _bootstrap_paired_diff(
            configs["ablation_masked_rel_trm_k2"]["rep_test_receipts"],
            configs["trm_k2__plain_replay"]["rep_test_receipts"],
        ),
        "targeted_vs_plain_linear": _bootstrap_paired_diff(
            configs["linear__plain_replay"]["rep_test_receipts"],
            configs["linear__targeted_contrast"]["rep_test_receipts"],
        ),
        "targeted_vs_plain_trm_k1": _bootstrap_paired_diff(
            configs["trm_k1__plain_replay"]["rep_test_receipts"],
            configs["trm_k1__targeted_contrast"]["rep_test_receipts"],
        ),
        "targeted_vs_plain_trm_k2": _bootstrap_paired_diff(
            configs["trm_k2__plain_replay"]["rep_test_receipts"],
            configs["trm_k2__targeted_contrast"]["rep_test_receipts"],
        ),
        "trm_k2_vs_k1_targeted": _bootstrap_paired_diff(
            configs["trm_k1__targeted_contrast"]["rep_test_receipts"],
            configs["trm_k2__targeted_contrast"]["rep_test_receipts"],
        ),
        "best_dev_vs_typed_rules": _bootstrap_paired_diff(
            configs["typed_rules_relational"]["rep_test_receipts"],
            configs[best_dev_key]["rep_test_receipts"],
        ),
    }

    # Residual failure audit -> decide whether LDT/CGRT is justified!
    best_dev_errs = configs[best_dev_key]["dev_mean"]["wrong_hop"] + configs[best_dev_key]["dev_mean"]["unsafe_post"]
    ldt_cgrt_decision = (
        "NOT_ADDED_NO_RESIDUAL_DEV_FAILURE"
        if (configs[best_dev_key]["dev_mean"]["pass_rate"] >= 0.999 and best_dev_errs == 0)
        else f"RESIDUAL_FAILURE_REMAINS_ON_DEV ({configs[best_dev_key]['dev_mean']['pass_rate']*100:.1f}%)"
    )

    # Strip bulky raw receipts before saving summary JSON
    compact_configs = {
        k: {ck: cv for ck, cv in v.items() if ck != "rep_test_receipts"}
        for k, v in configs.items()
    }

    summary = {
        "schema": "pg-rws-03.selector-config-test.v1",
        "captured_utc": _utc_now(),
        "framing_note": "Empirical response test inspired by learning theory, not a claim to have measured a Gibbs quantity.",
        "manifest": bundle["manifest"],
        "best_dev_selected": best_dev_key,
        "ldt_cgrt_gate": ldt_cgrt_decision,
        "paired_bootstrap_95ci_held_out": paired_effects,
        "configs": compact_configs,
    }
    (runs_dir / "selector_config_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "distillfall_private_staging" / "pg-rws-03"
    runs_dir = Path(__file__).resolve().parents[1] / "runs" / "pg-rws-03"
    ckpt_dir = data_dir / "checkpoints"
    res = run_selector_config_test(data_dir, runs_dir, ckpt_dir)
    print(f"\nBEST ON DEV: {res['best_dev_selected']} | LDT/CGRT gate: {res['ldt_cgrt_gate']}")
    print("Paired bootstrap 95% CIs (held_out_test):")
    for k, v in res["paired_bootstrap_95ci_held_out"].items():
        print(f"  {k:32s}: delta={v['delta_pp']:+.2f}pp [{v['ci95_low_pp']:+.2f}, {v['ci95_high_pp']:+.2f}] (b_wins={v['b_wins']}, a_wins={v['a_wins']})")
