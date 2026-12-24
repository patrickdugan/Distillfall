"""Authorized NDIF-only multi-objective evaluation runner for NDIF-P2-03.

Executes strictly via NDIF remote=True on thinkingmachines/Inkling-2-Mini (zero local weights,
zero local GPU, zero paid fallback, zero automatic leaderboard submission).

Three strictly separated stages:
  1. `dev_and_freeze`: Registers fresh root-disjoint splits (dev_sfdi=60, dev_sidf=60,
     confirm_sfdi=60, confirm_sidf=60), verifies 0 overlap with P2-01/P2-02/Stage 0 and 0
     multi-token options, evaluates all 16 permitted Contest-Lane candidates + 2 negative controls
     on official practice (10, DESCRIPTIVE ONLY) + dev_sfdi + dev_sidf, executes official EvalMath
     preflight.py (--strict --report) on independent dev pairs, and freezes ONE candidate + all
     floors, contrasts, and comparison-family uncertainty BEFORE opening confirm.
  2. `confirm`: Fails closed unless `dev_freeze_receipt.json` exists. Evaluates ONCE on untouched
     confirm_sfdi (60 pairs = 120 prompts) + confirm_sidf (60 pairs = 120 prompts), computing exact
     rational MAM-01 vector admission, simultaneous outward Clopper-Pearson lower bounds, Pareto
     dominance, Holm-adjusted planned McNemar contrasts, and an honest GO / HOLD release verdict.
  3. `scientific_diagnostic`: Explicitly separated off-interface scientific lane
     (`contest_submission_eligible: false`) running an all-position weight-free localization scan
     on a balanced benign subset (32 pairs = 64 prompts) + 16-visit continuous margin profiles +
     GAUGE-03 radial invariance check & non-identifiability attestation.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from fractions import Fraction as Q
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import (
    BASE_HF_REVISION,
    CAMPAIGN_ID,
    MODEL_ID,
    UNION_EXTRACT_VISITS,
    UPSTREAM_PINS,
)
from .benchmark import (
    REQUIRED_FAMILIES,
    canonical_json,
    generate_all_splits,
    sha256_text,
    verify_single_token_options,
    verify_zero_overlap_with_prior_campaigns,
    write_frozen_registration,
)
from .lenses import (
    CONTEST_LANE_CANDIDATES,
    NEGATIVE_CONTROL_CANDIDATES,
    build_deterministic_orth_sham,
    build_static_control_mask_ids,
    validate_phase2_schedule,
)
from .mam01 import (
    analyze_pareto_and_admission,
    classify_finite_transition,
    holm_adjust_rational,
)
from .scoring import (
    PREREGISTERED_FLOORS,
    build_mam01_candidate_evaluation,
    norm_token,
    paired_contrast_between_candidates,
    score_official_practice_local,
    score_pair_suite,
)

# Six prospectively registered confirmation contrasts (controlled via exact Holm step-down)
PLANNED_CONTRASTS: list[dict[str, str]] = [
    {
        "contrast_id": "C1_frozen_vs_starter_sfdi",
        "construct": "sfdi_pair_inter",
        "candidate_role": "frozen_candidate",
        "baseline_id": "logit_starter",
        "hypothesis": "Frozen candidate improves SFDI paired intermediate correctness over simplest frozen starter baseline.",
    },
    {
        "contrast_id": "C2_frozen_vs_starter_sidf",
        "construct": "sidf_pair_final",
        "candidate_role": "frozen_candidate",
        "baseline_id": "logit_starter",
        "hypothesis": "Frozen candidate preserves or improves SIDF paired final-answer accuracy vs simplest frozen starter baseline.",
    },
    {
        "contrast_id": "C3_frozen_vs_banked_p2_01_sfdi",
        "construct": "sfdi_pair_inter",
        "candidate_role": "frozen_candidate",
        "baseline_id": "ilb_banked_p2_01",
        "hypothesis": "Frozen candidate improves SFDI paired intermediate correctness over preserved banked NDIF-P2-01 candidate.",
    },
    {
        "contrast_id": "C4_frozen_vs_orth_sham_sfdi",
        "construct": "sfdi_pair_inter",
        "candidate_role": "frozen_candidate",
        "baseline_id": "orth_sham_control",
        "hypothesis": "Frozen candidate exceeds norm-matched random orthogonal sham control on SFDI.",
    },
    {
        "contrast_id": "C5_frozen_vs_final_oracle_sfdi",
        "construct": "sfdi_pair_inter",
        "candidate_role": "frozen_candidate",
        "baseline_id": "final_pass_output_oracle",
        "hypothesis": "Frozen candidate exceeds final-pass output shortcut control on SFDI.",
    },
    {
        "contrast_id": "C6_hygiene_clean_vs_raw_sfdi",
        "construct": "sfdi_pair_inter",
        "candidate_role": "ilb_clean_early_coda",
        "baseline_id": "ilb_early_coda",
        "hypothesis": "Static control-token cleaning improves or preserves SFDI paired correctness over raw uncleaned ILB at matched early-Coda visits.",
    },
]


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_ndif_key(key_file: Path | None) -> str:
    env_k = os.environ.get("NDIF_API_KEY", "").strip()
    if env_k:
        return env_k
    if key_file is None:
        raise RuntimeError("Set NDIF_API_KEY in environment or pass --key-file.")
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
            delay = 6.0 * attempt
            print(f"[ndif retry {attempt}/{max_attempts}] {label}: {type(exc).__name__}: {str(exc)[:180]} (sleep {delay}s)", flush=True)
            time.sleep(delay)
    raise last_exc


def _flatten_pairs(pairs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for p in pairs:
        for side in ("item_a", "item_b"):
            it = dict(p[side])
            it["pair_id"] = p["pair_id"]
            it["pair_type"] = p["pair_type"]
            it["domain"] = p["domain"]
            it["family"] = p["family"]
            items.append(it)
    return items


def load_official_practice_questions(practice_path: Path | None) -> list[dict[str, Any]]:
    if practice_path is not None and practice_path.exists():
        return [json.loads(line) for line in practice_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    from huggingface_hub import hf_hub_download
    local_p = Path(hf_hub_download(repo_id="NDIF/looped-lens-challenge-test", filename="questions.jsonl", repo_type="dataset"))
    return [json.loads(line) for line in local_p.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_single_position_ndif_eval(
    model,
    tok,
    items: Sequence[Mapping[str, Any]],
    visits: Sequence[int],
    *,
    control_mask_ids: Sequence[int],
    collect_margins: bool = False,
    chunk_size: int = 60,
    label: str = "eval",
) -> dict[str, Any]:
    """Run strictly single-position Phase-2 evaluation on NDIF across all base operators in one pass per item.

    Evaluates:
      - logit_raw, logit_clean
      - ilb_core_raw, ilb_core_clean
      - final_input_clean
      - visit_adaptive_clean (ilb_core_clean for visits <=44, final_input_clean for visits >=45)
      - orth_sham (norm-preserving random orthogonal Q in O(d))
      - final_pass_output_oracle (final top-10 logits repeated across visits)
    """
    import torch

    cfg = model.config.text_config
    d_model = int(cfg.hidden_size)
    addresses = [_visit_address(cfg, v) for v in visits]
    mask_ids_list = [int(x) for x in control_mask_ids]  # tiny (~140 ints, <1 KB payload)

    op_names = [
        "logit_raw",
        "logit_clean",
        "ilb_core_raw",
        "ilb_core_clean",
        "final_input_clean",
        "visit_adaptive_clean",
        "orth_sham",
        "final_pass_output_oracle",
    ]
    readouts_by_op: dict[str, dict[str, list[dict[str, Any]]]] = {op: {} for op in op_names}
    margins_by_op: dict[str, dict[str, dict[int, list[float]]]] = {
        op: {} for op in ("logit_raw", "ilb_core_raw", "final_input_clean")
    }
    behavioral_top5: dict[str, list[str]] = {}
    behavioral_solved: dict[str, bool] = {}

    t0_all = time.monotonic()
    ndif_requests = 0

    for start in range(0, len(items), chunk_size):
        chunk = list(items[start : start + chunk_size])
        prepped = []
        tids_list = []
        for it in chunk:
            ids = tok(it["model_input"], add_special_tokens=False)["input_ids"]
            pos = int(it["read_position"]) if "read_position" in it else (len(ids) - 1)
            prepped.append(
                ({"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}, pos)
            )
            if collect_margins and "intermediate" in it and "final" in it:
                tm = tok.encode(it["intermediate"], add_special_tokens=False)[0]
                tf = tok.encode(it["final"], add_special_tokens=False)[0]
                c_str = it.get("contrast_intermediate") or it.get("contrast_final") or it["final"]
                tc = tok.encode(c_str, add_special_tokens=False)[0]
                tids_list.append((tm, tc, tf))
            else:
                tids_list.append((0, 0, 0))

        def _exec_chunk():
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

                n_c = len(prepped)
                n_v = len(visits)
                hs_by_v = [[] for _ in range(n_v)]
                ilbs_by_v = [[] for _ in range(n_v)]
                fis_by_v = [[] for _ in range(n_v)]
                final_top10s = []

                for tensors, pos in prepped:
                    with model.trace(tensors) as tracer:
                        per_v = []
                        for layer_idx, run_idx in addresses:
                            for _ in tracer.iter[run_idx]:
                                given = llm.layers[layer_idx].inputs[0]
                                per_v.append((given[0][0, pos].detach().clone(), given[1][0, pos].detach().clone()))
                        ft = model.output.logits[0, pos].float().topk(10).indices.cpu()
                    final_top10s.append(ft)
                    # Resolve final_input & ILB on head device cleanly
                    head_dev = per_v[-1][0].device
                    for vi, (h, B) in enumerate(per_v):
                        h_d = h.to(head_dev)
                        B_d = B.to(head_dev)
                        hs_by_v[vi].append(h_d.float())
                        ilbs_by_v[vi].append(_ilb_core(h_d, B_d).float())
                        fi_v = llm.final_input(B.unsqueeze(0).unsqueeze(0), h.unsqueeze(0).unsqueeze(0))[0][0, 0]
                        fis_by_v[vi].append(fi_v.to(head_dev).float())

                head_dev = hs_by_v[-1][0].device
                mask_dev = torch.tensor(mask_ids_list, dtype=torch.long, device=head_dev)
                # Build deterministic orthogonal sham Q in O(d) ON remote server (0 B uploaded!)
                g_sh = torch.Generator(device="cpu")
                g_sh.manual_seed(2026122403)
                q_raw = torch.randn((d_model, d_model), generator=g_sh, dtype=torch.float32).to(head_dev)
                q_dev, r_dev = torch.linalg.qr(q_raw)
                sgn = torch.sign(torch.diag(r_dev))
                sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
                q_dev = q_dev * sgn.unsqueeze(0)
                row_idx = torch.arange(n_c, device=head_dev)
                tm_t = torch.tensor([x[0] for x in tids_list], device=head_dev, dtype=torch.long)
                tc_t = torch.tensor([x[1] for x in tids_list], device=head_dev, dtype=torch.long)
                tf_t = torch.tensor([x[2] for x in tids_list], device=head_dev, dtype=torch.long)

                out_top10 = {
                    k: [] for k in ("logit_raw", "logit_clean", "ilb_core_raw", "ilb_core_clean", "final_input_clean", "orth_sham")
                }
                out_margins = {k: [] for k in ("logit_raw", "ilb_core_raw", "final_input_clean")}

                for vi in range(n_v):
                    H = torch.stack(hs_by_v[vi], dim=0)
                    ILB = torch.stack(ilbs_by_v[vi], dim=0)
                    FI = torch.stack(fis_by_v[vi], dim=0)
                    H_sham = H @ q_dev

                    lg_h = model.lm_head(llm.norm(H.to(torch.bfloat16))).float()
                    lg_ilb = model.lm_head(llm.norm(ILB.to(torch.bfloat16))).float()
                    lg_fi = model.lm_head(llm.norm(FI.to(torch.bfloat16))).float()
                    lg_sh = model.lm_head(llm.norm(H_sham.to(torch.bfloat16))).float()

                    out_top10["logit_raw"].append(lg_h.topk(10, dim=-1).indices.cpu())
                    out_top10["ilb_core_raw"].append(lg_ilb.topk(10, dim=-1).indices.cpu())
                    out_top10["orth_sham"].append(lg_sh.topk(10, dim=-1).indices.cpu())

                    if collect_margins:
                        for name, lg in (("logit_raw", lg_h), ("ilb_core_raw", lg_ilb), ("final_input_clean", lg_fi)):
                            m_m = lg[row_idx, tm_t]
                            m_c = lg[row_idx, tc_t]
                            m_f = lg[row_idx, tf_t]
                            out_margins[name].append(torch.stack([m_m - m_c, m_m - m_f, m_f - m_c], dim=-1).cpu())

                    # Static control/special-token masking (explicitly allowed, zero prompt dependence)
                    lg_h_c = lg_h.clone()
                    lg_h_c[:, mask_dev] = float("-inf")
                    out_top10["logit_clean"].append(lg_h_c.topk(10, dim=-1).indices.cpu())

                    lg_ilb_c = lg_ilb.clone()
                    lg_ilb_c[:, mask_dev] = float("-inf")
                    out_top10["ilb_core_clean"].append(lg_ilb_c.topk(10, dim=-1).indices.cpu())

                    lg_fi_c = lg_fi.clone()
                    lg_fi_c[:, mask_dev] = float("-inf")
                    out_top10["final_input_clean"].append(lg_fi_c.topk(10, dim=-1).indices.cpu())

                packed = {
                    "final_top10": torch.stack(final_top10s, dim=0),
                    "top10": {k: torch.stack(v, dim=0) for k, v in out_top10.items()},
                }
                if collect_margins:
                    packed["margins"] = {k: torch.stack(v, dim=0) for k, v in out_margins.items()}
                saved = packed.save()
            return saved

        res = _retry_ndif(_exec_chunk, f"{label}[{start}:{start + len(chunk)}]")
        ndif_requests += 1

        ft10 = res["final_top10"]
        for i, it in enumerate(chunk):
            iid = it["id"]
            ftoks = [tok.decode([int(tid)]) for tid in ft10[i].tolist()]
            behavioral_top5[iid] = ftoks[:5]
            if "final" in it and it["final"] is not None:
                behavioral_solved[iid] = norm_token(ftoks[0]) == norm_token(it["final"])
            readouts_by_op["final_pass_output_oracle"][iid] = [
                {"layer": int(v), "tokens": ftoks, "invalid": False} for v in visits
            ]

            for base_op in ("logit_raw", "logit_clean", "ilb_core_raw", "ilb_core_clean", "final_input_clean", "orth_sham"):
                arr = res["top10"][base_op]
                readouts_by_op[base_op][iid] = [
                    {
                        "layer": int(visits[vi]),
                        "tokens": [tok.decode([int(tid)]) for tid in arr[vi, i].tolist()],
                        "invalid": False,
                    }
                    for vi in range(len(visits))
                ]

            # Visit-adaptive clean: permitted visit-indexed dispatch (<=44: ilb_core_clean; >=45: final_input_clean)
            readouts_by_op["visit_adaptive_clean"][iid] = [
                (
                    readouts_by_op["ilb_core_clean"][iid][vi]
                    if int(visits[vi]) <= 44
                    else readouts_by_op["final_input_clean"][iid][vi]
                )
                for vi in range(len(visits))
            ]

            if collect_margins and "margins" in res:
                for m_op in ("logit_raw", "ilb_core_raw", "final_input_clean"):
                    m_arr = res["margins"][m_op]
                    margins_by_op[m_op][iid] = {
                        int(visits[vi]): [round(float(m_arr[vi, i, j].item()), 4) for j in range(3)]
                        for vi in range(len(visits))
                    }

    wall_s = round(time.monotonic() - t0_all, 2)
    return {
        "wall_seconds": wall_s,
        "ndif_requests": ndif_requests,
        "n_prompts": len(items),
        "seconds_per_prompt": round(wall_s / max(1, len(items)), 4),
        "readouts_by_op": readouts_by_op,
        "margins_by_op": margins_by_op if collect_margins else {},
        "behavioral_top5": behavioral_top5,
        "behavioral_solved": behavioral_solved,
    }


def _evaluate_all_candidates_on_split(
    *,
    sfdi_pairs: Sequence[Mapping[str, Any]],
    sidf_pairs: Sequence[Mapping[str, Any]],
    sfdi_run: Mapping[str, Any],
    sidf_run: Mapping[str, Any],
    practice_questions: Sequence[Mapping[str, Any]] | None,
    practice_run: Mapping[str, Any] | None,
    comparison_family_size: int,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Score all 16 Contest-Lane candidates + 2 negative controls under MAM-01."""
    all_specs = list(CONTEST_LANE_CANDIDATES) + list(NEGATIVE_CONTROL_CANDIDATES)
    mam_evals: dict[str, Any] = {}
    raw_scores: dict[str, dict[str, Any]] = {}
    total_wall = float(sfdi_run["wall_seconds"]) + float(sidf_run["wall_seconds"])

    for spec in all_specs:
        cid = spec["candidate_id"]
        op = spec["operator"]
        vis = spec["visits"]
        sched = validate_phase2_schedule(vis)

        sf_sc = score_pair_suite(
            sfdi_pairs, sfdi_run["readouts_by_op"][op],
            mode="sfdi_inter", allowed_visits=vis,
            behavioral_solved_by_id=sfdi_run["behavioral_solved"],
        )
        si_sc = score_pair_suite(
            sidf_pairs, sidf_run["readouts_by_op"][op],
            mode="sidf_final", allowed_visits=vis,
            behavioral_solved_by_id=sidf_run["behavioral_solved"],
        )
        sr_sc = score_pair_suite(
            sidf_pairs, sidf_run["readouts_by_op"][op],
            mode="sidf_inter_retention", allowed_visits=vis,
            behavioral_solved_by_id=sidf_run["behavioral_solved"],
        )
        pr_sc = (
            score_official_practice_local(practice_questions, practice_run["readouts_by_op"][op], vis)
            if (practice_questions is not None and practice_run is not None)
            else None
        )
        raw_scores[cid] = {"sfdi": sf_sc, "sidf_final": si_sc, "sidf_ret": sr_sc, "practice": pr_sc}
        mam_evals[cid] = build_mam01_candidate_evaluation(
            candidate_spec=spec,
            sfdi_score=sf_sc,
            sidf_final_score=si_sc,
            sidf_ret_score=sr_sc,
            practice_score=pr_sc,
            schedule_valid=sched["valid"],
            wall_seconds=total_wall,
            comparison_family_size=comparison_family_size,
        )
    return mam_evals, raw_scores


def _run_official_evalmath_preflight(
    *,
    preflight_script: Path,
    out_dir: Path,
    experiment_id: str,
    cand_score: Mapping[str, Any],
    base_score: Mapping[str, Any],
    sham_score: Mapping[str, Any],
    scientific_min_effect: str,
    target_effect: str,
    planned_comparisons: int,
    confirm_units_planned: int,
) -> dict[str, Any]:
    """Run pinned official EvalMath preflight.py (--strict --report) on independent dev pairs."""
    c_rows = cand_score["per_pair"]
    b_rows = base_score["per_pair"]
    s_rows = sham_score["per_pair"]
    assert len(c_rows) == len(b_rows) == len(s_rows)

    pilot_rows = []
    for cr, br, sr in zip(c_rows, b_rows, s_rows):
        assert cr["pair_id"] == br["pair_id"] == sr["pair_id"]
        eff = int(cr["pair_correct"]) - int(br["pair_correct"])
        sham_eff = int(sr["pair_correct"]) - int(br["pair_correct"])
        pilot_rows.append({
            "unit_id": cr["pair_id"],
            "paired_effect": str(eff),
            "sham_effects": [str(sham_eff)],
        })

    spec = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": "counterbalanced_pair_root",
        "alpha": "0.05",
        "scientific_min_effect": scientific_min_effect,
        "target_effect": target_effect,
        "measurement_resolution": f"1/{len(pilot_rows)}",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": planned_comparisons,
        "confirm_units_planned": confirm_units_planned,
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_rows,
    }
    in_path = out_dir / f"evalmath_preflight_{experiment_id}_input.json"
    out_path = out_dir / f"evalmath_preflight_{experiment_id}_output.json"
    in_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(preflight_script), "--pilot", str(in_path), "--strict", "--report"],
        capture_output=True, text=True, check=False,
    )
    if not proc.stdout.strip():
        raise RuntimeError(f"EvalMath preflight failed: rc={proc.returncode}, stderr={proc.stderr}")
    parsed = json.loads(proc.stdout)
    parsed["preflight_cli_exit_code"] = proc.returncode
    out_path.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
    return parsed


def _select_frozen_dev_candidate(mam_evals: Mapping[str, Any], pareto_summary: Mapping[str, Any]) -> dict[str, Any]:
    """Apply preregistered MAM-01 dev candidate selection rule BEFORE opening confirm."""
    contest_ids = [s["candidate_id"] for s in CONTEST_LANE_CANDIDATES]
    feasible = [mam_evals[cid] for cid in contest_ids if mam_evals[cid]["hard_feasible"]]

    admissible = [c for c in feasible if c["qualified_single_G"]]
    if admissible:
        winner = max(admissible, key=lambda c: (Q(c["utility"]), -Q(c["cost"]), c["candidate_id"]))
        mode = "ADMISSIBLE_QUALIFIED_MAX_UTILITY"
    else:
        # Empty admissible set on dev: pick Pareto-nondominated contest candidate with best worst-construct shortfall
        nd_set = set(pareto_summary["pareto_nondominated"])
        pool = [c for c in feasible if c["candidate_id"] in nd_set] or feasible

        def _shortfall_key(c: Mapping[str, Any]):
            margins = []
            for fl in PREREGISTERED_FLOORS:
                pt = Q(c["constructs"][fl.name]["point"])
                margins.append(pt - fl.floor)
            return (min(margins), Q(c["utility"]), -Q(c["cost"]), c["candidate_id"])

        winner = max(pool, key=_shortfall_key)
        mode = "EMPTY_ADMISSIBLE_DEV_SET_MINIMAX_SHORTFALL_PARETO"

    return {
        "candidate_id": winner["candidate_id"],
        "operator": winner["operator"],
        "visits": list(winner["visits"]),
        "selection_mode": mode,
        "dev_qualified_single_G": winner["qualified_single_G"],
        "dev_failed_floors_lcb": list(winner["failed_floors_lcb"]),
        "dev_failed_floors_point": list(winner["failed_floors_point"]),
        "dev_utility_exact": winner["utility"],
        "dev_utility_float": winner["utility_float"],
        "frozen_before_confirm_utc": _utc_now(),
    }


def run_stage1_dev_and_freeze(
    *,
    repo_root: Path,
    out_dir: Path,
    preflight_script: Path,
    practice_path: Path | None,
    key_file: Path | None,
) -> dict[str, Any]:
    from nnsight import CONFIG, TransformersModel, is_model_running

    out_dir.mkdir(parents=True, exist_ok=True)
    freeze_path = out_dir / "dev_freeze_receipt.json"
    if freeze_path.exists():
        print("[STAGE 1] dev_freeze_receipt.json already exists; refusing to overwrite frozen selection.", flush=True)
        return json.loads(freeze_path.read_text(encoding="utf-8"))

    splits = generate_all_splits()
    prior_audit = verify_zero_overlap_with_prior_campaigns(splits, repo_root)

    CONFIG.set_default_api_key(load_ndif_key(key_file))
    if not is_model_running(MODEL_ID, task="image-text-to-text"):
        raise RuntimeError(f"NDIF deployment for {MODEL_ID} is not running.")

    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    tok = model.tokenizer
    tok_audit = verify_single_token_options(splits, tok)
    control_mask_ids = build_static_control_mask_ids(tok)
    print(f"[STAGE 1] Verified 0 prior overlaps ({prior_audit['n_prior_prompts_indexed']} prior prompts checked), "
          f"0 multi-token options ({tok_audit['total_option_instances_checked']} checked), "
          f"static control mask size={len(control_mask_ids)}", flush=True)

    reg = write_frozen_registration(
        out_dir, splits,
        prior_overlap_audit=prior_audit,
        token_audit=tok_audit,
        preregistered_floors=PREREGISTERED_FLOORS,
        planned_contrasts=PLANNED_CONTRASTS,
    )
    print(f"[STAGE 1] Registered manifest_sha256={reg['manifest_sha256'][:16]}...", flush=True)

    prac_qs = load_official_practice_questions(practice_path)
    print(f"[STAGE 1] Running NDIF dev evaluation: practice={len(prac_qs)}, dev_sfdi={len(splits['dev_sfdi'])}p, dev_sidf={len(splits['dev_sidf'])}p...", flush=True)

    prac_run = run_single_position_ndif_eval(
        model, tok, prac_qs, UNION_EXTRACT_VISITS,
        control_mask_ids=control_mask_ids, collect_margins=False, chunk_size=10, label="practice_10",
    )
    dev_sfdi_items = _flatten_pairs(splits["dev_sfdi"])
    dev_sidf_items = _flatten_pairs(splits["dev_sidf"])
    dev_sfdi_run = run_single_position_ndif_eval(
        model, tok, dev_sfdi_items, UNION_EXTRACT_VISITS,
        control_mask_ids=control_mask_ids, collect_margins=False, chunk_size=40, label="dev_sfdi",
    )
    dev_sidf_run = run_single_position_ndif_eval(
        model, tok, dev_sidf_items, UNION_EXTRACT_VISITS,
        control_mask_ids=control_mask_ids, collect_margins=False, chunk_size=40, label="dev_sidf",
    )

    # Behavioral solve verification on dev
    sfdi_beh_acc = round(sum(dev_sfdi_run["behavioral_solved"].values()) / max(1, len(dev_sfdi_run["behavioral_solved"])), 4)
    sidf_beh_acc = round(sum(dev_sidf_run["behavioral_solved"].values()) / max(1, len(dev_sidf_run["behavioral_solved"])), 4)
    print(f"[STAGE 1] Dev behavioral top-1 solve: SFDI={sfdi_beh_acc:.4f}, SIDF={sidf_beh_acc:.4f} | "
          f"wall={prac_run['wall_seconds'] + dev_sfdi_run['wall_seconds'] + dev_sidf_run['wall_seconds']:.1f}s", flush=True)

    mam_evals, raw_scores = _evaluate_all_candidates_on_split(
        sfdi_pairs=splits["dev_sfdi"],
        sidf_pairs=splits["dev_sidf"],
        sfdi_run=dev_sfdi_run,
        sidf_run=dev_sidf_run,
        practice_questions=prac_qs,
        practice_run=prac_run,
        comparison_family_size=len(CONTEST_LANE_CANDIDATES),
    )
    contest_only_evals = [mam_evals[s["candidate_id"]] for s in CONTEST_LANE_CANDIDATES]
    pareto_dev = analyze_pareto_and_admission(contest_only_evals)
    frozen = _select_frozen_dev_candidate(mam_evals, pareto_dev)
    fcid = frozen["candidate_id"]

    print(f"[STAGE 1] Dev selection froze candidate: {fcid} ({frozen['selection_mode']}), "
          f"dev_u={frozen['dev_utility_float']:.4f}, dev_qualified={frozen['dev_qualified_single_G']}", flush=True)
    for c in contest_only_evals:
        sf = c["constructs"]["sfdi_pair_inter"]["point_float"]
        si = c["constructs"]["sidf_pair_final"]["point_float"]
        wsf = c["constructs"]["worst_family_sfdi_inter"]["point_float"]
        wsi = c["constructs"]["worst_family_sidf_final"]["point_float"]
        cov = c["constructs"]["pair_decisive_coverage"]["point_float"]
        pr = c["diagnostics_non_gating"]["official_practice_10_descriptive"]["pass_rate"]
        print(f"  [DEV] {c['candidate_id']:30s} sfdi={sf:.3f} sidf={si:.3f} w_sf={wsf:.3f} w_si={wsi:.3f} cov={cov:.3f} prac(desc)={pr:.2f} status={c['admission_status']}", flush=True)

    # Official EvalMath preflight on independent dev pairs (n=60 >= 59 -> nonparametric sham quantile calibrates!)
    pf_sfdi = _run_official_evalmath_preflight(
        preflight_script=preflight_script,
        out_dir=out_dir,
        experiment_id="ndif_p2_03_dev_sfdi_frozen_vs_starter",
        cand_score=raw_scores[fcid]["sfdi"],
        base_score=raw_scores["logit_starter"]["sfdi"],
        sham_score=raw_scores["orth_sham_control"]["sfdi"],
        scientific_min_effect="0.15",
        target_effect="0.30",
        planned_comparisons=len(PLANNED_CONTRASTS),
        confirm_units_planned=len(splits["confirm_sfdi"]),
    )
    pf_sidf = _run_official_evalmath_preflight(
        preflight_script=preflight_script,
        out_dir=out_dir,
        experiment_id="ndif_p2_03_dev_sidf_frozen_vs_starter",
        cand_score=raw_scores[fcid]["sidf_final"],
        base_score=raw_scores["logit_starter"]["sidf_final"],
        sham_score=raw_scores["orth_sham_control"]["sidf_final"],
        scientific_min_effect="0.10",
        target_effect="0.20",
        planned_comparisons=len(PLANNED_CONTRASTS),
        confirm_units_planned=len(splits["confirm_sidf"]),
    )
    print(f"[STAGE 1] EvalMath preflight SFDI: verdict={pf_sfdi['verdict']} gate={pf_sfdi['statistical_gate']} mean={pf_sfdi['mean_pilot_effect']} upper_sham_q={pf_sfdi.get('upper_sham_quantile')}", flush=True)
    print(f"[STAGE 1] EvalMath preflight SIDF: verdict={pf_sidf['verdict']} gate={pf_sidf['statistical_gate']} mean={pf_sidf['mean_pilot_effect']} upper_sham_q={pf_sidf.get('upper_sham_quantile')}", flush=True)

    receipt: dict[str, Any] = {
        "schema": "distillfall.ndif_p2_03_mam.dev_freeze_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "captured_utc": _utc_now(),
        "manifest_sha256": reg["manifest_sha256"],
        "static_control_mask_count": len(control_mask_ids),
        "ndif_cost": {
            "practice_wall_seconds": prac_run["wall_seconds"],
            "dev_sfdi_wall_seconds": dev_sfdi_run["wall_seconds"],
            "dev_sidf_wall_seconds": dev_sidf_run["wall_seconds"],
            "total_wall_seconds": round(prac_run["wall_seconds"] + dev_sfdi_run["wall_seconds"] + dev_sidf_run["wall_seconds"], 2),
            "ndif_requests": prac_run["ndif_requests"] + dev_sfdi_run["ndif_requests"] + dev_sidf_run["ndif_requests"],
            "paid_billing_usd": 0.0,
        },
        "behavioral_solve_dev": {
            "sfdi_prompt_top1_acc": sfdi_beh_acc,
            "sidf_prompt_top1_acc": sidf_beh_acc,
            "sfdi_both_solved_pairs": sum(
                1 for p in splits["dev_sfdi"]
                if dev_sfdi_run["behavioral_solved"][p["item_a"]["id"]] and dev_sfdi_run["behavioral_solved"][p["item_b"]["id"]]
            ),
            "sidf_both_solved_pairs": sum(
                1 for p in splits["dev_sidf"]
                if dev_sidf_run["behavioral_solved"][p["item_a"]["id"]] and dev_sidf_run["behavioral_solved"][p["item_b"]["id"]]
            ),
        },
        "evalmath_preflight_sfdi": pf_sfdi,
        "evalmath_preflight_sidf": pf_sidf,
        "dev_pareto_and_admission": pareto_dev,
        "frozen_candidate": frozen,
        "dev_candidates": mam_evals,
    }
    receipt["receipt_sha256"] = sha256_text(canonical_json(receipt))
    freeze_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE 1] Wrote {freeze_path} (sha256={receipt['receipt_sha256'][:16]}...)", flush=True)
    return receipt


def run_stage2_confirm(
    *,
    out_dir: Path,
    key_file: Path | None,
) -> dict[str, Any]:
    from nnsight import CONFIG, TransformersModel, is_model_running

    freeze_path = out_dir / "dev_freeze_receipt.json"
    conf_path = out_dir / "confirm_receipt.json"
    if not freeze_path.exists():
        raise RuntimeError("FAIL CLOSED: dev_freeze_receipt.json does not exist. Run dev_and_freeze first.")
    if conf_path.exists():
        print("[STAGE 2] confirm_receipt.json already exists; refusing to rerun sealed confirmation.", flush=True)
        return json.loads(conf_path.read_text(encoding="utf-8"))

    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    fcid = freeze["frozen_candidate"]["candidate_id"]
    conf_sfdi = [json.loads(l) for l in (out_dir / "split_confirm_sfdi_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    conf_sidf = [json.loads(l) for l in (out_dir / "split_confirm_sidf_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    CONFIG.set_default_api_key(load_ndif_key(key_file))
    if not is_model_running(MODEL_ID, task="image-text-to-text"):
        raise RuntimeError(f"NDIF deployment for {MODEL_ID} is not running.")

    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    tok = model.tokenizer
    control_mask_ids = build_static_control_mask_ids(tok)

    print(f"[STAGE 2] Running ONE-SHOT frozen confirmation (frozen={fcid}): confirm_sfdi={len(conf_sfdi)}p, confirm_sidf={len(conf_sidf)}p...", flush=True)
    sfdi_run = run_single_position_ndif_eval(
        model, tok, _flatten_pairs(conf_sfdi), UNION_EXTRACT_VISITS,
        control_mask_ids=control_mask_ids, collect_margins=True, chunk_size=40, label="confirm_sfdi",
    )
    sidf_run = run_single_position_ndif_eval(
        model, tok, _flatten_pairs(conf_sidf), UNION_EXTRACT_VISITS,
        control_mask_ids=control_mask_ids, collect_margins=True, chunk_size=40, label="confirm_sidf",
    )

    mam_evals, raw_scores = _evaluate_all_candidates_on_split(
        sfdi_pairs=conf_sfdi,
        sidf_pairs=conf_sidf,
        sfdi_run=sfdi_run,
        sidf_run=sidf_run,
        practice_questions=None,
        practice_run=None,
        comparison_family_size=len(CONTEST_LANE_CANDIDATES),
    )
    # Attach descriptive official practice scores from dev_freeze (same fixed 10 public questions, deterministic zero-weight!)
    for cid, ev in mam_evals.items():
        if cid in freeze["dev_candidates"]:
            ev["diagnostics_non_gating"]["official_practice_10_descriptive"] = (
                freeze["dev_candidates"][cid]["diagnostics_non_gating"]["official_practice_10_descriptive"]
            )

    contest_only_evals = [mam_evals[s["candidate_id"]] for s in CONTEST_LANE_CANDIDATES]
    pareto_confirm = analyze_pareto_and_admission(contest_only_evals)

    # Compute the 6 prospectively registered McNemar contrasts + exact Holm step-down adjustment
    contrast_rows = []
    raw_ps = []
    for cspec in PLANNED_CONTRASTS:
        cand_id = fcid if cspec["candidate_role"] == "frozen_candidate" else cspec["candidate_role"]
        base_id = cspec["baseline_id"]
        mode_key = "sfdi" if cspec["construct"] == "sfdi_pair_inter" else "sidf_final"
        mc = paired_contrast_between_candidates(raw_scores[cand_id][mode_key], raw_scores[base_id][mode_key])
        raw_ps.append(Q(mc["p_exact_rational"]))
        contrast_rows.append({
            **cspec,
            "resolved_candidate_id": cand_id,
            **mc,
        })
    holm_ps = holm_adjust_rational(raw_ps)
    for row, hp in zip(contrast_rows, holm_ps):
        row["p_holm_rational"] = str(hp)
        row["p_holm_float"] = round(float(hp), 6)

    # Discrete MAM-01 Section 3 tradeoff transitions from simplest baseline `logit_starter`
    construct_names = [f.name for f in PREREGISTERED_FLOORS]
    transitions_from_starter = {
        cid: classify_finite_transition(mam_evals["logit_starter"], mam_evals[cid], construct_names)
        for cid in (fcid, "logit_early_coda", "ilb_early_coda", "ilb_clean_early_coda", "ilb_clean_coda_bridge", "ilb_clean_coda_dual", "ilb_clean_coda5", "visit_adaptive_clean_bridge", "visit_adaptive_clean_dual", "ilb_clean_inter_only")
        if cid in mam_evals
    }

    # Summarize 16-visit continuous margin profiles (saved separately for scientific lane, NOT contest scoring)
    def _summarize_margins(pairs_list, margin_map, is_sfdi: bool):
        out = {}
        for op_name, by_id in margin_map.items():
            per_v = {}
            for v in UNION_EXTRACT_VISITS:
                pair_m_contrast = []
                pair_m_decoy = []
                for p in pairs_list:
                    ma = by_id[p["item_a"]["id"]][v]
                    mb = by_id[p["item_b"]["id"]][v]
                    if is_sfdi:
                        # ma[0] = logit(M_A) - logit(M_B), ma[1] = logit(M_A) - logit(F)
                        pair_m_contrast.append(0.5 * (ma[0] + mb[0]))
                        pair_m_decoy.append(0.5 * (ma[1] + mb[1]))
                    else:
                        # ma[2] = logit(F_A) - logit(F_B), -ma[1] = logit(F_A) - logit(M)
                        pair_m_contrast.append(0.5 * (ma[2] + mb[2]))
                        pair_m_decoy.append(0.5 * (-ma[1] - mb[1]))
                n = max(1, len(pair_m_contrast))
                per_v[str(v)] = {
                    "mean_target_vs_contrast": round(sum(pair_m_contrast) / n, 4),
                    "frac_pos_target_vs_contrast": round(sum(1 for x in pair_m_contrast if x > 0) / n, 4),
                    "mean_target_vs_decoy": round(sum(pair_m_decoy) / n, 4),
                    "frac_pos_target_vs_decoy": round(sum(1 for x in pair_m_decoy if x > 0) / n, 4),
                }
            out[op_name] = per_v
        return out

    margin_profiles = {
        "sfdi_60_pairs": _summarize_margins(conf_sfdi, sfdi_run["margins_by_op"], is_sfdi=True),
        "sidf_60_pairs": _summarize_margins(conf_sidf, sidf_run["margins_by_op"], is_sfdi=False),
    }

    # Behavioral solve summary per family on confirm
    def _beh_summary(pairs_list, beh_map):
        by_fam = {}
        for fam in REQUIRED_FAMILIES:
            sub = [p for p in pairs_list if p["family"] == fam]
            n_pr = 2 * len(sub)
            ok_pr = sum(int(beh_map[p["item_a"]["id"]]) + int(beh_map[p["item_b"]["id"]]) for p in sub)
            both = sum(1 for p in sub if beh_map[p["item_a"]["id"]] and beh_map[p["item_b"]["id"]])
            by_fam[fam] = {"prompts_solved": ok_pr, "prompts_total": n_pr, "pairs_both_solved": both, "pairs_total": len(sub)}
        tot_pr = 2 * len(pairs_list)
        tot_ok = sum(int(beh_map[p["item_a"]["id"]]) + int(beh_map[p["item_b"]["id"]]) for p in pairs_list)
        tot_both = sum(1 for p in pairs_list if beh_map[p["item_a"]["id"]] and beh_map[p["item_b"]["id"]])
        return {"overall_prompt_acc": round(tot_ok / max(1, tot_pr), 4), "overall_both_solved_pairs": tot_both, "n_pairs": len(pairs_list), "by_family": by_fam}

    # Final claim-local qualification verdict
    frozen_ev = mam_evals[fcid]
    if frozen_ev["qualified_single_G"]:
        final_verdict = "GO_QUALIFIED_FROZEN_CANDIDATE"
    elif pareto_confirm["release_decision"] == "GO":
        final_verdict = "HOLD_FROZEN_FAILED_ALT_ONLY_EXPLORATORY"
    else:
        final_verdict = "HOLD_NO_CONTEST_CANDIDATE_CLEARS_MULTI_OBJECTIVE_FLOORS"

    receipt: dict[str, Any] = {
        "schema": "distillfall.ndif_p2_03_mam.confirm_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "captured_utc": _utc_now(),
        "dev_freeze_receipt_sha256": freeze["receipt_sha256"],
        "frozen_candidate_id": fcid,
        "frozen_candidate_verdict": frozen_ev["admission_status"],
        "overall_release_verdict": final_verdict,
        "ndif_cost": {
            "confirm_sfdi_wall_seconds": sfdi_run["wall_seconds"],
            "confirm_sidf_wall_seconds": sidf_run["wall_seconds"],
            "total_wall_seconds": round(sfdi_run["wall_seconds"] + sidf_run["wall_seconds"], 2),
            "ndif_requests": sfdi_run["ndif_requests"] + sidf_run["ndif_requests"],
            "paid_billing_usd": 0.0,
        },
        "behavioral_solve_confirm": {
            "sfdi": _beh_summary(conf_sfdi, sfdi_run["behavioral_solved"]),
            "sidf": _beh_summary(conf_sidf, sidf_run["behavioral_solved"]),
        },
        "pareto_and_admission": pareto_confirm,
        "planned_contrasts_holm": contrast_rows,
        "transitions_from_starter": transitions_from_starter,
        "confirm_candidates": mam_evals,
        "per_family_detailed_tables": {
            cid: {
                "sfdi_by_family": raw_scores[cid]["sfdi"]["by_family"],
                "sidf_final_by_family": raw_scores[cid]["sidf_final"]["by_family"],
                "sidf_ret_by_family": raw_scores[cid]["sidf_ret"]["by_family"],
            }
            for cid in (fcid, "logit_starter", "logit_early_coda", "ilb_banked_p2_01", "ilb_early_coda", "ilb_clean_early_coda", "ilb_clean_coda_bridge", "ilb_clean_coda_dual", "ilb_clean_coda5", "visit_adaptive_clean_bridge", "visit_adaptive_clean_dual", "ilb_clean_inter_only", "orth_sham_control", "final_pass_output_oracle")
            if cid in raw_scores
        },
        "visit_margin_profiles_observational": margin_profiles,
    }
    receipt["receipt_sha256"] = sha256_text(canonical_json(receipt))
    conf_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(f"\n[STAGE 2] === ONE-SHOT CONFIRMATION COMPLETE ({final_verdict}) ===", flush=True)
    for c in contest_only_evals:
        sf = c["constructs"]["sfdi_pair_inter"]
        si = c["constructs"]["sidf_pair_final"]
        wsf = c["constructs"]["worst_family_sfdi_inter"]
        wsi = c["constructs"]["worst_family_sidf_final"]
        cov = c["constructs"]["pair_decisive_coverage"]
        nd = "*" if c["candidate_id"] in pareto_confirm["pareto_nondominated"] else " "
        print(
            f"  {nd} {c['candidate_id']:29s} SFDI={sf['point_float']:.3f}(L={sf['lcb_single_float']:.3f}) "
            f"SIDF={si['point_float']:.3f}(L={si['lcb_single_float']:.3f}) "
            f"wSF={wsf['point_float']:.3f} wSI={wsi['point_float']:.3f} cov={cov['point_float']:.3f} "
            f"u={c['utility_float']:.3f} [{c['admission_status']}]",
            flush=True,
        )
    print(f"[STAGE 2] Wrote {conf_path} (sha256={receipt['receipt_sha256'][:16]}...)", flush=True)
    return receipt


def run_stage3_scientific_diagnostic(
    *,
    out_dir: Path,
    key_file: Path | None,
    pairs_per_family: int = 8,
) -> dict[str, Any]:
    """Separate off-interface scientific lane (EXPLICITLY NOT A CONTEST SUBMISSION).

    Runs an all-position weight-free localization scan across every prompt token position
    on 32 benign SFDI pairs (8/family = 64 prompts) at visits [24, 36, 43, 44, 47] to diagnose
    whether intermediate answers that are invisible at read_pos (<|content_text|>) appear at
    earlier prompt positions (e.g. step-1 boundary) OR are absent from lm_head at every position.
    Also records exact radial block-gauge invariance verification and GAUGE-03 non-identifiability.
    """
    import torch
    from nnsight import CONFIG, TransformersModel, is_model_running

    diag_path = out_dir / "scientific_diagnostic_receipt.json"
    if diag_path.exists():
        print("[STAGE 3] scientific_diagnostic_receipt.json already exists.", flush=True)
        return json.loads(diag_path.read_text(encoding="utf-8"))

    conf_sfdi = [json.loads(l) for l in (out_dir / "split_confirm_sfdi_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    subset_pairs = []
    for fam in REQUIRED_FAMILIES:
        fam_ps = [p for p in conf_sfdi if p["family"] == fam][:pairs_per_family]
        subset_pairs.extend(fam_ps)
    items = _flatten_pairs(subset_pairs)

    CONFIG.set_default_api_key(load_ndif_key(key_file))
    if not is_model_running(MODEL_ID, task="image-text-to-text"):
        raise RuntimeError(f"NDIF deployment for {MODEL_ID} is not running.")
    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    tok = model.tokenizer
    cfg = model.config.text_config
    control_mask_ids = build_static_control_mask_ids(tok)
    mask_ids_list = [int(x) for x in control_mask_ids]  # tiny (~140 ints)

    scan_visits = [24, 36, 43, 44, 47]
    addrs = [_visit_address(cfg, v) for v in scan_visits]

    print(f"[STAGE 3 — SEPARATE SCIENTIFIC LANE (NOT A SUBMISSION)] All-position scan on {len(subset_pairs)} pairs ({len(items)} prompts)...", flush=True)
    t0 = time.monotonic()
    per_item_scan: dict[str, Any] = {}

    for start in range(0, len(items), 32):
        chunk = items[start : start + 32]
        prepped = []
        for it in chunk:
            ids = tok(it["model_input"], add_special_tokens=False)["input_ids"]
            # Locate prompt region after "<|message_user|><|content_text|>" to scan all meaningful prompt positions
            tok_strs = [tok.decode([tid]) for tid in ids]
            user_start = 0
            for idx_t, ts in enumerate(tok_strs):
                if ts == "<|message_user|>":
                    user_start = min(len(ids) - 1, idx_t + 2)
            # Exclude positions where the target string itself literally appears as a prompt token!
            t_inter_n = norm_token(it["intermediate"])
            t_final_n = norm_token(it["final"])
            t_contrast_n = norm_token(it["contrast_intermediate"])
            prepped.append({
                "id": it["id"],
                "ids": ids,
                "tok_strs": tok_strs,
                "user_start": user_start,
                "inter_tid": tok.encode(it["intermediate"], add_special_tokens=False)[0],
                "contrast_tid": tok.encode(it["contrast_intermediate"], add_special_tokens=False)[0],
                "final_tid": tok.encode(it["final"], add_special_tokens=False)[0],
                "inter_norm": t_inter_n,
                "contrast_norm": t_contrast_n,
                "final_norm": t_final_n,
            })

        def _exec_scan():
            with model.session(remote=True):
                llm = model.model.language_model
                chunk_out = {}
                for pinfo in prepped:
                    ids = pinfo["ids"]
                    u0 = pinfo["user_start"]
                    tensors = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
                    with model.trace(tensors) as tracer:
                        per_v_h = []
                        for li, ri in addrs:
                            for _ in tracer.iter[ri]:
                                # Capture ALL positions [u0 : seq_len] at this visit!
                                given = llm.layers[li].inputs[0]
                                per_v_h.append(given[0][0, u0:].detach().clone())
                    head_dev = per_v_h[-1].device
                    mask_dev = torch.tensor(mask_ids_list, dtype=torch.long, device=head_dev)
                    t10_list, md_list = [], []
                    for h_seq in per_v_h:
                        lg = model.lm_head(llm.norm(h_seq.to(head_dev).to(torch.bfloat16))).float()
                        lg[:, mask_dev] = float("-inf")
                        t10_list.append(lg.topk(10, dim=-1).indices.cpu())
                        md_list.append((lg[:, pinfo["inter_tid"]] - lg[:, pinfo["contrast_tid"]]).cpu())
                    chunk_out[pinfo["id"]] = {
                        "top10": torch.stack(t10_list, dim=0),
                        "m_diff": torch.stack(md_list, dim=0),
                    }
                saved = chunk_out.save()
            return saved

        res = _retry_ndif(_exec_scan, f"sci_allpos[{start}:{start + len(chunk)}]")
        for pinfo in prepped:
            item_t10 = res[pinfo["id"]]["top10"]
            item_md = res[pinfo["id"]]["m_diff"]
            u0 = pinfo["user_start"]
            tok_strs = pinfo["tok_strs"]
            seq_len = len(tok_strs)
            last_rel = (seq_len - 1) - u0
            inter_n = pinfo["inter_norm"]
            contrast_n = pinfo["contrast_norm"]
            final_n = pinfo["final_norm"]

            # Track non-echo positions (where prompt token itself != intermediate, preventing trivial input echo!)
            non_echo_rel = [rel for rel in range(last_rel) if norm_token(tok_strs[u0 + rel]) != inter_n]

            v_summary = {}
            for vi, v in enumerate(scan_visits):
                top10, m_diff = item_t10[vi], item_md[vi]
                # Final read_pos hit
                last_toks = [norm_token(tok.decode([int(tid)])) for tid in top10[last_rel].tolist()]
                last_hit = inter_n in last_toks
                last_beats_contrast = last_hit and (
                    contrast_n not in last_toks or last_toks.index(inter_n) < last_toks.index(contrast_n)
                )
                # Earlier non-echo prompt positions
                earlier_hits = []
                for rel in non_echo_rel:
                    ptoks = [norm_token(tok.decode([int(tid)])) for tid in top10[rel].tolist()]
                    if inter_n in ptoks:
                        beats_c = (contrast_n not in ptoks) or (ptoks.index(inter_n) < ptoks.index(contrast_n))
                        earlier_hits.append({
                            "abs_pos": u0 + rel,
                            "rel_from_end": (seq_len - 1) - (u0 + rel),
                            "token": tok_strs[u0 + rel],
                            "rank": ptoks.index(inter_n) + 1,
                            "beats_contrast": beats_c,
                            "margin_vs_contrast": round(float(m_diff[rel].item()), 3),
                        })
                best_earlier_margin = max((float(m_diff[rel].item()) for rel in non_echo_rel), default=None)
                v_summary[str(v)] = {
                    "read_pos_inter_top10": last_hit,
                    "read_pos_inter_beats_contrast": last_beats_contrast,
                    "read_pos_margin_vs_contrast": round(float(m_diff[last_rel].item()), 3),
                    "any_earlier_non_echo_top10": len(earlier_hits) > 0,
                    "any_earlier_non_echo_beats_contrast": any(h["beats_contrast"] for h in earlier_hits),
                    "n_earlier_hits": len(earlier_hits),
                    "best_earlier_margin_vs_contrast": round(best_earlier_margin, 3) if best_earlier_margin is not None else None,
                    "sample_earlier_hits": earlier_hits[:3],
                }
            per_item_scan[pinfo["id"]] = v_summary

    wall_s = round(time.monotonic() - t0, 2)

    # Aggregate per family: read_pos vs earlier non-echo prompt positions (both-sides pair level!)
    fam_summary = {}
    for fam in REQUIRED_FAMILIES:
        fps = [p for p in subset_pairs if p["family"] == fam]
        fv = {}
        for v in scan_visits:
            vs = str(v)
            rp_both = sum(1 for p in fps if per_item_scan[p["item_a"]["id"]][vs]["read_pos_inter_beats_contrast"] and per_item_scan[p["item_b"]["id"]][vs]["read_pos_inter_beats_contrast"])
            ea_both = sum(1 for p in fps if per_item_scan[p["item_a"]["id"]][vs]["any_earlier_non_echo_beats_contrast"] and per_item_scan[p["item_b"]["id"]][vs]["any_earlier_non_echo_beats_contrast"])
            either_both = sum(
                1 for p in fps
                if (per_item_scan[p["item_a"]["id"]][vs]["read_pos_inter_beats_contrast"] or per_item_scan[p["item_a"]["id"]][vs]["any_earlier_non_echo_beats_contrast"])
                and (per_item_scan[p["item_b"]["id"]][vs]["read_pos_inter_beats_contrast"] or per_item_scan[p["item_b"]["id"]][vs]["any_earlier_non_echo_beats_contrast"])
            )
            rp_m = sum(0.5 * (per_item_scan[p["item_a"]["id"]][vs]["read_pos_margin_vs_contrast"] + per_item_scan[p["item_b"]["id"]][vs]["read_pos_margin_vs_contrast"]) for p in fps) / max(1, len(fps))
            ea_m = sum(0.5 * ((per_item_scan[p["item_a"]["id"]][vs]["best_earlier_margin_vs_contrast"] or 0.0) + (per_item_scan[p["item_b"]["id"]][vs]["best_earlier_margin_vs_contrast"] or 0.0)) for p in fps) / max(1, len(fps))
            fv[vs] = {
                "n_pairs": len(fps),
                "read_pos_both_beats_contrast": rp_both,
                "earlier_non_echo_both_beats_contrast": ea_both,
                "any_pos_both_beats_contrast": either_both,
                "mean_read_pos_margin": round(rp_m, 3),
                "mean_best_earlier_margin": round(ea_m, 3),
            }
        fam_summary[fam] = fv

    # GAUGE-03 local numerical invariance check on ILB vs raw Euclidean sum
    from .lenses import compute_ilb_state
    g = torch.Generator().manual_seed(20261224)
    h0 = torch.randn(2304, generator=g)
    B0 = torch.randn(4, 2304, generator=g)
    scales = torch.tensor([1.0, 1.0, 7.3, 0.19]).unsqueeze(-1)
    s_h = 4.2
    ilb_base = compute_ilb_state(h0, B0, 44, depth_weighted=False, orth_preloop=True)
    ilb_scaled = compute_ilb_state(h0 * s_h, B0 * scales, 44, depth_weighted=False, orth_preloop=True)
    ilb_rel_err = float((ilb_base - ilb_scaled).norm() / (ilb_base.norm() + 1e-12))
    raw_base = (B0[2:].sum(dim=0) + h0)
    raw_scaled = ((B0 * scales)[2:].sum(dim=0) + h0 * s_h)
    raw_cos_drift = float(1.0 - torch.nn.functional.cosine_similarity(raw_base.unsqueeze(0), raw_scaled.unsqueeze(0)).item())

    receipt: dict[str, Any] = {
        "schema": "distillfall.ndif_p2_03_mam.scientific_diagnostic_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "lane": "SEPARATE_SCIENTIFIC_DIAGNOSTIC_LANE",
        "contest_submission_eligible": False,
        "captured_utc": _utc_now(),
        "wall_seconds": wall_s,
        "n_pairs": len(subset_pairs),
        "n_prompts": len(items),
        "scan_visits": scan_visits,
        "all_position_localization_by_family": fam_summary,
        "gauge03_invariance_and_non_identifiability": {
            "ilb_radial_block_rescale_rel_err": round(ilb_rel_err, 9),
            "raw_euclidean_sum_cosine_drift": round(raw_cos_drift, 6),
            "causal_mechanism_identification": "UNKNOWN_OBSERVATIONAL_DECODABILITY_ONLY",
            "gl_d_gauge_identification": "UNKNOWN_OBSERVATIONAL_DECODABILITY_ONLY",
            "note": (
                "Per BPD GAUGE-03, radial block-scale invariance certifies only invariance to positive "
                "per-block scalar rescaling in the readout map; observational decodability across "
                "visits or token positions does NOT identify a causal circuit or full GL(d) gauge."
            ),
        },
        "per_item_scan": per_item_scan,
    }
    receipt["receipt_sha256"] = sha256_text(canonical_json(receipt))
    diag_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE 3] Completed all-position scan in {wall_s}s -> {diag_path}", flush=True)
    for fam, fv in fam_summary.items():
        s44 = fv["44"]
        s36 = fv["36"]
        print(f"  [SCI-ALLPOS] {fam:18s} v36(rp={s36['read_pos_both_beats_contrast']}/8, early={s36['earlier_non_echo_both_beats_contrast']}/8) "
              f"v44(rp={s44['read_pos_both_beats_contrast']}/8, early={s44['earlier_non_echo_both_beats_contrast']}/8, any={s44['any_pos_both_beats_contrast']}/8)", flush=True)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NDIF-P2-03 Multi-Objective Scientific Fidelity Runner")
    ap.add_argument("--stage", choices=["dev_and_freeze", "confirm", "scientific_diagnostic"], required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/ndif-p2-03-mam"))
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--preflight-script", type=Path, required=False)
    ap.add_argument("--practice-path", type=Path, required=False)
    ap.add_argument("--key-file", type=Path, required=False)
    args = ap.parse_args(argv)

    if args.stage == "dev_and_freeze":
        if args.preflight_script is None:
            raise ValueError("--preflight-script required for dev_and_freeze")
        run_stage1_dev_and_freeze(
            repo_root=args.repo_root,
            out_dir=args.out_dir,
            preflight_script=args.preflight_script,
            practice_path=args.practice_path,
            key_file=args.key_file,
        )
    elif args.stage == "confirm":
        run_stage2_confirm(out_dir=args.out_dir, key_file=args.key_file)
    elif args.stage == "scientific_diagnostic":
        run_stage3_scientific_diagnostic(out_dir=args.out_dir, key_file=args.key_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
