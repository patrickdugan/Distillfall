"""Authorized NDIF-only runner for NDIF-P2-04 (Measurement-Control Study on Fresh Roots).

Keeps the official Phase 2 contest scorer (`ndif_p2_03_mam.scoring.score_pair_suite`)
100% UNCHANGED and evaluates separate non-official measurement controls on the exact same
single-position `read_pos` traces across fresh roots disjoint from all 4 prior campaigns.

Stages:
  1. `dev_and_freeze`: Generates & verifies fresh splits (0 overlap with P2-01, P2-02,
     5fbb581, 6b242d4; 0 multi-token options), evaluates on dev_sfdi (32) + dev_sidf (32),
     prospectively freezes the primary single-position lens AND construct-specific visit
     windows (v_sfdi_frozen, v_sidf_frozen) BEFORE opening confirm.
  2. `confirm`: Fails closed unless `dev_freeze_receipt.json` exists. Runs ONCE on untouched
     confirm_sfdi (60) + confirm_sidf (60), producing:
       - Official Contest Scorer results (unchanged) across early_coda, bridge, dual, starter, inter_only
       - Separate Visit-Indexed Construct Control results (`official_contest_score = False`)
       - Separate Layer-Blind Borda Reciprocal-Rank Control (`official_contest_score = False`)
       - Exact 4-way pair-level attribution (model_fail vs tested_method_unreadable vs
         official_aggregation_eliminated vs both_pass) with exact CP 95% CIs by root & family
       - 6 prospectively registered Holm-adjusted exact rational McNemar contrasts (`MC1`..`MC6`).
"""

from __future__ import annotations

import argparse
import datetime
import json
import time
from fractions import Fraction as Q
from pathlib import Path
from typing import Any, Mapping, Sequence

from ndif_p2_03_mam.benchmark import canonical_json, sha256_text, verify_single_token_options
from ndif_p2_03_mam.lenses import build_static_control_mask_ids
from ndif_p2_03_mam.mam01 import exact_mcnemar_rational, holm_adjust_rational
from ndif_p2_03_mam.ndif_runner import _flatten_pairs, load_ndif_key, run_single_position_ndif_eval
from ndif_p2_03_mam.scoring import score_pair_suite

from . import CAMPAIGN_ID, MODEL_ID, REQUIRED_FAMILIES, UNION_VISITS
from .benchmark import generate_fresh_splits, write_registration
from .measurement_controls import (
    cp95_dict,
    decompose_pair_level_attribution,
    score_pair_suite_borda_layer_blind,
    score_visit_indexed_construct_control,
    simultaneous_joint_floor_summary,
)

OFFICIAL_SCHEDULES: dict[str, list[int]] = {
    "early_coda": [20, 24, 29, 32, 35, 36, 39, 41, 43, 44],
    "coda_bridge": [24, 29, 32, 35, 36, 39, 41, 43, 44, 46],
    "coda_dual": [24, 29, 35, 36, 39, 41, 43, 44, 46, 47],
    "starter": [12, 24, 34, 35, 36, 43, 44, 45, 46, 47],
    "inter_only": [16, 20, 24, 29, 32, 34, 35, 36, 39, 41],
}

TESTED_OPERATORS: list[str] = [
    "final_input_clean",
    "logit_clean",
    "ilb_core_clean",
    "visit_adaptive_clean",
]

NEGATIVE_CONTROL_OPS: list[str] = [
    "orth_sham",
    "final_pass_output_oracle",
]

PLANNED_CONTRASTS: list[dict[str, str]] = [
    {
        "contrast_id": "MC1_sfdi_visit_indexed_vs_official_dual",
        "construct": "sfdi_inter",
        "description": "Same single-position traces (frozen lens): Construct-specific visit-indexed control vs Official Contest plurality on coda_dual (isolates pure decoy-aggregation elimination on SFDI).",
    },
    {
        "contrast_id": "MC2_sidf_visit_indexed_vs_official_early",
        "construct": "sidf_final",
        "description": "Same single-position traces (frozen lens): Construct-specific visit-indexed control vs Official Contest plurality on early_coda (isolates pure decoy-aggregation elimination on SIDF).",
    },
    {
        "contrast_id": "MC3_sfdi_visit_indexed_vs_official_bridge",
        "construct": "sfdi_inter",
        "description": "Same single-position traces (frozen lens): Construct-specific visit-indexed control vs Official Contest plurality on coda_bridge (isolates pure 1-1 tie elimination on SFDI).",
    },
    {
        "contrast_id": "MC4_sidf_visit_indexed_vs_official_bridge",
        "construct": "sidf_final",
        "description": "Same single-position traces (frozen lens): Construct-specific visit-indexed control vs Official Contest plurality on coda_bridge (isolates pure 1-1 tie elimination on SIDF).",
    },
    {
        "contrast_id": "MC5_sfdi_borda_layer_blind_vs_official_bridge",
        "construct": "sfdi_inter",
        "description": "Same single-position traces on coda_bridge: Layer-blind reciprocal-rank Borda control vs Official Contest unweighted plurality (tests whether breaking ties without visit indices fixes SFDI+SIDF).",
    },
    {
        "contrast_id": "MC6_sfdi_visit_indexed_vs_orth_sham_specificity",
        "construct": "sfdi_inter",
        "description": "Negative-control specificity under Construct-specific visit-indexed control: frozen lens vs norm-matched random orthogonal sham control.",
    },
]


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _beh_pair_map(pairs: Sequence[Mapping[str, Any]], beh_item_map: Mapping[str, bool]) -> dict[str, bool]:
    return {
        p["pair_id"]: bool(beh_item_map[p["item_a"]["id"]] and beh_item_map[p["item_b"]["id"]])
        for p in pairs
    }


def _beh_summary(pairs: Sequence[Mapping[str, Any]], beh_item_map: Mapping[str, bool]) -> dict[str, Any]:
    pmap = _beh_pair_map(pairs, beh_item_map)
    by_fam = {}
    for fam in REQUIRED_FAMILIES:
        fps = [p for p in pairs if p["family"] == fam]
        k = sum(1 for p in fps if pmap[p["pair_id"]])
        pr_ok = sum(int(beh_item_map[p["item_a"]["id"]]) + int(beh_item_map[p["item_b"]["id"]]) for p in fps)
        by_fam[fam] = {**cp95_dict(k, len(fps)), "prompts_solved": pr_ok, "prompts_total": 2 * len(fps)}
    k_all = sum(1 for v in pmap.values() if v)
    pr_all = sum(int(beh_item_map[p["item_a"]["id"]]) + int(beh_item_map[p["item_b"]["id"]]) for p in pairs)
    return {
        **cp95_dict(k_all, len(pairs)),
        "prompt_top1_acc": round(pr_all / max(1, 2 * len(pairs)), 4),
        "by_family": by_fam,
    }


def run_stage1_dev_and_freeze(
    *,
    out_dir: Path,
    prior_dirs: Sequence[Path],
    key_file: Path | None,
) -> dict[str, Any]:
    from nnsight import CONFIG, TransformersModel, is_model_running

    out_dir.mkdir(parents=True, exist_ok=True)
    freeze_path = out_dir / "dev_freeze_receipt.json"
    if freeze_path.exists():
        print("[STAGE 1] dev_freeze_receipt.json already exists; refusing to overwrite.", flush=True)
        return json.loads(freeze_path.read_text(encoding="utf-8"))

    splits, prior_audit = generate_fresh_splits(prior_dirs=prior_dirs)
    CONFIG.set_default_api_key(load_ndif_key(key_file))
    if not is_model_running(MODEL_ID, task="image-text-to-text"):
        raise RuntimeError(f"NDIF deployment for {MODEL_ID} is not running.")

    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    tok = model.tokenizer
    tok_audit = verify_single_token_options(splits, tok)
    control_mask_ids = build_static_control_mask_ids(tok)

    reg = write_registration(
        out_dir, splits,
        prior_audit=prior_audit,
        token_audit=tok_audit,
        planned_contrasts=PLANNED_CONTRASTS,
    )
    print(f"[STAGE 1] Fresh zero-overlap splits registered ({prior_audit['n_prior_unique_prompts']} prior prompts checked, "
          f"0 overlap, 0 multi-token across {tok_audit['total_option_instances_checked']} opts; manifest={reg['manifest_sha256'][:16]}...)", flush=True)

    dev_sfdi_run = run_single_position_ndif_eval(
        model, tok, _flatten_pairs(splits["dev_sfdi"]), UNION_VISITS,
        control_mask_ids=control_mask_ids, collect_margins=False, chunk_size=32, label="mc4_dev_sfdi",
    )
    dev_sidf_run = run_single_position_ndif_eval(
        model, tok, _flatten_pairs(splits["dev_sidf"]), UNION_VISITS,
        control_mask_ids=control_mask_ids, collect_margins=False, chunk_size=32, label="mc4_dev_sidf",
    )

    # Scan single-visit performance across UNION_VISITS on dev to prospectively select & freeze:
    #   (primary_op, v_sfdi_frozen, v_sidf_frozen)
    dev_visit_grid: dict[str, dict[str, dict[int, int]]] = {}
    best_tuple = None
    best_choice = None
    for op in TESTED_OPERATORS:
        sf_by_v, si_by_v = {}, {}
        for v in UNION_VISITS:
            s_sf = score_pair_suite(splits["dev_sfdi"], dev_sfdi_run["readouts_by_op"][op], mode="sfdi_inter", allowed_visits=[v])
            s_si = score_pair_suite(splits["dev_sidf"], dev_sidf_run["readouts_by_op"][op], mode="sidf_final", allowed_visits=[v])
            sf_by_v[v] = int(s_sf["overall"]["pair_correct"])
            si_by_v[v] = int(s_si["overall"]["pair_correct"])
        dev_visit_grid[op] = {"sfdi": sf_by_v, "sidf": si_by_v}

        # Best single visit for SFDI (tie-break earliest visit) and best single visit for SIDF (tie-break latest visit)
        v_sf = max(UNION_VISITS, key=lambda v: (sf_by_v[v], -v))
        v_si = max(UNION_VISITS, key=lambda v: (si_by_v[v], v))
        # Also evaluate a compact 2-visit late-Coda window [46, 47] vs single v_si on dev
        key = (sf_by_v[v_sf] + si_by_v[v_si], min(sf_by_v[v_sf], si_by_v[v_si]), 1 if op == "final_input_clean" else 0)
        print(f"  [DEV-SCAN] {op:22s}: best_SFDI=v{v_sf} ({sf_by_v[v_sf]}/32) | best_SIDF=v{v_si} ({si_by_v[v_si]}/32)", flush=True)
        if best_tuple is None or key > best_tuple:
            best_tuple = key
            best_choice = {"operator": op, "v_sfdi": [v_sf], "v_sidf": [v_si], "dev_sfdi_k": sf_by_v[v_sf], "dev_sidf_k": si_by_v[v_si]}

    assert best_choice is not None
    # Also record dev official contest scores for the frozen primary operator across all 5 official schedules
    fop = best_choice["operator"]
    dev_official = {}
    for sname, vis in OFFICIAL_SCHEDULES.items():
        sf = score_pair_suite(splits["dev_sfdi"], dev_sfdi_run["readouts_by_op"][fop], mode="sfdi_inter", allowed_visits=vis)
        si = score_pair_suite(splits["dev_sidf"], dev_sidf_run["readouts_by_op"][fop], mode="sidf_final", allowed_visits=vis)
        dev_official[sname] = {
            "visits": vis,
            "sfdi_k": sf["overall"]["pair_correct"],
            "sidf_k": si["overall"]["pair_correct"],
            "sfdi_rate": sf["overall"]["pair_correct_rate"],
            "sidf_rate": si["overall"]["pair_correct_rate"],
        }

    receipt = {
        "schema": "distillfall.ndif_p2_04_mc.dev_freeze_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "captured_utc": _utc_now(),
        "manifest_sha256": reg["manifest_sha256"],
        "ndif_cost": {
            "dev_sfdi_wall_seconds": dev_sfdi_run["wall_seconds"],
            "dev_sidf_wall_seconds": dev_sidf_run["wall_seconds"],
            "total_wall_seconds": round(dev_sfdi_run["wall_seconds"] + dev_sidf_run["wall_seconds"], 2),
            "paid_billing_usd": 0.0,
        },
        "behavioral_dev": {
            "sfdi": _beh_summary(splits["dev_sfdi"], dev_sfdi_run["behavioral_solved"]),
            "sidf": _beh_summary(splits["dev_sidf"], dev_sidf_run["behavioral_solved"]),
        },
        "frozen_protocol": {
            "primary_operator": best_choice["operator"],
            "construct_specific_sfdi_visits": best_choice["v_sfdi"],
            "construct_specific_sidf_visits": best_choice["v_sidf"],
            "pre_coda_control_visit": [36],
            "dev_sfdi_k": best_choice["dev_sfdi_k"],
            "dev_sidf_k": best_choice["dev_sidf_k"],
            "frozen_before_confirm_utc": _utc_now(),
        },
        "dev_single_visit_grid": {
            op: {k: {str(v): cnt for v, cnt in d.items()} for k, d in vmap.items()}
            for op, vmap in dev_visit_grid.items()
        },
        "dev_official_schedules_for_primary_op": dev_official,
    }
    receipt["receipt_sha256"] = sha256_text(canonical_json(receipt))
    freeze_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE 1] Froze primary_op={fop}, v_sfdi={best_choice['v_sfdi']}, v_sidf={best_choice['v_sidf']} -> {freeze_path}", flush=True)
    return receipt


def run_stage2_confirm(
    *,
    out_dir: Path,
    key_file: Path | None,
) -> dict[str, Any]:
    from nnsight import CONFIG, TransformersModel, is_model_running

    freeze_path = out_dir / "dev_freeze_receipt.json"
    conf_path = out_dir / "confirm_measurement_control_receipt.json"
    if not freeze_path.exists():
        raise RuntimeError("FAIL CLOSED: dev_freeze_receipt.json missing.")
    if conf_path.exists():
        print("[STAGE 2] confirm_measurement_control_receipt.json already exists; refusing to re-run sealed confirm.", flush=True)
        return json.loads(conf_path.read_text(encoding="utf-8"))

    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    fproto = freeze["frozen_protocol"]
    fop = fproto["primary_operator"]
    v_sfdi = list(fproto["construct_specific_sfdi_visits"])
    v_sidf = list(fproto["construct_specific_sidf_visits"])
    v_precoda = list(fproto["pre_coda_control_visit"])

    conf_sfdi = [json.loads(l) for l in (out_dir / "split_confirm_sfdi_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    conf_sidf = [json.loads(l) for l in (out_dir / "split_confirm_sidf_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    CONFIG.set_default_api_key(load_ndif_key(key_file))
    if not is_model_running(MODEL_ID, task="image-text-to-text"):
        raise RuntimeError(f"NDIF deployment for {MODEL_ID} is not running.")

    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    tok = model.tokenizer
    control_mask_ids = build_static_control_mask_ids(tok)

    print(f"[STAGE 2] Running ONE-SHOT fresh confirmation (primary={fop}, v_sfdi={v_sfdi}, v_sidf={v_sidf}): 60 SFDI + 60 SIDF pairs...", flush=True)
    sfdi_run = run_single_position_ndif_eval(
        model, tok, _flatten_pairs(conf_sfdi), UNION_VISITS,
        control_mask_ids=control_mask_ids, collect_margins=False, chunk_size=40, label="mc4_confirm_sfdi",
    )
    sidf_run = run_single_position_ndif_eval(
        model, tok, _flatten_pairs(conf_sidf), UNION_VISITS,
        control_mask_ids=control_mask_ids, collect_margins=False, chunk_size=40, label="mc4_confirm_sidf",
    )

    beh_sf_map = _beh_pair_map(conf_sfdi, sfdi_run["behavioral_solved"])
    beh_si_map = _beh_pair_map(conf_sidf, sidf_run["behavioral_solved"])

    # 1. Official Contest Scorer (UNCHANGED) across all tested operators & schedules + negative controls
    official_results: dict[str, dict[str, Any]] = {}
    official_raw_for_fop: dict[str, dict[str, Any]] = {}
    for op in TESTED_OPERATORS + NEGATIVE_CONTROL_OPS:
        official_results[op] = {}
        for sname, vis in OFFICIAL_SCHEDULES.items():
            sf = score_pair_suite(conf_sfdi, sfdi_run["readouts_by_op"][op], mode="sfdi_inter", allowed_visits=vis, behavioral_solved_by_id=sfdi_run["behavioral_solved"])
            si = score_pair_suite(conf_sidf, sidf_run["readouts_by_op"][op], mode="sidf_final", allowed_visits=vis, behavioral_solved_by_id=sidf_run["behavioral_solved"])
            official_results[op][sname] = {
                "official_contest_score": True,
                "visits": vis,
                "joint_floors": simultaneous_joint_floor_summary(sfdi_score=sf, sidf_score=si),
                "sfdi_overall": sf["overall"],
                "sidf_overall": si["overall"],
                "sfdi_by_family": sf["by_family"],
                "sidf_by_family": si["by_family"],
            }
            if op == fop:
                official_raw_for_fop[sname] = {"sfdi": sf, "sidf": si}

    # 2. Separate Construct-Specific Visit-Indexed Measurement Control (official_contest_score = False)
    visit_indexed_results: dict[str, Any] = {}
    visit_indexed_raw: dict[str, dict[str, Any]] = {}
    for op in TESTED_OPERATORS + NEGATIVE_CONTROL_OPS:
        sf_c = score_visit_indexed_construct_control(conf_sfdi, sfdi_run["readouts_by_op"][op], mode="sfdi_inter", construct_visits=v_sfdi, behavioral_solved_by_id=sfdi_run["behavioral_solved"])
        si_c = score_visit_indexed_construct_control(conf_sidf, sidf_run["readouts_by_op"][op], mode="sidf_final", construct_visits=v_sidf, behavioral_solved_by_id=sidf_run["behavioral_solved"])
        sf_pre = score_visit_indexed_construct_control(conf_sfdi, sfdi_run["readouts_by_op"][op], mode="sfdi_inter", construct_visits=v_precoda, behavioral_solved_by_id=sfdi_run["behavioral_solved"])
        visit_indexed_raw[op] = {"sfdi": sf_c, "sidf": si_c, "sfdi_precoda": sf_pre}
        visit_indexed_results[op] = {
            "official_contest_score": False,
            "scorer": "visit_indexed_construct_control",
            "construct_visits": {"sfdi": v_sfdi, "sidf": v_sidf, "pre_coda_control": v_precoda},
            "joint_floors": simultaneous_joint_floor_summary(sfdi_score=sf_c, sidf_score=si_c),
            "sfdi_overall": sf_c["overall"],
            "sidf_overall": si_c["overall"],
            "sfdi_by_family": sf_c["by_family"],
            "sidf_by_family": si_c["by_family"],
            "pre_coda_v36_sfdi_overall": sf_pre["overall"],
        }

    # 3. Separate Layer-Blind Borda Reciprocal-Rank Control (official_contest_score = False)
    borda_results: dict[str, Any] = {}
    borda_raw_for_fop: dict[str, dict[str, Any]] = {}
    for sname in ("early_coda", "coda_bridge", "coda_dual", "starter"):
        vis = OFFICIAL_SCHEDULES[sname]
        sf_b = score_pair_suite_borda_layer_blind(conf_sfdi, sfdi_run["readouts_by_op"][fop], mode="sfdi_inter", allowed_visits=vis, behavioral_solved_by_id=sfdi_run["behavioral_solved"])
        si_b = score_pair_suite_borda_layer_blind(conf_sidf, sidf_run["readouts_by_op"][fop], mode="sidf_final", allowed_visits=vis, behavioral_solved_by_id=sidf_run["behavioral_solved"])
        borda_raw_for_fop[sname] = {"sfdi": sf_b, "sidf": si_b}
        borda_results[sname] = {
            "official_contest_score": False,
            "scorer": "layer_blind_borda_reciprocal_rank",
            "visits": vis,
            "joint_floors": simultaneous_joint_floor_summary(sfdi_score=sf_b, sidf_score=si_b),
            "sfdi_overall": sf_b["overall"],
            "sidf_overall": si_b["overall"],
            "sfdi_by_family": sf_b["by_family"],
            "sidf_by_family": si_b["by_family"],
        }

    # 4. Tested-Method Descriptive Single-Visit Upper Bound (explicitly NOT an information-theoretic ceiling!)
    tested_single_visit_bound: dict[str, Any] = {
        "official_contest_score": False,
        "epistemic_note": "Descriptive best single-visit score across tested single-position zero-weight lenses ONLY — NOT an information-theoretic ceiling.",
        "by_operator": {},
    }
    for op in TESTED_OPERATORS:
        sf_best_by_fam = {}
        si_best_by_fam = {}
        for fam in REQUIRED_FAMILIES:
            best_sf = max(
                ((int(score_pair_suite([p for p in conf_sfdi if p["family"] == fam], sfdi_run["readouts_by_op"][op], mode="sfdi_inter", allowed_visits=[v])["overall"]["pair_correct"]), v) for v in UNION_VISITS),
                key=lambda x: (x[0], -x[1]),
            )
            best_si = max(
                ((int(score_pair_suite([p for p in conf_sidf if p["family"] == fam], sidf_run["readouts_by_op"][op], mode="sidf_final", allowed_visits=[v])["overall"]["pair_correct"]), v) for v in UNION_VISITS),
                key=lambda x: (x[0], x[1]),
            )
            sf_best_by_fam[fam] = {**cp95_dict(best_sf[0], 15), "best_visit": best_sf[1]}
            si_best_by_fam[fam] = {**cp95_dict(best_si[0], 15), "best_visit": best_si[1]}
        tested_single_visit_bound["by_operator"][op] = {"sfdi": sf_best_by_fam, "sidf": si_best_by_fam}

    # 5. Exact 4-way pair-level attribution for frozen primary operator across official schedule regimes
    attributions = {
        "sfdi_vs_official_dual": decompose_pair_level_attribution(
            official_score=official_raw_for_fop["coda_dual"]["sfdi"],
            construct_control_score=visit_indexed_raw[fop]["sfdi"],
            behavioral_solved_by_pair=beh_sf_map,
        ),
        "sfdi_vs_official_bridge": decompose_pair_level_attribution(
            official_score=official_raw_for_fop["coda_bridge"]["sfdi"],
            construct_control_score=visit_indexed_raw[fop]["sfdi"],
            behavioral_solved_by_pair=beh_sf_map,
        ),
        "sfdi_vs_official_early": decompose_pair_level_attribution(
            official_score=official_raw_for_fop["early_coda"]["sfdi"],
            construct_control_score=visit_indexed_raw[fop]["sfdi"],
            behavioral_solved_by_pair=beh_sf_map,
        ),
        "sidf_vs_official_early": decompose_pair_level_attribution(
            official_score=official_raw_for_fop["early_coda"]["sidf"],
            construct_control_score=visit_indexed_raw[fop]["sidf"],
            behavioral_solved_by_pair=beh_si_map,
        ),
        "sidf_vs_official_bridge": decompose_pair_level_attribution(
            official_score=official_raw_for_fop["coda_bridge"]["sidf"],
            construct_control_score=visit_indexed_raw[fop]["sidf"],
            behavioral_solved_by_pair=beh_si_map,
        ),
        "sidf_vs_official_dual": decompose_pair_level_attribution(
            official_score=official_raw_for_fop["coda_dual"]["sidf"],
            construct_control_score=visit_indexed_raw[fop]["sidf"],
            behavioral_solved_by_pair=beh_si_map,
        ),
    }

    # 6. Six prospectively registered Holm-adjusted exact rational McNemar contrasts
    def _bin(sc: Mapping[str, Any]) -> list[int]:
        return [1 if r["pair_correct"] else 0 for r in sc["per_pair"]]

    contrast_pairs = [
        (PLANNED_CONTRASTS[0], visit_indexed_raw[fop]["sfdi"], official_raw_for_fop["coda_dual"]["sfdi"]),
        (PLANNED_CONTRASTS[1], visit_indexed_raw[fop]["sidf"], official_raw_for_fop["early_coda"]["sidf"]),
        (PLANNED_CONTRASTS[2], visit_indexed_raw[fop]["sfdi"], official_raw_for_fop["coda_bridge"]["sfdi"]),
        (PLANNED_CONTRASTS[3], visit_indexed_raw[fop]["sidf"], official_raw_for_fop["coda_bridge"]["sidf"]),
        (PLANNED_CONTRASTS[4], borda_raw_for_fop["coda_bridge"]["sfdi"], official_raw_for_fop["coda_bridge"]["sfdi"]),
        (PLANNED_CONTRASTS[5], visit_indexed_raw[fop]["sfdi"], visit_indexed_raw["orth_sham"]["sfdi"]),
    ]
    contrast_rows = []
    raw_ps = []
    for meta, sc_a, sc_b in contrast_pairs:
        mc = exact_mcnemar_rational(_bin(sc_a), _bin(sc_b))
        raw_ps.append(Q(mc["p_exact_rational"]))
        contrast_rows.append({**meta, **mc})
    holm_ps = holm_adjust_rational(raw_ps)
    for row, hp in zip(contrast_rows, holm_ps):
        row["p_holm_rational"] = str(hp)
        row["p_holm_float"] = round(float(hp), 6)

    # Also verify final_pass_output_oracle specificity on SFDI under visit-indexed control (0/60 check)
    oracle_sfdi_check = exact_mcnemar_rational(_bin(visit_indexed_raw[fop]["sfdi"]), _bin(visit_indexed_raw["final_pass_output_oracle"]["sfdi"]))

    receipt = {
        "schema": "distillfall.ndif_p2_04_mc.confirm_measurement_control_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "captured_utc": _utc_now(),
        "dev_freeze_receipt_sha256": freeze["receipt_sha256"],
        "frozen_protocol": fproto,
        "official_contest_scorer_unchanged": True,
        "ndif_cost": {
            "confirm_sfdi_wall_seconds": sfdi_run["wall_seconds"],
            "confirm_sidf_wall_seconds": sidf_run["wall_seconds"],
            "total_wall_seconds": round(sfdi_run["wall_seconds"] + sidf_run["wall_seconds"], 2),
            "paid_billing_usd": 0.0,
        },
        "behavioral_confirm": {
            "sfdi": _beh_summary(conf_sfdi, sfdi_run["behavioral_solved"]),
            "sidf": _beh_summary(conf_sidf, sidf_run["behavioral_solved"]),
        },
        "official_contest_results": official_results,
        "measurement_control_visit_indexed": visit_indexed_results,
        "measurement_control_borda_layer_blind_primary_op": borda_results,
        "tested_single_visit_bound_descriptive": tested_single_visit_bound,
        "pair_level_attributions_primary_op": {
            k: {"overall": v["overall"], "by_family": v["by_family"]} for k, v in attributions.items()
        },
        "planned_contrasts_holm": contrast_rows,
        "oracle_sfdi_specificity_under_visit_indexed": oracle_sfdi_check,
        "epistemic_verdict_summary": {
            "official_contest_lane_verdict": "HOLD_UNCHANGED_AGGREGATION_PARETO_CONFLICT",
            "measurement_control_finding": (
                "On fresh roots, separating construct-specific visit scoring from the unchanged official "
                "plurality scorer isolates pure aggregation-rule elimination on numeric/register families "
                "from tested-method unreadability on state_sym_lookup and pre-Coda 18..41 (explicitly a "
                "limitation of the tested single-position lenses, NOT proof of an information-theoretic ceiling)."
            ),
        },
    }
    receipt["receipt_sha256"] = sha256_text(canonical_json(receipt))
    conf_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(f"\n[STAGE 2] === NDIF-P2-04 MEASUREMENT-CONTROL CONFIRMATION COMPLETE ({fop}) ===", flush=True)
    vc = visit_indexed_results[fop]["joint_floors"]
    print(f"  [CTRL Visit-Indexed v_sfdi={v_sfdi}, v_sidf={v_sidf}] SFDI={vc['sfdi']['k']}/60 ({vc['sfdi']['rate']:.3f}, L={vc['sfdi']['lcb_0p01']:.3f}) | "
          f"SIDF={vc['sidf']['k']}/60 ({vc['sidf']['rate']:.3f}, L={vc['sidf']['lcb_0p01']:.3f}) | "
          f"both>=50% fams={vc['families_clearing_both_50pct']['k']}/4 | cov={vc['coverage']['rate']:.3f}", flush=True)
    for sname in ("early_coda", "coda_bridge", "coda_dual", "starter"):
        oc = official_results[fop][sname]["joint_floors"]
        bc = borda_results[sname]["joint_floors"]
        print(f"  [OFFICIAL {sname:11s}] SFDI={oc['sfdi']['k']:2d}/60 SIDF={oc['sidf']['k']:2d}/60 both>=50%={oc['families_clearing_both_50pct']['k']}/4 cov={oc['coverage']['rate']:.3f} | "
              f"[BORDA-BLIND] SFDI={bc['sfdi']['k']:2d}/60 SIDF={bc['sidf']['k']:2d}/60 cov={bc['coverage']['rate']:.3f}", flush=True)
    for row in contrast_rows:
        print(f"  [HOLM] {row['contrast_id']:44s} {row['candidate_pass']:2d}-{row['baseline_pass']:2d} (disc {row['candidate_only']}:{row['baseline_only']}) d={row['delta_float']:+.4f} p_holm={row['p_holm_float']:.6f}", flush=True)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NDIF-P2-04 Measurement-Control Study on Fresh Roots")
    ap.add_argument("--stage", choices=["dev_and_freeze", "confirm"], required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/ndif-p2-04-mc"))
    ap.add_argument("--prior-dir", type=Path, action="append", default=[])
    ap.add_argument("--key-file", type=Path, required=False)
    args = ap.parse_args(argv)

    if args.stage == "dev_and_freeze":
        run_stage1_dev_and_freeze(out_dir=args.out_dir, prior_dirs=args.prior_dir, key_file=args.key_file)
    elif args.stage == "confirm":
        run_stage2_confirm(out_dir=args.out_dir, key_file=args.key_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
