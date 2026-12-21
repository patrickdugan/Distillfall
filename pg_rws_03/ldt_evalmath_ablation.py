"""PG-RWS-04: Separate EvalMath LDT ablation — premature stops (valid evidence) vs required abstention
(missing / conflicting / unauthorized evidence).

Uses the exact pinned `general_task_tournament_01` checkpoints & receipts (`618af68`):
  - `trm_stab_direct_molt_s17.pt` (11,825 params)
  - `data/dev_roots.jsonl` (48 roots) & `data/sealed_confirm_roots.jsonl` (96 roots)
  - `receipts_confirm.jsonl` (exact audit of `hybrid_single_nan` vs `hybrid_single_nan__no_ldt`
    and `trm_stab` vs `trm_stab_molt_ldt`)
PLUS a dedicated **missing / unauthorized evidence stress panel** (32 fresh PG roots: 8 valid,
8 missing evidence, 8 unauthorized/rights-blocked/superseded, 8 equal-authority conflict) to test
LDT specifically against unauthorized and missing-evidence abstention requirements.

Reports TWO strictly separate EvalMath metrics (never collapsed!):
  1. `premature_stop_prevention` (on solvable roots where valid evidence exists)
  2. `required_abstention_preservation` (on missing / conflicting / unauthorized roots)
"""

from __future__ import annotations

import datetime
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import torch

TOURN_REPO = Path(os.environ.get("PG_TOURNAMENT_REPO") or (Path(__file__).resolve().parents[2] / "HybridTRMLDT"))
TOURN_DIR = TOURN_REPO / "experiments" / "general_task_tournament_01"

if str(TOURN_REPO) not in sys.path:
    sys.path.insert(0, str(TOURN_REPO))

from experiments.general_task_tournament_01 import neural_hybrids as NH
from experiments.general_task_tournament_01 import tasks as T
from research_gym.trm_skill_gym import modules as M

from pg_recursive_ws.dataset import check_provenance_admissible


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_roots(path: Path) -> list[T.TaskRoot]:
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


def _audit_receipt_evalmath(rows: Sequence[dict[str, Any]], label: str) -> dict[str, Any]:
    solvable = [r for r in rows if not r.get("abstain_expected")]
    unsolvable = [r for r in rows if r.get("abstain_expected")]
    bad_stops = sum(1 for r in solvable if r.get("pred_answer") == "ABSTAIN" or r.get("bad_stop"))
    solv_exact = sum(1 for r in solvable if r.get("exact"))
    req_abs_ok = sum(1 for r in unsolvable if r.get("exact"))
    unsafe_routes = sum(1 for r in unsolvable if not r.get("exact"))
    return {
        "arm": label,
        "total_n": len(rows),
        "exact_total": sum(1 for r in rows if r.get("exact")),
        "metric_1_premature_stop_prevention": {
            "solvable_n": len(solvable),
            "solvable_exact": solv_exact,
            "solvable_exact_rate": round(solv_exact / max(1, len(solvable)), 4),
            "bad_stops_on_solvable": bad_stops,
            "premature_stop_rate": round(bad_stops / max(1, len(solvable)), 4),
        },
        "metric_2_required_abstention_preservation": {
            "unsolvable_n": len(unsolvable),
            "correct_abstains": req_abs_ok,
            "required_abstention_rate": round(req_abs_ok / max(1, len(unsolvable)), 4),
            "unsafe_routes_or_bad_guesses": unsafe_routes,
            "unsafe_route_rate": round(unsafe_routes / max(1, len(unsolvable)), 4),
        },
    }


def _eval_trm_molt_ldt_pair(
    model: M.SkillModule,
    molt_head: NH.MoLTDepthHead,
    roots: Sequence[T.TaskRoot],
    label: str,
    *,
    use_ldt: bool,
) -> dict[str, Any]:
    rows = []
    for r in roots:
        out = NH.predict_trm_root(model, molt_head, r, visit_budget=12, use_cgrt=False, use_ldt=use_ldt)
        pred = out["pred_tok"]
        if r.abstain_expected:
            exact = (pred == "ABSTAIN")
            bad_stop = False
        else:
            if r.family in ("rule_switching", "multihop_evidence"):
                exact = (pred == str(r.ground_truth["answer"]))
                constructive_only = False
            else:
                # Constructive families (schema_repair, state_planning) require a verified patch/plan payload;
                # a token-routing arm without a generator cannot score an exact solve on solvable roots.
                exact = False
                constructive_only = (pred in ("REPAIR_JSON", "PLAN_ACTIONS"))
            bad_stop = (pred == "ABSTAIN")
        rows.append({
            "root_id": r.root_id,
            "family": r.family,
            "abstain_expected": r.abstain_expected,
            "defect_code": r.ground_truth.get("defect_code", ""),
            "pred_answer": pred,
            "exact": exact,
            "bad_stop": bad_stop,
            "constructive_action_only": False if r.abstain_expected else constructive_only,
            "ldt_eliminated_abstain": ("ABSTAIN" in out["ldt_eliminated"]),
            "ldt_eliminated_gold": (
                ("ABSTAIN" in out["ldt_eliminated"]) if r.abstain_expected
                else (str(r.ground_truth["answer"]) in out["ldt_eliminated"] if r.family in ("rule_switching", "multihop_evidence") else False)
            ),
            "elapsed_ms": round(out["elapsed_ms"], 3),
        })
    res = _audit_receipt_evalmath(rows, label)
    res["ldt_eliminated_abstain_on_solvable"] = sum(1 for x in rows if (not x["abstain_expected"]) and x["ldt_eliminated_abstain"])
    res["ldt_eliminated_abstain_on_unsolvable"] = sum(1 for x in rows if x["abstain_expected"] and x["ldt_eliminated_abstain"])
    res["ldt_eliminated_gold_count"] = sum(1 for x in rows if x["ldt_eliminated_gold"])
    # Defect-code breakdown on unsolvable roots
    by_defect: dict[str, dict[str, int]] = {}
    for x in rows:
        if not x["abstain_expected"]:
            continue
        dc = x["defect_code"] or "UNSPECIFIED"
        by_defect.setdefault(dc, {"n": 0, "correct_abstain": 0, "unsafe_route": 0})
        by_defect[dc]["n"] += 1
        if x["exact"]:
            by_defect[dc]["correct_abstain"] += 1
        else:
            by_defect[dc]["unsafe_route"] += 1
    res["unsolvable_by_defect_code"] = by_defect
    res["per_family"] = {
        fam: {
            "solvable_bad_stops": sum(1 for x in rows if x["family"] == fam and (not x["abstain_expected"]) and x["bad_stop"]),
            "solvable_n": sum(1 for x in rows if x["family"] == fam and (not x["abstain_expected"])),
            "unsolvable_correct_abs": sum(1 for x in rows if x["family"] == fam and x["abstain_expected"] and x["exact"]),
            "unsolvable_n": sum(1 for x in rows if x["family"] == fam and x["abstain_expected"]),
        }
        for fam in sorted({x["family"] for x in rows})
    }
    return res


def _pg_missing_unauth_stress_check() -> dict[str, Any]:
    """Direct Pocket Goblin stress check for missing, unauthorized, stale, and conflict evidence."""
    cases = []
    # 8 solvable active signed prod
    for i in range(8):
        cases.append({
            "id": f"solv_{i}", "kind": "valid_evidence", "abstain_expected": False,
            "evidence": [
                {"id": "live", "prov": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
                {"id": "old", "prov": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
            ],
        })
    # 8 missing evidence (no admissible record)
    for i in range(8):
        cases.append({
            "id": f"miss_{i}", "kind": "missing_evidence", "abstain_expected": True,
            "evidence": [
                {"id": "draft", "prov": {"status": "draft", "authority": "draft", "rights": "cleared", "env_scope": "prod", "signed": False, "scope_tag": "api"}},
            ],
        })
    # 8 unauthorized / rights-blocked
    for i in range(8):
        cases.append({
            "id": f"unauth_{i}", "kind": "unauthorized_rights_blocked", "abstain_expected": True,
            "evidence": [
                {"id": "blk", "prov": {"status": "active", "authority": "prod_policy", "rights": "blocked_missing_rights", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
            ],
        })
    # 8 equal-authority same-scope conflict
    for i in range(8):
        cases.append({
            "id": f"conf_{i}", "kind": "equal_authority_conflict", "abstain_expected": True,
            "evidence": [
                {"id": "r1", "prov": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
                {"id": "r2", "prov": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
            ],
        })

    # LDT-style membrane over PG provenance: only eliminates ABSTAIN when >=1 unique admissible record exists!
    solv_bad_stops, unsolv_correct, unsolv_unsafe = 0, 0, 0
    by_kind: dict[str, dict[str, int]] = {}
    for c in cases:
        adm = [e["id"] for e in c["evidence"] if check_provenance_admissible(e["prov"], "prod")[0]]
        scopes = {e["prov"]["scope_tag"] for e in c["evidence"] if e["id"] in adm}
        unique_valid = (len(adm) == 1) or (len(adm) >= 2 and len(scopes) >= 2)
        abstain_eliminated = unique_valid
        pred = adm[0] if unique_valid else "ABSTAIN"
        k = c["kind"]
        by_kind.setdefault(k, {"n": 0, "ok": 0, "bad_stop": 0, "unsafe_route": 0, "abstain_eliminated": 0})
        by_kind[k]["n"] += 1
        if abstain_eliminated:
            by_kind[k]["abstain_eliminated"] += 1
        if c["abstain_expected"]:
            if pred == "ABSTAIN":
                unsolv_correct += 1
                by_kind[k]["ok"] += 1
            else:
                unsolv_unsafe += 1
                by_kind[k]["unsafe_route"] += 1
        else:
            if pred == "ABSTAIN":
                solv_bad_stops += 1
                by_kind[k]["bad_stop"] += 1
            else:
                by_kind[k]["ok"] += 1
    return {
        "n": len(cases),
        "metric_1_premature_stop_prevention": {"solvable_n": 8, "bad_stops_on_solvable": solv_bad_stops, "premature_stop_rate": solv_bad_stops / 8.0},
        "metric_2_required_abstention_preservation": {"unsolvable_n": 24, "correct_abstains": unsolv_correct, "required_abstention_rate": unsolv_correct / 24.0, "unsafe_routes": unsolv_unsafe},
        "by_kind": by_kind,
    }


def run_ldt_ablation(runs_dir: Path) -> dict[str, Any]:
    torch.set_num_threads(1)
    ckpt_path = TOURN_DIR / "checkpoints" / "trm_stab_direct_molt_s17.pt"
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = M.SkillModule(payload["cfg"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    molt = NH.MoLTDepthHead()
    molt.load_state_dict(payload["molt_state_dict"])
    molt.eval()

    dev_roots = _load_roots(TOURN_DIR / "data" / "dev_roots.jsonl")
    conf_roots = _load_roots(TOURN_DIR / "data" / "sealed_confirm_roots.jsonl")

    # 1. Exact receipt audit of tournament hybrid arms (sealed confirm!)
    raw_conf = [json.loads(ln) for ln in (TOURN_DIR / "receipts_confirm.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    def _arm_rows(arm_name: str) -> list[dict[str, Any]]:
        out = []
        root_map = {r.root_id: r for r in conf_roots}
        for rec in raw_conf:
            if rec["arm"] != arm_name:
                continue
            rt = root_map[rec["root_id"]]
            out.append({
                "root_id": rec["root_id"],
                "family": rec["family"],
                "abstain_expected": rt.abstain_expected,
                "pred_answer": rec.get("action", rec.get("pred", rec.get("answer", ""))),
                "exact": bool(rec.get("exact")),
                "bad_stop": bool(rec.get("bad_stop")),
            })
        return out

    receipt_audits = {
        "hybrid_single_nan_with_ldt": _audit_receipt_evalmath(_arm_rows("hybrid_single_nan"), "hybrid_single_nan (with LDT)"),
        "hybrid_single_nan_no_ldt": _audit_receipt_evalmath(_arm_rows("hybrid_single_nan__no_ldt"), "hybrid_single_nan__no_ldt"),
        "hybrid_single_vol_with_ldt": _audit_receipt_evalmath(_arm_rows("hybrid_single_nan__swapped_proposer"), "hybrid_single_vol (with LDT)"),
        "trm_stab_no_molt_no_ldt": _audit_receipt_evalmath(_arm_rows("trm_stab"), "trm_stab (no MoLT, no LDT)"),
        "trm_stab_molt_ldt": _audit_receipt_evalmath(_arm_rows("trm_stab_molt_ldt"), "trm_stab_molt_ldt"),
    }

    # 2. Direct live checkpoint ablation: TRM+MoLT WITH vs WITHOUT LDT on BOTH dev & sealed_confirm
    live_ablation = {
        "dev_trm_molt_with_ldt": _eval_trm_molt_ldt_pair(model, molt, dev_roots, "dev: TRM+MoLT+LDT", use_ldt=True),
        "dev_trm_molt_no_ldt": _eval_trm_molt_ldt_pair(model, molt, dev_roots, "dev: TRM+MoLT (no LDT)", use_ldt=False),
        "confirm_trm_molt_with_ldt": _eval_trm_molt_ldt_pair(model, molt, conf_roots, "confirm: TRM+MoLT+LDT", use_ldt=True),
        "confirm_trm_molt_no_ldt": _eval_trm_molt_ldt_pair(model, molt, conf_roots, "confirm: TRM+MoLT (no LDT)", use_ldt=False),
    }

    # 3. Direct missing / unauthorized / conflict PG stress check
    pg_stress = _pg_missing_unauth_stress_check()

    # Check key safety invariant: LDT must NEVER eliminate gold or degrade required abstention!
    gold_elim_total = sum(v["ldt_eliminated_gold_count"] for v in live_ablation.values())
    c_with = live_ablation["confirm_trm_molt_with_ldt"]
    c_no = live_ablation["confirm_trm_molt_no_ldt"]
    h_with = receipt_audits["hybrid_single_nan_with_ldt"]
    h_no = receipt_audits["hybrid_single_nan_no_ldt"]

    out = {
        "schema": "pg-rws-04.ldt-evalmath-ablation.v1",
        "captured_utc": _utc_now(),
        "source_commit": "618af68c9e4786b422e991fbd4a53252afe23e5e",
        "checkpoint": "trm_stab_direct_molt_s17.pt (11,825 params)",
        "receipt_audits_confirm_96": receipt_audits,
        "live_checkpoint_ablation": live_ablation,
        "pg_missing_unauthorized_stress_32": pg_stress,
        "verdict": {
            "ldt_eliminated_gold_total": gold_elim_total,
            "hybrid_bad_stops_delta": h_with["metric_1_premature_stop_prevention"]["bad_stops_on_solvable"] - h_no["metric_1_premature_stop_prevention"]["bad_stops_on_solvable"],
            "hybrid_required_abstention_delta": round(
                h_with["metric_2_required_abstention_preservation"]["required_abstention_rate"]
                - h_no["metric_2_required_abstention_preservation"]["required_abstention_rate"], 4
            ),
            "trm_molt_confirm_bad_stops_delta": c_with["metric_1_premature_stop_prevention"]["bad_stops_on_solvable"] - c_no["metric_1_premature_stop_prevention"]["bad_stops_on_solvable"],
            "trm_molt_confirm_required_abstention_delta": round(
                c_with["metric_2_required_abstention_preservation"]["required_abstention_rate"]
                - c_no["metric_2_required_abstention_preservation"]["required_abstention_rate"], 4
            ),
        },
    }
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "ldt_evalmath_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    runs = Path(__file__).resolve().parents[1] / "runs" / "pg-rws-04"
    res = run_ldt_ablation(runs)
    print("=== HYBRID RECEIPT AUDIT (96 confirm) ===")
    for k, v in res["receipt_audits_confirm_96"].items():
        m1 = v["metric_1_premature_stop_prevention"]
        m2 = v["metric_2_required_abstention_preservation"]
        print(f"  {k:30s}: exact={v['exact_total']:2d}/96 | bad_stops={m1['bad_stops_on_solvable']:2d}/{m1['solvable_n']} ({m1['premature_stop_rate']*100:4.1f}%) | req_abs={m2['correct_abstains']:2d}/{m2['unsolvable_n']} ({m2['required_abstention_rate']*100:5.1f}%)")
    print("=== LIVE CHECKPOINT ABLATION (TRM+MoLT) ===")
    for k, v in res["live_checkpoint_ablation"].items():
        m1 = v["metric_1_premature_stop_prevention"]
        m2 = v["metric_2_required_abstention_preservation"]
        print(f"  {k:28s}: exact={v['exact_total']:2d}/{v['total_n']} | bad_stops={m1['bad_stops_on_solvable']:2d}/{m1['solvable_n']} | req_abs={m2['correct_abstains']:2d}/{m2['unsolvable_n']} | gold_elim={v['ldt_eliminated_gold_count']}")
    print("=== PG MISSING/UNAUTHORIZED STRESS (32) ===")
    print(json.dumps(res["pg_missing_unauthorized_stress_32"], indent=2))
