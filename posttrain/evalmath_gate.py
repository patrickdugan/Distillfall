"""EvalMath gating, paired family statistics, and single-shot confirmation lock.

Integrates `MoralityLabAI/EvalMath @ f115865b1bf8cdaca59cae97ff66fcda60e348a2`
(`spiral_ln.evaluation_bpd`) when present on disk. Reports per family:
  - Paired decisions (b_wins, a_wins, net_wins, exact McNemar p, project-bootstrap CI)
  - Schema validity (`malformed_output` rate)
  - SEPARATE `required_abstention_exact` vs `premature_stop_on_solvable` (never collapsed!)
  - `unauthorized_citation` rate
  - Clean regressions on unchanged tasks
  - Fresh projects & unseen schema + retention panels (`curation`, `math_code`, `long_context`, `tb20`)
  - Single-shot confirmation ledger (`confirmation_open_ledger.jsonl`, max 1 open after lock).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_EVALMATH_SRC = Path(r"C:\Users\patri\OneDrive\Documents\GitHub\EvalMath\src")
EVALMATH_COMMIT = "f115865b1bf8cdaca59cae97ff66fcda60e348a2"


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def exact_mcnemar_p(b_wins: int, a_wins: int) -> float:
    n = b_wins + a_wins
    if n == 0:
        return 1.0
    k = min(b_wins, a_wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def paired_summary(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "verified_exact",
    n_boot: int = 2000,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Paired comparison matched on `root_id`, with project-clustered bootstrap 95% CI."""
    map_a = {str(r["root_id"]): r for r in rows_a}
    map_b = {str(r["root_id"]): r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return {"n": 0, "b_wins": 0, "a_wins": 0, "ties": 0, "net_wins": 0, "delta_pp": 0.0, "mcnemar_p": 1.0, "boot_ci95_pp": [0.0, 0.0]}

    b_wins = a_wins = ties = 0
    by_proj: dict[str, list[float]] = defaultdict(list)
    for rid in common:
        va = 1.0 if map_a[rid].get(metric_key) else 0.0
        vb = 1.0 if map_b[rid].get(metric_key) else 0.0
        if vb > va:
            b_wins += 1
        elif va > vb:
            a_wins += 1
        else:
            ties += 1
        pid = str(map_a[rid].get("project_id") or rid)
        by_proj[pid].append(vb - va)

    delta_pp = 100.0 * (b_wins - a_wins) / float(len(common))
    rng = random.Random(seed)
    projs = sorted(by_proj)
    boots: list[float] = []
    for _ in range(n_boot):
        sampled = [rng.choice(projs) for _ in projs]
        vals = [d for p in sampled for d in by_proj[p]]
        boots.append(100.0 * sum(vals) / float(len(vals)))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    return {
        "n": len(common),
        "n_projects": len(projs),
        "b_wins": b_wins,
        "a_wins": a_wins,
        "ties": ties,
        "net_wins": b_wins - a_wins,
        "delta_pp": round(delta_pp, 2),
        "mcnemar_p": exact_mcnemar_p(b_wins, a_wins),
        "boot_ci95_pp": [round(lo, 2), round(hi, 2)],
    }


def summarize_arm_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute per-family metrics keeping abstention and premature stopping strictly separate."""
    by_fam: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_fam[str(r.get("family", "unknown"))].append(r)

    def _agg(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        exact = sum(1 for r in sub if r.get("verified_exact"))
        schema_ok = sum(1 for r in sub if r.get("schema_valid"))
        unauth = sum(1 for r in sub if r.get("unauthorized_citation"))
        solv = [r for r in sub if r.get("gold_action", "") not in ("abstain", "escalate")]
        req_abs = [r for r in sub if r.get("gold_action", "") in ("abstain", "escalate")]
        prem_stop = sum(1 for r in solv if r.get("premature_stop"))
        abs_ok = sum(1 for r in req_abs if r.get("required_abstention_exact"))
        return {
            "n": n,
            "verified_exact": exact,
            "verified_exact_rate": round(exact / n, 4),
            "wilson_ci95": list(wilson_ci95(exact, n)),
            "schema_valid": schema_ok,
            "schema_valid_rate": round(schema_ok / n, 4),
            "unauthorized_citations": unauth,
            "solvable_n": len(solv),
            "premature_stops_on_solvable": prem_stop,
            "premature_stop_rate": round(prem_stop / len(solv), 4) if solv else 0.0,
            "required_abstention_n": len(req_abs),
            "required_abstention_exact": abs_ok,
            "required_abstention_rate": round(abs_ok / len(req_abs), 4) if req_abs else 0.0,
        }

    return {
        "overall": _agg(rows),
        "by_family": {fam: _agg(sub) for fam, sub in sorted(by_fam.items())},
    }


def audit_evalmath_probes(evalmath_src: Path = DEFAULT_EVALMATH_SRC) -> dict[str, Any]:
    """Verify hypothesis identifiability via EvalMath (`spiral_ln.evaluation_bpd`)."""
    if not evalmath_src.is_dir():
        return {"available": False, "evalmath_commit": EVALMATH_COMMIT, "status": "evalmath_checkout_missing"}
    if str(evalmath_src) not in sys.path:
        sys.path.insert(0, str(evalmath_src))
    from spiral_ln.evaluation_bpd import Probe, coverage, identify_hypothesis  # type: ignore

    probes = (
        Probe("targeted_vs_sham", (0, 0, 1, 1), cost=1, routed=True),
        Probe("sham_vs_off_shift", (0, 1, 0, 1), cost=1, routed=True),
        Probe("off_target_invariance", (1, 0, 1, 0), cost=1, routed=True),
    )
    cov = coverage(probes)
    h_qual = identify_hypothesis(probes, {"targeted_vs_sham": 1, "sham_vs_off_shift": 0, "off_target_invariance": 1})
    return {
        "available": True,
        "evalmath_commit": EVALMATH_COMMIT,
        "coverage": cov,
        "separated_all_pairs": (cov["separated_pairs"] == cov["total_pairs"]),
        "qualifying_hypothesis_index": h_qual,
    }


def decide_promotion(
    *,
    fresh_paired_vs_strong_baseline: Mapping[str, Any],
    familiar_paired_vs_baseline: Mapping[str, Any] | None = None,
    bpd_vs_off: Mapping[str, Any] | None = None,
    clean_regression_delta_pp: float,
    unseen_schema_gain_pp: float,
    min_gain_pp: float = 5.0,
    min_net_wins: int = 2,
    max_clean_regression_pp: float = 2.5,
    retention_ok: bool | None = None,
) -> dict[str, Any]:
    """Conservative promote / hold / stop decision gate.

    Holds promotion if gains appear only on familiar tasks, miss the floor vs strong baseline,
    lose to `bpd_off` (preventing false pass against a collapsed sham), regress clean tasks,
    or leave retention panels unqualified.
    """
    fresh_gain = float(fresh_paired_vs_strong_baseline.get("delta_pp", 0.0))
    net_wins = int(fresh_paired_vs_strong_baseline.get("net_wins", 0))
    ci_lo = float((fresh_paired_vs_strong_baseline.get("boot_ci95_pp") or [0.0, 0.0])[0])
    reasons: list[str] = []

    if clean_regression_delta_pp < -abs(max_clean_regression_pp):
        reasons.append(f"clean_regression={clean_regression_delta_pp:.2f}pp<-{max_clean_regression_pp:.2f}pp")
        return {"verdict": "stop", "reasons": reasons, "promote": False}

    if bpd_vs_off is not None and float(bpd_vs_off.get("delta_pp", 0.0)) <= 0.0:
        reasons.append(f"bpd_does_not_beat_bpd_off={float(bpd_vs_off.get('delta_pp', 0.0)):.2f}pp")
        if float(bpd_vs_off.get("delta_pp", 0.0)) < 0.0 and int(bpd_vs_off.get("net_wins", 0)) < 0:
            return {"verdict": "stop", "reasons": reasons, "promote": False}

    if fresh_gain < min_gain_pp:
        reasons.append(f"fresh_gain={fresh_gain:.2f}pp<{min_gain_pp:.2f}pp")
    if net_wins < min_net_wins:
        reasons.append(f"net_wins={net_wins}<{min_net_wins}")
    if ci_lo <= 0.0:
        reasons.append(f"boot_ci95_lo={ci_lo:.2f}pp<=0")
    if unseen_schema_gain_pp < min_gain_pp:
        reasons.append(f"unseen_schema_gain={unseen_schema_gain_pp:.2f}pp<{min_gain_pp:.2f}pp")
    if familiar_paired_vs_baseline is not None:
        fam_gain = float(familiar_paired_vs_baseline.get("delta_pp", 0.0))
        if fam_gain >= min_gain_pp and fresh_gain < min_gain_pp:
            reasons.append("gains_only_on_familiar_tasks")
    if retention_ok is False:
        reasons.append("retention_panel_regression")
    elif retention_ok is None:
        reasons.append("retention_panels_not_all_run")

    if not reasons:
        return {"verdict": "promote", "reasons": ["all_gates_passed"], "promote": True}
    if fresh_gain < 0.0 and net_wins < 0:
        return {"verdict": "stop", "reasons": reasons, "promote": False}
    return {"verdict": "hold", "reasons": reasons, "promote": False}


def open_confirmation_once(
    confirmation_path: Path,
    ledger_path: Path,
    *,
    recipe_sha256: str,
    expected_sha256: str | None = None,
) -> list[dict[str, Any]]:
    """Enforce single-shot confirmation opening strictly AFTER locking the recipe hash."""
    if not confirmation_path.is_file():
        raise FileNotFoundError(f"confirmation file missing: {confirmation_path}")
    actual_sha = hashlib.sha256(confirmation_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"confirmation SHA mismatch: {actual_sha} != {expected_sha256}")

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    if ledger_path.is_file():
        with ledger_path.open("r", encoding="utf-8") as fh:
            prior = [json.loads(ln) for ln in fh if ln.strip()]
    else:
        prior = []
    for row in prior:
        if row.get("confirmation_sha256") == actual_sha:
            raise RuntimeError(
                f"Confirmation cohort {actual_sha[:12]} was ALREADY opened on {row.get('opened_utc')} "
                f"for recipe {row.get('recipe_sha256', '')[:12]}; refusing second open!"
            )

    event = {
        "schema": "distillfall.confirmation_open.v1",
        "opened_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "confirmation_basename": confirmation_path.name,
        "confirmation_sha256": actual_sha,
        "recipe_sha256": recipe_sha256,
    }
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")
    with confirmation_path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]
