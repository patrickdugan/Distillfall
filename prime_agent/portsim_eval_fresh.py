"""Frozen zero-oracle evaluation of `portsim_solver_v1` on fresh held-out PortSimEnv instances.

Verifies the exact SHA-256 of `prime_agent/portsim_solver.py` before running, checks strict
`task_id` and `(quay, week)` disjointness against `tasks/train.parquet`, strips all reference
fields (`reference`, `optimal_*`, `greedy_*`, `naive_*`) before calling the solver, verifies
every produced plan via `verify_portsim_plan`, and records eval-only metrics without exporting
held-out eval plans as training examples.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import time
from typing import Any

from .fineenvs_sources import _hf_dl, verify_portsim_plan
from .portsim_solver import solve_portsim_deterministic

FROZEN_SOLVER_V1_SHA256 = "b0197dcd64fe9ee74a03a1fc4d8befe4c1e3591bc5aae3ec728eff9af61dbde3"
ALLOWED_SOLVER_KEYS = ("ships", "rules", "blocks", "first_section", "last_section")


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sanitize_public_task(task_obj: dict[str, Any]) -> dict[str, Any]:
    """Allowlist strictly public constraint fields so no reference/oracle key can leak."""
    return {k: task_obj[k] for k in ALLOWED_SOLVER_KEYS if k in task_obj}


def _unavoidable_lower_bound(pub_task: dict[str, Any]) -> int:
    """Lower bound on unavoidable delay cost from arrival + max-crane work with zero contention."""
    rules = pub_task.get("rules") or {}
    crane_rate = float(rules.get("crane_rate", 28))
    crane_pool = int(rules.get("crane_pool", 999))
    tot = 0
    for sh in pub_task.get("ships") or []:
        arr = int(sh.get("arrival", 0))
        due = int(sh.get("due", arr))
        weight = int(sh.get("weight", 1))
        n_sec = int(sh.get("sections", 1))
        max_c = max(1, min(int(sh.get("max_cranes", crane_pool)), crane_pool))
        if "moves" in sh and sh["moves"] is not None:
            wh = math.ceil(float(sh["moves"]) / max(1.0, crane_rate * max_c))
        else:
            std_c = max(1, int(sh.get("std_cranes", 1)))
            wh = math.ceil((float(sh.get("handling", 1)) * std_c) / max_c)
        tot += weight * n_sec * max(0, arr + wh - due)
    return tot


def _official_reward(cost: float, opt: float, unavoidable: float, gap_k: float = 100.0) -> float:
    denom = max(1.0, opt - unavoidable + gap_k)
    gap = max(0.0, (cost - opt) / denom)
    return 0.2 + 0.8 * math.exp(-gap / 0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=pathlib.Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all 50 held-out eval tasks")
    args = ap.parse_args()

    solver_path = pathlib.Path(__file__).with_name("portsim_solver.py")
    got_sha = _sha256_file(solver_path)
    if got_sha != FROZEN_SOLVER_V1_SHA256:
        raise RuntimeError(f"Frozen solver SHA mismatch: expected {FROZEN_SOLVER_V1_SHA256}, got {got_sha}")

    import pyarrow.parquet as pq

    tr_rows = pq.read_table(str(_hf_dl("FineEnvs/PortSimEnv", "tasks/train.parquet"))).to_pylist()
    ev_rows = pq.read_table(str(_hf_dl("FineEnvs/PortSimEnv", "tasks/eval.parquet"))).to_pylist()

    tr_ids = {str(r["task_id"]) for r in tr_rows}
    ev_ids = {str(r["task_id"]) for r in ev_rows}
    tr_qw = {(str(r["quay"]), int(r["week"])) for r in tr_rows}
    ev_qw = {(str(r["quay"]), int(r["week"])) for r in ev_rows}
    id_overlap = len(tr_ids & ev_ids)
    qw_overlap = len(tr_qw & ev_qw)
    if id_overlap != 0 or qw_overlap != 0:
        raise RuntimeError(f"Train/eval overlap detected: id_overlap={id_overlap}, quay_week_overlap={qw_overlap}")

    if args.limit > 0:
        ev_rows = ev_rows[: args.limit]

    t_all = time.perf_counter()
    by_diff: dict[str, dict[str, Any]] = collections.defaultdict(
        lambda: {
            "n": 0,
            "feasible": 0,
            "proven_opt_tasks": 0,
            "exact_opt": 0,
            "beats_greedy": 0,
            "ties_greedy": 0,
            "loses_greedy": 0,
            "beats_naive": 0,
            "rewards_lb": [],
            "rewards_unav0": [],
            "gaps_to_opt": [],
            "gaps_vs_greedy": [],
        }
    )

    per_task_receipts: list[dict[str, Any]] = []
    tot = feas = proven_n = exact_opt = beats_grd = ties_grd = loses_grd = beats_nve = 0
    all_rew_lb: list[float] = []
    all_rew_u0: list[float] = []
    all_g_opt: list[float] = []
    all_g_grd: list[float] = []
    all_wall_ms: list[float] = []

    for r in ev_rows:
        raw_task = json.loads(str(r["task"]))
        pub_task = _sanitize_public_task(raw_task)
        res = solve_portsim_deterministic(pub_task)
        # Re-verify independently against the full task dict (still no oracle plan passed in)
        ver = verify_portsim_plan(pub_task, res["plan"]) if res["feasible"] else {"feasible": False, "n_violations": res.get("n_violations", 1)}
        opt = float(r["optimal_cost"])
        grd = float(r["greedy_cost"])
        nve = float(r["naive_cost"])
        proven = bool(r.get("proven_optimal"))
        d = str(r.get("difficulty") or "unknown")
        gap_k = float((pub_task.get("rules") or {}).get("gap_k", 100))
        unav_lb = float(min(int(opt), _unavoidable_lower_bound(pub_task)))

        tot += 1
        bd = by_diff[d]
        bd["n"] += 1
        if proven:
            proven_n += 1
            bd["proven_opt_tasks"] += 1
        all_wall_ms.append(float(res["wall_ms"]))

        entry: dict[str, Any] = {
            "task_id": str(r["task_id"]),
            "difficulty": d,
            "quay": str(r["quay"]),
            "week": int(r["week"]),
            "num_ships": len(pub_task["ships"]),
            "proven_optimal": proven,
            "feasible": bool(ver.get("feasible")),
            "solver_cost": res["cost"] if ver.get("feasible") else None,
            "optimal_cost": opt,
            "greedy_cost": grd,
            "naive_cost": nve,
            "unavoidable_lb_est": unav_lb,
            "wall_ms": float(res["wall_ms"]),
        }
        if ver.get("feasible"):
            c = float(ver["cost"])
            feas += 1
            bd["feasible"] += 1
            g_opt = c - opt
            g_grd = c - grd
            r_lb = _official_reward(c, opt, unav_lb, gap_k)
            r_u0 = _official_reward(c, opt, 0.0, gap_k)
            all_g_opt.append(g_opt)
            all_g_grd.append(g_grd)
            all_rew_lb.append(r_lb)
            all_rew_u0.append(r_u0)
            bd["gaps_to_opt"].append(g_opt)
            bd["gaps_vs_greedy"].append(g_grd)
            bd["rewards_lb"].append(r_lb)
            bd["rewards_unav0"].append(r_u0)
            if c <= opt + 1e-6:
                exact_opt += 1
                bd["exact_opt"] += 1
            if c < grd - 1e-6:
                beats_grd += 1
                bd["beats_greedy"] += 1
            elif abs(c - grd) <= 1e-6:
                ties_grd += 1
                bd["ties_greedy"] += 1
            else:
                loses_grd += 1
                bd["loses_greedy"] += 1
            if c < nve - 1e-6:
                beats_nve += 1
                bd["beats_naive"] += 1
            entry["gap_to_opt"] = round(g_opt, 2)
            entry["gap_vs_greedy"] = round(g_grd, 2)
            entry["reward_unavoidable_lb_est"] = round(r_lb, 4)
            entry["reward_unavoidable_zero_est"] = round(r_u0, 4)
            entry["ordering"] = (res.get("meta") or {}).get("ordering")
        else:
            all_rew_lb.append(0.0)
            all_rew_u0.append(0.0)
            bd["rewards_lb"].append(0.0)
            bd["rewards_unav0"].append(0.0)
        per_task_receipts.append(entry)

    def _agg_diff(st: dict[str, Any]) -> dict[str, Any]:
        return {
            "n": st["n"],
            "feasible": st["feasible"],
            "proven_opt_tasks": st["proven_opt_tasks"],
            "exact_opt": st["exact_opt"],
            "beats_greedy": st["beats_greedy"],
            "ties_greedy": st["ties_greedy"],
            "loses_greedy": st["loses_greedy"],
            "beats_naive": st["beats_naive"],
            "mean_reward_unav_lb_est": round(sum(st["rewards_lb"]) / max(1, len(st["rewards_lb"])), 4),
            "mean_reward_unav_zero_est": round(sum(st["rewards_unav0"]) / max(1, len(st["rewards_unav0"])), 4),
            "mean_gap_to_opt": round(sum(st["gaps_to_opt"]) / max(1, len(st["gaps_to_opt"])), 2) if st["gaps_to_opt"] else None,
            "mean_gap_vs_greedy": round(sum(st["gaps_vs_greedy"]) / max(1, len(st["gaps_vs_greedy"])), 2) if st["gaps_vs_greedy"] else None,
        }

    wall_sorted = sorted(all_wall_ms)
    summary = {
        "schema": "distillfall.fineenvs_v1.portsim_fresh_eval_receipt.v1",
        "solver_id": "portsim_solver_v1",
        "solver_sha256": got_sha,
        "teacher_class": "STRONG_DETERMINISTIC_TEACHER_NOT_OPTIMAL_SOLVER",
        "zero_oracle": True,
        "public_fields_allowlist": list(ALLOWED_SOLVER_KEYS),
        "split": "tasks/eval.parquet (eval-only; never exported as training trajectories)",
        "source_repo": "FineEnvs/PortSimEnv",
        "source_revision": "5304899c94f5fbe16b7c6b7fbce98fd90dc9899b",
        "disjointness_verified": {
            "train_rows": len(tr_rows),
            "eval_rows_total": len(ev_ids),
            "task_id_overlap": id_overlap,
            "quay_week_overlap": qw_overlap,
        },
        "n_tasks": tot,
        "proven_optimal_tasks": proven_n,
        "feasible": feas,
        "feasible_rate": round(feas / max(1, tot), 4),
        "exact_optimal": exact_opt,
        "exact_optimal_rate": round(exact_opt / max(1, tot), 4),
        "beats_greedy": beats_grd,
        "ties_greedy": ties_grd,
        "loses_greedy": loses_grd,
        "beats_or_ties_greedy": beats_grd + ties_grd,
        "beats_naive": beats_nve,
        "mean_gap_to_opt": round(sum(all_g_opt) / max(1, len(all_g_opt)), 2) if all_g_opt else None,
        "mean_gap_vs_greedy": round(sum(all_g_grd) / max(1, len(all_g_grd)), 2) if all_g_grd else None,
        "mean_reward_unav_lb_est": round(sum(all_rew_lb) / max(1, len(all_rew_lb)), 4),
        "mean_reward_unav_zero_est": round(sum(all_rew_u0) / max(1, len(all_rew_u0)), 4),
        "reward_note": (
            "PortSimEnv parquet does not expose the exact hidden `unavoidable` constant; "
            "both a zero-contention lower bound (conservative, lower reward) and unavoidable=0 (upper reward) "
            "are reported alongside exact integer cost gaps to proven CP-SAT optima."
        ),
        "wall_ms_median": round(wall_sorted[len(wall_sorted) // 2], 2) if wall_sorted else 0.0,
        "wall_ms_p95": round(wall_sorted[int(0.95 * (len(wall_sorted) - 1))], 2) if wall_sorted else 0.0,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "by_difficulty": {k: _agg_diff(v) for k, v in sorted(by_diff.items())},
        "eval_plans_exported_for_training": False,
        "tasks": per_task_receipts,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
