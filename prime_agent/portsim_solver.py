"""Deterministic zero-oracle CPU solver for FineEnvs/PortSimEnv.

Reads ONLY the public task constraint JSON (`ships`, `rules`, `blocks`, `first_section`,
`last_section`) — never `optimal_plan`, `optimal_cost`, or `greedy_cost` — and constructs
feasible berth plans via:
  1. Multi-order constructive dispatching (earliest due / weighted urgency / arrival /
     section-length / slack) choosing the lowest marginal-cost feasible `(berth_hour,
     section, cranes)` slot respecting quay occupancy, closed blocks, crane pool & outages,
     no-move windows (`min_length` + ship IDs), and hourly move caps.
  2. Multi-pass exact single-ship relocate / crane-tuning local search (re-optimizing each
     ship against the residual schedule, accepting strictly lower verified total cost).
  3. Targeted pair-swap / congestion-window ruin-and-recreate when any ship remains
     infeasible or gap-to-greedy > 0.

Returns a plan verified directly by `verify_portsim_plan`.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import time
from typing import Any

from .fineenvs_sources import _hf_dl, verify_portsim_plan


class _PortState:
    """Fast incremental constraint tracker matching `verify_portsim_plan` exactly."""

    def __init__(self, task_obj: dict[str, Any]) -> None:
        self.task_obj = task_obj
        self.ships: list[dict[str, Any]] = list(task_obj.get("ships") or [])
        self.by_id: dict[int, dict[str, Any]] = {int(s["id"]): s for s in self.ships}
        rules = task_obj.get("rules") or {}
        self.first_sec = int(task_obj.get("first_section", 0))
        self.last_sec = int(task_obj.get("last_section", 0))
        self.crane_rate = float(rules.get("crane_rate", 28))
        self.crane_pool = int(rules.get("crane_pool", 999))
        self.max_moves = int(rules.get("max_moves_per_hour", 999))
        self.crane_outages = list(rules.get("crane_outages") or [])
        self.no_moves = list(rules.get("no_moves") or [])
        self.blocks = list(task_obj.get("blocks") or [])

        # Precompute static occupancy, block crane usage, and hourly available cranes
        self.occ: dict[tuple[int, int], int] = {}
        self.block_cranes: collections.Counter[int] = collections.Counter()
        self.max_h = 400
        for s in self.ships:
            self.max_h = max(self.max_h, int(s.get("due", s.get("arrival", 0))) + 200)
        for blk in self.blocks:
            b_s, b_e = int(blk.get("start", 0)), int(blk.get("end", 0))
            b_f, b_l = int(blk.get("first", 0)), int(blk.get("last", -1))
            b_cr = int(blk.get("cranes", 0))
            self.max_h = max(self.max_h, b_e + 120)
            for h in range(b_s, b_e):
                if b_cr > 0:
                    self.block_cranes[h] += b_cr
                for sec in range(b_f, b_l + 1):
                    self.occ[(h, sec)] = -1

        self.avail_cr_cache: dict[int, int] = {}
        self.crane_use: collections.Counter[int] = collections.Counter()
        self.moves_use: collections.Counter[int] = collections.Counter()
        self.assigned: dict[int, tuple[int, int, int, int, int]] = {}  # sid -> (bh, sec, cr, dep_work, dep)
        self._no_move_cache: dict[tuple[int, int], bool] = {}

        # Precompute per-ship possible crane counts -> (work_h)
        self.ship_crane_work: dict[int, list[tuple[int, int]]] = {}
        for sh in self.ships:
            sid = int(sh["id"])
            min_c = int(sh.get("min_cranes", 1))
            max_c = int(sh.get("max_cranes", self.crane_pool))
            opts: list[tuple[int, int]] = []
            # Try largest crane count first (minimizes delay when pool permits)
            for cr in range(max_c, min_c - 1, -1):
                if "moves" in sh and sh["moves"] is not None:
                    wh = math.ceil(float(sh["moves"]) / max(1.0, self.crane_rate * cr)) if cr > 0 else 9999
                else:
                    std_c = max(1, int(sh.get("std_cranes", 1)))
                    wh = math.ceil((float(sh.get("handling", 1)) * std_c) / max(1, cr))
                opts.append((cr, wh))
            self.ship_crane_work[sid] = opts

    def avail_cranes(self, h: int) -> int:
        v = self.avail_cr_cache.get(h)
        if v is None:
            c = self.crane_pool
            for out in self.crane_outages:
                if int(out.get("start", 0)) <= h < int(out.get("end", 0)):
                    c -= int(out.get("cranes", 0))
            v = max(0, c) - self.block_cranes.get(h, 0)
            self.avail_cr_cache[h] = v
        return v

    def in_no_move(self, h: int, sh: dict[str, Any]) -> bool:
        sid = int(sh["id"])
        key = (h, sid)
        v = self._no_move_cache.get(key)
        if v is None:
            length_m = float(sh.get("length_m") or 0.0)
            v = False
            for nm in self.no_moves:
                if int(nm.get("start", 0)) <= h < int(nm.get("end", 0)) and length_m >= float(nm.get("min_length", 0.0) or 0.0):
                    applies = nm.get("ships")
                    if applies is None or sid in applies:
                        v = True
                        break
            self._no_move_cache[key] = v
        return v

    def ship_cost(self, sh: dict[str, Any], bh: int, sec: int, dep: int) -> int:
        due = int(sh.get("due", dep))
        weight = int(sh.get("weight", 1))
        n_sec = int(sh.get("sections", 1))
        c = weight * n_sec * max(0, dep - due)
        ps = sh.get("planned_section")
        if ps is not None and int(ps) != sec:
            c += 5
        bd = sh.get("berth_deadline")
        if bd is not None and bh > int(bd):
            c += (bh - int(bd)) * int(sh.get("deadline_penalty", 0))
        return c

    def place(self, sid: int, bh: int, sec: int, cr: int, dep_work: int, dep: int) -> None:
        sh = self.by_id[sid]
        n_sec = int(sh.get("sections", 1))
        self.assigned[sid] = (bh, sec, cr, dep_work, dep)
        self.moves_use[bh] += 1
        self.moves_use[dep] += 1
        for h in range(bh, dep):
            if h < dep_work:
                self.crane_use[h] += cr
            for s in range(sec, sec + n_sec):
                self.occ[(h, s)] = sid

    def remove(self, sid: int) -> tuple[int, int, int, int, int]:
        bh, sec, cr, dep_work, dep = self.assigned.pop(sid)
        sh = self.by_id[sid]
        n_sec = int(sh.get("sections", 1))
        self.moves_use[bh] -= 1
        self.moves_use[dep] -= 1
        for h in range(bh, dep):
            if h < dep_work:
                self.crane_use[h] -= cr
            for s in range(sec, sec + n_sec):
                del self.occ[(h, s)]
        return (bh, sec, cr, dep_work, dep)

    def _can_place(self, sh: dict[str, Any], bh: int, sec: int, cr: int, dep_work: int, dep: int) -> bool:
        if self.moves_use.get(bh, 0) + 1 > self.max_moves:
            return False
        if self.moves_use.get(dep, 0) + (2 if dep == bh else 1) > self.max_moves:
            return False
        n_sec = int(sh.get("sections", 1))
        occ = self.occ
        crane_use = self.crane_use
        for h in range(bh, dep):
            if h < dep_work and crane_use.get(h, 0) + cr > self.avail_cranes(h):
                return False
            for s in range(sec, sec + n_sec):
                if (h, s) in occ:
                    return False
        return True

    def best_slot(self, sid: int, *, horizon_slack: int = 120, upper_cost: int | None = None) -> tuple[int, int, int, int, int, int] | None:
        """Find minimum-cost feasible `(cost, bh, sec, cr, dep_work, dep)` for one ship."""
        sh = self.by_id[sid]
        arr = int(sh.get("arrival", 0))
        n_sec = int(sh.get("sections", 1))
        ps = sh.get("planned_section")
        weight = int(sh.get("weight", 1))
        due = int(sh.get("due", arr))
        bd = sh.get("berth_deadline")
        bd_pen = int(sh.get("deadline_penalty", 0)) if bd is not None else 0

        # Order sections preferring planned_section first (zero move penalty)
        secs = list(range(self.first_sec, self.last_sec - n_sec + 2))
        if ps is not None:
            psi = int(ps)
            secs.sort(key=lambda s: (0 if s == psi else 1, abs(s - psi)))

        min_wh = min(wh for _, wh in self.ship_crane_work[sid])
        best: tuple[int, int, int, int, int, int] | None = None
        best_c = upper_cost if upper_cost is not None else 10**18
        h_limit = max(self.max_h, arr + horizon_slack)

        for bh in range(arr, h_limit):
            # Lower bound on cost from bh alone (monotone in bh)
            lb_dep = bh + min_wh
            lb_c = weight * n_sec * max(0, lb_dep - due)
            if bd is not None and bh > int(bd):
                lb_c += (bh - int(bd)) * bd_pen
            if best is not None and lb_c >= best_c:
                break
            if self.moves_use.get(bh, 0) >= self.max_moves:
                continue
            if self.in_no_move(bh, sh):
                continue

            for cr, wh in self.ship_crane_work[sid]:
                dep_work = bh + wh
                dep = dep_work
                while self.in_no_move(dep, sh) and dep < dep_work + 200:
                    dep += 1
                base_c = weight * n_sec * max(0, dep - due)
                if bd is not None and bh > int(bd):
                    base_c += (bh - int(bd)) * bd_pen
                if best is not None and base_c >= best_c:
                    continue
                if self.moves_use.get(dep, 0) + (2 if dep == bh else 1) > self.max_moves:
                    continue
                # Fast crane-capacity check independent of section
                cr_ok = True
                for h in range(bh, dep_work):
                    if self.crane_use.get(h, 0) + cr > self.avail_cranes(h):
                        cr_ok = False
                        break
                if not cr_ok:
                    continue
                for sec in secs:
                    cand_c = base_c + (5 if (ps is not None and int(ps) != sec) else 0)
                    if best is not None and cand_c >= best_c:
                        continue
                    occ_ok = True
                    occ = self.occ
                    for h in range(bh, dep):
                        for s in range(sec, sec + n_sec):
                            if (h, s) in occ:
                                occ_ok = False
                                break
                        if not occ_ok:
                            break
                    if occ_ok:
                        best_c = cand_c
                        best = (cand_c, bh, sec, cr, dep_work, dep)
                        # If we hit planned section at minimum possible cost for this (bh, cr), skip rest
                        if ps is not None and sec == int(ps):
                            break
        return best

    def total_cost(self) -> int:
        tot = 0
        for sid, (bh, sec, _cr, _dw, dep) in self.assigned.items():
            tot += self.ship_cost(self.by_id[sid], bh, sec, dep)
        return tot

    def to_plan(self) -> list[dict[str, int]]:
        return [
            {"ship": sid, "berth_hour": bh, "section": sec, "cranes": cr}
            for sid, (bh, sec, cr, _dw, _dep) in sorted(self.assigned.items())
        ]


def _orderings(ships: list[dict[str, Any]]) -> list[tuple[str, list[int]]]:
    def _wh_min(s: dict[str, Any]) -> float:
        mc = max(1, int(s.get("max_cranes", 1)))
        if "moves" in s and s["moves"] is not None:
            return float(s["moves"]) / mc
        return float(s.get("handling", 1)) * max(1, int(s.get("std_cranes", 1))) / mc

    return [
        ("arrival_due", [int(s["id"]) for s in sorted(ships, key=lambda x: (int(x.get("arrival", 0)), int(x.get("due", 0)), -int(x.get("weight", 1)), -int(x.get("sections", 1)), int(x["id"])))]),
        ("due_weight", [int(s["id"]) for s in sorted(ships, key=lambda x: (int(x.get("due", 0)), -int(x.get("weight", 1)) * int(x.get("sections", 1)), int(x.get("arrival", 0)), int(x["id"])))]),
        ("weighted_urgency", [int(s["id"]) for s in sorted(ships, key=lambda x: (int(x.get("due", 0)) - _wh_min(x), -(int(x.get("weight", 1)) * int(x.get("sections", 1)) + int(x.get("deadline_penalty", 0))), int(x["id"])))]),
        ("heavy_first", [int(s["id"]) for s in sorted(ships, key=lambda x: (-(int(x.get("weight", 1)) * int(x.get("sections", 1)) + int(x.get("deadline_penalty", 0))), int(x.get("arrival", 0)), int(x.get("due", 0)), int(x["id"])))]),
        ("deadline_first", [int(s["id"]) for s in sorted(ships, key=lambda x: (0 if x.get("berth_deadline") is not None else 1, int(x["berth_deadline"]) if x.get("berth_deadline") is not None else 10**6, int(x.get("arrival", 0)), -int(x.get("weight", 1)), int(x["id"])))]),
        ("planned_hour", [int(s["id"]) for s in sorted(ships, key=lambda x: (int(x["planned_hour"] if x.get("planned_hour") is not None else x.get("arrival", 0)), -int(x.get("sections", 1)), int(x["id"])))]),
    ]


def _local_search_relocate(st: _PortState, *, max_passes: int = 8) -> int:
    """Exact single-ship relocate + crane re-optimization until convergence."""
    n_moves = 0
    for _p in range(max_passes):
        improved = False
        # Re-optimize most expensive ships first
        order = sorted(
            st.assigned.keys(),
            key=lambda sid: st.ship_cost(st.by_id[sid], st.assigned[sid][0], st.assigned[sid][1], st.assigned[sid][4]),
            reverse=True,
        )
        for sid in order:
            old = st.remove(sid)
            old_c = st.ship_cost(st.by_id[sid], old[0], old[1], old[4])
            cand = st.best_slot(sid, upper_cost=old_c)
            if cand is not None and cand[0] < old_c:
                st.place(sid, cand[1], cand[2], cand[3], cand[4], cand[5])
                improved = True
                n_moves += 1
            else:
                st.place(sid, *old)
        if not improved:
            break
    return n_moves


def _ruin_and_recreate(st: _PortState, *, max_rounds: int = 6) -> int:
    """Windowed ruin-and-recreate around highest-cost ships to escape greedy deadlocks."""
    improved_rounds = 0
    base_cost = st.total_cost()
    for _r in range(max_rounds):
        expensive = sorted(
            st.assigned.keys(),
            key=lambda sid: st.ship_cost(st.by_id[sid], st.assigned[sid][0], st.assigned[sid][1], st.assigned[sid][4]),
            reverse=True,
        )
        if not expensive:
            break
        any_better = False
        for pivot in expensive[: min(6, len(expensive))]:
            p_bh, p_sec, _p_cr, _p_dw, p_dep = st.assigned[pivot]
            p_c = st.ship_cost(st.by_id[pivot], p_bh, p_sec, p_dep)
            if p_c == 0:
                continue
            p_nsec = int(st.by_id[pivot].get("sections", 1))
            # Pick neighbors overlapping in time AND near in quay sections
            neighbors = [pivot]
            for sid, (bh, sec, _cr, _dw, dep) in st.assigned.items():
                if sid == pivot:
                    continue
                n_nsec = int(st.by_id[sid].get("sections", 1))
                if bh < p_dep + 4 and dep > p_bh - 4 and sec < p_sec + p_nsec + 4 and sec + n_nsec > p_sec - 4:
                    neighbors.append(sid)
            if len(neighbors) < 2 or len(neighbors) > 12:
                continue
            saved = {sid: st.remove(sid) for sid in neighbors}
            # Try putting pivot first, then neighbors by urgency/cost
            reorders = [
                [pivot] + sorted([s for s in neighbors if s != pivot], key=lambda s: (int(st.by_id[s].get("due", 0)), -int(st.by_id[s].get("weight", 1)))),
                sorted(neighbors, key=lambda s: (-(int(st.by_id[s].get("weight", 1)) * int(st.by_id[s].get("sections", 1))), int(st.by_id[s].get("arrival", 0)))),
            ]
            best_local: tuple[int, dict[int, tuple[int, int, int, int, int]]] | None = None
            old_local_cost = sum(st.ship_cost(st.by_id[sid], saved[sid][0], saved[sid][1], saved[sid][4]) for sid in neighbors)
            for seq in reorders:
                ok = True
                placed: dict[int, tuple[int, int, int, int, int]] = {}
                loc_c = 0
                for sid in seq:
                    cand = st.best_slot(sid)
                    if cand is None:
                        ok = False
                        break
                    st.place(sid, cand[1], cand[2], cand[3], cand[4], cand[5])
                    placed[sid] = (cand[1], cand[2], cand[3], cand[4], cand[5])
                    loc_c += cand[0]
                for sid in placed:
                    st.remove(sid)
                if ok and loc_c < old_local_cost and (best_local is None or loc_c < best_local[0]):
                    best_local = (loc_c, placed)
            if best_local is not None:
                for sid, tup in best_local[1].items():
                    st.place(sid, *tup)
                _local_search_relocate(st, max_passes=3)
                new_cost = st.total_cost()
                if new_cost < base_cost:
                    base_cost = new_cost
                    any_better = True
                    improved_rounds += 1
                    break
            else:
                for sid, tup in saved.items():
                    st.place(sid, *tup)
        if not any_better:
            break
    return improved_rounds


def solve_portsim_deterministic(task_obj: dict[str, Any], *, max_ls_passes: int = 8, max_rnr_rounds: int = 6) -> dict[str, Any]:
    """Solve one PortSimEnv task deterministically using only public constraints (zero oracle)."""
    t0 = time.perf_counter()
    ships = list(task_obj.get("ships") or [])
    best_plan: list[dict[str, int]] | None = None
    best_cost = 10**18
    best_meta: dict[str, Any] = {}

    for name, seq in _orderings(ships):
        st = _PortState(task_obj)
        ok = True
        for sid in seq:
            cand = st.best_slot(sid)
            if cand is None:
                ok = False
                break
            st.place(sid, cand[1], cand[2], cand[3], cand[4], cand[5])
        if not ok:
            continue
        init_cost = st.total_cost()
        n_ls = _local_search_relocate(st, max_passes=max_ls_passes)
        c_after_ls = st.total_cost()
        n_rnr = 0
        if c_after_ls < best_cost or best_plan is None:
            n_rnr = _ruin_and_recreate(st, max_rounds=max_rnr_rounds)
        final_cost = st.total_cost()
        if final_cost < best_cost:
            best_cost = final_cost
            best_plan = st.to_plan()
            best_meta = {"ordering": name, "init_cost": init_cost, "after_ls_cost": c_after_ls, "ls_moves": n_ls, "rnr_rounds": n_rnr}

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if best_plan is None:
        return {"solved": False, "feasible": False, "plan": [], "cost": None, "wall_ms": wall_ms, "meta": {}}
    ver = verify_portsim_plan(task_obj, best_plan)
    return {
        "solved": bool(ver["feasible"]),
        "feasible": bool(ver["feasible"]),
        "cost": ver["cost"],
        "n_violations": ver["n_violations"],
        "violations": ver["violations"],
        "plan": best_plan,
        "wall_ms": wall_ms,
        "meta": best_meta,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all 1,050 train tasks")
    ap.add_argument("--out-json", type=pathlib.Path, default=None)
    ap.add_argument("--out-jsonl", type=pathlib.Path, default=None)
    args = ap.parse_args()

    import pyarrow.parquet as pq

    tb = pq.read_table(str(_hf_dl("FineEnvs/PortSimEnv", "tasks/train.parquet")))
    rows = tb.to_pylist()
    if args.limit > 0:
        rows = rows[: args.limit]

    t_all = time.perf_counter()
    by_diff: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    gaps_to_opt: list[float] = []
    gaps_vs_grd: list[float] = []
    tot = feasible = exact_opt = beats_grd = ties_grd = beats_nve = 0
    recs = []
    for i, r in enumerate(rows, 1):
        task_obj = json.loads(str(r["task"]))
        res = solve_portsim_deterministic(task_obj)
        opt = float(r["optimal_cost"])
        grd = float(r["greedy_cost"])
        nve = float(r["naive_cost"])
        d = str(r.get("difficulty") or "unknown")
        tot += 1
        by_diff[d]["n"] += 1
        if res["feasible"]:
            c = float(res["cost"])
            feasible += 1
            by_diff[d]["feasible"] += 1
            gaps_to_opt.append(c - opt)
            gaps_vs_grd.append(c - grd)
            if c <= opt + 1e-6:
                exact_opt += 1
                by_diff[d]["exact_opt"] += 1
            if c < grd - 1e-6:
                beats_grd += 1
                by_diff[d]["beats_greedy"] += 1
            elif abs(c - grd) <= 1e-6:
                ties_grd += 1
                by_diff[d]["ties_greedy"] += 1
            if c < nve - 1e-6:
                beats_nve += 1
                by_diff[d]["beats_naive"] += 1
        if args.out_jsonl is not None:
            recs.append(
                {
                    "task_id": r["task_id"],
                    "difficulty": d,
                    "quay": r["quay"],
                    "week": r["week"],
                    "num_ships": len(task_obj["ships"]),
                    "feasible": res["feasible"],
                    "solver_cost": res["cost"],
                    "optimal_cost": opt,
                    "greedy_cost": grd,
                    "naive_cost": nve,
                    "wall_ms": res["wall_ms"],
                    "meta": res["meta"],
                    "plan": res["plan"],
                }
            )
        if i % 100 == 0 or i == len(rows):
            print(f"[portsim-solver] {i}/{len(rows)} feas={feasible} exact_opt={exact_opt} beats_grd={beats_grd} ties_grd={ties_grd} beats_nve={beats_nve} elapsed={time.perf_counter()-t_all:.1f}s", flush=True)

    summary = {
        "schema": "distillfall.fineenvs_v1.portsim_solver_benchmark.v1",
        "zero_oracle": True,
        "n_tasks": tot,
        "feasible": feasible,
        "feasible_rate": round(feasible / max(1, tot), 4),
        "exact_optimal": exact_opt,
        "exact_optimal_rate": round(exact_opt / max(1, tot), 4),
        "beats_greedy": beats_grd,
        "ties_greedy": ties_grd,
        "beats_or_ties_greedy": beats_grd + ties_grd,
        "beats_naive": beats_nve,
        "mean_gap_to_opt": round(sum(gaps_to_opt) / max(1, len(gaps_to_opt)), 2),
        "mean_gap_vs_greedy": round(sum(gaps_vs_grd) / max(1, len(gaps_vs_grd)), 2),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "by_difficulty": {k: dict(sorted(v.items())) for k, v in sorted(by_diff.items())},
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    if args.out_jsonl is not None:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("w", encoding="utf-8", newline="\n") as f:
            for rec in recs:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
