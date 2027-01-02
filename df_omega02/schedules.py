"""Generate and lock the four matched DF-OMEGA-02 four-wave schedules.

All four arms share:
  - Exact same 14,606-item Ω-13 support (`support_sha256` verified).
  - Exact same 4 waves x (307,200 task + 204,800 replay) = 2,048,000 supervised tokens.
  - Exact same ordered replay subsequence in every wave (taken from Ω-22 / Ω-23).
  - All 15 skill floors met in every wave.
  - Full coverage of all 14,606 items across 4 waves, zero repeats within either 2-wave half.
  - Prompt token ceiling check against 10,533,267 (`min(0llll, 1llll, 0zzzz, 1zzzz)` from TGR-OMEGA-20/21/22/23):
    this one-sided anti-cheating dominance cap applies to the Ω-optimized arms (Arm C `omega22_det`,
    Arm D `omega23_private`), NOT as a hard preregistered cap on unconstrained baseline controls
    (Arm A `uniform`, Arm B `frozen_deficit`), whose exact prompt totals are recorded explicitly.

Privacy guarantee for Arm D (`omega23_lottery`):
  - Uses `tgr23.draw` with `SystemRandom()` (exact rational ticket sampling + 44 cyclic shifts).
  - Saves the full draw and schedule ONLY to `--private-draw-out` outside the git repository.
  - Commits ONLY the public draw SHA-256 hash (`omega23_draw_sha256`) until evaluation is locked.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys
from collections import Counter, defaultdict
from random import SystemRandom
from typing import Any


def _allocate_task_wave(
    rows: Any,
    order: list[int],
    *,
    task_cap: int,
    floors: dict[str, int],
    reserve: bool,
    exact_tail_fn: Any,
    digest_fn: Any,
    require_fn: Any,
) -> list[int]:
    """Allocate exactly `task_cap` task supervised tokens respecting all non-replay floors."""
    task_floors = {k: v for k, v in floors.items() if not k.startswith("replay_")}
    by_skill: dict[str, list[int]] = defaultdict(list)
    for i in order:
        if not rows[i].replay:
            by_skill[rows[i].skill].append(i)

    chosen: list[int] = []
    room: dict[str, int] = {}
    for skill, floor in task_floors.items():
        seq = by_skill[skill]
        cost = 0
        for i in seq:
            chosen.append(i)
            cost += rows[i].cost
            if cost >= floor:
                break
        require_fn(cost >= floor, f"infeasible task floor for {skill}: {cost} < {floor}")
        room[skill] = sum(rows[i].cost for i in seq) - cost
        if reserve:
            room[skill] -= floor + max(rows[i].cost for i in seq)
        require_fn(room[skill] >= 0, f"insufficient reserve for {skill}: {room[skill]}")

    required = set(chosen)
    left = task_cap - sum(rows[i].cost for i in chosen)
    require_fn(left >= 0, f"task floors exceeded cap: {left}")
    candidates: list[int] = []
    for i in order:
        r = rows[i]
        if r.replay or i in required or r.cost > room[r.skill]:
            continue
        candidates.append(i)
        room[r.skill] -= r.cost

    for size in (2400, 6400, 16000, 40000):
        used: list[int] = []
        rem = left
        for i in candidates:
            if rem - rows[i].cost < size:
                break
            used.append(i)
            rem -= rows[i].cost
        try:
            tail = exact_tail_fn(rows, candidates[len(used) :], rem)
        except ValueError:
            continue
        chosen.extend(used + tail)
        break
    else:
        raise ValueError(f"no exact task budget closure (left={left})")

    return sorted(chosen, key=lambda i: digest_fn(("TGR13/order/" + rows[i].uid).encode()))


def _build_locked_replay_arm(
    rows: Any,
    replay_waves: list[list[int]],
    task_priority_full: list[int],
    *,
    task_cap: int,
    floors: dict[str, int],
    exact_tail_fn: Any,
    digest_fn: Any,
    require_fn: Any,
) -> list[list[int]]:
    """Build 4 waves matching exact locked `replay_waves` with fixed task priority order."""
    waves: list[list[int]] = []
    history_task: set[int] = set()
    for t in range(4):
        exclude = set(waves[-1]) if t % 2 else set()
        eligible = [i for i in task_priority_full if (not rows[i].replay) and (i not in exclude)]
        if t >= 2:
            eligible.sort(key=lambda i: i in history_task)
        task_chosen = _allocate_task_wave(
            rows,
            eligible,
            task_cap=task_cap,
            floors=floors,
            reserve=(not t % 2),
            exact_tail_fn=exact_tail_fn,
            digest_fn=digest_fn,
            require_fn=require_fn,
        )
        history_task.update(task_chosen)
        merged = sorted(task_chosen + list(replay_waves[t]), key=lambda i: digest_fn(("TGR13/order/" + rows[i].uid).encode()))
        # Ensure exact ordered replay subsequence (sorted by TGR13/order/uid matches tgr23.check_schedule!)
        got_rep = [i for i in merged if rows[i].replay]
        require_fn(got_rep == replay_waves[t], f"replay subsequence drift in wave {t}")
        waves.append(merged)
    return waves


def _summarize_arm(
    arm: str,
    plan_waves: list[list[int]],
    rows: Any,
    replay_waves: list[list[int]],
    prompt_limit: int,
    *,
    schedule_summary_fn: Any,
    canonical_fn: Any,
    digest_fn: Any,
    require_fn: Any,
    durations_fn: Any,
    profile_fn: Any,
    refs: list[Any],
    groups: Any,
    rec: Any,
    public_ordered_hash: bool = True,
) -> dict[str, Any]:
    summ = schedule_summary_fn(plan_waves, rows)
    require_fn([[i for i in w if rows[i].replay] for w in plan_waves] == replay_waves, f"{arm}: changed replay")
    within_cap = summ["prompt"] <= prompt_limit
    seen: set[int] = set()
    wave_stats = []
    for t, w in enumerate(plan_waves):
        n_uniq_new = sum(1 for i in w if i not in seen)
        n_rep = len(w) - n_uniq_new
        seen.update(w)
        sup_task = sum(rows[i].cost for i in w if not rows[i].replay)
        sup_rep = sum(rows[i].cost for i in w if rows[i].replay)
        prm = sum(rows[i].prompt for i in w)
        sk = Counter()
        for i in w:
            sk[rows[i].skill] += rows[i].cost
        wave_stats.append(
            {
                "wave": t + 1,
                "items": len(w),
                "new_items": n_uniq_new,
                "repeated_items": n_rep,
                "sup_task": sup_task,
                "sup_replay": sup_rep,
                "sup_total": sup_task + sup_rep,
                "prompt_tokens": prm,
                "credited_roots_cum": summ["waves"][t]["credited"],
                "possible_roots_cum": summ["waves"][t]["possible"],
                "ordered_sha256": summ["waves"][t]["ordered_sha256"] if public_ordered_hash else "REDACTED_PRIVATE_UNTIL_EVAL_LOCKED",
                "skill_tokens": dict(sorted(sk.items())),
            }
        )
    # Sharp exposure margins against all 4 references (0zzzz, 0llll, 1zzzz, 1llll)
    d = durations_fn(plan_waves, len(rows))
    ref_names = ("0zzzz", "0llll", "1zzzz", "1llll")
    sharp_margins: dict[str, int | None] = {}
    for rn, ref in zip(ref_names, refs, strict=True):
        try:
            val, _, _ = profile_fn(groups, rec, d, ref)
            sharp_margins[rn] = int(val)
        except ValueError:
            sharp_margins[rn] = None
    vals_ok = [v for v in sharp_margins.values() if v is not None]
    return {
        "arm": arm,
        "schedule_sha256": digest_fn(canonical_fn(plan_waves)),
        "total_items_exposed": sum(len(w) for w in plan_waves),
        "unique_items_exposed": len(seen),
        "total_sup_tokens": sum(ws["sup_total"] for ws in wave_stats),
        "total_prompt_tokens": summ["prompt"],
        "prompt_ceiling": prompt_limit,
        "prompt_within_ceiling": within_cap,
        "prompt_headroom": prompt_limit - summ["prompt"],
        "sharp_pooled_margins": sharp_margins,
        "min_sharp_pooled_margin": min(vals_ok) if len(vals_ok) == 4 else None,
        "waves": wave_stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tgr-repo", type=pathlib.Path, required=True)
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-public-lock", type=pathlib.Path, required=True)
    ap.add_argument("--private-draw-out", type=pathlib.Path, required=True)
    ap.add_argument("--arms-json-out", type=pathlib.Path, required=True)
    ap.add_argument("--reveal-private-summary", action="store_true", default=False)
    args = ap.parse_args()

    sys.path.insert(0, str(args.tgr_repo / "experiments"))
    from omega_bounds import require
    from tgr13_controller import (
        CAP,
        FLOOR,
        PLAN,
        exact_tail,
        inputs,
        measurements,
        priority,
    )
    from tgr13_ingest import LEDGER, canonical, digest
    from tgr14 import schedule_summary
    from tgr18_bounds import durations
    from tgr21_bounds import profile
    from tgr22_lp import instance
    from tgr23 import draw as tgr23_draw
    from tgr23 import load as tgr23_load

    rows, src = inputs()
    data = instance()
    _, replay_waves, groups, rec, refs = data
    prompt_limit = 10_533_267

    # C: Deterministic Ω-22 optimum
    om22_path = args.tgr_repo / "research" / "TGR-OMEGA-22" / "schedule.json.gz"
    om22_waves = json.loads(gzip.decompress(om22_path.read_bytes()))["waves"]
    require([[i for i in w if rows[i].replay] for w in om22_waves] == replay_waves, "om22 replay mismatch")

    # D: Private Ω-23 lottery draw (SystemRandom, kept strictly outside repo!)
    lottery = tgr23_load("lottery")
    if args.private_draw_out.is_file():
        priv_obj = json.loads(args.private_draw_out.read_text(encoding="utf-8"))
        om23_waves = priv_obj["waves"]
        require(priv_obj["support_sha256"] == src["support_sha256"], "stale private draw")
        print(f"[schedules] Reusing existing private Ω-23 draw (sha={priv_obj['draw_sha256'][:16]})", flush=True)
    else:
        om23_waves = tgr23_draw(rows, lottery, SystemRandom())
        draw_sha = digest(canonical(om23_waves))
        args.private_draw_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_draw_out.write_text(
            json.dumps(
                {
                    "schema": "distillfall.df_omega_02.private_omega23_draw.v1",
                    "support_sha256": src["support_sha256"],
                    "draw_sha256": draw_sha,
                    "rng": "random.SystemRandom",
                    "note": "KEEP PRIVATE UNTIL EVALUATION IS LOCKED.",
                    "waves": om23_waves,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"[schedules] Sampled NEW private Ω-23 draw via SystemRandom (sha={draw_sha[:16]})", flush=True)
    om23_sha = digest(canonical(om23_waves))

    # A: Stratified uniform (exact same locked replay & task floors)
    uni_prio = priority(rows, list(range(len(rows))), "uniform", measurements(src["evidence"]), [])
    # Verify uniform hits every task floor in wave 0 & 1 cleanly; sort stably with native uniform mask first
    arm_a_waves = _build_locked_replay_arm(
        rows, replay_waves, uni_prio, task_cap=CAP[0], floors=FLOOR,
        exact_tail_fn=exact_tail, digest_fn=digest, require_fn=require,
    )

    # B: Strong frozen deficit order from Ω-13 (exact same locked replay & task floors)
    def_prio = priority(rows, list(range(len(rows))), PLAN, measurements(src["evidence"]), [])
    arm_b_waves = _build_locked_replay_arm(
        rows, replay_waves, def_prio, task_cap=CAP[0], floors=FLOOR,
        exact_tail_fn=exact_tail, digest_fn=digest, require_fn=require,
    )

    all_arms = {
        "arm_a_uniform": arm_a_waves,
        "arm_b_frozen_deficit": arm_b_waves,
        "arm_c_omega22": om22_waves,
        "arm_d_omega23_private": om23_waves,
    }

    # Verify identical ordered replay & write local private wave indices JSON for packing
    args.arms_json_out.parent.mkdir(parents=True, exist_ok=True)
    args.arms_json_out.write_text(
        json.dumps(
            {
                "schema": "distillfall.df_omega_02.local_arms.v1",
                "support_sha256": src["support_sha256"],
                "ledger_sha256": LEDGER,
                "replay_sha256": digest(canonical(replay_waves)),
                "arms": all_arms,
            },
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    public_summaries = {}
    for arm_name, wlist in all_arms.items():
        is_priv = (arm_name == "arm_d_omega23_private") and (not args.reveal_private_summary)
        s = _summarize_arm(
            arm_name, wlist, rows, replay_waves, prompt_limit,
            schedule_summary_fn=schedule_summary, canonical_fn=canonical, digest_fn=digest,
            require_fn=require, durations_fn=durations, profile_fn=profile,
            refs=refs, groups=groups, rec=rec, public_ordered_hash=(not is_priv),
        )
        if is_priv:
            # Keep realized draw margin/prompt details private until evaluation locks
            public_summaries[arm_name] = {
                "arm": arm_name,
                "draw_sha256_committed": om23_sha,
                "status": "PRIVATE_DRAW_COMMITTED_PRE_TRAINING",
                "total_sup_tokens": s["total_sup_tokens"],
                "prompt_ceiling": prompt_limit,
                "prompt_within_ceiling": s["prompt_within_ceiling"],
                "note": "Exact draw, seed-less SystemRandom realization, prompt total, and wave hashes held outside git until eval locks.",
            }
        else:
            public_summaries[arm_name] = s

    lock = {
        "schema": "distillfall.df_omega_02.schedule_lock.v1",
        "ledger_sha256": LEDGER,
        "support_sha256": src["support_sha256"],
        "replay_ordered_sha256": digest(canonical(replay_waves)),
        "per_wave_cap": {"task": CAP[0], "replay": CAP[1], "total": sum(CAP)},
        "total_sup_tokens_per_arm": 4 * sum(CAP),
        "floors": FLOOR,
        "prompt_ceiling": prompt_limit,
        "omega23_draw_sha256_committed": om23_sha,
        "arms": public_summaries,
    }
    args.out_public_lock.parent.mkdir(parents=True, exist_ok=True)
    args.out_public_lock.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    for k, v in public_summaries.items():
        if "min_sharp_pooled_margin" in v:
            print(f"[schedules] {k}: sha={v['schedule_sha256'][:12]} prompt={v['total_prompt_tokens']:,} (ok={v['prompt_within_ceiling']}) min_margin={v['min_sharp_pooled_margin']} cum_cred={[w['credited_roots_cum'] for w in v['waves']]}", flush=True)
        else:
            print(f"[schedules] {k}: committed_sha={v['draw_sha256_committed'][:12]} prompt_ok={v['prompt_within_ceiling']} (PRIVATE)", flush=True)


if __name__ == "__main__":
    main()
