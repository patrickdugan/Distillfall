"""Analyze DF-OMEGA-02 paired wave evaluations, root-clustered bootstrap CIs, and learning curves."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
from typing import Any

# Primary verified competency suites included in AULC (equal-weight macro average across 7 served suites).
# Accounting (`account_inky_fresh_16`) is explicitly excluded from served-skill macro because the ledger has zero accounting supervision!
PRIMARY_SERVED_SUITES = (
    ("distillbench_fresh_16", "strict_all_pass"),
    ("mrmb_fresh_18", "strict_all_pass"),
    ("lmcb_fresh_16", "exact"),
    ("practice_dev_14", "passed"),
    ("hs2_clear_fresh_42", "both_order"),
    ("hs2_ties_fresh_26", "both_order"),
    ("nl_custody_gate_v1", "overall_post_think"),
)

ARMS = (
    "arm_a_uniform",
    "arm_b_frozen_deficit",
    "arm_c_omega22",
    "arm_d_omega23_private",
)


def _suite_rate(rec: dict[str, Any], sname: str, mkey: str) -> float:
    return float(rec["suites"][sname][mkey]["rate"])


def _suite_rows(rec: dict[str, Any], sname: str) -> list[dict[str, Any]]:
    return list(rec["suites"][sname]["rows"])


def _macro_served(rec: dict[str, Any]) -> float:
    return sum(_suite_rate(rec, s, mk) for s, mk in PRIMARY_SERVED_SUITES) / len(PRIMARY_SERVED_SUITES)


def _aulc_4wave(evals_by_w: dict[int, dict[str, Any]]) -> float:
    """Mean verified macro score across the 4 checkpoints w1..w4 (discrete equal-wave AULC)."""
    return sum(_macro_served(evals_by_w[w]) for w in (1, 2, 3, 4)) / 4.0


def _paired_root_cluster_bootstrap_aulc(
    arm_x: dict[int, dict[str, Any]],
    arm_y: dict[int, dict[str, Any]],
    *,
    n_boot: int = 10000,
    seed: int = 20270102,
) -> dict[str, Any]:
    """Stratified root-clustered paired bootstrap CI for (arm_x - arm_y) AULC and Wave-4 final."""
    rng = random.Random(seed)
    suite_diffs_aulc: list[list[float]] = []
    suite_diffs_w4: list[list[float]] = []
    for sname, _mk in PRIMARY_SERVED_SUITES:
        r_x_by_w = {w: {str(r.get("root_id") or r.get("task_id")): int(r["passed"]) for r in _suite_rows(arm_x[w], sname)} for w in (1, 2, 3, 4)}
        r_y_by_w = {w: {str(r.get("root_id") or r.get("task_id")): int(r["passed"]) for r in _suite_rows(arm_y[w], sname)} for w in (1, 2, 3, 4)}
        roots = sorted(r_x_by_w[4].keys())
        assert all(set(r_x_by_w[w].keys()) == set(roots) and set(r_y_by_w[w].keys()) == set(roots) for w in (1, 2, 3, 4)), f"Unpaired roots in {sname}"
        da = [sum(r_x_by_w[w][rid] - r_y_by_w[w][rid] for w in (1, 2, 3, 4)) / 4.0 for rid in roots]
        d4 = [float(r_x_by_w[4][rid] - r_y_by_w[4][rid]) for rid in roots]
        suite_diffs_aulc.append(da)
        suite_diffs_w4.append(d4)

    n_s = len(PRIMARY_SERVED_SUITES)
    pt_aulc = sum(sum(d) / len(d) for d in suite_diffs_aulc) / n_s
    pt_w4 = sum(sum(d) / len(d) for d in suite_diffs_w4) / n_s

    boot_aulc: list[float] = []
    boot_w4: list[float] = []
    for _ in range(n_boot):
        acc_a = 0.0
        acc_4 = 0.0
        for da, d4 in zip(suite_diffs_aulc, suite_diffs_w4):
            m = len(da)
            sa = s4 = 0.0
            for _j in range(m):
                k = rng.randrange(m)
                sa += da[k]
                s4 += d4[k]
            acc_a += sa / m
            acc_4 += s4 / m
        boot_aulc.append(acc_a / n_s)
        boot_w4.append(acc_4 / n_s)
    boot_aulc.sort()
    boot_w4.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    p_le0_a = sum(1 for x in boot_aulc if x <= 0.0) / n_boot
    p_ge0_a = sum(1 for x in boot_aulc if x >= 0.0) / n_boot
    p_two_a = min(1.0, 2.0 * min(p_le0_a, p_ge0_a))
    return {
        "aulc_diff_pp": round(pt_aulc * 100.0, 4),
        "aulc_ci95_pp": [round(boot_aulc[lo_idx] * 100.0, 4), round(boot_aulc[hi_idx] * 100.0, 4)],
        "aulc_two_sided_boot_p": round(p_two_a, 5),
        "w4_diff_pp": round(pt_w4 * 100.0, 4),
        "w4_ci95_pp": [round(boot_w4[lo_idx] * 100.0, 4), round(boot_w4[hi_idx] * 100.0, 4)],
    }


def _mcnemar_exact_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def _plot_curves(w0: dict[str, Any], by_arm: dict[str, dict[int, dict[str, Any]]], out_png: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "arm_a_uniform": "#6b7280",
        "arm_b_frozen_deficit": "#2563eb",
        "arm_c_omega22": "#059669",
        "arm_d_omega23_private": "#d97706",
    }
    labels = {
        "arm_a_uniform": "A: Stratified Uniform",
        "arm_b_frozen_deficit": "B: Frozen Deficit (Ω-13)",
        "arm_c_omega22": "C: Deterministic Ω-22",
        "arm_d_omega23_private": "D: Private Ω-23 Lottery",
    }

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), constrained_layout=True)
    xs = [0.0, 0.512, 1.024, 1.536, 2.048]
    w0_macro = _macro_served(w0) * 100.0

    # Panel 0: Primary Served Macro Learning Curve
    ax = axes[0, 0]
    for arm in ARMS:
        ys = [w0_macro] + [_macro_served(by_arm[arm][w]) * 100.0 for w in (1, 2, 3, 4)]
        ax.plot(xs, ys, marker="o", linewidth=2, color=colors[arm], label=labels[arm])
    ax.set_title("Macro Verified (7 Served Suites)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Supervised Tokens (M)")
    ax.grid(alpha=0.25)

    # Panels 1..6: Individual served suites
    panels = list(PRIMARY_SERVED_SUITES)
    for pi, (sname, mkey) in enumerate(panels):
        ax = axes.flat[pi + 1]
        y0 = _suite_rate(w0, sname, mkey) * 100.0
        for arm in ARMS:
            ys = [y0] + [_suite_rate(by_arm[arm][w], sname, mkey) * 100.0 for w in (1, 2, 3, 4)]
            ax.plot(xs, ys, marker="o", linewidth=1.8, color=colors[arm], label=labels[arm])
        ax.set_title(sname.replace("_fresh_", " (").replace("_dev_", " (").replace("_gate_v1", " (80)") + (")" if "_fresh_" in sname or "_dev_" in sname else ""))
        ax.set_xlabel("Supervised Tokens (M)")
        ax.grid(alpha=0.25)

    h, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lbls, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("DF-OMEGA-02: Prospective Neural Transfer Across Four Matched Waves (Seed 20270102)", fontsize=13)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=pathlib.Path, required=True)
    ap.add_argument("--train-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-json", type=pathlib.Path, required=True)
    ap.add_argument("--out-png", type=pathlib.Path, required=True)
    args = ap.parse_args()

    w0 = json.loads((args.eval_dir / "w0_s04_v2.json").read_text(encoding="utf-8"))
    by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    train_by_arm: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        by_arm[arm] = {w: json.loads((args.eval_dir / f"{arm}_w{w}.json").read_text(encoding="utf-8")) for w in (1, 2, 3, 4)}
        tr_p = args.train_dir / arm / f"{arm}_train_receipt.json"
        if tr_p.is_file():
            train_by_arm[arm] = json.loads(tr_p.read_text(encoding="utf-8"))

    arm_summaries: dict[str, Any] = {}
    for arm in ARMS:
        ew = by_arm[arm]
        tr = train_by_arm.get(arm, {})
        w4 = ew[4]
        aulc = _aulc_4wave(ew)
        gain_vs_w0 = _macro_served(w4) - _macro_served(w0)
        aulc_gain_vs_w0 = aulc - _macro_served(w0)
        tot_pos = int(tr.get("total_rendered_positions", 0) or 0)
        tot_flops = int(tr.get("total_est_flops", 0) or 0)
        tot_wall = float(tr.get("total_wall_s", 0.0) or 0.0)
        arm_summaries[arm] = {
            "aulc_4wave_pct": round(aulc * 100.0, 4),
            "aulc_gain_vs_w0_pp": round(aulc_gain_vs_w0 * 100.0, 4),
            "macro_by_wave_pct": [round(_macro_served(w0) * 100.0, 4)] + [round(_macro_served(ew[w]) * 100.0, 4) for w in (1, 2, 3, 4)],
            "w4_gain_vs_w0_pp": round(gain_vs_w0 * 100.0, 4),
            "aulc_gain_pp_per_10m_pos": round((aulc_gain_vs_w0 * 100.0) / (tot_pos / 1e7), 4) if tot_pos else None,
            "aulc_gain_pp_per_e18_flops": round((aulc_gain_vs_w0 * 100.0) / (tot_flops / 1e18), 4) if tot_flops else None,
            "gain_pp_per_10m_pos": round((gain_vs_w0 * 100.0) / (tot_pos / 1e7), 4) if tot_pos else None,
            "gain_pp_per_e18_flops": round((gain_vs_w0 * 100.0) / (tot_flops / 1e18), 4) if tot_flops else None,
            "wall_s": tot_wall,
            "rendered_positions": tot_pos,
            "est_flops_frozen_base": tot_flops,
            "prompt_tokens": tr.get("total_prompt_tokens"),
            "w4_retention": w4["retention"],
            "w4_custody_false_admit": w4["suites"]["nl_custody_gate_v1"]["false_admit_post_think"],
            "w4_unserved_accounting_close": w4["suites"]["account_inky_fresh_16"]["full_close"]["k"],
            "w4_hs2_clear_sticky_a_b": [w4["suites"]["hs2_clear_fresh_42"]["sticky_a"], w4["suites"]["hs2_clear_fresh_42"]["sticky_b"]],
            "w4_hs2_ties_sticky_a_b": [w4["suites"]["hs2_ties_fresh_26"]["sticky_a"], w4["suites"]["hs2_ties_fresh_26"]["sticky_b"]],
            "w4_adapter_sha256": w4["adapter_sha256"],
        }

    # Explicit compute/rendered-position disparity ratios vs Arm A (never equate equal sup_tok with equal compute!)
    pos_a = arm_summaries["arm_a_uniform"]["rendered_positions"]
    flops_a = arm_summaries["arm_a_uniform"]["est_flops_frozen_base"]
    for arm in ARMS:
        s = arm_summaries[arm]
        s["rendered_pos_ratio_vs_A"] = round(s["rendered_positions"] / pos_a, 5) if pos_a and s["rendered_positions"] else None
        s["rendered_pos_delta_pct_vs_A"] = round((s["rendered_positions"] / pos_a - 1.0) * 100.0, 3) if pos_a and s["rendered_positions"] else None
        s["flops_ratio_vs_A"] = round(s["est_flops_frozen_base"] / flops_a, 5) if flops_a and s["est_flops_frozen_base"] else None
        s["flops_delta_pct_vs_A"] = round((s["est_flops_frozen_base"] / flops_a - 1.0) * 100.0, 3) if flops_a and s["est_flops_frozen_base"] else None

    paired = {
        "B_minus_A": _paired_root_cluster_bootstrap_aulc(by_arm["arm_b_frozen_deficit"], by_arm["arm_a_uniform"]),
        "C_minus_A": _paired_root_cluster_bootstrap_aulc(by_arm["arm_c_omega22"], by_arm["arm_a_uniform"]),
        "C_minus_B": _paired_root_cluster_bootstrap_aulc(by_arm["arm_c_omega22"], by_arm["arm_b_frozen_deficit"]),
        "D_minus_C": _paired_root_cluster_bootstrap_aulc(by_arm["arm_d_omega23_private"], by_arm["arm_c_omega22"]),
        "D_minus_B": _paired_root_cluster_bootstrap_aulc(by_arm["arm_d_omega23_private"], by_arm["arm_b_frozen_deficit"]),
        "D_minus_A": _paired_root_cluster_bootstrap_aulc(by_arm["arm_d_omega23_private"], by_arm["arm_a_uniform"]),
    }

    # Exact paired McNemar at Wave 4 for C vs B and D vs C across every suite
    mcnemar_w4: dict[str, dict[str, Any]] = {}
    for pair_label, ax_id, ay_id in (("C_vs_B", "arm_c_omega22", "arm_b_frozen_deficit"), ("D_vs_C", "arm_d_omega23_private", "arm_c_omega22"), ("C_vs_A", "arm_c_omega22", "arm_a_uniform")):
        mcnemar_w4[pair_label] = {}
        for sname, _mk in PRIMARY_SERVED_SUITES:
            rx = {str(r.get("root_id") or r.get("task_id")): int(r["passed"]) for r in _suite_rows(by_arm[ax_id][4], sname)}
            ry = {str(r.get("root_id") or r.get("task_id")): int(r["passed"]) for r in _suite_rows(by_arm[ay_id][4], sname)}
            w = sum(1 for k in rx if rx[k] == 1 and ry[k] == 0)
            l = sum(1 for k in rx if rx[k] == 0 and ry[k] == 1)
            mcnemar_w4[pair_label][sname] = {"wins": w, "losses": l, "net": w - l, "p_exact": round(_mcnemar_exact_p(w, l), 5)}

    _plot_curves(w0, by_arm, args.out_png)
    out = {
        "schema": "distillfall.df_omega_02.analysis.v1",
        "primary_served_suites": [s for s, _ in PRIMARY_SERVED_SUITES],
        "w0_baseline": {
            "macro_pct": round(_macro_served(w0) * 100.0, 4),
            "retention": w0["retention"],
            "custody_false_admit": w0["suites"]["nl_custody_gate_v1"]["false_admit_post_think"],
            "unserved_accounting_close": w0["suites"]["account_inky_fresh_16"]["full_close"]["k"],
            "adapter_sha256": w0["adapter_sha256"],
        },
        "arms": arm_summaries,
        "paired_root_cluster_bootstrap": paired,
        "mcnemar_w4": mcnemar_w4,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[analyze] DONE -> {args.out_json} & {args.out_png}", flush=True)
    for k, v in arm_summaries.items():
        print(f"  {k}: AULC={v['aulc_4wave_pct']:.2f}% macro={v['macro_by_wave_pct']} BLiMP={v['w4_retention']['blimp_300']['k']} FA={v['w4_custody_false_admit']} ACC={v['w4_unserved_accounting_close']}/16", flush=True)
    for pk, pv in paired.items():
        print(f"  {pk}: AULC_diff={pv['aulc_diff_pp']:+.3f}pp CI95={pv['aulc_ci95_pp']} p={pv['aulc_two_sided_boot_p']} W4={pv['w4_diff_pp']:+.3f}pp", flush=True)


if __name__ == "__main__":
    main()
