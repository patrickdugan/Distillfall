"""DG-PATTERN-01 empirical generalization controller (shadow mode first).

Implements:
  - Empirical finite-difference curriculum Jacobian:
      J_hat[j, i] = (phi_j(theta_{w + eps d_i}) - phi_j(theta_{w - eps d_i})) / (2 eps)
  - Constrained quadratic mixture optimizer (zero external solvers — pure projected ascent):
      max_{dw}  u^T J_hat dw - lam ||dw||_2^2
      s.t.      sum_i (w_i + dw_i) = 1
                w_min_i <= w_i + dw_i <= w_max_i
                |dw_i| <= max_step
                (J_hat[r, :] @ dw) >= -ret_tolerance_r   (optional retention floors)
  - Spearman cross-scale transfer correlation rho_{a,b} = Spearman(J_hat^(a), J_hat^(b))
  - CurriculumState checkpointing (sampling weights, processed positions, data provenance).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass
class CurriculumState:
    step: int
    families: list[str]
    weights: list[float]
    processed_positions: int
    shadow_mode: bool = True
    last_recommendation: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CurriculumState":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def estimate_empirical_jacobian(
    metrics_plus: Mapping[str, Sequence[float]],
    metrics_minus: Mapping[str, Sequence[float]],
    observables: Sequence[str],
    families: Sequence[str],
    eps: float,
) -> list[list[float]]:
    """Compute central finite-difference Jacobian J_hat of shape [len(observables), len(families)]."""
    if eps <= 0.0:
        raise ValueError("eps must be > 0")
    j_hat: list[list[float]] = []
    for j, obs in enumerate(observables):
        row = []
        for fam in families:
            p = float(metrics_plus[fam][j])
            m = float(metrics_minus[fam][j])
            row.append((p - m) / (2.0 * eps))
        j_hat.append(row)
    return j_hat


def _project_capped_simplex(
    target_w: Sequence[float],
    lo: Sequence[float],
    hi: Sequence[float],
) -> list[float]:
    """Project `target_w` onto {w : sum(w) = 1, lo_i <= w_i <= hi_i} via bisection on Lagrange multiplier."""
    if sum(lo) > 1.0 + 1e-9 or sum(hi) < 1.0 - 1e-9:
        raise ValueError("Infeasible box-simplex bounds (sum(lo) > 1 or sum(hi) < 1)")
    low_t = min(target_w[i] - hi[i] for i in range(len(target_w))) - 1.0
    high_t = max(target_w[i] - lo[i] for i in range(len(target_w))) + 1.0
    for _ in range(80):
        mid = 0.5 * (low_t + high_t)
        s = sum(max(lo[i], min(hi[i], target_w[i] - mid)) for i in range(len(target_w)))
        if s > 1.0:
            low_t = mid
        else:
            high_t = mid
    mid = 0.5 * (low_t + high_t)
    res = [max(lo[i], min(hi[i], target_w[i] - mid)) for i in range(len(target_w))]
    # Tiny final renormalization safeguard inside slack
    diff = 1.0 - sum(res)
    if abs(diff) > 1e-12:
        for i in range(len(res)):
            room = (hi[i] - res[i]) if diff > 0 else (res[i] - lo[i])
            take = max(-room, min(room, diff))
            res[i] += take
            diff -= take
            if abs(diff) <= 1e-12:
                break
    return res


def optimize_mixture_delta(
    w_curr: Sequence[float],
    j_hat: Sequence[Sequence[float]],
    u: Sequence[float],
    *,
    lam: float = 1.0,
    max_step: float = 0.05,
    w_min: Sequence[float] | None = None,
    w_max: Sequence[float] | None = None,
    retention_rows: Sequence[int] | None = None,
    retention_max_drop: float = 0.005,
    iters: int = 120,
) -> dict[str, Any]:
    """Solve max_{dw} u^T J dw - lam ||dw||_2^2 over capped simplex + soft-barrier retention floors."""
    m = len(w_curr)
    n_obs = len(j_hat)
    if len(u) != n_obs:
        raise ValueError("u length must match number of observables (rows of j_hat)")
    if lam <= 0.0:
        raise ValueError("lam must be > 0")

    lo = [max(0.0 if w_min is None else float(w_min[i]), float(w_curr[i]) - max_step) for i in range(m)]
    hi = [min(1.0 if w_max is None else float(w_max[i]), float(w_curr[i]) + max_step) for i in range(m)]

    # Linear utility gradient g = J^T u
    g = [sum(float(u[j]) * float(j_hat[j][i]) for j in range(n_obs)) for i in range(m)]
    ret_rows = list(retention_rows or [])
    # Penalty continuation ensures retention constraints are satisfied tightly
    w = _project_capped_simplex(list(w_curr), lo, hi)
    for pen_mult in (50.0, 500.0, 5000.0, 50000.0):
        penalty = pen_mult * lam
        max_ret_norm2 = max((sum(float(j_hat[r][i]) ** 2 for i in range(m)) for r in ret_rows), default=0.0)
        lip = 2.0 * lam + 2.0 * penalty * max_ret_norm2 + 1e-6
        step_lr = 0.8 / lip
        best_w = list(w)
        best_obj = -1e18
        for _ in range(max(iters, 200)):
            dw = [w[i] - float(w_curr[i]) for i in range(m)]
            obj = sum(g[i] * dw[i] for i in range(m)) - lam * sum(x * x for x in dw)
            grad = [g[i] - 2.0 * lam * dw[i] for i in range(m)]
            for r in ret_rows:
                pred = sum(float(j_hat[r][i]) * dw[i] for i in range(m))
                if pred < -retention_max_drop:
                    viol = pred + retention_max_drop  # negative
                    obj -= penalty * (viol ** 2)
                    for i in range(m):
                        grad[i] -= 2.0 * penalty * viol * float(j_hat[r][i])
            if obj > best_obj:
                best_obj = obj
                best_w = list(w)
            cand = [w[i] + step_lr * grad[i] for i in range(m)]
            w = _project_capped_simplex(cand, lo, hi)
        w = best_w
        if not ret_rows:
            break
        dw_chk = [w[i] - float(w_curr[i]) for i in range(m)]
        if all(sum(float(j_hat[r][i]) * dw_chk[i] for i in range(m)) >= -retention_max_drop - 1e-6 for r in ret_rows):
            break

    # Final exact feasibility pullback toward w_curr (dw=0 is always retention-feasible)
    if ret_rows:
        for r in ret_rows:
            dw_chk = [w[i] - float(w_curr[i]) for i in range(m)]
            pred = sum(float(j_hat[r][i]) * dw_chk[i] for i in range(m))
            if pred < -retention_max_drop:
                alpha = max(0.0, min(1.0, retention_max_drop / (-pred)))
                w = [float(w_curr[i]) + alpha * dw_chk[i] for i in range(m)]

    dw_final = [w[i] - float(w_curr[i]) for i in range(m)]
    pred_gain = sum(g[i] * dw_final[i] for i in range(m))
    pred_obs = [sum(float(j_hat[j][i]) * dw_final[i] for i in range(m)) for j in range(n_obs)]
    return {
        "w_next": [round(x, 6) for x in w],
        "delta_w": [round(x, 6) for x in dw_final],
        "predicted_utility_gain": round(pred_gain, 6),
        "predicted_observable_deltas": [round(x, 6) for x in pred_obs],
        "sum_w_next": round(sum(w), 8),
        "retention_violations": [
            r for r in ret_rows if pred_obs[r] < -retention_max_drop - 1e-6
        ],
    }


def _ranks(xs: Sequence[float]) -> list[float]:
    n = len(xs)
    order = sorted(range(n), key=lambda i: xs[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_transfer(j_a: Sequence[Sequence[float]], j_b: Sequence[Sequence[float]]) -> float:
    """Compute Spearman rank correlation rho_{a,b} across flattened susceptibility matrices."""
    fa = [float(x) for row in j_a for x in row]
    fb = [float(x) for row in j_b for x in row]
    if len(fa) != len(fb) or len(fa) < 2:
        raise ValueError("Matrices must have identical size >= 2")
    ra = _ranks(fa)
    rb = _ranks(fb)
    ma = sum(ra) / len(ra)
    mb = sum(rb) / len(rb)
    num = sum((a - ma) * (b - mb) for a, b in zip(ra, rb))
    da = math.sqrt(sum((a - ma) ** 2 for a in ra))
    db = math.sqrt(sum((b - mb) ** 2 for b in rb))
    if da == 0.0 or db == 0.0:
        return 0.0
    return round(num / (da * db), 6)
