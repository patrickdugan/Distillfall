"""Bounded-memory, CPU-only block-separable RCO selectors for DF-OMEGA-01.

Adapts `MoralityLabAI/DataGoblin` `src/datagoblin/datasets/rco_selector.py`
(@ ff20dd46db94e8530cdae898fc81082781563e0e; Helcig & Alistarh 2026,
arXiv:2605.00649, IST-DASLab/RCO @ 9a1e09c0) to 10k+ candidate pools with O(Nd)
memory instead of O(N^2):
  - Product logit manifold M_R x M_T (replay block x task block)
  - Closed-form normal dC/dalpha_i = c_i * p_i * (1 - p_i), orthogonal tangent projection,
    monotonic bisection retraction, Gumbel-STE, block-aware rounding, and
    feasibility-preserving 1-opt/swap polish (zero penalty weights for budget/replay).
  - O(N) exact group sums for stratum quotas and within-class multiplicity coupling.
  - O(Nd) hashed TF-IDF projection (d=128) for pairwise rewrite similarity.

Compares 4 matched objectives over the identical verified train-only pool,
matched supervised-token budget B, matched replay quota B_R, and source strata:
  1. `uniform`              : stratified uniform verified selection baseline.
  2. `primitive_only_rco`   : RCO using coarse single-primitive strata & surface similarity
                              (ignores semantic class composition & multiplicity).
  3. `raw_prefix_mass_rco`  : RCO using unnormalized cumulative prefix mass M_raw(c)
                              (vulnerable to clone/rewrite multiplicity inflation!).
  4. `mean_mass_impl_rco`   : Multiplicity-invariant RCO counting distinct semantic classes
                              once via mean-mass-per-implementation M_bar(c), with strict
                              within-class diminishing returns that retain diverse rewrites
                              only after maximizing distinct class coverage.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .omega_cert import (
    RIGOR_EMPIRICAL_PROXY,
    class_log2_masses,
    continuation_shift_radius_estimate,
    log2sumexp,
    softmax_from_neg_bits,
    tv_distance,
)

RCO_REFERENCE_COMMIT = "ff20dd46db94e8530cdae898fc81082781563e0e"
IST_RCO_COMMIT = "9a1e09c07d468109cbe60a1b87d5036034a79d10"
OBJECTIVE_NAMES: tuple[str, ...] = (
    "uniform",
    "primitive_only_rco",
    "raw_prefix_mass_rco",
    "mean_mass_impl_rco",
)

_TOK_RE = re.compile(r"[a-z0-9_]+")
FloatArray = NDArray[np.float64]
Int8Array = NDArray[np.int8]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class OmegaCandidate:
    """Compact metadata for one verified, train-only candidate example."""

    item_id: str
    root_id: str
    class_id: str
    coarse_primitive: str
    rewrite_sig: str
    stratum: str
    source_id: str
    rtr_lane: str
    is_replay: bool
    cost_sup_tokens: int
    prompt_tokens: int
    bit_length_pf: int
    verified: bool
    split: str
    is_hold_or_eval: bool
    text_snippet: str
    base_value: float = 1.0


@dataclass(frozen=True)
class SelectorConfig:
    """Shared hyperparameters for bounded-memory DF-OMEGA-01 RCO selection."""

    embed_dim: int = 128
    budget_tol_frac: float = 0.01
    replay_tol_frac: float = 0.02
    min_per_stratum: int = 1
    steps: int = 140
    restarts: int = 3
    lr: float = 0.14
    tau_init: float = 1.4
    tau_final: float = 0.25
    alpha_score: float = 2.4
    beta_surface: float = 0.45
    gamma_class_dup: float = 1.65
    mu_stratum: float = 0.35
    mass_temp_bits: float | None = None
    seed: int = 20261228
    max_polish_iters: int = 40
    polish_sample_k: int = 96


def _sigmoid(x: FloatArray) -> FloatArray:
    xc = np.clip(x, -40.0, 40.0)
    out: FloatArray = 1.0 / (1.0 + np.exp(-xc))
    return out


def budget_normal(alpha: FloatArray, costs: FloatArray) -> FloatArray:
    p = _sigmoid(alpha)
    out: FloatArray = costs * p * (1.0 - p)
    return out


def project_tangent(vec: FloatArray, normal: FloatArray) -> FloatArray:
    nsq = float(np.dot(normal, normal))
    if nsq <= 1e-24:
        return vec.copy()
    coeff = float(np.dot(vec, normal)) / (nsq + 1e-18)
    out: FloatArray = vec - coeff * normal
    return out


def retract_block(alpha: FloatArray, costs: FloatArray, target: float, max_iter: int = 60) -> tuple[FloatArray, float]:
    """Monotonic bisection retraction hitting sum(c * sigmoid(alpha + t*c)) = target."""
    if len(alpha) == 0:
        return alpha.copy(), 0.0
    if target <= 0.0:
        lo_a = np.full_like(alpha, -40.0)
        return lo_a, float(np.dot(costs, _sigmoid(lo_a)))
    max_possible = float(np.sum(costs))
    if target >= max_possible:
        hi_a = np.full_like(alpha, 40.0)
        return hi_a, float(np.dot(costs, _sigmoid(hi_a)))

    # Normalize scale inside exponent via cost mean so large token counts stay well-conditioned
    c_scale = max(1.0, float(np.mean(costs)))
    cs = costs / c_scale

    def _cost_at(t: float) -> float:
        return float(np.dot(costs, _sigmoid(alpha + t * cs)))

    lo, hi = -2.0, 2.0
    for _ in range(45):
        if _cost_at(lo) <= target <= _cost_at(hi):
            break
        if _cost_at(hi) < target:
            hi *= 2.0
        if _cost_at(lo) > target:
            lo *= 2.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        cm = _cost_at(mid)
        if abs(cm - target) <= max(0.5, 1e-4 * target):
            lo = hi = mid
            break
        if cm > target:
            hi = mid
        else:
            lo = mid
    t_star = 0.5 * (lo + hi)
    a_new: FloatArray = alpha + t_star * cs
    return a_new, _cost_at(t_star)


def assert_admitted_pool(pool: Sequence[OmegaCandidate]) -> None:
    """Fail-closed admission check: train-only, verified, zero HOLD/EVAL_ONLY rows."""
    for it in pool:
        if it.split not in ("train", "procedural"):
            raise ValueError(f"Non-train split blocked: {it.item_id} split={it.split!r}")
        if not it.verified:
            raise ValueError(f"Unverified row blocked: {it.item_id}")
        if it.is_hold_or_eval:
            raise ValueError(f"HOLD/EVAL_ONLY row blocked: {it.item_id}")
        if it.cost_sup_tokens <= 0:
            raise ValueError(f"Non-positive supervised token cost: {it.item_id} ({it.cost_sup_tokens})")


def build_lowrank_embeddings(pool: Sequence[OmegaCandidate], dim: int = 128) -> FloatArray:
    """Build L2-normalized signed-hashing TF embedding matrix Z of shape (N, dim), O(Nd) RAM."""
    n = len(pool)
    if n == 0:
        return np.zeros((0, dim), dtype=np.float64)
    z = np.zeros((n, dim), dtype=np.float64)
    df = np.zeros(dim, dtype=np.float64)
    tfs: list[Counter[int]] = []
    for it in pool:
        tf: Counter[int] = Counter()
        toks = _TOK_RE.findall((it.text_snippet or "").lower())
        for tok in toks[:256]:
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            hv = int.from_bytes(h, "little")
            col = hv % dim
            sign = 1.0 if ((hv >> 63) & 1) == 0 else -1.0
            tf[col] += sign
        tfs.append(tf)
        for col in tf:
            df[col] += 1.0
    idf = np.log((1.0 + n) / (1.0 + df)) + 1.0
    for i, tf in enumerate(tfs):
        for col, s_cnt in tf.items():
            if s_cnt != 0.0:
                z[i, col] = math.copysign(1.0 + math.log(abs(s_cnt)), s_cnt) * idf[col]
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    z = np.divide(z, np.maximum(norms, 1e-12))
    return z


def compute_mass_tables(pool: Sequence[OmegaCandidate], *, temp_bits: float | None = None) -> dict[str, Any]:
    """Compute per-class raw prefix mass vs mean-mass-per-implementation in log2 space."""
    class_bits: dict[str, list[int]] = defaultdict(list)
    for it in pool:
        class_bits[it.class_id].append(int(it.bit_length_pf))
    raw_l2, mean_l2 = class_log2_masses(class_bits)
    all_min = min(it.bit_length_pf for it in pool)
    med = float(np.median(list(raw_l2.values())))
    mad = float(np.median([abs(v - med) for v in raw_l2.values()]))
    t_bits = float(temp_bits) if temp_bits is not None else max(64.0, mad)

    # Multiplicity-invariant target class distribution P* induced by mean-mass-per-implementation
    # (temperature-smoothed so classes stay non-degenerate across long NL descriptions)
    p_star_mean = softmax_from_neg_bits({c: v / t_bits for c, v in mean_l2.items()})
    p_raw_class = softmax_from_neg_bits({c: v / t_bits for c, v in raw_l2.items()})
    p_unif_class = {c: 1.0 / len(class_bits) for c in class_bits}

    # Exact (un-smoothed) shifted relative mass ratios in [0, 1] for multiplicity diagnostics
    max_raw = max(raw_l2.values())
    max_mean = max(mean_l2.values())
    raw_rel = {c: math.pow(2.0, (v - max_raw) / t_bits) for c, v in raw_l2.items()}
    mean_rel = {c: math.pow(2.0, (v - max_mean) / t_bits) for c, v in mean_l2.items()}

    # Per-class multiplicity m_c
    mult = {c: len(ls) for c, ls in class_bits.items()}
    return {
        "class_bits": dict(class_bits),
        "raw_log2": raw_l2,
        "mean_log2": mean_l2,
        "raw_rel": raw_rel,
        "mean_rel": mean_rel,
        "multiplicity": mult,
        "p_star_mean": p_star_mean,
        "p_raw_class": p_raw_class,
        "p_unif_class": p_unif_class,
        "min_bits": all_min,
        "temp_bits": t_bits,
        "n_classes": len(class_bits),
    }


def _build_index_maps(pool: Sequence[OmegaCandidate]) -> dict[str, Any]:
    strata = sorted({it.stratum for it in pool})
    s2i = {s: i for i, s in enumerate(strata)}
    s_idx = np.asarray([s2i[it.stratum] for it in pool], dtype=np.int32)

    classes = sorted({it.class_id for it in pool})
    c2i = {c: i for i, c in enumerate(classes)}
    c_idx = np.asarray([c2i[it.class_id] for it in pool], dtype=np.int32)

    coarse = sorted({it.coarse_primitive for it in pool})
    k2i = {k: i for i, k in enumerate(coarse)}
    k_idx = np.asarray([k2i[it.coarse_primitive] for it in pool], dtype=np.int32)

    return {
        "strata": strata,
        "s_idx": s_idx,
        "classes": classes,
        "c_idx": c_idx,
        "coarse": coarse,
        "k_idx": k_idx,
    }


class StructuredObjective:
    """Exact O(Nd) energy & gradient evaluator matching DataGoblin RCO quadratic form.

    Minimizes:
      E(p) = lin^T p
           + beta_surface * ( ||Z^T p||^2 - sum_i ||z_i||^2 p_i^2 )
           + gamma_dup    * sum_g ( (sum_{i in g} p_i)^2 - sum_{i in g} p_i^2 )
           + mu_stratum   * sum_s ( sum_{i in s} p_i - q_s )^2
    Note:
      - `uniform`: evaluates pure stratum-balance + base_value (zero class/mass bias).
      - `primitive_only_rco`: coarse single-primitive strata only (gamma_dup=0).
      - `raw_prefix_mass_rco`: raw unnormalized prefix mass M_raw(c) WITHOUT multiplicity
        deduplication (gamma_dup=0, linear score grows with clone count m_c!).
      - `mean_mass_impl_rco`: multiplicity-invariant mean-mass-per-implementation M_bar(c)
        WITH class-level diminishing-returns coupling gamma_dup > 0 so distinct semantic
        classes are counted once and clones inside a class pay a strong redundancy cost!
    """

    def __init__(
        self,
        pool: Sequence[OmegaCandidate],
        obj_name: str,
        *,
        z: FloatArray,
        masses: dict[str, Any],
        maps: dict[str, Any],
        target_tokens: int,
        target_replay_tokens: int,
        cfg: SelectorConfig,
    ) -> None:
        if obj_name not in OBJECTIVE_NAMES:
            raise ValueError(f"Unknown objective: {obj_name}")
        self.obj_name = obj_name
        self.n = len(pool)
        self.z = z
        self.z_diag = np.sum(z * z, axis=1)
        self.s_idx = maps["s_idx"]
        self.n_strata = len(maps["strata"])
        self.c_idx = maps["c_idx"]
        self.n_classes = len(maps["classes"])
        self.cfg = cfg

        costs = np.asarray([float(it.cost_sup_tokens) for it in pool], dtype=np.float64)
        is_rep = np.asarray([it.is_replay for it in pool], dtype=bool)

        # Compute matched per-stratum count targets proportional to available block fraction
        rep_tot = float(np.sum(costs[is_rep]))
        tsk_tot = float(np.sum(costs[~is_rep]))
        f_rep = min(1.0, max(0.0, target_replay_tokens / max(1.0, rep_tot))) if rep_tot > 0 else 0.0
        f_tsk = min(1.0, max(0.0, (target_tokens - target_replay_tokens) / max(1.0, tsk_tot)))
        s_rep_flag = np.zeros(self.n_strata, dtype=bool)
        s_cnt = np.bincount(self.s_idx, minlength=self.n_strata).astype(np.float64)
        for i, it in enumerate(pool):
            if it.is_replay:
                s_rep_flag[self.s_idx[i]] = True
        self.q_stratum = np.asarray(
            [
                max(float(cfg.min_per_stratum), round(s_cnt[si] * (f_rep if s_rep_flag[si] else f_tsk)))
                for si in range(self.n_strata)
            ],
            dtype=np.float64,
        )

        # Item-level linear reward (we minimize -reward)
        # Scale strictly by cost^0 (or gentle cost normalization) so short items don't trivially hijack
        c_counts = Counter(it.class_id for it in pool)
        k_counts = Counter(it.coarse_primitive for it in pool)
        mean_rel = masses["mean_rel"]

        rewards = np.zeros(self.n, dtype=np.float64)
        self.beta_surf = cfg.beta_surface
        self.gamma_dup = 0.0
        self.mu_s = cfg.mu_stratum

        if obj_name == "uniform":
            self.beta_surf = 0.0
            self.gamma_dup = 0.0
            self.mu_s = max(cfg.mu_stratum, 0.5)
            for i, it in enumerate(pool):
                rewards[i] = it.base_value
        elif obj_name == "primitive_only_rco":
            # Ignores composite semantic classes; balances coarse primitives only
            self.beta_surf = cfg.beta_surface
            self.gamma_dup = 0.0
            self.mu_s = cfg.mu_stratum
            for i, it in enumerate(pool):
                coarse_rarity = 1.0 - (k_counts[it.coarse_primitive] / max(1.0, float(self.n)))
                rewards[i] = it.base_value + 0.6 * coarse_rarity
        elif obj_name == "raw_prefix_mass_rco":
            # Deliberately counts unnormalized raw class prefix mass M_raw(c) = m_c * M_bar(c)
            # (strictly vulnerable to clone/rewrite multiplicity inflation: +log2(m_c) per clone!)
            self.beta_surf = 0.25 * cfg.beta_surface
            self.gamma_dup = 0.0
            self.mu_s = cfg.mu_stratum
            raw_l2 = masses["raw_log2"]
            mean_l2 = masses["mean_log2"]
            ref_mean = float(np.median(list(mean_l2.values())))
            # Scale raw mass difference cleanly in log2 units so cloning 4x yields +2.0 boost!
            for i, it in enumerate(pool):
                cid = it.class_id
                # raw_log2(c) = mean_log2(c) + log2(m_c); normalize base class offset by ref_mean
                raw_score = 1.0 + 0.35 * ((raw_l2[cid] - ref_mean) / max(1.0, masses["temp_bits"])) + 0.75 * math.log2(float(max(1, c_counts[cid])))
                rewards[i] = 0.15 * it.base_value + max(0.0, min(6.0, raw_score))
        elif obj_name == "mean_mass_impl_rco":
            # Strictly multiplicity-invariant: each distinct class c scores by M_bar(c) ONCE!
            # Zero m_c dependence in linear reward; exact class-dup quadratic term gamma_dup
            # ensures picking a 2nd copy of an already-covered class pays strict penalty until
            # distinct classes are exhausted, then prefers low-similarity rewrites via beta_surf.
            self.beta_surf = cfg.beta_surface
            self.gamma_dup = max(cfg.gamma_class_dup, cfg.alpha_score * 1.15)
            self.mu_s = cfg.mu_stratum
            for i, it in enumerate(pool):
                rewards[i] = 0.35 * it.base_value + 1.50 * mean_rel[it.class_id]

        self.lin = -cfg.alpha_score * rewards

    def energy_and_grad(self, p: FloatArray) -> tuple[float, FloatArray]:
        pf = p.astype(np.float64, copy=False)
        e = float(np.dot(self.lin, pf))
        g = self.lin.copy()

        if self.beta_surf > 0.0:
            ztp = self.z.T @ pf
            e += self.beta_surf * (float(np.dot(ztp, ztp)) - float(np.dot(self.z_diag, pf * pf)))
            g += 2.0 * self.beta_surf * (self.z @ ztp - self.z_diag * pf)

        if self.gamma_dup > 0.0:
            gc = np.bincount(self.c_idx, weights=pf, minlength=self.n_classes)
            e += self.gamma_dup * (float(np.dot(gc, gc)) - float(np.dot(pf, pf)))
            g += 2.0 * self.gamma_dup * (gc[self.c_idx] - pf)

        if self.mu_s > 0.0:
            gs = np.bincount(self.s_idx, weights=pf, minlength=self.n_strata)
            diff = gs - self.q_stratum
            e += self.mu_s * float(np.dot(diff, diff))
            g += 2.0 * self.mu_s * diff[self.s_idx]

        return e, g

    def swap_delta(
        self,
        i_rm: int,
        j_add: int,
        *,
        ztp: FloatArray,
        gc: FloatArray,
        gs: FloatArray,
    ) -> float:
        """Exact O(d) energy change E(x - e_i + e_j) - E(x) without scanning all N rows."""
        de = float(self.lin[j_add] - self.lin[i_rm])
        if self.beta_surf > 0.0:
            dz = self.z[j_add] - self.z[i_rm]
            d_n2 = 2.0 * float(np.dot(ztp, dz)) + float(np.dot(dz, dz))
            d_dg = float(self.z_diag[j_add] - self.z_diag[i_rm])
            de += self.beta_surf * (d_n2 - d_dg)
        if self.gamma_dup > 0.0:
            ci = int(self.c_idx[i_rm])
            cj = int(self.c_idx[j_add])
            if ci != cj:
                de += self.gamma_dup * (2.0 * (float(gc[cj]) - float(gc[ci]) + 1.0))
        if self.mu_s > 0.0:
            si = int(self.s_idx[i_rm])
            sj = int(self.s_idx[j_add])
            if si != sj:
                di = float(gs[si] - self.q_stratum[si])
                dj = float(gs[sj] - self.q_stratum[sj])
                de += self.mu_s * (2.0 * (dj - di + 1.0))
        return de

    def energy(self, p: FloatArray | Int8Array) -> float:
        pf = p.astype(np.float64, copy=False)
        e = float(np.dot(self.lin, pf))
        if self.beta_surf > 0.0:
            ztp = self.z.T @ pf
            e += self.beta_surf * (float(np.dot(ztp, ztp)) - float(np.dot(self.z_diag, pf * pf)))
        if self.gamma_dup > 0.0:
            gc = np.bincount(self.c_idx, weights=pf, minlength=self.n_classes)
            e += self.gamma_dup * (float(np.dot(gc, gc)) - float(np.dot(pf, pf)))
        if self.mu_s > 0.0:
            gs = np.bincount(self.s_idx, weights=pf, minlength=self.n_strata)
            diff = gs - self.q_stratum
            e += self.mu_s * float(np.dot(diff, diff))
        return e


def _round_block_priority(
    block_idxs: NDArray[np.int64],
    p_scores: FloatArray,
    costs: NDArray[np.int64],
    strata: Sequence[str],
    lo_tok: int,
    hi_tok: int,
    target_tok: int,
    min_per_stratum: int,
    *,
    class_ids: Sequence[str] | None = None,
    prefer_distinct_class: bool = False,
) -> tuple[list[int], int]:
    """Deterministic hard-stratum-pinned, token-feasible rounding from manifold probabilities."""
    if len(block_idxs) == 0 or hi_tok <= 0:
        return [], 0
    pinned: set[int] = set()
    by_s: dict[str, list[int]] = defaultdict(list)
    for i in block_idxs:
        by_s[strata[int(i)]].append(int(i))
    for _, lst in sorted(by_s.items()):
        ranked = sorted(lst, key=lambda i: (-float(p_scores[i]), int(costs[i]), i))
        for pi in ranked[:min_per_stratum]:
            pinned.add(pi)

    chosen = sorted(pinned)
    chosen_set = set(chosen)
    tot = sum(int(costs[i]) for i in chosen)
    covered_classes: set[str] = set()
    if prefer_distinct_class and class_ids is not None:
        covered_classes = {class_ids[i] for i in chosen}

    remaining = [int(i) for i in block_idxs if int(i) not in chosen_set]
    # Primary pass: if prefer_distinct_class, prioritize first-copy of uncovered classes
    # ranked by p_scores (matches multiplicity-invariant rounding!)
    if prefer_distinct_class and class_ids is not None:
        remaining.sort(key=lambda i: (-float(p_scores[i]), int(costs[i]), i))
        pass1: list[int] = []
        pass2: list[int] = []
        for i in remaining:
            cid = class_ids[i]
            if cid not in covered_classes:
                covered_classes.add(cid)
                pass1.append(i)
            else:
                pass2.append(i)
        ordered = pass1 + pass2
    else:
        ordered = sorted(remaining, key=lambda i: (-float(p_scores[i]), int(costs[i]), i))

    for i in ordered:
        c = int(costs[i])
        if tot + c <= hi_tok:
            chosen.append(i)
            chosen_set.add(i)
            tot += c
            if tot >= target_tok and tot >= lo_tok:
                break
    # Top up greedily if slightly below lo_tok using smallest fitting leftovers
    if tot < lo_tok:
        leftovers = sorted(
            (i for i in ordered if i not in chosen_set),
            key=lambda i: (int(costs[i]), -float(p_scores[i]), i),
        )
        for i in leftovers:
            c = int(costs[i])
            if tot + c <= hi_tok:
                chosen.append(i)
                chosen_set.add(i)
                tot += c
                if tot >= lo_tok:
                    break
    return sorted(chosen), len(pinned)


def _polish_block_swaps(
    x_init: Int8Array,
    obj: StructuredObjective,
    block_masks: Sequence[BoolArray],
    costs: NDArray[np.int64],
    s_idx: NDArray[np.int32],
    *,
    lo_tot: int,
    hi_tot: int,
    replay_mask: BoolArray | None,
    lo_rep: int,
    hi_rep: int,
    cfg: SelectorConfig,
    seed: int,
) -> tuple[Int8Array, float, int]:
    """Bounded O(k^2 * d) feasibility-preserving 1-opt swap polish via exact O(d) delta."""
    x = x_init.copy().astype(np.int8)
    rng = random.Random(seed)
    xf = x.astype(np.float64)
    ztp = obj.z.T @ xf
    gc = np.bincount(obj.c_idx, weights=xf, minlength=obj.n_classes).astype(np.float64)
    gs = np.bincount(obj.s_idx, weights=xf, minlength=obj.n_strata).astype(np.float64)
    cur_e = obj.energy(x)
    moves = 0
    has_rep = replay_mask is not None and bool(np.any(replay_mask)) and hi_rep > 0

    for _ in range(cfg.max_polish_iters):
        # Compute gradient strictly from maintained aggregates (O(Nd), zero matmul transpose)
        g = obj.lin.copy()
        if obj.beta_surf > 0.0:
            g += 2.0 * obj.beta_surf * (obj.z @ ztp - obj.z_diag * xf)
        if obj.gamma_dup > 0.0:
            g += 2.0 * obj.gamma_dup * (gc[obj.c_idx] - xf)
        if obj.mu_s > 0.0:
            g += 2.0 * obj.mu_s * (gs - obj.q_stratum)[obj.s_idx]

        tot_cost = int(np.sum(costs[x == 1]))
        rep_cost = int(np.sum(costs[(x == 1) & replay_mask])) if (has_rep and replay_mask is not None) else 0

        best_pair: tuple[int, int] | None = None
        best_de = -1e-8

        for b_mask in block_masks:
            is_rep_blk = has_rep and replay_mask is not None and bool(np.all(replay_mask[b_mask]))
            ones = [int(i) for i in np.where((x == 1) & b_mask)[0] if gs[s_idx[i]] > cfg.min_per_stratum]
            zeros = [int(j) for j in np.where((x == 0) & b_mask)[0]]
            if not ones or not zeros:
                continue
            ones_top = sorted(ones, key=lambda i: -float(g[i]))[:32]
            zeros_top = sorted(zeros, key=lambda j: float(g[j]))[:32]
            for i in ones_top:
                ci = int(costs[i])
                gi = float(g[i])
                for j in zeros_top:
                    if float(g[j]) - gi >= -1e-6:
                        break  # zeros_top is ascending in g[j]!
                    cj = int(costs[j])
                    nt = tot_cost - ci + cj
                    if not (lo_tot <= nt <= hi_tot):
                        continue
                    if is_rep_blk:
                        nr = rep_cost - ci + cj
                        if not (lo_rep <= nr <= hi_rep):
                            continue
                    de = obj.swap_delta(i, j, ztp=ztp, gc=gc, gs=gs)
                    if de < best_de:
                        best_de = de
                        best_pair = (i, j)
            if ones and zeros:
                for _p in range(8):
                    i = rng.choice(ones)
                    j = rng.choice(zeros)
                    nt = tot_cost - int(costs[i]) + int(costs[j])
                    if not (lo_tot <= nt <= hi_tot):
                        continue
                    if is_rep_blk:
                        nr = rep_cost - int(costs[i]) + int(costs[j])
                        if not (lo_rep <= nr <= hi_rep):
                            continue
                    de = obj.swap_delta(i, j, ztp=ztp, gc=gc, gs=gs)
                    if de < best_de:
                        best_de = de
                        best_pair = (i, j)

        if best_pair is None:
            break
        i_rm, j_add = best_pair
        x[i_rm] = 0
        x[j_add] = 1
        xf[i_rm] = 0.0
        xf[j_add] = 1.0
        ztp = ztp - obj.z[i_rm] + obj.z[j_add]
        gc[obj.c_idx[i_rm]] -= 1.0
        gc[obj.c_idx[j_add]] += 1.0
        gs[obj.s_idx[i_rm]] -= 1.0
        gs[obj.s_idx[j_add]] += 1.0
        cur_e += best_de
        moves += 1

    return x, obj.energy(x), moves


def run_selector(
    pool: Sequence[OmegaCandidate],
    obj_name: str,
    *,
    target_tokens: int,
    target_replay_tokens: int,
    z: FloatArray | None = None,
    masses: dict[str, Any] | None = None,
    maps: dict[str, Any] | None = None,
    cfg: SelectorConfig = SelectorConfig(),
) -> dict[str, Any]:
    """Run one matched selector (`uniform` or one of the 3 RCO objectives)."""
    assert_admitted_pool(pool)
    t0 = time.perf_counter()
    n = len(pool)
    z_mat = build_lowrank_embeddings(pool, dim=cfg.embed_dim) if z is None else z
    m_tab = compute_mass_tables(pool, temp_bits=cfg.mass_temp_bits) if masses is None else masses
    idx_maps = _build_index_maps(pool) if maps is None else maps

    costs_f = np.asarray([float(it.cost_sup_tokens) for it in pool], dtype=np.float64)
    costs_i = np.asarray([int(it.cost_sup_tokens) for it in pool], dtype=np.int64)
    strata = [it.stratum for it in pool]
    class_ids = [it.class_id for it in pool]
    is_rep = np.asarray([it.is_replay for it in pool], dtype=bool)
    lo_tot = math.ceil(target_tokens * (1.0 - cfg.budget_tol_frac))
    hi_tot = math.floor(target_tokens * (1.0 + cfg.budget_tol_frac))
    lo_rep = math.ceil(target_replay_tokens * (1.0 - cfg.replay_tol_frac)) if target_replay_tokens > 0 else 0
    hi_rep = math.floor(target_replay_tokens * (1.0 + cfg.replay_tol_frac)) if target_replay_tokens > 0 else 0

    obj = StructuredObjective(
        pool,
        obj_name,
        z=z_mat,
        masses=m_tab,
        maps=idx_maps,
        target_tokens=target_tokens,
        target_replay_tokens=target_replay_tokens,
        cfg=cfg,
    )

    if obj_name == "uniform":
        # Stratified round-robin uniform baseline matching (B_total, B_replay)
        rng = random.Random(cfg.seed)
        rep_by_s: dict[str, list[int]] = defaultdict(list)
        tsk_by_s: dict[str, list[int]] = defaultdict(list)
        for i, it in enumerate(pool):
            (rep_by_s if it.is_replay else tsk_by_s)[it.stratum].append(i)
        for bucket in (rep_by_s, tsk_by_s):
            for lst in bucket.values():
                rng.shuffle(lst)

        def _rr_fill(by_s: dict[str, list[int]], tgt: int, hi: int, lo: int) -> list[int]:
            if not by_s or hi <= 0:
                return []
            keys = sorted(by_s.keys())
            ptrs = {k: 0 for k in keys}
            chosen: list[int] = []
            tot = 0
            # Pin 1 per stratum first
            for k in keys:
                if ptrs[k] < len(by_s[k]):
                    idx = by_s[k][ptrs[k]]
                    ptrs[k] += 1
                    chosen.append(idx)
                    tot += int(costs_i[idx])
            progressed = True
            while progressed and tot < tgt:
                progressed = False
                for k in keys:
                    if ptrs[k] < len(by_s[k]):
                        idx = by_s[k][ptrs[k]]
                        c = int(costs_i[idx])
                        ptrs[k] += 1
                        if tot + c <= hi:
                            chosen.append(idx)
                            tot += c
                            progressed = True
                            if tot >= tgt:
                                break
            if tot < lo:
                rem = sorted(
                    (idx for k in keys for idx in by_s[k][ptrs[k] :]),
                    key=lambda idx: int(costs_i[idx]),
                )
                for idx in rem:
                    c = int(costs_i[idx])
                    if tot + c <= hi:
                        chosen.append(idx)
                        tot += c
                        if tot >= lo:
                            break
            return chosen

        rep_sel = _rr_fill(rep_by_s, target_replay_tokens, hi_rep, lo_rep)
        rep_used = sum(int(costs_i[i]) for i in rep_sel)
        tsk_sel = _rr_fill(
            tsk_by_s,
            max(0, target_tokens - rep_used),
            max(0, hi_tot - rep_used),
            max(0, lo_tot - rep_used),
        )
        sel = sorted(rep_sel + tsk_sel)
        x_best = np.zeros(n, dtype=np.int8)
        for i in sel:
            x_best[i] = 1
        diag = {"method": "stratified_uniform_rr", "polish_moves": 0, "max_manifold_drift_tok": 0.0}
    else:
        # Block-separable RCO on M_R x M_T
        blocks: list[tuple[str, BoolArray, float, int, int]] = []
        if bool(np.any(is_rep)) and target_replay_tokens > 0:
            blocks.append(("replay", is_rep, float(target_replay_tokens), lo_rep, hi_rep))
            blocks.append(("task", ~is_rep, float(target_tokens - target_replay_tokens), 0, hi_tot))
        else:
            blocks.append(("all", np.ones(n, dtype=bool), float(target_tokens), lo_tot, hi_tot))

        best_e = float("inf")
        x_best = np.zeros(n, dtype=np.int8)
        diag = {}
        restart_energies: list[float] = []

        for r_idx in range(cfg.restarts):
            rng = np.random.default_rng(cfg.seed + r_idx * 997)
            alpha = rng.normal(0.0, 0.35, size=n).astype(np.float64)
            for _, mask, tgt, _, _ in blocks:
                idxs = np.where(mask)[0]
                alpha[idxs], _ = retract_block(alpha[idxs], costs_f[idxs], tgt)

            m_adam = np.zeros(n, dtype=np.float64)
            v_adam = np.zeros(n, dtype=np.float64)
            max_drift = 0.0

            for step in range(1, cfg.steps + 1):
                frac = (step - 1) / max(1, cfg.steps - 1)
                tau = cfg.tau_init * ((cfg.tau_final / cfg.tau_init) ** frac)
                p_soft = _sigmoid(alpha)
                if step <= int(0.8 * cfg.steps):
                    u = np.clip(rng.random(n), 1e-7, 1.0 - 1e-7)
                    logistic = np.log(u / (1.0 - u))
                    p_used = 0.5 * p_soft + 0.5 * _sigmoid((alpha + tau * logistic) / max(0.15, tau))
                else:
                    p_used = p_soft
                _, grad_p = obj.energy_and_grad(p_used)
                grad_a = grad_p * p_soft * (1.0 - p_soft)
                for _, mask, _, _, _ in blocks:
                    idxs = np.where(mask)[0]
                    nb = budget_normal(alpha[idxs], costs_f[idxs])
                    grad_a[idxs] = project_tangent(grad_a[idxs], nb)
                m_adam = 0.9 * m_adam + 0.1 * grad_a
                v_adam = 0.999 * v_adam + 0.001 * (grad_a**2)
                m_hat = m_adam / (1.0 - 0.9**step)
                v_hat = v_adam / (1.0 - 0.999**step)
                alpha = alpha - cfg.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                for _, mask, tgt, _, _ in blocks:
                    idxs = np.where(mask)[0]
                    a_b, achieved = retract_block(alpha[idxs], costs_f[idxs], tgt)
                    alpha[idxs] = a_b
                    max_drift = max(max_drift, abs(achieved - tgt))
                    nb_new = budget_normal(a_b, costs_f[idxs])
                    m_adam[idxs] = project_tangent(m_adam[idxs], nb_new)

            p_final = _sigmoid(alpha)
            chosen_all: list[int] = []
            used_tok = 0
            pinned_total = 0
            for b_pos, (_bname, mask, tgt, b_lo, b_hi) in enumerate(blocks):
                b_idx = np.where(mask)[0]
                if b_pos == len(blocks) - 1 and len(blocks) > 1:
                    r_tgt = max(0, target_tokens - used_tok)
                    r_lo = max(0, lo_tot - used_tok)
                    r_hi = max(r_lo, hi_tot - used_tok)
                    c_b, pin_b = _round_block_priority(
                        b_idx,
                        p_final,
                        costs_i,
                        strata,
                        r_lo,
                        r_hi,
                        r_tgt,
                        cfg.min_per_stratum,
                        class_ids=class_ids,
                        prefer_distinct_class=(obj_name == "mean_mass_impl_rco"),
                    )
                else:
                    c_b, pin_b = _round_block_priority(
                        b_idx,
                        p_final,
                        costs_i,
                        strata,
                        b_lo,
                        b_hi,
                        round(tgt),
                        cfg.min_per_stratum,
                        class_ids=class_ids,
                        prefer_distinct_class=(obj_name == "mean_mass_impl_rco"),
                    )
                chosen_all.extend(c_b)
                used_tok += sum(int(costs_i[i]) for i in c_b)
                pinned_total += pin_b

            x_round = np.zeros(n, dtype=np.int8)
            for i in chosen_all:
                x_round[i] = 1
            x_pol, e_pol, moves = _polish_block_swaps(
                x_round,
                obj,
                [b[1] for b in blocks],
                costs_i,
                idx_maps["s_idx"],
                lo_tot=lo_tot,
                hi_tot=hi_tot,
                replay_mask=(is_rep if (bool(np.any(is_rep)) and target_replay_tokens > 0) else None),
                lo_rep=lo_rep,
                hi_rep=hi_rep,
                cfg=cfg,
                seed=cfg.seed + r_idx * 131,
            )
            restart_energies.append(round(e_pol, 5))
            if e_pol < best_e:
                best_e = e_pol
                x_best = x_pol.copy()
                diag = {
                    "method": "rco_manifold_product_MR_x_MT",
                    "rco_reference_commit": RCO_REFERENCE_COMMIT,
                    "ist_rco_commit": IST_RCO_COMMIT,
                    "best_restart": r_idx,
                    "restart_energies": restart_energies,
                    "max_manifold_drift_tok": round(max_drift, 4),
                    "strata_pinned_in_round": pinned_total,
                    "polish_moves": moves,
                    "repair_edits": 0,
                }

    sel_idx = [int(i) for i in np.where(x_best == 1)[0]]
    return {
        "objective": obj_name,
        "selected_idx": sel_idx,
        "selected_item_ids": [pool[i].item_id for i in sel_idx],
        "runtime_s": round(time.perf_counter() - t0, 4),
        "diagnostics": diag,
    }


def evaluate_slate(
    pool: Sequence[OmegaCandidate],
    selected_idx: Sequence[int],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    z: FloatArray,
    masses: dict[str, Any],
    maps: dict[str, Any],
    cfg: SelectorConfig = SelectorConfig(),
) -> dict[str, Any]:
    """Cross-score one slate under ALL 4 objectives plus coverage, mass, and shift metrics."""
    n = len(pool)
    x = np.zeros(n, dtype=np.int8)
    for i in selected_idx:
        x[i] = 1
    sel = [pool[i] for i in selected_idx]
    tot_sup = sum(it.cost_sup_tokens for it in sel)
    tot_prompt = sum(it.prompt_tokens for it in sel)
    rep_sup = sum(it.cost_sup_tokens for it in sel if it.is_replay)

    # Distinct classes, roots, exact rewrite signatures
    pool_classes = {it.class_id for it in pool}
    pool_task_classes = {it.class_id for it in pool if not it.is_replay}
    sel_classes = {it.class_id for it in sel}
    sel_task_classes = {it.class_id for it in sel if not it.is_replay}
    sel_roots = {it.root_id for it in sel}
    sel_rewrites = {it.rewrite_sig for it in sel}
    sel_coarse = {it.coarse_primitive for it in sel}
    pool_coarse = {it.coarse_primitive for it in pool}
    sel_strata = Counter(it.stratum for it in sel)
    pool_strata = set(maps["strata"])
    missing_strata = sorted(pool_strata - set(sel_strata.keys()))

    # Token-weighted class distribution P_S (distinct-class-counted once via uniform/1-per-class
    # AND implementation-weighted class distribution to expose duplicate concentration!)
    c_sup_counts: Counter[str] = Counter()
    for it in sel:
        c_sup_counts[it.class_id] += it.cost_sup_tokens
    p_slate_tok = {c: v / max(1.0, float(tot_sup)) for c, v in c_sup_counts.items()}
    p_slate_once = {c: 1.0 / max(1, len(sel_classes)) for c in sel_classes}

    p_star = masses["p_star_mean"]
    p_raw = masses["p_raw_class"]

    # Unresolved mass = probability mass of uncovered semantic classes under P* (and P_raw)
    unresolved_mean_mass = max(0.0, 1.0 - sum(p_star.get(c, 0.0) for c in sel_classes))
    unresolved_raw_mass = max(0.0, 1.0 - sum(p_raw.get(c, 0.0) for c in sel_classes))

    # Centroids in low-rank hashed TF-IDF space (pool target class-balanced vs selected)
    # Build class-uniform target centroid so duplicates in pool don't bias P*
    c_groups: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(pool):
        c_groups[it.class_id].append(i)
    target_centroid = np.zeros(z.shape[1], dtype=np.float64)
    for cid, idxs in c_groups.items():
        w = p_star.get(cid, 0.0)
        if w > 0.0:
            target_centroid += w * np.mean(z[idxs], axis=0)
    slate_centroid = np.mean(z[list(selected_idx)], axis=0) if selected_idx else np.zeros(z.shape[1])

    clone_excess_frac = (len(sel) - len(sel_rewrites)) / max(1.0, float(len(sel)))
    shift_est = continuation_shift_radius_estimate(
        p_slate_tok,
        p_star,
        slate_centroid=slate_centroid,
        target_centroid=target_centroid,
        clone_excess_frac=clone_excess_frac,
    )

    # Cross-score under all 4 objectives
    cross_scores: dict[str, float] = {}
    for oname in OBJECTIVE_NAMES:
        obj = StructuredObjective(
            pool,
            oname,
            z=z,
            masses=masses,
            maps=maps,
            target_tokens=target_tokens,
            target_replay_tokens=target_replay_tokens,
            cfg=cfg,
        )
        cross_scores[oname] = round(obj.energy(x), 4)

    # Multiplicity-invariant mean-mass efficiency (sum over distinct covered classes once!)
    mean_l2_cov = log2sumexp([masses["mean_log2"][c] for c in sel_classes]) if sel_classes else float("-inf")
    raw_l2_all = log2sumexp([masses["raw_log2"][c] for c in sel_classes]) if sel_classes else float("-inf")

    # Source & stratum supervised-token shares
    src_sup = Counter()
    lane_sup = Counter()
    stratum_sup = Counter()
    for it in sel:
        src_sup[it.source_id] += it.cost_sup_tokens
        lane_sup[it.rtr_lane] += it.cost_sup_tokens
        stratum_sup[it.stratum] += it.cost_sup_tokens

    budget_err = abs(tot_sup - target_tokens) / max(1.0, float(target_tokens))
    rep_err = abs(rep_sup - target_replay_tokens) / max(1.0, float(target_replay_tokens)) if target_replay_tokens > 0 else 0.0
    zero_hold_eval = all(not it.is_hold_or_eval and it.verified and it.split in ("train", "procedural") for it in sel)

    return {
        "feasible": (
            zero_hold_eval
            and budget_err <= cfg.budget_tol_frac
            and rep_err <= cfg.replay_tol_frac
            and len(missing_strata) == 0
        ),
        "zero_hold_eval_leaks": zero_hold_eval,
        "n_selected": len(sel),
        "n_unique_rewrites": len(sel_rewrites),
        "n_exact_clone_rows_in_slate": len(sel) - len(sel_rewrites),
        "clone_excess_frac": round(clone_excess_frac, 6),
        "n_unique_roots": len(sel_roots),
        "n_distinct_classes": len(sel_classes),
        "n_pool_classes": len(pool_classes),
        "class_coverage_frac": round(len(sel_classes) / max(1, len(pool_classes)), 6),
        "task_class_coverage_frac": round(len(sel_task_classes) / max(1, len(pool_task_classes)), 6),
        "n_distinct_task_classes": len(sel_task_classes),
        "n_pool_task_classes": len(pool_task_classes),
        "coarse_primitive_coverage_frac": round(len(sel_coarse) / max(1, len(pool_coarse)), 6),
        "items_per_distinct_class": round(len(sel) / max(1, len(sel_classes)), 4),
        "supervised_tokens": tot_sup,
        "prompt_tokens": tot_prompt,
        "total_tokens": tot_sup + tot_prompt,
        "replay_supervised_tokens": rep_sup,
        "replay_share": round(rep_sup / max(1, tot_sup), 6),
        "budget_err_frac": round(budget_err, 6),
        "replay_err_frac": round(rep_err, 6),
        "missing_strata": missing_strata,
        "stratum_sup_tokens": dict(sorted(stratum_sup.items())),
        "source_sup_tokens": dict(sorted(src_sup.items())),
        "rtr_lane_sup_tokens": dict(sorted(lane_sup.items())),
        "unresolved_mean_mass_frac": round(unresolved_mean_mass, 6),
        "unresolved_raw_mass_frac": round(unresolved_raw_mass, 6),
        "covered_mean_mass_log2_once": round(mean_l2_cov, 4) if not math.isinf(mean_l2_cov) else None,
        "covered_raw_mass_log2": round(raw_l2_all, 4) if not math.isinf(raw_l2_all) else None,
        "tv_tok_vs_p_star": round(tv_distance(p_slate_tok, p_star), 6),
        "tv_once_vs_p_star": round(tv_distance(p_slate_once, p_star), 6),
        "continuation_shift_estimate": shift_est,
        "cross_objective_energies": cross_scores,
        "rigor_note": f"Omega mass and shift radius are {RIGOR_EMPIRICAL_PROXY} only.",
    }


def run_slate_duplicate_sensitivity(
    pool: Sequence[OmegaCandidate],
    *,
    target_tokens: int = 100_000,
    target_replay_tokens: int = 40_000,
    clone_factor: int = 4,
    n_target_classes: int = 3,
    cfg: SelectorConfig = SelectorConfig(steps=90, restarts=2, max_polish_iters=20),
) -> dict[str, Any]:
    """Causal clone-injection test: clone `n_target_classes` task classes by `clone_factor`x.

    Compares each objective's selected class distribution and duplicated-class token share
    before vs after exact cloning. `mean_mass_impl_rco` should exhibit dramatically lower
    duplicate sensitivity than `raw_prefix_mass_rco`!
    """
    # Select deterministic mid-sized task classes (must NOT be replay, must have >= 1 item)
    by_c: dict[str, list[OmegaCandidate]] = defaultdict(list)
    for it in pool:
        if not it.is_replay:
            by_c[it.class_id].append(it)
    c_sorted = sorted(by_c.keys(), key=lambda c: (sum(x.cost_sup_tokens for x in by_c[c]), c))
    pick_idxs = [min(len(c_sorted) - 1, round(q * (len(c_sorted) - 1))) for q in (0.3, 0.5, 0.7)]
    target_cids = sorted({c_sorted[i] for i in pick_idxs})[:n_target_classes]

    # Build cloned pool
    cloned_pool: list[OmegaCandidate] = list(pool)
    for cid in target_cids:
        reps = by_c[cid][:3]  # clone up to 3 reps per target class
        for k in range(1, clone_factor):
            for it in reps:
                cloned_pool.append(
                    OmegaCandidate(
                        item_id=f"{it.item_id}__dup{k}",
                        root_id=it.root_id,
                        class_id=it.class_id,
                        coarse_primitive=it.coarse_primitive,
                        rewrite_sig=it.rewrite_sig,
                        stratum=it.stratum,
                        source_id=it.source_id,
                        rtr_lane=it.rtr_lane,
                        is_replay=it.is_replay,
                        cost_sup_tokens=it.cost_sup_tokens,
                        prompt_tokens=it.prompt_tokens,
                        bit_length_pf=it.bit_length_pf,
                        verified=it.verified,
                        split=it.split,
                        is_hold_or_eval=it.is_hold_or_eval,
                        text_snippet=it.text_snippet,
                        base_value=it.base_value,
                    )
                )

    z_base = build_lowrank_embeddings(pool, dim=cfg.embed_dim)
    m_base = compute_mass_tables(pool, temp_bits=cfg.mass_temp_bits)
    mp_base = _build_index_maps(pool)

    z_dup = build_lowrank_embeddings(cloned_pool, dim=cfg.embed_dim)
    m_dup = compute_mass_tables(cloned_pool, temp_bits=m_base["temp_bits"])
    mp_dup = _build_index_maps(cloned_pool)

    def _dist(p_list: Sequence[OmegaCandidate], idxs: Sequence[int]) -> tuple[dict[str, float], float, int]:
        c_tok: Counter[str] = Counter()
        tot = 0
        dup_hits = 0
        for i in idxs:
            it = p_list[i]
            c_tok[it.class_id] += it.cost_sup_tokens
            tot += it.cost_sup_tokens
            if it.class_id in target_cids:
                dup_hits += 1
        d = {c: v / max(1.0, float(tot)) for c, v in c_tok.items()}
        tgt_share = sum(d.get(c, 0.0) for c in target_cids)
        return d, tgt_share, dup_hits

    out: dict[str, Any] = {
        "clone_factor": clone_factor,
        "target_classes": target_cids,
        "added_clone_rows": len(cloned_pool) - len(pool),
        "by_objective": {},
    }
    for oname in OBJECTIVE_NAMES:
        rb = run_selector(pool, oname, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, z=z_base, masses=m_base, maps=mp_base, cfg=cfg)
        rd = run_selector(cloned_pool, oname, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, z=z_dup, masses=m_dup, maps=mp_dup, cfg=cfg)
        db, sb, hb = _dist(pool, rb["selected_idx"])
        dd, sd, hd = _dist(cloned_pool, rd["selected_idx"])
        out["by_objective"][oname] = {
            "slate_class_tv_shift": round(tv_distance(db, dd), 6),
            "target_class_share_before": round(sb, 6),
            "target_class_share_after": round(sd, 6),
            "target_class_share_delta": round(sd - sb, 6),
            "target_class_items_before": hb,
            "target_class_items_after": hd,
        }
    return out
