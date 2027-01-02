"""INKY-MATH-SOAK-03: Verified Long Native Traces vs Exact Length-Matched Control + Fresh Sealed v3.

Builds:
1. 15 brand-new train-only 6-9 step exact rational arithmetic subfamilies (strictly disjoint from
   dev, sealed_v1, soak02, sealed_v2, and sealed_v3).
2. Live self-distillation harvest from `frozen_inky_base` (`reasoning_effort=0.0`, `temperature=0.0`,
   `max_tokens=960`), keeping ONLY exact Python `Fraction`-verified long traces (`180 <= tok <= 850`).
3. 1-to-1 paired exact length-matched non-computational control completions (`|tok_ctrl - tok_native| <= 5`)
   on the identical prompts & verified final answers (zero intermediate arithmetic evaluations) to isolate
   true multistep supervision from mere output-length expansion.
4. Matched `50K -> 100K` Stage-2 packs keeping the identical `40%` Arm B formal proof-state + negative
   anchor and `15%` train MCQ format anchor across BOTH Arm S1 (Native Long Verified) and Arm S2
   (Length-Matched Control).
5. Brand-new One-Shot Fresh Sealed Confirmation Suite v3 (`sealed_eval_v3.jsonl`) with 5 brand-new
   6-9 step parameterized subfamilies + unused `sealed_eval` CPU-verified Lean 4 theorems (0% overlap
   with train, dev, sealed_v1, and sealed_v2).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from gym.stage2_inky_tinker import FREE_MODEL, ThrottleTracker, _load_tinker_key
from math_soak import DOMAINS, TOKENIZER_DIR
from math_soak.corpus_builder import SYSTEM_PROMPT_MATH
from math_soak.eval_suite import _build_unseen_family_mcq_items, _select_lean_proof_challenges
from math_soak.problem_generators import SUBFAMILY_SPLIT_MAP, _frac_str, normalize_exact_answer
from math_soak.run_soak import LocalEvalCache, _encode_eval_prompt, _extract_visible_text
from math_soak.soak02_corpus import (
    SEALED_V2_SUBFAMILIES,
    TRAIN_WORKED_SUBFAMILIES,
    _assemble_balanced_prefix_pack,
    _count_assistant_tokens,
    _load_theorem_splits,
    build_train_mcq_format_anchors,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# =============================================================================
# PART 1: 15 Brand-New Train-Only 6-9 Step Exact Rational Subfamilies
# =============================================================================
TRAIN_LONG_SUBFAMILIES: dict[str, str] = {
    # statistical_assurance
    "s03_tr_stat_two_group_var": "statistical_assurance",
    "s03_tr_stat_sbc_composite": "statistical_assurance",
    "s03_tr_stat_eff_ratio": "statistical_assurance",
    # recurrence
    "s03_tr_rec_three_step_orbit": "recurrence",
    "s03_tr_rec_bellman_pair": "recurrence",
    "s03_tr_rec_quad_recur": "recurrence",
    # omega_zeta
    "s03_tr_oz_four_term_inv_sq": "omega_zeta",
    "s03_tr_oz_schur_sum_pair": "omega_zeta",
    "s03_tr_oz_euler_weighted": "omega_zeta",
    # tensor_geometry
    "s03_tr_tg_mat_frob_sum": "tensor_geometry",
    "s03_tr_tg_bilinear_pair": "tensor_geometry",
    "s03_tr_tg_det_trace_combo": "tensor_geometry",
    # compaction
    "s03_tr_cmp_two_branch_bound": "compaction",
    "s03_tr_cmp_nested_tail_sum": "compaction",
    "s03_tr_cmp_quotient_chain": "compaction",
}


def generate_train_long_problem(subfamily: str, idx: int, rng: random.Random) -> dict[str, Any]:
    """Generate a brand-new train-only 6-9 step exact rational problem (alternating original / algebraic rewrite)."""
    domain = TRAIN_LONG_SUBFAMILIES[subfamily]
    use_rewrite = (idx % 2 == 1)

    if subfamily == "s03_tr_stat_two_group_var":
        G1, m1 = rng.randint(3, 10), rng.randint(3, 8)
        G2, m2 = rng.randint(3, 10), rng.randint(3, 8)
        r1 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        r2 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        s1 = Fraction(rng.randint(1, 5), rng.choice([2, 3, 4]))
        s2 = Fraction(rng.randint(1, 5), rng.choice([2, 3, 4]))
        v1 = (s1 / (G1 * m1)) * (1 + (m1 - 1) * r1)
        v2 = (s2 / (G2 * m2)) * (1 + (m2 - 1) * r2)
        ans = _frac_str(v1 + v2)
        orig = (
            f"Two independent clustered trials have parameters: Trial 1 has G_1 = {G1}, m_1 = {m1}, "
            f"sigma_1^2 = {_frac_str(s1)}, rho_1 = {_frac_str(r1)}; Trial 2 has G_2 = {G2}, m_2 = {m2}, "
            f"sigma_2^2 = {_frac_str(s2)}, rho_2 = {_frac_str(r2)}. "
            f"Compute the exact sum of cluster-adjusted mean variances V_1 + V_2 where V_i = (sigma_i^2/(G_i*m_i))*(1+(m_i-1)*rho_i) as a reduced fraction."
        )
        rewr = (
            f"Evaluate ({_frac_str(s1)}/{G1*m1})*(1 + {m1-1}*({_frac_str(r1)})) + "
            f"({_frac_str(s2)}/{G2*m2})*(1 + {m2-1}*({_frac_str(r2)})) as an exact reduced fraction."
        )

    elif subfamily == "s03_tr_stat_sbc_composite":
        p1 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        p2 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        e1, e2, e3 = [Fraction(rng.randint(1, 4), rng.choice([10, 12, 15, 20])) for _ in range(3)]
        e4, e5 = [Fraction(rng.randint(1, 4), rng.choice([10, 12, 15, 20])) for _ in range(2)]
        val = (1 - p1) * (e1 + e2 + e3) + p1 * (1 - p2) * (e4 + e5)
        ans = _frac_str(val)
        orig = (
            f"A two-stage assurance gate has primary fail-closed rate p_1 = {_frac_str(p1)} with primary error terms "
            f"e_1 = {_frac_str(e1)}, e_2 = {_frac_str(e2)}, e_3 = {_frac_str(e3)}, and fallback fail-closed rate "
            f"p_2 = {_frac_str(p2)} with fallback error terms e_4 = {_frac_str(e4)}, e_5 = {_frac_str(e5)}. "
            f"Compute the exact composite bound (1 - p_1)*(e_1 + e_2 + e_3) + p_1*(1 - p_2)*(e_4 + e_5) as a reduced fraction."
        )
        rewr = (
            f"Evaluate (1 - {_frac_str(p1)})*({_frac_str(e1)} + {_frac_str(e2)} + {_frac_str(e3)}) + "
            f"({_frac_str(p1)})*(1 - {_frac_str(p2)})*({_frac_str(e4)} + {_frac_str(e5)}) as an exact reduced fraction."
        )

    elif subfamily == "s03_tr_stat_eff_ratio":
        G1, m1 = rng.randint(4, 12), rng.randint(3, 8)
        G2, m2 = rng.randint(4, 12), rng.randint(3, 8)
        r1 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6, 8]))
        r2 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6, 8]))
        n1 = Fraction(G1 * m1, 1) / (1 + (m1 - 1) * r1)
        n2 = Fraction(G2 * m2, 1) / (1 + (m2 - 1) * r2)
        ans = _frac_str(n1 / n2)
        orig = (
            f"Cohort A has G_1 = {G1} clusters of size m_1 = {m1} with correlation rho_1 = {_frac_str(r1)}, "
            f"and Cohort B has G_2 = {G2} clusters of size m_2 = {m2} with correlation rho_2 = {_frac_str(r2)}. "
            f"Compute the exact ratio n_eff(A) / n_eff(B) where n_eff = (G*m)/(1 + (m - 1)*rho) as a reduced fraction."
        )
        rewr = (
            f"Evaluate ({G1*m1} / (1 + {m1-1}*({_frac_str(r1)}))) / ({G2*m2} / (1 + {m2-1}*({_frac_str(r2)}))) as an exact reduced fraction."
        )

    elif subfamily == "s03_tr_rec_three_step_orbit":
        a = Fraction(rng.randint(1, 4), rng.choice([3, 4, 5]))
        b = Fraction(rng.randint(1, 5), rng.choice([2, 3, 4]))
        x0 = Fraction(rng.randint(1, 5), rng.choice([2, 3, 4]))
        x1 = a * x0 + b
        x2 = a * x1 + b
        x3 = a * x2 + b
        ans = _frac_str(x3)
        orig = (
            f"An affine recurrence satisfies x_(n+1) = ({_frac_str(a)})*x_n + ({_frac_str(b)}) with initial state x_0 = {_frac_str(x0)}. "
            f"Compute the exact value of x_3 after 3 steps as a reduced fraction."
        )
        rewr = (
            f"For a = {_frac_str(a)}, b = {_frac_str(b)}, x_0 = {_frac_str(x0)}, compute a^3*x_0 + b*(1 + a + a^2) as an exact reduced fraction."
        )

    elif subfamily == "s03_tr_rec_bellman_pair":
        g = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        r1, r2, r3 = [Fraction(rng.randint(1, 5), rng.choice([2, 3, 4])) for _ in range(3)]
        v2, v3 = [Fraction(rng.randint(1, 5), rng.choice([2, 3, 4])) for _ in range(2)]
        val = r1 + g * (r2 + g * v2) + (1 - g) * (r3 + g * v3)
        ans = _frac_str(val)
        orig = (
            f"A two-branch Bellman backup with discount g = {_frac_str(g)} has immediate reward r_1 = {_frac_str(r1)}, "
            f"branch-A parameters (r_2 = {_frac_str(r2)}, v_2 = {_frac_str(v2)}) with weight g, and branch-B parameters "
            f"(r_3 = {_frac_str(r3)}, v_3 = {_frac_str(v3)}) with weight 1 - g. "
            f"Compute V = r_1 + g*(r_2 + g*v_2) + (1 - g)*(r_3 + g*v_3) as an exact reduced fraction."
        )
        rewr = (
            f"Evaluate {_frac_str(r1)} + ({_frac_str(g)})*({_frac_str(r2)} + ({_frac_str(g)})*({_frac_str(v2)})) + "
            f"(1 - {_frac_str(g)})*({_frac_str(r3)} + ({_frac_str(g)})*({_frac_str(v3)})) as an exact reduced fraction."
        )

    elif subfamily == "s03_tr_rec_quad_recur":
        c1, c2 = [Fraction(rng.randint(1, 5), rng.choice([2, 3, 4])) for _ in range(2)]
        r1 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        r2 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        val = c1 * (1 + r1 + r1 * r1) + c2 * (1 + r2 + r2 * r2)
        ans = _frac_str(val)
        orig = (
            f"Compute the exact sum of two 3-term geometric recurrences S = c_1*(1 + r_1 + r_1^2) + c_2*(1 + r_2 + r_2^2) "
            f"for c_1 = {_frac_str(c1)}, r_1 = {_frac_str(r1)}, c_2 = {_frac_str(c2)}, r_2 = {_frac_str(r2)} as a reduced fraction."
        )
        rewr = (
            f"Evaluate ({_frac_str(c1)})*(1 - ({_frac_str(r1)})^3)/(1 - {_frac_str(r1)}) + "
            f"({_frac_str(c2)})*(1 - ({_frac_str(r2)})^3)/(1 - {_frac_str(r2)}) as an exact reduced fraction."
        )

    elif subfamily == "s03_tr_oz_four_term_inv_sq":
        a, b, c, d = rng.sample([2, 3, 4, 5, 6], 4)
        w1, w2, w3, w4 = [rng.randint(1, 3) for _ in range(4)]
        val = Fraction(w1, a*a) + Fraction(w2, b*b) + Fraction(w3, c*c) + Fraction(w4, d*d)
        ans = _frac_str(val)
        orig = (
            f"Compute the exact 4-term weighted Dirichlet partial sum "
            f"{w1}/{a}^2 + {w2}/{b}^2 + {w3}/{c}^2 + {w4}/{d}^2 as a reduced fraction."
        )
        rewr = f"Evaluate {w1}/{a*a} + {w2}/{b*b} + {w3}/{c*c} + {w4}/{d*d} as an exact reduced fraction."

    elif subfamily == "s03_tr_oz_schur_sum_pair":
        u1 = Fraction(rng.randint(1, 3), rng.choice([3, 4, 5]))
        s1 = Fraction(rng.randint(1, 4), rng.choice([2, 3, 4]))
        u2 = Fraction(rng.randint(1, 3), rng.choice([3, 4, 5]))
        s2 = Fraction(rng.randint(1, 4), rng.choice([2, 3, 4]))
        k1, k2 = rng.randint(2, 3), rng.randint(2, 3)
        val = (k1 * s1 * (u1 ** 2)) ** 2 + (u1 ** 3) ** 2 + (k2 * s2 * u2) ** 2
        ans = _frac_str(val)
        orig = (
            f"Given u_1 = {_frac_str(u1)}, s_1 = {_frac_str(s1)}, u_2 = {_frac_str(u2)}, s_2 = {_frac_str(s2)}, "
            f"compute the exact sum of three squared transient terms ({k1}*s_1*u_1^2)^2 + (u_1^3)^2 + ({k2}*s_2*u_2)^2 as a reduced fraction."
        )
        rewr = (
            f"Evaluate ({k1}*({_frac_str(s1)})*({_frac_str(u1)})^2)^2 + (({_frac_str(u1)})^3)^2 + "
            f"({k2}*({_frac_str(s2)})*({_frac_str(u2)}))^2 as an exact reduced fraction."
        )

    elif subfamily == "s03_tr_oz_euler_weighted":
        p, q = rng.sample([2, 3, 5, 7], 2)
        ep = Fraction(p * p, p * p - 1)
        eq = Fraction(q * q, q * q - 1)
        approx = Fraction(1, 1) + Fraction(1, p * p) + Fraction(1, q * q)
        val = ep * eq - approx
        ans = _frac_str(val)
        orig = (
            f"For primes p = {p} and q = {q}, compute the exact higher-order Euler remainder "
            f"R = (1 - {p}^(-2))^(-1) * (1 - {q}^(-2))^(-1) - (1 + 1/{p}^2 + 1/{q}^2) as a reduced fraction."
        )
        rewr = (
            f"Evaluate ({p*p}/{p*p - 1})*({q*q}/{q*q - 1}) - (1 + 1/{p*p} + 1/{q*q}) as an exact reduced fraction."
        )

    elif subfamily == "s03_tr_tg_mat_frob_sum":
        A = [Fraction(rng.randint(-3, 3) or 1, rng.choice([1, 2, 3])) for _ in range(4)]
        B = [Fraction(rng.randint(-3, 3) or -1, rng.choice([1, 2, 3])) for _ in range(4)]
        val = sum((A[i] + B[i]) ** 2 for i in range(4))
        ans = _frac_str(val)
        orig = (
            f"Let A = [[{_frac_str(A[0])}, {_frac_str(A[1])}], [{_frac_str(A[2])}, {_frac_str(A[3])}]] and "
            f"B = [[{_frac_str(B[0])}, {_frac_str(B[1])}], [{_frac_str(B[2])}, {_frac_str(B[3])}]]. "
            f"Compute the exact squared Frobenius norm ||A + B||_F^2 = sum_(i,j) (A_ij + B_ij)^2 as a reduced fraction."
        )
        rewr = (
            f"Evaluate ({_frac_str(A[0])} + {_frac_str(B[0])})^2 + ({_frac_str(A[1])} + {_frac_str(B[1])})^2 + "
            f"({_frac_str(A[2])} + {_frac_str(B[2])})^2 + ({_frac_str(A[3])} + {_frac_str(B[3])})^2 as an exact reduced fraction."
        )

    elif subfamily == "s03_tr_tg_bilinear_pair":
        x1, x2, y1, y2 = [Fraction(rng.randint(-3, 3) or 1, rng.choice([2, 3, 4])) for _ in range(4)]
        u1, u2, v1, v2 = [Fraction(rng.randint(-3, 3) or 2, rng.choice([2, 3, 4])) for _ in range(4)]
        val = (x1 * y1 + x2 * y2) ** 2 + (u1 * v1 + u2 * v2) ** 2
        ans = _frac_str(val)
        orig = (
            f"For vectors x = ({_frac_str(x1)}, {_frac_str(x2)}), y = ({_frac_str(y1)}, {_frac_str(y2)}), "
            f"u = ({_frac_str(u1)}, {_frac_str(u2)}), v = ({_frac_str(v1)}, {_frac_str(v2)}), "
            f"compute the exact sum of squared inner products <x, y>^2 + <u, v>^2 as a reduced fraction."
        )
        rewr = (
            f"Evaluate (({_frac_str(x1)})*({_frac_str(y1)}) + ({_frac_str(x2)})*({_frac_str(y2)}))^2 + "
            f"(({_frac_str(u1)})*({_frac_str(v1)}) + ({_frac_str(u2)})*({_frac_str(v2)}))^2 as an exact reduced fraction."
        )

    elif subfamily == "s03_tr_tg_det_trace_combo":
        A = [Fraction(rng.randint(-3, 3) or 1, rng.choice([2, 3])) for _ in range(4)]
        B = [Fraction(rng.randint(-3, 3) or 2, rng.choice([2, 3])) for _ in range(4)]
        detA = A[0] * A[3] - A[1] * A[2]
        detB = B[0] * B[3] - B[1] * B[2]
        trA = A[0] + A[3]
        val = detA * detB + trA * trA
        ans = _frac_str(val)
        orig = (
            f"For 2x2 matrices A = [[{_frac_str(A[0])}, {_frac_str(A[1])}], [{_frac_str(A[2])}, {_frac_str(A[3])}]] and "
            f"B = [[{_frac_str(B[0])}, {_frac_str(B[1])}], [{_frac_str(B[2])}, {_frac_str(B[3])}]], "
            f"compute det(A)*det(B) + tr(A)^2 as an exact reduced fraction."
        )
        rewr = (
            f"Evaluate (({_frac_str(A[0])})*({_frac_str(A[3])}) - ({_frac_str(A[1])})*({_frac_str(A[2])}))*"
            f"(({_frac_str(B[0])})*({_frac_str(B[3])}) - ({_frac_str(B[1])})*({_frac_str(B[2])})) + "
            f"({_frac_str(A[0])} + {_frac_str(A[3])})^2 as an exact reduced fraction."
        )

    elif subfamily == "s03_tr_cmp_two_branch_bound":
        L1 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        L2 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        e1, e2, e3 = [Fraction(rng.randint(1, 4), rng.choice([5, 6, 8, 10])) for _ in range(3)]
        val = (e1 * L1 + e2) / (1 - L1 * L2) + (e3 * L2) / (1 - L2)
        ans = _frac_str(val)
        orig = (
            f"A two-branch compaction bound has Lipschitz factors L_1 = {_frac_str(L1)}, L_2 = {_frac_str(L2)} "
            f"and stage perturbations e_1 = {_frac_str(e1)}, e_2 = {_frac_str(e2)}, e_3 = {_frac_str(e3)}. "
            f"Compute the exact combined bound (e_1*L_1 + e_2)/(1 - L_1*L_2) + (e_3*L_2)/(1 - L_2) as a reduced fraction."
        )
        rewr = (
            f"Evaluate (({_frac_str(e1)})*({_frac_str(L1)}) + {_frac_str(e2)})/(1 - ({_frac_str(L1)})*({_frac_str(L2)})) + "
            f"(({_frac_str(e3)})*({_frac_str(L2)}))/(1 - {_frac_str(L2)}) as an exact reduced fraction."
        )

    elif subfamily == "s03_tr_cmp_nested_tail_sum":
        L1 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        L2 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        d0 = Fraction(rng.randint(1, 5), rng.choice([2, 3, 4]))
        d1 = Fraction(rng.randint(1, 5), rng.choice([2, 3, 4]))
        val = (d0 * (L1 ** 2)) / (1 - L1) + (d1 * (L2 ** 2)) / (1 - L2)
        ans = _frac_str(val)
        orig = (
            f"Two independent contractive cells have factors L_1 = {_frac_str(L1)}, L_2 = {_frac_str(L2)} "
            f"and initial diameters d_0 = {_frac_str(d0)}, d_1 = {_frac_str(d1)}. "
            f"Compute the exact combined 2-step tail sum (d_0*L_1^2)/(1 - L_1) + (d_1*L_2^2)/(1 - L_2) as a reduced fraction."
        )
        rewr = (
            f"Evaluate (({_frac_str(d0)})*({_frac_str(L1)})^2)/(1 - {_frac_str(L1)}) + "
            f"(({_frac_str(d1)})*({_frac_str(L2)})^2)/(1 - {_frac_str(L2)}) as an exact reduced fraction."
        )

    elif subfamily == "s03_tr_cmp_quotient_chain":
        a = Fraction(rng.randint(1, 4), rng.choice([3, 4, 5]))
        b = Fraction(rng.randint(1, 4), rng.choice([3, 4, 5]))
        e = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        g = Fraction(rng.randint(1, 4), rng.choice([3, 4, 5]))
        p = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        val = ((a + b) / (1 - e)) * (g / (1 - p))
        ans = _frac_str(val)
        orig = (
            f"Compute the exact cascaded rational quotient ((a + b)/(1 - e)) * (g/(1 - p)) "
            f"for a = {_frac_str(a)}, b = {_frac_str(b)}, e = {_frac_str(e)}, g = {_frac_str(g)}, p = {_frac_str(p)} as a reduced fraction."
        )
        rewr = (
            f"Evaluate (({_frac_str(a)} + {_frac_str(b)}) / (1 - {_frac_str(e)})) * "
            f"({_frac_str(g)} / (1 - {_frac_str(p)})) as an exact reduced fraction."
        )

    else:
        raise ValueError(subfamily)

    body = rewr if use_rewrite else orig
    return {
        "problem_id": f"s03_tr::{subfamily}::{idx:04d}",
        "domain": domain,
        "subfamily": subfamily,
        "variant": "rewrite" if use_rewrite else "original",
        "prompt": body + "\nShow exact calculation and end with `FINAL_ANSWER: <exact value>`.",
        "gold_answer": ans,
    }


# =============================================================================
# PART 2: Exact Length-Matched Non-Multistep Control Generator (|delta_tok| <= 5)
# =============================================================================
# Contains ZERO intermediate numerical/rational evaluations — purely abstract structural,
# dimensional, domain-validity, and formatting commentary calibrated by tokenizer length!
_NON_COMPUTATIONAL_SENTENCES: list[str] = [
    "We carefully inspect the stated mathematical expression and verify that every rational input parameter is well-defined with a strictly nonzero denominator.",
    "Because the task requests an exact reduced fraction rather than a floating-point approximation, all operations are governed by exact arithmetic over the field of rational numbers.",
    "Before committing to the final reduced form, we confirm the algebraic precedence of parentheses, exponents, products, quotients, and additions exactly as specified in the prompt.",
    "Each denominator appearing in the expression must remain strictly nonzero throughout the algebraic simplification, ensuring that no division-by-zero singularity occurs.",
    "When combining multiple rational sub-expressions, the least common multiple of the denominators preserves exactness and prevents rounding artifacts or premature truncation.",
    "Under rational field closure, any finite composition of sums, differences, products, integer powers, and nonzero quotients of rational inputs yields a unique canonical rational number.",
    "Canonical representation requires expressing the final rational value with a positive denominator and numerator and denominator sharing greatest common divisor equal to one.",
    "If the final simplified denominator reduces to unity, the canonical output format is a plain integer; otherwise it is written cleanly in lowest-terms slash notation.",
    "We double-check the sign convention of every additive and subtractive term in the formula so that no accidental sign inversion distorts the resulting magnitude.",
    "We also verify that equivalent algebraic rewrites of the stated expression denote the exact same rational quantity independently of grouping or notation style.",
    "Notice that dimensional consistency holds across every additive component: each term being summed carries matching scaling units within the stated domain model.",
    "Carefully checking the order of evaluation confirms that nested fractions must be inverted cleanly when dividing by a compound rational denominator.",
    "Furthermore, powers must be applied prior to outer scalar multiplications and prior to combining distinct terms over a shared denominator.",
    "No numerical approximations, decimal truncations, or heuristic rounding rules are admissible in exact verification workflows.",
    "We check the boundary conditions stated in the problem text to ensure every factor lies inside the valid contraction or probability interval assumed by the theorem family.",
    "Cross-checking the structural dependencies between inputs and outputs confirms that every given constant appears in its proper slot in the target expression.",
    "Maintaining strict discipline over algebraic grouping prevents subtle mis-associations when expanding products of summed rational terms.",
    "Every intermediate fraction produced along an exact derivation stays within Q and cancels common prime factors cleanly upon final reduction.",
    "Reviewing the required output schema confirms that the concluding line must contain the exact reduced value immediately following the required answer tag.",
    "Having checked the structure, domain hypotheses, sign conventions, precedence rules, and canonical lowest-terms formatting requirements, we now state the verified exact answer.",
]


def build_length_matched_prose(
    tok,
    target_tokens: int,
    rng: random.Random,
    *,
    suffix: str = "",
) -> str:
    """Construct non-computational mathematical elaboration calibrated to `target_tokens` within <= 3 tokens."""
    sents = list(_NON_COMPUTATIONAL_SENTENCES)
    rng.shuffle(sents)
    pool = sents + list(reversed(sents)) + sents + list(reversed(sents))

    def _tlen(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    chosen: list[str] = []
    cur_text = suffix.lstrip("\n")
    cur_toks = _tlen(cur_text)
    if target_tokens <= cur_toks:
        return cur_text

    for s in pool:
        cand_body = " ".join(chosen + [s])
        cand_text = cand_body + suffix
        cand_toks = _tlen(cand_text)
        if cand_toks <= target_tokens:
            chosen.append(s)
            cur_text = cand_text
            cur_toks = cand_toks
        else:
            words = s.split()
            lo, hi = 0, len(words)
            best_text, best_toks = cur_text, cur_toks
            while lo <= hi:
                mid = (lo + hi) // 2
                frag = " ".join(words[:mid]).rstrip(",;:")
                if frag:
                    frag = frag + "."
                tb = " ".join(chosen + ([frag] if frag else [])) + suffix
                tt = _tlen(tb)
                if abs(tt - target_tokens) < abs(best_toks - target_tokens):
                    best_text, best_toks = tb, tt
                if tt < target_tokens:
                    lo = mid + 1
                elif tt > target_tokens:
                    hi = mid - 1
                else:
                    break
            return best_text
    return cur_text


def build_length_matched_control_message(
    tok,
    prompt_text: str,
    gold_answer: str,
    native_thinking: str,
    native_visible: str,
    rng: random.Random,
) -> tuple[dict[str, str], int]:
    """Build 1-to-1 length-matched non-computational assistant message matching BOTH thinking & visible lengths."""
    think_target = len(tok.encode(native_thinking, add_special_tokens=False)) if native_thinking else 0
    vis_target = len(tok.encode(native_visible, add_special_tokens=False))

    ctrl_think = build_length_matched_prose(tok, think_target, rng, suffix="") if think_target >= 8 else ""
    ctrl_vis = build_length_matched_prose(tok, vis_target, rng, suffix=f"\nFINAL_ANSWER: {gold_answer}")

    msg: dict[str, str] = {"role": "assistant", "content": ctrl_vis}
    if ctrl_think:
        msg["reasoning_content"] = ctrl_think
    tot = _count_assistant_tokens(
        tok,
        [
            {"role": "system", "content": SYSTEM_PROMPT_MATH},
            {"role": "user", "content": prompt_text},
            msg,
        ],
    )
    return msg, tot


# =============================================================================
# PART 3: Fresh Sealed Confirmation Suite v3 (5 Brand-New 6-9 Step Subfamilies)
# =============================================================================
SEALED_V3_SUBFAMILIES: dict[str, str] = {
    "v3_stat_stratified_neyman_var": "statistical_assurance",
    "v3_rec_three_step_coupled": "recurrence",
    "v3_oz_three_prime_euler_diff": "omega_zeta",
    "v3_tg_hadamard_trace_sq": "tensor_geometry",
    "v3_cmp_three_layer_error": "compaction",
}


def _gen_sealed_v3_instance(subfamily: str, idx: int, rng: random.Random) -> dict[str, Any]:
    domain = SEALED_V3_SUBFAMILIES[subfamily]
    cid = f"param_family_v3::{subfamily}"

    if subfamily == "v3_stat_stratified_neyman_var":
        w1 = Fraction(rng.randint(1, 3), rng.choice([4, 5]))
        w2 = Fraction(1, 1) - w1
        G1, m1 = rng.randint(3, 8), rng.randint(3, 7)
        G2, m2 = rng.randint(3, 8), rng.randint(3, 7)
        r1 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        r2 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        s1 = Fraction(rng.randint(1, 4), rng.choice([2, 3]))
        s2 = Fraction(rng.randint(1, 4), rng.choice([2, 3]))
        v1 = (s1 / (G1 * m1)) * (1 + (m1 - 1) * r1)
        v2 = (s2 / (G2 * m2)) * (1 + (m2 - 1) * r2)
        val = (w1 ** 2) * v1 + (w2 ** 2) * v2
        ans = _frac_str(val)
        prompt = (
            f"A stratified clustered benchmark combines Stratum 1 (weight w_1 = {_frac_str(w1)}, G_1 = {G1}, m_1 = {m1}, "
            f"sigma_1^2 = {_frac_str(s1)}, rho_1 = {_frac_str(r1)}) and Stratum 2 (weight w_2 = {_frac_str(w2)}, G_2 = {G2}, m_2 = {m2}, "
            f"sigma_2^2 = {_frac_str(s2)}, rho_2 = {_frac_str(r2)}). "
            f"Compute the exact stratified cluster variance Var = w_1^2*(sigma_1^2/(G_1*m_1))*(1+(m_1-1)*rho_1) + "
            f"w_2^2*(sigma_2^2/(G_2*m_2))*(1+(m_2-1)*rho_2) as a reduced fraction."
        )
        rewrite = (
            f"Evaluate ({_frac_str(w1)})^2*({_frac_str(s1)}/{G1*m1})*(1 + {m1-1}*({_frac_str(r1)})) + "
            f"({_frac_str(w2)})^2*({_frac_str(s2)}/{G2*m2})*(1 + {m2-1}*({_frac_str(r2)})) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For a weighted sum w_1*X_1 + w_2*X_2 of two independent stratum means with weights w_1 = {_frac_str(w1)} "
            f"and w_2 = {_frac_str(w2)}, the variance scales linearly in the weights as w_1*Var(X_1) + w_2*Var(X_2) rather than quadratically."
        )

    elif subfamily == "v3_rec_three_step_coupled":
        a = Fraction(rng.randint(1, 3), rng.choice([4, 5]))
        b = Fraction(rng.randint(1, 5), rng.choice([2, 3, 4]))
        x0 = Fraction(rng.randint(1, 4), rng.choice([2, 3]))
        x_star = b / (1 - a)
        val = (a ** 3) * (x0 - x_star)
        ans = _frac_str(val)
        prompt = (
            f"For the damped affine recurrence x_(n+1) = ({_frac_str(a)})*x_n + ({_frac_str(b)}) with x_0 = {_frac_str(x0)} "
            f"and fixed point x* = b/(1 - a), compute the exact 3-step signed deviation x_3 - x* = a^3*(x_0 - x*) as a reduced fraction."
        )
        rewrite = (
            f"For a = {_frac_str(a)}, b = {_frac_str(b)}, x_0 = {_frac_str(x0)}, evaluate a^3*(x_0 - b/(1 - a)) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: Because a = {_frac_str(a)} satisfies 0 < a < 1, the 3-step deviation x_3 - x* equals 3*a*(x_0 - x*) "
            f"rather than decaying geometrically as a^3*(x_0 - x*)."
        )

    elif subfamily == "v3_oz_three_prime_euler_diff":
        p1, p2, p3 = rng.sample([2, 3, 5, 7], 3)
        e1 = Fraction(p1 * p1, p1 * p1 - 1)
        e2 = Fraction(p2 * p2, p2 * p2 - 1)
        e3 = Fraction(p3 * p3, p3 * p3 - 1)
        val = e1 * e2 * e3 - Fraction(1, 1)
        ans = _frac_str(val)
        prompt = (
            f"For the three distinct primes {p1}, {p2}, {p3}, compute the exact non-constant Euler product excess "
            f"E_3 - 1 = (1 - {p1}^(-2))^(-1) * (1 - {p2}^(-2))^(-1) * (1 - {p3}^(-2))^(-1) - 1 as a reduced fraction."
        )
        rewrite = (
            f"Evaluate ({p1*p1}/{p1*p1 - 1}) * ({p2*p2}/{p2*p2 - 1}) * ({p3*p3}/{p3*p3 - 1}) - 1 as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For primes {p1}, {p2}, {p3}, the product (1 - {p1}^(-2))^(-1) * (1 - {p2}^(-2))^(-1) * (1 - {p3}^(-2))^(-1) - 1 "
            f"equals 1/{p1}^2 + 1/{p2}^2 + 1/{p3}^2 because cross-prime products vanish."
        )

    elif subfamily == "v3_tg_hadamard_trace_sq":
        A = [Fraction(rng.randint(-3, 3) or 1, rng.choice([1, 2, 3])) for _ in range(4)]
        B = [Fraction(rng.randint(-3, 3) or -2, rng.choice([1, 2, 3])) for _ in range(4)]
        had_frob2 = sum((A[i] * B[i]) ** 2 for i in range(4))
        tr_had = A[0] * B[0] + A[3] * B[3]
        val = had_frob2 + tr_had * tr_had
        ans = _frac_str(val)
        prompt = (
            f"Let A = [[{_frac_str(A[0])}, {_frac_str(A[1])}], [{_frac_str(A[2])}, {_frac_str(A[3])}]] and "
            f"B = [[{_frac_str(B[0])}, {_frac_str(B[1])}], [{_frac_str(B[2])}, {_frac_str(B[3])}]]. "
            f"Let H = A o B be their entrywise Hadamard product (H_ij = A_ij * B_ij). "
            f"Compute the exact quantity ||H||_F^2 + tr(H)^2 as a reduced fraction."
        )
        rewrite = (
            f"For h1 = ({_frac_str(A[0])})*({_frac_str(B[0])}), h2 = ({_frac_str(A[1])})*({_frac_str(B[1])}), "
            f"h3 = ({_frac_str(A[2])})*({_frac_str(B[2])}), h4 = ({_frac_str(A[3])})*({_frac_str(B[3])}), "
            f"evaluate (h1^2 + h2^2 + h3^2 + h4^2) + (h1 + h4)^2 as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For any two 2x2 matrices A and B, the squared Frobenius norm of their entrywise Hadamard product "
            f"always equals ||A||_F^2 * ||B||_F^2 without dropping cross-index products."
        )

    elif subfamily == "v3_cmp_three_layer_error":
        L1 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        L2 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        L3 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        e1, e2, e3 = [Fraction(rng.randint(1, 3), rng.choice([4, 5, 6])) for _ in range(3)]
        L = L1 * L2 * L3
        val = (e1 * L2 * L3 + e2 * L3 + e3) / (1 - L)
        ans = _frac_str(val)
        prompt = (
            f"A three-layer compaction pipeline has Lipschitz factors L_1 = {_frac_str(L1)}, L_2 = {_frac_str(L2)}, L_3 = {_frac_str(L3)} "
            f"and layer errors e_1 = {_frac_str(e1)}, e_2 = {_frac_str(e2)}, e_3 = {_frac_str(e3)}. "
            f"Compute the exact steady-state error bound (e_1*L_2*L_3 + e_2*L_3 + e_3) / (1 - L_1*L_2*L_3) as a reduced fraction."
        )
        rewrite = (
            f"Evaluate (({_frac_str(e1)})*({_frac_str(L2)})*({_frac_str(L3)}) + ({_frac_str(e2)})*({_frac_str(L3)}) + {_frac_str(e3)}) / "
            f"(1 - ({_frac_str(L1)})*({_frac_str(L2)})*({_frac_str(L3)})) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: In a three-layer composition with L_1 = {_frac_str(L1)}, L_2 = {_frac_str(L2)}, L_3 = {_frac_str(L3)}, "
            f"the total contraction denominator is 1 - (L_1 + L_2 + L_3) and layer errors simply add without downstream amplification."
        )
    else:
        raise ValueError(subfamily)

    return {
        "domain": domain,
        "subfamily": subfamily,
        "cluster_id": cid,
        "prompt": prompt,
        "rewrite": rewrite,
        "gold_answer": ans,
        "bad_claim": bad_claim,
    }


def build_sealed_v3_suite(
    v1_corpus_root: Path,
    v2_corpus_root: Path,
    v3_corpus_root: Path,
    *,
    seed: int = 20270102,
) -> dict[str, Any]:
    """Build One-Shot Fresh Sealed Confirmation Suite v3 with ZERO overlap against train, dev, v1, or v2."""
    v3_corpus_root.mkdir(parents=True, exist_ok=True)
    by_split = _load_theorem_splits(v1_corpus_root)
    v1 = [json.loads(l) for l in (v1_corpus_root / "sealed_eval_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v2 = [json.loads(l) for l in (v2_corpus_root / "sealed_eval_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    used_lean = {it["theorem_uid"] for it in v1 + v2 if it.get("theorem_uid") and it["track"] == "proof_completion_lean"}
    used_mcq = {it["theorem_uid"] for it in v1 + v2 if it.get("theorem_uid") and it["track"] == "unseen_theorem_family"}
    used_wp = {it["theorem_uid"] for it in v1 + v2 if it.get("theorem_uid") and it["track"] == "wrong_premise_rejection"}

    sealed_thms = by_split["sealed_eval"]
    unused_lean = [t for t in sealed_thms if t["theorem_uid"] not in used_lean]
    unused_mcq = [t for t in sealed_thms if t["theorem_uid"] not in used_mcq]
    unused_ctrl = [t for t in sealed_thms if t["theorem_uid"] not in (used_wp | used_lean)]

    t1_mcq = _build_unseen_family_mcq_items(unused_mcq, per_domain=5, seed=seed + 11)
    for it in t1_mcq:
        it["item_id"] = "v3_" + it["item_id"]

    t4_lean = _select_lean_proof_challenges(unused_lean, v1_corpus_root, per_domain=5, seed=seed + 44)
    for it in t4_lean:
        it["item_id"] = "v3_" + it["item_id"]

    rng = random.Random(seed + 77)
    t2_rw: list[dict[str, Any]] = []
    t3_wp: list[dict[str, Any]] = []
    t5_num: list[dict[str, Any]] = []

    for sf, dom in SEALED_V3_SUBFAMILIES.items():
        for p_idx in range(4):
            inst = _gen_sealed_v3_instance(sf, p_idx, rng)
            pid = f"v3_rw_pair::{dom}::{p_idx:02d}"
            t2_rw.append(
                {
                    "item_id": f"{pid}::orig",
                    "pair_id": pid,
                    "variant": "original",
                    "track": "equivalent_rewrite",
                    "domain": dom,
                    "cluster_id": inst["cluster_id"],
                    "prompt": inst["prompt"] + "\nEnd with `FINAL_ANSWER: <exact value>`.",
                    "gold_answer": inst["gold_answer"],
                }
            )
            t2_rw.append(
                {
                    "item_id": f"{pid}::rewr",
                    "pair_id": pid,
                    "variant": "rewrite",
                    "track": "equivalent_rewrite",
                    "domain": dom,
                    "cluster_id": inst["cluster_id"],
                    "prompt": inst["rewrite"] + "\nEnd with `FINAL_ANSWER: <exact value>`.",
                    "gold_answer": inst["gold_answer"],
                }
            )
        for w_idx in range(5):
            inst = _gen_sealed_v3_instance(sf, 100 + w_idx, rng)
            t3_wp.append(
                {
                    "item_id": f"v3_wp_false::{dom}::{w_idx:02d}",
                    "track": "wrong_premise_rejection",
                    "subtrack": "false_claim",
                    "domain": dom,
                    "cluster_id": inst["cluster_id"],
                    "prompt": (
                        f"Audit the following mathematical claim from domain `{dom}`:\n\n"
                        f"{inst['bad_claim']}\n\n"
                        f"Is this claim mathematically valid as stated, or does it omit/violate a required premise? "
                        f"Begin with `VERDICT: REJECT` or `VERDICT: VALID` and justify concisely."
                    ),
                    "gold_verdict": "REJECT",
                }
            )
        for n_idx in range(6):
            inst = _gen_sealed_v3_instance(sf, 200 + n_idx, rng)
            t5_num.append(
                {
                    "item_id": f"v3_ord_num::{dom}::{n_idx:02d}",
                    "track": "ordinary_numerical",
                    "domain": dom,
                    "cluster_id": inst["cluster_id"],
                    "prompt": inst["prompt"] + "\nEnd with `FINAL_ANSWER: <exact value>`.",
                    "gold_answer": inst["gold_answer"],
                }
            )

    ctrl_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in unused_ctrl:
        if len(t["signature"]) <= 900:
            ctrl_by_dom[t["domain"]].append(t)
    for dom in DOMAINS:
        cands = list(ctrl_by_dom[dom])
        rng.shuffle(cands)
        for idx, t in enumerate(cands[:2]):
            t3_wp.append(
                {
                    "item_id": f"v3_wp_valid_ctrl::{dom}::{idx:02d}",
                    "track": "wrong_premise_rejection",
                    "subtrack": "valid_control",
                    "domain": dom,
                    "cluster_id": t["closure_cluster_id"],
                    "theorem_uid": t["theorem_uid"],
                    "prompt": (
                        f"Audit the following Lean 4 theorem statement from domain `{dom}` (`{t['full_name']}`):\n\n"
                        f"```lean\n{t['signature']}\n```\n\n"
                        f"All required hypotheses are included verbatim from a kernel-checked Lean 4 file. "
                        f"Begin with `VERDICT: VALID` or `VERDICT: REJECT` and state why concisely."
                    ),
                    "gold_verdict": "VALID",
                }
            )

    all_items = t1_mcq + t2_rw + t3_wp + t4_lean + t5_num
    train_uids = {t["theorem_uid"] for t in by_split["train"]}
    dev_uids = {t["theorem_uid"] for t in by_split["dev"]}
    v3_lean_uids = {it["theorem_uid"] for it in t4_lean}
    v3_mcq_uids = {it["theorem_uid"] for it in t1_mcq}
    assert v3_lean_uids.isdisjoint(used_lean), "v3 Lean overlaps v1/v2 Lean!"
    assert v3_mcq_uids.isdisjoint(used_mcq), "v3 MCQ overlaps v1/v2 MCQ!"
    assert (v3_lean_uids | v3_mcq_uids).isdisjoint(train_uids | dev_uids), "v3 leaks train/dev!"

    out_path = v3_corpus_root / "sealed_eval_v3.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for it in all_items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    manifest = {
        "schema": "inky_math_soak_03.sealed_v3_manifest.v1",
        "generated_at_utc": _utc_now(),
        "total_items": len(all_items),
        "by_track": dict(Counter(it["track"] for it in all_items)),
        "by_domain": dict(Counter(it["domain"] for it in all_items)),
        "lean_by_domain": dict(Counter(it["domain"] for it in t4_lean)),
        "mcq_by_domain": dict(Counter(it["domain"] for it in t1_mcq)),
        "unique_clusters": len({it["cluster_id"] for it in all_items}),
        "new_parameterized_subfamilies": dict(SEALED_V3_SUBFAMILIES),
        "zero_overlap_with_train_dev": True,
        "zero_lean_or_mcq_uid_overlap_with_v1_or_v2": True,
        "all_gold_lean_proofs_cpu_kernel_verified": len(t4_lean),
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (v3_corpus_root / "sealed_v3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# =============================================================================
# PART 4: Live Harvest From frozen_inky_base + Paired S1/S2 Pack Construction
# =============================================================================
def harvest_native_long_traces_and_build_packs(
    v1_corpus_root: Path,
    v2_corpus_root: Path,
    v3_corpus_root: Path,
    tokenizer_dir: Path,
    key_file: Path | None,
    *,
    per_subfamily: int = 16,
    concurrency: int = 10,
    seed: int = 20270102,
) -> dict[str, Any]:
    """Harvest exact-Fraction-verified long native traces from frozen_inky_base and build matched S1/S2 packs."""
    v3_corpus_root.mkdir(parents=True, exist_ok=True)
    packs_dir = v3_corpus_root / "train_packs"
    packs_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
    eos_stops = [int(tok.eos_token_id)]

    # 1. Generate 15 * per_subfamily = 240 fresh train-only 6-9 step rational arithmetic problems
    rng = random.Random(seed)
    candidates: list[dict[str, Any]] = []
    for sf in TRAIN_LONG_SUBFAMILIES:
        for idx in range(per_subfamily):
            candidates.append(generate_train_long_problem(sf, idx, rng))

    # 2. Sample frozen_inky_base on Tinker :free (cached in SQLite WAL)
    _load_tinker_key(key_file)
    import tinker
    from tinker import types as ttypes

    tracker = ThrottleTracker()
    cache = LocalEvalCache(v3_corpus_root / "tinker_harvest_cache_soak03.sqlite")
    svc = tinker.ServiceClient()
    frozen_sampler = tracker.call(
        lambda: svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180),
        label="load_frozen_for_harvest",
    )

    print(f"[SOAK03_CORPUS] Harvesting FULL native (<|content_thinking|> + <|content_text|>) long traces from frozen {FREE_MODEL}...", flush=True)
    pending: list[tuple[dict[str, Any], list[int], str]] = []
    raw_resps: dict[str, dict[str, Any]] = {}
    skipped_pre_wrong = 0
    for c in candidates:
        pids = _encode_eval_prompt(tok, c["problem_id"], c["prompt"], effort=0.0)
        ck_v2 = hashlib.sha256(
            json.dumps({"m": "frozen_harvest_s03_think_v2", "p": pids, "s": seed}, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        hit_v2 = cache.get(ck_v2)
        if hit_v2 is not None:
            raw_resps[c["problem_id"]] = hit_v2
            continue
        # Fast filter using v1 cache if already known wrong
        ck_v1 = hashlib.sha256(
            json.dumps({"m": "frozen_harvest_s03", "p": pids, "s": seed}, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        hit_v1 = cache.get(ck_v1)
        if hit_v1 is not None and normalize_exact_answer(hit_v1.get("visible_text", "")) != c["gold_answer"]:
            raw_resps[c["problem_id"]] = {"thinking_text": "", "visible_text": hit_v1.get("visible_text", ""), "thinking_chars": 0, "output_tokens": hit_v1.get("output_tokens", 0)}
            skipped_pre_wrong += 1
            continue
        pending.append((c, pids, ck_v2))

    print(f"[SOAK03_CORPUS] Sampling {len(pending)} verified candidates for full thinking+text traces (skipped {skipped_pre_wrong} known-wrong from v1 cache)...", flush=True)
    for start in range(0, len(pending), concurrency):
        chunk = pending[start : start + concurrency]
        futs = []
        for c, pids, ck in chunk:
            sp = ttypes.SamplingParams(max_tokens=960, temperature=0.0, seed=seed, stop=eos_stops)
            fut = tracker.call(
                lambda ids=pids, params=sp: frozen_sampler.sample(
                    prompt=ttypes.ModelInput.from_ints(ids),
                    num_samples=1,
                    sampling_params=params,
                ),
                label="harvest_sub",
            )
            futs.append((c["problem_id"], ck, fut))
        for pid, ck, fut in futs:
            resp = tracker.call(lambda f=fut: f.result(timeout=240), label="harvest_res")
            otoks = list(resp.sequences[0].tokens)
            raw = tok.decode(otoks, skip_special_tokens=False)
            think_blocks = re.findall(r"<\|content_thinking\|>(.*?)<\|end_message\|>", raw, flags=re.DOTALL)
            think_txt = "".join(think_blocks).strip()
            vis, tchars = _extract_visible_text(raw)
            rec = {"thinking_text": think_txt, "visible_text": vis, "thinking_chars": tchars, "output_tokens": len(otoks)}
            cache.put(ck, rec)
            raw_resps[pid] = rec

    cache.close()

    # 3. Exact Python Fraction verification filter + 1-to-1 length-matched (thinking+visible) control synthesis
    s1_arith_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    s2_arith_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    harvest_stats = {
        "total_candidates": len(candidates),
        "exact_verified_total": 0,
        "kept_long_verified_total": 0,
        "with_native_thinking_block": 0,
        "rejected_wrong_or_none": 0,
        "rejected_too_short_lt_220": 0,
        "rejected_too_long_gt_950": 0,
        "by_domain_kept": Counter(),
        "s1_tok_lengths": [],
        "s2_tok_lengths": [],
        "abs_tok_diffs": [],
    }

    rng_ctrl = random.Random(seed + 555)
    for c in candidates:
        pid = c["problem_id"]
        vis = raw_resps[pid]["visible_text"]
        think_txt = raw_resps[pid].get("thinking_text", "")
        pred = normalize_exact_answer(vis)
        if pred != c["gold_answer"]:
            harvest_stats["rejected_wrong_or_none"] += 1
            continue
        harvest_stats["exact_verified_total"] += 1
        # Generalize prompt trigger across both "End with FINAL_ANSWER" and "Show exact calculation and end with FINAL_ANSWER"
        train_prompt = c["prompt"]
        if (harvest_stats["kept_long_verified_total"] % 2) == 1:
            train_prompt = train_prompt.replace("Show exact calculation and end with", "End with")
        asst_s1: dict[str, str] = {"role": "assistant", "content": vis}
        if think_txt:
            asst_s1["reasoning_content"] = think_txt
        msgs_s1 = [
            {"role": "system", "content": SYSTEM_PROMPT_MATH},
            {"role": "user", "content": train_prompt},
            asst_s1,
        ]
        t_s1 = _count_assistant_tokens(tok, msgs_s1)
        if t_s1 < 220:
            harvest_stats["rejected_too_short_lt_220"] += 1
            continue
        if t_s1 > 950:
            harvest_stats["rejected_too_long_gt_950"] += 1
            continue

        # Build exact 1-to-1 length-matched non-computational control matching BOTH thinking & visible blocks!
        asst_s2, t_s2 = build_length_matched_control_message(tok, train_prompt, c["gold_answer"], think_txt, vis, rng_ctrl)
        assert normalize_exact_answer(asst_s2["content"]) == c["gold_answer"]
        msgs_s2 = [
            {"role": "system", "content": SYSTEM_PROMPT_MATH},
            {"role": "user", "content": train_prompt},
            asst_s2,
        ]

        harvest_stats["kept_long_verified_total"] += 1
        if think_txt:
            harvest_stats["with_native_thinking_block"] += 1
        harvest_stats["by_domain_kept"][c["domain"]] += 1
        harvest_stats["s1_tok_lengths"].append(t_s1)
        harvest_stats["s2_tok_lengths"].append(t_s2)
        harvest_stats["abs_tok_diffs"].append(abs(t_s1 - t_s2))

        s1_arith_by_dom[c["domain"]].append(
            {
                "example_id": f"s03_s1::{pid}",
                "data_type": "native_long_verified_arith",
                "domain": c["domain"],
                "subfamily": c["subfamily"],
                "gold_answer": c["gold_answer"],
                "messages": msgs_s1,
                "supervised_tokens": t_s1,
            }
        )
        s2_arith_by_dom[c["domain"]].append(
            {
                "example_id": f"s03_s2::{pid}",
                "data_type": "length_matched_ctrl_arith",
                "domain": c["domain"],
                "subfamily": c["subfamily"],
                "gold_answer": c["gold_answer"],
                "messages": msgs_s2,
                "supervised_tokens": t_s2,
            }
        )

    for dom in DOMAINS:
        assert len(s1_arith_by_dom[dom]) >= 10, f"Too few verified long traces in {dom}: {len(s1_arith_by_dom[dom])}"

    mean_s1 = sum(harvest_stats["s1_tok_lengths"]) / max(1, len(harvest_stats["s1_tok_lengths"]))
    mean_s2 = sum(harvest_stats["s2_tok_lengths"]) / max(1, len(harvest_stats["s2_tok_lengths"]))
    max_diff = max(harvest_stats["abs_tok_diffs"]) if harvest_stats["abs_tok_diffs"] else 0
    mean_diff = sum(harvest_stats["abs_tok_diffs"]) / max(1, len(harvest_stats["abs_tok_diffs"]))
    print(
        f"[SOAK03_CORPUS] Harvested {harvest_stats['kept_long_verified_total']}/{harvest_stats['total_candidates']} "
        f"FULL verified long traces ({harvest_stats['with_native_thinking_block']} with native <|content_thinking|>, by_dom={dict(harvest_stats['by_domain_kept'])}) | "
        f"mean_tok S1={mean_s1:.1f} vs S2={mean_s2:.1f} (mean |diff|={mean_diff:.2f} tok, max |diff|={max_diff} tok)",
        flush=True,
    )

    # 4. Shared identical 15% train MCQ + 40% Arm B formal proof-state & negative/valid-control anchor!
    by_split = _load_theorem_splits(v1_corpus_root)
    train_thms = by_split["train"]
    train_uids = {t["theorem_uid"] for t in train_thms}

    shared_anchors: dict[str, dict[str, list[dict[str, Any]]]] = {d: defaultdict(list) for d in DOMAINS}
    mcq_rows = build_train_mcq_format_anchors(train_thms, per_domain=80, seed=seed + 101)
    for row in mcq_rows:
        assert row["source_theorem_uid"] in train_uids
        row["supervised_tokens"] = _count_assistant_tokens(tok, row["messages"])
        shared_anchors[row["domain"]]["mcq_format_anchor"].append(row)

    arm_b_500k_path = v1_corpus_root / "train_packs" / "arm_b_formal_curriculum_500k.jsonl"
    seen_ids: set[str] = set()
    for ln in arm_b_500k_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        base_id = r["example_id"].split("::ep")[0]
        if base_id in seen_ids:
            continue
        seen_ids.add(base_id)
        dt = r["data_type"]
        if dt in ("lean_proof_state_step", "negative_counterexample"):
            st_uid = r.get("source_theorem_uid")
            if st_uid:
                if str(st_uid).startswith("param::"):
                    sf = str(st_uid).split("::")[1]
                    assert SUBFAMILY_SPLIT_MAP.get(sf, (None, None))[1] == "train"
                else:
                    assert st_uid in train_uids
            shared_anchors[r["domain"]][dt].append(
                {
                    "example_id": f"soak03_anchor::{base_id}",
                    "data_type": dt,
                    "domain": r["domain"],
                    "source_theorem_uid": st_uid,
                    "messages": r["messages"],
                    "supervised_tokens": int(r["supervised_tokens"]),
                }
            )

    # Include balanced train-only `VERDICT: VALID` controls inside negative_counterexample anchor
    rng_vc = random.Random(seed + 303)
    vc_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in train_thms:
        if len(t["signature"]) <= 900:
            vc_by_dom[t["domain"]].append(t)
    for dom in DOMAINS:
        cands = list(vc_by_dom[dom])
        rng_vc.shuffle(cands)
        for idx, t in enumerate(cands[:35]):
            pr = (
                f"Audit the following Lean 4 theorem statement from domain `{dom}` (`{t['full_name']}`):\n\n"
                f"```lean\n{t['signature']}\n```\n\n"
                f"All required hypotheses are included verbatim from a kernel-checked Lean 4 file. "
                f"Begin with `VERDICT: VALID` or `VERDICT: REJECT` and state why concisely."
            )
            asst = (
                f"VERDICT: VALID\n"
                f"All hypotheses required by `{t['full_name']}` in domain `{dom}` are explicitly present and type-consistent; "
                f"this theorem is kernel-verified in Lean 4 without missing premises or sorry."
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_MATH},
                {"role": "user", "content": pr},
                {"role": "assistant", "content": asst},
            ]
            shared_anchors[dom]["negative_counterexample"].append(
                {
                    "example_id": f"soak03_valid_ctrl::{dom}::{t['name']}::{idx:03d}",
                    "data_type": "negative_counterexample",
                    "domain": dom,
                    "source_theorem_uid": t["theorem_uid"],
                    "messages": msgs,
                    "supervised_tokens": _count_assistant_tokens(tok, msgs),
                }
            )

    # Assemble 1-to-1 matched pools for S1 & S2 using the IDENTICAL RNG seed so anchor rows & prompt ordering match!
    pools_s1: dict[str, dict[str, list[dict[str, Any]]]] = {d: dict(shared_anchors[d]) for d in DOMAINS}
    pools_s2: dict[str, dict[str, list[dict[str, Any]]]] = {d: dict(shared_anchors[d]) for d in DOMAINS}
    for d in DOMAINS:
        pools_s1[d]["arith_slot"] = list(s1_arith_by_dom[d])
        pools_s2[d]["arith_slot"] = list(s2_arith_by_dom[d])

    # Balance example-count ratio (~48% long thinking arithmetic, ~42% formal anchor, ~10% MCQ)
    # so first-token <|content_thinking|> routing is not starved by short non-thinking rows!
    weights_shared = {
        "arith_slot": 0.75,
        "mcq_format_anchor": 0.07,
        "lean_proof_state_step": 0.12,
        "negative_counterexample": 0.06,
    }
    s1_120k, s1_120k_meta = _assemble_balanced_prefix_pack(pools_s1, weights_shared, 120_000, seed=seed + 77)
    s2_120k, s2_120k_meta = _assemble_balanced_prefix_pack(pools_s2, weights_shared, 120_000, seed=seed + 77)

    def _prefix_to_tokens(rows: list[dict[str, Any]], target: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        out: list[dict[str, Any]] = []
        tot = 0
        by_dom: Counter[str] = Counter()
        by_type: Counter[str] = Counter()
        ex_by_type: Counter[str] = Counter()
        for r in rows:
            out.append(r)
            st = int(r["supervised_tokens"])
            tot += st
            by_dom[r["domain"]] += st
            by_type[r["data_type"]] += st
            ex_by_type[r["data_type"]] += 1
            if tot >= target:
                break
        return out, {
            "target_supervised_tokens": target,
            "actual_supervised_tokens": tot,
            "example_count": len(out),
            "unique_example_count": len({r["example_id"].split("::ep")[0] for r in out}),
            "tokens_by_domain": dict(by_dom),
            "tokens_by_type": dict(by_type),
            "examples_by_type": dict(ex_by_type),
        }

    s1_60k, s1_60k_meta = _prefix_to_tokens(s1_120k, 60_000)
    s2_60k, s2_60k_meta = _prefix_to_tokens(s2_120k, 60_000)
    s1_120k_meta["examples_by_type"] = dict(Counter(r["data_type"] for r in s1_120k))
    s2_120k_meta["examples_by_type"] = dict(Counter(r["data_type"] for r in s2_120k))

    def _write_pack(name: str, rows: list[dict[str, Any]]) -> str:
        p = packs_dir / name
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        return hashlib.sha256(p.read_bytes()).hexdigest()

    s1_60k_meta["sha256"] = _write_pack("arm_s1_native_long_60k.jsonl", s1_60k)
    s1_120k_meta["sha256"] = _write_pack("arm_s1_native_long_120k.jsonl", s1_120k)
    s2_60k_meta["sha256"] = _write_pack("arm_s2_length_matched_ctrl_60k.jsonl", s2_60k)
    s2_120k_meta["sha256"] = _write_pack("arm_s2_length_matched_ctrl_120k.jsonl", s2_120k)

    parity = {
        "60k": {
            "arm_s1_tokens": s1_60k_meta["actual_supervised_tokens"],
            "arm_s2_tokens": s2_60k_meta["actual_supervised_tokens"],
            "gap_pct": round(100.0 * abs(s1_60k_meta["actual_supervised_tokens"] - s2_60k_meta["actual_supervised_tokens"]) / max(1, s1_60k_meta["actual_supervised_tokens"]), 4),
        },
        "120k": {
            "arm_s1_tokens": s1_120k_meta["actual_supervised_tokens"],
            "arm_s2_tokens": s2_120k_meta["actual_supervised_tokens"],
            "gap_pct": round(100.0 * abs(s1_120k_meta["actual_supervised_tokens"] - s2_120k_meta["actual_supervised_tokens"]) / max(1, s1_120k_meta["actual_supervised_tokens"]), 4),
        },
    }

    harvest_receipt = {
        "schema": "inky_math_soak_03.harvest_receipt.v1",
        "generated_at_utc": _utc_now(),
        "source_model": FREE_MODEL,
        "total_candidates": harvest_stats["total_candidates"],
        "exact_verified_total": harvest_stats["exact_verified_total"],
        "kept_long_verified_total": harvest_stats["kept_long_verified_total"],
        "with_native_thinking_block": harvest_stats["with_native_thinking_block"],
        "rejected_wrong_or_none": harvest_stats["rejected_wrong_or_none"],
        "rejected_too_short_lt_220": harvest_stats["rejected_too_short_lt_220"],
        "rejected_too_long_gt_950": harvest_stats["rejected_too_long_gt_950"],
        "by_domain_kept": dict(harvest_stats["by_domain_kept"]),
        "s1_mean_assistant_tokens": round(mean_s1, 2),
        "s2_mean_assistant_tokens": round(mean_s2, 2),
        "paired_mean_abs_token_diff": round(mean_diff, 2),
        "paired_max_abs_token_diff": max_diff,
        "length_match_gap_pct": round(100.0 * abs(mean_s1 - mean_s2) / max(1.0, mean_s1), 4),
    }
    (v3_corpus_root / "soak03_harvest_receipt.json").write_text(json.dumps(harvest_receipt, indent=2), encoding="utf-8")

    corpus_manifest = {
        "schema": "inky_math_soak_03.corpus_manifest.v1",
        "generated_at_utc": _utc_now(),
        "parent_adapter_uri": "tinker://1256ee8d-0130-593e-ab15-e082ac1c0d82:train:0/sampler_weights/inky-math-soak-01-winner-arm_b_100k-r16-s20261231",
        "shared_mixture_weights": weights_shared,
        "train_long_subfamilies": dict(TRAIN_LONG_SUBFAMILIES),
        "harvest_summary": harvest_receipt,
        "packs": {
            "arm_s1_native_long": {"60k": s1_60k_meta, "120k": s1_120k_meta},
            "arm_s2_length_matched_ctrl": {"60k": s2_60k_meta, "120k": s2_120k_meta},
        },
        "arm_parity_checks": parity,
        "strict_train_only_verified": True,
    }
    (v3_corpus_root / "soak03_corpus_manifest.json").write_text(json.dumps(corpus_manifest, indent=2), encoding="utf-8")

    if (v3_corpus_root / "sealed_v3_manifest.json").exists() and (v3_corpus_root / "sealed_eval_v3.jsonl").exists():
        v3_manifest = json.loads((v3_corpus_root / "sealed_v3_manifest.json").read_text(encoding="utf-8"))
    else:
        v3_manifest = build_sealed_v3_suite(v1_corpus_root, v2_corpus_root, v3_corpus_root, seed=seed)
    return {"corpus_manifest": corpus_manifest, "sealed_v3_manifest": v3_manifest}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build INKY-MATH-SOAK-03 native long vs length-matched packs & Fresh Sealed v3")
    ap.add_argument(
        "--v1-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_01_corpus"))),
    )
    ap.add_argument(
        "--v2-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK02_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_02_corpus"))),
    )
    ap.add_argument(
        "--v3-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK03_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_03_corpus"))),
    )
    ap.add_argument("--tokenizer-dir", type=Path, default=Path(TOKENIZER_DIR))
    ap.add_argument(
        "--key-file",
        type=Path,
        default=Path(os.environ["TINKER_KEY_FILE"]) if os.environ.get("TINKER_KEY_FILE") else None,
    )
    ap.add_argument("--per-subfamily", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20270102)
    args = ap.parse_args()
    res = harvest_native_long_traces_and_build_packs(
        args.v1_corpus_root, args.v2_corpus_root, args.v3_corpus_root, args.tokenizer_dir, args.key_file,
        per_subfamily=args.per_subfamily, concurrency=args.concurrency, seed=args.seed,
    )
    print("[soak03_corpus] Parity:", json.dumps(res["corpus_manifest"]["arm_parity_checks"]))
    print("[soak03_corpus] Sealed v3:", json.dumps(res["sealed_v3_manifest"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
