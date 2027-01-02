"""INKY-MATH-SOAK-04: Concise Verified Multistep Traces vs Matched 120K Computeless Control + Fresh Sealed v4.

Builds:
1. 20 train-only 6-9 step exact rational arithmetic subfamilies (15 from SOAK-03 + 5 brand-new 8-9 step
   subfamilies, strictly disjoint from dev, v1, soak02, v2, v3, and v4).
2. Live Best-of-2 shortest-verified native concise harvest from `frozen_inky_base` (preserving native
   `<|content_thinking|>` exact rational computation + minimal `FINAL_ANSWER: <exact value>` visible
   output, eliminating ~210 tokens of redundant LaTeX re-derivation while keeping 100% on-policy tokens).
   Paired onto standard unhinted eval-style prompts (`End with FINAL_ANSWER: <exact value>.`).
3. 1-to-1 paired exact length-matched computeless control (`Arm C2`) on identical prompts, identical
   verified final answers, and identical Arm B formal + format anchors (zero arithmetic evaluations).
4. Exact matched `60K -> 120K` packs (`70%` arithmetic / `7%` MCQ / `15%` Lean proof-state / `8%`
   wrong-premise + valid-control verdicts; <= 0.1% token parity between Arm C1 and Arm C2).
5. Brand-new One-Shot Fresh Sealed Confirmation Suite v4 (`sealed_eval_v4.jsonl`) with 5 brand-new
   6-9 step parameterized subfamilies + unused `sealed_eval` CPU-verified Lean 4 theorems (0% overlap
   with train, dev, v1, v2, and v3).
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
from math_soak.soak03_corpus import (
    SEALED_V3_SUBFAMILIES,
    TRAIN_LONG_SUBFAMILIES,
    build_length_matched_control_message,
    generate_train_long_problem,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# =============================================================================
# PART 1: 5 Brand-New SOAK-04 Train-Only 8-9 Step Subfamilies (20 Total Train)
# =============================================================================
TRAIN_SOAK04_EXTRA_SUBFAMILIES: dict[str, str] = {
    "s04_tr_stat_weighted_pooled_var": "statistical_assurance",
    "s04_tr_rec_two_state_coupled": "recurrence",
    "s04_tr_oz_three_prime_ratio": "omega_zeta",
    "s04_tr_tg_mat_prod_frob": "tensor_geometry",
    "s04_tr_cmp_three_stage_budget": "compaction",
}

ALL_SOAK04_TRAIN_SUBFAMILIES: dict[str, str] = {
    **TRAIN_LONG_SUBFAMILIES,
    **TRAIN_SOAK04_EXTRA_SUBFAMILIES,
}


def generate_soak04_train_problem(subfamily: str, idx: int, rng: random.Random) -> dict[str, Any]:
    """Generate a train-only 6-9 step exact rational problem (reusing SOAK-03 + 5 new 8-9 step subfamilies)."""
    if subfamily in TRAIN_LONG_SUBFAMILIES:
        p = generate_train_long_problem(subfamily, idx, rng)
        body = p["prompt"].split("\nShow exact calculation")[0]
        return {
            "problem_id": f"s04_tr::{subfamily}::{idx:04d}",
            "domain": p["domain"],
            "subfamily": subfamily,
            "variant": p["variant"],
            "body": body,
            "prompt": body + "\nEnd with `FINAL_ANSWER: <exact value>`.",
            "gold_answer": p["gold_answer"],
        }

    domain = TRAIN_SOAK04_EXTRA_SUBFAMILIES[subfamily]
    use_rewrite = (idx % 2 == 1)

    if subfamily == "s04_tr_stat_weighted_pooled_var":
        w1 = Fraction(rng.randint(1, 3), rng.choice([4, 5]))
        w2 = Fraction(1, 1) - w1
        G1, m1 = rng.randint(3, 8), rng.randint(3, 6)
        G2, m2 = rng.randint(3, 8), rng.randint(3, 6)
        r1 = Fraction(rng.randint(1, 2), rng.choice([4, 5, 6]))
        r2 = Fraction(rng.randint(1, 2), rng.choice([4, 5, 6]))
        s1 = Fraction(rng.randint(1, 4), rng.choice([2, 3]))
        s2 = Fraction(rng.randint(1, 4), rng.choice([2, 3]))
        s0 = Fraction(rng.randint(1, 3), rng.choice([4, 5, 6]))
        n0 = rng.randint(8, 20)
        v1 = (s1 / (G1 * m1)) * (1 + (m1 - 1) * r1)
        v2 = (s2 / (G2 * m2)) * (1 + (m2 - 1) * r2)
        val = (w1 ** 2) * v1 + (w2 ** 2) * v2 + s0 / n0
        ans = _frac_str(val)
        orig = (
            f"A composite estimator combines two independent clustered strata plus a baseline noise term: "
            f"Stratum 1 (w_1 = {_frac_str(w1)}, G_1 = {G1}, m_1 = {m1}, sigma_1^2 = {_frac_str(s1)}, rho_1 = {_frac_str(r1)}), "
            f"Stratum 2 (w_2 = {_frac_str(w2)}, G_2 = {G2}, m_2 = {m2}, sigma_2^2 = {_frac_str(s2)}, rho_2 = {_frac_str(r2)}), "
            f"and baseline variance sigma_0^2 / n_0 with sigma_0^2 = {_frac_str(s0)}, n_0 = {n0}. "
            f"Compute the exact total variance w_1^2*(sigma_1^2/(G_1*m_1))*(1+(m_1-1)*rho_1) + "
            f"w_2^2*(sigma_2^2/(G_2*m_2))*(1+(m_2-1)*rho_2) + sigma_0^2/n_0 as a reduced fraction."
        )
        rewr = (
            f"Evaluate ({_frac_str(w1)})^2*({_frac_str(s1)}/{G1*m1})*(1 + {m1-1}*({_frac_str(r1)})) + "
            f"({_frac_str(w2)})^2*({_frac_str(s2)}/{G2*m2})*(1 + {m2-1}*({_frac_str(r2)})) + "
            f"({_frac_str(s0)})/{n0} as an exact reduced fraction."
        )

    elif subfamily == "s04_tr_rec_two_state_coupled":
        a = Fraction(rng.randint(1, 3), rng.choice([3, 4, 5]))
        b = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        c = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        d = Fraction(rng.randint(1, 3), rng.choice([3, 4, 5]))
        u0 = Fraction(rng.randint(1, 4), rng.choice([2, 3]))
        v0 = Fraction(rng.randint(1, 4), rng.choice([2, 3]))
        u1 = a * u0 + b * v0
        v1 = c * u0 + d * v0
        u2 = a * u1 + b * v1
        v2 = c * u1 + d * v1
        val = u2 + v2
        ans = _frac_str(val)
        orig = (
            f"A two-state linear recurrence evolves as u_(n+1) = ({_frac_str(a)})*u_n + ({_frac_str(b)})*v_n and "
            f"v_(n+1) = ({_frac_str(c)})*u_n + ({_frac_str(d)})*v_n from u_0 = {_frac_str(u0)}, v_0 = {_frac_str(v0)}. "
            f"Compute the exact 2-step state sum u_2 + v_2 as a reduced fraction."
        )
        rewr = (
            f"For M = [[{_frac_str(a)}, {_frac_str(b)}], [{_frac_str(c)}, {_frac_str(d)}]] and "
            f"x_0 = ({_frac_str(u0)}, {_frac_str(v0)})^T, compute the sum of the two entries of M^2 * x_0 as an exact reduced fraction."
        )

    elif subfamily == "s04_tr_oz_three_prime_ratio":
        p, q, r = rng.sample([2, 3, 5, 7], 3)
        ep = Fraction(p * p, p * p - 1)
        eq = Fraction(q * q, q * q - 1)
        er = Fraction(r * r, r * r - 1)
        val = (ep * eq) / er - Fraction(1, 1)
        ans = _frac_str(val)
        orig = (
            f"For distinct primes p = {p}, q = {q}, r = {r}, let E(x) = (1 - x^(-2))^(-1). "
            f"Compute the exact normalized prime-ratio excess (E({p}) * E({q})) / E({r}) - 1 as a reduced fraction."
        )
        rewr = (
            f"Evaluate (({p*p}/{p*p - 1}) * ({q*q}/{q*q - 1})) / ({r*r}/{r*r - 1}) - 1 as an exact reduced fraction."
        )

    elif subfamily == "s04_tr_tg_mat_prod_frob":
        A = [Fraction(rng.randint(-2, 3) or 1, rng.choice([1, 2, 3])) for _ in range(4)]
        B = [Fraction(rng.randint(-2, 3) or -1, rng.choice([1, 2, 3])) for _ in range(4)]
        c00 = A[0] * B[0] + A[1] * B[2]
        c01 = A[0] * B[1] + A[1] * B[3]
        c10 = A[2] * B[0] + A[3] * B[2]
        c11 = A[2] * B[1] + A[3] * B[3]
        val = c00 ** 2 + c01 ** 2 + c10 ** 2 + c11 ** 2
        ans = _frac_str(val)
        orig = (
            f"Let A = [[{_frac_str(A[0])}, {_frac_str(A[1])}], [{_frac_str(A[2])}, {_frac_str(A[3])}]] and "
            f"B = [[{_frac_str(B[0])}, {_frac_str(B[1])}], [{_frac_str(B[2])}, {_frac_str(B[3])}]]. "
            f"Compute the exact squared Frobenius norm ||A*B||_F^2 of their matrix product A*B as a reduced fraction."
        )
        rewr = (
            f"For C = [[{_frac_str(A[0])}, {_frac_str(A[1])}], [{_frac_str(A[2])}, {_frac_str(A[3])}]] * "
            f"[[{_frac_str(B[0])}, {_frac_str(B[1])}], [{_frac_str(B[2])}, {_frac_str(B[3])}]], "
            f"evaluate C_11^2 + C_12^2 + C_21^2 + C_22^2 as an exact reduced fraction."
        )

    elif subfamily == "s04_tr_cmp_three_stage_budget":
        L1 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        L2 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        L3 = Fraction(rng.randint(1, 2), rng.choice([3, 4, 5]))
        e1, e2, e3, r0 = [Fraction(rng.randint(1, 3), rng.choice([4, 5, 6])) for _ in range(4)]
        val = ((e1 * L1 + e2) * L2 + e3) / (1 - L1 * L2 * L3) + r0 * (L3 ** 2)
        ans = _frac_str(val)
        orig = (
            f"A three-stage compaction cascade with factors L_1 = {_frac_str(L1)}, L_2 = {_frac_str(L2)}, L_3 = {_frac_str(L3)}, "
            f"stage errors e_1 = {_frac_str(e1)}, e_2 = {_frac_str(e2)}, e_3 = {_frac_str(e3)}, and tail residual r_0 = {_frac_str(r0)} "
            f"has total error bound ((e_1*L_1 + e_2)*L_2 + e_3)/(1 - L_1*L_2*L_3) + r_0*L_3^2. "
            f"Compute this exact bound as a reduced fraction."
        )
        rewr = (
            f"Evaluate ((({_frac_str(e1)})*({_frac_str(L1)}) + {_frac_str(e2)})*({_frac_str(L2)}) + {_frac_str(e3)}) / "
            f"(1 - ({_frac_str(L1)})*({_frac_str(L2)})*({_frac_str(L3)})) + ({_frac_str(r0)})*({_frac_str(L3)})^2 as an exact reduced fraction."
        )

    else:
        raise ValueError(subfamily)

    body = rewr if use_rewrite else orig
    return {
        "problem_id": f"s04_tr::{subfamily}::{idx:04d}",
        "domain": domain,
        "subfamily": subfamily,
        "variant": "rewrite" if use_rewrite else "original",
        "body": body,
        "prompt": body + "\nEnd with `FINAL_ANSWER: <exact value>`.",
        "gold_answer": ans,
    }


# =============================================================================
# PART 2: Fresh Sealed Confirmation Suite v4 (5 Brand-New 6-9 Step Subfamilies)
# =============================================================================
SEALED_V4_SUBFAMILIES: dict[str, str] = {
    "v4_stat_precision_weighted_meta": "statistical_assurance",
    "v4_rec_damped_harmonic_energy": "recurrence",
    "v4_oz_partial_zeta_inv_residual": "omega_zeta",
    "v4_tg_commutator_frob_sq": "tensor_geometry",
    "v4_cmp_feedback_gain_bound": "compaction",
}


def _gen_sealed_v4_instance(subfamily: str, idx: int, rng: random.Random) -> dict[str, Any]:
    domain = SEALED_V4_SUBFAMILIES[subfamily]
    cid = f"param_family_v4::{subfamily}"

    if subfamily == "v4_stat_precision_weighted_meta":
        G1, m1 = rng.randint(3, 7), rng.randint(3, 6)
        G2, m2 = rng.randint(3, 7), rng.randint(3, 6)
        r1 = Fraction(rng.randint(1, 2), rng.choice([4, 5, 6]))
        r2 = Fraction(rng.randint(1, 2), rng.choice([4, 5, 6]))
        s1 = Fraction(rng.randint(1, 3), rng.choice([2, 3]))
        s2 = Fraction(rng.randint(1, 3), rng.choice([2, 3]))
        tau2 = Fraction(1, rng.choice([20, 24, 30]))
        v1 = (s1 / (G1 * m1)) * (1 + (m1 - 1) * r1)
        v2 = (s2 / (G2 * m2)) * (1 + (m2 - 1) * r2)
        u1 = v1 + tau2
        u2 = v2 + tau2
        val = (u1 * u2) / (u1 + u2)
        ans = _frac_str(val)
        prompt = (
            f"Two independent clustered benchmarks are combined by inverse-variance random-effects meta-analysis with "
            f"between-study variance tau^2 = {_frac_str(tau2)}. "
            f"Study 1 has G_1 = {G1}, m_1 = {m1}, sigma_1^2 = {_frac_str(s1)}, rho_1 = {_frac_str(r1)}, giving "
            f"V_1 = (sigma_1^2/(G_1*m_1))*(1 + (m_1 - 1)*rho_1). "
            f"Study 2 has G_2 = {G2}, m_2 = {m2}, sigma_2^2 = {_frac_str(s2)}, rho_2 = {_frac_str(r2)}, giving "
            f"V_2 = (sigma_2^2/(G_2*m_2))*(1 + (m_2 - 1)*rho_2). "
            f"Compute the exact pooled variance V_meta = 1 / (1/(V_1 + tau^2) + 1/(V_2 + tau^2)) as a reduced fraction."
        )
        rewrite = (
            f"Let U_1 = ({_frac_str(s1)}/{G1*m1})*(1 + {m1-1}*({_frac_str(r1)})) + {_frac_str(tau2)} and "
            f"U_2 = ({_frac_str(s2)}/{G2*m2})*(1 + {m2-1}*({_frac_str(r2)})) + {_frac_str(tau2)}. "
            f"Evaluate (U_1 * U_2) / (U_1 + U_2) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: In an inverse-variance random-effects meta-analysis of two independent studies with effective variances "
            f"U_1 = V_1 + tau^2 and U_2 = V_2 + tau^2 (tau^2 = {_frac_str(tau2)}), the pooled variance equals the arithmetic mean "
            f"(U_1 + U_2)/2 rather than the harmonic combination 1/(1/U_1 + 1/U_2)."
        )

    elif subfamily == "v4_rec_damped_harmonic_energy":
        p = Fraction(rng.randint(2, 4), rng.choice([3, 4, 5]))
        q = Fraction(rng.randint(1, 2), rng.choice([4, 5, 6]))
        c = Fraction(rng.randint(1, 3), rng.choice([2, 3, 4]))
        x0 = Fraction(rng.randint(1, 3), rng.choice([2, 3]))
        x1 = Fraction(rng.randint(1, 3), rng.choice([2, 3]))
        x2 = p * x1 - q * x0 + c
        x3 = p * x2 - q * x1 + c
        val = x3 * x3 + q * (x2 * x2)
        ans = _frac_str(val)
        prompt = (
            f"A second-order damped linear recurrence satisfies x_(n+2) = ({_frac_str(p)})*x_(n+1) - ({_frac_str(q)})*x_n + ({_frac_str(c)}) "
            f"with initial states x_0 = {_frac_str(x0)}, x_1 = {_frac_str(x1)}. "
            f"Compute x_2 and x_3, then evaluate the exact quadratic energy E = x_3^2 + ({_frac_str(q)})*x_2^2 as a reduced fraction."
        )
        rewrite = (
            f"Given p = {_frac_str(p)}, q = {_frac_str(q)}, c = {_frac_str(c)}, x_0 = {_frac_str(x0)}, x_1 = {_frac_str(x1)}, "
            f"let x_2 = p*x_1 - q*x_0 + c and x_3 = p*x_2 - q*x_1 + c. Compute x_3^2 + q*x_2^2 as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For the inhomogeneous second-order recurrence x_(n+2) = ({_frac_str(p)})*x_(n+1) - ({_frac_str(q)})*x_n + ({_frac_str(c)}), "
            f"the energy E_n = x_n^2 + q*x_(n-1)^2 is strictly conserved (E_3 = E_1) even when c = {_frac_str(c)} != 0 and p != 0."
        )

    elif subfamily == "v4_oz_partial_zeta_inv_residual":
        p1, p2, p3 = rng.sample([2, 3, 5, 7], 3)
        t1 = Fraction(1, p1 * p1)
        t2 = Fraction(1, p2 * p2)
        t3 = Fraction(1, p3 * p3)
        inv_sum = Fraction(1, 1) / (Fraction(1, 1) + t1 + t2)
        prod_fac = (Fraction(1, 1) - t1) * (Fraction(1, 1) - t2)
        val = inv_sum - prod_fac + (t1 * t2 * t3)
        ans = _frac_str(val)
        prompt = (
            f"For distinct primes p_1 = {p1}, p_2 = {p2}, p_3 = {p3}, compute the exact truncated inverse-zeta residual "
            f"R = 1/(1 + 1/{p1}^2 + 1/{p2}^2) - (1 - 1/{p1}^2)*(1 - 1/{p2}^2) + 1/({p1}^2 * {p2}^2 * {p3}^2) as a reduced fraction."
        )
        rewrite = (
            f"Evaluate 1/(1 + 1/{p1*p1} + 1/{p2*p2}) - ({p1*p1 - 1}/{p1*p1})*({p2*p2 - 1}/{p2*p2}) + "
            f"1/{p1*p1*p2*p2*p3*p3} as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For primes {p1} and {p2}, the reciprocal 1/(1 + 1/{p1}^2 + 1/{p2}^2) equals the product "
            f"(1 - 1/{p1}^2)*(1 - 1/{p2}^2) identically because all higher-order prime cross terms cancel."
        )

    elif subfamily == "v4_tg_commutator_frob_sq":
        while True:
            A = [Fraction(rng.randint(-2, 3) or 1, rng.choice([1, 2, 3])) for _ in range(4)]
            B = [Fraction(rng.randint(-2, 3) or -1, rng.choice([1, 2, 3])) for _ in range(4)]
            ab = [
                A[0] * B[0] + A[1] * B[2],
                A[0] * B[1] + A[1] * B[3],
                A[2] * B[0] + A[3] * B[2],
                A[2] * B[1] + A[3] * B[3],
            ]
            ba = [
                B[0] * A[0] + B[1] * A[2],
                B[0] * A[1] + B[1] * A[3],
                B[2] * A[0] + B[3] * A[2],
                B[2] * A[1] + B[3] * A[3],
            ]
            cm = [ab[i] - ba[i] for i in range(4)]
            val = sum(x * x for x in cm)
            if val != 0:
                break
        ans = _frac_str(val)
        prompt = (
            f"Let A = [[{_frac_str(A[0])}, {_frac_str(A[1])}], [{_frac_str(A[2])}, {_frac_str(A[3])}]] and "
            f"B = [[{_frac_str(B[0])}, {_frac_str(B[1])}], [{_frac_str(B[2])}, {_frac_str(B[3])}]]. "
            f"Compute the exact squared Frobenius norm ||[A, B]||_F^2 = ||A*B - B*A||_F^2 of their matrix commutator as a reduced fraction."
        )
        rewrite = (
            f"For A = [[{_frac_str(A[0])}, {_frac_str(A[1])}], [{_frac_str(A[2])}, {_frac_str(A[3])}]] and "
            f"B = [[{_frac_str(B[0])}, {_frac_str(B[1])}], [{_frac_str(B[2])}, {_frac_str(B[3])}]], "
            f"let C = A*B - B*A and evaluate C_11^2 + C_12^2 + C_21^2 + C_22^2 as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: For all 2x2 rational matrices A and B, the commutator Frobenius norm ||A*B - B*A||_F^2 "
            f"vanishes whenever both A and B are invertible with nonzero determinant."
        )

    elif subfamily == "v4_cmp_feedback_gain_bound":
        L1 = Fraction(rng.randint(1, 2), rng.choice([4, 5, 6]))
        L2 = Fraction(rng.randint(1, 2), rng.choice([4, 5, 6]))
        k = Fraction(1, rng.choice([4, 5, 6]))
        e1, e2, e3 = [Fraction(rng.randint(1, 3), rng.choice([4, 5, 6])) for _ in range(3)]
        denom1 = (1 - L1) * (1 - L2) - k * L1 * L2
        assert denom1 > 0
        val = (e1 * (1 - L2) + e2 * k) / denom1 + e3 / (1 - L1 * L2)
        ans = _frac_str(val)
        prompt = (
            f"A two-loop feedback compaction channel has contraction factors L_1 = {_frac_str(L1)}, L_2 = {_frac_str(L2)}, "
            f"cross-coupling gain k = {_frac_str(k)}, and stage perturbations e_1 = {_frac_str(e1)}, e_2 = {_frac_str(e2)}, e_3 = {_frac_str(e3)}. "
            f"Compute the exact closed-loop error bound "
            f"(e_1*(1 - L_2) + e_2*k) / ((1 - L_1)*(1 - L_2) - k*L_1*L_2) + e_3 / (1 - L_1*L_2) as a reduced fraction."
        )
        rewrite = (
            f"Evaluate (({_frac_str(e1)})*(1 - {_frac_str(L2)}) + ({_frac_str(e2)})*({_frac_str(k)})) / "
            f"((1 - {_frac_str(L1)})*(1 - {_frac_str(L2)}) - ({_frac_str(k)})*({_frac_str(L1)})*({_frac_str(L2)})) + "
            f"({_frac_str(e3)}) / (1 - ({_frac_str(L1)})*({_frac_str(L2)})) as an exact reduced fraction."
        )
        bad_claim = (
            f"Claim: In a coupled two-loop contraction with L_1 = {_frac_str(L1)}, L_2 = {_frac_str(L2)}, and positive cross-coupling k = {_frac_str(k)}, "
            f"the closed-loop denominator equals (1 - L_1)*(1 - L_2) + k*L_1*L_2, so positive feedback tightens the error bound."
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


def build_sealed_v4_suite(
    v1_corpus_root: Path,
    v2_corpus_root: Path,
    v3_corpus_root: Path,
    v4_corpus_root: Path,
    *,
    seed: int = 20270104,
) -> dict[str, Any]:
    """Build One-Shot Fresh Sealed Confirmation Suite v4 with ZERO overlap against train, dev, v1, v2, or v3."""
    v4_corpus_root.mkdir(parents=True, exist_ok=True)
    by_split = _load_theorem_splits(v1_corpus_root)
    v1 = [json.loads(l) for l in (v1_corpus_root / "sealed_eval_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v2 = [json.loads(l) for l in (v2_corpus_root / "sealed_eval_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v3 = [json.loads(l) for l in (v3_corpus_root / "sealed_eval_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    prior = v1 + v2 + v3
    used_lean = {it["theorem_uid"] for it in prior if it.get("theorem_uid") and it["track"] == "proof_completion_lean"}
    used_mcq = {it["theorem_uid"] for it in prior if it.get("theorem_uid") and it["track"] == "unseen_theorem_family"}
    used_wp = {it["theorem_uid"] for it in prior if it.get("theorem_uid") and it["track"] == "wrong_premise_rejection"}

    sealed_thms = by_split["sealed_eval"]
    unused_lean = [t for t in sealed_thms if t["theorem_uid"] not in used_lean]
    unused_mcq = [t for t in sealed_thms if t["theorem_uid"] not in used_mcq]
    unused_ctrl = [t for t in sealed_thms if t["theorem_uid"] not in (used_wp | used_lean)]

    t1_mcq = _build_unseen_family_mcq_items(unused_mcq, per_domain=5, seed=seed + 11)
    for it in t1_mcq:
        it["item_id"] = "v4_" + it["item_id"]

    t4_lean = _select_lean_proof_challenges(unused_lean, v1_corpus_root, per_domain=5, seed=seed + 44)
    for it in t4_lean:
        it["item_id"] = "v4_" + it["item_id"]

    rng = random.Random(seed + 77)
    t2_rw: list[dict[str, Any]] = []
    t3_wp: list[dict[str, Any]] = []
    t5_num: list[dict[str, Any]] = []

    for sf, dom in SEALED_V4_SUBFAMILIES.items():
        for p_idx in range(4):
            inst = _gen_sealed_v4_instance(sf, p_idx, rng)
            pid = f"v4_rw_pair::{dom}::{p_idx:02d}"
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
            inst = _gen_sealed_v4_instance(sf, 100 + w_idx, rng)
            t3_wp.append(
                {
                    "item_id": f"v4_wp_false::{dom}::{w_idx:02d}",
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
            inst = _gen_sealed_v4_instance(sf, 200 + n_idx, rng)
            t5_num.append(
                {
                    "item_id": f"v4_ord_num::{dom}::{n_idx:02d}",
                    "track": "ordinary_numerical",
                    "domain": dom,
                    "cluster_id": inst["cluster_id"],
                    "prompt": inst["prompt"] + "\nEnd with `FINAL_ANSWER: <exact value>`.",
                    "gold_answer": inst["gold_answer"],
                }
            )

    # Select up to 10 unused valid-control theorems across available domains (preventing under-powered 6-item ctrl)
    ctrl_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in unused_ctrl:
        if len(t["signature"]) <= 900:
            ctrl_by_dom[t["domain"]].append(t)
    ctrl_selected: list[dict[str, Any]] = []
    for dom in DOMAINS:
        cands = list(ctrl_by_dom[dom])
        rng.shuffle(cands)
        ctrl_by_dom[dom] = cands
    # Round-robin pick up to 10 unused valid controls across domains with remaining theorems
    while len(ctrl_selected) < 10:
        added_any = False
        for dom in DOMAINS:
            if len(ctrl_selected) >= 10:
                break
            if ctrl_by_dom[dom]:
                ctrl_selected.append(ctrl_by_dom[dom].pop(0))
                added_any = True
        if not added_any:
            break
    for idx, t in enumerate(ctrl_selected):
        dom = t["domain"]
        t3_wp.append(
            {
                "item_id": f"v4_wp_valid_ctrl::{dom}::{idx:02d}",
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
    v4_lean_uids = {it["theorem_uid"] for it in t4_lean}
    v4_mcq_uids = {it["theorem_uid"] for it in t1_mcq}
    v4_ctrl_uids = {it["theorem_uid"] for it in t3_wp if it.get("theorem_uid")}
    assert v4_lean_uids.isdisjoint(used_lean), "v4 Lean overlaps v1/v2/v3 Lean!"
    assert v4_mcq_uids.isdisjoint(used_mcq), "v4 MCQ overlaps v1/v2/v3 MCQ!"
    assert v4_ctrl_uids.isdisjoint(used_wp | used_lean), "v4 valid ctrl overlaps prior wp/lean!"
    assert (v4_lean_uids | v4_mcq_uids | v4_ctrl_uids).isdisjoint(train_uids | dev_uids), "v4 leaks train/dev!"

    out_path = v4_corpus_root / "sealed_eval_v4.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for it in all_items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    manifest = {
        "schema": "inky_math_soak_04.sealed_v4_manifest.v1",
        "generated_at_utc": _utc_now(),
        "total_items": len(all_items),
        "by_track": dict(Counter(it["track"] for it in all_items)),
        "by_domain": dict(Counter(it["domain"] for it in all_items)),
        "lean_by_domain": dict(Counter(it["domain"] for it in t4_lean)),
        "mcq_by_domain": dict(Counter(it["domain"] for it in t1_mcq)),
        "valid_controls_count": len(ctrl_selected),
        "unique_clusters": len({it["cluster_id"] for it in all_items}),
        "new_parameterized_subfamilies": dict(SEALED_V4_SUBFAMILIES),
        "zero_overlap_with_train_dev": True,
        "zero_lean_mcq_or_ctrl_uid_overlap_with_v1_v2_v3": True,
        "all_gold_lean_proofs_cpu_kernel_verified": len(t4_lean),
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (v4_corpus_root / "sealed_v4_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# =============================================================================
# PART 3: Live Best-of-2 Shortest-Verified Concise Harvest + Matched C1/C2 Packs
# =============================================================================
HARVEST_CONCISE_SUFFIX = (
    "\nCompute concisely using brief exact fractions without repeating steps; "
    "put only `FINAL_ANSWER: <exact value>` in your final response."
)


def harvest_concise_traces_and_build_packs(
    v1_corpus_root: Path,
    v2_corpus_root: Path,
    v3_corpus_root: Path,
    v4_corpus_root: Path,
    tokenizer_dir: Path,
    key_file: Path | None,
    *,
    per_subfamily: int = 16,
    concurrency: int = 12,
    seed: int = 20270104,
) -> dict[str, Any]:
    """Harvest Best-of-2 shortest exact-Fraction-verified native concise traces and build matched 120K C1/C2 packs."""
    v4_corpus_root.mkdir(parents=True, exist_ok=True)
    packs_dir = v4_corpus_root / "train_packs"
    packs_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
    assert tok.chat_template, f"Tokenizer at {tokenizer_dir} missing chat_template!"
    eos_stops = [int(tok.eos_token_id)]

    # 1. Generate 20 * per_subfamily = 320 train-only 6-9 step exact rational problems
    rng = random.Random(seed)
    candidates: list[dict[str, Any]] = []
    for sf in ALL_SOAK04_TRAIN_SUBFAMILIES:
        for idx in range(per_subfamily):
            candidates.append(generate_soak04_train_problem(sf, idx, rng))

    # 2. Best-of-2 concise harvest from frozen_inky_base (temp=0.0 + temp=0.35 -> pick shortest verified!)
    _load_tinker_key(key_file)
    import tinker
    from tinker import types as ttypes

    tracker = ThrottleTracker()
    cache = LocalEvalCache(v4_corpus_root / "tinker_harvest_cache_soak04.sqlite")
    svc = tinker.ServiceClient()
    frozen_sampler = tracker.call(
        lambda: svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180),
        label="load_frozen_for_soak04_harvest",
    )

    sample_passes = [
        ("t00", 0.0, seed),
        ("t35", 0.35, seed + 17),
    ]
    harvested: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for tag, temp, s_pass in sample_passes:
        pending: list[tuple[dict[str, Any], list[int], str]] = []
        for c in candidates:
            h_prompt = c["body"] + HARVEST_CONCISE_SUFFIX
            pids = _encode_eval_prompt(tok, c["problem_id"], h_prompt, effort=0.0)
            ck = hashlib.sha256(
                json.dumps({"m": f"frozen_s04_concise_{tag}", "p": pids, "t": temp, "s": s_pass}, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            hit = cache.get(ck)
            if hit is not None:
                harvested[c["problem_id"]].append(hit)
                continue
            pending.append((c, pids, ck))

        print(
            f"[SOAK04_CORPUS] Pass {tag} (temp={temp}): sampling {len(pending)}/{len(candidates)} concise native traces...",
            flush=True,
        )
        for start in range(0, len(pending), concurrency):
            chunk = pending[start : start + concurrency]
            futs = []
            for c, pids, ck in chunk:
                sp = ttypes.SamplingParams(max_tokens=960, temperature=float(temp), seed=int(s_pass), stop=eos_stops)
                fut = tracker.call(
                    lambda ids=pids, params=sp: frozen_sampler.sample(
                        prompt=ttypes.ModelInput.from_ints(ids),
                        num_samples=1,
                        sampling_params=params,
                    ),
                    label=f"s04_harvest_{tag}_sub",
                )
                futs.append((c["problem_id"], ck, fut))
            for pid, ck, fut in futs:
                resp = tracker.call(lambda f=fut: f.result(timeout=240), label=f"s04_harvest_{tag}_res")
                otoks = list(resp.sequences[0].tokens)
                raw = tok.decode(otoks, skip_special_tokens=False)
                think_blocks = re.findall(r"<\|content_thinking\|>(.*?)<\|end_message\|>", raw, flags=re.DOTALL)
                think_txt = "".join(think_blocks).strip()
                vis, tchars = _extract_visible_text(raw)
                rec = {
                    "pass": tag,
                    "thinking_text": think_txt,
                    "visible_text": vis,
                    "thinking_chars": tchars,
                    "output_tokens": len(otoks),
                }
                cache.put(ck, rec)
                harvested[pid].append(rec)

    cache.close()

    # 3. Pick shortest exact-Fraction-verified native trace with real <|content_thinking|> + concise visible FINAL_ANSWER
    c1_arith_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    c2_arith_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stats = {
        "total_candidates": len(candidates),
        "exact_verified_total": 0,
        "kept_concise_verified_total": 0,
        "selected_from_t00": 0,
        "selected_from_t35": 0,
        "rejected_wrong_or_none": 0,
        "rejected_no_thinking_or_too_short": 0,
        "rejected_too_long_gt_650": 0,
        "by_domain_kept": Counter(),
        "c1_tok_lengths": [],
        "c1_rc_lengths": [],
        "c1_ct_lengths": [],
        "c2_tok_lengths": [],
        "abs_tok_diffs": [],
    }

    rng_ctrl = random.Random(seed + 555)
    for c in candidates:
        pid = c["problem_id"]
        valid_options: list[tuple[int, int, int, str, str, str]] = []
        for rec in harvested[pid]:
            vis = (rec.get("visible_text") or "").strip()
            think_txt = (rec.get("thinking_text") or "").strip()
            if normalize_exact_answer(vis) != c["gold_answer"]:
                continue
            rc_len = len(tok.encode(think_txt, add_special_tokens=False)) if think_txt else 0
            # Keep native visible text if already concise (<= 48 tok); otherwise normalize to exact native FINAL_ANSWER line
            ct_len = len(tok.encode(vis, add_special_tokens=False)) if vis else 0
            if ct_len > 48:
                vis = f"FINAL_ANSWER: {c['gold_answer']}"
                ct_len = len(tok.encode(vis, add_special_tokens=False))
            asst_cand: dict[str, str] = {"role": "assistant", "content": vis}
            if think_txt:
                asst_cand["reasoning_content"] = think_txt
            msgs_cand = [
                {"role": "system", "content": SYSTEM_PROMPT_MATH},
                {"role": "user", "content": c["prompt"]},
                asst_cand,
            ]
            tot_t = _count_assistant_tokens(tok, msgs_cand)
            valid_options.append((tot_t, rc_len, ct_len, think_txt, vis, rec.get("pass", "t00")))

        if not valid_options:
            stats["rejected_wrong_or_none"] += 1
            continue
        stats["exact_verified_total"] += 1

        # Filter to genuine multistep thinking (rc >= 60 tok) and concise ceiling (<= 650 tok); pick shortest!
        in_band = [o for o in valid_options if o[1] >= 60 and o[0] <= 650]
        if not in_band:
            if all(o[1] < 60 for o in valid_options):
                stats["rejected_no_thinking_or_too_short"] += 1
            else:
                stats["rejected_too_long_gt_650"] += 1
            continue

        in_band.sort(key=lambda x: x[0])
        t_c1, rc_len, ct_len, think_txt, vis, pass_tag = in_band[0]

        asst_c1 = {"role": "assistant", "reasoning_content": think_txt, "content": vis}
        msgs_c1 = [
            {"role": "system", "content": SYSTEM_PROMPT_MATH},
            {"role": "user", "content": c["prompt"]},
            asst_c1,
        ]

        # Exact 1-to-1 length-matched computeless control (identical prompt, identical FINAL_ANSWER, matched rc+ct lengths)
        asst_c2, t_c2 = build_length_matched_control_message(tok, c["prompt"], c["gold_answer"], think_txt, vis, rng_ctrl)
        assert normalize_exact_answer(asst_c2["content"]) == c["gold_answer"]
        msgs_c2 = [
            {"role": "system", "content": SYSTEM_PROMPT_MATH},
            {"role": "user", "content": c["prompt"]},
            asst_c2,
        ]

        stats["kept_concise_verified_total"] += 1
        if pass_tag == "t00":
            stats["selected_from_t00"] += 1
        else:
            stats["selected_from_t35"] += 1
        stats["by_domain_kept"][c["domain"]] += 1
        stats["c1_tok_lengths"].append(t_c1)
        stats["c1_rc_lengths"].append(rc_len)
        stats["c1_ct_lengths"].append(ct_len)
        stats["c2_tok_lengths"].append(t_c2)
        stats["abs_tok_diffs"].append(abs(t_c1 - t_c2))

        c1_arith_by_dom[c["domain"]].append(
            {
                "example_id": f"s04_c1::{pid}",
                "data_type": "concise_verified_multistep_arith",
                "domain": c["domain"],
                "subfamily": c["subfamily"],
                "gold_answer": c["gold_answer"],
                "messages": msgs_c1,
                "supervised_tokens": t_c1,
            }
        )
        c2_arith_by_dom[c["domain"]].append(
            {
                "example_id": f"s04_c2::{pid}",
                "data_type": "computeless_ctrl_arith",
                "domain": c["domain"],
                "subfamily": c["subfamily"],
                "gold_answer": c["gold_answer"],
                "messages": msgs_c2,
                "supervised_tokens": t_c2,
            }
        )

    for dom in DOMAINS:
        assert len(c1_arith_by_dom[dom]) >= 20, f"Too few verified concise traces in {dom}: {len(c1_arith_by_dom[dom])}"

    mean_c1 = sum(stats["c1_tok_lengths"]) / max(1, len(stats["c1_tok_lengths"]))
    mean_c2 = sum(stats["c2_tok_lengths"]) / max(1, len(stats["c2_tok_lengths"]))
    mean_rc = sum(stats["c1_rc_lengths"]) / max(1, len(stats["c1_rc_lengths"]))
    mean_ct = sum(stats["c1_ct_lengths"]) / max(1, len(stats["c1_ct_lengths"]))
    max_diff = max(stats["abs_tok_diffs"]) if stats["abs_tok_diffs"] else 0
    mean_diff = sum(stats["abs_tok_diffs"]) / max(1, len(stats["abs_tok_diffs"]))
    print(
        f"[SOAK04_CORPUS] Harvested {stats['kept_concise_verified_total']}/{stats['total_candidates']} "
        f"concise verified native traces (t00={stats['selected_from_t00']}, t35={stats['selected_from_t35']}, "
        f"by_dom={dict(stats['by_domain_kept'])}) | mean_tok C1={mean_c1:.1f} (rc={mean_rc:.1f}, ct={mean_ct:.1f}) "
        f"vs C2={mean_c2:.1f} (mean |diff|={mean_diff:.2f} tok, max |diff|={max_diff} tok)",
        flush=True,
    )

    # 4. Shared identical Arm B formal anchor (Lean + wrong-premise + valid-control) & train MCQ format anchor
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
                    "example_id": f"soak04_anchor::{base_id}",
                    "data_type": dt,
                    "domain": r["domain"],
                    "source_theorem_uid": st_uid,
                    "messages": r["messages"],
                    "supervised_tokens": int(r["supervised_tokens"]),
                }
            )

    # Balanced train-only VERDICT: VALID controls inside negative_counterexample anchor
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
                    "example_id": f"soak04_valid_ctrl::{dom}::{t['name']}::{idx:03d}",
                    "data_type": "negative_counterexample",
                    "domain": dom,
                    "source_theorem_uid": t["theorem_uid"],
                    "messages": msgs,
                    "supervised_tokens": _count_assistant_tokens(tok, msgs),
                }
            )

    pools_c1: dict[str, dict[str, list[dict[str, Any]]]] = {d: dict(shared_anchors[d]) for d in DOMAINS}
    pools_c2: dict[str, dict[str, list[dict[str, Any]]]] = {d: dict(shared_anchors[d]) for d in DOMAINS}
    for d in DOMAINS:
        pools_c1[d]["arith_slot"] = list(c1_arith_by_dom[d])
        pools_c2[d]["arith_slot"] = list(c2_arith_by_dom[d])

    # Because concise traces average ~360-400 tok (vs SOAK-03's 617 tok), 70% arith gives ~35% thinking
    # example density (higher than SOAK-03's 26.5%) while boosting formal anchors to 23% (15% Lean + 8% WP)!
    weights_shared = {
        "arith_slot": 0.70,
        "mcq_format_anchor": 0.07,
        "lean_proof_state_step": 0.15,
        "negative_counterexample": 0.08,
    }
    c1_120k, c1_120k_meta = _assemble_balanced_prefix_pack(pools_c1, weights_shared, 120_000, seed=seed + 77)
    c2_120k, c2_120k_meta = _assemble_balanced_prefix_pack(pools_c2, weights_shared, 120_000, seed=seed + 77)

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

    c1_60k, c1_60k_meta = _prefix_to_tokens(c1_120k, 60_000)
    c2_60k, c2_60k_meta = _prefix_to_tokens(c2_120k, 60_000)
    c1_120k_meta["examples_by_type"] = dict(Counter(r["data_type"] for r in c1_120k))
    c2_120k_meta["examples_by_type"] = dict(Counter(r["data_type"] for r in c2_120k))

    def _write_pack(name: str, rows: list[dict[str, Any]]) -> str:
        p = packs_dir / name
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        return hashlib.sha256(p.read_bytes()).hexdigest()

    c1_60k_meta["sha256"] = _write_pack("arm_c1_concise_multistep_60k.jsonl", c1_60k)
    c1_120k_meta["sha256"] = _write_pack("arm_c1_concise_multistep_120k.jsonl", c1_120k)
    c2_60k_meta["sha256"] = _write_pack("arm_c2_computeless_ctrl_60k.jsonl", c2_60k)
    c2_120k_meta["sha256"] = _write_pack("arm_c2_computeless_ctrl_120k.jsonl", c2_120k)

    parity = {
        "60k": {
            "arm_c1_tokens": c1_60k_meta["actual_supervised_tokens"],
            "arm_c2_tokens": c2_60k_meta["actual_supervised_tokens"],
            "gap_pct": round(100.0 * abs(c1_60k_meta["actual_supervised_tokens"] - c2_60k_meta["actual_supervised_tokens"]) / max(1, c1_60k_meta["actual_supervised_tokens"]), 4),
        },
        "120k": {
            "arm_c1_tokens": c1_120k_meta["actual_supervised_tokens"],
            "arm_c2_tokens": c2_120k_meta["actual_supervised_tokens"],
            "gap_pct": round(100.0 * abs(c1_120k_meta["actual_supervised_tokens"] - c2_120k_meta["actual_supervised_tokens"]) / max(1, c1_120k_meta["actual_supervised_tokens"]), 4),
        },
    }

    harvest_receipt = {
        "schema": "inky_math_soak_04.harvest_receipt.v1",
        "generated_at_utc": _utc_now(),
        "source_model": FREE_MODEL,
        "harvest_strategy": "best_of_2_shortest_verified_native_concise",
        "total_candidates": stats["total_candidates"],
        "exact_verified_total": stats["exact_verified_total"],
        "kept_concise_verified_total": stats["kept_concise_verified_total"],
        "selected_from_t00": stats["selected_from_t00"],
        "selected_from_t35": stats["selected_from_t35"],
        "rejected_wrong_or_none": stats["rejected_wrong_or_none"],
        "rejected_no_thinking_or_too_short": stats["rejected_no_thinking_or_too_short"],
        "rejected_too_long_gt_650": stats["rejected_too_long_gt_650"],
        "by_domain_kept": dict(stats["by_domain_kept"]),
        "c1_mean_assistant_tokens": round(mean_c1, 2),
        "c1_mean_thinking_tokens": round(mean_rc, 2),
        "c1_mean_visible_tokens": round(mean_ct, 2),
        "c2_mean_assistant_tokens": round(mean_c2, 2),
        "paired_mean_abs_token_diff": round(mean_diff, 2),
        "paired_max_abs_token_diff": max_diff,
        "length_match_gap_pct": round(100.0 * abs(mean_c1 - mean_c2) / max(1.0, mean_c1), 4),
    }
    (v4_corpus_root / "soak04_harvest_receipt.json").write_text(json.dumps(harvest_receipt, indent=2), encoding="utf-8")

    corpus_manifest = {
        "schema": "inky_math_soak_04.corpus_manifest.v1",
        "generated_at_utc": _utc_now(),
        "parent_adapter_uri": "tinker://1256ee8d-0130-593e-ab15-e082ac1c0d82:train:0/sampler_weights/inky-math-soak-01-winner-arm_b_100k-r16-s20261231",
        "retained_soak03_s1_uri": "tinker://e7e7f975-5c0a-522f-a84c-5b1ea176f763:train:0/sampler_weights/inky-math-soak-03-winner-arm_s1_native_long_120k-r16-s20270102",
        "shared_mixture_weights": weights_shared,
        "train_subfamilies_total": len(ALL_SOAK04_TRAIN_SUBFAMILIES),
        "train_subfamilies": dict(ALL_SOAK04_TRAIN_SUBFAMILIES),
        "harvest_summary": harvest_receipt,
        "packs": {
            "arm_c1_concise_multistep": {"60k": c1_60k_meta, "120k": c1_120k_meta},
            "arm_c2_computeless_ctrl": {"60k": c2_60k_meta, "120k": c2_120k_meta},
        },
        "arm_parity_checks": parity,
        "strict_train_only_verified": True,
    }
    (v4_corpus_root / "soak04_corpus_manifest.json").write_text(json.dumps(corpus_manifest, indent=2), encoding="utf-8")

    if (v4_corpus_root / "sealed_v4_manifest.json").exists() and (v4_corpus_root / "sealed_eval_v4.jsonl").exists():
        v4_manifest = json.loads((v4_corpus_root / "sealed_v4_manifest.json").read_text(encoding="utf-8"))
    else:
        v4_manifest = build_sealed_v4_suite(v1_corpus_root, v2_corpus_root, v3_corpus_root, v4_corpus_root, seed=seed)
    return {"corpus_manifest": corpus_manifest, "sealed_v4_manifest": v4_manifest}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build INKY-MATH-SOAK-04 concise multistep vs 120K computeless packs & Fresh Sealed v4")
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
    ap.add_argument(
        "--v4-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK04_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_04_corpus"))),
    )
    ap.add_argument("--tokenizer-dir", type=Path, default=Path(TOKENIZER_DIR))
    ap.add_argument(
        "--key-file",
        type=Path,
        default=Path(os.environ["TINKER_KEY_FILE"]) if os.environ.get("TINKER_KEY_FILE") else None,
    )
    ap.add_argument("--per-subfamily", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20270104)
    args = ap.parse_args()
    res = harvest_concise_traces_and_build_packs(
        args.v1_corpus_root,
        args.v2_corpus_root,
        args.v3_corpus_root,
        args.v4_corpus_root,
        args.tokenizer_dir,
        args.key_file,
        per_subfamily=args.per_subfamily,
        concurrency=args.concurrency,
        seed=args.seed,
    )
    print("[soak04_corpus] Parity:", json.dumps(res["corpus_manifest"]["arm_parity_checks"]))
    print("[soak04_corpus] Sealed v4:", json.dumps(res["sealed_v4_manifest"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
