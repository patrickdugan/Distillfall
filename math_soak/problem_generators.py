"""Fresh parameterized verified math problems, equivalent rewrites, and wrong-premise counterexamples.

All answers are computed via exact Python integer/Fraction arithmetic (zero float drift).
Sub-families and parameter seeds are strictly partitioned across train / dev / sealed_eval.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from fractions import Fraction
from typing import Any


def _frac_str(f: Fraction) -> str:
    f = Fraction(f)
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"


def _gcd(a: int, b: int) -> int:
    return math.gcd(abs(a), abs(b))


def _extract_last_boxed(text: str) -> str | None:
    """Extract the balanced-brace contents of the last \\boxed{...} occurrence."""
    idx = text.rfind(r"\boxed{")
    if idx < 0:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
        i += 1
    return None


def normalize_exact_answer(text: str) -> str | None:
    """Parse a canonical integer, rational `p/q`, or boolean/verdict token from model output."""
    if not text:
        return None
    s = text.strip()
    m_ans = re.search(r"(?:FINAL_ANSWER|ANSWER)\s*:\s*([^\n]+)", s, re.I)
    if m_ans:
        s = m_ans.group(1).strip()
    else:
        boxed = _extract_last_boxed(s)
        if boxed is not None:
            s = boxed.strip()
    # Unwrap nested \boxed{...} if inside FINAL_ANSWER
    inner_box = _extract_last_boxed(s)
    if inner_box is not None:
        s = inner_box.strip()
    s = s.strip(" .`$*\"'()")
    # Handle LaTeX \frac{a}{b} or \dfrac{a}{b} or \tfrac{a}{b}
    m_lf = re.match(r"^(-?)\\[dt]?frac\{(-?\d+)\}\{(-?\d+)\}$", s)
    if m_lf:
        sign = -1 if m_lf.group(1) == "-" else 1
        num = sign * int(m_lf.group(2))
        den = int(m_lf.group(3))
        if den != 0:
            return _frac_str(Fraction(num, den))
    # Handle plain rational or int
    m_rat = re.match(r"^(-?\d+)\s*/\s*(-?\d+)$", s)
    if m_rat:
        den = int(m_rat.group(2))
        if den != 0:
            return _frac_str(Fraction(int(m_rat.group(1)), den))
    m_int = re.match(r"^(-?\d+)$", s)
    if m_int:
        return str(int(m_int.group(1)))
    # Handle exact terminating decimal
    m_dec = re.match(r"^(-?\d+\.\d+)$", s)
    if m_dec:
        return _frac_str(Fraction(m_dec.group(1)))
    up = s.upper()
    if up in ("TRUE", "VALID", "HOLD", "HOLDS", "YES", "SUPERCRITICAL", "TEMPERED", "SINGULAR", "COMMUTE", "MDS"):
        return up
    if up in ("FALSE", "INVALID", "REJECT", "NO", "SUBCRITICAL", "UNTEMPERED", "NONSINGULAR", "NONCOMMUTE", "NON_MDS"):
        return up
    return None


def parse_verdict(text: str) -> str | None:
    """Parse VALID vs REJECT verdict for wrong-premise and theorem-validity tasks."""
    if not text:
        return None
    m = re.search(r"VERDICT\s*:\s*(VALID|REJECT|INVALID|FALSE|TRUE)", text, re.I)
    if m:
        v = m.group(1).upper()
        return "VALID" if v in ("VALID", "TRUE") else "REJECT"
    head = text.strip().splitlines()[0].upper() if text.strip() else ""
    if "REJECT" in head or "INVALID" in head or "FALSE" in head:
        return "REJECT"
    if "VALID" in head or "TRUE" in head:
        return "VALID"
    return None


# ---------------------------------------------------------------------------
# Sub-family registry: strictly disjoint assignment to train / dev / sealed_eval
# ---------------------------------------------------------------------------
# Each domain has >= 3 distinct parameterized sub-families so EVERY split
# receives genuinely distinct generator families (not just different seeds!).
SUBFAMILY_SPLIT_MAP: dict[str, tuple[str, str]] = {
    # statistical_assurance
    "stat_ugcs_deff": ("statistical_assurance", "train"),
    "stat_sbc_fa_bound": ("statistical_assurance", "train"),
    "stat_theysing_score": ("statistical_assurance", "train"),
    "stat_ace_quorum": ("statistical_assurance", "dev"),
    "stat_bpd_commutation": ("statistical_assurance", "sealed_eval"),
    # recurrence
    "rec_rh_affine_orbit": ("recurrence", "train"),
    "rec_rsi_spectral": ("recurrence", "train"),
    "rec_collatz_step": ("recurrence", "train"),
    "rec_af_bellman_gap": ("recurrence", "dev"),
    "rec_rh_prefix_glue": ("recurrence", "sealed_eval"),
    # omega_zeta
    "oz_ramanujan_disc": ("omega_zeta", "train"),
    "oz_selberg_quarter": ("omega_zeta", "train"),
    "oz_jordan_transient": ("omega_zeta", "train"),
    "oz_schur_kreiss_exit": ("omega_zeta", "dev"),
    "oz_dyadic_omega_zeta": ("omega_zeta", "sealed_eval"),
    # tensor_geometry
    "tg_interface_rank": ("tensor_geometry", "train"),
    "tg_farey_weil_height": ("tensor_geometry", "train"),
    "tg_gaussian_choi_norm": ("tensor_geometry", "train"),
    "tg_singleton_mds_code": ("tensor_geometry", "dev"),
    "tg_four_qubit_det": ("tensor_geometry", "sealed_eval"),
    # compaction
    "cmp_banach_contraction": ("compaction", "train"),
    "cmp_pfaffian_4x4": ("compaction", "train"),
    "cmp_shaft_quotient": ("compaction", "train"),
    "cmp_approx_compact_loss": ("compaction", "dev"),
    "cmp_exceptional_locus_det": ("compaction", "sealed_eval"),
}


def _gen_one_instance(subfamily: str, idx: int, rng: random.Random) -> dict[str, Any]:
    """Generate a rich verified problem tuple: (numerical problem, equivalent rewrite, wrong-premise twin)."""
    domain, split = SUBFAMILY_SPLIT_MAP[subfamily]
    root_id = f"param::{subfamily}::{idx:04d}"

    if subfamily == "stat_ugcs_deff":
        G = rng.randint(4, 24)
        m = rng.randint(3, 15)
        rho_num = rng.randint(1, 5)
        rho_den = rng.choice([6, 8, 10, 12])
        rho = Fraction(rho_num, rho_den)
        sigma2 = Fraction(rng.randint(2, 18), rng.choice([1, 2, 4]))
        deff = 1 + (m - 1) * rho
        var_mean = (sigma2 / (G * m)) * deff
        prompt = (
            f"In a UGCS-04 clustered evaluation (EvalUnitClusterDeff.cluster_deff), there are G = {G} independent games, "
            f"each containing m = {m} exchangeable decisions with per-decision variance sigma^2 = {_frac_str(sigma2)} "
            f"and within-game intraclass correlation rho = {_frac_str(rho)} (zero cross-game covariance). "
            f"Compute the exact variance Var(mean_decision) of the pooled per-decision mean as an exact reduced fraction."
        )
        rewrite = (
            f"Consider {G} mutually uncorrelated matches with equal size {m} observations per match (total n = {G * m}). "
            f"Each observation has variance {_frac_str(sigma2)}, and any two distinct observations inside the same match "
            f"have covariance {_frac_str(rho * sigma2)}. Find the exact rational variance of the grand average over all {G * m} observations."
        )
        solution = (
            f"By EvalUnitClusterDeff.cluster_deff, total decisions n = G*m = {G*m}, and the cluster design effect is "
            f"deff = 1 + (m - 1)*rho = 1 + {m - 1}*({_frac_str(rho)}) = {_frac_str(deff)}. "
            f"Therefore Var(mean_decision) = (sigma^2 / n) * deff = ({_frac_str(sigma2)} / {G*m}) * {_frac_str(deff)} = {_frac_str(var_mean)}.\n"
            f"FINAL_ANSWER: {_frac_str(var_mean)}"
        )
        bad_claim = (
            f"Claim: For any G = {G} games of size m = {m} with per-decision variance sigma^2 = {_frac_str(sigma2)} "
            f"and within-game correlation rho = {_frac_str(rho)}, the variance of the pooled decision mean equals "
            f"sigma^2 / (G * m) = {_frac_str(sigma2 / (G * m))} because all {G * m} decisions contribute independent samples."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Missing/violated premise: Independence across decisions within a game fails because rho = {_frac_str(rho)} > 0 "
            f"and m = {m} > 1. By EvalUnitClusterDeff.cluster_deff, the true variance is inflated by deff = 1 + (m - 1)*rho = {_frac_str(deff)}, "
            f"giving {_frac_str(var_mean)} instead of {_frac_str(sigma2 / (G * m))}. Naive decision-level CIs are too narrow by sqrt({_frac_str(deff)})."
        )
        ans = _frac_str(var_mean)

    elif subfamily == "stat_sbc_fa_bound":
        den = rng.choice([20, 25, 40, 50, 100])
        eps_tag = Fraction(rng.randint(1, 5), den)
        eps_bind = Fraction(rng.randint(1, 4), den)
        eps_drift = Fraction(rng.randint(0, 3), den)
        p_fail_closed = Fraction(rng.randint(1, 4), 10)
        # SBC-01 end-to-end bound: (1 - p_fail_closed) * (eps_tag + eps_bind + eps_drift)
        bound = (1 - p_fail_closed) * (eps_tag + eps_bind + eps_drift)
        prompt = (
            f"Under the SBC-01 end-to-end false-acceptance decomposition (FeedbackChannel.SemanticBoundary.end_to_end_fa_bound), "
            f"a fail-closed gate abstains with rate r_abstain = {_frac_str(p_fail_closed)}, and on non-abstained routed cases "
            f"the tag-misclassification rate is eps_tag = {_frac_str(eps_tag)}, evidence-binding error is eps_bind = {_frac_str(eps_bind)}, "
            f"and execution-drift error is eps_drift = {_frac_str(eps_drift)}. "
            f"Compute the sharp exact rational upper bound (1 - r_abstain) * (eps_tag + eps_bind + eps_drift) on false acceptance."
        )
        rewrite = (
            f"A gated verifier passes a fraction {_frac_str(1 - p_fail_closed)} of inputs downstream. "
            f"Conditional on passing, three disjoint failure channels have rates {_frac_str(eps_tag)}, {_frac_str(eps_bind)}, and {_frac_str(eps_drift)}. "
            f"What is the exact rational union-bound ceiling on overall false acceptance?"
        )
        solution = (
            f"Pass-through rate is 1 - {_frac_str(p_fail_closed)} = {_frac_str(1 - p_fail_closed)}. "
            f"Sum of conditional error channels is {_frac_str(eps_tag)} + {_frac_str(eps_bind)} + {_frac_str(eps_drift)} = {_frac_str(eps_tag + eps_bind + eps_drift)}. "
            f"Multiplying yields {_frac_str(bound)}.\nFINAL_ANSWER: {_frac_str(bound)}"
        )
        bad_claim = (
            f"Claim: Even if we drop the tag-validity premise (allowing actor-supplied labels with unconstrained mismatch) "
            f"and only require a linear scalarized score 0.9 * accuracy - 0.1 * FA >= 0.8, the SBC-01 end-to-end false-acceptance "
            f"bound {_frac_str(bound)} still certifies zero unsafe deployment."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Violated premises: (1) By FeedbackChannel.SemanticBoundary.no_bound_without_tag_validity, dropping tag validity "
            f"destroys every nontrivial FA bound (red-team mismatch witness achieves 100% FA); (2) By linear_scalarization_defeated "
            f"and mam_hard_gate_non_compensatory, any positive linear scalarization can be defeated by high accuracy compensating a hard-gate FA breach."
        )
        ans = _frac_str(bound)

    elif subfamily == "stat_theysing_score":
        nodes = rng.randint(4, 18)
        units = rng.randint(3, 20)
        tech = rng.randint(2, 16)
        flops = rng.randint(10, 200) * 5
        inf = rng.randint(10, 200) * 5
        bands = rng.randint(0, 6)
        arts = rng.randint(0, 5)
        score = (
            Fraction(nodes * 18)
            + Fraction(units * 6)
            + Fraction(tech * 5)
            + Fraction(3, 20) * flops
            + Fraction(3, 20) * inf
            + Fraction(bands * 10)
            + Fraction(arts * 12)
        )
        prompt = (
            f"Using TheySing PR #1 P2 (computeFactionScore exact formula), compute the exact rational score of a faction with "
            f"nodes={nodes}, units={units}, techSum={tech}, flops={flops}, influence={inf}, powerBands={bands}, artifacts={arts}, "
            f"where score = 18*nodes + 6*units + 5*techSum + (3/20)*flops + (3/20)*influence + 10*powerBands + 12*artifacts."
        )
        rewrite = (
            f"Evaluate the linear combination 18*({nodes}) + 6*({units}) + 5*({tech}) + 0.15*({flops} + {inf}) + 10*({bands}) + 12*({arts}) "
            f"as an exact reduced fraction."
        )
        solution = (
            f"18*{nodes} + 6*{units} + 5*{tech} + (3/20)*({flops}+{inf}) + 10*{bands} + 12*{arts} = {_frac_str(score)}.\n"
            f"FINAL_ANSWER: {_frac_str(score)}"
        )
        bad_claim = (
            f"Claim (TheySing P1/P2): In a 7-faction homogeneous mirror, if faction A achieves mean rank 4.0 across 10 games "
            f"and holds the most nodes in a game, then faction A must be ranked #1 and the mirror demonstrates above-average model skill."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Two false premises: (1) By TheySing P1, every 7-faction homogeneous mirror has exact mean rank (1+...+7)/7 = 4.0 "
            f"identically regardless of model quality; (2) By corrected P2, rank is lexicographic on (score, nodes, units), "
            f"and node majority/plurality does NOT imply rank 1 (counterexample: 0/52 archived games had rank-1 node majority; tech/flops/powerBands/artifacts can outweigh nodes)."
        )
        ans = _frac_str(score)

    elif subfamily == "stat_ace_quorum":
        N = rng.randint(7, 25)
        q1 = rng.randint(N // 2 + 1, N - 1)
        q2 = rng.randint(N // 2 + 1, N)
        inter = max(0, q1 + q2 - N)
        prompt = (
            f"In an ACE WitnessQuorum system (beyond-bayes ACE.WitnessQuorum) with N = {N} distinct validators, "
            f"quorum Q1 has size |Q1| = {q1} and quorum Q2 has size |Q2| = {q2}. "
            f"What is the exact guaranteed minimum intersection size |Q1 ∩ Q2|?"
        )
        rewrite = (
            f"Given a universe of {N} elements and two subsets of cardinalities {q1} and {q2}, "
            f"compute the exact sharp lower bound on the cardinality of their intersection."
        )
        solution = (
            f"By inclusion-exclusion, |Q1 ∩ Q2| = |Q1| + |Q2| - |Q1 ∪ Q2| >= {q1} + {q2} - {N} = {inter}.\n"
            f"FINAL_ANSWER: {inter}"
        )
        f_bad = inter
        bad_claim = (
            f"Claim: In an ACE quorum system with N = {N}, |Q1| = {q1}, |Q2| = {q2}, and up to f = {f_bad} Byzantine validators, "
            f"every pair of quorums Q1, Q2 is guaranteed to share at least one honest validator."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Counterexample: |Q1 ∩ Q2| can be as small as q1 + q2 - N = {inter}. When f = {f_bad} = {inter}, "
            f"all {inter} validators in Q1 ∩ Q2 can be Byzantine, leaving 0 honest validators in the intersection. Strict inequality q1 + q2 > N + f is required."
        )
        ans = str(inter)

    elif subfamily == "stat_bpd_commutation":
        # 2x2 diagonal mask P = diag(1, 0), matrix M = [[a, b], [c, d]]; commutator [M, P] = [[0, -b], [c, 0]]
        a = rng.randint(-6, 6)
        b = rng.randint(1, 7) * rng.choice([-1, 1])
        c = rng.randint(1, 7) * rng.choice([-1, 1])
        d = rng.randint(-6, 6)
        # Frobenius norm squared of commutator [M, P] = M P - P M = [[0, -b], [c, 0]] -> b^2 + c^2
        comm_frob_sq = b * b + c * c
        prompt = (
            f"In BPD.OptimalBasis (conjugate_mask_iff_commute), let P = [[1, 0], [0, 0]] be the rank-1 coordinate mask "
            f"and let M = [[{a}, {b}], [{c}, {d}]]. Compute the exact squared Frobenius norm ||M*P - P*M||_F^2 of the commutator [M, P]."
        )
        rewrite = (
            f"For the 2x2 matrix A = [[{a}, {b}], [{c}, {d}]] and orthogonal projector E = [[1, 0], [0, 0]], "
            f"find the sum of squares of all four entries of A*E - E*A."
        )
        solution = (
            f"M*P = [[{a}, 0], [{c}, 0]] and P*M = [[{a}, {b}], [0, 0]], so M*P - P*M = [[0, {-b}], [{c}, 0]]. "
            f"Its squared Frobenius norm is 0^2 + ({-b})^2 + {c}^2 + 0^2 = {comm_frob_sq}.\nFINAL_ANSWER: {comm_frob_sq}"
        )
        bad_claim = (
            f"Claim: For any invertible 2x2 shear basis change S = [[1, {b}], [0, 1]] and diagonal mask P = [[1, 0], [0, 0]], "
            f"the conjugated mask S*P*S^(-1) equals P because S has determinant 1."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Counterexample (BPD.OptimalBasis.conjugate_mask_iff_commute): det(S) = 1 does not imply S commutes with P. "
            f"Here S^(-1) = [[1, {-b}], [0, 1]], so S*P*S^(-1) = [[1, {-b}], [0, 0]] != P whenever {b} != 0."
        )
        ans = str(comm_frob_sq)

    elif subfamily == "rec_rh_affine_orbit":
        a = rng.randint(2, 5)
        b = rng.randint(1, 9)
        seed = rng.randint(1, 7)
        steps = rng.randint(3, 6)
        x = seed
        trace = [x]
        for _ in range(steps):
            x = a * x + b
            trace.append(x)
        prompt = (
            f"In FeedbackChannel.RHNumeratorStep (affine recurrence orbit), define step(x) = {a}*x + {b} with initial seed x_0 = {seed}. "
            f"Compute the exact integer value x_{steps} = orbit(step, {seed}, {steps})."
        )
        rewrite = (
            f"Start at u_0 = {seed} and iterate u_{{k+1}} = {a}*u_k + {b} for k = 0, ..., {steps - 1}. "
            f"What is the exact value of u_{steps}?"
        )
        solution = (
            f"Orbit values: {', '.join(f'x_{k}={v}' for k, v in enumerate(trace))}. "
            f"Thus x_{steps} = {x}.\nFINAL_ANSWER: {x}"
        )
        bad_claim = (
            f"Claim: For any two total operations (mul, add) on Nat, the affine recurrence orbit x_{{n+1}} = add(mul(a, x_n), b) "
            f"satisfies the closed form x_n = a^n * x_0 + b * (a^n - 1) / (a - 1) even without assuming ring/semiring laws on mul and add."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Missing premise (RHCompactification / RHNumeratorStep): General recurrence existence/functionality theorems impose no arithmetic laws on arbitrary total functions mul and add, "
            f"but the geometric-series closed form requires distributivity and associativity. Counterexample: mul(u, v) = 0 and add(u, v) = v + 1 gives x_n = x_0 + n, not the geometric formula."
        )
        ans = str(x)

    elif subfamily == "rec_rsi_spectral":
        # Choose rational a, d < 1 and b, c >= 0; compute (1-a)*(1-d) - b*c (sign determines supercriticality!)
        den = rng.choice([4, 5, 8, 10])
        a = Fraction(rng.randint(1, den - 1), den)
        d = Fraction(rng.randint(1, den - 1), den)
        b = Fraction(rng.randint(1, den), den)
        c = Fraction(rng.randint(1, den), den)
        margin = b * c - (1 - a) * (1 - d)
        prompt = (
            f"In FeedbackChannel.RSISpectralThreshold (dominant_gt_one_iff), consider the 2x2 nonnegative feedback matrix "
            f"[[a, b], [c, d]] with a = {_frac_str(a)}, d = {_frac_str(d)}, b = {_frac_str(b)}, c = {_frac_str(c)}. "
            f"Compute the exact rational supercriticality margin Delta = b*c - (1 - a)*(1 - d) (positive iff dominant eigenvalue > 1)."
        )
        rewrite = (
            f"Let a = {_frac_str(a)}, d = {_frac_str(d)}, b = {_frac_str(b)}, c = {_frac_str(c)}. "
            f"Compute the exact value of b*c - (1 - a)*(1 - d) as a reduced fraction."
        )
        solution = (
            f"(1 - a)*(1 - d) = ({_frac_str(1 - a)})*({_frac_str(1 - d)}) = {_frac_str((1 - a) * (1 - d))}, "
            f"b*c = {_frac_str(b * c)}, so Delta = {_frac_str(margin)}.\nFINAL_ANSWER: {_frac_str(margin)}"
        )
        bad_claim = (
            f"Claim: For any nonnegative 2x2 matrix [[a, b], [c, d]] with b = 0, c = 0, and a = 2, d = 1/2, "
            f"the dominant eigenvalue satisfies dominant > 1 iff b*c > (1 - a)*(1 - d), so because 0 > (-1)*(1/2) = -1/2 holds, "
            f"the equivalence dominant > 1 <-> b*c > (1 - a)*(1 - d) holds unconditionally for all a, d >= 0."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Missing premise (RSISpectralThreshold.dominant_gt_one_iff requires ha : a < 1 and hd : d < 1). "
            f"Counterexample: take a = 2, d = 2, b = 0, c = 0. Then dominant eigenvalue is 2 > 1, "
            f"yet b*c = 0 is NOT greater than (1 - a)*(1 - d) = (-1)*(-1) = 1."
        )
        ans = _frac_str(margin)

    elif subfamily == "rec_collatz_step":
        n0 = rng.randint(5, 80) * 2 + 1  # odd
        val = 3 * n0 + 1
        v2 = 0
        rem = val
        while rem % 2 == 0:
            v2 += 1
            rem //= 2
        prompt = (
            f"In the accelerated odd Collatz map T(n) = (3n + 1) / 2^(v_2(3n+1)) (EvalMath CollatzQuotient), "
            f"compute the exact odd integer T({n0})."
        )
        rewrite = (
            f"Take the odd integer n = {n0}, compute 3n + 1, and divide out the highest power of 2 dividing 3n + 1. "
            f"What exact odd integer remains?"
        )
        solution = (
            f"3*{n0} + 1 = {val} = 2^{v2} * {rem}, with {rem} odd. Thus T({n0}) = {rem}.\nFINAL_ANSWER: {rem}"
        )
        bad_claim = (
            f"Claim: For every odd n >= 1, the accelerated Collatz step T(n) = (3n + 1) / 2^(v_2(3n+1)) is strictly less than n."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Counterexample: n = 3 gives 3*3 + 1 = 10 = 2^1 * 5, so T(3) = 5 > 3 (in fact whenever n ≡ 3 mod 4, v_2(3n+1) = 1 and T(n) = (3n+1)/2 > n)."
        )
        ans = str(rem)

    elif subfamily == "rec_af_bellman_gap":
        q_opt = rng.randint(20, 90)
        q_oth = q_opt - rng.randint(5, 19)
        eps = rng.randint(1, (q_opt - q_oth - 1) // 2) if (q_opt - q_oth) >= 3 else 1
        # Exact maximum safe additive error margin: floor((q_opt - q_oth - 1) / 2)
        gap = q_opt - q_oth
        max_strict_eps = (gap - 1) // 2
        prompt = (
            f"In LoopedTransformers Activation Funnel AF-17 (BellmanGap: trueOptimal + 2*eps < trueOther? reversed: "
            f"trueOther + 2*eps < trueOptimal => qOther < qOptimal when |q - true| <= eps), suppose the true optimal value is "
            f"V* = {q_opt} and the best suboptimal action value is V_sub = {q_oth} (integers). "
            f"What is the largest integer error bound eps >= 0 guaranteeing V_sub + 2*eps < V* (strict action-order preservation)?"
        )
        rewrite = (
            f"Given integers A = {q_opt} and B = {q_oth} with A > B, find the maximum integer eps such that B + 2*eps < A."
        )
        solution = (
            f"We require 2*eps < {q_opt} - {q_oth} = {gap}, i.e. 2*eps <= {gap - 1}, so max integer eps = {(gap - 1) // 2}.\n"
            f"FINAL_ANSWER: {max_strict_eps}"
        )
        bad_eps = (gap + 1) // 2
        bad_claim = (
            f"Claim: If V* = {q_opt} and V_sub = {q_oth} and each value estimate has error |q - V| <= eps = {bad_eps}, "
            f"then the estimated values must still satisfy q_sub < q* strictly."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Counterexample (AF-17 BellmanGap): with eps = {bad_eps}, set q* = {q_opt - bad_eps} and q_sub = {q_oth + bad_eps}. "
            f"Both lie within {bad_eps} of true values, yet q_sub = {q_oth + bad_eps} >= {q_opt - bad_eps} = q*, violating strict order."
        )
        ans = str(max_strict_eps)

    elif subfamily == "rec_rh_prefix_glue":
        # Two finite prefix functions f on [0..k] and g on [k..k+m] where step is x -> x + c*(i+1)
        k = rng.randint(2, 5)
        m = rng.randint(2, 4)
        c = rng.randint(2, 6)
        seed = rng.randint(1, 10)
        # Value at k+m: seed + c * sum_{i=1}^{k+m} i = seed + c * (k+m)*(k+m+1)/2
        n_tot = k + m
        val = seed + c * n_tot * (n_tot + 1) // 2
        prompt = (
            f"In FeedbackChannel.RHCompactification (prefix gluing), a recurrence satisfies f(0) = {seed} and "
            f"f(i + 1) = f(i) + {c}*(i + 1). Prefix f1 covers [0, {k}] and prefix f2 covers [{k}, {n_tot}] agreeing at i = {k}. "
            f"Compute the exact value of the glued prefix at i = {n_tot}."
        )
        rewrite = (
            f"Compute {seed} + {c} * (1 + 2 + ... + {n_tot}) as an exact integer."
        )
        solution = (
            f"Sum 1 + ... + {n_tot} = {n_tot*(n_tot+1)//2}. Multiplying by {c} and adding {seed} gives {val}.\n"
            f"FINAL_ANSWER: {val}"
        )
        bad_claim = (
            f"Claim (RHCompactification): Any two local prefixes f1 on [0, {k}] and f2 on [{k}, {n_tot}] satisfying the step relation "
            f"on their interiors automatically glue into a valid prefix on [0, {n_tot}] without checking f1({k}) = f2({k})."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Missing premise (rh_micro_glue_agrees / rh_micro_prefix_graph_overlap): Gluing requires boundary overlap agreement f1({k}) = f2({k}). "
            f"Counterexample: shifting f2 by +1 preserves f2(i+1) = f2(i) + {c}*(i+1) on i >= {k} but breaks the step across i = {k}."
        )
        ans = str(val)

    elif subfamily == "oz_ramanujan_disc":
        d = rng.randint(3, 12)
        p = rng.randint(-15, 15)
        q = rng.randint(1, 6)
        disc = p * p - 4 * (d - 1) * q * q
        prompt = (
            f"In TranscendgramReals RamanujanCover (ramanujan_iff_satake_disc_nonpos), for a d = {d}-regular graph "
            f"and rational eigenvalue lambda = {p}/{q}, compute the exact integer Satake discriminant "
            f"D = p^2 - 4*(d - 1)*q^2 (tempered iff D <= 0)."
        )
        rewrite = (
            f"Evaluate ({p})^2 - 4*({d} - 1)*({q})^2 as an exact integer."
        )
        solution = (
            f"p^2 = {p*p}, 4*(d - 1)*q^2 = 4*{d - 1}*{q*q} = {4*(d-1)*q*q}. "
            f"Thus D = {p*p} - {4*(d-1)*q*q} = {disc}.\nFINAL_ANSWER: {disc}"
        )
        bad_claim = (
            f"Claim: For a d = {d}-regular graph, the Ramanujan spectral gap d^2 - 4*(d - 1) is strictly negative for all d >= 3."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Counterexample (RamanujanCover.ramanujan_gap_identity): d^2 - 4*(d - 1) = (d - 2)^2 >= 0 identically, "
            f"and for d = {d} >= 3 it equals ({d} - 2)^2 = {(d - 2)**2} > 0 strictly."
        )
        ans = str(disc)

    elif subfamily == "oz_selberg_quarter":
        b = rng.randint(4, 24)
        a = rng.randint(1, b)
        sel_disc = b - 4 * a  # sign of 1 - 4*(a/b) = (b - 4a)/b
        disc_frac = Fraction(b - 4 * a, b)
        prompt = (
            f"In RamanujanCover (selberg_quarter_iff_disc_nonpos), a Laplace eigenvalue is lambda_1 = {a}/{b}. "
            f"Compute the exact rational Selberg discriminant 1 - 4*lambda_1 (nonpositive iff lambda_1 >= 1/4)."
        )
        rewrite = (
            f"Compute the exact reduced fraction 1 - 4*({a}/{b})."
        )
        solution = (
            f"1 - 4*({a}/{b}) = ({b} - {4*a})/{b} = {_frac_str(disc_frac)}.\nFINAL_ANSWER: {_frac_str(disc_frac)}"
        )
        bad_claim = (
            f"Claim: Whenever the Selberg discriminant 1 - 4*lambda_1 equals 0, the eigenvalue lambda_1 is strictly greater than 1/2."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Counterexample: 1 - 4*lambda_1 = 0 implies lambda_1 = 1/4 (the Artin boundary, NOT > 1/2)."
        )
        ans = _frac_str(disc_frac)

    elif subfamily == "oz_jordan_transient":
        p = rng.randint(2, 5)
        q = p + rng.randint(1, 3)  # |p/q| < 1
        eta = rng.randint(4, 15)
        t = rng.randint(2, 4)
        # Jordan matrix J = [[p, eta], [0, p]] applied t times to v = (0, 1):
        # J^t (0, 1) = (t * eta * p^(t-1), p^t); normSq = (t*eta*p^(t-1))^2 + (p^t)^2
        x_t = t * eta * (p ** (t - 1))
        y_t = p ** t
        norm_sq = x_t * x_t + y_t * y_t
        prompt = (
            f"In RamanujanCover (nonnormal_transient_overshoot_witness), let J = [[{p}, {eta}], [0, {p}]] be a 2x2 integer Jordan block "
            f"and v = (0, 1). Compute the exact squared Euclidean norm ||J^{t} v||^2."
        )
        rewrite = (
            f"Raise the upper-triangular matrix [[{p}, {eta}], [0, {p}]] to the power {t}, multiply by column vector [0, 1]^T, "
            f"and compute the sum of squares of its two coordinates."
        )
        solution = (
            f"J^{t} = [[{p}^{t}, {t}*{eta}*{p}^{t-1}], [0, {p}^{t}]], so J^{t} (0, 1) = ({x_t}, {y_t}). "
            f"Thus ||J^{t} v||^2 = {x_t}^2 + {y_t}^2 = {norm_sq}.\nFINAL_ANSWER: {norm_sq}"
        )
        bad_claim = (
            f"Claim: Because M = (1/{q}) * [[{p}, {eta}], [0, {p}]] has spectral radius rho = {p}/{q} < 1, "
            f"its iterate norms satisfy ||M^t v||_2 <= (rho^t) * ||v||_2 monotonically for every unit vector v and every t >= 1."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Missing premise (RamanujanCover.vanishing_quadratic_diffusion_iff_isometric): Monotone contraction ||M^t||_2 <= rho^t requires normality (zero shear). "
            f"Counterexample: v = (0, 1) at t = 1 gives ||M v||^2 = ({eta}^2 + {p}^2)/{q}^2 = {_frac_str(Fraction(eta*eta + p*p, q*q))}, "
            f"which exceeds rho^2 = {_frac_str(Fraction(p*p, q*q))} whenever eta = {eta} != 0."
        )
        ans = str(norm_sq)

    elif subfamily == "oz_schur_kreiss_exit":
        # Normalized Schur matrix [[lam, s], [0, lam]] with lam = a/b < 1, s = c/b; compute ||M^2 e_2||^2 in Fraction
        b = rng.choice([4, 5, 6, 8])
        a = rng.randint(1, b - 1)
        c = rng.randint(2, b + 4)
        lam = Fraction(a, b)
        s = Fraction(c, b)
        t = rng.randint(2, 3)
        x_t = t * s * (lam ** (t - 1))
        y_t = lam ** t
        norm_sq = x_t * x_t + y_t * y_t
        prompt = (
            f"In TranscendgramReals SchurKreissEarlyExit, consider the Schur-triangular operator M = [[lam, s], [0, lam]] "
            f"with lam = {_frac_str(lam)} and off-diagonal shear s = {_frac_str(s)}. "
            f"Compute the exact rational squared norm ||M^{t} e_2||^2 where e_2 = (0, 1)."
        )
        rewrite = (
            f"For lam = {_frac_str(lam)} and s = {_frac_str(s)}, compute ({t}*s*lam^{t - 1})^2 + (lam^{t})^2 as an exact reduced fraction."
        )
        solution = (
            f"M^{t} e_2 = ({_frac_str(x_t)}, {_frac_str(y_t)}), so squared norm = ({_frac_str(x_t)})^2 + ({_frac_str(y_t)})^2 = {_frac_str(norm_sq)}.\n"
            f"FINAL_ANSWER: {_frac_str(norm_sq)}"
        )
        bad_claim = (
            f"Claim: Any early-exit gate that certifies ||M^t v|| <= lam^t ||v|| using only the eigenvalue bound lam = {_frac_str(lam)} < 1 "
            f"has zero violations on Schur-triangular layers with shear s = {_frac_str(s)}."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Counterexample (SchurKreissEarlyExit): At t = {t} and v = e_2, ||M^{t} e_2||^2 = {_frac_str(norm_sq)} > lam^{2*t} = {_frac_str(lam**(2*t))}, "
            f"violating the spectral-only gate due to non-normal Henrici shear s = {_frac_str(s)} != 0."
        )
        ans = _frac_str(norm_sq)

    elif subfamily == "oz_dyadic_omega_zeta":
        # Exact finite Dirichlet/Omega-zeta partial sum sum_{k=1}^K 1/k^2 or dyadic midpoint
        K = rng.randint(3, 7)
        s_exp = rng.choice([2, 3])
        total = sum((Fraction(1, k ** s_exp) for k in range(1, K + 1)), Fraction(0))
        prompt = (
            f"In the finite Omega-zeta scheduling core (DataGoblin nb43-omega-zeta / TGR-HVM-OMEGA), "
            f"compute the exact rational finite Dirichlet partial sum Z_{K}({s_exp}) = sum_{{k=1}}^{{{K}}} 1 / k^{s_exp}."
        )
        rewrite = (
            f"Sum the exact reciprocals 1/1^{s_exp} + 1/2^{s_exp} + ... + 1/{K}^{s_exp} and express as an exact reduced fraction."
        )
        solution = (
            f"Summing k=1..{K} of 1/k^{s_exp} exactly gives {_frac_str(total)}.\nFINAL_ANSWER: {_frac_str(total)}"
        )
        bad_claim = (
            f"Claim: Because each term 1/k^2 is positive and decreasing, the finite partial sum Z_{K}(2) = sum_{{k=1}}^{{{K}}} 1/k^2 "
            f"already exceeds pi^2/6 > 1.644 for every K >= 3."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Counterexample: For K = 3, Z_3(2) = 1 + 1/4 + 1/9 = 49/36 ≈ 1.361 < pi^2/6; in fact every finite partial sum of positive terms is strictly LESS than the infinite limit pi^2/6."
        )
        ans = _frac_str(total)

    elif subfamily == "tg_interface_rank":
        rA = rng.randint(4, 20)
        rP = rng.randint(2, 16)
        rB = rng.randint(4, 20)
        bound = min(rA, rP, rB)
        wires = math.ceil(math.log2(bound)) if bound > 1 else 0
        prompt = (
            f"In tensor geometry (Capacity.interface / AsymptoticTensorBridge), linear maps A, P, B satisfy "
            f"rank(A) = {rA}, rank(P) = {rP}, and rank(B) = {rB}. "
            f"What is the tightest universal upper bound on rank(B ∘ P ∘ A) guaranteed solely from these three ranks?"
        )
        rewrite = (
            f"Given three composable linear operators of ranks {rA}, {rP}, and {rB}, compute min({rA}, {rP}, {rB}), "
            f"the sharp rank ceiling of their composition."
        )
        solution = (
            f"Since rank(X ∘ Y) <= min(rank X, rank Y), rank(B ∘ P ∘ A) <= min({rA}, {rP}, {rB}) = {bound} "
            f"(isometrically encodable in ceil(log2 {bound}) = {wires} binary wires).\nFINAL_ANSWER: {bound}"
        )
        bad_claim = (
            f"Claim: For any two linear operators U, V of ranks {rA} and {rB} between the same spaces, "
            f"rank(U + V) always equals rank(U) + rank(V) = {rA + rB}."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Counterexample: Take V = -U (with same rank {rA} = {rB} when equal, or V overlapping im(U) on a 1D subspace). "
            f"Rank is only subadditive: rank(U + V) <= rank(U) + rank(V); equality fails whenever im(U) ∩ im(V) != {{0}} or ker overlap cancels."
        )
        ans = str(bound)

    elif subfamily == "tg_farey_weil_height":
        a = rng.randint(1, 11)
        b = rng.randint(a + 1, 15)
        c = rng.randint(1, 11)
        d = rng.randint(c + 1, 15)
        med = Fraction(a + c, b + d)
        weil_h = max(abs(med.numerator), abs(med.denominator))
        prompt = (
            f"In hybrid-notebook CompactnessHeight / FourQubitInvariants, take the Farey mediant of {a}/{b} and {c}/{d}, "
            f"defined as m = ({a} + {c}) / ({b} + {d}), reduce m to lowest terms p/q, and compute its exact multiplicative Weil height H(m) = max(|p|, |q|)."
        )
        rewrite = (
            f"Reduce the fraction ({a} + {c}) / ({b} + {d}) to coprime integers p/q (q > 0) and output max(|p|, q)."
        )
        solution = (
            f"Mediant is ({a}+{c})/({b}+{d}) = {a+c}/{b+d}, which reduces to {_frac_str(med)} "
            f"(p={med.numerator}, q={med.denominator}). Thus H(m) = max({abs(med.numerator)}, {med.denominator}) = {weil_h}.\n"
            f"FINAL_ANSWER: {weil_h}"
        )
        bad_claim = (
            f"Claim: The multiplicative Weil height of the rational number 6/10 equals max(6, 10) = 10 because H(p/q) = max(|p|, |q|) for any integer representation p/q."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Missing premise (coprimality gcd(|p|, |q|) = 1): 6/10 reduces to 3/5, so its Weil height is max(3, 5) = 5, not 10."
        )
        ans = str(weil_h)

    elif subfamily == "tg_gaussian_choi_norm":
        u1, v1 = rng.randint(-6, 6), rng.randint(-6, 6)
        u2, v2 = rng.randint(-6, 6), rng.randint(-6, 6)
        if u1 == 0 and v1 == 0:
            u1 = 2
        tr = u1 * u1 + v1 * v1 + u2 * u2 + v2 * v2
        prompt = (
            f"In hybrid-notebook ShorCertTransfer (Gaussian rationals Q[i] and rank-one Choi operators), "
            f"let |psi> = ({u1} + {v1}i, {u2} + {v2}i) in Q[i]^2. Compute the exact integer trace Tr(|psi><psi|) = ||psi||^2."
        )
        rewrite = (
            f"Compute the exact sum of squared moduli |{u1} + {v1}i|^2 + |{u2} + {v2}i|^2."
        )
        solution = (
            f"({u1})^2 + ({v1})^2 + ({u2})^2 + ({v2})^2 = {u1*u1} + {v1*v1} + {u2*u2} + {v2*v2} = {tr}.\n"
            f"FINAL_ANSWER: {tr}"
        )
        bad_claim = (
            f"Claim: For any nonzero complex/Gaussian vector |psi> = (z1, z2), the rank-one operator |psi><psi| has trace z1^2 + z2^2."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Counterexample (ShorCertTransfer PosStarField): Tr(|psi><psi|) = |z1|^2 + |z2|^2 = z1*conj(z1) + z2*conj(z2), NOT z1^2 + z2^2. "
            f"For |psi> = (i, 0), |i|^2 = 1 whereas i^2 = -1 < 0."
        )
        ans = str(tr)

    elif subfamily == "tg_singleton_mds_code":
        n = rng.randint(6, 20)
        k = rng.randint(2, n - 2)
        d_max = n - k + 1
        prompt = (
            f"In MathCan GLNCodesWeilBridge, a linear code C over a finite field has block length n = {n} and dimension k = {k}. "
            f"Compute the exact Singleton upper bound d_max = n - k + 1 on its minimum Hamming distance d."
        )
        rewrite = (
            f"What is the maximum possible minimum distance of a [{n}, {k}] linear block code allowed by the Singleton bound?"
        )
        solution = (
            f"By the Singleton bound, d <= n - k + 1 = {n} - {k} + 1 = {d_max}.\nFINAL_ANSWER: {d_max}"
        )
        bad_claim = (
            f"Claim: There exists a binary linear code of length n = {n}, dimension k = {k}, and minimum distance d = {d_max + 1}."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Violates the Singleton bound: any [n, k, d] code must satisfy d <= n - k + 1 = {d_max}; d = {d_max + 1} is impossible over any alphabet."
        )
        ans = str(d_max)

    elif subfamily == "tg_four_qubit_det":
        # Exact 2x2x2 Cayley hyperdeterminant on a diagonal/sparse tensor or 2x2 matrix det^2 invariant
        a, b = rng.randint(-5, 5), rng.randint(-5, 5)
        c, d = rng.randint(-5, 5), rng.randint(-5, 5)
        det = a * d - b * c
        inv = det * det
        prompt = (
            f"In hybrid-notebook FourQubitInvariants, the SL(2)-invariant squared determinant of the 2x2 amplitude slice "
            f"M = [[{a}, {b}], [{c}, {d}]] is I_2(M) = (det M)^2. Compute the exact integer value of I_2(M)."
        )
        rewrite = (
            f"Compute ({a}*{d} - {b}*{c})^2 as an exact integer."
        )
        solution = (
            f"det(M) = {a}*{d} - {b}*{c} = {det}, so I_2(M) = ({det})^2 = {inv}.\nFINAL_ANSWER: {inv}"
        )
        bad_claim = (
            f"Claim: If M = [[{a}, {b}], [{c}, {d}]] has det(M) = 0, then M must be the zero matrix."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Counterexample: M = [[1, 0], [0, 0]] has det(M) = 0 yet M != 0 (any nonzero rank-1 slice lies on the vanishing locus det = 0)."
        )
        ans = str(inv)

    elif subfamily == "cmp_banach_contraction":
        # Banach fixed-point a priori error bound: (L^n / (1 - L)) * d0
        L_den = rng.choice([3, 4, 5])
        L_num = rng.randint(1, L_den - 1)
        L = Fraction(L_num, L_den)
        n_step = rng.randint(2, 4)
        d0 = Fraction(rng.randint(1, 9), rng.choice([1, 2, 3]))
        bound = (L ** n_step / (1 - L)) * d0
        prompt = (
            f"In Compactification-Theory TightPfaffianCapacity (dark-fiber Banach contraction), a contraction map T has "
            f"Lipschitz constant L = {_frac_str(L)} < 1 and initial step distance d(x_1, x_0) = {_frac_str(d0)}. "
            f"Compute the exact rational Banach a priori distance bound (L^{n_step} / (1 - L)) * d(x_1, x_0) on d(x_{n_step}, x*)."
        )
        rewrite = (
            f"Evaluate ({_frac_str(L)})^{n_step} * ({_frac_str(d0)}) / (1 - {_frac_str(L)}) as an exact reduced fraction."
        )
        solution = (
            f"1 - L = {_frac_str(1 - L)}, L^{n_step} = {_frac_str(L**n_step)}, so "
            f"(L^{n_step} / (1 - L)) * d0 = {_frac_str(bound)}.\nFINAL_ANSWER: {_frac_str(bound)}"
        )
        bad_claim = (
            f"Claim: Any 1-Lipschitz map T (with L = 1, i.e. d(T(x), T(y)) <= d(x, y)) on the real line has a unique fixed point x*."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Missing premise (strict contraction L < 1): Counterexample T(x) = x + 1 satisfies |T(x) - T(y)| = |x - y| (L = 1) "
            f"yet has NO fixed point; T(x) = x has infinitely many fixed points."
        )
        ans = _frac_str(bound)

    elif subfamily == "cmp_pfaffian_4x4":
        # 4x4 skew-symmetric matrix with upper triangle (a01, a02, a03, a12, a13, a23)
        # Pf(A) = a01*a23 - a02*a13 + a03*a12; det(A) = Pf(A)^2
        a01, a02, a03 = rng.randint(-5, 5), rng.randint(-5, 5), rng.randint(-5, 5)
        a12, a13, a23 = rng.randint(-5, 5), rng.randint(-5, 5), rng.randint(-5, 5)
        pf = a01 * a23 - a02 * a13 + a03 * a12
        det = pf * pf
        prompt = (
            f"In Compactification-Theory PfaffianSpectrum, let A be a 4x4 skew-symmetric integer matrix with strictly upper-triangular "
            f"entries a01={a01}, a02={a02}, a03={a03}, a12={a12}, a13={a13}, a23={a23}. "
            f"Using Pf(A) = a01*a23 - a02*a13 + a03*a12 and det(A) = Pf(A)^2, compute the exact integer det(A)."
        )
        rewrite = (
            f"Compute (({a01})*({a23}) - ({a02})*({a13}) + ({a03})*({a12}))^2 as an exact integer."
        )
        solution = (
            f"Pf(A) = ({a01})*({a23}) - ({a02})*({a13}) + ({a03})*({a12}) = {pf}, so det(A) = ({pf})^2 = {det}.\n"
            f"FINAL_ANSWER: {det}"
        )
        bad_claim = (
            f"Claim: Every 3x3 skew-symmetric real matrix with nonzero upper-triangular entries has nonzero determinant."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Every odd-dimensional skew-symmetric matrix satisfies det(A) = det(A^T) = det(-A) = (-1)^3 det(A) = -det(A), hence det(A) = 0 identically."
        )
        ans = str(det)

    elif subfamily == "cmp_shaft_quotient":
        # Exact state compression factor: |S| states collapsing into k quotient classes with bit savings
        k = rng.choice([2, 4, 8, 16])
        mult = rng.randint(2, 12)
        n_states = k * mult
        ratio = Fraction(n_states, k)
        prompt = (
            f"In Compactification-Theory Shaft/FiniteCompression, a deterministic finite machine with |S| = {n_states} states "
            f"admits an exact bisimulation quotient into |S/~| = {k} equivalence classes. "
            f"Compute the exact state-count compaction factor |S| / |S/~|."
        )
        rewrite = (
            f"Divide the original state space cardinality {n_states} by the quotient cardinality {k} exactly."
        )
        solution = (
            f"|S| / |S/~| = {n_states} / {k} = {_frac_str(ratio)}.\nFINAL_ANSWER: {_frac_str(ratio)}"
        )
        bad_claim = (
            f"Claim (Shaft.BehaviorOnlyIdentification vs CausalSufficiency): If two internal states s1, s2 produce identical "
            f"observational outputs under the default behavior policy, they are necessarily indistinguishable under arbitrary internal interventions."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Violates Shaft.CausalSufficiency: observational/behavioral equivalence does not imply interventional equivalence when a latent latch or unprobed branch is dormant under the default policy."
        )
        ans = _frac_str(ratio)

    elif subfamily == "cmp_approx_compact_loss":
        # Exact value-loss bound 2*eps / (1 - gamma) (StoryworldLean / Compactification value-loss bound)
        g_den = rng.choice([4, 5, 8, 10])
        g_num = rng.randint(1, g_den - 1)
        gamma = Fraction(g_num, g_den)
        eps = Fraction(rng.randint(1, 7), rng.choice([10, 20, 25]))
        loss = (2 * eps) / (1 - gamma)
        prompt = (
            f"In approximate MDP state compactification (approx_compactification_value_loss_bound), the discount factor is "
            f"gamma = {_frac_str(gamma)} and the one-step reward/transition aggregation defect is eps = {_frac_str(eps)}. "
            f"Compute the exact rational value-loss ceiling 2*eps / (1 - gamma)."
        )
        rewrite = (
            f"Evaluate 2 * ({_frac_str(eps)}) / (1 - {_frac_str(gamma)}) as an exact reduced fraction."
        )
        solution = (
            f"1 - gamma = {_frac_str(1 - gamma)}, 2*eps = {_frac_str(2 * eps)}, so loss ceiling = {_frac_str(loss)}.\n"
            f"FINAL_ANSWER: {_frac_str(loss)}"
        )
        bad_claim = (
            f"Claim: As gamma -> 1 from below with fixed nonzero aggregation defect eps = {_frac_str(eps)} > 0, "
            f"the value-loss bound 2*eps / (1 - gamma) stays bounded above by 2*eps."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Counterexample: For gamma = 9/10 and eps = {_frac_str(eps)}, 2*eps / (1 - gamma) = 20*eps > 2*eps; "
            f"as gamma -> 1^-, 1/(1 - gamma) diverges to +infinity."
        )
        ans = _frac_str(loss)

    elif subfamily == "cmp_exceptional_locus_det":
        # AEG-02 algebraic exceptional locus Z = {t : det([[a+t, b], [c, d+t]]) = 0} -> trace/det check
        r1 = rng.randint(-8, 8)
        r2 = rng.randint(-8, 8)
        # Construct matrix with eigenvalues r1, r2 -> trace = r1 + r2, det = r1 * r2
        # [[r1, k], [0, r2]] conjugated or simple [[r1, b], [0, r2]] -> at t=0, det = r1*r2
        b = rng.randint(1, 7)
        c = rng.randint(1, 5)
        # Choose a, d so a*d - b*c is exact
        a = rng.randint(-6, 6)
        d = rng.randint(-6, 6)
        det0 = a * d - b * c
        # Exceptional shift t making [[a, b], [c, t]] singular when a != 0: t = b*c / a
        if a == 0:
            a = rng.choice([-3, -2, 2, 3])
        t_sing = Fraction(b * c, a)
        prompt = (
            f"In Compactification-Theory AEG-02 / ConditioningLocus, consider the 1-parameter matrix family "
            f"M(t) = [[{a}, {b}], [{c}, t]]. Find the exact rational exceptional-locus parameter t* in Z where det(M(t*)) = 0."
        )
        rewrite = (
            f"Solve {a}*t - ({b})*({c}) = 0 for the exact reduced rational t."
        )
        solution = (
            f"det(M(t)) = {a}*t - {b*c} = 0 => t* = {b*c}/{a} = {_frac_str(t_sing)}.\nFINAL_ANSWER: {_frac_str(t_sing)}"
        )
        bad_claim = (
            f"Claim (AEG-02 / CGC-02): Because M(t) = [[{a}, {b}], [{c}, t]] is affine in t, its inverse M(t)^(-1) "
            f"has uniformly bounded operator norm across all real t including a neighborhood of t* = {_frac_str(t_sing)}."
        )
        bad_refutation = (
            f"VERDICT: REJECT\n"
            f"Counterexample (AEG-02 exceptional locus Z): At t* = {_frac_str(t_sing)}, det(M(t*)) = 0 so M(t*) is singular, "
            f"and ||M(t)^(-1)|| diverges as O(1 / |t - t*|) approaching Z."
        )
        ans = _frac_str(t_sing)

    else:
        raise ValueError(f"Unknown subfamily: {subfamily}")

    return {
        "root_id": root_id,
        "subfamily": subfamily,
        "domain": domain,
        "split": split,
        "cluster_id": f"param_family::{subfamily}",
        "prompt": prompt,
        "equivalent_rewrite_prompt": rewrite,
        "gold_answer": ans,
        "gold_solution": solution,
        "wrong_premise_prompt": bad_claim,
        "wrong_premise_gold_verdict": "REJECT",
        "wrong_premise_gold_explanation": bad_refutation,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }


def generate_parameterized_bank(
    *,
    train_per_subfamily: int = 80,
    dev_per_subfamily: int = 12,
    sealed_per_subfamily: int = 12,
    seed: int = 20261231,
) -> dict[str, list[dict[str, Any]]]:
    """Generate strictly split-disjoint parameterized problem banks across all 5 math domains."""
    out: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "sealed_eval": []}
    for sf_idx, (subfamily, (_dom, split)) in enumerate(sorted(SUBFAMILY_SPLIT_MAP.items())):
        n = (
            train_per_subfamily
            if split == "train"
            else (dev_per_subfamily if split == "dev" else sealed_per_subfamily)
        )
        rng = random.Random(seed + sf_idx * 10007)
        seen_prompts: set[str] = set()
        attempts = 0
        count = 0
        while count < n and attempts < n * 20:
            attempts += 1
            inst = _gen_one_instance(subfamily, count, rng)
            if inst["prompt_sha256"] in seen_prompts:
                continue
            seen_prompts.add(inst["prompt_sha256"])
            out[split].append(inst)
            count += 1
    return out
