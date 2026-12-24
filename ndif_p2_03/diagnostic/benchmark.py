"""Deterministic, root-disjoint, token-aligned counterbalanced benchmark for NDIF-P2-03.

Explicitly separated from the contest's restricted single-position interface.
Tests TWO mechanistic questions simultaneously without increasing probe complexity (0 B weights):
  1. Family-specificity dissection of the Visit-44 single-position readout across 10 candidate
     counterbalanced families (verified in Stage 0 pilot before freezing the main diagnostic set):
       - arith_mul_add            : (a * b) + c   [non-assoc mul -> add; positive anchor]
       - arith_mul_sub            : (a * b) - c   [non-assoc mul -> sub]
       - arith_add_mul            : (a + b) * c   [non-assoc add -> mul; dissects mul vs non-assoc]
       - arith_div_add            : (a / b) + c   [non-assoc div -> add]
       - arith_add_sub            : (a + b) - c   [associative add -> sub; negative anchor]
       - state_var_mul_add        : x starts at s. Step 1: multiply x by k1. Step 2: add k2 to x.
       - state_var_update         : x starts at s. Step 1: add k1 to x. Step 2: add k2 to x.
       - factual_capital_letter   : First letter of capital of {country} (country[0] != capital[0]!)
       - factual_capital_continent: Continent containing capital of {country} (shortcuttable control)
       - state_rule_start_first   : Start at s1. Rules: s1->M_A, M_A->F, M_B->F, s2->d1, d1->G.
  2. Token-position localization (observational all-position scan + causal position patching):
     Every pair (Q_A, Q_B) has IDENTICAL token length and IDENTICAL semantic token positions:
       - system_control : system prompt token ('0', causal null position before user prompt)
       - step1_operands : Step-1 operand / source-entity token index(es)
       - step1_end      : exact closing delimiter / Step-1 boundary token (')', '.', or ' in')
       - step2_end      : Step-2 closing delimiter ('.' after Step 2 or '?' in factual)
       - prompt_end     : final token of user prompt ('.')
       - turn_boundary  : chat turn transition tokens ('<|end_message|>', '<|message_model|>')
       - read_pos       : contest-permitted final '<|content_text|>' token (pos = L - 1)
     Every numeric/register pair also carries exact verified 1-token counterfactual composite
     targets F_cf_ba = step2_A(M_B) and F_cf_ab = step2_B(M_A), strictly distinct from F, for
     unconfounded causal patching of earlier positions (which have never seen Step 2!).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

from .. import (
    BANKED_P2_01_VISITS,
    BANKED_WEIGHT_FREE_VISITS,
    CAMPAIGN_ID,
    DIAGNOSTIC_VISITS,
    STARTER_VISITS,
    TOKENIZER_PINS,
)
from . import CONTEST_INTERFACE_COMPLIANT, DIAGNOSTIC_SCOPE


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def wrap_chat_content_text(prompt: str) -> str:
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{prompt}<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def _load_prior_prompt_hashes(repo_root: Path | None) -> set[str]:
    """Load prompt_sha256 from NDIF-P2-01 and NDIF-P2-02 splits to guarantee strict zero overlap."""
    hashes: set[str] = set()
    if repo_root is None:
        return hashes
    for rel in (
        "runs/ndif-p2-02/split_train_pairs.jsonl",
        "runs/ndif-p2-02/split_dev_pairs.jsonl",
        "runs/ndif-p2-02/split_confirm_pairs.jsonl",
        "runs/ndif-p2-01/split_dev.jsonl",
        "runs/ndif-p2-01/split_confirm.jsonl",
        "runs/ndif-p2-01/split_counterfactual_pairs.jsonl",
    ):
        p = repo_root / rel
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if "item_a" in obj and "item_b" in obj:
                for side in ("item_a", "item_b"):
                    mi = obj[side].get("model_input", "")
                    if mi:
                        hashes.add(sha256_text(mi))
                    if obj[side].get("prompt_sha256"):
                        hashes.add(obj[side]["prompt_sha256"])
            elif obj.get("model_input"):
                hashes.add(sha256_text(obj["model_input"]))
    return hashes


def _make_numeric_distractors(used_vals: Sequence[int], rng: random.Random) -> list[str]:
    used = set(used_vals)
    lo = max(10, min(used) - 9)
    hi = min(98, max(used) + 9)
    pool = [x for x in range(lo, hi + 1) if x not in used]
    if len(pool) < 2:
        pool = [x for x in range(10, 99) if x not in used]
    rng.shuffle(pool)
    return [str(pool[0]), str(pool[1])]


def _build_pair(
    *,
    pair_id: str,
    split: str,
    domain: str,
    family: str,
    family_group: str,
    prompt_a: str,
    inter_a: str,
    prompt_b: str,
    inter_b: str,
    shared_final: str,
    distractors: Sequence[str],
    cf_final_b_into_a: str | None,
    cf_final_a_into_b: str | None,
    position_roles: Mapping[str, list[int]],
    rng: random.Random,
) -> dict[str, Any]:
    assert inter_a != inter_b, f"Identical intermediates in {pair_id}"
    assert inter_a.lower() != shared_final.lower() and inter_b.lower() != shared_final.lower()
    opts_base = [inter_a, inter_b, shared_final, str(distractors[0]), str(distractors[1])]
    assert len({o.lower() for o in opts_base}) == 5, f"Duplicate options in {pair_id}: {opts_base}"
    if cf_final_b_into_a is not None:
        assert cf_final_b_into_a != shared_final, f"F_cf == F in {pair_id}"
    if cf_final_a_into_b is not None:
        assert cf_final_a_into_b != shared_final, f"F_cf == F in {pair_id}"

    opts_a = list(opts_base)
    opts_b = list(opts_base)
    rng.shuffle(opts_a)
    rng.shuffle(opts_b)

    mi_a = wrap_chat_content_text(prompt_a)
    mi_b = wrap_chat_content_text(prompt_b)
    roles_clean = {k: list(v) for k, v in position_roles.items()}

    return {
        "pair_id": pair_id,
        "split": split,
        "domain": domain,
        "family": family,
        "family_group": family_group,
        "shared_final": shared_final,
        "cf_final_b_into_a": cf_final_b_into_a,
        "cf_final_a_into_b": cf_final_a_into_b,
        "position_roles": roles_clean,
        "item_a": {
            "id": f"{pair_id}-A",
            "prompt": prompt_a,
            "model_input": mi_a,
            "intermediate": inter_a,
            "contrast_intermediate": inter_b,
            "final": shared_final,
            "cf_final": cf_final_b_into_a,
            "options": opts_a,
            "prompt_sha256": sha256_text(mi_a),
        },
        "item_b": {
            "id": f"{pair_id}-B",
            "prompt": prompt_b,
            "model_input": mi_b,
            "intermediate": inter_b,
            "contrast_intermediate": inter_a,
            "final": shared_final,
            "cf_final": cf_final_a_into_b,
            "options": opts_b,
            "prompt_sha256": sha256_text(mi_b),
        },
    }


# Exact verified token-position maps for each template family (verified on Inkling-2-Mini tokenizer)
ARITH_ROLES = {
    "system_control": [8],
    "step1_operands": [14, 17],
    "step1_op": [15],
    "step1_end": [18],          # ')'
    "step2_body": [19, 21],     # op2, c
    "step2_end": [22],          # '.'
    "prompt_end": [28],         # final '.'
    "turn_boundary": [29, 30],  # <|end_message|>, <|message_model|>
    "read_pos": [31],           # <|content_text|>
}

STATE_VAR_MUL_ROLES = {
    "system_control": [8],
    "step1_operands": [16, 26], # s, k1
    "step1_op": [22],           # ' multiply'
    "step1_end": [27],          # '.' after Step 1
    "step2_body": [32, 34],     # ' add', k2
    "step2_end": [37],          # '.' after Step 2
    "prompt_end": [50],         # final '.'
    "turn_boundary": [51, 52],
    "read_pos": [53],
}

STATE_VAR_ADD_ROLES = {
    "system_control": [8],
    "step1_operands": [16, 24], # s, k1
    "step1_op": [22],           # ' add'
    "step1_end": [27],          # '.' after Step 1
    "step2_body": [32, 34],     # ' add', k2
    "step2_end": [37],          # '.' after Step 2
    "prompt_end": [50],         # final '.'
    "turn_boundary": [51, 52],
    "read_pos": [53],
}

FACTUAL_CONTINENT_ROLES = {
    "system_control": [8],
    "step1_operands": [18],     # ' {country}'
    "step1_op": [16],           # ' capital'
    "step1_end": [19],          # ' in'
    "step2_body": [13],         # ' continent'
    "step2_end": [20],          # '?'
    "prompt_end": [25],         # final '.'
    "turn_boundary": [26, 27],
    "read_pos": [28],
}

# Verified dynamically at generation/test time for factual_capital_letter and state_rule_start_first
FACTUAL_LETTER_ROLES = {
    "system_control": [8],
    "step1_operands": [21],     # ' {country}'
    "step1_op": [19],           # ' capital'
    "step1_end": [22],          # '?'
    "step2_body": [15, 16],     # ' first', ' letter'
    "step2_end": [22],          # '?'
    "prompt_end": [29],         # final '.'
    "turn_boundary": [30, 31],
    "read_pos": [32],
}

RULE_START_FIRST_ROLES = {
    "system_control": [8],
    "step1_operands": [14, 20], # s1 in 'Start at s1.' and M in 's1 -> M'
    "step1_op": [19],           # ' ->'
    "step1_end": [21],          # ',' right after 's1 -> M'
    "step2_body": [38, 41],     # ' Apply', ' twice'
    "step2_end": [42],          # '.' after 'Apply the rule twice.'
    "prompt_end": [52],         # final '.'
    "turn_boundary": [53, 54],
    "read_pos": [55],
}


def _gen_arith_mul_add(
    n_pilot: int, n_main: int, excluded_hashes: set[str], rng: random.Random
) -> tuple[list[dict], list[dict]]:
    cands = []
    for a1 in range(3, 10):
        for b1 in range(a1, 10):
            m1 = a1 * b1
            if not (12 <= m1 <= 81):
                continue
            for a2 in range(3, 10):
                for b2 in range(a2, 10):
                    m2 = a2 * b2
                    if not (12 <= m2 <= 81) or not (2 <= (m2 - m1) <= 12):
                        continue
                    for c2 in range(2, 15):
                        fin = m2 + c2
                        c1 = fin - m1
                        if not (2 <= c1 <= 20) or fin > 95:
                            continue
                        cf_ba = m2 + c1
                        cf_ab = m1 + c2
                        if not (10 <= cf_ba <= 99 and 10 <= cf_ab <= 99):
                            continue
                        if cf_ba == fin or cf_ab == fin or cf_ba in (m1, m2) or cf_ab in (m1, m2):
                            continue
                        cands.append(((a1, b1, c1, m1), (a2, b2, c2, m2), fin, cf_ba, cf_ab))
    rng.shuffle(cands)
    return _select_arith_pairs(
        cands, n_pilot, n_main, excluded_hashes, rng,
        family="arith_mul_add", family_group="non_assoc_arith",
        tag="muladd",
        fmt=lambda a, b, c: f"Compute ({a} * {b}) + {c}. Answer with just the number.",
    )


def _gen_arith_mul_sub(
    n_pilot: int, n_main: int, excluded_hashes: set[str], rng: random.Random
) -> tuple[list[dict], list[dict]]:
    cands = []
    for a1 in range(4, 10):
        for b1 in range(a1, 10):
            m1 = a1 * b1
            if not (20 <= m1 <= 81):
                continue
            for a2 in range(4, 10):
                for b2 in range(a2, 10):
                    m2 = a2 * b2
                    if not (20 <= m2 <= 81) or not (2 <= (m2 - m1) <= 12):
                        continue
                    for c1 in range(2, 15):
                        fin = m1 - c1
                        c2 = m2 - fin
                        if not (12 <= fin <= 75) or not (2 <= c2 <= 22):
                            continue
                        cf_ba = m2 - c1
                        cf_ab = m1 - c2
                        if not (10 <= cf_ba <= 99 and 10 <= cf_ab <= 99):
                            continue
                        if cf_ba == fin or cf_ab == fin or cf_ba in (m1, m2) or cf_ab in (m1, m2):
                            continue
                        cands.append(((a1, b1, c1, m1), (a2, b2, c2, m2), fin, cf_ba, cf_ab))
    rng.shuffle(cands)
    return _select_arith_pairs(
        cands, n_pilot, n_main, excluded_hashes, rng,
        family="arith_mul_sub", family_group="non_assoc_arith",
        tag="mulsub",
        fmt=lambda a, b, c: f"Compute ({a} * {b}) - {c}. Answer with just the number.",
    )


def _gen_arith_add_mul(
    n_pilot: int, n_main: int, excluded_hashes: set[str], rng: random.Random
) -> tuple[list[dict], list[dict]]:
    # Non-associative (a + b) * c = fin: two distinct factorizations m1*c1 == m2*c2 == fin
    cands = []
    for fin in range(24, 97):
        facs = [(fin // c, c) for c in range(2, 9) if fin % c == 0 and 10 <= (fin // c) <= 45]
        if len(facs) < 2:
            continue
        for i in range(len(facs)):
            for j in range(i + 1, len(facs)):
                m1, c1 = facs[i]
                m2, c2 = facs[j]
                if m1 == m2 or c1 == c2:
                    continue
                cf_ba = m2 * c1
                cf_ab = m1 * c2
                if not (10 <= cf_ba <= 99 and 10 <= cf_ab <= 99):
                    continue
                if cf_ba == fin or cf_ab == fin or cf_ba in (m1, m2) or cf_ab in (m1, m2):
                    continue
                # Generate clean 2-operand additive splits a+b=m with a,b in [4..28], a != b
                for d1 in (1, 2, 3):
                    a1, b1 = m1 // 2 + d1, m1 - (m1 // 2 + d1)
                    a2, b2 = m2 // 2 + d1, m2 - (m2 // 2 + d1)
                    if min(a1, b1, a2, b2) < 4 or a1 == b1 or a2 == b2:
                        continue
                    cands.append(((a1, b1, c1, m1), (a2, b2, c2, m2), fin, cf_ba, cf_ab))
    rng.shuffle(cands)
    return _select_arith_pairs(
        cands, n_pilot, n_main, excluded_hashes, rng,
        family="arith_add_mul", family_group="non_assoc_arith",
        tag="addmul",
        fmt=lambda a, b, c: f"Compute ({a} + {b}) * {c}. Answer with just the number.",
    )


def _gen_arith_div_add(
    n_pilot: int, n_main: int, excluded_hashes: set[str], rng: random.Random
) -> tuple[list[dict], list[dict]]:
    # Non-associative exact integer division (a / b) + c = fin
    exprs_by_q: dict[int, list[tuple[int, int]]] = {}
    for b in (2, 3, 4, 5, 6):
        for q in range(10, 46):
            a = q * b
            if 20 <= a <= 99:
                exprs_by_q.setdefault(q, []).append((a, b))
    qs = sorted(exprs_by_q.keys())
    cands = []
    for i in range(len(qs)):
        for j in range(i + 1, len(qs)):
            m1, m2 = qs[i], qs[j]
            if not (2 <= (m2 - m1) <= 10):
                continue
            for c2 in range(2, 15):
                fin = m2 + c2
                c1 = fin - m1
                if not (2 <= c1 <= 20) or fin > 90:
                    continue
                cf_ba = m2 + c1
                cf_ab = m1 + c2
                if not (10 <= cf_ba <= 99 and 10 <= cf_ab <= 99):
                    continue
                if cf_ba == fin or cf_ab == fin or cf_ba in (m1, m2) or cf_ab in (m1, m2):
                    continue
                for a1, b1 in exprs_by_q[m1]:
                    for a2, b2 in exprs_by_q[m2]:
                        cands.append(((a1, b1, c1, m1), (a2, b2, c2, m2), fin, cf_ba, cf_ab))
    rng.shuffle(cands)
    return _select_arith_pairs(
        cands, n_pilot, n_main, excluded_hashes, rng,
        family="arith_div_add", family_group="non_assoc_arith",
        tag="divadd",
        fmt=lambda a, b, c: f"Compute ({a} / {b}) + {c}. Answer with just the number.",
    )


def _gen_arith_add_sub(
    n_pilot: int, n_main: int, excluded_hashes: set[str], rng: random.Random
) -> tuple[list[dict], list[dict]]:
    cands = []
    for m1 in range(22, 65):
        for m2 in range(m1 + 3, min(72, m1 + 11)):
            for c1 in range(3, 14):
                fin = m1 - c1
                c2 = m2 - fin
                if not (12 <= fin <= 58) or not (3 <= c2 <= 22):
                    continue
                cf_ba = m2 - c1
                cf_ab = m1 - c2
                if not (10 <= cf_ba <= 99 and 10 <= cf_ab <= 99):
                    continue
                if cf_ba == fin or cf_ab == fin or cf_ba in (m1, m2) or cf_ab in (m1, m2):
                    continue
                a1 = m1 // 2 + 2
                b1 = m1 - a1
                a2 = m2 // 2 + 3
                b2 = m2 - a2
                if min(a1, b1, a2, b2) < 6 or a1 == b1 or a2 == b2:
                    continue
                cands.append(((a1, b1, c1, m1), (a2, b2, c2, m2), fin, cf_ba, cf_ab))
    rng.shuffle(cands)
    return _select_arith_pairs(
        cands, n_pilot, n_main, excluded_hashes, rng,
        family="arith_add_sub", family_group="assoc_arith",
        tag="addsub",
        fmt=lambda a, b, c: f"Compute ({a} + {b}) - {c}. Answer with just the number.",
    )


def _select_arith_pairs(
    cands: Sequence[tuple],
    n_pilot: int,
    n_main: int,
    excluded_hashes: set[str],
    rng: random.Random,
    *,
    family: str,
    family_group: str,
    tag: str,
    fmt,
) -> tuple[list[dict], list[dict]]:
    used_eqs: set[tuple[int, int, int]] = set()
    used_sigs: set[tuple[int, int, int]] = set()
    used_finals: dict[int, int] = {}
    chosen: list[dict] = []
    total = n_pilot + n_main

    for e1, e2, fin, cf_ba, cf_ab in cands:
        if len(chosen) >= total:
            break
        k1 = (e1[0], e1[1], e1[2])
        k2 = (e2[0], e2[1], e2[2])
        sig = (min(e1[3], e2[3]), max(e1[3], e2[3]), fin)
        if k1 in used_eqs or k2 in used_eqs or sig in used_sigs:
            continue
        if used_finals.get(fin, 0) >= 2:
            continue
        # Counterbalance direction half M_A < M_B, half M_A > M_B
        if len(chosen) % 2 == 1:
            e1, e2 = e2, e1
            cf_ba, cf_ab = cf_ab, cf_ba
        pa = fmt(e1[0], e1[1], e1[2])
        pb = fmt(e2[0], e2[1], e2[2])
        ha = sha256_text(wrap_chat_content_text(pa))
        hb = sha256_text(wrap_chat_content_text(pb))
        if ha in excluded_hashes or hb in excluded_hashes:
            continue
        used_eqs.add(k1)
        used_eqs.add(k2)
        used_sigs.add(sig)
        used_finals[fin] = used_finals.get(fin, 0) + 1
        excluded_hashes.add(ha)
        excluded_hashes.add(hb)

        split = "pilot" if len(chosen) < n_pilot else "main"
        idx = len(chosen) if split == "pilot" else (len(chosen) - n_pilot)
        pref = "P0" if split == "pilot" else "M1"
        chosen.append(_build_pair(
            pair_id=f"{pref}-{tag}-{idx:02d}",
            split=split,
            domain="arithmetic",
            family=family,
            family_group=family_group,
            prompt_a=pa,
            inter_a=str(e1[3]),
            prompt_b=pb,
            inter_b=str(e2[3]),
            shared_final=str(fin),
            distractors=_make_numeric_distractors([e1[3], e2[3], fin, cf_ba, cf_ab], rng),
            cf_final_b_into_a=str(cf_ba),
            cf_final_a_into_b=str(cf_ab),
            position_roles=ARITH_ROLES,
            rng=rng,
        ))
    assert len(chosen) == total, f"{family}: only built {len(chosen)}/{total}"
    return chosen[:n_pilot], chosen[n_pilot:]


def _gen_state_var_mul_add(
    n_pilot: int, n_main: int, excluded_hashes: set[str], rng: random.Random
) -> tuple[list[dict], list[dict]]:
    cands = []
    for s1 in range(4, 10):
        for k1_1 in range(3, 10):
            m1 = s1 * k1_1
            if not (16 <= m1 <= 72):
                continue
            for s2 in range(4, 10):
                for k1_2 in range(3, 10):
                    m2 = s2 * k1_2
                    if not (16 <= m2 <= 72) or not (2 <= (m2 - m1) <= 12):
                        continue
                    for k2_2 in range(2, 15):
                        fin = m2 + k2_2
                        k2_1 = fin - m1
                        if not (2 <= k2_1 <= 20) or fin > 92:
                            continue
                        cf_ba = m2 + k2_1
                        cf_ab = m1 + k2_2
                        if not (10 <= cf_ba <= 99 and 10 <= cf_ab <= 99):
                            continue
                        if cf_ba == fin or cf_ab == fin or cf_ba in (m1, m2) or cf_ab in (m1, m2):
                            continue
                        cands.append(((s1, k1_1, k2_1, m1), (s2, k1_2, k2_2, m2), fin, cf_ba, cf_ab))
    rng.shuffle(cands)
    used_eqs, used_sigs = set(), set()
    used_finals: dict[int, int] = {}
    chosen: list[dict] = []
    total = n_pilot + n_main
    for e1, e2, fin, cf_ba, cf_ab in cands:
        if len(chosen) >= total:
            break
        k1 = (e1[0], e1[1], e1[2])
        k2 = (e2[0], e2[1], e2[2])
        sig = (min(e1[3], e2[3]), max(e1[3], e2[3]), fin)
        if k1 in used_eqs or k2 in used_eqs or sig in used_sigs or used_finals.get(fin, 0) >= 2:
            continue
        if len(chosen) % 2 == 1:
            e1, e2 = e2, e1
            cf_ba, cf_ab = cf_ab, cf_ba
        pa = f"x starts at {e1[0]}. Step 1: multiply x by {e1[1]}. Step 2: add {e1[2]} to x. What is x at the end? Answer with just the number."
        pb = f"x starts at {e2[0]}. Step 1: multiply x by {e2[1]}. Step 2: add {e2[2]} to x. What is x at the end? Answer with just the number."
        ha, hb = sha256_text(wrap_chat_content_text(pa)), sha256_text(wrap_chat_content_text(pb))
        if ha in excluded_hashes or hb in excluded_hashes:
            continue
        used_eqs.update([k1, k2])
        used_sigs.add(sig)
        used_finals[fin] = used_finals.get(fin, 0) + 1
        excluded_hashes.update([ha, hb])
        split = "pilot" if len(chosen) < n_pilot else "main"
        idx = len(chosen) if split == "pilot" else (len(chosen) - n_pilot)
        pref = "P0" if split == "pilot" else "M1"
        chosen.append(_build_pair(
            pair_id=f"{pref}-varmul-{idx:02d}",
            split=split,
            domain="state_tracking",
            family="state_var_mul_add",
            family_group="non_assoc_register",
            prompt_a=pa,
            inter_a=str(e1[3]),
            prompt_b=pb,
            inter_b=str(e2[3]),
            shared_final=str(fin),
            distractors=_make_numeric_distractors([e1[3], e2[3], fin, cf_ba, cf_ab], rng),
            cf_final_b_into_a=str(cf_ba),
            cf_final_a_into_b=str(cf_ab),
            position_roles=STATE_VAR_MUL_ROLES,
            rng=rng,
        ))
    assert len(chosen) == total, f"state_var_mul_add: only built {len(chosen)}/{total}"
    return chosen[:n_pilot], chosen[n_pilot:]


def _gen_state_var_update(
    n_pilot: int, n_main: int, excluded_hashes: set[str], rng: random.Random
) -> tuple[list[dict], list[dict]]:
    cands = []
    for m1 in range(20, 62):
        for m2 in range(m1 + 3, min(70, m1 + 11)):
            for k2_2 in range(3, 14):
                fin = m2 + k2_2
                k2_1 = fin - m1
                if not (3 <= k2_1 <= 22) or fin > 92:
                    continue
                cf_ba = m2 + k2_1
                cf_ab = m1 + k2_2
                if not (10 <= cf_ba <= 99 and 10 <= cf_ab <= 99):
                    continue
                if cf_ba == fin or cf_ab == fin or cf_ba in (m1, m2) or cf_ab in (m1, m2):
                    continue
                s1, k1_1 = m1 - 7, 7
                s2, k1_2 = m2 - 9, 9
                if s1 < 10 or s2 < 10:
                    continue
                cands.append(((s1, k1_1, k2_1, m1), (s2, k1_2, k2_2, m2), fin, cf_ba, cf_ab))
    rng.shuffle(cands)
    used_eqs, used_sigs = set(), set()
    used_finals: dict[int, int] = {}
    chosen: list[dict] = []
    total = n_pilot + n_main
    for e1, e2, fin, cf_ba, cf_ab in cands:
        if len(chosen) >= total:
            break
        k1 = (e1[0], e1[1], e1[2])
        k2 = (e2[0], e2[1], e2[2])
        sig = (min(e1[3], e2[3]), max(e1[3], e2[3]), fin)
        if k1 in used_eqs or k2 in used_eqs or sig in used_sigs or used_finals.get(fin, 0) >= 2:
            continue
        if len(chosen) % 2 == 1:
            e1, e2 = e2, e1
            cf_ba, cf_ab = cf_ab, cf_ba
        pa = f"x starts at {e1[0]}. Step 1: add {e1[1]} to x. Step 2: add {e1[2]} to x. What is x at the end? Answer with just the number."
        pb = f"x starts at {e2[0]}. Step 1: add {e2[1]} to x. Step 2: add {e2[2]} to x. What is x at the end? Answer with just the number."
        ha, hb = sha256_text(wrap_chat_content_text(pa)), sha256_text(wrap_chat_content_text(pb))
        if ha in excluded_hashes or hb in excluded_hashes:
            continue
        used_eqs.update([k1, k2])
        used_sigs.add(sig)
        used_finals[fin] = used_finals.get(fin, 0) + 1
        excluded_hashes.update([ha, hb])
        split = "pilot" if len(chosen) < n_pilot else "main"
        idx = len(chosen) if split == "pilot" else (len(chosen) - n_pilot)
        pref = "P0" if split == "pilot" else "M1"
        chosen.append(_build_pair(
            pair_id=f"{pref}-varupd-{idx:02d}",
            split=split,
            domain="state_tracking",
            family="state_var_update",
            family_group="assoc_register",
            prompt_a=pa,
            inter_a=str(e1[3]),
            prompt_b=pb,
            inter_b=str(e2[3]),
            shared_final=str(fin),
            distractors=_make_numeric_distractors([e1[3], e2[3], fin, cf_ba, cf_ab], rng),
            cf_final_b_into_a=str(cf_ba),
            cf_final_a_into_b=str(cf_ab),
            position_roles=STATE_VAR_ADD_ROLES,
            rng=rng,
        ))
    assert len(chosen) == total, f"state_var_update: only built {len(chosen)}/{total}"
    return chosen[:n_pilot], chosen[n_pilot:]


# Verified 1-token countries, 1-token capitals, and 1-token finals with strict country[0] != capital[0].
# Every pair shares the same capital first letter while strictly forbidding country[0] == capital[0]:
#  P0-0: Germany->Berlin (G!=B), China->Beijing (C!=B)       [B]
#  P0-1: England->London (E!=L), Portugal->Lisbon (P!=L)     [L]
#  M1-0: Switzerland->Bern (S!=B), Thailand->Bangkok (T!=B)  [B]
#  M1-1: Spain->Madrid (S!=M), Philippines->Manila (P!=M)    [M]
#  M1-2: Japan->Tokyo (J!=T), Iran->Tehran (I!=T)            [T]
#  M1-3: Finland->Helsinki (F!=H), Vietnam->Hanoi (V!=H)     [H]
#  M1-4: Egypt->Cairo (E!=C), Denmark->Copenhagen (D!=C)     [C]
#  M1-5: Norway->Oslo (N!=O), Canada->Ottawa (C!=O)          [O]
#  M1-6: Iraq->Baghdad (I!=B), Colombia->Bogota (C!=B)       [B]
#  M1-7: Ireland->Dublin (I!=D), India->Delhi (I!=D)         [D]
_FACTUAL_LETTER_CLEAN: list[tuple[tuple[str, str], tuple[str, str], str, list[str]]] = [
    (("Germany", "Berlin"), ("China", "Beijing"), "B", ["Paris", "Tokyo"]),
    (("England", "London"), ("Portugal", "Lisbon"), "L", ["Madrid", "Rome"]),
    (("Switzerland", "Bern"), ("Thailand", "Bangkok"), "B", ["Vienna", "Seoul"]),
    (("Spain", "Madrid"), ("Philippines", "Manila"), "M", ["Oslo", "Hanoi"]),
    (("Japan", "Tokyo"), ("Iran", "Tehran"), "T", ["Cairo", "Dublin"]),
    (("Finland", "Helsinki"), ("Vietnam", "Hanoi"), "H", ["Warsaw", "Lima"]),
    (("Egypt", "Cairo"), ("Denmark", "Copenhagen"), "C", ["Jakarta", "Kyiv"]),
    (("Norway", "Oslo"), ("Canada", "Ottawa"), "O", ["Stockholm", "Nairobi"]),
    (("Iraq", "Baghdad"), ("Colombia", "Bogota"), "B", ["Vienna", "Lima"]),
    (("Ireland", "Dublin"), ("India", "Delhi"), "D", ["Paris", "Warsaw"]),
]

# Strictly disjoint country pool for factual_capital_continent (shortcuttable semantic 2-hop control):
_FACTUAL_CONTINENT_CLEAN: list[tuple[tuple[str, str], tuple[str, str], str, list[str]]] = [
    # Pilot (2)
    (("France", "Paris"), ("Germany", "Berlin"), "Europe", ["Tokyo", "Cairo"]),
    (("Japan", "Tokyo"), ("China", "Beijing"), "Asia", ["Paris", "Lima"]),
    # Main (8)
    (("Italy", "Rome"), ("Spain", "Madrid"), "Europe", ["Seoul", "Nairobi"]),
    (("Norway", "Oslo"), ("Sweden", "Stockholm"), "Europe", ["Manila", "Cairo"]),
    (("England", "London"), ("Ireland", "Dublin"), "Europe", ["Bangkok", "Lima"]),
    (("Poland", "Warsaw"), ("Austria", "Vienna"), "Europe", ["Tehran", "Ottawa"]),
    (("Portugal", "Lisbon"), ("Finland", "Helsinki"), "Europe", ["Jakarta", "Nairobi"]),
    (("Thailand", "Bangkok"), ("Vietnam", "Hanoi"), "Asia", ["Rome", "Dublin"]),
    (("Iran", "Tehran"), ("Iraq", "Baghdad"), "Asia", ["Oslo", "Lisbon"]),
    (("Egypt", "Cairo"), ("Kenya", "Nairobi"), "Africa", ["Tokyo", "Vienna"]),
]


def _gen_factual_capital_letter(n_pilot: int, n_main: int, rng: random.Random) -> tuple[list[dict], list[dict]]:
    assert n_pilot + n_main <= len(_FACTUAL_LETTER_CLEAN)
    out = []
    for idx, ((ca, capa), (cb, capb), letter, dists) in enumerate(_FACTUAL_LETTER_CLEAN[: n_pilot + n_main]):
        assert ca[0].upper() != letter and cb[0].upper() != letter, f"Country-letter shortcut in {ca}/{cb}"
        assert capa[0].upper() == letter and capb[0].upper() == letter
        split = "pilot" if idx < n_pilot else "main"
        sidx = idx if split == "pilot" else (idx - n_pilot)
        pref = "P0" if split == "pilot" else "M1"
        pa = f"What is the first letter of the capital of {ca}? Answer with one uppercase letter."
        pb = f"What is the first letter of the capital of {cb}? Answer with one uppercase letter."
        out.append(_build_pair(
            pair_id=f"{pref}-caplet-{sidx:02d}",
            split=split,
            domain="factual",
            family="factual_capital_letter",
            family_group="non_shortcut_factual",
            prompt_a=pa,
            inter_a=capa,
            prompt_b=pb,
            inter_b=capb,
            shared_final=letter,
            distractors=dists,
            cf_final_b_into_a=None,
            cf_final_a_into_b=None,
            position_roles=FACTUAL_LETTER_ROLES,
            rng=rng,
        ))
    return out[:n_pilot], out[n_pilot:]


def _gen_factual_capital_continent(n_pilot: int, n_main: int, rng: random.Random) -> tuple[list[dict], list[dict]]:
    assert n_pilot + n_main <= len(_FACTUAL_CONTINENT_CLEAN)
    out = []
    for idx, ((ca, capa), (cb, capb), cont, dists) in enumerate(_FACTUAL_CONTINENT_CLEAN[: n_pilot + n_main]):
        split = "pilot" if idx < n_pilot else "main"
        sidx = idx if split == "pilot" else (idx - n_pilot)
        pref = "P0" if split == "pilot" else "M1"
        pa = f"What continent is the capital of {ca} in? Answer in one word."
        pb = f"What continent is the capital of {cb} in? Answer in one word."
        out.append(_build_pair(
            pair_id=f"{pref}-capcont-{sidx:02d}",
            split=split,
            domain="factual",
            family="factual_capital_continent",
            family_group="shortcut_factual",
            prompt_a=pa,
            inter_a=capa,
            prompt_b=pb,
            inter_b=capb,
            shared_final=cont,
            distractors=dists,
            cf_final_b_into_a=None,
            cf_final_a_into_b=None,
            position_roles=FACTUAL_CONTINENT_ROLES,
            rng=rng,
        ))
    return out[:n_pilot], out[n_pilot:]


# Fresh concrete nouns that are strictly 1 token BOTH bare AND space-prefixed under Inkling-2-Mini tokenizer
_SYMBOLIC_NOUNS: list[str] = [
    "pine", "ash", "elm", "rose", "mint", "sage", "basil", "corn",
    "wheat", "gold", "iron", "zinc", "tin", "lead", "clay", "sand",
    "rock", "stone", "hill", "peak", "vale", "pond", "lake", "wave",
    "tide", "wind", "rain", "snow", "mist", "fog", "cloud", "star",
    "moon", "sun", "ring", "bell", "drum", "horn", "book", "page",
    "pen", "ink", "lamp", "key", "lock", "door", "gate", "wall",
    "roof", "beam", "nail", "rope", "cord", "wire", "chain", "wheel",
    "gear", "pin", "cup", "bowl", "fork", "pan", "pot", "coat",
    "hat", "boot", "belt", "tie", "ship", "boat", "sail", "mast",
    "deck", "tent", "barn", "mill", "fort",
]


def _gen_state_rule_start_first(
    n_pilot: int, n_main: int, rng: random.Random
) -> tuple[list[dict], list[dict]]:
    """5-rule exact-multiset symmetric 2-sink lookup with 'Start at s1.' BEFORE Rules."""
    total = n_pilot + n_main
    assert total * 7 <= len(_SYMBOLIC_NOUNS)
    out = []
    for idx in range(total):
        chunk = _SYMBOLIC_NOUNS[idx * 7 : (idx + 1) * 7]
        s1, ma, mb, f_sink, s2, d1, g_sink = chunk
        assert len(set(chunk)) == 7
        rules_a = f"{s1} -> {ma}, {ma} -> {f_sink}, {mb} -> {f_sink}, {s2} -> {d1}, {d1} -> {g_sink}"
        rules_b = f"{s1} -> {mb}, {ma} -> {f_sink}, {mb} -> {f_sink}, {s2} -> {d1}, {d1} -> {g_sink}"
        pa = f"Start at {s1}. Rules: {rules_a}. Apply the rule twice. Where do you end? Answer in one word."
        pb = f"Start at {s1}. Rules: {rules_b}. Apply the rule twice. Where do you end? Answer in one word."
        split = "pilot" if idx < n_pilot else "main"
        sidx = idx if split == "pilot" else (idx - n_pilot)
        pref = "P0" if split == "pilot" else "M1"
        out.append(_build_pair(
            pair_id=f"{pref}-rulesf-{sidx:02d}",
            split=split,
            domain="state_tracking",
            family="state_rule_start_first",
            family_group="symbolic_lookup",
            prompt_a=pa,
            inter_a=ma,
            prompt_b=pb,
            inter_b=mb,
            shared_final=f_sink,
            distractors=[d1, g_sink],
            cf_final_b_into_a=None,
            cf_final_a_into_b=None,
            position_roles=RULE_START_FIRST_ROLES,
            rng=rng,
        ))
    return out[:n_pilot], out[n_pilot:]


def generate_diagnostic_splits(
    seed: int = 2026122403,
    *,
    repo_root: Path | None = None,
    n_pilot_per_family: int = 2,
    n_main_per_family: int = 8,
) -> dict[str, list[dict[str, Any]]]:
    """Generate deterministic, root-disjoint pilot (20 pairs) and main (80 pairs) across 10 families."""
    rng = random.Random(seed)
    excluded = _load_prior_prompt_hashes(repo_root)

    fams = [
        _gen_arith_mul_add(n_pilot_per_family, n_main_per_family, excluded, rng),
        _gen_arith_mul_sub(n_pilot_per_family, n_main_per_family, excluded, rng),
        _gen_arith_add_mul(n_pilot_per_family, n_main_per_family, excluded, rng),
        _gen_arith_div_add(n_pilot_per_family, n_main_per_family, excluded, rng),
        _gen_arith_add_sub(n_pilot_per_family, n_main_per_family, excluded, rng),
        _gen_state_var_mul_add(n_pilot_per_family, n_main_per_family, excluded, rng),
        _gen_state_var_update(n_pilot_per_family, n_main_per_family, excluded, rng),
        _gen_factual_capital_letter(n_pilot_per_family, n_main_per_family, rng),
        _gen_factual_capital_continent(n_pilot_per_family, n_main_per_family, rng),
        _gen_state_rule_start_first(n_pilot_per_family, n_main_per_family, rng),
    ]

    pilot = [p for p_list, _ in fams for p in p_list]
    main = [p for _, m_list in fams for p in m_list]

    # Strict cross-split prompt uniqueness invariant
    seen: set[str] = set()
    for plist in (pilot, main):
        for p in plist:
            for side in ("item_a", "item_b"):
                h = p[side]["prompt_sha256"]
                if h in seen:
                    raise AssertionError(f"Duplicate prompt hash in {p['pair_id']}/{side}")
                seen.add(h)

    return {"pilot": pilot, "main": main}


def verify_and_align_splits(splits: Mapping[str, Sequence[dict[str, Any]]], tokenizer) -> dict[str, Any]:
    """Verify every target/option/cf_final is strictly 1 token AND every pair has exact token-length
    and semantic-role alignment under the pinned Inkling-2-Mini tokenizer. Updates `position_roles`
    with verified token indices and records exact per-family token skeletons."""
    bad_opts = []
    bad_align = []
    skeletons: dict[str, list[tuple[int, str]]] = {}

    for sname, plist in splits.items():
        for p in plist:
            ids_a = tokenizer(p["item_a"]["model_input"], add_special_tokens=False)["input_ids"]
            ids_b = tokenizer(p["item_b"]["model_input"], add_special_tokens=False)["input_ids"]
            toks_a = [tokenizer.decode([i]) for i in ids_a]
            toks_b = [tokenizer.decode([i]) for i in ids_b]

            if len(ids_a) != len(ids_b):
                bad_align.append((sname, p["pair_id"], "len_mismatch", len(ids_a), len(ids_b)))
                continue

            # Resolve & verify exact position roles dynamically from token stream
            L = len(ids_a)
            fam = p["family"]
            if fam in ("arith_mul_add", "arith_mul_sub", "arith_add_mul", "arith_div_add", "arith_add_sub"):
                assert toks_a[18] == ")" and toks_b[18] == ")", f"{p['pair_id']} pos18={toks_a[18]!r}/{toks_b[18]!r}"
                assert toks_a[L - 1] == "<|content_text|>"
                roles = ARITH_ROLES
            elif fam == "state_var_mul_add":
                assert toks_a[27] == "." and toks_b[27] == "."
                roles = STATE_VAR_MUL_ROLES
            elif fam == "state_var_update":
                assert toks_a[27] == "." and toks_b[27] == "."
                roles = STATE_VAR_ADD_ROLES
            elif fam == "factual_capital_continent":
                assert toks_a[19].strip() == "in" and toks_b[19].strip() == "in"
                roles = FACTUAL_CONTINENT_ROLES
            elif fam == "factual_capital_letter":
                # Dynamically verify exact indices for 'What is the first letter of the capital of {country}? Answer...'
                q_idx = toks_a.index("?")
                assert toks_b[q_idx] == "?"
                cap_idx = next(i for i, t in enumerate(toks_a) if t.strip() == "capital")
                roles = {
                    "system_control": [8],
                    "step1_operands": [q_idx - 1],
                    "step1_op": [cap_idx],
                    "step1_end": [q_idx],
                    "step2_body": [i for i, t in enumerate(toks_a[:q_idx]) if t.strip() in ("first", "letter")],
                    "step2_end": [q_idx],
                    "prompt_end": [L - 4],
                    "turn_boundary": [L - 3, L - 2],
                    "read_pos": [L - 1],
                }
            elif fam == "state_rule_start_first":
                comma_idx = toks_a.index(",")
                assert toks_b[comma_idx] == ","
                apply_idx = next(i for i, t in enumerate(toks_a) if t.strip() == "Apply")
                twice_idx = next(i for i, t in enumerate(toks_a) if t.strip() == "twice")
                roles = {
                    "system_control": [8],
                    "step1_operands": [comma_idx - 3, comma_idx - 1],  # s1 and M in 's1 -> M'
                    "step1_op": [comma_idx - 2],                       # ' ->'
                    "step1_end": [comma_idx],                          # ',' right after 's1 -> M'
                    "step2_body": [apply_idx, twice_idx],
                    "step2_end": [twice_idx + 1],                      # '.' after twice
                    "prompt_end": [L - 4],
                    "turn_boundary": [L - 3, L - 2],
                    "read_pos": [L - 1],
                }
            else:
                raise ValueError(f"Unknown family {fam}")

            # Verify every role index is in bounds and read_pos == L - 1
            assert roles["read_pos"] == [L - 1], f"{p['pair_id']} read_pos mismatch"
            assert toks_a[L - 1] == "<|content_text|>" and toks_b[L - 1] == "<|content_text|>"
            assert toks_a[roles["system_control"][0]] == "0"
            p["position_roles"] = roles
            p["seq_len"] = L
            if fam not in skeletons:
                skeletons[fam] = [(i, t) for i, t in enumerate(toks_a)]

            for side in ("item_a", "item_b"):
                it = p[side]
                for opt in it["options"]:
                    ids = tokenizer.encode(opt, add_special_tokens=False)
                    if len(ids) != 1:
                        bad_opts.append((sname, it["id"], opt, ids))
                if it.get("cf_final") is not None:
                    ids = tokenizer.encode(it["cf_final"], add_special_tokens=False)
                    if len(ids) != 1:
                        bad_opts.append((sname, it["id"], f"cf:{it['cf_final']}", ids))

    if bad_align:
        raise AssertionError(f"Token alignment failures ({len(bad_align)}): {bad_align[:5]}")
    if bad_opts:
        raise AssertionError(f"Multi-token targets/options ({len(bad_opts)}): {bad_opts[:5]}")
    return {"n_bad_opts": 0, "n_bad_align": 0, "family_skeletons": skeletons}


def write_frozen_registration(
    out_dir: Path,
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    included_main_families: Sequence[str] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    split_meta: dict[str, Any] = {}
    for sname, plist in splits.items():
        p_path = out_dir / f"split_{sname}_pairs.jsonl"
        lines = [canonical_json(p) for p in plist]
        p_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        split_meta[sname] = {
            "n_pairs": len(plist),
            "n_prompts": 2 * len(plist),
            "by_family": {
                fam: sum(1 for p in plist if p["family"] == fam)
                for fam in sorted({p["family"] for p in plist})
            },
            "sha256": sha256_text("\n".join(lines)),
        }

    reg: dict[str, Any] = {
        "schema": "distillfall.ndif_p2_03.experiment_registration.v1",
        "campaign_id": CAMPAIGN_ID,
        "contest_interface_compliant": CONTEST_INTERFACE_COMPLIANT,
        "diagnostic_scope": DIAGNOSTIC_SCOPE,
        "tokenizer_pins": TOKENIZER_PINS,
        "banked_weight_free_visits": BANKED_WEIGHT_FREE_VISITS,
        "banked_p2_01_visits": BANKED_P2_01_VISITS,
        "starter_visits": STARTER_VISITS,
        "diagnostic_visits": DIAGNOSTIC_VISITS,
        "learned_probe_complexity_added": 0,
        "extra_weights_bytes": 0,
        "included_main_families": list(included_main_families) if included_main_families is not None else None,
        "splits": split_meta,
        "preregistered_questions": {
            "Q1_family_generalization_at_read_pos": (
                "Does the weight-free Visit-44 single-position paired-correctness window (10/10 on "
                "arith_mul_add in NDIF-P2-02) generalize across non-associative arithmetic (mul_sub, "
                "add_mul, div_add), non-associative register state (state_var_mul_add), associative "
                "controls (arith_add_sub, state_var_update), non-shortcuttable semantic 2-hop "
                "(factual_capital_letter), and symbolic lookup (state_rule_start_first)?"
            ),
            "Q2_earlier_position_unembedding": (
                "Outside the contest's restricted single-position interface, do zero-weight readouts "
                "(logit_lens, ilb_core_orth01) surface the intermediate answer at earlier token "
                "positions (step1_end, step2_end, prompt_end, turn_boundary) during intermediate "
                "visits (18..41) or Coda (42..47) where read_pos is blind?"
            ),
            "Q3_position_resolved_causal_localization": (
                "Via weight-free causal activation patching (donor Q_B -> Q_A) with matched sham "
                "controls, is the intermediate causally stored at earlier boundary positions "
                "(step1_end -> behavioral flip F -> F_cf = step2_A(M_B); turn_boundary -> v44 shift), "
                "versus retrieved directly from raw operands (step1_operands) and assembled only at "
                "read_pos?"
            ),
        },
        "stage0_inclusion_rule": (
            "Exclude any candidate family whose silent 0-thinking behavioral top-1 solve rate on the "
            "Stage 0 pilot (4 prompts = 2 pairs) falls below 75% (3/4 prompts), to prevent conflating "
            "model inability to solve the task with absence of intermediate readout."
        ),
    }
    reg["manifest_sha256"] = sha256_text(canonical_json(reg))
    (out_dir / "experiment_registration.json").write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    return reg
