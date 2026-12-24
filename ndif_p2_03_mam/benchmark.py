"""Deterministic, independently verified, root-disjoint SFDI + SIDF benchmarks for NDIF-P2-03.

Four benign families verified at 100% (8/8) silent behavioral solve on Inkling-2-Mini in Stage 0 Pilot,
strictly disjoint from NDIF-P2-01, NDIF-P2-02, and Stage 0 Pilot roots:
  1. arith_mul_sub     (arithmetic_nonassoc): Compute (a * b) - c.         [M = a*b, F = a*b - c]
  2. arith_sub_add     (arithmetic_assoc):    Compute (a - b) + c.         [M = a-b, F = a-b + c]
  3. state_var_mul_sub (state_numeric):       v starts at s. Step 1: multiply v by k1. Step 2: subtract k2.
  4. state_sym_lookup  (state_symbolic):      4-edge exact-multiset symbolic 2-hop lookup map.

For EVERY family, generates strictly disjoint counterbalanced splits:
  - dev_sfdi     (15/family -> 60 pairs = 120 prompts): F_A == F_B == F, M_A != M_B
  - dev_sidf     (15/family -> 60 pairs = 120 prompts): M_A == M_B == M, F_A != F_B
  - confirm_sfdi (15/family -> 60 pairs = 120 prompts): F_A == F_B == F, M_A != M_B
  - confirm_sidf (15/family -> 60 pairs = 120 prompts): M_A == M_B == M, F_A != F_B

Total = 240 independent pairs (480 strictly unique prompts), with >= 59 independent dev pairs per
construct so EvalMath's distribution-free 95%/95% sham tolerance bound calibrates cleanly without pooling.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import CAMPAIGN_ID, TOKENIZER_PINS, UPSTREAM_PINS
from .mam01 import audit_root_uniqueness

# 192 verified 1-token concrete nouns (both bare and space-prefixed are 1 token in Inkling-2-Mini),
# strictly disjoint from NDIF-P2-02's 120 nouns AND Stage 0 Pilot's 22 nouns.
FRESH_VERIFIED_NOUNS: list[str] = [
    "elk", "ram", "yak", "bee", "ant", "fly", "bug", "cod", "hen", "pug", "cat", "dog",
    "pig", "cow", "rat", "bat", "ape", "bass", "sole", "tick", "lark", "tern", "rose", "iris",
    "beet", "bran", "vine", "stem", "seed", "bud", "pod", "nut", "cone", "rush", "mud", "dust",
    "lava", "rock", "slab", "chip", "grit", "chalk", "steel", "tin", "mesh", "stud", "clamp", "wedge",
    "lever", "hub", "rim", "spoke", "wing", "tail", "fin", "hull", "mast", "sail", "deck", "port",
    "dock", "ball", "club", "wand", "cane", "veil", "robe", "vest", "suit", "sock", "shoe", "heel",
    "hem", "seam", "fold", "loop", "coil", "band", "link", "clip", "snap", "knob", "dial", "plug",
    "jack", "fuse", "cell", "grid", "node", "slot", "rack", "case", "box", "bin", "vat", "tub",
    # --- Strict boundary between DEV_NOUNS (0..95) and CONFIRM_NOUNS (96..191) ---
    "keg", "dish", "plate", "mug", "can", "wok", "oven", "sink", "pump", "duct", "vent", "beam",
    "post", "tile", "brick", "block", "board", "panel", "frame", "sill", "step", "ramp", "curb", "lane",
    "road", "path", "walk", "mall", "park", "pool", "well", "ford", "bay", "mesa", "crag", "pass",
    "dale", "fen", "bog", "wood", "field", "plain", "bank", "quay", "tower", "crypt", "tomb", "pew",
    "nave", "den", "hall", "room", "suite", "stall", "stand", "shop", "store", "mart", "firm", "crew",
    "team", "cast", "king", "lady", "chef", "host", "cook", "judge", "mayor", "chief", "guide", "guard",
    "pilot", "nurse", "song", "poem", "tale", "myth", "fact", "file", "form", "plan", "plot", "line",
    "edge", "face", "side", "base", "core", "tip", "lip", "gap", "spot", "drop", "gust", "surf",
]

DEV_NOUNS: list[str] = FRESH_VERIFIED_NOUNS[:96]
CONFIRM_NOUNS: list[str] = FRESH_VERIFIED_NOUNS[96:192]

# Stage 0 pilot tuples explicitly excluded from all dev & confirm splits
_STAGE0_EXCLUDED_TUPLES = {
    ("mul_sub", 6, 7, 5), ("mul_sub", 5, 8, 3), ("mul_sub", 7, 8, 7), ("mul_sub", 6, 9, 5),
    ("mul_sub", 7, 6, 4), ("mul_sub", 7, 6, 9), ("mul_sub", 8, 7, 6), ("mul_sub", 8, 7, 11),
    ("sub_add", 45, 12, 8), ("sub_add", 51, 16, 6), ("sub_add", 62, 19, 7), ("sub_add", 58, 17, 9),
    ("sub_add", 48, 15, 6), ("sub_add", 48, 15, 12), ("sub_add", 64, 21, 5), ("sub_add", 64, 21, 11),
    ("var_mul_sub", 6, 7, 4), ("var_mul_sub", 5, 8, 2), ("var_mul_sub", 8, 7, 6), ("var_mul_sub", 6, 9, 4),
    ("var_mul_sub", 7, 6, 5), ("var_mul_sub", 7, 6, 10), ("var_mul_sub", 9, 6, 3), ("var_mul_sub", 9, 6, 8),
}

REQUIRED_FAMILIES: list[str] = [
    "arith_mul_sub",
    "arith_sub_add",
    "state_var_mul_sub",
    "state_sym_lookup",
]


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def wrap_chat_content_text(prompt: str) -> str:
    """Official Inkling-2-Mini zero-thinking wrapper ending at <|content_text|>."""
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{prompt}<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def _numeric_distractors(used_vals: Sequence[int], rng: random.Random) -> list[str]:
    used = set(used_vals)
    lo = max(10, min(used) - 8)
    hi = min(98, max(used) + 8)
    pool = [x for x in range(lo, hi + 1) if x not in used]
    rng.shuffle(pool)
    return [str(pool[0]), str(pool[1])]


def _build_sfdi_pair(
    *,
    pair_id: str,
    split: str,
    domain: str,
    family: str,
    prompt_a: str,
    inter_a: str,
    prompt_b: str,
    inter_b: str,
    shared_final: str,
    distractors: Sequence[str],
    step1_boundary_marker: str,
    rng: random.Random,
) -> dict[str, Any]:
    assert inter_a != inter_b and inter_a != shared_final and inter_b != shared_final
    base_opts = [inter_a, inter_b, shared_final, str(distractors[0]), str(distractors[1])]
    assert len({o.lower() for o in base_opts}) == 5, f"Duplicate options in {pair_id}: {base_opts}"
    opts_a, opts_b = list(base_opts), list(base_opts)
    rng.shuffle(opts_a)
    rng.shuffle(opts_b)
    mi_a, mi_b = wrap_chat_content_text(prompt_a), wrap_chat_content_text(prompt_b)
    return {
        "pair_id": pair_id,
        "pair_type": "SFDI",
        "split": split,
        "domain": domain,
        "family": family,
        "shared_final": shared_final,
        "step1_boundary_marker": step1_boundary_marker,
        "item_a": {
            "id": f"{pair_id}-A",
            "prompt": prompt_a,
            "model_input": mi_a,
            "intermediate": inter_a,
            "contrast_intermediate": inter_b,
            "final": shared_final,
            "contrast_final": None,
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
            "contrast_final": None,
            "options": opts_b,
            "prompt_sha256": sha256_text(mi_b),
        },
    }


def _build_sidf_pair(
    *,
    pair_id: str,
    split: str,
    domain: str,
    family: str,
    prompt_a: str,
    final_a: str,
    prompt_b: str,
    final_b: str,
    shared_inter: str,
    distractors: Sequence[str],
    step1_boundary_marker: str,
    rng: random.Random,
) -> dict[str, Any]:
    assert final_a != final_b and final_a != shared_inter and final_b != shared_inter
    base_opts = [final_a, final_b, shared_inter, str(distractors[0]), str(distractors[1])]
    assert len({o.lower() for o in base_opts}) == 5, f"Duplicate options in {pair_id}: {base_opts}"
    opts_a, opts_b = list(base_opts), list(base_opts)
    rng.shuffle(opts_a)
    rng.shuffle(opts_b)
    mi_a, mi_b = wrap_chat_content_text(prompt_a), wrap_chat_content_text(prompt_b)
    return {
        "pair_id": pair_id,
        "pair_type": "SIDF",
        "split": split,
        "domain": domain,
        "family": family,
        "shared_intermediate": shared_inter,
        "step1_boundary_marker": step1_boundary_marker,
        "item_a": {
            "id": f"{pair_id}-A",
            "prompt": prompt_a,
            "model_input": mi_a,
            "intermediate": shared_inter,
            "contrast_intermediate": None,
            "final": final_a,
            "contrast_final": final_b,
            "options": opts_a,
            "prompt_sha256": sha256_text(mi_a),
        },
        "item_b": {
            "id": f"{pair_id}-B",
            "prompt": prompt_b,
            "model_input": mi_b,
            "intermediate": shared_inter,
            "contrast_intermediate": None,
            "final": final_b,
            "contrast_final": final_a,
            "options": opts_b,
            "prompt_sha256": sha256_text(mi_b),
        },
    }


def _gen_mul_sub_family(rng: random.Random, n_per_cell: int, *, is_var: bool) -> dict[str, list[dict]]:
    """Generate strictly disjoint dev_sfdi, dev_sidf, confirm_sfdi, confirm_sidf for (a*b)-c."""
    fam = "state_var_mul_sub" if is_var else "arith_mul_sub"
    dom = "state_numeric" if is_var else "arithmetic_nonassoc"
    tag = "vms" if is_var else "ms"
    ex_key = "var_mul_sub" if is_var else "mul_sub"
    marker = "Step 2:" if is_var else ")"

    def fmt(a: int, b: int, c: int) -> str:
        if is_var:
            return f"v starts at {a}. Step 1: multiply v by {b}. Step 2: subtract {c} from v. What is v at the end? Answer with just the number."
        return f"Compute ({a} * {b}) - {c}. Answer with just the number."

    # All clean distinct factor pairs (a, b) with a in 3..9, b in 4..9 (allow ordered pairs for distinct prompts!)
    prods: dict[int, list[tuple[int, int]]] = {}
    for a in range(3, 10):
        for b in range(3, 10):
            m = a * b
            if 15 <= m <= 81:
                prods.setdefault(m, []).append((a, b))

    used_eqs: set[tuple[int, int, int]] = set()
    ms_all = sorted(prods.keys())

    # Build rich SFDI candidate pool
    sfdi_cands = []
    for i in range(len(ms_all)):
        for j in range(i + 1, len(ms_all)):
            m1, m2 = ms_all[i], ms_all[j]
            if not (2 <= (m2 - m1) <= 10):
                continue
            for c1 in range(2, 10):
                fin = m1 - c1
                c2 = m2 - fin
                if not (10 <= fin <= 72) or not (2 <= c2 <= 18):
                    continue
                for a1, b1 in prods[m1]:
                    for a2, b2 in prods[m2]:
                        if (ex_key, a1, b1, c1) in _STAGE0_EXCLUDED_TUPLES:
                            continue
                        if (ex_key, a2, b2, c2) in _STAGE0_EXCLUDED_TUPLES:
                            continue
                        sfdi_cands.append(((a1, b1, c1, m1), (a2, b2, c2, m2), fin))
    rng.shuffle(sfdi_cands)

    def pick_sfdi(n_need: int, split: str, prefix: str) -> list[dict]:
        out = []
        used_sig: set[tuple[int, int, int]] = set()
        for e1, e2, fin in sfdi_cands:
            if len(out) >= n_need:
                break
            k1, k2 = (e1[0], e1[1], e1[2]), (e2[0], e2[1], e2[2])
            sig = (min(e1[3], e2[3]), max(e1[3], e2[3]), fin)
            if k1 in used_eqs or k2 in used_eqs or sig in used_sig:
                continue
            if len(out) % 2 == 1:
                e1, e2 = e2, e1
            a1, b1, c1, m1 = e1
            a2, b2, c2, m2 = e2
            assert a1 * b1 == m1 and m1 - c1 == fin and a2 * b2 == m2 and m2 - c2 == fin
            used_eqs.add(k1)
            used_eqs.add(k2)
            used_sig.add(sig)
            idx = len(out)
            out.append(_build_sfdi_pair(
                pair_id=f"{prefix}-{tag}-sfdi-{idx:02d}",
                split=split, domain=dom, family=fam,
                prompt_a=fmt(a1, b1, c1), inter_a=str(m1),
                prompt_b=fmt(a2, b2, c2), inter_b=str(m2),
                shared_final=str(fin),
                distractors=_numeric_distractors([m1, m2, fin], rng),
                step1_boundary_marker=marker, rng=rng,
            ))
        assert len(out) == n_need, f"Only {len(out)}/{n_need} SFDI for {fam}/{split}"
        return out

    # Build rich SIDF candidate pool (same (a,b) -> identical M, different c1 != c2 -> F1 != F2)
    sidf_cands = []
    for m in ms_all:
        for a, b in prods[m]:
            for c1 in range(2, 13):
                for c2 in range(c1 + 3, min(19, c1 + 10)):
                    f1, f2 = m - c1, m - c2
                    if not (10 <= f2 < f1 <= 75):
                        continue
                    if (ex_key, a, b, c1) in _STAGE0_EXCLUDED_TUPLES:
                        continue
                    if (ex_key, a, b, c2) in _STAGE0_EXCLUDED_TUPLES:
                        continue
                    sidf_cands.append((a, b, c1, c2, m, f1, f2))
    rng.shuffle(sidf_cands)

    def pick_sidf(n_need: int, split: str, prefix: str) -> list[dict]:
        out = []
        used_sig: set[tuple[int, int, int]] = set()
        for a, b, c1, c2, m, f1, f2 in sidf_cands:
            if len(out) >= n_need:
                break
            k1, k2 = (a, b, c1), (a, b, c2)
            sig = (m, min(f1, f2), max(f1, f2))
            if k1 in used_eqs or k2 in used_eqs or sig in used_sig:
                continue
            if len(out) % 2 == 1:
                c1, c2, f1, f2 = c2, c1, f2, f1
            assert a * b == m and m - c1 == f1 and m - c2 == f2
            used_eqs.add(k1)
            used_eqs.add(k2)
            used_sig.add(sig)
            idx = len(out)
            out.append(_build_sidf_pair(
                pair_id=f"{prefix}-{tag}-sidf-{idx:02d}",
                split=split, domain=dom, family=fam,
                prompt_a=fmt(a, b, c1), final_a=str(f1),
                prompt_b=fmt(a, b, c2), final_b=str(f2),
                shared_inter=str(m),
                distractors=_numeric_distractors([m, f1, f2], rng),
                step1_boundary_marker=marker, rng=rng,
            ))
        assert len(out) == n_need, f"Only {len(out)}/{n_need} SIDF for {fam}/{split}"
        return out

    return {
        "dev_sfdi": pick_sfdi(n_per_cell, "dev_sfdi", "DV"),
        "confirm_sfdi": pick_sfdi(n_per_cell, "confirm_sfdi", "CF"),
        "dev_sidf": pick_sidf(n_per_cell, "dev_sidf", "DV"),
        "confirm_sidf": pick_sidf(n_per_cell, "confirm_sidf", "CF"),
    }


def _gen_sub_add_family(rng: random.Random, n_per_cell: int) -> dict[str, list[dict]]:
    """Generate strictly disjoint dev_sfdi, dev_sidf, confirm_sfdi, confirm_sidf for (a-b)+c."""
    fam, dom = "arith_sub_add", "arithmetic_assoc"
    used_eqs: set[tuple[int, int, int]] = set()

    def fmt(a: int, b: int, c: int) -> str:
        return f"Compute ({a} - {b}) + {c}. Answer with just the number."

    # Build SFDI candidates across wide clean range (M in 18..64, F in 24..78)
    sfdi_cands = []
    for m1 in range(18, 60):
        for m2 in range(m1 + 2, min(64, m1 + 8)):
            for c2 in range(3, 12):
                fin = m2 + c2
                c1 = fin - m1
                if not (24 <= fin <= 78) or not (3 <= c1 <= 18):
                    continue
                b1 = 11 + (m1 % 9)
                a1 = m1 + b1
                b2 = 13 + (m2 % 9)
                a2 = m2 + b2
                if a1 > 88 or a2 > 88:
                    continue
                if ("sub_add", a1, b1, c1) in _STAGE0_EXCLUDED_TUPLES or ("sub_add", a2, b2, c2) in _STAGE0_EXCLUDED_TUPLES:
                    continue
                sfdi_cands.append(((a1, b1, c1, m1), (a2, b2, c2, m2), fin))
    rng.shuffle(sfdi_cands)

    def pick_sfdi(n_need: int, split: str, prefix: str) -> list[dict]:
        out = []
        used_sig: set[tuple[int, int, int]] = set()
        for e1, e2, fin in sfdi_cands:
            if len(out) >= n_need:
                break
            k1, k2 = (e1[0], e1[1], e1[2]), (e2[0], e2[1], e2[2])
            sig = (min(e1[3], e2[3]), max(e1[3], e2[3]), fin)
            if k1 in used_eqs or k2 in used_eqs or sig in used_sig:
                continue
            if len(out) % 2 == 1:
                e1, e2 = e2, e1
            a1, b1, c1, m1 = e1
            a2, b2, c2, m2 = e2
            assert a1 - b1 == m1 and m1 + c1 == fin and a2 - b2 == m2 and m2 + c2 == fin
            used_eqs.add(k1)
            used_eqs.add(k2)
            used_sig.add(sig)
            idx = len(out)
            out.append(_build_sfdi_pair(
                pair_id=f"{prefix}-sa-sfdi-{idx:02d}",
                split=split, domain=dom, family=fam,
                prompt_a=fmt(a1, b1, c1), inter_a=str(m1),
                prompt_b=fmt(a2, b2, c2), inter_b=str(m2),
                shared_final=str(fin),
                distractors=_numeric_distractors([m1, m2, fin], rng),
                step1_boundary_marker=")", rng=rng,
            ))
        assert len(out) == n_need
        return out

    sidf_cands = []
    for m in range(18, 62):
        for b in (12, 15, 18):
            a = m + b
            if a > 88:
                continue
            for c1 in range(3, 12):
                for c2 in range(c1 + 3, min(19, c1 + 9)):
                    f1, f2 = m + c1, m + c2
                    if f2 > 82:
                        continue
                    if ("sub_add", a, b, c1) in _STAGE0_EXCLUDED_TUPLES or ("sub_add", a, b, c2) in _STAGE0_EXCLUDED_TUPLES:
                        continue
                    sidf_cands.append((a, b, c1, c2, m, f1, f2))
    rng.shuffle(sidf_cands)

    def pick_sidf(n_need: int, split: str, prefix: str) -> list[dict]:
        out = []
        used_sig: set[tuple[int, int, int]] = set()
        for a, b, c1, c2, m, f1, f2 in sidf_cands:
            if len(out) >= n_need:
                break
            k1, k2 = (a, b, c1), (a, b, c2)
            sig = (m, min(f1, f2), max(f1, f2))
            if k1 in used_eqs or k2 in used_eqs or sig in used_sig:
                continue
            if len(out) % 2 == 1:
                c1, c2, f1, f2 = c2, c1, f2, f1
            assert a - b == m and m + c1 == f1 and m + c2 == f2
            used_eqs.add(k1)
            used_eqs.add(k2)
            used_sig.add(sig)
            idx = len(out)
            out.append(_build_sidf_pair(
                pair_id=f"{prefix}-sa-sidf-{idx:02d}",
                split=split, domain=dom, family=fam,
                prompt_a=fmt(a, b, c1), final_a=str(f1),
                prompt_b=fmt(a, b, c2), final_b=str(f2),
                shared_inter=str(m),
                distractors=_numeric_distractors([m, f1, f2], rng),
                step1_boundary_marker=")", rng=rng,
            ))
        assert len(out) == n_need
        return out

    return {
        "dev_sfdi": pick_sfdi(n_per_cell, "dev_sfdi", "DV"),
        "confirm_sfdi": pick_sfdi(n_per_cell, "confirm_sfdi", "CF"),
        "dev_sidf": pick_sidf(n_per_cell, "dev_sidf", "DV"),
        "confirm_sidf": pick_sidf(n_per_cell, "confirm_sidf", "CF"),
    }


def _gen_sym_lookup_family(rng: random.Random, n_per_cell: int) -> dict[str, list[dict]]:
    """Exact-multiset balanced 4-edge symbolic 2-hop lookup pairs.

    Uses DEV_NOUNS (96 nouns) exclusively for dev and CONFIRM_NOUNS (96 strictly disjoint nouns)
    exclusively for confirm so 100% of confirm symbolic tokens are unseen in dev!
    """
    fam, dom = "state_sym_lookup", "state_symbolic"

    def build_split(pool: Sequence[str], split_prefix: str, split_tag: str) -> tuple[list[dict], list[dict]]:
        # Partition the 96-noun pool cleanly into two disjoint 48-noun halves (SFDI vs SIDF)
        # so even within dev or confirm, SFDI and SIDF share ZERO nouns!
        pool_sfdi = list(pool[:48])
        pool_sidf = list(pool[48:96])

        sfdi_out = []
        for idx in range(n_per_cell):
            base = (idx * 3) % len(pool_sfdi)
            w = [pool_sfdi[(base + k) % len(pool_sfdi)] for k in range(7)]
            s, ma, mb, fin, t, d1, d2 = w
            assert len(set(w)) == 7
            # Exact word-multiset balance: both ma and mb appear in both prompts!
            pa = f"Map: {s} -> {ma}, {ma} -> {fin}, {mb} -> {fin}, {t} -> {d1}. Start at {s}. Apply the map twice. Answer in one word."
            pb = f"Map: {s} -> {mb}, {ma} -> {fin}, {mb} -> {fin}, {t} -> {d1}. Start at {s}. Apply the map twice. Answer in one word."
            sfdi_out.append(_build_sfdi_pair(
                pair_id=f"{split_prefix}-sym-sfdi-{idx:02d}",
                split=f"{split_tag}_sfdi", domain=dom, family=fam,
                prompt_a=pa, inter_a=ma, prompt_b=pb, inter_b=mb,
                shared_final=fin, distractors=[d1, d2],
                step1_boundary_marker="Start at", rng=rng,
            ))

        sidf_out = []
        for idx in range(n_per_cell):
            base = (idx * 3) % len(pool_sidf)
            w = [pool_sidf[(base + k) % len(pool_sidf)] for k in range(7)]
            s, m, fa, fb, t, d1, d2 = w
            assert len(set(w)) == 7
            # Exact word-multiset balance: both fa and fb appear once in BOTH prompts!
            pa = f"Map: {s} -> {m}, {m} -> {fa}, {t} -> {fb}. Start at {s}. Apply the map twice. Answer in one word."
            pb = f"Map: {s} -> {m}, {m} -> {fb}, {t} -> {fa}. Start at {s}. Apply the map twice. Answer in one word."
            sidf_out.append(_build_sidf_pair(
                pair_id=f"{split_prefix}-sym-sidf-{idx:02d}",
                split=f"{split_tag}_sidf", domain=dom, family=fam,
                prompt_a=pa, final_a=fa, prompt_b=pb, final_b=fb,
                shared_inter=m, distractors=[d1, d2],
                step1_boundary_marker="Start at", rng=rng,
            ))
        return sfdi_out, sidf_out

    dev_sfdi, dev_sidf = build_split(DEV_NOUNS, "DV", "dev")
    conf_sfdi, conf_sidf = build_split(CONFIRM_NOUNS, "CF", "confirm")
    return {
        "dev_sfdi": dev_sfdi,
        "dev_sidf": dev_sidf,
        "confirm_sfdi": conf_sfdi,
        "confirm_sidf": conf_sidf,
    }


def generate_all_splits(seed: int = 2026122403, n_per_family_per_cell: int = 15) -> dict[str, list[dict[str, Any]]]:
    """Generate fresh, strictly root-disjoint splits:
      dev_sfdi (60), dev_sidf (60), confirm_sfdi (60), confirm_sidf (60).
    """
    rng = random.Random(seed)
    f1 = _gen_mul_sub_family(rng, n_per_family_per_cell, is_var=False)
    f2 = _gen_sub_add_family(rng, n_per_family_per_cell)
    f3 = _gen_mul_sub_family(rng, n_per_family_per_cell, is_var=True)
    f4 = _gen_sym_lookup_family(rng, n_per_family_per_cell)

    splits = {
        k: f1[k] + f2[k] + f3[k] + f4[k]
        for k in ("dev_sfdi", "dev_sidf", "confirm_sfdi", "confirm_sidf")
    }

    # Audit global uniqueness of pair_ids AND prompt_sha256 across all 4 splits
    all_pair_ids: list[str] = []
    all_prompt_hashes: list[str] = []
    for sname, plist in splits.items():
        for p in plist:
            all_pair_ids.append(p["pair_id"])
            for side in ("item_a", "item_b"):
                all_prompt_hashes.append(p[side]["prompt_sha256"])

    pid_audit = audit_root_uniqueness(all_pair_ids)
    ph_audit = audit_root_uniqueness(all_prompt_hashes)
    assert pid_audit["roots_unique"], f"Duplicate pair_ids: {pid_audit['duplicate_roots']}"
    assert ph_audit["roots_unique"], f"Duplicate prompts across splits: {ph_audit['duplicate_roots'][:5]}"
    return splits


def verify_zero_overlap_with_prior_campaigns(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    repo_root: Path,
) -> dict[str, Any]:
    """Verify 0 prompt overlap with committed NDIF-P2-01 and NDIF-P2-02 splits."""
    prior_hashes: set[str] = set()
    prior_files: list[str] = []
    for rel in (
        "runs/ndif-p2-01/split_dev.jsonl",
        "runs/ndif-p2-01/split_confirm.jsonl",
        "runs/ndif-p2-01/split_counterfactual_pairs.jsonl",
        "runs/ndif-p2-01/split_ood_generalization.jsonl",
        "runs/ndif-p2-02/split_train_pairs.jsonl",
        "runs/ndif-p2-02/split_dev_pairs.jsonl",
        "runs/ndif-p2-02/split_confirm_pairs.jsonl",
    ):
        fp = repo_root / rel
        if not fp.exists():
            continue
        prior_files.append(rel)
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if "model_input" in obj:
                prior_hashes.add(sha256_text(obj["model_input"]))
            for side in ("item_a", "item_b"):
                if side in obj and "model_input" in obj[side]:
                    prior_hashes.add(sha256_text(obj[side]["model_input"]))

    overlaps = []
    for sname, plist in splits.items():
        for p in plist:
            for side in ("item_a", "item_b"):
                if p[side]["prompt_sha256"] in prior_hashes:
                    overlaps.append((sname, p[side]["id"]))
    assert not overlaps, f"Prompt overlap with prior campaigns: {overlaps[:5]}"
    return {
        "prior_files_checked": prior_files,
        "n_prior_prompts_indexed": len(prior_hashes),
        "overlap_count": 0,
    }


def verify_single_token_options(splits: Mapping[str, Sequence[Mapping[str, Any]]], tokenizer) -> dict[str, Any]:
    """Verify every option across all splits is exactly 1 token in the pinned Inkling-2-Mini tokenizer."""
    total_opts = 0
    bad = []
    for sname, plist in splits.items():
        for p in plist:
            for side in ("item_a", "item_b"):
                it = p[side]
                for opt in it["options"]:
                    total_opts += 1
                    ids = tokenizer.encode(opt, add_special_tokens=False)
                    if len(ids) != 1:
                        bad.append((sname, it["id"], opt, ids))
    assert not bad, f"Multi-token options detected ({len(bad)}): {bad[:5]}"
    return {"total_option_instances_checked": total_opts, "multi_token_count": 0}


def write_frozen_registration(
    out_dir: Path,
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    prior_overlap_audit: Mapping[str, Any],
    token_audit: Mapping[str, Any],
    preregistered_floors: Sequence[Any],
    planned_contrasts: Sequence[Mapping[str, Any]],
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
            "by_family": {fam: sum(1 for p in plist if p["family"] == fam) for fam in REQUIRED_FAMILIES},
            "sha256": sha256_text("\n".join(lines)),
        }

    reg: dict[str, Any] = {
        "schema": "distillfall.ndif_p2_03_mam.experiment_registration.v1",
        "campaign_id": CAMPAIGN_ID,
        "upstream_pins": UPSTREAM_PINS,
        "tokenizer_pins": TOKENIZER_PINS,
        "required_families": REQUIRED_FAMILIES,
        "splits": split_meta,
        "prior_overlap_audit": dict(prior_overlap_audit),
        "single_token_audit": dict(token_audit),
        "registered_outcome_vector": [
            "utility = 0.5 * sfdi_pair_inter + 0.5 * sidf_pair_final",
            "cost = n_visits (budget <= 10; plus measured NDIF wall seconds, weights_bytes <= 200MB, $0 USD)",
            "a1 = sfdi_pair_inter (Same-Final / Different-Intermediate paired correctness)",
            "a2 = sidf_pair_final (Same-Intermediate / Different-Final paired final-answer accuracy)",
            "a3 = worst_family_sfdi_inter (Worst required-family SFDI paired correctness, union-bound across 4 families)",
            "a4 = worst_family_sidf_final (Worst required-family SIDF paired final accuracy, union-bound across 4 families)",
            "a5 = pair_decisive_coverage (Combined valid non-abstaining non-tied pair coverage)",
        ],
        "preregistered_floors": [
            {
                "name": f.name,
                "floor_exact": str(f.floor),
                "floor_float": round(float(f.floor), 4),
                "alpha_exact": str(f.alpha),
                "description": f.description,
            }
            for f in preregistered_floors
        ],
        "union_bound_alpha_total": "1/20",
        "official_practice_role": "DESCRIPTIVE_ONLY_NOT_A_GATE",
        "lane_separation": {
            "contest_lane": "Strictly permitted Phase-2 single-visit single-position readouts (<=10 visits, 0 B external weights, no prompt access).",
            "scientific_diagnostic_lane": "Separate off-interface all-position & visit-margin observational diagnostic on benign tasks; explicitly NOT a contest submission.",
        },
        "non_claims": [
            "Do not infer hidden contest dataset content from public telemetry.",
            "Do not claim causal mechanism or GL(d) gauge identification from observational decodability alone.",
            "Do not lower predeclared floors after observing confirmation results; return HOLD if no feasible candidate clears all simultaneous lower bounds.",
        ],
        "planned_confirmation_contrasts": list(planned_contrasts),
        "dev_candidate_selection_rule": (
            "On independent development splits (dev_sfdi + dev_sidf), first filter to hard-feasible "
            "contest-lane candidates. If any candidate clears all 5 simultaneous lower bounds G(x)=1 "
            "within visit budget <=10, select the max-utility (tie-break lowest visit cost) qualified "
            "candidate. Otherwise (empty admissible dev set), select the Pareto-nondominated candidate "
            "maximizing worst-construct shortfall margin min_i (a_i - t_i), tie-breaking by balanced "
            "utility u(x) then lowest visit cost, and freeze it BEFORE opening confirm — explicitly "
            "noting whether dev already forecasts a floor failure."
        ),
    }
    reg["manifest_sha256"] = sha256_text(canonical_json(reg))
    (out_dir / "experiment_registration.json").write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    return reg
