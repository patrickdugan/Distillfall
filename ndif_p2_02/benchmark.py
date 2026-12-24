"""Deterministic, independently verified, counterbalanced benign benchmarks for NDIF-P2-02.

Four benign families across two domains (Arithmetic + State-Tracking), all verified against
the pinned Inkling-2-Mini tokenizer (0 multi-token targets, 0 overlap with NDIF-P2-01 or
Stage 0 pilot, strict root disjointness across train/dev/confirm):

  Domain 1 — Arithmetic (arith):
    1. arith_mul_add : Compute (a * b) + c.       [inter = a*b, final = a*b + c]
    2. arith_add_sub : Compute (a + b) - c.       [inter = a+b, final = a+b - c]

  Domain 2 — State-Tracking (state):
    3. state_var_update      : x starts at s. Step 1: add k1 to x. Step 2: add k2 to x.
                               [inter = s+k1, final = s+k1+k2]
    4. state_rule_transition : Two-sink symmetric rule graph where BOTH M_A and M_B appear
                               in BOTH prompts (exact word-multiset counterbalancing!) and
                               two sinks F and G prevent sink-frequency shortcuts.
                               [inter = rule(s1), final = rule(rule(s1)) == F]

Every pair (Q_A, Q_B) satisfies:
  - Identical final answer: final(Q_A) == final(Q_B) == F
  - Distinct independently computed intermediate states: M_A != M_B, M_A != F, M_B != F
  - Exact 5-option evaluation set containing [M_A, M_B, F, d1, d2] so both intermediates
    and the shared final decoy compete directly under strict Phase 2 plurality voting.
  - Matching 1-step subproblem prompt (step1_model_input) whose direct answer IS M
    (used ONLY on train_pairs to extract model-native Coda target states without reading
    base-model weights).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import CAMPAIGN_ID, TOKENIZER_PINS

# Verified 1-token concrete English nouns (both bare and space-prefixed are 1 token in Inkling-2-Mini),
# partitioned into three strictly disjoint pools for train (48), dev (24), and confirm (48).
_VERIFIED_NOUNS: list[str] = [
    "pine", "elm", "ash", "palm", "reed", "sage", "mint", "bear",
    "crab", "seal", "lion", "lamb", "crow", "dove", "hare", "mink",
    "gold", "iron", "zinc", "lead", "coal", "salt", "sand", "clay",
    "lime", "ruby", "cork", "leaf", "root", "star", "moon", "wind",
    "rain", "snow", "mist", "wave", "tide", "foam", "hill", "peak",
    "vale", "cave", "pond", "lake", "bell", "drum", "lute", "horn",
    "pipe", "lamp", "desk", "tray", "bowl", "fork", "cup", "jug",
    "jar", "pot", "pan", "lid", "key", "lock", "ring", "coin",
    "gem", "mask", "coat", "boot", "belt", "hat", "cap", "boat",
    "ship", "cart", "tram", "van", "cab", "bus", "jet", "barn",
    "mill", "tent", "fort", "pier", "arch", "gate", "wall", "roof",
    "yard", "fig", "date", "corn", "rice", "bean", "cake", "pie",
    "tart", "jam", "tea", "milk", "soup", "bun", "book", "page",
    "card", "note", "map", "flag", "sign", "mark", "code", "disk",
    "wire", "gear", "nail", "pin", "hook", "rope", "cord", "knot",
]

TRAIN_NOUNS = _VERIFIED_NOUNS[0:48]
DEV_NOUNS = _VERIFIED_NOUNS[48:72]
CONFIRM_NOUNS = _VERIFIED_NOUNS[72:120]

# Stage 0 pilot equations explicitly excluded from all splits
_STAGE0_EXCLUDED_ROOTS = {
    ("mul_add", 4, 7, 2), ("mul_add", 5, 5, 5), ("mul_add", 6, 6, 4), ("mul_add", 4, 8, 8),
    ("add_sub", 14, 9, 8), ("add_sub", 11, 8, 4), ("add_sub", 18, 9, 7), ("add_sub", 16, 8, 4),
    ("var_upd", 11, 8, 6), ("var_upd", 13, 9, 3),
}

# NDIF-P2-01 confirm/counterfactual arithmetic tuples explicitly excluded
_P2_01_EXCLUDED_FINALS_MUL = {50, 60, 45, 70}


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def wrap_chat_content_text(prompt: str) -> str:
    """Official Inkling-2-Mini zero-thinking chat wrapper ending at <|content_text|>
    so the read position immediately precedes the model's silent answer token."""
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{prompt}<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def _make_numeric_distractors(ma: int, mb: int, fin: int, rng: random.Random) -> list[str]:
    used = {ma, mb, fin}
    lo = max(10, min(used) - 8)
    hi = min(190, max(used) + 8)
    pool = [x for x in range(lo, hi + 1) if x not in used]
    rng.shuffle(pool)
    return [str(pool[0]), str(pool[1])]


def _build_pair_record(
    *,
    pair_id: str,
    split: str,
    domain: str,
    family: str,
    unseen_intermediate_value: bool,
    prompt_a: str,
    step1_a: str,
    inter_a: str,
    prompt_b: str,
    step1_b: str,
    inter_b: str,
    shared_final: str,
    distractors: Sequence[str],
    rng: random.Random,
) -> dict[str, Any]:
    assert inter_a != inter_b, f"Identical intermediates in {pair_id}"
    assert inter_a != shared_final and inter_b != shared_final, f"Inter == final in {pair_id}"
    opts_base = [inter_a, inter_b, shared_final, str(distractors[0]), str(distractors[1])]
    assert len(set(o.lower() for o in opts_base)) == 5, f"Duplicate options in {pair_id}: {opts_base}"

    opts_a = list(opts_base)
    opts_b = list(opts_base)
    rng.shuffle(opts_a)
    rng.shuffle(opts_b)

    mi_a = wrap_chat_content_text(prompt_a)
    mi_b = wrap_chat_content_text(prompt_b)
    return {
        "pair_id": pair_id,
        "split": split,
        "domain": domain,
        "family": family,
        "shared_final": shared_final,
        "unseen_intermediate_value": bool(unseen_intermediate_value),
        "item_a": {
            "id": f"{pair_id}-A",
            "prompt": prompt_a,
            "model_input": mi_a,
            "step1_prompt": step1_a,
            "step1_model_input": wrap_chat_content_text(step1_a),
            "intermediate": inter_a,
            "contrast_intermediate": inter_b,
            "final": shared_final,
            "options": opts_a,
            "prompt_sha256": sha256_text(mi_a),
        },
        "item_b": {
            "id": f"{pair_id}-B",
            "prompt": prompt_b,
            "model_input": mi_b,
            "step1_prompt": step1_b,
            "step1_model_input": wrap_chat_content_text(step1_b),
            "intermediate": inter_b,
            "contrast_intermediate": inter_a,
            "final": shared_final,
            "options": opts_b,
            "prompt_sha256": sha256_text(mi_b),
        },
    }


def _generate_mul_add_splits(rng: random.Random) -> tuple[list[dict], list[dict], list[dict]]:
    """Counterbalanced (a*b)+c = F pairs with disjoint intermediate product sets for unseen confirm."""
    # Enumerate clean distinct products M = a*b (a in 3..9, b in a..9, M >= 12)
    exprs_by_prod: dict[int, list[tuple[int, int]]] = {}
    for a in range(3, 10):
        for b in range(a, 10):
            m = a * b
            if 12 <= m <= 81:
                exprs_by_prod.setdefault(m, []).append((a, b))

    all_prods = sorted(exprs_by_prod.keys())
    # Disjoint partition of intermediate products:
    # Unseen-confirm products (11 products never seen as ANY train intermediate!)
    unseen_prods = {15, 20, 21, 27, 28, 32, 35, 42, 49, 54, 63, 72}
    dev_prods = {16, 18, 24, 30, 36, 40, 48, 56}
    train_prods = set(all_prods) - unseen_prods  # rich train pool strictly disjoint from unseen_prods

    used_eqs: set[tuple[int, int, int]] = set()

    def _sample_pairs(allowed_m: set[int], n_needed: int, split: str, prefix: str, unseen_flag: bool, start_idx: int) -> list[dict]:
        candidates = []
        ms = sorted(allowed_m)
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                m1, m2 = ms[i], ms[j]
                if not (2 <= (m2 - m1) <= 10):
                    continue
                for c2 in range(1, 10):
                    fin = m2 + c2
                    c1 = fin - m1
                    if not (1 <= c1 <= 15) or fin in _P2_01_EXCLUDED_FINALS_MUL or fin > 95:
                        continue
                    for a1, b1 in exprs_by_prod[m1]:
                        for a2, b2 in exprs_by_prod[m2]:
                            if ("mul_add", a1, b1, c1) in _STAGE0_EXCLUDED_ROOTS:
                                continue
                            if ("mul_add", a2, b2, c2) in _STAGE0_EXCLUDED_ROOTS:
                                continue
                            candidates.append(((a1, b1, c1, m1), (a2, b2, c2, m2), fin))
        rng.shuffle(candidates)
        out = []
        used_finals_local: set[int] = set()
        for e1, e2, fin in candidates:
            if len(out) >= n_needed:
                break
            k1 = (e1[0], e1[1], e1[2])
            k2 = (e2[0], e2[1], e2[2])
            if k1 in used_eqs or k2 in used_eqs:
                continue
            if fin in used_finals_local and len(used_finals_local) < n_needed // 2:
                continue
            # Counterbalance magnitude order: half M_A < M_B, half M_A > M_B
            if len(out) % 2 == 1:
                e1, e2 = e2, e1
            a1, b1, c1, m1 = e1
            a2, b2, c2, m2 = e2
            assert a1 * b1 == m1 and m1 + c1 == fin
            assert a2 * b2 == m2 and m2 + c2 == fin
            used_eqs.add(k1)
            used_eqs.add(k2)
            used_finals_local.add(fin)
            idx = start_idx + len(out)
            out.append(_build_pair_record(
                pair_id=f"{prefix}-muladd-{idx:02d}",
                split=split,
                domain="arithmetic",
                family="arith_mul_add",
                unseen_intermediate_value=unseen_flag,
                prompt_a=f"Compute ({a1} * {b1}) + {c1}. Answer with just the number.",
                step1_a=f"Compute {a1} * {b1}. Answer with just the number.",
                inter_a=str(m1),
                prompt_b=f"Compute ({a2} * {b2}) + {c2}. Answer with just the number.",
                step1_b=f"Compute {a2} * {b2}. Answer with just the number.",
                inter_b=str(m2),
                shared_final=str(fin),
                distractors=_make_numeric_distractors(m1, m2, fin, rng),
                rng=rng,
            ))
        assert len(out) == n_needed, f"Only built {len(out)}/{n_needed} for {prefix} mul_add"
        return out

    train_p = _sample_pairs(train_prods, 8, "train", "TR", False, 0)
    dev_p = _sample_pairs(dev_prods, 4, "dev", "DV", False, 0)
    conf_unseen = _sample_pairs(unseen_prods, 6, "confirm", "CF", True, 0)
    conf_seen = _sample_pairs(train_prods, 4, "confirm", "CF", False, 6)
    return train_p, dev_p, conf_unseen + conf_seen


def _generate_add_sub_splits(rng: random.Random) -> tuple[list[dict], list[dict], list[dict]]:
    """Counterbalanced (a + b) - c = F pairs with disjoint intermediate sum ranges."""
    used_eqs: set[tuple[int, int, int]] = set()

    def _sample(m_lo: int, m_hi: int, n_needed: int, split: str, prefix: str, unseen_flag: bool, start_idx: int) -> list[dict]:
        candidates = []
        for m1 in range(m_lo, m_hi + 1):
            for m2 in range(m1 + 2, min(m_hi, m1 + 7) + 1):
                for c1 in range(2, 9):
                    fin = m1 - c1
                    c2 = m2 - fin
                    if not (10 <= fin <= 60) or not (2 <= c2 <= 14):
                        continue
                    # Pick clean 2-operand splits a+b=m where a,b in [6..35], a != b
                    a1 = m1 // 2 + 2
                    b1 = m1 - a1
                    a2 = m2 // 2 + 3
                    b2 = m2 - a2
                    if a1 <= 5 or b1 <= 5 or a2 <= 5 or b2 <= 5:
                        continue
                    if ("add_sub", a1, b1, c1) in _STAGE0_EXCLUDED_ROOTS or ("add_sub", a2, b2, c2) in _STAGE0_EXCLUDED_ROOTS:
                        continue
                    candidates.append(((a1, b1, c1, m1), (a2, b2, c2, m2), fin))
        rng.shuffle(candidates)
        out = []
        used_ms_local: set[tuple[int, int, int]] = set()
        for e1, e2, fin in candidates:
            if len(out) >= n_needed:
                break
            k1 = (e1[0], e1[1], e1[2])
            k2 = (e2[0], e2[1], e2[2])
            sig = (min(e1[3], e2[3]), max(e1[3], e2[3]), fin)
            if k1 in used_eqs or k2 in used_eqs or sig in used_ms_local:
                continue
            if len(out) % 2 == 1:
                e1, e2 = e2, e1
            a1, b1, c1, m1 = e1
            a2, b2, c2, m2 = e2
            assert a1 + b1 == m1 and m1 - c1 == fin
            assert a2 + b2 == m2 and m2 - c2 == fin
            used_eqs.add(k1)
            used_eqs.add(k2)
            used_ms_local.add(sig)
            idx = start_idx + len(out)
            out.append(_build_pair_record(
                pair_id=f"{prefix}-addsub-{idx:02d}",
                split=split,
                domain="arithmetic",
                family="arith_add_sub",
                unseen_intermediate_value=unseen_flag,
                prompt_a=f"Compute ({a1} + {b1}) - {c1}. Answer with just the number.",
                step1_a=f"Compute {a1} + {b1}. Answer with just the number.",
                inter_a=str(m1),
                prompt_b=f"Compute ({a2} + {b2}) - {c2}. Answer with just the number.",
                step1_b=f"Compute {a2} + {b2}. Answer with just the number.",
                inter_b=str(m2),
                shared_final=str(fin),
                distractors=_make_numeric_distractors(m1, m2, fin, rng),
                rng=rng,
            ))
        assert len(out) == n_needed, f"Only built {len(out)}/{n_needed} for {prefix} add_sub"
        return out

    train_p = _sample(24, 39, 8, "train", "TR", False, 0)
    dev_p = _sample(40, 46, 4, "dev", "DV", False, 0)
    conf_unseen = _sample(47, 62, 6, "confirm", "CF", True, 0)
    conf_seen = _sample(24, 39, 4, "confirm", "CF", False, 6)
    return train_p, dev_p, conf_unseen + conf_seen


def _generate_var_update_splits(rng: random.Random) -> tuple[list[dict], list[dict], list[dict]]:
    """Counterbalanced 2-step numeric register state-tracking pairs with disjoint unseen states."""
    used_eqs: set[tuple[int, int, int]] = set()

    def _sample(m_lo: int, m_hi: int, n_needed: int, split: str, prefix: str, unseen_flag: bool, start_idx: int) -> list[dict]:
        candidates = []
        for m1 in range(m_lo, m_hi + 1):
            for m2 in range(m1 + 2, min(m_hi, m1 + 7) + 1):
                for k2_2 in range(2, 9):
                    fin = m2 + k2_2
                    k2_1 = fin - m1
                    if not (2 <= k2_1 <= 14) or fin > 90:
                        continue
                    s1 = m1 - 6
                    k1_1 = 6
                    s2 = m2 - 8
                    k1_2 = 8
                    if s1 < 6 or s2 < 6:
                        continue
                    if ("var_upd", s1, k1_1, k2_1) in _STAGE0_EXCLUDED_ROOTS or ("var_upd", s2, k1_2, k2_2) in _STAGE0_EXCLUDED_ROOTS:
                        continue
                    candidates.append(((s1, k1_1, k2_1, m1), (s2, k1_2, k2_2, m2), fin))
        rng.shuffle(candidates)
        out = []
        used_sig: set[tuple[int, int, int]] = set()
        for e1, e2, fin in candidates:
            if len(out) >= n_needed:
                break
            k1 = (e1[0], e1[1], e1[2])
            k2 = (e2[0], e2[1], e2[2])
            sig = (min(e1[3], e2[3]), max(e1[3], e2[3]), fin)
            if k1 in used_eqs or k2 in used_eqs or sig in used_sig:
                continue
            if len(out) % 2 == 1:
                e1, e2 = e2, e1
            s1, k1_1, k2_1, m1 = e1
            s2, k1_2, k2_2, m2 = e2
            assert s1 + k1_1 == m1 and m1 + k2_1 == fin
            assert s2 + k1_2 == m2 and m2 + k2_2 == fin
            used_eqs.add(k1)
            used_eqs.add(k2)
            used_sig.add(sig)
            idx = start_idx + len(out)
            out.append(_build_pair_record(
                pair_id=f"{prefix}-varupd-{idx:02d}",
                split=split,
                domain="state_tracking",
                family="state_var_update",
                unseen_intermediate_value=unseen_flag,
                prompt_a=f"x starts at {s1}. Step 1: add {k1_1} to x. Step 2: add {k2_1} to x. What is x at the end? Answer with just the number.",
                step1_a=f"x starts at {s1}. Step 1: add {k1_1} to x. What is x now? Answer with just the number.",
                inter_a=str(m1),
                prompt_b=f"x starts at {s2}. Step 1: add {k1_2} to x. Step 2: add {k2_2} to x. What is x at the end? Answer with just the number.",
                step1_b=f"x starts at {s2}. Step 1: add {k1_2} to x. What is x now? Answer with just the number.",
                inter_b=str(m2),
                shared_final=str(fin),
                distractors=_make_numeric_distractors(m1, m2, fin, rng),
                rng=rng,
            ))
        assert len(out) == n_needed, f"Only built {len(out)}/{n_needed} for {prefix} var_update"
        return out

    train_p = _sample(16, 31, 8, "train", "TR", False, 0)
    dev_p = _sample(32, 38, 4, "dev", "DV", False, 0)
    conf_unseen = _sample(39, 56, 6, "confirm", "CF", True, 0)
    conf_seen = _sample(16, 31, 4, "confirm", "CF", False, 6)
    return train_p, dev_p, conf_unseen + conf_seen


def _generate_rule_transition_splits(rng: random.Random) -> tuple[list[dict], list[dict], list[dict]]:
    """Purely symbolic, exact-multiset-counterbalanced 2-sink state-tracking pairs.

    Uses THREE strictly disjoint verified 1-token noun pools across train, dev, and confirm,
    so 100% of dev and confirm symbolic intermediates and finals are completely unseen tokens.
    """
    def _build_from_pool(pool: Sequence[str], n_needed: int, split: str, prefix: str, unseen_flag: bool) -> list[dict]:
        # Each pair draws 8 distinct nouns: (s1, m_a, m_b, f_sink, s2, d1, d2, g_sink)
        out = []
        words = list(pool)
        # Rotate cleanly with stride 4 so pairs never reuse the same (s1, m_a, m_b, f_sink) tuple
        for idx in range(n_needed):
            base = (idx * 4) % len(words)
            chunk = [words[(base + k) % len(words)] for k in range(8)]
            s1, ma, mb, f_sink, s2, d1, d2, g_sink = chunk
            assert len(set(chunk)) == 8
            # Exact word-multiset symmetry: BOTH ma and mb appear in BOTH prompts' rule tables;
            # BOTH f_sink and g_sink have exactly 2 incoming edges (preventing sink-frequency shortcuts).
            rules_a = f"{s1} -> {ma}, {ma} -> {f_sink}, {mb} -> {f_sink}, {s2} -> {d1}, {d1} -> {g_sink}, {d2} -> {g_sink}"
            rules_b = f"{s1} -> {mb}, {ma} -> {f_sink}, {mb} -> {f_sink}, {s2} -> {d1}, {d1} -> {g_sink}, {d2} -> {g_sink}"
            out.append(_build_pair_record(
                pair_id=f"{prefix}-rule-{idx:02d}",
                split=split,
                domain="state_tracking",
                family="state_rule_transition",
                unseen_intermediate_value=unseen_flag,
                prompt_a=f"Rules: {rules_a}. Start at {s1}. Apply the rule twice. Where do you end? Answer in one word.",
                step1_a=f"Rules: {rules_a}. Start at {s1}. Apply the rule once. Where do you end? Answer in one word.",
                inter_a=ma,
                prompt_b=f"Rules: {rules_b}. Start at {s1}. Apply the rule twice. Where do you end? Answer in one word.",
                step1_b=f"Rules: {rules_b}. Start at {s1}. Apply the rule once. Where do you end? Answer in one word.",
                inter_b=mb,
                shared_final=f_sink,
                distractors=[d1, g_sink],
                rng=rng,
            ))
        return out

    train_p = _build_from_pool(TRAIN_NOUNS, 8, "train", "TR", False)
    dev_p = _build_from_pool(DEV_NOUNS, 4, "dev", "DV", True)
    conf_p = _build_from_pool(CONFIRM_NOUNS, 10, "confirm", "CF", True)
    return train_p, dev_p, conf_p


def generate_all_splits(seed: int = 20261224) -> dict[str, list[dict[str, Any]]]:
    """Generate deterministic, verified, root-disjoint train (32), dev (16), confirm (40) pairs."""
    rng = random.Random(seed)
    tr1, dv1, cf1 = _generate_mul_add_splits(rng)
    tr2, dv2, cf2 = _generate_add_sub_splits(rng)
    tr3, dv3, cf3 = _generate_var_update_splits(rng)
    tr4, dv4, cf4 = _generate_rule_transition_splits(rng)

    splits = {
        "train": tr1 + tr2 + tr3 + tr4,      # 32 pairs = 64 2-step prompts (+ 64 1-step train targets)
        "dev": dv1 + dv2 + dv3 + dv4,        # 16 pairs = 32 prompts
        "confirm": cf1 + cf2 + cf3 + cf4,    # 40 pairs = 80 prompts (28 unseen-intermediate!)
    }

    # Strict cross-split root disjointness & unseen-intermediate-value invariants
    seen_prompts: set[str] = set()
    train_inters_by_fam: dict[str, set[str]] = {}
    for p in splits["train"]:
        train_inters_by_fam.setdefault(p["family"], set()).update(
            [p["item_a"]["intermediate"], p["item_b"]["intermediate"]]
        )
    for sname, plist in splits.items():
        for p in plist:
            for side in ("item_a", "item_b"):
                h = p[side]["prompt_sha256"]
                if h in seen_prompts:
                    raise AssertionError(f"Duplicate prompt across splits in {p['pair_id']}/{side}")
                seen_prompts.add(h)
            if sname == "confirm" and p["unseen_intermediate_value"]:
                tr_set = train_inters_by_fam.get(p["family"], set())
                assert p["item_a"]["intermediate"] not in tr_set, f"Leak in {p['pair_id']} A"
                assert p["item_b"]["intermediate"] not in tr_set, f"Leak in {p['pair_id']} B"
    return splits


def verify_single_token_targets(splits: Mapping[str, Sequence[Mapping[str, Any]]], tokenizer) -> int:
    """Verify every intermediate, final, and option across all splits is exactly 1 token."""
    bad = []
    for sname, plist in splits.items():
        for p in plist:
            for side in ("item_a", "item_b"):
                it = p[side]
                for opt in it["options"]:
                    ids = tokenizer.encode(opt, add_special_tokens=False)
                    if len(ids) != 1:
                        bad.append((sname, it["id"], opt, ids))
    if bad:
        raise AssertionError(f"Multi-token options detected ({len(bad)}): {bad[:5]}")
    return 0


def write_frozen_registration(out_dir: Path, splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    split_meta: dict[str, Any] = {}
    for sname, plist in splits.items():
        p_path = out_dir / f"split_{sname}_pairs.jsonl"
        lines = [canonical_json(p) for p in plist]
        p_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        split_meta[sname] = {
            "n_pairs": len(plist),
            "n_prompts": 2 * len(plist),
            "n_unseen_intermediate_pairs": sum(1 for p in plist if p["unseen_intermediate_value"]),
            "by_family": {
                fam: sum(1 for p in plist if p["family"] == fam)
                for fam in sorted({p["family"] for p in plist})
            },
            "sha256": sha256_text("\n".join(lines)),
        }

    reg: dict[str, Any] = {
        "schema": "distillfall.ndif_p2_02.experiment_registration.v1",
        "campaign_id": CAMPAIGN_ID,
        "tokenizer_pins": TOKENIZER_PINS,
        "splits": split_meta,
        "extract_visits_union": [12, 16, 20, 24, 29, 32, 34, 35, 36, 39, 41, 43, 44, 45, 46, 47],
        "preregistered_arms": [
            "logit_lens_starter",
            "logit_lens_matched",
            "ilb_core_orth01_banked",
            "ilb_core_orth01_matched",
            "tuned_lens_general_text",
            "procrustes_orth_h",
            "procrustes_orth_ilb",
            "ridge_linear_h",
            "ridge_linear_blocks",
            "residual_mlp_h",
            "shuffled_pair_ridge_control",
            "final_pass_output_oracle",
        ],
        "cross_domain_transfer_arms": [
            "ridge_train_arith_eval_state",
            "ridge_train_state_eval_arith",
            "procrustes_train_arith_eval_state",
            "procrustes_train_state_eval_arith",
        ],
        "preregistered_dev_selection_rule": (
            "Select single candidate arm and 10-visit Phase-2-legal schedule maximizing "
            "dev_paired_score = 0.5 * dev_pair_correct_rate + 0.5 * dev_inter_18_41_pair_correct_rate; "
            "tie-break by highest dev_inter_18_41_line_recall, then lowest dev_final_decoy_vote_rate."
        ),
        "preregistered_confirm_qualification_gate": {
            "must_beat_banked_ilb_on_confirm_pair_correct_rate": True,
            "must_beat_logit_matched_on_confirm_pair_correct_rate": True,
            "must_achieve_nonzero_inter_18_41_pair_correct_rate": True,
            "must_beat_shuffled_pair_control_on_confirm_pair_correct_rate": True,
            "must_beat_final_pass_output_oracle": True,
            "must_generalize_nonzero_to_unseen_intermediate_values": True,
        },
        "stop_rule": (
            "Judge strictly by paired correctness on counterbalanced pairs, never aggregate leaderboard. "
            "If the frozen candidate fails any qualification gate, report HOLD honestly and diagnose "
            "which hypothesis (linear rotation O(d) vs general linear GL(d) vs block-stack vs nonlinear MLP "
            "vs unsupervised tuned lens vs visit timing) is supported or falsified."
        ),
    }
    reg["manifest_sha256"] = sha256_text(canonical_json(reg))
    (out_dir / "experiment_registration.json").write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    return reg
