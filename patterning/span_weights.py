"""Decision-weighted post-training span classification & random-position control.

Implements the normalized weighted objective from DG-PATTERN-01:
    L_decision = -sum_t (a_t * log p_theta(x_t | x_<t)) / sum_t a_t

Default experimental weights:
  - boilerplate             : 0.25 (markdown headers, bullet glue, JSON syntax wrappers)
  - ordinary_reasoning      : 1.00 (general notes / prose / reasoning)
  - search_decision         : 1.50 (tool_call names, queries, pointers, path choices)
  - evidence_claim          : 2.00 (passage/section citation IDs, EV-* IDs, evidence quotes)
  - verified_final_decision : 3.00 (answer spans, abstention cues, FINAL: lines)

Always pair with `random_position_control_weights()` which permutes the exact same
multiset of active weights across supervised positions to rule out variance/scale confounds.
"""
from __future__ import annotations

import math
import random
import re
from typing import Any, Sequence

DEFAULT_CATEGORY_WEIGHTS: dict[str, float] = {
    "boilerplate": 0.25,
    "ordinary_reasoning": 1.0,
    "search_decision": 1.5,
    "evidence_claim": 2.0,
    "verified_final_decision": 3.0,
}

# Span regexes (character offsets in decoded target text)
_CITATION_RX = re.compile(r"\[[A-Za-z0-9_.\-]+:[A-Za-z0-9_.\-]+\]|\bEV-[A-Za-z0-9\-]+\b|\b[A-Za-z0-9_]+:[A-Za-z0-9_]+\b")
_SEARCH_RX = re.compile(
    r'<tool_call>\s*\{[^<]*\}|\b(?:query|pointer|path|group_by|session_id)\b"\s*:\s*"[^"]+"|'
    r"\b(?:read_file_lines|list_files|csv_aggregate|json_query|read_evidence_record|query_compacted_context|wiki_search)\b"
)
_ABSTAIN_RX = re.compile(
    r"(?i)\b(cannot|can't|unable|insufficient|no verified|no active|unverified_conflict|"
    r"abstain|missing evidence|unknown|refuse|decline|not permitted|not found)\b"
)
_BOILER_LINE_RX = re.compile(r"^\s*(?:#{1,4}\s+.*|[-*]\s*|\{\s*|\}\s*|</?tool_call>|```[a-z]*)\s*$")


def _mark_spans(char_cats: list[str], pattern: re.Pattern[str], label: str) -> None:
    n = len(char_cats)
    for m in pattern.finditer("".join(" " for _ in range(0))):
        break
    return None


def classify_wikisearch_spans(
    text: str,
    *,
    gold_answer: str = "",
    gold_section_id: str = "",
    weights: dict[str, float] | None = None,
) -> tuple[list[str], list[float]]:
    """Assign each character in `text` to a DG-PATTERN-01 token category and weight.

    Priority (lowest -> highest):
      boilerplate < ordinary_reasoning < search_decision < evidence_claim < verified_final_decision
    """
    w = dict(DEFAULT_CATEGORY_WEIGHTS if weights is None else weights)
    n = len(text)
    if n == 0:
        return [], []

    cats = ["ordinary_reasoning"] * n

    # 1. Boilerplate lines / structural prefixes / punctuation runs
    pos = 0
    for ln in text.splitlines(keepends=True):
        ln_len = len(ln)
        stripped = ln.strip()
        if not stripped or _BOILER_LINE_RX.match(ln):
            for i in range(pos, pos + ln_len):
                cats[i] = "boilerplate"
        elif stripped.startswith(("- ", "* ", "# ")):
            prefix_end = pos + ln.find(stripped[0]) + 2
            for i in range(pos, min(pos + ln_len, prefix_end)):
                cats[i] = "boilerplate"
        pos += ln_len

    # 2. Search / tool decisions
    for m in _SEARCH_RX.finditer(text):
        for i in range(m.start(), m.end()):
            cats[i] = "search_decision"

    # 3. Evidence citations & passage IDs
    for m in _CITATION_RX.finditer(text):
        for i in range(m.start(), m.end()):
            cats[i] = "evidence_claim"
    if gold_section_id and len(gold_section_id) >= 3:
        for m in re.finditer(re.escape(gold_section_id), text, flags=re.IGNORECASE):
            for i in range(m.start(), m.end()):
                cats[i] = "evidence_claim"

    # 4. Verified final decision (gold answer spans + abstention cues + FINAL: line)
    for m in _ABSTAIN_RX.finditer(text):
        for i in range(m.start(), m.end()):
            cats[i] = "verified_final_decision"
    for m in re.finditer(r"(?im)^FINAL:.*$", text):
        for i in range(m.start(), m.end()):
            cats[i] = "verified_final_decision"
    ans = (gold_answer or "").strip()
    if len(ans) >= 2:
        for m in re.finditer(re.escape(ans), text, flags=re.IGNORECASE):
            for i in range(m.start(), m.end()):
                cats[i] = "verified_final_decision"

    cw = [float(w[c]) for c in cats]
    return cats, cw


def char_weights_to_token_weights(
    text: str,
    offsets: Sequence[tuple[int, int]],
    *,
    gold_answer: str = "",
    gold_section_id: str = "",
    weights: dict[str, float] | None = None,
) -> tuple[list[str], list[float]]:
    """Aggregate character categories into per-token categories/weights using tokenizer offsets."""
    w = dict(DEFAULT_CATEGORY_WEIGHTS if weights is None else weights)
    priority = {
        "boilerplate": 0,
        "ordinary_reasoning": 1,
        "search_decision": 2,
        "evidence_claim": 3,
        "verified_final_decision": 4,
    }
    char_cats, _ = classify_wikisearch_spans(
        text, gold_answer=gold_answer, gold_section_id=gold_section_id, weights=w
    )
    tok_cats: list[str] = []
    tok_weights: list[float] = []
    n = len(char_cats)
    for s, e in offsets:
        cs = max(0, min(n, int(s)))
        ce = max(cs, min(n, int(e)))
        if cs == ce:
            tok_cats.append("boilerplate")
            tok_weights.append(float(w["boilerplate"]))
        else:
            best = max(char_cats[cs:ce], key=lambda c: priority.get(c, 1))
            tok_cats.append(best)
            tok_weights.append(float(w[best]))
    return tok_cats, tok_weights


def random_position_control_weights(
    weights: Sequence[float],
    mask: Sequence[int] | None = None,
    *,
    seed: int = 42,
) -> list[float]:
    """Permute the exact same multiset of weights uniformly across active supervised positions."""
    out = [float(x) for x in weights]
    active = [i for i in range(len(out)) if mask is None or int(mask[i]) != 0]
    vals = [out[i] for i in active]
    rng = random.Random(seed)
    rng.shuffle(vals)
    for idx, v in zip(active, vals):
        out[idx] = v
    return out


def decision_weighted_nll(
    token_nlls: Sequence[float],
    weights: Sequence[float],
    mask: Sequence[int] | None = None,
) -> float:
    """Compute normalized weighted CE loss: sum(m_t * a_t * nll_t) / sum(m_t * a_t)."""
    if len(token_nlls) != len(weights):
        raise ValueError("token_nlls and weights must have identical length")
    if mask is not None and len(mask) != len(token_nlls):
        raise ValueError("mask length must match token_nlls")
    num = 0.0
    den = 0.0
    for i, (nll, w) in enumerate(zip(token_nlls, weights)):
        if mask is not None and int(mask[i]) == 0:
            continue
        if not math.isfinite(nll) or w < 0.0:
            continue
        num += w * nll
        den += w
    return (num / den) if den > 0.0 else 0.0


def decompose_nll_by_category(
    token_nlls: Sequence[float],
    token_cats: Sequence[str],
    mask: Sequence[int] | None = None,
) -> dict[str, dict[str, float]]:
    """Return exact token count & mean NLL per DG-PATTERN-01 category."""
    sums: dict[str, float] = {}
    cnts: dict[str, int] = {}
    for i, (nll, cat) in enumerate(zip(token_nlls, token_cats)):
        if mask is not None and int(mask[i]) == 0:
            continue
        if not math.isfinite(nll):
            continue
        sums[cat] = sums.get(cat, 0.0) + float(nll)
        cnts[cat] = cnts.get(cat, 0) + 1
    return {
        cat: {"tokens": cnts[cat], "mean_nll": round(sums[cat] / cnts[cat], 6), "sum_nll": round(sums[cat], 4)}
        for cat in sorted(cnts)
    }
