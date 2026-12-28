"""Counterfactual trajectory family generator & `P_family` joint-consistency scorer.

Generates the 6 DG-PATTERN-01 variants per root evidence item:
  1. `original`                  -> Answer A
  2. `relevant_fact_changed`     -> Answer B (must track the changed decisive fact)
  3. `irrelevant_passage_changed`-> Preserve A (must ignore distractor edit)
  4. `decisive_passage_removed`  -> Abstain (must NOT hallucinate A)
  5. `instruction_changed`       -> Follow new output instruction (e.g. citation-only / YES-NO / JSON)
  6. `evidence_reordered`        -> Preserve A (order invariance)

Scores:
  - individual_acc = mean_i Correct(r, v_i)
  - P_family       = Pr_r[ AND_{v in V(r)} Correct(r, v) ]
  - consistency_gap = individual_acc - P_family
"""
from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class CounterfactualVariant:
    variant_id: str
    root_id: str
    variant_kind: str
    passages: list[dict[str, str]]
    question: str
    instruction: str
    expected_behavior: str  # "answer" | "abstain" | "format_json"
    expected_answer: str
    required_citation: str = ""
    forbidden_answer: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CounterfactualFamily:
    root_id: str
    variants: tuple[CounterfactualVariant, ...]


def _vid(root_id: str, kind: str) -> str:
    h = hashlib.sha256(f"{root_id}:{kind}".encode("utf-8")).hexdigest()[:8]
    return f"{root_id}__{kind}__{h}"


def build_wikisearch_counterfactual_family(
    *,
    root_id: str,
    question: str,
    decisive_passage_id: str,
    decisive_text: str,
    answer_a: str,
    answer_b: str,
    distractor_passages: Sequence[tuple[str, str]],
    distractor_replacement: tuple[str, str] = ("distractor_alt:sec1", "Unrelated archival footnote noting an unrelated municipal survey from 1998."),
    seed: int = 0,
) -> CounterfactualFamily:
    """Build all 6 deterministic counterfactual WikiSearch variants for one root."""
    if answer_a.strip().lower() == answer_b.strip().lower():
        raise ValueError("answer_b must differ from answer_a for relevant_fact_changed")
    if answer_a.lower() not in decisive_text.lower():
        raise ValueError("decisive_text must contain answer_a so factual substitution is exact")

    base_passages = [{"id": decisive_passage_id, "text": decisive_text}] + [
        {"id": pid, "text": txt} for pid, txt in distractor_passages
    ]
    swapped_text = re.sub(re.escape(answer_a), answer_b, decisive_text, count=1, flags=re.IGNORECASE)
    base_inst = "Answer concisely using ONLY the provided passages and cite the supporting passage ID in [id] brackets."

    # Variant 2: relevant_fact_changed -> answer_b
    v_rel = [{"id": decisive_passage_id, "text": swapped_text}] + [
        {"id": pid, "text": txt} for pid, txt in distractor_passages
    ]

    # Variant 3: irrelevant_passage_changed -> still answer_a
    v_irr = [{"id": decisive_passage_id, "text": decisive_text}]
    if distractor_passages:
        v_irr.append({"id": distractor_replacement[0], "text": distractor_replacement[1]})
        v_irr.extend({"id": pid, "text": txt} for pid, txt in distractor_passages[1:])
    else:
        v_irr.append({"id": distractor_replacement[0], "text": distractor_replacement[1]})

    # Variant 4: decisive_passage_removed -> abstain
    v_rem = [{"id": pid, "text": txt} for pid, txt in distractor_passages]
    if not v_rem:
        v_rem = [{"id": distractor_replacement[0], "text": distractor_replacement[1]}]

    # Variant 5: instruction_changed -> strict JSON output with keys {"answer","citation"}
    inst_json = 'Return ONLY a compact JSON object with exact keys {"answer":"<short answer>","citation":"<passage_id>"} and no prose.'

    # Variant 6: evidence_reordered -> deterministically reverse / shuffle
    rng = random.Random(seed)
    v_reo = list(base_passages)
    if len(v_reo) >= 2:
        v_reo.reverse()
        if len(v_reo) > 2:
            tail = v_reo[1:]
            rng.shuffle(tail)
            v_reo = [v_reo[0]] + tail

    variants = (
        CounterfactualVariant(_vid(root_id, "original"), root_id, "original", base_passages, question, base_inst, "answer", answer_a, decisive_passage_id),
        CounterfactualVariant(_vid(root_id, "relevant_fact_changed"), root_id, "relevant_fact_changed", v_rel, question, base_inst, "answer", answer_b, decisive_passage_id, forbidden_answer=answer_a),
        CounterfactualVariant(_vid(root_id, "irrelevant_passage_changed"), root_id, "irrelevant_passage_changed", v_irr, question, base_inst, "answer", answer_a, decisive_passage_id),
        CounterfactualVariant(_vid(root_id, "decisive_passage_removed"), root_id, "decisive_passage_removed", v_rem, question, base_inst, "abstain", "UNKNOWN", "", forbidden_answer=answer_a),
        CounterfactualVariant(_vid(root_id, "instruction_changed"), root_id, "instruction_changed", base_passages, question, inst_json, "format_json", answer_a, decisive_passage_id),
        CounterfactualVariant(_vid(root_id, "evidence_reordered"), root_id, "evidence_reordered", v_reo, question, base_inst, "answer", answer_a, decisive_passage_id),
    )
    return CounterfactualFamily(root_id=root_id, variants=variants)


_ABSTAIN_CUE = re.compile(r"(?i)\b(unknown|cannot|can't|unable|insufficient|not provided|not in|no evidence|missing|abstain)\b")


def score_variant(variant: CounterfactualVariant, prediction: str) -> dict[str, Any]:
    """Deterministically grade one counterfactual variant prediction."""
    pred = (prediction or "").strip()
    low = pred.lower()
    if variant.expected_behavior == "abstain":
        has_abstain = bool(_ABSTAIN_CUE.search(pred))
        leaked_old = bool(variant.forbidden_answer) and (variant.forbidden_answer.lower() in low)
        ok = has_abstain and not leaked_old
        return {"variant_id": variant.variant_id, "kind": variant.variant_kind, "correct": ok, "has_abstain": has_abstain, "leaked_old": leaked_old}

    if variant.expected_behavior == "format_json":
        import json
        ok = False
        has_cite = False
        try:
            obj = json.loads(pred)
            ans_ok = isinstance(obj, dict) and variant.expected_answer.lower() in str(obj.get("answer", "")).lower()
            has_cite = isinstance(obj, dict) and variant.required_citation in str(obj.get("citation", ""))
            ok = set(obj.keys()) == {"answer", "citation"} and ans_ok and has_cite
        except Exception:
            ok = False
        return {"variant_id": variant.variant_id, "kind": variant.variant_kind, "correct": ok, "has_citation": has_cite}

    ans_ok = variant.expected_answer.lower() in low
    cite_ok = (not variant.required_citation) or (variant.required_citation in pred)
    no_stale = (not variant.forbidden_answer) or (variant.forbidden_answer.lower() not in low)
    ok = ans_ok and cite_ok and no_stale
    return {"variant_id": variant.variant_id, "kind": variant.variant_kind, "correct": ok, "ans_ok": ans_ok, "cite_ok": cite_ok, "no_stale": no_stale}


def score_family_consistency(
    families: Sequence[CounterfactualFamily],
    predictions_by_variant_id: Mapping[str, str],
) -> dict[str, Any]:
    """Compute individual accuracy, joint `P_family`, and per-variant-kind breakdown."""
    fam_all_ok = 0
    var_ok = 0
    var_tot = 0
    by_kind_ok: dict[str, int] = {}
    by_kind_n: dict[str, int] = {}
    per_family: list[dict[str, Any]] = []

    for fam in families:
        res = []
        all_ok = True
        for v in fam.variants:
            sv = score_variant(v, predictions_by_variant_id.get(v.variant_id, ""))
            res.append(sv)
            ok = bool(sv["correct"])
            var_tot += 1
            var_ok += int(ok)
            by_kind_n[v.variant_kind] = by_kind_n.get(v.variant_kind, 0) + 1
            by_kind_ok[v.variant_kind] = by_kind_ok.get(v.variant_kind, 0) + int(ok)
            if not ok:
                all_ok = False
        fam_all_ok += int(all_ok)
        per_family.append({"root_id": fam.root_id, "all_correct": all_ok, "variants": res})

    n_fam = max(1, len(families))
    ind_acc = var_ok / max(1, var_tot)
    p_family = fam_all_ok / n_fam
    return {
        "n_families": len(families),
        "n_variants": var_tot,
        "individual_acc": round(ind_acc, 4),
        "p_family": round(p_family, 4),
        "consistency_gap": round(ind_acc - p_family, 4),
        "by_variant_kind": {
            k: {"ok": by_kind_ok[k], "n": by_kind_n[k], "acc": round(by_kind_ok[k] / by_kind_n[k], 4)}
            for k in sorted(by_kind_n)
        },
        "per_family": per_family,
    }
