"""Baseline classifiers, zero-shot UCE concept rules, calibration & metrics."""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_recall_fscore_support

# Domain taxonomy used across the 2,000-record rights-cleared evaluation.
DOMAIN_KEYWORDS_EXISTING_RULE: dict[str, list[str]] = {
    "bio_med_health": [
        r"\bcell(?:s|ular)?\b", r"\bprotein", r"\bpatient", r"\bdisease", r"\bmedical",
        r"\bhospital", r"\bclinical", r"\bdna\b", r"\bglucose", r"\bmembrane", r"\bneuron",
        r"\banatom", r"\btherapy", r"\bblood\b", r"\borgan(?:s|ism)?\b", r"\bbacteri",
    ],
    "phys_chem_eng_geo": [
        r"\bmolecul", r"\belectron", r"\breaction\b", r"\bvoltage", r"\bcircuit",
        r"\bmineral", r"\bseismic", r"\btectonic", r"\bthermo", r"\bvelocity",
        r"\bacid\b", r"\bforce\b", r"\bpressure", r"\bsediment", r"\bmagnetic",
    ],
    "biz_social_human": [
        r"\bmarketing\b", r"\beconom", r"\bcustomer", r"\bmanagement\b", r"\bcultur",
        r"\bsociety", r"\bhistory\b", r"\bphilosoph", r"\bemployee", r"\brevenue",
        r"\bcommunication\b", r"\bliterature", r"\bchapter\b", r"\bworkplace", r"\bfirm\b",
    ],
    "alloc_decision_math": [
        r"\bprobe\b", r"\btariff", r"\bsensor\b", r"\bsurvivor", r"\bbudget\b",
        r"\bminimax\b", r"\bcounterfactual", r"\bwitness\b", r"\bpolarity", r"\bpayoff",
        r"\bbill\b", r"\bhypothesis\b", r"\bcost\b",
    ],
    "state_operator_math": [
        r"\bshear\b", r"\bregister", r"\bquadratic", r"\bbilinear", r"\bmatrix\b",
        r"\bmodulo\b", r"\bvector\b", r"\bfield\b", r"\btransition", r"\bfair placeholder",
        r"\bposterior\b", r"\bexact rational",
    ],
    "repair_formal_lean": [
        r"\btheorem\b", r"\baccept(?:ing)?\s+when\b", r"\btoggle\b", r"\brelabel",
        r"\bautomaton", r"\bmachines?\s+read\s+bits", r"\blean\b", r"\bfault\b",
        r"\bequivalent\b", r"\bcomposition", r"\bflatten", r"\btree-top", r"\bprefix\b",
    ],
    "tool_gym_agent": [
        r"<tool_call>", r"\bread_file\b", r"\bworkspace\b", r"\bcandidate\.py",
        r"\bagonist\b", r"\bconstellation\b", r"\brule_switching", r"\benv_forging",
        r"\bentropy_harvest", r"\bbudget_orchestration", r"\bmeasure\b",
    ],
    "evidence_custody_abstain": [
        r"\babstain", r"\bsuperseded", r"\bcustody", r"\bevidence_ids", r"\bcompaction",
        r"\bunauthorized", r"\breason_code", r"\bcited_titles", r"\bmissing_or_",
        r"\brecovery_schema", r"\breceipt\b", r"\bconclud(?:e|ing)\b",
    ],
    "multihop_qa_deshuffle": [
        r"\bexcerpts?:", r"\bsupporting passage", r"\bwiki", r"\bdeshuffle",
        r"\bparagraph(?:s)?\b", r"\bblocks?\b", r"\bborn in\b", r"\bdirected by\b",
        r"\bwhich\s+(?:film|movie|person|city|year|band|actor)",
    ],
    "sql_tabular_data": [
        r"\bselect\b", r"\bfrom\b", r"\bwhere\b", r"\bjoin\b", r"\bgroup by\b",
        r"\bschema\b", r"\bcreate table\b", r"\.csv\b", r"\bfan-out\b", r"\bdenominator",
        r"\bcurrency\b", r"\beur\b", r"\busd\b",
    ],
    "pref_uncertainty_rl": [
        r"\bconfidence\b", r"\bmultiple choice", r"\bchoose the best", r"\bassistant\b",
        r"\breward\b", r"\bleaky\b", r"\bgrader\b", r"\bpreference\b", r"\brating\b",
        r"\bhelpsteer", r"\boption [a-d]\b",
    ],
}

STRATUM_KEYWORDS_EXISTING_RULE: dict[str, list[str]] = {
    "shard": [
        r"\bcell(?:s|ular)?\b", r"\bchapter\b", r"\bexample \d", r"\bfigure \d",
        r"\bbilinear", r"\bshear\b", r"\bprobe\b", r"\btariff", r"\bsensor\b",
        r"\bquadratic\b", r"\bregister\b", r"\bpolarity",
    ],
    "native_gym": [
        r"<tool_call>", r"\bread_file\b", r"\bagonist", r"\bmrmb\b", r"\bsuperseded",
        r"\bcompaction", r"\bcited_compact", r"\babstention", r"\bconstellation\b",
        r"\brule_switch", r"\bworkspace\b",
    ],
    "external_reasoning": [
        r"\bexcerpts?:", r"\bcreate table\b", r"\bselect\b.*\bfrom\b", r"\bconfidence\b",
        r"\bdeshuffle", r"\bblocks?\b", r"\breward_hack", r"\bleaky_page", r"\bgrader\b",
        r"\bhelpsteer", r"\bultrafeedback",
    ],
    "verified_repair": [
        r"\bmachines?\s+read\s+bits", r"\btoggle\b", r"\brelabel", r"\bfault\b",
        r"\btheorem\b", r"\bacceptance\b", r"\bdistillfall\b", r"\bcustody auditor",
        r"\brecovery_schema", r"\bfan-out\b", r"\bbad_denominator", r"\bunit_fx\b",
    ],
}

# Zero-shot UCE concept-dictionary mapping keywords (matched purely against concept labels,
# zero training records touched!).
UCE_DOMAIN_CONCEPT_QUERIES: dict[str, list[str]] = {
    "bio_med_health": ["cell", "biology", "medical", "healthcare", "disease", "anatomy", "protein", "clinical", "patient", "physiology", "medicine"],
    "phys_chem_eng_geo": ["chemistry", "physics", "geology", "engineering", "molecule", "chemical", "electrical", "circuit", "mineral", "thermodynamics"],
    "biz_social_human": ["business", "economics", "marketing", "management", "history", "philosophy", "sociology", "culture", "literature", "psychology"],
    "alloc_decision_math": ["probability", "optimization", "decision", "cost", "budget", "sensor", "allocation", "binary", "bit", "minimax", "hypothesis"],
    "state_operator_math": ["matrix", "linear algebra", "quadratic", "vector", "modular", "arithmetic", "equation", "polynomial", "operator", "state"],
    "repair_formal_lean": ["automata", "state machine", "theorem", "formal proof", "logic", "repair", "fault", "boolean", "error", "equivalence", "tree"],
    "tool_gym_agent": ["function call", "tool", "api", "file", "json", "command", "software", "agent", "workflow", "workspace", "code"],
    "evidence_custody_abstain": ["evidence", "citation", "abstain", "missing", "unauthorized", "verification", "audit", "compliance", "policy", "permission"],
    "multihop_qa_deshuffle": ["wikipedia", "biography", "film", "actor", "question answering", "reading comprehension", "paragraph", "excerpt", "shuffle", "geography"],
    "sql_tabular_data": ["sql", "database", "table", "query", "spreadsheet", "csv", "column", "currency", "exchange rate", "join"],
    "pref_uncertainty_rl": ["multiple choice", "confidence", "uncertainty", "reward", "evaluation", "ranking", "preference", "feedback", "rubric", "bias"],
}

UCE_STRATUM_CONCEPT_QUERIES: dict[str, list[str]] = {
    "shard": ["textbook", "biology", "chemistry", "physics", "business", "history", "linear algebra", "optimization", "matrix", "chapter"],
    "native_gym": ["tool", "json", "file", "workflow", "audit", "citation", "abstain", "evidence", "agent", "command"],
    "external_reasoning": ["sql", "database", "wikipedia", "multiple choice", "confidence", "paragraph", "question answering", "evaluation", "feedback"],
    "verified_repair": ["repair", "fault", "error", "automata", "theorem", "proof", "verification", "compliance", "spreadsheet", "binary"],
}


def compile_rule_classifier(rule_map: dict[str, list[str]]) -> dict[str, list[re.Pattern[str]]]:
    return {k: [re.compile(p, re.I) for p in pats] for k, pats in rule_map.items()}


def predict_rule_classifier(
    texts: Sequence[str],
    compiled_rules: dict[str, list[re.Pattern[str]]],
    classes: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (pred_idx, prob_matrix, has_coverage_mask)."""
    n = len(texts)
    c = len(classes)
    counts = np.zeros((n, c), dtype=np.float64)
    for i, t in enumerate(texts):
        for j, cls in enumerate(classes):
            hits = sum(1 for pat in compiled_rules.get(cls, []) if pat.search(t))
            counts[i, j] = hits
    row_sums = counts.sum(axis=1)
    covered = row_sums > 0
    probs = np.full((n, c), 1.0 / c, dtype=np.float64)
    probs[covered] = counts[covered] / row_sums[covered, None]
    preds = np.where(covered, np.argmax(counts, axis=1), -1)
    return preds, probs, covered


def build_uce_concept_groups(
    concept_dict: dict[int, dict[str, Any]],
    query_map: dict[str, list[str]],
    *,
    semantic_only: bool = False,
) -> dict[str, list[int]]:
    """Map class names to UCE concept IDs purely by dictionary label matching (zero-shot)."""
    groups: dict[str, list[int]] = {k: [] for k in query_map}
    compiled = {
        k: [re.compile(r"\b" + re.escape(kw) + r"\b", re.I) for kw in kws]
        for k, kws in query_map.items()
    }
    for cid, entry in concept_dict.items():
        if semantic_only and entry.get("category") != "semantic":
            continue
        label = str(entry.get("label", ""))
        for cls, pats in compiled.items():
            if any(p.search(label) for p in pats):
                groups[cls].append(int(cid))
    return groups


def predict_uce_zeroshot(
    csr_binary: Any,
    concept_groups: dict[str, list[int]],
    classes: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-shot UCE concept-group voting. Coverage is False when 0 mapped concepts fire."""
    n = csr_binary.shape[0]
    c = len(classes)
    votes = np.zeros((n, c), dtype=np.float64)
    for j, cls in enumerate(classes):
        cols = concept_groups.get(cls, [])
        if not cols:
            continue
        sub = csr_binary[:, cols]
        votes[:, j] = np.asarray(sub.sum(axis=1)).ravel()
    row_sums = votes.sum(axis=1)
    covered = row_sums > 0
    # Soft normalized score (uncalibrated frequency fraction across matched concepts).
    probs = np.full((n, c), 1.0 / c, dtype=np.float64)
    probs[covered] = votes[covered] / row_sums[covered, None]
    preds = np.where(covered, np.argmax(votes, axis=1), -1)
    return preds, probs, covered


def fit_temperature_scaling(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit single scalar temperature T > 0 strictly on the calibration split via NLL."""
    logits = np.asarray(logits, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    if logits.ndim == 1:
        # Binary case: logits shape [N].
        def nll_bin(log_t: float) -> float:
            t = np.exp(log_t)
            scaled = logits / t
            return float(np.mean(np.logaddexp(0.0, scaled) - y_true * scaled))
        res = minimize_scalar(nll_bin, bounds=(-3.0, 4.0), method="bounded")
        return float(np.exp(res.x))

    def nll_mc(log_t: float) -> float:
        t = np.exp(log_t)
        lp = log_softmax(logits / t, axis=1)
        return float(-np.mean(lp[np.arange(len(y_true)), y_true]))

    res = minimize_scalar(nll_mc, bounds=(-3.0, 4.0), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        return 1.0 / (1.0 + np.exp(-np.clip(logits / temperature, -40.0, 40.0)))
    return softmax(logits / temperature, axis=1)


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Top-label ECE (multiclass) or positive-class ECE (binary)."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    if probs.ndim == 2:
        conf = probs.max(axis=1)
        pred = probs.argmax(axis=1)
        acc = (pred == y_true).astype(np.float64)
    else:
        conf = np.where(probs >= 0.5, probs, 1.0 - probs)
        pred = (probs >= 0.5).astype(np.int64)
        acc = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def reliability_curve(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    if probs.ndim == 2:
        conf = probs.max(axis=1)
        acc = (probs.argmax(axis=1) == y_true).astype(np.float64)
    else:
        conf = probs
        acc = y_true.astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            bins.append({
                "bin_lo": round(float(lo), 2),
                "bin_hi": round(float(hi), 2),
                "count": int(mask.sum()),
                "mean_conf": round(float(conf[mask].mean()), 4),
                "mean_acc": round(float(acc[mask].mean()), 4),
            })
    return bins


def brier_score(probs: np.ndarray, y_true: np.ndarray, n_classes: int) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    if probs.ndim == 1:
        return float(np.mean((probs - y_true) ** 2))
    onehot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    covered: np.ndarray,
    n_classes: int,
) -> dict[str, Any]:
    """Report precision/recall/F1 (all rows AND covered-only), coverage, ECE, Brier, NLL."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    covered = np.asarray(covered, dtype=bool)
    labels = list(range(n_classes))

    # Treat abstain (-1) as incorrect for end-to-end metrics.
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    f1_mic = f1_score(y_true, y_pred, labels=labels, average="micro", zero_division=0)
    acc_all = float(np.mean(y_pred == y_true))
    cov = float(covered.mean())
    acc_cov = float(np.mean(y_pred[covered] == y_true[covered])) if covered.any() else 0.0
    if covered.any():
        p_c, r_c, f1_c, _ = precision_recall_fscore_support(
            y_true[covered], y_pred[covered], labels=labels, average="macro", zero_division=0
        )
    else:
        p_c = r_c = f1_c = 0.0

    probs_clip = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if probs_clip.ndim == 1:
        nll = float(log_loss(y_true, probs_clip, labels=[0, 1]))
    else:
        probs_clip = probs_clip / probs_clip.sum(axis=1, keepdims=True)
        nll = float(log_loss(y_true, probs_clip, labels=labels))

    return {
        "n": int(len(y_true)),
        "coverage": round(cov, 4),
        "accuracy_all": round(acc_all, 4),
        "accuracy_covered": round(acc_cov, 4),
        "macro_precision_all": round(float(p_mac), 4),
        "macro_recall_all": round(float(r_mac), 4),
        "macro_f1_all": round(float(f1_mac), 4),
        "micro_f1_all": round(float(f1_mic), 4),
        "macro_precision_covered": round(float(p_c), 4),
        "macro_recall_covered": round(float(r_c), 4),
        "macro_f1_covered": round(float(f1_c), 4),
        "ece_10bin": round(expected_calibration_error(probs_clip, y_true, n_bins=10), 4),
        "brier": round(brier_score(probs_clip, y_true, n_classes), 4),
        "nll": round(nll, 4),
    }
