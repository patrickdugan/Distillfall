"""End-to-end local benchmark runner for UCE-DISTILLFALL-01.

Runs strictly locally on CPU (0 MiB GPU VRAM, zero paid API calls).
Reads raw texts from `--local-data-dir`, writes large caches there, and writes
scrubbed machine-readable JSON/CSV results under `research/uce-annotation-01/results/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import tracemalloc
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uce_adapter.adapter import UCEAnnotationAdapter  # noqa: E402
from uce_adapter.baselines import (  # noqa: E402
    DOMAIN_KEYWORDS_EXISTING_RULE,
    STRATUM_KEYWORDS_EXISTING_RULE,
    UCE_DOMAIN_CONCEPT_QUERIES,
    UCE_STRATUM_CONCEPT_QUERIES,
    apply_temperature,
    build_uce_concept_groups,
    compile_rule_classifier,
    compute_classification_metrics,
    fit_temperature_scaling,
    predict_rule_classifier,
    predict_uce_zeroshot,
    reliability_curve,
)
from uce_adapter.corpus_index import (  # noqa: E402
    IncrementalCorpusIndex,
    build_export_manifest,
    estimate_scale_footprint,
)
from uce_adapter.schema import sha256_file, sha256_text  # noqa: E402
from uce_adapter.shard_index import (  # noqa: E402
    analyze_shard_gain_confounded,
    compute_shard_concept_profile,
    load_shard_index_compat,
    make_shard_sidecar,
)


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


def benchmark_throughput(
    model: Any,
    sample_texts: list[str],
    *,
    max_micro_docs: int = 32,
) -> dict[str, Any]:
    """Compare bfloat16 vs float32 CPU throughput and batch-size scaling."""
    import torch

    bench_texts = sample_texts[:max_micro_docs]
    token_counts = [
        len(model.tokenizer(model.text_config["prompt"] + t, add_special_tokens=True)["input_ids"])
        for t in bench_texts
    ]
    total_toks = int(sum(token_counts))
    # Warmup 1 small call
    _ = model.embed(bench_texts[:2], batch_size=2)

    orig_dtype = next(model.text_model.parameters()).dtype
    results = []
    # Measure unsorted vs length-sorted batching, plus bf16 vs fp32.
    plan = [
        ("bfloat16", torch.bfloat16, [1, 8, 16, 32], False),
        ("bfloat16", torch.bfloat16, [16], True),
        ("float32", torch.float32, [8], False),
    ]
    for dt_name, dt, bss, sort_len in plan:
        model.text_model = model.text_model.to(dt)
        run_texts = sorted(bench_texts, key=len) if sort_len else bench_texts
        for bs in bss:
            t0 = time.perf_counter()
            embs = model.embed(run_texts, batch_size=bs)
            t1 = time.perf_counter()
            _ = model.encoder.encode(embs, batch_size=max(bs, 64), binary=False)
            t2 = time.perf_counter()
            emb_s = t1 - t0
            head_s = t2 - t1
            tot_s = t2 - t0
            tok_per_s = total_toks / max(tot_s, 1e-9)
            doc_per_s = len(bench_texts) / max(tot_s, 1e-9)
            elec_usd_per_hr = 0.045 * 0.15
            amort_usd_per_hr = 1800.0 / 6000.0
            cost_elec_per_1m = (elec_usd_per_hr / 3600.0) * (1_000_000.0 / tok_per_s)
            cost_total_per_1m = ((elec_usd_per_hr + amort_usd_per_hr) / 3600.0) * (1_000_000.0 / tok_per_s)
            results.append({
                "dtype_embedder": dt_name,
                "batch_size": bs,
                "length_sorted": sort_len,
                "n_docs": len(bench_texts),
                "total_input_tokens": total_toks,
                "embed_seconds": round(emb_s, 4),
                "head_seconds": round(head_s, 4),
                "total_seconds": round(tot_s, 4),
                "head_share_pct": round(100.0 * head_s / max(tot_s, 1e-9), 2),
                "docs_per_sec": round(doc_per_s, 2),
                "input_tokens_per_sec": round(tok_per_s, 1),
                "rss_mb": round(rss_mb(), 1),
                "vram_mib": 0,
                "usd_per_1m_input_tok_electricity_only": round(cost_elec_per_1m, 6),
                "usd_per_1m_input_tok_amortized_laptop": round(cost_total_per_1m, 4),
            })
            tag = "sorted" if sort_len else "unsort"
            print(f"  micro {dt_name:8s} {tag} bs={bs:2d}: {tok_per_s:8.1f} tok/s | {doc_per_s:5.2f} doc/s | head={100*head_s/tot_s:.1f}% | RSS={rss_mb():.0f}MB")

    # Restore original dtype.
    model.text_model = model.text_model.to(orig_dtype)
    return {
        "device": "cpu",
        "cpu_threads": torch.get_num_threads(),
        "mean_tokens_per_doc_micro": round(total_toks / len(bench_texts), 1),
        "cost_model_assumptions": {
            "electricity_w": 45.0,
            "electricity_usd_per_kwh": 0.15,
            "laptop_price_usd": 1800.0,
            "amortization_hours": 6000.0,
            "api_fee_usd": 0.0,
        },
        "micro_runs": results,
    }


def evaluate_classification_task(
    *,
    name: str,
    y_all: np.ndarray,
    classes: list[str],
    splits: np.ndarray,
    texts: list[str],
    csr_binary: sparse.csr_matrix,
    csr_scores: sparse.csr_matrix,
    doc_embs: np.ndarray,
    concept_dict: dict[int, dict[str, Any]],
    rule_map: dict[str, list[str]],
    uce_query_map: dict[str, list[str]],
    cal_split_sha: str,
) -> dict[str, Any]:
    """Compare UCE-only, Existing Rule, UCE+LogReg (bin/cont), TF-IDF+LogReg, Dense+LogReg."""
    tr = splits == "train"
    ca = splits == "cal"
    te = splits == "test"
    n_cls = len(classes)

    y_tr, y_ca, y_te = y_all[tr], y_all[ca], y_all[te]
    out: dict[str, Any] = {"task": name, "classes": classes, "n_train": int(tr.sum()), "n_cal": int(ca.sum()), "n_test": int(te.sum()), "methods": {}}

    # 1. Existing annotation (rule-based text-only lexical/schema tagger)
    t0 = time.perf_counter()
    c_rules = compile_rule_classifier(rule_map)
    pred_ex, prob_ex, cov_ex = predict_rule_classifier([texts[i] for i in np.flatnonzero(te)], c_rules, classes)
    dt_ex = time.perf_counter() - t0
    m_ex = compute_classification_metrics(y_te, pred_ex, prob_ex, cov_ex, n_cls)
    m_ex["predict_seconds_test"] = round(dt_ex, 4)
    out["methods"]["existing_rule_tagger"] = m_ex

    # 2. UCE-only (zero-shot dictionary concept voting, no supervised weights)
    t0 = time.perf_counter()
    c_groups = build_uce_concept_groups(concept_dict, uce_query_map)
    pred_u0, prob_u0, cov_u0 = predict_uce_zeroshot(csr_binary[te], c_groups, classes)
    dt_u0 = time.perf_counter() - t0
    m_u0 = compute_classification_metrics(y_te, pred_u0, prob_u0, cov_u0, n_cls)
    m_u0["predict_seconds_test"] = round(dt_u0, 4)
    m_u0["mapped_concept_counts"] = {k: len(v) for k, v in c_groups.items()}
    out["methods"]["uce_only_zeroshot"] = m_u0

    def _fit_eval_logreg(label: str, X_tr: Any, X_ca: Any, X_te: Any, C: float = 2.0) -> dict[str, Any]:
        t_fit = time.perf_counter()
        clf = LogisticRegression(C=C, max_iter=500, random_state=42)
        clf.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t_fit
        logits_ca = clf.decision_function(X_ca)
        logits_te = clf.decision_function(X_te)
        if n_cls == 2 and logits_ca.ndim == 1:
            logits_ca = np.column_stack([-logits_ca / 2.0, logits_ca / 2.0])
            logits_te = np.column_stack([-logits_te / 2.0, logits_te / 2.0])
        probs_raw = apply_temperature(logits_te, 1.0)
        temp = fit_temperature_scaling(logits_ca, y_ca)
        probs_cal = apply_temperature(logits_te, temp)
        pred = probs_cal.argmax(axis=1)
        cov = np.ones(len(y_te), dtype=bool)
        raw_m = compute_classification_metrics(y_te, pred, probs_raw, cov, n_cls)
        cal_m = compute_classification_metrics(y_te, pred, probs_cal, cov, n_cls)
        cal_m["fit_seconds"] = round(fit_s, 4)
        cal_m["temperature"] = round(temp, 4)
        cal_m["cal_split_sha256"] = cal_split_sha
        cal_m["raw_ece_before_cal"] = raw_m["ece_10bin"]
        cal_m["raw_brier_before_cal"] = raw_m["brier"]
        cal_m["raw_nll_before_cal"] = raw_m["nll"]
        cal_m["reliability_raw"] = reliability_curve(probs_raw, y_te, n_bins=10)
        cal_m["reliability_cal"] = reliability_curve(probs_cal, y_te, n_bins=10)
        return cal_m

    # 3. UCE binary CSR + lightweight LogisticRegression (cal-split temperature scaling)
    out["methods"]["uce_binary_plus_logreg"] = _fit_eval_logreg(
        "uce_binary", csr_binary[tr].astype(np.float32), csr_binary[ca].astype(np.float32), csr_binary[te].astype(np.float32), C=2.0
    )
    # 4. UCE continuous scores CSR + lightweight LogisticRegression
    out["methods"]["uce_scores_plus_logreg"] = _fit_eval_logreg(
        "uce_scores", csr_scores[tr], csr_scores[ca], csr_scores[te], C=2.0
    )
    # 5. Reference baseline: TF-IDF lexical + LogReg
    vec = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), sublinear_tf=True)
    Xtr_tf = vec.fit_transform([texts[i] for i in np.flatnonzero(tr)])
    Xca_tf = vec.transform([texts[i] for i in np.flatnonzero(ca)])
    Xte_tf = vec.transform([texts[i] for i in np.flatnonzero(te)])
    out["methods"]["tfidf_lexical_plus_logreg"] = _fit_eval_logreg("tfidf", Xtr_tf, Xca_tf, Xte_tf, C=4.0)

    # 6. Reference baseline: Dense EmbeddingGemma-2 (768-d) + LogReg (no concept bottleneck)
    out["methods"]["dense_gemma768_plus_logreg"] = _fit_eval_logreg("dense", doc_embs[tr], doc_embs[ca], doc_embs[te], C=4.0)

    return out


def evaluate_verifier_task(
    *,
    records: list[dict[str, Any]],
    splits: np.ndarray,
    texts: list[str],
    csr_binary: sparse.csr_matrix,
    csr_scores: sparse.csr_matrix,
    doc_embs: np.ndarray,
) -> dict[str, Any]:
    """Negative-finding test: can UCE predict objective verifier pass/fail?"""
    idx = np.array([i for i, r in enumerate(records) if r.get("verifier_binary") is not None], dtype=np.int64)
    y = np.array([int(records[i]["verifier_binary"]) for i in idx], dtype=np.int64)
    sp = splits[idx]
    tr, ca, te = sp == "train", sp == "cal", sp == "test"
    y_tr, y_ca, y_te = y[tr], y[ca], y[te]
    pos_rate = float(y_te.mean())

    def _bin_eval(X_tr: Any, X_ca: Any, X_te: Any, C: float = 1.0) -> dict[str, Any]:
        clf = LogisticRegression(C=C, max_iter=500, random_state=42)
        clf.fit(X_tr, y_tr)
        lc = clf.decision_function(X_ca)
        lt = clf.decision_function(X_te)
        temp = fit_temperature_scaling(lc, y_ca)
        p_raw = apply_temperature(lt, 1.0)
        p_cal = apply_temperature(lt, temp)
        pred = (p_cal >= 0.5).astype(np.int64)
        m = compute_classification_metrics(y_te, pred, np.column_stack([1 - p_cal, p_cal]), np.ones(len(y_te), dtype=bool), 2)
        m["auroc"] = round(float(roc_auc_score(y_te, p_raw)), 4)
        m["auprc"] = round(float(average_precision_score(y_te, p_raw)), 4)
        m["temperature"] = round(temp, 4)
        return m

    # Always-majority baseline
    maj = int(y_tr.mean() >= 0.5)
    p_maj = np.full(len(y_te), float(y_tr.mean()))
    maj_m = compute_classification_metrics(y_te, np.full(len(y_te), maj), np.column_stack([1 - p_maj, p_maj]), np.ones(len(y_te), dtype=bool), 2)

    vec = TfidfVectorizer(max_features=15000, sublinear_tf=True)
    X_tf_tr = vec.fit_transform([texts[i] for i in idx[tr]])
    X_tf_ca = vec.transform([texts[i] for i in idx[ca]])
    X_tf_te = vec.transform([texts[i] for i in idx[te]])

    per_source = {}
    for src in sorted({records[i]["verifier_source"] for i in idx}):
        si = [j for j, i in enumerate(idx[te]) if records[i]["verifier_source"] == src]
        if len(si) >= 5:
            per_source[src] = {"n_test": len(si), "pos_rate": round(float(y_te[si].mean()), 3)}

    return {
        "task": "verifier_correctness_binary",
        "n_total": int(len(idx)),
        "n_train": int(tr.sum()),
        "n_cal": int(ca.sum()),
        "n_test": int(te.sum()),
        "test_positive_rate": round(pos_rate, 4),
        "per_source_test": per_source,
        "methods": {
            "majority_baseline": maj_m,
            "uce_binary_plus_logreg": _bin_eval(csr_binary[idx[tr]].astype(np.float32), csr_binary[idx[ca]].astype(np.float32), csr_binary[idx[te]].astype(np.float32), C=0.5),
            "uce_scores_plus_logreg": _bin_eval(csr_scores[idx[tr]], csr_scores[idx[ca]], csr_scores[idx[te]], C=0.5),
            "tfidf_plus_logreg": _bin_eval(X_tf_tr, X_tf_ca, X_tf_te, C=1.0),
            "dense_gemma768_plus_logreg": _bin_eval(doc_embs[idx[tr]], doc_embs[idx[ca]], doc_embs[idx[te]], C=1.0),
        },
        "interpretation": (
            "Any non-trivial AUROC reflects surface formatting/task-family priors rather than semantic proof "
            "or execution verification. UCE labels MUST NOT certify correctness, rights, safety, or provenance."
        ),
    }


def run_diagnostic_probes(
    model: Any,
    probes: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    """Run controlled probes: negation pairs, misleading surface, ambiguity, rare technical."""
    texts = [p["text"] for p in probes]
    scores_csr = model.encode(texts, batch_size=16, binary=False)
    cdict = model.concept_dict

    def _row_top(i: int, n: int = 12) -> list[dict[str, Any]]:
        row = scores_csr.getrow(i)
        order = np.argsort(-row.data)[:n]
        out = []
        for k in order:
            cid = int(row.indices[k])
            sc = float(row.data[k])
            entry = cdict.get(cid, {})
            out.append({
                "concept_id": cid,
                "score": round(sc, 5),
                "active": bool(sc > threshold),
                "label": entry.get("label", ""),
                "category": entry.get("category", ""),
                "f1": entry.get("f1"),
                "hist_prev": entry.get("prevalence_gt_0p05"),
            })
        return out

    # 1. Negation minimal pairs
    by_pair: dict[str, dict[str, tuple[int, dict[str, Any]]]] = defaultdict(dict)
    for i, p in enumerate(probes):
        if p["suite"] == "negation":
            by_pair[p["pair_id"]][p["polarity"]] = (i, p)

    neg_pairs_out = []
    n_pos_hit = 0
    n_neg_false_act = 0
    n_neg_has_neg_concept = 0
    score_drops = []
    for pid, grp in sorted(by_pair.items()):
        ip, pp = grp["present"]
        in_, pn = grp["absent"]
        kws = [kw.lower() for kw in pp["target_keywords"]]

        def _match_target(row_idx: int) -> tuple[bool, float, list[str]]:
            row = scores_csr.getrow(row_idx)
            best_s = 0.0
            hits = []
            for cid, sc in zip(row.indices, row.data):
                lbl = str(cdict.get(int(cid), {}).get("label", "")).lower()
                if any(kw in lbl for kw in kws):
                    if float(sc) > best_s:
                        best_s = float(sc)
                    if float(sc) > threshold:
                        hits.append(str(cdict.get(int(cid), {}).get("label", "")))
            return bool(hits), best_s, hits[:3]

        def _has_negation_flag(row_idx: int) -> bool:
            row = scores_csr.getrow(row_idx)
            for cid, sc in zip(row.indices, row.data):
                if float(sc) <= threshold:
                    continue
                lbl = str(cdict.get(int(cid), {}).get("label", "")).lower()
                if any(w in lbl for w in ["negation", "absence", "without", "lack of", "missing", "denial"]):
                    return True
            return False

        p_act, p_max, p_lbls = _match_target(ip)
        n_act, n_max, n_lbls = _match_target(in_)
        neg_flag = _has_negation_flag(in_)
        if p_act:
            n_pos_hit += 1
        if n_act:
            n_neg_false_act += 1
        if neg_flag:
            n_neg_has_neg_concept += 1
        score_drops.append(p_max - n_max)
        neg_pairs_out.append({
            "pair_id": pid,
            "target_hint": pp["target_concept_hint"],
            "present_activated": p_act,
            "present_max_score": round(p_max, 5),
            "absent_still_activated": n_act,
            "absent_max_score": round(n_max, 5),
            "score_drop": round(p_max - n_max, 5),
            "absent_triggered_negation_concept": neg_flag,
            "absent_active_target_labels": n_lbls,
        })

    # 2. Misleading surface vocabulary
    surf_out = []
    n_surf_fooled = 0
    for i, p in enumerate(probes):
        if p["suite"] != "misleading_surface":
            continue
        row = scores_csr.getrow(i)
        dkws = [k.lower() for k in p["distractor_keywords"]]
        distractor_hits = []
        for cid, sc in zip(row.indices, row.data):
            if float(sc) <= threshold:
                continue
            lbl = str(cdict.get(int(cid), {}).get("label", "")).lower()
            if any(re.search(r"\b" + re.escape(k) + r"\b", lbl) for k in dkws):
                distractor_hits.append({"concept_id": int(cid), "score": round(float(sc), 5), "label": cdict[int(cid)]["label"]})
        if distractor_hits:
            n_surf_fooled += 1
        surf_out.append({
            "id": p["id"],
            "true_domain": p["true_domain"],
            "distractor_hits_active": distractor_hits[:5],
            "fooled": bool(distractor_hits),
            "top5": _row_top(i, 5),
        })

    # 3. Ambiguous polysemy
    amb_out = []
    for i, p in enumerate(probes):
        if p["suite"] != "ambiguous":
            continue
        amb_out.append({"id": p["id"], "note": p["note"], "top5": _row_top(i, 5)})

    # 4. Rare technical concepts
    rare_out = []
    for i, p in enumerate(probes):
        if p["suite"] != "rare_technical":
            continue
        top5 = _row_top(i, 5)
        low_prev = [x for x in top5 if x["active"] and x["hist_prev"] is not None and x["hist_prev"] < 1e-4]
        rare_out.append({
            "id": p["id"],
            "target_hint": p["target_hint"],
            "n_low_prev_active_in_top5": len(low_prev),
            "top5": top5,
        })

    return {
        "negation_summary": {
            "n_pairs": len(neg_pairs_out),
            "present_activation_rate": round(n_pos_hit / len(neg_pairs_out), 3),
            "negated_false_activation_rate": round(n_neg_false_act / len(neg_pairs_out), 3),
            "negated_coactivates_negation_concept_rate": round(n_neg_has_neg_concept / len(neg_pairs_out), 3),
            "mean_score_drop_pos_minus_neg": round(float(np.mean(score_drops)), 5),
        },
        "negation_pairs": neg_pairs_out,
        "misleading_surface_summary": {
            "n_probes": len(surf_out),
            "probes_with_active_distractor": n_surf_fooled,
            "distractor_trigger_rate": round(n_surf_fooled / len(surf_out), 3),
        },
        "misleading_surface": surf_out,
        "ambiguous": amb_out,
        "rare_technical": rare_out,
    }


def evaluate_corpus_stress_slices(
    records: list[dict[str, Any]],
    texts: list[str],
    csr_binary: sparse.csr_matrix,
    concept_dict: dict[int, dict[str, Any]],
    y_dom: np.ndarray,
    splits: np.ndarray,
    classes_dom: list[str],
) -> dict[str, Any]:
    """Measure UCE+LogReg accuracy & active concept stats on real corpus edge slices."""
    tr = splits == "train"
    te_idx = np.flatnonzero(splits == "test")
    clf = LogisticRegression(C=2.0, max_iter=500, random_state=42)
    clf.fit(csr_binary[tr].astype(np.float32), y_dom[tr])
    preds_te = clf.predict(csr_binary[te_idx].astype(np.float32))
    correct_te = preds_te == y_dom[te_idx]

    # Identify rare concepts in historical Gemini prevalence (<1e-4) and corpus frequency (<=5)
    corp_freq = np.asarray(csr_binary.sum(axis=0)).ravel()
    rare_hist_mask = np.array([
        (concept_dict.get(c, {}).get("prevalence_gt_0p05") or 1.0) < 1e-4
        for c in range(csr_binary.shape[1])
    ], dtype=bool)
    rare_corp_mask = (corp_freq >= 1) & (corp_freq <= 5)

    n_act_te = np.asarray(csr_binary[te_idx].sum(axis=1)).ravel()
    n_rare_hist_te = np.asarray(csr_binary[te_idx][:, rare_hist_mask].sum(axis=1)).ravel()
    n_rare_corp_te = np.asarray(csr_binary[te_idx][:, rare_corp_mask].sum(axis=1)).ravel()

    neg_re = re.compile(r"\b(not|no|never|without|neither|lacks?|missing|absent|abstain|unauthorized|cannot|does not|do not)\b", re.I)
    is_neg = np.array([bool(neg_re.search(texts[i])) for i in te_idx])
    is_rare_hist = n_rare_hist_te >= 1
    is_rare_corp = n_rare_corp_te >= 2
    is_high_act = n_act_te >= np.percentile(n_act_te, 75)
    is_low_act = n_act_te <= np.percentile(n_act_te, 25)
    is_amb_len = np.array([records[i]["source_family"] in {"abstention_twin", "mrmb_missing_or_unauthorized", "mrmb_superseded_scope"} for i in te_idx])

    slices = {
        "all_test": np.ones(len(te_idx), dtype=bool),
        "rare_hist_concept_active": is_rare_hist,
        "rare_corpus_concepts_ge2": is_rare_corp,
        "contains_negation_cue": is_neg,
        "no_negation_cue": ~is_neg,
        "high_active_count_q4": is_high_act,
        "low_active_count_q1": is_low_act,
        "abstention_or_superseded_families": is_amb_len,
    }
    out = {}
    for k, m in slices.items():
        if m.sum() == 0:
            continue
        out[k] = {
            "n_test": int(m.sum()),
            "uce_logreg_acc": round(float(correct_te[m].mean()), 4),
            "mean_active_concepts": round(float(n_act_te[m].mean()), 2),
        }
    out["corpus_concept_stats"] = {
        "total_vocab": int(csr_binary.shape[1]),
        "concepts_active_ge1": int((corp_freq >= 1).sum()),
        "concepts_active_ge5": int((corp_freq >= 5).sum()),
        "concepts_active_ge20": int((corp_freq >= 20).sum()),
        "rare_hist_active_in_corpus": int(((corp_freq >= 1) & rare_hist_mask).sum()),
        "mean_active_per_doc_all": round(float(np.asarray(csr_binary.sum(axis=1)).mean()), 2),
        "median_active_per_doc_all": round(float(np.median(np.asarray(csr_binary.sum(axis=1)).ravel())), 1),
    }
    return out


def evaluate_retrieval_and_selection(
    *,
    records: list[dict[str, Any]],
    texts: list[str],
    splits: np.ndarray,
    y_dom: np.ndarray,
    csr_binary: sparse.csr_matrix,
    csr_scores: sparse.csr_matrix,
    doc_embs: np.ndarray,
    concept_dict: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Equal-budget evidence retrieval (Recall/MRR/nDCG) and diverse selection curves."""
    te_idx = np.flatnonzero(splits == "test")
    tr_idx = np.flatnonzero(splits == "train")

    # --- Part A: Same-source_family retrieval within test pool (600 docs) ---
    # Each query seeks other test docs sharing the exact fine-grained source_family
    # (only queries with >=1 positive sibling in the test set are evaluated).
    fams_te = [records[i]["source_family"] for i in te_idx]
    fam_counts = Counter(fams_te)
    q_mask = np.array([fam_counts[f] >= 2 for f in fams_te], dtype=bool)
    q_pos = np.flatnonzero(q_mask)

    vec = TfidfVectorizer(max_features=20000, sublinear_tf=True)
    X_tf_te = vec.fit_transform([texts[i] for i in te_idx])

    sim_tfidf = (X_tf_te @ X_tf_te.T).toarray()
    sim_dense = (doc_embs[te_idx] @ doc_embs[te_idx].T)
    X_ub_te = normalize(csr_binary[te_idx].astype(np.float32), norm="l2", axis=1)
    sim_uce_bin = (X_ub_te @ X_ub_te.T).toarray()
    X_uc_te = normalize(csr_scores[te_idx].astype(np.float32), norm="l2", axis=1)
    sim_uce_cont = (X_uc_te @ X_uc_te.T).toarray()
    rng = np.random.default_rng(42)
    sim_rand = rng.random((len(te_idx), len(te_idx)))

    retrieval_results = {}
    for mname, sim in [
        ("random", sim_rand),
        ("lexical_tfidf", sim_tfidf),
        ("uce_binary_cosine", sim_uce_bin),
        ("uce_continuous_cosine", sim_uce_cont),
        ("dense_gemma768_cosine", sim_dense),
    ]:
        r1, r5, r10, mrr10, ndcg10 = [], [], [], [], []
        for qi in q_pos:
            scores = sim[qi].copy()
            scores[qi] = -1e9
            order = np.argsort(-scores)[:10]
            qf = fams_te[qi]
            rels = np.array([1.0 if fams_te[j] == qf else 0.0 for j in order])
            tot_rel = fam_counts[qf] - 1
            r1.append(float(rels[:1].sum() > 0))
            r5.append(float(rels[:5].sum() / min(tot_rel, 5)))
            r10.append(float(rels[:10].sum() / min(tot_rel, 10)))
            hits = np.flatnonzero(rels)
            mrr10.append(float(1.0 / (hits[0] + 1)) if len(hits) else 0.0)
            dcg = float(np.sum(rels / np.log2(np.arange(2, 12))))
            ideal = np.ones(min(tot_rel, 10))
            idcg = float(np.sum(ideal / np.log2(np.arange(2, 2 + len(ideal)))))
            ndcg10.append(dcg / idcg if idcg > 0 else 0.0)
        retrieval_results[mname] = {
            "n_queries": int(len(q_pos)),
            "hit_at_1": round(float(np.mean(r1)), 4),
            "recall_at_5": round(float(np.mean(r5)), 4),
            "recall_at_10": round(float(np.mean(r10)), 4),
            "mrr_at_10": round(float(np.mean(mrr10)), 4),
            "ndcg_at_10": round(float(np.mean(ndcg10)), 4),
        }

    # --- Part B: Equal-budget diverse sample selection from train (1,000 docs) ---
    budgets = [25, 50, 100, 200, 400]
    X_ub_tr = csr_binary[tr_idx].astype(np.bool_)
    X_ub_tr_norm = normalize(csr_binary[tr_idx].astype(np.float32), norm="l2", axis=1)
    X_d_tr = doc_embs[tr_idx]
    vec_tr = TfidfVectorizer(max_features=20000, sublinear_tf=True)
    X_tf_tr = vec_tr.fit_transform([texts[i] for i in tr_idx])

    # Precompute pairwise cosine similarity matrices for 1,000x1,000 (tiny: 4 MB each!)
    S_dense_tr = X_d_tr @ X_d_tr.T
    S_tf_tr = (X_tf_tr @ X_tf_tr.T).toarray()
    S_uce_tr = (X_ub_tr_norm @ X_ub_tr_norm.T).toarray()

    rare_hist_mask = np.array([
        (concept_dict.get(c, {}).get("prevalence_gt_0p05") or 1.0) < 1e-4
        for c in range(csr_binary.shape[1])
    ], dtype=bool)
    fams_tr = [records[i]["source_family"] for i in tr_idx]
    y_tr_all = y_dom[tr_idx]
    y_te_all = y_dom[te_idx]

    def _greedy_max_coverage(mat_bool: sparse.csr_matrix, max_k: int) -> list[int]:
        """Lazy greedy set-cover maximizing distinct active UCE concepts."""
        row_sets = [set(mat_bool.getrow(i).indices.tolist()) for i in range(mat_bool.shape[0])]
        # Deterministic seed: doc with highest concept count.
        first = int(np.argmax([len(s) for s in row_sets]))
        chosen = [first]
        chosen_set = {first}
        covered = set(row_sets[first])
        while len(chosen) < max_k:
            best_i = -1
            best_gain = -1
            for i in range(len(row_sets)):
                if i in chosen_set:
                    continue
                gain = len(row_sets[i] - covered)
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
            chosen.append(best_i)
            chosen_set.add(best_i)
            covered.update(row_sets[best_i])
        return chosen

    def _kcenter_greedy(sim_mat: np.ndarray, max_k: int) -> list[int]:
        """Farthest-point / min-max-similarity greedy diversity selection."""
        n = sim_mat.shape[0]
        # Start from most central-dissimilar (lowest mean similarity) point deterministically.
        first = int(np.argmin(sim_mat.mean(axis=1)))
        chosen = [first]
        max_sim_to_chosen = sim_mat[:, first].copy()
        max_sim_to_chosen[first] = 1e9
        for _ in range(max_k - 1):
            nxt = int(np.argmin(max_sim_to_chosen))
            chosen.append(nxt)
            np.maximum(max_sim_to_chosen, sim_mat[:, nxt], out=max_sim_to_chosen)
            max_sim_to_chosen[nxt] = 1e9
        return chosen

    order_uce_cov = _greedy_max_coverage(X_ub_tr, max(budgets))
    order_uce_kctr = _kcenter_greedy(S_uce_tr, max(budgets))
    order_dense_kctr = _kcenter_greedy(S_dense_tr, max(budgets))
    order_tfidf_kctr = _kcenter_greedy(S_tf_tr, max(budgets))

    def _eval_subset(sel_local: list[int], budget: int) -> dict[str, Any]:
        sub = sel_local[:budget]
        fam_cov = len({fams_tr[i] for i in sub})
        mat_sub = X_ub_tr[sub]
        col_sum = np.asarray(mat_sub.sum(axis=0)).ravel()
        uniq_c = int((col_sum > 0).sum())
        rare_c = int((col_sum[rare_hist_mask] > 0).sum())
        # Mean pairwise dense redundancy (lower = more diverse in embedding space).
        sd = S_dense_tr[np.ix_(sub, sub)]
        redund = float((sd.sum() - np.trace(sd)) / max(budget * (budget - 1), 1))
        # Ensure columns cover all classes when evaluating LogReg macro-F1 (small B may miss a rare class).
        n_cls = int(y_dom.max()) + 1
        from sklearn.metrics import f1_score
        clf_d = LogisticRegression(C=4.0, max_iter=500, random_state=42)
        clf_d.fit(X_d_tr[sub], y_tr_all[sub])
        clf_u = LogisticRegression(C=2.0, max_iter=500, random_state=42)
        clf_u.fit(X_ub_tr[sub].astype(np.float32), y_tr_all[sub])
        pred_u = clf_u.predict(csr_binary[te_idx].astype(np.float32))
        f1_u = float(f1_score(y_te_all, pred_u, labels=list(range(n_cls)), average="macro", zero_division=0))
        f1_d_safe = float(f1_score(y_te_all, clf_d.predict(doc_embs[te_idx]), labels=list(range(n_cls)), average="macro", zero_division=0))
        return {
            "budget": budget,
            "unique_families": fam_cov,
            "unique_classes": len(set(y_tr_all[sub].tolist())),
            "unique_uce_concepts": uniq_c,
            "rare_hist_concepts": rare_c,
            "mean_pairwise_dense_sim": round(redund, 4),
            "test_macro_f1_dense_clf": round(f1_d_safe, 4),
            "test_macro_f1_uce_clf": round(f1_u, 4),
        }

    selection_curves: dict[str, list[dict[str, Any]]] = {}
    for mname, ord_list in [
        ("uce_max_coverage", order_uce_cov),
        ("uce_kcenter_diversity", order_uce_kctr),
        ("dense_gemma768_kcenter", order_dense_kctr),
        ("lexical_tfidf_kcenter", order_tfidf_kctr),
    ]:
        selection_curves[mname] = [_eval_subset(ord_list, b) for b in budgets]

    # Random baseline averaged over 5 seeds
    rand_runs = []
    for sd in range(5):
        p = np.random.default_rng(100 + sd).permutation(len(tr_idx)).tolist()
        rand_runs.append([_eval_subset(p, b) for b in budgets])
    rand_avg = []
    for bi, b in enumerate(budgets):
        keys = ["unique_families", "unique_classes", "unique_uce_concepts", "rare_hist_concepts",
                "mean_pairwise_dense_sim", "test_macro_f1_dense_clf", "test_macro_f1_uce_clf"]
        entry: dict[str, Any] = {"budget": b}
        for k in keys:
            vals = [rr[bi][k] for rr in rand_runs]
            entry[k] = round(float(np.mean(vals)), 4)
            entry[f"{k}_std"] = round(float(np.std(vals)), 4)
        rand_avg.append(entry)
    selection_curves["random_5seed_mean"] = rand_avg

    return {
        "evidence_retrieval_same_family_test": retrieval_results,
        "equal_budget_selection": {
            "budgets": budgets,
            "train_pool_size": int(len(tr_idx)),
            "total_train_families": int(len(set(fams_tr))),
            "curves": selection_curves,
        },
        "safety_policy": "No UCE label or diversity score alone certifies correctness, rights, safety, or provenance.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--local-data-dir", type=Path, required=True)
    parser.add_argument("--shard-index", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-micro-docs", type=int, default=32)
    parser.add_argument("--reuse-cached-encode", action="store_true", help="Reuse cached sidecar/CSR/embeddings from --local-data-dir")
    args = parser.parse_args()

    out_res = ROOT / "results"
    out_res.mkdir(parents=True, exist_ok=True)
    raw_sample = args.local_data_dir / "sample_2000_local.jsonl"
    records = [json.loads(line) for line in raw_sample.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [r["text"] for r in records]
    splits = np.array([r["split"] for r in records])
    print(f"Loaded {len(records)} local records | RSS={rss_mb():.1f} MB")

    sidecar_path = args.local_data_dir / "annotations_2000.sidecar.jsonl"
    if args.reuse_cached_encode and sidecar_path.exists():
        print("\n[1-2/7] Reusing cached 2,000-record encode & throughput_benchmark.json...")
        sys.path.insert(0, str(args.model_dir))
        from uce_gemma import load_concept_dict  # type: ignore
        cdict = load_concept_dict(str(args.model_dir), include_fidelity=True)
        model_pin = json.loads(sidecar_path.open("r", encoding="utf-8").readline())["model_pin"]
        annotations = [json.loads(l) for l in sidecar_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        csr_scores = sparse.load_npz(args.local_data_dir / "uce_scores_2000.npz")
        csr_binary = sparse.load_npz(args.local_data_dir / "uce_binary_2000.npz")
        doc_embs = np.load(args.local_data_dir / "gemma_embs_2000.npy")
        tp_micro = json.loads((out_res / "throughput_benchmark.json").read_text(encoding="utf-8"))
        # Load prevalences so rare_hist_mask works identically.
        prev_npz = np.load(args.model_dir / "prevalences.npz")
        prev_arr = prev_npz["prevalence_gt_0p05"]
        for cid, entry in cdict.items():
            entry["prevalence_gt_0p05"] = float(prev_arr[cid])
        # Build lightweight adapter/model shim for steps 6-7 only (steps 3-5 already saved).
        adapter = None
        model = None
        enc_s = tp_micro["full_2000_run"]["wall_seconds"]
        full_doc_s = tp_micro["full_2000_run"]["docs_per_sec"]
        full_tok_s = tp_micro["full_2000_run"]["input_tokens_per_sec"]
        peak_rss = tp_micro["full_2000_run"]["peak_rss_mb"]
        dom_cls = sorted({r["domain_label"] for r in records})
        y_dom = np.array([dom_cls.index(r["domain_label"]) for r in records], dtype=np.int64)
        cls_summary = json.loads((out_res / "classification_results.json").read_text(encoding="utf-8"))
        res_stratum = cls_summary["stratum_4way"]
        res_dom = cls_summary["domain_11way"]
        diag_all = json.loads((out_res / "diagnostic_results.json").read_text(encoding="utf-8"))
        diag_probes = diag_all["controlled_probes"]
        ret_sel = evaluate_retrieval_and_selection(
            records=records, texts=texts, splits=splits, y_dom=y_dom,
            csr_binary=csr_binary, csr_scores=csr_scores, doc_embs=doc_embs, concept_dict=cdict,
        )
        (out_res / "selection_retrieval_results.json").write_text(json.dumps(ret_sel, indent=2) + "\n", encoding="utf-8")
        # Step 7: BYOK index benchmark
        print("\n[7/7] Benchmarking incremental BYOK/BYOC corpus index prototype & scale sizing...")
        idx_db_path = args.local_data_dir / "byok_index_proto.sqlite"
        if idx_db_path.exists():
            idx_db_path.unlink()
        cidx = IncrementalCorpusIndex(idx_db_path)
        t_i0 = time.perf_counter()
        by_contrib: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for i, (r, ann) in enumerate(zip(records, annotations)):
            cid = f"researcher-{i % 40:03d}"
            dc = ann["document_concepts"]
            by_contrib[cid].append({
                "text": r["text"], "lineage_key": r["lineage_key"], "token_count": ann["token_count"],
                "concept_ids": dc["concept_ids"], "scores": dc["scores"],
            })
        ingest_tot = Counter()
        manifest_bytes = 0
        for cid, items in sorted(by_contrib.items()):
            vis = "public_cc_by" if (int(cid.split("-")[1]) % 2 == 0) else "acl_shared"
            m = build_export_manifest(
                contributor_id=cid, consent_epoch=1, reviewer_confirmed=True,
                model_repo=model_pin["repo_id"], model_revision=model_pin["revision"],
                labels_sha256=model_pin["labels_sha256"],
                access_rights={
                    "visibility": vis,
                    "license_tag": "CC-BY-4.0" if vis == "public_cc_by" else "consortium-acl",
                    "allowed_tenants": ["researcher-000", cid] if vis == "acl_shared" else [],
                    "allow_training": True, "allow_retrieval": True,
                },
                local_items=items,
            )
            manifest_bytes += len(json.dumps(m).encode("utf-8"))
            st = cidx.ingest_manifest(m)
            for k, v in st.items():
                ingest_tot[k] += v
        ingest_s = time.perf_counter() - t_i0
        top_cids = np.argsort(-np.asarray(csr_binary.sum(axis=0)).ravel())[:50].tolist()
        tq0 = time.perf_counter()
        for c in top_cids:
            _ = cidx.query_concepts([int(c)], requester_tenant="researcher-099", min_q_score=235, limit=25)
        query_ms = 1000.0 * (time.perf_counter() - tq0) / len(top_cids)
        rev_n = cidx.revoke_contributor("researcher-001")
        stats_after = cidx.summary_stats()
        db_bytes = idx_db_path.stat().st_size
        cidx.close()
        byok_bench = {
            "prototype_2000_docs_40_contributors": {
                "ingest_seconds": round(ingest_s, 3),
                "ingest_docs_per_sec": round(len(records) / max(ingest_s, 1e-9), 1),
                "ingest_counts": dict(ingest_tot),
                "total_export_manifest_bytes": manifest_bytes,
                "bytes_per_doc_manifest_json": round(manifest_bytes / len(records), 1),
                "sqlite_index_bytes": db_bytes,
                "bytes_per_doc_sqlite": round(db_bytes / len(records), 1),
                "mean_acl_query_latency_ms": round(query_ms, 2),
                "revoked_contributor_docs_test": rev_n,
                "stats_after_revocation": stats_after,
            },
            "scale_projections": [
                estimate_scale_footprint(1000, 10_000),
                estimate_scale_footprint(1000, 50_000),
                estimate_scale_footprint(2000, 50_000),
                estimate_scale_footprint(2000, 100_000),
            ],
        }
        (out_res / "byok_index_benchmark.json").write_text(json.dumps(byok_bench, indent=2) + "\n", encoding="utf-8")
        with (out_res / "method_comparison.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["task", "method", "coverage", "macro_f1_all", "macro_f1_covered", "macro_precision_all", "macro_recall_all", "ece_10bin", "brier", "nll"])
            for tname, tres in [("stratum_4way", res_stratum), ("domain_11way", res_dom)]:
                for mname, md in tres["methods"].items():
                    w.writerow([tname, mname, md["coverage"], md["macro_f1_all"], md["macro_f1_covered"],
                                md["macro_precision_all"], md["macro_recall_all"], md["ece_10bin"], md["brier"], md["nll"]])
        print("\n=== DONE (REUSED CACHED ENCODE) ===")
        print(f"Full 2,000 docs: {enc_s:.1f}s ({full_doc_s:.2f} doc/s, {full_tok_s:.1f} tok/s), Peak RSS={peak_rss:.1f} MB")
        print("Stratum 4-way Macro-F1: " + ", ".join(f"{k}={v['macro_f1_all']}" for k, v in res_stratum["methods"].items()))
        print("Domain 11-way Macro-F1: " + ", ".join(f"{k}={v['macro_f1_all']}" for k, v in res_dom["methods"].items()))
        print(f"Negation false activation rate: {diag_probes['negation_summary']['negated_false_activation_rate']}")
        print(f"Surface distractor trigger rate: {diag_probes['misleading_surface_summary']['distractor_trigger_rate']}")
        return 0

    # 1. Load pinned UCEGemma adapter on CPU
    t_load0 = time.perf_counter()
    adapter, model = UCEAnnotationAdapter.from_local_uce_gemma(
        args.model_dir,
        device="cpu",
        batch_size=args.batch_size,
        dtype_embedder="bfloat16",
        include_fidelity=True,
        include_prevalence=True,
    )
    load_s = time.perf_counter() - t_load0
    print(f"Loaded UCEGemma adapter in {load_s:.2f}s | RSS={rss_mb():.1f} MB")

    # 2. Throughput micro-benchmark (bf16 vs fp32 across batch sizes)
    print("\n[1/7] Running CPU throughput micro-benchmark...")
    tp_micro = benchmark_throughput(model, texts, max_micro_docs=args.max_micro_docs)
    tp_micro["model_load_seconds"] = round(load_s, 3)

    # 3. Full 2,000-record local annotation through UCEAnnotationAdapter (globally length-sorted!)
    print("\n[2/7] Encoding & annotating all 2,000 records locally via UCEAnnotationAdapter (length-sorted)...")
    t_enc0 = time.perf_counter()
    # Global length sort minimizes padding across all 2,000 docs; scatter back to original order!
    global_order = sorted(range(len(records)), key=lambda i: len(records[i]["text"]))
    annotations_by_idx: dict[int, dict[str, Any]] = {}
    doc_embs = np.empty((len(records), int(model.encoder.input_dim)), dtype=np.float32)
    peak_rss = rss_mb()
    # Larger macro-batch (128 length-adjacent docs) cuts padding waste while reporting progress often.
    chunk_step = 128
    # Adaptive micro-batch size inside each sorted macro-batch: shorter docs -> bs=16, longer -> bs=8
    for pos in range(0, len(global_order), chunk_step):
        idxs = global_order[pos:pos + chunk_step]
        batch = [records[i] for i in idxs]
        anns, embs = adapter.annotate_batch(batch, validate=True, return_doc_embeddings=True)
        assert embs is not None
        for k, orig_i in enumerate(idxs):
            annotations_by_idx[orig_i] = anns[k]
            doc_embs[orig_i] = embs[k]
        peak_rss = max(peak_rss, rss_mb())
        done = pos + len(idxs)
        elapsed = time.perf_counter() - t_enc0
        tok_done = sum(annotations_by_idx[j]["token_count"] for j in global_order[:done])
        print(f"  encoded {done:4d}/{len(records)} ({tok_done:7,d} tok) in {elapsed:6.1f}s ({tok_done/elapsed:6.1f} tok/s, {done/elapsed:4.2f} doc/s) | RSS={rss_mb():.0f}MB")

    annotations = [annotations_by_idx[i] for i in range(len(records))]
    rows_i, cols_j, vals_v = [], [], []
    act_rows, act_cols = [], []
    for ridx, ann in enumerate(annotations):
        dc = ann["document_concepts"]
        for cid, sc in zip(dc["concept_ids"], dc["scores"]):
            rows_i.append(ridx); cols_j.append(cid); vals_v.append(sc)
        for cid in dc["active_concept_ids"]:
            act_rows.append(ridx); act_cols.append(cid)

    enc_s = time.perf_counter() - t_enc0
    total_tokens = int(sum(a["token_count"] for a in annotations))
    total_chunks = int(sum(len(a["chunks"]) for a in annotations))
    multi_chunk_docs = int(sum(1 for a in annotations if len(a["chunks"]) > 1))
    n_feat = int(model.num_features)
    csr_scores = sparse.csr_matrix((np.array(vals_v, dtype=np.float32), (rows_i, cols_j)), shape=(len(records), n_feat))
    csr_binary = sparse.csr_matrix((np.ones(len(act_rows), dtype=np.bool_), (act_rows, act_cols)), shape=(len(records), n_feat))

    # Persist raw sidecar & matrices OUTSIDE Git.
    sidecar_path = args.local_data_dir / "annotations_2000.sidecar.jsonl"
    sidecar_sha = adapter.write_sidecar_jsonl(
        annotations, sidecar_path, source_paths=[raw_sample], allow_overwrite=True
    )
    sparse.save_npz(args.local_data_dir / "uce_scores_2000.npz", csr_scores)
    sparse.save_npz(args.local_data_dir / "uce_binary_2000.npz", csr_binary)
    np.save(args.local_data_dir / "gemma_embs_2000.npy", doc_embs)

    full_tok_s = total_tokens / max(enc_s, 1e-9)
    full_doc_s = len(records) / max(enc_s, 1e-9)
    tp_micro["full_2000_run"] = {
        "n_docs": len(records),
        "total_tokens": total_tokens,
        "total_chunks": total_chunks,
        "multi_chunk_docs": multi_chunk_docs,
        "mean_tokens_per_doc": round(total_tokens / len(records), 1),
        "wall_seconds": round(enc_s, 2),
        "docs_per_sec": round(full_doc_s, 2),
        "input_tokens_per_sec": round(full_tok_s, 1),
        "peak_rss_mb": round(peak_rss, 1),
        "vram_mib": 0,
        "sidecar_sha256": sidecar_sha,
        "sidecar_bytes": sidecar_path.stat().st_size,
        "usd_per_1m_input_tok_electricity_only": round((0.045 * 0.15 / 3600.0) * (1_000_000.0 / full_tok_s), 6),
        "usd_per_1m_input_tok_amortized_laptop": round(((0.045 * 0.15 + 1800.0 / 6000.0) / 3600.0) * (1_000_000.0 / full_tok_s), 4),
    }
    (out_res / "throughput_benchmark.json").write_text(json.dumps(tp_micro, indent=2) + "\n", encoding="utf-8")

    # 4. Evaluate classification tasks (4-way stratum, 11-way domain, binary verifier pass/fail)
    print("\n[3/7] Evaluating UCE-only vs Existing vs UCE+LogReg vs TF-IDF vs Dense...")
    cal_sha = sha256_text(",".join(r["record_id"] for r in records if r["split"] == "cal"))

    strata_cls = sorted({r["stratum"] for r in records})
    y_stratum = np.array([strata_cls.index(r["stratum"]) for r in records], dtype=np.int64)
    res_stratum = evaluate_classification_task(
        name="stratum_4way",
        y_all=y_stratum,
        classes=strata_cls,
        splits=splits,
        texts=texts,
        csr_binary=csr_binary,
        csr_scores=csr_scores,
        doc_embs=doc_embs,
        concept_dict=model.concept_dict,
        rule_map=STRATUM_KEYWORDS_EXISTING_RULE,
        uce_query_map=UCE_STRATUM_CONCEPT_QUERIES,
        cal_split_sha=cal_sha,
    )

    dom_cls = sorted({r["domain_label"] for r in records})
    y_dom = np.array([dom_cls.index(r["domain_label"]) for r in records], dtype=np.int64)
    res_dom = evaluate_classification_task(
        name="domain_11way",
        y_all=y_dom,
        classes=dom_cls,
        splits=splits,
        texts=texts,
        csr_binary=csr_binary,
        csr_scores=csr_scores,
        doc_embs=doc_embs,
        concept_dict=model.concept_dict,
        rule_map=DOMAIN_KEYWORDS_EXISTING_RULE,
        uce_query_map=UCE_DOMAIN_CONCEPT_QUERIES,
        cal_split_sha=cal_sha,
    )

    res_ver = evaluate_verifier_task(
        records=records,
        splits=splits,
        texts=texts,
        csr_binary=csr_binary,
        csr_scores=csr_scores,
        doc_embs=doc_embs,
    )

    cls_summary = {
        "schema": "distillfall.uce_classification_benchmark.v1",
        "cal_split_sha256": cal_sha,
        "stratum_4way": res_stratum,
        "domain_11way": res_dom,
        "verifier_correctness_binary": res_ver,
    }
    (out_res / "classification_results.json").write_text(json.dumps(cls_summary, indent=2) + "\n", encoding="utf-8")

    # 5. Adversarial diagnostics & real-corpus stress slices
    print("\n[4/7] Running adversarial probes and real-corpus stress slices...")
    probes = json.loads((ROOT / "manifests" / "diagnostic_probes.json").read_text(encoding="utf-8"))["probes"]
    diag_probes = run_diagnostic_probes(model, probes, adapter.threshold)
    stress_slices = evaluate_corpus_stress_slices(records, texts, csr_binary, model.concept_dict, y_dom, splits, dom_cls)
    (out_res / "diagnostic_results.json").write_text(
        json.dumps({"controlled_probes": diag_probes, "corpus_stress_slices": stress_slices}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 6. Per-shard sparse concept histograms, PMI co-occurrence & confound-controlled shard gain regression
    print("\n[5/7] Computing per-shard concept profiles & confound-controlled shard gain regression...")
    shard_profiles = {}
    sidecars = []
    base_idx_raw = load_shard_index_compat(args.shard_index)
    base_idx_sha = sha256_file(args.shard_index)
    for bucket in sorted({r["shard_bucket"] for r in records}):
        bidx = np.array([i for i, r in enumerate(records) if r["shard_bucket"] == bucket], dtype=np.int64)
        btoks = int(sum(annotations[i]["token_count"] for i in bidx))
        prof = compute_shard_concept_profile(
            csr_binary[bidx],
            concept_dict=model.concept_dict,
            top_n_hist=12,
            top_n_pmi=10,
            min_co_count=3,
            n_tokens_encoded=btoks,
        )
        shard_profiles[bucket] = prof
        sidecars.append(make_shard_sidecar(
            base_index_schema=base_idx_raw.get("schema", "unknown"),
            base_index_sha256=base_idx_sha,
            shard_id=f"local_bucket:{bucket}",
            coverage_status="observed_sample",
            model_repo=adapter.model_pin["repo_id"],
            model_revision=adapter.model_pin["revision"],
            labels_sha256=adapter.model_pin["labels_sha256"],
            profile=prof,
            controls_present=["token_count", "source_bucket"],
        ))
    # Also record an explicit unavailable_raw_text sidecar demonstrating backward compatibility
    sidecars.append(make_shard_sidecar(
        base_index_schema=base_idx_raw.get("schema", "unknown"),
        base_index_sha256=base_idx_sha,
        shard_id="aleph_shard_78_private",
        coverage_status="unavailable_raw_text",
        model_repo=adapter.model_pin["repo_id"],
        model_revision=adapter.model_pin["revision"],
        labels_sha256=adapter.model_pin["labels_sha256"],
    ))
    gain_analysis = analyze_shard_gain_confounded(base_idx_raw, seed=42)
    (out_res / "shard_profiles.json").write_text(
        json.dumps({"profiles_by_local_bucket": shard_profiles, "sample_sidecars": sidecars}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_res / "shard_gain_confounded.json").write_text(json.dumps(gain_analysis, indent=2) + "\n", encoding="utf-8")

    # 7. Equal-budget diverse selection & evidence retrieval
    print("\n[6/7] Running equal-budget evidence retrieval and diverse selection...")
    ret_sel = evaluate_retrieval_and_selection(
        records=records,
        texts=texts,
        splits=splits,
        y_dom=y_dom,
        csr_binary=csr_binary,
        csr_scores=csr_scores,
        doc_embs=doc_embs,
        concept_dict=model.concept_dict,
    )
    (out_res / "selection_retrieval_results.json").write_text(json.dumps(ret_sel, indent=2) + "\n", encoding="utf-8")

    # 8. Prototype incremental BYOK/BYOC corpus index smoke + scale sizing
    print("\n[7/7] Benchmarking incremental BYOK/BYOC corpus index prototype & scale sizing...")
    idx_db_path = args.local_data_dir / "byok_index_proto.sqlite"
    if idx_db_path.exists():
        idx_db_path.unlink()
    cidx = IncrementalCorpusIndex(idx_db_path)
    t_i0 = time.perf_counter()
    # Partition 2,000 docs across 40 synthetic contributors (50 docs each)
    by_contrib: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i, (r, ann) in enumerate(zip(records, annotations)):
        cid = f"researcher-{i % 40:03d}"
        dc = ann["document_concepts"]
        by_contrib[cid].append({
            "text": r["text"],
            "lineage_key": r["lineage_key"],
            "token_count": ann["token_count"],
            "concept_ids": dc["concept_ids"],
            "scores": dc["scores"],
        })
    ingest_tot = Counter()
    manifest_bytes = 0
    for cid, items in sorted(by_contrib.items()):
        vis = "public_cc_by" if (int(cid.split("-")[1]) % 2 == 0) else "acl_shared"
        m = build_export_manifest(
            contributor_id=cid,
            consent_epoch=1,
            reviewer_confirmed=True,
            model_repo=adapter.model_pin["repo_id"],
            model_revision=adapter.model_pin["revision"],
            labels_sha256=adapter.model_pin["labels_sha256"],
            access_rights={
                "visibility": vis,
                "license_tag": "CC-BY-4.0" if vis == "public_cc_by" else "consortium-acl",
                "allowed_tenants": ["researcher-000", cid] if vis == "acl_shared" else [],
                "allow_training": True,
                "allow_retrieval": True,
            },
            local_items=items,
        )
        manifest_bytes += len(json.dumps(m).encode("utf-8"))
        st = cidx.ingest_manifest(m)
        for k, v in st.items():
            ingest_tot[k] += v
    ingest_s = time.perf_counter() - t_i0
    # Query latency test (50 concept queries)
    top_cids = np.argsort(-np.asarray(csr_binary.sum(axis=0)).ravel())[:50].tolist()
    tq0 = time.perf_counter()
    for c in top_cids:
        _ = cidx.query_concepts([int(c)], requester_tenant="researcher-099", min_q_score=235, limit=25)
    query_ms = 1000.0 * (time.perf_counter() - tq0) / len(top_cids)
    # Revocation test
    rev_n = cidx.revoke_contributor("researcher-001")
    stats_after = cidx.summary_stats()
    db_bytes = idx_db_path.stat().st_size
    cidx.close()

    byok_bench = {
        "prototype_2000_docs_40_contributors": {
            "ingest_seconds": round(ingest_s, 3),
            "ingest_docs_per_sec": round(len(records) / max(ingest_s, 1e-9), 1),
            "ingest_counts": dict(ingest_tot),
            "total_export_manifest_bytes": manifest_bytes,
            "bytes_per_doc_manifest_json": round(manifest_bytes / len(records), 1),
            "sqlite_index_bytes": db_bytes,
            "bytes_per_doc_sqlite": round(db_bytes / len(records), 1),
            "mean_acl_query_latency_ms": round(query_ms, 2),
            "revoked_contributor_docs_test": rev_n,
            "stats_after_revocation": stats_after,
        },
        "scale_projections": [
            estimate_scale_footprint(1000, 10_000),
            estimate_scale_footprint(1000, 50_000),
            estimate_scale_footprint(2000, 50_000),
            estimate_scale_footprint(2000, 100_000),
        ],
    }
    (out_res / "byok_index_benchmark.json").write_text(json.dumps(byok_bench, indent=2) + "\n", encoding="utf-8")

    # Compact headline CSV for easy copy/paste
    with (out_res / "method_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task", "method", "coverage", "macro_f1_all", "macro_f1_covered", "macro_precision_all", "macro_recall_all", "ece_10bin", "brier", "nll"])
        for tname, tres in [("stratum_4way", res_stratum), ("domain_11way", res_dom)]:
            for mname, md in tres["methods"].items():
                w.writerow([tname, mname, md["coverage"], md["macro_f1_all"], md["macro_f1_covered"],
                            md["macro_precision_all"], md["macro_recall_all"], md["ece_10bin"], md["brier"], md["nll"]])

    print("\n=== DONE ===")
    print(f"Full 2,000 docs: {enc_s:.1f}s ({full_doc_s:.2f} doc/s, {full_tok_s:.1f} tok/s), Peak RSS={peak_rss:.1f} MB")
    print(f"Stratum 4-way Macro-F1: " + ", ".join(f"{k}={v['macro_f1_all']}" for k, v in res_stratum["methods"].items()))
    print(f"Domain 11-way Macro-F1: " + ", ".join(f"{k}={v['macro_f1_all']}" for k, v in res_dom["methods"].items()))
    print(f"Negation false activation rate: {diag_probes['negation_summary']['negated_false_activation_rate']}")
    print(f"Surface distractor trigger rate: {diag_probes['misleading_surface_summary']['distractor_trigger_rate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
