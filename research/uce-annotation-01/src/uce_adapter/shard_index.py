"""Optional backward-compatible shard index sidecar & confound-controlled regression.

Preserves all legacy `datagoblin.pretraining.shard_gain_index.v2` and MyLittlePreTrain
manifest fields untouched. All correlations are observational hypotheses, never causal.
"""

from __future__ import annotations

import copy
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import sparse, stats

from .schema import (
    SHARD_SIDECAR_SCHEMA,
    sha256_file,
    validate_shard_sidecar,
)

DISCLAIMER = "observational_hypothesis_only_not_causal_attribution"


def compute_shard_concept_profile(
    binary_csr: sparse.csr_matrix,
    *,
    concept_dict: dict[int, dict[str, Any]] | None = None,
    top_n_hist: int = 20,
    top_n_pmi: int = 15,
    min_co_count: int = 3,
    n_tokens_encoded: int = 0,
) -> dict[str, Any]:
    """Compute sparse concept histogram, entropy, and PMI co-occurrence profile for one shard."""
    mat = binary_csr.tocsr().astype(np.int32)
    mat.sum_duplicates()
    mat.data[:] = 1  # enforce binary presence
    n_docs, _ = mat.shape
    if n_docs == 0:
        return {
            "n_docs_encoded": 0,
            "n_tokens_encoded": int(n_tokens_encoded),
            "unique_active_concepts": 0,
            "mean_active_per_doc": 0.0,
            "entropy_bits": 0.0,
            "effective_concepts": 0.0,
            "histogram_top_concepts": [],
            "top_cooccurrence_pmi": [],
        }

    doc_counts = np.asarray(mat.sum(axis=0)).ravel()
    nz = np.flatnonzero(doc_counts)
    total_act = float(doc_counts.sum())
    if total_act > 0:
        p = doc_counts[nz] / total_act
        entropy_bits = float(-np.sum(p * np.log2(p + 1e-30)))
    else:
        entropy_bits = 0.0

    top_idx = nz[np.argsort(-doc_counts[nz])[:top_n_hist]] if len(nz) else np.array([], dtype=np.int64)
    hist_top = []
    for cid in top_idx:
        entry: dict[str, Any] = {
            "concept_id": int(cid),
            "doc_count": int(doc_counts[cid]),
            "prevalence": round(float(doc_counts[cid] / n_docs), 5),
        }
        if concept_dict and int(cid) in concept_dict:
            entry["label"] = str(concept_dict[int(cid)].get("label", ""))
        hist_top.append(entry)

    # Restrict co-occurrence matrix to frequent concepts (>= min_co_count) for speed & precision.
    freq_cols = nz[doc_counts[nz] >= min_co_count]
    pmi_pairs: list[dict[str, Any]] = []
    if len(freq_cols) >= 2 and n_docs >= 2:
        # Cap at top 400 concepts per shard to keep memory O(400^2).
        if len(freq_cols) > 400:
            freq_cols = freq_cols[np.argsort(-doc_counts[freq_cols])[:400]]
        sub = mat[:, freq_cols].astype(np.float64)
        co = (sub.T @ sub).toarray()
        counts_f = doc_counts[freq_cols].astype(np.float64)
        k = len(freq_cols)
        candidates = []
        for i in range(k):
            for j in range(i + 1, k):
                cij = float(co[i, j])
                if cij < min_co_count:
                    continue
                pmi = math.log2((cij * n_docs) / (counts_f[i] * counts_f[j] + 1e-12) + 1e-12)
                candidates.append((pmi, cij, int(freq_cols[i]), int(freq_cols[j])))
        candidates.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
        for pmi, cij, ca, cb in candidates[:top_n_pmi]:
            rec: dict[str, Any] = {
                "concept_a": ca,
                "concept_b": cb,
                "co_count": int(cij),
                "pmi": round(float(pmi), 4),
            }
            if concept_dict:
                rec["label_a"] = str(concept_dict.get(ca, {}).get("label", ""))
                rec["label_b"] = str(concept_dict.get(cb, {}).get("label", ""))
            pmi_pairs.append(rec)

    return {
        "n_docs_encoded": int(n_docs),
        "n_tokens_encoded": int(n_tokens_encoded),
        "unique_active_concepts": int(len(nz)),
        "mean_active_per_doc": round(float(total_act / n_docs), 3),
        "entropy_bits": round(entropy_bits, 4),
        "effective_concepts": round(float(2.0 ** entropy_bits), 2),
        "histogram_top_concepts": hist_top,
        "top_cooccurrence_pmi": pmi_pairs,
    }


def make_shard_sidecar(
    *,
    base_index_schema: str,
    base_index_sha256: str,
    shard_id: str,
    coverage_status: str,
    model_repo: str,
    model_revision: str,
    labels_sha256: str,
    profile: dict[str, Any] | None = None,
    controls_present: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a schema-validated optional sidecar for one shard."""
    sc: dict[str, Any] = {
        "schema": SHARD_SIDECAR_SCHEMA,
        "base_index_schema": str(base_index_schema),
        "base_index_sha256": str(base_index_sha256),
        "shard_id": str(shard_id),
        "coverage_status": str(coverage_status),
        "model_repo": str(model_repo),
        "model_revision": str(model_revision),
        "labels_sha256": str(labels_sha256),
        "association_disclaimer": DISCLAIMER,
    }
    if controls_present:
        sc["controls_present"] = list(controls_present)
    if profile is not None:
        sc["n_docs_encoded"] = int(profile["n_docs_encoded"])
        sc["n_tokens_encoded"] = int(profile["n_tokens_encoded"])
        sc["entropy_bits"] = float(profile["entropy_bits"])
        sc["unique_active_concepts"] = int(profile["unique_active_concepts"])
        sc["mean_active_per_doc"] = float(profile["mean_active_per_doc"])
        sc["histogram_top_concepts"] = [
            {"concept_id": int(h["concept_id"]), "doc_count": int(h["doc_count"]), "prevalence": float(h["prevalence"])}
            for h in profile["histogram_top_concepts"]
        ]
        sc["top_cooccurrence_pmi"] = [
            {"concept_a": int(p["concept_a"]), "concept_b": int(p["concept_b"]), "co_count": int(p["co_count"]), "pmi": float(p["pmi"])}
            for p in profile["top_cooccurrence_pmi"]
        ]
    validate_shard_sidecar(sc)
    return sc


def load_shard_index_compat(
    base_index_path: Path,
    sidecar_path: Path | None = None,
) -> dict[str, Any]:
    """Load shard_gain_index.json untouched; optionally attach validated UCE sidecars."""
    base = json.loads(base_index_path.read_text(encoding="utf-8"))
    base_sha = sha256_file(base_index_path)
    out = copy.deepcopy(base)
    if sidecar_path is None or not sidecar_path.exists():
        # Strictly backward-compatible: returns exact original payload unchanged.
        return out

    sidecars_raw = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecars = sidecars_raw if isinstance(sidecars_raw, list) else sidecars_raw.get("sidecars", [])
    attached: dict[str, dict[str, Any]] = {}
    for sc in sidecars:
        validate_shard_sidecar(sc)
        if sc["base_index_sha256"] != base_sha:
            raise ValueError(f"sidecar base_index_sha256 mismatch for {sc['shard_id']}")
        attached[sc["shard_id"]] = sc
    # Non-destructive attachment under a single namespaced optional key.
    out["optional_uce_sidecars"] = attached
    return out


def _residualize(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """OLS residuals of y regressed on X (with intercept assumed in X)."""
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ coef


def _partial_corr(x: np.ndarray, y: np.ndarray, controls: np.ndarray, *, n_perm: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Frisch-Waugh-Lovell partial Pearson r + permutation p-value + bootstrap 95% CI."""
    rx = _residualize(x, controls)
    ry = _residualize(y, controls)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return {"partial_r": 0.0, "perm_p": 1.0, "ci_lo": 0.0, "ci_hi": 0.0, "rank_deficient": True}
    r_obs = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    # Freedman-Lane style residual permutation.
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(ry))
        r_p = float(np.corrcoef(rx, ry[perm])[0, 1])
        if abs(r_p) >= abs(r_obs):
            ge += 1
    perm_p = float((ge + 1) / (n_perm + 1))

    # Bootstrap CI over residual pairs.
    n = len(rx)
    boots = []
    for _ in range(1000):
        idx = rng.integers(0, n, size=n)
        if np.std(rx[idx]) < 1e-12 or np.std(ry[idx]) < 1e-12:
            continue
        boots.append(float(np.corrcoef(rx[idx], ry[idx])[0, 1]))
    ci_lo, ci_hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (0.0, 0.0)
    return {
        "partial_r": round(r_obs, 4),
        "perm_p": round(perm_p, 4),
        "ci_lo": round(ci_lo, 4),
        "ci_hi": round(ci_hi, 4),
        "rank_deficient": False,
    }


def analyze_shard_gain_confounded(shard_index_data: dict[str, Any], *, seed: int = 42) -> dict[str, Any]:
    """Cross-reference historical shard_gain_index.json with explicit confound controls.

    Controls for: shard order (linear + quadratic), token count (total_positions),
    worker class (GPU vs TPU), transition kind (direct vs leg1_excess), end_lr,
    and training stage/regime fixed effects. Reports collinearity / VIF warnings.
    """
    comps = shard_index_data.get("all_shard_compositions_s32_s104", {})
    rows: list[dict[str, Any]] = []

    for e in shard_index_data.get("all_direct_single_shard", []):
        sid = str(e["shard"])
        if sid not in comps:
            continue
        c = comps[sid]
        worker = str(e.get("worker", ""))
        wclass = "TPU" if "TPU" in worker.upper() else "GPU"
        rows.append({
            "shard": int(e["shard"]),
            "regime": str(e.get("regime", c.get("regime", ""))),
            "worker_class": wclass,
            "transition_kind": "direct_unmerged",
            "end_lr": float(e.get("end_lr") or 2.5e-4),
            "total_positions_M": float(c.get("total_positions", 0)) / 1e6,
            "gain_rt": float(e["gain_rt_mnats"]),
            "gain_tc": float(e["gain_tc_mnats"]),
            "gain_rttc": float(e["gain_rttc_mnats"]),
            "gain_overall": float(e.get("gain_overall_mnats", 0.0)),
            "sources_M": dict(c.get("sources_M", {})),
        })

    for e in shard_index_data.get("all_leg1_anchor_normalized", []):
        sid = str(e["shard"])
        if sid not in comps:
            continue
        c = comps[sid]
        rows.append({
            "shard": int(e["shard"]),
            "regime": str(e.get("regime", c.get("regime", ""))),
            "worker_class": str(e.get("worker_class", "GPU")),
            "transition_kind": "leg1_excess",
            "end_lr": float(e.get("end_lr") or 2.5e-4),
            "total_positions_M": float(c.get("total_positions", 0)) / 1e6,
            "gain_rt": float(e["excess_gain_rt_mnats"]),
            "gain_tc": float(e["excess_gain_tc_mnats"]),
            "gain_rttc": float(e["excess_gain_rttc_mnats"]),
            "gain_overall": float(e.get("excess_gain_overall_mnats", 0.0)),
            "sources_M": dict(c.get("sources_M", {})),
        })

    rows.sort(key=lambda r: (r["shard"], r["transition_kind"]))
    n = len(rows)
    if n < 10:
        raise ValueError(f"insufficient matched shard rows: {n}")

    y_rttc = np.array([r["gain_rttc"] for r in rows], dtype=np.float64)
    y_rt = np.array([r["gain_rt"] for r in rows], dtype=np.float64)
    y_tc = np.array([r["gain_tc"] for r in rows], dtype=np.float64)
    shard_arr = np.array([r["shard"] for r in rows], dtype=np.float64)
    shard_z = (shard_arr - shard_arr.mean()) / (shard_arr.std() + 1e-12)
    tok_arr = np.array([r["total_positions_M"] for r in rows], dtype=np.float64)
    tok_z = (tok_arr - tok_arr.mean()) / (tok_arr.std() + 1e-12)
    lr_arr = np.log10(np.maximum(np.array([r["end_lr"] for r in rows], dtype=np.float64), 1e-8))
    lr_z = (lr_arr - lr_arr.mean()) / (lr_arr.std() + 1e-12)
    is_tpu = np.array([1.0 if r["worker_class"] == "TPU" else 0.0 for r in rows], dtype=np.float64)
    is_leg1 = np.array([1.0 if r["transition_kind"] == "leg1_excess" else 0.0 for r in rows], dtype=np.float64)

    regimes = sorted({r["regime"] for r in rows})
    reg_dummies = [np.array([1.0 if r["regime"] == reg else 0.0 for r in rows], dtype=np.float64) for reg in regimes[1:]]

    # Design A: order + token_count + worker + transition + log_lr (NO regime FE).
    X_basic = np.column_stack([np.ones(n), shard_z, shard_z ** 2, tok_z, is_tpu, is_leg1, lr_z])
    # Design B: Design A + regime fixed effects (controls for training stage).
    X_full = np.column_stack([X_basic] + reg_dummies)

    # Check how much variance controls alone explain (R^2).
    def r2(X: np.ndarray, y: np.ndarray) -> float:
        res = _residualize(y, X)
        return float(1.0 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2))

    # Candidate sources (present in >= 3 rows).
    src_counts = Counter()
    for r in rows:
        for s, v in r["sources_M"].items():
            if v > 0:
                src_counts[s] += 1

    focus_sources = [
        "personal_sieve_prose", "personal_sieve_lean", "personal_sieve_code",
        "common_pile_pes2o", "finepdfs_edu", "intellect3_science",
        "open_swe_traces", "swe_smith", "swe_rebench",
        "goedel_pset", "open_math_reasoning", "open_r1_math",
        "numinamath_lean_trajs", "wikipedia_en", "fineweb_edu_100bt",
        "proof_pile_2_arxiv", "dec2026_chats_codex", "dec2026_chats_neon",
    ]
    sources_eval = [s for s in focus_sources if src_counts[s] >= 3]

    source_results = []
    for src in sources_eval:
        x = np.array([float(r["sources_M"].get(src, 0.0)) for r in rows], dtype=np.float64)
        unadj_r, unadj_p = stats.pearsonr(x, y_rttc)
        unadj_rho, _ = stats.spearmanr(x, y_rttc)
        basic_rttc = _partial_corr(x, y_rttc, X_basic, n_perm=1000, seed=seed)
        full_rttc = _partial_corr(x, y_rttc, X_full, n_perm=1000, seed=seed)
        full_rt = _partial_corr(x, y_rt, X_full, n_perm=1000, seed=seed)
        full_tc = _partial_corr(x, y_tc, X_full, n_perm=1000, seed=seed)
        # VIF-like collinearity diagnostic: R^2 of source regressed on full controls.
        r2_on_controls = r2(X_full, x)
        vif = float(1.0 / max(1.0 - r2_on_controls, 1e-6))
        source_results.append({
            "source": src,
            "n_nonzero": int(src_counts[src]),
            "mean_M_nonzero": round(float(x[x > 0].mean()), 3),
            "unadj_pearson_r_rttc": round(float(unadj_r), 4),
            "unadj_pearson_p_rttc": round(float(unadj_p), 4),
            "unadj_spearman_rho_rttc": round(float(unadj_rho), 4),
            "ctrl_basic_partial_r_rttc": basic_rttc,
            "ctrl_full_partial_r_rttc": full_rttc,
            "ctrl_full_partial_r_rt": full_rt,
            "ctrl_full_partial_r_tc": full_tc,
            "r2_explained_by_controls": round(r2_on_controls, 4),
            "vif_vs_controls": round(vif, 2),
        })

    # Constant-LR subset (end_lr >= 2.4e-4, shard 54..91) matching paper Section 5.
    clr_idx = [i for i, r in enumerate(rows) if 54 <= r["shard"] <= 91 and r["end_lr"] >= 2.4e-4]
    clr_summary = []
    if len(clr_idx) >= 12:
        Xc = X_basic[clr_idx][:, [0, 1, 3, 4, 5]]  # drop shard^2 & lr (constant)
        yc = y_rttc[clr_idx]
        for src in sources_eval:
            xc = np.array([float(rows[i]["sources_M"].get(src, 0.0)) for i in clr_idx], dtype=np.float64)
            if (xc > 0).sum() < 3 or np.std(xc) < 1e-12:
                continue
            r0, _ = stats.pearsonr(xc, yc)
            pc = _partial_corr(xc, yc, Xc, n_perm=1000, seed=seed)
            clr_summary.append({
                "source": src,
                "n_nonzero": int((xc > 0).sum()),
                "unadj_r_rttc": round(float(r0), 4),
                "ctrl_partial_r_rttc": pc,
            })

    return {
        "disclaimer": DISCLAIMER,
        "n_matched_observations": n,
        "n_direct_unmerged": int(sum(1 for r in rows if r["transition_kind"] == "direct_unmerged")),
        "n_leg1_excess": int(sum(1 for r in rows if r["transition_kind"] == "leg1_excess")),
        "regimes": regimes,
        "regime_counts": dict(Counter(r["regime"] for r in rows)),
        "controls_r2_rttc": {
            "basic_order_tok_worker_kind_lr": round(r2(X_basic, y_rttc), 4),
            "full_with_regime_fe": round(r2(X_full, y_rttc), 4),
            "full_with_regime_fe_rt": round(r2(X_full, y_rt), 4),
            "full_with_regime_fe_tc": round(r2(X_full, y_tc), 4),
        },
        "source_results_all": source_results,
        "constant_lr_s54_s91": {
            "n": len(clr_idx),
            "results": clr_summary,
        },
        "raw_text_availability_note": (
            "Raw document texts for private/offloaded AlephFunk/aleph-next-6b-v1 shards "
            "32..103 are not publicly accessible (HTTP 401 unauthenticated); no UCE histograms "
            "were fabricated for unseen shards. Historical nat gains are cross-referenced "
            "strictly at source-mix level with observational confound controls."
        ),
    }
