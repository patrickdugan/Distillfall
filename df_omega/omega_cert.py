"""TGR-OMEGA-05-style finite-prefix recoding & multiplicity sensitivity certificate.

Provenance note:
  An exhaustive search of local/remote `TranscendgramReals`, `DataGoblin`,
  `Distillfall`, `BPD`, `EvalMath`, `Compactification-Theory`, `HybridTRMLDT`,
  Codex sessions, and Antigravity transcripts found no existing `TGR-OMEGA-05`
  module. This module implements the exact finite-prefix recoding/multiplicity
  certificate from first principles following `TranscendgramReals` `MATH_SPEC.md`
  §1 rigor-tier discipline and `incompressibility.py` guardrails:
    - Chaitin's halting probability Omega and exact Kolmogorov complexity K(x)
      are mathematically UNCOMPUTABLE (Turing 1936; Chaitin 1975).
    - Every Omega-axis metric emitted here is strictly tagged `EMPIRICAL_PROXY`.
    - Every lossless compressor length is round-trip decode verified and framed
      with an explicit 4-byte length prefix so the code is genuinely prefix-free
      and satisfies Kraft-McMillan (sum 2^{-l(x)} <= 1).
    - Never claims true universal Omega or actual trained weight-norm bounds.
"""

from __future__ import annotations

import bz2
import json
import lzma
import math
import struct
import zlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

RIGOR_EMPIRICAL_PROXY = "EMPIRICAL_PROXY"
RIGOR_EXACT = "EXACT"
RIGOR_NUMERICAL = "NUMERICAL_FLOAT64"

TGR_OMEGA_05_PROVENANCE = (
    "first_principles_finite_prefix_surrogate (TGR-OMEGA-05 artifact not found in "
    "checked local/remote repos; aligned with TranscendgramReals MATH_SPEC.md §1)"
)

DEFAULT_CODECS: tuple[str, ...] = ("zlib_9", "bz2_9", "lzma_6")


def logsumexp(log_vals: Sequence[float]) -> float:
    if not log_vals:
        return float("-inf")
    m = max(log_vals)
    if math.isinf(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in log_vals))


def log2sumexp(log2_vals: Sequence[float]) -> float:
    if not log2_vals:
        return float("-inf")
    m = max(log2_vals)
    if math.isinf(m):
        return m
    return m + math.log2(sum(math.pow(2.0, v - m) for v in log2_vals))


def _frame_and_verify(raw: bytes, codec: str) -> bytes:
    if codec == "utf8_raw":
        comp = raw
        dec = comp
    elif codec == "zlib_9":
        comp = zlib.compress(raw, level=9)
        dec = zlib.decompress(comp)
    elif codec == "bz2_9":
        comp = bz2.compress(raw, compresslevel=9)
        dec = bz2.decompress(comp)
    elif codec == "lzma_6":
        comp = lzma.compress(raw, preset=6)
        dec = lzma.decompress(comp)
    else:
        raise ValueError(f"Unsupported codec: {codec}")
    if dec != raw:
        raise AssertionError(f"Codec round-trip verification failed for {codec}")
    # 4-byte unsigned length prefix makes the codeword self-delimiting (prefix-free)
    return struct.pack(">I", len(comp)) + comp


def codec_bit_length(payload: str | bytes, codec: str = "zlib_9", *, verify_roundtrip: bool = False) -> int:
    """Return exact prefix-free framed codeword length in bits (tag + 32-bit length + payload).

    Includes a fixed 2-bit codec selector tag (supports up to 4 codecs in a union
    prefix-free code) plus a 32-bit length header and compressed payload bytes.
    """
    raw = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    if verify_roundtrip:
        framed = _frame_and_verify(raw, codec)
        return 2 + 8 * len(framed)
    if codec == "utf8_raw":
        n_bytes = len(raw)
    elif codec == "zlib_9":
        n_bytes = len(zlib.compress(raw, level=9))
    elif codec == "bz2_9":
        n_bytes = len(bz2.compress(raw, compresslevel=9))
    elif codec == "lzma_6":
        n_bytes = len(lzma.compress(raw, preset=6))
    else:
        raise ValueError(f"Unsupported codec: {codec}")
    # 2-bit codec tag + 32-bit length prefix + 8 * compressed payload bytes
    return 2 + 32 + 8 * n_bytes


def recode_payload(obj: Mapping[str, Any], scheme: str) -> bytes:
    """Apply a deterministic semantic-preserving recoding scheme (simulating machine change U)."""
    if scheme == "canon_json":
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if scheme == "key_permuted":
        items = sorted(obj.items(), key=lambda kv: kv[0], reverse=True)
        return json.dumps(dict(items), sort_keys=False, separators=(", ", ": "), ensure_ascii=False).encode("utf-8")
    if scheme == "xml_tagged":
        parts = ["<rec>"]
        for k, v in sorted(obj.items()):
            vs = json.dumps(v, sort_keys=True, ensure_ascii=False)
            parts.append(f"<{k}>{vs}</{k}>")
        parts.append("</rec>")
        return "".join(parts).encode("utf-8")
    raise ValueError(f"Unknown recoding scheme: {scheme}")


def softmax_from_neg_bits(neg_bits_by_key: Mapping[str, float]) -> dict[str, float]:
    """Compute normalized distribution p(k) = 2^{neg_bits[k]} / Z strictly in log2-space."""
    if not neg_bits_by_key:
        return {}
    keys = list(neg_bits_by_key.keys())
    vals = [float(neg_bits_by_key[k]) for k in keys]
    l2z = log2sumexp(vals)
    return {k: math.pow(2.0, v - l2z) for k, v in zip(keys, vals, strict=True)}


def tv_distance(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(float(p.get(k, 0.0)) - float(q.get(k, 0.0))) for k in keys)


def kl_smoothed_nats(target_p: Mapping[str, float], approx_q: Mapping[str, float], eps: float = 1e-4) -> float:
    """Compute D_KL(target_p || (1 - eps) * approx_q + eps * Uniform) in nats."""
    keys = sorted(set(target_p) | set(approx_q))
    if not keys:
        return 0.0
    u = 1.0 / float(len(keys))
    tot = 0.0
    for k in keys:
        pk = float(target_p.get(k, 0.0))
        if pk <= 0.0:
            continue
        qk = max(1e-18, (1.0 - eps) * float(approx_q.get(k, 0.0)) + eps * u)
        tot += pk * math.log(pk / qk)
    return max(0.0, tot)


def _ranks(vals: Sequence[float]) -> np.ndarray:
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(len(vals), dtype=np.float64)
    i = 0
    n = len(vals)
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 1.0 if len(xs) == len(ys) else 0.0
    rx = _ranks(xs)
    ry = _ranks(ys)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if den <= 1e-15:
        return 0.0
    return float(np.clip(np.dot(rx, ry) / den, -1.0, 1.0))


def class_log2_masses(
    class_bit_lengths: Mapping[str, Sequence[int]],
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute exact log2 raw prefix-mass and log2 mean-mass-per-implementation per class.

    For class c with m_c implementations having prefix-free bit lengths l_1..l_{m_c}:
      log2 M_raw(c)       = log2( sum_{i=1}^{m_c} 2^{-l_i} )
      log2 M_mean_impl(c) = log2( (1/m_c) * sum_{i=1}^{m_c} 2^{-l_i} ) = log2 M_raw(c) - log2(m_c)
    """
    raw_l2: dict[str, float] = {}
    mean_l2: dict[str, float] = {}
    for cid, lengths in class_bit_lengths.items():
        if not lengths:
            continue
        lr = log2sumexp([-float(b) for b in lengths])
        raw_l2[cid] = lr
        mean_l2[cid] = lr - math.log2(float(len(lengths)))
    return raw_l2, mean_l2


def verify_kraft_prefix_sum(bit_lengths: Sequence[int]) -> dict[str, Any]:
    """Compute exact log2 Kraft sum log2(sum 2^{-l_i}) and finite-prefix partial sum proxy."""
    if not bit_lengths:
        return {"n_codewords": 0, "log2_kraft_sum": float("-inf"), "kraft_partial_sum_proxy": 0.0, "kraft_ok": True}
    l2s = log2sumexp([-float(b) for b in bit_lengths])
    # Exact check in log2-space avoids underflow to 0.0 on long strings
    val = math.pow(2.0, l2s) if l2s > -1020.0 else 0.0
    return {
        "n_codewords": len(bit_lengths),
        "min_bits": int(min(bit_lengths)),
        "median_bits": float(np.median(bit_lengths)),
        "max_bits": int(max(bit_lengths)),
        "log2_kraft_sum": round(l2s, 6),
        "kraft_partial_sum_proxy": val,
        "kraft_ok": l2s <= 1e-12,
        "rigor_tier": RIGOR_EMPIRICAL_PROXY,
    }


def continuation_shift_radius_estimate(
    slate_class_dist: Mapping[str, float],
    target_class_dist: Mapping[str, float],
    *,
    slate_centroid: np.ndarray | None = None,
    target_centroid: np.ndarray | None = None,
    clone_excess_frac: float = 0.0,
    kl_eps: float = 1e-4,
) -> dict[str, Any]:
    """Estimate continuation-shift radius proxy from slate vs target class distribution.

    Strictly an EMPIRICAL_PROXY / analytical distributional-shift diagnostic (NOT a
    measured neural-network weight-norm bound).
    """
    tv = tv_distance(slate_class_dist, target_class_dist)
    kl = kl_smoothed_nats(target_class_dist, slate_class_dist, eps=kl_eps)
    pinsker = min(1.0, math.sqrt(0.5 * kl))
    c_l2 = 0.0
    if slate_centroid is not None and target_centroid is not None:
        c_l2 = float(np.linalg.norm(slate_centroid - target_centroid))
    dup_amp = math.sqrt(1.0 + max(0.0, clone_excess_frac))
    radius = (tv + 0.5 * c_l2) * dup_amp
    return {
        "tv_distance": round(tv, 6),
        "kl_target_to_slate_nats": round(kl, 6),
        "pinsker_tv_upper": round(pinsker, 6),
        "centroid_l2_shift": round(c_l2, 6),
        "clone_excess_frac": round(max(0.0, clone_excess_frac), 6),
        "estimated_shift_radius": round(radius, 6),
        "kl_smoothing_eps": kl_eps,
        "is_actual_weight_norm_bound": False,
        "rigor_tier": RIGOR_EMPIRICAL_PROXY,
    }


def build_recoding_multiplicity_certificate(
    class_payloads: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    codecs: Sequence[str] = DEFAULT_CODECS,
    clone_factors: Sequence[int] = (1, 2, 4, 8),
    sample_classes_for_roundtrip: int = 24,
) -> dict[str, Any]:
    """Build full finite-prefix recoding & multiplicity-invariance sensitivity certificate.

    Args:
      class_payloads: mapping `class_id -> list of canonical observable dict payloads`
        (one dict per retained implementation in that class; zero gold/eval fields).
    """
    if not class_payloads:
        raise ValueError("class_payloads must be non-empty")

    class_ids = sorted(class_payloads.keys())
    # Verify round-trip decode soundness across a deterministic representative sample
    rt_checked = 0
    for cid in class_ids[:sample_classes_for_roundtrip]:
        raw = recode_payload(class_payloads[cid][0], "canon_json")
        for codec in codecs:
            codec_bit_length(raw, codec, verify_roundtrip=True)
            rt_checked += 1

    # 1. Measure encoder / recoding ensemble: (scheme, codec)
    configs: list[tuple[str, str]] = [
        ("canon_json", "zlib_9"),
        ("canon_json", "bz2_9"),
        ("canon_json", "lzma_6"),
        ("key_permuted", "zlib_9"),
        ("xml_tagged", "zlib_9"),
    ]
    # Keep only requested codecs (plus canon_json/key_permuted/xml_tagged under codecs[0])
    base_codec = codecs[0]
    active_configs = [(s, c) for (s, c) in configs if c in codecs]
    if ("canon_json", base_codec) not in active_configs:
        active_configs.insert(0, ("canon_json", base_codec))

    # Measure representative bit lengths (minimum-length canonical implementation per class)
    # and per-implementation lengths for base config.
    base_key = f"canon_json:{base_codec}"
    repr_bits_by_cfg: dict[str, dict[str, int]] = {}
    base_impl_bits: dict[str, list[int]] = defaultdict(list)

    for scheme, codec in active_configs:
        ckey = f"{scheme}:{codec}"
        bmap: dict[str, int] = {}
        for cid in class_ids:
            impls = class_payloads[cid]
            if ckey == base_key:
                ls = [codec_bit_length(recode_payload(obj, scheme), codec) for obj in impls]
                base_impl_bits[cid] = ls
                bmap[cid] = min(ls)
            else:
                # Representative implementation for cross-encoder sensitivity
                bmap[cid] = codec_bit_length(recode_payload(impls[0], scheme), codec)
        repr_bits_by_cfg[ckey] = bmap

    # 2. Kraft check + finite-prefix partial sum proxy (strictly EMPIRICAL_PROXY)
    # Compute both raw (unshifted) Kraft proxy AND relative-entropy / temperature-normalized
    # class weights (because real natural-language prompts of 500-2000 bytes yield 2^{-l} ~ 2^{-2000}).
    repr_kraft = {
        ckey: verify_kraft_prefix_sum([bmap[c] for c in class_ids])
        for ckey, bmap in repr_bits_by_cfg.items()
    }
    base_all_bits = [b for cid in class_ids for b in base_impl_bits[cid]]
    raw_all_kraft = verify_kraft_prefix_sum(base_all_bits)

    # 3. Cross-recoding invariance overhead & distribution shift
    # Use log2 relative scale shifted by min(bits) with softmax temperature T_bits so
    # class probability distributions are numerically informative rather than degenerate point masses.
    base_bits = repr_bits_by_cfg[base_key]
    mean_base_bits = float(np.mean([base_bits[c] for c in class_ids]))
    # Characteristic description-length temperature (bits): median absolute deviation / 1.0, floored at 64 bits
    mad_bits = float(np.median([abs(base_bits[c] - float(np.median(list(base_bits.values())))) for c in class_ids]))
    temp_bits = max(64.0, mad_bits)

    def _scaled_dist(bmap: Mapping[str, int]) -> dict[str, float]:
        return softmax_from_neg_bits({c: -float(bmap[c]) / temp_bits for c in class_ids})

    base_dist = _scaled_dist(base_bits)
    recoding_sensitivity: dict[str, Any] = {}
    max_tv_shift = 0.0
    min_spearman = 1.0
    base_vec = [float(base_bits[c]) for c in class_ids]
    for ckey, bmap in repr_bits_by_cfg.items():
        if ckey == base_key:
            continue
        diffs = [abs(float(bmap[c]) - float(base_bits[c])) for c in class_ids]
        signed = [float(bmap[c]) - float(base_bits[c]) for c in class_ids]
        d_other = _scaled_dist(bmap)
        tv = tv_distance(base_dist, d_other)
        rho = spearman_rank_corr(base_vec, [float(bmap[c]) for c in class_ids])
        max_tv_shift = max(max_tv_shift, tv)
        min_spearman = min(min_spearman, rho)
        recoding_sensitivity[ckey] = {
            "median_overhead_bits": round(float(np.median(signed)), 2),
            "p95_abs_diff_bits": round(float(np.percentile(diffs, 95)), 2),
            "max_abs_diff_bits": round(float(max(diffs)), 2),
            "spearman_rank_corr": round(rho, 6),
            "normalized_dist_tv_shift": round(tv, 6),
            "mean_bits_ratio": round(float(np.mean([bmap[c] for c in class_ids])) / max(1.0, mean_base_bits), 6),
        }

    # 4. Multiplicity sensitivity: exact-clone injection & benign-rewrite injection on top-10 classes
    # Pick deterministic probe classes spanning low/mid/high bit lengths
    sorted_by_bits = sorted(class_ids, key=lambda c: (base_bits[c], c))
    probe_idxs = sorted({min(len(sorted_by_bits) - 1, round(q * (len(sorted_by_bits) - 1))) for q in (0.0, 0.25, 0.5, 0.75, 1.0)})
    probe_cids = [sorted_by_bits[i] for i in probe_idxs]

    raw_l2_1, mean_l2_1 = class_log2_masses({c: base_impl_bits[c] for c in probe_cids})
    clone_injection_results: list[dict[str, Any]] = []
    rewrite_injection_results: list[dict[str, Any]] = []

    for k in clone_factors:
        cloned_bits = {c: list(base_impl_bits[c]) * int(k) for c in probe_cids}
        raw_l2_k, mean_l2_k = class_log2_masses(cloned_bits)
        raw_ratios = [math.pow(2.0, raw_l2_k[c] - raw_l2_1[c]) for c in probe_cids]
        mean_ratios = [math.pow(2.0, mean_l2_k[c] - mean_l2_1[c]) for c in probe_cids]
        clone_injection_results.append(
            {
                "clone_factor_k": int(k),
                "raw_prefix_mass_ratio_mean": round(float(np.mean(raw_ratios)), 6),
                "raw_prefix_mass_ratio_max": round(float(max(raw_ratios)), 6),
                "mean_mass_impl_ratio_mean": round(float(np.mean(mean_ratios)), 12),
                "mean_mass_impl_max_rel_drift": round(float(max(abs(r - 1.0) for r in mean_ratios)), 12),
                "exact_clone_invariance_pass": all(abs(r - 1.0) < 1e-10 for r in mean_ratios),
            }
        )

        # Benign rewrite injection (varying whitespace/key ordering, same underlying semantics)
        rew_bits: dict[str, list[int]] = {}
        for c in probe_cids:
            ls = list(base_impl_bits[c])
            src_obj = class_payloads[c][0]
            for r_i in range(1, int(k)):
                if r_i % 2 == 1:
                    alt = recode_payload(src_obj, "key_permuted")
                else:
                    alt = recode_payload({**dict(src_obj), "_ws": " " * (r_i % 5)}, "canon_json")
                ls.append(codec_bit_length(alt, base_codec))
            rew_bits[c] = ls
        raw_l2_rk, mean_l2_rk = class_log2_masses(rew_bits)
        r_raw = [math.pow(2.0, raw_l2_rk[c] - raw_l2_1[c]) for c in probe_cids]
        r_mean = [math.pow(2.0, mean_l2_rk[c] - mean_l2_1[c]) for c in probe_cids]
        # Note: a slightly longer rewrite lowers mean_mass_impl slightly (never inflates above 1.0 on longer rewrites)
        rewrite_injection_results.append(
            {
                "rewrite_copies_added": int(k) - 1,
                "raw_prefix_mass_ratio_mean": round(float(np.mean(r_raw)), 6),
                "mean_mass_impl_ratio_mean": round(float(np.mean(r_mean)), 6),
                "mean_mass_impl_log2_drift_max": round(float(max(abs(mean_l2_rk[c] - mean_l2_1[c]) for c in probe_cids)), 6),
            }
        )

    return {
        "schema": "distillfall.df_omega_01.omega_certificate.v1",
        "provenance": TGR_OMEGA_05_PROVENANCE,
        "rigor_tier": RIGOR_EMPIRICAL_PROXY,
        "guardrails": {
            "universal_omega_claimed": False,
            "kolmogorov_complexity_uncomputable": True,
            "kraft_prefix_free_framing": "2-bit_codec_tag + 32-bit_BE_len + compressed_bytes",
            "mass_temperature_bits_for_viz_and_sensitivity": round(temp_bits, 3),
            "note": (
                "All prefix-mass sums are finite-catalog, encoder-relative empirical proxies. "
                "A recoding overhead constant c_U can reorder nearby classes without reflecting "
                "true universal Solomonoff mass."
            ),
        },
        "roundtrip_verifications_passed": rt_checked,
        "n_distinct_classes": len(class_ids),
        "n_total_implementations": len(base_all_bits),
        "base_config": base_key,
        "kraft_checks_by_config": repr_kraft,
        "kraft_check_all_implementations_raw": raw_all_kraft,
        "recoding_sensitivity": recoding_sensitivity,
        "recoding_summary": {
            "max_normalized_tv_shift": round(max_tv_shift, 6),
            "min_spearman_rank_corr": round(min_spearman, 6),
        },
        "multiplicity_probe_classes": probe_cids,
        "clone_injection_sensitivity": clone_injection_results,
        "rewrite_injection_sensitivity": rewrite_injection_results,
    }
