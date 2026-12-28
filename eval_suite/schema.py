"""Schema helpers, canonical SHA-256 sealing, and exact Clopper-Pearson CIs."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from . import ALL_PILLARS, RECEIPT_SCHEMA, REGISTRY_SCHEMA

REQUIRED_REGISTRY_FIELDS: tuple[str, ...] = (
    "benchmark_id",
    "display_name",
    "pillar",
    "pillar_group",
    "task_family",
    "novelty_kind",
    "immutable_source_pin",
    "license",
    "redistribution_allowed",
    "verifier",
    "uses_llm_judge",
    "primary_metric",
    "difficulty",
    "resource_requirements",
    "contamination_check",
    "train_dev_confirm_membership",
    "sealed_confirm_policy",
    "runnable_tiers",
    "known_ref_scores",
)

VALID_NOVELTY = frozenset({"external_known", "internal_novel"})
VALID_GROUPS = frozenset({"basic_competence", "specialized_pillar"})
VALID_TIERS = frozenset({"smoke", "dev", "confirm"})


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def _beta_cdf_reg(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b) via continued fraction (pure stdlib)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _beta_cdf_reg(1.0 - x, b, a)
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta) / a
    # Lentz continued fraction
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return min(1.0, max(0.0, front * h))


def _beta_ppf(q: float, a: float, b: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _beta_cdf_reg(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson_95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    k = max(0, min(n, int(k)))
    lo = 0.0 if k == 0 else _beta_ppf(0.025, float(k), float(n - k + 1))
    hi = 1.0 if k == n else _beta_ppf(0.975, float(k + 1), float(n - k))
    return [round(lo, 6), round(hi, 6)]


def binary_metric(k: int, n: int) -> dict[str, Any]:
    rate = round(k / n, 6) if n > 0 else 0.0
    return {"k": int(k), "n": int(n), "rate": rate, "cp95": clopper_pearson_95(k, n)}


def validate_registry(reg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if reg.get("schema") != REGISTRY_SCHEMA:
        errs.append(f"bad schema: {reg.get('schema')!r}")
    bms = reg.get("benchmarks")
    if not isinstance(bms, list) or not bms:
        return [*errs, "benchmarks must be a non-empty list"]
    seen: set[str] = set()
    pillars_seen: set[str] = set()
    for i, b in enumerate(bms):
        if not isinstance(b, dict):
            errs.append(f"entry {i} not a dict")
            continue
        bid = str(b.get("benchmark_id") or "")
        if not bid or bid in seen:
            errs.append(f"missing or duplicate benchmark_id: {bid!r}")
        seen.add(bid)
        for req in REQUIRED_REGISTRY_FIELDS:
            if req not in b:
                errs.append(f"{bid}: missing field {req}")
        p = b.get("pillar")
        if p not in ALL_PILLARS:
            errs.append(f"{bid}: invalid pillar {p!r}")
        else:
            pillars_seen.add(p)
        pg = b.get("pillar_group")
        if pg not in VALID_GROUPS:
            errs.append(f"{bid}: invalid pillar_group {pg!r}")
        if p == "G" and pg != "specialized_pillar":
            errs.append(f"{bid}: pillar G must be specialized_pillar")
        if p in ("A", "B", "C", "D", "E", "F") and pg != "basic_competence":
            errs.append(f"{bid}: pillar {p} must be basic_competence")
        if b.get("novelty_kind") not in VALID_NOVELTY:
            errs.append(f"{bid}: invalid novelty_kind {b.get('novelty_kind')!r}")
        pin = b.get("immutable_source_pin")
        if not isinstance(pin, dict) or not (pin.get("commit_or_revision") or pin.get("sha256")):
            errs.append(f"{bid}: immutable_source_pin must include commit_or_revision or sha256")
        if b.get("uses_llm_judge") is True:
            errs.append(f"{bid}: LLM judge forbidden where deterministic verifier exists")
        tiers = b.get("runnable_tiers")
        if not isinstance(tiers, list) or not all(t in VALID_TIERS for t in tiers):
            errs.append(f"{bid}: invalid runnable_tiers {tiers!r}")
        tdc = b.get("train_dev_confirm_membership")
        if not isinstance(tdc, dict) or not all(k in tdc for k in ("train", "dev", "confirm")):
            errs.append(f"{bid}: train_dev_confirm_membership must list train/dev/confirm")
        scp = b.get("sealed_confirm_policy")
        if not isinstance(scp, dict) or scp.get("open_allowed_in_suite") is not False:
            errs.append(f"{bid}: sealed_confirm_policy.open_allowed_in_suite must be False")
    missing_p = set(ALL_PILLARS) - pillars_seen
    if missing_p:
        errs.append(f"missing pillars: {sorted(missing_p)}")
    return errs


def seal_receipt(body: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical receipt schema and SHA-256 over all fields except receipt_sha256."""
    clean = {k: v for k, v in body.items() if k != "receipt_sha256"}
    clean["schema"] = RECEIPT_SCHEMA
    clean["receipt_sha256"] = sha256_canonical(clean)
    return clean


def validate_receipt(rec: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if rec.get("schema") != RECEIPT_SCHEMA:
        errs.append(f"bad receipt schema: {rec.get('schema')!r}")
    for k in (
        "model_id",
        "backend",
        "tier",
        "created_utc",
        "is_sealed_confirm",
        "overall",
        "by_pillar",
        "by_benchmark",
        "cost_usd",
        "receipt_sha256",
    ):
        if k not in rec:
            errs.append(f"missing receipt field: {k}")
    if rec.get("is_sealed_confirm") is not False:
        errs.append("is_sealed_confirm must be False in unsealed suite receipts")
    stored = rec.get("receipt_sha256")
    calc = sha256_canonical({k: v for k, v in rec.items() if k != "receipt_sha256"})
    if stored != calc:
        errs.append("receipt_sha256 mismatch")
    return errs
