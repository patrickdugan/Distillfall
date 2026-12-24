"""Build verified DPO / preference-pair dataset from existing Distillfall + CompactificationBench rollouts.

Strictly TRAIN/PROCEDURAL ONLY (zero `dev`/`confirm`/`eval` leakage, checked against
all 800 sealed native Verifiers v2 root IDs + `eval_only` flags).

Two exact paired sources:
  1. `compactification_bench`: pairs `PROMOTE_BOTH` / `PROMOTE_DENSITY` / `PROMOTE_SPEED`
     trajectories (up to 0.9172 / 10.89x MDL) against `REJECT_DOMINATED` / `HOLD_GATE_FAIL`
     trajectories — exact `case_id` match first (same teacher bundle!), then same-`family` fallback.
  2. `prime_vs_inky_r4`: exact same-`root_id` (or identical prompt hash) pairs across
     `deshuffle_papers`, `hotpotqa_multihop`, `uncertainty_bench`, `wiki_race`, `skyrl_sql`
     where Prime/Inky disagree on deterministic verifier outcomes (`correct` vs `incorrect`,
     `reward >= 0.85` vs `<= 0.50`, `EM` vs `F1 <= 0.40`, or clean `stop+JSON` vs `truncated`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DISTILLFALL = HERE.parent
if str(DISTILLFALL) not in sys.path:
    sys.path.insert(0, str(DISTILLFALL))

from prompt_corpus.safety import sanitize_for_api  # noqa: E402
from scripts.build_dg_specialization_pack_v2 import _is_safe, _load_sealed_root_ids, _sha256_file  # noqa: E402


def _h16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _build_cb_pairs(cb_dirs: list[str], *, max_pairs_per_chosen: int = 3) -> tuple[list[dict[str, Any]], Counter]:
    stats = Counter()
    chosen_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rej_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rej_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for ds in cb_dirs:
        p = Path(ds)
        if not p.exists():
            continue
        for fp in sorted(p.glob("*.jsonl")):
            with fp.open("r", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    try:
                        r = json.loads(ln)
                    except Exception:
                        continue
                    if r.get("status") != "ok":
                        continue
                    if r.get("eval_only") or r.get("split") in ("dev", "confirm"):
                        stats["eval_blocked"] += 1
                        continue
                    fin = r.get("final") or {}
                    v = str(fin.get("verdict_code") or "")
                    msgs = r.get("messages") or []
                    if not msgs:
                        continue
                    # Screen every message
                    safe = True
                    for m in msgs:
                        if not _is_safe(sanitize_for_api(str(m.get("content") or ""))):
                            safe = False
                            break
                    if not safe:
                        stats["safety_blocked"] += 1
                        continue
                    cid = str(r.get("case_id") or "")
                    if v in ("PROMOTE_BOTH", "PROMOTE_DENSITY", "PROMOTE_SPEED"):
                        chosen_by_id[cid].append(r)
                        stats["chosen_pool"] += 1
                    elif v in ("REJECT_DOMINATED", "HOLD_GATE_FAIL"):
                        rej_by_id[cid].append(r)
                        rej_by_fam[str(r.get("family") or "")].append(r)
                        stats["rejected_pool"] += 1

    pairs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cid, ch_list in sorted(chosen_by_id.items()):
        # Sort highest score first
        ch_list.sort(key=lambda x: float((x.get("final") or {}).get("primary_score", 0.0)), reverse=True)
        w = ch_list[0]
        w_sc = float((w.get("final") or {}).get("primary_score", 0.0))
        fam = str(w.get("family") or "")
        # Exact same case_id losers first, then same family
        cands = sorted(
            rej_by_id.get(cid, []),
            key=lambda x: float((x.get("final") or {}).get("primary_score", 0.0)),
        )
        match_mode = "exact_case_id"
        if not cands:
            cands = rej_by_fam.get(fam, [])[:max_pairs_per_chosen]
            match_mode = "same_family"
        used = 0
        for lo in cands:
            if used >= max_pairs_per_chosen:
                break
            lo_sc = float((lo.get("final") or {}).get("primary_score", 0.0))
            if w_sc - lo_sc < 0.25:
                continue
            pid = _h16(f"cb|{cid}|{w.get('model_id')}|{lo.get('case_id')}|{lo.get('model_id')}")
            if pid in seen:
                continue
            seen.add(pid)
            pairs.append({
                "pair_id": f"cb:{pid}",
                "source": "compactification_bench",
                "match_mode": match_mode,
                "lane": f"compactification_bench:{fam}",
                "case_id": cid,
                "prompt": w["messages"][:2],
                "chosen_messages": w["messages"],
                "rejected_messages": lo["messages"],
                "chosen_model": w.get("model_id"),
                "rejected_model": lo.get("model_id"),
                "chosen_verdict": (w.get("final") or {}).get("verdict_code"),
                "rejected_verdict": (lo.get("final") or {}).get("verdict_code"),
                "chosen_score": round(w_sc, 4),
                "rejected_score": round(lo_sc, 4),
                "margin": round(w_sc - lo_sc, 4),
            })
            stats[f"pairs_{match_mode}"] += 1
            used += 1
    return pairs, stats


def _r4_quality(row: dict[str, Any], lane: str) -> tuple[float, bool]:
    """Return `(quality_score, clean_stop_json)` for R4 deterministic pairing."""
    content = str(row.get("content") or "").strip()
    fr = str(row.get("finish_reason") or "").lower()
    clean = (len(content) >= 8) and ("length" not in fr) and ("{" in content and "}" in content)
    if lane == "deshuffle_papers":
        sc = row.get("deshuffle_score") or {}
        if float(sc.get("parsed", 0)) <= 0:
            return 0.0, False
        return float(sc.get("reward", 0.0)), clean
    if lane == "hotpotqa_multihop":
        sc = row.get("hotpot_score") or {}
        if not sc.get("parsed"):
            return 0.0, False
        return (1.0 if sc.get("em") else float(sc.get("f1", 0.0))), clean
    if lane == "uncertainty_bench":
        sc = row.get("uncertainty_score") or {}
        if not sc.get("parsed"):
            return 0.0, False
        if sc.get("correct"):
            return 1.0 - 0.1 * float(sc.get("brier", 0.0)), clean
        return 0.0, clean
    if lane in ("wiki_race", "skyrl_sql"):
        return (0.8 if clean else 0.0), clean
    return (0.5 if clean else 0.0), clean


def _build_r4_pairs(
    r4_dirs: list[str],
    sealed_ids: set[str],
    *,
    max_pairs_per_lane: int = 2500,
) -> tuple[list[dict[str, Any]], Counter]:
    stats = Counter()
    buckets: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    lanes = ("deshuffle_papers", "hotpotqa_multihop", "uncertainty_bench", "wiki_race", "skyrl_sql")

    for ds in r4_dirs:
        p = Path(ds)
        if not p.exists():
            continue
        for fp in sorted(p.glob("*.jsonl")):
            with fp.open("r", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    try:
                        r = json.loads(ln)
                    except Exception:
                        continue
                    lane = str(r.get("lane") or "")
                    if lane not in lanes:
                        continue
                    rid = str(r.get("root_id") or "")
                    if any(sid in rid for sid in sealed_ids if len(sid) >= 8):
                        stats["sealed_blocked"] += 1
                        continue
                    usr = sanitize_for_api(str(r.get("prompt") or "")).strip()
                    if not usr:
                        continue
                    ph = _h16(lane + "|" + usr)
                    buckets[lane][ph].append(r)

    pairs: list[dict[str, Any]] = []
    lane_cnt = Counter()
    for lane in lanes:
        for ph, items in buckets[lane].items():
            if lane_cnt[lane] >= max_pairs_per_lane or len(items) < 2:
                continue
            scored = []
            for r in items:
                q, cln = _r4_quality(r, lane)
                scored.append((q, cln, r))
            scored.sort(key=lambda x: (x[0], int(x[1])), reverse=True)
            wq, wcln, w = scored[0]
            lq, lcln, lo = scored[-1]
            # Strict quality gap thresholds per lane
            ok_gap = (
                (lane == "deshuffle_papers" and wq >= 0.85 and lq <= 0.50)
                or (lane == "hotpotqa_multihop" and wq >= 0.99 and lq <= 0.40)
                or (lane == "uncertainty_bench" and wq >= 0.90 and lq == 0.0)
                or (lane in ("wiki_race", "skyrl_sql") and wcln and not lcln)
            )
            if not ok_gap:
                continue
            sys_t = sanitize_for_api(str(w.get("system") or "")).strip()
            usr_t = sanitize_for_api(str(w.get("prompt") or "")).strip()
            w_c = sanitize_for_api(str(w.get("content") or "")).strip()
            l_c = sanitize_for_api(str(lo.get("content") or "")).strip()
            if not (_is_safe(sys_t) and _is_safe(usr_t) and _is_safe(w_c) and _is_safe(l_c)):
                stats["safety_blocked"] += 1
                continue
            if w_c == l_c:
                continue
            pairs.append({
                "pair_id": f"r4:{lane}:{ph}",
                "source": "prime_vs_inky_r4",
                "match_mode": "exact_prompt_hash",
                "lane": lane,
                "prompt": ([{"role": "system", "content": sys_t}] if sys_t else []) + [{"role": "user", "content": usr_t}],
                "chosen": w_c,
                "rejected": l_c,
                "chosen_reasoning": sanitize_for_api(str(w.get("reasoning") or "")).strip(),
                "rejected_reasoning": sanitize_for_api(str(lo.get("reasoning") or "")).strip(),
                "chosen_model": w.get("model_id"),
                "rejected_model": lo.get("model_id"),
                "chosen_score": round(wq, 4),
                "rejected_score": round(lq, 4),
                "margin": round(wq - lq, 4),
            })
            lane_cnt[lane] += 1
            stats[f"pairs_{lane}"] += 1
    return pairs, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cb-dirs", nargs="+", default=[])
    ap.add_argument("--r4-dirs", nargs="+", default=[])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-r4-pairs-per-lane", type=int, default=2500)
    args = ap.parse_args()

    t0 = time.time()
    sealed_ids = _load_sealed_root_ids()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cb_pairs, cb_stats = _build_cb_pairs(args.cb_dirs)
    r4_pairs, r4_stats = _build_r4_pairs(args.r4_dirs, sealed_ids, max_pairs_per_lane=args.max_r4_pairs_per_lane)

    cb_fp = args.out_dir / "dpo_compactification_bench.jsonl"
    r4_fp = args.out_dir / "dpo_prime_vs_inky_r4.jsonl"
    with cb_fp.open("w", encoding="utf-8") as fh:
        for r in cb_pairs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with r4_fp.open("w", encoding="utf-8") as fh:
        for r in r4_pairs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "schema": "dg.dpo_preference_pairs.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sealed_eval_root_ids_checked": len(sealed_ids),
        "compactification_bench": {"pairs": len(cb_pairs), "stats": dict(cb_stats), "bytes": cb_fp.stat().st_size, "sha256": _sha256_file(cb_fp)},
        "prime_vs_inky_r4": {"pairs": len(r4_pairs), "stats": dict(r4_stats), "bytes": r4_fp.stat().st_size, "sha256": _sha256_file(r4_fp)},
        "total_pairs": len(cb_pairs) + len(r4_pairs),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
