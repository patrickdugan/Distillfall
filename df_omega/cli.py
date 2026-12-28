"""CLI runner for DF-OMEGA-01 — Multiplicity-invariant Distillfall curriculum.

CPU-only, bounded-memory, zero teacher API calls, zero GPU/CUDA imports.
Produces immutable 100k, 500k, and 1M supervised-token curricula across:
  - uniform
  - primitive_only_rco
  - raw_prefix_mass_rco
  - mean_mass_impl_rco

Delivers directly to BOTH post-training workers (without disturbing running PIDs):
  - Worker 1 (`NB43-DG-RCO-01`): compact chat JSONLs + RCO_POLICIES weights
  - Worker 2 (`dg_aleph_terminal_annot_01`): train_floodgates_terminal.py JSONLs
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Force CPU-only execution before any transitive imports
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from df_omega.corpus import (
    PINNED_RTR_II_LEDGER_SHA256,
    TokenizedPayload,
    load_verified_pool,
)
from df_omega.omega_cert import build_recoding_multiplicity_certificate
from df_omega.selector import (
    OBJECTIVE_NAMES,
    SelectorConfig,
    _build_index_maps,
    build_lowrank_embeddings,
    compute_mass_tables,
    evaluate_slate,
    run_selector,
    run_slate_duplicate_sensitivity,
)
from patterning.span_weights import (
    DEFAULT_CATEGORY_WEIGHTS,
    random_position_control_weights,
)

DEFAULT_BUDGETS: tuple[int, ...] = (100_000, 500_000, 1_000_000)
DEFAULT_REPLAY_FRAC = 0.40

_TOOL_RX = re.compile(r'<tool_call>|"name"\s*:\s*"(?:bash|ipython|read_file_lines|list_files)"')
_EV_RX = re.compile(r'(?:"evidence_ids?"\s*:|\bEV-[A-Za-z0-9\-]+|\bsha256\b|exit code|returncode)')
_FIN_RX = re.compile(r'(?:"decision"\s*:|"choice"\s*:|"action"\s*:|"answer"\s*:|^DONE:|\babstain\b|\bunknown\b)', re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_canonical(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _label_budget(b: int) -> str:
    if b >= 1_000_000 and b % 1_000_000 == 0:
        return f"{b // 1_000_000}m"
    if b >= 1_000 and b % 1_000 == 0:
        return f"{b // 1_000}k"
    return str(b)


def _fast_span_weights(p: TokenizedPayload, seed: int) -> tuple[list[float], list[float]]:
    """Compute DG-PATTERN-01 weights over active tokens + exact-multiset random control."""
    mask = p.loss_mask
    n = len(mask)
    if p.is_replay:
        w = [1.0 if m else 0.0 for m in mask]
        return w, list(w)
    # Assign coarse category weights across active tokens based on observable markers
    asst = p.assistant_text or ""
    has_fin = bool(_FIN_RX.search(asst))
    has_ev = bool(_EV_RX.search(asst))
    has_tool = bool(_TOOL_RX.search(asst))
    w_ord = float(DEFAULT_CATEGORY_WEIGHTS["ordinary_reasoning"])
    w_srch = float(DEFAULT_CATEGORY_WEIGHTS["search_decision"])
    w_ev = float(DEFAULT_CATEGORY_WEIGHTS["evidence_claim"])
    w_fin = float(DEFAULT_CATEGORY_WEIGHTS["verified_final_decision"])
    w_boil = float(DEFAULT_CATEGORY_WEIGHTS["boilerplate"])

    active_idxs = [i for i, m in enumerate(mask) if m]
    k_act = len(active_idxs)
    ws = [0.0] * n
    for pos, idx in enumerate(active_idxs):
        frac = pos / max(1, k_act - 1) if k_act > 1 else 1.0
        if pos == 0 or pos == k_act - 1:
            ws[idx] = w_boil
        elif has_fin and frac >= 0.72:
            ws[idx] = w_fin
        elif has_ev and 0.45 <= frac < 0.72:
            ws[idx] = w_ev
        elif has_tool and frac < 0.45:
            ws[idx] = w_srch
        else:
            ws[idx] = w_ord
    rw = random_position_control_weights(ws, list(mask), seed=seed)
    return ws, rw


def _write_worker1_pack(
    out_path: Path,
    selected_ids: list[str],
    payloads: dict[str, TokenizedPayload],
    masses: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Write compact chat/stratum JSONL for Worker 1 (`NB43-DG-RCO-01`)."""
    order = list(selected_ids)
    random.Random(seed).shuffle(order)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for iid in order:
            p = payloads[iid]
            row = {
                "item_id": p.item_id,
                "root_id": p.root_id,
                "class_id": p.class_id,
                "stratum": p.stratum,
                "source": p.source_id,
                "rtr_lane": p.rtr_lane,
                "license_tag": p.license_tag,
                "is_replay": p.is_replay,
                "verified": True,
                "split": "train",
                "n_sup": p.n_sup,
                "n_prompt": p.n_prompt,
                "omega_bit_len_pf": p.bit_length_pf,
                "omega_mean_rel": round(float(masses["mean_rel"].get(p.class_id, 0.0)), 6),
                "omega_raw_rel": round(float(masses["raw_rel"].get(p.class_id, 0.0)), 6),
                "primitive_tuple": list(p.primitive_tuple),
                "system": p.system_text,
                "user": p.user_text,
                "assistant": p.assistant_text,
            }
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return {
        "file": out_path.name,
        "rows": len(order),
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
    }


def _write_worker2_pack(
    out_path: Path,
    selected_ids: list[str],
    payloads: dict[str, TokenizedPayload],
    seed: int,
    *,
    min_free_bytes: int = 1_200_000_000,
) -> dict[str, Any]:
    """Write `train_floodgates_terminal.py`-compatible JSONL for Worker 2 (`dg_aleph_terminal_annot_01`)."""
    order = list(selected_ids)
    random.Random(seed).shuffle(order)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    free_b = shutil.disk_usage(out_path.parent).free
    use_gz = free_b < min_free_bytes
    eff_path = out_path.with_suffix(out_path.suffix + ".gz") if use_gz else out_path

    def _write_rows(fh: Any) -> None:
        for idx, iid in enumerate(order):
            p = payloads[iid]
            sw, rw = _fast_span_weights(p, seed + idx)
            row = {
                "item_id": p.item_id,
                "root_id": p.root_id,
                "class_id": p.class_id,
                "lane": p.stratum,
                "source": p.source_id,
                "rtr_lane": p.rtr_lane,
                "license_tag": p.license_tag,
                "is_replay": p.is_replay,
                "decision_tag": p.decision_tag,
                "n_sup": p.n_sup,
                "omega_bit_len_pf": p.bit_length_pf,
                "primitive_tuple": list(p.primitive_tuple),
                "input_ids": p.input_ids.tolist(),
                "loss_mask": list(p.loss_mask),
                "span_weights": sw,
                "rand_weights": rw,
            }
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    if use_gz:
        with gzip.open(eff_path, "wt", encoding="utf-8", compresslevel=6) as fh:
            _write_rows(fh)
    else:
        with eff_path.open("w", encoding="utf-8", newline="\n") as fh:
            _write_rows(fh)
    return {
        "file": eff_path.name,
        "gzipped": use_gz,
        "rows": len(order),
        "bytes": eff_path.stat().st_size,
        "sha256": sha256_file(eff_path),
    }


def _peak_rss_mb() -> float:
    try:
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        fn = getattr(k32, "K32GetProcessMemoryInfo", ctypes.windll.psapi.GetProcessMemoryInfo)
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
    except (OSError, AttributeError, ValueError):
        return 0.0
    return 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="DF-OMEGA-01 multiplicity-invariant curriculum selector")
    ap.add_argument("--scratch-root", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "df-omega-01")
    ap.add_argument("--worker1-dir", type=Path, default=None, help="NB43-DG-RCO-01 delivery dir")
    ap.add_argument("--worker2-dir", type=Path, default=None, help="dg_aleph_terminal_annot_01 delivery dir")
    ap.add_argument("--budgets", default="100000,500000,1000000")
    ap.add_argument("--replay-frac", type=float, default=DEFAULT_REPLAY_FRAC)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--steps", type=int, default=140)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--skip-pack-write", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    man_dir = args.out_dir / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)

    print(f"[DF-OMEGA-01] Loading verified train-only pool (CPU-only, pinned RTR-II={PINNED_RTR_II_LEDGER_SHA256[:12]})...")
    pool, payloads, audit = load_verified_pool(
        args.scratch_root,
        tokenizer_dir=args.tokenizer_dir,
        replay_target_pool_sup_tokens=max(budgets) // 2 + 600_000,
        seed=args.seed,
        verify_all_signatures=True,
    )
    print(
        f"[DF-OMEGA-01] Pool admitted: {audit['total_admitted_items']} items "
        f"({audit['total_admitted_task_items']} task / {audit['total_admitted_replay_items']} replay), "
        f"{audit['total_admitted_sup_tokens']:,} sup tok "
        f"({audit['total_admitted_task_sup_tokens']:,} task / {audit['total_admitted_replay_sup_tokens']:,} replay), "
        f"{audit['distinct_semantic_classes']} distinct classes ({audit['distinct_task_classes']} task), "
        f"{audit['distinct_roots']} roots, {audit['primitive_signatures_independently_verified']} sigs verified."
    )

    # Build TGR-OMEGA-05-style finite-prefix recoding & multiplicity certificate
    print("[DF-OMEGA-01] Building finite-prefix recoding & multiplicity certificate (EMPIRICAL_PROXY)...")
    class_payloads: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in pool:
        if len(class_payloads[c.class_id]) < 6:
            p = payloads[c.item_id]
            class_payloads[c.class_id].append(
                {
                    "cls": c.class_id,
                    "d": c.stratum,
                    "p": list(p.primitive_tuple),
                    "u": p.user_text[:600],
                    "a": p.assistant_text[:600],
                }
            )
    omega_cert = build_recoding_multiplicity_certificate(class_payloads, clone_factors=(1, 2, 4, 8))
    (args.out_dir / "omega_certificate.json").write_text(json.dumps(omega_cert, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "exclusion_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # Shared low-rank TF-IDF matrix & mass tables
    cfg = SelectorConfig(steps=args.steps, restarts=args.restarts, seed=args.seed)
    z_mat = build_lowrank_embeddings(pool, dim=cfg.embed_dim)
    masses = compute_mass_tables(pool, temp_bits=cfg.mass_temp_bits)
    maps = _build_index_maps(pool)

    # End-to-end 4x duplicate-injection sensitivity test at 100k
    print("[DF-OMEGA-01] Running causal 4x clone-injection slate sensitivity probe (100k)...")
    dup_sens = run_slate_duplicate_sensitivity(
        pool,
        target_tokens=100_000,
        target_replay_tokens=round(100_000 * args.replay_frac),
        clone_factor=4,
        n_target_classes=3,
        cfg=SelectorConfig(steps=min(90, args.steps), restarts=min(2, args.restarts), seed=args.seed),
    )

    cross_results: dict[str, Any] = {
        "schema": "distillfall.df_omega_01.cross_score.v1",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pinned_rtr_ii_ledger_sha256": PINNED_RTR_II_LEDGER_SHA256,
        "pool_sha256": audit["pool_sha256"],
        "replay_frac_target": args.replay_frac,
        "budgets": {},
        "duplicate_injection_4x_at_100k": dup_sens,
        "rigor_note": "All Omega prefix-mass and continuation-shift metrics are EMPIRICAL_PROXY only.",
    }
    w1_policies: dict[str, dict[str, float]] = {}
    delivery: dict[str, Any] = {
        "schema": "distillfall.df_omega_01.delivery_receipt.v1",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pinned_rtr_ii_ledger_sha256": PINNED_RTR_II_LEDGER_SHA256,
        "pool_sha256": audit["pool_sha256"],
        "worker1_label": "NB43-DG-RCO-01 (Nanbeige4.3-3B bf16)",
        "worker2_label": "dg_aleph_terminal_annot_01 (Aleph-A-1B Floodgates)",
        "worker1_packs": [],
        "worker2_packs": [],
    }

    for b in budgets:
        blab = _label_budget(b)
        b_rep = round(b * args.replay_frac)
        cross_results["budgets"][blab] = {
            "target_sup_tokens": b,
            "target_replay_sup_tokens": b_rep,
            "slates": {},
        }
        print(f"[DF-OMEGA-01] === Budget {blab} ({b:,} sup tok, {b_rep:,} replay) ===")
        for oname in OBJECTIVE_NAMES:
            res = run_selector(
                pool,
                oname,
                target_tokens=b,
                target_replay_tokens=b_rep,
                z=z_mat,
                masses=masses,
                maps=maps,
                cfg=SelectorConfig(steps=args.steps, restarts=args.restarts, seed=args.seed + b % 97),
            )
            ev = evaluate_slate(
                pool,
                res["selected_idx"],
                target_tokens=b,
                target_replay_tokens=b_rep,
                z=z_mat,
                masses=masses,
                maps=maps,
                cfg=cfg,
            )
            assert ev["zero_hold_eval_leaks"], f"Leak check failed for {blab}/{oname}"

            # Compute normalized stratum weights for Worker 1 RCO_POLICIES compatibility
            tot_s = max(1, ev["supervised_tokens"])
            w1_policies[f"df_omega_{blab}_{oname}"] = {
                s: round(v / tot_s, 6) for s, v in sorted(ev["stratum_sup_tokens"].items())
            }

            w1_info = None
            w2_info = None
            if not args.skip_pack_write:
                if args.worker1_dir is not None:
                    w1_path = args.worker1_dir / f"df_omega_01_{blab}_{oname}.jsonl"
                    w1_info = _write_worker1_pack(w1_path, res["selected_item_ids"], payloads, masses, args.seed + b)
                    delivery["worker1_packs"].append({"budget": blab, "objective": oname, **w1_info})
                if args.worker2_dir is not None:
                    w2_path = args.worker2_dir / f"df_omega_01_{blab}_{oname}.jsonl"
                    w2_info = _write_worker2_pack(w2_path, res["selected_item_ids"], payloads, args.seed + b)
                    delivery["worker2_packs"].append({"budget": blab, "objective": oname, **w2_info})

            # Immutable sealed manifest committed in repo (IDs + exact SHAs, scrubbed)
            sel_ids_sorted = sorted(res["selected_item_ids"])
            sel_roots_sorted = sorted({payloads[i].root_id for i in sel_ids_sorted})
            sel_classes_sorted = sorted({payloads[i].class_id for i in sel_ids_sorted})
            manifest_body = {
                "schema": "distillfall.df_omega_01.slate_manifest.v1",
                "immutable": True,
                "budget_label": blab,
                "objective": oname,
                "pinned_rtr_ii_ledger_sha256": PINNED_RTR_II_LEDGER_SHA256,
                "pool_sha256": audit["pool_sha256"],
                "target_sup_tokens": b,
                "target_replay_sup_tokens": b_rep,
                "selector_runtime_s": res["runtime_s"],
                "diagnostics": res["diagnostics"],
                "evaluation": ev,
                "worker1_pack": w1_info,
                "worker2_pack": w2_info,
                "selected_item_ids_sha256": sha256_canonical(sel_ids_sorted),
                "selected_root_ids_sha256": sha256_canonical(sel_roots_sorted),
                "selected_class_ids_sha256": sha256_canonical(sel_classes_sorted),
                "selected_item_ids": sel_ids_sorted,
            }
            manifest_body["manifest_sha256"] = sha256_canonical(manifest_body)
            mpath = man_dir / f"{blab}_{oname}.manifest.json"
            mpath.write_text(json.dumps(manifest_body, indent=2) + "\n", encoding="utf-8")

            cross_results["budgets"][blab]["slates"][oname] = {
                **ev,
                "selector_runtime_s": res["runtime_s"],
                "diagnostics": res["diagnostics"],
                "manifest_sha256": manifest_body["manifest_sha256"],
                "worker1_sha256": w1_info["sha256"] if w1_info else None,
                "worker2_sha256": w2_info["sha256"] if w2_info else None,
            }
            print(
                f"  {oname:22s} sup={ev['supervised_tokens']:7,} rep={ev['replay_share']:.3f} "
                f"cls={ev['n_distinct_classes']:3d}/{ev['n_pool_classes']:3d} "
                f"task_cls={ev['n_distinct_task_classes']:3d}/{ev['n_pool_task_classes']:3d} "
                f"roots={ev['n_unique_roots']:4d} dup={ev['n_exact_clone_rows_in_slate']:3d} "
                f"unres={ev['unresolved_mean_mass_frac']:.3f} "
                f"shift={ev['continuation_shift_estimate']['estimated_shift_radius']:.3f} "
                f"feas={ev['feasible']} t={res['runtime_s']:.1f}s"
            )

    peak_mb = _peak_rss_mb()
    runtime_total_s = round(time.perf_counter() - t_start, 2)
    cross_results["peak_rss_mb"] = peak_mb
    cross_results["total_runtime_s"] = runtime_total_s
    cross_results["cpu_only"] = True
    cross_results["teacher_api_calls"] = 0

    (args.out_dir / "cross_score.json").write_text(json.dumps(cross_results, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "df_omega_01_policies.json").write_text(json.dumps(w1_policies, indent=2) + "\n", encoding="utf-8")
    delivery["peak_rss_mb"] = peak_mb
    delivery["total_runtime_s"] = runtime_total_s
    delivery["delivery_sha256"] = sha256_canonical(delivery)
    (args.out_dir / "delivery_receipt.json").write_text(json.dumps(delivery, indent=2) + "\n", encoding="utf-8")

    # Copy scrubbed summary receipts directly into both worker delivery directories
    if not args.skip_pack_write:
        for wdir in (args.worker1_dir, args.worker2_dir):
            if wdir is not None:
                wdir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(args.out_dir / "delivery_receipt.json", wdir / "DELIVERY_MANIFEST.json")
                shutil.copy2(args.out_dir / "cross_score.json", wdir / "CROSS_SCORE.json")
                shutil.copy2(args.out_dir / "omega_certificate.json", wdir / "OMEGA_CERTIFICATE.json")
                if wdir == args.worker1_dir:
                    shutil.copy2(args.out_dir / "df_omega_01_policies.json", wdir / "df_omega_01_policies.json")

    print(
        f"[DF-OMEGA-01] DONE in {runtime_total_s:.1f}s | peak_rss_mb={peak_mb:.1f} MB | "
        f"cpu_only=True | teacher_api_calls=0"
    )


if __name__ == "__main__":
    main()
