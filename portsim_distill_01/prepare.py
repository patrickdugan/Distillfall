"""Prepare root-disjoint splits, provenance-aware 286-row audit, baselines, and 6K packs for PORTSIM-DISTILL-01.

Pins:
  - Distillfall commit: `71c46d31e1e30f4f29ebbcbd5012d189003dd657`
  - HF scrubbed snapshot: `AlephFunk/distillfall-fineenvs-portsim-solver-v1` @ `c237f23375baf0484bf64f322b4860f6b98d8682`
    (`764` rows, `62` unique `dataset_root`s, `568,041` Aleph supervised tokens)
  - Official `FineEnvs/PortSimEnv` `tasks/eval.parquet` (50 tasks) is SEALED and NEVER opened here.
  - `prompt_corpus/safety.py` is NEVER modified or weakened.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download

from gdk_app.hf_sync import _load_hf_token
from prime_agent.fineenvs_sources import _hf_dl, verify_portsim_plan
from prime_agent.portsim_eval_fresh import (
    FROZEN_SOLVER_V1_SHA256,
    _sanitize_public_task,
    _sha256_file,
)
from prompt_corpus.safety import _CRED_RE, _PII_RE

PINNED_DISTILLFALL_COMMIT = "71c46d31e1e30f4f29ebbcbd5012d189003dd657"
PINNED_HF_REPO = "AlephFunk/distillfall-fineenvs-portsim-solver-v1"
PINNED_HF_REV = "c237f23375baf0484bf64f322b4860f6b98d8682"
PINNED_HF_SHARD = "shards/portsim_berth_plan_teacher_v1_0000.jsonl"
EXPECTED_HF_SHARD_SHA256 = "0b2fdf184b9556d547434bd01b358b7aa7b2338d07c5c402c738a148a58f1dd4"
EXPECTED_HF_ROWS = 764
EXPECTED_HF_SUP_TOKENS = 568_041
EXPECTED_LOCAL_SHARD_SHA256 = "eb3419302537fdf22e2421b36fbadb2d293ebd9dc68608b475fa97c36d6b378b"
EXPECTED_TOK_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"

_SENSITIVE_CTX_RX = re.compile(
    r"(?i)\b(?:form|tax|irs|ssn|ein|itin|phone|tel|fax|account|routing|passport|license|salary|payroll|wage|income|deduct)\b"
)


def _split_hash(key: str) -> str:
    return hashlib.sha256(f"PORTSIM-DISTILL-01/{key}".encode()).hexdigest()


def _extract_numeric_provenance(pub_task: dict[str, Any], meta_row: dict[str, Any]) -> dict[str, set[str]]:
    """Map exact numeric string tokens -> structured upstream JSON field provenance names."""
    prov: dict[str, set[str]] = collections.defaultdict(set)

    def _add(val: Any, src: str) -> None:
        if val is None or isinstance(val, bool):
            return
        if isinstance(val, int):
            prov[str(val)].add(src)
        elif isinstance(val, float):
            if val.is_integer():
                prov[str(int(val))].add(src)
            prov[f"{val:g}"].add(src)

    for k in ("first_section", "last_section", "week", "section_m"):
        _add(pub_task.get(k), f"task.{k}")
    for k, v in (pub_task.get("rules") or {}).items():
        if isinstance(v, (int, float)):
            _add(v, f"rules.{k}")
        elif isinstance(v, list):
            for el in v:
                if isinstance(el, dict):
                    for ek, ev in el.items():
                        _add(ev, f"rules.{k}[].{ek}")
    for blk in pub_task.get("blocks") or []:
        if isinstance(blk, dict):
            for bk, bv in blk.items():
                _add(bv, f"blocks[].{bk}")
    crane_rate = (pub_task.get("rules") or {}).get("crane_rate")
    for sh in pub_task.get("ships") or []:
        if isinstance(sh, dict):
            for sk, sv in sh.items():
                _add(sv, f"ships[].{sk}")
            if isinstance(crane_rate, (int, float)):
                wl = sh.get("workload")
                if isinstance(wl, (int, float)):
                    _add(round(wl * crane_rate), "derived:ships[].workload_x_rules.crane_rate")
                hdl = sh.get("handling")
                sc = sh.get("std_cranes")
                if isinstance(hdl, (int, float)) and isinstance(sc, (int, float)):
                    _add(round(hdl * sc * crane_rate), "derived:ships[].handling_x_std_cranes_x_crane_rate")
    for k in ("optimal_cost", "greedy_cost", "naive_cost", "week"):
        _add(meta_row.get(k), f"train_parquet.{k}")
    return prov


def _extract_plan_numbers(content: str) -> set[str]:
    vals: set[str] = set()
    try:
        arr = json.loads(content)
        if isinstance(arr, list):
            for item in arr:
                if isinstance(item, dict):
                    for v in item.values():
                        if isinstance(v, int) and not isinstance(v, bool):
                            vals.add(str(v))
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return vals


def audit_dropped_rows_provenance(
    *,
    local_shard_jsonl: pathlib.Path,
    hf_rows: list[dict[str, Any]],
    tr_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Validate dropped rows ONLY via strict numeric-field provenance against pinned train.parquet.

    Never weakens `prompt_corpus/safety.py` and never includes recovered rows in the 764-row pilot.
    """
    got_local_sha = _sha256_file(local_shard_jsonl)
    if got_local_sha != EXPECTED_LOCAL_SHARD_SHA256:
        raise RuntimeError(f"Local shard SHA mismatch: {got_local_sha}")

    hf_rids = {str(r["root_id"]) for r in hf_rows}
    all_local = [json.loads(ln) for ln in local_shard_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dropped = [r for r in all_local if str(r["root_id"]) not in hf_rids]

    recovered_ids: list[str] = []
    held_back: list[dict[str, Any]] = []
    val_hist: collections.Counter[str] = collections.Counter()
    field_hist: collections.Counter[str] = collections.Counter()
    recovered_roots: set[str] = set()
    recovered_sup_tok = 0
    cred_hits = 0

    for r in dropped:
        rid = str(r["root_id"])
        tid = rid.split(":", 1)[1]
        if tid not in tr_by_id:
            held_back.append({"root_id": rid, "reason": "missing_in_train_parquet"})
            continue
        blob = json.dumps(r, ensure_ascii=False)
        if _CRED_RE.search(blob):
            cred_hits += 1
            held_back.append({"root_id": rid, "reason": "credential_match"})
            continue
        pii_matches = list(_PII_RE.finditer(blob))
        if not pii_matches:
            held_back.append({"root_id": rid, "reason": "unexplained_drop_no_pii_match"})
            continue

        tr_row = tr_by_id[tid]
        pub_task = _sanitize_public_task(json.loads(str(tr_row["task"])))
        num_prov = _extract_numeric_provenance(pub_task, tr_row)
        plan_nums = _extract_plan_numbers(str(r.get("content") or ""))
        for pn in plan_nums:
            num_prov.setdefault(pn, set()).add("plan[]")

        # Also check verifier integers embedded in exported record
        ver = r.get("verifier") or {}
        for vk in ("cost", "optimal_cost", "greedy_cost", "naive_cost", "gap_to_opt", "gap_vs_greedy"):
            vv = ver.get(vk)
            if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                key = str(int(vv)) if float(vv).is_integer() else f"{float(vv):g}"
                num_prov.setdefault(key, set()).add(f"verifier.{vk}")
                if vv < 0:
                    num_prov.setdefault(str(abs(int(vv))), set()).add(f"verifier.abs({vk})")

        all_numeric_proven = True
        fail_reason = ""
        row_vals: list[str] = []
        row_fields: list[str] = []
        for m in pii_matches:
            tok_s = m.group(0)
            if not tok_s.isdigit():
                all_numeric_proven = False
                fail_reason = f"non_digit_pii_match:{tok_s}"
                break
            if tok_s not in num_prov:
                all_numeric_proven = False
                fail_reason = f"unproven_numeric:{tok_s}"
                break
            ctx_lo = max(0, m.start() - 28)
            ctx_hi = min(len(blob), m.end() + 28)
            if _SENSITIVE_CTX_RX.search(blob[ctx_lo:ctx_hi]):
                all_numeric_proven = False
                fail_reason = f"sensitive_context_near:{tok_s}"
                break
            row_vals.append(tok_s)
            row_fields.extend(sorted(num_prov[tok_s]))

        if all_numeric_proven:
            recovered_ids.append(rid)
            recovered_roots.add(str(r["dataset_root"]))
            recovered_sup_tok += int(r.get("est_aleph_sup_tokens") or 0)
            for v in row_vals:
                val_hist[v] += 1
            for f in row_fields:
                field_hist[f] += 1
        else:
            held_back.append({"root_id": rid, "reason": fail_reason})

    return {
        "schema": "distillfall.portsim_distill_01.provenance_recovery_audit.v1",
        "general_pii_scrub_modified": False,
        "local_shard_sha256": got_local_sha,
        "local_total_rows": len(all_local),
        "hf_scrubbed_rows": len(hf_rows),
        "dropped_rows_audited": len(dropped),
        "credential_hits": cred_hits,
        "provenance_verified_numeric_only_rows": len(recovered_ids),
        "provenance_verified_sup_tokens": recovered_sup_tok,
        "provenance_verified_unique_roots": len(recovered_roots),
        "held_back_rows": len(held_back),
        "held_back_details": held_back[:20],
        "matched_numeric_value_histogram": dict(sorted(val_hist.items())),
        "matched_upstream_field_histogram": dict(sorted(field_hist.items(), key=lambda kv: (-kv[1], kv[0]))),
        "included_in_primary_764_pilot": False,
        "recovery_policy": (
            "Primary PORTSIM-DISTILL-01 pilot trains strictly on the 764-row HF scrubbed snapshot. "
            "Provenance-verified numeric-only rows remain staged separately for a follow-up ablation "
            "only if the 764-row pilot clears generalization gates."
        ),
    }


def _ships_schedule_sig(pub_task: dict[str, Any]) -> str:
    items = sorted(
        (str(s.get("imo") or s.get("name") or ""), int(s.get("arrival", 0)), int(s.get("handling", 0)), int(s.get("moves") or 0))
        for s in (pub_task.get("ships") or [])
    )
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16]


def _format_chat_prompt(system: str, user: str) -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _pack_rows_untruncated(
    rows: list[dict[str, Any]],
    tok: Any,
    *,
    seq_len: int,
    pad_id: int,
    seed_prefix: str,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Pack 1 row per sequence (zero cross-task leakage, zero truncation) with shifted loss mask."""
    ordered = sorted(rows, key=lambda r: _split_hash(f"{seed_prefix}/{r['root_id']}"))
    n = len(ordered)
    ids_out = np.full((n, seq_len), pad_id, dtype=np.int32)
    msk_out = np.zeros((n, seq_len), dtype=np.uint8)
    meta: list[dict[str, Any]] = []
    tot_sup = 0
    tot_prm = 0
    for idx, r in enumerate(ordered):
        p_txt = _format_chat_prompt(str(r["system"]), str(r["prompt"]))
        a_txt = f"{r['content']}<|im_end|>"
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        a_ids = tok.encode(a_txt, add_special_tokens=False)
        full = p_ids + a_ids
        if len(full) > seq_len:
            raise RuntimeError(f"Row {r['root_id']} exceeds seq_len={seq_len}: len={len(full)} (refusing to truncate JSON)")
        ids_out[idx, : len(full)] = np.asarray(full, dtype=np.int32)
        # Shifted next-token loss: label at index j-1 predicts token j (`msk[0]` stays 0; supervise all assistant tokens!)
        msk_out[idx, len(p_ids) : len(full)] = 1
        assert msk_out[idx, 0] == 0
        sup_n = int(msk_out[idx, 1:].sum())
        tot_sup += sup_n
        tot_prm += len(p_ids)
        meta.append(
            {
                "idx": idx,
                "root_id": r["root_id"],
                "dataset_root": r["dataset_root"],
                "difficulty": r["difficulty"],
                "prompt_tok": len(p_ids),
                "sup_tok": sup_n,
                "total_tok": len(full),
            }
        )
    return ids_out, msk_out, meta


def _summarize_baseline_sidecar(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = len(rows)
    feas = sum(1 for r in rows if r["verifier"].get("feasible"))
    opt_n = sum(1 for r in rows if r["verifier"].get("exact_optimal"))
    bg = sum(1 for r in rows if r["verifier"].get("beats_greedy"))
    tg = sum(1 for r in rows if r["verifier"].get("ties_greedy"))
    bn = sum(1 for r in rows if r["verifier"].get("beats_naive"))
    g_opt = [float(r["verifier"]["gap_to_opt"]) for r in rows]
    g_grd = [float(r["verifier"]["gap_vs_greedy"]) for r in rows]
    w_ms = sorted(float(r["verifier"].get("solver_wall_ms") or 0.0) for r in rows)
    by_d: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_d[str(r["difficulty"])].append(r)
    return {
        "label": label,
        "n_tasks": n,
        "unique_roots": len({r["dataset_root"] for r in rows}),
        "teacher_feasible": feas,
        "teacher_feasible_rate": round(feas / max(1, n), 4),
        "teacher_exact_optimal": opt_n,
        "teacher_exact_optimal_rate": round(opt_n / max(1, n), 4),
        "teacher_suboptimal_tasks": n - opt_n,
        "teacher_beats_greedy": bg,
        "teacher_ties_greedy": tg,
        "teacher_loses_greedy": n - bg - tg,
        "teacher_beats_naive": bn,
        "teacher_mean_gap_to_opt": round(sum(g_opt) / max(1, len(g_opt)), 2),
        "teacher_median_gap_to_opt": round(sorted(g_opt)[len(g_opt) // 2], 2),
        "teacher_mean_gap_vs_greedy": round(sum(g_grd) / max(1, len(g_grd)), 2),
        "teacher_wall_ms_median": round(w_ms[len(w_ms) // 2], 2),
        "teacher_wall_ms_p95": round(w_ms[int(0.95 * (len(w_ms) - 1))], 2),
        "greedy_mean_gap_to_opt": round(sum(float(r["verifier"]["greedy_cost"]) - float(r["verifier"]["optimal_cost"]) for r in rows) / max(1, n), 2),
        "naive_mean_gap_to_opt": round(sum(float(r["verifier"]["naive_cost"]) - float(r["verifier"]["optimal_cost"]) for r in rows) / max(1, n), 2),
        "by_difficulty": {
            d: {
                "n": len(rs),
                "teacher_exact_opt": sum(1 for x in rs if x["verifier"].get("exact_optimal")),
                "teacher_beats_greedy": sum(1 for x in rs if x["verifier"].get("beats_greedy")),
                "teacher_mean_gap_to_opt": round(sum(float(x["verifier"]["gap_to_opt"]) for x in rs) / len(rs), 2),
                "greedy_mean_gap_to_opt": round(sum(float(x["verifier"]["greedy_cost"]) - float(x["verifier"]["optimal_cost"]) for x in rs) / len(rs), 2),
            }
            for d, rs in sorted(by_d.items())
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--tok-dir", type=pathlib.Path, required=True)
    ap.add_argument("--local-export-jsonl", type=pathlib.Path, default=None)
    ap.add_argument("--val-roots-per-quay", type=int, default=6)
    ap.add_argument("--seq-len", type=int, default=6144)
    ap.add_argument("--receipt-dir", type=pathlib.Path, required=True)
    args = ap.parse_args()

    # Verify frozen portsim_solver_v1 pin (LF-normalized git blob equality; zero modification!)
    solver_path = pathlib.Path(__file__).resolve().parents[1] / "prime_agent" / "portsim_solver.py"
    solver_lf_sha = hashlib.sha256(solver_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert solver_lf_sha == FROZEN_SOLVER_V1_SHA256, f"portsim_solver.py LF SHA drifted: {solver_lf_sha}"

    # Download & SHA-verify pinned 764-row HF scrubbed snapshot (NEVER open tasks/eval.parquet!)
    hf_p = pathlib.Path(
        hf_hub_download(
            PINNED_HF_REPO,
            PINNED_HF_SHARD,
            repo_type="dataset",
            revision=PINNED_HF_REV,
            token=_load_hf_token(),
        )
    )
    hf_sha = _sha256_file(hf_p)
    assert hf_sha == EXPECTED_HF_SHARD_SHA256, f"HF shard SHA mismatch: {hf_sha}"
    hf_rows = [json.loads(ln) for ln in hf_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(hf_rows) == EXPECTED_HF_ROWS
    assert sum(int(r["est_aleph_sup_tokens"]) for r in hf_rows) == EXPECTED_HF_SUP_TOKENS

    import pyarrow.parquet as pq

    tr_rows = pq.read_table(str(_hf_dl("FineEnvs/PortSimEnv", "tasks/train.parquet"))).to_pylist()
    tr_by_id = {str(r["task_id"]): r for r in tr_rows}

    # Verify every HF row is split==train and passes independent verify_portsim_plan on allowlisted public fields
    roots_by_quay: dict[str, set[str]] = collections.defaultdict(set)
    for r in hf_rows:
        assert r["split"] == "train" and r["disjoint_from_sealed"] is True
        tid = str(r["root_id"]).split(":", 1)[1]
        tr_row = tr_by_id[tid]
        assert str(tr_row["split"]) == "train"
        pub = _sanitize_public_task(json.loads(str(tr_row["task"])))
        ver = verify_portsim_plan(pub, json.loads(r["content"]))
        assert ver["feasible"] is True, f"Infeasible HF row {tid}"
        quay = str(r["dataset_root"]).split(":")[1]
        roots_by_quay[quay].add(str(r["dataset_root"]))

    # Quay-stratified deterministic root-disjoint split
    val_roots: list[str] = []
    train_roots: list[str] = []
    for quay in sorted(roots_by_quay):
        q_roots = sorted(roots_by_quay[quay], key=_split_hash)
        val_roots.extend(q_roots[: args.val_roots_per_quay])
        train_roots.extend(q_roots[args.val_roots_per_quay :])
    val_root_set = set(val_roots)
    train_root_set = set(train_roots)
    assert val_root_set.isdisjoint(train_root_set)

    train_rows = [r for r in hf_rows if str(r["dataset_root"]) in train_root_set]
    val_rows = [r for r in hf_rows if str(r["dataset_root"]) in val_root_set]

    # Verify zero schedule-signature overlap across train and val!
    tr_sigs = {_ships_schedule_sig(_sanitize_public_task(json.loads(str(tr_by_id[str(r["root_id"]).split(":", 1)[1]]["task"])))) for r in train_rows}
    va_sigs = {_ships_schedule_sig(_sanitize_public_task(json.loads(str(tr_by_id[str(r["root_id"]).split(":", 1)[1]]["task"])))) for r in val_rows}
    assert tr_sigs.isdisjoint(va_sigs), f"Ship-schedule overlap between train/val: {len(tr_sigs & va_sigs)}"

    # Tokenize & pack untruncated 6K tensors (strictly exact pinned tokenizer)
    from transformers import AutoTokenizer

    tok_sha = _sha256_file(args.tok_dir / "tokenizer.json")
    assert tok_sha == EXPECTED_TOK_SHA256, f"Tokenizer SHA mismatch: {tok_sha}"
    tok = AutoTokenizer.from_pretrained(str(args.tok_dir))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    packs_dir = args.work_dir / "packs"
    packs_dir.mkdir(parents=True, exist_ok=True)

    tr_ids, tr_msk, tr_meta = _pack_rows_untruncated(train_rows, tok, seq_len=args.seq_len, pad_id=pad_id, seed_prefix="train")
    va_ids, va_msk, va_meta = _pack_rows_untruncated(val_rows, tok, seq_len=args.seq_len, pad_id=pad_id, seed_prefix="val")

    for name, ids_a, msk_a, meta_a in (("train", tr_ids, tr_msk, tr_meta), ("val", va_ids, va_msk, va_meta)):
        d = packs_dir / name
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "input_ids.npy", ids_a)
        np.save(d / "loss_mask.npy", msk_a)
        (d / "meta.json").write_text(json.dumps(meta_a, indent=2) + "\n", encoding="utf-8", newline="\n")
        wm = {
            "split": name,
            "seq_len": args.seq_len,
            "pad_id": pad_id,
            "shape": list(ids_a.shape),
            "n_rows": int(ids_a.shape[0]),
            "unique_roots": len({m["dataset_root"] for m in meta_a}),
            "shifted_sup_tokens": int(msk_a[:, 1:].sum()),
            "prompt_tokens_chatml": sum(int(m["prompt_tok"]) for m in meta_a),
            "max_total_tok": max(int(m["total_tok"]) for m in meta_a),
            "input_ids_sha256": _sha256_file(d / "input_ids.npy"),
            "loss_mask_sha256": _sha256_file(d / "loss_mask.npy"),
            "meta_sha256": _sha256_file(d / "meta.json"),
        }
        (d / "manifest.json").write_text(json.dumps(wm, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    # Save val task bundle locally (never committed to git — only summary baselines committed!)
    (args.work_dir / "val_tasks.jsonl").write_text(
        "\n".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) for r in sorted(val_rows, key=lambda x: x["root_id"])) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Provenance-aware audit of the 286 dropped rows (optional local shard input)
    prov_audit = None
    if args.local_export_jsonl is not None and args.local_export_jsonl.is_file():
        prov_audit = audit_dropped_rows_provenance(
            local_shard_jsonl=args.local_export_jsonl,
            hf_rows=hf_rows,
            tr_by_id=tr_by_id,
        )

    split_manifest = {
        "schema": "distillfall.portsim_distill_01.split_manifest.v1",
        "pins": {
            "distillfall_commit": PINNED_DISTILLFALL_COMMIT,
            "hf_repo_id": PINNED_HF_REPO,
            "hf_revision": PINNED_HF_REV,
            "hf_shard_sha256": hf_sha,
            "portsim_solver_v1_sha256": FROZEN_SOLVER_V1_SHA256,
            "tokenizer_sha256": tok_sha,
        },
        "official_eval_tasks_50_status": "SEALED_NEVER_OPENED",
        "source_snapshot_rows": len(hf_rows),
        "source_snapshot_unique_roots": len(val_root_set | train_root_set),
        "source_snapshot_sup_tokens": EXPECTED_HF_SUP_TOKENS,
        "split_unit": "dataset_root (portsim:{quay}:w{week})",
        "train_roots": sorted(train_roots),
        "val_roots": sorted(val_roots),
        "disjointness_checks": {
            "root_overlap": len(train_root_set & val_root_set),
            "ship_schedule_sig_overlap": len(tr_sigs & va_sigs),
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "train_roots_count": len(train_roots),
            "val_roots_count": len(val_roots),
            "train_sup_tokens_chatml": int(tr_msk[:, 1:].sum()),
            "val_sup_tokens_chatml": int(va_msk[:, 1:].sum()),
        },
        "baselines_val": _summarize_baseline_sidecar(val_rows, "val_root_disjoint"),
        "baselines_train": _summarize_baseline_sidecar(train_rows, "train_root_disjoint"),
        "seq_len": args.seq_len,
        "truncation_count": 0,
    }

    args.receipt_dir.mkdir(parents=True, exist_ok=True)
    (args.receipt_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    if prov_audit is not None:
        (args.receipt_dir / "provenance_recovery_audit_286.json").write_text(json.dumps(prov_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_roots": len(train_roots),
        "val_roots": len(val_roots),
        "train_sup_tok": int(tr_msk[:, 1:].sum()),
        "val_sup_tok": int(va_msk[:, 1:].sum()),
        "tr_max_tok": max(int(m["total_tok"]) for m in tr_meta),
        "va_max_tok": max(int(m["total_tok"]) for m in va_meta),
        "baselines_val": split_manifest["baselines_val"],
        "prov_audit_recovered": prov_audit["provenance_verified_numeric_only_rows"] if prov_audit else None,
        "prov_audit_held_back": prov_audit["held_back_rows"] if prov_audit else None,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
