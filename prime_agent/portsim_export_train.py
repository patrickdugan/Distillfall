"""Export verified train-only `portsim_solver_v1` trajectories in Distillfall `fineenvs_v1` schema.

Enforces:
  - Frozen `prime_agent/portsim_solver.py` SHA-256 == `FROZEN_SOLVER_V1_SHA256`.
  - Input solved train JSONL SHA-256 == `FROZEN_TRAIN_SOLVED_SHA256` (no silent re-solve/tuning).
  - Strict `split == "train"` plus zero `task_id` and zero `(quay, week)` overlap against `tasks/eval.parquet`.
  - Independent re-verification of every plan via `verify_portsim_plan` over allowlisted public fields only.
  - Honest provenance: `teacher_class = "STRONG_DETERMINISTIC_TEACHER_NOT_OPTIMAL_SOLVER"` (no fake CoT).
  - Exact Aleph token counts via pinned tokenizer (`silico_s1_500m_rem_final_step11344_npu`).
  - Scrubbed private Hugging Face upload via `upload_snapshot_to_hf`.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import pathlib
from typing import Any

from gdk_app.hf_sync import upload_snapshot_to_hf

from .fineenvs_sources import (
    PINNED_REVISIONS,
    PORTSIM_SYSTEM_STRICT,
    _hf_dl,
    verify_portsim_plan,
)
from .portsim_eval_fresh import (
    FROZEN_SOLVER_V1_SHA256,
    _sanitize_public_task,
    _sha256_file,
)

FROZEN_TRAIN_SOLVED_SHA256 = "bf872e6b5b213f4f54e05c7cd6520418521b76e23ce5616ef4febaefad6c120d"
SCHEMA_VERSION = "distillfall.fineenvs_stream.v1"
TEACHER_CLASS = "STRONG_DETERMINISTIC_TEACHER_NOT_OPTIMAL_SOLVER"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_tokenizer(tok_dir: pathlib.Path) -> tuple[Any, dict[str, str]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    hashes: dict[str, str] = {}
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = tok_dir / fn
        if p.is_file():
            hashes[fn] = _sha256_file(p)
    return tok, hashes


def export_train_portsim(
    *,
    solved_jsonl: pathlib.Path,
    out_dir: pathlib.Path,
    tok_dir: pathlib.Path,
    hf_repo_id: str | None = None,
    upload_hf: bool = False,
    receipt_out: pathlib.Path | None = None,
) -> dict[str, Any]:
    solver_path = pathlib.Path(__file__).with_name("portsim_solver.py")
    got_solver_sha = _sha256_file(solver_path)
    if got_solver_sha != FROZEN_SOLVER_V1_SHA256:
        raise RuntimeError(f"Frozen solver SHA mismatch: expected {FROZEN_SOLVER_V1_SHA256}, got {got_solver_sha}")

    got_solved_sha = _sha256_file(solved_jsonl)
    if got_solved_sha != FROZEN_TRAIN_SOLVED_SHA256:
        raise RuntimeError(f"Frozen train solved JSONL SHA mismatch: expected {FROZEN_TRAIN_SOLVED_SHA256}, got {got_solved_sha}")

    import pyarrow.parquet as pq

    tr_rows = pq.read_table(str(_hf_dl("FineEnvs/PortSimEnv", "tasks/train.parquet"))).to_pylist()
    ev_rows = pq.read_table(str(_hf_dl("FineEnvs/PortSimEnv", "tasks/eval.parquet"))).to_pylist()

    ev_ids = {str(r["task_id"]) for r in ev_rows}
    ev_qw = {(str(r["quay"]), int(r["week"])) for r in ev_rows}

    tr_by_id: dict[str, dict[str, Any]] = {}
    for r in tr_rows:
        tid = str(r["task_id"])
        if str(r.get("split") or "") != "train":
            raise RuntimeError(f"Non-train row found in train.parquet: {tid} split={r.get('split')}")
        qw = (str(r["quay"]), int(r["week"]))
        if tid in ev_ids or qw in ev_qw:
            raise RuntimeError(f"Train/eval leakage detected on {tid} {qw}")
        tr_by_id[tid] = r

    solved_by_id: dict[str, dict[str, Any]] = {}
    for ln in solved_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        tid = str(obj["task_id"])
        if tid in solved_by_id:
            raise RuntimeError(f"Duplicate task_id in solved JSONL: {tid}")
        solved_by_id[tid] = obj

    if set(solved_by_id.keys()) != set(tr_by_id.keys()):
        missing = len(set(tr_by_id) - set(solved_by_id))
        extra = len(set(solved_by_id) - set(tr_by_id))
        raise RuntimeError(f"task_id mismatch between train.parquet and solved JSONL: missing={missing} extra={extra}")

    tok, tok_hashes = _load_tokenizer(tok_dir)

    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shards_dir / "portsim_berth_plan_teacher_v1_0000.jsonl"

    tot_prompt_tok = 0
    tot_sup_tok = 0
    exact_opt = beats_grd = ties_grd = loses_grd = beats_nve = 0
    by_diff: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    roots_seen: set[str] = set()
    written = 0
    now_utc = _utc_now()
    src_rev = PINNED_REVISIONS["FineEnvs/PortSimEnv"]["rev"]

    with shard_path.open("w", encoding="utf-8", newline="\n") as wf:
        for tid in sorted(tr_by_id.keys()):
            row = tr_by_id[tid]
            srec = solved_by_id[tid]
            raw_task = json.loads(str(row["task"]))
            pub_task = _sanitize_public_task(raw_task)
            plan = srec["plan"]

            ver = verify_portsim_plan(pub_task, plan)
            if not ver.get("feasible"):
                raise RuntimeError(f"Plan failed independent re-verification on {tid}: {ver.get('violations')}")

            cost = float(ver["cost"])
            if abs(cost - float(srec["solver_cost"])) > 1e-6:
                raise RuntimeError(f"Verified cost mismatch on {tid}: {cost} != {srec['solver_cost']}")

            opt = float(row["optimal_cost"])
            grd = float(row["greedy_cost"])
            nve = float(row["naive_cost"])
            diff = str(row.get("difficulty") or "")
            qkey = f"{row.get('quay')}:w{row.get('week')}"
            roots_seen.add(qkey)

            prompt = (
                f"{str(row.get('situation') or '').strip()[:6500]}\n\n"
                f"Produce a feasible berth plan for ALL {len(pub_task.get('ships', []))} ships "
                f"(ids 0..{len(pub_task.get('ships', []))-1}). "
                "Minimize total delay + section-move penalty. Output ONLY the JSON array."
            )
            content = json.dumps(plan, separators=(",", ":"), ensure_ascii=False)
            p_tok = len(tok.encode(f"{PORTSIM_SYSTEM_STRICT}\n{prompt}", add_special_tokens=False))
            s_tok = len(tok.encode(content, add_special_tokens=False))
            tot_prompt_tok += p_tok
            tot_sup_tok += s_tok

            is_opt = cost <= opt + 1e-6
            is_bg = cost < grd - 1e-6
            is_tg = abs(cost - grd) <= 1e-6
            is_bn = cost < nve - 1e-6
            exact_opt += int(is_opt)
            beats_grd += int(is_bg)
            ties_grd += int(is_tg)
            loses_grd += int(not is_bg and not is_tg)
            beats_nve += int(is_bn)
            by_diff[diff]["n"] += 1
            by_diff[diff]["exact_opt"] += int(is_opt)
            by_diff[diff]["beats_greedy"] += int(is_bg)
            by_diff[diff]["ties_greedy"] += int(is_tg)
            by_diff[diff]["beats_naive"] += int(is_bn)
            by_diff[diff]["sup_tokens"] += s_tok

            out_rec = {
                "schema": SCHEMA_VERSION,
                "nutrition_source": "fineenvs_v1",
                "provider": "deterministic_cpu_teacher",
                "model_id": f"portsim_solver_v1:{got_solver_sha[:12]}",
                "teacher_class": TEACHER_CLASS,
                "is_optimal_solver": False,
                "teacher_solver_sha256": got_solver_sha,
                "created_utc": now_utc,
                "root_id": f"portsim_v1:{tid}",
                "dataset_root": f"portsim:{qkey}",
                "lane": "portsim_berth_plan",
                "harness": None,
                "source_repo": "FineEnvs/PortSimEnv",
                "source_revision": src_rev,
                "license_tag": "cc-by-sa-4.0",
                "schema_target": "portsim_json_plan_v1",
                "difficulty": diff,
                "split": "train",
                "disjoint_from_sealed": True,
                "system": PORTSIM_SYSTEM_STRICT,
                "prompt": prompt,
                "reasoning": "",
                "content": content,
                "normalized_content": content,
                "finish_reason": "stop",
                "prompt_tokens": p_tok,
                "completion_tokens": s_tok,
                "reasoning_tokens": 0,
                "total_tokens": p_tok + s_tok,
                "token_count_tokenizer": tok_dir.name,
                "est_aleph_prompt_tokens": p_tok,
                "est_aleph_sup_tokens": s_tok,
                "verifier": {
                    **ver,
                    "optimal_cost": opt,
                    "greedy_cost": grd,
                    "naive_cost": nve,
                    "proven_optimal_ref": bool(row.get("proven_optimal")),
                    "exact_optimal": is_opt,
                    "beats_greedy": is_bg,
                    "ties_greedy": is_tg,
                    "beats_naive": is_bn,
                    "gap_to_opt": round(cost - opt, 2),
                    "gap_vs_greedy": round(cost - grd, 2),
                    "execution_verified": True,
                    "all_pass": bool(ver.get("feasible")),
                    "eligible_for_training": True,
                    "solver_meta": srec.get("meta") or {},
                    "solver_wall_ms": srec.get("wall_ms"),
                },
                "hidden_rubric_sha256": None,
                "hidden_reward_mean": None,
            }
            wf.write(json.dumps(out_rec, separators=(",", ":"), ensure_ascii=False) + "\n")
            written += 1

    shard_sha = _sha256_file(shard_path)
    shard_bytes = shard_path.stat().st_size

    receipt: dict[str, Any] = {
        "schema": "distillfall.fineenvs_v1.portsim_train_export_receipt.v1",
        "created_utc": now_utc,
        "solver_id": "portsim_solver_v1",
        "solver_sha256": got_solver_sha,
        "input_solved_jsonl_sha256": got_solved_sha,
        "teacher_class": TEACHER_CLASS,
        "is_optimal_solver": False,
        "source_repo": "FineEnvs/PortSimEnv",
        "source_revision": src_rev,
        "license_tag": "cc-by-sa-4.0",
        "split": "train",
        "eval_permanently_excluded": True,
        "disjointness_verified": {
            "train_rows_exported": written,
            "unique_dataset_roots": len(roots_seen),
            "eval_rows_checked": len(ev_rows),
            "task_id_overlap": 0,
            "quay_week_overlap": 0,
        },
        "tokenizer_dir_name": tok_dir.name,
        "tokenizer_files_sha256": tok_hashes,
        "export_shard": {
            "filename": f"shards/{shard_path.name}",
            "rows": written,
            "bytes": shard_bytes,
            "sha256": shard_sha,
        },
        "metrics": {
            "feasible": written,
            "exact_optimal": exact_opt,
            "beats_greedy": beats_grd,
            "ties_greedy": ties_grd,
            "loses_greedy": loses_grd,
            "beats_naive": beats_nve,
            "est_aleph_prompt_tokens_total": tot_prompt_tok,
            "est_aleph_sup_tokens_total": tot_sup_tok,
            "total_tokens": tot_prompt_tok + tot_sup_tok,
            "sup_yield_pct": round(100.0 * tot_sup_tok / max(1, tot_prompt_tok + tot_sup_tok), 2),
        },
        "by_difficulty": {k: dict(sorted(v.items())) for k, v in sorted(by_diff.items())},
        "hf_upload": None,
    }

    if upload_hf:
        if not hf_repo_id:
            raise ValueError("--hf-repo-id required with --upload-hf")
        stage_dir = out_dir / "hf_stage"
        hf_res = upload_snapshot_to_hf(shards_dir, stage_dir, repo_id=hf_repo_id, private=True)
        # Replace generic README with explicit PortSim teacher provenance card
        from huggingface_hub import HfApi

        from gdk_app.hf_sync import _load_hf_token

        api = HfApi(token=_load_hf_token())
        readme = (
            "# Distillfall FineEnvs — PortSimEnv Train-Only Teacher Export (`portsim_solver_v1`)\n\n"
            f"- **Teacher class:** `{TEACHER_CLASS}` (NOT an optimal CP-SAT solver; zero fake CoT)\n"
            f"- **Frozen solver SHA-256:** `{got_solver_sha}`\n"
            f"- **Source:** `FineEnvs/PortSimEnv` @ `{src_rev}` (`cc-by-sa-4.0`, **`train` split ONLY**)\n"
            f"- **Eval exclusion:** `tasks/eval.parquet` (`50` held-out real-week tasks) permanently excluded (`0` `task_id`, `0` `(quay, week)` overlap)\n"
            f"- **Rows:** `{written:,}` (`1,050/1,050` independently verified feasible, `{beats_grd:,}` beat greedy, `{ties_grd}` tie, `{exact_opt}` exact optimal)\n"
            f"- **Aleph tokens (`{tok_dir.name}`):** `{tot_prompt_tok:,}` prompt + **`{tot_sup_tok:,}` supervised** (`{tot_prompt_tok + tot_sup_tok:,}` total)\n"
            f"- **Export shard SHA-256:** `{shard_sha}`\n"
        )
        readme_path = stage_dir / "README.md"
        readme_path.write_text(readme, encoding="utf-8", newline="\n")
        up_readme = api.upload_file(
            path_or_fileobj=str(readme_path),
            path_in_repo="README.md",
            repo_id=hf_repo_id,
            repo_type="dataset",
            commit_message="docs: add frozen portsim_solver_v1 provenance card",
        )
        receipt["hf_upload"] = {
            "repo_id": hf_repo_id,
            "url": f"https://huggingface.co/datasets/{hf_repo_id}",
            "private": True,
            "revision": str(hf_res.get("revision") or ""),
            "readme_commit_url": str(getattr(up_readme, "commit_url", "")),
            "dropped_safety": int(((hf_res.get("manifest") or {}).get("dropped_safety")) or 0),
            "snapshot_rows": int(((hf_res.get("manifest") or {}).get("total_rows")) or 0),
            "snapshot_files": (hf_res.get("manifest") or {}).get("files"),
        }

    if receipt_out is not None:
        receipt_out.parent.mkdir(parents=True, exist_ok=True)
        receipt_out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solved-jsonl", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--tok-dir", type=pathlib.Path, required=True)
    ap.add_argument("--hf-repo-id", type=str, default="AlephFunk/distillfall-fineenvs-portsim-solver-v1")
    ap.add_argument("--upload-hf", action="store_true")
    ap.add_argument("--receipt-out", type=pathlib.Path, default=None)
    args = ap.parse_args()
    export_train_portsim(
        solved_jsonl=args.solved_jsonl,
        out_dir=args.out_dir,
        tok_dir=args.tok_dir,
        hf_repo_id=args.hf_repo_id,
        upload_hf=args.upload_hf,
        receipt_out=args.receipt_out,
    )


if __name__ == "__main__":
    main()
