"""Real end-to-end replay, Pocket Goblin compaction, Rust ACP gate, and Dexy's NPU prefetch qualification.

Strictly respects split hygiene:
  - Uses ONLY rights-cleared `PG-RWS-03` `train` roots for admitted minimal repairs.
  - Loads `dev` and `held_out_test` project/root IDs into `SplitGuard` and proves blocked admission.
  - NEVER reads or opens the sealed confirmation cohort (`sealed_confirmation_96_roots.jsonl`).
  - Launches Dexy's XDNA2 NPU server (`0 MiB` discrete GPU VRAM) temporarily on a loopback port
    when `--run-npu` is set, verifies real dispatch + valid examples/hr + host RSS MiB, and
    cleanly terminates it before returning.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from .npu_prefetch import (
    DEFAULT_DEXYS_ROOT,
    DEFAULT_FLM_DIR,
    DEFAULT_MODELS_DIR,
    BoundedPrefetchWorker,
    call_openai_npu_endpoint,
    detect_npu_hardware,
    measure_process_rss_mib,
)
from .pgrws_adapter import gold_shortlist_target
from .repair_queue import (
    RepairLedgerPaths,
    SplitGuard,
    read_jsonl,
    replay_failures_schema_first,
    verify_and_record_repair,
)

DEFAULT_GOBLIN_BIN = Path(r"C:\Users\patri\.gemini\antigravity\scratch\MCPApps-recursive-ws\apps\pocket-goblin\target\debug\goblin-gdk.exe")
DEFAULT_RWS03_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging\pg-rws-03")


def _wait_health(base_url: str, timeout_s: float = 120.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(1.5)
    return False


def _run_real_npu_prefetch(
    repair_queue: Any,
    ledger: RepairLedgerPaths,
    *,
    model_key: str,
    port: int,
    max_items: int,
    goblin_bin: Path | None,
    loops: int = 2,
    tokenizer_dir: Path | None = None,
) -> dict[str, Any]:
    """Start Dexy's `npu_deli.openai_server` (0 MiB GPU VRAM), run bounded prefetch, stop cleanly."""
    engine_dir = DEFAULT_DEXYS_ROOT / "shared" / "xdna2-deli-engine"
    if not engine_dir.is_dir() or not DEFAULT_FLM_DIR.is_dir():
        return {"status": "unqualified_missing_runtime", "real_npu_dispatch": False}

    # Trim queue to max_items for bounded qualification
    repair_queue.pending = repair_queue.pending[:max_items]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(engine_dir)
    env["NPU_DELI_FLM_DIR"] = str(DEFAULT_FLM_DIR)
    env["NPU_DELI_MODELS_DIR"] = str(DEFAULT_MODELS_DIR)
    env["PYTHONUNBUFFERED"] = "1"

    log_path = ledger.root / "npu_server.log"
    base_url = f"http://127.0.0.1:{port}"
    model_label = f"{model_key}-npu"
    cmd = [
        sys.executable, "-u", "-m", "npu_deli.openai_server",
        "--model", model_key,
        "--loops", str(loops),
        "--mode", "fast",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if tokenizer_dir is not None and tokenizer_dir.is_dir():
        cmd.extend(["--tokenizer-dir", str(tokenizer_dir)])
    t_boot = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        try:
            ready = _wait_health(base_url, timeout_s=120.0)
            boot_s = round(time.perf_counter() - t_boot, 2)
            if not ready:
                return {
                    "status": "unqualified_server_failed_to_start",
                    "real_npu_dispatch": False,
                    "model_key": model_key,
                    "boot_s": boot_s,
                    "log_tail": log_path.read_text(encoding="utf-8", errors="replace")[-800:],
                }

            srv_rss_before = measure_process_rss_mib(proc.pid)

            def _call(prompt: str) -> dict[str, Any]:
                return call_openai_npu_endpoint(base_url, prompt, model=model_label, max_tokens=96, timeout_s=180.0)

            worker = BoundedPrefetchWorker(
                repair_queue,
                ledger,
                _call,
                backend_id=f"dexy_npu:{model_label}",
                max_queue_depth=max(4, max_items),
                goblin_bin=goblin_bin,
                worker_pid=proc.pid,
                real_npu_dispatch=True,
                gpu_vram_mib=0,
            )
            worker.start()
            # Simulate non-blocking learner polling between steps (learner NEVER waits mid-step!)
            poll_hits = 0
            poll_misses = 0
            deadline = time.time() + 300.0
            while time.time() < deadline and (worker._thread is not None and worker._thread.is_alive()):
                got = worker.pop_ready_nowait()
                if got is not None:
                    poll_hits += 1
                else:
                    poll_misses += 1
                time.sleep(0.5)
            # Drain any remaining items written right before exit
            while True:
                got = worker.pop_ready_nowait()
                if got is None:
                    break
                poll_hits += 1

            receipt = worker.stop()
            receipt["status"] = "qualified_dispatched" if receipt["dispatched"] > 0 and receipt["errors"] == 0 else "dispatched_with_errors"
            receipt["model_key"] = model_key
            receipt["boot_s"] = boot_s
            receipt["server_rss_mib_before"] = srv_rss_before
            receipt["server_rss_mib_after"] = measure_process_rss_mib(proc.pid)
            receipt["learner_poll_hits"] = poll_hits
            receipt["learner_poll_misses"] = poll_misses
            return receipt
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "runs" / "posttrain-01"))
    ap.add_argument("--rws03-dir", default=str(DEFAULT_RWS03_DIR))
    ap.add_argument("--goblin-bin", default=str(DEFAULT_GOBLIN_BIN))
    ap.add_argument("--run-npu", action="store_true")
    ap.add_argument("--npu-model", default="aleph-1b", choices=["aleph-1b", "nanbeige"])
    ap.add_argument("--npu-loops", type=int, default=2)
    ap.add_argument("--npu-tokenizer-dir", default="")
    ap.add_argument("--npu-port", type=int, default=18358)
    ap.add_argument("--npu-items", type=int, default=3)
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    ledger_dir = out_dir / "repair_ledger"
    if ledger_dir.exists():
        for fn in ledger_dir.glob("*.jsonl"):
            fn.unlink()
    ledger = RepairLedgerPaths(ledger_dir)
    goblin_bin = Path(args.goblin_bin) if args.goblin_bin else None
    rws_dir = Path(args.rws03_dir)

    train_rows = read_jsonl(rws_dir / "train_roots.jsonl")
    dev_rows = read_jsonl(rws_dir / "dev_roots.jsonl")
    test_rows = read_jsonl(rws_dir / "held_out_test_roots.jsonl")

    guard = SplitGuard(near_dup_jaccard=0.80)
    guard.add_protected_rows(dev_rows, "dev")
    guard.add_protected_rows(test_rows, "held_out_test")

    # Select 6 rights-cleared PG-RWS-03 `train` failures spanning schema-only + wrong-decision + abstention + stale trap
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in train_rows:
        by_fam.setdefault(str(r["family"]), []).append(r)

    ep_scope_fence = by_fam["scope_reversal"][0]
    ep_scope_wrong = by_fam["scope_reversal"][1]
    ep_abs_missed = by_fam["missing_rights_abstain"][0]
    ep_conflict = by_fam["equal_authority_conflict"][0]
    ep_stale = by_fam["stale_record_trap"][0]
    ep_worker = by_fam["bounded_worker_slice"][0]

    g_fence, _ = gold_shortlist_target(ep_scope_fence)
    stale_id = ep_stale["superseded_ids"][0]
    adm_abs_ids = [
        r["evidence_id"] for r in ep_conflict["evidence_records"]
        if r["evidence_id"] not in ep_conflict["superseded_ids"] and r["provenance"]["status"] == "active"
    ]
    wrong_scope_id = [
        r["evidence_id"] for r in ep_scope_wrong["evidence_records"]
        if r["evidence_id"] not in ep_scope_wrong["gold_evidence_ids"]
    ][0]

    selected_eps = [ep_scope_fence, ep_scope_wrong, ep_abs_missed, ep_conflict, ep_stale, ep_worker]
    failed_map = {
        # 1. Recoverable purely by schema-only repair (fenced JSON + trailing comma, RIGHT decision!)
        ep_scope_fence["root_id"]: (f'```json\n{json.dumps(g_fence)[:-1]},}}\n```', "malformed_output"),
        # 2..6. Unresolved by schema-only repair -> queued for background NPU teacher minimal repair
        ep_scope_wrong["root_id"]: (json.dumps({"decision": "select", "ranked_evidence_ids": [wrong_scope_id], "recommended_module": "rules"}), "wrong_decision"),
        ep_abs_missed["root_id"]: (json.dumps({"decision": "select", "ranked_evidence_ids": [], "recommended_module": "rules"}), "wrong_decision"),
        ep_conflict["root_id"]: (json.dumps({"decision": "select", "ranked_evidence_ids": adm_abs_ids[:1], "recommended_module": "rules"}), "wrong_decision"),
        ep_stale["root_id"]: (json.dumps({"decision": "select", "ranked_evidence_ids": [stale_id], "recommended_module": "rules"}), "unauthorized_citation"),
        ep_worker["root_id"]: ("I think we should check the worker slice carefully.", "malformed_output"),
    }

    replay_res = replay_failures_schema_first(
        selected_eps,
        failed_map,
        ledger,
        goblin_bin=goblin_bin,
        split_guard=guard,
        use_real_compaction=True,
    )

    # Also explicitly prove SplitGuard blocks a `dev` root from ever entering `admitted_repairs.jsonl`!
    dev_probe = dev_rows[0]
    dev_gold, _ = gold_shortlist_target(dev_probe)
    dev_block_rec = verify_and_record_repair(
        ledger,
        failure_id="guard_probe_dev0",
        ep=dev_probe,
        failed_raw="bad",
        failure_category="malformed_output",
        compacted_summary="",
        snapshot_revision=1,
        proposal_raw=json.dumps(dev_gold),
        repair_stage="schema_only",
        backend_id="guard_probe",
        backend_meta={"gpu_vram_mib": 0, "host_rss_mib": 0.0, "latency_s": 0.0},
        prompt_tokens=0,
        completion_tokens=0,
        split_guard=guard,
    )

    summary: dict[str, Any] = {
        "schema": "distillfall.replay_repair_qualification.v1",
        "verifier_backend": replay_res["verifier_backend"],
        "compacted_via_real_pocket_goblin": replay_res["compacted_via_real_pocket_goblin"],
        "schema_attempted": replay_res["schema_attempted"],
        "schema_fixed": replay_res["schema_fixed"],
        "queued_for_teacher_repair": replay_res["queued_for_teacher_repair"],
        "dev_contamination_probe_admitted": dev_block_rec["admitted"],
        "dev_contamination_probe_reason": dev_block_rec["reject_reason"],
        "npu_hardware": detect_npu_hardware(),
    }

    if args.run_npu:
        tok_dir = Path(args.npu_tokenizer_dir) if args.npu_tokenizer_dir else (
            Path(r"D:\aleph-11b-eval\npu_tokenizer_chatml") if args.npu_model == "aleph-1b" else None
        )
        npu_receipt = _run_real_npu_prefetch(
            replay_res["queue"],
            ledger,
            model_key=args.npu_model,
            port=args.npu_port,
            max_items=args.npu_items,
            goblin_bin=goblin_bin,
            loops=args.npu_loops,
            tokenizer_dir=tok_dir,
        )
        summary["npu_prefetch_receipt"] = npu_receipt
        (out_dir / "npu_prefetch_receipt.json").write_text(json.dumps(npu_receipt, indent=2) + "\n", encoding="utf-8")

    # Separate receipt counts
    summary["ledger_counts"] = {
        name: len(read_jsonl(getattr(ledger, name)))
        for name in ("failures", "repairs", "backends", "verifier_receipts", "token_accounting", "admitted_repairs", "rejected_repairs")
    }
    (out_dir / "replay_repair_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
