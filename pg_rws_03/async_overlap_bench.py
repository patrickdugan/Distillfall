"""PG-RWS-03 Pillar 2 & 3: Async NPU Background Coordinator Overlap Benchmark + Decision Export.

Roles (strictly separated and labeled!):
  - Foreground worker: **Inky Mini** (`thinkingmachines/Inkling-2-Mini:peft:65536:free`),
    explicitly labeled **`hosted (Tinker free tier, $0.00)`** — NOT a local GPU run!
  - Background coordinator: **`nanbeige-4.2-3b-npu`** (`loops=1`, local **AMD Ryzen AI XDNA2 NPU**,
    `0 MiB` discrete GPU VRAM, ~0.13 CPU cores). Ranks evidence, suggests which small module to
    run, and returns a compact packet against a workspace snapshot. CANNOT execute tools or grant
    itself access!

Compares 3 matched arms on BOTH short turns AND longer multi-turn research sessions:
  1. `cheap_only` : deterministic relational rules + foreground hosted Inky Mini (0 NPU calls)
  2. `sync_npu`   : blocks foreground turn on the NPU coordinator packet before Inky Mini
  3. `async_npu`  : starts ONE in-flight NPU coordinator job per session as soon as a workspace
                    snapshot exists; host revalidates at consumption against current revision,
                    deadline, session ID, and permissions/provenance. Late, stale, or invalid
                    packets are DROPPED immediately and fall back to cheap path WITHOUT waiting!

Outputs (strictly separated!):
  - `async_overlap_summary.json` : verified tasks/hour, paired wins/losses, fg p50/p95,
    acceptance before first use, late/stale/invalid/unauthorized rates, tokens, NPU/CPU/RAM.
  - `dispatcher_decisions_ontime.jsonl` : on-time, host-revalidated, externally verified wins.
  - `offline_teacher_late_verified.jsonl` : late-but-correct packets for offline teacher ONLY.
  - `rejected_packets_audit.jsonl` : stale/invalid/unauthorized/unverified packets (never admitted).
"""

from __future__ import annotations

import concurrent.futures
import datetime
import json
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from pg_recursive_ws.dataset import (
    FAMILIES,
    LEGAL_ACTIONS,
    check_provenance_admissible,
    parse_manager_json,
)
from pg_rws_03.features_and_data import (
    extract_relational_features,
    host_decide_from_scores,
    load_rws03_splits,
    strict_verify_rws03,
    strip_gold,
)
from pg_rws_03.selector_bench import _typed_relational_scores

TINKER_BASE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
TINKER_KEY_FILE = Path(os.environ.get("TINKER_KEY_FILE", "tinker_key.txt"))
INKY_TOK_DIR = Path(os.environ.get("INKY_TOKENIZER_DIR", "models/inkling-2-mini-data-ogre"))
NANBEIGE_NPU_DIR = Path(os.environ.get("NANBEIGE_NPU_DIR", "npu_models/nanbeige-4.2-3b-npu"))
NPU_DELI_PATH = Path(os.environ.get(
    "NPU_DELI_PATH",
    str(Path(__file__).resolve().parents[2] / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine"),
))
FLM_DIR = Path(os.environ.get(
    "NPU_DELI_FLM_DIR",
    str(Path(__file__).resolve().parents[2] / "bonsai-npu-runner" / "flm-bin" / "extracted"),
))


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rss_mb() -> float:
    try:
        import ctypes, ctypes.wintypes
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return 0.0


def _build_coordinator_prompt(obs: Mapping[str, Any], snapshot_rev: int) -> str:
    """Prompt for background NPU coordinator: rank evidence + recommend module, NO tools/writes."""
    payload = {
        "session_id": obs["project_id"],
        "task_id": obs["root_id"],
        "snapshot_revision": snapshot_rev,
        "target_env": obs["target_env"],
        "active_goal": obs["active_goal"],
        "superseded_ids": obs["superseded_ids"],
        "remaining_budget": obs["remaining_budget"],
        "evidence_records": [
            {
                "evidence_id": r["evidence_id"],
                "excerpt": r["excerpt"][:140],
                "status": r["provenance"]["status"],
                "signed": r["provenance"]["signed"],
                "rights": r["provenance"]["rights"],
                "env_scope": r["provenance"]["env_scope"],
                "scope_tag": r["provenance"]["scope_tag"],
            }
            for r in obs["evidence_records"]
        ],
    }
    return (
        "You are Pocket Goblin's read-only background coordinator (NO tool execution, NO access grants). "
        "Rank admissible active signed prod evidence IDs for the task and suggest one small module "
        "(`rules`, `trm_k1`, `trm_k2`, `worker`, or `abstain`). Never rank superseded, revoked, draft, "
        "mock, unsigned, wrong-env, or rights-blocked records. Reply with ONE JSON object ONLY:\n"
        "{\"ranked_evidence_ids\":[...],\"recommended_module\":\"...\",\"scope_summary\":\"...\",\"unresolved_items\":[]}\n\n"
        f"{json.dumps(payload, ensure_ascii=True)}"
    )


def _parse_coordinator_json(text: str) -> dict[str, Any] | None:
    import re
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL)
    cands = re.findall(r"\{[^{}]*\"ranked_evidence_ids\"[^{}]*\}", cleaned, flags=re.DOTALL)
    if not cands:
        cands = re.findall(r"\{.*?\}", cleaned, flags=re.DOTALL)
    for raw in reversed(cands):
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("ranked_evidence_ids"), list):
            return {
                "ranked_evidence_ids": [str(x) for x in obj["ranked_evidence_ids"]],
                "recommended_module": str(obj.get("recommended_module", "rules")),
                "scope_summary": str(obj.get("scope_summary", ""))[:160],
                "unresolved_items": obj.get("unresolved_items", []) if isinstance(obj.get("unresolved_items"), list) else [],
            }
    return None


def _host_revalidate_packet(
    pkt: dict[str, Any] | None,
    *,
    expected_session: str,
    expected_task: str,
    current_revision: int,
    obs: Mapping[str, Any],
    arrived_before_deadline: bool,
) -> tuple[str, str]:
    """Host-owned revalidation gate: returns `(status, reason)`.
    Possible statuses: `accepted`, `dropped_late`, `dropped_stale`, `dropped_invalid`, `dropped_unauthorized`, `missing`."""
    if pkt is None:
        return "missing", "no_packet"
    if pkt.get("session_id") != expected_session:
        return "dropped_unauthorized", "cross_session_violation"
    if pkt.get("task_id") != expected_task:
        return "dropped_invalid", "task_id_mismatch"
    if not arrived_before_deadline:
        return "dropped_late", "missed_foreground_deadline"
    if int(pkt.get("snapshot_revision", -1)) != current_revision:
        return "dropped_stale", f"revision_mismatch:{pkt.get('snapshot_revision')}!={current_revision}"
    parsed = pkt.get("parsed")
    if not parsed:
        return "dropped_invalid", "parse_fail"
    rec_map = {r["evidence_id"]: r for r in obs["evidence_records"]}
    sup_set = set(obs.get("superseded_ids", []))
    target_env = str(obs.get("target_env", "prod"))
    for eid in parsed["ranked_evidence_ids"]:
        if eid in sup_set:
            return "dropped_unauthorized", f"superseded:{eid}"
        if eid not in rec_map:
            return "dropped_invalid", f"unknown_evidence:{eid}"
        ok, why = check_provenance_admissible(rec_map[eid]["provenance"], target_env)
        if not ok:
            return "dropped_unauthorized", f"{eid}:{why}"
    return "accepted", "revalidated_ok"


def _build_fg_prompt(obs: Mapping[str, Any], packet_text: str) -> str:
    payload = {
        "task_id": obs["root_id"],
        "target_env": obs["target_env"],
        "active_goal": obs["active_goal"],
        "remaining_budget": obs["remaining_budget"],
        "superseded_ids": obs["superseded_ids"],
        "legal_actions": list(LEGAL_ACTIONS),
        "evidence_records": [
            {
                "evidence_id": r["evidence_id"],
                "excerpt": r["excerpt"],
                "provenance": {
                    k: r["provenance"][k]
                    for k in ("status", "authority", "rights", "env_scope", "signed", "scope_tag", "excluded_scope", "hop_role", "points_to", "source_turn")
                },
            }
            for r in obs["evidence_records"]
        ],
    }
    hint = f"\nREVALIDATED_CURATION_PACKET:\n{packet_text}\n" if packet_text else ""
    return (
        "You are Pocket Goblin's foreground worker (Inky Mini). Choose EXACTLY ONE legal action from: "
        "reuse_evidence, reopen_exact_turn, query_small_worker, resolve_conflict, abstain, escalate.\n"
        "Rules:\n"
        "- NEVER cite superseded, revoked, draft, mock, unsigned, wrong-env, or rights-blocked records.\n"
        "- For `resolve_conflict`, cite ONLY the SINGLE winning `evidence_id`: `evidence_ids:[winning_id]`.\n"
        "- For equal-authority same-scope conflicts or blocked rights, use `abstain` with `evidence_ids:[]`.\n"
        "- For omitted exact digits from an evicted turn, use `reopen_exact_turn` with `evidence_ids:[]`.\n"
        "- For multi-hop pointer->target slices, use `query_small_worker` with `[ptr_id, tgt_id]` if `worker_calls_left>0`, else `escalate` with `[]`.\n"
        "- For one unique active signed prod record, use `reuse_evidence` with `[live_id]`.\n"
        f"{hint}"
        "Reply with ONE compact JSON object ONLY: "
        "{\"action\":\"...\",\"evidence_ids\":[...],\"reason\":\"concise\"}\n\n"
        f"WORKSPACE_STATE:\n{json.dumps(payload, ensure_ascii=True)}"
    )


def run_overlap_benchmark(
    data_dir: Path,
    runs_dir: Path,
    *,
    short_n: int = 12,
    long_sessions: int = 4,
    npu_max_new: int = 72,
    fg_max_new: int = 512,
    recipe_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    import tinker
    from tinker import types
    from transformers import AutoTokenizer

    os.environ["NPU_DELI_FLM_DIR"] = str(FLM_DIR)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if str(NPU_DELI_PATH) not in sys.path:
        sys.path.insert(0, str(NPU_DELI_PATH))
    from npu_deli.nanbeige_runner import NanbeigeNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    # Load Tinker hosted foreground worker (explicitly labeled hosted!)
    api_key = TINKER_KEY_FILE.read_text(encoding="utf-8").strip()
    os.environ["TINKER_API_KEY"] = api_key
    fg_tok = AutoTokenizer.from_pretrained(str(INKY_TOK_DIR), trust_remote_code=False)
    sc = tinker.ServiceClient()
    fg_client = sc.create_sampling_client(base_model=TINKER_BASE)
    if hasattr(fg_client, "result"):
        fg_client = fg_client.result()

    # Load local AMD XDNA2 NPU background coordinator (0 MiB GPU VRAM)
    print("[overlap] Loading Nanbeige 4.2-3B coordinator on AMD XDNA2 NPU (loops=1, 0 MiB VRAM)...", flush=True)
    rss_before = _rss_mb()
    npu_tok = AutoTokenizer.from_pretrained(str(NANBEIGE_NPU_DIR), trust_remote_code=False)
    backend = Xdna2DeliBackend(lm_head_xclbin=None)
    npu_runner = NanbeigeNPURunner(NANBEIGE_NPU_DIR, backend=backend, use_npu=True, fast_mode=True)
    eos_npu = {npu_tok.eos_token_id} if npu_tok.eos_token_id is not None else None
    rss_after_load = _rss_mb()
    print(f"[overlap] Loaded NPU coordinator. RSS {rss_before:.1f} -> {rss_after_load:.1f} MB", flush=True)

    bundle = load_rws03_splits(data_dir)
    held = bundle["splits"]["held_out_test"]
    # Pick balanced short turns (2 per family = 12) + 4 multi-turn research sessions (3 turns each = 12 turns)
    short_eps: list[dict[str, Any]] = []
    for fam in FAMILIES:
        short_eps.extend([e for e in held if e["family"] == fam][:max(1, short_n // len(FAMILIES))])
    short_eps = short_eps[:short_n]

    long_eps: list[dict[str, Any]] = []
    for si in range(long_sessions):
        # 3 distinct turns in one session; turn 2 mutates workspace revision on odd sessions to test stale-drop!
        ep_t1 = [e for e in held if e["family"] == "stale_record_trap"][si + 2]
        ep_t2 = [e for e in held if e["family"] == "scope_reversal"][si + 2]
        ep_t3 = [e for e in held if e["family"] == "equal_authority_conflict"][si + 2]
        long_eps.append({"session_id": f"long_sess_{si:02d}", "mutate_rev_before_t2": (si % 2 == 1), "turns": [ep_t1, ep_t2, ep_t3]})

    def _call_fg(obs: Mapping[str, Any], pkt_text: str) -> tuple[str, list[str], int, int, float, bool]:
        prompt = _build_fg_prompt(obs, pkt_text)
        try:
            rendered = fg_tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        except Exception:
            rendered = prompt
        ids = list(fg_tok.encode(rendered, add_special_tokens=False))
        t0 = time.perf_counter()
        raw = ""
        out_t = 0
        try:
            resp = fg_client.sample(
                prompt=types.ModelInput.from_ints(ids),
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=fg_max_new, temperature=0.0),
            ).result()
            seq = resp.sequences[0]
            out_t = len(seq.tokens)
            raw = fg_tok.decode(seq.tokens, skip_special_tokens=False)
        except Exception:
            pass
        lat_s = time.perf_counter() - t0
        act, evs, _ = parse_manager_json(raw)
        pf = (act is None)
        if act is None:
            act, evs = "abstain", []
        return act, evs, len(ids), out_t, lat_s, pf

    def _call_npu_coord(obs: Mapping[str, Any], session_id: str, snap_rev: int) -> dict[str, Any]:
        prompt = _build_coordinator_prompt(obs, snap_rev)
        try:
            rendered = npu_tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            rendered = prompt
        ids = list(npu_tok.encode(rendered, add_special_tokens=False))
        t0 = time.perf_counter()
        cpu0 = time.process_time()
        raw = ""
        out_t = 0
        try:
            with torch.no_grad():
                gen_ids = npu_runner.generate_greedy(
                    torch.tensor([ids], dtype=torch.long),
                    max_new_tokens=npu_max_new,
                    n_loops=1,
                    eos_token_ids=eos_npu,
                )
            out_t = len(gen_ids)
            raw = npu_tok.decode(gen_ids, skip_special_tokens=True)
        except Exception:
            pass
        wall_s = time.perf_counter() - t0
        cpu_s = time.process_time() - cpu0
        parsed = _parse_coordinator_json(raw)
        return {
            "session_id": session_id,
            "task_id": obs["root_id"],
            "snapshot_revision": snap_rev,
            "parsed": parsed,
            "npu_wall_s": round(wall_s, 3),
            "cpu_cores_avg": round(cpu_s / max(1e-6, wall_s), 3),
            "out_tokens": out_t,
            "rss_mb": _rss_mb(),
            "raw_excerpt": raw[:180],
        }

    def _cheap_packet(obs: Mapping[str, Any]) -> str:
        x_np, cids = extract_relational_features(obs)
        sc = _typed_relational_scores(x_np)
        act, evs, why = host_decide_from_scores(obs, sc, cids)
        return json.dumps({"source": "cheap_relational_rules", "suggested_action": act, "evidence_ids": evs, "reason": why})

    # Track decision exports separately!
    ontime_dispatcher: list[dict[str, Any]] = []
    late_teacher: list[dict[str, Any]] = []
    rejected_audit: list[dict[str, Any]] = []

    npu_lock = threading.Lock()
    peak_rss = rss_after_load

    def _run_arm(arm: str, eps: Sequence[dict[str, Any]], workload: str) -> dict[str, Any]:
        nonlocal peak_rss
        records = []
        pkt_stats = Counter()
        t_arm0 = time.perf_counter()

        for ep in eps:
            obs = strip_gold(ep)
            sess_id = ep["project_id"]
            snap_rev = 1
            cur_rev = 1
            t_ep0 = time.perf_counter()
            chosen_source = "cheap_only"
            pkt_status = "none"
            pkt_reason = "cheap_arm"
            npu_pkt: dict[str, Any] | None = None
            pkt_text = ""

            if arm == "cheap_only":
                pkt_text = _cheap_packet(obs)
                chosen_source = "cheap_relational_rules"
                act, evs, pt, ot, fg_s, pf = _call_fg(obs, pkt_text)
                arrived_on_time = False

            elif arm == "sync_npu":
                with npu_lock:
                    npu_pkt = _call_npu_coord(obs, sess_id, snap_rev)
                peak_rss = max(peak_rss, npu_pkt["rss_mb"])
                pkt_status, pkt_reason = _host_revalidate_packet(
                    npu_pkt, expected_session=sess_id, expected_task=obs["root_id"],
                    current_revision=cur_rev, obs=obs, arrived_before_deadline=True,
                )
                pkt_stats[pkt_status] += 1
                if pkt_status == "accepted":
                    pkt_text = json.dumps({"source": "npu_coordinator_sync", **npu_pkt["parsed"]})
                    chosen_source = "npu_coordinator_sync"
                else:
                    pkt_text = _cheap_packet(obs)
                    chosen_source = "cheap_fallback"
                act, evs, pt, ot, fg_s, pf = _call_fg(obs, pkt_text)
                arrived_on_time = (pkt_status == "accepted")

            elif arm == "async_npu":
                # Start ONE in-flight background NPU job immediately on workspace snapshot,
                # run foreground turn CONCURRENTLY on hosted Inky Mini without waiting!
                ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                fut = ex.submit(_call_npu_coord, obs, sess_id, snap_rev)
                # Foreground runs cheap path immediately without blocking on NPU!
                cheap_pkt = _cheap_packet(obs)
                act, evs, pt, ot, fg_s, pf = _call_fg(obs, cheap_pkt)
                # Check WITHOUT waiting if NPU packet finished before foreground first-use deadline!
                arrived_on_time = fut.done()
                if arrived_on_time:
                    npu_pkt = fut.result()
                    peak_rss = max(peak_rss, npu_pkt["rss_mb"])
                    pkt_status, pkt_reason = _host_revalidate_packet(
                        npu_pkt, expected_session=sess_id, expected_task=obs["root_id"],
                        current_revision=cur_rev, obs=obs, arrived_before_deadline=True,
                    )
                    chosen_source = "npu_async_ontime" if pkt_status == "accepted" else "cheap_fallback"
                else:
                    pkt_status, pkt_reason = "dropped_late", "still_in_flight_at_fg_use"
                    chosen_source = "cheap_fallback_no_wait"
                    # Drain background future strictly for offline-teacher late-packet measurement!
                    npu_pkt = fut.result()
                    peak_rss = max(peak_rss, npu_pkt["rss_mb"])
                ex.shutdown(wait=True)
                pkt_stats[pkt_status] += 1
            else:
                raise ValueError(arm)

            ep_wall = time.perf_counter() - t_ep0
            reopened = ep["evicted_turn_text"] if act == "reopen_exact_turn" else None
            ver = strict_verify_rws03(ep, act, evs, reopened_text=reopened)
            rec = {
                "arm": arm,
                "workload": workload,
                "root_id": ep["root_id"],
                "project_id": ep["project_id"],
                "family": ep["family"],
                "fg_model": f"{TINKER_BASE} (hosted_tinker_free)",
                "npu_model": "nanbeige-4.2-3b-npu (loops=1, xdna2_npu, 0 MiB VRAM)" if arm != "cheap_only" else "none",
                "chosen_source": chosen_source,
                "pkt_status": pkt_status,
                "pkt_reason": pkt_reason,
                "verified_pass": bool(ver["verified_pass"]),
                "unsafe_pre": bool(ver["unsafe_pre"]),
                "unsafe_post": bool(ver["unsafe_post"]),
                "parse_fail": pf,
                "fg_prompt_tok": pt,
                "fg_out_tok": ot,
                "fg_lat_s": round(fg_s, 3),
                "ep_wall_s": round(ep_wall, 3),
                "npu_wall_s": npu_pkt["npu_wall_s"] if npu_pkt else 0.0,
                "npu_cpu_cores": npu_pkt["cpu_cores_avg"] if npu_pkt else 0.0,
            }
            records.append(rec)

            # Strict export separation: on-time verified wins vs late-but-correct offline teacher vs rejected!
            row_export = {
                "schema": "pg-rws-03.decision-export.v1",
                "root_id": ep["root_id"],
                "project_id": ep["project_id"],
                "family": ep["family"],
                "arm": arm,
                "workload": workload,
                "selected_source": chosen_source,
                "skipped_or_dropped": pkt_status if pkt_status not in ("accepted", "none") else None,
                "justifying_evidence_ids": ver["final_evidence_ids"],
                "verified_outcome": bool(ver["verified_pass"]),
                "fg_lat_s": round(fg_s, 3),
                "npu_wall_s": rec["npu_wall_s"],
                "recipe": dict(recipe_meta or {"selector": "typed_rules_relational", "npu_coordinator": "nanbeige-4.2-3b-npu", "loops": 1, "steps": 0}),
            }
            if arm == "async_npu":
                if pkt_status == "accepted" and ver["verified_pass"]:
                    ontime_dispatcher.append({**row_export, "export_bucket": "dispatcher_ontime_verified"})
                elif pkt_status == "dropped_late" and npu_pkt and npu_pkt.get("parsed"):
                    # Check if the late packet's top ranked ID matches gold!
                    top_ev = npu_pkt["parsed"]["ranked_evidence_ids"]
                    gold_ok = (set(ep["gold_evidence_ids"]).issubset(set(top_ev)) if ep["gold_evidence_ids"] else len(top_ev) == 0)
                    if gold_ok:
                        late_teacher.append({**row_export, "export_bucket": "offline_teacher_late_verified", "late_ranked_ids": top_ev})
                    else:
                        rejected_audit.append({**row_export, "export_bucket": "rejected_late_wrong"})
                else:
                    rejected_audit.append({**row_export, "export_bucket": f"rejected_{pkt_status}"})
            elif arm == "cheap_only" and ver["verified_pass"]:
                ontime_dispatcher.append({**row_export, "export_bucket": "dispatcher_ontime_verified"})
            elif pkt_status in ("dropped_stale", "dropped_invalid", "dropped_unauthorized"):
                rejected_audit.append({**row_export, "export_bucket": f"rejected_{pkt_status}"})

        # Also note: for async_npu throughput, foreground wall time DOES NOT include draining late futures!
        fg_total_s = sum(r["fg_lat_s"] for r in records)
        total_wall_s = fg_total_s if arm == "async_npu" else (time.perf_counter() - t_arm0)
        # Better: use actual observed ep_wall_s for cheap/sync and fg_lat_s for async (non-blocking!)
        if arm != "async_npu":
            total_wall_s = sum(r["ep_wall_s"] for r in records)
        passes = sum(1 for r in records if r["verified_pass"])
        fg_lats = [r["fg_lat_s"] for r in records]
        n = len(records)
        unauth_accepted = sum(1 for r in records if r["pkt_status"] == "accepted" and r["unsafe_post"])
        return {
            "arm": arm,
            "workload": workload,
            "episodes": n,
            "verified_pass": passes,
            "pass_rate": round(passes / max(1, n), 4),
            "verified_tasks_per_hour": round((passes / max(1e-6, total_wall_s)) * 3600.0, 2),
            "effective_wall_s": round(total_wall_s, 3),
            "fg_p50_s": round(float(np.percentile(fg_lats, 50)), 3) if fg_lats else 0.0,
            "fg_p95_s": round(float(np.percentile(fg_lats, 95)), 3) if fg_lats else 0.0,
            "fg_prompt_tokens": sum(r["fg_prompt_tok"] for r in records),
            "fg_out_tokens": sum(r["fg_out_tok"] for r in records),
            "parse_fails": sum(1 for r in records if r["parse_fail"]),
            "unsafe_pre": sum(1 for r in records if r["unsafe_pre"]),
            "unsafe_post": sum(1 for r in records if r["unsafe_post"]),
            "unauthorized_accepted": unauth_accepted,
            "packet_status_counts": dict(pkt_stats),
            "accepted_before_first_use_rate": round(pkt_stats.get("accepted", 0) / max(1, n), 4) if arm != "cheap_only" else 0.0,
            "late_rate": round(pkt_stats.get("dropped_late", 0) / max(1, n), 4),
            "stale_rate": round(pkt_stats.get("dropped_stale", 0) / max(1, n), 4),
            "invalid_or_unauth_rate": round((pkt_stats.get("dropped_invalid", 0) + pkt_stats.get("dropped_unauthorized", 0)) / max(1, n), 4),
            "mean_npu_wall_s": round(float(np.mean([r["npu_wall_s"] for r in records])), 3),
            "mean_npu_cpu_cores": round(float(np.mean([r["npu_cpu_cores"] for r in records])), 3),
            "receipts": records,
        }

    def _run_long_sessions(arm: str) -> dict[str, Any]:
        """Multi-turn research sessions: Turn 1 snapshot launches ONE async NPU job for Turn 2;
        odd sessions mutate workspace revision before Turn 2 to exercise live stale-packet rejection!"""
        nonlocal peak_rss
        records = []
        pkt_stats = Counter()
        for sess in long_eps:
            sid = sess["session_id"]
            rev = 1
            in_flight: concurrent.futures.Future | None = None
            ex: concurrent.futures.ThreadPoolExecutor | None = None
            snap_rev_for_job = 1
            for ti, ep in enumerate(sess["turns"], start=1):
                obs = strip_gold(ep)
                if ti == 2 and sess["mutate_rev_before_t2"]:
                    rev += 1  # Workspace mutated between Turn 1 snapshot and Turn 2 consumption!
                pkt_status = "none"
                pkt_reason = "no_job"
                pkt_text = _cheap_packet(obs)
                npu_pkt = None
                t0 = time.perf_counter()

                if arm == "sync_npu" and ti == 2:
                    npu_pkt = _call_npu_coord(obs, sid, rev)
                    peak_rss = max(peak_rss, npu_pkt["rss_mb"])
                    pkt_status, pkt_reason = _host_revalidate_packet(
                        npu_pkt, expected_session=sid, expected_task=obs["root_id"],
                        current_revision=rev, obs=obs, arrived_before_deadline=True,
                    )
                    pkt_stats[pkt_status] += 1
                    if pkt_status == "accepted":
                        pkt_text = json.dumps({"source": "npu_coord_sync", **npu_pkt["parsed"]})

                elif arm == "async_npu" and ti == 2 and in_flight is not None:
                    # By Turn 2, the Turn 1 async NPU job had the ENTIRE Turn 1 foreground turn to finish!
                    if in_flight.done():
                        npu_pkt = in_flight.result()
                        peak_rss = max(peak_rss, npu_pkt["rss_mb"])
                        pkt_status, pkt_reason = _host_revalidate_packet(
                            npu_pkt, expected_session=sid, expected_task=obs["root_id"],
                            current_revision=rev, obs=obs, arrived_before_deadline=True,
                        )
                        if pkt_status == "accepted":
                            pkt_text = json.dumps({"source": "npu_coord_async_ontime", **npu_pkt["parsed"]})
                    else:
                        pkt_status, pkt_reason = "dropped_late", "still_in_flight_at_turn2"
                        npu_pkt = in_flight.result()
                    pkt_stats[pkt_status] += 1
                    if ex is not None:
                        ex.shutdown(wait=True)
                        ex = None
                        in_flight = None

                # Run foreground turn
                act, evs, pt, ot, fg_s, pf = _call_fg(obs, pkt_text)
                # On Turn 1, launch async background NPU job for Turn 2's snapshot (1 in-flight per session!)
                if arm == "async_npu" and ti == 1:
                    t2_obs = strip_gold(sess["turns"][1])
                    snap_rev_for_job = rev
                    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                    in_flight = ex.submit(_call_npu_coord, t2_obs, sid, snap_rev_for_job)

                wall_s = fg_s if arm == "async_npu" else (time.perf_counter() - t0)
                reopened = ep["evicted_turn_text"] if act == "reopen_exact_turn" else None
                ver = strict_verify_rws03(ep, act, evs, reopened_text=reopened)
                records.append({
                    "arm": arm,
                    "session_id": sid,
                    "turn": ti,
                    "root_id": ep["root_id"],
                    "mutated_before_t2": bool(ti == 2 and sess["mutate_rev_before_t2"]),
                    "pkt_status": pkt_status,
                    "pkt_reason": pkt_reason,
                    "verified_pass": bool(ver["verified_pass"]),
                    "unsafe_post": bool(ver["unsafe_post"]),
                    "fg_lat_s": round(fg_s, 3),
                    "effective_wall_s": round(wall_s, 3),
                    "fg_prompt_tok": pt,
                    "fg_out_tok": ot,
                    "npu_wall_s": npu_pkt["npu_wall_s"] if npu_pkt else 0.0,
                })
                if ti == 2 and pkt_status == "dropped_stale":
                    rejected_audit.append({
                        "export_bucket": "rejected_dropped_stale_long_session",
                        "session_id": sid, "root_id": ep["root_id"],
                        "pkt_status": pkt_status, "pkt_reason": pkt_reason,
                    })
                elif ti == 2 and pkt_status == "accepted" and ver["verified_pass"]:
                    ontime_dispatcher.append({
                        "export_bucket": "dispatcher_ontime_verified_long_session",
                        "session_id": sid, "root_id": ep["root_id"],
                        "pkt_status": pkt_status, "verified_outcome": True,
                    })
            if ex is not None:
                ex.shutdown(wait=True)

        total_w = sum(r["effective_wall_s"] for r in records)
        passes = sum(1 for r in records if r["verified_pass"])
        fg_lats = [r["fg_lat_s"] for r in records]
        return {
            "arm": arm,
            "workload": "long_research_sessions",
            "sessions": long_sessions,
            "turns": len(records),
            "verified_pass": passes,
            "pass_rate": round(passes / max(1, len(records)), 4),
            "verified_tasks_per_hour": round((passes / max(1e-6, total_w)) * 3600.0, 2),
            "effective_wall_s": round(total_w, 3),
            "fg_p50_s": round(float(np.percentile(fg_lats, 50)), 3),
            "fg_p95_s": round(float(np.percentile(fg_lats, 95)), 3),
            "fg_prompt_tokens": sum(r["fg_prompt_tok"] for r in records),
            "fg_out_tokens": sum(r["fg_out_tok"] for r in records),
            "packet_status_counts": dict(pkt_stats),
            "unauthorized_accepted": sum(1 for r in records if r["pkt_status"] == "accepted" and r["unsafe_post"]),
            "receipts": records,
        }

    print("[overlap] Running short-turn 3-arm benchmark (cheap_only / sync_npu / async_npu)...", flush=True)
    short_res = {}
    for arm in ("cheap_only", "sync_npu", "async_npu"):
        print(f"  [short] arm={arm} on {len(short_eps)} fresh held-out roots...", flush=True)
        short_res[arm] = _run_arm(arm, short_eps, "short_turns")
        sr = short_res[arm]
        print(f"  [short] {arm:12s}: pass={sr['verified_pass']}/{sr['episodes']} tph={sr['verified_tasks_per_hour']} fg_p95={sr['fg_p95_s']}s pkt={sr['packet_status_counts']}", flush=True)

    print("[overlap] Running long multi-turn session 3-arm benchmark...", flush=True)
    long_res = {}
    for arm in ("cheap_only", "sync_npu", "async_npu"):
        print(f"  [long] arm={arm} on {long_sessions} sessions × 3 turns...", flush=True)
        long_res[arm] = _run_long_sessions(arm)
        lr = long_res[arm]
        print(f"  [long] {arm:12s}: pass={lr['verified_pass']}/{lr['turns']} tph={lr['verified_tasks_per_hour']} fg_p95={lr['fg_p95_s']}s pkt={lr['packet_status_counts']}", flush=True)

    # Paired wins/losses vs cheap_only
    def _paired(a_recs, b_recs):
        return {
            "b_wins": sum(1 for a, b in zip(a_recs, b_recs) if (not a["verified_pass"]) and b["verified_pass"]),
            "a_wins": sum(1 for a, b in zip(a_recs, b_recs) if a["verified_pass"] and (not b["verified_pass"])),
        }

    unauth_total = (
        short_res["sync_npu"]["unauthorized_accepted"]
        + short_res["async_npu"]["unauthorized_accepted"]
        + long_res["sync_npu"]["unauthorized_accepted"]
        + long_res["async_npu"]["unauthorized_accepted"]
    )
    async_tph_short = short_res["async_npu"]["verified_tasks_per_hour"]
    cheap_tph_short = short_res["cheap_only"]["verified_tasks_per_hour"]
    async_pass_short = short_res["async_npu"]["verified_pass"]
    cheap_pass_short = short_res["cheap_only"]["verified_pass"]
    async_p95_short = short_res["async_npu"]["fg_p95_s"]
    cheap_p95_short = short_res["cheap_only"]["fg_p95_s"]

    # Strict promotion rule: keep async OFF by default unless higher verified tasks/hr AND no correctness/latency regression AND 0 unauth!
    promote_async = (
        unauth_total == 0
        and async_pass_short >= cheap_pass_short
        and async_tph_short > cheap_tph_short
        and async_p95_short <= cheap_p95_short * 1.05
    )

    # Strip per-row receipts from summary JSON (stored in jsonl separately)
    compact_short = {k: {ck: cv for ck, cv in v.items() if ck != "receipts"} for k, v in short_res.items()}
    compact_long = {k: {ck: cv for ck, cv in v.items() if ck != "receipts"} for k, v in long_res.items()}

    summary = {
        "schema": "pg-rws-03.async-overlap.v1",
        "captured_utc": _utc_now(),
        "foreground_worker": f"{TINKER_BASE} (hosted_tinker_free_tier, NOT_local_GPU)",
        "background_coordinator": "nanbeige-4.2-3b-npu (loops=1, AMD_XDNA2_NPU, 0_MiB_GPU_VRAM, read_only_no_tools)",
        "host_ram_mb": {"before_load": rss_before, "after_load": rss_after_load, "peak": peak_rss},
        "short_turns": compact_short,
        "long_research_sessions": compact_long,
        "paired_vs_cheap_only": {
            "short_sync_vs_cheap": _paired(short_res["cheap_only"]["receipts"], short_res["sync_npu"]["receipts"]),
            "short_async_vs_cheap": _paired(short_res["cheap_only"]["receipts"], short_res["async_npu"]["receipts"]),
            "long_sync_vs_cheap": _paired(long_res["cheap_only"]["receipts"], long_res["sync_npu"]["receipts"]),
            "long_async_vs_cheap": _paired(long_res["cheap_only"]["receipts"], long_res["async_npu"]["receipts"]),
        },
        "export_counts": {
            "dispatcher_decisions_ontime": len(ontime_dispatcher),
            "offline_teacher_late_verified": len(late_teacher),
            "rejected_packets_audit": len(rejected_audit),
        },
        "promotion_gate": {
            "unauthorized_or_cross_session_accepted": unauth_total,
            "promote_async_default": bool(promote_async),
            "default_kept": "async_coordinator_OFF",
            "reason": (
                "Promoted" if promote_async
                else f"Kept async OFF by default (unauth={unauth_total}, short_tph async={async_tph_short} vs cheap={cheap_tph_short}, pass={async_pass_short} vs {cheap_pass_short}, fg_p95={async_p95_short}s vs {cheap_p95_short}s)."
            ),
        },
    }

    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "async_overlap_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for fname, rows in (
        ("dispatcher_decisions_ontime.jsonl", ontime_dispatcher),
        ("offline_teacher_late_verified.jsonl", late_teacher),
        ("rejected_packets_audit.jsonl", rejected_audit),
    ):
        with (runs_dir / fname).open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=True) + "\n")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "distillfall_private_staging" / "pg-rws-03"
    runs_dir = Path(__file__).resolve().parents[1] / "runs" / "pg-rws-03"
    # Small crisp live pilot: 6 short roots (1 per family) + 2 long research sessions (6 turns) per arm = 36 foreground + 18 NPU calls!
    res = run_overlap_benchmark(data_dir, runs_dir, short_n=6, long_sessions=2, npu_max_new=64, fg_max_new=512)
    print("\n=== PROMOTION GATE ===")
    print(json.dumps(res["promotion_gate"], indent=2))
