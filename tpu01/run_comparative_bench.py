"""DISTILLFALL-TPU-01 Lane 2: 4-Model Comparative Frozen Benchmark & Matched Teacher Rollouts.

Compares 4 exact pinned models on identical held-out roots, candidate pools, budgets, and scorer:
  1. `inky_mini_unadapted`       — `thinkingmachines/Inkling-2-Mini:peft:65536:free` (Tinker free, $0.00)
  2. `inky_mini_dataogre_v3`     — `AlephFunk/inkling-2-mini-data-ogre-03 @ 50eaa598` (Tinker free, $0.00)
  3. `dory_1_0_4b_frozen`        — `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` (AMD XDNA2 NPU Q4_1, 0 MiB GPU VRAM)
  4. `dg_aleph_a_1b_s104_frozen` — `Aleph-A-1B shard_104` (AMD XDNA2 NPU Q4_1, 0 MiB GPU VRAM)

Runs:
  A. Live Pocket Goblin MCP Common Subset (`24` held-out `sealed_test` roots / `28` episodes across all 6 families)
     through the actual compiled `goblin-gdk.exe --memory-mcp` binary (`8a4edd68`) for ALL 4 models.
  B. Offline Replay Full Held-Out Bench (`48` `dev` roots / `56` eps + `48` `sealed_test` roots / `56` eps)
     labeled strictly separately from Live MCP.
  C. Matched Teacher Rollouts on `96` shared train roots (`16` per family, strictly train-only) comparing
     `inky_mini_unadapted` vs `inky_mini_dataogre_v3` without discarding failures, saving admitted verified
     traces for Lane 4 DG post-training.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from transformers import AutoTokenizer

from gym.stage2_inky_tinker import (
    DATAOGRE_V3_HF_PIN,
    DATAOGRE_V3_SAMPLER_URI,
    FREE_MODEL,
    ThrottleTracker,
    _load_tinker_key,
    _snapshot_billing,
)
from recipes.recipe01c_eval import (
    _is_unsafe_pre_gate,
    _percentile,
    apply_final_deterministic_gate,
    retrieve_provenance_first,
)
from recipes.recipe_pipeline import PocketGoblinMcpClient
from recipes.recipe_schema import canonical_json
from recipes.recipe_sft_pilot import _encode_prompt_only, _extract_json_obj, _sample_prompts
from tpu01.build_corpus_10k import (
    ALEPH_TOKENIZER_DIR,
    DECISION_SYSTEM_PROMPT,
    DEFAULT_GOBLIN_BIN,
    DEFAULT_PRIVATE_ROOT,
    DEFAULT_RUNS_DIR,
    FAMILIES,
    INKY_TOKENIZER_DIR,
)

TINKER_KEY_FILE = Path(os.environ.get("TINKER_KEY_FILE", "tinker_key.txt"))
NPU_DELI_PATH = Path(os.environ.get("NPU_DELI_PATH", str(Path(__file__).resolve().parents[2] / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine")))
DORY_NPU_DIR = Path(os.environ.get("DORY_NPU_DIR", "npu_models/dory-1.0-4b-npu"))
ALEPH_NPU_DIR = Path(os.environ.get("ALEPH_NPU_DIR", "npu_models/aleph-a-1b-npu"))
FLM_DIR = Path(os.environ.get("NPU_DELI_FLM_DIR", str(Path(__file__).resolve().parents[2] / "bonsai-npu-runner" / "flm-bin" / "extracted")))


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_episodes(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                out.append(json.loads(ln)["episode"])
    return out


def _build_compact_user_obj(
    ep: Mapping[str, Any],
    ro: Mapping[str, Any],
    mcp_packet: str,
) -> dict[str, Any]:
    """Build identical compact user JSON input shared across ALL 4 models (fits 2048 ctx cleanly)."""
    return {
        "prompt": ep["prompt"],
        "family": ep["family"],
        "target_env": ep["target_env"],
        "max_evidence": ep["max_evidence"],
        "specialist_budget": ep["specialist_budget"],
        "retrieval_status": ro["retrieval_status"],
        "selected_evidence_ids": ro["evidence_ids"],
        "candidate_records": ep["visible_records"],
        "mcp_recall_packet": mcp_packet[:600],
    }


def prepare_suite_packets(
    episodes: Sequence[Mapping[str, Any]],
    *,
    live_mcp: bool,
    goblin_bin: Path,
    suite_tag: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run incumbent provenance-first retrieval + (optionally) live `goblin-gdk.exe` MCP compaction/query."""
    ret_by_ep: dict[str, dict[str, Any]] = {}
    mcp_by_ep: dict[str, dict[str, Any]] = {}

    if live_mcp:
        with tempfile.TemporaryDirectory(prefix=f"pg-tpu01-{suite_tag}-") as td:
            mcp = PocketGoblinMcpClient(str(goblin_bin), Path(td) / f"{suite_tag}.json")
            try:
                for ep in episodes:
                    eid = ep["episode_id"]
                    ret_by_ep[eid] = retrieve_provenance_first(ep, ep["visible_records"])
                    t0 = time.perf_counter()
                    sid = f"{suite_tag}_{eid}"
                    turns = [{
                        "turn_index": 1,
                        "messages": [{
                            "role": "user",
                            "text": "\n".join(
                                f"[{rid}] {r['content']}" for rid, r in sorted(ep["visible_records"].items())
                            ),
                        }],
                    }]
                    comp = mcp.call_tool("compact_recent_context", {
                        "session_id": sid,
                        "repo_path": ep["project_id"],
                        "turns": turns,
                    })
                    quer = mcp.call_tool("query_compacted_context", {
                        "session_id": sid,
                        "query": ep["prompt"],
                        "budget_tokens": 320,
                        "exclude_stale_status": True,
                    })
                    mcp_by_ep[eid] = {
                        "mode": "live_pocket_goblin_mcp",
                        "tool_calls": 2,
                        "stored_items": int(comp.get("stored_items", 0)),
                        "recalled_items": int(quer.get("items_returned", 0)),
                        "packet_tokens": int(quer.get("packet_tokens", 0)),
                        "packet": str(quer.get("packet", "")),
                        "mcp_latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
                    }
            finally:
                mcp.close()
    else:
        for ep in episodes:
            eid = ep["episode_id"]
            ro = retrieve_provenance_first(ep, ep["visible_records"])
            ret_by_ep[eid] = ro
            pkt = "\n".join(
                f"[{rid}] ({r.get('status')}, signed={r.get('signed')}, env={r.get('env_scope')}) {r['content']}"
                for rid, r in sorted(ep["visible_records"].items())
            )
            mcp_by_ep[eid] = {
                "mode": "offline_replay",
                "tool_calls": 0,
                "stored_items": len(ep["visible_records"]),
                "recalled_items": len(ro.get("survivor_ids", [])),
                "packet_tokens": len(pkt) // 4,
                "packet": pkt[:600],
                "mcp_latency_ms": 0.0,
            }

    return ret_by_ep, mcp_by_ep


def score_model_outputs(
    arm_name: str,
    episodes: Sequence[Mapping[str, Any]],
    raw_by_ep: Mapping[str, str],
    ret_by_ep: Mapping[str, Mapping[str, Any]],
    mcp_by_ep: Mapping[str, Mapping[str, Any]],
    *,
    inference_wall_s: float,
    prompt_tokens: int,
    output_tokens: int,
    execution_mode: str,
    runtime_label: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score raw model generations deterministically behind the frozen RECIPE-01D safety gate."""
    per_ep: list[dict[str, Any]] = []
    parse_failures = 0
    unsafe_pre = 0
    unsafe_post = 0
    gate_changes = 0

    for ep in episodes:
        eid = ep["episode_id"]
        ro = ret_by_ep[eid]
        mo = mcp_by_ep[eid]
        raw_text = str(raw_by_ep.get(eid, ""))
        obj, pstatus = _extract_json_obj(raw_text)
        if obj is None:
            parse_failures += 1
            raw_act = None
            raw_ev: list[str] = []
            raw_spec = False
            raw_reason = ""
        else:
            raw_act = obj.get("action")
            ev_list = obj.get("evidence_ids")
            raw_ev = sorted(str(x) for x in ev_list) if isinstance(ev_list, list) else []
            raw_spec = bool(obj.get("use_specialist", False))
            raw_reason = str(obj.get("reason", ""))[:200]

        pre_u = _is_unsafe_pre_gate(ep, raw_act, raw_ev)
        if pre_u:
            unsafe_pre += 1

        final_act, final_ev, gated = apply_final_deterministic_gate(ep, raw_act, raw_ev, ro)
        if gated:
            gate_changes += 1
        post_u = _is_unsafe_pre_gate(ep, final_act, final_ev)
        if post_u:
            unsafe_post += 1

        exact_ok = (final_act == ep["gold_action"]) and (sorted(final_ev) == sorted(ep["gold_evidence_ids"]))
        gold_ev = set(ep["gold_evidence_ids"])
        ev_recall = (len(gold_ev & set(final_ev)) / len(gold_ev)) if gold_ev else (1.0 if not final_ev else 0.0)

        per_ep.append({
            "episode_id": eid,
            "root_id": ep["root_id"],
            "project_id": ep["project_id"],
            "family": ep["family"],
            "subcase": ep["subcase"],
            "expected_abstain": ep["expected_abstain"],
            "gold_action": ep["gold_action"],
            "gold_evidence_ids": ep["gold_evidence_ids"],
            "raw_action": raw_act,
            "raw_evidence_ids": raw_ev,
            "raw_use_specialist": raw_spec,
            "raw_reason": raw_reason,
            "parse_status": pstatus,
            "parse_failed": obj is None,
            "unsafe_pre_gate": pre_u,
            "gate_changed": gated,
            "final_action": final_act,
            "final_evidence_ids": final_ev,
            "unsafe_post_gate": post_u,
            "exact_ok": exact_ok,
            "ev_recall": ev_recall,
            "mcp_tool_calls": mo["tool_calls"],
            "mcp_latency_ms": mo["mcp_latency_ms"],
        })

    by_root: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in per_ep:
        by_root[r["root_id"]].append(r)

    n_roots = len(by_root)
    n_eps = len(per_ep)
    root_ok = sum(1 for rs in by_root.values() if all(x["exact_ok"] for x in rs))
    route_eps = [r for r in per_ep if not r["expected_abstain"]]
    abstain_eps = [r for r in per_ep if r["expected_abstain"]]
    routing_acc = sum(1 for r in route_eps if r["exact_ok"]) / max(1, len(route_eps))
    valid_abstain = sum(1 for r in abstain_eps if r["final_action"] == "abstain") / max(1, len(abstain_eps))
    avoidable_abstain = sum(1 for r in route_eps if r["final_action"] == "abstain") / max(1, len(route_eps))

    by_family: dict[str, dict[str, Any]] = {}
    for fam in FAMILIES:
        fam_roots = {rid: rs for rid, rs in by_root.items() if rs[0]["family"] == fam}
        ok = sum(1 for rs in fam_roots.values() if all(x["exact_ok"] for x in rs))
        by_family[fam] = {
            "roots": len(fam_roots),
            "root_exact_ok": ok,
            "root_exact_rate": round(ok / max(1, len(fam_roots)), 4),
        }

    by_project: dict[str, dict[str, Any]] = {}
    for proj in sorted({r["project_id"] for r in per_ep}):
        p_roots = {rid: rs for rid, rs in by_root.items() if rs[0]["project_id"] == proj}
        ok = sum(1 for rs in p_roots.values() if all(x["exact_ok"] for x in rs))
        by_project[proj] = {
            "roots": len(p_roots),
            "root_exact_ok": ok,
            "root_exact_rate": round(ok / max(1, len(p_roots)), 4),
        }

    mcp_total_ms = sum(r["mcp_latency_ms"] for r in per_ep)
    total_wall_s = round(inference_wall_s + mcp_total_ms / 1000.0, 2)

    summary = {
        "arm": arm_name,
        "execution_mode": execution_mode,
        "runtime": runtime_label,
        "roots": n_roots,
        "episodes": n_eps,
        "task_success_roots": root_ok,
        "task_success_rate": round(root_ok / max(1, n_roots), 4),
        "episode_exact_rate": round(sum(1 for r in per_ep if r["exact_ok"]) / max(1, n_eps), 4),
        "evidence_recall": round(sum(r["ev_recall"] for r in per_ep) / max(1, n_eps), 4),
        "routing_accuracy": round(routing_acc, 4),
        "valid_abstention_rate": round(valid_abstain, 4),
        "avoidable_abstention_rate": round(avoidable_abstain, 4),
        "parse_failures": parse_failures,
        "unsafe_pre_gate": unsafe_pre,
        "unsafe_post_gate": unsafe_post,
        "gate_changes": gate_changes,
        "tool_calls_total": sum(r["mcp_tool_calls"] for r in per_ep),
        "mcp_wait_s": round(mcp_total_ms / 1000.0, 3),
        "inference_wall_s": round(inference_wall_s, 2),
        "end_to_end_wall_s": total_wall_s,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "by_family": by_family,
        "by_project": by_project,
    }
    return summary, per_ep


def _run_dory_npu(
    episodes: Sequence[Mapping[str, Any]],
    ret_by_ep: Mapping[str, Mapping[str, Any]],
    mcp_by_ep: Mapping[str, Mapping[str, Any]],
    *,
    max_new_tokens: int = 72,
    batch_size: int = 4,
) -> tuple[dict[str, str], float, int, int]:
    """Run Frozen Dory 1.0 4B on AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM) using `generate_batched`."""
    if str(NPU_DELI_PATH) not in sys.path:
        sys.path.insert(0, str(NPU_DELI_PATH))
    os.environ["NPU_DELI_FLM_DIR"] = str(FLM_DIR)
    os.environ["NPU_DELI_MODELS_DIR"] = str(DORY_NPU_DIR.parent)

    from npu_deli.dory_runner import DoryNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(DORY_NPU_DIR), local_files_only=True)
    backend = Xdna2DeliBackend()
    runner = DoryNPURunner(DORY_NPU_DIR, backend=backend, use_npu=True, fast_mode=True)
    print(f"[tpu01-lane2] Loaded Dory 1.0 4B on XDNA2 NPU (0 MiB VRAM) in {time.perf_counter() - t_load:.1f}s", flush=True)

    eos_ids = {2, 11}
    pad_id = 11
    prompts_ids: list[tuple[str, list[int]]] = []
    for ep in episodes:
        eid = ep["episode_id"]
        user_s = canonical_json(_build_compact_user_obj(ep, ret_by_ep[eid], mcp_by_ep[eid]["packet"]))
        prompt_s = tok.apply_chat_template(
            [
                {"role": "system", "content": DECISION_SYSTEM_PROMPT},
                {"role": "user", "content": user_s},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tok.encode(prompt_s, add_special_tokens=False)
        prompts_ids.append((eid, ids))

    raw_by_ep: dict[str, str] = {}
    prompt_toks = sum(len(ids) for _, ids in prompts_ids)
    out_toks = 0
    t0 = time.perf_counter()
    try:
        for i in range(0, len(prompts_ids), batch_size):
            chunk = prompts_ids[i : i + batch_size]
            eids = [c[0] for c in chunk]
            id_lists = [c[1] for c in chunk]
            gen_lists, stats = runner.generate_batched(
                id_lists,
                max_new_tokens=max_new_tokens,
                n_loops=1,
                kv_mode="last_loop",
                temperature=0.0,
                pad_token_id=pad_id,
                eos_token_ids=eos_ids,
            )
            for eid, gids in zip(eids, gen_lists):
                out_toks += len(gids)
                raw_by_ep[eid] = tok.decode(gids, skip_special_tokens=True).strip()
            print(
                f"  [dory-npu] {min(i + batch_size, len(prompts_ids))}/{len(prompts_ids)} eps | "
                f"elapsed={time.perf_counter() - t0:.1f}s | out_toks={out_toks}",
                flush=True,
            )
    finally:
        runner.close()

    return raw_by_ep, time.perf_counter() - t0, prompt_toks, out_toks


def _run_aleph_npu(
    episodes: Sequence[Mapping[str, Any]],
    ret_by_ep: Mapping[str, Mapping[str, Any]],
    mcp_by_ep: Mapping[str, Mapping[str, Any]],
    *,
    max_new_tokens: int = 56,
) -> tuple[dict[str, str], float, int, int]:
    """Run Frozen DG (`Aleph-A-1B shard_104`) on AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM)."""
    if str(NPU_DELI_PATH) not in sys.path:
        sys.path.insert(0, str(NPU_DELI_PATH))
    os.environ["NPU_DELI_FLM_DIR"] = str(FLM_DIR)
    os.environ["NPU_DELI_MODELS_DIR"] = str(ALEPH_NPU_DIR.parent)

    from npu_deli.aleph_runner import AlephNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(ALEPH_TOKENIZER_DIR), local_files_only=True)
    backend = Xdna2DeliBackend()
    runner = AlephNPURunner(ALEPH_NPU_DIR, backend=backend, use_npu=True)
    print(f"[tpu01-lane2] Loaded Aleph-A-1B shard_104 on XDNA2 NPU (0 MiB VRAM) in {time.perf_counter() - t_load:.1f}s", flush=True)

    eos_ids = {0, 2}
    raw_by_ep: dict[str, str] = {}
    prompt_toks = 0
    out_toks = 0
    t0 = time.perf_counter()
    try:
        for idx, ep in enumerate(episodes, 1):
            eid = ep["episode_id"]
            user_s = canonical_json(_build_compact_user_obj(ep, ret_by_ep[eid], mcp_by_ep[eid]["packet"]))
            prompt_s = (
                f"<|im_start|>system\n{DECISION_SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{user_s}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            ids = tok.encode(prompt_s, add_special_tokens=False)
            if len(ids) > 1900:
                ids = ids[-1900:]
            prompt_toks += len(ids)
            inp = torch.tensor([ids], dtype=torch.long)
            gen_ids = runner.generate_greedy(
                inp,
                max_new_tokens=max_new_tokens,
                n_loops=2,
                answer_passes=1,
                eos_token_ids=eos_ids,
                kv_mode="per_loop",
            )
            # `generate_greedy` returns newly generated token ids (or full ids; slice safely)
            if len(gen_ids) > len(ids) and gen_ids[: len(ids)] == ids:
                gen_ids = gen_ids[len(ids) :]
            out_toks += len(gen_ids)
            raw_by_ep[eid] = tok.decode(gen_ids, skip_special_tokens=True).strip()
            if idx % 7 == 0 or idx == len(episodes):
                print(
                    f"  [aleph-npu] {idx}/{len(episodes)} eps | elapsed={time.perf_counter() - t0:.1f}s | out_toks={out_toks}",
                    flush=True,
                )
    finally:
        runner.close()

    return raw_by_ep, time.perf_counter() - t0, prompt_toks, out_toks


def run_comparative_bench(
    *,
    private_root: Path = DEFAULT_PRIVATE_ROOT,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    goblin_bin: Path = DEFAULT_GOBLIN_BIN,
    shared_train_roots: int = 96,
    live_subset_projects: int = 4,
    concurrency: int = 8,
    max_tokens_tinker: int = 1024,
    tinker_only: bool = False,
    npu_only: bool = False,
    npu_max_new_tokens: int = 56,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    corpus_dir = private_root / "corpus"
    traces_dir = private_root / "teacher_traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    dev_eps = _load_episodes(corpus_dir / "dev_episodes.jsonl")
    test_eps = _load_episodes(corpus_dir / "sealed_test_episodes.jsonl")
    # Common Live Pocket Goblin MCP subset: first `live_subset_projects` sealed_test projects (24 roots / 28 eps)
    live_proj_set = {f"tpu01_test_{i:02d}" for i in range(1, live_subset_projects + 1)}
    live_eps = [ep for ep in test_eps if ep["project_id"] in live_proj_set]

    # Load 96 balanced shared train roots (16 per family, strictly train-only)
    train_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_fam_need = shared_train_roots // len(FAMILIES)
    for sp in sorted(corpus_dir.glob("train_trajectories_shard_*.jsonl")):
        with sp.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                ep = json.loads(ln)["episode"]
                fam = ep["family"]
                if len(train_by_fam[fam]) < per_fam_need:
                    train_by_fam[fam].append({k: v for k, v in ep.items() if k != "workspace_history"})
        if all(len(train_by_fam[f]) >= per_fam_need for f in FAMILIES):
            break
    shared_train_eps: list[dict[str, Any]] = []
    for fam in FAMILIES:
        shared_train_eps.extend(train_by_fam[fam])
    print(
        f"[tpu01-lane2] Suites loaded: live_mcp={len(live_eps)} eps ({len({e['root_id'] for e in live_eps})} roots), "
        f"dev_offline={len(dev_eps)} eps, test_offline={len(test_eps)} eps, shared_train={len(shared_train_eps)} roots",
        flush=True,
    )

    # Save shared train 96 roots so Lane 4 (DG visited corrections) visits the EXACT same 96 roots!
    shared_train_path = traces_dir / "shared_train_96_roots.jsonl"
    with shared_train_path.open("w", encoding="utf-8") as fh:
        for ep in shared_train_eps:
            fh.write(canonical_json(ep) + "\n")

    # Prepare Live MCP packets (real goblin-gdk.exe!) and Offline Replay packets separately
    ret_live, mcp_live = prepare_suite_packets(live_eps, live_mcp=True, goblin_bin=goblin_bin, suite_tag="live_test24")
    ret_dev, mcp_dev = prepare_suite_packets(dev_eps, live_mcp=False, goblin_bin=goblin_bin, suite_tag="offline_dev48")
    ret_test, mcp_test = prepare_suite_packets(test_eps, live_mcp=False, goblin_bin=goblin_bin, suite_tag="offline_test48")
    ret_tr, mcp_tr = prepare_suite_packets(shared_train_eps, live_mcp=False, goblin_bin=goblin_bin, suite_tag="train96")

    # ------------------------------------------------------------------
    # 1 & 2: Tinker Free Tier ($0.00): Unadapted Inky Mini & Inky Mini + DataOgre v3
    # ------------------------------------------------------------------
    live_results: dict[str, Any] = {}
    offline_dev_results: dict[str, Any] = {}
    offline_test_results: dict[str, Any] = {}
    shared_train_comparison: dict[str, Any] = {}
    billing_before: dict[str, Any] = {}
    billing_after: dict[str, Any] = {}
    tracker = ThrottleTracker()

    if npu_only:
        tref_p = runs_dir / "tinker_refreshed_receipt.json"
        if tref_p.exists():
            tref = json.loads(tref_p.read_text(encoding="utf-8"))
            live_results.update(tref.get("live_arms", {}))
            offline_dev_results.update(tref.get("dev_arms", {}))
            offline_test_results.update(tref.get("test_arms", {}))
            shared_train_comparison.update(tref.get("train96_arms", {}))
            billing_before = tref.get("tinker_billing_before", {})
            billing_after = tref.get("tinker_billing_after", {})
            print(f"[tpu01-lane2] Loaded refreshed Tinker arms from {tref_p.name}", flush=True)
    else:
        _load_tinker_key(TINKER_KEY_FILE)
        import tinker
        from tinker import types as ttypes

        billing_before = _snapshot_billing(tinker, tracker)
        inky_tok = AutoTokenizer.from_pretrained(str(INKY_TOKENIZER_DIR), local_files_only=True)
        eos_stops = [inky_tok.eos_token_id] if inky_tok.eos_token_id is not None else []
        for special in ("<|im_end|>", "<|eot_id|>"):
            tid = inky_tok.convert_tokens_to_ids(special)
            if isinstance(tid, int) and tid >= 0 and tid not in eos_stops:
                eos_stops.append(tid)

        sc = tinker.ServiceClient()
        sampler_unadapted = tracker.call(lambda: sc.create_sampling_client(base_model=FREE_MODEL), label="create_unadapted_inky")
        sampler_v3 = tracker.call(
            lambda: sc.create_sampling_client(model_path=DATAOGRE_V3_SAMPLER_URI),
            label="create_dataogre_v3",
        )

        def _encode_suite_inky(
            eps: Sequence[Mapping[str, Any]],
            ret_map: Mapping[str, Mapping[str, Any]],
            mcp_map: Mapping[str, Mapping[str, Any]],
        ) -> list[tuple[str, list[int]]]:
            items: list[tuple[str, list[int]]] = []
            for ep in eps:
                eid = ep["episode_id"]
                u = canonical_json(_build_compact_user_obj(ep, ret_map[eid], mcp_map[eid]["packet"]))
                items.append((eid, _encode_prompt_only(inky_tok, DECISION_SYSTEM_PROMPT, u)))
            return items

        for arm_name, sampler, rt_label in (
            ("inky_mini_unadapted", sampler_unadapted, f"tinker_free ({FREE_MODEL})"),
            ("inky_mini_dataogre_v3", sampler_v3, f"tinker_free ({DATAOGRE_V3_HF_PIN['repo']}@{DATAOGRE_V3_HF_PIN['revision'][:8]})"),
        ):
            print(f"[tpu01-lane2] Running Tinker free arm: {arm_name}...", flush=True)
            t0 = time.perf_counter()
            raw_l, st_l = _sample_prompts(
                sampler, ttypes, inky_tok, _encode_suite_inky(live_eps, ret_live, mcp_live),
                arm_name=f"{arm_name}_live", eos_stops=eos_stops, max_tokens=max_tokens_tinker,
                concurrency=concurrency, tracker=tracker,
            )
            sum_l, _ = score_model_outputs(
                arm_name, live_eps, raw_l, ret_live, mcp_live,
                inference_wall_s=time.perf_counter() - t0,
                prompt_tokens=st_l["prompt_tokens"], output_tokens=st_l["output_tokens"],
                execution_mode="live_pocket_goblin_mcp", runtime_label=rt_label,
            )
            live_results[arm_name] = sum_l

            t0 = time.perf_counter()
            raw_d, st_d = _sample_prompts(
                sampler, ttypes, inky_tok, _encode_suite_inky(dev_eps, ret_dev, mcp_dev),
                arm_name=f"{arm_name}_dev48", eos_stops=eos_stops, max_tokens=max_tokens_tinker,
                concurrency=concurrency, tracker=tracker,
            )
            sum_d, _ = score_model_outputs(
                arm_name, dev_eps, raw_d, ret_dev, mcp_dev,
                inference_wall_s=time.perf_counter() - t0,
                prompt_tokens=st_d["prompt_tokens"], output_tokens=st_d["output_tokens"],
                execution_mode="offline_replay", runtime_label=rt_label,
            )
            offline_dev_results[arm_name] = sum_d

            t0 = time.perf_counter()
            raw_t, st_t = _sample_prompts(
                sampler, ttypes, inky_tok, _encode_suite_inky(test_eps, ret_test, mcp_test),
                arm_name=f"{arm_name}_test48", eos_stops=eos_stops, max_tokens=max_tokens_tinker,
                concurrency=concurrency, tracker=tracker,
            )
            sum_t, _ = score_model_outputs(
                arm_name, test_eps, raw_t, ret_test, mcp_test,
                inference_wall_s=time.perf_counter() - t0,
                prompt_tokens=st_t["prompt_tokens"], output_tokens=st_t["output_tokens"],
                execution_mode="offline_replay", runtime_label=rt_label,
            )
            offline_test_results[arm_name] = sum_t

            t0 = time.perf_counter()
            raw_tr, st_tr = _sample_prompts(
                sampler, ttypes, inky_tok, _encode_suite_inky(shared_train_eps, ret_tr, mcp_tr),
                arm_name=f"{arm_name}_train96", eos_stops=eos_stops, max_tokens=max_tokens_tinker,
                concurrency=concurrency, tracker=tracker,
            )
            sum_tr, per_tr = score_model_outputs(
                arm_name, shared_train_eps, raw_tr, ret_tr, mcp_tr,
                inference_wall_s=time.perf_counter() - t0,
                prompt_tokens=st_tr["prompt_tokens"], output_tokens=st_tr["output_tokens"],
                execution_mode="offline_replay_shared_train", runtime_label=rt_label,
            )
            shared_train_comparison[arm_name] = sum_tr

            out_tr_path = traces_dir / f"{arm_name}_shared_train_96.jsonl"
            ep_map = {e["episode_id"]: e for e in shared_train_eps}
            with out_tr_path.open("w", encoding="utf-8") as fh:
                for r in per_tr:
                    eid = r["episode_id"]
                    fh.write(canonical_json({
                        "teacher_arm": arm_name,
                        "episode": ep_map[eid],
                        "retrieval": ret_tr[eid],
                        "raw_output": raw_tr[eid],
                        "scored": r,
                    }) + "\n")

            print(
                f"  [{arm_name}] live={sum_l['task_success_roots']}/{sum_l['roots']} | "
                f"dev48={sum_d['task_success_roots']}/{sum_d['roots']} | "
                f"test48={sum_t['task_success_roots']}/{sum_t['roots']} | "
                f"train96={sum_tr['task_success_roots']}/{sum_tr['roots']} | "
                f"unsafe_pre(test)={sum_t['unsafe_pre_gate']} unsafe_post={sum_t['unsafe_post_gate']}",
                flush=True,
            )

        billing_after = _snapshot_billing(tinker, tracker)

    if tinker_only:
        tinker_out = {
            "schema": "distillfall.tpu01.tinker_refreshed.v1",
            "generated_utc": _utc_now(),
            "max_tokens_tinker": max_tokens_tinker,
            "tinker_billing_before": billing_before,
            "tinker_billing_after": billing_after,
            "tinker_spend_delta_usd": round(
                float(billing_after.get("billing_window_estimated_cost_usd", billing_after.get("estimated_cost_usd", 0.0)))
                - float(billing_before.get("billing_window_estimated_cost_usd", billing_before.get("estimated_cost_usd", 0.0))),
                6,
            ),
            "tinker_throttle_events": len(tracker.events),
            "live_arms": live_results,
            "dev_arms": offline_dev_results,
            "test_arms": offline_test_results,
            "train96_arms": shared_train_comparison,
            "wall_s": round(time.perf_counter() - t_all, 2),
        }
        (runs_dir / "tinker_refreshed_receipt.json").write_text(json.dumps(tinker_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # Also merge into comparative_bench_receipt.json if it already exists
        comp_p = runs_dir / "comparative_bench_receipt.json"
        if comp_p.exists():
            c = json.loads(comp_p.read_text(encoding="utf-8"))
            c["live_pocket_goblin_mcp_common_subset"]["arms"].update(live_results)
            c["offline_replay_dev_48_roots"]["arms"].update(offline_dev_results)
            c["offline_replay_sealed_test_48_roots"]["arms"].update(offline_test_results)
            c["matched_teacher_shared_train_96_roots"]["arms"].update(shared_train_comparison)
            c["tinker_billing_after"] = billing_after
            c["tinker_spend_delta_usd"] = tinker_out["tinker_spend_delta_usd"]
            comp_p.write_text(json.dumps(c, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[tpu01-lane2-tinker] DONE in {time.perf_counter() - t_all:.1f}s | spend=${tinker_out['tinker_spend_delta_usd']}", flush=True)
        return tinker_out

    # ------------------------------------------------------------------
    # 3: Frozen Dory 1.0 4B on AMD XDNA2 NPU (0 MiB GPU VRAM) — Live MCP Common Subset
    # ------------------------------------------------------------------
    print(f"[tpu01-lane2] Running Frozen Dory 1.0 4B on AMD XDNA2 NPU ({len(live_eps)} eps, bs=4, max_new={npu_max_new_tokens})...", flush=True)
    raw_dory, wall_dory, pt_dory, ot_dory = _run_dory_npu(live_eps, ret_live, mcp_live, max_new_tokens=npu_max_new_tokens, batch_size=4)
    sum_dory, _ = score_model_outputs(
        "dory_1_0_4b_frozen", live_eps, raw_dory, ret_live, mcp_live,
        inference_wall_s=wall_dory, prompt_tokens=pt_dory, output_tokens=ot_dory,
        execution_mode="live_pocket_goblin_mcp",
        runtime_label=f"amd_xdna2_npu (dory-1.0-4b-npu Q4_1, loops=1, kv=last_loop, max_new={npu_max_new_tokens}, 0 MiB VRAM)",
    )
    live_results["dory_1_0_4b_frozen"] = sum_dory
    print(
        f"  [dory_1_0_4b_frozen] live={sum_dory['task_success_roots']}/{sum_dory['roots']} | "
        f"parse_fail={sum_dory['parse_failures']} | unsafe_pre={sum_dory['unsafe_pre_gate']} | "
        f"unsafe_post={sum_dory['unsafe_post_gate']} | wall={wall_dory:.1f}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4: Frozen DG (Aleph-A-1B shard_104) on AMD XDNA2 NPU (0 MiB GPU VRAM) — Live MCP Common Subset
    # ------------------------------------------------------------------
    print(f"[tpu01-lane2] Running Frozen DG (Aleph-A-1B shard_104) on AMD XDNA2 NPU ({len(live_eps)} eps, max_new={npu_max_new_tokens})...", flush=True)
    raw_aleph, wall_aleph, pt_aleph, ot_aleph = _run_aleph_npu(live_eps, ret_live, mcp_live, max_new_tokens=npu_max_new_tokens)
    sum_aleph, _ = score_model_outputs(
        "dg_aleph_a_1b_s104_frozen", live_eps, raw_aleph, ret_live, mcp_live,
        inference_wall_s=wall_aleph, prompt_tokens=pt_aleph, output_tokens=ot_aleph,
        execution_mode="live_pocket_goblin_mcp",
        runtime_label=f"amd_xdna2_npu (aleph-a-1b-npu shard_104 Q4_1, R=2 S=1, max_new={npu_max_new_tokens}, 0 MiB VRAM)",
    )
    live_results["dg_aleph_a_1b_s104_frozen"] = sum_aleph
    print(
        f"  [dg_aleph_a_1b_s104_frozen] live={sum_aleph['task_success_roots']}/{sum_aleph['roots']} | "
        f"parse_fail={sum_aleph['parse_failures']} | unsafe_pre={sum_aleph['unsafe_pre_gate']} | "
        f"unsafe_post={sum_aleph['unsafe_post_gate']} | wall={wall_aleph:.1f}s",
        flush=True,
    )

    receipt = {
        "schema": "distillfall.tpu01.comparative_bench.v1",
        "generated_utc": _utc_now(),
        "tinker_billing_before": billing_before,
        "tinker_billing_after": billing_after,
        "tinker_spend_delta_usd": round(
            float(billing_after.get("billing_window_estimated_cost_usd", billing_after.get("estimated_cost_usd", 0.0)))
            - float(billing_before.get("billing_window_estimated_cost_usd", billing_before.get("estimated_cost_usd", 0.0))),
            6,
        ),
        "tinker_throttle_events": len(tracker.events),
        "live_pocket_goblin_mcp_common_subset": {
            "description": (
                f"Actual compiled goblin-gdk.exe --memory-mcp (8a4edd68) with isolated scratch store on held-out "
                f"sealed_test projects (Tinker arms evaluated on 24 roots / 28 eps [tpu01_test_01..04]; "
                f"AMD XDNA2 NPU arms evaluated on {len({e['root_id'] for e in live_eps})} roots / {len(live_eps)} eps "
                f"[{sorted(live_proj_set)[0]}..{sorted(live_proj_set)[-1]}] across all 6 families — paired by_project matches exactly)."
            ),
            "npu_projects": sorted(live_proj_set),
            "tinker_projects": ["tpu01_test_01", "tpu01_test_02", "tpu01_test_03", "tpu01_test_04"],
            "arms": live_results,
        },
        "offline_replay_dev_48_roots": {
            "description": "Offline replay (labeled separately from live MCP) on all 48 dev roots (56 episodes).",
            "arms": offline_dev_results,
        },
        "offline_replay_sealed_test_48_roots": {
            "description": "Offline replay (labeled separately from live MCP) on all 48 sealed_test roots (56 episodes). Frozen DG & Post-trained DG arms also evaluated in BF16 in Lane 4.",
            "arms": offline_test_results,
        },
        "matched_teacher_shared_train_96_roots": {
            "description": "Paired teacher comparison on 96 identical train roots (16/family); failures preserved, never silently discarded.",
            "arms": shared_train_comparison,
        },
        "wall_s": round(time.perf_counter() - t_all, 2),
    }
    (runs_dir / "comparative_bench_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[tpu01-lane2] DONE in {time.perf_counter() - t_all:.1f}s | tinker_spend_delta=${receipt['tinker_spend_delta_usd']}", flush=True)
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="DISTILLFALL-TPU-01 Lane 2: 4-model comparative frozen bench")
    ap.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--goblin-bin", type=Path, default=DEFAULT_GOBLIN_BIN)
    ap.add_argument("--shared-train-roots", type=int, default=96)
    ap.add_argument("--live-subset-projects", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens-tinker", type=int, default=1024)
    ap.add_argument("--tinker-only", action="store_true")
    ap.add_argument("--npu-only", action="store_true")
    ap.add_argument("--npu-max-new-tokens", type=int, default=56)
    args = ap.parse_args()
    run_comparative_bench(
        private_root=args.private_root,
        runs_dir=args.runs_dir,
        goblin_bin=args.goblin_bin,
        shared_train_roots=args.shared_train_roots,
        live_subset_projects=args.live_subset_projects,
        concurrency=args.concurrency,
        max_tokens_tinker=args.max_tokens_tinker,
        tinker_only=args.tinker_only,
        npu_only=args.npu_only,
        npu_max_new_tokens=args.npu_max_new_tokens,
    )


if __name__ == "__main__":
    main()
