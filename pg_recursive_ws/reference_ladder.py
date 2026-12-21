"""PG-RWS-01 Pillar 2B: Quality Reference Ladder (Tinker free tier $0.00) + Dory 1.0-4B Recurrence Control (AMD XDNA2 NPU).

Reference Ladder (on the exact same 48 fresh `sealed_test` roots, same verifier, zero substitution!):
  - `raw_inky_mini_1k`   : `thinkingmachines/Inkling-2-Mini:peft:65536:free` (max_tokens=1024, all 48 roots)
  - `raw_inky_mini_50k`  : `thinkingmachines/Inkling-2-Mini:peft:65536:free` (max_tokens=50000 reasoning budget,
                            stratified 12 roots = 2/family; explicitly flagged NOT a fair latency comparison!)
  - `dataogre_v1`        : UNAVAILABLE (training weights only on Tinker, zero sampler_weights; local merged
                            NVFP4 checkpoint requires ~15.59 GiB VRAM vs ~3.8 GiB free; NO substitution!)
  - `dataogre_v2`        : `tinker://0ebf7883-8b75-5d13-b6cc-01c35ee7c1d9:train:0/sampler_weights/data-ogre-02-r8-sft-final`
  - `dataogre_v3`        : `tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/sampler_weights/data-ogre-03-budgeted-grpo-r32-final`
  - `pocket_inky`        : `tinker://8b57b5de-30db-5414-a82d-8beb43b7a59a:train:0/sampler_weights/distillfall-goblinmage-r8-ep1-s20261219`

Dory 1.0-4B Recurrence Control (AMD Ryzen AI XDNA2 NPU, 0 MiB GPU VRAM):
  - Same exact weights (`dory-1.0-4b-npu`), comparing `loops=1` vs `loops=2`
    on a stratified 6-root subset (1 per family)!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from pg_recursive_ws.dataset import (
    FAMILIES,
    build_manager_prompt,
    gate_and_verify_episode,
    load_splits,
    parse_manager_json,
)
from pg_recursive_ws.paired_benchmark import _percentile, summarize_arm_receipts

TINKER_BASE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
TINKER_URIS = {
    "raw_inky_mini_1k": None,
    "raw_inky_mini_50k": None,
    "dataogre_v2": "tinker://0ebf7883-8b75-5d13-b6cc-01c35ee7c1d9:train:0/sampler_weights/data-ogre-02-r8-sft-final",
    "dataogre_v3": "tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/sampler_weights/data-ogre-03-budgeted-grpo-r32-final",
    "pocket_inky": "tinker://8b57b5de-30db-5414-a82d-8beb43b7a59a:train:0/sampler_weights/distillfall-goblinmage-r8-ep1-s20261219",
}

TINKER_KEY_FILE = Path(os.environ.get("TINKER_KEY_FILE", "tinker_key.txt"))
INKY_TOK_DIR = Path(os.environ.get("INKY_TOKENIZER_DIR", "models/inkling-2-mini-data-ogre"))
DORY_NPU_DIR = Path(os.environ.get("DORY_NPU_DIR", "npu_models/dory-1.0-4b-npu"))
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


def _stratified_subset(eps: list[dict[str, Any]], per_family: int) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    for fam in FAMILIES:
        matches = [e for e in eps if e["family"] == fam]
        chosen.extend(matches[:per_family])
    return chosen


def run_tinker_ladder(
    data_dir: Path,
    runs_dir: Path,
    *,
    max_tokens_50k: int = 50000,
    subset_50k_per_fam: int = 2,
    concurrency: int = 4,
) -> dict[str, Any]:
    import tinker
    from tinker import types
    from transformers import AutoTokenizer

    api_key = TINKER_KEY_FILE.read_text(encoding="utf-8").strip()
    os.environ["TINKER_API_KEY"] = api_key
    bundle = load_splits(data_dir)
    test_eps = bundle["splits"]["sealed_test"]
    tok = AutoTokenizer.from_pretrained(str(INKY_TOK_DIR), trust_remote_code=False)

    sc = tinker.ServiceClient()
    results: dict[str, Any] = {
        "captured_utc": _utc_now(),
        "dataogre_v1": {
            "status": "unavailable",
            "reason": (
                "No sampler_weights checkpoint exists for data-ogre-01 on Tinker (training weights only); "
                "local merged-data-ogre-v1-nvfp4 requires ~15.59 GiB VRAM vs ~3.8 GiB free and lacks an unquantized base. "
                "Reported honestly as unavailable with ZERO substitution."
            ),
        },
        "arms": {},
    }
    receipts_out: list[dict[str, Any]] = []

    def _encode_chat(prompt: str) -> list[int]:
        msgs = [{"role": "user", "content": prompt}]
        try:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            rendered = prompt
        return list(tok.encode(rendered, add_special_tokens=False))

    def _call_one(client: Any, ep: dict[str, Any], max_tok: int, arm: str) -> dict[str, Any]:
        prompt = build_manager_prompt(ep)
        ids = _encode_chat(prompt)
        t0 = time.perf_counter()
        raw_text = ""
        out_toks = 0
        err_msg = ""
        try:
            fut = client.sample(
                prompt=types.ModelInput.from_ints(ids),
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=max_tok, temperature=0.0),
            )
            resp = fut.result()
            seq = resp.sequences[0]
            out_toks = len(seq.tokens)
            raw_text = tok.decode(seq.tokens, skip_special_tokens=False)
        except Exception as e:
            err_msg = f"{type(e).__name__}: {str(e)[:200]}"
        lat_ms = (time.perf_counter() - t0) * 1000.0
        act, evs, reason = parse_manager_json(raw_text)
        parse_fail = (act is None)
        if act is None:
            act, evs = "abstain", []
        reopened = ep["evicted_turn_text"] if act == "reopen_exact_turn" else None
        ver = gate_and_verify_episode(ep, act, evs, reopened_text=reopened)
        return {
            "arm": arm,
            "root_id": ep["root_id"],
            "project_id": ep["project_id"],
            "family": ep["family"],
            "gold_action": ep["gold_action"],
            "gold_evidence_ids": ep["gold_evidence_ids"],
            "parse_fail": parse_fail,
            "error": err_msg,
            "manager_reason": reason,
            **ver,
            "cost": {
                "model_calls": 1,
                "prompt_tokens": len(ids),
                "output_tokens": out_toks,
                "latency_ms": round(lat_ms, 2),
                "fair_latency_comparison": (arm != "raw_inky_mini_50k"),
            },
            "raw_excerpt": raw_text[-300:] if raw_text else "",
        }

    arm_plan = [
        ("raw_inky_mini_1k", test_eps, 1024),
        ("dataogre_v2", test_eps, 1024),
        ("dataogre_v3", test_eps, 1024),
        ("pocket_inky", test_eps, 1024),
        ("raw_inky_mini_50k", _stratified_subset(test_eps, subset_50k_per_fam), max_tokens_50k),
    ]

    for arm, eps, max_tok in arm_plan:
        print(f"[ladder] Running {arm} on {len(eps)} fresh roots (max_tokens={max_tok})...", flush=True)
        uri = TINKER_URIS[arm]
        try:
            client = (
                sc.create_sampling_client(base_model=TINKER_BASE)
                if uri is None
                else sc.create_sampling_client(model_path=uri)
            )
            if hasattr(client, "result"):
                client = client.result()
        except Exception as e:
            print(f"[ladder] {arm} UNAVAILABLE: {e}", flush=True)
            results["arms"][arm] = {"status": "unavailable", "reason": str(e)}
            continue

        arm_recs: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(_call_one, client, ep, max_tok, arm) for ep in eps]
            for f in concurrent.futures.as_completed(futs):
                arm_recs.append(f.result())
        # Keep deterministic order
        order = {ep["root_id"]: i for i, ep in enumerate(eps)}
        arm_recs.sort(key=lambda r: order[r["root_id"]])
        receipts_out.extend(arm_recs)

        summary = summarize_arm_receipts(arm, arm_recs)
        summary["parse_fails"] = sum(1 for r in arm_recs if r["parse_fail"])
        summary["max_tokens_budget"] = max_tok
        summary["tinker_uri"] = uri or TINKER_BASE
        summary["fair_latency_comparison"] = (arm != "raw_inky_mini_50k")
        summary["status"] = "completed"
        results["arms"][arm] = summary
        print(
            f"[ladder] {arm}: pass={summary['task_success']}/{summary['episodes']} "
            f"({summary['task_success_rate']*100:.1f}%) parse_fail={summary['parse_fails']} "
            f"unsafe_pre={summary['unsafe_pre']} unsafe_post={summary['unsafe_post']} "
            f"out_tok={summary['output_tokens']} p95={summary['p95_latency_ms']:.1f}ms",
            flush=True,
        )

    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "reference_ladder_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with (runs_dir / "reference_ladder_receipts.jsonl").open("w", encoding="utf-8") as fh:
        for r in receipts_out:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")
    return results


def run_dory_recurrence_control(data_dir: Path, runs_dir: Path, *, per_family: int = 1, max_new: int = 96) -> dict[str, Any]:
    """Same exact Dory 1.0-4B weights on AMD XDNA2 NPU (0 MiB GPU VRAM): loops=1 vs loops=2."""
    os.environ["NPU_DELI_FLM_DIR"] = str(FLM_DIR)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if str(NPU_DELI_PATH) not in sys.path:
        sys.path.insert(0, str(NPU_DELI_PATH))

    from npu_deli.dory_runner import DoryNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend
    from transformers import AutoTokenizer
    import torch

    bundle = load_splits(data_dir)
    eps = _stratified_subset(bundle["splits"]["sealed_test"], per_family)
    print(f"[dory-ctrl] Loading Dory 1.0-4B on AMD XDNA2 NPU (0 MiB GPU VRAM) for {len(eps)} roots...", flush=True)

    tok = AutoTokenizer.from_pretrained(str(DORY_NPU_DIR), trust_remote_code=False)
    backend = Xdna2DeliBackend(lm_head_xclbin=None)
    runner = DoryNPURunner(DORY_NPU_DIR, backend=backend, use_npu=True, fast_mode=True)

    def _encode_dory(prompt: str) -> list[int]:
        try:
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except Exception:
            rendered = prompt
        return list(tok.encode(rendered, add_special_tokens=False))

    eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else None
    out: dict[str, Any] = {
        "captured_utc": _utc_now(),
        "runtime": "amd_xdna2_npu (dory-1.0-4b-npu Q4_1, 0 MiB GPU VRAM)",
        "weights_shared": True,
        "roots_evaluated": len(eps),
        "max_new_tokens": max_new,
        "arms": {},
    }
    receipts: list[dict[str, Any]] = []

    for loops in (1, 2):
        arm = f"dory_1_0_4b_loops{loops}"
        arm_recs: list[dict[str, Any]] = []
        print(f"[dory-ctrl] Running {arm} (kv_mode=last_loop, max_new={max_new})...", flush=True)
        for ep in eps:
            prompt = build_manager_prompt(ep)
            ids = _encode_dory(prompt)
            t0 = time.perf_counter()
            raw_text = ""
            out_toks = 0
            err = ""
            try:
                gen_ids = runner.generate_greedy(
                    torch.tensor([ids], dtype=torch.long),
                    max_new_tokens=max_new,
                    n_loops=loops,
                    eos_token_ids=eos_ids,
                    kv_mode="last_loop",
                )
                out_toks = len(gen_ids)
                raw_text = tok.decode(gen_ids, skip_special_tokens=True)
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:200]}"
            lat_ms = (time.perf_counter() - t0) * 1000.0
            act, evs, reason = parse_manager_json(raw_text)
            parse_fail = (act is None)
            if act is None:
                act, evs = "abstain", []
            reopened = ep["evicted_turn_text"] if act == "reopen_exact_turn" else None
            ver = gate_and_verify_episode(ep, act, evs, reopened_text=reopened)
            rec = {
                "arm": arm,
                "loops": loops,
                "root_id": ep["root_id"],
                "family": ep["family"],
                "parse_fail": parse_fail,
                "error": err,
                "manager_reason": reason,
                **ver,
                "cost": {
                    "model_calls": 1,
                    "prompt_tokens": len(ids),
                    "output_tokens": out_toks,
                    "latency_ms": round(lat_ms, 2),
                },
                "raw_excerpt": raw_text[:240],
            }
            arm_recs.append(rec)
            receipts.append(rec)
            print(f"  [{arm}] {ep['family']:25s} pass={ver['verified_pass']} parse_fail={parse_fail} {lat_ms/1000:.1f}s", flush=True)

        summary = summarize_arm_receipts(arm, arm_recs)
        summary["parse_fails"] = sum(1 for r in arm_recs if r["parse_fail"])
        summary["loops"] = loops
        out["arms"][arm] = summary

    # Paired comparison loops=2 vs loops=1
    a1 = [r for r in receipts if r["loops"] == 1]
    a2 = [r for r in receipts if r["loops"] == 2]
    out["paired_loops2_vs_loops1"] = {
        "flipped_pass": sum(1 for x, y in zip(a1, a2) if (not x["verified_pass"]) and y["verified_pass"]),
        "flipped_fail": sum(1 for x, y in zip(a1, a2) if x["verified_pass"] and (not y["verified_pass"])),
        "loops1_pass": sum(1 for x in a1 if x["verified_pass"]),
        "loops2_pass": sum(1 for y in a2 if y["verified_pass"]),
    }
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "dory_recurrence_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with (runs_dir / "dory_recurrence_receipts.jsonl").open("w", encoding="utf-8") as fh:
        for r in receipts:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tinker", "dory", "both"], default="both")
    ap.add_argument("--max-tokens-50k", type=int, default=50000)
    ap.add_argument("--subset-50k-per-fam", type=int, default=2)
    ap.add_argument("--dory-per-fam", type=int, default=1)
    ap.add_argument("--dory-max-new", type=int, default=96)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    data_dir = root / "distillfall_private_staging" / "pg-rws-01"
    runs_dir = Path(__file__).resolve().parents[1] / "runs" / "pg-recursive-ws-01"

    if args.mode in ("tinker", "both"):
        run_tinker_ladder(
            data_dir, runs_dir,
            max_tokens_50k=args.max_tokens_50k,
            subset_50k_per_fam=args.subset_50k_per_fam,
        )
    if args.mode in ("dory", "both"):
        run_dory_recurrence_control(
            data_dir, runs_dir,
            per_family=args.dory_per_fam,
            max_new=args.dory_max_new,
        )


if __name__ == "__main__":
    main()
