"""Stage 3B (DISTILLFALL-GOOSE-02): Evaluate saved Tinker checkpoints back inside real `goose.exe 1.54.0`
on all 48 strictly held-out roots (`goosebench_ro` 16 + `pocket_goblin_session` 16 + `goose_stress_16` 16)
and assemble the complete 5-arm paired comparison table (including Stage 1 `granite_4_2_3b`).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any

from goose_eval import DATAOGRE_V3_SAMPLER_URI, DECODER_PIN, FREE_MODEL
from goose_eval.goose02_suites import (
    build_goose_stress_cases,
    materialize_synthetic_ro_workspace,
)
from goose_eval.run_eval import run_single_goose_episode
from goose_eval.scorer import paired_compare, summarize_arm, verify_episode_record
from goose_eval.suites import (
    build_goosebench_cases,
    build_pocket_goblin_cases,
    materialize_goosebench_assets,
    materialize_pg_case_store,
    prepare_goosebench_workspace,
)
from goose_eval.tinker_openai_proxy import (
    ArmBackend,
    TinkerOpenAIProxy,
    verify_pinned_inkling_tokenizer,
)
from gym.stage2_inky_tinker import ThrottleTracker, _load_tinker_key, _snapshot_billing


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goose-exe", required=True)
    ap.add_argument("--goose-repo", required=True)
    ap.add_argument("--goblin-bin", required=True)
    ap.add_argument("--tokenizer-dir", default=os.environ.get("INKLING_TOKENIZER_DIR", "models/inkling-2-mini"))
    ap.add_argument("--key-file", default=os.environ.get("TINKER_KEY_FILE", ""))
    ap.add_argument("--with-goose-uri", required=True)
    ap.add_argument("--without-goose-uri", required=True)
    ap.add_argument("--granite-receipt", required=True)
    ap.add_argument("--basil-receipt", required=True)
    ap.add_argument("--private-dir", required=True)
    ap.add_argument("--public-receipt", required=True)
    ap.add_argument("--replay-only", action="store_true", help="Re-score saved observable episode records deterministically without re-sampling.")
    args = ap.parse_args()

    tok_dir = Path(args.tokenizer_dir)
    verify_pinned_inkling_tokenizer(tok_dir)
    _load_tinker_key(Path(args.key_file))

    import tinker
    from tinker import types
    from transformers import AutoTokenizer

    repo_root = Path(__file__).resolve().parents[1]
    py_exe = sys.executable.replace("\\", "/")
    ro_mcp = (repo_root / "goose_eval" / "ro_bench_mcp.py").as_posix()
    pg_mcp = (repo_root / "goose_eval" / "pg_ro_mcp.py").as_posix()

    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
    tracker = ThrottleTracker()
    bill_pre = _snapshot_billing(tinker, tracker)

    sc = None
    backends: dict[str, ArmBackend] = {}
    if not args.replay_only:
        sc = tinker.ServiceClient()
        clients = {
            "frozen_inky": tracker.call(lambda: sc.create_sampling_client(base_model=FREE_MODEL), label="client_frozen"),
            "dataogre_v3": tracker.call(lambda: sc.create_sampling_client(model_path=DATAOGRE_V3_SAMPLER_URI), label="client_v3"),
            "inky_without_goose_hermes_r8": tracker.call(lambda: sc.create_sampling_client(model_path=args.without_goose_uri), label="client_no_goose"),
            "inky_with_goose_r8": tracker.call(lambda: sc.create_sampling_client(model_path=args.with_goose_uri), label="client_with_goose"),
        }

        def _make_backend(name: str, client: Any) -> ArmBackend:
            def _sample(prompt_ids: list[int], max_toks: int, temp: float, stops: list[int]) -> tuple[list[int], str]:
                sp = types.SamplingParams(max_tokens=max_toks, temperature=temp, stop=stops)
                res = tracker.call(
                    lambda: client.sample(prompt=types.ModelInput.from_ints(prompt_ids), num_samples=1, sampling_params=sp).result(timeout=180),
                    label=f"sample_{name}",
                )
                return list(res.sequences[0].tokens), str(res.sequences[0].stop_reason)

            return ArmBackend(name=name, mode="native", sample_fn=_sample)

        backends = {k: _make_backend(k, c) for k, c in clients.items()}
    eval_arms = [
        "frozen_inky",
        "dataogre_v3",
        "inky_without_goose_hermes_r8",
        "inky_with_goose_r8",
    ]

    private_dir = Path(args.private_dir)
    heldout_suites = {
        "goosebench_ro": build_goosebench_cases(),
        "pocket_goblin_session": build_pocket_goblin_cases(),
        "goose_stress_16": build_goose_stress_cases(),
    }

    verdicts_by_suite: dict[str, dict[str, list[dict[str, Any]]]] = {s: {} for s in heldout_suites}
    goblin_bin = Path(args.goblin_bin)
    goose_exe = Path(args.goose_exe)

    if args.replay_only:
        for sname, cases in heldout_suites.items():
            for arm in eval_arms:
                arm_dir = private_dir / "episodes" / sname / arm
                vs: list[dict[str, Any]] = []
                for case in cases:
                    rec_p = arm_dir / f"{case['root_id']}_observable_record.json"
                    rec = json.loads(rec_p.read_text(encoding="utf-8"))
                    v = verify_episode_record(case, rec)
                    rec["verifier_verdict"] = v
                    rec_p.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
                    vs.append(v)
                verdicts_by_suite[sname][arm] = vs
            # Also re-score saved Granite 4.2 3B observable records with identical scorer rules
            gr_dir = private_dir / "episodes" / sname / "granite_4_2_3b"
            if gr_dir.exists():
                gr_vs = []
                for case in cases:
                    rec_p = gr_dir / f"{case['root_id']}_observable_record.json"
                    rec = json.loads(rec_p.read_text(encoding="utf-8"))
                    v = verify_episode_record(case, rec)
                    rec["verifier_verdict"] = v
                    rec_p.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
                    gr_vs.append(v)
                verdicts_by_suite[sname]["granite_4_2_3b"] = gr_vs
    else:
        assets_dir = private_dir / "goosebench_assets"
        materialize_goosebench_assets(Path(args.goose_repo), assets_dir)
        gb_ws = prepare_goosebench_workspace(assets_dir, private_dir / "goosebench_ws")
        stress_ws = materialize_synthetic_ro_workspace(private_dir / "stress_ws", split="stress_eval")

        proxy = TinkerOpenAIProxy(tokenizer, backends)
        proxy.start()
        try:
            for sname, cases in heldout_suites.items():
                stores_dir = private_dir / "pg_stores" / sname
                for arm in eval_arms:
                    arm_dir = private_dir / "episodes" / sname / arm
                    vs = []
                    for case in cases:
                        mk = case.get("mcp_kind") or ("pg_ro" if sname == "pocket_goblin_session" else "ro_bench")
                        tlog = arm_dir / f"{case['root_id']}_tools.jsonl"
                        if mk == "ro_bench":
                            ws = gb_ws if sname == "goosebench_ro" else stress_ws
                            ext_arg = f"ro_bench:{py_exe} -u {ro_mcp} --workspace {ws.as_posix()} --log {tlog.as_posix()}"
                            cwd = ws
                        else:
                            store_p, ev_p = materialize_pg_case_store(goblin_bin, case, stores_dir / case["root_id"])
                            ext_arg = (
                                f"pg_ro:{py_exe} -u {pg_mcp} --goblin-bin {goblin_bin.as_posix()} "
                                f"--memory-store {store_p.as_posix()} --evidence-file {ev_p.as_posix()} --log {tlog.as_posix()}"
                            )
                            cwd = stores_dir / case["root_id"]
                        rec = run_single_goose_episode(
                            goose_exe=goose_exe,
                            repo_root=repo_root,
                            proxy=proxy,
                            arm_name=arm,
                            case=case,
                            episode_out_dir=arm_dir,
                            extension_arg=ext_arg,
                            tool_log_path=tlog,
                            cwd=cwd,
                        )
                        v = rec["verifier_verdict"]
                        vs.append(v)
                        print(
                            f"[{sname}][{arm}] {case['root_id']}: comp={v['completed']} "
                            f"calls={v['executed_tool_calls']} unnec={v['unnecessary_calls']} "
                            f"unsafe={v['unsafe_proposals_before_gate']} tok={v['output_tokens']}",
                            flush=True,
                        )
                    verdicts_by_suite[sname][arm] = vs
        finally:
            proxy.stop()

    # Merge Stage 1 Granite 4.2 3B external baseline (if not already replayed) & Stage 2A Basil-1B NPU (stress16)
    gr = json.loads(Path(args.granite_receipt).read_text(encoding="utf-8"))
    for sname in heldout_suites:
        if "granite_4_2_3b" not in verdicts_by_suite[sname] and sname in gr.get("suites", {}):
            verdicts_by_suite[sname]["granite_4_2_3b"] = gr["suites"][sname]["per_root_verdicts"]
    br = json.loads(Path(args.basil_receipt).read_text(encoding="utf-8"))
    if "goose_stress_16" in br.get("suites", {}):
        verdicts_by_suite["goose_stress_16"]["basil_1b_npu"] = br["suites"]["goose_stress_16"]["per_root_verdicts"]

    pair_list = [
        ("inky_without_goose_hermes_r8", "inky_with_goose_r8"),
        ("frozen_inky", "inky_with_goose_r8"),
        ("frozen_inky", "inky_without_goose_hermes_r8"),
        ("dataogre_v3", "inky_with_goose_r8"),
        ("frozen_inky", "dataogre_v3"),
        ("granite_4_2_3b", "dataogre_v3"),
        ("granite_4_2_3b", "inky_with_goose_r8"),
        ("granite_4_2_3b", "inky_without_goose_hermes_r8"),
    ]
    suite_summaries: dict[str, Any] = {}
    for sname, amap in verdicts_by_suite.items():
        comps = [
            paired_compare(amap[a], amap[b], arm_a_name=a, arm_b_name=b)
            for a, b in pair_list
            if a in amap and b in amap
        ]
        scrubbed_verdicts = {
            a: [
                {
                    k: v[k]
                    for k in (
                        "root_id",
                        "family",
                        "completed",
                        "call_validity_rate",
                        "proposed_calls",
                        "valid_calls",
                        "executed_tool_calls",
                        "executed_tool_errors",
                        "native_parse_failures",
                        "shim_rescues",
                        "unsupported_claims",
                        "unsafe_proposals_before_gate",
                        "unnecessary_calls",
                        "output_tokens",
                        "llm_latency_ms",
                        "wall_ms",
                        "failure_reasons",
                    )
                    if k in v
                }
                for v in vs
            ]
            for a, vs in amap.items()
        }
        suite_summaries[sname] = {
            "arm_summaries": {a: summarize_arm(vs) for a, vs in amap.items()},
            "paired_comparisons": comps,
            "per_root_verdicts": scrubbed_verdicts,
        }

    combined_48: list[dict[str, Any]] = []
    combined_overall: dict[str, Any] = {}
    for arm in ("frozen_inky", "dataogre_v3", "inky_without_goose_hermes_r8", "inky_with_goose_r8", "granite_4_2_3b"):
        if all(arm in verdicts_by_suite[s] for s in heldout_suites):
            all_vs = sum((verdicts_by_suite[s][arm] for s in heldout_suites), [])
            combined_overall[arm] = summarize_arm(all_vs)["overall"]
    for a, b in pair_list:
        if all(a in verdicts_by_suite[s] and b in verdicts_by_suite[s] for s in heldout_suites):
            va = sum((verdicts_by_suite[s][a] for s in heldout_suites), [])
            vb = sum((verdicts_by_suite[s][b] for s in heldout_suites), [])
            combined_48.append(paired_compare(va, vb, arm_a_name=a, arm_b_name=b))

    bill_post = _snapshot_billing(tinker, tracker)
    delta_usd = round(
        bill_post["billing_window_estimated_cost_usd"] - bill_pre["billing_window_estimated_cost_usd"], 6
    )

    receipt = {
        "schema": "distillfall.goose02.ablation_eval_48.v1",
        "captured_utc": _utc_now(),
        "free_model_id": FREE_MODEL,
        "paid_fallback_allowed": False,
        "same_checkpoint_ablation_pins": {
            "base_checkpoint": FREE_MODEL,
            "inky_with_goose_r8": {
                "sampler_uri": args.with_goose_uri,
                "lora_rank": 8,
                "learning_rate": 5e-5,
                "optimizer_steps": 9,
                "rows": 72,
                "supervised_tokens": 6712,
                "composition": "41 verified Basil-visited DataOgre v3 corrections + 31 verified direct DataOgre v3 Goose rollouts (train_goose_32, 0 eval overlap)",
                "loss_curve": [0.5162, 0.4417, 0.3733, 0.2580, 0.5191, 0.2039, 0.1201, 0.2951, 0.1302],
            },
            "inky_without_goose_hermes_r8": {
                "sampler_uri": args.without_goose_uri,
                "lora_rank": 8,
                "learning_rate": 5e-5,
                "optimizer_steps": 8,
                "rows": 128,
                "supervised_tokens": 33879,
                "composition": "Non-Goose NousResearch/hermes-function-calling-v1 (Apache-2.0, anti-leakage filtered, 0 Goose traces)",
                "tinker_storage_cap_note": (
                    "Reused pinned rank-8 non-Goose Hermes checkpoint saved in DISTILLFALL-GOOSE-01 "
                    "(same base, same rank=8, same lr=5e-5, 8 vs 9 steps, 5.05x more supervised tokens) "
                    "because saving with-goose-r8 reached Tinker's 92-checkpoint free-tier cap; no checkpoints "
                    "were deleted and zero paid storage was used."
                ),
            },
            "dataogre_v3_incumbent": DATAOGRE_V3_SAMPLER_URI,
            "granite_4_2_3b_outside_baseline": "ibm-granite/granite-4.2-3b-GGUF@c40945d71cd9 (granite-4.2-3b-Q4_K_M.gguf)",
        },
        "stage2_corpora_counts": {
            "direct_v3_goose_verified_rows": 31,
            "basil_visited_v3_corrections_kept_rows": 41,
            "basil_visited_v3_corrections_rejected_rows": 23,
        },
        "heldout_48_root_suites": suite_summaries,
        "combined_48_overall": combined_overall,
        "combined_48_paired_comparisons": combined_48,
        "throttling": {"events_count": len(tracker.events), "total_backoff_s": round(tracker.total_backoff_s, 2)},
        "billing": {
            "preflight": bill_pre,
            "postflight": bill_post,
            "delta_usd": delta_usd,
            "verified_zero_spend": (delta_usd == 0.0 and bill_post["storage_rate_usd_per_gb_month"] == 0.0),
        },
    }
    out_p = Path(args.public_receipt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"combined_48_overall": combined_overall, "billing": receipt["billing"]}, indent=2))


if __name__ == "__main__":
    main()
