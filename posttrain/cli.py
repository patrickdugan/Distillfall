"""Unified resumable CLI entry point for Distillfall post-training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from .aux_eval import build_aux_eval_suite_plan
from .aux_registry import export_aux_manifest
from .evalmath_gate import audit_evalmath_probes
from .openresearcher_audit import audit_openresearcher_sample_file
from .trajectory_compiler import compile_openresearcher_sample_receipt
from .floodgates_aleph import (
    ALEPH_SCHEDULE_R2,
    FloodgatesBPDController,
    FloodgatesSpectralCollector,
    sample_rms_matched_orthogonal_sham,
)
from .learner import (
    TiedAlephModel,
    build_vramorama_launch_cmd,
    inspect_vramorama,
    probe_real_aleph_bf16_vram,
    run_checkpoint_resume_parity_test,
    verify_fuse13_parity_on_step,
)
from .manifest import build_manifest, write_manifest
from .npu_prefetch import detect_npu_hardware

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "runs" / "posttrain-01"


def _default_local_checkouts() -> dict[str, Path]:
    return {
        "distillfall": REPO_ROOT,
        "moonshiner": Path(r"C:\Users\patri\.gemini\antigravity\scratch\_moonshiner_ref"),
        "dexys": Path(r"C:\Users\patri\.gemini\antigravity\scratch\Dexy-s-NPU-Runners"),
        "bpd": Path(r"C:\Users\patri\OneDrive\Documents\GitHub\BPD"),
        "datagoblin": Path(r"C:\Users\patri\OneDrive\Documents\GitHub\DataGoblin"),
        "mcpapps": Path(r"C:\Users\patri\.gemini\antigravity\scratch\MCPApps-recursive-ws"),
        "evalmath": Path(r"C:\Users\patri\OneDrive\Documents\GitHub\EvalMath"),
    }


def _default_model_paths() -> dict[str, Path]:
    return {
        "aleph_a_1b_s104_native_bf16": Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_native_bf16.safetensors"),
        "stage1_v5_abf16k_s2_16m_final": Path(r"D:\aleph-11b-eval\phase2_abf_longctx\tpu_out\stage1_v5_abf16k_s2_16m_final_adapter.safetensors"),
        "nrlm_sft_on_abf16k": Path(r"C:\Users\patri\.gemini\antigravity\scratch\aleph-nano-rlm-rlvr\train_out\sft_on_abf16k\nrlm_sft_on_abf16k_adapter.safetensors"),
        "nrlm_rlvr_v2_on_abf16k": Path(r"C:\Users\patri\.gemini\antigravity\scratch\aleph-nano-rlm-rlvr\train_out\rlvr_v2_on_abf16k\nrlm_rlvr_v2_on_abf16k_final_adapter.safetensors"),
    }


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def cmd_manifest(args: argparse.Namespace) -> int:
    npu = detect_npu_hardware()
    gpu = inspect_vramorama()
    data_dir = Path(args.rws03_dir)
    data_paths = {
        fn.replace(".jsonl", ""): data_dir / fn
        for fn in ("train_roots.jsonl", "dev_roots.jsonl", "held_out_test_roots.jsonl")
    }
    manifest = build_manifest(
        repo_root=REPO_ROOT,
        local_checkouts=_default_local_checkouts(),
        model_paths=_default_model_paths(),
        data_paths=data_paths,
        npu_status=npu,
        gpu_status={"vramorama_available": gpu.get("available", False), "leases": gpu.get("leases", "")},
    )
    out_p = Path(args.out) / "run_manifest.json"
    sha = write_manifest(out_p, manifest)
    print(json.dumps({"manifest": str(out_p), "sha256": sha, "worktree_head": manifest["worktree_head"]}))
    return 0


def cmd_cpu_qualify(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Checkpoint/resume exact parity
    resume_rec = run_checkpoint_resume_parity_test(total_steps=6, split_step=3)
    _write_json(out_dir / "checkpoint_resume_parity.json", resume_rec)

    # 2. Floodgates 04E invariance + 04F zero-write & steering + FUSE-13 parity on tied 14->24 Aleph
    torch.manual_seed(20261221)
    model = TiedAlephModel(vocab_size=64, dim=32, n_heads=2, n_kv_heads=1, shell_ff=64, core_ff=64, max_seq_len=32, dtype=torch.bfloat16)
    inp = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        logits_ref, _ = model.forward_logits(inp)
        obs = FloodgatesSpectralCollector(sketch_dim=16, projection_seed=20261208)
        logits_obs, _ = model.forward_logits(inp, observer=obs)
        obs_diff = float((logits_ref.float() - logits_obs.float()).abs().max().item())

        v_t = torch.randn(32)
        v_s, sham_meta = sample_rms_matched_orthogonal_sham(torch.randn(16, 32), v_t, seed=20261221)
        bpd_zero = FloodgatesBPDController(32, physical_block=5, visits=(1, 2), device=torch.device("cpu"), mode="targeted", epsilon=0.0)
        bpd_zero.set_directions(v_t, v_s)
        logits_zero, wrecs_zero = model.forward_logits(inp, bpd=bpd_zero)
        zero_diff = float((logits_ref.float() - logits_zero.float()).abs().max().item())

    bpd_active = FloodgatesBPDController(32, physical_block=5, visits=(1, 2), device=torch.device("cpu"), mode="targeted", epsilon=0.05)
    bpd_active.set_directions(v_t, v_s)
    # Test FUSE-13 parity in BOTH full-weight mode (must safely bypass trainable weights)
    # AND frozen-base adapter mode (must hit shared cast cache AND preserve exact grads!).
    fuse_full = verify_fuse13_parity_on_step(model, bpd_active, inp, inp, decision_pos=15, target_sign=1.0)
    model_ad = TiedAlephModel(vocab_size=64, dim=32, n_heads=2, n_kv_heads=1, shell_ff=64, core_ff=64, max_seq_len=32, dtype=torch.bfloat16, adapter_rank=4)
    fuse_rec = verify_fuse13_parity_on_step(model_ad, bpd_active, inp, inp, decision_pos=15, target_sign=1.0)
    fuse_rec["full_weight_bypass_check"] = {
        "passed": fuse_full["passed"],
        "bypasses": fuse_full["fuse_on_cache_bypasses"],
        "hits": fuse_full["fuse_on_cache_hits"],
        "grad_max_abs_diff": fuse_full["grad_max_abs_diff"],
    }
    fuse_rec["floodgates_04e_max_logit_diff"] = obs_diff
    fuse_rec["floodgates_04e_n_sites"] = obs.summary()["n_sites"]
    fuse_rec["floodgates_04e_executed_visits"] = obs.summary()["executed_visit_records"]
    fuse_rec["floodgates_04f_zero_write_max_logit_diff"] = zero_diff
    fuse_rec["floodgates_04f_zero_write_applied"] = len(wrecs_zero)
    fuse_rec["sham_control_metrics"] = sham_meta
    _write_json(out_dir / "floodgates_and_fuse13_cpu_parity.json", fuse_rec)

    # 3. EvalMath probe identifiability audit
    em_rec = audit_evalmath_probes()
    _write_json(out_dir / "evalmath_probe_audit.json", em_rec)

    print(json.dumps({
        "resume_parity_passed": resume_rec["passed"],
        "obs_04e_max_diff": obs_diff,
        "zero_write_04f_max_diff": zero_diff,
        "fuse13_cpu_parity_passed": fuse_rec["passed"],
        "evalmath_separated_all_pairs": em_rec.get("separated_all_pairs"),
    }))
    return 0


def cmd_vram_audit(args: argparse.Namespace) -> int:
    rec = probe_real_aleph_bf16_vram(
        train_mode=args.train_mode,
        seq_len=args.seq_len,
        bpd_mode=args.bpd_mode,
        use_fuse=bool(args.use_fuse),
    )
    out_p = Path(args.out) / f"vram_{args.train_mode}_bpd-{args.bpd_mode}_fuse-{int(bool(args.use_fuse))}_s{args.seq_len}.json"
    _write_json(out_p, rec)
    print(json.dumps({"out": str(out_p), "status": rec.get("status"), "fits_16gib": rec.get("fits_16gib_physical")}))
    return 0


def cmd_launch_cmd(args: argparse.Namespace) -> int:
    cmd = build_vramorama_launch_cmd(
        [
            "python", "-u", "-m", "posttrain.cli", "vram-audit",
            "--train-mode", args.train_mode,
            "--bpd-mode", args.bpd_mode,
            "--seq-len", str(args.seq_len),
        ],
        vram=args.vram,
        owner=args.owner,
        after=args.after or [],
    )
    print(" ".join(cmd))
    return 0


def cmd_aux_manifest(args: argparse.Namespace) -> int:
    out_p = Path(args.out) / "aux_components_manifest.json"
    doc = export_aux_manifest()
    _write_json(out_p, doc)
    print(json.dumps({
        "out": str(out_p),
        "benchmarks": sorted(doc["benchmarks"].keys()),
        "teacher_datasets": sorted(doc["teacher_datasets"].keys()),
    }))
    return 0


def cmd_aux_eval_plan(args: argparse.Namespace) -> int:
    out_p = Path(args.out) / "aux_eval_plan.json"
    plan = build_aux_eval_suite_plan(
        model_path=args.model_path,
        allow_paid_judge=bool(args.allow_paid_judge),
        seqlen=int(args.seq_len),
    )
    _write_json(out_p, plan)
    print(json.dumps({"out": str(out_p), "status": plan["status"], "allow_paid_judge": plan["allow_paid_judge"]}))
    return 0


def cmd_audit_openresearcher(args: argparse.Namespace) -> int:
    sample_p = Path(args.sample_json)
    out_p = Path(args.out) / "openresearcher_audit_receipt.json"
    cross_seed: dict[str, list[dict[str, Any]]] | None = None
    if args.cross_seed_json:
        cross_seed = json.loads(Path(args.cross_seed_json).read_text(encoding="utf-8"))
    rec = audit_openresearcher_sample_file(
        sample_p,
        config_name=args.config_name,
        cross_seed_qids=cross_seed,
    )
    _write_json(out_p, rec)
    print(json.dumps({
        "out": str(out_p),
        "sampled_rows": rec["sampled_rows"],
        "disposition_counts": rec["disposition_counts"],
        "rows_with_local_fs_paths": rec["rows_with_local_fs_paths"],
        "has_teacher_logits": rec["has_teacher_logits"],
        "has_activation_traces": rec["has_activation_traces"],
    }))
    return 0


def cmd_compile_trajectories(args: argparse.Namespace) -> int:
    out_p = Path(args.out) / "trajectory_compile_receipt.json"
    rec = compile_openresearcher_sample_receipt(
        Path(args.sample_json),
        config_name=args.config_name,
        max_pack_tokens=int(args.max_pack_tokens),
        min_unique_roots=int(args.min_unique_roots),
        max_root_repetition=int(args.max_root_repetition),
        max_variants_per_root=int(args.max_variants_per_root),
    )
    _write_json(out_p, rec)
    print(json.dumps({
        "out": str(out_p),
        "raw_candidate_decisions": rec["raw_candidate_decisions"],
        "compiled_structural_units": rec["compiled_structural_units"],
        "strict_independently_verified_units": rec["strict_independently_verified_units"],
        "structural_pack_count": rec["structural_pack_summary"]["pack_count"],
        "all_coverage_gates_passed": rec["structural_pack_summary"]["all_coverage_gates_passed"],
    }))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_man = sub.add_parser("manifest", help="Build pinned run manifest and supersession ledger")
    p_man.add_argument("--out", default=str(DEFAULT_OUT))
    p_man.add_argument("--rws03-dir", default=r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging\pg-rws-03")
    p_man.set_defaults(fn=cmd_manifest)

    p_cpu = sub.add_parser("cpu-qualify", help="Run CPU checkpoint/resume, 04E/04F, FUSE-13, and EvalMath audits")
    p_cpu.add_argument("--out", default=str(DEFAULT_OUT))
    p_cpu.set_defaults(fn=cmd_cpu_qualify)

    p_va = sub.add_parser("vram-audit", help="Run real BF16 Aleph VRAM audit (requires vramorama lease)")
    p_va.add_argument("--out", default=str(DEFAULT_OUT))
    p_va.add_argument("--train-mode", choices=["full_tied_bf16", "full_unrolled_bf16", "adapter_bf16"], default="full_tied_bf16")
    p_va.add_argument("--bpd-mode", choices=["off", "targeted", "sham"], default="off")
    p_va.add_argument("--seq-len", type=int, default=2048)
    p_va.add_argument("--use-fuse", action="store_true")
    p_va.set_defaults(fn=cmd_vram_audit)

    p_lc = sub.add_parser("launch-cmd", help="Print exact vramorama-wrapped GPU launch command")
    p_lc.add_argument("--train-mode", choices=["full_tied_bf16", "full_unrolled_bf16", "adapter_bf16"], default="full_tied_bf16")
    p_lc.add_argument("--bpd-mode", choices=["off", "targeted", "sham"], default="targeted")
    p_lc.add_argument("--seq-len", type=int, default=2048)
    p_lc.add_argument("--vram", default="14G")
    p_lc.add_argument("--owner", default="distillfall-posttrain-01")
    p_lc.add_argument("--after", action="append", default=[])
    p_lc.set_defaults(fn=cmd_launch_cmd)

    p_am = sub.add_parser("aux-manifest", help="Write pinned manifest for auxiliary benchmarks and teacher datasets")
    p_am.add_argument("--out", default=str(DEFAULT_OUT))
    p_am.set_defaults(fn=cmd_aux_manifest)

    p_ap = sub.add_parser("aux-eval-plan", help="Write independent UniComp/ACBench/LLMCBench evaluation plan")
    p_ap.add_argument("--out", default=str(DEFAULT_OUT))
    p_ap.add_argument("--model-path", default="<MODEL_CHECKPOINT_PATH>")
    p_ap.add_argument("--seq-len", type=int, default=2048)
    p_ap.add_argument("--allow-paid-judge", action="store_true", help="Explicitly opt into TrustLLM OpenAI judge (OFF by default)")
    p_ap.set_defaults(fn=cmd_aux_eval_plan)

    p_or = sub.add_parser("audit-openresearcher", help="Audit an OpenResearcher sample JSON and emit scrubbed receipt")
    p_or.add_argument("--sample-json", required=True)
    p_or.add_argument("--config-name", default="seed_42")
    p_or.add_argument("--cross-seed-json", default=None)
    p_or.add_argument("--out", default=str(DEFAULT_OUT))
    p_or.set_defaults(fn=cmd_audit_openresearcher)

    p_tc = sub.add_parser("compile-trajectories", help="Compile OpenResearcher sample episodes into scrubbed 8K pack receipt")
    p_tc.add_argument("--sample-json", required=True)
    p_tc.add_argument("--config-name", default="seed_42")
    p_tc.add_argument("--max-pack-tokens", type=int, default=8192)
    p_tc.add_argument("--min-unique-roots", type=int, default=100)
    p_tc.add_argument("--max-root-repetition", type=int, default=2)
    p_tc.add_argument("--max-variants-per-root", type=int, default=2)
    p_tc.add_argument("--out", default=str(DEFAULT_OUT))
    p_tc.set_defaults(fn=cmd_compile_trajectories)

    args = parser.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
