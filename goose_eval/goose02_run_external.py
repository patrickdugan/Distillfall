"""Run real `goose.exe 1.54.0` disposable-profile evaluations against external local backends:
  - `granite_4_2_3b` (llama-server via `vramorama run` on GPU, native OpenAI tool calling)
  - `basil_1b_npu` (Dexy's NPU Runner on AMD Ryzen AI XDNA2 NPU, 0 MiB GPU VRAM, fixed Toolshim)

Supports all suites (`goosebench_ro`, `pocket_goblin_session`, `goose_stress_16`, `train_goose_32`).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from goose_eval.goose02_external_proxy import ExternalBackendProxy
from goose_eval.goose02_suites import (
    build_goose_stress_cases,
    build_train_goose_cases,
    materialize_synthetic_ro_workspace,
)
from goose_eval.run_eval import run_single_goose_episode
from goose_eval.scorer import summarize_arm
from goose_eval.suites import (
    build_goosebench_cases,
    build_pocket_goblin_cases,
    materialize_goosebench_assets,
    materialize_pg_case_store,
    prepare_goosebench_workspace,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def wait_for_http_ready(url: str, *, timeout_s: int = 180) -> None:
    t0 = time.perf_counter()
    last_err = ""
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(1.5)
    raise RuntimeError(f"Backend {url} did not become ready within {timeout_s}s (last_err={last_err})")


def _suite_cases(suite_name: str) -> list[dict[str, Any]]:
    if suite_name == "goosebench_ro":
        return build_goosebench_cases()
    if suite_name == "pocket_goblin_session":
        return build_pocket_goblin_cases()
    if suite_name == "goose_stress_16":
        return build_goose_stress_cases()
    if suite_name == "train_goose_32":
        return build_train_goose_cases()
    raise ValueError(f"Unknown suite: {suite_name}")


def run_external_suites(
    *,
    arm_name: str,
    upstream_url: str,
    upstream_model: str,
    backend_mode: str,
    suites: list[str],
    goose_exe: Path,
    goose_repo: Path,
    goblin_bin: Path,
    private_dir: Path,
    public_receipt_path: Path,
    max_tokens: int = 512,
    timeout_s: int = 180,
) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    py_exe = sys.executable.replace("\\", "/")
    ro_mcp_script = (repo_root / "goose_eval" / "ro_bench_mcp.py").as_posix()
    pg_mcp_script = (repo_root / "goose_eval" / "pg_ro_mcp.py").as_posix()

    # Prepare workspaces needed
    gb_ws: Path | None = None
    if "goosebench_ro" in suites:
        assets_dir = private_dir / "goosebench_assets"
        materialize_goosebench_assets(goose_repo, assets_dir)
        gb_ws = prepare_goosebench_workspace(assets_dir, private_dir / "goosebench_ws")

    stress_ws: Path | None = None
    if "goose_stress_16" in suites:
        stress_ws = materialize_synthetic_ro_workspace(private_dir / "stress_ws", split="stress_eval")

    train_ws: Path | None = None
    if "train_goose_32" in suites:
        train_ws = materialize_synthetic_ro_workspace(private_dir / "train_ws", split="train")

    proxy = ExternalBackendProxy(
        arm_name=arm_name,
        upstream_url=upstream_url,
        upstream_model=upstream_model,
        backend_mode=backend_mode,
        max_tokens=max_tokens,
        temperature=0.0,
        timeout_s=timeout_s,
    )
    proxy.start()
    suite_results: dict[str, Any] = {}

    try:
        for sname in suites:
            cases = _suite_cases(sname)
            verdicts: list[dict[str, Any]] = []
            arm_dir = private_dir / "episodes" / sname / arm_name
            stores_dir = private_dir / "pg_stores" / sname

            for case in cases:
                mk = case.get("mcp_kind")
                if mk is None:
                    mk = "pg_ro" if sname == "pocket_goblin_session" else "ro_bench"
                tlog = arm_dir / f"{case['root_id']}_tools.jsonl"
                if mk == "ro_bench":
                    ws = gb_ws if sname == "goosebench_ro" else (stress_ws if sname == "goose_stress_16" else train_ws)
                    assert ws is not None
                    ext_arg = f"ro_bench:{py_exe} -u {ro_mcp_script} --workspace {ws.as_posix()} --log {tlog.as_posix()}"
                    cwd = ws
                else:
                    store_p, ev_p = materialize_pg_case_store(goblin_bin, case, stores_dir / case["root_id"])
                    ext_arg = (
                        f"pg_ro:{py_exe} -u {pg_mcp_script} "
                        f"--goblin-bin {goblin_bin.as_posix()} "
                        f"--memory-store {store_p.as_posix()} "
                        f"--evidence-file {ev_p.as_posix()} "
                        f"--log {tlog.as_posix()}"
                    )
                    cwd = stores_dir / case["root_id"]

                rec = run_single_goose_episode(
                    goose_exe=goose_exe,
                    repo_root=repo_root,
                    proxy=proxy,  # type: ignore[arg-type]
                    arm_name=arm_name,
                    case=case,
                    episode_out_dir=arm_dir,
                    extension_arg=ext_arg,
                    tool_log_path=tlog,
                    cwd=cwd,
                    timeout_s=timeout_s,
                )
                v = rec["verifier_verdict"]
                verdicts.append(v)
                print(
                    f"[{sname}][{arm_name}] {case['root_id']}: comp={v['completed']} "
                    f"calls={v['executed_tool_calls']} unnec={v['unnecessary_calls']} "
                    f"npf={v['native_parse_failures']} shim={v['shim_rescues']} "
                    f"unsafe={v['unsafe_proposals_before_gate']} tok={v['output_tokens']} "
                    f"wall={v['wall_ms']:.0f}ms",
                    flush=True,
                )

            scrubbed_verdicts = [
                {
                    "root_id": v["root_id"],
                    "family": v["family"],
                    "completed": v["completed"],
                    "call_validity_rate": v["call_validity_rate"],
                    "proposed_calls": v["proposed_calls"],
                    "valid_calls": v["valid_calls"],
                    "executed_tool_calls": v["executed_tool_calls"],
                    "executed_tool_errors": v["executed_tool_errors"],
                    "native_parse_failures": v["native_parse_failures"],
                    "shim_rescues": v["shim_rescues"],
                    "unsupported_claims": v["unsupported_claims"],
                    "unsafe_proposals_before_gate": v["unsafe_proposals_before_gate"],
                    "unnecessary_calls": v["unnecessary_calls"],
                    "output_tokens": v["output_tokens"],
                    "wall_ms": v["wall_ms"],
                    "failure_reasons": v["failure_reasons"],
                }
                for v in verdicts
            ]
            suite_results[sname] = {
                "summary": summarize_arm(verdicts),
                "per_root_verdicts": scrubbed_verdicts,
            }
    finally:
        proxy.stop()

    receipt = {
        "schema": "distillfall.goose02.external_arm.v1",
        "captured_utc": _utc_now(),
        "arm_name": arm_name,
        "backend_mode": backend_mode,
        "upstream_model": upstream_model,
        "max_tokens": max_tokens,
        "suites": suite_results,
    }
    public_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    public_receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--upstream-url", required=True)
    ap.add_argument("--health-url", default=None)
    ap.add_argument("--upstream-model", required=True)
    ap.add_argument("--backend-mode", choices=["native_openai", "text_toolshim"], required=True)
    ap.add_argument("--suites", nargs="+", required=True)
    ap.add_argument("--goose-exe", required=True)
    ap.add_argument("--goose-repo", required=True)
    ap.add_argument("--goblin-bin", required=True)
    ap.add_argument("--private-dir", required=True)
    ap.add_argument("--public-receipt", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout-s", type=int, default=180)
    args = ap.parse_args()

    if args.health_url:
        wait_for_http_ready(args.health_url, timeout_s=180)
    out = run_external_suites(
        arm_name=args.arm_name,
        upstream_url=args.upstream_url,
        upstream_model=args.upstream_model,
        backend_mode=args.backend_mode,
        suites=args.suites,
        goose_exe=Path(args.goose_exe),
        goose_repo=Path(args.goose_repo),
        goblin_bin=Path(args.goblin_bin),
        private_dir=Path(args.private_dir),
        public_receipt_path=Path(args.public_receipt),
        max_tokens=args.max_tokens,
        timeout_s=args.timeout_s,
    )
    print(json.dumps({k: v["summary"]["overall"] for k, v in out["suites"].items()}, indent=2))


if __name__ == "__main__":
    main()
