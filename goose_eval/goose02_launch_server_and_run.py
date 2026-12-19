"""Supervised server + Goose suite runner (ensures clean teardown of llama-server or npu_deli server)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from goose_eval.goose02_run_external import run_external_suites, wait_for_http_ready


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-cmd-json", default=None, help="JSON list of exact server command argv")
    ap.add_argument("--server-cmd-file", default=None, help="Path to JSON file containing exact server command argv")
    ap.add_argument("--server-env", action="append", default=[], help="KEY=VALUE env overrides for server")
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--health-url", required=True)
    ap.add_argument("--upstream-url", required=True)
    ap.add_argument("--upstream-model", required=True)
    ap.add_argument("--arm-name", required=True)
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

    srv_env = os.environ.copy()
    for kv in args.server_env:
        k, v = kv.split("=", 1)
        srv_env[k] = v

    log_path = Path(args.server_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if args.server_cmd_file:
        server_cmd = json.loads(Path(args.server_cmd_file).read_text(encoding="utf-8"))
    elif args.server_cmd_json:
        server_cmd = json.loads(args.server_cmd_json)
    else:
        raise SystemExit("Either --server-cmd-file or --server-cmd-json is required")
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            server_cmd,
            env=srv_env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            wait_for_http_ready(args.health_url, timeout_s=240)
            print(f"[launcher] Server ready at {args.health_url} (pid={proc.pid})", flush=True)
            run_external_suites(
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
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
