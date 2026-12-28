"""CLI entry point for Research Trajectory Refinery II (RTR-II)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .controls import run_rtr_ii_falsifying_controls
from .ledger import DEFAULT_SCRATCH, write_offline_ledger_bundle
from .party import run_live_party_pilot
from .schema import export_rtr_ii_json_schemas


def main() -> None:
    ap = argparse.ArgumentParser(prog="refinery_v2")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_schema = sub.add_parser("export-schema")
    p_schema.add_argument("--out-dir", type=Path, required=True)

    p_ctrl = sub.add_parser("run-controls")
    p_ctrl.add_argument("--out", type=Path, default=None)

    p_led = sub.add_parser("build-ledger")
    p_led.add_argument("--out-dir", type=Path, required=True)
    p_led.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH)
    p_led.add_argument("--write-full-ledger", action="store_true")

    p_live = sub.add_parser("run-live-party")
    p_live.add_argument("--out-dir", type=Path, required=True)
    p_live.add_argument("--cache-dir", type=Path, required=True)
    p_live.add_argument("--n-roots", type=int, default=24)
    p_live.add_argument("--no-prime", action="store_true")

    args = ap.parse_args()
    if args.cmd == "export-schema":
        paths = export_rtr_ii_json_schemas(args.out_dir)
        print(json.dumps({"exported": [str(p) for p in paths]}, indent=2))
    elif args.cmd == "run-controls":
        res = run_rtr_ii_falsifying_controls()
        txt = json.dumps(res, indent=2) + "\n"
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(txt, encoding="utf-8", newline="\n")
        print(txt)
        if not res["all_passed"]:
            raise SystemExit(1)
    elif args.cmd == "build-ledger":
        res = write_offline_ledger_bundle(
            args.out_dir,
            scratch_root=args.scratch_root,
            write_full_ledger_jsonl=args.write_full_ledger,
        )
        print(json.dumps(res["exported"]["overall"], indent=2))
        print(f"ledger_sha256={res['ledger_sha256']}")
        print(f"total_cross_source_duplicates_caught={res['total_cross_source_duplicates_caught']}")
    elif args.cmd == "run-live-party":
        res = run_live_party_pilot(
            args.out_dir,
            n_roots=args.n_roots,
            cache_dir=args.cache_dir,
            use_prime=not args.no_prime,
        )
        print(json.dumps(res["exported"]["overall"], indent=2))
        print(f"live_ledger_sha256={res['live_ledger_sha256']}")


if __name__ == "__main__":
    main()
