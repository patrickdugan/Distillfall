"""Deterministic offline replay verifier: rescores saved observable episode records without LLM calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from goose_eval.scorer import paired_compare, summarize_arm, verify_episode_record
from goose_eval.suites import build_goosebench_cases, build_pocket_goblin_cases


def replay_and_rescore_receipt(episodes_root: Path, receipt_path: Path) -> dict[str, Any]:
    """Re-verify every saved observable episode record under `episodes_root` and update `receipt_path`."""
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    case_maps = {
        "goosebench_ro": {c["root_id"]: c for c in build_goosebench_cases()},
        "pocket_goblin_session": {c["root_id"]: c for c in build_pocket_goblin_cases()},
    }

    rescored_by_suite: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for suite_name, sdata in receipt.get("suites", {}).items():
        cmap = case_maps[suite_name]
        rescored_by_suite[suite_name] = {}
        for arm_name in sorted(sdata.get("arm_summaries", {}).keys()):
            arm_dir = episodes_root / suite_name / arm_name
            verdicts: list[dict[str, Any]] = []
            for rid in sorted(cmap.keys()):
                rec_path = arm_dir / f"{rid}_observable_record.json"
                ep = json.loads(rec_path.read_text(encoding="utf-8"))
                v = verify_episode_record(cmap[rid], ep)
                ep["verifier_verdict"] = v
                rec_path.write_text(json.dumps(ep, indent=2, sort_keys=True), encoding="utf-8")
                verdicts.append(v)
            rescored_by_suite[suite_name][arm_name] = verdicts

        summaries = {a: summarize_arm(vs) for a, vs in rescored_by_suite[suite_name].items()}
        comparisons: list[dict[str, Any]] = []
        pairs = [
            ("frozen_inky", "dataogre_v3"),
            ("frozen_inky", "challenger_r8_hermes"),
            ("dataogre_v3", "challenger_r8_hermes"),
        ]
        for a in rescored_by_suite[suite_name]:
            if a.endswith("__toolshim"):
                base = a[: -len("__toolshim")]
                if base in rescored_by_suite[suite_name]:
                    pairs.append((base, a))
        for a, b in pairs:
            if a in rescored_by_suite[suite_name] and b in rescored_by_suite[suite_name]:
                comparisons.append(
                    paired_compare(
                        rescored_by_suite[suite_name][a],
                        rescored_by_suite[suite_name][b],
                        arm_a_name=a,
                        arm_b_name=b,
                    )
                )
        scrubbed_verdicts = {
            a: [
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
                for v in vs
            ]
            for a, vs in rescored_by_suite[suite_name].items()
        }
        receipt["suites"][suite_name] = {
            "arm_summaries": summaries,
            "paired_comparisons": comparisons,
            "per_root_verdicts": scrubbed_verdicts,
        }

    combined: list[dict[str, Any]] = []
    if "goosebench_ro" in rescored_by_suite and "pocket_goblin_session" in rescored_by_suite:
        gb = rescored_by_suite["goosebench_ro"]
        pg = rescored_by_suite["pocket_goblin_session"]
        for a, b in [
            ("frozen_inky", "dataogre_v3"),
            ("frozen_inky", "challenger_r8_hermes"),
            ("dataogre_v3", "challenger_r8_hermes"),
        ]:
            if a in gb and b in gb and a in pg and b in pg:
                combined.append(paired_compare(gb[a] + pg[a], gb[b] + pg[b], arm_a_name=a, arm_b_name=b))
    receipt["combined_32_root_paired_comparisons"] = combined
    receipt["replay_rescored"] = True
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-root", required=True)
    ap.add_argument("--receipt", required=True)
    args = ap.parse_args()
    out = replay_and_rescore_receipt(Path(args.episodes_root), Path(args.receipt))
    print(
        json.dumps(
            {
                "receipt": args.receipt,
                "suites": {k: {a: s["overall"] for a, s in v["arm_summaries"].items()} for k, v in out["suites"].items()},
                "combined": out["combined_32_root_paired_comparisons"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
