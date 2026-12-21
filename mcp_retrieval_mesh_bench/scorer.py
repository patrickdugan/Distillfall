"""Reusable training-eval hook & CLI scorer for MCPRetrievalMeshBench v1.0.

Example usage in any future trainer (DG, Inky, TRM, LDT, MoLT):
    from mcp_retrieval_mesh_bench.scorer import score_predictions
    report = score_predictions(data_dir, split="dev", preds_path=preds_jsonl, arm_name="dg_step_50")

CLI:
    python -m mcp_retrieval_mesh_bench.scorer --data-dir runs/mcp-retrieval-mesh-bench-v1/data --split sealed_eval --preds path/to/preds.jsonl --arm my_arm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from mcp_retrieval_mesh_bench.dataset import load_split
from mcp_retrieval_mesh_bench.schema import evaluate_predictions, sha256_text


def verify_split_sha(data_dir: Path, split: str) -> str:
    manifest_path = data_dir / "manifest.json"
    split_path = data_dir / f"{split}.jsonl"
    raw = split_path.read_text(encoding="utf-8")
    actual = sha256_text(raw)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest.get("splits", {}).get(split, {}).get("sha256")
        if expected and actual != expected:
            raise ValueError(f"split {split} sha256 mismatch: expected={expected} actual={actual}")
    return actual


def score_predictions(
    data_dir: Path,
    *,
    split: str,
    preds_path: Path | None = None,
    preds: Sequence[Mapping[str, Any]] | None = None,
    arm_name: str,
    params: int = 0,
    eval_basis: str = "LIVE_MESH_BENCH",
    deadline_ms: float = 4000.0,
    feature_collisions: int = 0,
    baseline_per_root: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    split_sha = verify_split_sha(data_dir, split)
    roots = load_split(data_dir, split)
    if preds is None:
        if preds_path is None:
            raise ValueError("pass either preds_path or preds")
        preds = [json.loads(ln) for ln in preds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    summary, receipts = evaluate_predictions(
        roots,
        preds,
        arm_name=arm_name,
        params=params,
        eval_basis=eval_basis,
        deadline_ms=deadline_ms,
        feature_collisions=feature_collisions,
        baseline_per_root=baseline_per_root,
    )
    summary["split"] = split
    summary["split_sha256"] = split_sha
    # Keep receipts out of stdout summary JSON by default; return cleanly if needed via evaluate_predictions.
    summary.pop("_per_root_exact", None)
    summary["n_receipts"] = len(receipts)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Score predictions against MCPRetrievalMeshBench v1.0")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", choices=("train", "dev", "sealed_eval"), default="dev")
    ap.add_argument("--preds", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--params", type=int, default=0)
    ap.add_argument("--deadline-ms", type=float, default=4000.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    res = score_predictions(
        Path(args.data_dir),
        split=args.split,
        preds_path=Path(args.preds),
        arm_name=args.arm,
        params=args.params,
        deadline_ms=args.deadline_ms,
    )
    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
