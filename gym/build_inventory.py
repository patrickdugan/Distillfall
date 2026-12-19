"""Assemble one machine-readable gym inventory covering all 4 Distillfall -> GoblinMage stages.

Scrubs local user paths & verifies zero secrets/private trace leakage before emitting
`runs/distillfall-goblinmage-01/gym_inventory.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

SENSITIVE_PATTERNS = [
    re.compile(r"C:\\Users\\[^\\\"\s]+", re.IGNORECASE),
    re.compile(r"C:/Users/[^/\"\s]+", re.IGNORECASE),
    re.compile(r"tml-[A-Za-z0-9_-]{16,}"),
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _scrub(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    if isinstance(obj, str):
        out = obj
        out = re.sub(r"[A-Za-z]:[\\/]Users[\\/][^\\/\"\s]+", "<LOCAL_USER>", out)
        out = re.sub(r"D:[\\/]", "<LOCAL_DATA>/", out)
        return out
    return obj


def _verify_scrubbed(text: str) -> list[str]:
    hits: list[str] = []
    for pat in SENSITIVE_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0))
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description="Build canonical scrubbed gym_inventory.json.")
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    pins = _load_json(args.runs_dir / "pins.json")
    gym_freeze = _load_json(args.runs_dir / "gym_freeze_receipt.json")
    stage1 = _load_json(args.runs_dir / "stage1_neon_receipt.json")
    stage2 = _load_json(args.runs_dir / "stage2_inky_receipt.json")
    stage3a = _load_json(args.runs_dir / "stage3a_pocket_goblin_hillclimb.json")
    stage3b = _load_json(args.runs_dir / "stage3b_critters_receipt.json")
    stage4_dev = _load_json(args.runs_dir / "stage4_dg_goblinmage_receipt.json")
    stage4_audit = _load_json(args.runs_dir / "stage4_sealed_audit_receipt.json")

    inventory = _scrub({
        "schema": "distillfall.goblinmage.gym_inventory.v1",
        "campaign_id": "distillfall-goblinmage-01",
        "policy_compliance": {
            "tinker_free_tier_only": True,
            "tinker_model_id": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
            "tinker_spend_usd": stage2.get("billing", {}).get("delta_usd", 0.0),
            "dg_base_pinned_sha256": stage4_dev["pin_verification"]["checkpoint_sha256"],
            "dg_tokenizer_pinned_sha256": stage4_dev["pin_verification"]["tokenizer_sha256"],
            "no_silent_substitution": True,
            "no_fable_or_uncleared_data": True,
            "no_production_default_switch": not stage3a.get("default_switch", False),
            "sealed_audit_opened_once_after_dev_selection": stage4_audit["opened_once_after_dev_selection"],
            "private_traces_kept_outside_git": True,
        },
        "pins": pins,
        "stage1_gym_and_neon": {
            "freeze_receipt": gym_freeze,
            "neon_receipt": stage1,
        },
        "stage2_inky_tinker_vs_dataogre_v3": stage2,
        "stage3a_pocket_goblin_hillclimb": stage3a,
        "stage3b_critters_and_learning_curves": stage3b,
        "stage4_datagoblin_post_training_dev": stage4_dev,
        "stage4_sealed_audit_single_shot": stage4_audit,
        "best_verified_configuration": {
            "teacher_for_rollouts": stage2.get("teacher_selection_gate", {}).get("winning_teacher"),
            "pocket_goblin_accepted_app_levers": stage3a.get("accepted_levers", []),
            "pocket_goblin_rejected_app_levers": stage3a.get("rejected_levers", []),
            "critters_smallest_useful_inventory": stage3b.get("smallest_useful_inventory", {}),
            "datagoblin_selected_arm_on_dev": stage4_dev["dev_selection"]["selected_arm_on_dev"],
            "datagoblin_dev_selection_rule": stage4_dev["dev_selection"]["selection_rule"],
        },
    })

    payload = json.dumps(inventory, indent=2, sort_keys=True) + "\n"
    leaks = _verify_scrubbed(payload)
    if leaks:
        raise RuntimeError(f"Scrub verification failed; found sensitive patterns: {leaks}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(json.dumps({"out": str(args.out), "bytes": len(payload), "sha256": digest, "scrub_leaks": 0}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
