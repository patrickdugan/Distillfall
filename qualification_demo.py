"""A synthetic Distillfall qualification exercise with no external dependencies."""

import argparse
import json
from pathlib import Path

from qualification import CONTROLS, SYSTEMS, freeze, pin


def decision(route):
    return {
        "action": "route" if route else "abstain",
        "evidence_ids": ["ticket"] if route else [],
    }


def fixture(n=40):
    plan = {
        "protocol_sha256": pin("synthetic shared decoder"),
        "systems": {s: pin("synthetic " + s) for s in SYSTEMS},
        "routes": ["plain", "scan"],
        "quotas": {"dispatch": n},
        "max_calls": 6 * n,
        "forced": True,
        "filter_only": True,
        "require_nats": True,
    }
    excluded = {
        "families": ["archive"],
        "forms": ["Retired wording for @"],
        "bodies": [pin("old document")],
    }
    panel, observations = [], []
    for i in range(n):
        first = i % 2 == 0
        title = f"Team {i}"
        a, b = "active", "backup"
        template = (
            "The ^ desk has the ticket. The ~ desk is closed."
            if first
            else "The ~ desk is closed. The ^ desk has the ticket."
        )

        def note(x, y, pattern=template):
            return pattern.replace("^", x).replace("~", y)

        pos, swap = note(a, b), note(b, a)
        inputs = {
            "witness": title + " assigned the ticket to its active desk.",
            "positive": pos,
            "swap": swap,
            "other": "The active desk requested a ticket.",
            "plain": "Dispatch log. " + (pos if first else swap),
            "scan": "Desk notes. " + (pos if i % 4 < 2 else swap) if i % 4 != 2 else "",
        }
        case = {
            "case_id": f"private-case-{i}",
            "family_id": f"private-source-{i}",
            "body_sha256": pin(title),
            "task_family": "dispatch",
            "question": (
                f"Does {title} have an active ticket?"
                if i % 3
                else f"Is the active desk assigned a ticket at {title}?"
            ),
            "question_form": "Does @ have an active ticket?"
            if i % 3
            else "Is the active desk assigned a ticket at @?",
            "position": "first" if first else "second",
            "split": "confirmation",
            "arms": {},
        }
        for arm, body in inputs.items():
            supported = arm == "witness" or body.endswith(pos)
            root = f"private-root-{i}-{arm}"
            gold = {"root_id": root, "input": body, **decision(supported)}
            obs = {"root_id": root, "stopped": True}
            if arm in CONTROLS:
                gold["form"] = None if arm == "witness" else body
                obs["forced"] = {}
            else:
                gold["retrieved"] = [case["family_id"], f"neighbor-{i // 2}"]
            for j, side in enumerate(SYSTEMS):
                # The candidate gains on controlled swaps but refuses useful live evidence.
                accept = bool(body)
                if side == "prior":
                    accept = supported or (arm == "swap" and i % 3 == 0)
                elif side == "candidate":
                    accept = supported and (arm in CONTROLS or i % 5 != 0)
                pred = decision(accept)
                if arm in CONTROLS:
                    if side != "raw":
                        obs["forced"][side] = pred.copy()
                elif body:
                    pred.update(
                        route_confidence=0.9 if accept else 0.1,
                        nll_nats=3 - j,
                        target_tokens=2,
                        target_token_ids=[11, 12, 13],
                        target_mask=[0, 1, 1],
                    )
                obs[side] = pred
            case["arms"][arm] = gold
            observations.append(obs)
        panel.append(case)
    lock = freeze(plan, excluded, panel)
    run = {
        "lock_sha256": pin(lock),
        "systems": plan["systems"].copy(),
        "rows": observations,
    }
    return plan, excluded, panel, lock, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    path = parser.parse_args().directory
    path.mkdir()
    plan, excluded, panel, lock, run = fixture()
    for name, data in (
        ("plan", plan),
        ("excluded", excluded),
        ("panel", panel),
        ("run", run),
    ):
        (path / (name + ".json")).write_text(
            json.dumps(data, indent=2), encoding="utf8"
        )
    print("Synthetic example", pin(lock))


if __name__ == "__main__":
    main()
