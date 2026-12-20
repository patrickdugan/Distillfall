"""Optional custodial replay adapter for DG-EVAL-07. No inference, training or export of inputs."""

import argparse
import json
import unicodedata
from pathlib import Path

import qualification as q

BODIES = "874419c4bfc0f3492d0c09896ed704c7b7ca06a80b01c429e0064c590a7c9e1d"
EXCLUDED = "2cf4734f28d3a9019776c0ffba18e733d0a0a36c61dd5eb2354483237152fa05"
RECEIPT = "83b8e582089e3ca3d0109432aa0ebe1bccd316d562e09ca88f02934fabb49ee6"
KEYS = {
    "clean": "witness",
    "subject": "swap",
    "relation": "other",
    "positive": "positive",
    "plain": "plain",
    "scan": "scan",
}


def family(pid):
    title = unicodedata.normalize(
        "NFKD", pid.casefold().removesuffix(".md").split("(")[0]
    )
    return "".join(c for c in title if c.isalnum())


def convert(panel, answers, prior, model, bodies, dg):
    # Use the frozen DG string normalizer. A wrong attempt remains a route
    # even if the visible evidence is unsupported or the value is incorrect.
    def decision(value):
        ids = (
            []
            if dg.grade(value, ["UNKNOWN"])
            else [dg.sha(dg.resolution.normalize(value))]
        )
        return {"action": "route" if ids else "abstain", "evidence_ids": ids}

    cases, rows = [], []
    for r, s in zip(panel["rows"], panel["support"], strict=True):
        question = r["question"]
        canonical = dg.resolution.canonical(question)
        alias = r["aliases"][0]
        forms = {
            "clean": None,
            "positive": r["frame"],
            "subject": r["swapped_frame"],
            "relation": r["role_group"],
        }
        arms = {}
        for k, arm in KEYS.items():
            note = r["notes"][k]
            rid = dg.sha((r["source"], k))
            gold = {
                "input": note,
                "root_id": rid,
                **decision(alias if s[k] else "UNKNOWN"),
            }
            if k in forms:
                gold["form"] = forms[k]
            else:
                gold["retrieved"] = [family(p) for p in r["top"]]
            arms[arm] = gold
            raw = (
                answers[dg.sha((note, question))]
                if note
                else {"text": "UNKNOWN", "stop": True}
            )
            obs = {"root_id": rid, "stopped": raw["stop"], "raw": decision(raw["text"])}
            for side, verifier, params in (
                ("prior", dg.resolution, prior),
                ("candidate", dg.work_credit, model),
            ):
                obs[side] = decision(
                    verifier.decide(params, canonical, note, raw["text"])
                )
                if k in forms:
                    obs.setdefault("forced", {})[side] = decision(
                        verifier.decide(params, canonical, note, alias)
                    )
            rows.append(obs)
        cases.append(
            {
                "case_id": r["source"],
                "family_id": family(r["source"]),
                "body_sha256": bodies[r["source"]],
                "task_family": r["kind"],
                "position": "first" if r["first"] else "second",
                "question_form": r["qgroup"],
                "question": question,
                "split": "confirmation",
                "arms": arms,
            }
        )
    return cases, rows


def compare(report, receipt):
    """Check every overall primary and control cell, route margins and the hold."""
    source = receipt["groups"]["all"]
    checked = 0

    def metric(new, old):
        for name, side in (("raw", "raw"), ("prior", "dg06"), ("candidate", "dg07")):
            if side not in old:
                continue
            q.require(
                all(new[name][k] == old[side][k] for k in ("success", "n")), "margins"
            )
            if name == "candidate":
                continue
            a, b = new[name + "_to_candidate"], old[side + "_to_dg07"]
            q.require(
                all(
                    a[k] == b[k]
                    for k in ("pass_pass", "fail_pass", "pass_fail", "fail_fail")
                ),
                "transitions",
            )

    for mode in ("forced", "generated"):
        for name, old in source[mode].items():
            metric(report[mode][KEYS.get(name, name)], old)
            checked += 1
        for kind in ("director", "film_year"):
            metric(
                report[mode]["slices"]["task_family_" + kind],
                receipt["groups"][kind][mode]["pair"],
            )
            checked += 1
        for position in ("first", "second"):
            metric(
                report[mode]["slices"]["position_" + position],
                receipt["strata"][position][mode],
            )
            checked += 1
    for name, route in report["routes"].items():
        old = source[name]
        q.require(
            route["empty"] == old["empty"] and route["supported"] == old["supported"],
            "route volume",
        )
        for k, original in (
            ("supported_accuracy", "supported_accuracy"),
            ("policy", "policy"),
            ("refusal", "abstention"),
            ("visible_refusal", "nonempty_abstention"),
        ):
            if old[original] is not None:
                metric(route[k], old[original])
                checked += 1
        for label, side in zip(q.SYSTEMS, ("raw", "dg06", "dg07"), strict=True):
            for k, original in (("passes", "task"), ("coverage", "coverage")):
                q.require(
                    route["task"][label][k]["success"]
                    == old[original][side]["success"],
                    "task totals",
                )
    q.require(report["decision"] == receipt["decision"], "decision")
    return checked


def replay(folder, prior_path):
    from datagoblin.hillclimb import work_eval as dg

    root = (
        Path(dg.__file__).resolve().parents[3] / "training/posttraining/gyms/dg_eval07"
    )
    receipt = q.read(root / "evidence/work.json")
    q.require(q.pin(receipt) == RECEIPT, "receipt")
    p, a, prior, m, bodies, excluded = [
        q.read(path)
        for path in (
            folder / "panel.json",
            folder / "answers.json",
            prior_path,
            folder / "fit3/model.json",
            folder / "bodies.json",
            folder / "excluded.json",
        )
    ]
    for obj, expected in (
        (p, dg.PANEL),
        (a, dg.ANSWERS),
        (prior, dg.resolution.MODEL),
        (m, dg.work_credit.MODEL),
    ):
        q.require(dg.sha(obj) == expected, "changed source input")
    q.require(q.pin(bodies) == BODIES and q.pin(excluded) == EXCLUDED, "inventory")
    dg.validate(p, a)
    plan = {
        "systems": {
            "raw": dg.ANSWERS,
            "prior": dg.resolution.MODEL,
            "candidate": dg.work_credit.MODEL,
        },
        "protocol_sha256": q.digest(
            (root / "PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")
        ),
        "routes": ["plain", "scan"],
        "quotas": dg.QUOTA,
        "max_calls": 480,
        "forced": True,
        "filter_only": True,
    }
    cases, obs = convert(p, a, prior, m, bodies, dg)
    lock = q.freeze(plan, excluded, cases)
    run = {"lock_sha256": q.pin(lock), "systems": plan["systems"], "rows": obs}
    report = q.evaluate(plan, excluded, cases, lock, q.pin(lock), run)
    checks = compare(report, receipt)
    return {
        "schema": "distillfall.dg07.replay.v1",
        "reference_sha256": RECEIPT,
        "comparisons": checks,
        "lock": lock,
        "report": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("private", "prior", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    args = parser.parse_args()
    result = replay(args.private, args.prior)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(result["comparisons"], result["report"]["decision"], q.pin(result))


if __name__ == "__main__":
    main()
