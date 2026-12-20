"""Offline paired evidence qualification. The frozen plan and outcomes stay separate."""

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import eval_decision as grader
import qualification_stats as stats

SYSTEMS = ("raw", "prior", "candidate")
CONTROLS = ("witness", "positive", "swap", "other")
PAIR = ("positive", "swap")
DEFAULTS = {
    "pair": 0.85,
    "gain": 0.10,
    "slice": 0.75,
    "side": 0.90,
    "witness": 0.95,
    "legacy_joint": 0.85,
    "generated": 0.90,
    "wilson_floor": 0.80,
    "retention": 0.95,
    "joint": 0.80,
    "accuracy": 0.80,
    "tolerance": 0.05,
    "refusal": 0.85,
    "min_supported": 20,
    "min_unsupported": 10,
    "termination": 0.95,
}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def read(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pin(obj):
    return digest(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )


def code_pin():
    return pin(
        [
            digest(Path(f).read_bytes().replace(b"\r\n", b"\n"))
            for f in (__file__, grader.__file__, stats.__file__)
        ]
    )


def sha(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def text(x):
    return isinstance(x, str) and bool(x.strip())


def tokens(s):
    require(text(s), "missing wording")
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold())


def form(s):
    # Do not allow a mere change in the slot orientation to create a fresh template.
    out = " ".join(
        tokens(
            s.replace("@", " entity ").replace("~", " entity ").replace("%", " value ")
        )
    )
    require(bool(out), "blank form")
    return out


def fields(obj, required, optional=()):
    require(
        isinstance(obj, dict)
        and set(required) <= set(obj) <= set(required) | set(optional),
        "schema",
    )


def check_action(row):
    ids = row["evidence_ids"]
    require(
        isinstance(ids, list) and all(map(text, ids)) and len(set(ids)) == len(ids),
        "evidence IDs",
    )
    require(
        row["action"] == ("route" if ids else "abstain"), "action and evidence disagree"
    )


def config(plan):
    fields(
        plan,
        ("systems", "protocol_sha256", "routes", "quotas", "forced", "max_calls"),
        ("thresholds", "draws", "filter_only", "require_nats"),
    )
    fields(plan["systems"], SYSTEMS)
    require(
        all(sha(v) for v in plan["systems"].values()) and sha(plan["protocol_sha256"]),
        "unpinned systems",
    )
    require(
        plan["systems"]["prior"] != plan["systems"]["candidate"],
        "identical system pins",
    )
    for flag in ("forced", "filter_only", "require_nats"):
        require(type(plan.get(flag, False)) is bool, "boolean setting")
    routes, quotas = plan["routes"], plan["quotas"]
    require(
        isinstance(routes, list)
        and routes
        and len(routes) == len(set(routes))
        and not set(routes) & set(CONTROLS),
        "routes",
    )
    require(
        isinstance(quotas, dict)
        and quotas
        and all(type(n) is int and n > 0 for n in quotas.values()),
        "quotas",
    )
    require(
        all(re.fullmatch(r"[a-z][a-z0-9_]{0,39}", k) for k in [*routes, *quotas]),
        "public label",
    )
    require(type(plan["max_calls"]) is int and plan["max_calls"] > 0, "input budget")
    draws = plan.get("draws", 10000)
    require(type(draws) is int and 1000 <= draws <= 100000, "resampling budget")
    overrides = plan.get("thresholds", {})
    fields(overrides, (), DEFAULTS)
    limits = DEFAULTS | overrides
    for key, val in limits.items():
        if key.startswith("min_"):
            require(type(val) is int and val >= 1, "minimum count")
        else:
            require(type(val) in (float, int) and 0 <= val <= 1, "rate bound")
    return limits


def freeze(plan, excluded, panel):
    """Pin plans before inference. Exclusions cover training, calibration and retired panels."""
    limits = config(plan)
    fields(excluded, ("families", "bodies", "forms"))
    for values in excluded.values():
        require(
            isinstance(values, list) and values and all(map(text, values)),
            "empty exclusion inventory",
        )
    require(all(map(sha, excluded["bodies"])), "body inventory")
    denied = {form(t) for t in excluded["forms"]}
    blocked = set(excluded["families"])
    bodies = set(excluded["bodies"])
    require(isinstance(panel, list) and panel, "missing cases")
    cases, roots, fresh, seen = set(), set(), set(), {}
    questions = set()
    n_inputs = 0
    for c in panel:
        fields(
            c,
            (
                "case_id",
                "family_id",
                "body_sha256",
                "task_family",
                "position",
                "question",
                "question_form",
                "arms",
                "split",
            ),
        )
        require(c["split"] == "confirmation", "confirmation split only")
        require(text(c["case_id"]) and c["case_id"] not in cases, "duplicate case")
        cases.add(c["case_id"])
        require(c["position"] in ("first", "second"), "assignment order")
        family, body = c["family_id"], c["body_sha256"]
        require(
            text(family) and family not in blocked and sha(body) and body not in bodies,
            "retired source",
        )
        require(seen.setdefault(body, family) == family, "body reused across families")
        identity = family, tuple(tokens(c["question"]))
        require(
            identity[1] and identity not in questions, "repeated question in family"
        )
        questions.add(identity)
        fresh.add(form(c["question_form"]))
        arms = c["arms"]
        labels = {}
        fields(arms, (*CONTROLS, *plan["routes"]))
        for key, row in arms.items():
            route = key in plan["routes"]
            fields(
                row,
                (
                    "root_id",
                    "action",
                    "evidence_ids",
                    "input",
                    "retrieved" if route else "form",
                ),
            )
            rid = row["root_id"]
            require(text(rid) and rid not in roots, "duplicate root")
            roots.add(rid)
            check_action(row)
            require(
                isinstance(row["input"], str)
                and (row["input"] == "" or text(row["input"])),
                "input",
            )
            n_inputs += bool(row["input"])
            target = sorted(row["evidence_ids"])
            require(
                labels.setdefault(row["input"], target) == target,
                "conflicting visible labels",
            )
            if route:
                found = row["retrieved"]
                require(
                    isinstance(found, list)
                    and (found or not row["input"])
                    and all(map(text, found))
                    and not blocked.intersection(found),
                    "retrieval overlap",
                )
                require(
                    row["input"] or row["action"] == "abstain", "empty supported note"
                )
            else:
                require(
                    text(row["input"])
                    and (row["action"] == "route") == (key in ("positive", "witness")),
                    "control label",
                )
                if key != "witness":
                    fresh.add(form(row["form"]))
                else:
                    require(row["form"] is None, "natural witness")
        a, b = (arms[k]["input"] for k in PAIR)
        require(
            tokens(a) != tokens(b) and Counter(tokens(a)) == Counter(tokens(b)),
            "unmatched swap",
        )
        require(
            arms["positive"]["evidence_ids"] == arms["witness"]["evidence_ids"],
            "inconsistent proposed value",
        )
    require(not denied & fresh, "retired wording")
    require(
        Counter(c["task_family"] for c in panel) == plan["quotas"], "unfilled quotas"
    )
    require(n_inputs <= plan["max_calls"], "input budget exceeded")
    return {
        "schema": "distillfall.qualification.lock.v1",
        "plan_sha256": pin(plan),
        "grader_sha256": code_pin(),
        "exclusion_sha256": pin(excluded),
        "panel_sha256": pin(panel),
        "limits": limits,
        "cases": len(panel),
        "roots": len(roots),
        "families": len(set(seen.values())),
        "forms": len(fresh),
        "nonempty_inputs": n_inputs,
        "blocked_forms": len(denied),
    }


def prediction(pred, forced=False):
    extra = (
        "route_confidence",
        "nll_nats",
        "target_tokens",
        "target_token_ids",
        "target_mask",
        "target_tokens_sha256",
    )
    fields(pred, ("action", "evidence_ids"), () if forced else extra)
    check_action(pred)
    prob = pred.get("route_confidence", 0)
    require(type(prob) in (int, float) and 0 <= prob <= 1, "confidence")
    if any(k in pred for k in extra[1:]):
        nll, n = pred.get("nll_nats"), pred.get("target_tokens")
        require(
            type(nll) in (float, int)
            and math.isfinite(nll)
            and nll >= 0
            and type(n) is int
            and n > 0,
            "loss",
        )
        ids = pred.get("target_token_ids")
        if "target_tokens_sha256" in pred:
            require(sha(pred["target_tokens_sha256"]), "alignment digest")
        if ids is not None:
            require(
                isinstance(ids, list)
                and ids
                and all(type(i) is int and i >= 0 for i in ids),
                "token ids",
            )
            mask = pred.get("target_mask", [1] * len(ids))
            require(
                isinstance(mask, list)
                and len(mask) == len(ids)
                and all(type(x) in (int, bool) and x in (0, 1) for x in mask)
                and sum(mask) == n,
                "binary supervision mask",
            )
            aligned = grader.target_alignment_sha256(ids, mask)
            require(
                pred.get("target_tokens_sha256", aligned) == aligned,
                "alignment mismatch",
            )
        else:
            require(
                "target_mask" not in pred and sha(pred.get("target_tokens_sha256")),
                "missing target alignment",
            )


def validate_run(plan, panel, run, lock):
    fields(run, ("lock_sha256", "systems", "rows"))
    require(
        run["lock_sha256"] == pin(lock) and run["systems"] == plan["systems"],
        "different run or policy",
    )
    require(isinstance(run["rows"], list), "observations")
    rows = {}
    for row in run["rows"]:
        rid = row["root_id"]
        require(text(rid) and rid not in rows, "duplicate observation")
        rows[rid] = row
    require(
        set(rows) == {r["root_id"] for c in panel for r in c["arms"].values()},
        "incomplete or extra observations",
    )
    for c in panel:
        for key, arm in c["arms"].items():
            row = rows[arm["root_id"]]
            forced = plan["forced"] and key in CONTROLS
            fields(
                row, ["root_id", "stopped", *SYSTEMS] + (["forced"] if forced else [])
            )
            require(type(row["stopped"]) is bool, "termination")
            for side in SYSTEMS:
                pred = row[side]
                prediction(pred)
                if not arm["input"]:
                    require("nll_nats" not in pred, "loss on automatic refusal")
                    require(
                        row["stopped"] and pred["action"] == "abstain",
                        "automatic refusal",
                    )
                if plan.get("filter_only") and pred["action"] == "route":
                    require(
                        pred["evidence_ids"] == row["raw"]["evidence_ids"],
                        "filter rewrote answer",
                    )
            if forced:
                fields(row["forced"], SYSTEMS[1:])
                for pred in row["forced"].values():
                    prediction(pred, True)
                    require(
                        pred["evidence_ids"]
                        in ([], c["arms"]["positive"]["evidence_ids"]),
                        "forced value changed",
                    )
    return rows


def comparison(cases, bits, draws, components=None):
    sides = tuple(bits)
    out = {s: stats.rate(values) for s, values in bits.items()}
    extra = {}
    if components is not None:
        extra = {
            "question": [form(c["question_form"]) for c in cases],
            "frame": [form(c["arms"]["positive"]["form"]) for c in cases],
            "retrieval": components,
        }
    for side in sides:
        if side != "candidate":
            out[side + "_to_candidate"] = stats.paired(
                bits[side],
                bits["candidate"],
                [c["family_id"] for c in cases],
                draws,
                extra,
            )
    return out


def decisions(cases, rows, arm, forced=False):
    """Keep the native grader authoritative and key every join by frozen root."""
    gold = [dict(c["arms"][arm], family_id=c["family_id"]) for c in cases]
    out = {}
    for side in SYSTEMS[1:] if forced else SYSTEMS:
        preds = []
        for g in gold:
            rid = g["root_id"]
            observed = rows[rid]
            pred = (observed["forced"] if forced else observed)[side]
            preds.append(dict(pred, root_id=rid))
        out[side] = grader.score_predictions(gold, preds)
    return out


def controls(cases, rows, forced, draws, components):
    table = {arm: decisions(cases, rows, arm, forced) for arm in CONTROLS}
    sides = tuple(table["positive"])

    def joint(arms, ix):
        return {
            s: [
                all(table[k][s]["items"][i]["exact_decision"] for k in arms) for i in ix
            ]
            for s in sides
        }

    events = {k: (k,) for k in CONTROLS}
    events.update(pair=PAIR, legacy_joint=("witness", "swap", "other"), joint=CONTROLS)
    results = {
        key: comparison(
            cases,
            joint(arms, range(len(cases))),
            draws,
            components if key == "pair" else None,
        )
        for key, arms in events.items()
    }
    slices = {}
    for field in ("task_family", "position"):
        levels = (
            sorted({c[field] for c in cases})
            if field == "task_family"
            else ["first", "second"]
        )
        for level in levels:
            ix = [i for i, c in enumerate(cases) if c[field] == level]
            slices[field + "_" + level] = comparison(
                [cases[i] for i in ix], joint(PAIR, ix), draws
            )
    results["slices"] = slices
    if not forced:
        raw = results["witness"]["raw"]["success"]
        kept = results["witness"]["raw_to_candidate"]["pass_pass"]
        results["witness_retention"] = {
            "kept": kept,
            "total": raw,
            "estimate": kept / raw if raw else None,
        }
    return results


def loss(scores, draws, families):
    if not families:
        return {"eligible": False, "reason": "empty_route"}
    a, b = scores["prior"], scores["candidate"]
    if not (a["nats_complete"] and b["nats_complete"]):
        return {"eligible": False, "reason": "missing_nats"}
    blocks = {}
    for family, x, y in zip(families, a["items"], b["items"], strict=True):
        if (
            x["target_alignment_sha256"] != y["target_alignment_sha256"]
            or x["target_tokens"] != y["target_tokens"]
        ):
            return {"eligible": False, "reason": "target_mismatch"}
        diff, n = blocks.get(family, (0.0, 0))
        blocks[family] = (
            diff + (y["nll_nats"] - x["nll_nats"]),
            n + x["target_tokens"],
        )
    return {
        "eligible": True,
        "tokens": a["evaluated_target_tokens"],
        "prior": a["held_out_next_decision_nats"],
        "candidate": b["held_out_next_decision_nats"],
        "delta": sum(v[0] for v in blocks.values()) / a["evaluated_target_tokens"],
        "ci95": stats.bounds(tuple(sorted(blocks.values())), draws),
    }


def route(cases, rows, arm, draws, components):
    scores = decisions(cases, rows, arm)
    pos = [i for i, c in enumerate(cases) if c["arms"][arm]["action"] == "route"]
    neg = [i for i, c in enumerate(cases) if c["arms"][arm]["action"] == "abstain"]
    visible = [i for i in neg if cases[i]["arms"][arm]["input"]]

    def policy(ix):
        selected = [cases[i] for i in ix]
        bits = {
            s: [sc["items"][i]["exact_decision"] for i in ix]
            for s, sc in scores.items()
        }
        return comparison(selected, bits, draws, [components[i] for i in ix])

    matched = min(scores[s]["counts"]["routed_preds"] for s in SYSTEMS[1:])
    comparable = all(
        "route_confidence" in rows[c["arms"][arm]["root_id"]][s]
        for c in cases
        if c["arms"][arm]["input"]
        for s in SYSTEMS[1:]
    )
    # Automatic refusals have no forward pass and no supervision denominator.
    active = [c for c in cases if c["arms"][arm]["input"]]
    measured = (
        scores
        if len(active) == len(cases)
        else (decisions(active, rows, arm) if active else {})
    )
    nats = loss(measured, draws, [c["family_id"] for c in active])
    result = {
        "supported": len(pos),
        "unsupported": len(neg),
        "supported_families": len({cases[i]["family_id"] for i in pos}),
        "unsupported_families": len({cases[i]["family_id"] for i in neg}),
        "empty": len(neg) - len(visible),
        "hit_at_one": stats.rate(
            [c["family_id"] in c["arms"][arm]["retrieved"][:1] for c in cases]
        ),
        "hit_anywhere": stats.rate(
            [c["family_id"] in c["arms"][arm]["retrieved"] for c in cases]
        ),
        "support_rate": stats.rate(
            [c["arms"][arm]["action"] == "route" for c in cases]
        ),
        "supported_accuracy": policy(pos),
        "refusal": policy(neg),
        "visible_refusal": policy(visible),
        "policy": policy(range(len(cases))),
        "nats": nats,
        "matched_coverage": None,
    }
    if comparable and matched:
        result["matched_coverage"] = {
            s: grader.evaluate_at_coverage(scores[s], matched) for s in SYSTEMS[1:]
        }
    result["task"] = {}
    result["task_transitions"] = comparison(
        cases,
        {
            s: [item["correct_evidence"] for item in score["items"]]
            for s, score in scores.items()
        },
        draws,
        components,
    )
    for s, score in scores.items():
        items = score["items"]
        attempted = [i for i in items if i["pred_action"] == "route"]
        result["task"][s] = {
            "passes": stats.rate([i["correct_evidence"] for i in items]),
            "coverage": stats.rate([i["pred_action"] == "route" for i in items]),
            "selective_accuracy": stats.rate(
                [i["correct_evidence"] for i in attempted]
            ),
        }
    if nats["eligible"]:
        result["loss_down_task_down"] = (
            nats["delta"] < 0
            and result["task"]["candidate"]["passes"]["success"]
            < result["task"]["prior"]["passes"]["success"]
        )
    return result


def gates(report, t, require_nats):
    def meets(stat, threshold):
        return stat["n"] > 0 and stat["estimate"] >= threshold

    gen = report["generated"]
    main = report.get("forced", gen)
    change = main["pair"]["prior_to_candidate"]
    checks = {
        "termination": meets(report["termination"], t["termination"]),
        "pair": meets(main["pair"]["candidate"], t["pair"]),
        "gain": bool(
            change["delta"] >= t["gain"] and change["ci95"] and change["ci95"][0] > 0
        ),
        "legacy_joint": meets(main["legacy_joint"]["candidate"], t["legacy_joint"]),
        "generated_joint": meets(gen["joint"]["candidate"], t["joint"]),
        "retention": bool(
            gen["witness_retention"]["total"]
            and gen["witness_retention"]["estimate"] >= t["retention"]
        ),
    }
    for name, item in main["slices"].items():
        checks["pair_" + name] = meets(item["candidate"], t["slice"])
    for arm in CONTROLS:
        if "forced" in report:
            checks["forced_" + arm] = meets(
                main[arm]["candidate"], t["witness" if arm == "witness" else "side"]
            )
        c = gen[arm]["candidate"]
        checks["generated_" + arm] = (
            meets(c, t["generated"]) and c["wilson95"][0] >= t["wilson_floor"]
        )
    for name, r in report["routes"].items():
        a, f = r["supported_accuracy"], r["refusal"]
        checks[name + "_size"] = (
            r["supported_families"] >= t["min_supported"]
            and r["unsupported_families"] >= t["min_unsupported"]
        )
        checks[name + "_accuracy"] = (
            meets(a["candidate"], t["accuracy"])
            and a["raw_to_candidate"]["delta"] >= -t["tolerance"]
        )
        checks[name + "_refusal"] = (
            meets(f["candidate"], t["refusal"]) and f["raw_to_candidate"]["delta"] >= 0
        )
        if require_nats:
            checks[name + "_alignment"] = r["nats"]["eligible"]
    return checks


def evaluate(plan, excluded, panel, lock, expected, run):
    require(
        sha(expected)
        and pin(lock) == expected
        and freeze(plan, excluded, panel) == lock,
        "freeze mismatch",
    )
    rows = validate_run(plan, panel, run, lock)
    draws = plan.get("draws", 10000)
    groups = stats.components(panel, plan["routes"])
    report = {
        "schema": "distillfall.qualification.v1",
        "lock_sha256": expected,
        "run_sha256": pin(run),
        "draws": draws,
        "termination": stats.rate(
            [
                all(rows[a["root_id"]]["stopped"] for a in c["arms"].values())
                for c in panel
            ]
        ),
        "retrieved_components": len(set(groups)),
        "largest_component": max(Counter(groups).values()),
        "generated": controls(panel, rows, False, draws, groups),
        "routes": {k: route(panel, rows, k, draws, groups) for k in plan["routes"]},
    }
    if plan["forced"]:
        report["forced"] = controls(panel, rows, True, draws, groups)
    report["checks"] = gates(report, lock["limits"], plan.get("require_nats", False))
    report["decision"] = (
        "READY_FOR_INDEPENDENT_REVIEW"
        if all(report["checks"].values())
        else "HOLD_WRITER"
    )
    report["training_ready"] = False
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    for op in ("freeze", "score", "verify"):
        action = sub.add_parser(op)
        for arg in ("plan", "excluded", "panel"):
            action.add_argument("--" + arg, required=True, type=Path)
        if op != "freeze":
            action.add_argument("--lock", required=True, type=Path)
            action.add_argument("--lock-sha256", required=True)
            action.add_argument("--run", required=True, type=Path)
        action.add_argument(
            "--report" if op == "verify" else "--out", required=True, type=Path
        )
    args = cli.parse_args(argv)
    try:
        inputs = [read(p) for p in (args.plan, args.excluded, args.panel)]
        if args.command == "freeze":
            result = freeze(*inputs)
        else:
            result = evaluate(
                *inputs, read(args.lock), args.lock_sha256, read(args.run)
            )
        if args.command == "verify":
            require(pin(read(args.report)) == pin(result), "report mismatch")
        else:
            data = json.dumps(result, allow_nan=False, sort_keys=True, indent=2)
            with args.out.open("x", encoding="utf-8") as f:
                f.write(data + "\n")
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, OSError):
        # Paths and validation exceptions in the native evaluator can contain private IDs.
        cli.error(
            "invalid input, lock, report or destination. Check the schema and use a fresh output"
        )
    print(result.get("decision", "FROZEN"), pin(result))


if __name__ == "__main__":
    main()
