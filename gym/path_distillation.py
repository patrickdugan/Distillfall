"""Join local activation measurements to BPD graphs. Only train emits a fit shard."""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

from .flan_path import (
    TAGS,
    TOKENIZER,
    WEIGHTS,
    canonical,
    digest,
    key,
    lookup,
    question,
)

DIGITS = (209, 204, 220, 314, 305, 431, 489, 505)
FIELDS = ("graph", "causal", "nuisance")


def softmax(z):
    if len(z) != 8 or any(
        type(v) not in (int, float) or not math.isfinite(v) for v in z
    ):
        raise ValueError("invalid restricted logits")
    weights = [math.exp(v - max(z)) for v in z]
    return [v / sum(weights) for v in weights]


def validate_graph(c, train):
    ids = set()
    base = c["graph"]
    if not c["id"].startswith("train:" if train else "dev:"):
        raise ValueError("wrong split")
    if (
        not 1 < c["boundary"] < len(base) <= 4
        or type(c["start"]) is not int
        or c["start"] not in range(8)
    ):
        raise ValueError("not an interior graph")
    for name in FIELDS:
        g = c[name]
        if len(g) != len(base) or any(sorted(p) != list(range(8)) for p in g):
            raise ValueError("not a permutation")
        h = key(g)
        if h in ids or (int(h, 16) % 10 < 8) != train:
            raise ValueError("duplicate or off-split graph")
        ids.add(h)
        if any(g[i] != row for i, row in enumerate(base) if i != c["boundary"] - 1):
            raise ValueError("changed endpoint or other layer")
    x, maps, _ = lookup(c)
    if maps[1][x] != c["donor"]:
        raise ValueError("incorrect donor")
    return ids


def verify_measurement(case, receipt):
    x, maps, _ = lookup(case)
    if (
        key(case) != receipt["case_sha256"]
        or key([question(p, x) for p in maps]) != receipt["prompt_sha256"]
        or receipt["layer"] != 6
        or set(receipt["scores"]) != set(TAGS)
        or set(receipt["top_token"]) != set(TAGS)
    ):
        raise ValueError("unbound measurement")
    if (
        not 0 <= receipt["full_head_error"] <= 1e-4
        or not 0 <= receipt["max_radius_error"] <= 1e-5
        or any(
            type(t) is not int or not 0 <= t < 32128
            for t in receipt["top_token"].values()
        )
    ):
        raise ValueError("head or state integrity")
    d = receipt["dose"]
    a = receipt["measured"]
    if (
        not math.isfinite(d)
        or d <= 1e-6
        or len(a) != 3
        or any(len(u) != 2 for u in a)
        or not all(abs(v / d - 1) <= 1e-5 for pair in a for v in pair)
    ):
        raise ValueError("intervention dose mismatch")
    logits = receipt["scores"]
    p = {k: softmax(v) for k, v in logits.items()}
    if (
        max(abs(x - y) for x, y in zip(logits["identity"], logits["base"], strict=True))
        > 1e-4
    ):
        raise ValueError("identity intervention")
    return maps[0][x], maps[1][x], p


def response(p, left, right):
    return [a - b for a, b in zip(p[left], p[right], strict=True)]


def localize(case, delta):
    """Infer a likely read address using only the two changed rows and response direction."""
    layer = case["boundary"] - 1
    before, after = (case[k][layer] for k in ("graph", "causal"))
    changed = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    if len(changed) != 2:
        raise ValueError("expected one swap")
    scores = {i: delta[after[i]] - delta[before[i]] for i in changed}
    winners = [i for i in scores if scores[i] == max(scores.values())]
    return [1 / len(winners) if i in winners else 0.0 for i in range(8)]


def stage(bank, bank_sha, captures, capture_manifest_sha, role, out):
    if role not in ("train", "calibration", "same"):
        raise ValueError("unregistered partition")
    path, manifest = captures / "measurements.jsonl", captures / "manifest.json"
    if digest(bank) != bank_sha or digest(manifest) != capture_manifest_sha:
        raise ValueError("pin mismatch")
    meta = json.loads(manifest.read_text())
    if (
        meta["teacher"] != "FLAN-T5-base"
        or meta["weights"] != WEIGHTS
        or meta["tokenizer"] != TOKENIZER
        or meta["n_parameters"] != 247577856
        or meta["bank"] != bank_sha
        or meta["capture"] != digest(path)
        or meta["instrument"] != digest(Path(__file__).with_name("flan_path.py"))
    ):
        raise ValueError("wrong teacher, corpus or capture")
    cases = json.loads(bank.read_text())
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not cases or meta["cases"] != len(cases):
        raise ValueError("empty or inconsistent capture")
    seen, ids, pilot, targets = set(), set(), [], []
    tally = {
        "restricted": 0,
        "full_head": 0,
        "input_correct": 0,
        "patch_correct": 0,
        "recovered": 0,
        "corrupted": 0,
    }
    for case, r in zip(cases, rows, strict=True):
        graphs = validate_graph(case, role == "train")
        if graphs & seen or case["id"] in ids:
            raise ValueError("duplicate root")
        ids.add(case["id"])
        seen.update(graphs)
        base, donor, p = verify_measurement(case, r)
        raw, patch = response(p, "causal", "nuisance"), response(p, "patch", "off")
        if role == "train":
            targets.append(
                {
                    "case_sha256": key(case),
                    "split": "train",
                    "input_delta": raw,
                    "patch_delta": patch,
                    "input_location": localize(case, raw),
                    "patch_location": localize(case, patch),
                }
            )
        top = {k: values.index(max(values)) for k, values in p.items()}
        tally["restricted"] += top["base"] == base
        tally["full_head"] += r["top_token"]["base"] == DIGITS[base]
        tally["input_correct"] += top["causal"] == donor
        tally["patch_correct"] += top["patch"] == donor
        tally["recovered"] += top["base"] != donor and top["patch"] == donor
        tally["corrupted"] += top["base"] == donor and top["patch"] != donor
        pilot.append(
            {
                "unit_id": case["id"],
                "paired_effect": str(Fraction(str(patch[donor]))),
                "sham_effects": [
                    str(Fraction(str(p["off"][donor] - p["control"][donor])))
                ],
            }
        )
    summary = {
        "schema": "distillfall.path.v1",
        "role": role,
        "bank": bank_sha,
        "instrument": meta["instrument"],
        "weights": WEIGHTS,
        "capture_manifest": capture_manifest_sha,
        "cases": len(cases),
        "counts": tally,
        "max_radius_error": max(r["max_radius_error"] for r in rows),
        "max_full_head_error": max(r["full_head_error"] for r in rows),
        "max_dose_error": max(
            abs(v / r["dose"] - 1) for r in rows for pair in r["measured"] for v in pair
        ),
        "mean_effect": sum(float(Fraction(r["paired_effect"])) for r in pilot)
        / len(cases),
    }
    out.mkdir(parents=True, exist_ok=False)
    if role == "train":
        different = sum(t["input_delta"] != t["patch_delta"] for t in targets)
        if not different:
            raise ValueError("no distinct supervised intervention responses")
        shard = out / "train.jsonl"
        shard.write_text("".join(canonical(r) + "\n" for r in targets))
        summary.update(targets=digest(shard), distinct=different)
    if role == "calibration":
        design = {
            "schema_version": 1,
            "experiment_id": "FLAN-BLC05-local-patch",
            "independent_unit": "independent development graph, conditional on one fixed teacher",
            "alpha": "0.05",
            "scientific_min_effect": "0.08",
            "target_effect": "0.12",
            "measurement_resolution": "0.00001",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 1,
            "confirm_units_planned": 96,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": pilot,
        }
        (out / "pilot.json").write_text(canonical(design) + "\n")
    (out / "stage.json").write_text(canonical(summary) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("bank", "out", "captures"):
        parser.add_argument("--" + argument, type=Path, required=True)
    for argument in ("role", "bank-sha", "capture-manifest-sha"):
        parser.add_argument("--" + argument, required=True)
    print(canonical(stage(**vars(parser.parse_args()))))
