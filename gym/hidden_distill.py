"""Convert audited eight-way probes into address targets for BPD's hidden-path gym."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

from .all_row_probe import SIZES, probes, prompts
from .flan_path import TOKENIZER, WEIGHTS, canonical, digest, key


def write(path, x):
    with path.open("x") as f:
        print(canonical(x), file=f)


def normalize(z):
    if len(z) != 8 or not all(map(math.isfinite, z)):
        raise ValueError("expected eight finite logits")
    p = [math.exp(x - max(z)) for x in z]
    return [x / sum(p) for x in p]


def best(p):
    return max(range(8), key=p.__getitem__)


def signed(row, alt, prob):
    if len(prob) != 9:
        raise ValueError("incomplete scan")
    return [
        (prob[i + 1][v] - prob[i + 1][u]) - (prob[0][v] - prob[0][u])
        for i, (u, v) in enumerate(zip(row, alt, strict=True))
    ]


def check(c, r):
    if (
        key(c) != r["probe"]
        or key(prompts(c)) != r["prompt"]
        or r["layer"] != 6
        or not 0 <= r["radius"] <= 1e-5
        or not 0 <= r["head_error"] <= 1e-4
        or not 1e-6 < r["dose"] < math.inf
        or len(r["measured"]) != 8
        or not all(abs(d / r["dose"] - 1) <= 1e-5 for d in r["measured"])
    ):
        raise ValueError("invalid identity or measured intervention")
    a, b = r["logits"]
    if (
        len(a) != 9
        or len(b) != 9
        or any(abs(x - y) > 1e-4 for x, y in zip(a[0], b[0], strict=True))
    ):
        raise ValueError("missing scan or failure of digit parity")
    return [[normalize(z) for z in block] for block in (a, b)]


def diagnostic(role, records):
    rows = []
    units = []
    stats = {
        k: 0
        for k in (
            "base_hits",
            "patch_hits",
            "input_hits",
            "donor_base",
            "recovered",
            "corrupted",
            "n",
        )
    }
    for c, r in zip(probes(role), records, strict=True):
        raw, patched = check(c, r)
        x = c["source"]
        a, b, d = c["other"]
        proxy = signed(c["row"], c["alt"], raw)
        hidden = signed(c["row"], c["alt"], patched)
        # Only a training probe's source and its inferred labels can enter the student.
        rows.append([x, best(proxy), best(hidden)])
        stats["n"] += 1
        stats["input_hits"] += best(proxy) == x
        stats["patch_hits"] += best(hidden) == x
        stats["base_hits"] += best(raw[0]) == c["row"][x]
        donor = c["alt"][x]
        before, after = best(patched[0]) == donor, best(patched[x + 1]) == donor
        stats["donor_base"] += before
        stats["recovered"] += after and not before
        stats["corrupted"] += before and not after
        stats["max_error"] = max(stats.get("max_error", 0), r["head_error"])
        stats["max_radius"] = max(stats.get("max_radius", 0), r["radius"])
        stats["max_dose_error"] = max(
            stats.get("max_dose_error", 0),
            *(abs(y / r["dose"] - 1) for y in r["measured"]),
        )
        units.append(
            {
                "unit_id": c["id"],
                "paired_effect": str(Fraction(str(hidden[x] - hidden[a]))),
                "sham_effects": [str(Fraction(str(hidden[b] - hidden[d])))],
            }
        )
    if role == "calibration":
        return stats, {
            "schema_version": 1,
            "experiment_id": "hidden-path-02-calibration",
            "independent_unit": "random independent eight-row development table",
            "alpha": "0.05",
            "scientific_min_effect": "0.08",
            "target_effect": "0.12",
            "measurement_resolution": "0.00001",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 1,
            "confirm_units_planned": 64,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": units,
        }
    if role != "train":
        raise ValueError(role)
    return stats, rows


def load_records(folder, role):
    return [
        json.loads(line)
        for line in (folder / (role + ".jsonl")).read_text().splitlines()
    ]


def stage(folder, sha, out):
    manifest = folder / "manifest.json"
    if digest(manifest) != sha:
        raise ValueError("capture lock")
    record = json.loads(manifest.read_text())
    expected = {
        "teacher": "FLAN-T5-base",
        "weights": WEIGHTS,
        "tokenizer": TOKENIZER,
        "parameters": 247577856,
        "base": digest(Path(__file__).with_name("flan_path.py")),
        "instrument": digest(Path(__file__).with_name("all_row_probe.py")),
        "layer": 6,
        "captures": {r: digest(folder / (r + ".jsonl")) for r in SIZES},
    }
    if record != expected:
        raise ValueError("unexpected teacher inventory")
    tables = [tuple(c["row"]) for role in SIZES for c in probes(role)]
    if len(tables) != len(set(tables)):
        raise ValueError("repeated base lookup table")
    stats = {}
    stats["calibration"], pilot = diagnostic(
        "calibration", load_records(folder, "calibration")
    )
    stats["train"], labels = diagnostic("train", load_records(folder, "train"))
    out.mkdir(parents=True, exist_ok=False)
    write(out / "calibration-pilot.json", pilot)
    write(out / "summary.json", stats)
    write(out / "train.json", labels)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--sha", required=True)
    p.add_argument("--out", type=Path, required=True)
    print(stage(**vars(p.parse_args())))
