"""Replay or train BPD students on independently pinned Distillfall measurement bundles."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .flan_path import canonical, digest
from .path_distillation import stage

ROLES = ("train", "calibration", "same")
PANELS = (*ROLES, "long", "native", "double")
SOURCE = ("path_gym.py", "train.py", "evaluate.py", "../blc05/gym.py")


def inventory(bpd, data):
    return {
        "schema": "distillfall.rlt.inputs.v1",
        "bpd": {f: digest(bpd / f) for f in SOURCE},
        "inputs": {
            name: digest(data / name)
            for name in (
                "blc07.zip",
                *(f"bank/{role}.json" for role in PANELS),
                *(f"teacher/{role}/manifest.json" for role in ROLES),
            )
        },
        "distillfall": {
            name: digest(Path(__file__).with_name(name))
            for name in ("flan_path.py", "path_distillation.py", "rlts.py")
        },
    }


def verify(bpd, data, lock, lock_sha):
    if digest(lock) != lock_sha or json.loads(lock.read_text()) != inventory(bpd, data):
        raise ValueError("reviewed inventory mismatch")
    return json.loads(lock.read_text())


def run(bpd, data, out, lock, lock_sha, workers=1, controls=None):
    spec = verify(bpd, data, lock, lock_sha)
    out.mkdir(parents=True, exist_ok=False)
    staged = out / "staged"
    stages = {}
    for role in ROLES:
        graph = f"bank/{role}.json"
        stages[role] = stage(
            data / graph,
            spec["inputs"][graph],
            data / "teacher" / role,
            spec["inputs"][f"teacher/{role}/manifest.json"],
            role,
            staged / role,
        )
    if (
        stages["train"]["cases"] != 192
        or stages["same"]["cases"] != 96
        or stages["calibration"]["cases"] != 64
    ):
        raise ValueError("incomplete matched pilot")
    fit = [
        sys.executable,
        "-B",
        str(bpd / "train.py"),
        "--train",
        str(data / "bank/train.json"),
        "--anchor-file",
        str(data / "blc07.zip"),
        "--workers",
        str(workers),
    ]
    if controls is None:
        controls = out / "controls"
        subprocess.run(
            [*fit, "--phase", "controls", "--out", str(controls)], check=True
        )
    train = staged / "train"
    subprocess.run(
        [
            *fit,
            "--phase",
            "distill",
            "--stage",
            str(train),
            "--stage-sha",
            digest(train / "stage.json"),
            "--out",
            str(out / "distill"),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(bpd / "evaluate.py"),
            "--bank",
            str(data / "bank"),
            "--controls",
            str(controls),
            "--distill",
            str(out / "distill"),
            "--stage",
            str(train),
            "--held",
            str(data / "teacher/same"),
            "--out",
            str(out / "predictions"),
        ],
        check=True,
    )
    outputs = {
        str(path.relative_to(out)): digest(path)
        for path in sorted(out.rglob("*"))
        if path.is_file()
    }
    receipt = {
        "schema": "distillfall.rlt.pilot.v1",
        "lock": lock_sha,
        "controls": digest(controls / "index.json"),
        "stages": stages,
        "files": outputs,
        "promotion": False,
    }
    (out / "run.json").write_text(canonical(receipt) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for p in ("bpd", "data", "lock"):
        parser.add_argument("--" + p, required=True, type=Path)
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--lock-sha")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if args.inventory:
        with args.lock.open("x") as stream:
            print(canonical(inventory(args.bpd, args.data)), file=stream)
        print(digest(args.lock))
    elif args.out and args.lock_sha:
        run(
            args.bpd,
            args.data,
            args.out,
            args.lock,
            args.lock_sha,
            args.workers,
            args.controls,
        )
    else:
        parser.error("Pass --inventory or provide --lock-sha and a fresh --out.")
