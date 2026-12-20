"""Replay Distillfall all-row supervision with the BPD hidden-path student."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .flan_path import digest
from .hidden_distill import stage

BPD = (
    "PROTOCOL.md",
    "branch_gym.py",
    "frontier.py",
    "transfer.py",
    "../matched_path_rlt01/train.py",
    "../matched_path_rlt01/path_gym.py",
    "../blc05/gym.py",
)
DISTILLFALL = (
    "flan_path.py",
    "all_row_probe.py",
    "hidden_distill.py",
    "hidden_paths.py",
)
INPUT = (
    "teacher/manifest.json",
    "exam.json",
    "blc07.zip",
    "bank/train.json",
    "bank/same.json",
    "bank/long.json",
    "bank/dense.json",
)


def inventory(bpd, data):
    return {
        "schema": "distillfall.hidden-paths.02",
        "bpd": {n: digest(bpd / n) for n in BPD},
        "distillfall": {n: digest(Path(__file__).with_name(n)) for n in DISTILLFALL},
        "data": {n: digest(data / n) for n in INPUT},
    }


def verify(bpd, data, lock, lock_sha):
    if digest(lock) != lock_sha or inventory(bpd, data) != json.loads(lock.read_text()):
        raise ValueError("study inventory mismatch")


def run(bpd, data, lock, lock_sha, out, workers=1, controls=None):
    verify(bpd, data, lock, lock_sha)
    if workers < 1:
        raise ValueError("worker count")
    out.mkdir(parents=True, exist_ok=False)
    teacher = json.loads(lock.read_text())["data"]["teacher/manifest.json"]
    print(stage(data / "teacher", teacher, out / "stage"), flush=True)
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    cmd = [
        sys.executable,
        "-B",
        str(bpd / "frontier.py"),
        "--workers",
        str(workers),
        "--archive",
        str(data / "blc07.zip"),
        "--bank",
        str(data / "bank/train.json"),
    ]
    if controls is None:
        subprocess.run(
            [*cmd, "--part", "controls", "--out", str(out / "controls")],
            env=env,
            check=True,
        )
    else:
        # The scorer validates the 32 reports against the training inputs and every weight digest.
        shutil.copytree(controls, out / "controls")
    labels = out / "stage/train.json"
    subprocess.run(
        [
            *cmd,
            "--part",
            "distill",
            "--out",
            str(out / "distill"),
            "--teacher",
            str(labels),
            "--sha",
            digest(labels),
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(bpd / "transfer.py"),
            str(data),
            str(out),
            str(out / "predictions"),
        ],
        env=env,
        check=True,
    )
    verify(bpd, data, lock, lock_sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bpd", "data", "lock", "out", "controls"):
        parser.add_argument("--" + name, type=Path, required=name != "controls")
    parser.add_argument("--lock-sha", required=True)
    parser.add_argument("--workers", type=int, default=1)
    run(**vars(parser.parse_args()))
