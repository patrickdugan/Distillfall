"""Fit and score temperature controllers on verified frozen BPD readers."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .flan_path import digest

ARMS = ("patch", "input", "terminal")
SEEDS = (7, 19, 91, 137, 311, 419, 557, 661)
SOURCE = (
    "PROTOCOL.md",
    "cluster.py",
    "regulate.py",
    "measure.py",
    "../random_key_rlt03/keys.py",
    "../random_key_rlt03/fit.py",
    "../random_key_rlt03/receipts/run.sha256",
    "../random_key_rlt03/receipts/lock.json",
    "../hidden_path_rlt02/frontier.py",
    "../hidden_path_rlt02/branch_gym.py",
    "../hidden_path_rlt02/transfer.py",
    "../matched_path_rlt01/train.py",
    "../matched_path_rlt01/path_gym.py",
    "../blc05/gym.py",
)
FILES = [f"{arm}-rlt-{seed}-320.npz" for arm in ARMS for seed in SEEDS]


def inventory(bpd, models, exam):
    return {
        "schema": "distillfall.clustered.04",
        "source": {p: digest(bpd / p) for p in SOURCE},
        "frozen": {f: digest(models / f) for f in FILES},
        "exam": digest(exam),
        "runner": digest(__file__),
        "hashing": digest(Path(__file__).with_name("flan_path.py")),
    }


def verify(bpd, models, exam, lock, sha):
    if digest(lock) != sha or json.loads(lock.read_text()) != inventory(
        bpd, models, exam
    ):
        raise ValueError("unexpected frozen state, exam or source")
    hashes = {
        f: h
        for h, f in [
            s.split()
            for s in (bpd / "../random_key_rlt03/receipts/run.sha256")
            .read_text()
            .splitlines()
        ]
    }
    for name in FILES:
        if digest(models / name) != hashes["models/" + name]:
            raise ValueError("not a study 03 checkpoint")


def run(bpd, models, exam, lock, sha, out, workers=3):
    verify(bpd, models, exam, lock, sha)
    if workers < 1:
        raise ValueError("worker count")
    out.mkdir(parents=True, exist_ok=False)
    (out / "base").mkdir()
    for name in FILES:
        shutil.copyfile(models / name, out / "base" / name)
    shutil.copyfile(exam, out / "exam.json")
    verify(bpd, out / "base", out / "exam.json", lock, sha)
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    for cmd in (
        ("cluster.py", out / "bank"),
        ("regulate.py", out, out / "controls", workers),
        ("measure.py", out, out / "controls", out / "results"),
    ):
        subprocess.run(
            [sys.executable, "-B", str(bpd / cmd[0]), *map(str, cmd[1:])],
            check=True,
            env=env,
        )
    verify(bpd, out / "base", out / "exam.json", lock, sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("bpd", "models", "exam", "lock", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
