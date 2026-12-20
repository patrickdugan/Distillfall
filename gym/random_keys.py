"""Replay public 02 labels under independently randomized BPD source layouts."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .flan_path import digest
from .hidden_distill import stage
from .hidden_paths import BPD as PREVIOUS

TEACHER = Path(__file__).resolve().parents[1] / "runs/hidden-path-rlt-02/teacher"
MANIFEST = "827f6437f74a753477b29cc0794589d243882ceec4b5b2908a1c1590337a19b0"
SOURCE = ("PROTOCOL.md", "fit.py", "keys.py", "score.py")
BASE = tuple("../hidden_path_rlt02/" + n for n in PREVIOUS if n != "PROTOCOL.md")
INPUT = (
    "exam.json",
    "blc07.zip",
    *(f"bank/{p}.json" for p in ("train", "same", "long", "dense")),
)


def inventory(bpd, data):
    return {
        "schema": "random-keys-03",
        "bpd": {p: digest(bpd / p) for p in (*SOURCE, *BASE)},
        "inputs": {p: digest(data / p) for p in INPUT},
        "teacher": digest(TEACHER / "manifest.json"),
        "distillfall": {
            p: digest(Path(__file__).with_name(p))
            for p in (
                "random_keys.py",
                "hidden_paths.py",
                "hidden_distill.py",
                "flan_path.py",
                "all_row_probe.py",
            )
        },
    }


def verify(bpd, data, lock, sha):
    if digest(lock) != sha or inventory(bpd, data) != json.loads(lock.read_text()):
        raise ValueError("reviewed source, data or teacher mismatch")


def run(bpd, data, lock, sha, workers):
    verify(bpd, data, lock, sha)
    if workers < 1 or any((data / x).exists() for x in ("stage", "models", "results")):
        raise ValueError("need fresh output directories and positive worker count")
    stage(TEACHER, MANIFEST, data / "stage")
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    for name, extra in (("fit.py", str(workers)), ("score.py", str(data / "results"))):
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(bpd / name),
                str(data),
                str(data / "models"),
                extra,
            ],
            env=env,
            check=True,
        )
    verify(bpd, data, lock, sha)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bpd", "data", "lock"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--sha", required=True)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
