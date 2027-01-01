"""CPU integrity tests for DF-OMEGA-02 materialized wave packs, replay lock, and analysis math."""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np
import pytest

from df_omega02.analyze import _mcnemar_exact_p, _paired_root_cluster_bootstrap_aulc

WORK_DIR = pathlib.Path(os.environ["DF_OMEGA02_WORK_DIR"]) if os.environ.get("DF_OMEGA02_WORK_DIR") else None
TGR_EXP = pathlib.Path(os.environ["TGR_REPO_DIR"]) / "experiments" if os.environ.get("TGR_REPO_DIR") else None
REPO_RUN = pathlib.Path(__file__).resolve().parents[1] / "runs" / "df-omega-02"


def test_all_16_wave_packs_exact_512k_shifted_sup() -> None:
    if WORK_DIR is None or not (WORK_DIR / "packs").is_dir():
        pytest.skip("Set DF_OMEGA02_WORK_DIR to validate materialized wave packs")
    pack_dir = WORK_DIR / "packs"
    arms = ("arm_a_uniform", "arm_b_frozen_deficit", "arm_c_omega22", "arm_d_omega23_private")
    for arm in arms:
        tot_sup = 0
        for wi in (1, 2, 3, 4):
            wdir = pack_dir / arm / f"wave_{wi}"
            man = json.loads((wdir / "manifest.json").read_text(encoding="utf-8"))
            ids = np.load(wdir / "input_ids.npy")
            msk = np.load(wdir / "loss_mask.npy")
            assert ids.shape == msk.shape
            assert ids.shape[1] == 4096
            assert int((msk[:, 0] > 0).sum()) == 0, f"{arm} w{wi} has mask[0]==1!"
            shifted = int((msk[:, 1:] > 0).sum())
            assert shifted == 512_000 == int(man["shifted_sup_tokens"]), f"{arm} w{wi}: {shifted}"
            assert int(ids.max()) < 49152
            tot_sup += shifted
        assert tot_sup == 2_048_000


def test_all_four_arms_share_identical_ordered_replay_and_floors() -> None:
    if WORK_DIR is None or TGR_EXP is None or not (WORK_DIR / "local_arms.json").is_file():
        pytest.skip("Set DF_OMEGA02_WORK_DIR and TGR_REPO_DIR to validate replay/floor lock")
    if str(TGR_EXP) not in sys.path:
        sys.path.insert(0, str(TGR_EXP))
    from tgr13_controller import CAP, FLOOR, inputs
    from tgr14 import schedule_summary

    rows, src = inputs()
    local_arms = json.loads((WORK_DIR / "local_arms.json").read_text(encoding="utf-8"))
    assert local_arms["support_sha256"] == src["support_sha256"]
    ref_replay = [[i for i in w if rows[i].replay] for w in local_arms["arms"]["arm_c_omega22"]]
    for arm, waves in local_arms["arms"].items():
        got_replay = [[i for i in w if rows[i].replay] for w in waves]
        assert got_replay == ref_replay, f"{arm}: replay order mismatch!"
        summ = schedule_summary(waves, rows)
        for ws in summ["waves"]:
            assert sum(ws["skill_tokens"].values()) == sum(CAP)
            for sk, fl in FLOOR.items():
                assert ws["skill_tokens"][sk] >= fl, f"{arm} floor failed: {sk}"


def test_public_lock_hides_private_omega23_draw() -> None:
    lock = json.loads((REPO_RUN / "schedule_lock.json").read_text(encoding="utf-8"))
    d_pub = lock["arms"]["arm_d_omega23_private"]
    assert d_pub["status"] == "PRIVATE_DRAW_COMMITTED_PRE_TRAINING"
    assert "waves" not in d_pub
    assert "sharp_pooled_margins" not in d_pub
    assert len(d_pub["draw_sha256_committed"]) == 64


def test_paired_bootstrap_and_mcnemar_math() -> None:
    def _mk(vals: dict[str, int]) -> dict:
        suites = {}
        for s in (
            "distillbench_fresh_16",
            "mrmb_fresh_18",
            "lmcb_fresh_16",
            "practice_dev_14",
            "hs2_clear_fresh_42",
            "hs2_ties_fresh_26",
            "nl_custody_gate_v1",
        ):
            suites[s] = {"rows": [{"root_id": k, "passed": v} for k, v in vals.items()]}
        return {"suites": suites}

    ax = {w: _mk({"r1": 1, "r2": 1, "r3": 1, "r4": 0}) for w in (1, 2, 3, 4)}
    ay = {w: _mk({"r1": 0, "r2": 0, "r3": 1, "r4": 0}) for w in (1, 2, 3, 4)}
    res = _paired_root_cluster_bootstrap_aulc(ax, ay, n_boot=500, seed=7)
    assert res["aulc_diff_pp"] == 50.0
    assert res["w4_diff_pp"] == 50.0
    assert res["aulc_ci95_pp"][0] > 0.0
    assert abs(_mcnemar_exact_p(0, 0) - 1.0) < 1e-12
    assert _mcnemar_exact_p(10, 0) < 0.005
