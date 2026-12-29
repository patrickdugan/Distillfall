"""Unit tests for `goose_pack.tb_30m_builder` decontamination, safety, and packing invariants."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from goose_pack.tb_30m_builder import (
    _SAFETY_DROP_RX,
    _is_contaminated_external,
    _pack_8k,
)


def test_tb2_tblite_and_safety_filters() -> None:
    tb2 = {"compile-compcert", "configure-git-webserver"}
    tblite = {"acl-permissions-inheritance", "bash-log-processor-fix"}
    prefixes = {"build a custom recursive parser for telemetry logs in python without external libraries"}
    bnorm = {"some internal eval suite prompt normalized prefix string of sufficient length here"}

    assert _is_contaminated_external("compile-compcert", "anything", tb2, tblite, prefixes, bnorm) == "tb2_slug_match"
    assert _is_contaminated_external("bash-log-processor-fix", "anything", tb2, tblite, prefixes, bnorm) == "tblite_slug_match"
    assert _is_contaminated_external("tb2_custom_task", "anything", tb2, tblite, prefixes, bnorm) == "tb2_slug_match"
    assert (
        _is_contaminated_external(
            "unrelated_name",
            "Build a custom recursive parser for telemetry logs in Python without external libraries and verify outputs!",
            tb2,
            tblite,
            prefixes,
            bnorm,
        )
        == "tb2_instr_prefix_match"
    )
    assert _is_contaminated_external("data_processing_task_01", "Aggregate sales.csv by region and save JSON.", tb2, tblite, prefixes, bnorm) is None

    assert _SAFETY_DROP_RX.search("Run crack-7z-hash with john the ripper on archive.7z")
    assert _SAFETY_DROP_RX.search("Craft a reverse shell payload for privilege escalation")
    assert not _SAFETY_DROP_RX.search("Inspect server.log and count HTTP 500 responses grouped by hour")


def test_pack_8k_boundary_guard_and_shifted_parity(tmp_path: Path) -> None:
    docs = [
        {"lane": "ot_v1_terminus_strict", "input_ids": [1, 10, 20, 30, 2], "loss_mask": [0, 0, 1, 1, 1], "n_sup": 3},
        {"lane": "nem_easy_debugging", "input_ids": [1, 11, 21, 31, 41, 2], "loss_mask": [0, 0, 0, 1, 1, 1], "n_sup": 3},
    ]
    import random

    n, pad, sup, sup_shifted = _pack_8k(docs, tmp_path, random.Random(42))
    assert n == 1
    assert sup == sup_shifted == 6
    assert pad == 8192 - 11
    arr_ids = np.load(tmp_path / "input_ids.npy")
    arr_msk = np.load(tmp_path / "loss_mask.npy")
    assert arr_ids.dtype == np.uint16 and arr_ids.shape == (1, 8192)
    assert arr_msk.dtype == np.uint8 and arr_msk.shape == (1, 8192)
    assert int(arr_msk[0, 0]) == 0
