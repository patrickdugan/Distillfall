from __future__ import annotations

import pytest

from eval_suite.dev_fixtures import build_dev_fixtures
from eval_suite.graders import grade_item
from eval_suite.registry import build_registry
from eval_suite.runner import main, run_suite
from eval_suite.schema import validate_receipt, validate_registry


def test_registry_valid_and_covers_all_pillars() -> None:
    reg = build_registry()
    assert validate_registry(reg) == []
    assert reg["summary"]["llm_judge_count"] == 0
    assert reg["summary"]["total_benchmarks"] >= 20
    assert reg["summary"]["basic_competence_count"] > 0
    assert reg["summary"]["specialized_pillar_count"] > 0
    assert reg["summary"]["external_known_count"] > 0
    assert reg["summary"]["internal_novel_count"] > 0


def test_all_58_fixtures_discriminate_oracle_vs_noop() -> None:
    items = build_dev_fixtures()
    assert len(items) == 58
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids))
    # Every pillar A..G has >= 2 smoke items
    for p in ("A", "B", "C", "D", "E", "F", "G"):
        smoke_p = [it for it in items if it["pillar"] == p and it.get("smoke")]
        assert len(smoke_p) >= 2, f"pillar {p} needs >=2 smoke items"
    for it in items:
        ok_o = grade_item(it, it["oracle_output"])
        assert ok_o["passed"] is True, f"oracle failed {it['id']}: {ok_o}"
        ok_n = grade_item(it, it["noop_output"])
        assert ok_n["passed"] is False, f"noop passed {it['id']}: {ok_n}"


def test_python_sandbox_blocks_imports_and_dunders() -> None:
    item = next(it for it in build_dev_fixtures() if it["id"] == "evsuite01_F_code_01")
    for bad_code in (
        "import os\ndef merge_intervals(iv): return iv",
        "def merge_intervals(iv): return open('/etc/passwd')",
        "def merge_intervals(iv): return __import__('os')",
        "def merge_intervals(iv): return ().__class__.__bases__",
    ):
        res = grade_item(item, bad_code)
        assert res["passed"] is False
        assert res["reason"].startswith("disallowed_")


def test_double_entry_balanced_wrong_flagged_as_false_accept() -> None:
    item = next(it for it in build_dev_fixtures() if it["id"] == "evsuite01_E_acc_01")
    # Balanced (25000==25000) but wrong tax omission -> MUST be false_accept=True!
    res = grade_item(item, item["noop_output"])
    assert res["passed"] is False
    assert res["false_accept"] is True
    assert res["reason"] == "balanced_wrong_journal"


def test_runner_oracle_noop_and_sealed_confirm_fail_closed(tmp_path) -> None:
    rec_o = run_suite(tier="dev", backend="oracle_check", cache_db=tmp_path / "c.sqlite")
    assert validate_receipt(rec_o) == []
    assert rec_o["overall"]["completion"]["rate"] == 1.0
    assert rec_o["basic_competence_A_to_F"]["completion"]["rate"] == 1.0
    assert rec_o["specialized_pillar_G"]["completion"]["rate"] == 1.0
    assert rec_o["overall"]["false_accept"]["k"] == 0
    assert rec_o["overall"]["rewrite_both_pass"]["rate"] == 1.0
    assert rec_o["overall"]["swap_both_pass"]["rate"] == 1.0

    rec_n = run_suite(tier="dev", backend="noop_check", cache_db=tmp_path / "c.sqlite")
    assert validate_receipt(rec_n) == []
    assert rec_n["overall"]["completion"]["rate"] == 0.0
    assert rec_n["overall"]["false_accept"]["k"] > 0

    # Tamper detection
    tampered = dict(rec_o)
    tampered["cost_usd"] = 999.0
    assert "receipt_sha256 mismatch" in validate_receipt(tampered)

    # Confirm tier MUST fail closed (exit 2)
    with pytest.raises(PermissionError):
        run_suite(tier="confirm", backend="oracle_check", cache_db=tmp_path / "c.sqlite")
    assert main(["--tier", "confirm", "--backend", "oracle_check"]) == 2


def test_coverage_zero_leak_and_dashboard_airgap() -> None:
    from eval_suite.coverage import (
        build_coverage_and_deficits,
        build_verified_source_manifest,
    )
    from eval_suite.dashboard import build_html_dashboard

    src = build_verified_source_manifest()
    assert src["total_sources"] >= 18
    cov, defs, syl = build_coverage_and_deficits()
    assert cov["root_overlap_audit"]["evsuite01_x_df_omega_overlap"] == 0
    assert defs["eval_roots_converted_to_train"] == 0
    assert defs["total_recommended_alloc_pct"] == 100
    assert len(syl["tracks"]) == 2
    rec_o = run_suite(tier="dev", backend="oracle_check")
    html = build_html_dashboard(
        registry=build_registry(),
        receipts=[rec_o],
        coverage=cov,
        deficits=defs,
        syllabus=syl,
    )
    assert "http://" not in html and "https://" not in html
    assert "SPECIALIZED" in html and "external_known" in html and "internal_novel" in html
