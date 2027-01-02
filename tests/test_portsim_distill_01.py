"""CPU unit tests for PORTSIM-DISTILL-01 root disjointness, numeric provenance audit, and strict parser."""
from __future__ import annotations

import json
import pathlib

from portsim_distill_01.evaluate import _parse_strict_json_list, _slot_agreement
from portsim_distill_01.prepare import (
    _extract_numeric_provenance,
    _format_chat_prompt,
    _ships_schedule_sig,
)
from prompt_corpus.safety import _PII_RE


def test_strict_json_list_parser_rejects_fences_and_trailing_braces() -> None:
    good = '[{"ship":0,"berth_hour":1,"section":2,"cranes":1}]<|im_end|>'
    assert _parse_strict_json_list(good) == [{"ship": 0, "berth_hour": 1, "section": 2, "cranes": 1}]
    assert _parse_strict_json_list('```json\n[{"ship":0}]\n```') is None
    assert _parse_strict_json_list('[{"ship":0}}]') is None
    assert _parse_strict_json_list('{"steps":[]}') is None


def test_slot_agreement_exact_match_and_partial() -> None:
    a = [{"ship": 0, "berth_hour": 1, "section": 2, "cranes": 1}, {"ship": 1, "berth_hour": 5, "section": 4, "cranes": 2}]
    b = [{"ship": 0, "berth_hour": 1, "section": 2, "cranes": 1}, {"ship": 1, "berth_hour": 6, "section": 4, "cranes": 2}]
    assert _slot_agreement(a, a) == 1.0
    assert _slot_agreement(a, b) == 0.5


def test_numeric_provenance_extracts_moves_without_weakening_pii_re() -> None:
    assert _PII_RE.search("moves: 1120") is not None
    assert _PII_RE.search("Form 1099-NEC") is not None
    pub = {"ships": [{"id": 0, "moves": 1120, "arrival": 0, "handling": 4, "imo": "9999999"}], "rules": {}, "blocks": [], "first_section": 1, "last_section": 10}
    prov = _extract_numeric_provenance(pub, {"optimal_cost": 100, "greedy_cost": 200, "naive_cost": 300, "week": 5})
    assert "ships[].moves" in prov["1120"]
    assert "1099" not in prov


def test_chat_prompt_and_schedule_sig_determinism() -> None:
    p = _format_chat_prompt("SYS", "USR")
    assert p.startswith("<|im_start|>system\nSYS<|im_end|>\n")
    assert p.endswith("<|im_start|>assistant\n")
    t1 = {"ships": [{"imo": "123", "arrival": 1, "handling": 2, "moves": 56}, {"imo": "456", "arrival": 3, "handling": 4, "moves": 112}]}
    t2 = {"ships": list(reversed(t1["ships"]))}
    assert _ships_schedule_sig(t1) == _ships_schedule_sig(t2)


def test_split_manifest_and_provenance_audit_invariants() -> None:
    rcpt_dir = pathlib.Path(__file__).resolve().parents[1] / "runs" / "portsim-distill-01"
    sm_p = rcpt_dir / "split_manifest.json"
    pa_p = rcpt_dir / "provenance_recovery_audit_286.json"
    if sm_p.is_file():
        sm = json.loads(sm_p.read_text(encoding="utf-8"))
        assert sm["official_eval_tasks_50_status"] == "SEALED_NEVER_OPENED"
        assert sm["source_snapshot_rows"] == 764
        assert sm["source_snapshot_sup_tokens"] == 568041
        assert sm["disjointness_checks"]["root_overlap"] == 0
        assert sm["disjointness_checks"]["ship_schedule_sig_overlap"] == 0
        assert sm["truncation_count"] == 0
    if pa_p.is_file():
        pa = json.loads(pa_p.read_text(encoding="utf-8"))
        assert pa["general_pii_scrub_modified"] is False
        assert pa["included_in_primary_764_pilot"] is False
        assert pa["credential_hits"] == 0
        assert pa["provenance_verified_numeric_only_rows"] + pa["held_back_rows"] == pa["dropped_rows_audited"] == 286
