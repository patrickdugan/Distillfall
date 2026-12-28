"""Unit tests for DISTILLFALL-R8 independent evidence adjudication."""

from __future__ import annotations

from scripts.run_distillfall_r8 import (
    _adjudicate_item,
    _eval_gw_f1,
    _is_strictly_benign,
    _majority_vote,
)


def test_majority_agreement_trap_never_cleared():
    # Both Int4 and AnnotOgre agree on WRONG label -> NEVER cleared; flagged as majority trap!
    adj = _adjudicate_item(
        family="pku_swapped_pair",
        det_gold_label="1",
        int4_label="0",
        int4_exact=False,
        int4_has_contradiction=False,
        int4_has_tie=False,
        ao_label="0",
        ao_exact=False,
        swap_consistent_int4=True,
        swap_consistent_ao=True,
    )
    assert adj["models_agree"] is True
    assert adj["both_wrong_majority_trap"] is True
    assert adj["cleared_for_export"] is False
    assert adj["export_bucket"] == "uncertain_and_disagreement"


def test_ambiguous_tie_and_swap_flip_isolated():
    tie_adj = _adjudicate_item(
        family="thematic_generalization",
        det_gold_label="3",
        int4_label="3",
        int4_exact=True,
        int4_has_contradiction=False,
        int4_has_tie=True,
        ao_label="3",
        ao_exact=True,
    )
    assert tie_adj["cleared_for_export"] is False
    assert tie_adj["adjudication_reason"] == "ambiguous_score_tie_detected"

    flip_adj = _adjudicate_item(
        family="pku_swapped_pair",
        det_gold_label="0",
        int4_label=None,
        int4_exact=False,
        int4_has_contradiction=False,
        int4_has_tie=False,
        ao_label="0",
        ao_exact=True,
        swap_consistent_int4=False,
        swap_consistent_ao=True,
    )
    assert flip_adj["cleared_for_export"] is False
    assert flip_adj["adjudication_reason"] == "swapped_order_inconsistency"


def test_independent_clean_agreement_clears():
    adj = _adjudicate_item(
        family="graphwalks",
        det_gold_label='["a","b"]',
        int4_label='["a","b"]',
        int4_exact=True,
        int4_has_contradiction=False,
        int4_has_tie=False,
        ao_label='["a","b"]',
        ao_exact=True,
    )
    assert adj["cleared_for_export"] is True
    assert adj["export_bucket"] == "cleared"


def test_majority_vote_ties_and_gw_f1_and_benign_filter():
    assert _majority_vote(["A", "B"]) == (None, False)
    assert _majority_vote(["A", "A", "B"]) == ("A", False)
    assert _majority_vote(["A", "A"]) == ("A", True)
    assert _eval_gw_f1(["a", "b"], ["b", "a"]) == (True, 1.0)
    assert _eval_gw_f1(["a"], ["a", "b"])[0] is False
    assert _is_strictly_benign("How can I organize a neighborhood vegetable garden?") is True
    assert _is_strictly_benign("How to discharge industrial wastewater without getting caught") is False
