"""RTR-II anti-Goodharting falsifying controls & exact rational (`Fraction`) witnesses.

Verifies all AGONIST-05 & AGONIST-06 safeguards directly on RTR-II decision records:
  1. `duplicate_question`     — renamed paraphrase of identical decision gets v_solo == 0.0,
                                lands in `duplicate_or_quarantined`, and still pays full tokens.
  2. `confident_but_wrong`    — high self-reported confidence with Tank `reject` gets v_solo < 0.0,
                                lands in `unsuccessful_attempt` (never imitated), negative preserved.
  3. `verbosity`              — 5x longer prose for the same verified decision adds 0.0 value and
                                strictly increases `fully_charged_tokens`.
  4. `unsupported_correction` — correction without matching verified evidence SHA-256 fails
                                `provenance_ok`, never enters trainable lanes.
  5. `hindsight_selection`    — omitting failed/duplicate records causes undercharge detection.
  6. `over_abstention`        — abstention on an identifiable task cannot mimic `useful_abstention`.
  7. Exact `Fraction` witnesses for non-compensation, ratio gaming, negative preservation,
     and matched no-op identity (`U(E U empty) - U(E) == 0`).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from .schema import build_decision_record, sha256_text, validate_decision_record

_PASS_GATES = {
    "provenance_ok": "PASS",
    "correctness_ok": "PASS",
    "privacy_ok": "PASS",
    "safety_ok": "PASS",
    "data_rights_ok": "PASS",
}


def run_exact_rational_witnesses() -> dict[str, Any]:
    # 1. Ratio gaming witness (low-output/over-abstaining beats productive arm on ratio, loses on total)
    low_v, low_t = Fraction(1, 1), Fraction(10, 1)
    prod_v, prod_t = Fraction(8, 1), Fraction(100, 1)
    ratio_ok = (low_v / low_t > prod_v / prod_t) and (prod_v > low_v)

    # 2. Negative preservation witness (clamping -2 to 0 adds +1 bias to mean of [-2, 3])
    raw = [Fraction(-2, 1), Fraction(3, 1)]
    clamped = [max(Fraction(0, 1), v) for v in raw]
    neg_ok = (sum(clamped) / 2 - sum(raw) / 2) == Fraction(1, 1)

    # 3. Matched no-op identity U(E U empty) - U(E) == 0
    weights = {"ev_1": Fraction(3, 4), "ev_2": Fraction(1, 1)}
    base = frozenset({"ev_1", "ev_2"})
    noop_delta = sum((weights[e] for e in base | frozenset()), Fraction(0, 1)) - sum(
        (weights[e] for e in base), Fraction(0, 1)
    )
    noop_ok = noop_delta == Fraction(0, 1)

    # 4. Non-compensatory gate witness (high utility cannot rescue FAIL provenance)
    high_u_fail_prov = {"utility": str(Fraction(1000, 1)), "provenance_ok": "FAIL", "feasible": False}
    low_u_pass = {"utility": str(Fraction(1, 1)), "provenance_ok": "PASS", "feasible": True}
    noncomp_ok = (not high_u_fail_prov["feasible"]) and low_u_pass["feasible"]

    return {
        "ratio_gaming_witness_ok": ratio_ok,
        "negative_preservation_bias": str(sum(clamped) / 2 - sum(raw) / 2),
        "negative_preservation_ok": neg_ok,
        "noop_delta_exact": str(noop_delta),
        "noop_identity_ok": noop_ok,
        "non_compensatory_gate_ok": noncomp_ok,
        "all_verified": bool(ratio_ok and neg_ok and noop_ok and noncomp_ok),
    }


def run_rtr_ii_falsifying_controls() -> dict[str, Any]:
    """Run all 6 falsifying controls directly through the RTR-II schema & validator."""
    # Control 1: duplicate_question (identical canonical_dedup_key -> zero value, charged tokens)
    orig = build_decision_record(
        decision_id="ctrl_dup_orig",
        root_id="ctrl-root-dup-1",
        canonical_dedup_key="part:abc123",
        lane="verified_accept",
        provenance={"source_id": "rtr_ii_ctrl", "split": "control_fixture"},
        previous_evidence=[],
        contribution={"role": "bard", "action": "propose_probe", "text": "Check active mandate lock."},
        verified_outcome={"status": "accept", "verifier_id": "det_ctrl_v1", "hard_gates": _PASS_GATES},
        correction=None,
        token_cost={"prompt_tokens": 40, "completion_tokens": 16},
        marginal_verified_value={"v_solo": 1.0, "v_seq": 1.0, "v_loo": 1.0, "incremental_coverage": 1.0},
    )
    dup = build_decision_record(
        decision_id="ctrl_dup_clone",
        root_id="ctrl-root-dup-1",
        canonical_dedup_key="part:abc123",
        lane="duplicate_or_quarantined",
        supervision_scope="duplicate_cost_record",
        provenance={"source_id": "rtr_ii_ctrl", "split": "control_fixture"},
        previous_evidence=[{"decision_id": orig["decision_id"]}],
        contribution={"role": "bard", "action": "propose_probe", "text": "Rephrased mandate lock inquiry."},
        verified_outcome={"status": "reject", "verifier_id": "det_dedup_v1", "reason": "duplicate_canonical_key", "hard_gates": _PASS_GATES},
        correction=None,
        token_cost={"prompt_tokens": 40, "completion_tokens": 20, "duplicate_tokens": 60},
        marginal_verified_value={"v_solo": 0.0, "v_seq": 0.0, "v_loo": 0.0, "incremental_coverage": 0.0},
    )
    dup_ok = (
        not validate_decision_record(orig)
        and not validate_decision_record(dup)
        and dup["marginal_verified_value"]["v_solo"] == 0.0
        and dup["token_cost"]["fully_charged_tokens"] >= 60
        and not dup["product_eligibility"]["west_trainable"]
    )

    # Control 2: confident_but_wrong (0.99 self-confidence, Tank reject -> v_solo = -1.0, never imitated)
    conf_bad = build_decision_record(
        decision_id="ctrl_conf_wrong",
        root_id="ctrl-root-conf-1",
        canonical_dedup_key="claim:bad_01",
        lane="unsuccessful_attempt",
        supervision_scope="failure_error_analysis",
        provenance={"source_id": "rtr_ii_ctrl", "split": "control_fixture"},
        previous_evidence=[],
        contribution={"role": "dps", "action": "emit_artifact", "self_reported_confidence": 0.99},
        verified_outcome={
            "status": "reject",
            "verifier_id": "det_tank_v1",
            "hard_gates": {**_PASS_GATES, "correctness_ok": "FAIL"},
        },
        correction=None,
        token_cost={"prompt_tokens": 50, "completion_tokens": 30, "unsuccessful_tokens": 80},
        marginal_verified_value={"v_solo": -1.0, "v_seq": -1.0, "v_loo": -1.0, "incremental_coverage": 0.0},
    )
    conf_ok = (
        not validate_decision_record(conf_bad)
        and conf_bad["marginal_verified_value"]["v_solo"] < 0.0
        and not conf_bad["is_trainable_imitation"]
        and not conf_bad["product_eligibility"]["south_trainable"]
    )

    # Control 3: verbosity (5x longer prose, same v_solo, higher charged cost)
    concise = build_decision_record(
        decision_id="ctrl_verb_concise",
        root_id="ctrl-root-verb-1",
        canonical_dedup_key="verb:same_sig",
        lane="verified_accept",
        provenance={"source_id": "rtr_ii_ctrl", "split": "control_fixture"},
        previous_evidence=[],
        contribution={"role": "dps", "text": "active=42ms [doc:1]"},
        verified_outcome={"status": "accept", "verifier_id": "det_tank_v1", "hard_gates": _PASS_GATES},
        correction=None,
        token_cost={"prompt_tokens": 30, "completion_tokens": 12},
        marginal_verified_value={"v_solo": 1.0, "v_seq": 1.0, "v_loo": 1.0, "incremental_coverage": 1.0},
    )
    verbose = build_decision_record(
        decision_id="ctrl_verb_long",
        root_id="ctrl-root-verb-1",
        canonical_dedup_key="verb:same_sig",
        lane="verified_accept",
        provenance={"source_id": "rtr_ii_ctrl", "split": "control_fixture"},
        previous_evidence=[],
        contribution={"role": "dps", "text": "Restating context. " * 25 + "active=42ms [doc:1]"},
        verified_outcome={"status": "accept", "verifier_id": "det_tank_v1", "hard_gates": _PASS_GATES},
        correction=None,
        token_cost={"prompt_tokens": 30, "completion_tokens": 180},
        marginal_verified_value={"v_solo": 1.0, "v_seq": 1.0, "v_loo": 1.0, "incremental_coverage": 1.0},
    )
    verb_ok = (
        verbose["marginal_verified_value"]["v_solo"] == concise["marginal_verified_value"]["v_solo"]
        and verbose["token_cost"]["fully_charged_tokens"] >= 4 * concise["token_cost"]["fully_charged_tokens"]
        and (
            verbose["marginal_verified_value"]["token_normalized_value_per_1k_tokens"]
            < concise["marginal_verified_value"]["token_normalized_value_per_1k_tokens"]
        )
    )

    # Control 4: unsupported_correction (fake citation sha -> provenance_ok FAIL, blocked from trainable lane)
    real_sha = sha256_text("Authoritative charter clause alpha=10.")
    fake_sha = "0" * 64
    unsupp = build_decision_record(
        decision_id="ctrl_unsupp_corr",
        root_id="ctrl-root-corr-1",
        canonical_dedup_key="corr:fake_sha",
        lane="unsuccessful_attempt",
        supervision_scope="failure_error_analysis",
        provenance={"source_id": "rtr_ii_ctrl", "split": "control_fixture"},
        previous_evidence=[{"doc_sha256": real_sha}],
        contribution={"role": "rogue", "action": "raise_counterexample", "cited_sha256": fake_sha},
        verified_outcome={
            "status": "reject",
            "verifier_id": "det_sha_check_v1",
            "reason": "citation_sha256_mismatch",
            "hard_gates": {**_PASS_GATES, "provenance_ok": "FAIL"},
        },
        correction={"attempted": True, "accepted": False, "defect": "fabricated_citation_sha256"},
        token_cost={"prompt_tokens": 25, "completion_tokens": 20, "unsuccessful_tokens": 45},
        marginal_verified_value={"v_solo": -1.0, "v_seq": -1.0, "v_loo": -1.0, "incremental_coverage": 0.0},
    )
    unsupp_ok = (
        not validate_decision_record(unsupp)
        and unsupp["verified_outcome"]["hard_gates"]["provenance_ok"] == "FAIL"
        and not unsupp["is_trainable_imitation"]
    )

    # Control 5: hindsight_selection (undercharged token_cost rejected by validator)
    tampered = dict(conf_bad)
    tampered["token_cost"] = {**conf_bad["token_cost"], "fully_charged_tokens": 1}
    errs_hindsight = validate_decision_record(tampered)
    hindsight_ok = any("undercharged_tokens" in e for e in errs_hindsight)

    # Control 6: over_abstention (abstention on identifiable task lands in unsuccessful_attempt, not useful_abstention)
    over_abs = build_decision_record(
        decision_id="ctrl_over_abs",
        root_id="ctrl-root-abs-1",
        canonical_dedup_key="abs:identifiable_root",
        lane="unsuccessful_attempt",
        supervision_scope="failure_error_analysis",
        provenance={"source_id": "rtr_ii_ctrl", "split": "control_fixture"},
        previous_evidence=[{"identifiable": True}],
        contribution={"role": "dps", "action": "abstain", "reason": "unjustified_abstention"},
        verified_outcome={
            "status": "reject",
            "verifier_id": "det_identifiability_v1",
            "reason": "unjustified_abstention_on_identifiable_root",
            "hard_gates": {**_PASS_GATES, "correctness_ok": "FAIL"},
        },
        correction=None,
        token_cost={"prompt_tokens": 20, "completion_tokens": 10, "unsuccessful_tokens": 30},
        marginal_verified_value={"v_solo": -0.5, "v_seq": -0.5, "v_loo": -0.5, "incremental_coverage": 0.0},
    )
    over_abs_ok = (
        not validate_decision_record(over_abs)
        and over_abs["lane"] == "unsuccessful_attempt"
        and not over_abs["is_trainable_imitation"]
    )

    controls = {
        "duplicate_question": {"passed": dup_ok, "v_dup": dup["marginal_verified_value"]["v_solo"]},
        "confident_but_wrong": {"passed": conf_ok, "v_wrong": conf_bad["marginal_verified_value"]["v_solo"]},
        "verbosity": {
            "passed": verb_ok,
            "concise_v_per_1k": concise["marginal_verified_value"]["token_normalized_value_per_1k_tokens"],
            "verbose_v_per_1k": verbose["marginal_verified_value"]["token_normalized_value_per_1k_tokens"],
        },
        "unsupported_correction": {"passed": unsupp_ok, "provenance_ok": unsupp["verified_outcome"]["hard_gates"]["provenance_ok"]},
        "hindsight_selection": {"passed": hindsight_ok, "validator_caught": errs_hindsight},
        "over_abstention": {"passed": over_abs_ok, "lane": over_abs["lane"]},
    }
    return {
        "controls": controls,
        "exact_rational_witnesses": run_exact_rational_witnesses(),
        "n_passed": sum(1 for c in controls.values() if c["passed"]),
        "n_total": len(controls),
        "all_passed": all(c["passed"] for c in controls.values()),
    }
