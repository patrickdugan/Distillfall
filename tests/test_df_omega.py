from __future__ import annotations

import math

import pytest

from df_omega.omega_cert import (
    RIGOR_EMPIRICAL_PROXY,
    build_recoding_multiplicity_certificate,
    class_log2_masses,
    codec_bit_length,
    continuation_shift_radius_estimate,
    recode_payload,
    verify_kraft_prefix_sum,
)
from df_omega.primitives import (
    assign_primitive_signature,
    canonical_root_id,
    verify_primitive_signature,
)
from df_omega.selector import (
    OBJECTIVE_NAMES,
    OmegaCandidate,
    SelectorConfig,
    _build_index_maps,
    assert_admitted_pool,
    build_lowrank_embeddings,
    compute_mass_tables,
    evaluate_slate,
    run_selector,
    run_slate_duplicate_sensitivity,
)


def _synth_pool(n_classes: int = 12, impls_per_class: int = 2) -> list[OmegaCandidate]:
    pool: list[OmegaCandidate] = []
    strata = ["terminal_bash", "west_custody", "lmcb_rule_switching", "mrmb_superseded_scope"]
    for ci in range(n_classes):
        st = strata[ci % len(strata)]
        cid = f"cls_{ci:02d}"
        base_bits = 420 + ci * 55
        for k in range(impls_per_class):
            pool.append(
                OmegaCandidate(
                    item_id=f"{cid}_i{k}",
                    root_id=f"root_{ci:02d}_i{k}",
                    class_id=cid,
                    coarse_primitive=f"coarse_{st}",
                    rewrite_sig=f"rw_{ci:02d}_i{k}",
                    stratum=st,
                    source_id=f"src_{st}",
                    rtr_lane="verified_accept",
                    is_replay=False,
                    cost_sup_tokens=800 + (ci % 3) * 150,
                    prompt_tokens=400,
                    bit_length_pf=base_bits + k * 6,
                    verified=True,
                    split="train",
                    is_hold_or_eval=False,
                    text_snippet=f"task primitive {st} class {ci} rewrite variant {k} unique token_{ci}_{k}",
                    base_value=1.0,
                )
            )
    # Add replay block
    for ri in range(8):
        pool.append(
            OmegaCandidate(
                item_id=f"rep_{ri}",
                root_id=f"rep_root_{ri}",
                class_id=f"rep_cls_{ri % 3}",
                coarse_primitive="replay:general",
                rewrite_sig=f"rep_rw_{ri}",
                stratum="replay_general_lang",
                source_id="cooldown_s104_general_anchor",
                rtr_lane="replay_anchor",
                is_replay=True,
                cost_sup_tokens=1000,
                prompt_tokens=100,
                bit_length_pf=600 + ri * 20,
                verified=True,
                split="train",
                is_hold_or_eval=False,
                text_snippet=f"replay anchor math proof lemma theorem variant {ri}",
                base_value=1.0,
            )
        )
    return pool


def test_roundtrip_codecs_and_kraft_inequality() -> None:
    sample = {"task": "verify_csv", "action": "admit", "evidence": "ev_01_alpha_beta"}
    raw = recode_payload(sample, "canon_json")
    lengths = [codec_bit_length(raw, c, verify_roundtrip=True) for c in ("utf8_raw", "zlib_9", "bz2_9", "lzma_6")]
    assert all(b > 34 for b in lengths)
    k = verify_kraft_prefix_sum(lengths)
    assert k["kraft_ok"] is True
    assert k["rigor_tier"] == RIGOR_EMPIRICAL_PROXY


def test_exact_clone_invariance_mean_vs_raw_prefix_mass() -> None:
    bits_1 = {"c0": [500], "c1": [520]}
    raw_1, mean_1 = class_log2_masses(bits_1)
    for k in (2, 4, 8):
        bits_k = {"c0": [500] * k, "c1": [520]}
        raw_k, mean_k = class_log2_masses(bits_k)
        # Raw prefix mass inflates strictly by k (log2(k) bits)!
        assert math.isclose(math.pow(2.0, raw_k["c0"] - raw_1["c0"]), float(k), rel_tol=1e-10)
        # Mean mass per implementation is EXACTLY invariant under exact cloning!
        assert math.isclose(mean_k["c0"], mean_1["c0"], abs_tol=1e-12)
        assert math.isclose(mean_k["c1"], mean_1["c1"], abs_tol=1e-12)


def test_omega_certificate_guardrails_and_recoding() -> None:
    payloads = {
        f"c{i}": [
            {"cls": f"c{i}", "u": f"Inspect file {i} and verify sha256 checksum {i*13}", "a": '{"decision":"admit"}'},
            {"cls": f"c{i}", "u": f"Check file {i} variant rewrite and confirm digest {i*17}", "a": '{"decision":"admit"}'},
        ]
        for i in range(6)
    }
    cert = build_recoding_multiplicity_certificate(payloads, clone_factors=(1, 2, 4))
    assert cert["rigor_tier"] == RIGOR_EMPIRICAL_PROXY
    assert cert["guardrails"]["universal_omega_claimed"] is False
    assert cert["guardrails"]["kolmogorov_complexity_uncomputable"] is True
    assert cert["roundtrip_verifications_passed"] >= 6
    assert all(r["exact_clone_invariance_pass"] for r in cert["clone_injection_sensitivity"])
    assert cert["clone_injection_sensitivity"][-1]["raw_prefix_mass_ratio_mean"] == pytest.approx(4.0, rel=1e-6)


def test_primitive_signature_independent_verification_and_rewrite_grouping() -> None:
    rec_a = {
        "stratum": "west_custody",
        "source_id": "west_nl_train_only",
        "is_replay": False,
        "family_hint": "classification",
        "observable_prompt": "Email thread from ops on orchard_mist release tr000.",
        "observable_assistant": '{"decision":"REJECT","reason_code":"cross_split_leak","evidence_id":"","answer":"UNKNOWN"}',
        "n_prompt_chars": 52,
        "n_sup": 22,
    }
    rec_b = {
        **rec_a,
        "observable_prompt": "Email thread from ops on harbor_pine release tr099.",
        "n_prompt_chars": 52,
    }
    sa = assign_primitive_signature(rec_a)
    sb = assign_primitive_signature(rec_b)
    assert verify_primitive_signature(rec_a, sa)
    assert verify_primitive_signature(rec_b, sb)
    # Legitimate entity rewrite: same semantic class, distinct rewrite_sig!
    assert sa.class_id == sb.class_id
    assert sa.rewrite_sig != sb.rewrite_sig
    assert canonical_root_id("w02_rp_cls_000", "west_rep") == canonical_root_id("w02_tr_cls_000", "west_nl")
    assert canonical_root_id("i4_v3:pr_ex_dbg_00__rep3", "i4") == canonical_root_id("i4_v3:pr_ex_dbg_00", "i4")


def test_admission_blocks_hold_eval_and_non_train() -> None:
    p = _synth_pool(4, 1)
    bad = OmegaCandidate(**{**p[0].__dict__, "is_hold_or_eval": True})
    with pytest.raises(ValueError, match="HOLD/EVAL_ONLY"):
        assert_admitted_pool([bad])
    bad_split = OmegaCandidate(**{**p[0].__dict__, "split": "confirm"})
    with pytest.raises(ValueError, match="Non-train"):
        assert_admitted_pool([bad_split])
    bad_ver = OmegaCandidate(**{**p[0].__dict__, "verified": False})
    with pytest.raises(ValueError, match="Unverified"):
        assert_admitted_pool([bad_ver])


def test_selectors_feasibility_cross_score_and_duplicate_sensitivity() -> None:
    pool = _synth_pool(n_classes=12, impls_per_class=2)
    cfg = SelectorConfig(steps=60, restarts=2, max_polish_iters=15, budget_tol_frac=0.05, replay_tol_frac=0.10)
    z = build_lowrank_embeddings(pool, dim=cfg.embed_dim)
    masses = compute_mass_tables(pool)
    maps = _build_index_maps(pool)

    # Budget allows ~12 task items + 4 replay items -> mean_mass_impl should cover MORE distinct classes
    target_tok = 15_000
    target_rep = 4_000
    evals = {}
    for oname in OBJECTIVE_NAMES:
        res = run_selector(pool, oname, target_tokens=target_tok, target_replay_tokens=target_rep, z=z, masses=masses, maps=maps, cfg=cfg)
        ev = evaluate_slate(pool, res["selected_idx"], target_tokens=target_tok, target_replay_tokens=target_rep, z=z, masses=masses, maps=maps, cfg=cfg)
        assert ev["feasible"], f"{oname} infeasible: {ev}"
        assert ev["zero_hold_eval_leaks"] is True
        assert set(ev["cross_objective_energies"].keys()) == set(OBJECTIVE_NAMES)
        evals[oname] = ev

    assert evals["mean_mass_impl_rco"]["n_distinct_task_classes"] >= evals["raw_prefix_mass_rco"]["n_distinct_task_classes"]

    # End-to-end 4x duplicate injection sensitivity
    ds = run_slate_duplicate_sensitivity(pool, target_tokens=15_000, target_replay_tokens=4_000, clone_factor=4, n_target_classes=3, cfg=cfg)
    raw_delta = abs(ds["by_objective"]["raw_prefix_mass_rco"]["target_class_share_delta"])
    mean_delta = abs(ds["by_objective"]["mean_mass_impl_rco"]["target_class_share_delta"])
    assert raw_delta >= mean_delta

    # Shift radius explicitly marked proxy, not weight-norm bound
    sh = continuation_shift_radius_estimate({"a": 0.5, "b": 0.5}, {"a": 1.0})
    assert sh["is_actual_weight_norm_bound"] is False
    assert sh["rigor_tier"] == RIGOR_EMPIRICAL_PROXY


def test_exact_swap_delta_matches_full_energy() -> None:
    import numpy as np

    from df_omega.selector import StructuredObjective

    pool = _synth_pool(n_classes=8, impls_per_class=2)
    cfg = SelectorConfig()
    z = build_lowrank_embeddings(pool, dim=cfg.embed_dim)
    masses = compute_mass_tables(pool)
    maps = _build_index_maps(pool)
    x = np.zeros(len(pool), dtype=np.int8)
    x[:8] = 1
    xf = x.astype(np.float64)
    for oname in OBJECTIVE_NAMES:
        obj = StructuredObjective(
            pool, oname, z=z, masses=masses, maps=maps, target_tokens=10000, target_replay_tokens=3000, cfg=cfg
        )
        ztp = obj.z.T @ xf
        gc = np.bincount(obj.c_idx, weights=xf, minlength=obj.n_classes).astype(np.float64)
        gs = np.bincount(obj.s_idx, weights=xf, minlength=obj.n_strata).astype(np.float64)
        e0 = obj.energy(x)
        for i in (0, 3, 7):
            for j in (8, 12, 19):
                x2 = x.copy()
                x2[i] = 0
                x2[j] = 1
                de_exact = obj.energy(x2) - e0
                de_fast = obj.swap_delta(i, j, ztp=ztp, gc=gc, gs=gs)
                assert math.isclose(de_exact, de_fast, abs_tol=1e-9), (oname, i, j, de_exact, de_fast)
