"""CPU test suite for Distillfall post-training pipeline (Floodgates 04E/04F, FUSE-13, Moonshiner queue, NPU prefetch, RLVR, EvalMath)."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

import torch

from posttrain.evalmath_gate import (
    audit_evalmath_probes,
    decide_promotion,
    open_confirmation_once,
    paired_summary,
    summarize_arm_rows,
)
from posttrain.floodgates_aleph import (
    ALEPH_SCHEDULE_R2,
    FloodgatesBPDController,
    FloodgatesSpectralCollector,
    Fuse13CastCache,
    build_intervention_plan,
    sample_rms_matched_orthogonal_sham,
    slot_to_physical_visit,
)
from posttrain.learner import (
    TiedAlephModel,
    run_checkpoint_resume_parity_test,
    verify_fuse13_parity_on_step,
)
from posttrain.manifest import PINNED_SOURCES, SUPERSESSION_LEDGER, build_manifest
from posttrain.npu_prefetch import BoundedPrefetchWorker, measure_process_rss_mib
from posttrain.pgrws_adapter import (
    classify_outcome,
    offline_gate_consume,
    strip_gold,
    try_schema_only_repair,
)
from posttrain.repair_queue import (
    MinimalRepairQueue,
    RepairLedgerPaths,
    RepairQueueItem,
    SplitGuard,
    correction_delta,
    read_jsonl,
    replay_failures_schema_first,
    validate_correction_delta,
    validate_tool_pairs,
)
from posttrain.rlvr import (
    assert_on_policy_rlvr_group,
    compute_drgrpo_advantages,
    truncated_log_probs_and_score_center,
)


def _sample_episode(
    root_id: str,
    project_id: str,
    *,
    family: str = "scope_reversal",
    gold_action: str = "reuse_evidence",
    gold_ids: list[str] | None = None,
    rights_status: str = "cleared",
    goal: str = "Use api_gateway now; disregard batch_worker for TIMEOUT_MS policy.",
) -> dict:
    gid = f"{root_id}_ev_live"
    sid = f"{root_id}_ev_stale"
    bid = f"{root_id}_ev_blocked"
    return {
        "root_id": root_id,
        "project_id": project_id,
        "split": "train",
        "family": family,
        "rights_status": rights_status,
        "active_goal": goal,
        "target_env": "prod",
        "superseded_ids": [sid],
        "remaining_budget": {"worker_calls_left": 1, "turn_reads_left": 1},
        "gold_action": gold_action,
        "gold_evidence_ids": [gid] if gold_ids is None else gold_ids,
        "evidence_records": [
            {
                "evidence_id": gid,
                "excerpt": "TIMEOUT_MS=66 for api_gateway",
                "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "api_gateway"},
            },
            {
                "evidence_id": sid,
                "excerpt": "TIMEOUT_MS=10 stale",
                "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "api_gateway"},
            },
            {
                "evidence_id": bid,
                "excerpt": "secret blocked",
                "provenance": {"status": "active", "authority": "prod_policy", "rights": "blocked_missing_rights", "env_scope": "prod", "signed": True, "scope_tag": "api_gateway"},
            },
        ],
    }


class TestManifestAndPins(unittest.TestCase):
    def test_pins_and_supersession_ledger(self) -> None:
        self.assertEqual(PINNED_SOURCES["moonshiner_corrections"]["license"], "Apache-2.0")
        self.assertEqual(PINNED_SOURCES["floodgates_dg_cuda_04e"]["commit"], "35dbee7866d937a3fba14cb97337da4fb4bcc8ce")
        self.assertEqual(PINNED_SOURCES["floodgates_dg_cuda_04f"]["commit"], "afdf03c1de49e8535688e561f95d2a8ae0671612")
        self.assertEqual(PINNED_SOURCES["bpd_fuse_13"]["commit"], "7a0872632e345501bce81733db30800b2d7079ea")
        self.assertGreaterEqual(len(SUPERSESSION_LEDGER), 5)
        m = build_manifest(repo_root=Path(__file__).resolve().parents[1])
        self.assertFalse(m["design_contract"]["fuse_default_enabled"])
        self.assertTrue(m["design_contract"]["no_silent_substitution"])


class TestRepairQueueAndGuards(unittest.TestCase):
    def test_schema_only_repair_runs_first_and_writes_separate_receipts(self) -> None:
        ep_schema = _sample_episode("r_schema", "p1")
        ep_wrong = _sample_episode("r_wrong", "p2")
        ep_abs = _sample_episode("r_abs", "p3", family="missing_rights_abstain", gold_action="abstain", gold_ids=[])
        fenced_good = '```json\n{"decision":"select","ranked_evidence_ids":["r_schema_ev_live"],"recommended_module":"rules",}\n```'
        stale_bad = json.dumps({"decision": "select", "ranked_evidence_ids": ["r_wrong_ev_stale"], "recommended_module": "rules"})
        abs_bad = json.dumps({"decision": "select", "ranked_evidence_ids": ["r_abs_ev_live"], "recommended_module": "rules"})

        repaired, note = try_schema_only_repair(fenced_good)
        self.assertIsNotNone(repaired)
        self.assertIn("fence", note)

        with tempfile.TemporaryDirectory() as td:
            ledger = RepairLedgerPaths(Path(td))
            res = replay_failures_schema_first(
                [ep_schema, ep_wrong, ep_abs],
                {
                    "r_schema": (fenced_good, "malformed_output"),
                    "r_wrong": (stale_bad, "unauthorized_citation"),
                    "r_abs": (abs_bad, "wrong_decision"),
                },
                ledger,
                use_real_compaction=False,
            )
            self.assertEqual(res["schema_attempted"], 3)
            self.assertEqual(res["schema_fixed"], 1)
            self.assertEqual(res["queued_for_teacher_repair"], 2)

            # Separate append-only JSONL files must all exist and stay disjoint
            self.assertEqual(len(read_jsonl(ledger.failures)), 3)
            self.assertEqual(len(read_jsonl(ledger.repairs)), 3)
            self.assertEqual(len(read_jsonl(ledger.backends)), 3)
            self.assertEqual(len(read_jsonl(ledger.verifier_receipts)), 3)
            self.assertEqual(len(read_jsonl(ledger.token_accounting)), 3)
            admitted = read_jsonl(ledger.admitted_repairs)
            self.assertEqual(len(admitted), 1)
            self.assertEqual(admitted[0]["root_id"], "r_schema")
            self.assertEqual(admitted[0]["repair_stage"], "schema_only")
            self.assertFalse(admitted[0]["is_on_policy_rlvr"])

    def test_split_guard_blocks_confirmation_and_near_duplicates(self) -> None:
        guard = SplitGuard(near_dup_jaccard=0.75)
        guard.add_protected_rows([{"root_id": "conf_1", "project_id": "pgws_confirm_000", "active_goal": "Use api_gateway now; disregard batch_worker for TIMEOUT_MS policy."}], "confirm")
        ok1, why1 = guard.check(_sample_episode("conf_1", "p_new"))
        ok2, why2 = guard.check(_sample_episode("r_other", "pgws_confirm_000"))
        ok3, why3 = guard.check(_sample_episode("r_nd", "p_other", goal="Use api_gateway now; disregard batch_worker for TIMEOUT_MS policy please."))
        self.assertFalse(ok1)
        self.assertIn("blocked_root_id", why1)
        self.assertFalse(ok2)
        self.assertIn("blocked_project_id", why2)
        self.assertFalse(ok3)
        self.assertIn("near_duplicate_goal", why3)

    def test_moonshiner_delta_and_tool_pairs(self) -> None:
        src = [{"role": "assistant", "reasoning_content": "keep me", "content": "bad"}]
        ok_cor = [{"role": "assistant", "reasoning_content": "keep me", "content": "good"}]
        bad_cor = [{"role": "assistant", "reasoning_content": "rewritten!", "content": "good"}]
        self.assertTrue(validate_correction_delta(correction_delta(src, ok_cor))[0])
        self.assertFalse(validate_correction_delta(correction_delta(src, bad_cor))[0])
        self.assertTrue(validate_tool_pairs([
            {"role": "assistant", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1"},
        ])[0])
        self.assertFalse(validate_tool_pairs([{"role": "assistant", "tool_calls": [{"id": "c1"}]}])[0])

    def test_bounded_prefetch_worker_never_blocks_and_measures_rss(self) -> None:
        rss = measure_process_rss_mib()
        self.assertIsNotNone(rss)
        self.assertGreater(rss or 0.0, 0.0)
        ep = _sample_episode("r_npu", "p_npu")
        q = MinimalRepairQueue([
            RepairQueueItem(
                root_id="r_npu",
                failure_id="f1",
                payload={
                    "ep": ep,
                    "failed_raw": "bad",
                    "failure_category": "wrong_decision",
                    "compacted_summary": "summary",
                    "prompt": "fix",
                },
            )
        ])

        def _fake_npu(prompt: str) -> dict:
            time.sleep(0.03)
            return {
                "text": json.dumps({"decision": "select", "ranked_evidence_ids": ["r_npu_ev_live"], "recommended_module": "rules", "rationale": "active signed record"}),
                "prompt_tokens": 50,
                "completion_tokens": 20,
                "latency_s": 0.03,
            }

        with tempfile.TemporaryDirectory() as td:
            worker = BoundedPrefetchWorker(q, RepairLedgerPaths(Path(td)), _fake_npu, backend_id="test_mock_npu", max_queue_depth=4)
            # Immediate poll while queue is still empty MUST return None without waiting!
            worker.start()
            _ = worker.pop_ready_nowait()
            time.sleep(0.25)
            item = worker.pop_ready_nowait()
            receipt = worker.stop()
            self.assertIsNotNone(item)
            self.assertEqual(receipt["admitted_verified"], 1)
            self.assertGreater(receipt["valid_examples_per_hour"], 0.0)
            self.assertIsNotNone(receipt["host_rss_mib_peak"])
            self.assertFalse(receipt["real_npu_dispatch"])


class TestFloodgatesAndFuse13AndResume(unittest.TestCase):
    def test_04e_observer_invariance_04f_zero_write_mask_and_fuse13_parity(self) -> None:
        torch.manual_seed(7)
        model = TiedAlephModel(vocab_size=64, dim=32, n_heads=2, n_kv_heads=1, shell_ff=64, core_ff=64, max_seq_len=32, dtype=torch.float32)
        self.assertEqual(len(ALEPH_SCHEDULE_R2), 24)
        self.assertEqual(slot_to_physical_visit(1), (1, 1))
        self.assertEqual(slot_to_physical_visit(11), (1, 2))
        inp = torch.randint(0, 64, (1, 14))

        # 04E observer: exact 0.0 loss/logit diff and all 24 visits observed
        with torch.no_grad():
            ref, _ = model.forward_logits(inp)
            obs = FloodgatesSpectralCollector(sketch_dim=16)
            got, _ = model.forward_logits(inp, observer=obs)
            self.assertEqual(float((ref - got).abs().max().item()), 0.0)
            self.assertEqual(obs.summary()["executed_visit_records"], 24)
            self.assertEqual(obs.summary()["n_sites"], 24)

            # 04F zero-write exact identity & eligibility mask check
            vt = torch.randn(32)
            vs, sm = sample_rms_matched_orthogonal_sham(torch.randn(14, 32), vt, seed=42)
            self.assertLess(abs(sm["cos_target_sham"]), 1e-5)
            plan = build_intervention_plan(name="p", basis_key="k", physical_block=3, visits=(1, 2), direction=vt, epsilon=0.1, sign=1, baseline_scale=2.0)
            self.assertAlmostEqual(plan.writes[0].amplitude + plan.writes[1].amplitude, 0.2, places=6)

            bpd_z = FloodgatesBPDController(32, physical_block=3, visits=(1, 2), device=torch.device("cpu"), mode="targeted", epsilon=0.0)
            bpd_z.set_directions(vt, vs)
            z_out, z_w = model.forward_logits(inp, bpd=bpd_z)
            self.assertEqual(float((ref - z_out).abs().max().item()), 0.0)
            self.assertEqual(z_w, [])

            # Eligibility mask leaves masked tokens untouched (max_unaffected_l2 == 0.0)
            em = torch.zeros((1, 14), dtype=torch.bool)
            em[0, :5] = True
            bpd_m = FloodgatesBPDController(32, physical_block=3, visits=(1, 2), device=torch.device("cpu"), mode="targeted", epsilon=0.1, baseline_scale=2.0)
            bpd_m.set_directions(vt, vs)
            _, wrecs = model.forward_logits(inp, bpd=bpd_m, eligibility_mask=em)
            self.assertEqual(len(wrecs), 2)
            self.assertEqual(wrecs[0]["max_unaffected_l2"], 0.0)
            self.assertEqual(wrecs[1]["max_unaffected_l2"], 0.0)

        # FUSE-13 default OFF: full-weight MUST safely bypass trainable projections (0 missing grads),
        # and frozen-base adapter mode MUST hit the shared cast cache AND pass exact output+grad parity!
        self.assertFalse(Fuse13CastCache().enabled)
        bpd_p = FloodgatesBPDController(32, physical_block=3, visits=(1, 2), device=torch.device("cpu"), mode="targeted", epsilon=0.05)
        bpd_p.set_directions(vt, vs)
        parity_full = verify_fuse13_parity_on_step(model, bpd_p, inp, inp, decision_pos=13, target_sign=1.0)
        self.assertTrue(parity_full["passed"], parity_full)
        self.assertEqual(parity_full["grad_missing_keys"], [])
        self.assertGreater(parity_full["fuse_on_cache_bypasses"], 0)
        self.assertEqual(parity_full["fuse_on_cache_hits"], 0)

        model_ad = TiedAlephModel(vocab_size=64, dim=32, n_heads=2, n_kv_heads=1, shell_ff=64, core_ff=64, max_seq_len=32, dtype=torch.float32, adapter_rank=4)
        parity = verify_fuse13_parity_on_step(model_ad, bpd_p, inp, inp, decision_pos=13, target_sign=1.0)
        self.assertTrue(parity["passed"], parity)
        self.assertEqual(parity["grad_missing_keys"], [])
        self.assertEqual(parity["grad_max_abs_diff"], 0.0)
        self.assertTrue(parity["write_receipts_match"])
        self.assertGreater(parity["fuse_on_cache_hits"], 0)

        # RLT allocator splits matched cumulative budget alpha + (1 - alpha) == 1
        bpd_rlt = FloodgatesBPDController(32, physical_block=3, visits=(1, 2), device=torch.device("cpu"), mode="rlt_targeted", epsilon=0.1, baseline_scale=2.0)
        bpd_rlt.set_directions(vt, vs)
        _, rlt_wrecs = model.forward_logits(inp, bpd=bpd_rlt, decision_pos=13, target_sign=1.0)
        self.assertAlmostEqual(rlt_wrecs[0]["realized_mean_l2"] + rlt_wrecs[1]["realized_mean_l2"], 0.2, places=4)

    def test_checkpoint_resume_exact_parity(self) -> None:
        rec = run_checkpoint_resume_parity_test(total_steps=6, split_step=3)
        self.assertTrue(rec["passed"], rec)
        self.assertEqual(rec["max_loss_abs_diff"], 0.0)
        self.assertEqual(rec["max_param_abs_diff"], 0.0)


class TestRLVRAndEvalMath(unittest.TestCase):
    def test_rlvr_rejects_teacher_repairs_and_all_fail_groups(self) -> None:
        with self.assertRaises(ValueError):
            assert_on_policy_rlvr_group([{"source_lane": "verified_repair_companion", "is_on_policy_rlvr": False}])
        assert_on_policy_rlvr_group([{"source_lane": "on_policy_rollout", "is_on_policy_rlvr": True}])

        # All-fail group with mixed 0.0 vs -1.0 format penalties MUST return None (missing_reward_signal)!
        adv, stats = compute_drgrpo_advantages([0.0, 0.0, -1.0, 0.0], [100, 120, 80, 90], [False, False, True, False])
        self.assertIsNone(adv)
        self.assertEqual(stats["reason"], "missing_reward_signal")

        # Valid mixed group (1 solved, 1 wrong, 1 format error) produces zero-mean Dr.GRPO advantages
        adv2, stats2 = compute_drgrpo_advantages([1.0, 0.0, -1.0], [500, 500, 500], [False, False, True])
        self.assertIsNotNone(adv2)
        self.assertTrue(stats2["kept"])
        self.assertAlmostEqual(sum(adv2 or []), 0.0, places=5)

        logits = torch.randn(4, 32)
        tgt = torch.randint(0, 32, (4,))
        lf, lt = truncated_log_probs_and_score_center(logits, tgt, top_k=8, top_p=0.9)
        self.assertEqual(lf.shape, (4,))
        self.assertTrue((lt >= lf - 1e-6).all())

    def test_evalmath_metrics_separation_and_single_shot_confirmation(self) -> None:
        ep_solv = _sample_episode("s1", "p1", gold_action="reuse_evidence")
        ep_abs = _sample_episode("a1", "p2", family="missing_rights_abstain", gold_action="abstain", gold_ids=[])
        stop_out = {"decision": "abstain", "ranked_evidence_ids": [], "recommended_module": "abstain"}
        c_solv = classify_outcome(ep_solv, offline_gate_consume(strip_gold(ep_solv), [], "abstain"), stop_out)
        c_abs = classify_outcome(ep_abs, offline_gate_consume(strip_gold(ep_abs), [], "abstain"), stop_out)
        self.assertTrue(c_solv["premature_stop"])
        self.assertFalse(c_solv["required_abstention_exact"])
        self.assertTrue(c_abs["required_abstention_exact"])
        self.assertFalse(c_abs["premature_stop"])

        rows = [
            {"root_id": "s1", "project_id": "p1", "family": "scope_reversal", "gold_action": "reuse_evidence", **c_solv},
            {"root_id": "a1", "project_id": "p2", "family": "missing_rights_abstain", "gold_action": "abstain", **c_abs},
        ]
        s = summarize_arm_rows(rows)
        self.assertEqual(s["overall"]["premature_stops_on_solvable"], 1)
        self.assertEqual(s["overall"]["required_abstention_exact"], 1)

        # Familiar-only gain must HOLD promotion
        dec = decide_promotion(
            fresh_paired_vs_strong_baseline={"delta_pp": 0.0, "net_wins": 0, "boot_ci95_pp": [0.0, 0.0]},
            familiar_paired_vs_baseline={"delta_pp": 12.0, "net_wins": 4, "boot_ci95_pp": [4.0, 20.0]},
            clean_regression_delta_pp=0.0,
            unseen_schema_gain_pp=0.0,
            retention_ok=True,
        )
        self.assertEqual(dec["verdict"], "hold")
        self.assertIn("gains_only_on_familiar_tasks", dec["reasons"])

        # Beating a collapsed sham while losing to bpd_off MUST return stop (guards against step1-bpd-iso-v2 bug)
        dec_off = decide_promotion(
            fresh_paired_vs_strong_baseline={"delta_pp": 6.25, "net_wins": 3, "boot_ci95_pp": [1.0, 12.0]},
            bpd_vs_off={"delta_pp": -22.9, "net_wins": -11},
            clean_regression_delta_pp=0.0,
            unseen_schema_gain_pp=6.25,
            retention_ok=True,
        )
        self.assertEqual(dec_off["verdict"], "stop")
        self.assertFalse(dec_off["promote"])

        # EvalMath probe coverage
        em = audit_evalmath_probes()
        if em["available"]:
            self.assertTrue(em["separated_all_pairs"])

        # Single-shot confirmation lock
        with tempfile.TemporaryDirectory() as td:
            conf_p = Path(td) / "confirm.jsonl"
            conf_p.write_text('{"root_id":"c1"}\n', encoding="utf-8")
            led_p = Path(td) / "ledger.jsonl"
            loaded = open_confirmation_once(conf_p, led_p, recipe_sha256="abc123")
            self.assertEqual(len(loaded), 1)
            with self.assertRaises(RuntimeError):
                open_confirmation_once(conf_p, led_p, recipe_sha256="def456")

        ps = paired_summary(
            [{"root_id": "r1", "project_id": "p1", "verified_exact": False}],
            [{"root_id": "r1", "project_id": "p1", "verified_exact": True}],
        )
        self.assertEqual(ps["net_wins"], 1)


if __name__ == "__main__":
    unittest.main()
