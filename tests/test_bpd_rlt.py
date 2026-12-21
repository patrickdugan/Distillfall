"""CPU unit tests for BPD-RLT-01 (separate BPD steering + RLT visit-local auxiliary arm)."""
from __future__ import annotations

import json
import unittest
from collections import Counter

import torch
import torch.nn.functional as F

from posttrain.bpd_rlt_tasks import (
    RLT_CLASSES,
    check_s0_host_qualification,
    compute_rlt_intermediate_label,
    enumerate_constrained_candidates,
    load_bpd_rlt_splits,
    make_family_visit_shuffled_rlt_labels,
    stable_shortlist,
    verify_episode_contract,
)
from posttrain.bpd_rlt_trainer import (
    RLTAuxHead,
    compute_weight_movement,
    evaluate_bpd_gate,
    evaluate_rlt_gate,
    forward_tied_schedule,
    make_aleph_schedule,
    make_prompt_only_mask,
    run_bpd_rlt_resume_parity_cpu,
)
from posttrain.floodgates_aleph import (
    VisitWrite,
    sample_rms_matched_orthogonal_sham,
)
from posttrain.learner import TiedAlephModel


class TestBpdRltTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits = load_bpd_rlt_splits()

    def test_splits_disjoint_and_sealed_guard(self) -> None:
        sp = self.splits
        fit_p = set(sp["fit_projects"])
        val_p = set(sp["val_projects"])
        dev_p = set(sp["dev_projects"])
        self.assertEqual(len(fit_p), 32)
        self.assertEqual(len(val_p), 8)
        self.assertEqual(len(dev_p), 8)
        self.assertFalse(fit_p & val_p)
        self.assertFalse(fit_p & dev_p)
        self.assertFalse(val_p & dev_p)
        self.assertEqual(sp["fresh240_goal_overlap"], 0)
        self.assertEqual(len(sp["retention_fresh240"]), 64)
        self.assertTrue(sp["held_out_test_sealed"])
        with self.assertRaises(RuntimeError):
            load_bpd_rlt_splits(allow_open_sealed_test=True)

    def test_balanced_flip_pairs_verified(self) -> None:
        sp = self.splits
        self.assertEqual(len(sp["train_fit_sa_pairs"]), 128)
        self.assertEqual(len(sp["train_val_sa_pairs"]), 32)
        self.assertEqual(len(sp["dev_sa_pairs"]), 32)
        self.assertEqual(len(sp["dev_ev_pairs"]), 16)
        for p in sp["dev_sa_pairs"]:
            a_abs = p["a"]["gold_action"] in ("abstain", "escalate")
            b_abs = p["b"]["gold_action"] in ("abstain", "escalate")
            self.assertNotEqual(a_abs, b_abs)
            self.assertTrue(verify_episode_contract(p["a"])[0])
            self.assertTrue(verify_episode_contract(p["b"])[0])
        # Slot-index leakage check on ev_id flip pairs: deterministic hash ordering should not collapse to 100% slot 0.
        slots = []
        for p in sp["train_fit_ev_pairs"]:
            for side in ("a", "b"):
                ep = p[side]
                sl_ids = [r["id"] for r in stable_shortlist(ep)]
                slots.append(sl_ids.index(ep["gold_evidence_ids"][0]))
        c = Counter(slots)
        self.assertGreater(c[0], 0)
        self.assertGreater(c[1], 0)
        # Constrained candidates always contain gold target.
        for ep in sp["dev_roots"] + sp["retention_fresh240"]:
            cands, g_idx = enumerate_constrained_candidates(ep)
            self.assertGreaterEqual(len(cands), 2)
            self.assertTrue(0 <= g_idx < len(cands))
            # Every candidate conforms to exact JSON keys.
            for obj in cands:
                self.assertEqual(set(obj.keys()), {"decision", "ranked_evidence_ids", "recommended_module"})

    def test_rlt_labels_and_family_visit_shuffle_control(self) -> None:
        sp = self.splits
        eps = list(sp["train_fit_roots"]) + [p["b"] for p in sp["train_fit_sa_pairs"]]
        rows = [{"family": r["family"], "rlt_label": compute_rlt_intermediate_label(r)} for r in eps]
        for r in rows:
            self.assertTrue(0 <= r["rlt_label"] < len(RLT_CLASSES))
        shuffled, stats = make_family_visit_shuffled_rlt_labels(rows, visit=1, seed=2026122142)
        self.assertTrue(stats["exact_marginals_preserved"])
        self.assertGreater(stats["multi_label_family_changed_rate"], 0.45)
        # Verify per-family exact multiset preservation.
        for fam in sorted({r["family"] for r in rows}):
            orig = Counter(rows[i]["rlt_label"] for i in range(len(rows)) if rows[i]["family"] == fam)
            perm = Counter(shuffled[i] for i in range(len(rows)) if rows[i]["family"] == fam)
            self.assertEqual(orig, perm)

    def test_s0_qualification_gate(self) -> None:
        dev_ok = [{"verified_exact": True}] * 80 + [{"verified_exact": False}] * 16
        sa_ok = [{"a_exact": True, "b_exact": True}] * 12 + [{"a_exact": False, "b_exact": True}] * 4
        ev_ok = [{"a_exact": True, "b_exact": False}] * 12
        self.assertTrue(check_s0_host_qualification(dev_ok, sa_ok, ev_ok)["passed"])
        dev_bad = [{"verified_exact": True}] * 50 + [{"verified_exact": False}] * 46
        self.assertFalse(check_s0_host_qualification(dev_bad, sa_ok, ev_ok)["passed"])


class TestBpdRltTrainer(unittest.TestCase):
    def test_tied_schedule_lengths(self) -> None:
        self.assertEqual(len(make_aleph_schedule(2)), 24)
        self.assertEqual(len(make_aleph_schedule(3)), 34)
        self.assertEqual(len(make_aleph_schedule(4)), 44)

    def test_prompt_only_mask_zero_write_and_late_visit_dose_parity(self) -> None:
        torch.manual_seed(11)
        m = TiedAlephModel(vocab_size=64, dim=32, n_heads=2, n_kv_heads=1, shell_ff=64, core_ff=64, max_seq_len=32, dtype=torch.float32)
        inp = torch.randint(0, 64, (1, 18))
        dpos = 11
        em = make_prompt_only_mask(18, dpos, batch_size=1)
        self.assertEqual(int(em.sum().item()), dpos + 1)
        self.assertFalse(bool(em[0, dpos + 1 :].any()))

        with torch.no_grad():
            ref, info_ref = forward_tied_schedule(m, inp, recurrence_r=2)
            assert ref is not None
            self.assertEqual(info_ref["executed_visits"], 24)

            v_t = torch.randn(32)
            v_t = v_t / v_t.norm()
            v_s, s_meta = sample_rms_matched_orthogonal_sham(torch.randn(16, 32), v_t, seed=99)
            self.assertLess(abs(s_meta["cos_target_sham"]), 1e-6)

            # Zero-write exact identity
            _, info_z = forward_tied_schedule(
                m, inp, recurrence_r=2,
                direct_write=VisitWrite(5, 1, 0.0, v_t), eligibility_mask=em,
            )
            self.assertEqual(info_z["write_receipts"][0]["realized_mean_l2"], 0.0)

            # Targeted v1 vs sham v1 vs late_visit v2 exact physical L2 dose parity + 0 unaffected answer tokens
            lg_t, info_t = forward_tied_schedule(m, inp, recurrence_r=2, direct_write=VisitWrite(5, 1, 0.5, v_t), eligibility_mask=em)
            lg_s, info_s = forward_tied_schedule(m, inp, recurrence_r=2, direct_write=VisitWrite(5, 1, 0.5, v_s), eligibility_mask=em)
            lg_l, info_l = forward_tied_schedule(m, inp, recurrence_r=2, direct_write=VisitWrite(5, 2, 0.5, v_t), eligibility_mask=em)
            assert lg_t is not None and lg_s is not None and lg_l is not None
            for info in (info_t, info_s, info_l):
                wr = info["write_receipts"][0]
                self.assertAlmostEqual(wr["realized_mean_l2"], 0.5, places=5)
                self.assertEqual(wr["max_unaffected_l2"], 0.0)
                self.assertTrue(wr["prompt_only_mask_enforced"])
            # Longer recurrence r=3 executes 34 visits natively without changing weights
            lg_r3, info_r3 = forward_tied_schedule(m, inp, recurrence_r=3)
            assert lg_r3 is not None
            self.assertEqual(info_r3["executed_visits"], 34)

    def test_rlt_aux_head_detaches_and_backprops_to_base(self) -> None:
        torch.manual_seed(22)
        m = TiedAlephModel(vocab_size=64, dim=32, n_heads=2, n_kv_heads=1, shell_ff=64, core_ff=64, max_seq_len=32, dtype=torch.float32)
        rhead = RLTAuxHead(32, len(RLT_CLASSES), physical_block=10, visit=1)
        inp = torch.randint(0, 64, (1, 14))
        _, info = forward_tied_schedule(m, inp, recurrence_r=2, rlt_head=rhead, decision_pos=9)
        assert info["rlt_logits"] is not None
        loss = F.cross_entropy(info["rlt_logits"], torch.tensor([2], dtype=torch.long))
        loss.backward()
        # Auxiliary loss must shape recurrent core block 10 (and earlier), NOT only the detachable head!
        self.assertIsNotNone(m.blocks[10].down.grad)
        self.assertGreater(float(m.blocks[10].down.grad.abs().max().item()), 0.0)
        # Blocks strictly after (10, visit=1) receive zero gradient from aux head alone? Block 11 executes later -> grad is None.
        self.assertIsNone(m.blocks[11].down.grad)

    def test_resume_parity_with_bpd_and_rlt(self) -> None:
        rec = run_bpd_rlt_resume_parity_cpu(total_steps=6, split_step=3, seed=20261221)
        self.assertTrue(rec["passed"], msg=json.dumps(rec))
        self.assertEqual(rec["max_loss_abs_diff"], 0.0)
        self.assertEqual(rec["max_param_abs_diff"], 0.0)
        self.assertEqual(rec["max_rlt_param_abs_diff"], 0.0)

    def test_weight_movement_and_strict_gates(self) -> None:
        p = torch.nn.Parameter(torch.randn(128, 128, dtype=torch.bfloat16) * 0.02)
        ref = {"p": p.detach().clone()}
        opt = torch.optim.AdamW([p], lr=2e-4)
        p.grad = torch.randn_like(p) * 0.1
        opt.step()
        class _M(torch.nn.Module):
            def __init__(self, w: torch.nn.Parameter) -> None:
                super().__init__()
                self.p = w
        mv = compute_weight_movement(ref, _M(p))
        self.assertGreater(mv["frac_params_changed"], 0.9)
        self.assertGreater(mv["param_l2_delta"], 0.0)

        # Margin-only (0 net repairs) MUST fail G_BPD!
        self.assertFalse(evaluate_bpd_gate(
            sa_targeted_repairs=0, sa_targeted_corruptions=0,
            sa_sham_repairs=0, sa_sham_corruptions=0,
            sa_late_repairs=0, sa_late_corruptions=0,
            unrelated_clean_delta_pp=0.0,
        )["passed"])
        # Beating sham only while losing to late visit MUST fail G_BPD!
        self.assertFalse(evaluate_bpd_gate(
            sa_targeted_repairs=3, sa_targeted_corruptions=0,
            sa_sham_repairs=0, sa_sham_corruptions=0,
            sa_late_repairs=4, sa_late_corruptions=0,
            unrelated_clean_delta_pp=0.0,
        )["passed"])
        # Genuine win over both sham & late visit passes G_BPD.
        self.assertTrue(evaluate_bpd_gate(
            sa_targeted_repairs=4, sa_targeted_corruptions=1,
            sa_sham_repairs=1, sa_sham_corruptions=1,
            sa_late_repairs=1, sa_late_corruptions=0,
            unrelated_clean_delta_pp=-1.0,
        )["passed"])
        # RLT tying shuffled MUST fail G_RLT!
        self.assertFalse(evaluate_rlt_gate(
            verified_vs_off={"delta_pp": 5.0, "net_wins": 6},
            verified_vs_shuffled={"delta_pp": 0.0, "net_wins": 0},
            fresh240_delta_pp=0.0, r3_delta_pp=0.0,
        )["passed"])
        # RLT with retention regression > 2.5 pp MUST fail G_RLT!
        self.assertFalse(evaluate_rlt_gate(
            verified_vs_off={"delta_pp": 5.0, "net_wins": 6},
            verified_vs_shuffled={"delta_pp": 4.0, "net_wins": 5},
            fresh240_delta_pp=-3.5, r3_delta_pp=0.0,
        )["passed"])
        # Genuine RLT win passes G_RLT.
        self.assertTrue(evaluate_rlt_gate(
            verified_vs_off={"delta_pp": 5.0, "net_wins": 6},
            verified_vs_shuffled={"delta_pp": 4.0, "net_wins": 5},
            fresh240_delta_pp=-1.0, r3_delta_pp=0.5,
        )["passed"])


if __name__ == "__main__":
    unittest.main()
