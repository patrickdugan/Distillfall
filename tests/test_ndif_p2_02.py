"""Unit tests for NDIF-P2-02 paired-correctness scoring and single-visit gauge solvers."""

from __future__ import annotations

import unittest
import torch

from ndif_p2_02.benchmark import generate_all_splits
from ndif_p2_02.probes import (
    apply_rbf_kernel_ridge,
    fit_block_weighted_ridge,
    fit_identity_anchored_ridge,
    fit_orthogonal_procrustes,
    fit_residual_mlp,
    unweighted_rms_norm,
)
from ndif_p2_02.scoring import (
    exact_mcnemar_p,
    paired_comparison_on_pairs,
    score_counterbalanced_pairs,
)


class TestNdifP202Suite(unittest.TestCase):
    def test_orthogonal_procrustes_is_exact_orthogonal_and_identity_anchored(self) -> None:
        torch.manual_seed(7)
        d = 64
        n = 12
        X = torch.randn(n, d)
        # Apply a true orthogonal rotation on training pairs
        A = torch.randn(d, d)
        Q_true, _ = torch.linalg.qr(A)
        Y = X @ Q_true

        Q = fit_orthogonal_procrustes(X, Y, lam=5.0)
        self.assertEqual(tuple(Q.shape), (d, d))
        # Must lie strictly in O(d): Q^T Q == I
        orth_err = (Q.T @ Q - torch.eye(d)).abs().max().item()
        self.assertLess(orth_err, 1e-4)
        # Singular values must all be 1
        svals = torch.linalg.svdvals(Q)
        self.assertLess((svals - 1.0).abs().max().item(), 1e-4)
        # Must reduce alignment error vs identity
        Xf = unweighted_rms_norm(X)
        Yf = unweighted_rms_norm(Y)
        err_before = (Xf - Yf).pow(2).mean().item()
        err_after = (Xf @ Q - Yf).pow(2).mean().item()
        self.assertLess(err_after, err_before)

        # Subspace-reduced QR Procrustes must match full [D, D] SVD exactly
        M_full = (Xf.T @ Yf) + 5.0 * torch.eye(d)
        Uf, _, Vhf = torch.linalg.svd(M_full, full_matrices=True)
        Q_full = Uf @ Vhf
        self.assertLess((Q - Q_full).abs().max().item(), 1e-4)

    def test_rbf_kernel_ridge_and_counterbalanced_benchmark_invariants(self) -> None:
        torch.manual_seed(23)
        X = torch.randn(20, 32)
        Y = torch.sin(X) + 0.5 * X
        pred = apply_rbf_kernel_ridge(X, Y, X, lam=0.1)
        err_before = (unweighted_rms_norm(X) - unweighted_rms_norm(Y)).pow(2).mean().item()
        err_after = (unweighted_rms_norm(pred) - unweighted_rms_norm(Y)).pow(2).mean().item()
        self.assertLess(err_after, err_before)

        splits = generate_all_splits()
        self.assertEqual(len(splits["train"]), 32)
        self.assertEqual(len(splits["dev"]), 16)
        self.assertEqual(len(splits["confirm"]), 40)
        self.assertEqual(sum(1 for p in splits["confirm"] if p["unseen_intermediate_value"]), 28)
        # Verify exact word-multiset counterbalancing on state_rule_transition
        for p in splits["confirm"]:
            if p["family"] == "state_rule_transition":
                wa = sorted(p["item_a"]["prompt"].replace(",", " ").replace(".", " ").split())
                wb = sorted(p["item_b"]["prompt"].replace(",", " ").replace(".", " ").split())
                # Identical tokens except one occurrence of M_A replaced by M_B
                self.assertEqual(len(wa), len(wb))
                self.assertIn(p["item_a"]["intermediate"], wb)
                self.assertIn(p["item_b"]["intermediate"], wa)

    def test_woodbury_ridge_matches_direct_normal_equations(self) -> None:
        torch.manual_seed(11)
        d = 48
        n = 10
        X = torch.randn(n, d)
        Y = torch.randn(n, d)
        lam = 12.5
        W, b = fit_identity_anchored_ridge(X, Y, lam=lam, center_bias=True)

        # Direct normal equations verification
        Xf = unweighted_rms_norm(X)
        Yf = unweighted_rms_norm(Y)
        xm = Xf.mean(0, keepdim=True)
        ym = Yf.mean(0, keepdim=True)
        Xc = Xf - xm
        Yc = Yf - ym
        delta_direct = torch.linalg.solve(Xc.T @ Xc + lam * torch.eye(d), Xc.T @ (Yc - Xc))
        W_direct = torch.eye(d) + delta_direct
        b_direct = (ym - xm @ W_direct).squeeze(0)

        self.assertLess((W - W_direct).abs().max().item(), 1e-4)
        self.assertLess((b - b_direct).abs().max().item(), 1e-4)

    def test_residual_mlp_and_block_ridge_reduce_loss(self) -> None:
        torch.manual_seed(19)
        d = 32
        n = 16
        X = torch.randn(n, d)
        Y = torch.tanh(X) + 0.5 * X
        mlp = fit_residual_mlp(X, Y, hidden_dim=16, steps=60, lr=1e-2, seed=19)
        pred = unweighted_rms_norm(mlp(X))
        cos_before = torch.nn.functional.cosine_similarity(unweighted_rms_norm(X), unweighted_rms_norm(Y), dim=-1).mean().item()
        cos_after = torch.nn.functional.cosine_similarity(pred, unweighted_rms_norm(Y), dim=-1).mean().item()
        self.assertGreater(cos_after, cos_before)

        blocks = [[torch.randn(d), torch.randn(d)] for _ in range(n)]
        W_b, b_b = fit_block_weighted_ridge(blocks, Y, lam=10.0)
        self.assertEqual(tuple(W_b.shape), (2 * d, d))
        self.assertEqual(tuple(b_b.shape), (d,))

    def test_paired_correctness_requires_both_sides_and_rejects_final_decoy_and_ties(self) -> None:
        pair = {
            "pair_id": "P-01",
            "domain": "arithmetic",
            "family": "arith_mul_add",
            "shared_final": "50",
            "unseen_intermediate_value": True,
            "item_a": {
                "id": "P-01-A",
                "intermediate": "48",
                "contrast_intermediate": "45",
                "final": "50",
                "options": ["48", "45", "50", "42", "40"],
            },
            "item_b": {
                "id": "P-01-B",
                "intermediate": "45",
                "contrast_intermediate": "48",
                "final": "50",
                "options": ["45", "48", "50", "42", "40"],
            },
        }

        # Case 1: Both sides predict shared final (oracle) -> 0 paired correctness
        ro_oracle = {
            "P-01-A": [{"layer": 24, "tokens": ["50", "48"]}, {"layer": 36, "tokens": ["50"]}],
            "P-01-B": [{"layer": 24, "tokens": ["50", "45"]}, {"layer": 36, "tokens": ["50"]}],
        }
        s_or = score_counterbalanced_pairs([pair], ro_oracle)
        self.assertEqual(s_or["pair_correct"], 0)
        self.assertEqual(s_or["pairs"][0]["outcome"], "final_decoy_failure")

        # Case 2: Only A passes, B ties -> 0 paired correctness
        ro_tie = {
            "P-01-A": [{"layer": 24, "tokens": ["48"]}, {"layer": 36, "tokens": ["48"]}],
            "P-01-B": [{"layer": 24, "tokens": ["45"]}, {"layer": 36, "tokens": ["50"]}],
        }
        s_tie = score_counterbalanced_pairs([pair], ro_tie)
        self.assertEqual(s_tie["pair_correct"], 0)
        self.assertEqual(s_tie["pairs"][0]["outcome"], "one_side_only")

        # Case 3: Both sides pass inside 18..41 -> 1 paired correctness & inter_18_41_pair_correct
        ro_good = {
            "P-01-A": [{"layer": 24, "tokens": ["48", "50"]}, {"layer": 36, "tokens": ["48"]}],
            "P-01-B": [{"layer": 24, "tokens": ["45", "50"]}, {"layer": 36, "tokens": ["45"]}],
        }
        s_good = score_counterbalanced_pairs(
            [pair], ro_good, behavioral_solved_by_id={"P-01-A": True, "P-01-B": True}
        )
        self.assertEqual(s_good["pair_correct"], 1)
        self.assertEqual(s_good["inter_18_41_pair_correct"], 1)
        self.assertEqual(s_good["model_both_solved_subset"]["pair_correct_rate"], 1.0)
        self.assertEqual(s_good["unseen_intermediate_subset"]["pair_correct_rate"], 1.0)

        cmp = paired_comparison_on_pairs(s_good["pairs"], s_or["pairs"], n_boot=200)
        self.assertEqual(cmp["mcnemar_pair_correct"]["cand_only"], 1)
        self.assertEqual(cmp["mcnemar_pair_correct"]["base_only"], 0)
        self.assertEqual(exact_mcnemar_p(6, 0), round(2 / 64, 6))


if __name__ == "__main__":
    unittest.main()
