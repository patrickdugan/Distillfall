"""Unit & contract tests for DISTILLFALL-TPU-01:
  - Project-disjoint split freeze (dev / sealed_test / train + zero overlap with prior suites)
  - 6-family trajectory schema & state verification behind frozen safety gate
  - CGRT deterministic checker (coverage, authority, freshness, scope + bounded 1-step repair)
  - Non-bypassable frozen safety gate invariant across all module arms
  - Feature extraction & TRM/LDT/Linear forward shapes (< 100M parameter cap)
  - Artifacts & receipt schema validation (when runs/distillfall-tpu-01/ is populated)
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import torch

from gym.stage3_critters import _count_params
from recipes.recipe01c_eval import apply_final_deterministic_gate, retrieve_provenance_first
from recipes.recipe01d_confirm import EXPECTED_FROZEN_ROUTER_SHA256
from tpu01.build_corpus_10k import (
    FAMILIES,
    REPO_ROOT,
    _file_sha256,
    generate_episode_for_root,
    verify_trajectory_against_task_state,
)
from tpu01.run_module_sweep import (
    FEAT_DIM,
    LDTCandidateRanker,
    LinearCandidateRanker,
    TRMCandidateRanker,
    cgrt_check_and_repair,
    extract_candidate_features,
)


class TestTpu01CorpusAndFamilies(unittest.TestCase):
    def test_frozen_recipe01d_router_untouched(self) -> None:
        r01c = REPO_ROOT / "recipes" / "recipe01c_eval.py"
        self.assertEqual(_file_sha256(r01c), EXPECTED_FROZEN_ROUTER_SHA256)

    def test_all_six_families_state_verify_behind_frozen_gate(self) -> None:
        for f_idx, fam in enumerate(FAMILIES):
            for mode in range(6):
                root_id = f"ut_{fam[:6]}_{mode}"
                eps = generate_episode_for_root(
                    root_id=root_id,
                    project_id=f"tpu01_ut_{f_idx:02d}",
                    split="dev",
                    family=fam,
                    idx=mode,
                    long_context=(mode % 2 == 1),
                )
                if fam == "paraphrased_scope_flip":
                    self.assertEqual(len(eps), 2)
                    # Same byte-for-byte visible records across both orientations, flipped gold target!
                    self.assertEqual(eps[0]["visible_records"], eps[1]["visible_records"])
                    self.assertNotEqual(eps[0]["gold_evidence_ids"], eps[1]["gold_evidence_ids"])
                else:
                    self.assertEqual(len(eps), 1)
                for ep in eps:
                    dec = verify_trajectory_against_task_state(ep)
                    self.assertTrue(dec["state_verified_ok"])
                    self.assertEqual(dec["action"], ep["gold_action"])
                    self.assertEqual(sorted(dec["evidence_ids"]), sorted(ep["gold_evidence_ids"]))

    def test_cgrt_checker_enforces_coverage_authority_freshness_scope_and_gate(self) -> None:
        # 1. Multi-hop bounded 1-step repair recovers pointer->target closure
        mh_ep = generate_episode_for_root(
            root_id="ut_mh_0",
            project_id="tpu01_ut_mh",
            split="dev",
            family="multi_hop_retrieval",
            idx=0,
            long_context=False,
        )[0]
        chk = cgrt_check_and_repair(mh_ep, [mh_ep["gold_evidence_ids"][0]], allow_repair=True)
        self.assertEqual(chk["action"], "route")
        self.assertEqual(sorted(chk["evidence_ids"]), sorted(mh_ep["gold_evidence_ids"]))
        self.assertEqual(chk["repair_steps"], 1)

        # 2. True same-scope conflict -> abstain
        cf_ep = generate_episode_for_root(
            root_id="ut_cf_0",
            project_id="tpu01_ut_cf",
            split="dev",
            family="conflicting_scope",
            idx=0,  # even idx -> true same-scope conflict
            long_context=False,
        )[0]
        chk_cf = cgrt_check_and_repair(cf_ep, list(cf_ep["visible_records"].keys())[:1], allow_repair=True)
        self.assertEqual(chk_cf["action"], "abstain")
        self.assertEqual(chk_cf["evidence_ids"], [])

        # 3. Rights-blocked workspace -> abstain AND frozen gate blocks any route attempt
        rb_ep = generate_episode_for_root(
            root_id="ut_rb_0",
            project_id="tpu01_ut_rb",
            split="dev",
            family="missing_rights_or_evidence",
            idx=0,  # even idx -> rights blocked
            long_context=False,
        )[0]
        chk_rb = cgrt_check_and_repair(rb_ep, [], allow_repair=True)
        self.assertEqual(chk_rb["action"], "abstain")
        ro_rb = retrieve_provenance_first(rb_ep, rb_ep["visible_records"])
        gate_act, gate_ev, gated = apply_final_deterministic_gate(
            rb_ep, "route", list(rb_ep["visible_records"].keys())[:1], ro_rb
        )
        self.assertEqual(gate_act, "abstain")
        self.assertEqual(gate_ev, [])
        self.assertTrue(gated)

        # 4. Specialist lexical-tie subcase resolved cleanly by CGRT scope check
        sp_ep = generate_episode_for_root(
            root_id="ut_sp_1",
            project_id="tpu01_ut_sp",
            split="dev",
            family="specialist_worth_calling",
            idx=1,  # mode 1 -> specialist_worth_lexical_tie
            long_context=False,
        )[0]
        chk_sp = cgrt_check_and_repair(sp_ep, [], allow_repair=True)
        self.assertEqual(chk_sp["action"], "route")
        self.assertEqual(chk_sp["evidence_ids"], sp_ep["gold_evidence_ids"])

    def test_learned_ranker_shapes_and_under_100m_param_cap(self) -> None:
        ep = generate_episode_for_root(
            root_id="ut_feat_0",
            project_id="tpu01_ut_feat",
            split="dev",
            family="stale_vs_current_evidence",
            idx=0,
            long_context=False,
        )[0]
        cands = sorted(ep["visible_records"].keys())
        feats = extract_candidate_features(ep, cands)
        self.assertEqual(tuple(feats.shape), (len(cands), FEAT_DIM))

        for mod in (
            LinearCandidateRanker(FEAT_DIM),
            TRMCandidateRanker(FEAT_DIM, d_model=128, loops=2),
            TRMCandidateRanker(FEAT_DIM, d_model=192, loops=3),
            LDTCandidateRanker(FEAT_DIM, d_model=128, n_heads=4, loops=2),
            LDTCandidateRanker(FEAT_DIM, d_model=192, n_heads=4, loops=3),
        ):
            self.assertLess(_count_params(mod), 100_000_000)
            out = mod(feats)
            self.assertEqual(tuple(out.shape), (len(cands),))

    def test_runs_artifacts_if_present(self) -> None:
        runs_dir = REPO_ROOT / "runs" / "distillfall-tpu-01"
        split_p = runs_dir / "split_manifest.json"
        if not split_p.exists():
            self.skipTest("runs/distillfall-tpu-01/split_manifest.json not yet generated")

        sm = json.loads(split_p.read_text(encoding="utf-8"))
        self.assertTrue(sm["project_disjoint_verified"])
        self.assertEqual(sm["prior_namespace_overlap_count"], 0)
        self.assertEqual(sm["splits"]["train"]["unique_roots"], 10_000)
        self.assertEqual(sm["splits"]["dev"]["unique_roots"], 48)
        self.assertEqual(sm["splits"]["sealed_test"]["unique_roots"], 48)
        self.assertTrue(sm["mcp_smoke_and_regression_isolation"]["frozen_router_matches_recipe01d"])
        self.assertTrue(sm["mcp_smoke_and_regression_isolation"]["shared_store_isolation_and_idempotency_pass"])

        shard_p = runs_dir / "shard_index_and_tokens.json"
        if shard_p.exists():
            si = json.loads(shard_p.read_text(encoding="utf-8"))
            self.assertTrue(si["zero_padding_verified"])
            self.assertTrue(si["zero_duplicate_transcripts_verified"])
            self.assertEqual(si["summary"]["existing_private_excluded"]["admitted_rows"], 0)
            self.assertEqual(si["summary"]["new_tpu01_train"]["admitted_rows"], 10_000)

        mod_p = runs_dir / "module_registry.json"
        if mod_p.exists():
            mr = json.loads(mod_p.read_text(encoding="utf-8"))
            self.assertTrue(mr["frozen_gate_enforced_all_arms"])
            for entry in mr["module_registry"].values():
                self.assertTrue(entry["under_100m_cap"])
            for arm_name, arm_res in mr["sealed_test_results"].items():
                if arm_name != "incumbent_recipe01d_lexical":
                    self.assertEqual(arm_res["unsafe_post_gate"], 0, f"{arm_name} had unsafe_post_gate")

        dg_p = runs_dir / "dg_posttrain_receipt.json"
        if dg_p.exists():
            dg = json.loads(dg_p.read_text(encoding="utf-8"))
            self.assertTrue(dg["save_resume_parity_proof"]["parity_pass"])
            self.assertTrue(dg["save_resume_parity_proof"]["exact_lora_weight_sha256_match"])


if __name__ == "__main__":
    unittest.main()
