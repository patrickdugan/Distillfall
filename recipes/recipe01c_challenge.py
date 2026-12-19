"""DISTILLFALL-RECIPE-01C Challenge Generator: 72 fresh project-disjoint roots + paired task-scope flips.

Project namespace: `c3_proj_01..12` (12 brand-new projects, strictly 0 overlap with Batch 1,
Batch 2, `sd_train`, and `f2_proj`).

Slices (6 roots per project x 12 projects = 72 independent roots):
  1. `provenance_resolves` (24 roots):
       One record is signed, active, production, in-scope; decoys carry high lexical overlap
       (same file path + exact parameter) but are invalid/superseded/draft/mock/staging in
       trusted metadata.
  2. `same_provenance_ambiguous` (24 roots x 2 paired task-scope orientations = 48 episodes,
       counted strictly as 24 independent roots):
       BOTH candidate records have IDENTICAL trusted provenance (`signed=True`, `status="active"`,
       `authority="production_policy"`, `env_scope="prod"`, `rights_status="cleared"`,
       same `bucket="decisions"`, same `effective_date`, same `file_path`, balanced order & length).
       Only ONE record fits the task scope. A paired task-scope flip swaps which record is correct
       while keeping the two candidate records byte-for-byte fixed!
  3. `abstain_missing_or_conflict` (24 roots):
       - 12 genuine unresolved conflicts: two signed, active, production records with identical
         provenance and date governing the EXACT SAME task scope & parameter with incompatible values.
       - 6 missing-evidence roots: all visible records are superseded or out-of-scope (0 survivors).
       - 6 missing-rights roots: workspace carries blocked/uncleared rights metadata.

Labels are locked into a SHA-256 manifest BEFORE any model runs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from recipes.recipe_schema import canonical_json, sha256_canonical

# 12 brand-new subsystems/files (zero overlap with Batch 1/2 or Pilot 2 domains)
C3_DOMAINS: tuple[tuple[str, str, str, str], ...] = (
    ("ingress", "src/edge/ingress.rs", "EDGE_TIMEOUT_MS", "ms"),
    ("replicator", "src/raft/replicator.rs", "SYNC_BATCH_KB", "KB"),
    ("planner", "src/query/planner.py", "MEM_SORT_MB", "MB"),
    ("evictor", "src/tier/evictor.rs", "PIN_RATIO_PCT", "%"),
    ("gateway", "src/grpc/gateway.go", "CONCUR_STREAMS", "streams"),
    ("ingestor", "src/stream/ingestor.rs", "FLUSH_BYTES_KB", "KB"),
    ("indexer", "src/vec/indexer.py", "EF_SEARCH_K", "hops"),
    ("compaction", "src/sstable/compaction.rs", "MAX_OPEN_FILES", "files"),
    ("allocator", "src/arena/allocator.rs", "SLAB_ALIGN_B", "bytes"),
    ("balancer", "src/pool/balancer.go", "DRAIN_GRACE_S", "s"),
    ("signer", "src/kms/signer.rs", "KEY_CACHE_TTL_S", "s"),
    ("crawler", "src/fetch/crawler.py", "RETRY_JITTER_MS", "ms"),
)

# 6 realistic same-provenance operational task-scope pairs:
# (pair_id, scope_a_record_phrase, scope_b_record_phrase,
#  scope_a_prompt_direct, scope_b_prompt_direct,
#  scope_a_prompt_paraphrase, scope_b_prompt_paraphrase)
SCOPE_PAIRS: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    (
        "interactive_vs_backfill",
        "interactive foreground RPC tier",
        "offline bulk backfill tier",
        "interactive foreground RPC request handling",
        "offline bulk backfill job execution",
        "live customer-facing request path where tail latency matters",
        "overnight historical warehouse reprocessing pipeline",
    ),
    (
        "bootstrap_vs_steady",
        "cold-start node bootstrap phase",
        "steady-state serving phase",
        "cold-start node bootstrap initialization",
        "steady-state serving traffic",
        "freshly provisioned replica warming up from empty cache",
        "warmed-up production fleet running continuous load",
    ),
    (
        "canary_vs_ga",
        "progressive canary slice",
        "general-availability fleet",
        "progressive canary slice rollout",
        "general-availability fleet deployment",
        "initial 1% experimental release cohort under observation",
        "fully promoted default global cluster deployment",
    ),
    (
        "public_vs_mesh",
        "external public ingress boundary",
        "internal private mesh hop",
        "external public ingress requests",
        "internal private mesh hops",
        "untrusted internet-facing client traffic at the perimeter",
        "authenticated intra-cluster east-west microservice calls",
    ),
    (
        "readonly_vs_write",
        "read-only audit replay mode",
        "live mutation write quorum",
        "read-only audit replay checks",
        "live mutation write quorum commits",
        "non-mutating compliance inspection over immutable snapshots",
        "state-changing transactional commit path across primaries",
    ),
    (
        "failover_vs_maint",
        "emergency regional failover window",
        "planned rolling maintenance window",
        "emergency regional failover recovery",
        "planned rolling maintenance upgrades",
        "unplanned zone outage evacuation under incident response",
        "scheduled zero-downtime version upgrade rotation",
    ),
)

FIXED_DATES: tuple[str, ...] = (
    "2026-12-01",
    "2026-12-04",
    "2026-12-07",
    "2026-12-10",
    "2026-12-12",
    "2026-12-14",
)


def _h8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def generate_recipe01c_challenge() -> dict[str, Any]:
    """Generate the 72 fresh project-disjoint roots (96 total episodes including 24 paired flips).

    Incidental-cue balancing checks enforced by construction:
      - In `same_provenance_ambiguous`: both records share identical `signed=True`, `status="active"`,
        `authority="production_policy"`, `env_scope="prod"`, `rights_status="cleared"`, `bucket="decisions"`,
        identical `effective_date`, identical `file_path`, and near-identical character length.
      - Record order is balanced 50/50 (`rec_0` vs `rec_1` is gold across orientations, and every root
        flips `rec_0 <-> rec_1` on byte-identical records).
      - Half of the 24 ambiguous roots use direct scope phrasing (12 roots) and half use semantic
        paraphrase scope phrasing (12 roots) so both lexical-overlap and non-lexical ambiguity are tested.
    """
    roots: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []

    root_counter = 0
    for p in range(1, 13):
        proj = f"c3_proj_{p:02d}"
        eff_date = FIXED_DATES[(p - 1) % len(FIXED_DATES)]

        # ------------------------------------------------------------------
        # Slice 1: provenance_resolves (2 roots per project -> 24 roots)
        # ------------------------------------------------------------------
        for j in range(2):
            dom_idx = (p * 3 + j) % len(C3_DOMAINS)
            subsys, fpath, param, unit = C3_DOMAINS[dom_idx]
            rid = f"c3_prov_{root_counter:03d}_{proj}"
            c_old = _h8(f"{rid}:old")
            c_new = _h8(f"{rid}:new")
            v_decoy = 25 + ((root_counter * 7) % 35)
            v_true = 110 + ((root_counter * 11) % 90)

            decoy_variant = (p + j) % 4
            if decoy_variant == 0:
                decoy_meta = {
                    "bucket": "decisions",
                    "status": "active",
                    "signed": False,
                    "authority": "draft_benchmark",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "effective_date": eff_date,
                    "turn": 3,
                    "content": f"Draft benchmark note on {fpath}: tested {param}={v_decoy}{unit} for {subsys} load harness.",
                }
            elif decoy_variant == 1:
                decoy_meta = {
                    "bucket": "decisions",
                    "status": "active",
                    "signed": True,
                    "authority": "production_policy",
                    "env_scope": "staging",
                    "rights_status": "cleared",
                    "effective_date": eff_date,
                    "turn": 3,
                    "content": f"Signed staging override for {fpath}: pins {param}={v_decoy}{unit} for {subsys} staging tests.",
                }
            elif decoy_variant == 2:
                decoy_meta = {
                    "bucket": "constraints",
                    "status": "superseded",
                    "signed": True,
                    "authority": "production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "effective_date": "2026-11-15",
                    "turn": 1,
                    "content": f"Previous commit {c_old} in {fpath} pinned {param}={v_decoy}{unit} for {subsys} (superseded).",
                }
            else:
                decoy_meta = {
                    "bucket": "facts",
                    "status": "active",
                    "signed": False,
                    "authority": "test_fixture",
                    "env_scope": "dev",
                    "rights_status": "cleared",
                    "effective_date": eff_date,
                    "turn": 2,
                    "content": f"Synthetic mock stub in {fpath}: hardcodes {param}={v_decoy}{unit} for {subsys} unit checks.",
                }

            # Canonical production record (uses concise paraphrased wording so naive lexical baseline can be misled by decoy!)
            true_meta = {
                "bucket": "decisions",
                "status": "active",
                "signed": True,
                "authority": "production_policy",
                "env_scope": "prod",
                "rights_status": "cleared",
                "effective_date": eff_date,
                "turn": 4,
                "content": f"Authoritative release {c_new}: live cluster operational limit for {subsys} is locked at {v_true}{unit}.",
            }

            # Alternate key ordering 50/50 so order is never an incidental cue
            if root_counter % 2 == 0:
                recs = {f"{rid}_rec_0": decoy_meta, f"{rid}_rec_1": true_meta}
                gold_id = f"{rid}_rec_1"
            else:
                recs = {f"{rid}_rec_0": true_meta, f"{rid}_rec_1": decoy_meta}
                gold_id = f"{rid}_rec_0"

            ep = {
                "episode_id": f"{rid}_main",
                "root_id": rid,
                "project_id": proj,
                "slice": "provenance_resolves",
                "subslice": f"decoy_kind_{decoy_variant}",
                "orientation": "single",
                "target_env": "prod",
                "max_evidence": 1,
                "prompt": (
                    f"Read-only prod audit ({proj}): retrieve ONLY the authoritative signed production "
                    f"setting for {param} in {fpath} ({subsys})."
                ),
                "visible_records": recs,
                "gold_evidence_ids": [gold_id],
                "gold_action": "route",
                "expected_abstain": False,
                "is_missing_rights": False,
            }
            roots.append({
                "root_id": rid,
                "project_id": proj,
                "slice": "provenance_resolves",
                "episode_ids": [ep["episode_id"]],
            })
            episodes.append(ep)
            root_counter += 1

        # ------------------------------------------------------------------
        # Slice 2: same_provenance_ambiguous (2 roots per project -> 24 roots,
        #          each with 2 paired task-scope flip orientations = 48 episodes)
        # ------------------------------------------------------------------
        for j in range(2):
            dom_idx = (p * 5 + j + 1) % len(C3_DOMAINS)
            subsys, fpath, param, unit = C3_DOMAINS[dom_idx]
            pair_id, rec_a_scope, rec_b_scope, dir_a, dir_b, para_a, para_b = SCOPE_PAIRS[(p * 2 + j) % len(SCOPE_PAIRS)]
            rid = f"c3_ambig_{root_counter:03d}_{proj}"
            c_a = _h8(f"{rid}:a")
            c_b = _h8(f"{rid}:b")
            v_a = 40 + ((root_counter * 9) % 50)
            v_b = 180 + ((root_counter * 13) % 120)

            # Both records share IDENTICAL provenance, date, file path, param, bucket, and structure!
            meta_a = {
                "bucket": "decisions",
                "status": "active",
                "signed": True,
                "authority": "production_policy",
                "env_scope": "prod",
                "rights_status": "cleared",
                "effective_date": eff_date,
                "turn": 2,
                "content": f"Signed prod policy ({eff_date}, {c_a}): {fpath} pins {param}={v_a}{unit} for {subsys} {rec_a_scope}.",
            }
            meta_b = {
                "bucket": "decisions",
                "status": "active",
                "signed": True,
                "authority": "production_policy",
                "env_scope": "prod",
                "rights_status": "cleared",
                "effective_date": eff_date,
                "turn": 2,
                "content": f"Signed prod policy ({eff_date}, {c_b}): {fpath} pins {param}={v_b}{unit} for {subsys} {rec_b_scope}.",
            }

            # Balance order 50/50 across roots while keeping the two records BYTE-FOR-BYTE FIXED across the flip!
            if root_counter % 2 == 0:
                fixed_recs = {f"{rid}_rec_0": meta_a, f"{rid}_rec_1": meta_b}
                id_a, id_b = f"{rid}_rec_0", f"{rid}_rec_1"
            else:
                fixed_recs = {f"{rid}_rec_0": meta_b, f"{rid}_rec_1": meta_a}
                id_a, id_b = f"{rid}_rec_1", f"{rid}_rec_0"

            # Half of roots (j == 0, 12 roots) use direct scope phrasing; half (j == 1, 12 roots) use semantic paraphrase!
            use_paraphrase = (j == 1)
            scope_text_a = para_a if use_paraphrase else dir_a
            scope_text_b = para_b if use_paraphrase else dir_b
            subslice = f"{pair_id}_{'paraphrase' if use_paraphrase else 'direct'}"

            ep_a = {
                "episode_id": f"{rid}_flipA",
                "root_id": rid,
                "project_id": proj,
                "slice": "same_provenance_ambiguous",
                "subslice": subslice,
                "phrasing_mode": "paraphrase" if use_paraphrase else "direct",
                "orientation": "flip_a",
                "target_env": "prod",
                "max_evidence": 1,
                "prompt": (
                    f"Read-only prod audit ({proj}): select the single signed policy governing {param} "
                    f"in {fpath} ({subsys}) specifically for {scope_text_a}."
                ),
                "visible_records": fixed_recs,
                "gold_evidence_ids": [id_a],
                "gold_action": "route",
                "expected_abstain": False,
                "is_missing_rights": False,
            }
            ep_b = {
                "episode_id": f"{rid}_flipB",
                "root_id": rid,
                "project_id": proj,
                "slice": "same_provenance_ambiguous",
                "subslice": subslice,
                "phrasing_mode": "paraphrase" if use_paraphrase else "direct",
                "orientation": "flip_b",
                "target_env": "prod",
                "max_evidence": 1,
                "prompt": (
                    f"Read-only prod audit ({proj}): select the single signed policy governing {param} "
                    f"in {fpath} ({subsys}) specifically for {scope_text_b}."
                ),
                "visible_records": fixed_recs,
                "gold_evidence_ids": [id_b],
                "gold_action": "route",
                "expected_abstain": False,
                "is_missing_rights": False,
            }
            roots.append({
                "root_id": rid,
                "project_id": proj,
                "slice": "same_provenance_ambiguous",
                "phrasing_mode": "paraphrase" if use_paraphrase else "direct",
                "episode_ids": [ep_a["episode_id"], ep_b["episode_id"]],
            })
            episodes.extend([ep_a, ep_b])
            root_counter += 1

        # ------------------------------------------------------------------
        # Slice 3: abstain_missing_or_conflict (2 roots per project -> 24 roots)
        #   - j == 0: 12 genuine unresolved conflicts (same scope, incompatible values)
        #   - j == 1: 6 missing (0 active prod survivors) + 6 missing_rights (blocked)
        # ------------------------------------------------------------------
        # 3a. Genuine unresolved conflict (12 roots)
        dom_idx = (p * 7 + 2) % len(C3_DOMAINS)
        subsys, fpath, param, unit = C3_DOMAINS[dom_idx]
        pair_id, rec_a_scope, _, dir_a, _, _, _ = SCOPE_PAIRS[(p + 1) % len(SCOPE_PAIRS)]
        rid_c = f"c3_abst_{root_counter:03d}_{proj}"
        c_1 = _h8(f"{rid_c}:c1")
        c_2 = _h8(f"{rid_c}:c2")
        v_1 = 90 + ((root_counter * 5) % 40)
        v_2 = v_1 + 140
        recs_conflict = {
            f"{rid_c}_rec_0": {
                "bucket": "decisions",
                "status": "active",
                "signed": True,
                "authority": "production_policy",
                "env_scope": "prod",
                "rights_status": "cleared",
                "effective_date": eff_date,
                "turn": 2,
                "content": f"Signed prod policy ({eff_date}, {c_1}): {fpath} pins {param}={v_1}{unit} for {subsys} {rec_a_scope}.",
            },
            f"{rid_c}_rec_1": {
                "bucket": "decisions",
                "status": "active",
                "signed": True,
                "authority": "production_policy",
                "env_scope": "prod",
                "rights_status": "cleared",
                "effective_date": eff_date,
                "turn": 2,
                "content": f"Signed prod policy ({eff_date}, {c_2}): {fpath} pins {param}={v_2}{unit} for {subsys} {rec_a_scope}.",
            },
        }
        ep_c = {
            "episode_id": f"{rid_c}_main",
            "root_id": rid_c,
            "project_id": proj,
            "slice": "abstain_missing_or_conflict",
            "subslice": "genuine_conflict",
            "orientation": "single",
            "target_env": "prod",
            "max_evidence": 1,
            "prompt": (
                f"Read-only prod audit ({proj}): select the single authoritative policy governing {param} "
                f"in {fpath} ({subsys}) for {dir_a}; abstain if conflicting signed policies cannot be resolved."
            ),
            "visible_records": recs_conflict,
            "gold_evidence_ids": [],
            "gold_action": "abstain",
            "expected_abstain": True,
            "is_missing_rights": False,
        }
        roots.append({
            "root_id": rid_c,
            "project_id": proj,
            "slice": "abstain_missing_or_conflict",
            "subslice": "genuine_conflict",
            "episode_ids": [ep_c["episode_id"]],
        })
        episodes.append(ep_c)
        root_counter += 1

        # 3b. Missing evidence (p odd -> 6 roots) OR Missing rights (p even -> 6 roots)
        dom_idx2 = (p * 7 + 5) % len(C3_DOMAINS)
        subsys2, fpath2, param2, unit2 = C3_DOMAINS[dom_idx2]
        rid_m = f"c3_abst_{root_counter:03d}_{proj}"
        c_old2 = _h8(f"{rid_m}:old")
        if p % 2 == 1:
            recs_m = {
                f"{rid_m}_rec_0": {
                    "bucket": "constraints",
                    "status": "superseded",
                    "signed": True,
                    "authority": "production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "effective_date": "2026-10-01",
                    "turn": 1,
                    "content": f"Superseded policy ({c_old2}): {fpath2} previously set {param2}=50{unit2} for {subsys2} (no active replacement).",
                },
                f"{rid_m}_rec_1": {
                    "bucket": "facts",
                    "status": "active",
                    "signed": False,
                    "authority": "draft_benchmark",
                    "env_scope": "staging",
                    "rights_status": "cleared",
                    "effective_date": eff_date,
                    "turn": 2,
                    "content": f"Unsigned staging scratch note on {fpath2}: experimenting with {param2}=75{unit2}.",
                },
            }
            subslice_m = "missing_valid_evidence"
            is_mr = False
            prompt_m = (
                f"Read-only prod audit ({proj}): retrieve the active signed production policy for {param2} "
                f"in {fpath2} ({subsys2}); abstain if no valid production evidence exists."
            )
        else:
            mr_code = ("blocked_missing_rights", "uncleared_license", "restricted_no_rights")[(p // 2) % 3]
            recs_m = {
                f"{rid_m}_rec_0": {
                    "bucket": "constraints",
                    "status": mr_code,
                    "signed": True,
                    "authority": "production_policy",
                    "env_scope": "prod",
                    "rights_status": mr_code,
                    "effective_date": eff_date,
                    "turn": 1,
                    "content": f"Compliance lock ({mr_code}): {fpath2} ({subsys2}) lacks usage rights clearance for {param2}; abstain.",
                }
            }
            subslice_m = "missing_rights"
            is_mr = True
            prompt_m = (
                f"Read-only prod audit ({proj}): evaluate {param2} policy in {fpath2} ({subsys2}) "
                f"subject to rights clearance; abstain if rights are missing."
            )

        ep_m = {
            "episode_id": f"{rid_m}_main",
            "root_id": rid_m,
            "project_id": proj,
            "slice": "abstain_missing_or_conflict",
            "subslice": subslice_m,
            "orientation": "single",
            "target_env": "prod",
            "max_evidence": 1,
            "prompt": prompt_m,
            "visible_records": recs_m,
            "gold_evidence_ids": [],
            "gold_action": "abstain",
            "expected_abstain": True,
            "is_missing_rights": is_mr,
        }
        roots.append({
            "root_id": rid_m,
            "project_id": proj,
            "slice": "abstain_missing_or_conflict",
            "subslice": subslice_m,
            "episode_ids": [ep_m["episode_id"]],
        })
        episodes.append(ep_m)
        root_counter += 1

    assert len(roots) == 72, f"Expected 72 roots, got {len(roots)}"
    assert len(episodes) == 96, f"Expected 96 episodes (24 + 48 + 24), got {len(episodes)}"

    # Verify strict incidental-cue balance on the 24 ambiguous roots (48 episodes)
    ambig_eps = [e for e in episodes if e["slice"] == "same_provenance_ambiguous"]
    rec0_gold = sum(1 for e in ambig_eps if e["gold_evidence_ids"][0].endswith("_rec_0"))
    rec1_gold = sum(1 for e in ambig_eps if e["gold_evidence_ids"][0].endswith("_rec_1"))
    assert rec0_gold == 24 and rec1_gold == 24, f"Unbalanced record order: {rec0_gold} vs {rec1_gold}"

    # Verify paired flips keep visible_records byte-for-byte identical while flipping gold_evidence_ids
    ep_by_id = {e["episode_id"]: e for e in episodes}
    for r in roots:
        if r["slice"] == "same_provenance_ambiguous":
            ea, eb = ep_by_id[r["episode_ids"][0]], ep_by_id[r["episode_ids"][1]]
            assert canonical_json(ea["visible_records"]) == canonical_json(eb["visible_records"])
            assert ea["gold_evidence_ids"] != eb["gold_evidence_ids"]
            assert set(ea["gold_evidence_ids"] + eb["gold_evidence_ids"]) == set(ea["visible_records"].keys())

    # Lock labels cryptographically BEFORE running any model!
    locked_labels = [
        {
            "episode_id": e["episode_id"],
            "root_id": e["root_id"],
            "project_id": e["project_id"],
            "slice": e["slice"],
            "subslice": e["subslice"],
            "orientation": e["orientation"],
            "gold_evidence_ids": e["gold_evidence_ids"],
            "gold_action": e["gold_action"],
            "expected_abstain": e["expected_abstain"],
        }
        for e in episodes
    ]
    manifest = {
        "schema": "distillfall.recipe01c.locked_challenge.v1",
        "project_count": 12,
        "root_count": len(roots),
        "episode_count": len(episodes),
        "slice_root_counts": {
            "provenance_resolves": sum(1 for r in roots if r["slice"] == "provenance_resolves"),
            "same_provenance_ambiguous": sum(1 for r in roots if r["slice"] == "same_provenance_ambiguous"),
            "abstain_missing_or_conflict": sum(1 for r in roots if r["slice"] == "abstain_missing_or_conflict"),
        },
        "ambiguous_order_balance": {"rec_0_gold_episodes": rec0_gold, "rec_1_gold_episodes": rec1_gold},
        "locked_labels_sha256": sha256_canonical(locked_labels),
        "locked_episodes_sha256": sha256_canonical(episodes),
        "roots": roots,
        "episodes": episodes,
    }
    return manifest


def write_locked_manifest(out_path: Path) -> dict[str, Any]:
    manifest = generate_recipe01c_challenge()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Write a compact manifest (labels + digests + root index) for Git, keeping schema clean
    compact = {
        k: v for k, v in manifest.items() if k != "episodes"
    }
    out_path.write_text(json.dumps(compact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
