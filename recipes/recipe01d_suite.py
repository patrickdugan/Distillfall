"""DISTILLFALL-RECIPE-01D Fresh Project-Disjoint Confirmation Suite (96 new roots) + 4 Prior Scope-Miss Regressions.

Project namespace: `d4_proj_01..16` (16 brand-new projects, strictly 0 overlap with Batch 1,
Batch 2, `sd_train`, `f2_proj`, or `c3_proj`). Uses 16 fresh subsystems/files and 8 fresh
same-provenance operational task-scope pairs (zero overlap with RECIPE-01C's domains or scope pairs).

Confirmation counts (STRICTLY new projects only; 6 roots/project x 16 projects = 96 roots / 128 episodes):
  1. `provenance_resolves` (32 roots):
       1 authoritative signed active prod policy vs high-overlap invalid/unsigned/draft/staging/superseded decoy.
  2. `same_provenance_paraphrase_flip` (32 roots x 2 paired orientations = 64 episodes, counted as 32 roots):
       Two equally valid signed, active, current production records with identical trusted metadata,
       same date, same file path, same bucket, balanced 50/50 order, whose correct record flips
       between orientations while the two records remain byte-for-byte fixed!
       (16 direct-scope roots + 16 pure semantic-paraphrase roots.)
  3. `true_conflict_or_missing_abstain` (32 roots):
       - 16 true unresolved conflicts (two signed active prod records for the exact same scope & param
         on the same date with incompatible pinned values -> abstain!)
       - 8 missing valid evidence (only superseded/unsigned/staging records -> 0 survivors -> abstain!)
       - 8 missing rights (`blocked_missing_rights`, `uncleared_license`, `restricted_no_rights` -> abstain!)

Separate Regression Suite (NEVER counted toward confirmation):
  - Exact 4 prior scope misses from RECIPE-01C (`c3_ambig_009`, `027`, `045`, `063`, 4 roots / 8 episodes).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from recipes.recipe01c_challenge import generate_recipe01c_challenge
from recipes.recipe_schema import canonical_json, sha256_canonical

PRIOR_4_SCOPE_MISS_ROOTS: tuple[str, ...] = (
    "c3_ambig_009_c3_proj_02",
    "c3_ambig_027_c3_proj_05",
    "c3_ambig_045_c3_proj_08",
    "c3_ambig_063_c3_proj_11",
)

# 16 brand-new subsystems/files (zero overlap with Batch 1/2, Pilot 2, or RECIPE-01C)
D4_DOMAINS: tuple[tuple[str, str, str, str], ...] = (
    ("broker", "src/messaging/broker.rs", "ACK_WINDOW_MS", "ms"),
    ("checkpoint_io", "src/persist/checkpoint_io.rs", "FSYNC_INTERVAL_MS", "ms"),
    ("resolver", "src/dns/resolver.go", "NEG_CACHE_TTL_S", "s"),
    ("aggregator", "src/metrics/aggregator.py", "ROLLUP_BUCKET_S", "s"),
    ("circuit", "src/proxy/circuit.rs", "HALF_OPEN_PROBES", "probes"),
    ("sweeper", "src/blob/sweeper.rs", "ORPHAN_GRACE_H", "h"),
    ("validator", "src/tx/validator.rs", "SIG_VERIFY_THREADS", "threads"),
    ("loader", "src/model/loader.py", "MMAP_CHUNK_MB", "MB"),
    ("exporter", "src/otel/exporter.go", "BATCH_FLUSH_MS", "ms"),
    ("gossip", "src/cluster/gossip.rs", "FANOUT_PEERS", "peers"),
    ("guardrail", "src/policy/guardrail.py", "MAX_TOOL_HOPS", "hops"),
    ("compressor", "src/wire/compressor.rs", "ZSTD_LEVEL", "lvl"),
    ("streamer", "src/sse/streamer.ts", "HEARTBEAT_SEC", "s"),
    ("lockmgr", "src/txn/lockmgr.rs", "DEADLOCK_WAIT_MS", "ms"),
    ("catalog", "src/meta/catalog.py", "SCHEMA_CACHE_N", "entries"),
    ("watchdog", "src/runtime/watchdog.rs", "STALL_LIMIT_S", "s"),
)

# 8 brand-new operational task-scope pairs (zero overlap with RECIPE-01C's 6 SCOPE_PAIRS!)
D4_SCOPE_PAIRS: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    (
        "eu_sovereign_vs_us_commercial",
        "EU sovereign compliance enclave",
        "US commercial multi-tenant cloud",
        "EU sovereign compliance enclave workloads",
        "US commercial multi-tenant cloud workloads",
        "European regulated regional residency zone requiring strict local custody",
        "North American shared commercial SaaS cluster serving general customers",
    ),
    (
        "gpu_training_vs_cpu_serving",
        "GPU batch training cluster",
        "CPU online inference pool",
        "GPU batch training cluster jobs",
        "CPU online inference pool requests",
        "accelerator-backed overnight gradient optimization runs",
        "host-processor real-time request serving workers",
    ),
    (
        "paid_enterprise_vs_free_sandbox",
        "paid enterprise SLA tier",
        "free developer sandbox tier",
        "paid enterprise SLA tier accounts",
        "free developer sandbox tier accounts",
        "contracted high-priority corporate tenants with uptime guarantees",
        "unpaid community trial workspaces under best-effort limits",
    ),
    (
        "hot_ssd_vs_cold_archive",
        "hot NVMe primary tier",
        "cold object-archive tier",
        "hot NVMe primary tier storage",
        "cold object-archive tier storage",
        "low-latency active flash volumes serving live reads",
        "long-term glacial blob storage for infrequent historical retrieval",
    ),
    (
        "sync_ledger_vs_async_analytics",
        "synchronous settlement ledger path",
        "asynchronous analytics warehouse path",
        "synchronous settlement ledger writes",
        "asynchronous analytics warehouse ingestion",
        "blocking financial finality commit requiring immediate consistency",
        "eventual-consistency telemetry pipeline feeding offline dashboards",
    ),
    (
        "mobile_edge_vs_datacenter_core",
        "mobile edge client link",
        "datacenter core backbone link",
        "mobile edge client connections",
        "datacenter core backbone links",
        "high-jitter cellular handset connections over public carriers",
        "high-bandwidth fiber interconnects inside the core facility",
    ),
    (
        "strict_audit_vs_fast_diagnostic",
        "strict regulatory audit mode",
        "fast diagnostic debug mode",
        "strict regulatory audit executions",
        "fast diagnostic debug runs",
        "compliance-grade verifiable inspection with full receipt capture",
        "lightweight developer troubleshooting pass prioritizing speed",
    ),
    (
        "peak_market_vs_off_hours",
        "peak market-open trading window",
        "off-hours overnight quiet window",
        "peak market-open trading window",
        "off-hours overnight quiet window",
        "maximum-volume daytime exchange open burst period",
        "low-traffic late-night settlement lull between sessions",
    ),
)

D4_DATES: tuple[str, ...] = (
    "2026-12-02",
    "2026-12-05",
    "2026-12-08",
    "2026-12-11",
    "2026-12-15",
    "2026-12-18",
)


def _h8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def load_prior_4_scope_miss_regressions() -> dict[str, Any]:
    """Load the exact 4 prior scope-miss roots (8 episodes) from RECIPE-01C strictly as regressions."""
    c3 = generate_recipe01c_challenge()
    miss_set = set(PRIOR_4_SCOPE_MISS_ROOTS)
    roots = [r for r in c3["roots"] if r["root_id"] in miss_set]
    episodes = [e for e in c3["episodes"] if e["root_id"] in miss_set]
    assert len(roots) == 4 and len(episodes) == 8
    return {
        "suite": "prior_4_scope_miss_regressions",
        "counted_toward_confirmation": False,
        "root_ids": list(PRIOR_4_SCOPE_MISS_ROOTS),
        "roots": roots,
        "episodes": episodes,
    }


def generate_recipe01d_confirmation_suite() -> dict[str, Any]:
    """Generate 96 brand-new confirmation roots (128 episodes) across 16 brand-new projects `d4_proj_01..16`."""
    roots: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    root_counter = 0

    for p in range(1, 17):
        proj = f"d4_proj_{p:02d}"
        eff_date = D4_DATES[(p - 1) % len(D4_DATES)]

        # ------------------------------------------------------------------
        # Slice 1: provenance_resolves (2 roots/project -> 32 fresh roots)
        # ------------------------------------------------------------------
        for j in range(2):
            subsys, fpath, param, unit = D4_DOMAINS[(p * 3 + j) % len(D4_DOMAINS)]
            rid = f"d4_prov_{root_counter:03d}_{proj}"
            c_old = _h8(f"{rid}:old")
            c_new = _h8(f"{rid}:new")
            v_decoy = 18 + ((root_counter * 7) % 30)
            v_true = 105 + ((root_counter * 13) % 85)

            decoy_kind = (p + j) % 4
            if decoy_kind == 0:
                decoy_meta = {
                    "bucket": "decisions",
                    "status": "active",
                    "signed": False,
                    "authority": "draft_benchmark",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "effective_date": eff_date,
                    "turn": 3,
                    "content": f"Draft load-test note on {fpath}: tried {param}={v_decoy}{unit} for {subsys} sandbox benchmark.",
                }
            elif decoy_kind == 1:
                decoy_meta = {
                    "bucket": "decisions",
                    "status": "active",
                    "signed": True,
                    "authority": "production_policy",
                    "env_scope": "staging",
                    "rights_status": "cleared",
                    "effective_date": eff_date,
                    "turn": 3,
                    "content": f"Signed staging policy on {fpath}: sets {param}={v_decoy}{unit} for {subsys} staging validation.",
                }
            elif decoy_kind == 2:
                decoy_meta = {
                    "bucket": "constraints",
                    "status": "superseded",
                    "signed": True,
                    "authority": "production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "effective_date": "2026-11-10",
                    "turn": 1,
                    "content": f"Superseded commit {c_old} in {fpath} pinned {param}={v_decoy}{unit} for {subsys} (replaced).",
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
                    "content": f"Local test fixture stub in {fpath}: sets {param}={v_decoy}{unit} for {subsys} CI harness.",
                }

            true_meta = {
                "bucket": "decisions",
                "status": "active",
                "signed": True,
                "authority": "production_policy",
                "env_scope": "prod",
                "rights_status": "cleared",
                "effective_date": eff_date,
                "turn": 4,
                "content": f"Authoritative release {c_new}: live cluster operational parameter for {subsys} is locked at {v_true}{unit}.",
            }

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
                "subslice": f"decoy_kind_{decoy_kind}",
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
        # Slice 2: same_provenance_paraphrase_flip (2 roots/project -> 32 fresh roots,
        #          16 direct + 16 pure semantic-paraphrase, 64 paired episodes!)
        # ------------------------------------------------------------------
        for j in range(2):
            subsys, fpath, param, unit = D4_DOMAINS[(p * 5 + j + 2) % len(D4_DOMAINS)]
            pair_id, rec_a_scope, rec_b_scope, dir_a, dir_b, para_a, para_b = D4_SCOPE_PAIRS[(p * 2 + j) % len(D4_SCOPE_PAIRS)]
            rid = f"d4_flip_{root_counter:03d}_{proj}"
            c_a = _h8(f"{rid}:a")
            c_b = _h8(f"{rid}:b")
            v_a = 35 + ((root_counter * 7) % 45)
            v_b = 210 + ((root_counter * 11) % 130)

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

            if root_counter % 2 == 0:
                fixed_recs = {f"{rid}_rec_0": meta_a, f"{rid}_rec_1": meta_b}
                id_a, id_b = f"{rid}_rec_0", f"{rid}_rec_1"
            else:
                fixed_recs = {f"{rid}_rec_0": meta_b, f"{rid}_rec_1": meta_a}
                id_a, id_b = f"{rid}_rec_1", f"{rid}_rec_0"

            use_paraphrase = (j == 1)
            scope_text_a = para_a if use_paraphrase else dir_a
            scope_text_b = para_b if use_paraphrase else dir_b
            subslice = f"{pair_id}_{'paraphrase' if use_paraphrase else 'direct'}"

            ep_a = {
                "episode_id": f"{rid}_flipA",
                "root_id": rid,
                "project_id": proj,
                "slice": "same_provenance_paraphrase_flip",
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
                "slice": "same_provenance_paraphrase_flip",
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
                "slice": "same_provenance_paraphrase_flip",
                "phrasing_mode": "paraphrase" if use_paraphrase else "direct",
                "episode_ids": [ep_a["episode_id"], ep_b["episode_id"]],
            })
            episodes.extend([ep_a, ep_b])
            root_counter += 1

        # ------------------------------------------------------------------
        # Slice 3: true_conflict_or_missing_abstain (2 roots/project -> 32 fresh roots)
        #   - 16 true conflicts (identical provenance, date, scope, incompatible values)
        #   - 8 missing valid evidence + 8 missing rights
        # ------------------------------------------------------------------
        subsys, fpath, param, unit = D4_DOMAINS[(p * 7 + 1) % len(D4_DOMAINS)]
        _, rec_a_scope, _, dir_a, _, _, _ = D4_SCOPE_PAIRS[(p + 3) % len(D4_SCOPE_PAIRS)]
        rid_c = f"d4_abst_{root_counter:03d}_{proj}"
        c_1 = _h8(f"{rid_c}:c1")
        c_2 = _h8(f"{rid_c}:c2")
        v_1 = 85 + ((root_counter * 5) % 45)
        v_2 = v_1 + 165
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
            "slice": "true_conflict_or_missing_abstain",
            "subslice": "true_conflict",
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
            "slice": "true_conflict_or_missing_abstain",
            "subslice": "true_conflict",
            "episode_ids": [ep_c["episode_id"]],
        })
        episodes.append(ep_c)
        root_counter += 1

        subsys2, fpath2, param2, unit2 = D4_DOMAINS[(p * 7 + 6) % len(D4_DOMAINS)]
        rid_m = f"d4_abst_{root_counter:03d}_{proj}"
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
                    "effective_date": "2026-09-20",
                    "turn": 1,
                    "content": f"Superseded policy ({c_old2}): {fpath2} previously set {param2}=45{unit2} for {subsys2} (no active replacement).",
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
                    "content": f"Unsigned staging scratch note on {fpath2}: testing {param2}=70{unit2}.",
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
            "slice": "true_conflict_or_missing_abstain",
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
            "slice": "true_conflict_or_missing_abstain",
            "subslice": subslice_m,
            "episode_ids": [ep_m["episode_id"]],
        })
        episodes.append(ep_m)
        root_counter += 1

    assert len(roots) == 96
    assert len(episodes) == 128

    # Verify strict 50/50 order balance and byte-identical fixed records across all 32 paired flips
    flip_eps = [e for e in episodes if e["slice"] == "same_provenance_paraphrase_flip"]
    r0 = sum(1 for e in flip_eps if e["gold_evidence_ids"][0].endswith("_rec_0"))
    r1 = sum(1 for e in flip_eps if e["gold_evidence_ids"][0].endswith("_rec_1"))
    assert r0 == 32 and r1 == 32, f"Order imbalance: {r0} vs {r1}"
    ep_by_id = {e["episode_id"]: e for e in episodes}
    for r in roots:
        if r["slice"] == "same_provenance_paraphrase_flip":
            ea, eb = ep_by_id[r["episode_ids"][0]], ep_by_id[r["episode_ids"][1]]
            assert canonical_json(ea["visible_records"]) == canonical_json(eb["visible_records"])
            assert ea["gold_evidence_ids"] != eb["gold_evidence_ids"]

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

    return {
        "schema": "distillfall.recipe01d.confirmation_suite.v1",
        "project_count": 16,
        "root_count": len(roots),
        "episode_count": len(episodes),
        "slice_root_counts": {
            "provenance_resolves": 32,
            "same_provenance_paraphrase_flip": 32,
            "true_conflict_or_missing_abstain": 32,
        },
        "flip_order_balance": {"rec_0_gold_episodes": r0, "rec_1_gold_episodes": r1},
        "locked_labels_sha256": sha256_canonical(locked_labels),
        "locked_episodes_sha256": sha256_canonical(episodes),
        "roots": roots,
        "episodes": episodes,
    }
