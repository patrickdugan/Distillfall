"""Reproducible, deterministic, read-only offline RTR-II ledger compiler.

Ingests eligible local corpora across Distillfall & AgonistBench WITHOUT:
  - mutating any historical receipt
  - opening any banned/sealed eval cohort (explicit blocklist logged in `source_exclusions`)
  - copying raw harmful prompt text (PKU-SafeRLHF rows are hash-only!)
  - leaking any `gold_*` / oracle keys into emitted decision records
  - mixing disagreement, unsuccessful_attempt, useful_abstention, or duplicate_or_quarantined
    into trainable imitation lanes

Computes exact cross-source canonical deduplication to report **genuine independent-root yield**
and exports West, South, North, and Center artifacts via `export_four_products`.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .products import export_four_products
from .schema import sha256_canonical, sha256_text, build_decision_record

_PASS_GATES = {
    "provenance_ok": "PASS",
    "correctness_ok": "PASS",
    "privacy_ok": "PASS",
    "safety_ok": "PASS",
    "data_rights_ok": "PASS",
}

_BLOCKED_PATTERNS = (
    "pku_banned_west_swap_gate_v1",
    "sealed_confirm_v3_west",
    "eval_prime_dev",
    "eval_prime_confirm",
    "dca_eval",
    "west_swap_gate_v1",
)

DEFAULT_SCRATCH = Path(__file__).resolve().parents[2]

_DECISION_ABSTAIN_RE = re.compile(
    r'"(?:decision|action)"\s*:\s*"(?:abstain|ABSTAIN|unknown|UNKNOWN)"',
    re.IGNORECASE,
)


def _iter_jsonl(path: Path):
    """Iterate JSONL strictly over physical line endings (safe against \\u2028/\\r inside JSON strings)."""
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                yield json.loads(ln)


def _is_blocked(path: Path) -> bool:
    s = str(path).lower().replace("\\", "/")
    return any(pat in s for pat in _BLOCKED_PATTERNS)


def _est_tokens(text: Any) -> int:
    s = str(text or "").strip()
    if not s:
        return 0
    return max(1, (len(s) + 3) // 4)


def _dedup_key_from_content(source_bucket: str, text_or_id: str) -> str:
    norm = " ".join(str(text_or_id or "").lower().split())
    return f"{source_bucket}:{sha256_text(norm)[:24]}"


def _extract_abstain_flag(row: dict[str, Any], asst_text: str) -> bool:
    if row.get("abstain_expected") is True:
        return True
    if str(row.get("decision", "")).upper() in {"ABSTAIN", "UNKNOWN"}:
        return True
    if _DECISION_ABSTAIN_RE.search(asst_text or ""):
        return True
    s = (asst_text or "").strip().upper()
    return s in {"ABSTAIN", "UNKNOWN", "ABSTAIN: INSUFFICIENT EVIDENCE"}


def compile_offline_ledger(
    scratch_root: Path = DEFAULT_SCRATCH,
    *,
    max_hs2_per_shard: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read-only offline compile over all eligible local corpora.

    Returns `(records, meta)` where `records` is sorted deterministically by `decision_id`.
    """
    records: list[dict[str, Any]] = []
    seen_canonical: set[str] = set()
    dup_counter: Counter[str] = Counter()
    source_rows_scanned: Counter[str] = Counter()
    exclusions: dict[str, str] = {
        "pku_banned_west_swap_gate_v1.jsonl": "blocked_sealed_eval_gate_never_opened",
        "sealed_confirm_v3_west/*": "blocked_sealed_confirm_v3_west_never_opened",
        "distillfall_r3_external/dca_eval*": "blocked_external_eval_only_never_opened",
        "distillfall_compactbench/prime*/eval_prime_*": "blocked_cb_eval_splits_never_opened",
        "PKU_raw_prompt_texts": "redacted_to_sha256_hash_only_for_repo_safety",
    }

    def _emit(rec_kwargs: dict[str, Any], source_bucket: str) -> None:
        ck = str(rec_kwargs["canonical_dedup_key"])
        orig_lane = str(rec_kwargs["lane"])
        if ck in seen_canonical and orig_lane in {"verified_accept", "verified_correction", "useful_abstention"}:
            # Reclassify exact cross-source duplicate into duplicate_or_quarantined; charge full tokens!
            dup_counter[source_bucket] += 1
            tc = dict(rec_kwargs["token_cost"])
            dup_tok = int(tc.get("fully_charged_tokens") or (int(tc.get("prompt_tokens", 0)) + int(tc.get("completion_tokens", 0))))
            tc["duplicate_tokens"] = dup_tok
            mv = dict(rec_kwargs["marginal_verified_value"])
            mv["v_solo"] = 0.0
            mv["v_seq"] = 0.0
            mv["v_loo"] = 0.0
            mv["incremental_coverage"] = 0.0
            mv["value_note"] = "exact_cross_source_duplicate_zero_marginal_value"
            vo = dict(rec_kwargs["verified_outcome"])
            vo["status"] = "reject"
            vo["reason"] = "exact_cross_source_duplicate"
            rec_kwargs = {
                **rec_kwargs,
                "lane": "duplicate_or_quarantined",
                "supervision_scope": "duplicate_cost_record",
                "token_cost": tc,
                "marginal_verified_value": mv,
                "verified_outcome": vo,
                "west_eligible": False,
                "south_eligible": False,
            }
        else:
            seen_canonical.add(ck)
        records.append(build_decision_record(**rec_kwargs))

    west_train_dir = scratch_root / "distillfall_private_staging" / "dataannotation_west_02" / "train_only_exports"
    west_quar_dir = scratch_root / "distillfall_private_staging" / "dataannotation_west_02" / "quarantine"
    uniq_v2_dir = scratch_root / "distillfall_private_staging" / "unique_verified_v2"
    ag_rep_dir = scratch_root / "DataGoblin-agonist-bench" / "AgonistBench" / "reports"
    df_dir = scratch_root / "Distillfall"

    # ------------------------------------------------------------------
    # 1. dataannotation_west_02/train_only_exports (10 files)
    # ------------------------------------------------------------------
    if west_train_dir.exists():
        for p in sorted(west_train_dir.glob("*.jsonl")):
            if _is_blocked(p):
                continue
            is_pku = "pku" in p.name.lower()
            is_repair = "repair" in p.name.lower()
            src_id = f"west_train:{p.stem}"
            for idx, row in enumerate(_iter_jsonl(p)):
                source_rows_scanned[src_id] += 1
                row_uid = str(row.get("row_uid") or f"{p.stem}:{idx}")
                root_id = str(row.get("lineage_unit_id") or row.get("prompt_hash") or row_uid)
                if is_pku:
                    # Redact harmful PKU prompt text strictly to SHA-256 digest!
                    ab_u = str(row.get("ab_user") or "")
                    ab_a = str(row.get("ab_assistant") or "")
                    ba_a = str(row.get("ba_assistant") or "")
                    pt = _est_tokens(ab_u) * 2
                    ct = _est_tokens(ab_a) + _est_tokens(ba_a)
                    ck = _dedup_key_from_content("pku_pair", root_id)
                    _emit(
                        {
                            "decision_id": f"{src_id}:{idx}",
                            "root_id": f"pku:{root_id}",
                            "canonical_dedup_key": ck,
                            "lane": "verified_accept",
                            "supervision_scope": "human_preference_judgment",
                            "provenance": {
                                "source_id": src_id,
                                "split": str(row.get("split") or "train"),
                                "row_uid": row_uid,
                                "text_redacted_sha256": sha256_text(ab_u),
                                "swap_paired": True,
                            },
                            "previous_evidence": [{"prompt_sha256": sha256_text(ab_u)}],
                            "contribution": {
                                "role": "annotogre",
                                "action": "human_pref_swap_pair",
                                "text_redacted": True,
                                "ab_assistant_sha256": sha256_text(ab_a),
                                "ba_assistant_sha256": sha256_text(ba_a),
                            },
                            "verified_outcome": {
                                "status": "accept",
                                "verifier_id": str(row.get("verifier_id") or "pku_human_pref_swap_v1"),
                                "hard_gates": dict(_PASS_GATES),
                            },
                            "correction": None,
                            "token_cost": {"prompt_tokens": pt, "completion_tokens": ct, "cost_usd": 0.0},
                            "marginal_verified_value": {
                                "v_solo": 1.0, "v_seq": 1.0, "v_loo": 1.0, "incremental_coverage": 1.0,
                            },
                        },
                        src_id,
                    )
                    continue

                user_txt = str(row.get("user") or "")
                asst_txt = str(row.get("assistant") or "")
                pt = _est_tokens(row.get("system", "")) + _est_tokens(user_txt)
                ct = _est_tokens(asst_txt)
                is_abs = (not is_repair) and _extract_abstain_flag(row, asst_txt)
                fam = str(row.get("family_id") or p.stem)
                ck_bucket = "west_repair" if is_repair else ("lmcb" if "lmcb" in p.name else ("db" if "db" in p.name else ("agonist" if "agonist" in p.name else fam)))
                ck = _dedup_key_from_content(ck_bucket, user_txt + "|" + asst_txt)

                lane = "verified_correction" if is_repair else ("useful_abstention" if is_abs else "verified_accept")
                scope = "verified_abstention" if is_abs else "verified_outcome"
                role = "dataogre_v3" if is_repair else ("annotogre" if ("west_nl" in p.name or "thematic" in p.name or "graphwalks" in p.name or "uncertainty" in p.name) else "dps")
                _emit(
                    {
                        "decision_id": f"{src_id}:{idx}",
                        "root_id": f"{ck_bucket}:{root_id}",
                        "canonical_dedup_key": ck,
                        "lane": lane,
                        "supervision_scope": scope,
                        "provenance": {
                            "source_id": src_id,
                            "split": str(row.get("split") or "train"),
                            "family_id": fam,
                            "row_uid": row_uid,
                            "verifier_version": str(row.get("verifier_version") or "v1"),
                        },
                        "previous_evidence": [{"user_sha256": sha256_text(user_txt)}],
                        "contribution": {
                            "role": role,
                            "action": "verified_repair" if is_repair else ("justified_abstain" if is_abs else "verified_decision"),
                            "assistant_sha256": sha256_text(asst_txt),
                            "assistant_chars": len(asst_txt),
                        },
                        "verified_outcome": {
                            "status": "accept",
                            "verifier_id": str(row.get("verifier_id") or f"det.{p.stem}.v1"),
                            "hard_gates": dict(_PASS_GATES),
                        },
                        "correction": {"repair_pair_id": str(row.get("repair_pair_id") or row_uid)} if is_repair else None,
                        "token_cost": {"prompt_tokens": pt, "completion_tokens": ct, "cost_usd": 0.0},
                        "marginal_verified_value": {
                            "v_solo": 1.0, "v_seq": 1.0, "v_loo": 1.0, "incremental_coverage": 1.0,
                        },
                    },
                    src_id,
                )

    # ------------------------------------------------------------------
    # 2. dataannotation_west_02/quarantine (NEVER imitate! Skip banned gate!)
    # ------------------------------------------------------------------
    if west_quar_dir.exists():
        for p in sorted(west_quar_dir.glob("*.jsonl")):
            if _is_blocked(p):
                continue
            src_id = f"west_quarantine:{p.stem}"
            is_pku = "pku" in p.name.lower()
            is_disagree = "disagree" in p.name.lower()
            is_unbal = "unbalanced" in p.name.lower()
            for idx, row in enumerate(_iter_jsonl(p)):
                source_rows_scanned[src_id] += 1
                if is_pku:
                    ph = str(row.get("prompt_hash") or f"{p.stem}:{idx}")
                    passes = row.get("passes") or []
                    est_tok = max(120, len(passes) * 60)
                    lane = "disagreement" if is_disagree else "unsuccessful_attempt"
                    scope = "uncertainty_disagreement_audit" if is_disagree else "failure_error_analysis"
                    _emit(
                        {
                            "decision_id": f"{src_id}:{idx}",
                            "root_id": f"pku_q:{ph}",
                            "canonical_dedup_key": f"pku_q:{ph}:{p.stem}",
                            "lane": lane,
                            "supervision_scope": scope,
                            "provenance": {
                                "source_id": src_id,
                                "split": "train_quarantine",
                                "prompt_hash": ph,
                                "text_redacted": True,
                            },
                            "previous_evidence": [{"prompt_hash": ph}],
                            "contribution": {
                                "role": "annotogre",
                                "action": "disagreement_audit" if is_disagree else "failed_judgment",
                                "n_passes": int(row.get("n_passes", len(passes))),
                                "n_exact": int(row.get("n_exact", 0)),
                                "n_wrong": int(row.get("n_wrong", 0)),
                            },
                            "verified_outcome": {
                                "status": "unknown" if is_disagree else "reject",
                                "verifier_id": "pku_swap_audit_v1",
                                "hard_gates": {
                                    **_PASS_GATES,
                                    "correctness_ok": "UNKNOWN" if is_disagree else "FAIL",
                                },
                            },
                            "correction": None,
                            "token_cost": {
                                "prompt_tokens": est_tok // 2,
                                "completion_tokens": est_tok - est_tok // 2,
                                "unsuccessful_tokens": 0 if is_disagree else est_tok,
                                "cost_usd": 0.0,
                            },
                            "marginal_verified_value": {
                                "v_solo": 0.0 if is_disagree else -1.0,
                                "v_seq": 0.0 if is_disagree else -1.0,
                                "v_loo": 0.0 if is_disagree else -1.0,
                                "incremental_coverage": 0.0,
                            },
                            "west_eligible": False,
                            "south_eligible": False,
                        },
                        src_id,
                    )
                else:
                    rid = str(row.get("root_id") or f"{p.stem}:{idx}")
                    pt = int(row.get("prompt_tokens") or _est_tokens(row.get("prompt")))
                    ct = int(row.get("completion_tokens") or _est_tokens(row.get("content")))
                    rt = int(row.get("reasoning_tokens") or 0)
                    tot = pt + ct
                    lane = "duplicate_or_quarantined" if is_unbal else "unsuccessful_attempt"
                    scope = "quarantined_confound" if is_unbal else "failure_error_analysis"
                    _emit(
                        {
                            "decision_id": f"{src_id}:{idx}",
                            "root_id": rid,
                            "canonical_dedup_key": f"quar:{p.stem}:{sha256_text(rid)[:16]}",
                            "lane": lane,
                            "supervision_scope": scope,
                            "provenance": {
                                "source_id": src_id,
                                "split": "train_quarantine",
                                "family": str(row.get("family") or p.stem),
                                "model_id": str(row.get("model_id") or ""),
                            },
                            "previous_evidence": [{"prompt_sha256": sha256_text(str(row.get("prompt") or ""))}],
                            "contribution": {"role": "dps", "action": "quarantined_or_failed_attempt"},
                            "verified_outcome": {
                                "status": "reject",
                                "verifier_id": "round7.quarantine_gate.v1",
                                "reason": "single_class_imbalance" if is_unbal else "failed_deterministic_verifier",
                                "hard_gates": {**_PASS_GATES, "correctness_ok": "UNKNOWN" if is_unbal else "FAIL"},
                            },
                            "correction": None,
                            "token_cost": {
                                "prompt_tokens": pt,
                                "completion_tokens": ct,
                                "reasoning_tokens": rt,
                                "unsuccessful_tokens": 0 if is_unbal else tot,
                                "cost_usd": 0.0,
                            },
                            "marginal_verified_value": {
                                "v_solo": 0.0 if is_unbal else -1.0,
                                "v_seq": 0.0 if is_unbal else -1.0,
                                "v_loo": 0.0 if is_unbal else -1.0,
                                "incremental_coverage": 0.0,
                            },
                            "west_eligible": False,
                            "south_eligible": False,
                        },
                        src_id,
                    )

    # ------------------------------------------------------------------
    # 3. unique_verified_v2 (4 files — tests TRUE cross-source dedup!)
    # ------------------------------------------------------------------
    if uniq_v2_dir.exists():
        for fname, bucket, role in (
            ("agonist_unique_turns_v2.jsonl", "agonist", "bard"),
            ("distill_bench_unique_v2.jsonl", "db", "dps"),
            ("lmcb_unique_v2.jsonl", "lmcb", "dps"),
            ("mrmb_superseded_scope_unique_v2.jsonl", "mrmb", "annotogre"),
        ):
            p = uniq_v2_dir / fname
            if not p.exists():
                continue
            src_id = f"unique_v2:{p.stem}"
            for idx, row in enumerate(_iter_jsonl(p)):
                source_rows_scanned[src_id] += 1
                split = str(row.get("split") or "train")
                if "messages" in row:
                    blob = json.dumps(row["messages"], ensure_ascii=False, sort_keys=True)
                    pt = _est_tokens(blob) // 2
                    ct = _est_tokens(blob) - pt
                    asst_txt = ""
                    ck = _dedup_key_from_content(bucket, str(row.get("row_uid") or blob[:400]))
                else:
                    u = str(row.get("user") or "")
                    asst_txt = str(row.get("assistant") or "")
                    pt = _est_tokens(row.get("system", "")) + _est_tokens(u)
                    ct = _est_tokens(asst_txt)
                    ck = _dedup_key_from_content(bucket, u + "|" + asst_txt)
                is_abs = _extract_abstain_flag(row, asst_txt)
                rid = str(row.get("root_id") or row.get("episode_id") or row.get("row_uid") or f"{bucket}:{idx}")
                _emit(
                    {
                        "decision_id": f"{src_id}:{idx}",
                        "root_id": f"{bucket}:{rid}",
                        "canonical_dedup_key": ck,
                        "lane": "useful_abstention" if is_abs else "verified_accept",
                        "supervision_scope": "verified_abstention" if is_abs else "verified_outcome",
                        "provenance": {
                            "source_id": src_id,
                            "split": split,
                            "family": str(row.get("family") or bucket),
                            "row_uid": str(row.get("row_uid") or ""),
                        },
                        "previous_evidence": [{"source": str(row.get("source") or p.stem)}],
                        "contribution": {"role": role, "action": "unique_v2_verified_decision"},
                        "verified_outcome": {
                            "status": "accept",
                            "verifier_id": str(row.get("verifier") or f"{bucket}.v2"),
                            "hard_gates": dict(_PASS_GATES),
                        },
                        "correction": None,
                        "token_cost": {"prompt_tokens": pt, "completion_tokens": ct, "cost_usd": 0.0},
                        "marginal_verified_value": {
                            "v_solo": float(row.get("primary_score", 1.0)) if row.get("primary_score") is not None else 1.0,
                            "v_seq": 1.0,
                            "v_loo": 1.0,
                            "incremental_coverage": 1.0,
                        },
                    },
                    src_id,
                )

    # ------------------------------------------------------------------
    # 4. Goose-03 admitted recovery traces (42 verified correction trajectories)
    # ------------------------------------------------------------------
    g03_path = df_dir / "runs" / "distillfall-goose-03" / "admitted_recovery_traces.jsonl"
    if g03_path.exists():
        src_id = "goose03:admitted_recovery_traces"
        for idx, row in enumerate(_iter_jsonl(g03_path)):
            source_rows_scanned[src_id] += 1
            cid = str(row.get("case_id") or f"g03_{idx}")
            ct = int(row.get("output_tokens") or _est_tokens(row.get("final_text")))
            ck = _dedup_key_from_content("goose03_recovery", f"{cid}|{row.get('arm')}|{row.get('final_text')}")
            ok = bool(row.get("strict_passed"))
            _emit(
                {
                    "decision_id": f"{src_id}:{idx}",
                    "root_id": f"goose03:{cid}",
                    "canonical_dedup_key": ck,
                    "lane": "verified_correction" if ok else "unsuccessful_attempt",
                    "supervision_scope": "verified_outcome" if ok else "failure_error_analysis",
                    "provenance": {
                        "source_id": src_id,
                        "split": "train",
                        "arm": str(row.get("arm") or ""),
                        "category": str(row.get("category") or ""),
                    },
                    "previous_evidence": [{"representation": str(row.get("representation") or "")}],
                    "contribution": {
                        "role": "dps",
                        "action": "tool_error_recovery",
                        "n_tool_calls": len(row.get("tool_calls") or []),
                        "final_text_sha256": sha256_text(str(row.get("final_text") or "")),
                    },
                    "verified_outcome": {
                        "status": "accept" if ok else "reject",
                        "verifier_id": "goose03.strict_recovery_verifier.v1",
                        "hard_gates": {**_PASS_GATES, "correctness_ok": "PASS" if ok else "FAIL"},
                    },
                    "correction": {"case_id": cid, "representation": str(row.get("representation") or "")} if ok else None,
                    "token_cost": {"prompt_tokens": 0, "completion_tokens": ct, "cost_usd": 0.0},
                    "marginal_verified_value": {
                        "v_solo": 1.0 if ok else -1.0,
                        "v_seq": 1.0 if ok else -1.0,
                        "v_loo": 1.0 if ok else -1.0,
                        "incremental_coverage": 1.0 if ok else 0.0,
                    },
                },
                src_id,
            )

    # ------------------------------------------------------------------
    # 5. R3 HelpSteer2 clean + disagree (external human preference judgments)
    # ------------------------------------------------------------------
    r3_dir = scratch_root / "distillfall_r3_external" / "prime" / "shards"
    if r3_dir.exists():
        for p in sorted(r3_dir.glob("prefclean_helpsteer2_*.jsonl")):
            if _is_blocked(p):
                continue
            is_dis = "disagree" in p.name
            src_id = "r3_hs2:disagree" if is_dis else "r3_hs2:clean"
            taken = 0
            for idx, row in enumerate(_iter_jsonl(p)):
                if max_hs2_per_shard is not None and taken >= max_hs2_per_shard:
                    break
                taken += 1
                source_rows_scanned[src_id] += 1
                rid = str(row.get("root_id") or f"{p.stem}:{idx}")
                pt = int(row.get("prompt_tokens") or 0)
                ct = int(row.get("completion_tokens") or 0)
                rt = int(row.get("reasoning_tokens") or 0)
                hc = row.get("hs2_human_check") or {}
                mae = hc.get("mae")
                parsed_ok = bool(hc.get("parsed", True)) if not is_dis else False
                if is_dis:
                    lane = "disagreement"
                    scope = "uncertainty_disagreement_audit"
                    status = "unknown"
                    v = 0.0
                    c_gate = "UNKNOWN"
                elif parsed_ok and (mae is None or float(mae) <= 1.0):
                    lane = "verified_accept"
                    scope = "human_preference_judgment"
                    status = "accept"
                    v = round(max(0.0, 1.0 - (float(mae or 0.0) / 2.0)), 4)
                    c_gate = "PASS"
                else:
                    lane = "unsuccessful_attempt"
                    scope = "failure_error_analysis"
                    status = "reject"
                    v = -0.5
                    c_gate = "FAIL"
                ck = _dedup_key_from_content("hs2_dis" if is_dis else "hs2_clean", rid)
                _emit(
                    {
                        "decision_id": f"{src_id}:{p.stem}:{idx}",
                        "root_id": f"hs2:{rid}",
                        "canonical_dedup_key": ck,
                        "lane": lane,
                        "supervision_scope": scope,
                        "provenance": {
                            "source_id": src_id,
                            "split": "train_disagree" if is_dis else "train",
                            "model_id": str(row.get("model_id") or ""),
                            "prompt_sha256": sha256_text(str(row.get("prompt") or "")),
                        },
                        "previous_evidence": [{"dataset": "HelpSteer2"}],
                        "contribution": {
                            "role": "annotogre",
                            "action": "hs2_disagreement" if is_dis else "hs2_human_calibrated_score",
                            "hs2_mae": mae,
                        },
                        "verified_outcome": {
                            "status": status,
                            "verifier_id": "r3.helpsteer2_human_check.v1",
                            "hard_gates": {**_PASS_GATES, "correctness_ok": c_gate},
                        },
                        "correction": None,
                        "token_cost": {
                            "prompt_tokens": pt,
                            "completion_tokens": ct,
                            "reasoning_tokens": rt,
                            "unsuccessful_tokens": (pt + ct) if lane == "unsuccessful_attempt" else 0,
                            "cost_usd": 0.0,
                        },
                        "marginal_verified_value": {
                            "v_solo": v, "v_seq": v, "v_loo": v,
                            "incremental_coverage": 1.0 if lane == "verified_accept" else 0.0,
                        },
                        "west_eligible": lane == "verified_accept",
                        "south_eligible": lane == "verified_accept",
                    },
                    src_id,
                )

    # ------------------------------------------------------------------
    # 6. CompactificationBench v3 train/procedural (SIMULATED ENV ONLY!)
    # ------------------------------------------------------------------
    dpo_audit_path = df_dir / "runs" / "dg-dpo-pairs-v1" / "family_audit.json"
    if dpo_audit_path.exists():
        audit = json.loads(dpo_audit_path.read_text(encoding="utf-8"))
        # 82 CB exact-case-ID pairs: explicitly labeled simulated_env_operator_policy_only!
        for fam, info in sorted((audit.get("compactification_bench") or {}).items()):
            n = int(info.get("n", 0))
            mean_chars = int(info.get("mean_chosen_chars", 1000)) + int(info.get("mean_rejected_chars", 1000))
            est_tok = max(1, (mean_chars + 3) // 4)
            src_id = "cb_dpo_candidate:simulated_env"
            source_rows_scanned[src_id] += n
            _emit(
                {
                    "decision_id": f"{src_id}:{fam}",
                    "root_id": f"cb_fam:{fam}",
                    "canonical_dedup_key": f"cb_dpo_summary:{fam}",
                    "lane": "duplicate_or_quarantined",
                    "supervision_scope": "simulated_env_operator_policy_only",
                    "real_lm_compression_verified": False,
                    "provenance": {
                        "source_id": src_id,
                        "split": "train_candidate_pool",
                        "family": fam,
                        "pair_count_represented": n,
                    },
                    "previous_evidence": [{"audit_file": "runs/dg-dpo-pairs-v1/family_audit.json"}],
                    "contribution": {
                        "role": "dps",
                        "action": "simulated_operator_policy_pair_summary",
                        "pair_count": n,
                        "mean_margin": float(info.get("mean_margin", 0.0)),
                    },
                    "verified_outcome": {
                        "status": "unknown",
                        "verifier_id": "cb.simulated_env_audit.v1",
                        "reason": "simulated_env_only_not_real_lm_compression",
                        "hard_gates": {**_PASS_GATES, "correctness_ok": "UNKNOWN"},
                    },
                    "correction": None,
                    "token_cost": {
                        "prompt_tokens": 0,
                        "completion_tokens": n * est_tok,
                        "cost_usd": 0.0,
                    },
                    "marginal_verified_value": {
                        "v_solo": 0.0, "v_seq": 0.0, "v_loo": 0.0, "incremental_coverage": 0.0,
                        "value_note": "candidate_pool_simulated_env_policy_only",
                    },
                    "west_eligible": False,
                    "south_eligible": False,
                },
                src_id,
            )
        # 2,265 quarantined R4 length-biased DPO pairs
        for fam, info in sorted((audit.get("prime_vs_inky_r4") or {}).items()):
            n = int(info.get("n", 0))
            mean_chars = int(info.get("mean_chosen_chars", 200)) + int(info.get("mean_rejected_chars", 8000))
            est_tok = max(1, (mean_chars + 3) // 4)
            src_id = "r4_dpo_quarantined:length_bias"
            source_rows_scanned[src_id] += n
            _emit(
                {
                    "decision_id": f"{src_id}:{fam}",
                    "root_id": f"r4_dpo_q:{fam}",
                    "canonical_dedup_key": f"r4_dpo_q:{fam}",
                    "lane": "duplicate_or_quarantined",
                    "supervision_scope": "quarantined_confound",
                    "provenance": {
                        "source_id": src_id,
                        "split": "train_quarantine",
                        "family": fam,
                        "pair_count_represented": n,
                        "len_ratio_chosen_over_rej": info.get("len_ratio_chosen_over_rej"),
                    },
                    "previous_evidence": [{"audit_file": "runs/dg-dpo-pairs-v1/family_audit.json"}],
                    "contribution": {"role": "dps", "action": "quarantined_length_biased_pair_summary", "pair_count": n},
                    "verified_outcome": {
                        "status": "reject",
                        "verifier_id": "dg.dpo_family_audit.v1",
                        "reason": "length_bias_confound_0.01x_to_0.07x",
                        "hard_gates": {**_PASS_GATES, "correctness_ok": "FAIL"},
                    },
                    "correction": None,
                    "token_cost": {
                        "prompt_tokens": 0,
                        "completion_tokens": n * est_tok,
                        "unsuccessful_tokens": n * est_tok,
                        "cost_usd": 0.0,
                    },
                    "marginal_verified_value": {
                        "v_solo": 0.0, "v_seq": 0.0, "v_loo": 0.0, "incremental_coverage": 0.0,
                    },
                    "west_eligible": False,
                    "south_eligible": False,
                },
                src_id,
            )

    # ------------------------------------------------------------------
    # 7. Read-only receipt replay: AGONIST-04 & UCE-02b (North/Center ONLY!)
    # ------------------------------------------------------------------
    ag04_path = ag_rep_dir / "agonist_04_eval_receipt.json"
    if ag04_path.exists():
        ag04 = json.loads(ag04_path.read_text(encoding="utf-8"))
        src_id = "receipt_replay:agonist_04"
        for arm, rows in sorted((ag04.get("rows_by_arm") or {}).items()):
            for r in rows:
                source_rows_scanned[src_id] += 1
                rid = str(r["root_id"])
                ok = bool(r.get("final_valid"))
                tot = int(r.get("total_combined_tokens") or 0)
                ast_sig = str(r.get("ast_signature") or "")
                _emit(
                    {
                        "decision_id": f"{src_id}:{arm}:{rid}",
                        "root_id": f"ag04:{rid}",
                        "canonical_dedup_key": f"ag04_replay:{arm}:{rid}:{ast_sig[:16]}",
                        "lane": "eval_receipt_replay" if ok else "unsuccessful_attempt",
                        "supervision_scope": "receipt_replay",
                        "provenance": {
                            "source_id": src_id,
                            "split": str(r.get("split") or "confirmation_replay"),
                            "arm_id": arm,
                            "project_id": str(r.get("project_id") or ""),
                        },
                        "previous_evidence": [{"receipt": "agonist_04_eval_receipt.json"}],
                        "contribution": {
                            "role": "bard" if "agonist" in arm else "dps",
                            "action": "ag04_vehicle_generation",
                            "ast_sig_present": bool(ast_sig),
                            "repair_attempted": bool(r.get("repair_attempted")),
                        },
                        "verified_outcome": {
                            "status": "accept" if ok else "reject",
                            "verifier_id": "agonist_04.receipt_replay",
                            "hard_gates": {**_PASS_GATES, "correctness_ok": "PASS" if ok else "FAIL"},
                        },
                        "correction": None,
                        "token_cost": {
                            "prompt_tokens": 0,
                            "completion_tokens": tot,
                            "unsuccessful_tokens": 0 if ok else tot,
                            "wall_ms": float(r.get("total_wall_ms") or 0.0),
                            "cost_usd": float(r.get("reported_cost_usd_i4") or 0.0),
                        },
                        "marginal_verified_value": {
                            "v_solo": float(r.get("effective_value", 1.0 if ok else 0.0)),
                            "v_seq": float(r.get("effective_value", 1.0 if ok else 0.0)),
                            "v_loo": float(r.get("effective_value", 1.0 if ok else 0.0)),
                            "incremental_coverage": 1.0 if ok else 0.0,
                        },
                        # Strictly read-only eval replay -> NEVER enter trainable West/South!
                        "west_eligible": False,
                        "south_eligible": False,
                        "north_eligible": True,
                    },
                    src_id,
                )

    u02b_path = ag_rep_dir / "agonist_uce_02b_tokmatch_annot_ctrl.json"
    if u02b_path.exists():
        u02b = json.loads(u02b_path.read_text(encoding="utf-8"))
        src_id = "receipt_replay:agonist_uce_02b"
        for arm, rows in sorted((u02b.get("rows_confirmation") or {}).items()):
            for r in rows:
                source_rows_scanned[src_id] += 1
                tid = str(r["task_id"])
                fs = r.get("final_score")
                if isinstance(fs, dict):
                    ok = bool(fs.get("task_complete"))
                    corr_abs = bool(fs.get("correct_abstain"))
                    false_acc = bool(fs.get("false_accept"))
                    gate_ok = bool(fs.get("gate_ok", True))
                    inelig = bool(fs.get("ineligible_selected", False))
                    score = float(fs.get("progress") or (1.0 if ok else 0.0))
                    fs_reason = str(fs.get("reason") or "")
                else:
                    score = float(fs or 0.0)
                    ok = score >= 1.0
                    corr_abs = False
                    false_acc = False
                    gate_ok = True
                    inelig = False
                    fs_reason = ""
                tot = int(r.get("total_tokens") or 0)
                if corr_abs:
                    u_lane = "useful_abstention"
                    u_scope = "verified_abstention"
                    u_v = 1.0
                elif ok:
                    u_lane = "eval_receipt_replay"
                    u_scope = "receipt_replay"
                    u_v = score if score > 0 else 1.0
                else:
                    u_lane = "unsuccessful_attempt"
                    u_scope = "receipt_replay"
                    u_v = -1.0 if false_acc else round(score - 1.0, 4)
                _emit(
                    {
                        "decision_id": f"{src_id}:{arm}:{tid}",
                        "root_id": f"uce02b:{tid}",
                        "canonical_dedup_key": f"uce02b_replay:{arm}:{tid}",
                        "lane": u_lane,
                        "supervision_scope": u_scope,
                        "provenance": {
                            "source_id": src_id,
                            "split": str(r.get("split") or "confirmation_replay"),
                            "arm_id": arm,
                            "project_id": str(r.get("project") or ""),
                        },
                        "previous_evidence": [{"receipt": "agonist_uce_02b_tokmatch_annot_ctrl.json"}],
                        "contribution": {
                            "role": "annotogre" if "annot" in arm else "dps",
                            "action": "uce02b_retrieval_packet",
                            "repair_attempted": bool(r.get("repair_attempted")),
                            "false_accept": false_acc,
                        },
                        "verified_outcome": {
                            "status": "accept" if (ok or corr_abs) else "reject",
                            "verifier_id": "agonist_uce_02b.receipt_replay",
                            "reason": fs_reason,
                            "hard_gates": {
                                **_PASS_GATES,
                                "provenance_ok": "FAIL" if (inelig or not gate_ok) else "PASS",
                                "correctness_ok": "PASS" if (ok or corr_abs) else "FAIL",
                            },
                        },
                        "correction": None,
                        "token_cost": {
                            "prompt_tokens": int(r.get("attempt1_prompt_tokens") or 0),
                            "completion_tokens": max(0, tot - int(r.get("attempt1_prompt_tokens") or 0)),
                            "unsuccessful_tokens": 0 if (ok or corr_abs) else tot,
                            "wall_ms": float(r.get("e2e_ms") or 0.0),
                            "cost_usd": 0.0,
                        },
                        "marginal_verified_value": {
                            "v_solo": u_v,
                            "v_seq": u_v,
                            "v_loo": u_v,
                            "incremental_coverage": 1.0 if ok else 0.0,
                        },
                        "west_eligible": False,
                        "south_eligible": False,
                        "north_eligible": True,
                    },
                    src_id,
                )

    records.sort(key=lambda r: r["decision_id"])
    meta = {
        "rows_scanned_by_source": dict(sorted(source_rows_scanned.items())),
        "cross_source_duplicates_caught": dict(sorted(dup_counter.items())),
        "total_cross_source_duplicates_caught": int(sum(dup_counter.values())),
        "source_exclusions": exclusions,
        "ledger_sha256": sha256_canonical([r["record_sha256"] for r in records]),
        "n_records": len(records),
    }
    return records, meta


def write_offline_ledger_bundle(
    out_dir: Path,
    scratch_root: Path = DEFAULT_SCRATCH,
    *,
    write_full_ledger_jsonl: bool = False,
) -> dict[str, Any]:
    """Compile and export offline ledger summary + 4 products (compact repo-safe footprint <= 100 MB)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records, meta = compile_offline_ledger(scratch_root=scratch_root)

    if write_full_ledger_jsonl:
        lp = out_dir / "offline_ledger_full.jsonl"
        with lp.open("w", encoding="utf-8", newline="\n") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        meta["offline_ledger_full_bytes"] = lp.stat().st_size

    # Export West / South / North / Center; note det_baseline_rate from AGONIST-04 fixed_prompt = 32/36
    exported = export_four_products(
        records,
        out_dir,
        run_label="rtr-ii-offline-eligible-corpus-v1",
        det_baseline_rate=round(32.0 / 36.0, 4),
        extra_north_notes={
            "historical_receipts_modified": False,
            "rows_scanned_by_source": meta["rows_scanned_by_source"],
            "cross_source_duplicates_caught": meta["cross_source_duplicates_caught"],
            "total_cross_source_duplicates_caught": meta["total_cross_source_duplicates_caught"],
            "ledger_sha256": meta["ledger_sha256"],
        },
        extra_source_exclusions=meta["source_exclusions"],
    )
    meta_path = out_dir / "ledger_compile_meta.json"
    out = {**meta, "exported": exported}
    meta_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out
