"""CPU-only, bounded-memory corpus loader & fail-closed admission gate for DF-OMEGA-01.

Loads ONLY verified, train-only rows from:
  1. Verified exports derived from the pinned RTR-II ledger (`ledger_sha256=e6963615...`):
     - `unique_verified_v2`: `agonist_unique_turns_v2`, `distill_bench_unique_v2`,
       `lmcb_unique_v2`, `mrmb_superseded_scope_unique_v2`
     - `dataannotation_west_02/train_only_exports`: `r4_uncertainty`, `r5_lmcb_exact_solvable`,
       `r5_lmcb_exact_abstain` (kept in separate `west_abstention_cal` stratum!),
       `r6_graphwalks`, `r6_thematic`, `r7_agonist_benign`, `r7_db_ev_cited`,
       `west_nl_train_only`, `west_verified_repair_pairs`
  2. Existing verified terminal & annotation practice traces:
     - `i4` verified terminal union (`harvest_v4` + `harvest` v3/v2/v1, deduplicated on root_id)
     - `g05_verified_text_toolshim`, `train_concise_nano_rlm_verified`, `inky_nano_rlm_sft_verified`
     - `compactrsi_west_bt/bt_train.jsonl` (swapped A/B balanced pairs)
  3. Cleared replay anchors (`old_replay_cleared_cooldown`, `old_replay_curation_verified`,
     `old_replay_goose_verified`), strictly excluding `cooldown_disjoint_200` and `arm_b_replay`.

Fail-closed rejections logged in `exclusion_audit`:
  - ALL `HOLD` / `EVAL_ONLY` datasets (`r3_hs2:clean`, `r3_hs2:disagree`, `cb_dpo_candidate`,
    `r4_dpo_quarantined`, `receipt_replay:*`, `west_quarantine:*`, `r8:uncertain`,
    `r8:both_wrong`, `dg-dpo-pairs-v1`, `goose-dataogre-03/confirm240_*`).
  - `r6_pku_swapped_train_only` excluded cleanly for Worker 2 `contains_pku=false` hygiene.
  - ALL eval/dev/confirm/sealed blocklists (`nl_custody_gate_v1`, `hs2_val_*`, `bt_calib_*`,
    `rb_stage1_dev_80`, `cooldown_disjoint_200`, `terminal-bench-2`).
  - Zero network calls, zero teacher API calls, zero GPU/CUDA imports.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from array import array
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .omega_cert import codec_bit_length, recode_payload
from .primitives import (
    PrimitiveSignature,
    assign_primitive_signature,
    canonical_root_id,
    verify_primitive_signature,
)
from .selector import OmegaCandidate

PINNED_RTR_II_LEDGER_SHA256 = "e6963615df33f2f9b21c666fc434750e5173f5678b85f8a9938ff754d1425cc4"

# Explicit HOLD / EVAL_ONLY registry mirroring Control Tower data_inventory.json
REJECTED_HOLD_EVAL_SOURCES: tuple[tuple[str, str], ...] = (
    ("rtr2:r3_hs2:clean", "HOLD_88_3pct_unparsed_neg_v1k"),
    ("rtr2:r3_hs2:disagree", "HOLD_uncertainty_disagreement_audit"),
    ("rtr2:cb_dpo_candidate:simulated_env", "HOLD_simulated_env_operator_policy_only"),
    ("rtr2:r4_dpo_quarantined:length_bias", "HOLD_length_bias_confound_0_01x_0_07x"),
    ("rtr2:west_quarantine:pku_disagreements_34", "HOLD_disagreement_audit"),
    ("rtr2:west_quarantine:pku_unanimous_wrong", "HOLD_unanimous_wrong_error_analysis"),
    ("rtr2:west_quarantine:r7_agonist_failed", "HOLD_failed_attempt_error_analysis"),
    ("rtr2:west_quarantine:r7_db_failed", "HOLD_failed_attempt_error_analysis"),
    ("rtr2:west_quarantine:r7_db_unbalanced_single_class", "HOLD_single_class_confound"),
    ("r8:uncertain-and-disagreement", "HOLD_r8_uncertain_majority_trap"),
    ("r8:both-wrong-majority-trap", "HOLD_r8_both_wrong_57_89pct"),
    ("hold:dg-dpo-pairs-v1", "HOLD_quarantined_dpo_candidate_pool"),
    ("rtr2:receipt_replay:agonist_04", "EVAL_ONLY_confirmation_replay"),
    ("rtr2:receipt_replay:agonist_uce_02b", "EVAL_ONLY_confirmation_replay"),
    ("eval:distillfall-goose-03", "EVAL_ONLY_3arm_eval_receipt"),
    ("goose-dataogre-03:confirm240_episodes", "EVAL_ONLY_sealed_confirm240"),
    ("w02:r6_pku_swapped_train_only", "EXCLUDED_worker2_contains_pku_false_privacy_hygiene"),
)

PAIRWISE_SYS = (
    "Compare Response A and Response B for the user question. "
    'Output ONLY ONE compact JSON object: {"choice":"A|B|TIE","reason":"<concise_grounded_reason>"}.'
)

_SEALED_TAG_RE = re.compile(
    r"(?:^|[^a-z0-9])(dev|eval|confirm|confirmation|test_reserved|sealed|banned|holdout|swap_gate|tb2_)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (s or "").lower())).strip()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


@dataclass
class TokenizedPayload:
    """Compact payload retained on CPU for pack export (Worker 1 & Worker 2)."""

    item_id: str
    root_id: str
    class_id: str
    stratum: str
    source_id: str
    rtr_lane: str
    license_tag: str
    is_replay: bool
    primitive_tuple: tuple[str, ...]
    input_ids: array[int]
    loss_mask: bytes
    n_sup: int
    n_prompt: int
    bit_length_pf: int
    system_text: str
    user_text: str
    assistant_text: str
    gold_answer_hint: str = ""
    gold_ev_hint: str = ""
    decision_tag: str = ""


def _encode_chat_messages(
    tok: Any,
    messages: list[dict[str, Any]],
    *,
    masked_asst_indices: set[int],
    max_seq_len: int,
) -> tuple[list[int], list[int], str, str, str, int] | None:
    ids: list[int] = []
    mask: list[int] = []
    asst_idx = 0
    sys_parts: list[str] = []
    usr_parts: list[str] = []
    asst_parts: list[str] = []
    n_prompt_tok = 0
    for m in messages:
        role = str(m.get("role") or "user")
        content = str(m.get("content") or "")
        hdr = tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        body = tok.encode(content, add_special_tokens=False)
        end = tok.encode("<|im_end|>\n", add_special_tokens=False)
        if role == "assistant":
            active = asst_idx not in masked_asst_indices
            asst_idx += 1
            if active:
                asst_parts.append(content)
            ids.extend(hdr + body + end)
            mask.extend(([0] * len(hdr) + [1] * len(body) + [1] * len(end)) if active else ([0] * (len(hdr) + len(body) + len(end))))
            if not active:
                n_prompt_tok += len(hdr) + len(body) + len(end)
        else:
            if role == "system":
                sys_parts.append(content)
            else:
                usr_parts.append(content)
            ids.extend(hdr + body + end)
            mask.extend([0] * (len(hdr) + len(body) + len(end)))
            n_prompt_tok += len(hdr) + len(body) + len(end)
    if len(ids) > max_seq_len or sum(mask) == 0:
        return None
    return ids, mask, "\n".join(sys_parts), "\n".join(usr_parts), "\n".join(asst_parts), n_prompt_tok


def _encode_qa(tok: Any, sys_p: str, usr_p: str, asst_p: str, max_seq_len: int) -> tuple[list[int], list[int], int] | None:
    prefix = (f"<|im_start|>system\n{sys_p}<|im_end|>\n" if sys_p.strip() else "") + f"<|im_start|>user\n{usr_p}<|im_end|>\n<|im_start|>assistant\n"
    target = f"{asst_p.strip()}<|im_end|>\n"
    p_ids = tok.encode(prefix, add_special_tokens=False)
    t_ids = tok.encode(target, add_special_tokens=False)
    if not p_ids or not t_ids or len(p_ids) + len(t_ids) > max_seq_len:
        return None
    return p_ids + t_ids, [0] * len(p_ids) + [1] * len(t_ids), len(p_ids)


def _load_eval_blocklists(scratch_root: Path) -> dict[str, set[str]]:
    blocked_ids: set[str] = set()
    blocked_prompts: set[str] = set()
    # 1. NL custody gate v1 (80 rows)
    nl_gate = scratch_root / "distillfall_private_staging" / "mam01_west_gate_v1" / "nl_custody_gate_v1.jsonl"
    if nl_gate.is_file():
        for r in _load_jsonl(nl_gate):
            if r.get("id"):
                blocked_ids.add(str(r["id"]))
            if r.get("lineage_unit_id"):
                blocked_ids.add(str(r["lineage_unit_id"]))
            if r.get("user"):
                blocked_prompts.add(_norm_text(str(r["user"]))[:220])
    # 2. West BT eval/calib/reward_bench splits
    west_bt = scratch_root / "compactrsi_west_bt"
    for fn in ("hs2_val_clear_106.jsonl", "hs2_val_ties_90.jsonl", "hs2_val_clear_64.jsonl", "hs2_val_ties_64.jsonl", "bt_calib_clear.jsonl", "bt_calib_ties.jsonl", "rb_stage1_dev_80.jsonl"):
        p = west_bt / fn
        if p.is_file():
            for r in _load_jsonl(p):
                if r.get("root_id"):
                    blocked_ids.add(str(r["root_id"]))
                if r.get("question"):
                    blocked_prompts.add(_norm_text(str(r["question"]))[:220])
    rb_full = scratch_root / "prime-pairwise-judge" / "eval_sets" / "reward_bench_benign_chat_full.jsonl"
    if rb_full.is_file():
        for r in _load_jsonl(rb_full):
            if r.get("prompt"):
                blocked_prompts.add(_norm_text(str(r["prompt"]))[:220])
    # 3. arm_b replay IDs (cooldown_disjoint_200 is computed inline during single-pass cooldown scan!)
    arm_b_replay_ids: set[str] = set()
    arm_b = scratch_root / "compactrsi_comp_arm_b" / "comp_arm_b_4m23_train.jsonl"
    if arm_b.is_file():
        with arm_b.open("r", encoding="utf-8") as f:
            for ln in f:
                if '"lane": "replay"' in ln or '"lane":"replay"' in ln:
                    r = json.loads(ln)
                    if r.get("lane") == "replay":
                        arm_b_replay_ids.add(str(r["root_id"]))
    return {
        "blocked_ids": blocked_ids,
        "blocked_prompts": blocked_prompts,
        "cooldown_disjoint_200": set(),
        "arm_b_replay_ids": arm_b_replay_ids,
    }


def _check_sealed_split(split_val: str, root_id: str) -> bool:
    if split_val and _SEALED_TAG_RE.search(split_val):
        return True
    return bool(root_id and ("tb2_" in root_id.lower() or "confirm240" in root_id.lower()))


def load_verified_pool(
    scratch_root: Path,
    *,
    tokenizer_dir: Path,
    max_task_seq_len: int = 4096,
    max_replay_seq_len: int = 2048,
    replay_target_pool_sup_tokens: int = 1_100_000,
    seed: int = 20261228,
    verify_all_signatures: bool = True,
) -> tuple[list[OmegaCandidate], dict[str, TokenizedPayload], dict[str, Any]]:
    """Build bounded-memory CPU-only verified train-only pool + exclusion audit."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    blocks = _load_eval_blocklists(scratch_root)
    blocked_ids = blocks["blocked_ids"]
    blocked_prompts = blocks["blocked_prompts"]
    cd_200 = blocks["cooldown_disjoint_200"]
    arm_b_ids = blocks["arm_b_replay_ids"]

    candidates: list[OmegaCandidate] = []
    payloads: dict[str, TokenizedPayload] = {}
    rej = Counter()
    source_rows = Counter()
    source_sup = Counter()
    seen_item_ids: set[str] = set()
    sig_verified = 0

    def _admit(
        *,
        item_id: str,
        raw_root: str,
        stratum: str,
        source_id: str,
        rtr_lane: str,
        license_tag: str,
        is_replay: bool,
        split: str,
        family_hint: str,
        sys_txt: str,
        usr_txt: str,
        asst_txt: str,
        input_ids: list[int],
        loss_mask: list[int],
        n_prompt_tok: int,
        n_tool_calls: int = 0,
        recovered: bool = False,
        compacted: bool = False,
        abstain_expected: bool = False,
        swap_orient: str = "",
        base_value: float = 1.0,
        gold_answer_hint: str = "",
        gold_ev_hint: str = "",
        decision_tag: str = "",
    ) -> bool:
        nonlocal sig_verified
        if item_id in seen_item_ids:
            rej["duplicate_item_id"] += 1
            return False
        rid = canonical_root_id(raw_root, source_id)
        if _check_sealed_split(split, rid):
            rej["sealed_split_blocked"] += 1
            return False
        if rid in blocked_ids or raw_root in blocked_ids:
            rej["eval_blocklist_id"] += 1
            return False
        if not is_replay and usr_txt and _norm_text(usr_txt)[:220] in blocked_prompts:
            rej["eval_blocklist_prompt"] += 1
            return False
        n_sup = int(sum(loss_mask))
        if n_sup <= 0:
            rej["empty_sup_tokens"] += 1
            return False

        # Observable record dictionary (strictly ZERO gold/oracle fields)
        obs = {
            "stratum": stratum,
            "source_id": source_id,
            "is_replay": is_replay,
            "family_hint": family_hint,
            "observable_prompt": usr_txt[:1500],
            "observable_assistant": asst_txt[:1500],
            "n_prompt_chars": len(usr_txt),
            "n_sup": n_sup,
            "n_tool_calls": n_tool_calls,
            "recovered": recovered,
            "compacted": compacted,
            "abstain_expected": abstain_expected,
            "swap_orient": swap_orient,
        }
        sig: PrimitiveSignature = assign_primitive_signature(obs)
        if verify_all_signatures:
            if not verify_primitive_signature(obs, sig):
                raise AssertionError(f"Primitive signature verification failed for {item_id}")
            sig_verified += 1

        # Exact prefix-free framed codeword length in bits (zlib_6 fast base encoder; cert verifies zlib_9/bz2_9/lzma_6)
        pf_obj = {
            "cls": sig.class_id,
            "d": sig.domain_primitive,
            "p": list(sig.primitive_tuple),
            "u": usr_txt[:600],
            "a": asst_txt[:600],
        }
        bit_len = codec_bit_length(recode_payload(pf_obj, "canon_json"), "zlib_9")

        snippet = (usr_txt[:220] + " " + asst_txt[:220]).strip()
        seen_item_ids.add(item_id)
        candidates.append(
            OmegaCandidate(
                item_id=item_id,
                root_id=rid,
                class_id=sig.class_id,
                coarse_primitive=sig.coarse_primitive,
                rewrite_sig=sig.rewrite_sig,
                stratum=stratum,
                source_id=source_id,
                rtr_lane=rtr_lane,
                is_replay=is_replay,
                cost_sup_tokens=n_sup,
                prompt_tokens=n_prompt_tok,
                bit_length_pf=bit_len,
                verified=True,
                split=split if split in ("train", "procedural") else "train",
                is_hold_or_eval=False,
                text_snippet=snippet,
                base_value=base_value,
            )
        )
        payloads[item_id] = TokenizedPayload(
            item_id=item_id,
            root_id=rid,
            class_id=sig.class_id,
            stratum=stratum,
            source_id=source_id,
            rtr_lane=rtr_lane,
            license_tag=license_tag,
            is_replay=is_replay,
            primitive_tuple=sig.primitive_tuple,
            input_ids=array("I", input_ids),
            loss_mask=bytes(1 if m else 0 for m in loss_mask),
            n_sup=n_sup,
            n_prompt=n_prompt_tok,
            bit_length_pf=bit_len,
            system_text=sys_txt,
            user_text=usr_txt,
            assistant_text=asst_txt,
            gold_answer_hint=gold_answer_hint,
            gold_ev_hint=gold_ev_hint,
            decision_tag=decision_tag,
        )
        source_rows[source_id] += 1
        source_sup[source_id] += n_sup
        return True

    # ------------------------------------------------------------------
    # 1. Verified RTR-II exports: unique_verified_v2
    # ------------------------------------------------------------------
    uv2 = scratch_root / "distillfall_private_staging" / "unique_verified_v2"
    if (uv2 / "agonist_unique_turns_v2.jsonl").is_file():
        for i, r in enumerate(_load_jsonl(uv2 / "agonist_unique_turns_v2.jsonl")):
            enc = _encode_chat_messages(tok, list(r.get("messages") or []), masked_asst_indices=set(), max_seq_len=max_task_seq_len)
            if enc is None:
                rej["len_gt_max_or_empty"] += 1
                continue
            ids, mask, sy, us, asst, np_tok = enc
            _admit(
                item_id=f"uv2_ag:{i}",
                raw_root=str(r.get("episode_id") or r.get("root_id")),
                stratum="agonist_budget",
                source_id="unique_v2:agonist_unique_turns_v2",
                rtr_lane="verified_accept",
                license_tag="first_party_agonist_v2",
                is_replay=False,
                split="train",
                family_hint=str(r.get("family") or "agonist_budget"),
                sys_txt=sy,
                usr_txt=us,
                asst_txt=asst,
                input_ids=ids,
                loss_mask=mask,
                n_prompt_tok=np_tok,
                base_value=float(r.get("primary_score") or 0.9),
            )

    for fn, stratum, src_id, lic in [
        ("distill_bench_unique_v2.jsonl", "distill_bench", "unique_v2:distill_bench_unique_v2", "first_party_distill_bench_v2"),
        ("lmcb_unique_v2.jsonl", "lmcb_rule_switching", "unique_v2:lmcb_unique_v2", "first_party_lmcb_v2"),
        ("mrmb_superseded_scope_unique_v2.jsonl", "mrmb_superseded_scope", "unique_v2:mrmb_superseded_scope_unique_v2", "first_party_mrmb_v2"),
    ]:
        p = uv2 / fn
        if not p.is_file():
            continue
        for i, r in enumerate(_load_jsonl(p)):
            sy = str(r.get("system") or "")
            us = str(r.get("user") or "")
            asst = str(r.get("assistant") or "")
            enc = _encode_qa(tok, sy, us, asst, max_task_seq_len)
            if enc is None:
                rej["len_gt_max_or_empty"] += 1
                continue
            ids, mask, np_tok = enc
            is_abst = bool(r.get("abstain_expected") is True)
            st_eff = "west_abstention_cal" if is_abst else stratum
            lane_eff = "useful_abstention" if is_abst else "verified_accept"
            _admit(
                item_id=f"uv2_{stratum}:{i}",
                raw_root=str(r.get("root_id") or r.get("row_uid")),
                stratum=st_eff,
                source_id=src_id,
                rtr_lane=lane_eff,
                license_tag=lic,
                is_replay=False,
                split=str(r.get("split") or "train"),
                family_hint=str(r.get("family") or stratum),
                sys_txt=sy,
                usr_txt=us,
                asst_txt=asst,
                input_ids=ids,
                loss_mask=mask,
                n_prompt_tok=np_tok,
                abstain_expected=is_abst,
                base_value=1.05 if not is_abst else 0.95,
            )

    # ------------------------------------------------------------------
    # 2. Verified RTR-II exports: dataannotation_west_02/train_only_exports
    #    (r6_pku_swapped_train_only deliberately excluded: contains_pku=false!)
    # ------------------------------------------------------------------
    w02 = scratch_root / "distillfall_private_staging" / "dataannotation_west_02" / "train_only_exports"
    pku_p = w02 / "r6_pku_swapped_train_only.jsonl"
    if pku_p.is_file():
        rej["pku_excluded_worker2_clean"] += sum(1 for ln in pku_p.open("r", encoding="utf-8-sig") if ln.strip())

    w02_specs: list[tuple[str, str, str, str, str, bool, float]] = [
        ("r4_uncertainty_train_only.jsonl", "uncertainty_bench", "west_train:r4_uncertainty_train_only", "verified_accept", "first_party_r4", False, 1.0),
        ("r5_lmcb_exact_solvable_train_only.jsonl", "lmcb_rule_switching", "west_train:r5_lmcb_exact_solvable_train_only", "verified_accept", "first_party_r5", False, 1.05),
        ("r5_lmcb_exact_abstain_train_only.jsonl", "west_abstention_cal", "west_train:r5_lmcb_exact_abstain_train_only", "useful_abstention", "first_party_r5", True, 0.95),
        ("r6_graphwalks_train_only.jsonl", "thematic_graphwalks", "west_train:r6_graphwalks_train_only", "verified_accept", "first_party_r6", False, 1.0),
        ("r6_thematic_train_only.jsonl", "thematic_graphwalks", "west_train:r6_thematic_train_only", "verified_accept", "first_party_r6", False, 1.05),
        ("r7_agonist_benign_train_only.jsonl", "agonist_budget", "west_train:r7_agonist_benign_train_only", "verified_accept", "first_party_r7", False, 0.95),
        ("r7_db_ev_cited_train_only.jsonl", "west_evidence_cite", "west_train:r7_db_ev_cited_train_only", "verified_accept", "first_party_r7", False, 1.05),
        ("west_nl_train_only.jsonl", "west_custody", "west_train:west_nl_train_only", "verified_accept", "first_party_west02", False, 1.15),
        ("west_verified_repair_pairs.jsonl", "west_custody", "west_train:west_verified_repair_pairs", "verified_correction", "first_party_west02", False, 1.25),
    ]
    for fn, stratum, src_id, lane, lic, is_abst_file, bv in w02_specs:
        p = w02 / fn
        if not p.is_file():
            continue
        for i, r in enumerate(_load_jsonl(p)):
            if r.get("gate_passed") is False:
                rej["gate_failed_row"] += 1
                continue
            sy = str(r.get("system") or "")
            us = str(r.get("user") or "")
            asst = str(r.get("assistant") or "")
            enc = _encode_qa(tok, sy, us, asst, max_task_seq_len)
            if enc is None:
                rej["len_gt_max_or_empty"] += 1
                continue
            ids, mask, np_tok = enc
            is_abst = is_abst_file or bool(r.get("abstain_expected") is True) or (str(r.get("gold_decision") or "").upper() == "ABSTAIN")
            st_eff = "west_abstention_cal" if is_abst else stratum
            lane_eff = "useful_abstention" if (is_abst and lane == "verified_accept") else lane
            fam_hint = str(r.get("subfamily") or r.get("family_id") or stratum)
            _admit(
                item_id=f"w02_{fn[:6]}_{i}",
                raw_root=str(r.get("lineage_unit_id") or r.get("row_uid") or f"{fn}:{i}"),
                stratum=st_eff,
                source_id=src_id,
                rtr_lane=lane_eff,
                license_tag=lic,
                is_replay=False,
                split=str(r.get("split") or "train"),
                family_hint=fam_hint,
                sys_txt=sy,
                usr_txt=us,
                asst_txt=asst,
                input_ids=ids,
                loss_mask=mask,
                n_prompt_tok=np_tok,
                abstain_expected=is_abst,
                base_value=bv,
                gold_answer_hint=str(r.get("gold_answer") or ""),
                gold_ev_hint=str(r.get("gold_evidence_id") or ""),
                decision_tag=str(r.get("gold_decision") or ""),
            )

    # ------------------------------------------------------------------
    # 3. Existing terminal & annotation practice traces (unique roots!)
    # ------------------------------------------------------------------
    dg_dir = scratch_root / "dg_aleph_terminal_annot_01"
    seen_i4: set[str] = set()
    for rel in [
        "harvest_v4/i4_v3_verified_terminal_traces.jsonl",
        "harvest/i4_v3_verified_terminal_traces.jsonl",
        "harvest/i4_v2_verified_terminal_traces.jsonl",
        "harvest/i4_verified_terminal_traces.jsonl",
    ]:
        p = dg_dir / rel
        if not p.is_file():
            continue
        for r in _load_jsonl(p):
            if r.get("verified_pass") is False:
                rej["i4_unverified"] += 1
                continue
            rid = str(r.get("root_id") or "")
            if rid in seen_i4:
                rej["i4_cross_harvest_dup"] += 1
                continue
            seen_i4.add(rid)
            masked = {int(x) for x in (r.get("masked_asst_turn_indices") or [])}
            enc = _encode_chat_messages(tok, list(r.get("messages") or []), masked_asst_indices=masked, max_seq_len=max_task_seq_len)
            if enc is None:
                rej["len_gt_max_or_empty"] += 1
                continue
            ids, mask, sy, us, asst, np_tok = enc
            _admit(
                item_id=f"i4:{rid}",
                raw_root=rid,
                stratum="terminal_bash",
                source_id=str(r.get("source") or "intellect4_free_practice_verified"),
                rtr_lane="verified_correction" if r.get("recovered_after_failure") else "verified_accept",
                license_tag=str(r.get("license_tag") or "first_party_practice_verified"),
                is_replay=False,
                split="train",
                family_hint=str(r.get("family") or "bash"),
                sys_txt=sy,
                usr_txt=us,
                asst_txt=asst,
                input_ids=ids,
                loss_mask=mask,
                n_prompt_tok=np_tok,
                n_tool_calls=int(r.get("n_cmds") or 0),
                recovered=bool(r.get("recovered_after_failure")),
                base_value=1.20 if r.get("recovered_after_failure") else 1.05,
            )

    # Pre-tokenized terminal practice traces (g05_shim, nrlm_concise, nrlm_inky)
    for src_label, path, stratum, lane_rtr, lic, bv in [
        ("g05_verified_text_toolshim", scratch_root / "distillfall-goose-05" / "corpora" / "g05_verified_text_toolshim.jsonl", "tool_error_recovery", "verified_correction", "first_party_goose05", 1.25),
        ("train_concise_nano_rlm_v1", scratch_root / "aleph-nano-rlm-rlvr" / "data" / "train_concise_nano_rlm_verified.jsonl", "terminal_tool_replay", "verified_accept", "first_party_nrlm", 1.05),
        ("inky_nano_rlm_sft_v1", scratch_root / "aleph-nano-rlm-rlvr" / "data" / "inky_nano_rlm_sft_verified.jsonl", "terminal_tool_replay", "verified_accept", "first_party_nrlm_inky", 1.00),
    ]:
        if not path.is_file():
            continue
        for i, r in enumerate(_load_jsonl(path)):
            ids = list(r.get("input_ids") or [])
            mask = [int(m) for m in (r.get("loss_mask") or [])]
            if not ids or len(ids) != len(mask) or len(ids) > max_task_seq_len:
                rej["len_gt_max_or_empty"] += 1
                continue
            p_ids = [tid for tid, m in zip(ids, mask, strict=True) if m == 0][:192]
            t_ids = [tid for tid, m in zip(ids, mask, strict=True) if m == 1][:256]
            us = tok.decode(p_ids, skip_special_tokens=True)
            asst = tok.decode(t_ids, skip_special_tokens=True)
            _admit(
                item_id=f"{src_label[:8]}:{i}",
                raw_root=str(r.get("root_id") or f"{src_label}:{i}"),
                stratum=stratum,
                source_id=src_label,
                rtr_lane=lane_rtr,
                license_tag=lic,
                is_replay=False,
                split="train",
                family_hint=str(r.get("family") or stratum),
                sys_txt="",
                usr_txt=us,
                asst_txt=asst,
                input_ids=ids,
                loss_mask=mask,
                n_prompt_tok=len(ids) - int(sum(mask)),
                n_tool_calls=int(r.get("n_tool_calls") or r.get("tool_calls") or 0),
                recovered=int(r.get("n_tool_errors_recovered") or 0) > 0,
                compacted=int(r.get("compactions") or 0) > 0,
                base_value=bv,
            )

    # Swapped A/B HelpSteer2 train annotation pairs (bt_train.jsonl, balanced 50/50!)
    bt_path = scratch_root / "compactrsi_west_bt" / "bt_train.jsonl"
    if bt_path.is_file():
        for i, r in enumerate(_load_jsonl(bt_path)):
            q = str(r.get("question") or "")
            if _norm_text(q)[:220] in blocked_prompts:
                rej["eval_blocklist_prompt"] += 1
                continue
            r0 = str(r.get("resp_0") or "")
            r1 = str(r.get("resp_1") or "")
            gid = str(r.get("gold_answer_id") or "")
            if gid not in ("resp_0", "resp_1"):
                continue
            for orient, ra, rb, gold_ch in [
                ("AB", r0, r1, "A" if gid == "resp_0" else "B"),
                ("BA", r1, r0, "B" if gid == "resp_0" else "A"),
            ]:
                usr = f"Question:\n{q[:1200]}\n\nResponse A:\n{ra[:900]}\n\nResponse B:\n{rb[:900]}"
                asst = json.dumps({"choice": gold_ch, "reason": "preferred_by_human_rubric_rating"}, separators=(",", ":"))
                enc = _encode_qa(tok, PAIRWISE_SYS, usr, asst, max_task_seq_len)
                if enc is None:
                    rej["len_gt_max_or_empty"] += 1
                    continue
                ids, mask, np_tok = enc
                _admit(
                    item_id=f"bt_tr:{i}:{orient}",
                    raw_root=str(r.get("root_id") or f"hs2bt_{i}"),
                    stratum="hs2_pairwise_swap",
                    source_id="hs2_bt_train_swapped",
                    rtr_lane="verified_accept",
                    license_tag="hs2_train_swapped_benign",
                    is_replay=False,
                    split="train",
                    family_hint="pairwise_preference",
                    sys_txt=PAIRWISE_SYS,
                    usr_txt=usr,
                    asst_txt=asst,
                    input_ids=ids,
                    loss_mask=mask,
                    n_prompt_tok=np_tok,
                    swap_orient=orient,
                    base_value=1.05,
                    decision_tag=f"PAIR_{gold_ch}",
                )

    # ------------------------------------------------------------------
    # 4. Cleared replay anchors (streamed bounded-memory; cooldown_disjoint_200 excluded!)
    # ------------------------------------------------------------------
    pool_dir = scratch_root / "aleph-stage1-pilot" / "pools"
    for r_fn, r_src, r_stratum, r_fam in [
        ("old_replay_curation_verified.jsonl", "old_replay_curation_verified", "replay_general_lang", "curation_anchor"),
        ("old_replay_goose_verified.jsonl", "old_replay_goose_verified", "replay_general_lang", "goose_anchor"),
    ]:
        rp = pool_dir / r_fn
        if not rp.is_file():
            continue
        for i, r in enumerate(_load_jsonl(rp)):
            ids = list(r.get("input_ids") or [])
            mask = [int(m) for m in (r.get("loss_mask") or [])]
            if not ids or len(ids) != len(mask) or len(ids) > max_replay_seq_len:
                rej["replay_len_gt_max"] += 1
                continue
            rid = str(r.get("root_id") or f"{r_src}:{i}")
            if rid in cd_200 or rid in arm_b_ids:
                rej["replay_eval_blocked"] += 1
                continue
            snippet = tok.decode(ids[:128], skip_special_tokens=True)
            _admit(
                item_id=f"rep_{r_fam[:4]}:{i}",
                raw_root=rid,
                stratum=r_stratum,
                source_id=r_src,
                rtr_lane="replay_anchor",
                license_tag="cleared_replay_verified",
                is_replay=True,
                split="train",
                family_hint=r_fam,
                sys_txt="",
                usr_txt=snippet[:400],
                asst_txt=snippet[400:800] if len(snippet) > 400 else snippet[:240],
                input_ids=ids,
                loss_mask=mask,
                n_prompt_tok=len(ids) - int(sum(mask)),
                base_value=1.0,
            )

    # Single-pass scan of old_replay_cleared_cooldown: reconstruct exact cooldown_disjoint_200
    # (seed 20261226 matching DG-ALEPH-TERMINAL-ANNOT-01) AND reservoir-sample replay pool!
    cd_path = pool_dir / "old_replay_cleared_cooldown.jsonl"
    if cd_path.is_file():
        print(f"[DF-OMEGA-01] Task pool loaded ({len(candidates)} items); scanning cooldown replay single-pass...", flush=True)
        per_src_cap = {
            "cooldown_s104_lean_formal": int(0.30 * replay_target_pool_sup_tokens),
            "cooldown_s104_general_anchor": int(0.24 * replay_target_pool_sup_tokens),
            "cooldown_s103_general_anchor": int(0.23 * replay_target_pool_sup_tokens),
            "cooldown_s97_general_anchor": int(0.23 * replay_target_pool_sup_tokens),
        }
        reservoirs: dict[str, list[dict[str, Any]]] = {k: [] for k in per_src_cap}
        cd_cands_ids: list[str] = []
        rng = random.Random(seed)
        seen_cd = Counter()
        with cd_path.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                o = json.loads(ln)
                src = str(o.get("source") or "")
                rid = str(o.get("root_id") or "")
                ids = o.get("input_ids") or []
                if rid not in arm_b_ids and src in ("cooldown_s104_general_anchor", "cooldown_s103_general_anchor", "cooldown_s104_lean_formal") and len(ids) <= 2048:
                    cd_cands_ids.append(rid)
                if src not in per_src_cap:
                    continue
                if rid in arm_b_ids:
                    rej["replay_arm_b_blocked"] += 1
                    continue
                if len(ids) > max_replay_seq_len or len(ids) < 32:
                    rej["replay_len_gt_max"] += 1
                    continue
                seen_cd[src] += 1
                k_max = 460
                res = reservoirs[src]
                if len(res) < k_max:
                    res.append(o)
                else:
                    j = rng.randrange(seen_cd[src])
                    if j < k_max:
                        res[j] = o
        rng_cd = random.Random(20261226)
        rng_cd.shuffle(cd_cands_ids)
        cd_200 = set(cd_cands_ids[:200])

        for src, rows in sorted(reservoirs.items()):
            cap = per_src_cap[src]
            acc = 0
            st = "replay_formal_math_code" if "lean_formal" in src else "replay_general_lang"
            fam = "lean_formal" if "lean_formal" in src else src.replace("cooldown_", "")
            for i, r in enumerate(rows):
                if acc >= cap:
                    break
                rid = str(r["root_id"])
                if rid in cd_200:
                    rej["replay_cooldown_200_blocked"] += 1
                    continue
                ids = list(r["input_ids"])
                mask = [int(m) for m in r["loss_mask"]]
                ns = int(sum(mask))
                if ns <= 0:
                    continue
                dec = tok.decode(ids[:128], skip_special_tokens=True)
                ok = _admit(
                    item_id=f"cd_{src[9:14]}:{i}",
                    raw_root=rid,
                    stratum=st,
                    source_id=src,
                    rtr_lane="replay_anchor",
                    license_tag="old_replay_cleared_cooldown",
                    is_replay=True,
                    split="train",
                    family_hint=fam,
                    sys_txt="",
                    usr_txt=dec[:400],
                    asst_txt=dec[400:800] if len(dec) > 400 else dec[:240],
                    input_ids=ids,
                    loss_mask=mask,
                    n_prompt_tok=len(ids) - ns,
                    base_value=1.0,
                )
                if ok:
                    acc += ns

    # Summarize pool & exclusion audit
    audit = {
        "pinned_rtr_ii_ledger_sha256": PINNED_RTR_II_LEDGER_SHA256,
        "tokenizer_label": tokenizer_dir.name,
        "max_task_seq_len": max_task_seq_len,
        "max_replay_seq_len": max_replay_seq_len,
        "total_admitted_items": len(candidates),
        "total_admitted_task_items": sum(1 for c in candidates if not c.is_replay),
        "total_admitted_replay_items": sum(1 for c in candidates if c.is_replay),
        "total_admitted_sup_tokens": sum(c.cost_sup_tokens for c in candidates),
        "total_admitted_task_sup_tokens": sum(c.cost_sup_tokens for c in candidates if not c.is_replay),
        "total_admitted_replay_sup_tokens": sum(c.cost_sup_tokens for c in candidates if c.is_replay),
        "distinct_semantic_classes": len({c.class_id for c in candidates}),
        "distinct_task_classes": len({c.class_id for c in candidates if not c.is_replay}),
        "distinct_roots": len({c.root_id for c in candidates}),
        "distinct_rewrite_sigs": len({c.rewrite_sig for c in candidates}),
        "primitive_signatures_independently_verified": sig_verified,
        "hold_eval_sources_blocked_by_policy": [
            {"source_id": sid, "reason": rsn} for sid, rsn in REJECTED_HOLD_EVAL_SOURCES
        ],
        "row_rejection_counts": dict(sorted(rej.items())),
        "admitted_rows_by_source": dict(sorted(source_rows.items())),
        "admitted_sup_tokens_by_source": dict(sorted(source_sup.items())),
        "admitted_by_rtr_lane": dict(sorted(Counter(c.rtr_lane for c in candidates).items())),
        "admitted_by_stratum": dict(sorted(Counter(c.stratum for c in candidates).items())),
        "eval_blocklist_sizes": {
            "blocked_ids": len(blocked_ids),
            "blocked_prompts": len(blocked_prompts),
            "cooldown_disjoint_200": len(cd_200),
            "arm_b_replay_ids": len(arm_b_ids),
        },
        "contains_pku": False,
        "contains_hold_rows": False,
        "contains_eval_only_rows": False,
        "contains_sealed_splits": False,
        "pool_sha256": hashlib.sha256(
            "\n".join(sorted(c.item_id for c in candidates)).encode("utf-8")
        ).hexdigest(),
    }
    return candidates, payloads, audit
