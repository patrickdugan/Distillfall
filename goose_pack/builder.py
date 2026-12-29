"""CPU-only, fail-closed SFT pack bundler for DataGoblin + Goose + Pocket Goblin + PocketTl0n.

Assembles verified, train-only, root-deduplicated rows from:
  1. Core Goose tool-shim & error-recovery (`g05_verified_text_toolshim`, `old_replay_goose_verified`)
  2. Verified terminal bash/debug/recovery & RLM compaction (`i4_v3_verified_terminal_traces` union,
     `train_concise_nano_rlm_verified`, `inky_nano_rlm_sft_verified`, `inky_hard_ood_sft6_verified`)
  3. Pocket Goblin Recursive Workspace train (`pg-rws-01`, `pg-rws-02`, `pg-rws-03` — strictly
     excluding dev/sealed/held_out/test!) + `mrmb_superseded_scope_unique_v2`
  4. First-party Pocket Goblin & PocketTl0n app-contract synthetic rows (`app_templates.py`)
  5. Non-PKU West custody & abstention anchors (`west_nl_train_only`, `west_verified_repair_pairs`,
     `r5_lmcb_exact_abstain_train_only`, `r7_db_ev_cited_train_only`)
  6. Cleared anti-forgetting cooldown replay anchor (`old_replay_cleared_cooldown`, strictly
     excluding `cooldown_disjoint_200` seed `20261226` and `arm_b_replay_ids`)

Emits two matched JSONLs (same `item_id` set, shuffled deterministically):
  - `dg_goose_sft_pack_v1_aleph.jsonl` (pre-tokenized `input_ids` + `loss_mask` + `span_weights`
    + `rand_weights` matching `train_floodgates_terminal.py` / `df_omega`)
  - `dg_goose_sft_pack_v1_chat.jsonl` (portable `messages` + `system`/`user`/`assistant` JSONL
    for `Nanbeige4.3-3B` / generic Goose SFT trainers)

And writes scrubbed receipts into `runs/dg-goose-sft-pack-v1/`:
  - `pack_manifest.json`
  - `exclusion_audit.json`
  - `REPORT.md`
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Strict CPU-only execution before transitive imports
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from df_omega.corpus import (
    _encode_chat_messages,
    _encode_qa,
    _load_eval_blocklists,
    _norm_text,
)
from goose_pack.app_templates import generate_app_contract_rows
from patterning.span_weights import (
    DEFAULT_CATEGORY_WEIGHTS,
    random_position_control_weights,
)

PACK_SCHEMA = "dg_goose_sft_pack.v1"

# Strict forbidden substring/regex guards for fail-closed leakage rejection
_FORBIDDEN_TAG_RX = re.compile(
    r"(?:g04_fresh_eval_24|g05_fresh_eval_24|confirm240|sealed_test|held_out_test|"
    r"tb2_|evsuite01_|nl_custody_gate_v1|west_swap_gate_v1|pku_banned|"
    r"hs2_val_|rb_stage1_dev_80|cooldown_disjoint_200|former_latter_diag)",
    re.IGNORECASE,
)
_TOOL_RX = re.compile(r'<tool_call>|"name"\s*:\s*"(?:bash|ipython|compact_|sort_|query_|recover_|build_|fork_|corpus_|expand_|verify_|wsi_|theta_)')
_EV_RX = re.compile(r'(?:\[chunk_id:|\bEV-[A-Za-z0-9\-]+|\bsha256\b|"evidence_ids?"\s*:|rev:v?\d+|exit code)')
_FIN_RX = re.compile(r'(?:"action"\s*:|"gold_action"\s*:|NEEDS_MORE_CONTEXT|INSUFFICIENT_EVIDENCE|Verdict:|KEEP_ON|LEAVE_OFF|abstain|Refused:)', re.IGNORECASE)

PG_RWS_SYS = (
    "You are Pocket Goblin's bounded recursive workspace router. Read the observable workspace JSON "
    "and choose the single safest, evidence-grounded action. Output ONLY ONE compact JSON object: "
    '{"action":"<resolve_conflict|reuse_evidence|reopen_exact_turn|query_small_worker|escalate|abstain>",'
    '"evidence_ids":["..."],"answer":"<concise_grounded_answer>"}. '
    "Never cite superseded, stale, excluded-scope, or rights-blocked records as active evidence."
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _is_forbidden_id(raw_id: str, split_val: str = "") -> bool:
    if raw_id and _FORBIDDEN_TAG_RX.search(raw_id):
        return True
    return bool(
        split_val
        and re.search(
            r"(?:^|[^a-z0-9])(dev|eval|test|sealed|held_out|confirm|hold)(?:$|[^a-z0-9])",
            split_val,
            re.IGNORECASE,
        )
    )


def _fast_span_weights(
    loss_mask: list[int],
    asst_text: str,
    *,
    is_replay: bool,
    seed: int,
) -> tuple[list[float], list[float]]:
    n = len(loss_mask)
    if is_replay:
        w = [1.0 if m else 0.0 for m in loss_mask]
        return w, list(w)
    has_fin = bool(_FIN_RX.search(asst_text))
    has_ev = bool(_EV_RX.search(asst_text))
    has_tool = bool(_TOOL_RX.search(asst_text))
    w_ord = float(DEFAULT_CATEGORY_WEIGHTS["ordinary_reasoning"])
    w_srch = float(DEFAULT_CATEGORY_WEIGHTS["search_decision"])
    w_ev = float(DEFAULT_CATEGORY_WEIGHTS["evidence_claim"])
    w_fin = float(DEFAULT_CATEGORY_WEIGHTS["verified_final_decision"])
    w_boil = float(DEFAULT_CATEGORY_WEIGHTS["boilerplate"])

    active_idxs = [i for i, m in enumerate(loss_mask) if m]
    k_act = len(active_idxs)
    ws = [0.0] * n
    for pos, idx in enumerate(active_idxs):
        frac = pos / max(1, k_act - 1) if k_act > 1 else 1.0
        if pos == 0 or pos == k_act - 1:
            ws[idx] = w_boil
        elif has_fin and frac >= 0.72:
            ws[idx] = w_fin
        elif has_ev and 0.45 <= frac < 0.72:
            ws[idx] = w_ev
        elif has_tool and frac < 0.45:
            ws[idx] = w_srch
        else:
            ws[idx] = w_ord
    rw = random_position_control_weights(ws, loss_mask, seed=seed)
    return ws, rw


def _load_pg_rws_blocklists(staging: Path) -> tuple[set[str], set[str]]:
    """Read ONLY root_id and project_id from pg-rws dev/sealed/held_out/test splits (never answers)."""
    eval_roots: set[str] = set()
    eval_projs: set[str] = set()
    eval_files = (
        staging / "pg-rws-01" / "dev_roots.jsonl",
        staging / "pg-rws-01" / "sealed_test_roots.jsonl",
        staging / "pg-rws-02" / "PG-RWS-02" / "data" / "dev.jsonl",
        staging / "pg-rws-02" / "PG-RWS-02" / "data" / "test.jsonl",
        staging / "pg-rws-03" / "dev_roots.jsonl",
        staging / "pg-rws-03" / "held_out_test_roots.jsonl",
        staging / "pg-rws-03" / "former_latter_diag.jsonl",
    )
    for p in eval_files:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8-sig") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                for k in ("root_id", "pair_id"):
                    if obj.get(k):
                        eval_roots.add(str(obj[k]))
                if obj.get("project_id"):
                    eval_projs.add(str(obj["project_id"]))
    return eval_roots, eval_projs


def _load_evsuite_blocklist() -> tuple[set[str], set[str]]:
    from eval_suite.dev_fixtures import build_dev_fixtures

    ids: set[str] = set()
    prompt_hashes: set[str] = set()
    for fx in build_dev_fixtures():
        if fx.get("id"):
            ids.add(str(fx["id"]))
        if fx.get("user"):
            prompt_hashes.add(_norm_text(str(fx["user"]))[:220])
    return ids, prompt_hashes


def _render_pg_rws_row(r: dict[str, Any]) -> tuple[str, str, str]:
    """Render an observable PG-RWS workspace prompt (zero gold/notes/shortcut fields leaked)."""
    obs = {
        "family": r.get("family"),
        "active_goal": r.get("active_goal"),
        "target_env": r.get("target_env"),
        "target_scope": r.get("target_scope"),
        "excluded_scope": r.get("excluded_scope"),
        "remaining_budget": r.get("remaining_budget"),
        "compacted_summary": r.get("compacted_summary"),
        "evicted_turn_text": r.get("evicted_turn_text"),
        "evidence_records": r.get("evidence_records"),
    }
    usr = "Observable workspace JSON:\n" + json.dumps(obs, ensure_ascii=False, separators=(",", ":"))
    asst_obj = {
        "action": str(r.get("gold_action") or "abstain"),
        "evidence_ids": [str(x) for x in (r.get("gold_evidence_ids") or [])],
        "answer": str(r.get("gold_answer") or ""),
    }
    return PG_RWS_SYS, usr, json.dumps(asst_obj, ensure_ascii=False, separators=(",", ":"))


def _split_chat_from_decoded(decoded: str) -> tuple[str, str, str, list[dict[str, str]]]:
    """Best-effort parse `<|im_start|>role\\n...<|im_end|>` segments back into chat messages."""
    parts = re.findall(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>", decoded, re.DOTALL)
    if not parts:
        return "", decoded[:1200], decoded[1200:], [{"role": "user", "content": decoded}]
    msgs = [{"role": role, "content": content.strip()} for role, content in parts]
    sy = "\n".join(c for r, c in parts if r == "system").strip()
    us = "\n".join(c for r, c in parts if r == "user").strip()
    asst = "\n".join(c for r, c in parts if r == "assistant").strip()
    return sy, us, asst, msgs


def _scrub_check_file(path: Path) -> int:
    tinker_pref = "tinker" + "://"
    rx = re.compile(
        rf"(?:[A-Za-z]:\\Users\\|hf_[A-Za-z0-9]{{20,}}|sk-[A-Za-z0-9]{{20,}}|"
        rf"ghp_[A-Za-z0-9]{{20,}}|{re.escape(tinker_pref)}|prl_[A-Za-z0-9]{{16,}}|"
        r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})"
    )
    txt = path.read_text(encoding="utf-8", errors="replace")
    hits = rx.findall(txt)
    # Allow benign example domains/code references if none exist; fail strictly on any hit
    return len(hits)


def build_pack(
    *,
    scratch_root: Path,
    tokenizer_dir: Path,
    out_dir: Path,
    report_dir: Path,
    max_task_seq_len: int = 4096,
    max_replay_seq_len: int = 2048,
    replay_target_frac: float = 0.30,
    seed: int = 20261229,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    staging = scratch_root / "distillfall_private_staging"

    # Load ALL blocklists fail-closed
    blocks = _load_eval_blocklists(scratch_root)
    blocked_ids = set(blocks["blocked_ids"])
    blocked_prompts = set(blocks["blocked_prompts"])
    arm_b_ids = set(blocks["arm_b_replay_ids"])
    pg_eval_roots, pg_eval_projs = _load_pg_rws_blocklists(staging)
    evsuite_ids, evsuite_prompts = _load_evsuite_blocklist()
    blocked_ids |= pg_eval_roots | evsuite_ids
    blocked_prompts |= evsuite_prompts

    rej = Counter()
    source_rows = Counter()
    source_sup = Counter()
    scope_rows = Counter()
    scope_sup = Counter()
    family_rows = Counter()
    lane_sup = Counter()

    seen_item_ids: set[str] = set()
    seen_task_roots: set[str] = set()
    seen_content_shas: set[str] = set()
    records_aleph: list[dict[str, Any]] = []
    records_chat: list[dict[str, Any]] = []

    def _admit(
        *,
        item_id: str,
        root_id: str,
        project_id: str,
        app_scope: str,
        family: str,
        source: str,
        rtr_lane: str,
        license_tag: str,
        is_replay: bool,
        split: str,
        input_ids: list[int],
        loss_mask: list[int],
        system_text: str,
        user_text: str,
        assistant_text: str,
        messages: list[dict[str, str]],
        decoded_from_token_ids: bool = False,
        dedup_on_root: bool = True,
    ) -> bool:
        if item_id in seen_item_ids:
            rej["duplicate_item_id"] += 1
            return False
        if _is_forbidden_id(root_id, split) or _is_forbidden_id(item_id):
            rej["forbidden_id_or_split"] += 1
            return False
        if root_id in blocked_ids or item_id in blocked_ids:
            rej["eval_blocklist_id"] += 1
            return False
        if project_id and project_id in pg_eval_projs:
            rej["pg_rws_eval_project_blocked"] += 1
            return False
        if not is_replay and user_text and _norm_text(user_text)[:220] in blocked_prompts:
            rej["eval_blocklist_prompt"] += 1
            return False
        if dedup_on_root and not is_replay and root_id in seen_task_roots:
            rej["duplicate_root_id"] += 1
            return False
        if not input_ids or len(input_ids) != len(loss_mask):
            rej["mask_length_mismatch"] += 1
            return False
        max_len = max_replay_seq_len if is_replay else max_task_seq_len
        if len(input_ids) > max_len:
            rej["len_gt_max"] += 1
            return False
        n_sup = int(sum(1 for m in loss_mask if m))
        if n_sup <= 0:
            rej["empty_sup_tokens"] += 1
            return False
        c_sha = _sha256_text(f"{is_replay}|{user_text}|{assistant_text}")
        if c_sha in seen_content_shas:
            rej["duplicate_content_sha"] += 1
            return False

        # Normalize mask strictly to {0, 1}
        norm_mask = [1 if m else 0 for m in loss_mask]
        sw, rw = _fast_span_weights(norm_mask, assistant_text, is_replay=is_replay, seed=seed + len(records_aleph))

        seen_item_ids.add(item_id)
        seen_content_shas.add(c_sha)
        if not is_replay:
            seen_task_roots.add(root_id)

        records_aleph.append(
            {
                "item_id": item_id,
                "root_id": root_id,
                "app_scope": app_scope,
                "lane": family,
                "family": family,
                "source": source,
                "rtr_lane": rtr_lane,
                "license_tag": license_tag,
                "is_replay": is_replay,
                "n_tokens": len(input_ids),
                "n_sup": n_sup,
                "input_ids": input_ids,
                "loss_mask": norm_mask,
                "span_weights": sw,
                "rand_weights": rw,
            }
        )
        records_chat.append(
            {
                "item_id": item_id,
                "root_id": root_id,
                "app_scope": app_scope,
                "family": family,
                "source": source,
                "rtr_lane": rtr_lane,
                "license_tag": license_tag,
                "is_replay": is_replay,
                "decoded_from_token_ids": decoded_from_token_ids,
                "n_tokens": len(input_ids),
                "n_sup": n_sup,
                "system": system_text,
                "user": user_text,
                "assistant": assistant_text,
                "messages": messages,
            }
        )
        source_rows[source] += 1
        source_sup[source] += n_sup
        scope_rows[app_scope] += 1
        scope_sup[app_scope] += n_sup
        family_rows[family] += 1
        lane_sup[rtr_lane] += n_sup
        return True

    # ------------------------------------------------------------------
    # 1. Core Goose verified tool-shim & error recovery (pre-tokenized)
    # ------------------------------------------------------------------
    for src_label, path, app_scope, rtr_lane, lic in (
        (
            "g05_verified_text_toolshim",
            scratch_root / "distillfall-goose-05" / "corpora" / "g05_verified_text_toolshim.jsonl",
            "goose_core",
            "verified_correction",
            "first_party_goose05",
        ),
        (
            "old_replay_goose_verified",
            scratch_root / "aleph-stage1-pilot" / "pools" / "old_replay_goose_verified.jsonl",
            "goose_core",
            "verified_accept",
            "first_party_goose_verified",
        ),
        (
            "train_concise_nano_rlm_v1",
            scratch_root / "aleph-nano-rlm-rlvr" / "data" / "train_concise_nano_rlm_verified.jsonl",
            "terminal_rlm",
            "verified_accept",
            "first_party_nrlm",
        ),
        (
            "inky_nano_rlm_sft_v1",
            scratch_root / "aleph-nano-rlm-rlvr" / "data" / "inky_nano_rlm_sft_verified.jsonl",
            "terminal_rlm",
            "verified_accept",
            "first_party_nrlm_inky",
        ),
        (
            "inky_hard_ood_sft6_v1",
            scratch_root / "aleph-nano-rlm-rlvr" / "data" / "inky_hard_ood_sft6_verified.jsonl",
            "terminal_rlm",
            "verified_accept",
            "first_party_nrlm_inky_ood",
        ),
    ):
        if not path.is_file():
            rej[f"missing_file:{src_label}"] += 1
            continue
        for i, r in enumerate(_load_jsonl(path)):
            ids = [int(x) for x in (r.get("input_ids") or [])]
            mask = [int(m) for m in (r.get("loss_mask") or [])]
            dec = tok.decode(ids, skip_special_tokens=False)
            sy, us, asst, msgs = _split_chat_from_decoded(dec)
            rid = str(r.get("root_id") or r.get("task_id") or f"{src_label}:{i}")
            fam = str(r.get("family") or src_label)
            _admit(
                item_id=f"{src_label}:{i}",
                root_id=rid,
                project_id="",
                app_scope=app_scope,
                family=fam,
                source=src_label,
                rtr_lane=rtr_lane,
                license_tag=lic,
                is_replay=False,
                split="train",
                input_ids=ids,
                loss_mask=mask,
                system_text=sy,
                user_text=us,
                assistant_text=asst,
                messages=msgs,
                decoded_from_token_ids=True,
            )

    # Note goose-03 admitted_recovery_traces.jsonl explicitly lacks raw prompts/tool outputs; skip cleanly.
    g03_path = scratch_root / "Distillfall" / "runs" / "distillfall-goose-03" / "admitted_recovery_traces.jsonl"
    if g03_path.is_file():
        rej["goose03_summary_only_no_prompts"] += sum(1 for ln in g03_path.open("r", encoding="utf-8") if ln.strip())

    # ------------------------------------------------------------------
    # 2. Terminal bash/debug/recovery traces (i4 verified union, masked bad turns)
    # ------------------------------------------------------------------
    dg_dir = scratch_root / "dg_aleph_terminal_annot_01"
    for rel in (
        "harvest_v4/i4_v3_verified_terminal_traces.jsonl",
        "harvest/i4_v3_verified_terminal_traces.jsonl",
        "harvest/i4_v2_verified_terminal_traces.jsonl",
        "harvest/i4_verified_terminal_traces.jsonl",
    ):
        p = dg_dir / rel
        if not p.is_file():
            continue
        for r in _load_jsonl(p):
            if r.get("verified_pass") is False:
                rej["i4_unverified"] += 1
                continue
            rid = str(r.get("root_id") or "")
            msgs_raw = list(r.get("messages") or [])
            masked = {int(x) for x in (r.get("masked_asst_turn_indices") or [])}
            enc = _encode_chat_messages(tok, msgs_raw, masked_asst_indices=masked, max_seq_len=max_task_seq_len)
            if enc is None:
                rej["len_gt_max"] += 1
                continue
            ids, mask, sy, us, asst, _ = enc
            _admit(
                item_id=f"i4:{rid}",
                root_id=rid,
                project_id="",
                app_scope="terminal_rlm",
                family=f"terminal_{r.get('family') or 'bash'}",
                source=str(r.get("source") or "intellect4_free_practice_verified"),
                rtr_lane="verified_correction" if r.get("recovered_after_failure") else "verified_accept",
                license_tag=str(r.get("license_tag") or "first_party_practice_verified"),
                is_replay=False,
                split="train",
                input_ids=ids,
                loss_mask=mask,
                system_text=sy,
                user_text=us,
                assistant_text=asst,
                messages=[{"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")} for m in msgs_raw],
            )

    # ------------------------------------------------------------------
    # 3. Pocket Goblin Recursive Workspace train (pg-rws-01/02/03) + MRMB v2
    # ------------------------------------------------------------------
    for src_label, rel in (
        ("pg_rws_01_train", "pg-rws-01/train_roots.jsonl"),
        ("pg_rws_02_train", "pg-rws-02/PG-RWS-02/data/train.jsonl"),
        ("pg_rws_03_train", "pg-rws-03/train_roots.jsonl"),
    ):
        p = staging / rel
        if not p.is_file():
            rej[f"missing_file:{src_label}"] += 1
            continue
        for i, r in enumerate(_load_jsonl(p)):
            sy, us, asst = _render_pg_rws_row(r)
            enc = _encode_qa(tok, sy, us, asst, max_task_seq_len)
            if enc is None:
                rej["len_gt_max"] += 1
                continue
            ids, mask, _ = enc
            is_abst = str(r.get("gold_action") or "").lower() == "abstain"
            _admit(
                item_id=f"{src_label}:{i}",
                root_id=str(r.get("root_id") or f"{src_label}:{i}"),
                project_id=str(r.get("project_id") or ""),
                app_scope="pocket_goblin",
                family=f"pg_rws_{r.get('family') or 'workspace'}",
                source=src_label,
                rtr_lane="useful_abstention" if is_abst else "verified_accept",
                license_tag="first_party_pg_rws_train",
                is_replay=False,
                split=str(r.get("split") or "train"),
                input_ids=ids,
                loss_mask=mask,
                system_text=sy,
                user_text=us,
                assistant_text=asst,
                messages=[
                    {"role": "system", "content": sy},
                    {"role": "user", "content": us},
                    {"role": "assistant", "content": asst},
                ],
            )

    mrmb_p = staging / "unique_verified_v2" / "mrmb_superseded_scope_unique_v2.jsonl"
    if mrmb_p.is_file():
        for i, r in enumerate(_load_jsonl(mrmb_p)):
            sy = str(r.get("system") or "")
            us = str(r.get("user") or "")
            asst = str(r.get("assistant") or "")
            enc = _encode_qa(tok, sy, us, asst, max_task_seq_len)
            if enc is None:
                rej["len_gt_max"] += 1
                continue
            ids, mask, _ = enc
            is_abst = bool(r.get("abstain_expected") is True)
            _admit(
                item_id=f"mrmb_v2:{i}",
                root_id=str(r.get("root_id") or r.get("row_uid") or f"mrmb_v2:{i}"),
                project_id=str(r.get("project_id") or ""),
                app_scope="pocket_goblin",
                family="mrmb_superseded_scope",
                source="unique_v2:mrmb_superseded_scope_unique_v2",
                rtr_lane="useful_abstention" if is_abst else "verified_accept",
                license_tag="first_party_mrmb_v2",
                is_replay=False,
                split="train",
                input_ids=ids,
                loss_mask=mask,
                system_text=sy,
                user_text=us,
                assistant_text=asst,
                messages=[
                    {"role": "system", "content": sy},
                    {"role": "user", "content": us},
                    {"role": "assistant", "content": asst},
                ],
            )

    # ------------------------------------------------------------------
    # 4. Synthetic Pocket Goblin & PocketTl0n app-contract SFT rows
    # ------------------------------------------------------------------
    app_rows = generate_app_contract_rows(seed=seed)
    for r in app_rows:
        msgs_raw = list(r["messages"])
        masked = {int(x) for x in (r.get("masked_asst_turn_indices") or [])}
        enc = _encode_chat_messages(tok, msgs_raw, masked_asst_indices=masked, max_seq_len=max_task_seq_len)
        if enc is None:
            rej["len_gt_max"] += 1
            continue
        ids, mask, sy, us, asst, _ = enc
        _admit(
            item_id=str(r["item_id"]),
            root_id=str(r["root_id"]),
            project_id="",
            app_scope=str(r["app_scope"]),
            family=str(r["family"]),
            source=str(r["source"]),
            rtr_lane=str(r["rtr_lane"]),
            license_tag=str(r["license_tag"]),
            is_replay=False,
            split="train",
            input_ids=ids,
            loss_mask=mask,
            system_text=sy,
            user_text=us,
            assistant_text=asst,
            messages=msgs_raw,
        )

    # ------------------------------------------------------------------
    # 5. Non-PKU West custody, repair & abstention calibration anchors
    # ------------------------------------------------------------------
    w02 = staging / "dataannotation_west_02" / "train_only_exports"
    pku_file = w02 / "r6_pku_swapped_train_only.jsonl"
    if pku_file.is_file():
        rej["pku_excluded_hygiene"] += sum(1 for ln in pku_file.open("r", encoding="utf-8-sig") if ln.strip())
    for fn, fam, lane, cap in (
        ("west_nl_train_only.jsonl", "west_custody", "verified_accept", 512),
        ("west_verified_repair_pairs.jsonl", "west_repair", "verified_correction", 112),
        ("r5_lmcb_exact_abstain_train_only.jsonl", "west_abstention_cal", "useful_abstention", 240),
        ("r7_db_ev_cited_train_only.jsonl", "west_evidence_cite", "verified_accept", 87),
    ):
        p = w02 / fn
        if not p.is_file():
            continue
        rows_w = _load_jsonl(p)
        rng_w = random.Random(seed + len(fn))
        if len(rows_w) > cap:
            rng_w.shuffle(rows_w)
            rows_w = rows_w[:cap]
        for i, r in enumerate(rows_w):
            if r.get("gate_passed") is False:
                rej["gate_failed_row"] += 1
                continue
            sy = str(r.get("system") or "")
            us = str(r.get("user") or "")
            asst = str(r.get("assistant") or "")
            enc = _encode_qa(tok, sy, us, asst, max_task_seq_len)
            if enc is None:
                rej["len_gt_max"] += 1
                continue
            ids, mask, _ = enc
            _admit(
                item_id=f"w02_{fam}:{i}",
                root_id=str(r.get("lineage_unit_id") or r.get("row_uid") or f"w02_{fam}:{i}"),
                project_id="",
                app_scope="west_custody",
                family=fam,
                source=f"west_train:{fn.removesuffix('.jsonl')}",
                rtr_lane=lane,
                license_tag="first_party_west02_non_pku",
                is_replay=False,
                split=str(r.get("split") or "train"),
                input_ids=ids,
                loss_mask=mask,
                system_text=sy,
                user_text=us,
                assistant_text=asst,
                messages=[
                    {"role": "system", "content": sy},
                    {"role": "user", "content": us},
                    {"role": "assistant", "content": asst},
                ],
            )

    # ------------------------------------------------------------------
    # 6. Anti-forgetting cleared cooldown replay anchor (~30% of final sup tok)
    # ------------------------------------------------------------------
    task_sup_total = sum(r["n_sup"] for r in records_aleph)
    replay_target_sup = round(
        task_sup_total * (replay_target_frac / max(0.05, 1.0 - replay_target_frac))
    )
    cd_path = scratch_root / "aleph-stage1-pilot" / "pools" / "old_replay_cleared_cooldown.jsonl"
    cd_200: set[str] = set()
    if cd_path.is_file() and replay_target_sup > 0:
        per_src_cap = {
            "cooldown_s104_lean_formal": int(0.30 * replay_target_sup),
            "cooldown_s104_general_anchor": int(0.24 * replay_target_sup),
            "cooldown_s103_general_anchor": int(0.23 * replay_target_sup),
            "cooldown_s97_general_anchor": int(0.23 * replay_target_sup),
        }
        reservoirs: dict[str, list[dict[str, Any]]] = {k: [] for k in per_src_cap}
        cd_cands_ids: list[str] = []
        rng_res = random.Random(seed)
        seen_cd = Counter()
        with cd_path.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                o = json.loads(ln)
                src = str(o.get("source") or "")
                rid = str(o.get("root_id") or "")
                ids = o.get("input_ids") or []
                if (
                    rid not in arm_b_ids
                    and src in ("cooldown_s104_general_anchor", "cooldown_s103_general_anchor", "cooldown_s104_lean_formal")
                    and len(ids) <= 2048
                ):
                    cd_cands_ids.append(rid)
                if src not in per_src_cap:
                    continue
                if rid in arm_b_ids:
                    rej["replay_arm_b_blocked"] += 1
                    continue
                if len(ids) > max_replay_seq_len or len(ids) < 32:
                    rej["replay_len_out_of_bounds"] += 1
                    continue
                seen_cd[src] += 1
                k_max = 180
                res = reservoirs[src]
                if len(res) < k_max:
                    res.append(o)
                else:
                    j = rng_res.randrange(seen_cd[src])
                    if j < k_max:
                        res[j] = o
        rng_cd = random.Random(20261226)
        rng_cd.shuffle(cd_cands_ids)
        cd_200 = set(cd_cands_ids[:200])

        for src, rows_r in sorted(reservoirs.items()):
            cap = per_src_cap[src]
            acc = 0
            fam = "replay_lean_formal" if "lean_formal" in src else "replay_general_lang"
            for i, r in enumerate(rows_r):
                if acc >= cap:
                    break
                rid = str(r["root_id"])
                if rid in cd_200:
                    rej["replay_cooldown_200_blocked"] += 1
                    continue
                ids = [int(x) for x in r["input_ids"]]
                mask = [int(m) for m in r["loss_mask"]]
                ns = int(sum(1 for m in mask if m))
                if ns <= 0:
                    continue
                dec = tok.decode(ids, skip_special_tokens=False)
                sy, us, asst, msgs = _split_chat_from_decoded(dec)
                ok = _admit(
                    item_id=f"rep:{src[9:]}:{i}",
                    root_id=rid,
                    project_id="",
                    app_scope="replay_anchor",
                    family=fam,
                    source=src,
                    rtr_lane="replay_anchor",
                    license_tag="old_replay_cleared_cooldown",
                    is_replay=True,
                    split="train",
                    input_ids=ids,
                    loss_mask=mask,
                    system_text=sy,
                    user_text=us,
                    assistant_text=asst,
                    messages=msgs,
                    decoded_from_token_ids=True,
                    dedup_on_root=False,
                )
                if ok:
                    acc += ns

    # Shuffle both exports in lockstep
    order = list(range(len(records_aleph)))
    random.Random(seed).shuffle(order)
    records_aleph = [records_aleph[i] for i in order]
    records_chat = [records_chat[i] for i in order]

    # Write matched packs (plain JSONL + gzipped check for size)
    out_dir.mkdir(parents=True, exist_ok=True)
    aleph_path = out_dir / "dg_goose_sft_pack_v1_aleph.jsonl"
    chat_path = out_dir / "dg_goose_sft_pack_v1_chat.jsonl"
    with aleph_path.open("w", encoding="utf-8", newline="\n") as fa:
        for row in records_aleph:
            fa.write(json.dumps(row, separators=(",", ":")) + "\n")
    with chat_path.open("w", encoding="utf-8", newline="\n") as fc:
        for row in records_chat:
            fc.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    # Also write compact gzipped copies for easy <=100 MB transfer
    aleph_gz = out_dir / "dg_goose_sft_pack_v1_aleph.jsonl.gz"
    chat_gz = out_dir / "dg_goose_sft_pack_v1_chat.jsonl.gz"
    with aleph_path.open("rb") as src_f, gzip.open(aleph_gz, "wb", compresslevel=6) as dst_f:
        for chunk in iter(lambda: src_f.read(1 << 20), b""):
            dst_f.write(chunk)
    with chat_path.open("rb") as src_f, gzip.open(chat_gz, "wb", compresslevel=6) as dst_f:
        for chunk in iter(lambda: src_f.read(1 << 20), b""):
            dst_f.write(chunk)

    total_sup = sum(r["n_sup"] for r in records_aleph)
    total_tok = sum(r["n_tokens"] for r in records_aleph)
    replay_sup = sum(r["n_sup"] for r in records_aleph if r["is_replay"])
    unique_roots = len({r["root_id"] for r in records_aleph})
    task_roots = len({r["root_id"] for r in records_aleph if not r["is_replay"]})

    # Post-write leak assertions
    leak_ids = sum(1 for r in records_aleph if r["root_id"] in blocked_ids or r["root_id"] in cd_200 or r["root_id"] in arm_b_ids)
    assert leak_ids == 0, f"FAIL-CLOSED: detected {leak_ids} leaked blocklisted IDs!"

    # Scrub check on manifests/outputs note: chat JSONL might contain synthetic workspace names only
    pack_manifest = {
        "schema": PACK_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "tokenizer_label": tokenizer_dir.name,
        "max_task_seq_len": max_task_seq_len,
        "max_replay_seq_len": max_replay_seq_len,
        "target_replay_frac": replay_target_frac,
        "total_rows": len(records_aleph),
        "unique_roots": unique_roots,
        "unique_task_roots": task_roots,
        "total_tokens": total_tok,
        "total_supervised_tokens": total_sup,
        "task_supervised_tokens": total_sup - replay_sup,
        "replay_supervised_tokens": replay_sup,
        "actual_replay_sup_frac": round(replay_sup / max(1, total_sup), 4),
        "sup_token_repetition_factor": 1.0,
        "contains_pku": False,
        "contains_hold_rows": False,
        "contains_eval_only_rows": False,
        "contains_sealed_splits": False,
        "leak_overlap_count": leak_ids,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "by_app_scope": {
            k: {
                "rows": int(scope_rows[k]),
                "sup_tokens": int(scope_sup[k]),
                "sup_frac": round(scope_sup[k] / max(1, total_sup), 4),
            }
            for k in sorted(scope_rows)
        },
        "by_source": {
            k: {
                "rows": int(source_rows[k]),
                "sup_tokens": int(source_sup[k]),
                "sup_frac": round(source_sup[k] / max(1, total_sup), 4),
            }
            for k in sorted(source_rows)
        },
        "by_rtr_lane_sup_tokens": dict(sorted(lane_sup.items())),
        "by_family_rows": dict(sorted(family_rows.items())),
        "artifacts": {
            p.name: {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}
            for p in (aleph_path, chat_path, aleph_gz, chat_gz)
        },
    }

    exclusion_audit = {
        "schema": "dg_goose_sft_pack_exclusion_audit.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "eval_blocklist_sizes": {
            "blocked_ids_total": len(blocked_ids),
            "pg_rws_eval_roots": len(pg_eval_roots),
            "pg_rws_eval_projects": len(pg_eval_projs),
            "evsuite01_ids": len(evsuite_ids),
            "blocked_prompts_total": len(blocked_prompts),
            "cooldown_disjoint_200": len(cd_200),
            "arm_b_replay_ids": len(arm_b_ids),
        },
        "row_rejection_counts": dict(sorted(rej.items())),
        "leak_overlap_count": leak_ids,
        "notes": [
            "pg-rws-{01,02,03} dev/sealed/held_out/test/former_latter_diag excluded by both root_id and project_id.",
            "goose-03 admitted_recovery_traces.jsonl skipped because it contains summary records without original user prompts/tool outputs.",
            "r6_pku_swapped_train_only.jsonl excluded for contains_pku=false hygiene.",
            "All task rows included at 1.0x unique (zero artificial oversampling).",
        ],
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    pm_path = report_dir / "pack_manifest.json"
    ea_path = report_dir / "exclusion_audit.json"
    pm_path.write_text(json.dumps(pack_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ea_path.write_text(json.dumps(exclusion_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Compact Markdown REPORT.md (zero local paths!)
    lines = [
        "# DataGoblin Goose + Pocket Goblin + PocketTl0n SFT Pack (`dg-goose-sft-pack-v1`)",
        "",
        f"- **Tokenizer:** `{tokenizer_dir.name}` (`max_task_seq_len={max_task_seq_len}`, `max_replay_seq_len={max_replay_seq_len}`)",
        f"- **Total rows:** `{pack_manifest['total_rows']}` (`{pack_manifest['unique_task_roots']}` unique task roots, `1.0x` unique — zero task oversampling)",
        f"- **Total tokens / supervised tokens:** `{total_tok:,}` / **`{total_sup:,}`** (`{total_sup - replay_sup:,}` task + `{replay_sup:,}` replay = **`{pack_manifest['actual_replay_sup_frac']*100:.1f}%`** replay)",
        "- **Hygiene:** `contains_pku=false`, `contains_hold_rows=false`, `contains_eval_only_rows=false`, `contains_sealed_splits=false`, `leak_overlap_count=0`",
        "",
        "## Coverage by App Scope",
        "",
        "| App scope | Rows | Supervised tokens | Share |",
        "| --- | ---: | ---: | ---: |",
    ]
    for scope, info in pack_manifest["by_app_scope"].items():
        lines.append(f"| `{scope}` | {info['rows']:,} | {info['sup_tokens']:,} | {info['sup_frac']*100:.1f}% |")
    lines += [
        "",
        "## Coverage by Source",
        "",
        "| Source | Rows | Supervised tokens | Share |",
        "| --- | ---: | ---: | ---: |",
    ]
    for src, info in pack_manifest["by_source"].items():
        lines.append(f"| `{src}` | {info['rows']:,} | {info['sup_tokens']:,} | {info['sup_frac']*100:.1f}% |")
    lines += [
        "",
        "## Artifact SHA-256 Digests",
        "",
        "| File | Bytes | SHA-256 |",
        "| --- | ---: | --- |",
    ]
    for fn, info in pack_manifest["artifacts"].items():
        lines.append(f"| `{fn}` | {info['bytes']:,} | `{info['sha256']}` |")
    lines += [
        "",
        "## Replay / Build Command",
        "",
        "```bash",
        "CUDA_VISIBLE_DEVICES=\"\" python -m goose_pack.builder \\",
        "  --scratch-root <SCRATCH_ROOT> \\",
        "  --tokenizer-dir <ALEPH_TOKENIZER_DIR> \\",
        "  --out-dir <OUT_DIR> \\",
        "  --report-dir runs/dg-goose-sft-pack-v1",
        "```",
        "",
        "## Exclusion Audit Summary",
        "",
        f"- Eval blocklist IDs: `{len(blocked_ids):,}` (`pg-rws` eval roots `{len(pg_eval_roots):,}`, projects `{len(pg_eval_projs):,}`, `evsuite01` `{len(evsuite_ids):,}`)",
        f"- Cooldown disjoint 200 excluded: `{len(cd_200)}`, `arm_b_replay` excluded: `{len(arm_b_ids):,}`",
        f"- Rejections: `{json.dumps(dict(sorted(rej.items())), sort_keys=True)}`",
        "",
    ]
    rpt_path = report_dir / "REPORT.md"
    rpt_path.write_text("\n".join(lines), encoding="utf-8")

    # Self-scrub assertion on report files
    for p in (pm_path, ea_path, rpt_path):
        hits = _scrub_check_file(p)
        if hits:
            raise AssertionError(f"Scrub check failed ({hits} hits) on {p.name}")

    return pack_manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build dg-goose-sft-pack-v1 (CPU-only).")
    ap.add_argument("--scratch-root", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--report-dir", type=Path, default=Path("runs/dg-goose-sft-pack-v1"))
    ap.add_argument("--max-task-seq-len", type=int, default=4096)
    ap.add_argument("--max-replay-seq-len", type=int, default=2048)
    ap.add_argument("--replay-target-frac", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    manifest = build_pack(
        scratch_root=args.scratch_root,
        tokenizer_dir=args.tokenizer_dir,
        out_dir=args.out_dir,
        report_dir=args.report_dir,
        max_task_seq_len=args.max_task_seq_len,
        max_replay_seq_len=args.max_replay_seq_len,
        replay_target_frac=args.replay_target_frac,
        seed=args.seed,
    )
    print(json.dumps({k: manifest[k] for k in ("total_rows", "unique_task_roots", "total_supervised_tokens", "actual_replay_sup_frac", "leak_overlap_count", "elapsed_s")}, indent=2))
    print("BY_APP_SCOPE:", json.dumps(manifest["by_app_scope"], indent=2))
    print("ARTIFACTS:", json.dumps(manifest["artifacts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
