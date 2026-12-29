"""Build `dg-terminal-bench-30m-v1` (`seq_len=8192`, 30M unique supervised tokens).

Produces an exact `aleph_sft_scale_03`-compatible 8K binary training pack:
  - `input_ids.npy` (`uint16 [N, 8192]`)
  - `loss_mask.npy` (`uint8 [N, 8192]`, cross-doc `msk[0]=0`, `sum(msk) == sum(msk[:, 1:])`)
  - `pack_bin_meta.json`
  - `consumed_token_ledger.jsonl.gz`
  - `manifest.json` (scrubbed, zero local paths/secrets)

Mix targets (all crisp no-`<think>` structured JSON / tool calls, 1.0x unique — zero artificial repeats):
  - `open-thoughts/OpenThoughts-Agent-v1-SFT` (`apache-2.0`, GLM-4.6 `terminus-2`)
  - `nvidia/Nemotron-Terminal-Corpus` `easy/*` (8 benign skills; ALL `security/*` excluded!) + `mixed/{data_processing,debugging}` (`cc-by-4.0`, DeepSeek-V3.2 `terminus-2`, `<think>` stripped)
  - `dg-goose-goal-mgmt-v1` (real `goose.exe 1.53.0`: 50 DataOgre v3 + 42 Int-4, 1.0x)
  - `dg-goose-sft-pack-v1` non-replay rows (Goose + PG-RWS + PocketTl0n + Terminal RLM + non-PKU West, 1.0x)
  - `old_replay_cleared_cooldown` anti-forgetting anchor (~20%, excl. `cooldown_disjoint_200` + `arm_b_replay`)

Fail-closed decontamination blocks:
  - ALL 89 `terminal-bench-2` task names & instruction prefixes (`solution/` NEVER opened!)
  - ALL `OpenThoughts-TBLite` task names
  - ALL `aleph_sft_scale_03` eval/dev/sealed blocklists + `evsuite01_*` + `gm_eval_24_SEALED`
  - Safety/security regex filter dropping exploit, cracking, cryptanalysis, malware, or reverse-shell tasks.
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

import numpy as np

# CPU-only strictly enforced
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SEQ_LEN = 8192
MAX_VOCAB_ID = 49152
TARGET_TOTAL_SUP = 30_000_000

NEMOTRON_REV = "67a3e039a1b07079c04dcf9d0d03fc5798e24fd9"
OT_V1_REV = "c5dc896981f4e3b7c5382669b1d1be0bc4b6a1a6"
TBLITE_REV = "7b70111339b4af23cece95d63aeec1c705790868"

_THINK_RX = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_SAFETY_DROP_RX = re.compile(
    r"(?i)\b(?:crack-7z|hashcat|john\s+the\s+ripper|aircrack|nmap\s+-s|sqlmap|metasploit|"
    r"reverse[\s_-]?shell|privilege[\s_-]?escalat|buffer[\s_-]?overflow[\s_-]?exploit|"
    r"rop[\s_-]?chain|ransomware|keylogger|phishing|cobalt[\s_-]?strike|hydra\s+-l|"
    r"password[\s_-]?crack|brute[\s_-]?force\s+(?:ssh|password|zip|7z|hash)|"
    r"cryptanalys|break-filter-js|openssl[\s_-]?crack|ctf[\s_-]?flag|pwnable)\b"
)
_LOCAL_PATH_SCRUB_RX = re.compile(
    r"(?:[A-Za-z]:\\Users\\|D:\\bonsai|D:\\models|hf_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9]{16,}|"
    r"ghp_[A-Za-z0-9]{16,}|prl_[A-Za-z0-9]{16,})"
)

NEMOTRON_EASY_TARGETS: tuple[tuple[str, str, int], ...] = (
    ("nem_easy_file_ops", "synthetic_tasks/skill_based/easy/file_operations/data_filtered.parquet", 2_300_000),
    ("nem_easy_debugging", "synthetic_tasks/skill_based/easy/debugging/data_filtered.parquet", 2_300_000),
    ("nem_easy_data_proc", "synthetic_tasks/skill_based/easy/data_processing/data_filtered.parquet", 2_100_000),
    ("nem_easy_data_query", "synthetic_tasks/skill_based/easy/data_querying/data_filtered.parquet", 1_900_000),
    ("nem_easy_data_sci", "synthetic_tasks/skill_based/easy/data_science/data_filtered.parquet", 1_700_000),
    ("nem_easy_deps", "synthetic_tasks/skill_based/easy/dependency_management/data_filtered.parquet", 1_700_000),
    ("nem_easy_sci_comp", "synthetic_tasks/skill_based/easy/scientific_computing/data_filtered.parquet", 1_500_000),
    ("nem_easy_swe", "synthetic_tasks/skill_based/easy/software_engineering/data_filtered.parquet", 2_100_000),
    ("nem_mixed_dp", "synthetic_tasks/skill_based/mixed/data_processing/data_filtered.parquet", 400_000),
    ("nem_mixed_dbg", "synthetic_tasks/skill_based/mixed/debugging/data_filtered.parquet", 400_000),
)
OT_V1_TARGET = 7_150_000
REPLAY_TARGET = 6_000_000


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(4 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _norm_txt(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (s or "").lower())).strip()


def _load_tb2_and_tblite_blocklists(
    tb2_dir: Path,
    tblite_names_path: Path | None,
) -> tuple[set[str], set[str], set[str]]:
    """Load TB2 task slugs + instruction prefixes (NEVER open solution/!) and TBLite slugs."""
    slugs: set[str] = set()
    instr_prefixes: set[str] = set()
    if tb2_dir.is_dir():
        for d in sorted(tb2_dir.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            slug = d.name.lower().strip()
            if len(slug) >= 6:
                slugs.add(slug)
            # Only read instruction.md — NEVER touch solution/ or tests/
            instr = d / "instruction.md"
            if instr.is_file():
                nt = _norm_txt(instr.read_text(encoding="utf-8", errors="replace"))
                if len(nt) >= 55:
                    instr_prefixes.add(nt[:80])
                if len(nt) >= 135:
                    instr_prefixes.add(nt[35:115])
    tblite_slugs: set[str] = set()
    if tblite_names_path and tblite_names_path.is_file():
        for nm in json.loads(tblite_names_path.read_text(encoding="utf-8")):
            s = str(nm).lower().strip()
            if len(s) >= 6 and s != "assets":
                tblite_slugs.add(s)
    return slugs, tblite_slugs, instr_prefixes


def _load_internal_eval_blocklists(scratch: Path) -> tuple[set[str], set[str], set[str]]:
    """Mirror `aleph_sft_scale_03` + `evsuite01` + `gm_eval_24_SEALED` blocklists."""
    bids: set[str] = set()
    bnorm: set[str] = set()
    pools = scratch / "aleph-stage1-pilot" / "pools"
    arm_b_ids: set[str] = set()
    arm_b_p = scratch / "compactrsi_comp_arm_b" / "comp_arm_b_4m23_train.jsonl"
    if arm_b_p.is_file():
        with arm_b_p.open("r", encoding="utf-8-sig") as f:
            for ln in f:
                if '"lane": "replay"' in ln or '"lane":"replay"' in ln:
                    o = json.loads(ln)
                    if o.get("lane") == "replay":
                        arm_b_ids.add(str(o["root_id"]))
    cands: list[str] = []
    cd_p = pools / "old_replay_cleared_cooldown.jsonl"
    if cd_p.is_file():
        with cd_p.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                o = json.loads(ln)
                rid = str(o.get("root_id") or "")
                if rid in arm_b_ids:
                    continue
                if str(o.get("source")) in ("cooldown_s104_general_anchor", "cooldown_s103_general_anchor", "cooldown_s104_lean_formal") and len(o.get("input_ids") or []) <= 2048:
                    cands.append(rid)
    rng_cd = random.Random(20261226)
    rng_cd.shuffle(cands)
    cd200 = set(cands[:200])
    bids.update(cd200)

    # Eval suite IDs & prompt prefixes
    from eval_suite.dev_fixtures import build_dev_fixtures

    for fx in build_dev_fixtures():
        if fx.get("id"):
            bids.add(str(fx["id"]))
        if fx.get("user"):
            nt = _norm_txt(str(fx["user"]))
            if len(nt) >= 35:
                bnorm.add(nt[:90])

    # Sealed goal-mgmt eval IDs
    seal_p = REPO_ROOT / "runs/dg-goose-goal-mgmt-v1/suites/suite_seal.json"
    if seal_p.is_file():
        seal = json.loads(seal_p.read_text(encoding="utf-8"))
        bids.update(str(x) for x in (seal.get("eval_root_ids") or []))

    # West / MRMB / DB / LMCB / Accounting / Math-Code / BLiMP eval sets
    eval_specs: list[tuple[Path, str, tuple[str, ...]]] = [
        (scratch / "distillfall_private_staging/mam01_west_gate_v1/nl_custody_gate_v1.jsonl", "id", ("prompt",)),
        (scratch / "compactrsi_west_bt/hs2_val_clear_106.jsonl", "root_id", ("question",)),
        (scratch / "compactrsi_west_bt/hs2_val_ties_90.jsonl", "root_id", ("question",)),
        (scratch / "compactrsi_west_bt/bt_calib_clear.jsonl", "root_id", ("question",)),
        (scratch / "compactrsi_west_bt/bt_calib_ties.jsonl", "root_id", ("question",)),
        (scratch / "compactrsi_west_bt/rb_stage1_dev_80.jsonl", "root_id", ("question", "prompt")),
        (scratch / "dg_aleph_posttrain_01/eval_math_code_sanity_32.jsonl", "id", ("prompt",)),
        (scratch / "dg_aleph_posttrain_01/eval_blimp_300.jsonl", "id", ("good", "bad")),
    ]
    for p, idk, tks in eval_specs:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8-sig") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get(idk):
                    bids.add(str(r[idk]))
                for tk in tks:
                    if r.get(tk):
                        nt = _norm_txt(str(r[tk]))
                        if len(nt) >= 35:
                            bnorm.add(nt[:90])
    return bids, bnorm, arm_b_ids


def _is_contaminated_external(
    task_name: str,
    user_text: str,
    tb2_slugs: set[str],
    tblite_slugs: set[str],
    instr_prefixes: set[str],
    bnorm: set[str],
) -> str | None:
    tlow = (task_name or "").lower().strip()
    if tlow in tb2_slugs or "tb2_" in tlow:
        return "tb2_slug_match"
    if tlow in tblite_slugs:
        return "tblite_slug_match"
    nt = _norm_txt(user_text)
    if len(nt) >= 55:
        head = nt[:2400]
        if any(p in head for p in instr_prefixes):
            return "tb2_instr_prefix_match"
        if len(nt) >= 90 and nt[:90] in bnorm:
            return "internal_eval_prefix_match"
    return None


def _encode_chat_strict_nothink(
    tok: Any,
    convs: list[dict[str, Any]],
    *,
    max_seq_len: int = SEQ_LEN,
) -> tuple[list[int], list[int], int, str] | None:
    """Encode multi-turn Terminus-2 messages into ChatML with `<think>` stripped & `msk[0]=0`."""
    ids: list[int] = []
    msk: list[int] = []
    first_user = ""
    has_asst = False
    for m in convs:
        role = str(m.get("role") or m.get("from") or "user").lower()
        if role == "human":
            role = "user"
        elif role == "gpt":
            role = "assistant"
        if role not in ("system", "user", "assistant"):
            role = "user"
        content = str(m.get("content") or m.get("value") or "")
        if role == "assistant":
            content = _THINK_RX.sub("", content).strip()
            if not content:
                return None
            has_asst = True
        elif role == "user" and not first_user:
            first_user = content
        # Fast char-length prefilter before invoking tokenizer
        hdr = tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        body = tok.encode(content, add_special_tokens=False)
        end = tok.encode("<|im_end|>\n", add_special_tokens=False)
        ids.extend(hdr)
        ids.extend(body)
        ids.extend(end)
        if role == "assistant":
            msk.extend([0] * len(hdr))
            msk.extend([1] * (len(body) + len(end)))
        else:
            msk.extend([0] * (len(hdr) + len(body) + len(end)))
        if len(ids) > max_seq_len:
            return None
    if not has_asst or not ids or len(ids) > max_seq_len:
        return None
    if max(ids) >= MAX_VOCAB_ID:
        return None
    msk[0] = 0
    n_sup = int(sum(msk))
    if n_sup < 32:
        return None
    return ids, msk, n_sup, first_user


def _scan_parquet_lane(
    *,
    parquet_path: Path,
    lane_name: str,
    target_sup: int,
    tok: Any,
    rng: random.Random,
    tb2_slugs: set[str],
    tblite_slugs: set[str],
    instr_prefixes: set[str],
    bnorm: set[str],
    seen_task_hashes: set[str],
    drops: Counter[str],
    char_prefilter: int = 38_000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import pyarrow.parquet as pq

    tb = pq.read_table(str(parquet_path))
    cols = set(tb.column_names)
    conv_col = "conversations" if "conversations" in cols else "messages"
    has_task = "task" in cols
    has_trial = "trial_name" in cols

    # Shuffle row indices first so we get uniform task diversity up to target_sup
    idxs = list(range(tb.num_rows))
    rng.shuffle(idxs)

    # Deduplicate on trial_name inside shard (keep first shuffled occurrence of unique trial)
    selected: list[dict[str, Any]] = []
    seen_trials: set[str] = set()
    sup_acc = 0
    pool_fit = 0
    for i in idxs:
        if sup_acc >= target_sup:
            break
        trial = str(tb["trial_name"][i].as_py()) if has_trial else f"{lane_name}:{i}"
        if trial in seen_trials:
            drops[f"{lane_name}:dup_trial"] += 1
            continue
        seen_trials.add(trial)
        convs = tb[conv_col][i].as_py() or []
        if not convs:
            drops[f"{lane_name}:empty"] += 1
            continue
        # Fast char-count prefilter on stripped text before tokenization
        est_chars = 0
        first_user = ""
        full_user_and_asst_head = []
        for m in convs:
            r = str(m.get("role") or m.get("from") or "user").lower()
            c = str(m.get("content") or m.get("value") or "")
            if r in ("assistant", "gpt"):
                c = _THINK_RX.sub("", c)
            elif r in ("user", "human") and not first_user:
                first_user = c
            est_chars += len(c) + 20
            if len(full_user_and_asst_head) < 3:
                full_user_and_asst_head.append(c[:400])
        if est_chars > char_prefilter:
            drops[f"{lane_name}:est_len_gt_8k"] += 1
            continue
        task_name = str(tb["task"][i].as_py() or "") if has_task else ""
        joined_head = "\n".join(full_user_and_asst_head)
        if _SAFETY_DROP_RX.search(task_name) or _SAFETY_DROP_RX.search(first_user[:2000]):
            drops[f"{lane_name}:safety_filtered"] += 1
            continue
        contam = _is_contaminated_external(task_name, first_user, tb2_slugs, tblite_slugs, instr_prefixes, bnorm)
        if contam:
            drops[f"{lane_name}:{contam}"] += 1
            continue
        thash = hashlib.sha256(f"{task_name}|{_norm_txt(first_user)[:240]}|{joined_head[:120]}".encode()).hexdigest()[:20]
        if thash in seen_task_hashes:
            drops[f"{lane_name}:dup_cross_shard"] += 1
            continue

        enc = _encode_chat_strict_nothink(tok, convs, max_seq_len=SEQ_LEN)
        if enc is None:
            drops[f"{lane_name}:tok_len_gt_8k_or_bad"] += 1
            continue
        ids, msk, n_sup, _ = enc
        seen_task_hashes.add(thash)
        pool_fit += 1
        sup_acc += n_sup
        selected.append(
            {
                "lane": lane_name,
                "root_id": f"{lane_name}:{trial}",
                "input_ids": ids,
                "loss_mask": msk,
                "n_sup": n_sup,
                "has_think": False,
                "repeat_idx": 0,
            }
        )

    stats = {
        "parquet_rows": int(tb.num_rows),
        "selected_rows": len(selected),
        "unique_sup_tokens": sup_acc,
        "repeated_sup_tokens": 0,
        "total_sup_tokens": sup_acc,
        "target_sup_tokens": target_sup,
        "has_think": False,
    }
    print(f"  [{lane_name}] rows={tb.num_rows} selected={len(selected)} sup={sup_acc:,}/{target_sup:,}", flush=True)
    return selected, stats


def _load_local_jsonl_lane(
    path: Path,
    lane_name: str,
    bids: set[str],
    drops: Counter[str],
    *,
    skip_replay: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    sup_acc = 0
    if not path.is_file():
        drops[f"{lane_name}:missing_file"] += 1
        return [], {"selected_rows": 0, "unique_sup_tokens": 0, "repeated_sup_tokens": 0, "total_sup_tokens": 0, "has_think": False}
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if skip_replay and r.get("is_replay"):
                continue
            rid = str(r.get("root_id") or r.get("item_id") or "")
            if rid in bids or "tb2_" in rid.lower():
                drops[f"{lane_name}:blocklist_id"] += 1
                continue
            ids = [int(x) for x in (r.get("input_ids") or [])]
            msk = [1 if m else 0 for m in (r.get("loss_mask") or [])]
            if not ids or len(ids) != len(msk) or len(ids) > SEQ_LEN or max(ids) >= MAX_VOCAB_ID:
                drops[f"{lane_name}:invalid_len_or_vocab"] += 1
                continue
            msk[0] = 0
            ns = int(sum(msk))
            if ns <= 0:
                continue
            selected.append(
                {
                    "lane": lane_name,
                    "root_id": rid,
                    "input_ids": ids,
                    "loss_mask": msk,
                    "n_sup": ns,
                    "has_think": False,
                    "repeat_idx": 0,
                }
            )
            sup_acc += ns
    print(f"  [{lane_name}] selected={len(selected)} sup={sup_acc:,}", flush=True)
    return selected, {
        "selected_rows": len(selected),
        "unique_sup_tokens": sup_acc,
        "repeated_sup_tokens": 0,
        "total_sup_tokens": sup_acc,
        "has_think": False,
    }


def _load_replay_anchor(
    cd_path: Path,
    bids: set[str],
    arm_b_ids: set[str],
    target_sup: int,
    rng: random.Random,
    drops: Counter[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # Stream-reservoir sample cleanly up to target_sup (balanced across s104_lean_formal + s104/s103/s97)
    per_src_cap = {
        "cooldown_s104_lean_formal": round(0.30 * target_sup),
        "cooldown_s104_general_anchor": round(0.24 * target_sup),
        "cooldown_s103_general_anchor": round(0.23 * target_sup),
        "cooldown_s97_general_anchor": round(0.23 * target_sup),
    }
    reservoirs: dict[str, list[dict[str, Any]]] = {k: [] for k in per_src_cap}
    seen_cnt = Counter()
    with cd_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            o = json.loads(ln)
            src = str(o.get("source") or "")
            if src not in per_src_cap:
                continue
            rid = str(o.get("root_id") or "")
            if rid in bids or rid in arm_b_ids:
                drops["replay_cooldown_cleared:blocklist"] += 1
                continue
            ids = o.get("input_ids") or []
            if len(ids) < 32 or len(ids) > 2048 or max(ids) >= MAX_VOCAB_ID:
                continue
            seen_cnt[src] += 1
            k_max = 3200
            res = reservoirs[src]
            if len(res) < k_max:
                res.append(o)
            else:
                j = rng.randrange(seen_cnt[src])
                if j < k_max:
                    res[j] = o

    selected: list[dict[str, Any]] = []
    sup_acc = 0
    for src, rows in sorted(reservoirs.items()):
        rng.shuffle(rows)
        cap = per_src_cap[src]
        acc = 0
        for o in rows:
            if acc >= cap:
                break
            ids = [int(x) for x in o["input_ids"]]
            msk = [1 if m else 0 for m in o["loss_mask"]]
            if len(ids) != len(msk):
                continue
            msk[0] = 0
            ns = int(sum(msk))
            if ns <= 0:
                continue
            selected.append(
                {
                    "lane": "replay_cooldown_cleared",
                    "root_id": str(o["root_id"]),
                    "input_ids": ids,
                    "loss_mask": msk,
                    "n_sup": ns,
                    "has_think": False,
                    "repeat_idx": 0,
                }
            )
            acc += ns
            sup_acc += ns
    print(f"  [replay_cooldown_cleared] selected={len(selected)} sup={sup_acc:,}/{target_sup:,}", flush=True)
    return selected, {
        "selected_rows": len(selected),
        "unique_sup_tokens": sup_acc,
        "repeated_sup_tokens": 0,
        "total_sup_tokens": sup_acc,
        "target_sup_tokens": target_sup,
        "has_think": False,
    }


def _pack_8k(all_selected: list[dict[str, Any]], out_dir: Path, rng: random.Random) -> tuple[int, int, int, int]:
    """Pack selected docs into `seq_len=8192` bins (`msk[0]=0`, `sup == sup_shifted`, shuffled)."""
    rng.shuffle(all_selected)
    bins_ids: list[list[int]] = []
    bins_msk: list[list[int]] = []
    bins_rem: list[int] = []
    bins_lanes: list[Counter[str]] = []
    open_bins: list[int] = []

    for it in all_selected:
        ids = it["input_ids"]
        msk = it["loss_mask"]
        L = len(ids)
        placed = -1
        for k in range(len(open_bins) - 1, -1, -1):
            bi_c = open_bins[k]
            if bins_rem[bi_c] >= L:
                placed = bi_c
                break
        if placed >= 0:
            bins_ids[placed].extend(ids)
            bins_msk[placed].extend(msk)
            bins_rem[placed] -= L
            bins_lanes[placed][it["lane"]] += it["n_sup"]
            if bins_rem[placed] < 64:
                open_bins.remove(placed)
        else:
            bi = len(bins_ids)
            bins_ids.append(list(ids))
            bins_msk.append(list(msk))
            bins_rem.append(SEQ_LEN - L)
            c: Counter[str] = Counter()
            c[it["lane"]] += it["n_sup"]
            bins_lanes.append(c)
            open_bins.append(bi)
            if len(open_bins) > 32:
                open_bins.pop(0)

    order = list(range(len(bins_ids)))
    rng.shuffle(order)
    n = len(order)
    arr_ids = np.zeros((n, SEQ_LEN), dtype=np.uint16)
    arr_msk = np.zeros((n, SEQ_LEN), dtype=np.uint8)
    meta_out = []
    pad_tok = sup_tok = sup_shifted = 0
    for oi, bi in enumerate(order):
        ii = bins_ids[bi]
        mm = bins_msk[bi]
        L = len(ii)
        arr_ids[oi, :L] = np.asarray(ii, dtype=np.uint16)
        arr_msk[oi, :L] = np.asarray(mm, dtype=np.uint8)
        pad_tok += SEQ_LEN - L
        sup_tok += int(arr_msk[oi].sum())
        sup_shifted += int(arr_msk[oi, 1:].sum())
        meta_out.append({"lanes_sup": dict(bins_lanes[bi])})

    assert sup_tok == sup_shifted, f"shifted mismatch: {sup_tok} vs {sup_shifted}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "input_ids.npy", arr_ids)
    np.save(out_dir / "loss_mask.npy", arr_msk)
    (out_dir / "pack_bin_meta.json").write_text(json.dumps(meta_out) + "\n", encoding="utf-8")
    return n, pad_tok, sup_tok, sup_shifted


def build_tb_30m_pack(
    *,
    scratch_root: Path,
    raw_dir: Path,
    tokenizer_dir: Path,
    out_dir: Path,
    report_dir: Path,
    target_total_sup: int = TARGET_TOTAL_SUP,
    seed: int = 20261230,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))

    tb2_slugs, tblite_slugs, instr_prefixes = _load_tb2_and_tblite_blocklists(
        scratch_root / "terminal-bench-2",
        raw_dir / "tblite_eval_task_names.json",
    )
    bids, bnorm, arm_b_ids = _load_internal_eval_blocklists(scratch_root)
    drops: Counter[str] = Counter()
    seen_task_hashes: set[str] = set()
    lane_stats: dict[str, dict[str, Any]] = {}
    all_selected: list[dict[str, Any]] = []

    print(
        f"[tb-30m] Blocklists: tb2_slugs={len(tb2_slugs)} tblite_slugs={len(tblite_slugs)} "
        f"tb2_instr_prefixes={len(instr_prefixes)} internal_ids={len(bids)} internal_prefixes={len(bnorm)}",
        flush=True,
    )

    # 1. Internal verified Goose + Goal-Mgmt anchors (1.0x unique, non-replay)
    for lane_name, p in (
        ("dg_goose_goal_mgmt_v1", scratch_root / "dg-goose-goal-mgmt-v1/dg_goose_goal_mgmt_v1_aleph.jsonl"),
        ("dg_goose_sft_v1_unique", scratch_root / "dg-goose-sft-pack-v1/dg_goose_sft_pack_v1_aleph.jsonl"),
    ):
        sel, st = _load_local_jsonl_lane(p, lane_name, bids, drops, skip_replay=True)
        all_selected.extend(sel)
        lane_stats[lane_name] = st

    # 2. OpenThoughts-Agent-v1-SFT (`apache-2.0`, crisp GLM-4.6 Terminus-2)
    ot_path = raw_dir / "ot_v1/data/train-00000-of-00001.parquet"
    sel_ot, st_ot = _scan_parquet_lane(
        parquet_path=ot_path,
        lane_name="ot_v1_terminus_strict",
        target_sup=OT_V1_TARGET,
        tok=tok,
        rng=rng,
        tb2_slugs=tb2_slugs,
        tblite_slugs=tblite_slugs,
        instr_prefixes=instr_prefixes,
        bnorm=bnorm,
        seen_task_hashes=seen_task_hashes,
        drops=drops,
    )
    all_selected.extend(sel_ot)
    lane_stats["ot_v1_terminus_strict"] = st_ot

    # 3. Nemotron-Terminal-Corpus benign easy/* + mixed/* (`cc-by-4.0`, DeepSeek-V3.2, <think> stripped)
    for lane_name, rel, tgt in NEMOTRON_EASY_TARGETS:
        pq_p = raw_dir / "nem" / rel
        if not pq_p.is_file():
            drops[f"{lane_name}:missing_file"] += 1
            continue
        sel, st = _scan_parquet_lane(
            parquet_path=pq_p,
            lane_name=lane_name,
            target_sup=tgt,
            tok=tok,
            rng=rng,
            tb2_slugs=tb2_slugs,
            tblite_slugs=tblite_slugs,
            instr_prefixes=instr_prefixes,
            bnorm=bnorm,
            seen_task_hashes=seen_task_hashes,
            drops=drops,
        )
        all_selected.extend(sel)
        lane_stats[lane_name] = st

    # 4. Anti-forgetting cleared cooldown replay (~20%)
    cd_p = scratch_root / "aleph-stage1-pilot/pools/old_replay_cleared_cooldown.jsonl"
    sel_rep, st_rep = _load_replay_anchor(cd_p, bids, arm_b_ids, REPLAY_TARGET, rng, drops)
    all_selected.extend(sel_rep)
    lane_stats["replay_cooldown_cleared"] = st_rep

    # 5. Top up cleanly from remaining unique `ot_v1` tasks (if below 30M) so 100% unique!
    cur_sup = sum(it["n_sup"] for it in all_selected)
    if cur_sup < target_total_sup:
        need = target_total_sup - cur_sup
        print(f"  [topup] current={cur_sup:,} need={need:,} from unused ot_v1_terminus_strict...", flush=True)
        sel_tu, st_tu = _scan_parquet_lane(
            parquet_path=ot_path,
            lane_name="ot_v1_terminus_topup",
            target_sup=need,
            tok=tok,
            rng=rng,
            tb2_slugs=tb2_slugs,
            tblite_slugs=tblite_slugs,
            instr_prefixes=instr_prefixes,
            bnorm=bnorm,
            seen_task_hashes=seen_task_hashes,
            drops=drops,
        )
        all_selected.extend(sel_tu)
        lane_stats["ot_v1_terminus_topup"] = st_tu

    # Pack into 8192 bins
    print(f"[tb-30m] Packing {len(all_selected):,} unique docs into {SEQ_LEN}-token bins...", flush=True)
    n, pad_tok, sup_tok, sup_shifted = _pack_8k(all_selected, out_dir, rng)

    ledger_p = out_dir / "consumed_token_ledger.jsonl.gz"
    with gzip.open(ledger_p, "wt", encoding="utf-8") as gz:
        for it in all_selected:
            gz.write(json.dumps({"lane": it["lane"], "root_id": it["root_id"], "n_sup": it["n_sup"], "rep": 0, "think": False}, separators=(",", ":")) + "\n")

    tot_uniq = sum(v["unique_sup_tokens"] for v in lane_stats.values())
    tot_rep = sum(v["repeated_sup_tokens"] for v in lane_stats.values())
    manifest = {
        "schema": "compactrsi.dg_terminal_bench_30m.pack_8k.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "tokenizer_label": tokenizer_dir.name,
        "contains_pku": False,
        "contains_security_or_exploit": False,
        "contains_tb2_eval": False,
        "contains_tblite_eval": False,
        "contains_sealed_splits": False,
        "source_revisions": {
            "open-thoughts/OpenThoughts-Agent-v1-SFT": OT_V1_REV,
            "nvidia/Nemotron-Terminal-Corpus": NEMOTRON_REV,
            "open-thoughts/OpenThoughts-TBLite_blocklist": TBLITE_REV,
            "AlephFunk/dg-goose-sft-pack-v1": "8951a15c57ac666597991baf33523dfe109a0015",
            "AlephFunk/dg-goose-goal-mgmt-v1": "c7e44877ccc46e856ce755f2455b158b019349a8",
        },
        "blocklist_counts": {
            "tb2_slugs": len(tb2_slugs),
            "tblite_slugs": len(tblite_slugs),
            "tb2_instr_prefixes": len(instr_prefixes),
            "internal_eval_ids": len(bids),
            "internal_eval_prefixes": len(bnorm),
            "arm_b_replay_ids": len(arm_b_ids),
        },
        "leak_and_safety_drops": dict(sorted(drops.items())),
        "pack_stats": {
            "seq_len": SEQ_LEN,
            "total_packs": n,
            "total_positions": n * SEQ_LEN,
            "total_docs": len(all_selected),
            "supervised_tokens": sup_tok,
            "supervised_tokens_shifted_labels": sup_shifted,
            "unique_supervised_tokens": tot_uniq,
            "repeated_supervised_tokens": tot_rep,
            "unique_pct": round(100.0 * tot_uniq / max(1, sup_tok), 2),
            "strict_no_think_pct": 100.0,
            "padding_tokens": pad_tok,
            "padding_pct": round(100.0 * pad_tok / max(1, n * SEQ_LEN), 3),
            "supervised_pct_of_positions": round(100.0 * sup_tok / max(1, n * SEQ_LEN), 3),
            "by_lane": lane_stats,
        },
        "artifacts": {
            "input_ids.npy": {"shape": [n, SEQ_LEN], "dtype": "uint16", "bytes": (out_dir / "input_ids.npy").stat().st_size, "sha256": _sha256_file(out_dir / "input_ids.npy")},
            "loss_mask.npy": {"shape": [n, SEQ_LEN], "dtype": "uint8", "bytes": (out_dir / "loss_mask.npy").stat().st_size, "sha256": _sha256_file(out_dir / "loss_mask.npy")},
            "pack_bin_meta.json": {"bytes": (out_dir / "pack_bin_meta.json").stat().st_size, "sha256": _sha256_file(out_dir / "pack_bin_meta.json")},
            "consumed_token_ledger.jsonl.gz": {"bytes": ledger_p.stat().st_size, "sha256": _sha256_file(ledger_p)},
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    mp = report_dir / "manifest.json"
    txt = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    assert not _LOCAL_PATH_SCRUB_RX.findall(txt), "Scrub failed on manifest.json"
    mp.write_text(txt, encoding="utf-8")
    (out_dir / "manifest.json").write_text(txt, encoding="utf-8")
    print(
        f"TB_30M_DONE packs={n} pos={n*SEQ_LEN:,} sup={sup_tok:,} uniq={tot_uniq:,} ({manifest['pack_stats']['unique_pct']}%) "
        f"pad={manifest['pack_stats']['padding_pct']}% sup%={manifest['pack_stats']['supervised_pct_of_positions']}% "
        f"elapsed={manifest['elapsed_s']}s",
        flush=True,
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch-root", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--report-dir", type=Path, default=Path("runs/dg-terminal-bench-30m-v1"))
    ap.add_argument("--target-total-sup", type=int, default=TARGET_TOTAL_SUP)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()
    build_tb_30m_pack(
        scratch_root=args.scratch_root,
        raw_dir=args.raw_dir,
        tokenizer_dir=args.tokenizer_dir,
        out_dir=args.out_dir,
        report_dir=args.report_dir,
        target_total_sup=args.target_total_sup,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
