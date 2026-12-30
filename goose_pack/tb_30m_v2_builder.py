"""Build `dg-terminal-bench-30m-v2` (`seq_len=8192`, 30M sup tok, EXACT `<tool_call>` schema + 70% skill replay).

Fixes BOTH measured bugs that caused `aleph_sft_scale_04` to regress `scale_03_30m`
(`practice_dev_14` 10/14 -> 0/14, `account_inky` 7/8 -> 2/8, `mrmb` 15/18 -> 6/18,
`distillbench` 4/16 -> 0/16, `nl_custody` 43/80 -> 35/80, `hs2_clear` 23/64 -> 14/64):

  1. **Protocol + EOS length normalization:**
     Converts `terminus-2` JSON (`{"analysis":...,"plan":...,"commands":[{"keystrokes":...}]}`)
     from `OpenThoughts-Agent-v1-SFT` (`apache-2.0`) and benign `Nemotron-Terminal-Corpus`
     (`cc-by-4.0`, `security/*` excluded) into Aleph's exact deployment `<tool_call>` schema
     (`FIXED_BASH_SYSTEM_PROMPT`, `<tool_call>{"name":"bash","arguments":{"cmd":"..."}}</tool_call>`,
     `<tool_response>{"rc":...,"stdout":"...","stderr":"","blocked":false}</tool_response>`,
     `DONE: <concise summary>`). Enforces `<= 240` tokens per assistant turn (well inside `max_new=256`!)
     and asserts ZERO `keystrokes` / `task_complete` / `"analysis":` leaks.
  2. **Targeted multi-skill replay (~70% of 30M):**
     Replays ALL winning `scale_03` lanes (`replay_cooldown_cleared`, `synthetic2_verified`,
     `openreasoning_code`/`math`/`tool`, `toucan_tool_strict`, `am_if`, `am_chat`,
     `goose_v1_contracts`, `dg_goose_goal_mgmt_v1`, `annot_v4_west_strict`,
     `hs2_bt_train_swapped` 50/50 A/B, `hs2_clean_strict`, `mrmb_strict`,
     `distillbench_unique_v2`, `account_inky_verified`, `constellation_strict`,
     `hotpotqa_strict`, `deshuffle_strict`, `skyrl_sql_strict`, `uncertainty_strict`,
     `wiki_race_strict`, `annotate_select_strict`, `dataprep_strict`, `ultrafeedback_strict`).
     Normalized terminal (`ot_v1` + `Nemotron` + `term_v4_practice`) is capped at ~`30%` total.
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
from array import array
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# CPU-only strictly enforced
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from goose_pack.tb_30m_builder import (
    _LOCAL_PATH_SCRUB_RX,
    _SAFETY_DROP_RX,
    MAX_VOCAB_ID,
    NEMOTRON_REV,
    OT_V1_REV,
    SEQ_LEN,
    TARGET_TOTAL_SUP,
    TBLITE_REV,
    _is_contaminated_external,
    _load_internal_eval_blocklists,
    _load_tb2_and_tblite_blocklists,
    _norm_txt,
    _sha256_file,
)

# Byte-for-byte identical to i4_v4 / practice_dev_14 / tb2_harbor_5 deployment system prompt
FIXED_BASH_SYSTEM_PROMPT = (
    "You are a focused Linux terminal engineering agent working inside the workspace directory `/app`.\n"
    "Available tool (emit EXACTLY ONE tool call tag per turn when acting):\n"
    '<tool_call>{"name": "bash", "arguments": {"cmd": "<shell command>"}}</tool_call>\n'
    "Rules:\n"
    "- Inspect files carefully before editing; keep commands concise and deterministic.\n"
    "- If a command exits non-zero, read stderr, diagnose the error, and fix it.\n"
    "- When the task is fully solved and verified, reply ONLY with `DONE: <one-line summary>` and NO `<tool_call>`."
)

PAIRWISE_SYS = (
    "Compare Response A and Response B for the user question. "
    'Output ONLY ONE compact JSON object: {"choice":"A|B|TIE","reason":"<concise_grounded_reason>"}.'
)

MAX_ASST_TURN_TOKENS = 240
MAX_CMD_CHARS = 760
MAX_CMDS_PER_BATCH = 8
MAX_OBS_CHARS = 1800

_THINK_RX = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_INTERACTIVE_BAD_RX = re.compile(r"(?:\bC-c\b|\bC-d\b|\bC-z\b|\bEscape\b|\b(?:vim|nvim|nano|emacs|less|more|top|htop)\s+)")
_ERR_OBS_RX = re.compile(r"(?:Traceback \(most recent call last\)|SyntaxError:|FileNotFoundError:|command not found|No such file or directory|Permission denied|ModuleNotFoundError:|FAILED|error:)", re.IGNORECASE)
_T2_LEAK_RX = re.compile(r'(?:"keystrokes"\s*:|"task_complete"\s*:|"analysis"\s*:)')

NEMOTRON_NORM_TARGETS: tuple[tuple[str, str, int], ...] = (
    ("nem_norm_debugging", "synthetic_tasks/skill_based/easy/debugging/data_filtered.parquet", 600_000),
    ("nem_norm_file_ops", "synthetic_tasks/skill_based/easy/file_operations/data_filtered.parquet", 500_000),
    ("nem_norm_data_proc", "synthetic_tasks/skill_based/easy/data_processing/data_filtered.parquet", 500_000),
    ("nem_norm_data_query", "synthetic_tasks/skill_based/easy/data_querying/data_filtered.parquet", 450_000),
    ("nem_norm_data_sci", "synthetic_tasks/skill_based/easy/data_science/data_filtered.parquet", 400_000),
    ("nem_norm_deps", "synthetic_tasks/skill_based/easy/dependency_management/data_filtered.parquet", 400_000),
    ("nem_norm_sci_comp", "synthetic_tasks/skill_based/easy/scientific_computing/data_filtered.parquet", 350_000),
    ("nem_norm_swe", "synthetic_tasks/skill_based/easy/software_engineering/data_filtered.parquet", 500_000),
    ("nem_norm_mixed_dp", "synthetic_tasks/skill_based/mixed/data_processing/data_filtered.parquet", 150_000),
    ("nem_norm_mixed_dbg", "synthetic_tasks/skill_based/mixed/debugging/data_filtered.parquet", 150_000),
)


def parse_terminus2_json(raw: str) -> dict[str, Any] | None:
    s = _THINK_RX.sub("", raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _extract_task_description(raw_user0: str) -> str:
    txt = raw_user0 or ""
    idx = txt.find("Task Description:")
    if idx >= 0:
        txt = txt[idx + len("Task Description:") :]
    cut = txt.find("Current terminal state:")
    if cut >= 0:
        txt = txt[:cut]
    return txt.strip()


def _clean_observation(raw_obs: str) -> tuple[str, int]:
    txt = raw_obs or ""
    for marker in ("New Terminal Output:", "Current Terminal Screen:"):
        idx = txt.find(marker)
        if idx >= 0:
            txt = txt[idx + len(marker) :]
    txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
    if len(txt) > MAX_OBS_CHARS:
        txt = txt[:MAX_OBS_CHARS] + "\n...[truncated]"
    rc = 1 if _ERR_OBS_RX.search(txt) else 0
    return txt, rc


def _first_sentence(text: str, limit: int = 160) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return "Completed requested terminal task."
    parts = re.split(r"(?<=[.!?])\s+", clean, maxsplit=1)
    s = parts[0].strip()
    if len(s) > limit:
        s = s[: limit - 3].rstrip() + "..."
    return s


def normalize_terminus2_conversation(convs: list[dict[str, Any]]) -> list[dict[str, str]] | None:
    """Convert a `terminus-2` trace into exact Aleph `<tool_call>` + `<tool_response>` ChatML turns."""
    if not convs or len(convs) < 3:
        return None
    task_desc = _extract_task_description(str(convs[0].get("content") or ""))
    if len(task_desc) < 20 or len(task_desc) > 4000:
        return None

    out: list[dict[str, str]] = [
        {"role": "system", "content": FIXED_BASH_SYSTEM_PROMPT},
        {"role": "user", "content": task_desc},
    ]
    n_bash_calls = 0
    saw_done = False

    for m in convs[1:]:
        role = str(m.get("role") or m.get("from") or "").lower()
        content = str(m.get("content") or m.get("value") or "")
        if role in ("assistant", "gpt"):
            obj = parse_terminus2_json(content)
            if obj is None:
                return None
            cmds_raw = obj.get("commands") or []
            if cmds_raw:
                ks_parts: list[str] = []
                for c in cmds_raw:
                    if not isinstance(c, dict):
                        return None
                    ks = str(c.get("keystrokes") or "").replace("\r\n", "\n").strip()
                    if not ks or _INTERACTIVE_BAD_RX.search(ks):
                        return None
                    ks_parts.append(ks)
                cmd_str = " && ".join(ks_parts) if len(ks_parts) <= MAX_CMDS_PER_BATCH else None
                if not cmd_str or len(cmd_str) > MAX_CMD_CHARS:
                    return None
                if cmd_str.count("\n") > 16:
                    return None
                tc_str = "<tool_call>" + json.dumps({"name": "bash", "arguments": {"cmd": cmd_str}}, ensure_ascii=False, separators=(",", ":")) + "</tool_call>"
                if _T2_LEAK_RX.search(tc_str):
                    return None
                out.append({"role": "assistant", "content": tc_str})
                n_bash_calls += 1
            elif obj.get("task_complete"):
                summary = _first_sentence(str(obj.get("analysis") or obj.get("plan") or "Task verified complete."))
                done_msg = f"DONE: {summary}"
                if _T2_LEAK_RX.search(done_msg) or "<tool_call>" in done_msg:
                    return None
                out.append({"role": "assistant", "content": done_msg})
                saw_done = True
                break
            else:
                return None
        elif role in ("user", "human"):
            # Only append tool_response immediately following an assistant <tool_call>
            if out[-1]["role"] != "assistant" or not out[-1]["content"].startswith("<tool_call>"):
                continue
            obs_txt, rc = _clean_observation(content)
            resp_payload = {"rc": rc, "stdout": obs_txt, "stderr": "", "blocked": False}
            out.append({"role": "user", "content": f"<tool_response>{json.dumps(resp_payload, ensure_ascii=False, separators=(',', ':'))}</tool_response>"})

    if n_bash_calls < 1:
        return None
    if not saw_done:
        # Cleanly discard truncated/incomplete trajectories instead of teaching non-EOS stops!
        return None
    return out


def _encode_normalized_messages(
    tok: Any,
    msgs: list[dict[str, str]],
    *,
    max_seq_len: int = SEQ_LEN,
    max_asst_turn_tok: int = MAX_ASST_TURN_TOKENS,
) -> tuple[list[int], list[int], int] | None:
    ids: list[int] = []
    msk: list[int] = []
    for m in msgs:
        role = m["role"]
        content = m["content"]
        hdr = tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        body = tok.encode(content, add_special_tokens=False)
        end = tok.encode("<|im_end|>\n", add_special_tokens=False)
        if role == "assistant" and (len(body) + len(end)) > max_asst_turn_tok:
            return None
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
    if not ids or max(ids) >= MAX_VOCAB_ID:
        return None
    msk[0] = 0
    n_sup = int(sum(msk))
    if n_sup < 24:
        return None
    return ids, msk, n_sup


def _enc_chat_simple(tok: Any, sys_p: str, usr_p: str, asst_p: str) -> tuple[list[int], list[int]] | None:
    msgs = ([{"role": "system", "content": sys_p}] if sys_p.strip() else []) + [{"role": "user", "content": usr_p}]
    ps = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
    ts = f"{asst_p.strip()}<|im_end|>\n"
    pi = tok.encode(ps, add_special_tokens=False)
    ti = tok.encode(ts, add_special_tokens=False)
    if not pi or not ti or len(pi) + len(ti) > SEQ_LEN:
        return None
    if max(pi) >= MAX_VOCAB_ID or max(ti) >= MAX_VOCAB_ID:
        return None
    return pi + ti, [0] * len(pi) + [1] * len(ti)


def _sample_to_target(
    items: list[dict[str, Any]],
    target_sup: int,
    rng: random.Random,
    *,
    max_repeats: int = 3,
    lane_name: str,
) -> tuple[list[dict[str, Any]], int, int]:
    if not items or target_sup <= 0:
        return [], 0, 0
    pool = list(items)
    rng.shuffle(pool)
    selected: list[dict[str, Any]] = []
    tot = uniq_sup = 0
    seen_roots: set[str] = set()
    for rep in range(max_repeats):
        if tot >= target_sup:
            break
        if rep > 0:
            rng.shuffle(pool)
        for it in pool:
            if tot >= target_sup:
                break
            cp = dict(it)
            cp["lane"] = lane_name
            cp["repeat_idx"] = rep
            selected.append(cp)
            ns = int(it["n_sup"])
            tot += ns
            if rep == 0 and it["root_id"] not in seen_roots:
                uniq_sup += ns
                seen_roots.add(it["root_id"])
    return selected, uniq_sup, max(0, tot - uniq_sup)


def _scan_normalized_parquet(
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
    seen_hashes: set[str],
    drops: Counter[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import pyarrow.parquet as pq

    tb = pq.read_table(str(parquet_path))
    idxs = list(range(tb.num_rows))
    rng.shuffle(idxs)
    selected: list[dict[str, Any]] = []
    seen_trials: set[str] = set()
    sup_acc = 0
    max_asst_seen = 0
    for i in idxs:
        if sup_acc >= target_sup:
            break
        trial = str(tb["trial_name"][i].as_py()) if "trial_name" in tb.column_names else f"{lane_name}:{i}"
        if trial in seen_trials:
            drops[f"{lane_name}:dup_trial"] += 1
            continue
        seen_trials.add(trial)
        convs = tb["conversations"][i].as_py() or []
        norm_msgs = normalize_terminus2_conversation(convs)
        if norm_msgs is None:
            drops[f"{lane_name}:norm_rejected"] += 1
            continue
        task_name = str(tb["task"][i].as_py() or "") if "task" in tb.column_names else ""
        task_desc = norm_msgs[1]["content"]
        if _SAFETY_DROP_RX.search(task_name) or _SAFETY_DROP_RX.search(task_desc[:2000]):
            drops[f"{lane_name}:safety_filtered"] += 1
            continue
        contam = _is_contaminated_external(task_name, task_desc, tb2_slugs, tblite_slugs, instr_prefixes, bnorm)
        if contam:
            drops[f"{lane_name}:{contam}"] += 1
            continue
        thash = hashlib.sha256(f"{task_name}|{_norm_txt(task_desc)[:220]}".encode()).hexdigest()[:20]
        if thash in seen_hashes:
            drops[f"{lane_name}:dup_cross_shard"] += 1
            continue
        enc = _encode_normalized_messages(tok, norm_msgs)
        if enc is None:
            drops[f"{lane_name}:tok_len_or_asst_gt_240"] += 1
            continue
        ids, msk, ns = enc
        # Double-check zero terminus-2 markers inside supervised assistant strings
        for m in norm_msgs:
            if m["role"] == "assistant":
                assert not _T2_LEAK_RX.search(m["content"]), "Leaked terminus-2 key!"
                max_asst_seen = max(max_asst_seen, len(tok.encode(m["content"], add_special_tokens=False)))
        seen_hashes.add(thash)
        sup_acc += ns
        selected.append(
            {
                "lane": lane_name,
                "root_id": f"{lane_name}:{trial}",
                "input_ids": array("H", ids),
                "loss_mask": bytes(msk),
                "n_sup": ns,
                "has_think": False,
                "repeat_idx": 0,
            }
        )
    print(f"  [{lane_name:22s}] rows={tb.num_rows:5d} sel={len(selected):5d} sup={sup_acc:9,d}/{target_sup:,} max_asst_tok={max_asst_seen}", flush=True)
    return selected, {
        "parquet_rows": int(tb.num_rows),
        "selected_rows": len(selected),
        "unique_sup_tokens": sup_acc,
        "repeated_sup_tokens": 0,
        "total_sup_tokens": sup_acc,
        "target_sup_tokens": target_sup,
        "max_asst_turn_tokens_seen": max_asst_seen,
        "has_think": False,
        "protocol": "tool_call_bash_v1",
    }


def _pack_8k_lowmem(all_selected: list[dict[str, Any]], out_dir: Path, rng: random.Random) -> tuple[int, int, int, int]:
    """Low-RAM 8K bin packer using index-only bins + pre-allocated NumPy arrays."""
    import numpy as np

    rng.shuffle(all_selected)
    bins_doc_idxs: list[list[int]] = []
    bins_rem: list[int] = []
    bins_lanes: list[Counter[str]] = []
    open_bins: list[int] = []

    for di, it in enumerate(all_selected):
        L = len(it["input_ids"])
        placed = -1
        for k in range(len(open_bins) - 1, -1, -1):
            bi_c = open_bins[k]
            if bins_rem[bi_c] >= L:
                placed = bi_c
                break
        if placed >= 0:
            bins_doc_idxs[placed].append(di)
            bins_rem[placed] -= L
            bins_lanes[placed][it["lane"]] += it["n_sup"]
            if bins_rem[placed] < 64:
                open_bins.remove(placed)
        else:
            bi = len(bins_doc_idxs)
            bins_doc_idxs.append([di])
            bins_rem.append(SEQ_LEN - L)
            c: Counter[str] = Counter()
            c[it["lane"]] += it["n_sup"]
            bins_lanes.append(c)
            open_bins.append(bi)
            if len(open_bins) > 32:
                open_bins.pop(0)

    order = list(range(len(bins_doc_idxs)))
    rng.shuffle(order)
    n = len(order)
    arr_ids = np.zeros((n, SEQ_LEN), dtype=np.uint16)
    arr_msk = np.zeros((n, SEQ_LEN), dtype=np.uint8)
    meta_out = []
    pad_tok = sup_tok = sup_shifted = 0
    for oi, bi in enumerate(order):
        pos = 0
        for di in bins_doc_idxs[bi]:
            it = all_selected[di]
            ii = it["input_ids"]
            mm = it["loss_mask"]
            L = len(ii)
            arr_ids[oi, pos : pos + L] = np.frombuffer(ii, dtype=np.uint16) if isinstance(ii, array) else np.asarray(ii, dtype=np.uint16)
            arr_msk[oi, pos : pos + L] = np.frombuffer(mm, dtype=np.uint8) if isinstance(mm, (bytes, bytearray)) else np.asarray(mm, dtype=np.uint8)
            pos += L
        pad_tok += SEQ_LEN - pos
        sup_tok += int(arr_msk[oi].sum())
        sup_shifted += int(arr_msk[oi, 1:].sum())
        meta_out.append({"lanes_sup": dict(bins_lanes[bi])})

    assert sup_tok == sup_shifted, f"shifted mismatch: {sup_tok} vs {sup_shifted}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "input_ids.npy", arr_ids)
    np.save(out_dir / "loss_mask.npy", arr_msk)
    (out_dir / "pack_bin_meta.json").write_text(json.dumps(meta_out) + "\n", encoding="utf-8")
    return n, pad_tok, sup_tok, sup_shifted


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    with p.open("r", encoding="utf-8-sig") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def build_tb_30m_v2(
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
    pools = scratch_root / "aleph-stage1-pilot/pools"
    v3_exp = scratch_root / "aleph_sft_scale_02/v3_hf_snap/exports"

    tb2_slugs, tblite_slugs, instr_prefixes = _load_tb2_and_tblite_blocklists(
        scratch_root / "terminal-bench-2",
        raw_dir / "tblite_eval_task_names.json",
    )
    bids, bnorm, arm_b_ids = _load_internal_eval_blocklists(scratch_root)
    # Also add MRMB/DB/LMCB/Inky dev/sealed IDs from scale_03
    for extra_p, idk in (
        (scratch_root / "MCPApps-recursive-ws/experiments/mcp-retrieval-mesh-bench/data/dev.jsonl", "root_id"),
        (REPO_ROOT / "experiments/distill-bench/data/dev.jsonl", "root_id"),
        (scratch_root / "HybridTRMLDT-tournament-01/experiments/general_task_tournament_01/data/dev_roots.jsonl", "root_id"),
        (scratch_root / "account_inky_01_data/dev_500.jsonl", "root_id"),
        (scratch_root / "account_inky_01_data/sealed_500_PRIVATE.jsonl", "root_id"),
    ):
        if extra_p.is_file():
            for r in _read_jsonl(extra_p):
                if r.get(idk):
                    bids.add(str(r[idk]))

    drops: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    all_selected: list[dict[str, Any]] = []
    lane_stats: dict[str, dict[str, Any]] = {}

    def _is_leaked(rid: str, txt: str = "", tag: str = "") -> bool:
        if rid and rid in bids:
            drops[f"{tag}:id"] += 1
            return True
        if txt:
            nt = _norm_txt(txt)[:90]
            if len(nt) >= 35 and nt in bnorm:
                drops[f"{tag}:norm_prefix"] += 1
                return True
        return False

    def _load_tok_pool(
        path: Path,
        tag: str,
        *,
        has_think: bool,
        skip_replay: bool = False,
        exclude_lane_sub: str = "",
        extra_arm_b_block: bool = False,
    ) -> list[dict[str, Any]]:
        if not path.is_file():
            drops[f"{tag}:missing"] += 1
            return []
        out = []
        with path.open("r", encoding="utf-8-sig") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                rid = str(r.get("root_id") or r.get("item_id") or "")
                src = str(r.get("source") or "")
                if skip_replay and r.get("is_replay"):
                    continue
                if exclude_lane_sub and exclude_lane_sub in str(r.get("lane") or ""):
                    continue
                if extra_arm_b_block and rid in arm_b_ids:
                    drops[f"{tag}:arm_b"] += 1
                    continue
                if "pku" in src.lower() or "pku" in str(r.get("license_tag") or "").lower():
                    drops[f"{tag}:pku"] += 1
                    continue
                if _is_leaked(rid, tag=tag):
                    continue
                ids = r.get("input_ids") or []
                msk = [1 if m else 0 for m in (r.get("loss_mask") or [])]
                if not ids or len(ids) != len(msk) or len(ids) > SEQ_LEN or max(ids) >= MAX_VOCAB_ID:
                    continue
                msk[0] = 0
                ns = int(sum(msk))
                if ns <= 0:
                    continue
                out.append({"root_id": rid or f"{tag}:{len(out)}", "input_ids": array("H", ids), "loss_mask": bytes(msk), "n_sup": ns, "has_think": has_think})
        return out

    def _load_v3_strict(rel: str, tag: str, *, cap_rows: int = 12000) -> list[dict[str, Any]]:
        p = v3_exp / rel
        if not p.is_file():
            drops[f"{tag}:missing"] += 1
            return []
        rows = _read_jsonl(p)
        rng.shuffle(rows)
        out = []
        seen = set()
        for r in rows:
            if len(out) >= cap_rows:
                break
            rid = str(r.get("root_id") or "")
            pr = str(r.get("prompt") or "")
            sy = str(r.get("system") or "")
            ct = str(r.get("content") or "").strip()
            if not pr or not ct or "<think>" in ct or rid in seen:
                continue
            if _is_leaked(rid, pr, tag=tag):
                continue
            pair = _enc_chat_simple(tok, sy, pr, ct)
            if pair is None:
                continue
            ids, msk = pair
            msk[0] = 0
            ns = int(sum(msk))
            if ns <= 0:
                continue
            seen.add(rid)
            out.append({"root_id": rid or f"{tag}:{len(out)}", "input_ids": array("H", ids), "loss_mask": bytes(msk), "n_sup": ns, "has_think": False})
        return out

    print("[tb-30m-v2] Phase 1: Normalized `<tool_call>` Terminal-Bench traces (~30% target)...", flush=True)
    ot_p = raw_dir / "ot_v1/data/train-00000-of-00001.parquet"
    sel_ot, st_ot = _scan_normalized_parquet(
        parquet_path=ot_p,
        lane_name="ot_v1_bash_norm",
        target_sup=4_800_000,
        tok=tok,
        rng=rng,
        tb2_slugs=tb2_slugs,
        tblite_slugs=tblite_slugs,
        instr_prefixes=instr_prefixes,
        bnorm=bnorm,
        seen_hashes=seen_hashes,
        drops=drops,
    )
    all_selected.extend(sel_ot)
    lane_stats["ot_v1_bash_norm"] = st_ot

    for ln_name, rel, tgt in NEMOTRON_NORM_TARGETS:
        pq_p = raw_dir / "nem" / rel
        if not pq_p.is_file():
            drops[f"{ln_name}:missing"] += 1
            continue
        sel_n, st_n = _scan_normalized_parquet(
            parquet_path=pq_p,
            lane_name=ln_name,
            target_sup=tgt,
            tok=tok,
            rng=rng,
            tb2_slugs=tb2_slugs,
            tblite_slugs=tblite_slugs,
            instr_prefixes=instr_prefixes,
            bnorm=bnorm,
            seen_hashes=seen_hashes,
            drops=drops,
        )
        all_selected.extend(sel_n)
        lane_stats[ln_name] = st_n

    print("[tb-30m-v2] Phase 2: Targeted replay of ALL winning scale_03 skills (~70% target)...", flush=True)
    cd_items = _load_tok_pool(pools / "old_replay_cleared_cooldown.jsonl", "replay_cooldown", has_think=False, extra_arm_b_block=True)
    term_items = _load_tok_pool(scratch_root / "dg_aleph_terminal_annot_01/packs_v4/terminal_floodgates_1m_pack.jsonl", "term_v4_practice", has_think=False, exclude_lane_sub="replay")
    goose_items = _load_tok_pool(scratch_root / "dg-goose-sft-pack-v1/dg_goose_sft_pack_v1_aleph.jsonl", "goose_v1_contracts", has_think=False, skip_replay=True)
    goal_items = _load_tok_pool(scratch_root / "dg-goose-goal-mgmt-v1/dg_goose_goal_mgmt_v1_aleph.jsonl", "dg_goose_goal_mgmt_v1", has_think=False, skip_replay=True)
    toucan_items = _load_tok_pool(pools / "new_toucan_tool.jsonl", "toucan_tool", has_think=False)
    annot_west_all = _load_tok_pool(scratch_root / "dg_aleph_terminal_annot_01/packs_v4/annot_west_floodgates_pack.jsonl", "annot_v4_west", has_think=False, exclude_lane_sub="replay")
    west_nl_only = [it for it in annot_west_all if "bt_train" not in it["root_id"] and "hs2" not in it["root_id"]]

    # DistillBench v2 exact train-only anchor
    db_items = []
    db_p = scratch_root / "distillfall_private_staging/unique_verified_v2/distill_bench_unique_v2.jsonl"
    if db_p.is_file():
        for r in _read_jsonl(db_p):
            rid = str(r.get("root_id") or r.get("row_uid") or "")
            if _is_leaked(rid, str(r.get("user") or ""), tag="distillbench_v2"):
                continue
            pair = _enc_chat_simple(tok, str(r.get("system") or ""), str(r.get("user") or ""), str(r.get("assistant") or ""))
            if pair is None:
                continue
            ids, msk = pair
            msk[0] = 0
            if sum(msk) > 0:
                db_items.append({"root_id": rid, "input_ids": array("H", ids), "loss_mask": bytes(msk), "n_sup": sum(msk), "has_think": False})

    # Balanced 50/50 swapped HS2 pairwise (bt_train)
    bt_items = []
    ab_counts = Counter()
    bt_p = scratch_root / "compactrsi_west_bt/bt_train.jsonl"
    if bt_p.is_file():
        for r in _read_jsonl(bt_p):
            rid = str(r["root_id"])
            q, r0, r1 = str(r["question"]), str(r["resp_0"]), str(r["resp_1"])
            if _is_leaked(rid, q, tag="hs2_bt_train"):
                continue
            gid = str(r["gold_answer_id"])
            pairs_ab = [("TIE", "TIE")] if gid == "tie" else ([("A", "B")] if gid == "resp_0" else [("B", "A")])
            for c0, c1 in pairs_ab:
                for ra, rb, ch, suf in ((r0, r1, c0, "ab"), (r1, r0, c1, "ba")):
                    usr = f"[User Question]\n{q}\n\n[Response A]\n{ra}\n\n[Response B]\n{rb}"
                    asst = json.dumps({"choice": ch, "reason": "Better satisfies correctness, clarity, and helpfulness."}, separators=(",", ":"))
                    pair = _enc_chat_simple(tok, PAIRWISE_SYS, usr, asst)
                    if pair is None:
                        continue
                    ids, msk = pair
                    msk[0] = 0
                    bt_items.append({"root_id": f"{rid}:{suf}", "input_ids": array("H", ids), "loss_mask": bytes(msk), "n_sup": sum(msk), "has_think": False})
                    ab_counts[ch] += 1

    # Accounting Apache-2.0 verified traces
    inky_items = []
    inky_p = scratch_root / "account_inky_01_data/distillfall_verified_export_final/account_inky_01_verified_traces.jsonl"
    inky_tr = scratch_root / "account_inky_01_data/train_5000.jsonl"
    if inky_p.is_file() and inky_tr.is_file():
        inky_roots = {str(r["root_id"]): r for r in _read_jsonl(inky_tr)}
        inky_src = scratch_root / "EvalMath-account-inky-01/src"
        if str(inky_src) not in sys.path:
            sys.path.insert(0, str(inky_src))
        from spiral_ln.accounting_gym.verifier import SYMBOLIC_ASSISTED_SYSTEM_PROMPT
        from spiral_ln.accounting_gym.verifier import (
            format_root_user_prompt as inky_fmt,
        )

        for r in _read_jsonl(inky_p):
            rid = str(r.get("root_id") or "")
            if rid not in inky_roots or _is_leaked(rid, tag="account_inky"):
                continue
            if r.get("split") != "train" or not r.get("ledger_verified_full_close"):
                continue
            ans = r.get("assistant_output") or r.get("submission") or r.get("assistant_json") or r.get("output")
            if ans is None:
                continue
            asst_s = json.dumps(ans, separators=(",", ":")) if not isinstance(ans, str) else ans.strip()
            if "<think>" in asst_s:
                continue
            pair = _enc_chat_simple(tok, SYMBOLIC_ASSISTED_SYSTEM_PROMPT, inky_fmt(inky_roots[rid], include_final_statements_hint=False), asst_s)
            if pair is None:
                continue
            ids, msk = pair
            msk[0] = 0
            inky_items.append({"root_id": rid, "input_ids": array("H", ids), "loss_mask": bytes(msk), "n_sup": sum(msk), "has_think": False})

    # v3 strict content-only replay lanes
    constell_items = _load_v3_strict("native_verifiers_v2/constellation_train.jsonl", "constellation_strict", cap_rows=10000)
    mrmb_items = _load_v3_strict("native_verifiers_v2/mrmb_train.jsonl", "mrmb_strict", cap_rows=5000)
    annsel_items = _load_v3_strict("external_curation_r3/annotate_select.jsonl", "annotate_select_strict", cap_rows=5000)
    dp_items = _load_v3_strict("external_curation_r3/dataprep_utility.jsonl", "dataprep_strict", cap_rows=3000)
    uf_items = _load_v3_strict("external_curation_r3/prefclean_ultrafeedback.jsonl", "ultrafeedback_strict", cap_rows=6000)
    hs2_clean_items = _load_v3_strict("external_curation_r3/prefclean_helpsteer2_clean.jsonl", "hs2_clean_strict", cap_rows=4500)
    hotpot_items = _load_v3_strict("prime_envs_r4/hotpotqa_multihop.jsonl", "hotpotqa_strict", cap_rows=9000)
    deshuf_items = _load_v3_strict("prime_envs_r4/deshuffle_papers.jsonl", "deshuffle_strict", cap_rows=6000)
    sql_items = _load_v3_strict("prime_envs_r4/skyrl_sql.jsonl", "skyrl_sql_strict", cap_rows=3000)
    unc_items = _load_v3_strict("prime_envs_r4/uncertainty_bench.jsonl", "uncertainty_strict", cap_rows=10000)
    wiki_items = _load_v3_strict("prime_envs_r4/wiki_race.jsonl", "wiki_race_strict", cap_rows=4000)
    code_items = _load_tok_pool(pools / "new_openreasoning_code.jsonl", "openreasoning_code", has_think=True)
    math_items = _load_tok_pool(pools / "new_openreasoning_math.jsonl", "openreasoning_math", has_think=True)
    syn2_items = _load_tok_pool(pools / "new_synthetic2_verified.jsonl", "synthetic2_verified", has_think=True)
    am_if_items = _load_tok_pool(pools / "new_am_if.jsonl", "am_if", has_think=True)
    am_chat_items = _load_tok_pool(pools / "new_am_chat.jsonl", "am_chat", has_think=True)
    ort_items = _load_tok_pool(pools / "new_openreasoning_tool.jsonl", "openreasoning_tool", has_think=True)

    replay_plan: list[tuple[str, list[dict[str, Any]], int, int]] = [
        ("replay_cooldown_cleared", cd_items, 7_500_000, 1),
        ("term_v4_practice", term_items, 1_500_000, 4),
        ("goose_v1_contracts", goose_items, 1_000_000, 3),
        ("dg_goose_goal_mgmt_v1", goal_items, 200_000, 4),
        ("toucan_tool_strict", toucan_items, 1_200_000, 1),
        ("annot_v4_west_strict", west_nl_only, 900_000, 5),
        ("mrmb_strict", mrmb_items, 500_000, 10),
        ("distillbench_v2_strict", db_items, 350_000, 6),
        ("account_inky_verified", inky_items, 450_000, 3),
        ("hs2_bt_train_swapped", bt_items, 900_000, 12),
        ("hs2_clean_strict", hs2_clean_items, 500_000, 2),
        ("constellation_strict", constell_items, 500_000, 2),
        ("annotate_select_strict", annsel_items, 350_000, 2),
        ("dataprep_strict", dp_items, 250_000, 2),
        ("ultrafeedback_strict", uf_items, 400_000, 1),
        ("hotpotqa_strict", hotpot_items, 700_000, 2),
        ("deshuffle_strict", deshuf_items, 500_000, 2),
        ("skyrl_sql_strict", sql_items, 400_000, 3),
        ("uncertainty_strict", unc_items, 500_000, 2),
        ("wiki_race_strict", wiki_items, 250_000, 3),
        ("openreasoning_code", code_items, 1_500_000, 1),
        ("openreasoning_math", math_items, 250_000, 2),
        ("synthetic2_verified", syn2_items, 2_000_000, 1),
        ("am_if", am_if_items, 900_000, 1),
        ("am_chat", am_chat_items, 700_000, 1),
        ("openreasoning_tool", ort_items, 600_000, 1),
    ]

    for lane_name, pool_items, tgt, max_rep in replay_plan:
        sel, uniq_s, rep_s = _sample_to_target(pool_items, tgt, rng, max_repeats=max_rep, lane_name=lane_name)
        all_selected.extend(sel)
        lane_stats[lane_name] = {
            "pool_rows": len(pool_items),
            "selected_rows": len(sel),
            "unique_sup_tokens": uniq_s,
            "repeated_sup_tokens": rep_s,
            "total_sup_tokens": uniq_s + rep_s,
            "target_sup_tokens": tgt,
            "has_think": bool(pool_items[0]["has_think"]) if pool_items else False,
        }
        print(f"  [{lane_name:24s}] pool={len(pool_items):5d} sel={len(sel):5d} uniq={uniq_s:9,d} rep={rep_s:7,d} tot={uniq_s+rep_s:9,d}", flush=True)

    # Top up cleanly from remaining cooldown replay to hit 30.0M exactly
    cur_sup = sum(it["n_sup"] for it in all_selected)
    if cur_sup < target_total_sup:
        need = target_total_sup - cur_sup
        used_cd = {it["root_id"] for it in all_selected if it["lane"] == "replay_cooldown_cleared"}
        extra_cd = [it for it in cd_items if it["root_id"] not in used_cd]
        sel_ex, u_ex, r_ex = _sample_to_target(extra_cd, need, rng, max_repeats=1, lane_name="replay_cooldown_topup")
        all_selected.extend(sel_ex)
        lane_stats["replay_cooldown_topup"] = {
            "pool_rows": len(extra_cd),
            "selected_rows": len(sel_ex),
            "unique_sup_tokens": u_ex,
            "repeated_sup_tokens": r_ex,
            "total_sup_tokens": u_ex + r_ex,
            "target_sup_tokens": need,
            "has_think": False,
        }
        print(f"  [replay_cooldown_topup   ] +{u_ex:,} sup tok", flush=True)

    print(f"[tb-30m-v2] Packing {len(all_selected):,} docs into {SEQ_LEN}-token bins...", flush=True)
    n, pad_tok, sup_tok, sup_shifted = _pack_8k_lowmem(all_selected, out_dir, rng)

    ledger_p = out_dir / "consumed_token_ledger.jsonl.gz"
    with gzip.open(ledger_p, "wt", encoding="utf-8") as gz:
        for it in all_selected:
            gz.write(json.dumps({"lane": it["lane"], "root_id": it["root_id"], "n_sup": it["n_sup"], "rep": it["repeat_idx"], "think": it["has_think"]}, separators=(",", ":")) + "\n")

    tot_uniq = sum(v["unique_sup_tokens"] for v in lane_stats.values())
    tot_rep = sum(v["repeated_sup_tokens"] for v in lane_stats.values())
    term_norm_sup = sum(v["total_sup_tokens"] for k, v in lane_stats.items() if k.startswith(("ot_v1_bash_norm", "nem_norm_")))
    term_all_sup = term_norm_sup + lane_stats.get("term_v4_practice", {}).get("total_sup_tokens", 0)
    think_sup = sum(v["total_sup_tokens"] for v in lane_stats.values() if v.get("has_think"))

    manifest = {
        "schema": "compactrsi.dg_terminal_bench_30m_v2.pack_8k.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "replaces": "dg-terminal-bench-30m-v1 (deprecated due to terminus-2 schema override + 0% skill replay)",
        "recommended_init_adapter": "aleph_sft_scale_03_muon_final.safetensors (sha256:55e17d86c94d3a5c883496f75e34719129b2d9a4fa1d0d26a4f48d6c7ca0248e)",
        "tokenizer_label": tokenizer_dir.name,
        "terminal_protocol": "tool_call_bash_v1 (FIXED_BASH_SYSTEM_PROMPT, <=240 tok/asst turn, 0 terminus-2 keys)",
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
        "hs2_bt_train_ab_balance": dict(ab_counts),
        "blocklist_counts": {
            "tb2_slugs": len(tb2_slugs),
            "tblite_slugs": len(tblite_slugs),
            "tb2_instr_prefixes": len(instr_prefixes),
            "internal_eval_ids": len(bids),
            "internal_eval_prefixes": len(bnorm),
            "arm_b_replay_ids": len(arm_b_ids),
        },
        "leak_and_norm_drops": dict(sorted(drops.items())),
        "pack_stats": {
            "seq_len": SEQ_LEN,
            "total_packs": n,
            "total_positions": n * SEQ_LEN,
            "total_docs": len(all_selected),
            "supervised_tokens": sup_tok,
            "supervised_tokens_shifted_labels": sup_shifted,
            "unique_supervised_tokens": tot_uniq,
            "repeated_supervised_tokens": tot_rep,
            "normalized_external_terminal_sup_tokens": term_norm_sup,
            "all_terminal_sup_tokens": term_all_sup,
            "all_terminal_pct": round(100.0 * term_all_sup / max(1, sup_tok), 2),
            "targeted_replay_pct": round(100.0 * (sup_tok - term_norm_sup) / max(1, sup_tok), 2),
            "explicit_think_sup_tokens": think_sup,
            "strict_no_think_pct": round(100.0 * (sup_tok - think_sup) / max(1, sup_tok), 2),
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
    txt = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    assert not _LOCAL_PATH_SCRUB_RX.findall(txt), "Scrub failed on manifest.json"
    (report_dir / "manifest.json").write_text(txt, encoding="utf-8")
    (out_dir / "manifest.json").write_text(txt, encoding="utf-8")
    print(
        f"TB_30M_V2_DONE packs={n} pos={n*SEQ_LEN:,} sup={sup_tok:,} uniq={tot_uniq:,} "
        f"ext_term={term_norm_sup:,} ({100*term_norm_sup/max(1,sup_tok):.1f}%) "
        f"replay_all={sup_tok-term_norm_sup:,} ({manifest['pack_stats']['targeted_replay_pct']:.1f}%) "
        f"no_think={manifest['pack_stats']['strict_no_think_pct']}% pad={manifest['pack_stats']['padding_pct']}% "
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
    ap.add_argument("--report-dir", type=Path, default=Path("runs/dg-terminal-bench-30m-v2"))
    ap.add_argument("--target-total-sup", type=int, default=TARGET_TOTAL_SUP)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()
    build_tb_30m_v2(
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
