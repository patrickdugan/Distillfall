"""FineEnvs train-only loaders, dataset-root disjointness guards, and deterministic verifiers.

All loaders pin exact Hugging Face dataset revisions, exclude every sealed eval/test split
(and every `kaggle_dataset` root appearing in SmolDataEnvs eval/test), screen out cyber/CVE
tasks, and normalize foreign tool schemas to Aleph's exact `tool_call_bash_v1` contract.

Pinned revisions verified live:
  - FineEnvs/SmolDataEnvs                @ ebb06bebbe03350a292385cf42ef4f5d47f5e074 (mit)
  - FineEnvs/SmolDataEnvs-sft            @ a9fa95ab5dff4f4522081f7eb003109e56b7a36d (mit)
  - FineEnvs/SmolDataEnvs-multiharness-sft @ c966b75df92940890c922bb12d2381a39ad3986c (source MIT)
  - FineEnvs/MiMo-V2.6-RL-harbor-terminal @ b74a53f26a1c7a4070a32a2c96b0dc301dce9472 (apache-2.0)
  - FineEnvs/PortSimEnv                  @ 5304899c94f5fbe16b7c6b7fbce98fd90dc9899b (cc-by-sa-4.0)
  - lm-provers/FineProofs-RL             @ 61c9ade2e04ab4ee7e257434e0826cb9b737f63e (research/unlisted)
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from gdk_app.hf_sync import _load_hf_token

PINNED_REVISIONS: dict[str, dict[str, str]] = {
    "FineEnvs/SmolDataEnvs": {
        "rev": "ebb06bebbe03350a292385cf42ef4f5d47f5e074",
        "license": "mit",
    },
    "FineEnvs/SmolDataEnvs-sft": {
        "rev": "a9fa95ab5dff4f4522081f7eb003109e56b7a36d",
        "license": "mit",
    },
    "FineEnvs/SmolDataEnvs-multiharness-sft": {
        "rev": "c966b75df92940890c922bb12d2381a39ad3986c",
        "license": "mit-inherited",
    },
    "FineEnvs/MiMo-V2.6-RL-harbor-terminal": {
        "rev": "b74a53f26a1c7a4070a32a2c96b0dc301dce9472",
        "license": "apache-2.0",
    },
    "FineEnvs/PortSimEnv": {
        "rev": "5304899c94f5fbe16b7c6b7fbce98fd90dc9899b",
        "license": "cc-by-sa-4.0",
    },
    "lm-provers/FineProofs-RL": {
        "rev": "61c9ade2e04ab4ee7e257434e0826cb9b737f63e",
        "license": "unlisted-hf-research",
    },
}

TOOL_CALL_BASH_SYSTEM = (
    "You are a focused Linux data-and-terminal engineering agent. Use the working directory given in the task prompt "
    "(e.g., `/workspace/input` or `/app`).\n"
    "This is an OFFLINE SINGLE-SHOT JSON response (no interactive shell replies will follow).\n"
    "Respond ONLY with ONE valid JSON object matching this exact structure (NO prose outside JSON, NO raw XML tags, NO extra closing braces):\n"
    '{"steps":[{"name":"bash","arguments":{"cmd":"<cmd 1>"}},{"name":"bash","arguments":{"cmd":"<cmd 2>"}}],"done":"<one-line verification summary>"}\n'
    "Rules:\n"
    "- Include 3 to 8 concise, non-destructive POSIX/Python bash commands covering inspect -> validate -> compute/edit -> verify (each cmd <= 700 chars, no heredoc dumps, no interactive editors).\n"
    "- The top-level `\"done\"` field is REQUIRED and must be a non-empty string.\n"
    "- Never emit foreign wrapper keys (`keystrokes`, `task_complete`, `function_call`, `tool_use`, `apply_patch`)."
)

TOOL_CALL_NORM_SYSTEM = (
    "You are a tool-schema normalizer converting foreign harness payloads to canonical `tool_call_bash_v1`.\n"
    "Respond ONLY with ONE valid JSON object matching this exact structure (NO prose outside JSON, NO raw XML tags, NO extra closing braces):\n"
    '{"steps":[{"name":"bash","arguments":{"cmd":"<concise shell command>"}}],"done":"<one-line summary of normalization>"}\n'
    "Rules:\n"
    "- Translate the original tool call payload faithfully into 1 to 2 concise POSIX/Python bash commands (each cmd <= 700 chars).\n"
    "- The top-level `\"done\"` field is REQUIRED and must be a non-empty string.\n"
    "- Never emit foreign wrapper keys (`keystrokes`, `task_complete`, `function_call`, `tool_use`, `apply_patch`)."
)

PORTSIM_SYSTEM_STRICT = (
    "You are an exact berth planner. Given the rules and quay situation, output ONLY ONE valid JSON array "
    "with one entry per ship:\n"
    '[{"ship": <id>, "berth_hour": <int>, "section": <int>, "cranes": <int>}, ...]\n'
    "No markdown prose outside the JSON array. Every rule must be satisfied (feasible) while minimizing cost."
)

FINEPROOFS_SYSTEM = (
    "Solve the olympiad math problem with a clear, self-contained, step-by-step proof. "
    "Number key claims and verify edge cases/equality conditions. Keep the final proof concise (<= 1,400 words)."
)

_FOREIGN_WRAPPER_RX = re.compile(r'(?:"keystrokes"\s*:|"task_complete"\s*:|"function_call"\s*:|"tool_use"\s*:|"apply_patch"\s*:)')
_TC_BLOCK_RX = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_CYBER_DROP_RX = re.compile(
    r"(?i)(?:\b(?:exploit|cve-|reverse[\s_-]?shell|metasploit|sqlmap|hashcat|nmap\s+-s|"
    r"ransomware|malware|keylogger|phishing|privilege[\s_-]?escalat|crack-7z|pwnable|"
    r"appsec|cryptanalys|cryptography|forensics|reverse[\s_-]?engineering|vulnerability|penetration)\b|"
    r"security[-_/])"
)
_THINK_RX = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_SANDBOX_HOME_RX = re.compile(r"/home/user(?=/)")


def _normalize_sandbox_paths(text: str) -> str:
    """Map synthetic FineEnvs container path `/home/user/...` -> `/workspace/...` so API scrubber leaves it intact."""
    return _SANDBOX_HOME_RX.sub("/workspace", text or "")


def _hf_dl(repo: str, filename: str) -> Path:
    tok = _load_hf_token()
    rev = PINNED_REVISIONS[repo]["rev"]
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=rev, token=tok))


def _strip_think(text: str) -> str:
    return _THINK_RX.sub("", text or "").strip()


def _parse_json_any(text: str) -> Any | None:
    s = _strip_think(text)
    m = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    i_brace, i_brack = s.find("{"), s.find("[")
    pairs = (("{", "}"), ("[", "]")) if (i_brace != -1 and (i_brack == -1 or i_brace < i_brack)) else (("[", "]"), ("{", "}"))
    for open_c, close_c in pairs:
        a, b = s.find(open_c), s.rfind(close_c)
        if 0 <= a < b:
            try:
                return json.loads(s[a : b + 1])
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
            if open_c == "{":
                try:
                    obj, end_idx = json.JSONDecoder().raw_decode(s[a:])
                    tail = s[a + end_idx :].strip()
                    if isinstance(obj, dict) and tail and set(tail) <= {"}"}:
                        return obj
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
    return None


def _norm_smol_prompt(messages_raw: Any) -> str:
    """Extract only the user task instruction from SmolDataEnvs-sft messages (NO gold answer!)."""
    if isinstance(messages_raw, str):
        try:
            msgs = json.loads(messages_raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            return ""
    elif isinstance(messages_raw, list):
        msgs = []
        for x in messages_raw:
            if isinstance(x, str):
                try:
                    msgs.append(json.loads(x))
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
            elif isinstance(x, dict):
                msgs.append(x)
    else:
        return ""
    for m in msgs:
        if str(m.get("role") or "") == "user":
            c = str(m.get("content") or "").strip()
            if c:
                return c[:5000]
    return ""


def load_smoldata_sealed_sets() -> tuple[set[str], set[str]]:
    """Collect ALL sealed task_ids and kaggle_dataset roots across eval/eval_verified/test/test_verified."""
    sealed_ids: set[str] = set()
    sealed_roots: set[str] = set()
    for fn in (
        "data/eval-00000-of-00001.parquet",
        "data/eval_verified-00000-of-00001.parquet",
        "data/test-00000-of-00001.parquet",
        "data/test_verified-00000-of-00001.parquet",
    ):
        tb = pq.read_table(str(_hf_dl("FineEnvs/SmolDataEnvs", fn)))
        for tid in tb["task_id"].to_pylist():
            if tid:
                sealed_ids.add(str(tid))
        for kd in tb["kaggle_dataset"].to_pylist():
            if kd:
                sealed_roots.add(str(kd).strip().lower())
    return sealed_ids, sealed_roots


def load_fineenvs_pool(
    *,
    mh_shards_per_harness: int = 2,
    fineproofs_limit: int = 1200,
    seed: int = 20270102,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load all 5 disjoint FineEnvs train-only pools plus an exact audit manifest."""
    rng = random.Random(seed)
    sealed_ids, sealed_roots = load_smoldata_sealed_sets()
    audit: dict[str, Any] = {
        "pinned_revisions": PINNED_REVISIONS,
        "smoldata_sealed_task_ids": len(sealed_ids),
        "smoldata_sealed_kaggle_roots": len(sealed_roots),
        "drops": Counter(),
        "lane_counts": {},
        "lane_unique_dataset_roots": {},
    }

    # --- 1. SmolDataEnvs train metadata lookup + SmolDataEnvs-sft (4,677 verified traces) ---
    smol_tr_tb = pq.read_table(str(_hf_dl("FineEnvs/SmolDataEnvs", "data/train-00000-of-00001.parquet")))
    meta_by_tid: dict[str, dict[str, Any]] = {}
    for row in smol_tr_tb.to_pylist():
        tid = str(row.get("task_id") or "")
        kd = str(row.get("kaggle_dataset") or "").strip().lower()
        if not tid:
            continue
        if tid in sealed_ids or (kd and kd in sealed_roots):
            audit["drops"]["smoldata_train:sealed_overlap"] += 1
            continue
        meta_by_tid[tid] = {
            "kaggle_dataset": kd or tid,
            "question": str(row.get("question") or ""),
            "files": list(row.get("files") or []),
            "difficulty_tier": str(row.get("difficulty_tier") or ""),
            "reward_mode": str(row.get("reward_mode") or ""),
            "instruction": str(row.get("instruction") or ""),
        }

    sft_tb = pq.read_table(str(_hf_dl("FineEnvs/SmolDataEnvs-sft", "data/train-00000-of-00001.parquet")))
    lane_sft: list[dict[str, Any]] = []
    sft_roots: set[str] = set()
    for row in sft_tb.to_pylist():
        tid = str(row.get("task_id") or "")
        if tid not in meta_by_tid or tid in sealed_ids:
            audit["drops"]["smoldata_sft:sealed_or_unmapped"] += 1
            continue
        m = meta_by_tid[tid]
        user_instr = _norm_smol_prompt(row.get("messages")) or m["instruction"]
        if not user_instr or _CYBER_DROP_RX.search(user_instr):
            audit["drops"]["smoldata_sft:empty_or_cyber"] += 1
            continue
        sft_roots.add(m["kaggle_dataset"])
        prompt = (
            f"Data analysis task (difficulty: {row.get('difficulty_tier', m['difficulty_tier'])}).\n"
            f"Workspace files in `/workspace/input`: {json.dumps(m['files'][:12])}\n\n"
            f"Task:\n{_normalize_sandbox_paths(user_instr[:4200])}\n\n"
            "Return the complete offline JSON plan object (3-8 `steps` of bash commands using Python/pandas/duckdb, plus required non-empty `done`) that: "
            "(1) inspects actual file schemas/nulls/duplicates first, (2) validates joins/filters/denominators explicitly, "
            "(3) computes the exact answer, and (4) verifies and summarizes in `done`."
        )
        lane_sft.append(
            {
                "root_id": f"fe_smolsft:{tid}",
                "dataset_root": f"kaggle:{m['kaggle_dataset']}",
                "lane": "smoldata_sft_reconstruct",
                "source_repo": "FineEnvs/SmolDataEnvs-sft",
                "source_revision": PINNED_REVISIONS["FineEnvs/SmolDataEnvs-sft"]["rev"],
                "license_tag": "mit",
                "schema_target": "tool_call_bash_v1",
                "difficulty": str(row.get("difficulty_tier") or ""),
                "ref_files": m["files"][:12],
                "ref_n_turns": int(row.get("n_turns") or 0),
                "system": TOOL_CALL_BASH_SYSTEM,
                "prompt": prompt,
                "temperature": 0.3,
            }
        )
    rng.shuffle(lane_sft)

    # --- 2. SmolDataEnvs-multiharness-sft (4 harnesses, schema normalization) ---
    lane_mh: list[dict[str, Any]] = []
    mh_roots: set[str] = set()
    seen_mh_key: set[str] = set()
    for harness in ("opencode", "claude-code", "codex", "mini-swe-agent"):
        for sh in range(mh_shards_per_harness):
            fn = f"conversations/{harness}/train-{sh:05d}.parquet"
            try:
                p = _hf_dl("FineEnvs/SmolDataEnvs-multiharness-sft", fn)
            except (OSError, ValueError):
                audit["drops"][f"mh_missing:{fn}"] += 1
                continue
            tb = pq.read_table(str(p))
            for row in tb.to_pylist():
                tid = str(row.get("task_id") or "")
                if tid in sealed_ids:
                    audit["drops"]["mh:sealed_task_id"] += 1
                    continue
                kd = meta_by_tid[tid]["kaggle_dataset"] if tid in meta_by_tid else ""
                if kd and kd in sealed_roots:
                    audit["drops"]["mh:sealed_kaggle_root"] += 1
                    continue
                dedup_k = f"{harness}:{tid}:{row.get('turn_id', '')}"
                if dedup_k in seen_mh_key:
                    continue
                # Extract clean prompt summary + recorded completion tool call (for schema normalization target)
                pr_raw = row.get("prompt")
                cp_raw = row.get("completion")
                pr_list = json.loads(pr_raw) if isinstance(pr_raw, str) else (pr_raw or [])
                cp_list = json.loads(cp_raw) if isinstance(cp_raw, str) else (cp_raw or [])
                if not isinstance(pr_list, list) or not isinstance(cp_list, list) or not cp_list:
                    continue
                user_msgs = [str(x.get("content") or "") for x in pr_list if isinstance(x, dict) and x.get("role") == "user"]
                if not user_msgs:
                    continue
                last_comp = cp_list[0] if isinstance(cp_list[0], dict) else {}
                tc_raw = last_comp.get("tool_calls") or []
                if not tc_raw:
                    continue
                user_excerpt = "\n---\n".join(u[:1800] for u in user_msgs[-2:])[:3600]
                if _CYBER_DROP_RX.search(user_excerpt):
                    audit["drops"]["mh:cyber"] += 1
                    continue
                raw_tc_str = _normalize_sandbox_paths(json.dumps(tc_raw[:2], ensure_ascii=False)[:1800])
                user_excerpt = _normalize_sandbox_paths(user_excerpt)
                seen_mh_key.add(dedup_k)
                mh_roots.add(kd or tid)
                prompt = (
                    f"Harness schema normalization ({harness} -> `tool_call_bash_v1`, difficulty: {row.get('difficulty', '')}).\n"
                    f"Task context excerpt:\n{user_excerpt}\n\n"
                    f"Original `{harness}` tool call payload:\n```json\n{raw_tc_str}\n```\n\n"
                    "Convert this action into the canonical JSON object `{\"steps\":[{\"name\":\"bash\",\"arguments\":{\"cmd\":\"...\"}}],\"done\":\"...\"}` "
                    "(concise shell command <= 700 chars; translate non-bash read/write tools cleanly into POSIX/Python bash). "
                    "Summarize what changed during normalization in `done`."
                )
                lane_mh.append(
                    {
                        "root_id": f"fe_mh:{harness}:{tid}:{str(row.get('turn_id', ''))[:8]}",
                        "dataset_root": f"kaggle:{kd or tid}",
                        "lane": "smoldata_multiharness_norm",
                        "harness": harness,
                        "source_repo": "FineEnvs/SmolDataEnvs-multiharness-sft",
                        "source_revision": PINNED_REVISIONS["FineEnvs/SmolDataEnvs-multiharness-sft"]["rev"],
                        "license_tag": "mit-inherited",
                        "schema_target": "tool_call_bash_v1",
                        "difficulty": str(row.get("difficulty") or ""),
                        "system": TOOL_CALL_NORM_SYSTEM,
                        "prompt": prompt,
                        "temperature": 0.2,
                    }
                )
    rng.shuffle(lane_mh)

    # --- 3. MiMo-V2.6-RL-harbor-terminal (64 non-cyber terminal tasks) ---
    mimo_p = _hf_dl("FineEnvs/MiMo-V2.6-RL-harbor-terminal", "data/tasks.jsonl")
    lane_mimo: list[dict[str, Any]] = []
    mimo_roots: set[str] = set()
    for ln in mimo_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        tid = str(r.get("task_id") or "")
        instr = str(r.get("instruction") or "").strip()
        if not tid or not instr or _CYBER_DROP_RX.search(tid) or _CYBER_DROP_RX.search(instr):
            audit["drops"]["mimo:cyber_or_empty"] += 1
            continue
        mimo_roots.add(tid)
        prompt = (
            f"Long-horizon terminal task (`{tid}`, domain: {r.get('domain', 'terminal')}).\n\n"
            f"Instruction:\n{_normalize_sandbox_paths(instr[:4200])}\n\n"
            "Return the JSON plan object (`steps` with 3-8 concise offline commands covering workspace/file inspection, "
            "implementation, and independent verification tests; plus required non-empty `done` summary)."
        )
        lane_mimo.append(
            {
                "root_id": f"fe_mimo:{tid}",
                "dataset_root": f"mimo:{tid}",
                "lane": "mimo_harbor_terminal_norm",
                "source_repo": "FineEnvs/MiMo-V2.6-RL-harbor-terminal",
                "source_revision": PINNED_REVISIONS["FineEnvs/MiMo-V2.6-RL-harbor-terminal"]["rev"],
                "license_tag": "apache-2.0",
                "schema_target": "tool_call_bash_v1",
                "difficulty": "long_horizon",
                "system": TOOL_CALL_BASH_SYSTEM,
                "prompt": prompt,
                "temperature": 0.3,
            }
        )
    rng.shuffle(lane_mimo)

    # --- 4. PortSimEnv train ONLY (1,050 exact CPU-verifiable berth plans) ---
    port_tb = pq.read_table(str(_hf_dl("FineEnvs/PortSimEnv", "tasks/train.parquet")))
    lane_port: list[dict[str, Any]] = []
    port_roots: set[str] = set()
    for row in port_tb.to_pylist():
        tid = str(row.get("task_id") or "")
        if str(row.get("split") or "") != "train":
            audit["drops"]["portsim:non_train"] += 1
            continue
        task_obj = json.loads(str(row["task"]))
        qkey = f"{row.get('quay')}:w{row.get('week')}"
        port_roots.add(qkey)
        prompt = (
            f"{str(row.get('situation') or '').strip()[:6500]}\n\n"
            f"Produce a feasible berth plan for ALL {len(task_obj.get('ships', []))} ships (ids 0..{len(task_obj.get('ships', []))-1}). "
            "Minimize total delay + section-move penalty. Output ONLY the JSON array."
        )
        lane_port.append(
            {
                "root_id": f"fe_portsim:{tid}",
                "dataset_root": f"portsim:{qkey}",
                "lane": "portsim_berth_plan",
                "source_repo": "FineEnvs/PortSimEnv",
                "source_revision": PINNED_REVISIONS["FineEnvs/PortSimEnv"]["rev"],
                "license_tag": "cc-by-sa-4.0",
                "schema_target": "portsim_json_plan_v1",
                "difficulty": str(row.get("difficulty") or ""),
                "task_json": task_obj,
                "optimal_cost": float(row["optimal_cost"]),
                "greedy_cost": float(row["greedy_cost"]),
                "naive_cost": float(row["naive_cost"]),
                "proven_optimal": bool(row.get("proven_optimal")),
                "system": PORTSIM_SYSTEM_STRICT,
                "prompt": prompt,
                "temperature": 0.1,
            }
        )
    rng.shuffle(lane_port)
    # Schedule easier PortSim instances first so early stream yields verified feasible solutions
    _port_rank = {"easy": 0, "medium": 1, "normal": 1, "busy": 2, "hard": 2, "storm": 3, "extreme": 4}
    lane_port.sort(key=lambda x: _port_rank.get(str(x.get("difficulty") or "").lower(), 2))

    # --- 5. FineProofs-RL train (hidden rubrics kept OUT of prompt!) ---
    fp_tb = pq.read_table(str(_hf_dl("lm-provers/FineProofs-RL", "data/train-00000-of-00001.parquet")))
    fp_rows = fp_tb.to_pylist()
    rng.shuffle(fp_rows)
    lane_fp: list[dict[str, Any]] = []
    fp_roots: set[str] = set()
    for row in fp_rows[:fineproofs_limit]:
        prob = str(row.get("problem") or "").strip()
        if not prob or len(prob) > 4000:
            continue
        ph = hashlib.sha256(prob.encode("utf-8", errors="ignore")).hexdigest()[:16]
        src = str(row.get("source") or "olympiad")
        fp_roots.add(f"{src}:{ph}")
        lane_fp.append(
            {
                "root_id": f"fe_fineproofs:{ph}",
                "dataset_root": f"fineproofs:{src}:{ph}",
                "lane": "fineproofs_olympiad",
                "source_repo": "lm-provers/FineProofs-RL",
                "source_revision": PINNED_REVISIONS["lm-provers/FineProofs-RL"]["rev"],
                "license_tag": "unlisted-hf-research",
                "schema_target": "structured_proof_v1",
                "difficulty": src,
                "hidden_rubric_sha256": hashlib.sha256(str(row.get("rubrics") or "").encode("utf-8", errors="ignore")).hexdigest()[:16],
                "hidden_reward_mean": float(row.get("reward_mean") or 0.0),
                "system": FINEPROOFS_SYSTEM,
                "prompt": f"Problem:\n{prob}",
                "temperature": 0.3,
            }
        )

    pools = {
        "smoldata_sft_reconstruct": lane_sft,
        "smoldata_multiharness_norm": lane_mh,
        "mimo_harbor_terminal_norm": lane_mimo,
        "portsim_berth_plan": lane_port,
        "fineproofs_olympiad": lane_fp,
    }
    audit["lane_counts"] = {k: len(v) for k, v in pools.items()}
    audit["lane_unique_dataset_roots"] = {
        "smoldata_sft_reconstruct": len(sft_roots),
        "smoldata_multiharness_norm": len(mh_roots),
        "mimo_harbor_terminal_norm": len(mimo_roots),
        "portsim_berth_plan": len(port_roots),
        "fineproofs_olympiad": len(fp_roots),
    }
    audit["drops"] = dict(audit["drops"])
    return pools, audit


# --- Deterministic CPU verifiers ---

def verify_portsim_plan(task_obj: dict[str, Any], plan: Any) -> dict[str, Any]:
    """Exact CPU rule checker + cost evaluator for FineEnvs/PortSimEnv."""
    if not isinstance(plan, list):
        return {"parsed": False, "feasible": False, "n_violations": 1, "violations": ["not_a_list"]}
    ships = task_obj.get("ships") or []
    rules = task_obj.get("rules") or {}
    first_sec = int(task_obj.get("first_section", 0))
    last_sec = int(task_obj.get("last_section", 0))
    crane_rate = float(rules.get("crane_rate", 28))
    crane_pool = int(rules.get("crane_pool", 999))
    max_moves = int(rules.get("max_moves_per_hour", 999))
    crane_outages = rules.get("crane_outages") or []
    no_moves = rules.get("no_moves") or []
    blocks = task_obj.get("blocks") or []

    by_ship: dict[int, dict[str, Any]] = {}
    violations: list[str] = []
    for entry in plan:
        if not isinstance(entry, dict):
            violations.append("entry_not_dict")
            continue
        try:
            sid = int(entry["ship"])
            bh = int(entry["berth_hour"])
            sec = int(entry["section"])
            cr = int(entry["cranes"])
        except (KeyError, TypeError, ValueError):
            violations.append("bad_entry_fields")
            continue
        if sid in by_ship:
            violations.append(f"dup_ship:{sid}")
        by_ship[sid] = {"berth_hour": bh, "section": sec, "cranes": cr}

    if len(by_ship) != len(ships):
        violations.append(f"ship_count:{len(by_ship)}!={len(ships)}")

    def in_no_move(h: int, sh: dict[str, Any]) -> bool:
        sid = int(sh["id"])
        length_m = float(sh.get("length_m") or 0.0)
        for nm in no_moves:
            s0 = int(nm.get("start", 0))
            e0 = int(nm.get("end", 0))
            applies = nm.get("ships")
            min_len = float(nm.get("min_length", 0.0) or 0.0)
            if s0 <= h < e0 and length_m >= min_len and (applies is None or sid in applies):
                return True
        return False

    def avail_cranes(h: int) -> int:
        c = crane_pool
        for out in crane_outages:
            if int(out.get("start", 0)) <= h < int(out.get("end", 0)):
                c -= int(out.get("cranes", 0))
        return max(0, c)

    occ: dict[tuple[int, int], int] = {}
    crane_use: dict[int, int] = Counter()
    moves_use: dict[int, int] = Counter()
    total_cost = 0

    # Preload closed / occupied blocks
    block_cranes: dict[int, int] = Counter()
    for blk in blocks:
        b_s, b_e = int(blk.get("start", 0)), int(blk.get("end", 0))
        b_f, b_l = int(blk.get("first", 0)), int(blk.get("last", -1))
        b_cr = int(blk.get("cranes", 0))
        for h in range(b_s, b_e):
            if b_cr > 0:
                block_cranes[h] += b_cr
            for s in range(b_f, b_l + 1):
                occ[(h, s)] = -1

    for sh in ships:
        sid = int(sh["id"])
        if sid not in by_ship:
            continue
        p = by_ship[sid]
        bh, sec, cr = p["berth_hour"], p["section"], p["cranes"]
        arr = int(sh.get("arrival", 0))
        n_sec = int(sh.get("sections", 1))
        min_c = int(sh.get("min_cranes", 1))
        max_c = int(sh.get("max_cranes", crane_pool))
        moves = float(sh.get("workload", sh.get("handling", 0)))
        if "moves" in sh and sh["moves"] is not None:
            moves = float(sh["moves"])
            work_h = math.ceil(moves / max(1.0, crane_rate * cr)) if cr > 0 else 9999
        else:
            # Some rows express handling hours as baseline at std_cranes
            std_c = max(1, int(sh.get("std_cranes", 1)))
            work_h = math.ceil((float(sh.get("handling", 1)) * std_c) / max(1, cr))

        if bh < arr:
            violations.append(f"early:{sid}")
        if not (min_c <= cr <= max_c):
            violations.append(f"cranes_range:{sid}")
        if sec < first_sec or (sec + n_sec - 1) > last_sec:
            violations.append(f"oob_sec:{sid}")
        if in_no_move(bh, sh):
            violations.append(f"berth_nomove:{sid}")

        dep_work = bh + work_h
        dep = dep_work
        while in_no_move(dep, sh) and dep < dep_work + 200:
            dep += 1

        moves_use[bh] += 1
        moves_use[dep] += 1
        for h in range(bh, dep):
            if h < dep_work:
                crane_use[h] += cr
            for s in range(sec, sec + n_sec):
                if (h, s) in occ:
                    violations.append(f"overlap:{sid}@{h},{s}")
                    break
                occ[(h, s)] = sid

        due = int(sh.get("due", dep))
        weight = int(sh.get("weight", 1))
        delay = max(0, dep - due)
        total_cost += weight * n_sec * delay
        ps = sh.get("planned_section")
        if ps is not None and int(ps) != sec:
            total_cost += 5
        bd = sh.get("berth_deadline")
        if bd is not None and bh > int(bd):
            total_cost += (bh - int(bd)) * int(sh.get("deadline_penalty", 0))

    for h, used in crane_use.items():
        if used + block_cranes[h] > avail_cranes(h):
            violations.append(f"crane_cap@{h}")
    for h, mv in moves_use.items():
        if mv > max_moves:
            violations.append(f"moves_cap@{h}")

    uniq_v = sorted(set(violations))
    return {
        "parsed": True,
        "feasible": len(uniq_v) == 0,
        "n_violations": len(uniq_v),
        "violations": uniq_v[:10],
        "cost": total_cost,
    }


def render_tool_call_bash_v1(content: str) -> tuple[str | None, dict[str, Any]]:
    """Parse JSON `{"steps":[...],"done":"..."}` (or native `<tool_call>` tags) into exact `tool_call_bash_v1`."""
    clean = _strip_think(content)
    foreign = bool(_FOREIGN_WRAPPER_RX.search(clean))
    cmds: list[str] = []
    done_txt = ""
    invalid_calls = 0

    obj = _parse_json_any(clean)
    if isinstance(obj, dict) and isinstance(obj.get("steps"), list):
        for st in obj["steps"]:
            if (
                isinstance(st, dict)
                and st.get("name") == "bash"
                and isinstance(st.get("arguments"), dict)
                and isinstance(st["arguments"].get("cmd"), str)
                and st["arguments"]["cmd"].strip()
            ):
                cmds.append(st["arguments"]["cmd"].strip())
            else:
                invalid_calls += 1
        done_txt = str(obj.get("done") or obj.get("summary") or "").strip()
    else:
        for b in _TC_BLOCK_RX.findall(clean):
            try:
                o = json.loads(b.strip())
                if isinstance(o, dict) and o.get("name") == "bash" and isinstance(o.get("arguments"), dict):
                    c = o["arguments"].get("cmd")
                    if isinstance(c, str) and c.strip():
                        cmds.append(c.strip())
                    else:
                        invalid_calls += 1
                else:
                    invalid_calls += 1
            except (json.JSONDecodeError, TypeError, ValueError):
                invalid_calls += 1
        m_done = re.search(r"DONE:\s*(.+)", clean)
        if m_done:
            done_txt = m_done.group(1).strip()

    if not cmds:
        return None, {
            "valid_tool_calls": 0,
            "invalid_tool_calls": invalid_calls,
            "foreign_wrapper_leak": foreign,
            "max_cmd_chars": 0,
            "has_done": bool(done_txt),
        }
    rendered_lines = [
        "<tool_call>"
        + json.dumps({"name": "bash", "arguments": {"cmd": c}}, ensure_ascii=False, separators=(",", ":"))
        + "</tool_call>"
        for c in cmds
    ]
    if done_txt:
        rendered_lines.append(f"DONE: {done_txt}")
    return "\n".join(rendered_lines), {
        "valid_tool_calls": len(cmds),
        "invalid_tool_calls": invalid_calls,
        "foreign_wrapper_leak": foreign,
        "max_cmd_chars": max(len(c) for c in cmds),
        "has_done": bool(done_txt),
    }


def grade_fineenvs_output(item: dict[str, Any], content: str) -> dict[str, Any]:
    """Deterministic contract grader per FineEnvs lane (zero fake execution claims!)."""
    clean = _strip_think(content)
    lane = item["lane"]
    if lane == "portsim_berth_plan":
        obj = _parse_json_any(clean)
        v = verify_portsim_plan(item["task_json"], obj)
        opt = float(item["optimal_cost"])
        grd = float(item["greedy_cost"])
        nve = float(item["naive_cost"])
        cost = float(v.get("cost", 1e9))
        return {
            **v,
            "optimal_cost": opt,
            "greedy_cost": grd,
            "naive_cost": nve,
            "exact_optimal": bool(v.get("feasible") and cost <= opt + 1e-6),
            "beats_greedy": bool(v.get("feasible") and cost < grd),
            "beats_naive": bool(v.get("feasible") and cost < nve),
            "gap_to_opt": round(cost - opt, 2) if v.get("feasible") else None,
            "execution_verified": bool(v.get("feasible")),
            "all_pass": bool(v.get("feasible") and cost < nve),
        }

    if lane in ("smoldata_sft_reconstruct", "smoldata_multiharness_norm", "mimo_harbor_terminal_norm"):
        rendered, meta = render_tool_call_bash_v1(clean)
        strict_json_parsed = False
        try:
            strict_clean = clean
            m_fence = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", strict_clean, flags=re.DOTALL)
            if m_fence:
                strict_clean = m_fence.group(1).strip()
            strict_obj = json.loads(strict_clean)
            strict_json_parsed = isinstance(strict_obj, dict) and isinstance(strict_obj.get("steps"), list)
        except (json.JSONDecodeError, TypeError, ValueError):
            strict_json_parsed = False
        mentions_ref = True
        if lane == "smoldata_sft_reconstruct" and item.get("ref_files"):
            hay = (rendered or clean).lower()
            mentions_ref = any(str(f).lower() in hay for f in item["ref_files"])
        schema_ok = (
            meta["valid_tool_calls"] >= 1
            and meta["invalid_tool_calls"] == 0
            and not meta["foreign_wrapper_leak"]
            and meta["max_cmd_chars"] <= 760
            and rendered is not None
        )
        as_logged_pass = bool(schema_ok and meta["has_done"] and mentions_ref)
        if lane == "mimo_harbor_terminal_norm":
            return {
                "parsed": meta["valid_tool_calls"] >= 1,
                "strict_json_parsed": strict_json_parsed,
                "schema_ok": schema_ok,
                **meta,
                "mentions_ref_file": mentions_ref,
                "execution_verified": False,  # No Docker/Harbor sandbox executed
                "label_quarantined": True,
                "eligible_for_training": False,
                "quarantine_reason": (
                    "FORMAT_CONTRACT_ARTIFACT_NOT_CAPABILITY_GAP: single-shot `done` key vs "
                    "trailing-`}}` raw_decode repair and read-only stubs without sandbox execution"
                ),
                "as_logged_contract_pass": as_logged_pass,
                "all_pass": False,  # Quarantined until strict JSON + real sandbox execution verify completion
            }
        return {
            "parsed": meta["valid_tool_calls"] >= 1,
            "strict_json_parsed": strict_json_parsed,
            "schema_ok": schema_ok,
            **meta,
            "mentions_ref_file": mentions_ref,
            "execution_verified": False,  # Honest: no Kaggle/Docker sandbox executed
            "all_pass": as_logged_pass,
        }

    if lane == "fineproofs_olympiad":
        nonempty = len(clean) >= 120
        has_struct = bool(
            re.search(
                r"(?:^|\n)\s*(?:#{1,4}\s*|\*{1,2})?(?:1\.|Step\s+1|Claim|Case\s+1|Lemma|Proof|Setup|Construction)",
                clean,
                re.IGNORECASE,
            )
        )
        has_end = bool(re.search(r"(?:therefore|thus|hence|conclude|qed|□|completes the proof)", clean, re.IGNORECASE))
        return {
            "parsed": nonempty,
            "char_len": len(clean),
            "has_structure": has_struct,
            "has_conclusion": has_end,
            "rubric_judge_verified": False,  # Hidden rubric kept for future RLVR/judge grading
            "execution_verified": False,
            "all_pass": bool(nonempty and has_struct and has_end),
        }

    return {"parsed": False, "all_pass": False}
