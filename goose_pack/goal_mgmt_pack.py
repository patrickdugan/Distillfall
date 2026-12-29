"""Pack verified `gm_train_60` Goose Goal-Management rollouts into Aleph + Chat SFT delta packs.

Strictly excludes ALL `gm_eval_24_SEALED` roots (asserts 0 overlap via `suite_seal.json`),
deduplicates by `(root_id, teacher, trajectory_sha256)`, masks prompt/tool-result tokens,
and renders every assistant tool call in canonical `<tool_call>{...}</tool_call>` syntax matching
`dg-goose-sft-pack-v1`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from df_omega.corpus import _encode_chat_messages
from goose_pack.builder import _fast_span_weights, _scrub_check_file
from goose_pack.goal_mgmt_collect import GOAL_SYS_ADDENDUM
from goose_pack.goal_mgmt_scorer import score_goal_episode


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _episode_to_chat_messages(ep: dict[str, Any]) -> list[dict[str, str]]:
    """Convert one verified Goose episode's tool_events + final_text into clean `<tool_call>` ChatML."""
    # Look up original prompt from last turn or case file
    turns = ep.get("turns") or []
    user_prompt = ""
    if turns:
        for m in (turns[0].get("messages_sent") or turns[0].get("visited_messages") or []):
            if m.get("role") == "user" and str(m.get("content") or "").strip():
                user_prompt = str(m["content"]).strip()
                break
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": GOAL_SYS_ADDENDUM},
        {"role": "user", "content": user_prompt},
    ]
    for ev in ep.get("tool_events") or []:
        tname = str(ev.get("tool") or "").split("__")[-1]
        targs = ev.get("arguments") or {}
        tres = ev.get("result") or {}
        msgs.append(
            {
                "role": "assistant",
                "content": "<tool_call>" + json.dumps({"name": tname, "arguments": targs}, separators=(",", ":")) + "</tool_call>",
            }
        )
        prefix = "Tool error" if ev.get("is_error") else "Tool result"
        msgs.append(
            {
                "role": "user",
                "content": f"{prefix} ({tname}): {json.dumps(tres, separators=(',', ':'))}",
            }
        )
    msgs.append({"role": "assistant", "content": str(ep.get("final_text") or "").strip()})
    return msgs


def build_goal_mgmt_delta_pack(
    *,
    episodes_root: Path,
    seal_path: Path,
    cases_path: Path,
    tokenizer_dir: Path,
    out_dir: Path,
    report_dir: Path,
    max_seq_len: int = 4096,
    seed: int = 20261229,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    sealed_ids = set(seal.get("eval_root_ids") or [])
    cases_by_id = {c["root_id"]: c for c in json.loads(cases_path.read_text(encoding="utf-8"))}
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))

    seen_dedup: set[str] = set()
    by_teacher_rows = Counter()
    by_teacher_sup = Counter()
    by_family_rows = Counter()
    by_family_sup = Counter()
    rej = Counter()
    aleph_rows: list[dict[str, Any]] = []
    chat_rows: list[dict[str, Any]] = []

    for teacher_dir in sorted((episodes_root / "episodes").iterdir()):
        if not teacher_dir.is_dir():
            continue
        teacher = teacher_dir.name
        for ep_file in sorted(teacher_dir.glob("*_episode.json")):
            ep = json.loads(ep_file.read_text(encoding="utf-8"))
            rid = str(ep.get("root_id") or "")
            if rid in sealed_ids or ep.get("split") != "train":
                rej["sealed_or_non_train_excluded"] += 1
                continue
            # Re-score strictly on real agent turns (excluding Goose's n_tools=0 background title call)
            case = cases_by_id.get(rid)
            turns = ep.get("turns") or []
            agent_turns = [t for t in turns if len(t.get("tools_sent") or t.get("permitted_tools") or []) > 0]
            if case is not None:
                v_fair = score_goal_episode(
                    case,
                    tool_events=ep.get("tool_events") or [],
                    final_text=ep.get("final_text") or "",
                    n_asst_turns=len(agent_turns) if agent_turns else len(turns),
                )
                passed = bool(v_fair["strict_pass"])
                verdict_eff = v_fair
            else:
                verdict_eff = ep.get("verdict") or {}
                passed = bool(verdict_eff.get("strict_pass"))
            if not passed:
                rej[f"failed_verifier:{teacher}"] += 1
                continue
            dk = f"{rid}|{teacher}|{ep.get('trajectory_sha256')}"
            if dk in seen_dedup:
                rej["duplicate_trajectory"] += 1
                continue
            seen_dedup.add(dk)

            msgs = _episode_to_chat_messages(ep)
            if not msgs[1]["content"] and rid in cases_by_id:
                msgs[1]["content"] = cases_by_id[rid]["prompt"]
            if not msgs[-1]["content"]:
                rej["empty_final_text"] += 1
                continue
            enc = _encode_chat_messages(tok, msgs, masked_asst_indices=set(), max_seq_len=max_seq_len)
            if enc is None:
                rej["len_gt_max_or_empty"] += 1
                continue
            ids, mask, sy, us, asst, _ = enc
            norm_mask = [1 if m else 0 for m in mask]
            n_sup = int(sum(norm_mask))
            sw, rw = _fast_span_weights(norm_mask, asst, is_replay=False, seed=seed + len(aleph_rows))
            item_id = f"gm:{teacher}:{rid}"
            fam = str(ep.get("family") or "goal_mgmt")

            aleph_rows.append(
                {
                    "item_id": item_id,
                    "root_id": rid,
                    "app_scope": "goose_goal_mgmt",
                    "lane": fam,
                    "family": fam,
                    "source": f"goose_goal_mgmt:{teacher}",
                    "rtr_lane": "verified_correction" if verdict_eff.get("tool_errors", 0) > 0 else "verified_accept",
                    "license_tag": f"first_party_goal_mgmt_{teacher}",
                    "is_replay": False,
                    "n_tokens": len(ids),
                    "n_sup": n_sup,
                    "input_ids": ids,
                    "loss_mask": norm_mask,
                    "span_weights": sw,
                    "rand_weights": rw,
                }
            )
            chat_rows.append(
                {
                    "item_id": item_id,
                    "root_id": rid,
                    "app_scope": "goose_goal_mgmt",
                    "family": fam,
                    "source": f"goose_goal_mgmt:{teacher}",
                    "rtr_lane": "verified_correction" if verdict_eff.get("tool_errors", 0) > 0 else "verified_accept",
                    "license_tag": f"first_party_goal_mgmt_{teacher}",
                    "is_replay": False,
                    "n_tokens": len(ids),
                    "n_sup": n_sup,
                    "system": sy,
                    "user": us,
                    "assistant": asst,
                    "messages": msgs,
                }
            )
            by_teacher_rows[teacher] += 1
            by_teacher_sup[teacher] += n_sup
            by_family_rows[fam] += 1
            by_family_sup[fam] += n_sup

    # Fail-closed sealed leak check
    leak_cnt = sum(1 for r in aleph_rows if r["root_id"] in sealed_ids)
    assert leak_cnt == 0, f"Sealed leak detected: {leak_cnt}"

    out_dir.mkdir(parents=True, exist_ok=True)
    aleph_p = out_dir / "dg_goose_goal_mgmt_v1_aleph.jsonl"
    chat_p = out_dir / "dg_goose_goal_mgmt_v1_chat.jsonl"
    with aleph_p.open("w", encoding="utf-8", newline="\n") as fa:
        for r in aleph_rows:
            fa.write(json.dumps(r, separators=(",", ":")) + "\n")
    with chat_p.open("w", encoding="utf-8", newline="\n") as fc:
        for r in chat_rows:
            fc.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    aleph_gz = out_dir / "dg_goose_goal_mgmt_v1_aleph.jsonl.gz"
    chat_gz = out_dir / "dg_goose_goal_mgmt_v1_chat.jsonl.gz"
    for src, dst in ((aleph_p, aleph_gz), (chat_p, chat_gz)):
        with src.open("rb") as sf, gzip.open(dst, "wb", compresslevel=6) as df:
            for chunk in iter(lambda: sf.read(1 << 20), b""):
                df.write(chunk)

    tot_sup = sum(r["n_sup"] for r in aleph_rows)
    manifest = {
        "schema": "dg_goose_goal_mgmt_pack.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "tokenizer_label": tokenizer_dir.name,
        "total_rows": len(aleph_rows),
        "unique_train_roots": len({r["root_id"] for r in aleph_rows}),
        "total_tokens": sum(r["n_tokens"] for r in aleph_rows),
        "total_supervised_tokens": tot_sup,
        "leak_overlap_count": leak_cnt,
        "by_teacher": {
            t: {"rows": int(by_teacher_rows[t]), "sup_tokens": int(by_teacher_sup[t])}
            for t in sorted(by_teacher_rows)
        },
        "by_family": {
            f: {"rows": int(by_family_rows[f]), "sup_tokens": int(by_family_sup[f])}
            for f in sorted(by_family_rows)
        },
        "rejections": dict(sorted(rej.items())),
        "artifacts": {
            p.name: {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}
            for p in (aleph_p, chat_p, aleph_gz, chat_gz)
        },
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    mp = report_dir / "pack_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert _scrub_check_file(mp) == 0, "Scrub failed on pack_manifest.json"
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-root", type=Path, required=True)
    ap.add_argument("--seal", type=Path, default=Path("runs/dg-goose-goal-mgmt-v1/suites/suite_seal.json"))
    ap.add_argument("--cases", type=Path, default=Path("runs/dg-goose-goal-mgmt-v1/suites/gm_train_60.json"))
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--report-dir", type=Path, default=Path("runs/dg-goose-goal-mgmt-v1"))
    args = ap.parse_args()
    m = build_goal_mgmt_delta_pack(
        episodes_root=args.episodes_root,
        seal_path=args.seal,
        cases_path=args.cases,
        tokenizer_dir=args.tokenizer_dir,
        out_dir=args.out_dir,
        report_dir=args.report_dir,
    )
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
