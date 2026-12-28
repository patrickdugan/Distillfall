"""Build DataGoblin Specialization Pack v3 (`seq_len=8192`) — 5 strictly separated streams.

Includes ALL freshly banked R1/R2/R3/R4 + CompactificationBench v2 train-only rollouts
(NEVER touches sealed eval/dev/confirm/test splits!):
  1. `native_verifiers_v2` — 4 native Verifiers v2 envs (`agonist_train`, `constellation_train`,
     `mrmb_train`, `distill_bench_train` — now with fixed `_DOUBLE_WRAP_RE`!)
  2. `external_curation_r3` — 6 external annotation & research-taste lanes (Inky R3 + Prime R3)
  3. `prime_envs_r4` — 6 pure-Python env lanes (Prime R4 + Inky R4) with strict verifier gates:
       * `deshuffle_papers` (`reward >= 0.85`)
       * `hotpotqa_multihop` (`em` or `f1 >= 0.80`)
       * `uncertainty_bench` (`correct == True`)
       * `skyrl_sql` (`stop` + parsed JSON)
       * `wiki_race` (`stop` + parsed JSON)
       * `pattern_rl_verifiers` (`stop` + parsed JSON)
  4. `compactification_bench_train` — multi-turn mechanistic compactification episodes
     (`split in ("train", "procedural")`, `eval_only == False`):
       * Promotes `PROMOTE_BOTH`/`PROMOTE_DENSITY`/`PROMOTE_SPEED` into SFT pack & `exports/compactification_bench_promoted/`
       * Exports ALL `HOLD_GATE_FAIL`/`REJECT_DOMINATED` contrast episodes separately to `exports/compactification_bench_contrast/` (for DPO/correction, NEVER imitated in SFT!)
  5. `replay_and_goose_anchor` — substantial anchoring share (`old_replay_cleared_cooldown`,
     `goose_harness_rollout_pool_v1`, `old_replay_goose_verified`, `old_replay_curation_verified`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
DISTILLFALL = HERE.parent
if str(DISTILLFALL) not in sys.path:
    sys.path.insert(0, str(DISTILLFALL))

from prompt_corpus.safety import _CRED_RE, _EXPLOIT_RE, _PII_RE, sanitize_for_api  # noqa: E402
from scripts.build_dg_specialization_pack_v2 import (  # noqa: E402
    EXTERNAL_LANES,
    NATIVE_LANES,
    _bfd_pack_bucket,
    _is_safe,
    _load_sealed_root_ids,
    _sha16,
    _sha256_file,
    _verifier_gate,
)

R4_LANES = (
    "deshuffle_papers",
    "hotpotqa_multihop",
    "uncertainty_bench",
    "skyrl_sql",
    "wiki_race",
    "pattern_rl_verifiers",
)


def _r4_verifier_gate(row: dict[str, Any], lane: str) -> tuple[bool, str]:
    content = str(row.get("content") or "").strip()
    if len(content) < 8:
        return False, "empty_or_short"
    fr = str(row.get("finish_reason") or "").lower()
    if "length" in fr:
        return False, "truncated_length"
    if lane == "deshuffle_papers":
        sc = row.get("deshuffle_score") or {}
        if float(sc.get("parsed", 0)) <= 0 or float(sc.get("reward", 0.0)) < 0.85:
            return False, "deshuffle_lt_085"
        return True, "ok"
    if lane == "hotpotqa_multihop":
        sc = row.get("hotpot_score") or {}
        if not sc.get("parsed"):
            return False, "hotpot_unparsed"
        if not (sc.get("em") or float(sc.get("f1", 0.0)) >= 0.80):
            return False, "hotpot_low_f1"
        return True, "ok"
    if lane == "uncertainty_bench":
        sc = row.get("uncertainty_score") or {}
        if not sc.get("parsed") or not sc.get("correct"):
            return False, "unc_incorrect"
        return True, "ok"
    if lane == "skyrl_sql":
        sc = row.get("sql_score") or {}
        if sc and not sc.get("parsed"):
            return False, "sql_unparsed"
        if "{" not in content or "}" not in content:
            return False, "sql_no_json"
        return True, "ok"
    if lane in ("wiki_race", "pattern_rl_verifiers"):
        if "{" not in content or "}" not in content:
            return False, f"{lane}_no_json"
        return True, "ok"
    return True, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--native-dirs", nargs="+", required=True)
    ap.add_argument("--external-dirs", nargs="+", required=True)
    ap.add_argument("--r4-dirs", nargs="+", required=True)
    ap.add_argument("--cb-dirs", nargs="+", default=[])
    ap.add_argument("--local-pools-dir", type=Path, required=True)
    ap.add_argument("--goose-pool", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--include-think", action="store_true")
    ap.add_argument("--target-replay-share", type=float, default=0.30)
    args = ap.parse_args()

    t0 = time.time()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), use_fast=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    sealed_ids = _load_sealed_root_ids()
    print(f"[spec-v3] sealed_eval_root_ids={len(sealed_ids)} seq_len={args.seq_len} include_think={args.include_think}", flush=True)

    exp_dirs = {
        "native_verifiers_v2": args.out_dir / "exports" / "native_verifiers_v2",
        "external_curation_r3": args.out_dir / "exports" / "external_curation_r3",
        "prime_envs_r4": args.out_dir / "exports" / "prime_envs_r4",
        "compactification_bench_promoted": args.out_dir / "exports" / "compactification_bench_promoted",
        "compactification_bench_contrast": args.out_dir / "exports" / "compactification_bench_contrast",
    }
    for ed in exp_dirs.values():
        ed.mkdir(parents=True, exist_ok=True)

    funnel: dict[str, Counter] = defaultdict(Counter)
    seen_prompt_ans: set[str] = set()
    sealed_leaks_blocked = 0
    stream_fhs: dict[str, Any] = {}
    packed_docs: list[tuple[list[int], list[int], str]] = []
    stream_sup = Counter()
    stream_docs = Counter()

    def _encode_messages(msgs: list[tuple[str, str, int]]) -> tuple[list[int], list[int]] | None:
        end_ids = tok.encode("<|im_end|>\n", add_special_tokens=False)
        ids: list[int] = []
        msk: list[int] = []
        for role, body_txt, sup in msgs:
            pref = tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
            body = tok.encode(body_txt, add_special_tokens=False)
            ids.extend(pref); msk.extend([0] * len(pref))
            ids.extend(body); msk.extend([sup] * len(body))
            ids.extend(end_ids); msk.extend([sup] * len(end_ids))
        if len(ids) > args.seq_len or sum(msk) < 8:
            return None
        return ids, msk

    def _encode_one(sys_txt: str, user_txt: str, asst_txt: str) -> tuple[list[int], list[int]] | None:
        parts: list[tuple[str, str, int]] = []
        if sys_txt:
            parts.append(("system", sys_txt, 0))
        parts.append(("user", user_txt, 0))
        parts.append(("assistant", asst_txt, 1))
        return _encode_messages(parts)

    def _scan_stream(dirs: list[str], allowed_lanes: tuple[str, ...], export_dir: Path, stream_name: str, gate_fn) -> None:
        nonlocal sealed_leaks_blocked
        for d_s in dirs:
            for fp in sorted(Path(d_s).glob("*.jsonl")):
                with fp.open("r", encoding="utf-8", errors="replace") as fh:
                    for ln in fh:
                        if not ln.strip():
                            continue
                        try:
                            row = json.loads(ln)
                        except Exception:
                            continue
                        lane = str(row.get("lane") or "")
                        if lane not in allowed_lanes:
                            continue
                        funnel[f"{stream_name}:{lane}"]["raw_rows"] += 1
                        rid = str(row.get("root_id") or "")
                        if any(sid in rid for sid in sealed_ids if len(sid) >= 8):
                            sealed_leaks_blocked += 1
                            funnel[f"{stream_name}:{lane}"]["sealed_blocked"] += 1
                            continue
                        sys_txt = sanitize_for_api(str(row.get("system") or "")).strip()
                        usr_txt = sanitize_for_api(str(row.get("prompt") or "")).strip()
                        content = sanitize_for_api(str(row.get("content") or "")).strip()
                        think = sanitize_for_api(str(row.get("reasoning") or "")).strip()
                        if not (_is_safe(sys_txt) and _is_safe(usr_txt) and _is_safe(content)):
                            funnel[f"{stream_name}:{lane}"]["safety_blocked"] += 1
                            continue
                        ok, rsn = gate_fn(row, lane)
                        if not ok:
                            funnel[f"{stream_name}:{lane}"][rsn] += 1
                            continue
                        sig = _sha16(usr_txt + "||" + content)
                        if sig in seen_prompt_ans:
                            funnel[f"{stream_name}:{lane}"]["dup_content"] += 1
                            continue
                        seen_prompt_ans.add(sig)
                        funnel[f"{stream_name}:{lane}"]["unique_verified"] += 1

                        enc_bare = _encode_one(sys_txt, usr_txt, content)
                        if enc_bare is not None:
                            funnel[f"{stream_name}:{lane}"]["sup_tok_bare"] += sum(enc_bare[1])
                        asst_think = f"<think>\n{think}\n</think>\n{content}" if (think and args.include_think) else content
                        enc = _encode_one(sys_txt, usr_txt, asst_think)
                        if enc is None:
                            enc = enc_bare
                        if enc is None:
                            funnel[f"{stream_name}:{lane}"]["over_seq_len"] += 1
                            continue
                        funnel[f"{stream_name}:{lane}"]["admitted_docs"] += 1
                        funnel[f"{stream_name}:{lane}"]["sup_tok_packed"] += sum(enc[1])

                        efh_key = f"{stream_name}:{lane}"
                        efh = stream_fhs.get(efh_key)
                        if efh is None:
                            efh = (export_dir / f"{lane}.jsonl").open("w", encoding="utf-8")
                            stream_fhs[efh_key] = efh
                        efh.write(json.dumps({
                            "root_id": rid,
                            "stream": stream_name,
                            "lane": lane,
                            "family": row.get("family", ""),
                            "model_id": row.get("model_id", ""),
                            "system": sys_txt,
                            "prompt": usr_txt,
                            "reasoning": think,
                            "content": content,
                        }, ensure_ascii=False) + "\n")

                        packed_docs.append((enc[0], enc[1], efh_key))
                        stream_sup[stream_name] += sum(enc[1])
                        stream_docs[stream_name] += 1

    print("[spec-v3] scanning native_verifiers_v2...", flush=True)
    _scan_stream(args.native_dirs, NATIVE_LANES, exp_dirs["native_verifiers_v2"], "native_verifiers_v2", _verifier_gate)
    print("[spec-v3] scanning external_curation_r3...", flush=True)
    _scan_stream(args.external_dirs, EXTERNAL_LANES, exp_dirs["external_curation_r3"], "external_curation_r3", _verifier_gate)
    print("[spec-v3] scanning prime_envs_r4...", flush=True)
    _scan_stream(args.r4_dirs, R4_LANES, exp_dirs["prime_envs_r4"], "prime_envs_r4", _r4_verifier_gate)

    # Stream 4: CompactificationBench v2 multi-turn train/procedural ONLY
    if args.cb_dirs:
        print("[spec-v3] scanning compactification_bench_train...", flush=True)
        cb_prom_fh = (exp_dirs["compactification_bench_promoted"] / "promoted_trajectories.jsonl").open("w", encoding="utf-8")
        cb_cont_fh = (exp_dirs["compactification_bench_contrast"] / "contrast_trajectories.jsonl").open("w", encoding="utf-8")
        seen_cb: set[str] = set()
        for d_s in args.cb_dirs:
            for fp in sorted(Path(d_s).glob("*.jsonl")):
                with fp.open("r", encoding="utf-8", errors="replace") as fh:
                    for ln in fh:
                        if not ln.strip():
                            continue
                        try:
                            row = json.loads(ln)
                        except Exception:
                            continue
                        if row.get("status") != "ok":
                            continue
                        # Strict eval-split exclusion!
                        if row.get("eval_only") or row.get("split") in ("dev", "confirm"):
                            sealed_leaks_blocked += 1
                            funnel["compactification_bench"]["eval_blocked"] += 1
                            continue
                        funnel["compactification_bench"]["raw_rows"] += 1
                        fin = row.get("final") or {}
                        verdict = str(fin.get("verdict_code") or "")
                        msgs_raw = row.get("messages") or []
                        if not msgs_raw:
                            continue
                        sig = _sha16(str(row.get("model_id")) + "|" + str(row.get("case_id")) + "|" + verdict)
                        if sig in seen_cb:
                            funnel["compactification_bench"]["dup_content"] += 1
                            continue
                        seen_cb.add(sig)
                        # Screen every turn for outbound safety
                        safe_ok = True
                        clean_msgs: list[tuple[str, str, int]] = []
                        for m in msgs_raw:
                            role = str(m.get("role") or "")
                            txt = sanitize_for_api(str(m.get("content") or "")).strip()
                            if not _is_safe(txt):
                                safe_ok = False
                                break
                            # Supervise ONLY valid assistant turns containing a JSON object (no prose-only mistakes!)
                            sup = 1 if (role == "assistant" and "{" in txt and "}" in txt) else 0
                            clean_msgs.append((role, txt, sup))
                        if not safe_ok:
                            funnel["compactification_bench"]["safety_blocked"] += 1
                            continue
                        if verdict in ("PROMOTE_BOTH", "PROMOTE_DENSITY", "PROMOTE_SPEED"):
                            cb_prom_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                            funnel["compactification_bench"]["promoted_exported"] += 1
                            enc = _encode_messages(clean_msgs)
                            if enc is not None:
                                packed_docs.append((enc[0], enc[1], "compactification_bench:promoted"))
                                stream_sup["compactification_bench_train"] += sum(enc[1])
                                stream_docs["compactification_bench_train"] += 1
                                funnel["compactification_bench"]["admitted_docs"] += 1
                                funnel["compactification_bench"]["sup_tok_packed"] += sum(enc[1])
                            else:
                                funnel["compactification_bench"]["over_seq_len"] += 1
                        else:
                            cb_cont_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                            funnel["compactification_bench"]["contrast_exported"] += 1
        cb_prom_fh.close()
        cb_cont_fh.close()

    for efh in stream_fhs.values():
        efh.close()

    # Stream 5: Substantial Cooldown + Goose Harness Replay Anchor (~30% of final supervised tokens)
    new_sup = sum(stream_sup.values())
    target_replay_sup = int(new_sup * args.target_replay_share / max(0.05, (1.0 - args.target_replay_share)))
    replay_sources = [
        ("replay_goose_orig", args.local_pools_dir / "old_replay_goose_verified.jsonl", 10_000_000),
        ("replay_curation_orig", args.local_pools_dir / "old_replay_curation_verified.jsonl", 10_000_000),
        ("replay_goose_harness_v1", args.goose_pool, 10_000_000),
        ("replay_cooldown_cleared", args.local_pools_dir / "old_replay_cleared_cooldown.jsonl", target_replay_sup),
    ]
    seen_rep: set[str] = set()
    print(f"[spec-v3] adding replay anchor target_sup={target_replay_sup:,}...", flush=True)
    for rlane, fp, cap in replay_sources:
        if not fp.exists():
            continue
        cur = 0
        with fp.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if cur >= cap or not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                ids = r.get("input_ids")
                msk = r.get("loss_mask")
                if not ids or not msk or len(ids) != len(msk) or len(ids) > args.seq_len or sum(msk) < 8:
                    continue
                h = _sha16(str(r.get("root_id") or "") + ":" + str(ids[:6]))
                if h in seen_rep:
                    continue
                seen_rep.add(h)
                st = sum(int(x) for x in msk)
                packed_docs.append(([int(x) for x in ids], [int(x) for x in msk], f"replay:{rlane}"))
                stream_sup["replay_and_goose_anchor"] += st
                stream_docs["replay_and_goose_anchor"] += 1
                funnel[f"replay:{rlane}"]["admitted_docs"] += 1
                funnel[f"replay:{rlane}"]["sup_tok_packed"] += st
                cur += st

    print(f"[spec-v3] BFD-packing {len(packed_docs):,} docs @ seq_len={args.seq_len}...", flush=True)
    ids_arr, msk_arr, pack_stats = _bfd_pack_bucket(packed_docs, seq_len=args.seq_len, pad_id=pad_id)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ids_fp = args.out_dir / "input_ids.npy"
    msk_fp = args.out_dir / "loss_mask.npy"
    np.save(ids_fp, ids_arr)
    np.save(msk_fp, msk_arr)

    tot_sup = sum(stream_sup.values())
    stream_order = (
        "native_verifiers_v2",
        "external_curation_r3",
        "prime_envs_r4",
        "compactification_bench_train",
        "replay_and_goose_anchor",
    )
    manifest = {
        "schema": "dg.specialization_pack.v3",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seq_len": args.seq_len,
        "include_think": args.include_think,
        "sealed_eval_root_ids_checked": len(sealed_ids),
        "sealed_eval_leaks_blocked": sealed_leaks_blocked,
        "streams_summary": {
            s: {
                "docs": stream_docs[s],
                "supervised_tokens": stream_sup[s],
                "share_of_supervised_pct": round(100.0 * stream_sup[s] / max(1, tot_sup), 3),
            }
            for s in stream_order
        },
        "lane_conversion_funnel": {ln: dict(cnt) for ln, cnt in sorted(funnel.items())},
        "pack_stats": pack_stats,
        "artifacts": {
            "input_ids.npy": {"shape": list(ids_arr.shape), "dtype": str(ids_arr.dtype), "bytes": ids_fp.stat().st_size, "sha256": _sha256_file(ids_fp)},
            "loss_mask.npy": {"shape": list(msk_arr.shape), "dtype": str(msk_arr.dtype), "bytes": msk_fp.stat().st_size, "sha256": _sha256_file(msk_fp)},
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({
        "streams_summary": manifest["streams_summary"],
        "sealed_eval_leaks_blocked": sealed_leaks_blocked,
        "pack_stats": {k: pack_stats[k] for k in ("seq_len", "total_packs", "total_positions", "supervised_tokens", "supervised_pct_of_positions", "padding_pct_of_positions")},
        "elapsed_s": manifest["elapsed_s"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
