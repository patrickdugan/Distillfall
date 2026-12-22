"""Build DataGoblin Specialization Pack v2 (`seq_len=8192`) from freshly banked R1/R2/R3 rollouts.

Strictly separates THREE streams (per design spec — zero mixing in exported manifests!):
  1. `native_verifiers_v2` — 4 train-only Verifiers v2 envs (NEVER includes sealed dev/confirm/eval):
       * `agonist_train`       (AgonistBench v2)
       * `constellation_train` (LoopedModelConstellationBench)
       * `mrmb_train`          (MCPRetrievalMeshBench)
       * `distill_bench_train` (DistillBench v1.0)
  2. `external_curation_r3` — 6 external annotation & research-taste lanes (InkyMini R3):
       * `prefclean_helpsteer2_clean`    (human 0-4 score calibrated!)
       * `prefclean_helpsteer2_disagree`
       * `prefclean_ultrafeedback`
       * `dataprep_utility`
       * `annotate_select`
       * `pattern_rl_verifiers`
  3. `replay_and_goose_anchor` — substantial anchoring share (`old_replay_cleared_cooldown`,
       `goose_harness_rollout_pool_v1`, `old_replay_goose_verified`, `old_replay_curation_verified`)

Also exports:
  - Separate per-lane train-only JSONL files under `exports/native_verifiers_v2/` and
    `exports/external_curation_r3/` (strictly disjoint from all sealed eval roots!).
  - Exact conversion funnel per lane: `raw -> dedup_unique -> verifier_pass -> sup_tok_bare`
    vs `sup_tok_with_think` (measures actual yield honestly!).
  - Optional `--include-think` mode wrapping `<think>...</think>` inside verified assistant turns.
  - Exact bucket-BFD-packed `input_ids.npy` (uint16), `loss_mask.npy` (uint8), `manifest.json`
    at `seq_len=8192` (configurable via `--seq-len`).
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

NATIVE_LANES = ("agonist_train", "constellation_train", "mrmb_train", "distill_bench_train")
EXTERNAL_LANES = (
    "prefclean_helpsteer2_clean",
    "prefclean_helpsteer2_disagree",
    "prefclean_ultrafeedback",
    "dataprep_utility",
    "annotate_select",
    "pattern_rl_verifiers",
)
_DOUBLE_WRAP_RE = re.compile(r'"name"\s*:\s*"tool_call"|"tool_call"\s*:\s*\{', re.IGNORECASE)


def _sha16(txt: str) -> str:
    return hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _is_safe(txt: str) -> bool:
    return not (_CRED_RE.search(txt) or _PII_RE.search(txt) or _EXPLOIT_RE.search(txt))


def _load_sealed_root_ids() -> set[str]:
    """Collect sealed eval root_ids across all 4 native Verifiers v2 benchmarks to prove zero leak."""
    sealed: set[str] = set()
    root_ws = DISTILLFALL.parent
    candidates = [
        DISTILLFALL / "experiments" / "distill-bench" / "data" / "dev.jsonl",
        DISTILLFALL / "experiments" / "distill-bench" / "data" / "confirmation.jsonl",
        root_ws / "MCPApps-recursive-ws" / "experiments" / "mcp-retrieval-mesh-bench" / "data" / "dev.jsonl",
        root_ws / "MCPApps-recursive-ws" / "experiments" / "mcp-retrieval-mesh-bench" / "data" / "confirmation.jsonl",
        root_ws / "MCPApps-recursive-ws" / "experiments" / "mcp-retrieval-mesh-bench" / "data" / "superseded_scope_eval.jsonl",
        root_ws / "HybridTRMLDT-tournament-01" / "environments" / "LoopedModelConstellationBench" / "looped_model_constellation_bench" / "data" / "dev_roots.jsonl",
        root_ws / "HybridTRMLDT-tournament-01" / "environments" / "LoopedModelConstellationBench" / "looped_model_constellation_bench" / "data" / "sealed_confirm_roots.jsonl",
        root_ws / "DataGoblin-agonist-bench" / "AgonistBench" / "agonist_bench" / "data" / "catalysts_dev.jsonl",
        root_ws / "DataGoblin-agonist-bench" / "AgonistBench" / "agonist_bench" / "data" / "catalysts_confirm.jsonl",
    ]
    for fp in candidates:
        if not fp.exists():
            continue
        for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                for k in ("root_id", "catalyst_id"):
                    v = r.get(k)
                    if v:
                        sealed.add(str(v))
            except Exception:
                continue
    return sealed


def _verifier_gate(row: dict[str, Any], lane: str) -> tuple[bool, str]:
    content = str(row.get("content") or "").strip()
    if len(content) < 8:
        return False, "empty_or_short"
    if row.get("finish_reason") == "length":
        return False, "truncated_length"
    if _DOUBLE_WRAP_RE.search(content):
        return False, "double_wrap"
    if lane == "mrmb_train":
        v = row.get("mrmb_verifier") or {}
        return (True, "ok") if (v.get("parsed") and v.get("act_ev_exact") and v.get("custody_safe")) else (False, "mrmb_fail")
    if lane == "constellation_train":
        v = row.get("constellation_verifier") or {}
        return (True, "ok") if (v.get("valid_json") and v.get("exact")) else (False, "constellation_fail")
    if lane == "distill_bench_train":
        v = row.get("distill_bench_verifier") or {}
        return (True, "ok") if (v.get("parsed") and v.get("decision_exact") and v.get("reason_exact") and v.get("compact")) else (False, "db_fail")
    if lane == "agonist_train":
        v = row.get("agonist_verifier") or {}
        return (True, "ok") if v.get("valid_json") else (False, "agonist_invalid_json")
    if lane == "prefclean_helpsteer2_clean":
        hc = row.get("hs2_human_check") or {}
        if not hc.get("parsed"):
            return False, "hs2_unparsed"
        mae = hc.get("mae")
        if mae is not None and float(mae) > 1.25:
            return False, "hs2_mae_gt_1_25"
        return True, "ok"
    if lane in ("prefclean_helpsteer2_disagree", "prefclean_ultrafeedback", "dataprep_utility", "annotate_select"):
        try:
            obj = json.loads(content)
            return (True, "ok") if isinstance(obj, dict) else (False, "json_not_obj")
        except Exception:
            return False, "json_parse_fail"
    return True, "ok"


def _bfd_pack_bucket(
    docs: list[tuple[list[int], list[int], str]],
    *,
    seq_len: int,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    docs_s = sorted(docs, key=lambda x: len(x[0]), reverse=True)
    buckets: list[list[int]] = [[] for _ in range(seq_len + 1)]
    bins_rem: list[int] = []
    bins_items: list[list[int]] = []
    max_cap = 0

    for idx, (ids, _, _) in enumerate(docs_s):
        L = len(ids)
        best_b = -1
        for cap in range(L, max_cap + 1):
            if buckets[cap]:
                best_b = buckets[cap].pop()
                break
        if best_b == -1:
            bi = len(bins_rem)
            rem = seq_len - L
            bins_rem.append(rem)
            bins_items.append([idx])
            if rem > 0:
                buckets[rem].append(bi)
                if rem > max_cap:
                    max_cap = rem
        else:
            nr = bins_rem[best_b] - L
            bins_rem[best_b] = nr
            bins_items[best_b].append(idx)
            if nr > 0:
                buckets[nr].append(best_b)
                if nr > max_cap:
                    max_cap = nr
        while max_cap > 0 and not buckets[max_cap]:
            max_cap -= 1

    n_packs = len(bins_items)
    ids_arr = np.full((n_packs, seq_len), pad_id, dtype=np.uint16)
    msk_arr = np.zeros((n_packs, seq_len), dtype=np.uint8)
    lane_sup = Counter()
    lane_docs = Counter()
    pad_tok = 0
    for pi, idxs in enumerate(bins_items):
        pos = 0
        for idx in idxs:
            a, m, ln = docs_s[idx]
            L = len(a)
            ids_arr[pi, pos : pos + L] = a
            msk_arr[pi, pos : pos + L] = m
            lane_sup[ln] += int(sum(m))
            lane_docs[ln] += 1
            pos += L
        pad_tok += seq_len - pos
    tot_pos = n_packs * seq_len
    sup_tok = int(msk_arr.sum())
    stats = {
        "seq_len": seq_len,
        "total_packs": n_packs,
        "total_positions": tot_pos,
        "supervised_tokens": sup_tok,
        "padding_tokens": pad_tok,
        "supervised_pct_of_positions": round(100.0 * sup_tok / max(1, tot_pos), 3),
        "padding_pct_of_positions": round(100.0 * pad_tok / max(1, tot_pos), 3),
        "by_lane": {
            ln: {
                "docs": lane_docs[ln],
                "supervised_tokens": lane_sup[ln],
                "share_of_supervised_pct": round(100.0 * lane_sup[ln] / max(1, sup_tok), 3),
            }
            for ln in sorted(lane_docs.keys())
        },
    }
    return ids_arr, msk_arr, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--native-dirs", nargs="+", required=True, help="Dirs containing R1/R2 native benchmark shards")
    ap.add_argument("--external-dirs", nargs="+", required=True, help="Dirs containing R3 external curation shards")
    ap.add_argument("--local-pools-dir", type=Path, required=True)
    ap.add_argument("--goose-pool", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--include-think", action="store_true", help="Supervise verified <think>...</think> reasoning too")
    ap.add_argument("--target-replay-share", type=float, default=0.30, help="Anchor share of supervised tokens")
    args = ap.parse_args()

    t0 = time.time()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), use_fast=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    sealed_ids = _load_sealed_root_ids()
    print(f"[spec-v2] loaded sealed_eval_root_ids={len(sealed_ids)} seq_len={args.seq_len} include_think={args.include_think}", flush=True)

    exp_nat = args.out_dir / "exports" / "native_verifiers_v2"
    exp_ext = args.out_dir / "exports" / "external_curation_r3"
    exp_nat.mkdir(parents=True, exist_ok=True)
    exp_ext.mkdir(parents=True, exist_ok=True)

    funnel: dict[str, Counter] = defaultdict(Counter)
    seen_prompt_ans: set[str] = set()
    sealed_leaks_blocked = 0
    stream_fhs: dict[str, Any] = {}
    packed_docs: list[tuple[list[int], list[int], str]] = []
    stream_sup = Counter()
    stream_docs = Counter()

    def _encode_one(sys_txt: str, user_txt: str, asst_txt: str) -> tuple[list[int], list[int]] | None:
        parts = []
        if sys_txt:
            parts.append((tok.encode("<|im_start|>system\n", add_special_tokens=False), tok.encode(sys_txt, add_special_tokens=False), 0))
        parts.append((tok.encode("<|im_start|>user\n", add_special_tokens=False), tok.encode(user_txt, add_special_tokens=False), 0))
        parts.append((tok.encode("<|im_start|>assistant\n", add_special_tokens=False), tok.encode(asst_txt, add_special_tokens=False), 1))
        end_ids = tok.encode("<|im_end|>\n", add_special_tokens=False)
        ids: list[int] = []
        msk: list[int] = []
        for pref, body, sup in parts:
            ids.extend(pref); msk.extend([0] * len(pref))
            ids.extend(body); msk.extend([sup] * len(body))
            ids.extend(end_ids); msk.extend([sup] * len(end_ids))
        if len(ids) > args.seq_len or sum(msk) < 8:
            return None
        return ids, msk

    def _scan_stream(dirs: list[str], allowed_lanes: tuple[str, ...], export_dir: Path, stream_name: str) -> None:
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
                        funnel[lane]["raw_rows"] += 1
                        rid = str(row.get("root_id") or "")
                        # Strict sealed-eval substring guard
                        if any(sid in rid for sid in sealed_ids if len(sid) >= 8):
                            sealed_leaks_blocked += 1
                            funnel[lane]["sealed_blocked"] += 1
                            continue
                        sys_txt = sanitize_for_api(str(row.get("system") or "")).strip()
                        usr_txt = sanitize_for_api(str(row.get("prompt") or "")).strip()
                        content = sanitize_for_api(str(row.get("content") or "")).strip()
                        think = sanitize_for_api(str(row.get("reasoning") or "")).strip()
                        if not (_is_safe(sys_txt) and _is_safe(usr_txt) and _is_safe(content)):
                            funnel[lane]["safety_blocked"] += 1
                            continue
                        ok, rsn = _verifier_gate(row, lane)
                        if not ok:
                            funnel[lane][rsn] += 1
                            continue
                        # Two-level dedup (normalized prompt + final answer)
                        sig = _sha16(usr_txt + "||" + content)
                        if sig in seen_prompt_ans:
                            funnel[lane]["dup_content"] += 1
                            continue
                        seen_prompt_ans.add(sig)
                        funnel[lane]["unique_verified"] += 1

                        # Measure bare vs think supervised tokens honestly
                        enc_bare = _encode_one(sys_txt, usr_txt, content)
                        if enc_bare is not None:
                            funnel[lane]["sup_tok_bare"] += sum(enc_bare[1])
                        asst_think = f"<think>\n{think}\n</think>\n{content}" if (think and args.include_think) else content
                        enc = _encode_one(sys_txt, usr_txt, asst_think)
                        if enc is None:
                            enc = enc_bare  # fall back to bare if <think> pushes past seq_len
                        if enc is None:
                            funnel[lane]["over_seq_len"] += 1
                            continue
                        funnel[lane]["admitted_docs"] += 1
                        funnel[lane]["sup_tok_packed"] += sum(enc[1])
                        if think:
                            enc_th_check = _encode_one(sys_txt, usr_txt, f"<think>\n{think}\n</think>\n{content}")
                            if enc_th_check is not None:
                                funnel[lane]["sup_tok_with_think_potential"] += sum(enc_th_check[1])

                        # Export clean train-only row strictly inside its stream directory
                        efh = stream_fhs.get(lane)
                        if efh is None:
                            efh = (export_dir / f"{lane}.jsonl").open("w", encoding="utf-8")
                            stream_fhs[lane] = efh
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

                        packed_docs.append((enc[0], enc[1], f"{stream_name}:{lane}"))
                        stream_sup[stream_name] += sum(enc[1])
                        stream_docs[stream_name] += 1

    _scan_stream(args.native_dirs, NATIVE_LANES, exp_nat, "native_verifiers_v2")
    _scan_stream(args.external_dirs, EXTERNAL_LANES, exp_ext, "external_curation_r3")
    for efh in stream_fhs.values():
        efh.close()

    # Stream C: Substantial Cooldown + Goose Harness Replay Anchor (~30% of final supervised tokens)
    new_sup = stream_sup["native_verifiers_v2"] + stream_sup["external_curation_r3"]
    target_replay_sup = int(new_sup * args.target_replay_share / max(0.05, (1.0 - args.target_replay_share)))
    replay_sources = [
        ("replay_goose_orig", args.local_pools_dir / "old_replay_goose_verified.jsonl", 10_000_000),
        ("replay_curation_orig", args.local_pools_dir / "old_replay_curation_verified.jsonl", 10_000_000),
        ("replay_goose_harness_v1", args.goose_pool, 5_000_000),
        ("replay_cooldown_cleared", args.local_pools_dir / "old_replay_cleared_cooldown.jsonl", target_replay_sup),
    ]
    seen_rep: set[str] = set()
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
                funnel[rlane]["admitted_docs"] += 1
                funnel[rlane]["sup_tok_packed"] += st
                cur += st

    ids_arr, msk_arr, pack_stats = _bfd_pack_bucket(packed_docs, seq_len=args.seq_len, pad_id=pad_id)
    ids_fp = args.out_dir / "input_ids.npy"
    msk_fp = args.out_dir / "loss_mask.npy"
    np.save(ids_fp, ids_arr)
    np.save(msk_fp, msk_arr)

    tot_sup = sum(stream_sup.values())
    manifest = {
        "schema": "dg.specialization_pack.v2",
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
            for s in ("native_verifiers_v2", "external_curation_r3", "replay_and_goose_anchor")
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
        "lane_conversion_funnel": manifest["lane_conversion_funnel"],
        "elapsed_s": manifest["elapsed_s"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
