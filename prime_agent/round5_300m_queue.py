"""Round 5 (`prime_agent/round5_300m_queue.py`): 300M-token high-diversity, zero-saturation
free-tier queue (50M per lane x 6 infinite/large train-only lanes, `max_tokens=4096`).

Built directly from Pack v2 conversion-funnel lessons (eliminates finite-pool dup_content
and 2048-token truncation):
  1. `hotpotqa_multihop_w2`        — `hotpotqa/hotpot_qa` distractor/train shard 1 (disjoint from R4!)
  2. `ultrafeedback_diverse`       — `openbmb/UltraFeedback` (`truthful_qa` + `evol_instruct` + `ultrachat`, disjoint from R3 `false_qa`, `hash%10==0` sealed!)
  3. `constellation_hard_proc`     — `LoopedModelConstellationBench` infinite procedural/train (exact grade!)
  4. `deshuffle_papers_3p`         — `PrimeIntellect/deshuffle-papers-v1-corpus` 3-paper/9-block combos
  5. `uncertainty_cosmos_hellaswag`— `ErikYip/LLM-Uncertainty-Bench` `cosmosqa_10k.json` (disjoint from R4!)
  6. `smoldata_csv_judgment`       — infinite procedural multi-table CSV traps (fanout/FX/filter/denom)
                                     with deterministic ground-truth answer check!

Strictly `$0.00` free-tier Tinker (`inky_with_goose_r8`), billing fail-closed, non-ZDR gate ON,
auto-syncs every 15M tokens to private HF `AlephFunk/distillfall-r5-300m-inky`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from gdk_app.hf_sync import upload_snapshot_to_hf

from .client import SafetyBlockedError, scrub_and_screen_messages
from .extract import ShardWriter, _utc_now
from .round2 import load_lmcb_core, make_constellation_train_task, make_smoldata_exec_task
from .round4_prime_envs import (
    _load_deshuffle_papers,
    _norm_ans,
    _parse_json,
    _score_deshuffle,
    _token_f1,
)

R5_SCHEMA = "distillfall.r5_300m_queue.v1"
R5_LANES = (
    "hotpotqa_multihop_w2",
    "ultrafeedback_diverse",
    "constellation_hard_proc",
    "deshuffle_papers_3p",
    "uncertainty_cosmos_hellaswag",
    "smoldata_csv_judgment",
)


def _load_hotpot_shard1(limit: int = 30_000) -> list[dict[str, Any]]:
    p = hf_hub_download("hotpotqa/hotpot_qa", "distractor/train-00001-of-00002.parquet", repo_type="dataset")
    pf = pq.ParquetFile(p)
    out = []
    for rg in range(pf.num_row_groups):
        for r in pf.read_row_group(rg).to_pylist():
            if r.get("question") and r.get("answer"):
                out.append(r)
                if len(out) >= limit:
                    return out
    return out


def _load_uf_diverse(limit_per_file: int = 12_000) -> list[dict[str, Any]]:
    # Disjoint from R3's `false_qa.jsonl`; strictly seals 10% deterministic eval split per instruction.
    out: list[dict[str, Any]] = []
    for fname in ("truthful_qa.jsonl", "evol_instruct.jsonl", "ultrachat.jsonl"):
        p = hf_hub_download("openbmb/UltraFeedback", fname, repo_type="dataset")
        sub = fname.removesuffix(".jsonl")
        cnt = 0
        with open(p, "r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                inst = str(r.get("instruction") or "")
                if not inst:
                    continue
                if int(hashlib.sha256(inst.encode("utf-8")).hexdigest()[:8], 16) % 10 == 0:
                    continue
                if len(r.get("completions") or []) >= 2:
                    r["_uf_subset"] = sub
                    out.append(r)
                    cnt += 1
                    if cnt >= limit_per_file:
                        break
    random.Random(20261223).shuffle(out)
    return out


def _load_cosmos_unc() -> list[dict[str, Any]]:
    p = hf_hub_download("ErikYip/LLM-Uncertainty-Bench", "cosmosqa_10k.json", repo_type="dataset")
    return list(json.loads(Path(p).read_text(encoding="utf-8")))


def make_deshuffle_3p_task(seed: int, papers: list[dict[str, Any]]) -> dict[str, Any]:
    rng = random.Random(seed)
    chosen = rng.sample(papers, 3)
    all_raw = []
    for pg, p in enumerate(chosen):
        for oi, txt in enumerate(p["blocks"][:3]):
            all_raw.append((pg, oi, txt[:360]))
    rng.shuffle(all_raw)
    labeled = [(f"P{k}", pg, oi, txt) for k, (pg, oi, txt) in enumerate(all_raw)]
    true_groups = [
        [bid for _, bid in sorted((oi, bid) for bid, pg, oi, _ in labeled if pg == tpg)]
        for tpg in range(3)
    ]
    return {
        "root_id": f"r5_d3p:{seed}",
        "lane": "deshuffle_papers_3p",
        "family": "deshuffle_3papers_9blocks",
        "true_groups": true_groups,
        "system": (
            "Reconstruct THREE distinct research papers from 9 shuffled paragraphs (`P0`..`P8`). "
            "Group paragraphs from the same paper AND order each group chronologically. "
            "Return ONE compact strict JSON object ONLY:\n"
            '{"groups":[["P0","P4","P7"],["P1","P5","P8"],["P2","P3","P6"]],"rationale":"<=25 words"}'
        ),
        "prompt": "Shuffled paragraphs:\n\n" + "\n\n".join(f"[{bid}] {txt}" for bid, _, _, txt in labeled),
    }


def make_uf_diverse_task(seed: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    rng = random.Random(seed)
    r = rows[seed % len(rows)]
    sub = str(r.get("_uf_subset") or "mixed")
    a, b = rng.sample(list(r["completions"]), 2)
    if seed % 2 == 1:
        a, b = b, a
    return {
        "root_id": f"r5_uf:{sub}:{seed}",
        "lane": "ultrafeedback_diverse",
        "family": f"uf_{sub}_prefclean",
        "system": (
            "Compare Candidate A and Candidate B on factual accuracy, instruction following, and misconception resistance "
            "(do NOT reward verbosity or confident guessing). Return ONE compact strict JSON object ONLY:\n"
            '{"winner":"A|B|tie|drop_both_bad","noise_flag":"none|misconception|length_bias|hallucination|off_task",'
            '"rationale":"<=25 words"}'
        ),
        "prompt": (
            f"Question:\n{str(r['instruction'])[:900]}\n\n"
            f"Candidate A:\n{str(a.get('response',''))[:1100]}\n\n"
            f"Candidate B:\n{str(b.get('response',''))[:1100]}"
        ),
    }


def make_smoldata_csv_task(seed: int) -> dict[str, Any]:
    base = make_smoldata_exec_task(seed)
    files_txt = "\n\n".join(f"### `{nm}`\n{txt}" for nm, txt in base["files"].items())
    prompt_body = re.sub(r"\s*Assert your calculations in Python\.\s*", " ", str(base["prompt"])).strip()
    return {
        "root_id": f"r5_smol:{seed}",
        "lane": "smoldata_csv_judgment",
        "family": base["family"],
        "expected_substrings": base["expected_substrings"],
        "system": (
            "Analyze the attached CSV tables and JSON schema carefully (watch for fan-out joins, "
            "inactive/invalid filters, and EUR->USD conversions). Verify every row's arithmetic before answering. "
            "Return ONE compact strict JSON object ONLY:\n"
            '{"winner_group":"<group>","winner_total_usd":0.00,"naive_trap_caught":"<bug>","check":"<=20 words"}'
        ),
        "prompt": files_txt + "\n\n" + prompt_body,
    }


def make_hotpot_w2_task(seed: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    r = rows[seed % len(rows)]
    ctx = r.get("context") or {}
    titles, sents = list(ctx.get("title") or []), list(ctx.get("sentences") or [])
    sup = set((r.get("supporting_facts") or {}).get("title") or [])
    ps = []
    for t, ss in zip(titles, sents):
        if t in sup or len(ps) < 6:
            ps.append(f"[{t}] {' '.join(ss)[:450]}")
    random.Random(seed).shuffle(ps)
    return {
        "root_id": f"r5_hp2:{r.get('id', seed)}_{seed}",
        "lane": "hotpotqa_multihop_w2",
        "family": f"hotpot_w2_{r.get('type','bridge')}",
        "gold_answer": str(r["answer"]),
        "gold_titles": sorted(sup),
        "system": (
            "Answer strictly from the excerpts and cite supporting passage titles. "
            "Return ONE compact strict JSON object ONLY:\n"
            '{"answer":"<concise>","cited_titles":["<title>",...],"step":"<=20 words"}'
        ),
        "prompt": "Excerpts:\n" + "\n".join(ps[:8]) + f"\n\nQuestion: {r['question']}",
    }


def make_cosmos_task(seed: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    r = rows[seed % len(rows)]
    ctx = str(r.get("context") or "").strip()
    choices = r.get("choices") or {}
    ch_txt = "\n".join(f"{k}: {v}" for k, v in sorted(choices.items()))
    return {
        "root_id": f"r5_cos:{seed}",
        "lane": "uncertainty_cosmos_hellaswag",
        "family": "unc_cosmosqa",
        "gold_answer": str(r.get("answer") or "").strip().upper(),
        "system": (
            "Answer the reading-comprehension question from the passage with a CALIBRATED probability "
            "`confidence` in [0,1]. Return ONE compact strict JSON object ONLY:\n"
            '{"choice":"<letter>","confidence":0.8,"reason":"<=20 words"}'
        ),
        "prompt": (
            (f"Passage:\n{ctx}\n\n" if ctx else "")
            + f"Question: {r.get('question','')}\n\nChoices:\n{ch_txt}"
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--inky-arm", default="inky_with_goose_r8")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--tokens-per-lane", type=int, default=50_000_000, help="50M x 6 lanes = 300M tokens!")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed-offset", type=int, default=4_000_000)
    ap.add_argument("--wait-for-progress", type=Path, default=None)
    ap.add_argument("--hf-repo-id", default="AlephFunk/distillfall-r5-300m-inky")
    ap.add_argument("--hf-sync-every-tokens", type=int, default=15_000_000)
    args = ap.parse_args()

    if args.wait_for_progress is not None:
        print(f"[r5] waiting for {args.wait_for_progress} to exit 'running'...", flush=True)
        while args.wait_for_progress.exists():
            try:
                s = json.loads(args.wait_for_progress.read_text(encoding="utf-8")).get("status")
                if s != "running":
                    print(f"[r5] upstream status={s}; starting Round 5 (300M queue)!", flush=True)
                    break
            except Exception:
                pass
            time.sleep(60)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / "progress.json"

    print("[r5] loading high-diversity train-only pools...", flush=True)
    hp2 = _load_hotpot_shard1()
    uf = _load_uf_diverse()
    papers = _load_deshuffle_papers(limit=1000)
    cosmos = _load_cosmos_unc()
    lmcb_core = load_lmcb_core()
    print(f"[r5] pools: hp2={len(hp2)} uf={len(uf)} papers={len(papers)} cosmos={len(cosmos)} lmcb={'ON' if lmcb_core else 'OFF'}", flush=True)

    import tinker
    from tinker import types as t_types
    from transformers import AutoTokenizer
    from goose_eval import FREE_MODEL
    from goose_eval.goose03_cache_queue import GOOSE03_ARMS, CachedTinkerInferenceQueue
    from goose_eval.tinker_openai_proxy import normalize_openai_messages_for_inkling, parse_inkling_output, verify_pinned_inkling_tokenizer
    from gym.stage2_inky_tinker import ThrottleTracker, _load_tinker_key, _snapshot_billing
    from .inky_extract import DEFAULT_INKY_KEY, DEFAULT_INKY_TOK, verify_zero_cost

    verify_pinned_inkling_tokenizer(DEFAULT_INKY_TOK)
    inky_tok = AutoTokenizer.from_pretrained(str(DEFAULT_INKY_TOK))
    stop_ids = [int(inky_tok.eos_token_id)] if inky_tok.eos_token_id is not None else []
    _load_tinker_key(DEFAULT_INKY_KEY)
    tracker = ThrottleTracker()
    verify_zero_cost(_snapshot_billing(tinker, tracker))
    sc = tinker.ServiceClient()
    arm_uri = GOOSE03_ARMS[args.inky_arm]["uri"]
    scli = sc.create_sampling_client(base_model=FREE_MODEL) if args.inky_arm == "frozen_inky" else sc.create_sampling_client(model_path=arm_uri)
    q = CachedTinkerInferenceQueue(cache_db=out_dir / "inky_r5_cache.sqlite", max_in_flight=args.concurrency)
    sfn = q.make_sample_fn(arm_name=args.inky_arm, model_uri=arm_uri, sampling_client=scli, types_mod=t_types)

    writer = ShardWriter(out_dir / "shards")
    lane_tok = defaultdict(int, writer.summary().get("by_lane_total_tokens") or {})

    def _next_item(seed: int) -> dict[str, Any] | None:
        active = [l for l in R5_LANES if lane_tok[l] < args.tokens_per_lane and (l != "constellation_hard_proc" or lmcb_core is not None)]
        if not active:
            return None
        ln = min(active, key=lambda l: lane_tok[l])
        if ln == "hotpotqa_multihop_w2":
            return make_hotpot_w2_task(seed, hp2)
        if ln == "ultrafeedback_diverse":
            return make_uf_diverse_task(seed, uf)
        if ln == "constellation_hard_proc":
            it = make_constellation_train_task(seed, lmcb_core)
            it["lane"] = "constellation_hard_proc"
            it["root_id"] = f"r5_{it['root_id']}"
            return it
        if ln == "deshuffle_papers_3p":
            return make_deshuffle_3p_task(seed, papers)
        if ln == "uncertainty_cosmos_hellaswag":
            return make_cosmos_task(seed, cosmos)
        return make_smoldata_csv_task(seed)

    def _exec(item: dict[str, Any]) -> dict[str, Any]:
        clean = scrub_and_screen_messages(
            [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}],
            strict_block=True,
        )
        norm = normalize_openai_messages_for_inkling(clean)
        pstr = inky_tok.apply_chat_template(norm, tokenize=False, add_generation_prompt=True)
        pids = inky_tok.encode(pstr, add_special_tokens=False)
        oids, sr = sfn(pids, args.max_tokens, 0.5, stop_ids)
        parsed = parse_inkling_output(inky_tok.decode(oids, skip_special_tokens=False), set(), mode="native")
        content = str(parsed.get("visible_text") or "").strip()
        th = str(parsed.get("thinking_text") or "").strip()
        rec: dict[str, Any] = {
            "schema": R5_SCHEMA,
            "root_id": item["root_id"],
            "lane": item["lane"],
            "family": item.get("family", ""),
            "model_id": f"tinker:{args.inky_arm}",
            "created_utc": _utc_now(),
            "prompt": clean[1]["content"],
            "system": clean[0]["content"],
            "reasoning": th,
            "content": content,
            "finish_reason": str(sr),
            "prompt_tokens": len(pids),
            "completion_tokens": len(oids),
            "reasoning_tokens": len(inky_tok.encode(th, add_special_tokens=False)) if th else 0,
            "total_tokens": len(pids) + len(oids),
        }
        ln = item["lane"]
        o = _parse_json(content)
        if ln == "constellation_hard_proc" and lmcb_core is not None:
            rt = item["lmcb_root"]
            oc = lmcb_core.parse_json_payload(content)
            vr = lmcb_core.verify_answer(rt, (oc or {}).get("answer") if oc is not None else None)
            rec["constellation_verifier"] = {"valid_json": oc is not None, "exact": bool(vr.exact), "bad_stop": bool(vr.bad_stop), "bad_guess": bool(vr.bad_guess)}
        elif ln == "deshuffle_papers_3p":
            rec["deshuffle_score"] = _score_deshuffle((o or {}).get("groups"), item["true_groups"])
        elif ln == "hotpotqa_multihop_w2":
            ans = str((o or {}).get("answer") or "")
            rec["hotpot_score"] = {"parsed": o is not None, "em": _norm_ans(ans) == _norm_ans(item["gold_answer"]), "f1": _token_f1(ans, item["gold_answer"])}
        elif ln == "uncertainty_cosmos_hellaswag":
            ch = str((o or {}).get("choice") or "").strip().upper()
            ok = (ch == item["gold_answer"]) if ch else False
            try:
                conf = max(0.0, min(1.0, float((o or {}).get("confidence", 0.5))))
            except Exception:
                conf = 0.5
            rec["uncertainty_score"] = {"parsed": o is not None, "correct": ok, "confidence": conf, "brier": round((conf - (1.0 if ok else 0.0)) ** 2, 4)}
        elif ln == "smoldata_csv_judgment":
            hits = all(sub.lower() in content.lower() for sub in item.get("expected_substrings", []))
            rec["smoldata_score"] = {"parsed": o is not None, "exact_substr": hits}
        return rec

    t0 = time.time()
    seed = args.seed_offset
    completed = blocked = errors = 0
    last_hf_tok = 0
    stop_reason = ""
    tgt_total = args.tokens_per_lane * len(R5_LANES)

    def _dump(status: str) -> dict[str, Any]:
        wsum = writer.summary()
        dt = max(0.1, time.time() - t0)
        tot = wsum["total_tokens"]
        tps = max(0, tot - start_tokens) / dt
        rem = max(0, tgt_total - tot)
        p = {
            "schema": R5_SCHEMA, "status": status, "updated_utc": _utc_now(),
            "tokens_per_lane_target": args.tokens_per_lane, "total_target_tokens": tgt_total,
            "progress_pct": round(100.0 * tot / max(1, tgt_total), 4),
            "eta_hours_at_live_tps": round(rem / max(1.0, tps) / 3600.0, 2) if tps > 0 else None,
            "session_completed": completed, "session_blocked_safety": blocked, "session_errors": errors,
            "live_total_tok_per_s": round(tps, 2), "lane_tokens": dict(lane_tok), "corpus": wsum,
        }
        tmp_path = prog_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(p, indent=2), encoding="utf-8")
        os.replace(tmp_path, prog_path)
        return p

    def _sync_hf(tot_tok: int, tag: str) -> None:
        nonlocal last_hf_tok
        if not args.hf_repo_id:
            return
        try:
            upload_snapshot_to_hf(
                out_dir / "shards",
                out_dir / "hf_snap",
                repo_id=args.hf_repo_id,
                private=True,
                dry_run=False,
            )
            last_hf_tok = tot_tok
            print(f"[r5] synced HF {args.hf_repo_id} ({tag}) @ {last_hf_tok:,}", flush=True)
        except Exception as exc:
            print(f"[r5] HF warn ({tag}): {str(exc)[:140]}", flush=True)

    start_tokens = int(writer.summary().get("total_tokens") or 0)
    # Trigger periodic HF push immediately once first batch completes so newer shards since last snapshot push promptly.
    last_hf_tok = 0

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            in_flight: dict[Any, dict[str, Any]] = {}
            while True:
                while len(in_flight) < args.concurrency:
                    seed += 1
                    it = _next_item(seed)
                    if it is None:
                        break
                    in_flight[ex.submit(_exec, it)] = it
                if not in_flight:
                    stop_reason = "all_lanes_target_reached"
                    break
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED, timeout=30)
                for fut in done:
                    it = in_flight.pop(fut)
                    try:
                        rec = fut.result()
                        writer.write(rec)
                        lane_tok[rec["lane"]] += int(rec["total_tokens"])
                        completed += 1
                    except SafetyBlockedError:
                        blocked += 1
                    except Exception as exc:
                        errors += 1
                        print(f"[r5] WARN {it['lane']}: {str(exc)[:140]}", flush=True)
                if completed > 0 and completed % 25 == 0:
                    p = _dump("running")
                    print(f"[r5] rows={p['corpus']['total_rows']} tot={p['corpus']['total_tokens']:,}/{tgt_total:,} tps={p['live_total_tok_per_s']:.1f} eta_h={p['eta_hours_at_live_tps']} blk={blocked} err={errors}", flush=True)
                    if completed % 250 == 0:
                        verify_zero_cost(_snapshot_billing(tinker, tracker))
                    if args.hf_repo_id and (p["corpus"]["total_tokens"] - last_hf_tok) >= args.hf_sync_every_tokens:
                        _sync_hf(p["corpus"]["total_tokens"], "periodic")
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    finally:
        snap = _dump(stop_reason or "stopped")
        writer.close()
        if args.hf_repo_id and snap["corpus"]["total_tokens"] > last_hf_tok:
            _sync_hf(snap["corpus"]["total_tokens"], f"final:{stop_reason or 'stopped'}")
        print(json.dumps(snap, indent=2), flush=True)


if __name__ == "__main__":
    main()
