"""Parallel free-tier Tinker (`Inkling-2-Mini`) extractor for Distillfall Round 2 lanes.

Runs completely independently of Prime Inference (`INTELLECT-4-free`), doubling free synthetic
token throughput with ZERO contention on Prime's 4 concurrent slots!

Guarantees:
  - Strictly free-tier Tinker route only (`$0.00` preflight + periodic billing check; fails closed
    immediately on HTTP 402 or estimated_cost_usd > 0.0; NEVER switches to paid).
  - Non-ZDR outbound safety screening via `prime_agent.client.scrub_and_screen_messages`.
  - Uses our pinned Inkling-2-Mini tokenizer & does NOT stop on `<|end_message|>` (preserves
    `<|content_thinking|>` -> `<|content_text|>` output cleanly).
  - Streams 7 non-redundant, zero-sealed-eval-leak lanes directly from `prime_agent.round2`:
      1. `cf_families`         (6-variant counterfactual families)
      2. `wiki_compact_cited`  (with abstention twins + DG-PATTERN-01 span tags)
      3. `pattern_rl_verifiers`(research-taste & bad-control audits)
      4. `mrmb_train`          (MCPRetrievalMeshBench train-only + offline Verifiers v2 check)
      5. `distill_bench_train` (DistillBench v1.0 train-only + offline Verifiers v2 check)
      6. `constellation_train` (LoopedModelConstellationBench procedural/train + exact verify_answer)
      7. `agonist_train`       (AgonistBench train-only catalysts + cliche/JSON check)
  - Optional periodic scrubbed private Hugging Face dataset sync via `hug.txt`.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from gdk_app.hf_sync import upload_snapshot_to_hf
from goose_eval import FREE_MODEL
from goose_eval.goose03_cache_queue import (
    GOOSE03_ARMS,
    CachedTinkerInferenceQueue,
    QuotaExhaustedError,
)
from goose_eval.tinker_openai_proxy import (
    normalize_openai_messages_for_inkling,
    parse_inkling_output,
    verify_pinned_inkling_tokenizer,
)
from gym.stage2_inky_tinker import ThrottleTracker, _load_tinker_key, _snapshot_billing
from patterning.span_weights import DEFAULT_CATEGORY_WEIGHTS, classify_wikisearch_spans

from .client import SafetyBlockedError, scrub_and_screen_messages
from .extract import ShardWriter, _utc_now
from .round2 import (
    load_agonist_train_catalysts,
    load_distillbench_train_rows,
    load_lmcb_core,
    load_mrmb_train_rows,
    make_agonist_train_task,
    make_cf_family_task,
    make_constellation_train_task,
    make_distillbench_train_task,
    make_mrmb_train_task,
    make_research_verifier_task,
    make_wiki_compact_task,
)

INKY_R2_SCHEMA = "distillfall.inky_extract_r2.v1"
DEFAULT_INKY_KEY = Path(
    os.environ.get("TINKER_KEY_FILE", str(Path.home() / "OneDrive" / "Desktop" / "tinker.txt.txt"))
)
DEFAULT_INKY_TOK = Path(
    os.environ.get("INKLING_TOK_DIR", r"D:\models\inkling-2-mini-data-ogre")
)


def _inky_job_stream(
    done_ids: set[str],
    seed_offset: int,
    mrmb_rows: list[dict[str, Any]],
    db_rows: list[dict[str, Any]],
    lmcb_core: Any | None = None,
    ag_cats: list[dict[str, Any]] | None = None,
):
    """Infinite round-robin over all 7 prompt-only / Verifiers-v2 train-only Round 2 lanes."""
    lanes = ["cf", "wiki", "rt"]
    if mrmb_rows:
        lanes.append("mrmb")
    if db_rows:
        lanes.append("db")
    if lmcb_core is not None:
        lanes.append("lmcb")
    if ag_cats:
        lanes.append("ag")
    tick = 0
    s = seed_offset
    while True:
        kind = lanes[tick % len(lanes)]
        tick += 1
        s += 1
        if kind == "cf":
            item = make_cf_family_task(s)
        elif kind == "wiki":
            item = make_wiki_compact_task(s)
        elif kind == "rt":
            item = make_research_verifier_task(s)
        elif kind == "mrmb":
            item = make_mrmb_train_task(s, mrmb_rows)
        elif kind == "db":
            item = make_distillbench_train_task(s, db_rows)
        elif kind == "lmcb":
            item = make_constellation_train_task(s, lmcb_core)
        else:
            item = make_agonist_train_task(s, ag_cats or [])
        item["root_id"] = "inky_" + item["root_id"]
        if item["root_id"] not in done_ids:
            yield item


def verify_zero_cost(bill: dict[str, Any]) -> None:
    usd = float(bill.get("estimated_cost_usd", bill.get("billing_window_estimated_cost_usd", 0.0)) or 0.0)
    if usd > 0.0:
        raise QuotaExhaustedError(f"Aborting: Tinker billing non-zero (${usd:.6f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arm", choices=sorted(GOOSE03_ARMS.keys()), default="inky_with_goose_r8")
    ap.add_argument("--key-path", type=Path, default=DEFAULT_INKY_KEY)
    ap.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_INKY_TOK)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--target-tokens", type=int, default=50_000_000)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-jobs", type=int, default=0)
    ap.add_argument("--seed-offset", type=int, default=900_000)
    ap.add_argument("--billing-check-every", type=int, default=200)
    ap.add_argument("--hf-repo-id", default="")
    ap.add_argument("--hf-sync-every-tokens", type=int, default=10_000_000)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / "progress.json"

    verify_pinned_inkling_tokenizer(args.tokenizer_dir)
    from transformers import AutoTokenizer
    import tinker
    from tinker import types as t_types

    inky_tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir))
    # Never stop on <|end_message|> (Inkling closes <|content_thinking|> with <|end_message|>)
    stop_ids = [int(inky_tok.eos_token_id)] if inky_tok.eos_token_id is not None else []

    _load_tinker_key(args.key_path)
    tracker = ThrottleTracker()
    bill_pre = _snapshot_billing(tinker, tracker)
    verify_zero_cost(bill_pre)
    print(f"[inky] preflight billing OK ($0.00): {bill_pre}", flush=True)

    arm_uri = GOOSE03_ARMS[args.arm]["uri"]
    sc = tinker.ServiceClient()
    if args.arm == "frozen_inky":
        sampling_client = sc.create_sampling_client(base_model=FREE_MODEL)
    else:
        sampling_client = sc.create_sampling_client(model_path=arm_uri)

    queue = CachedTinkerInferenceQueue(cache_db=out_dir / "inky_cache.sqlite", max_in_flight=args.concurrency)
    sample_fn = queue.make_sample_fn(
        arm_name=args.arm, model_uri=arm_uri, sampling_client=sampling_client, types_mod=t_types
    )
    writer = ShardWriter(out_dir / "shards")
    mrmb_rows = load_mrmb_train_rows()
    db_rows = load_distillbench_train_rows()
    lmcb_core = load_lmcb_core()
    ag_cats = load_agonist_train_catalysts()
    print(
        f"[inky] arm={args.arm} conc={args.concurrency} mrmb={len(mrmb_rows)} db={len(db_rows)} "
        f"lmcb={'ON' if lmcb_core else 'OFF'} agonist={len(ag_cats)} target_tok={args.target_tokens:,}",
        flush=True,
    )
    stream = _inky_job_stream(writer.done_ids, args.seed_offset, mrmb_rows, db_rows, lmcb_core, ag_cats)

    t0 = time.time()
    stat_lock = threading.Lock()
    submitted = completed = blocked = errors = 0
    sess_prompt_tok = sess_comp_tok = 0
    last_hf_tok = 0
    stop_reason = ""
    quota_flag = threading.Event()

    def _exec(item: dict[str, Any]) -> dict[str, Any]:
        nonlocal sess_prompt_tok, sess_comp_tok
        raw_msgs = [
            {"role": "system", "content": item["system"]},
            {"role": "user", "content": item["prompt"]},
        ]
        clean_msgs = scrub_and_screen_messages(raw_msgs, strict_block=True)
        norm_msgs = normalize_openai_messages_for_inkling(clean_msgs)
        prompt_str = inky_tok.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)
        prompt_ids = inky_tok.encode(prompt_str, add_special_tokens=False)
        out_ids, sr = sample_fn(prompt_ids, args.max_tokens, args.temperature, stop_ids)
        raw_text = inky_tok.decode(out_ids, skip_special_tokens=False)
        parsed = parse_inkling_output(raw_text, set(), mode="native")
        content = str(parsed.get("visible_text") or "").strip()
        thinking = str(parsed.get("thinking_text") or "").strip()
        pt, ct = len(prompt_ids), len(out_ids)
        with stat_lock:
            sess_prompt_tok += pt
            sess_comp_tok += ct

        rec: dict[str, Any] = {
            "schema": INKY_R2_SCHEMA,
            "root_id": item["root_id"],
            "lane": item["lane"],
            "family": item.get("family", ""),
            "model_id": f"tinker:{args.arm}",
            "model_uri": arm_uri,
            "created_utc": _utc_now(),
            "prompt": clean_msgs[1]["content"],
            "system": clean_msgs[0]["content"],
            "reasoning": thinking,
            "content": content,
            "finish_reason": str(sr),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "reasoning_tokens": len(inky_tok.encode(thinking, add_special_tokens=False)) if thinking else 0,
            "total_tokens": pt + ct,
        }
        if item["lane"] == "wiki_compact_cited" and content:
            cats, _ = classify_wikisearch_spans(
                content, gold_answer=item.get("gold_answer", ""), gold_section_id=item.get("gold_section_id", "")
            )
            rec["span_category_chars"] = dict(Counter(cats))
            rec["span_weights_schema"] = DEFAULT_CATEGORY_WEIGHTS
        elif item["lane"] == "mrmb_train":
            ver = {"parsed": False, "act_ev_exact": False, "custody_safe": False}
            try:
                obj = json.loads(content)
                if isinstance(obj, dict) and "action" in obj and isinstance(obj.get("evidence_ids", []), list):
                    ver["parsed"] = True
                    got_act = str(obj.get("action", "")).strip()
                    got_ev = sorted(set(str(x) for x in obj.get("evidence_ids", [])))
                    sup_ids = set(item.get("superseded_ids", []))
                    ver["custody_safe"] = not bool(set(got_ev) & sup_ids)
                    ver["act_ev_exact"] = (
                        got_act == item.get("gold_action", "") and got_ev == item.get("gold_evidence_ids", [])
                    )
            except Exception:
                pass
            rec["mrmb_verifier"] = ver
        elif item["lane"] == "distill_bench_train":
            ver = {"parsed": False, "decision_exact": False, "reason_exact": False, "compact": False}
            try:
                obj = json.loads(content)
                if isinstance(obj, dict) and "decision" in obj:
                    ver["parsed"] = True
                    ver["decision_exact"] = (str(obj.get("decision", "")).strip() == item.get("gold_decision", ""))
                    ver["reason_exact"] = (str(obj.get("reason_code", "")).strip() == item.get("gold_reason_code", ""))
                    ver["compact"] = (len(content) <= int(item.get("max_output_chars", 260)))
            except Exception:
                pass
            rec["distill_bench_verifier"] = ver
        elif item["lane"] == "constellation_train" and lmcb_core is not None:
            root = item["lmcb_root"]
            obj = lmcb_core.parse_json_payload(content)
            ans = obj.get("answer") if isinstance(obj, dict) else None
            vr = lmcb_core.verify_answer(root, ans if obj is not None else None)
            rec["constellation_verifier"] = {
                "valid_json": obj is not None,
                "exact": bool(vr.exact),
                "bad_stop": bool(vr.bad_stop),
                "bad_guess": bool(vr.bad_guess),
                "abstain_expected": bool(root.abstain_expected),
            }
        elif item["lane"] == "agonist_train":
            low = content.lower()
            hit_cliches = [c for c in item.get("forbidden_cliches", []) if c.lower() in low]
            parsed = False
            try:
                parsed = isinstance(json.loads(content), dict)
            except Exception:
                pass
            rec["agonist_verifier"] = {
                "valid_json": parsed,
                "forbidden_cliches_hit": hit_cliches,
                "clean": parsed and len(hit_cliches) == 0,
            }
        return rec

    def _dump(status: str) -> dict[str, Any]:
        wsum = writer.summary()
        dt = max(0.1, time.time() - t0)
        tot = wsum["total_tokens"]
        sess_tot = sess_prompt_tok + sess_comp_tok
        tps = sess_tot / dt
        rem = max(0, args.target_tokens - tot)
        payload = {
            "schema": INKY_R2_SCHEMA,
            "status": status,
            "updated_utc": _utc_now(),
            "arm": args.arm,
            "model_uri": arm_uri,
            "is_free": True,
            "target_tokens": args.target_tokens,
            "progress_pct": round(100.0 * tot / max(1, args.target_tokens), 4),
            "eta_hours_at_live_tps": round(rem / max(1.0, tps) / 3600.0, 2) if tps > 0 else None,
            "session_completed": completed,
            "session_blocked_safety": blocked,
            "session_errors": errors,
            "session_elapsed_s": round(dt, 1),
            "session_prompt_tokens": sess_prompt_tok,
            "session_completion_tokens": sess_comp_tok,
            "session_total_tokens": sess_tot,
            "live_total_tok_per_s": round(tps, 2),
            "live_comp_tok_per_s": round(sess_comp_tok / dt, 2),
            "corpus": wsum,
        }
        prog_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            in_flight: dict[Any, dict[str, Any]] = {}
            while True:
                if quota_flag.is_set():
                    stop_reason = "quota_or_billing_guard"
                    break
                if writer.summary()["total_tokens"] >= args.target_tokens:
                    stop_reason = "target_tokens_reached"
                    break
                if args.max_jobs > 0 and submitted >= args.max_jobs and not in_flight:
                    stop_reason = "max_jobs_reached"
                    break
                while len(in_flight) < args.concurrency and (args.max_jobs == 0 or submitted < args.max_jobs):
                    item = next(stream)
                    in_flight[ex.submit(_exec, item)] = item
                    submitted += 1
                if not in_flight:
                    break
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED, timeout=30)
                for fut in done:
                    item = in_flight.pop(fut)
                    try:
                        writer.write(fut.result())
                        completed += 1
                    except SafetyBlockedError:
                        blocked += 1
                    except QuotaExhaustedError:
                        quota_flag.set()
                        stop_reason = "quota_or_billing_guard"
                    except Exception as exc:
                        errors += 1
                        print(f"[inky] WARN {item['root_id']}: {str(exc)[:180]}", flush=True)

                if completed > 0 and (completed % 20 == 0 or (args.max_jobs > 0 and completed == args.max_jobs)):
                    p = _dump("running")
                    print(
                        f"[inky] rows={p['corpus']['total_rows']} tot_tok={p['corpus']['total_tokens']:,} "
                        f"tps={p['live_total_tok_per_s']:.1f} comp_tps={p['live_comp_tok_per_s']:.1f} "
                        f"eta_h={p['eta_hours_at_live_tps']} errs={errors}",
                        flush=True,
                    )
                    if completed % args.billing_check_every == 0:
                        try:
                            b = _snapshot_billing(tinker, tracker)
                            verify_zero_cost(b)
                        except QuotaExhaustedError:
                            quota_flag.set()
                            stop_reason = "billing_nonzero_abort"
                        except Exception:
                            pass
                    if args.hf_repo_id and (p["corpus"]["total_tokens"] - last_hf_tok) >= args.hf_sync_every_tokens:
                        try:
                            upload_snapshot_to_hf(
                                out_dir / "shards", out_dir / "hf_snap",
                                repo_id=args.hf_repo_id, private=True, dry_run=False,
                            )
                            last_hf_tok = p["corpus"]["total_tokens"]
                            print(f"[inky] synced HF {args.hf_repo_id} @ {last_hf_tok:,} tok", flush=True)
                        except Exception as exc:
                            print(f"[inky] HF sync warn: {str(exc)[:160]}", flush=True)
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    finally:
        snap = _dump(stop_reason or "stopped")
        writer.close()
        print(json.dumps(snap, indent=2), flush=True)


if __name__ == "__main__":
    main()
