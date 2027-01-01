"""Streaming free-tier `Int-4` (`2x`) and `Inky` (`frozen_inky`) harvester for FineEnvs.

Streams 5 dataset-root-disjoint, train-only FineEnvs lanes into resumable local JSONL shards
and auto-syncs scrubbed snapshots to private Hugging Face repositories, tagged for DataGoblin
DAB nutrition (`nutrition_source = "fineenvs_v1"`) with exact Aleph loss-token counts.

Usage:
  # INTELLECT-4 free (2x concurrency as directed)
  python -u -m prime_agent.fineenvs_stream --provider prime --concurrency 2 \
      --out-dir <DIR> --hf-repo-id AlephFunk/distillfall-fineenvs-prime-2x

  # Frozen Inkling-2-Mini free (Tinker venv)
  python -u -m prime_agent.fineenvs_stream --provider inky --concurrency 4 \
      --out-dir <DIR> --hf-repo-id AlephFunk/distillfall-fineenvs-inky
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from gdk_app.hf_sync import upload_snapshot_to_hf

from .client import (
    PrimeInferenceClient,
    SafetyBlockedError,
    scrub_and_screen_messages,
)
from .client import QuotaExhaustedError as PrimeQuotaError
from .extract import ShardWriter, _utc_now
from .fineenvs_sources import (
    PINNED_REVISIONS,
    grade_fineenvs_output,
    load_fineenvs_pool,
    render_tool_call_bash_v1,
)

SCHEMA_VERSION = "distillfall.fineenvs_stream.v1"
DEFAULT_ALEPH_TOK = Path(os.environ["ALEPH_TOK_DIR"]) if os.environ.get("ALEPH_TOK_DIR") else None
DEFAULT_INKY_KEY = Path(os.environ["TINKER_KEY_FILE"]) if os.environ.get("TINKER_KEY_FILE") else None
DEFAULT_INKY_TOK = Path(os.environ["INKLING_TOK_DIR"]) if os.environ.get("INKLING_TOK_DIR") else None

LANES_ORDER = (
    "smoldata_sft_reconstruct",
    "smoldata_multiharness_norm",
    "portsim_berth_plan",
    "mimo_harbor_terminal_norm",
    "fineproofs_olympiad",
)

LANE_MAX_TOKENS: dict[str, int] = {
    "smoldata_sft_reconstruct": 3072,
    "smoldata_multiharness_norm": 2048,
    "mimo_harbor_terminal_norm": 3072,
    "portsim_berth_plan": 4096,
    "fineproofs_olympiad": 6144,
}


def _round_robin_stream(pools: dict[str, list[dict[str, Any]]], done_ids: set[str], prefix: str):
    """Balanced round-robin generator across non-empty FineEnvs lanes (1x pass, zero repeats)."""
    cursors = {k: 0 for k in LANES_ORDER}
    while True:
        yielded = False
        for ln in LANES_ORDER:
            items = pools.get(ln) or []
            while cursors[ln] < len(items):
                it = items[cursors[ln]]
                cursors[ln] += 1
                rid = f"{prefix}{it['root_id']}"
                if rid not in done_ids:
                    cp = dict(it)
                    cp["root_id"] = rid
                    yielded = True
                    yield cp
                    break
        if not yielded:
            break


def _load_aleph_tokenizer(tok_dir: Path | None):
    if tok_dir is None or not tok_dir.is_dir():
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(tok_dir))


def _count_aleph_tokens(tok: Any, text: str) -> int | None:
    if tok is None:
        return None
    return len(tok.encode(text or "", add_special_tokens=False))


def _build_record(
    item: dict[str, Any],
    *,
    provider: str,
    model_id: str,
    clean_msgs: list[dict[str, Any]],
    content: str,
    reasoning: str,
    finish_reason: str,
    prompt_tokens: int,
    completion_tokens: int,
    reasoning_tokens: int,
    aleph_tok: Any,
) -> dict[str, Any]:
    grade = grade_fineenvs_output(item, content)
    normalized_content: str | None = None
    if item["lane"] in ("smoldata_sft_reconstruct", "smoldata_multiharness_norm", "mimo_harbor_terminal_norm"):
        normalized_content, _ = render_tool_call_bash_v1(content)
    sup_target = normalized_content if normalized_content is not None else content
    sup_tok = _count_aleph_tokens(aleph_tok, sup_target)
    prompt_sup_tok = _count_aleph_tokens(aleph_tok, f"{clean_msgs[0]['content']}\n{clean_msgs[1]['content']}")
    return {
        "schema": SCHEMA_VERSION,
        "nutrition_source": "fineenvs_v1",
        "provider": provider,
        "model_id": model_id,
        "created_utc": _utc_now(),
        "root_id": item["root_id"],
        "dataset_root": item["dataset_root"],
        "lane": item["lane"],
        "harness": item.get("harness"),
        "source_repo": item["source_repo"],
        "source_revision": item["source_revision"],
        "license_tag": item["license_tag"],
        "schema_target": item["schema_target"],
        "difficulty": item.get("difficulty", ""),
        "split": "train",
        "disjoint_from_sealed": True,
        "system": clean_msgs[0]["content"],
        "prompt": clean_msgs[1]["content"],
        "reasoning": reasoning,
        "content": content,
        "normalized_content": normalized_content,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "est_aleph_prompt_tokens": prompt_sup_tok,
        "est_aleph_sup_tokens": sup_tok,
        "verifier": grade,
        # Private metadata pointers (never passed in prompt!)
        "hidden_rubric_sha256": item.get("hidden_rubric_sha256"),
        "hidden_reward_mean": item.get("hidden_reward_mean"),
    }


def _write_dab_manifest(out_dir: Path, provider: str, model_id: str, audit: dict[str, Any], hf_repo_id: str, progress: dict[str, Any]) -> None:
    manifest = {
        "schema": "datagoblin.dab_nutrition_source.v1",
        "nutrition_source": "fineenvs_v1",
        "provider": provider,
        "model_id": model_id,
        "updated_utc": _utc_now(),
        "hf_repo_id": hf_repo_id,
        "pinned_revisions": PINNED_REVISIONS,
        "pool_audit": audit,
        "progress": progress,
        "notes": [
            "Eval/eval_verified/test/test_verified splits and all matching kaggle_dataset roots strictly excluded.",
            "MiMo-V2.6-RL-harbor-cyber excluded; outbound non-ZDR secret/PII/exploit gate enabled.",
            "PortSimEnv uses deterministic CPU rule+cost verification; SmolDataEnvs/MiMo planning lanes explicitly mark execution_verified=false until sandboxed.",
            "FineProofs-RL rubrics kept strictly out of prompts (rubric_judge_verified=false until independent judge/RLVR stage).",
        ],
    }
    (out_dir / "dab_nutrition_source.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=("prime", "inky"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--target-tokens", type=int, default=25_000_000)
    ap.add_argument("--max-jobs", type=int, default=0)
    ap.add_argument("--mh-shards-per-harness", type=int, default=2)
    ap.add_argument("--fineproofs-limit", type=int, default=1200)
    ap.add_argument("--hf-repo-id", default="")
    ap.add_argument("--hf-sync-first-rows", type=int, default=25)
    ap.add_argument("--hf-sync-every-rows", type=int, default=150)
    ap.add_argument("--hf-sync-every-tokens", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=20270102)
    ap.add_argument("--inky-arm", default="frozen_inky")
    ap.add_argument("--aleph-tok-dir", type=Path, default=DEFAULT_ALEPH_TOK)
    ap.add_argument("--inky-key-file", type=Path, default=DEFAULT_INKY_KEY)
    ap.add_argument("--inky-tok-dir", type=Path, default=DEFAULT_INKY_TOK)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / "progress.json"

    print(f"[fineenvs:{args.provider}] Loading pinned FineEnvs train-only pools...", flush=True)
    pools, audit = load_fineenvs_pool(
        mh_shards_per_harness=args.mh_shards_per_harness,
        fineproofs_limit=args.fineproofs_limit,
        seed=args.seed,
    )
    print(f"[fineenvs:{args.provider}] pool_counts={audit['lane_counts']} roots={audit['lane_unique_dataset_roots']} sealed_kds={audit['smoldata_sealed_kaggle_roots']}", flush=True)

    aleph_tok = _load_aleph_tokenizer(args.aleph_tok_dir)
    writer = ShardWriter(out_dir / "shards")
    tok_lock = threading.Lock()
    quota_flag = threading.Event()
    prefix = "int4_" if args.provider == "prime" else "inky_"

    # Provider setup (strict $0.00 free tier enforcement!)
    prime_client = None
    inky_bundle: dict[str, Any] = {}
    if args.provider == "prime":
        prime_client = PrimeInferenceClient(
            cache_db=out_dir / "prime_fineenvs_cache.sqlite",
            max_concurrency=args.concurrency,
            max_retries=10,
            allow_paid=False,
        )
        model_id = prime_client.model_id
        print(f"[fineenvs:prime] LIVE FREE VERIFIED model={model_id} conc={args.concurrency} meta={prime_client.model_meta}", flush=True)
    else:
        import tinker
        from tinker import types as t_types
        from transformers import AutoTokenizer

        from goose_eval import FREE_MODEL
        from goose_eval.goose03_cache_queue import (
            GOOSE03_ARMS,
            CachedTinkerInferenceQueue,
        )
        from goose_eval.goose03_cache_queue import (
            QuotaExhaustedError as TinkerQuotaError,
        )
        from goose_eval.tinker_openai_proxy import (
            normalize_openai_messages_for_inkling,
            parse_inkling_output,
            verify_pinned_inkling_tokenizer,
        )
        from gym.stage2_inky_tinker import (
            ThrottleTracker,
            _load_tinker_key,
            _snapshot_billing,
        )

        if args.inky_tok_dir is None:
            raise SystemExit("ABORT: set --inky-tok-dir or INKLING_TOK_DIR")
        verify_pinned_inkling_tokenizer(args.inky_tok_dir)
        inky_tok = AutoTokenizer.from_pretrained(str(args.inky_tok_dir))
        stop_ids = [int(inky_tok.eos_token_id)] if inky_tok.eos_token_id is not None else []
        if args.inky_key_file is not None:
            _load_tinker_key(args.inky_key_file)
        elif not os.environ.get("TINKER_API_KEY"):
            raise SystemExit("ABORT: set --inky-key-file, TINKER_KEY_FILE, or TINKER_API_KEY")
        tracker = ThrottleTracker()
        bill = _snapshot_billing(tinker, tracker)
        usd = float(bill.get("billing_window_estimated_cost_usd", bill.get("estimated_cost_usd", 0.0)) or 0.0)
        if usd > 0.0:
            raise SystemExit(f"ABORT: Tinker billing non-zero (${usd:.6f})")
        arm_uri = GOOSE03_ARMS[args.inky_arm]["uri"]
        sc = tinker.ServiceClient()
        samp = sc.create_sampling_client(base_model=FREE_MODEL) if args.inky_arm == "frozen_inky" else sc.create_sampling_client(model_path=arm_uri)
        q = CachedTinkerInferenceQueue(cache_db=out_dir / "inky_fineenvs_cache.sqlite", max_in_flight=args.concurrency)
        sfn = q.make_sample_fn(arm_name=args.inky_arm, model_uri=arm_uri, sampling_client=samp, types_mod=t_types)
        model_id = f"inkling-2-mini:{args.inky_arm}"
        inky_bundle = {
            "tinker": tinker,
            "tracker": tracker,
            "inky_tok": inky_tok,
            "stop_ids": stop_ids,
            "sample_fn": sfn,
            "norm_fn": normalize_openai_messages_for_inkling,
            "parse_fn": parse_inkling_output,
            "quota_err": TinkerQuotaError,
            "bill": bill,
        }
        print(f"[fineenvs:inky] LIVE FREE VERIFIED model={model_id} conc={args.concurrency} bill=${usd:.4f}", flush=True)

    def _exec(item: dict[str, Any]) -> dict[str, Any]:
        clean = scrub_and_screen_messages(
            [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}],
            strict_block=True,
        )
        lane_max_tok = max(args.max_tokens, LANE_MAX_TOKENS.get(item["lane"], args.max_tokens))
        if item["lane"] == "smoldata_multiharness_norm":
            lane_max_tok = min(lane_max_tok, max(2048, args.max_tokens))
        if args.provider == "prime":
            assert prime_client is not None
            resp = prime_client.chat(
                clean,
                max_tokens=lane_max_tok,
                temperature=float(item.get("temperature", 0.3)),
                reasoning_effort="low",
            )
            ch = (resp.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            content = str(msg.get("content") or "").strip()
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            fin = str(ch.get("finish_reason") or "")
            u = resp.get("usage") or {}
            pt = int(u.get("prompt_tokens") or 0)
            ct = int(u.get("completion_tokens") or 0)
            rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        else:
            itok = inky_bundle["inky_tok"]
            norm_msgs = inky_bundle["norm_fn"](clean)
            p_str = itok.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)
            p_ids = itok.encode(p_str, add_special_tokens=False)
            if len(p_ids) > 12_000:
                p_ids = p_ids[-12_000:]
            raw_ids, fin = inky_bundle["sample_fn"](
                p_ids,
                lane_max_tok,
                float(item.get("temperature", 0.3)),
                inky_bundle["stop_ids"],
            )
            raw_ids = list(raw_ids or [])
            raw_txt = itok.decode(raw_ids, skip_special_tokens=False) if raw_ids else ""
            parsed = inky_bundle["parse_fn"](raw_txt, set())
            content = str(parsed.get("visible_text") or "").strip()
            reasoning = str(parsed.get("thinking_text") or "").strip()
            fin = str(fin or "stop")
            # Never count unclosed truncated <|content_thinking|> as visible output
            if "<|content_text|>" not in raw_txt and "<|content_thinking|>" in raw_txt:
                reasoning = reasoning or content
                content = ""
            pt = len(p_ids)
            ct = len(raw_ids)
            rt = len(itok.encode(reasoning, add_special_tokens=False)) if reasoning else 0

        with tok_lock:
            return _build_record(
                item,
                provider=args.provider,
                model_id=model_id,
                clean_msgs=clean,
                content=content,
                reasoning=reasoning,
                finish_reason=fin,
                prompt_tokens=pt,
                completion_tokens=ct,
                reasoning_tokens=rt,
                aleph_tok=aleph_tok,
            )

    stream = _round_robin_stream(pools, writer.done_ids, prefix)
    t0 = time.time()
    completed = blocked = errors = 0
    last_hf_rows = 0
    last_hf_tok = 0
    last_hf_rev = ""
    lane_stats: dict[str, Counter[str]] = defaultdict(Counter)
    stop_reason = ""
    aleph_sup_total = 0

    def _w_totals() -> tuple[int, int]:
        s = writer.summary()
        return int(s["total_rows"]), int(s["total_tokens"])

    def _sync_hf(force: bool = False) -> None:
        nonlocal last_hf_rows, last_hf_tok, last_hf_rev
        tot_rows, tot_tok = _w_totals()
        if not args.hf_repo_id or tot_rows == 0:
            return
        first_due = (last_hf_rows == 0 and completed >= args.hf_sync_first_rows)
        row_due = (completed - last_hf_rows) >= args.hf_sync_every_rows
        tok_due = (tot_tok - last_hf_tok) >= args.hf_sync_every_tokens
        if not (force or first_due or row_due or tok_due):
            return
        stage = out_dir / "hf_stage"
        try:
            res = upload_snapshot_to_hf(out_dir / "shards", stage, repo_id=args.hf_repo_id, private=True)
            last_hf_rows = completed
            last_hf_tok = tot_tok
            last_hf_rev = str(res.get("revision") or res.get("url") or "synced")
            print(f"[fineenvs:{args.provider}] HF_SYNC OK repo={args.hf_repo_id} rows={tot_rows} tok={tot_tok:,} rev={last_hf_rev}", flush=True)
        except Exception as exc:  # noqa: BLE001 - keep streaming if transient HF sync fails
            print(f"[fineenvs:{args.provider}] HF_SYNC WARN: {exc}", flush=True)

    def _write_progress(status: str = "running") -> None:
        tot_rows, tot_tok = _w_totals()
        elapsed = max(1e-3, time.time() - t0)
        prog = {
            "schema": SCHEMA_VERSION,
            "status": status,
            "provider": args.provider,
            "model_id": model_id,
            "concurrency": args.concurrency,
            "updated_utc": _utc_now(),
            "elapsed_s": round(elapsed, 1),
            "session_completed": completed,
            "session_blocked": blocked,
            "session_errors": errors,
            "total_rows": tot_rows,
            "total_tokens": tot_tok,
            "session_aleph_sup_tokens": aleph_sup_total,
            "tokens_per_min": round(tot_tok * 60.0 / elapsed, 1),
            "hf_repo_id": args.hf_repo_id,
            "hf_last_rev": last_hf_rev,
            "stop_reason": stop_reason,
            "lanes": {k: dict(v) for k, v in sorted(lane_stats.items())},
        }
        prog_path.write_text(json.dumps(prog, indent=2) + "\n", encoding="utf-8")
        _write_dab_manifest(out_dir, args.provider, model_id, audit, args.hf_repo_id, prog)

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        inflight: dict[Any, dict[str, Any]] = {}
        exhausted = False
        while True:
            _, cur_tok = _w_totals()
            while (
                not exhausted
                and not quota_flag.is_set()
                and len(inflight) < args.concurrency
                and (args.max_jobs <= 0 or completed + len(inflight) < args.max_jobs)
                and cur_tok < args.target_tokens
            ):
                try:
                    it = next(stream)
                except StopIteration:
                    exhausted = True
                    break
                inflight[ex.submit(_exec, it)] = it
            if not inflight:
                break
            done, _ = wait(list(inflight.keys()), return_when=FIRST_COMPLETED)
            for fut in done:
                it = inflight.pop(fut)
                try:
                    rec = fut.result()
                except SafetyBlockedError:
                    blocked += 1
                    lane_stats[it["lane"]]["blocked"] += 1
                    continue
                except Exception as exc:  # noqa: BLE001 - classify worker/SDK errors without crashing stream
                    if isinstance(exc, PrimeQuotaError) or (
                        args.provider == "inky" and isinstance(exc, inky_bundle["quota_err"])
                    ):
                        stop_reason = f"quota_exhausted:{exc}"
                        quota_flag.set()
                        continue
                    errors += 1
                    lane_stats[it["lane"]]["errors"] += 1
                    print(f"[fineenvs:{args.provider}] WARN {it['root_id']}: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
                    if completed == 0 and errors >= 20:
                        stop_reason = f"abort_early_errors:{type(exc).__name__}"
                        quota_flag.set()
                    continue

                writer.write(rec)
                completed += 1
                aleph_sup_total += int(rec.get("est_aleph_sup_tokens") or 0)
                st = lane_stats[rec["lane"]]
                st["rows"] += 1
                st["tokens"] += int(rec["total_tokens"])
                st["aleph_sup_tokens"] += int(rec.get("est_aleph_sup_tokens") or 0)
                if rec["verifier"].get("all_pass"):
                    st["all_pass"] += 1
                if rec["verifier"].get("feasible"):
                    st["feasible"] += 1
                if rec["verifier"].get("exact_optimal"):
                    st["exact_optimal"] += 1

                if completed % 10 == 0 or completed <= 5:
                    tot_r, tot_t = _w_totals()
                    print(
                        f"[fineenvs:{args.provider}] n={completed} tot_rows={tot_r} tok={tot_t:,} "
                        f"aleph_sup={aleph_sup_total:,} blk={blocked} err={errors} last={rec['lane']}:pass={rec['verifier'].get('all_pass')}",
                        flush=True,
                    )
                    _write_progress("running")
                    _sync_hf(force=False)

                # Periodic Tinker $0.00 billing guard
                if args.provider == "inky" and completed % 100 == 0:
                    try:
                        from gym.stage2_inky_tinker import _snapshot_billing

                        bill_now = _snapshot_billing(inky_bundle["tinker"], inky_bundle["tracker"])
                        u_now = float(bill_now.get("billing_window_estimated_cost_usd", 0.0) or 0.0)
                        if u_now > 0.0:
                            stop_reason = f"billing_nonzero:${u_now:.6f}"
                            quota_flag.set()
                    except Exception as exc:  # noqa: BLE001 - tolerate transient billing probe error
                        print(f"[fineenvs:inky] billing check WARN: {exc}", flush=True)

    tot_r, tot_t = _w_totals()
    writer.close()
    _sync_hf(force=True)
    _write_progress("stopped_quota" if quota_flag.is_set() else "complete")
    print(f"[fineenvs:{args.provider}] DONE rows={tot_r} tok={tot_t:,} aleph_sup={aleph_sup_total:,} stop={stop_reason or 'finished'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
