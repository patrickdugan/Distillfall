"""Compactification Bench v2 — Multi-turn eval & verified trajectory extractor.

Runs BOTH free-tier teachers against the stateful `CompactificationSession` (`max_turns=14`):
  - `--provider prime` (PrimeIntellect/INTELLECT-4-free, non-ZDR gate ON, $0.00)
  - `--provider inky`  (Tinker `inky_with_goose_r8` / `dataogre_v3` / `frozen_inky`, $0.00)

Strict split separation:
  - `--split dev` (`25`) and `--split confirm` (`35`): strictly EVAL-ONLY receipts (never trained on).
  - `--split train` (`40`) and `--split procedural` (`50+`): verified multi-turn trajectories
    retaining accepted operators, rejected/failed alternatives, `consult_theory_ledger` calls,
    cost/quality tradeoffs (`eval_dev` previews), and exact sealed Draft 2020-12 receipts for
    DataOrc / DG post-training.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
DISTILLFALL = HERE.parent
if str(DISTILLFALL) not in sys.path:
    sys.path.insert(0, str(DISTILLFALL))

from prime_agent.client import (  # noqa: E402
    PrimeInferenceClient,
    SafetyBlockedError,
    scrub_and_screen_messages,
)
from prime_agent.extract import _utc_now  # noqa: E402

SCHEMA = "distillfall.compactification_bench_rollout.v1"


def _add_cb_to_path(cb_path: pathlib.Path | None) -> pathlib.Path:
    candidates: list[pathlib.Path] = []
    if cb_path is not None:
        candidates.append(cb_path)
    env_p = os.environ.get("COMPACTIFICATION_BENCH_PATH")
    if env_p:
        candidates.append(pathlib.Path(env_p))
    candidates.extend([
        DISTILLFALL.parent / "Compactification-Theory-compactbench-v2" / "environments" / "compactification_bench",
        DISTILLFALL.parent / "Compactification-Theory" / "environments" / "compactification_bench",
    ])
    for c in candidates:
        if (c / "compactification_bench" / "session.py").exists():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return c
    raise FileNotFoundError(
        "Could not locate `environments/compactification_bench`; pass --cb-path or set COMPACTIFICATION_BENCH_PATH."
    )


def _compact_obs(obs: dict[str, Any], *, max_chars: int = 2400) -> str:
    txt = json.dumps(obs, sort_keys=True, ensure_ascii=False, allow_nan=False)
    if len(txt) <= max_chars:
        return txt
    # Preserve top-level keys/status/error/state while trimming bulky result arrays
    trimmed = dict(obs)
    if isinstance(trimmed.get("result"), dict):
        res_s = json.dumps(trimmed["result"], sort_keys=True, ensure_ascii=False)
        if len(res_s) > max_chars - 400:
            trimmed["result_truncated"] = res_s[: max_chars - 500] + "...[truncated]"
            trimmed.pop("result", None)
    out = json.dumps(trimmed, sort_keys=True, ensure_ascii=False)
    return out[:max_chars]


def _extract_reasoning(msg: dict[str, Any], content: str) -> tuple[str, str]:
    th = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    vis = str(content or "").strip()
    if not th and "<think>" in vis:
        m = re.search(r"<think>(.*?)</think>", vis, flags=re.DOTALL)
        if m:
            th = m.group(1).strip()
            vis = re.sub(r"<think>.*?</think>", "", vis, flags=re.DOTALL).strip()
    return th, vis


def _wait_for_upstream(path: pathlib.Path) -> None:
    print(f"[cb] waiting for {path} to exit 'running'...", flush=True)
    while path.exists():
        try:
            st = json.loads(path.read_text(encoding="utf-8")).get("status")
            if st != "running":
                print(f"[cb] upstream status={st}; starting CompactificationBench!", flush=True)
                return
        except Exception:
            pass
        time.sleep(60)
    print("[cb] upstream progress file missing; proceeding.", flush=True)


def _summarize_results(rows: list[dict[str, Any]], *, split: str, model_label: str, elapsed_s: float) -> dict[str, Any]:
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    n = len(ok_rows)
    verdicts = Counter(r["final"]["verdict_code"] for r in ok_rows)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ok_rows:
        by_fam[r["family"]].append(r)

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / max(1, len(vals)), 4)

    fam_summary = {}
    for fam, items in sorted(by_fam.items()):
        fam_summary[fam] = {
            "n": len(items),
            "mean_primary_score": _mean([float(x["final"]["primary_score"]) for x in items]),
            "promote_both": sum(1 for x in items if x["final"]["promoted_both"]),
            "promote_any": sum(1 for x in items if x["final"]["promoted_any"]),
            "admissible": sum(1 for x in items if x["final"]["admissible"]),
            "mean_mdl_ratio": _mean([float(x["final"]["mdl_compression_ratio"]) for x in items]),
            "mean_hbm_ratio": _mean([float(x["final"]["hbm_compression_ratio"]) for x in items]),
            "mean_b1_speedup": _mean([float(x["final"]["b1_speedup"]) for x in items]),
            "mean_bn_speedup": _mean([float(x["final"]["bn_speedup"]) for x in items]),
            "mean_turns": _mean([float(x["final"]["turns_taken"]) for x in items]),
            "mean_invalid_actions": _mean([float(x["final"]["invalid_actions"]) for x in items]),
        }

    return {
        "schema": "distillfall.compactification_bench_summary.v1",
        "created_utc": _utc_now(),
        "model_id": model_label,
        "split": split,
        "eval_only": split in ("dev", "confirm"),
        "n_total": len(rows),
        "n_ok": n,
        "n_safety_blocked": sum(1 for r in rows if r.get("status") == "safety_blocked"),
        "n_errors": sum(1 for r in rows if r.get("status") == "error"),
        "verdict_counts": dict(verdicts),
        "promote_both_rate": _mean([1.0 if r["final"]["promoted_both"] else 0.0 for r in ok_rows]),
        "promote_any_rate": _mean([1.0 if r["final"]["promoted_any"] else 0.0 for r in ok_rows]),
        "admissible_rate": _mean([1.0 if r["final"]["admissible"] else 0.0 for r in ok_rows]),
        "integrity_pass_rate": _mean([1.0 if r["final"]["integrity_pass"] else 0.0 for r in ok_rows]),
        "mean_primary_score": _mean([float(r["final"]["primary_score"]) for r in ok_rows]),
        "mean_mdl_ratio": _mean([float(r["final"]["mdl_compression_ratio"]) for r in ok_rows]),
        "mean_hbm_ratio": _mean([float(r["final"]["hbm_compression_ratio"]) for r in ok_rows]),
        "mean_b1_speedup": _mean([float(r["final"]["b1_speedup"]) for r in ok_rows]),
        "mean_bn_speedup": _mean([float(r["final"]["bn_speedup"]) for r in ok_rows]),
        "mean_density_delta_hv": _mean([float(r["final"]["density_delta_hv"]) for r in ok_rows]),
        "mean_serving_delta_hv": _mean([float(r["final"]["serving_delta_hv"]) for r in ok_rows]),
        "mean_turns": _mean([float(r["final"]["turns_taken"]) for r in ok_rows]),
        "total_prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r in ok_rows),
        "total_completion_tokens": sum(int(r.get("completion_tokens", 0)) for r in ok_rows),
        "total_reasoning_tokens": sum(int(r.get("reasoning_tokens", 0)) for r in ok_rows),
        "total_rejected_actions": sum(len(r.get("rejected_actions") or []) for r in ok_rows),
        "total_tokens": sum(int(r.get("total_tokens", 0)) for r in ok_rows),
        "by_family": fam_summary,
        "elapsed_s": round(elapsed_s, 1),
    }


def _load_existing(path: pathlib.Path) -> tuple[dict[str, dict[str, Any]], set[str]]:
    by_id: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return by_id, set()
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            cid = str(r.get("case_id") or "")
            if cid and r.get("status") == "ok":
                by_id[cid] = r
    return by_id, set(by_id.keys())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["prime", "inky"], required=True)
    ap.add_argument("--inky-arm", default="inky_with_goose_r8")
    ap.add_argument("--splits", default="dev,confirm,train,procedural", help="Comma-separated splits to run in order")
    ap.add_argument("--num-tasks-dev", type=int, default=25)
    ap.add_argument("--num-tasks-confirm", type=int, default=35)
    ap.add_argument("--num-tasks-train", type=int, default=40)
    ap.add_argument("--num-tasks-procedural", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--max-turns", type=int, default=14)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--strict-json-reminder", action="store_true", help="Append explicit raw-JSON reminder on every turn")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--eval-temperature", type=float, default=0.0)
    ap.add_argument("--train-temperature", type=float, default=0.5)
    ap.add_argument("--cb-path", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--wait-for-progress", type=pathlib.Path, default=None)
    ap.add_argument("--hf-repo-id", default="", help="Optional private HF repo for train/procedural rollouts ONLY")
    args = ap.parse_args()

    if args.wait_for_progress is not None:
        _wait_for_upstream(args.wait_for_progress)

    _add_cb_to_path(args.cb_path)
    from compactification_bench.session import CompactificationSession
    from compactification_bench.suite import SYSTEM_PROMPT, make_suite

    out_dir: pathlib.Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_shards").mkdir(parents=True, exist_ok=True)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    counts = {
        "dev": args.num_tasks_dev,
        "confirm": args.num_tasks_confirm,
        "train": args.num_tasks_train,
        "procedural": args.num_tasks_procedural,
    }
    for s in splits:
        if s not in counts:
            raise ValueError(f"Unsupported split: {s}")

    if args.provider == "prime":
        client = PrimeInferenceClient(
            cache_db=out_dir / "cb_prime_cache.sqlite",
            max_concurrency=args.concurrency,
            max_retries=10,
            allow_paid=False,
        )
        model_label = client.model_id

        def _call(msgs: list[dict[str, str]], temp: float) -> dict[str, Any]:
            clean = scrub_and_screen_messages(msgs, strict_block=True)
            r = client.chat(clean, max_tokens=args.max_tokens, temperature=temp, reasoning_effort=args.reasoning_effort)
            ch = (r.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            th, vis = _extract_reasoning(msg, str(msg.get("content") or ""))
            usage = r.get("usage") or {}
            return {
                "reasoning": th,
                "content": vis,
                "finish_reason": str(ch.get("finish_reason") or ""),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "reasoning_tokens": int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0),
            }
        post_bill_fn = None
    else:
        import tinker
        from tinker import types as t_types
        from transformers import AutoTokenizer
        from goose_eval import FREE_MODEL
        from goose_eval.goose03_cache_queue import GOOSE03_ARMS, CachedTinkerInferenceQueue
        from goose_eval.tinker_openai_proxy import (
            normalize_openai_messages_for_inkling,
            parse_inkling_output,
            verify_pinned_inkling_tokenizer,
        )
        from gym.stage2_inky_tinker import ThrottleTracker, _load_tinker_key, _snapshot_billing
        from prime_agent.inky_extract import DEFAULT_INKY_KEY, DEFAULT_INKY_TOK, verify_zero_cost

        verify_pinned_inkling_tokenizer(DEFAULT_INKY_TOK)
        inky_tok = AutoTokenizer.from_pretrained(str(DEFAULT_INKY_TOK))
        stop_ids = [int(inky_tok.eos_token_id)] if inky_tok.eos_token_id is not None else []
        _load_tinker_key(DEFAULT_INKY_KEY)
        tracker = ThrottleTracker()
        verify_zero_cost(_snapshot_billing(tinker, tracker))
        sc = tinker.ServiceClient()
        arm_uri = GOOSE03_ARMS[args.inky_arm]["uri"]
        scli = (
            sc.create_sampling_client(base_model=FREE_MODEL)
            if args.inky_arm == "frozen_inky"
            else sc.create_sampling_client(model_path=arm_uri)
        )
        q = CachedTinkerInferenceQueue(cache_db=out_dir / "cb_inky_cache.sqlite", max_in_flight=args.concurrency)
        sfn = q.make_sample_fn(arm_name=args.inky_arm, model_uri=arm_uri, sampling_client=scli, types_mod=t_types)
        model_label = f"tinker:{args.inky_arm}"

        def _call(msgs: list[dict[str, str]], temp: float) -> dict[str, Any]:
            clean = scrub_and_screen_messages(msgs, strict_block=True)
            norm = normalize_openai_messages_for_inkling(clean)
            pstr = inky_tok.apply_chat_template(norm, tokenize=False, add_generation_prompt=True)
            pids = inky_tok.encode(pstr, add_special_tokens=False)
            oids, sr = sfn(pids, args.max_tokens, temp, stop_ids)
            parsed = parse_inkling_output(inky_tok.decode(oids, skip_special_tokens=False), set(), mode="native")
            vis = str(parsed.get("visible_text") or "").strip()
            th = str(parsed.get("thinking_text") or "").strip()
            return {
                "reasoning": th,
                "content": vis,
                "finish_reason": str(sr),
                "prompt_tokens": len(pids),
                "completion_tokens": len(oids),
                "reasoning_tokens": len(inky_tok.encode(th, add_special_tokens=False)) if th else 0,
            }

        def post_bill_fn() -> None:
            verify_zero_cost(_snapshot_billing(tinker, tracker))

    prog_path = out_dir / "progress.json"
    overall_summaries: dict[str, Any] = {}
    write_lock = threading.Lock()

    def _run_episode(case: dict[str, Any], temp: float, split: str) -> dict[str, Any]:
        ep_t0 = time.time()
        session = CompactificationSession(case)
        user_init = case["prompt"]
        if args.strict_json_reminder:
            user_init += (
                "\n\nFORMAT RULE: Every reply must be EXACTLY ONE raw JSON object starting with '{' and ending with '}' "
                '(e.g., {"action":"inspect_spectrum_and_conditioning"}). NO narration prose before or after. '
                "Call `consult_theory_ledger`, `inspect_spectrum_and_conditioning`, and `inspect_dynamics_and_switches` "
                "AT MOST ONCE each, then immediately apply direct compactification operators (reading and obeying "
                "`cgc02_block0_min_bits`, `pef01_b_min_exact`, `nor_min_basin_bits`, `cgc04_exact_quotient_rank`, "
                "and `ebc01_capacity_k` verbatim!) and finish with `submit_candidate` before turn 14."
            )
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_init},
        ]
        steps: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        p_tok = c_tok = r_tok = 0
        try:
            for turn in range(1, args.max_turns + 1):
                resp = _call(msgs, temp)
                p_tok += int(resp["prompt_tokens"])
                c_tok += int(resp["completion_tokens"])
                r_tok += int(resp["reasoning_tokens"])
                assistant_text = resp["content"] or ""
                obs = session.step_json(assistant_text)
                act = obs.get("action")
                ok = bool(obs.get("ok"))
                err = obs.get("error")
                step_rec = {
                    "turn": turn,
                    "action": act,
                    "ok": ok,
                    "error": err,
                    "reasoning": resp["reasoning"],
                    "content": assistant_text,
                    "finish_reason": resp["finish_reason"],
                    "prompt_tokens": resp["prompt_tokens"],
                    "completion_tokens": resp["completion_tokens"],
                    "reasoning_tokens": resp["reasoning_tokens"],
                    "obs": _compact_obs(obs, max_chars=2400),
                }
                steps.append(step_rec)
                if not ok:
                    rejected.append({"turn": turn, "action": act, "kind": "invalid_or_error", "detail": str(err or "")[:240]})
                elif act == "eval_dev" and isinstance(obs.get("result"), dict):
                    res = obs["result"]
                    failed_checks = [
                        k for k in ("track_a_passed", "track_b_passed", "track_c_passed")
                        if res.get(k) is False
                    ] + [
                        f"{k}={res.get(k)}" for k in ("agonist_gate", "constellation_gate", "mcp_gate")
                        if res.get(k) == "FAIL"
                    ]
                    if failed_checks:
                        rejected.append({"turn": turn, "action": "eval_dev", "kind": "gate_fail_preview", "detail": ",".join(failed_checks)})
                msgs.append({"role": "assistant", "content": assistant_text})
                if session.done:
                    break
                tail = (
                    'Emit ONLY ONE raw JSON object starting with "{" and ending with "}" (no prose).'
                    if args.strict_json_reminder
                    else "Emit next JSON action."
                )
                msgs.append({"role": "user", "content": f"Tool observation (turn {turn}):\n{_compact_obs(obs, max_chars=2200)}\n{tail}"})
        except SafetyBlockedError as exc:
            return {
                "schema": SCHEMA,
                "case_id": case["id"],
                "family": case["family"],
                "split": split,
                "eval_only": split in ("dev", "confirm"),
                "model_id": model_label,
                "status": "safety_blocked",
                "error": str(exc)[:200],
            }
        except Exception as exc:
            return {
                "schema": SCHEMA,
                "case_id": case["id"],
                "family": case["family"],
                "split": split,
                "eval_only": split in ("dev", "confirm"),
                "model_id": model_label,
                "status": "error",
                "error": f"{type(exc).__name__}: {str(exc)[:240]}",
            }

        rep = session.result()
        receipt = rep.pop("receipt", None)
        return {
            "schema": SCHEMA,
            "created_utc": _utc_now(),
            "lane": f"compactification_bench_{split}",
            "case_id": case["id"],
            "family": case["family"],
            "split": split,
            "profile_name": case.get("profile_name"),
            "seed": case.get("seed"),
            "eval_only": split in ("dev", "confirm"),
            "model_id": model_label,
            "status": "ok",
            "temperature": temp,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "reasoning_tokens": r_tok,
            "total_tokens": p_tok + c_tok,
            "elapsed_s": round(time.time() - ep_t0, 2),
            "interventions_applied": list(session.candidate.interventions),
            "rejected_actions": rejected,
            "steps": steps,
            "messages": msgs,
            "final": rep,
            "receipt_sha256": (receipt or {}).get("receipt_sha256"),
        }

    for split in splits:
        is_eval = split in ("dev", "confirm")
        temp = args.eval_temperature if is_eval else args.train_temperature
        cases = make_suite(split=split, num_tasks=counts[split], seed=args.seed)
        if is_eval:
            out_jsonl = out_dir / f"eval_{args.provider}_{split}_trajectories.jsonl"
            summary_path = out_dir / f"eval_{args.provider}_{split}_summary.json"
        else:
            out_jsonl = out_dir / "train_shards" / f"cb_{args.provider}_{split}.jsonl"
            summary_path = out_dir / f"train_{args.provider}_{split}_summary.json"

        existing, done_ids = _load_existing(out_jsonl)
        todo = [c for c in cases if c["id"] not in done_ids]
        print(f"[cb:{args.provider}] split={split} total={len(cases)} cached={len(done_ids)} todo={len(todo)} temp={temp} conc={args.concurrency}", flush=True)

        rows: list[dict[str, Any]] = list(existing.values())
        st_t0 = time.time()
        completed = 0

        def _write_progress(status: str) -> None:
            prog_path.write_text(
                json.dumps(
                    {
                        "schema": SCHEMA,
                        "status": status,
                        "updated_utc": _utc_now(),
                        "provider": args.provider,
                        "model_id": model_label,
                        "active_split": split,
                        "split_done": len([r for r in rows if r.get("status") == "ok"]),
                        "split_total": len(cases),
                        "completed_summaries": overall_summaries,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        _write_progress("running")
        with out_jsonl.open("a", encoding="utf-8") as fh:
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = {ex.submit(_run_episode, c, temp, split): c for c in todo}
                for fut in as_completed(futs):
                    rec = fut.result()
                    with write_lock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        rows.append(rec)
                        completed += 1
                    st = rec.get("status")
                    if st == "ok":
                        f = rec["final"]
                        print(
                            f"[cb:{args.provider}:{split}] {completed}/{len(todo)} {rec['case_id']} "
                            f"verdict={f['verdict_code']} score={f['primary_score']:.3f} "
                            f"mdl={f['mdl_compression_ratio']:.2f}x hbm={f['hbm_compression_ratio']:.2f}x "
                            f"bn={f['bn_speedup']:.2f}x turns={f['turns_taken']} rej={len(rec['rejected_actions'])}",
                            flush=True,
                        )
                    else:
                        print(f"[cb:{args.provider}:{split}] {completed}/{len(todo)} {rec['case_id']} {st}: {rec.get('error','')[:120]}", flush=True)
                    if completed % 5 == 0:
                        _write_progress("running")

        summary = _summarize_results(rows, split=split, model_label=model_label, elapsed_s=time.time() - st_t0)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        overall_summaries[split] = summary
        print(f"=== COMPACTIFICATION BENCH [{args.provider}/{split}] ===\n{json.dumps(summary, indent=2)}", flush=True)
        if post_bill_fn is not None:
            post_bill_fn()

    prog_path.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "status": "completed",
                "updated_utc": _utc_now(),
                "provider": args.provider,
                "model_id": model_label,
                "completed_summaries": overall_summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.hf_repo_id and any(s in ("train", "procedural") for s in splits):
        from gdk_app.hf_sync import upload_snapshot_to_hf

        print(f"[cb:{args.provider}] uploading TRAIN/PROCEDURAL shards ONLY -> {args.hf_repo_id} (eval dev/confirm excluded!)", flush=True)
        res = upload_snapshot_to_hf(
            out_dir / "train_shards",
            out_dir / "hf_snap",
            repo_id=args.hf_repo_id,
            private=True,
            dry_run=False,
        )
        m = dict(res.get("manifest") or {})
        for k in list(m.keys()):
            if "path" in k.lower() or "dir" in k.lower():
                m.pop(k, None)
        (out_dir / "hf_manifest_train.json").write_text(
            json.dumps({"ok": bool(res.get("ok")), "repo_id": args.hf_repo_id, "dataset_url": res.get("dataset_url"), "manifest": m}, indent=2),
            encoding="utf-8",
        )
        print(f"[cb:{args.provider}] HF TRAIN UPLOAD: ok={res.get('ok')} url={res.get('dataset_url')}", flush=True)


if __name__ == "__main__":
    main()
