"""DCA-Bench (221 real dataset-quality problems, 8 platforms) — strictly EVAL-ONLY driver.

Supports BOTH free-tier providers:
  - `--provider prime` (PrimeIntellect/INTELLECT-4-free, non-ZDR gate ON, $0.00)
  - `--provider inky`  (Tinker `inky_with_goose_r8` / `dataogre_v3` / `frozen_inky`, $0.00)

NEVER trains on DCA-Bench tasks. Grades 4 independent metrics from `task_meta.json`:
  - `primary_category_exact` (e.g., data-problem, document-problem, infrastructure-problem, ethical-legal-risk)
  - `tag_prefix_exact`       (exact top-level tag match against ground-truth `tags`)
  - `evidence_file_hit`      (fraction of ground-truth `involved` filenames cited)
  - `json_format_valid`      (diagnostic only, weight 0.0)
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import pathlib
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
DISTILLFALL = HERE.parent
if str(DISTILLFALL) not in sys.path:
    sys.path.insert(0, str(DISTILLFALL))

from prime_agent.client import PrimeInferenceClient, SafetyBlockedError, scrub_and_screen_messages  # noqa: E402

DCA_META_URL = "https://raw.githubusercontent.com/TRAIS-Lab/dca-bench/main/benchmark/task_meta.json"

SYSTEM_PROMPT = (
    "You are an expert dataset-quality auditor evaluating a real open-source dataset artifact. "
    "Inspect the platform metadata and involved file snippets, and identify the primary dataset defect. "
    "Choose `predicted_tag` from DCA-Bench's exact 18-tag vocabulary ONLY: "
    "data-problem/wrong-value, data-problem/hidden-corruption, document-problem/insufficient-info, "
    "cross-file-discrepancy, data-problem/apparent-corruption, document-problem/wrong-info, "
    "internal-discrepancy, typo, infrastructure-problem/script-code, data-problem/missing-value, "
    "wrong-format, ethical-legal-risk, data-problem, inappropriate-file, "
    "infrastructure-problem/data-access, document-problem, data-problem/data-leakage, data-problem/wrong-format. "
    "Return ONE compact strict JSON object ONLY (no markdown fences, no prose):\n"
    '{"primary_category":"<data-problem|document-problem|infrastructure-problem|ethical-legal-risk|other>",'
    '"predicted_tag":"<exact tag from list above>",'
    '"cited_files":["<filename>",...],'
    '"diagnosis_summary":"<one concise sentence citing the exact issue>"}'
)

_CATEGORIES = ("data-problem", "document-problem", "infrastructure-problem", "ethical-legal-risk")


def _load_dca_tasks(cache_path: pathlib.Path) -> list[dict[str, Any]]:
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(DCA_META_URL, headers={"User-Agent": "Mozilla/5.0"})
        txt = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
        cache_path.write_text(txt, encoding="utf-8")
        raw = json.loads(txt)
    return list(raw.get("tasks") or [])


def _parse_involved(raw_inv: Any) -> list[dict[str, str]]:
    if isinstance(raw_inv, list):
        return [x for x in raw_inv if isinstance(x, dict)]
    if isinstance(raw_inv, str) and raw_inv.strip():
        try:
            val = ast.literal_eval(raw_inv)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
        except Exception:
            pass
    return []


def _parse_json(text: str) -> dict[str, Any] | None:
    s = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1)
    try:
        o = json.loads(s)
        return o if isinstance(o, dict) else None
    except Exception:
        dec = json.JSONDecoder()
        best = None
        for i, ch in enumerate(s):
            if ch == "{":
                try:
                    c, _ = dec.raw_decode(s[i:])
                    if isinstance(c, dict):
                        best = c
                except Exception:
                    continue
        return best


def _build_prompt(task: dict[str, Any], *, max_ctx_chars: int = 3600) -> tuple[str, list[str]]:
    involved = _parse_involved(task.get("involved"))
    fnames = [str(x.get("name", "")).strip() for x in involved if x.get("name")]
    snippets = []
    budget = max_ctx_chars
    for item in involved[:6]:
        nm = str(item.get("name", "unknown"))
        ctx = str(item.get("context", "") or "").strip()
        take = min(len(ctx), max(200, budget // max(1, min(len(involved), 6))))
        snippets.append(f"### File: `{nm}`\n{ctx[:take]}")
        budget -= take
        if budget <= 0:
            break
    # Note: NEVER pass `title`, `tags`, `content`, or `hints` (those are the ground-truth issue!).
    body = (
        f"Platform: {task.get('platform', 'unknown')}\n"
        f"Task type: {task.get('type', [])}\n"
        f"Dataset license: {task.get('dataset_license', 'Not Specified')} | "
        f"Platform license: {task.get('plarform_license', 'Not Specified')}\n"
        f"Total files: {task.get('file_number', len(fnames))}\n"
        f"Involved file excerpts:\n\n" + ("\n\n".join(snippets) if snippets else "(no excerpt)")
    )
    return body, fnames


def _norm_cat(tag: str) -> str:
    t = str(tag or "").strip().lower()
    if "/" in t:
        t = t.split("/", 1)[0]
    if "ethical" in t or "legal" in t or "license" in t or "privacy" in t:
        return "ethical-legal-risk"
    if "doc" in t:
        return "document-problem"
    if "infra" in t or "code" in t or "format" in t:
        return "infrastructure-problem"
    if "data" in t:
        return "data-problem"
    return t or "other"


def _score_one(task: dict[str, Any], fnames: list[str], completion: str) -> dict[str, Any]:
    gold_tags = [str(t).strip().lower() for t in (task.get("tags") or [])]
    gold_cats = {_norm_cat(t) for t in gold_tags} or {"other"}
    obj = _parse_json(completion)
    if obj is None:
        return {
            "json_valid": False,
            "primary_category_exact": False,
            "tag_exact": False,
            "evidence_file_hit": 0.0,
            "gold_cats": sorted(gold_cats),
        }
    pred_cat = _norm_cat(obj.get("primary_category") or obj.get("predicted_tag") or "")
    pred_tag = str(obj.get("predicted_tag") or "").strip().lower()
    cited = {str(x).strip().lower() for x in (obj.get("cited_files") or [])}
    gold_files = {f.lower() for f in fnames}
    ev_hit = 1.0 if not gold_files else round(len(cited & gold_files) / len(gold_files), 4)
    return {
        "json_valid": True,
        "primary_category_exact": pred_cat in gold_cats,
        "tag_exact": pred_tag in set(gold_tags),
        "evidence_file_hit": ev_hit,
        "pred_cat": pred_cat,
        "pred_tag": pred_tag,
        "gold_cats": sorted(gold_cats),
        "gold_tags": gold_tags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["prime", "inky"], default="prime")
    ap.add_argument("--inky-arm", default="inky_with_goose_r8")
    ap.add_argument("--reasoning-effort", type=float, default=None, help="Explicit Tinker Inkling reasoning_effort (e.g. 0.0 or 0.2)")
    ap.add_argument("--out-tag", default="", help="Optional filename suffix (prevents overwriting across arms/efforts)")
    ap.add_argument("--limit", type=int, default=221)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out-dir", type=pathlib.Path, default=HERE / "dca_bench_eval_out")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = _load_dca_tasks(args.out_dir / "dca_task_meta.json")[: args.limit]
    print(f"[dca-bench] provider={args.provider} arm={args.inky_arm if args.provider=='inky' else 'prime'} effort={args.reasoning_effort} n={len(tasks)} conc={args.concurrency}", flush=True)
    post_bill_fn = None
    bill_pre = None

    if args.provider == "prime":
        client = PrimeInferenceClient(
            cache_db=args.out_dir / "dca_prime_cache.sqlite",
            max_concurrency=args.concurrency,
            max_retries=10,
            allow_paid=False,
        )
        model_label = client.model_id

        def _call(msgs: list[dict[str, str]]) -> tuple[str, str]:
            r = client.chat(msgs, max_tokens=args.max_tokens, temperature=0.0, reasoning_effort="low")
            ch = (r.get("choices") or [{}])[0]
            return str((ch.get("message") or {}).get("content") or ""), str(ch.get("finish_reason") or "")
    else:
        import tinker
        from tinker import types as t_types
        from transformers import AutoTokenizer
        from goose_eval import FREE_MODEL
        from goose_eval.goose03_cache_queue import GOOSE03_ARMS, CachedTinkerInferenceQueue
        from goose_eval.tinker_openai_proxy import normalize_openai_messages_for_inkling, parse_inkling_output, verify_pinned_inkling_tokenizer
        from gym.stage2_inky_tinker import ThrottleTracker, _load_tinker_key, _snapshot_billing
        from prime_agent.inky_extract import DEFAULT_INKY_KEY, DEFAULT_INKY_TOK, verify_zero_cost

        verify_pinned_inkling_tokenizer(DEFAULT_INKY_TOK)
        inky_tok = AutoTokenizer.from_pretrained(str(DEFAULT_INKY_TOK))
        stop_ids = [int(inky_tok.eos_token_id)] if inky_tok.eos_token_id is not None else []
        _load_tinker_key(DEFAULT_INKY_KEY)
        tracker = ThrottleTracker()
        bill_pre = _snapshot_billing(tinker, tracker)
        verify_zero_cost(bill_pre)
        sc = tinker.ServiceClient()
        arm_uri = GOOSE03_ARMS[args.inky_arm]["uri"]
        scli_fut = sc.create_sampling_client(base_model=FREE_MODEL) if args.inky_arm == "frozen_inky" else sc.create_sampling_client(model_path=arm_uri)
        scli = scli_fut.result(timeout=180) if hasattr(scli_fut, "result") else scli_fut
        q = CachedTinkerInferenceQueue(cache_db=args.out_dir / "dca_inky_cache.sqlite", max_in_flight=args.concurrency)
        sfn = q.make_sample_fn(arm_name=args.inky_arm, model_uri=arm_uri, sampling_client=scli, types_mod=t_types)
        model_label = f"tinker:{args.inky_arm}"
        client = None
        post_bill_fn = lambda: _snapshot_billing(tinker, tracker)  # noqa: E731

        def _call(msgs: list[dict[str, str]]) -> tuple[str, str]:
            clean = scrub_and_screen_messages(msgs, strict_block=True)
            norm = normalize_openai_messages_for_inkling(clean)
            tpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if args.reasoning_effort is not None:
                tpl_kwargs["reasoning_effort"] = float(args.reasoning_effort)
            pstr = inky_tok.apply_chat_template(norm, **tpl_kwargs)
            pids = inky_tok.encode(pstr, add_special_tokens=False)
            oids, sr = sfn(pids, args.max_tokens, 0.0, stop_ids)
            parsed = parse_inkling_output(inky_tok.decode(oids, skip_special_tokens=False), set(), mode="native")
            return str(parsed.get("visible_text") or "").strip(), str(sr)

    def _run_one(task: dict[str, Any]) -> dict[str, Any]:
        body, fnames = _build_prompt(task)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": body}]
        try:
            comp, fin = _call(msgs)
            sc = _score_one(task, fnames, comp)
            return {
                "id": task["id"],
                "platform": task.get("platform"),
                "status": "ok",
                "finish_reason": fin,
                "score": sc,
                "completion": comp[:320],
            }
        except SafetyBlockedError as exc:
            return {"id": task["id"], "platform": task.get("platform"), "status": "safety_blocked", "error": str(exc)}
        except Exception as exc:
            return {"id": task["id"], "platform": task.get("platform"), "status": "error", "error": str(exc)[:180]}

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        results = list(ex.map(_run_one, tasks))

    ok = [r for r in results if r["status"] == "ok"]
    by_plat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ok:
        by_plat[str(r["platform"])].append(r)

    summary = {
        "id": f"DCA-BENCH-{args.provider.upper()}-EVAL",
        "model_id": model_label,
        "reasoning_effort": args.reasoning_effort,
        "n_total": len(tasks),
        "n_scored": len(ok),
        "n_safety_blocked": sum(1 for r in results if r["status"] == "safety_blocked"),
        "n_errors": sum(1 for r in results if r["status"] == "error"),
        "n_truncated_length": sum(1 for r in ok if r.get("finish_reason") == "length"),
        "json_valid": f"{sum(r['score']['json_valid'] for r in ok)}/{len(ok)}",
        "primary_category_exact": f"{sum(r['score']['primary_category_exact'] for r in ok)}/{len(ok)} ({sum(r['score']['primary_category_exact'] for r in ok)/max(1,len(ok)):.4f})",
        "tag_exact": f"{sum(r['score']['tag_exact'] for r in ok)}/{len(ok)} ({sum(r['score']['tag_exact'] for r in ok)/max(1,len(ok)):.4f})",
        "mean_evidence_file_hit": round(sum(r["score"]["evidence_file_hit"] for r in ok) / max(1, len(ok)), 4),
        "by_platform": {
            p: {
                "n": len(rs),
                "cat_exact": f"{sum(x['score']['primary_category_exact'] for x in rs)}/{len(rs)}",
                "tag_exact": f"{sum(x['score']['tag_exact'] for x in rs)}/{len(rs)}",
                "ev_hit": round(sum(x["score"]["evidence_file_hit"] for x in rs) / len(rs), 4),
            }
            for p, rs in sorted(by_plat.items())
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    if post_bill_fn is not None:
        bill_post = post_bill_fn()
        verify_zero_cost(bill_post)
        summary["billing_pre"] = bill_pre
        summary["billing_post"] = bill_post
        summary["queue_stats"] = q.summary()
        q.close()
    if client is not None:
        summary["client_stats"] = client.stats()
        client.close()
    if not ok:
        raise RuntimeError(f"Fail-closed: 0 scored responses for {model_label} (errors={summary['n_errors']})")
    tag_suffix = f"_{args.out_tag}" if args.out_tag else ""
    out_fp = args.out_dir / f"dca_bench_{args.provider}{tag_suffix}.json"
    out_fp.write_text(json.dumps({"summary": summary, "rows": results}, indent=2), encoding="utf-8")
    print("\n=== DCA-BENCH EVAL RESULT ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
