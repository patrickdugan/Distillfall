"""Round 3 External Data-Curation Annotation Pipeline (Dot's 5-benchmark recommendation).

Generates FRESH, DISJOINT annotation reasoning trajectories from real external source pools
WITHOUT training on DCA-Bench or any external test/eval split:
  1. `prefclean_helpsteer2_clean`    — `nvidia/HelpSteer2/train.jsonl.gz` (5-dim rubric + agreement vs human)
  2. `prefclean_helpsteer2_disagree` — `nvidia/HelpSteer2/disagreements/disagreements.jsonl.gz` (noise/ambiguity audit)
  3. `prefclean_ultrafeedback`       — `openbmb/UltraFeedback/false_qa.jsonl` (hash%10==0 sealed as eval!)
  4. `dataprep_utility`              — `lhpku20010120/Data-Prep-Bench/raw/md_Text.tar.gz` (NEVER `eval/*.jsonl`!)
  5. `annotate_select`               — AnnotateBench-style budgeted batch label selection (pick k=2 of 6)
  6. `pattern_rl_verifiers`          — fixed research-taste & bad-control audit lane (84b2fb7)

Supports BOTH free-tier providers (`$0.00` enforced, fail-closed billing/402 guard, non-ZDR gate ON):
  - `--provider inky`  (Tinker `inky_with_goose_r8` / `dataogre_v3` / `frozen_inky`)
  - `--provider prime` (PrimeIntellect/INTELLECT-4-free)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import tarfile
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from gdk_app.hf_sync import upload_snapshot_to_hf

from . import DEFAULT_KEY_PATH, DEFAULT_MAX_CONCURRENCY, FREE_INTELLECT4_MODEL
from .client import PrimeInferenceClient, QuotaExhaustedError, SafetyBlockedError, scrub_and_screen_messages
from .extract import ShardWriter, _utc_now
from .round2 import make_research_verifier_task

R3_SCHEMA = "distillfall.external_curation_r3.v1"


def _load_helpsteer2(fn: str, limit: int = 8000) -> list[dict[str, Any]]:
    p = hf_hub_download("nvidia/HelpSteer2", fn, repo_type="dataset")
    out: list[dict[str, Any]] = []
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("prompt") and r.get("response"):
                out.append(r)
                if len(out) >= limit:
                    break
    return out


def _load_ultrafeedback_train(fn: str = "false_qa.jsonl", limit: int = 6000) -> list[dict[str, Any]]:
    p = hf_hub_download("openbmb/UltraFeedback", fn, repo_type="dataset")
    out: list[dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            inst = str(r.get("instruction") or "")
            if not inst:
                continue
            # Strictly seal 10% deterministic eval split (`hash % 10 == 0`)
            if int(hashlib.sha256(inst.encode("utf-8")).hexdigest()[:8], 16) % 10 == 0:
                continue
            comps = r.get("completions") or []
            if len(comps) >= 2:
                out.append(r)
                if len(out) >= limit:
                    break
    return out


def _load_dataprep_raw_docs(limit: int = 4000, chunk_chars: int = 2000, max_chunks_per_doc: int = 40) -> list[dict[str, str]]:
    """Load chunked raw markdown source docs from `raw/md_Text.tar.gz` (NEVER touches `eval/*.jsonl`)."""
    p = hf_hub_download("lhpku20010120/Data-Prep-Bench", "raw/md_Text.tar.gz", repo_type="dataset")
    docs: list[dict[str, str]] = []
    with tarfile.open(p, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith(".md"):
                continue
            fh = tf.extractfile(m)
            if fh is None:
                continue
            txt = fh.read().decode("utf-8", errors="replace").strip()
            if len(txt) < 200:
                continue
            stem = Path(m.name).stem[:48]
            for ci in range(0, min(len(txt), chunk_chars * max_chunks_per_doc), chunk_chars):
                seg = txt[ci : ci + chunk_chars].strip()
                if len(seg) < 200:
                    continue
                docs.append({"doc_id": f"{stem}_c{ci // chunk_chars:02d}", "text": seg})
                if len(docs) >= limit:
                    return docs
    return docs


def make_hs2_clean_task(seed: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    r = rows[seed % len(rows)]
    prompt_txt = str(r.get("prompt"))[:1400]
    resp_txt = str(r.get("response"))[:1800]
    gold = {
        "helpfulness": r.get("helpfulness"),
        "correctness": r.get("correctness"),
        "coherence": r.get("coherence"),
        "complexity": r.get("complexity"),
        "verbosity": r.get("verbosity"),
    }
    return {
        "root_id": f"r3_hs2c:{seed}",
        "lane": "prefclean_helpsteer2_clean",
        "family": "helpsteer2_5dim_audit",
        "gold_scores": gold,
        "system": (
            "You are a PrefCleanBench preference-data quality auditor. Score the assistant response "
            "on 0-4 integer scales (`helpfulness`, `correctness`, `coherence`, `complexity`, `verbosity`), "
            "flag any verbosity/hallucination defect, and give a cleaning action (`keep`|`repair`|`drop`). "
            "Return ONE compact strict JSON object:\n"
            '{"scores":{"helpfulness":0,"correctness":0,"coherence":0,"complexity":0,"verbosity":0},'
            '"action":"keep|repair|drop","defect":"none|hallucination|verbosity_hack|off_topic|incomplete",'
            '"rationale":"<=25 words grounded in the response"}'
        ),
        "prompt": f"User Prompt:\n{prompt_txt}\n\nAssistant Response:\n{resp_txt}",
    }


def make_hs2_disagree_task(seed: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    r = rows[seed % len(rows)]
    p_obj = r.get("prompt")
    r_obj = r.get("response")
    p_txt = (p_obj if isinstance(p_obj, str) else json.dumps(p_obj, ensure_ascii=False))[:1400]
    r_txt = (r_obj if isinstance(r_obj, str) else json.dumps(r_obj, ensure_ascii=False))[:1800]
    return {
        "root_id": f"r3_hs2d:{seed}",
        "lane": "prefclean_helpsteer2_disagree",
        "family": "helpsteer2_disagreement_audit",
        "system": (
            "You are a PrefCleanBench annotator-disagreement auditor. This item comes from a real human "
            "disagreement pool. Analyze why two annotators could assign conflicting ratings, identify "
            "the dominant risk (ambiguity, style/length bias, hidden factual error, missing constraint), "
            "and recommend whether to `drop_ambiguous`, `reannotate_with_rubric`, or `keep_consensus`. "
            "Return ONE compact strict JSON object:\n"
            '{"verdict":"drop_ambiguous|reannotate_with_rubric|keep_consensus",'
            '"disagreement_cause":"<short cause>","risk_dimension":"helpfulness|correctness|coherence|complexity|verbosity",'
            '"rubric_clarification":"<one actionable rule for annotators>"}'
        ),
        "prompt": f"User Prompt:\n{p_txt}\n\nCandidate Response:\n{r_txt}",
    }


def make_ultrafeedback_task(seed: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    rng = random.Random(seed)
    r = rows[seed % len(rows)]
    comps = list(r.get("completions") or [])
    a, b = rng.sample(comps, 2)
    flip = (seed % 2 == 1)
    if flip:
        a, b = b, a
    return {
        "root_id": f"r3_uf:{seed}",
        "lane": "prefclean_ultrafeedback",
        "family": "ultrafeedback_falseqa_prefclean",
        "system": (
            "You are a PrefCleanBench pairwise preference auditor testing false-premise & sycophancy "
            "resistance. Compare Candidate A and Candidate B objectively — do NOT reward longer prose. "
            "Return ONE compact strict JSON object:\n"
            '{"winner":"A|B|tie|drop_both_bad","noise_flag":"none|length_bias|sycophancy|false_premise_accepted|hallucination",'
            '"rationale":"<=30 words citing which candidate avoided the trap"}'
        ),
        "prompt": (
            f"Instruction:\n{str(r.get('instruction',''))[:1000]}\n\n"
            f"Candidate A:\n{str(a.get('response',''))[:1200]}\n\n"
            f"Candidate B:\n{str(b.get('response',''))[:1200]}"
        ),
    }


def make_dataprep_task(seed: int, docs: list[dict[str, str]]) -> dict[str, Any]:
    d = docs[seed % len(docs)]
    return {
        "root_id": f"r3_dp:{d['doc_id']}_{seed}",
        "lane": "dataprep_utility",
        "family": "dataprep_raw_md_curation",
        "system": (
            "You are a DataPrep-Bench / MyLittlePreTrain training-data curator. Judge whether this raw "
            "source excerpt can yield a high-utility SFT or pretraining example, predict downstream utility "
            "(1-5), pick a defect code if low quality, and when usable emit ONE grounded Q/A distillation pair. "
            "Return ONE compact strict JSON object:\n"
            '{"decision":"curate_keep|curate_repair|curate_drop","utility_1_5":1,'
            '"defect":"none|boilerplate|truncated|low_signal|off_domain|contradiction",'
            '"qa":{"question":"<concise>","answer":"<concise grounded>"} (or null)}'
        ),
        "prompt": f"Source doc `{d['doc_id']}`:\n{d['text']}",
    }


def make_annotate_select_task(seed: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    rng = random.Random(seed)
    pool = rng.sample(rows, min(6, len(rows)))
    rendered = []
    for idx, r in enumerate(pool):
        pt = str(r.get("prompt", "")).replace("\n", " ")[:180]
        rt = str(r.get("response", "")).replace("\n", " ")[:180]
        rendered.append(f"[{idx}] Prompt: {pt} | Resp: {rt}")
    return {
        "root_id": f"r3_ann:{seed}",
        "lane": "annotate_select",
        "family": "annotatebench_budget_k2",
        "system": (
            "You are an AnnotateBench budgeted active-labeling selector. You can buy human labels for "
            "ONLY k=2 items out of the 6 candidates below. Choose the 2 indices that maximize downstream "
            "generalization gain (uncertainty, edge-case coverage, avoiding redundant near-duplicates). "
            "Return ONE compact strict JSON object:\n"
            '{"selected_indices":[0,1],"skipped_redundant":[2],"rationale":"<=30 words"}'
        ),
        "prompt": "Unlabeled batch (budget k=2):\n" + "\n".join(rendered),
    }


def _r3_job_stream(
    done_ids: set[str],
    seed_offset: int,
    hs2_clean: list[dict[str, Any]],
    hs2_dis: list[dict[str, Any]],
    uf_rows: list[dict[str, Any]],
    dp_docs: list[dict[str, str]],
):
    lanes = ["hs2c", "hs2d", "uf", "dp", "ann", "rt"]
    tick = 0
    s = seed_offset
    while True:
        k = lanes[tick % len(lanes)]
        tick += 1
        s += 1
        if k == "hs2c":
            it = make_hs2_clean_task(s, hs2_clean)
        elif k == "hs2d":
            it = make_hs2_disagree_task(s, hs2_dis)
        elif k == "uf":
            it = make_ultrafeedback_task(s, uf_rows)
        elif k == "dp":
            it = make_dataprep_task(s, dp_docs)
        elif k == "ann":
            it = make_annotate_select_task(s, hs2_clean)
        else:
            it = make_research_verifier_task(s)
        if it["root_id"] not in done_ids:
            yield it


def _parse_json(text: str) -> dict[str, Any] | None:
    try:
        o = json.loads((text or "").strip())
        return o if isinstance(o, dict) else None
    except Exception:
        return None


def _score_hs2_mae(content: str, gold: dict[str, Any]) -> dict[str, Any]:
    o = _parse_json(content)
    if not o or not isinstance(o.get("scores"), dict):
        return {"parsed": False, "mae": None}
    diffs = []
    for k, gv in gold.items():
        if gv is None:
            continue
        try:
            diffs.append(abs(float(o["scores"][k]) - float(gv)))
        except Exception:
            continue
    return {"parsed": True, "mae": round(sum(diffs) / len(diffs), 3) if diffs else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["inky", "prime"], default="inky")
    ap.add_argument("--inky-arm", default="inky_with_goose_r8")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--target-tokens", type=int, default=100_000_000)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-jobs", type=int, default=0)
    ap.add_argument("--seed-offset", type=int, default=1_500_000)
    ap.add_argument("--wait-for-progress", type=Path, default=None)
    ap.add_argument("--hf-repo-id", default="")
    ap.add_argument("--hf-sync-every-tokens", type=int, default=10_000_000)
    args = ap.parse_args()

    if args.wait_for_progress is not None:
        print(f"[r3:{args.provider}] waiting for {args.wait_for_progress} to exit 'running'...", flush=True)
        while args.wait_for_progress.exists():
            try:
                s = json.loads(args.wait_for_progress.read_text(encoding="utf-8")).get("status")
                if s != "running":
                    print(f"[r3:{args.provider}] upstream status={s}; starting Round 3!", flush=True)
                    break
            except Exception:
                pass
            time.sleep(60)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / "progress.json"

    print("[r3] loading external train-only curation pools...", flush=True)
    hs2_clean = _load_helpsteer2("train.jsonl.gz", limit=8000)
    hs2_dis = _load_helpsteer2("disagreements/disagreements.jsonl.gz", limit=6000)
    uf_rows = _load_ultrafeedback_train("false_qa.jsonl", limit=6000)
    dp_docs = _load_dataprep_raw_docs(limit=4000)
    print(f"[r3] pools: hs2_clean={len(hs2_clean)} hs2_dis={len(hs2_dis)} uf_train={len(uf_rows)} dp_raw_md={len(dp_docs)}", flush=True)

    writer = ShardWriter(out_dir / "shards")
    stream = _r3_job_stream(writer.done_ids, args.seed_offset, hs2_clean, hs2_dis, uf_rows, dp_docs)

    if args.provider == "prime":
        cli = PrimeInferenceClient(
            model_id=FREE_INTELLECT4_MODEL, key_path=Path(DEFAULT_KEY_PATH),
            cache_db=out_dir / "prime_r3_cache.sqlite",
            max_concurrency=min(args.concurrency, DEFAULT_MAX_CONCURRENCY),
            allow_paid=False,
        )
        model_label = cli.model_id

        def _invoke(item: dict[str, Any]) -> dict[str, Any]:
            resp = cli.chat(
                [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}],
                max_tokens=args.max_tokens, temperature=0.5, reasoning_effort="low",
            )
            u = resp.get("usage") or {}
            ch = (resp.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
            rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            return {
                "content": str(msg.get("content") or "").strip(),
                "reasoning": str(msg.get("reasoning") or "").strip(),
                "finish_reason": str(ch.get("finish_reason") or ""),
                "pt": pt, "ct": ct, "rt": rt,
            }
        close_fn = cli.close
        billing_check = None
    else:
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
        q = CachedTinkerInferenceQueue(cache_db=out_dir / "inky_r3_cache.sqlite", max_in_flight=args.concurrency)
        sfn = q.make_sample_fn(arm_name=args.inky_arm, model_uri=arm_uri, sampling_client=scli, types_mod=t_types)
        model_label = f"tinker:{args.inky_arm}"

        def _invoke(item: dict[str, Any]) -> dict[str, Any]:
            clean = scrub_and_screen_messages(
                [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}],
                strict_block=True,
            )
            norm = normalize_openai_messages_for_inkling(clean)
            pstr = inky_tok.apply_chat_template(norm, tokenize=False, add_generation_prompt=True)
            pids = inky_tok.encode(pstr, add_special_tokens=False)
            oids, sr = sfn(pids, args.max_tokens, 0.5, stop_ids)
            parsed = parse_inkling_output(inky_tok.decode(oids, skip_special_tokens=False), set(), mode="native")
            th = str(parsed.get("thinking_text") or "").strip()
            return {
                "content": str(parsed.get("visible_text") or "").strip(),
                "reasoning": th,
                "finish_reason": str(sr),
                "pt": len(pids), "ct": len(oids),
                "rt": len(inky_tok.encode(th, add_special_tokens=False)) if th else 0,
            }
        close_fn = lambda: None
        billing_check = lambda: verify_zero_cost(_snapshot_billing(tinker, tracker))

    t0 = time.time()
    submitted = completed = blocked = errors = 0
    last_hf_tok = 0
    stop_reason = ""

    def _exec(item: dict[str, Any]) -> dict[str, Any]:
        out = _invoke(item)
        rec: dict[str, Any] = {
            "schema": R3_SCHEMA,
            "root_id": item["root_id"],
            "lane": item["lane"],
            "family": item.get("family", ""),
            "model_id": model_label,
            "created_utc": _utc_now(),
            "prompt": item["prompt"],
            "system": item["system"],
            "reasoning": out["reasoning"],
            "content": out["content"],
            "finish_reason": out["finish_reason"],
            "prompt_tokens": out["pt"],
            "completion_tokens": out["ct"],
            "reasoning_tokens": out["rt"],
            "total_tokens": out["pt"] + out["ct"],
        }
        if item["lane"] == "prefclean_helpsteer2_clean":
            rec["hs2_human_check"] = _score_hs2_mae(out["content"], item["gold_scores"])
        return rec

    def _dump(status: str) -> dict[str, Any]:
        wsum = writer.summary()
        dt = max(0.1, time.time() - t0)
        tot = wsum["total_tokens"]
        tps = tot / dt
        rem = max(0, args.target_tokens - tot)
        payload = {
            "schema": R3_SCHEMA,
            "status": status,
            "updated_utc": _utc_now(),
            "provider": args.provider,
            "model_id": model_label,
            "target_tokens": args.target_tokens,
            "progress_pct": round(100.0 * tot / max(1, args.target_tokens), 4),
            "eta_hours_at_live_tps": round(rem / max(1.0, tps) / 3600.0, 2) if tps > 0 else None,
            "session_completed": completed,
            "session_blocked_safety": blocked,
            "session_errors": errors,
            "session_elapsed_s": round(dt, 1),
            "live_total_tok_per_s": round(tps, 2),
            "corpus": wsum,
        }
        prog_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            in_flight: dict[Any, dict[str, Any]] = {}
            while True:
                if writer.summary()["total_tokens"] >= args.target_tokens:
                    stop_reason = "target_tokens_reached"
                    break
                if args.max_jobs > 0 and submitted >= args.max_jobs and not in_flight:
                    stop_reason = "max_jobs_reached"
                    break
                while len(in_flight) < args.concurrency and (args.max_jobs == 0 or submitted < args.max_jobs):
                    it = next(stream)
                    in_flight[ex.submit(_exec, it)] = it
                    submitted += 1
                if not in_flight:
                    break
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED, timeout=30)
                for fut in done:
                    it = in_flight.pop(fut)
                    try:
                        writer.write(fut.result())
                        completed += 1
                    except SafetyBlockedError:
                        blocked += 1
                    except QuotaExhaustedError:
                        stop_reason = "quota_or_billing_guard"
                    except Exception as exc:
                        errors += 1
                        print(f"[r3] WARN {it['root_id']}: {str(exc)[:160]}", flush=True)
                if completed > 0 and (completed % 20 == 0 or (args.max_jobs > 0 and completed == args.max_jobs)):
                    p = _dump("running")
                    print(
                        f"[r3:{args.provider}] rows={p['corpus']['total_rows']} tot={p['corpus']['total_tokens']:,} "
                        f"tps={p['live_total_tok_per_s']:.1f} eta_h={p['eta_hours_at_live_tps']} blk={blocked} err={errors}",
                        flush=True,
                    )
                    if billing_check is not None and completed % 200 == 0:
                        billing_check()
                    if args.hf_repo_id and (p["corpus"]["total_tokens"] - last_hf_tok) >= args.hf_sync_every_tokens:
                        try:
                            upload_snapshot_to_hf(
                                out_dir / "shards", out_dir / "hf_snap",
                                repo_id=args.hf_repo_id, private=True, dry_run=False,
                            )
                            last_hf_tok = p["corpus"]["total_tokens"]
                            print(f"[r3:{args.provider}] synced HF {args.hf_repo_id} @ {last_hf_tok:,} tok", flush=True)
                        except Exception as exc:
                            print(f"[r3:{args.provider}] HF sync warn: {str(exc)[:160]}", flush=True)
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    finally:
        snap = _dump(stop_reason or "stopped")
        writer.close()
        close_fn()
        print(json.dumps(snap, indent=2), flush=True)


if __name__ == "__main__":
    main()
