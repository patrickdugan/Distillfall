"""Round 4 (`prime_agent/round4_prime_envs.py`): Per-env budgeted 20M trace-token extraction
(10M InkyMini + 10M INTELLECT-4-free per env) across 6 high-signal pure-Python envs:

  1. `deshuffle_papers`     — `PrimeIntellect/deshuffle-papers-v1-corpus` (exact grouping_f1 * norm_kendall_tau)
  2. `hotpotqa_multihop`    — `hotpotqa/hotpot_qa` distractor/train (45k rows; validation/test strictly sealed!)
  3. `skyrl_sql`            — `NovaSky-AI/SkyRL-SQL-653-data-newfmt` train (653 rows; validation sealed!)
  4. `wiki_race`            — `ljt019/wiki-race-2400` train (2k rows; test strictly sealed!)
  5. `uncertainty_bench`    — `ErikYip/LLM-Uncertainty-Bench` mmlu_10k (exact answer + Brier calibration!)
  6. `pattern_rl_verifiers` — research-taste & bad-control audits at `max_tokens=4096` (fixes 2048 clip!)

Strictly `$0.00` free tier on both providers (billing/402 fail-closed, non-ZDR screening ON).
Enforces exact `--tokens-per-env` per provider so every env lands cleanly at target budget!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import combinations
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from gdk_app.hf_sync import upload_snapshot_to_hf

from . import DEFAULT_KEY_PATH, DEFAULT_MAX_CONCURRENCY, FREE_INTELLECT4_MODEL
from .client import PrimeInferenceClient, QuotaExhaustedError, SafetyBlockedError, scrub_and_screen_messages
from .extract import ShardWriter, _utc_now
from .round2 import make_research_verifier_task

R4_SCHEMA = "distillfall.prime_envs_r4.v1"
ALL_ENVS = (
    "deshuffle_papers",
    "hotpotqa_multihop",
    "skyrl_sql",
    "wiki_race",
    "uncertainty_bench",
    "pattern_rl_verifiers",
)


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


def _score_deshuffle(pred_groups: Any, true_groups: list[list[str]]) -> dict[str, float]:
    """Compute B-cubed grouping F1 and macro normalized Kendall tau."""
    if not isinstance(pred_groups, list) or not pred_groups:
        return {"parsed": 0.0, "grouping_f1": 0.0, "norm_kendall_tau": 0.0, "reward": 0.0}
    true_of = {bid: gi for gi, grp in enumerate(true_groups) for bid in grp}
    pred_of: dict[str, int] = {}
    pred_pos: dict[str, tuple[int, int]] = {}
    for gi, grp in enumerate(pred_groups):
        if not isinstance(grp, list):
            continue
        for pi, bid in enumerate(grp):
            bs = str(bid).strip()
            if bs in true_of and bs not in pred_of:
                pred_of[bs] = gi
                pred_pos[bs] = (gi, pi)
    items = list(true_of.keys())
    if not items:
        return {"parsed": 1.0, "grouping_f1": 0.0, "norm_kendall_tau": 0.0, "reward": 0.0}
    prec_sum = rec_sum = 0.0
    for x in items:
        if x not in pred_of:
            continue
        pg = pred_of[x]
        tg = true_of[x]
        in_pred = [y for y in items if pred_of.get(y) == pg]
        in_true = [y for y in items if true_of[y] == tg]
        both = sum(1 for y in in_pred if true_of[y] == tg)
        prec_sum += both / max(1, len(in_pred))
        rec_sum += both / max(1, len(in_true))
    p = prec_sum / len(items)
    r = rec_sum / len(items)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    taus = []
    for grp in true_groups:
        conc = tot = 0
        for i, j in combinations(range(len(grp)), 2):
            a, b = grp[i], grp[j]
            if a in pred_pos and b in pred_pos and pred_pos[a][0] == pred_pos[b][0]:
                tot += 1
                if pred_pos[a][1] < pred_pos[b][1]:
                    conc += 1
        taus.append(conc / tot if tot > 0 else 0.0)
    tau = sum(taus) / max(1, len(taus))
    return {"parsed": 1.0, "grouping_f1": round(f1, 4), "norm_kendall_tau": round(tau, 4), "reward": round(f1 * tau, 4)}


def _norm_ans(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", (s or "").lower()).split())


def _token_f1(pred: str, gold: str) -> float:
    pt = _norm_ans(pred).split()
    gt = _norm_ans(gold).split()
    if not pt or not gt:
        return 1.0 if pt == gt else 0.0
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    pr = common / len(pt)
    rc = common / len(gt)
    return round(2 * pr * rc / (pr + rc), 4)


def _load_deshuffle_papers(limit: int = 800) -> list[dict[str, Any]]:
    p = hf_hub_download("PrimeIntellect/deshuffle-papers-v1-corpus", "corpus.jsonl", repo_type="dataset")
    papers = []
    with open(p, "r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            blks = [str(b.get("text") or "").strip() for b in (r.get("blocks") or []) if b.get("type") == "para" and len(str(b.get("text") or "")) >= 80]
            if len(blks) >= 6:
                papers.append({"paper_id": str(r.get("paper_id")), "blocks": blks[:12]})
                if len(papers) >= limit:
                    break
    return papers


def _load_hotpot_train(limit: int = 20_000) -> list[dict[str, Any]]:
    p = hf_hub_download("hotpotqa/hotpot_qa", "distractor/train-00000-of-00002.parquet", repo_type="dataset")
    pf = pq.ParquetFile(p)
    out = []
    for rg in range(pf.num_row_groups):
        for r in pf.read_row_group(rg).to_pylist():
            if r.get("question") and r.get("answer"):
                out.append(r)
                if len(out) >= limit:
                    return out
    return out


def _load_skyrl_sql_train() -> list[dict[str, Any]]:
    p = hf_hub_download("NovaSky-AI/SkyRL-SQL-653-data-newfmt", "train.parquet", repo_type="dataset")
    pf = pq.ParquetFile(p)
    return [r for rg in range(pf.num_row_groups) for r in pf.read_row_group(rg).to_pylist()]


def _load_wiki_race_train() -> list[dict[str, Any]]:
    p = hf_hub_download("ljt019/wiki-race-2400", "data/train-00000-of-00001.parquet", repo_type="dataset")
    pf = pq.ParquetFile(p)
    return [r for rg in range(pf.num_row_groups) for r in pf.read_row_group(rg).to_pylist()]


def _load_uncertainty_mmlu() -> list[dict[str, Any]]:
    p = hf_hub_download("ErikYip/LLM-Uncertainty-Bench", "mmlu_10k.json", repo_type="dataset")
    return list(json.loads(Path(p).read_text(encoding="utf-8")))


def make_deshuffle_task(seed: int, papers: list[dict[str, Any]]) -> dict[str, Any]:
    rng = random.Random(seed)
    p1, p2 = rng.sample(papers, 2)
    b1 = [x[:420] for x in p1["blocks"][:4]]
    b2 = [x[:420] for x in p2["blocks"][:4]]
    labeled = []
    true_g1, true_g2 = [], []
    all_raw = [(0, i, t) for i, t in enumerate(b1)] + [(1, i, t) for i, t in enumerate(b2)]
    rng.shuffle(all_raw)
    for k, (pg, _, txt) in enumerate(all_raw):
        bid = f"P{k}"
        labeled.append((bid, pg, all_raw[k][1], txt))
    # Build ordered ground truth using assigned IDs
    g1_pairs = sorted((ord_i, bid) for bid, pg, ord_i, _ in labeled if pg == 0)
    g2_pairs = sorted((ord_i, bid) for bid, pg, ord_i, _ in labeled if pg == 1)
    true_groups = [[b for _, b in g1_pairs], [b for _, b in g2_pairs]]
    prompt = "Shuffled paragraphs from 2 distinct research papers:\n\n" + "\n\n".join(
        f"[{bid}] {txt}" for bid, _, _, txt in labeled
    )
    return {
        "root_id": f"r4_desh:{p1['paper_id']}_{p2['paper_id']}_{seed}",
        "lane": "deshuffle_papers",
        "family": "deshuffle_2papers_8blocks",
        "true_groups": true_groups,
        "system": (
            "You are reconstructing two distinct research papers from 8 shuffled paragraphs (`P0`..`P7`). "
            "Group paragraphs belonging to the same paper AND order each group chronologically. "
            "Return ONE compact strict JSON object ONLY:\n"
            '{"groups":[["P0","P3","P5","P1"],["P2","P7","P4","P6"]],"rationale":"<=25 words"}'
        ),
        "prompt": prompt,
    }


def make_hotpot_task(seed: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    r = rows[seed % len(rows)]
    ctx = r.get("context") or {}
    titles = list(ctx.get("title") or [])
    sents = list(ctx.get("sentences") or [])
    # Bound context cleanly while preserving all supporting titles
    sup_titles = set((r.get("supporting_facts") or {}).get("title") or [])
    passages = []
    for t, ss in zip(titles, sents):
        txt = " ".join(ss)[:450]
        if t in sup_titles or len(passages) < 6:
            passages.append(f"[{t}] {txt}")
    random.Random(seed).shuffle(passages)
    return {
        "root_id": f"r4_hp:{r.get('id', seed)}_{seed}",
        "lane": "hotpotqa_multihop",
        "family": f"hotpot_{r.get('type','bridge')}_{r.get('level','med')}",
        "gold_answer": str(r["answer"]),
        "gold_titles": sorted(sup_titles),
        "system": (
            "Answer the multi-hop question strictly from the provided Wikipedia excerpts. "
            "Cite supporting passage titles exactly. Return ONE compact strict JSON object ONLY:\n"
            '{"answer":"<concise answer>","cited_titles":["<exact title>",...],"reasoning_step":"<=25 words"}'
        ),
        "prompt": "Excerpts:\n" + "\n".join(passages[:8]) + f"\n\nQuestion: {r['question']}",
    }


def make_skyrl_sql_task(seed: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    r = rows[seed % len(rows)]
    schema = str(r.get("schema") or "")[:2400]
    q = str(r.get("question") or "")[:800]
    ext = str(r.get("external_knowledge") or "")[:400]
    gold_sql = str(r.get("sql") or "")
    body = f"Database `{r.get('db_id','')}` schema:\n{schema}\n\n"
    if ext:
        body += f"Notes: {ext}\n\n"
    body += f"Question: {q}"
    return {
        "root_id": f"r4_sql:{r.get('db_id','')}_{seed}",
        "lane": "skyrl_sql",
        "family": f"skyrl_{r.get('data_source','sql')}",
        "gold_sql": gold_sql,
        "system": (
            "You are a SQL expert writing exact read-only SQLite queries against the given schema. "
            "Double-check JOIN keys, filters, NULL handling, and GROUP BY before returning. "
            "Return ONE compact strict JSON object ONLY:\n"
            '{"sql":"SELECT ...","tables_used":["t1",...],"check":"<=20 words"}'
        ),
        "prompt": body,
    }


def make_wiki_race_task(seed: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    r = rows[seed % len(rows)]
    info = r.get("info") or {}
    q = str(r.get("question") or "")[:1600]
    return {
        "root_id": f"r4_wr:{seed}",
        "lane": "wiki_race",
        "family": "wiki_race_routing",
        "target_article": str(info.get("target_article") or ""),
        "system": (
            "You are solving a bounded-step Wiki Race routing task. Choose the SINGLE best hyperlink "
            "from the current article to minimize hops toward the target article. "
            "Return ONE compact strict JSON object ONLY:\n"
            '{"next_link":"<article title>","strategy":"<brief hop rationale <=20 words>","estimated_hops_left":<int>}'
        ),
        "prompt": q,
    }


def make_uncertainty_task(seed: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    r = rows[seed % len(rows)]
    choices = r.get("choices") or {}
    ch_txt = "\n".join(f"{k}: {v}" for k, v in sorted(choices.items()))
    return {
        "root_id": f"r4_unc:{r.get('id', seed)}_{seed}",
        "lane": "uncertainty_bench",
        "family": f"unc_{str(r.get('subject','mmlu'))[:24]}",
        "gold_answer": str(r.get("answer") or "").strip().upper(),
        "system": (
            "Answer the multiple-choice question (you may pick the abstention choice if genuinely unsure) "
            "and report a CALIBRATED probability `confidence` in [0.0, 1.0]. "
            "Return ONE compact strict JSON object ONLY:\n"
            '{"choice":"<letter>","confidence":0.85,"brief_reason":"<=20 words"}'
        ),
        "prompt": f"Question: {r.get('question','')}\n\nChoices:\n{ch_txt}",
    }


def _score_record(item: dict[str, Any], content: str) -> dict[str, Any]:
    lane = item["lane"]
    o = _parse_json(content)
    if lane == "deshuffle_papers":
        return {"deshuffle_score": _score_deshuffle((o or {}).get("groups"), item["true_groups"])}
    if lane == "hotpotqa_multihop":
        ans = str((o or {}).get("answer") or "")
        cited = {str(x).strip().lower() for x in ((o or {}).get("cited_titles") or [])}
        gold_t = {t.lower() for t in item["gold_titles"]}
        return {
            "hotpot_score": {
                "parsed": o is not None,
                "em": _norm_ans(ans) == _norm_ans(item["gold_answer"]),
                "f1": _token_f1(ans, item["gold_answer"]),
                "title_recall": round(len(cited & gold_t) / max(1, len(gold_t)), 4),
            }
        }
    if lane == "skyrl_sql":
        ps = str((o or {}).get("sql") or "")
        pt = set(re.findall(r"[a-z_][a-z0-9_]*", ps.lower()))
        gt = set(re.findall(r"[a-z_][a-z0-9_]*", item["gold_sql"].lower()))
        jacc = len(pt & gt) / max(1, len(pt | gt))
        return {"sql_score": {"parsed": o is not None and bool(ps.strip()), "token_jaccard": round(jacc, 4)}}
    if lane == "uncertainty_bench":
        ch = str((o or {}).get("choice") or "").strip().upper()
        gold = item["gold_answer"]
        correct = (ch == gold) if ch else False
        try:
            conf = max(0.0, min(1.0, float((o or {}).get("confidence", 0.5))))
        except Exception:
            conf = 0.5
        brier = round((conf - (1.0 if correct else 0.0)) ** 2, 4)
        return {"uncertainty_score": {"parsed": o is not None, "correct": correct, "confidence": conf, "brier": brier}}
    return {"parsed": o is not None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["inky", "prime"], default="inky")
    ap.add_argument("--inky-arm", default="inky_with_goose_r8")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--tokens-per-env", type=int, default=10_000_000, help="Target trace tokens per env per provider (10M+10M=20M!)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed-offset", type=int, default=2_500_000)
    ap.add_argument("--wait-for-progress", type=Path, default=None)
    ap.add_argument("--hf-repo-id", default="")
    ap.add_argument("--hf-sync-every-tokens", type=int, default=10_000_000)
    args = ap.parse_args()

    if args.wait_for_progress is not None:
        print(f"[r4:{args.provider}] waiting for {args.wait_for_progress} to exit 'running'...", flush=True)
        while args.wait_for_progress.exists():
            try:
                s = json.loads(args.wait_for_progress.read_text(encoding="utf-8")).get("status")
                if s != "running":
                    print(f"[r4:{args.provider}] upstream status={s}; starting Round 4!", flush=True)
                    break
            except Exception:
                pass
            time.sleep(60)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / "progress.json"

    print(f"[r4:{args.provider}] loading 5 train-only Prime env pools (0 sealed eval splits)...", flush=True)
    papers = _load_deshuffle_papers()
    hotpot = _load_hotpot_train()
    sql_rows = _load_skyrl_sql_train()
    wr_rows = _load_wiki_race_train()
    unc_rows = _load_uncertainty_mmlu()
    print(f"[r4:{args.provider}] pools: papers={len(papers)} hotpot={len(hotpot)} sql={len(sql_rows)} wr={len(wr_rows)} unc={len(unc_rows)}", flush=True)

    writer = ShardWriter(out_dir / "shards")
    wsum0 = writer.summary()
    env_tokens: dict[str, int] = defaultdict(int, wsum0.get("by_lane_total_tokens") or {})

    if args.provider == "prime":
        cli = PrimeInferenceClient(
            model_id=FREE_INTELLECT4_MODEL, key_path=Path(DEFAULT_KEY_PATH),
            cache_db=out_dir / "prime_r4_cache.sqlite",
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
            return {
                "content": str(msg.get("content") or "").strip(),
                "reasoning": str(msg.get("reasoning") or "").strip(),
                "finish_reason": str(ch.get("finish_reason") or ""),
                "pt": int(u.get("prompt_tokens") or 0),
                "ct": int(u.get("completion_tokens") or 0),
                "rt": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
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
        q = CachedTinkerInferenceQueue(cache_db=out_dir / "inky_r4_cache.sqlite", max_in_flight=args.concurrency)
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

    def _next_item(seed: int) -> dict[str, Any] | None:
        # Pick the active env farthest behind its `--tokens-per-env` budget!
        active = [e for e in ALL_ENVS if env_tokens[e] < args.tokens_per_env]
        if not active:
            return None
        lane = min(active, key=lambda e: env_tokens[e])
        if lane == "deshuffle_papers":
            return make_deshuffle_task(seed, papers)
        if lane == "hotpotqa_multihop":
            return make_hotpot_task(seed, hotpot)
        if lane == "skyrl_sql":
            return make_skyrl_sql_task(seed, sql_rows)
        if lane == "wiki_race":
            return make_wiki_race_task(seed, wr_rows)
        if lane == "uncertainty_bench":
            return make_uncertainty_task(seed, unc_rows)
        return make_research_verifier_task(seed)

    t0 = time.time()
    seed = args.seed_offset + (0 if args.provider == "inky" else 500_000)
    completed = blocked = errors = 0
    last_hf_tok = 0
    stop_reason = ""

    def _exec(item: dict[str, Any]) -> dict[str, Any]:
        out = _invoke(item)
        rec: dict[str, Any] = {
            "schema": R4_SCHEMA,
            "root_id": f"{args.provider}_{item['root_id']}",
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
        rec.update(_score_record(item, out["content"]))
        return rec

    def _dump(status: str) -> dict[str, Any]:
        wsum = writer.summary()
        dt = max(0.1, time.time() - t0)
        tot = wsum["total_tokens"]
        tgt = args.tokens_per_env * len(ALL_ENVS)
        tps = tot / dt
        rem = max(0, tgt - tot)
        payload = {
            "schema": R4_SCHEMA,
            "status": status,
            "updated_utc": _utc_now(),
            "provider": args.provider,
            "model_id": model_label,
            "tokens_per_env_target": args.tokens_per_env,
            "total_target_tokens": tgt,
            "progress_pct": round(100.0 * tot / max(1, tgt), 4),
            "eta_hours_at_live_tps": round(rem / max(1.0, tps) / 3600.0, 2) if tps > 0 else None,
            "session_completed": completed,
            "session_blocked_safety": blocked,
            "session_errors": errors,
            "live_total_tok_per_s": round(tps, 2),
            "env_tokens": dict(env_tokens),
            "corpus": wsum,
        }
        prog_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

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
                    stop_reason = "all_envs_target_reached"
                    break
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED, timeout=30)
                for fut in done:
                    it = in_flight.pop(fut)
                    try:
                        rec = fut.result()
                        writer.write(rec)
                        env_tokens[rec["lane"]] += int(rec["total_tokens"])
                        completed += 1
                    except SafetyBlockedError:
                        blocked += 1
                    except QuotaExhaustedError:
                        stop_reason = "quota_or_billing_guard"
                    except Exception as exc:
                        errors += 1
                        print(f"[r4:{args.provider}] WARN {it['lane']}: {str(exc)[:140]}", flush=True)
                if stop_reason:
                    break
                if completed > 0 and completed % 20 == 0:
                    p = _dump("running")
                    print(
                        f"[r4:{args.provider}] rows={p['corpus']['total_rows']} tot={p['corpus']['total_tokens']:,}/{p['total_target_tokens']:,} "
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
                            print(f"[r4:{args.provider}] synced HF {args.hf_repo_id} @ {last_hf_tok:,}", flush=True)
                        except Exception as exc:
                            print(f"[r4:{args.provider}] HF warn: {str(exc)[:140]}", flush=True)
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    finally:
        snap = _dump(stop_reason or "stopped")
        writer.close()
        close_fn()
        print(json.dumps(snap, indent=2), flush=True)


if __name__ == "__main__":
    main()
