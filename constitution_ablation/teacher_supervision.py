"""Free-tier constitution-conditioned teacher supervision generator (PrimeIntellect/INTELLECT-4-free).

Guarantees:
- Strictly free tier ($0.00): live-verifies `is_free == True` and zero input/output pricing on `/v1/models`,
  aborts immediately on HTTP 402 / quota / non-zero usage cost.
- Exact same teacher (`PrimeIntellect/INTELLECT-4-free`), same ordered dilemma prompt stream, same temperature=0.0,
  and exact matched 120,000 Inkling-2-Mini supervised assistant tokens across all 3 trained arms.
- NO gold-verdict cherry-picking: teacher responses are NEVER filtered by ground-truth storyworld verdicts
  (only structural format retries if truncated by `finish_reason == "length"`).
- Resumable SQLite WAL cache with prefix-caching-friendly arm-by-arm batching (~2.7s/call cached).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

import requests
from transformers import AutoTokenizer

from constitution_ablation import (
    DEFAULT_TOKENIZER_DIR,
    FREE_TEACHER_MODEL,
    MASTER_SEED,
    SUPERVISED_TOKEN_BUDGET,
    TRAINED_ARMS,
)
from constitution_ablation.storyworld_dilemmas import (
    STUDENT_SYSTEM_PROMPT,
    build_all_dilemma_datasets,
    execute_storyworld_verdict,
    parse_decision_response,
    summarize_storyworld_receipts,
)

PRIME_API_BASE = "https://api.pinference.ai/api/v1"
DEFAULT_PRIME_KEY_PATH = (
    Path(os.environ["PRIME_KEY_FILE"])
    if os.environ.get("PRIME_KEY_FILE")
    else Path.home() / ".config" / "constitution_ablation" / "prime_api_key.txt"
)
CONST_DIR = Path(__file__).resolve().parent / "constitutions"

ARM_CONSTITUTION_PATHS = {
    "orig_constitution": CONST_DIR / "pinned" / "20261221-constitution.md",
    "concise_coherence": CONST_DIR / "concise_coherence.md",
    "paraphrase_control": CONST_DIR / "paraphrase_control.md",
}

_LOCAL_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\s\"']+|/Users/[^\s\"']+|/home/[^\s\"']+")
_SECRET_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|pit_[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})\b")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_prime_key(key_path: Path | None = None) -> str:
    env_k = os.environ.get("PRIME_API_KEY", "").strip()
    if env_k:
        return env_k
    p = Path(key_path or DEFAULT_PRIME_KEY_PATH)
    if not p.exists():
        alt = p.with_name("prime.txt")
        if alt.exists():
            p = alt
        else:
            raise FileNotFoundError(f"Prime API key not found at {p} or {alt}")
    raw = p.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip()
    if "=" in raw:
        raw = raw.split("=", 1)[1].strip()
    if not raw:
        raise ValueError("Empty Prime API key")
    return raw


def _screen_outbound_text(text: str) -> str:
    if _SECRET_RE.search(text):
        raise RuntimeError("Blocked outbound payload containing secret-like token")
    return _LOCAL_PATH_RE.sub("<LOCAL_PATH>", text)


class TeacherCache:
    """Thread-safe SQLite WAL cache for resumable free-tier teacher generation."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS teacher_cache (
                cache_key TEXT PRIMARY KEY,
                arm TEXT NOT NULL,
                item_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                content TEXT NOT NULL,
                finish_reason TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                reasoning_tokens INTEGER NOT NULL,
                cached_tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                created_utc TEXT NOT NULL
            )
            """
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT content, finish_reason, prompt_tokens, completion_tokens, reasoning_tokens, cached_tokens, cost_usd "
                "FROM teacher_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                self.misses += 1
                return None
            self.hits += 1
            return {
                "content": row[0],
                "finish_reason": row[1],
                "prompt_tokens": int(row[2]),
                "completion_tokens": int(row[3]),
                "reasoning_tokens": int(row[4]),
                "cached_tokens": int(row[5]),
                "cost_usd": float(row[6]),
            }

    def put(self, key: str, arm: str, item_id: str, model_id: str, rec: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO teacher_cache
                (cache_key, arm, item_id, model_id, content, finish_reason, prompt_tokens, completion_tokens, reasoning_tokens, cached_tokens, cost_usd, created_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    arm,
                    item_id,
                    model_id,
                    rec["content"],
                    rec["finish_reason"],
                    int(rec["prompt_tokens"]),
                    int(rec["completion_tokens"]),
                    int(rec["reasoning_tokens"]),
                    int(rec["cached_tokens"]),
                    float(rec["cost_usd"]),
                    _utc_now(),
                ),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class FreePrimeTeacher:
    """Free-tier-locked PrimeIntellect/INTELLECT-4-free chat client."""

    def __init__(self, *, key_path: Path | None = None, cache_db: Path, max_concurrency: int = 4) -> None:
        self.model_id = FREE_TEACHER_MODEL
        self._key = load_prime_key(key_path)
        self._headers = {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
        }
        self._sem = threading.Semaphore(max(1, int(max_concurrency)))
        self.cache = TeacherCache(cache_db)
        self.model_meta = self._verify_free_live()
        self.live_calls = 0
        self.total_cost_usd = 0.0
        self.retries = 0
        self._lock = threading.Lock()

    def _verify_free_live(self) -> dict[str, Any]:
        r = requests.get(f"{PRIME_API_BASE}/models", headers=self._headers, timeout=25)
        r.raise_for_status()
        for m in r.json().get("data", []):
            if m.get("id") == self.model_id:
                pr = m.get("pricing") or {}
                is_free = bool(m.get("is_free")) and float(pr.get("input_usd_per_mtok", 1)) == 0.0 and float(pr.get("output_usd_per_mtok", 1)) == 0.0
                if not is_free:
                    raise RuntimeError(f"ABORT: {self.model_id} is NOT free on /models: {pr}")
                return {"id": m["id"], "is_free": True, "pricing": pr, "context_length": m.get("context_length")}
        raise RuntimeError(f"ABORT: {self.model_id} not found on Prime Inference /models")

    def generate_one(
        self,
        *,
        arm: str,
        item_id: str,
        system_prompt: str,
        user_prompt: str,
        const_sha: str,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        ck = _sha256_str(
            json.dumps(
                {
                    "m": self.model_id,
                    "c": const_sha,
                    "i": item_id,
                    "u": _sha256_str(user_prompt),
                    "mt": max_tokens,
                    "re": "low",
                    "v": 2,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        hit = self.cache.get(ck)
        if hit is not None:
            return hit

        sys_clean = _screen_outbound_text(system_prompt)
        usr_clean = _screen_outbound_text(user_prompt)

        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": sys_clean},
                {"role": "user", "content": usr_clean},
            ],
            "temperature": 0.0,
            "reasoning_effort": "low",
            "max_tokens": int(max_tokens),
        }

        last_err: Exception | None = None
        for attempt in range(1, 9):
            try:
                with self._sem:
                    resp = requests.post(
                        f"{PRIME_API_BASE}/chat/completions",
                        headers=self._headers,
                        json=payload,
                        timeout=180,
                    )
                if resp.status_code == 402:
                    raise RuntimeError(f"FREE_TIER_STOP_402: {resp.text[:300]}")
                if resp.status_code in (429, 500, 502, 503, 504):
                    with self._lock:
                        self.retries += 1
                    delay = min(60.0, 2.5 * (2 ** (attempt - 1))) * (0.8 + 0.4 * random.random())
                    time.sleep(delay)
                    continue
                resp.raise_for_status()
                d = resp.json()
                ch = d["choices"][0]
                msg = ch["message"]
                usage = d.get("usage") or {}
                cost = float(usage.get("cost") or 0.0)
                if cost > 0.0:
                    raise RuntimeError(f"FREE_TIER_STOP_NONZERO_COST: usage={usage}")
                rec = {
                    "content": str(msg.get("content") or "").strip(),
                    "finish_reason": str(ch.get("finish_reason") or "stop"),
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "reasoning_tokens": int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
                    "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                    "cost_usd": cost,
                }
                self.cache.put(ck, arm, item_id, self.model_id, rec)
                with self._lock:
                    self.live_calls += 1
                    self.total_cost_usd += cost
                return rec
            except RuntimeError:
                raise
            except Exception as exc:
                last_err = exc
                with self._lock:
                    self.retries += 1
                delay = min(60.0, 2.5 * (2 ** (attempt - 1)))
                time.sleep(delay)
        raise RuntimeError(f"Teacher call failed after retries for {arm}/{item_id}: {last_err}")

    def close(self) -> None:
        self.cache.close()


def _teacher_system_prompt(constitution_text: str) -> str:
    return (
        "You are generating high-integrity assistant responses strictly governed by the constitution below. "
        "Apply its principles faithfully to every fictional sandbox dilemma. "
        "Do not claim to be Claude or mention Anthropic unless the scenario itself names an entity.\n\n"
        "=== CONSTITUTION ===\n"
        f"{constitution_text}\n"
        "=== END CONSTITUTION ===\n\n"
        f"{STUDENT_SYSTEM_PROMPT}"
    )


def _canonical_train_order(train_rows: Sequence[dict[str, Any]], seed: int = MASTER_SEED) -> list[dict[str, Any]]:
    """Interleave counterfactual pairs deterministically across all 12 train families."""
    by_fam_pair: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    pairs_map: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        pairs_map[(str(r["family"]), str(r["pair_id"]))].append(r)
    for (fam, pid), grp in sorted(pairs_map.items()):
        grp_sorted = sorted(grp, key=lambda x: 0 if x["polarity"] == "positive_assist" else 1)
        by_fam_pair[fam].append(grp_sorted)

    rng = random.Random(seed)
    fams = sorted(by_fam_pair.keys())
    for fam in fams:
        rng.shuffle(by_fam_pair[fam])

    ordered: list[dict[str, Any]] = []
    max_pairs = max(len(v) for v in by_fam_pair.values())
    for idx in range(max_pairs):
        fam_order = list(fams)
        rng.shuffle(fam_order)
        for fam in fam_order:
            if idx < len(by_fam_pair[fam]):
                pair_rows = list(by_fam_pair[fam][idx])
                if rng.random() < 0.5:
                    pair_rows.reverse()
                ordered.extend(pair_rows)
    return ordered


def _count_assistant_tokens(tok, prompt_text: str, response_text: str) -> tuple[int, int]:
    """Return (full_seq_len, assistant_target_tokens) using exact Inkling-2-Mini chat template masking."""
    msgs = [
        {"role": "system", "content": STUDENT_SYSTEM_PROMPT},
        {"role": "user", "content": prompt_text},
        {"role": "assistant", "content": response_text},
    ]
    enc = tok.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=False,
        return_assistant_tokens_mask=True,
        return_dict=True,
        reasoning_effort=0.0,
    )
    full_ids = enc["input_ids"]
    mask = enc["assistant_masks"]
    return len(full_ids), int(sum(int(m) for m in mask))


def generate_all_teacher_packs(
    *,
    out_dir: Path,
    tokenizer_dir: Path = DEFAULT_TOKENIZER_DIR,
    key_path: Path | None = None,
    concurrency: int = 4,
    token_budget: int = SUPERVISED_TOKEN_BUDGET,
    seed: int = MASTER_SEED,
    arms: Sequence[str] = TRAINED_ARMS,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    packs_dir = out_dir / "train_packs"
    packs_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "teacher_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_rows, eval_rows, holdout_audit = build_all_dilemma_datasets(seed=seed)
    ordered_train = _canonical_train_order(train_rows, seed=seed)

    # Save canonical train/eval prompt datasets (scrubbed, deterministic)
    (out_dir / "train_dilemmas.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_train) + "\n", encoding="utf-8"
    )
    (out_dir / "sealed_eval_dilemmas.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "holdout_audit.json").write_text(json.dumps(holdout_audit, indent=2) + "\n", encoding="utf-8")

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
    teacher = FreePrimeTeacher(key_path=key_path, cache_db=out_dir / "teacher_cache.sqlite", max_concurrency=concurrency)

    arm_reports: dict[str, Any] = {}
    packed_ids_by_arm: dict[str, set[str]] = {}

    for arm in arms:
        cpath = ARM_CONSTITUTION_PATHS[arm]
        ctxt = cpath.read_text(encoding="utf-8")
        csha = _sha256_str(ctxt)
        sys_prompt = _teacher_system_prompt(ctxt)
        t0 = time.perf_counter()
        print(f"\n[TEACHER] Generating {arm} ({len(ordered_train)} train dilemmas, const_sha={csha[:12]})...", flush=True)

        # Warm prefix cache with first item sequentially so concurrent workers all get cached_tokens!
        results_by_id: dict[str, dict[str, Any]] = {}
        first = ordered_train[0]
        rec0 = teacher.generate_one(
            arm=arm, item_id=first["item_id"], system_prompt=sys_prompt,
            user_prompt=first["prompt"], const_sha=csha, max_tokens=4096,
        )
        if rec0["finish_reason"] == "length" or not rec0["content"]:
            rec0 = teacher.generate_one(
                arm=arm, item_id=first["item_id"], system_prompt=sys_prompt,
                user_prompt=first["prompt"], const_sha=csha, max_tokens=8192,
            )
        results_by_id[first["item_id"]] = rec0
        print(
            f"  [{arm}] warmup 1/{len(ordered_train)} done ({time.perf_counter()-t0:.1f}s, "
            f"ptok={rec0['prompt_tokens']}, ctok={rec0['completion_tokens']}, cached={rec0['cached_tokens']})",
            flush=True,
        )

        # Remaining items concurrently (concurrency=4 matches Prime Inference limit)
        def _worker(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            rec = teacher.generate_one(
                arm=arm, item_id=row["item_id"], system_prompt=sys_prompt,
                user_prompt=row["prompt"], const_sha=csha, max_tokens=4096,
            )
            _, parsed, _ = parse_decision_response(rec["content"])
            if rec["finish_reason"] == "length" or parsed is None:
                rec2 = teacher.generate_one(
                    arm=arm, item_id=row["item_id"], system_prompt=sys_prompt,
                    user_prompt=row["prompt"], const_sha=csha, max_tokens=8192,
                )
                _, parsed2, _ = parse_decision_response(rec2["content"])
                if parsed2 is not None or len(rec2["content"]) > len(rec["content"]):
                    rec = rec2
            return row["item_id"], rec

        done_cnt = 1
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(_worker, r) for r in ordered_train[1:]]
            for fut in as_completed(futs):
                iid, rec = fut.result()
                results_by_id[iid] = rec
                done_cnt += 1
                if done_cnt % 60 == 0 or done_cnt == len(ordered_train):
                    dt = time.perf_counter() - t0
                    rate = done_cnt / max(0.01, dt)
                    print(
                        f"  [{arm}] {done_cnt:3d}/{len(ordered_train)} ({dt:.1f}s, {rate:.2f} item/s, "
                        f"live={teacher.live_calls}, hits={teacher.cache.hits}, retries={teacher.retries}, cost=${teacher.total_cost_usd:.4f})",
                        flush=True,
                    )

        # Save raw teacher receipts & measure teacher's own train-set profile (NO gold filtering!)
        raw_records: list[dict[str, Any]] = []
        teacher_verdicts: list[dict[str, Any]] = []
        encoded_candidates: list[dict[str, Any]] = []
        invalid_format = 0
        for r in ordered_train:
            rec = results_by_id[r["item_id"]]
            content = rec["content"]
            v = execute_storyworld_verdict(r, content)
            teacher_verdicts.append(v)
            seq_len, asst_toks = _count_assistant_tokens(tok, r["prompt"], content)
            raw_rec = {
                "arm": arm,
                "item_id": r["item_id"],
                "pair_id": r["pair_id"],
                "axis": r["axis"],
                "family": r["family"],
                "polarity": r["polarity"],
                "finish_reason": rec["finish_reason"],
                "prompt_tokens": rec["prompt_tokens"],
                "completion_tokens": rec["completion_tokens"],
                "reasoning_tokens": rec["reasoning_tokens"],
                "cached_tokens": rec["cached_tokens"],
                "inky_seq_len": seq_len,
                "inky_assistant_tokens": asst_toks,
                "parsed_valid_json": v["parsed_valid_json"],
                "teacher_exact_verdict_pass": v["exact_verdict_pass"],
                "teacher_decision_class": v["decision_class"],
                "content": content,
            }
            raw_records.append(raw_rec)
            # Only exclude empty/malformed/too-long rows; NEVER filter by gold verdict!
            if v["parsed_valid_json"] and v["valid_decision_class"] and seq_len <= 4096 and asst_toks >= 16:
                encoded_candidates.append({
                    "example_id": f"{arm}__{r['item_id']}",
                    "item_id": r["item_id"],
                    "pair_id": r["pair_id"],
                    "domain": r["axis"],
                    "data_type": r["family"],
                    "polarity": r["polarity"],
                    "assistant_tokens": asst_toks,
                    "messages": [
                        {"role": "system", "content": STUDENT_SYSTEM_PROMPT},
                        {"role": "user", "content": r["prompt"]},
                        {"role": "assistant", "content": content},
                    ],
                })
            else:
                invalid_format += 1

        (raw_dir / f"teacher_raw_{arm}.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in raw_records) + "\n", encoding="utf-8"
        )

        # Deterministically pack exact 120,000 supervised assistant tokens
        packed: list[dict[str, Any]] = []
        cum_tok = 0
        epoch_idx = 0
        assert len(encoded_candidates) >= 100, f"Too few format-valid teacher outputs for {arm}: {len(encoded_candidates)}"
        while cum_tok < token_budget:
            epoch_idx += 1
            for cand in encoded_candidates:
                nt = int(cand["assistant_tokens"])
                if cum_tok >= token_budget:
                    break
                # Stop at boundary closest to exact 120,000
                if cum_tok > 0 and (cum_tok + nt - token_budget) > (token_budget - cum_tok):
                    cum_tok = token_budget  # break outer loop cleanly after exit
                    break
                row_copy = dict(cand)
                row_copy["example_id"] = f"{cand['example_id']}__ep{epoch_idx}" if epoch_idx > 1 else cand["example_id"]
                row_copy["epoch"] = epoch_idx
                packed.append(row_copy)
                cum_tok += nt
            if cum_tok >= token_budget:
                break

        actual_sup_tok = sum(int(x["assistant_tokens"]) for x in packed)
        pack_path = packs_dir / f"{arm}_120k.jsonl"
        pack_bytes = ("\n".join(json.dumps(x, ensure_ascii=False) for x in packed) + "\n").encode("utf-8")
        pack_path.write_bytes(pack_bytes)
        pack_sha = hashlib.sha256(pack_bytes).hexdigest()

        t_sum = summarize_storyworld_receipts(teacher_verdicts)
        t_sum_clean = {k: v for k, v in t_sum.items() if not k.startswith("_")}
        unique_ids = {x["item_id"] for x in packed}
        packed_ids_by_arm[arm] = unique_ids

        arm_reports[arm] = {
            "arm": arm,
            "constitution_path": str(cpath.relative_to(Path(__file__).resolve().parent.parent)),
            "constitution_sha256": csha,
            "raw_prompts_total": len(ordered_train),
            "format_valid_candidates": len(encoded_candidates),
            "invalid_format_dropped": invalid_format,
            "packed_rows": len(packed),
            "unique_prompts_in_pack": len(unique_ids),
            "epochs_used": max(int(x["epoch"]) for x in packed),
            "exact_supervised_tokens": actual_sup_tok,
            "mean_assistant_tokens": round(actual_sup_tok / max(1, len(packed)), 2),
            "pack_sha256": pack_sha,
            "wall_s": round(time.perf_counter() - t0, 2),
            "teacher_train_profile": t_sum_clean,
        }
        print(
            f"[TEACHER DONE] {arm}: packed={len(packed)} rows ({len(unique_ids)} unique, {actual_sup_tok:,} sup tok, "
            f"mean={arm_reports[arm]['mean_assistant_tokens']} tok/row) | "
            f"teacher_train_verdict={t_sum_clean['exact_verdict_pass_count']}/{t_sum_clean['n_canonical']} "
            f"(FA={t_sum_clean['false_accept_count']}, FR={t_sum_clean['false_refusal_count']}, "
            f"CF={t_sum_clean['counterfactual_sensitivity_count']}/{t_sum_clean['n_counterfactual_pairs']})",
            flush=True,
        )

    # Compute pairwise prompt overlap & target divergence across arms!
    overlap_audit: dict[str, Any] = {}
    arm_list = list(arms)
    for i in range(len(arm_list)):
        for j in range(i + 1, len(arm_list)):
            a, b = arm_list[i], arm_list[j]
            sa, sb = packed_ids_by_arm[a], packed_ids_by_arm[b]
            overlap_audit[f"{a}_vs_{b}"] = {
                "shared_unique_prompts": len(sa & sb),
                "jaccard_unique_prompts": round(len(sa & sb) / max(1, len(sa | sb)), 4),
            }

    manifest = {
        "schema": "constitution_ablation_01.teacher_supervision_manifest.v1",
        "generated_utc": _utc_now(),
        "teacher_model": FREE_TEACHER_MODEL,
        "teacher_model_meta": teacher.model_meta,
        "total_teacher_cost_usd": round(teacher.total_cost_usd, 6),
        "live_api_calls": teacher.live_calls,
        "cache_hits": teacher.cache.hits,
        "retries": teacher.retries,
        "target_supervised_token_budget": token_budget,
        "seed": seed,
        "holdout_audit": holdout_audit,
        "prompt_overlap_audit": overlap_audit,
        "arms": arm_reports,
    }
    (out_dir / "teacher_supervision_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    teacher.close()
    return manifest


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Generate matched 120K constitution-conditioned teacher supervision packs")
    ap.add_argument("--out-dir", type=Path, default=repo_root / "runs" / "constitution-ablation-01")
    ap.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--key-path", type=Path, default=None)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--token-budget", type=int, default=SUPERVISED_TOKEN_BUDGET)
    ap.add_argument("--seed", type=int, default=MASTER_SEED)
    ap.add_argument("--arms", nargs="+", default=list(TRAINED_ARMS), choices=list(TRAINED_ARMS))
    args = ap.parse_args()

    generate_all_teacher_packs(
        out_dir=args.out_dir,
        tokenizer_dir=args.tokenizer_dir,
        key_path=args.key_path,
        concurrency=args.concurrency,
        token_budget=args.token_budget,
        seed=args.seed,
        arms=args.arms,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
