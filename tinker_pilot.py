"""DISTILLFALL-DATAOGRE-02: Preregistered free-Tinker rank-8 DataOgre LoRA pilot."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import re
import struct
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from distillfall import canonical
from eval_decision import compare_frozen_vs_lora, target_alignment_sha256

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

SYSTEM_PROMPT = (
    'You are an evidence-routing verifier. Given a JSON object with "task" and "evidence" (map of record IDs to JSON records), '
    'decide whether the verified active records matching the required entity, revision, scope, and unit suffice to answer the task, '
    'or whether required evidence is missing or conflicting. Respond with a single compact JSON object with exact keys: '
    '{"action":"route"|"abstain","evidence_ids":[sorted supporting record IDs when action="route", or [] when action="abstain"],"reason":"concise justification"}. '
    'Do not include markdown fences or extra text.'
)

PREREGISTERED_CONFIG: dict[str, Any] = {
    "model": FREE_MODEL,
    "rank": 8,
    "seed": 20261219,
    "epochs": 1,
    "minibatch_size": 12,
    "optimizer": "AdamW",
    "learning_rate": 1.0e-4,
    "beta1": 0.9,
    "beta2": 0.95,
    "eps": 1.0e-8,
    "weight_decay": 0.0,
    "grad_clip_norm": 1.0,
    "loss_fn": "cross_entropy_assistant_only",
    "reasoning_effort": 0.0,
    "eval_max_tokens": 1024,
    "eval_temperature": 0.0,
    "eval_concurrency": 4,
    "checkpoint_ttl_days": 14,
}


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def deterministic_minibatches(
    rows: Sequence[Mapping[str, Any]],
    *,
    minibatch_size: int,
    seed: int,
) -> list[list[dict[str, Any]]]:
    """Deterministically shuffle by fixed seed and partition into minibatches."""
    if minibatch_size <= 0:
        raise ValueError("minibatch_size must be positive")
    ordered = [dict(r) for r in rows]
    rng = random.Random(seed)
    rng.shuffle(ordered)
    return [ordered[i : i + minibatch_size] for i in range(0, len(ordered), minibatch_size)]


def extract_decision_json(raw_decoded: str) -> dict[str, Any]:
    """Extract and validate the decision JSON from an Inkling-2-Mini decoded turn."""
    think_blocks = re.findall(r"<\|content_thinking\|>(.*?)<\|end_message\|>", raw_decoded, flags=re.DOTALL)
    thinking_chars = sum(len(tb) for tb in think_blocks)

    msg_blocks = re.findall(r"<\|message_model\|>(.*?)<\|end_message\|>", raw_decoded, flags=re.DOTALL)
    text_candidates: list[str] = []
    for blk in msg_blocks:
        if blk.startswith("<|content_thinking|>"):
            continue
        if blk.startswith("<|content_text|>"):
            text_candidates.append(blk[len("<|content_text|>") :])
        else:
            text_candidates.append(re.sub(r"^<\|content_[^|]+\|>", "", blk))

    if not text_candidates and "<|content_text|>" in raw_decoded:
        tail = raw_decoded.split("<|content_text|>")[-1]
        tail = tail.replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "")
        text_candidates.append(tail)

    if not text_candidates:
        if "<|content_thinking|>" in raw_decoded and "<|content_text|>" not in raw_decoded and "<|end_message|>" not in raw_decoded:
            return {
                "action": None,
                "evidence_ids": None,
                "valid": False,
                "parse_status": "truncated_in_thinking",
                "thinking_chars": len(raw_decoded.split("<|content_thinking|>", 1)[1]),
            }
        # Strip any thinking blocks and special tokens as fallback
        cleaned = re.sub(r"<\|content_thinking\|>.*?<\|end_message\|>", "", raw_decoded, flags=re.DOTALL)
        cleaned = re.sub(r"<\|[^|]+\|>", "", cleaned).strip()
        if cleaned:
            text_candidates.append(cleaned)

    visible_text = "".join(text_candidates).strip()
    if not visible_text:
        return {
            "action": None,
            "evidence_ids": None,
            "valid": False,
            "parse_status": "empty_visible_output",
            "thinking_chars": thinking_chars,
        }

    # Allow strict JSON object; strip accidental code fence only if the entire payload is fenced JSON
    candidate = visible_text
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.DOTALL).strip()

    try:
        obj = json.loads(candidate)
    except ValueError:
        return {
            "action": None,
            "evidence_ids": None,
            "valid": False,
            "parse_status": "invalid_json",
            "thinking_chars": thinking_chars,
        }

    if not isinstance(obj, dict):
        return {
            "action": None,
            "evidence_ids": None,
            "valid": False,
            "parse_status": "non_object_json",
            "thinking_chars": thinking_chars,
        }

    action = obj.get("action")
    eids = obj.get("evidence_ids")
    if action not in ("route", "abstain"):
        return {
            "action": action,
            "evidence_ids": eids,
            "valid": False,
            "parse_status": "invalid_action",
            "thinking_chars": thinking_chars,
        }
    if not isinstance(eids, list) or any(not isinstance(x, str) or not x for x in eids) or len(set(eids)) != len(eids):
        return {
            "action": action,
            "evidence_ids": eids,
            "valid": False,
            "parse_status": "invalid_evidence_ids",
            "thinking_chars": thinking_chars,
        }
    if (action == "route") != bool(eids):
        return {
            "action": action,
            "evidence_ids": eids,
            "valid": False,
            "parse_status": "action_evidence_mismatch",
            "thinking_chars": thinking_chars,
        }

    return {
        "action": action,
        "evidence_ids": sorted(eids),
        "valid": True,
        "parse_status": "ok",
        "thinking_chars": thinking_chars,
    }


def check_audit_gate(dev_comparison: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Preregistered gate for single-shot evaluation on the 24 random-audit roots."""
    pn = dev_comparison["paired_nats"]
    mc_deltas = dev_comparison["matched_coverage"]["deltas"]
    nats_eligible = bool(pn.get("eligible"))
    delta_nats = pn.get("delta_nats")
    wrong_route_delta = mc_deltas.get("wrong_route_rate")
    exact_ev_delta = mc_deltas.get("correct_evidence_selection_rate")

    nats_improved = nats_eligible and delta_nats is not None and float(delta_nats) < 0.0
    wrong_route_not_worse = wrong_route_delta is not None and float(wrong_route_delta) <= 0.0
    exact_ev_not_worse = exact_ev_delta is not None and float(exact_ev_delta) >= 0.0
    passed = nats_improved and wrong_route_not_worse and exact_ev_not_worse
    return passed, {
        "passed": passed,
        "nats_eligible": nats_eligible,
        "nats_improved": nats_improved,
        "delta_nats": delta_nats,
        "wrong_route_not_worse_at_matched_coverage": wrong_route_not_worse,
        "wrong_route_delta_matched": wrong_route_delta,
        "exact_evidence_not_worse_at_matched_coverage": exact_ev_not_worse,
        "exact_evidence_delta_matched": exact_ev_delta,
    }


def verify_staged_inputs(private_root: Path, staging_receipt_path: Path) -> dict[str, Any]:
    """Verify all 10 preflight SHA-256 digests and strict split disjointness locally."""
    receipt = json.loads(staging_receipt_path.read_text(encoding="utf-8"))
    for rel, expected_sha in receipt["private_artifact_sha256"].items():
        if "/" in rel:
            p = private_root / rel
        elif rel == "source_lock.json":
            p = private_root / "operator_private" / rel
        else:
            p = private_root / "source_pool" / rel
        if not p.is_file():
            raise FileNotFoundError(f"missing staged artifact: {rel}")
        actual = _file_sha256(p)
        if actual != expected_sha:
            raise ValueError(f"staged artifact SHA-256 mismatch for {rel}: {actual} != {expected_sha}")

    train_rows = [
        json.loads(line)
        for line in (private_root / "distillfall_out/candidates_for_curate.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dev_rows = [
        json.loads(line)
        for line in (private_root / "operator_private/dev_heldout_eval.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    audit_rows = [
        json.loads(line)
        for line in (private_root / "operator_private/random_audit.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if len(train_rows) != 120 or len(dev_rows) != 48 or len(audit_rows) != 24:
        raise ValueError(f"unexpected split sizes: train={len(train_rows)}, dev={len(dev_rows)}, audit={len(audit_rows)}")

    t_fams = {r["family_id"] for r in train_rows}
    d_fams = {r["family_id"] for r in dev_rows}
    a_fams = {r["family_id"] for r in audit_rows}
    if (t_fams & d_fams) or (t_fams & a_fams) or (d_fams & a_fams):
        raise ValueError("family overlap detected across splits")

    t_roots = {r["root_id"] for r in train_rows}
    d_roots = {r["root_id"] for r in dev_rows}
    a_roots = {r["root_id"] for r in audit_rows}
    if (t_roots & d_roots) or (t_roots & a_roots) or (d_roots & a_roots):
        raise ValueError("root_id overlap detected across splits")

    return {
        "train_rows": train_rows,
        "dev_rows": dev_rows,
        "audit_rows": audit_rows,
        "digests_verified": len(receipt["private_artifact_sha256"]),
        "expected_train_supervised_tokens": int(receipt["token_counts"]["train_admitted"]["accepted_assistant_mask_tokens"]),
        "expected_dev_supervised_tokens": int(receipt["token_counts"]["dev_heldout"]["accepted_assistant_mask_tokens"]),
        "expected_audit_supervised_tokens": int(receipt["token_counts"]["random_audit"]["accepted_assistant_mask_tokens"]),
        "train_families": sorted(t_fams),
        "dev_families": sorted(d_fams),
        "audit_families": sorted(a_fams),
    }


def _episode_to_messages(row: Mapping[str, Any], system_prompt: str = SYSTEM_PROMPT) -> list[dict[str, str]]:
    if "messages" in row:
        base_msgs = list(row["messages"])
    else:
        user_payload = canonical({"task": row["prompt"], "evidence": row["evidence"]})
        asst_payload = canonical({"action": row["action"], "evidence_ids": row["evidence_ids"], "reason": row["reason"]})
        base_msgs = [
            {"role": "user", "content": user_payload},
            {"role": "assistant", "content": asst_payload},
        ]
    return [{"role": "system", "content": system_prompt}, *base_msgs]


class ThrottleTracker:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.total_backoff_s: float = 0.0

    def call(self, fn, *, label: str, max_attempts: int = 8, base_delay: float = 3.0):
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                if isinstance(exc, (ValueError, TypeError, KeyError, AttributeError, PermissionError)):
                    raise
                msg = f"{type(exc).__name__} {exc}".lower()
                retryable = isinstance(exc, TimeoutError) or any(
                    tok in msg
                    for tok in ("rate", "429", "timeout", "timed out", "temporar", "502", "503", "504", "500", "connection", "reset", "overloaded", "unavailable")
                )
                if attempt >= max_attempts or not retryable:
                    raise
                delay = min(90.0, base_delay * (2 ** (attempt - 1))) * (0.75 + 0.5 * random.random())
                self.total_backoff_s += delay
                self.events.append({
                    "utc": _utc_now(),
                    "label": label,
                    "attempt": attempt,
                    "error_type": type(exc).__name__,
                    "sleep_s": round(delay, 2),
                })
                print(f"[backoff {attempt}/{max_attempts}] {label}: {type(exc).__name__}; sleeping {delay:.1f}s", file=sys.stderr, flush=True)
                time.sleep(delay)
        assert last_exc is not None
        raise last_exc


def _load_tinker_key(key_file: Path | None) -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    if key_file is not None and key_file.is_file():
        raw = key_file.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        if "=" in raw:
            raw = raw.split("=", 1)[1].strip()
        os.environ["TINKER_API_KEY"] = raw


def _snapshot_billing(tinker_mod, tracker: ThrottleTracker) -> dict[str, Any]:
    admin = tinker_mod.AdminClient()
    st = tracker.call(lambda: admin.get_current_checkpoint_storage_usage().result(timeout=60), label="admin_storage")
    rate = float(getattr(st, "effective_rate_usd_per_gigabyte_month", -1.0))
    st_items = getattr(st, "data", []) or []
    est_monthly = sum(float(getattr(it, "estimated_monthly_cost_usd", 0.0) or 0.0) for it in st_items)
    ckpt_count = sum(int(getattr(it, "checkpoint_count", 0) or 0) for it in st_items)
    today = datetime.date.today()
    s0, s1 = (today - datetime.timedelta(days=1)).isoformat(), (today + datetime.timedelta(days=1)).isoformat()
    bill = tracker.call(lambda: admin.get_billing_usage(s0, s1).result(timeout=60), label="admin_billing")
    bill_items = getattr(bill, "data", []) or []
    bill_usd = sum(float(getattr(ev, "estimated_cost_usd", 0.0) or 0.0) for ev in bill_items)
    return {
        "captured_utc": _utc_now(),
        "billing_window": [s0, s1],
        "billing_events_count": len(bill_items),
        "billing_window_estimated_cost_usd": round(bill_usd, 6),
        "storage_rate_usd_per_gb_month": rate,
        "storage_estimated_monthly_cost_usd": round(est_monthly, 6),
        "checkpoint_count": ckpt_count,
    }


def _encode_split(tok, rows: Sequence[Mapping[str, Any]], *, effort: float) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for row in rows:
        msgs = _episode_to_messages(row)
        enc_full = tok.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=False,
            return_assistant_tokens_mask=True,
            return_dict=True,
            reasoning_effort=float(effort),
        )
        enc_prompt = tok.apply_chat_template(
            msgs[:2],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            reasoning_effort=float(effort),
        )
        full_ids = [int(x) for x in enc_full["input_ids"]]
        mask = [int(x) for x in enc_full["assistant_masks"]]
        prompt_ids = [int(x) for x in enc_prompt["input_ids"]]
        first_asst = mask.index(1)
        if full_ids[:first_asst] != prompt_ids or not all(m == 1 for m in mask[first_asst:]):
            raise ValueError(f"prompt/assistant mask boundary mismatch for {row['root_id']}")
        asst_ids = full_ids[first_asst:]
        asst_mask = [1] * len(asst_ids)
        encoded.append({
            "root_id": str(row["root_id"]),
            "family_id": row.get("family_id"),
            "task_family": row.get("task_family"),
            "full_ids": full_ids,
            "mask": mask,
            "prompt_ids": prompt_ids,
            "target_token_ids": asst_ids,
            "target_mask": asst_mask,
            "target_tokens": len(asst_ids),
            "target_tokens_sha256": target_alignment_sha256(asst_ids, asst_mask),
        })
    return encoded


def _eval_arm(
    sampler,
    types_mod,
    tok,
    encoded_rows: Sequence[Mapping[str, Any]],
    *,
    arm_name: str,
    eos_stops: Sequence[int],
    max_tokens: int,
    temperature: float,
    seed: int,
    concurrency: int,
    tracker: ThrottleTracker,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run teacher-forced gold-token logprobs AND independent greedy sampling for one arm."""
    n = len(encoded_rows)
    # 1) Teacher-forced gold-token logprobs (separate from generated behavior)
    lp_results: dict[str, dict[str, Any]] = {}
    t_lp0 = time.perf_counter()
    lp_prompt_tokens = 0
    lp_target_tokens = 0
    for start in range(0, n, concurrency):
        chunk = encoded_rows[start : start + concurrency]
        futs = []
        for item in chunk:
            fut = tracker.call(
                lambda it=item: sampler.compute_logprobs(
                    prompt=types_mod.ModelInput.from_ints(it["full_ids"]),
                    prompt_logprobs_last_n=it["target_tokens"],
                ),
                label=f"{arm_name}_logprobs_submit",
            )
            futs.append((item, fut))
        for item, fut in futs:
            slp = tracker.call(lambda f=fut: f.result(timeout=180), label=f"{arm_name}_logprobs_res")
            if len(slp) != len(item["full_ids"]):
                raise RuntimeError(f"logprobs length mismatch for {item['root_id']}: {len(slp)} vs {len(item['full_ids'])}")
            asst_lps = [slp[i] for i, m in enumerate(item["mask"]) if m]
            if len(asst_lps) != item["target_tokens"] or any(x is None for x in asst_lps):
                raise RuntimeError(f"missing gold-token logprobs on {item['root_id']}")
            nll_nats = float(-sum(float(x) for x in asst_lps))
            lp_results[item["root_id"]] = {
                "nll_nats": nll_nats,
                "target_tokens": item["target_tokens"],
                "target_tokens_sha256": item["target_tokens_sha256"],
            }
            lp_prompt_tokens += len(item["full_ids"])
            lp_target_tokens += item["target_tokens"]
    lp_wall_s = time.perf_counter() - t_lp0

    # 2) Generated behavior (greedy, identical prompt & decode cap)
    sp = types_mod.SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        stop=list(eos_stops),
    )
    preds: list[dict[str, Any]] = []
    t_gen0 = time.perf_counter()
    gen_prompt_tokens = 0
    gen_output_tokens = 0
    total_thinking_chars = 0
    parse_status_counts: dict[str, int] = {}

    for start in range(0, n, concurrency):
        chunk = encoded_rows[start : start + concurrency]
        futs = []
        for item in chunk:
            fut = tracker.call(
                lambda it=item: sampler.sample(
                    prompt=types_mod.ModelInput.from_ints(it["prompt_ids"]),
                    num_samples=1,
                    sampling_params=sp,
                ),
                label=f"{arm_name}_sample_submit",
            )
            futs.append((item, fut))
        for item, fut in futs:
            sresp = tracker.call(lambda f=fut: f.result(timeout=240), label=f"{arm_name}_sample_res")
            seq = sresp.sequences[0]
            out_toks = list(seq.tokens)
            raw_text = tok.decode(out_toks, skip_special_tokens=False)
            parsed = extract_decision_json(raw_text)
            ps = parsed["parse_status"]
            parse_status_counts[ps] = parse_status_counts.get(ps, 0) + 1
            total_thinking_chars += int(parsed["thinking_chars"])
            gen_prompt_tokens += len(item["prompt_ids"])
            gen_output_tokens += len(out_toks)

            # Mean emitted token logprob provides a well-ordered real-valued confidence for matched-coverage ranking
            if seq.logprobs and len(seq.logprobs) > 0:
                valid_lps = [float(x) for x in seq.logprobs if x is not None]
                seq_conf = (sum(valid_lps) / len(valid_lps)) if valid_lps else -1e9
            else:
                seq_conf = 0.0 if parsed["valid"] else -1e9

            lp_row = lp_results[item["root_id"]]
            preds.append({
                "root_id": item["root_id"],
                "action": parsed["action"],
                "evidence_ids": parsed["evidence_ids"],
                "parse_status": ps,
                "stop_reason": str(getattr(seq, "stop_reason", "")),
                "output_tokens": len(out_toks),
                "thinking_chars": int(parsed["thinking_chars"]),
                "route_confidence": round(seq_conf, 6),
                "nll_nats": lp_row["nll_nats"],
                "target_tokens": lp_row["target_tokens"],
                "target_tokens_sha256": lp_row["target_tokens_sha256"],
            })
    gen_wall_s = time.perf_counter() - t_gen0

    telemetry = {
        "arm": arm_name,
        "roots": n,
        "logprobs_wall_s": round(lp_wall_s, 3),
        "logprobs_total_tokens": lp_prompt_tokens,
        "logprobs_target_tokens": lp_target_tokens,
        "logprobs_tps": round(lp_prompt_tokens / lp_wall_s, 2) if lp_wall_s > 0 else 0.0,
        "sample_wall_s": round(gen_wall_s, 3),
        "sample_prompt_tokens": gen_prompt_tokens,
        "sample_output_tokens": gen_output_tokens,
        "sample_output_tps": round(gen_output_tokens / gen_wall_s, 2) if gen_wall_s > 0 else 0.0,
        "mean_output_tokens": round(gen_output_tokens / n, 2) if n else 0.0,
        "mean_thinking_chars": round(total_thinking_chars / n, 2) if n else 0.0,
        "parse_status_counts": dict(sorted(parse_status_counts.items())),
    }
    return preds, telemetry


def _export_peft_to_private(tinker_mod, tc, export_name: str, export_dir: Path, ttl_days: int, tracker: ThrottleTracker) -> dict[str, Any]:
    export_dir.mkdir(parents=True, exist_ok=True)
    ext = tracker.call(
        lambda: tc.save_weights_external(export_name, ttl_seconds=ttl_days * 86400).result(timeout=300),
        label="save_weights_external",
    )
    tinker_path = ext.path
    rc = tinker_mod.RestClient()
    urls_res = tracker.call(
        lambda: rc.get_external_weights_urls(tinker_path).result(timeout=120),
        label="get_external_weights_urls",
    )
    urls_map = getattr(urls_res, "urls", None) or {}
    files_info: dict[str, Any] = {}
    for fname, url in urls_map.items():
        dst = export_dir / Path(fname).name
        urllib.request.urlretrieve(url, str(dst))
        files_info[dst.name] = {"bytes": dst.stat().st_size, "sha256": _file_sha256(dst)}

    cfg_info: dict[str, Any] = {}
    cfg_path = export_dir / "adapter_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_info = {
            "peft_type": cfg.get("peft_type"),
            "r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "target_modules": cfg.get("target_modules"),
            "base_model_name_or_path": cfg.get("base_model_name_or_path"),
            "revision": cfg.get("revision"),
        }

    st_summary: dict[str, Any] = {}
    st_path = export_dir / "adapter_model.safetensors"
    if st_path.is_file():
        with st_path.open("rb") as fh:
            hlen = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hlen))
        names = [k for k in hdr if k != "__metadata__"]
        non_2d = sum(1 for k in names if len(hdr[k]["shape"]) != 2)
        st_summary = {
            "tensor_count": len(names),
            "non_2d_tensor_count": non_2d,
            "dtypes": sorted({hdr[k]["dtype"] for k in names}),
            "all_lora_ab": all(".lora_A." in k or ".lora_B." in k for k in names),
            "sample_module_names": sorted(names)[:8],
        }

    total_bytes = sum(v["bytes"] for v in files_info.values())
    return {
        "tinker_external_uri": tinker_path,
        "total_bundle_bytes": total_bytes,
        "fits_git_50mib_cap": total_bytes <= 50 * 1024 * 1024,
        "files": files_info,
        "adapter_config_summary": cfg_info,
        "safetensors_header_summary": st_summary,
    }


def run_pilot(
    *,
    private_stage_dir: Path,
    staging_receipt_path: Path,
    tokenizer_dir: Path,
    private_run_dir: Path,
    receipt_out: Path,
    key_file: Path | None,
) -> dict[str, Any]:
    if FREE_MODEL != "thinkingmachines/Inkling-2-Mini:peft:65536:free":
        raise ValueError("Refusing non-free model")

    # Step 1: Verify staged inputs, digests, splits, and exact supervised mask tokens
    verified = verify_staged_inputs(private_stage_dir, staging_receipt_path)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
    eos_id = int(tok.convert_tokens_to_ids("<|content_model_end_sampling|>"))
    eot_id = int(tok.convert_tokens_to_ids("<|endoftext|>"))
    eos_stops = [eos_id, eot_id]

    effort = float(PREREGISTERED_CONFIG["reasoning_effort"])
    train_enc = _encode_split(tok, verified["train_rows"], effort=effort)
    dev_enc = _encode_split(tok, verified["dev_rows"], effort=effort)
    audit_enc = _encode_split(tok, verified["audit_rows"], effort=effort)

    train_sup_toks = sum(x["target_tokens"] for x in train_enc)
    dev_sup_toks = sum(x["target_tokens"] for x in dev_enc)
    audit_sup_toks = sum(x["target_tokens"] for x in audit_enc)
    if train_sup_toks != verified["expected_train_supervised_tokens"]:
        raise ValueError(f"train supervised token mismatch: {train_sup_toks} != {verified['expected_train_supervised_tokens']}")
    if dev_sup_toks != verified["expected_dev_supervised_tokens"]:
        raise ValueError(f"dev supervised token mismatch: {dev_sup_toks} != {verified['expected_dev_supervised_tokens']}")
    if audit_sup_toks != verified["expected_audit_supervised_tokens"]:
        raise ValueError(f"audit supervised token mismatch: {audit_sup_toks} != {verified['expected_audit_supervised_tokens']}")

    _load_tinker_key(key_file)
    import tinker
    from tinker import types

    tracker = ThrottleTracker()
    run_t0 = time.perf_counter()

    # Step 2: Capabilities + preflight spend verification
    rc = tinker.RestClient()
    caps = tracker.call(lambda: rc.get_server_capabilities().result(timeout=60), label="server_capabilities")
    matched = [m for m in caps.supported_models if getattr(m, "model_name", None) == FREE_MODEL]
    if not matched or not getattr(matched[0], "trainable", False) or not getattr(matched[0], "sampleable", False):
        raise RuntimeError(f"Model {FREE_MODEL!r} unavailable on Tinker account")

    billing_pre = _snapshot_billing(tinker, tracker)
    if billing_pre["storage_rate_usd_per_gb_month"] != 0.0 or billing_pre["storage_estimated_monthly_cost_usd"] != 0.0:
        raise RuntimeError(f"Non-zero storage cost detected preflight: {billing_pre}")

    sc = tinker.ServiceClient()
    tc = tracker.call(
        lambda: sc.create_lora_training_client(
            base_model=FREE_MODEL,
            rank=int(PREREGISTERED_CONFIG["rank"]),
            seed=int(PREREGISTERED_CONFIG["seed"]),
        ).result(timeout=180),
        label="create_lora_training_client",
    )
    tc_info = tc.get_info()
    frozen_sampler = tracker.call(
        lambda: sc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180),
        label="create_frozen_sampler",
    )

    # Step 3: Minimal synthetic capability check (logged in receipt, zero training update)
    synth_row = {
        "root_id": "synthetic-cap-check-01",
        "prompt": "Select the verified active record at revision 21 or abstain.",
        "evidence": {"current": '{"ref":"current","revision":21,"status":"active","value":1}', "old": '{"ref":"old","revision":20,"status":"active","value":0}'},
        "action": "route",
        "evidence_ids": ["current"],
        "reason": "Selected active record at revision 21.",
    }
    synth_enc = _encode_split(tok, [synth_row], effort=effort)[0]
    synth_datum = types.Datum(
        model_input=types.ModelInput.from_ints(synth_enc["full_ids"][:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData(data=synth_enc["full_ids"][1:], dtype="int64", shape=[len(synth_enc["full_ids"]) - 1]),
            "weights": types.TensorData(data=[float(m) for m in synth_enc["mask"][1:]], dtype="float32", shape=[len(synth_enc["full_ids"]) - 1]),
        },
    )
    cap_t0 = time.perf_counter()
    fwd_out = tracker.call(lambda: tc.forward([synth_datum], loss_fn="cross_entropy").result(timeout=180), label="cap_check_forward")
    fwd_lp = fwd_out.loss_fn_outputs[0]["logprobs"].to_numpy()
    fwd_nll = float(-sum(float(lp) * float(w) for lp, w in zip(fwd_lp, synth_enc["mask"][1:])))
    slp = tracker.call(
        lambda: frozen_sampler.compute_logprobs(
            prompt=types_mod_input(types, synth_enc["full_ids"]),
            prompt_logprobs_last_n=synth_enc["target_tokens"],
        ).result(timeout=180),
        label="cap_check_logprobs",
    )
    samp_nll = float(-sum(float(x) for x, m in zip(slp, synth_enc["mask"]) if m))
    cap_sample = tracker.call(
        lambda: frozen_sampler.sample(
            prompt=types.ModelInput.from_ints(synth_enc["prompt_ids"]),
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=160, temperature=0.0, seed=int(PREREGISTERED_CONFIG["seed"]), stop=eos_stops),
        ).result(timeout=180),
        label="cap_check_sample",
    )
    cap_seq = cap_sample.sequences[0]
    cap_parsed = extract_decision_json(tok.decode(list(cap_seq.tokens), skip_special_tokens=False))
    cap_check = {
        "passed": abs(fwd_nll - samp_nll) < 1e-3 and len(cap_seq.tokens) > 0,
        "training_model_id": str(tc_info.model_id),
        "lora_rank_reported": int(tc_info.lora_rank),
        "optimizer_reported": str(tc_info.optimizer_config),
        "zero_update_forward_nll_nats": round(fwd_nll, 6),
        "frozen_sampler_logprobs_nll_nats": round(samp_nll, 6),
        "abs_logprob_parity_diff": round(abs(fwd_nll - samp_nll), 6),
        "synthetic_target_tokens": synth_enc["target_tokens"],
        "synthetic_sample_out_tokens": len(cap_seq.tokens),
        "synthetic_sample_valid_json": cap_parsed["valid"],
        "wall_s": round(time.perf_counter() - cap_t0, 3),
    }
    if not cap_check["passed"]:
        raise RuntimeError(f"Synthetic capability check failed: {cap_check}")
    print(f"[cap_check] PASS diff={cap_check['abs_logprob_parity_diff']} out_toks={cap_check['synthetic_sample_out_tokens']}", flush=True)

    # Step 4: One preregistered pass over the 120 cleared train roots (rank 8, fixed seed & minibatch order, assistant-only CE)
    batches = deterministic_minibatches(
        train_enc,
        minibatch_size=int(PREREGISTERED_CONFIG["minibatch_size"]),
        seed=int(PREREGISTERED_CONFIG["seed"]),
    )
    adam = types.AdamParams(
        learning_rate=float(PREREGISTERED_CONFIG["learning_rate"]),
        beta1=float(PREREGISTERED_CONFIG["beta1"]),
        beta2=float(PREREGISTERED_CONFIG["beta2"]),
        eps=float(PREREGISTERED_CONFIG["eps"]),
        weight_decay=float(PREREGISTERED_CONFIG["weight_decay"]),
        grad_clip_norm=float(PREREGISTERED_CONFIG["grad_clip_norm"]),
    )
    train_t0 = time.perf_counter()
    step_logs: list[dict[str, Any]] = []
    train_total_tokens_processed = 0
    train_supervised_tokens_processed = 0

    for step_idx, batch in enumerate(batches, 1):
        st0 = time.perf_counter()
        datums = [
            types.Datum(
                model_input=types.ModelInput.from_ints(ex["full_ids"][:-1]),
                loss_fn_inputs={
                    "target_tokens": types.TensorData(data=ex["full_ids"][1:], dtype="int64", shape=[len(ex["full_ids"]) - 1]),
                    "weights": types.TensorData(data=[float(m) for m in ex["mask"][1:]], dtype="float32", shape=[len(ex["full_ids"]) - 1]),
                },
            )
            for ex in batch
        ]
        fb_fut = tracker.call(lambda d=datums: tc.forward_backward(d, loss_fn="cross_entropy"), label=f"train_fb_s{step_idx}")
        opt_fut = tracker.call(lambda: tc.optim_step(adam), label=f"train_opt_s{step_idx}")
        fb_res = tracker.call(lambda f=fb_fut: f.result(timeout=300), label=f"train_fb_res_s{step_idx}")
        tracker.call(lambda f=opt_fut: f.result(timeout=300), label=f"train_opt_res_s{step_idx}")

        b_total = sum(len(ex["full_ids"]) for ex in batch)
        b_sup = sum(ex["target_tokens"] for ex in batch)
        train_total_tokens_processed += b_total
        train_supervised_tokens_processed += b_sup
        loss_sum = float(fb_res.metrics.get("loss:sum", 0.0))
        step_s = time.perf_counter() - st0
        step_logs.append({
            "step": step_idx,
            "examples": len(batch),
            "total_tokens": b_total,
            "supervised_tokens": b_sup,
            "loss_sum_nats": round(loss_sum, 6),
            "mean_nats_per_supervised_token": round(loss_sum / b_sup, 6) if b_sup else None,
            "wall_s": round(step_s, 3),
        })
        print(
            f"[train step {step_idx}/{len(batches)}] sup_toks={b_sup} mean_nats={loss_sum/b_sup:.4f} wall={step_s:.2f}s",
            flush=True,
        )

    train_wall_s = time.perf_counter() - train_t0

    # Save unmerged Tinker sampler checkpoint & verify sampling BEFORE calling training complete
    run_tag = "distillfall-dataogre-02-r8-ep1"
    ttl_days = int(PREREGISTERED_CONFIG["checkpoint_ttl_days"])
    ckpt_res = tracker.call(
        lambda: tc.save_weights_for_sampler(
            name=run_tag,
            ttl_seconds=ttl_days * 86400,
            user_metadata={"run": "DISTILLFALL-DATAOGRE-02", "rank": "8", "epochs": "1"},
        ).result(timeout=300),
        label="save_weights_for_sampler",
    )
    sampler_ckpt_uri = str(ckpt_res.path)
    adapted_sampler = tracker.call(
        lambda: sc.create_sampling_client(model_path=sampler_ckpt_uri).result(timeout=180),
        label="create_adapted_sampler",
    )
    # Smoke-sample from saved sampler checkpoint
    smoke_resp = tracker.call(
        lambda: adapted_sampler.sample(
            prompt=types.ModelInput.from_ints(synth_enc["prompt_ids"]),
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=160, temperature=0.0, seed=int(PREREGISTERED_CONFIG["seed"]), stop=eos_stops),
        ).result(timeout=180),
        label="ckpt_smoke_sample",
    )
    smoke_seq = smoke_resp.sequences[0]
    smoke_parsed = extract_decision_json(tok.decode(list(smoke_seq.tokens), skip_special_tokens=False))
    if not smoke_seq.tokens:
        raise RuntimeError("Saved sampler checkpoint produced 0 tokens in smoke check")
    print(f"[ckpt_smoke] PASS uri={sampler_ckpt_uri} out_toks={len(smoke_seq.tokens)} valid_json={smoke_parsed['valid']}", flush=True)

    # Export unmerged PEFT adapter outside Git to verify target_modules, exact bytes & SHA-256
    private_run_dir.mkdir(parents=True, exist_ok=True)
    peft_export = _export_peft_to_private(
        tinker,
        tc,
        f"{run_tag}-peft",
        private_run_dir / "checkpoint",
        ttl_days,
        tracker,
    )
    print(
        f"[peft_export] bytes={peft_export['total_bundle_bytes']} fits_50mib={peft_export['fits_git_50mib_cap']} "
        f"cfg={peft_export['adapter_config_summary']}",
        flush=True,
    )

    # Step 5: Paired evaluation on all 48 dev roots (frozen vs adapted)
    eval_max_toks = int(PREREGISTERED_CONFIG["eval_max_tokens"])
    eval_temp = float(PREREGISTERED_CONFIG["eval_temperature"])
    eval_seed = int(PREREGISTERED_CONFIG["seed"])
    eval_conc = int(PREREGISTERED_CONFIG["eval_concurrency"])

    print("[eval dev] running frozen arm on 48 dev roots...", flush=True)
    frozen_dev_preds, frozen_dev_tel = _eval_arm(
        frozen_sampler, types, tok, dev_enc,
        arm_name="frozen_dev", eos_stops=eos_stops, max_tokens=eval_max_toks,
        temperature=eval_temp, seed=eval_seed, concurrency=eval_conc, tracker=tracker,
    )
    print("[eval dev] running adapted arm on 48 dev roots...", flush=True)
    adapted_dev_preds, adapted_dev_tel = _eval_arm(
        adapted_sampler, types, tok, dev_enc,
        arm_name="adapted_dev", eos_stops=eos_stops, max_tokens=eval_max_toks,
        temperature=eval_temp, seed=eval_seed, concurrency=eval_conc, tracker=tracker,
    )
    dev_cmp = compare_frozen_vs_lora(verified["dev_rows"], frozen_dev_preds, adapted_dev_preds)

    priv_eval_dir = private_run_dir / "private_eval"
    priv_eval_dir.mkdir(parents=True, exist_ok=True)
    (priv_eval_dir / "frozen_dev_preds.jsonl").write_text(
        "".join(canonical(r) + "\n" for r in frozen_dev_preds), encoding="utf-8"
    )
    (priv_eval_dir / "adapted_dev_preds.jsonl").write_text(
        "".join(canonical(r) + "\n" for r in adapted_dev_preds), encoding="utf-8"
    )

    # Step 6: Strict single-shot audit gate (24 untouched random_audit roots)
    gate_passed, gate_details = check_audit_gate(dev_cmp)
    print(f"[audit_gate] passed={gate_passed} details={gate_details}", flush=True)

    audit_section: dict[str, Any]
    if gate_passed:
        print("[eval audit] gate PASSED — running single-shot evaluation on 24 random_audit roots...", flush=True)
        frozen_audit_preds, frozen_audit_tel = _eval_arm(
            frozen_sampler, types, tok, audit_enc,
            arm_name="frozen_audit", eos_stops=eos_stops, max_tokens=eval_max_toks,
            temperature=eval_temp, seed=eval_seed, concurrency=eval_conc, tracker=tracker,
        )
        adapted_audit_preds, adapted_audit_tel = _eval_arm(
            adapted_sampler, types, tok, audit_enc,
            arm_name="adapted_audit", eos_stops=eos_stops, max_tokens=eval_max_toks,
            temperature=eval_temp, seed=eval_seed, concurrency=eval_conc, tracker=tracker,
        )
        audit_cmp = compare_frozen_vs_lora(verified["audit_rows"], frozen_audit_preds, adapted_audit_preds)
        (priv_eval_dir / "frozen_audit_preds.jsonl").write_text(
            "".join(canonical(r) + "\n" for r in frozen_audit_preds), encoding="utf-8"
        )
        (priv_eval_dir / "adapted_audit_preds.jsonl").write_text(
            "".join(canonical(r) + "\n" for r in adapted_audit_preds), encoding="utf-8"
        )
        audit_section = {
            "executed": True,
            "gate": gate_details,
            "comparison": audit_cmp,
            "telemetry": {"frozen": frozen_audit_tel, "adapted": adapted_audit_tel},
        }
    else:
        audit_section = {
            "executed": False,
            "gate": gate_details,
            "note": "Random-audit set (24 roots) left untouched because dev gate criteria were not met.",
        }

    billing_post = _snapshot_billing(tinker, tracker)
    total_wall_s = time.perf_counter() - run_t0

    spend_delta_usd = round(
        billing_post["billing_window_estimated_cost_usd"] - billing_pre["billing_window_estimated_cost_usd"], 6
    )
    spend_verified_zero = (
        billing_pre["billing_window_estimated_cost_usd"] == 0.0
        and billing_post["billing_window_estimated_cost_usd"] == 0.0
        and billing_post["storage_rate_usd_per_gb_month"] == 0.0
        and billing_post["storage_estimated_monthly_cost_usd"] == 0.0
    )

    receipt = {
        "schema": "distillfall.dataogre-02-tinker-pilot-receipt.v1",
        "run_id": "distillfall-dataogre-02",
        "captured_utc": _utc_now(),
        "preregistered_config": PREREGISTERED_CONFIG,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "data_clearance": {
            "source_repo": "https://github.com/MoralityLabAI/HybridTRMLDT/tree/49aaf4d06fee5a56248287d2a377bc7897c50789/MCP/pg_bonsai07/corpus",
            "repo_public_verified_anonymous_git": True,
            "content_nature": "First-party deterministic synthetic Pocket Goblin fixture v2 evidence-routing traces; 0 PII, 0 secrets, 0 confidential data, 0 Fable shards.",
            "tinker_free_tier_processing_cleared": True,
            "fable_sources_included": 0,
            "staged_digests_verified": verified["digests_verified"],
            "splits": {
                "train_roots": 120,
                "train_families": verified["train_families"],
                "train_supervised_tokens": train_sup_toks,
                "dev_roots": 48,
                "dev_families": verified["dev_families"],
                "dev_supervised_tokens": dev_sup_toks,
                "audit_roots": 24,
                "audit_families": verified["audit_families"],
                "audit_supervised_tokens": audit_sup_toks,
            },
        },
        "synthetic_capability_check": cap_check,
        "training": {
            "base_model": FREE_MODEL,
            "started_from_unadapted_base": True,
            "training_model_id": str(tc_info.model_id),
            "rank": int(tc_info.lora_rank),
            "optimizer": "AdamW",
            "adam_params": {
                "learning_rate": PREREGISTERED_CONFIG["learning_rate"],
                "beta1": PREREGISTERED_CONFIG["beta1"],
                "beta2": PREREGISTERED_CONFIG["beta2"],
                "eps": PREREGISTERED_CONFIG["eps"],
                "weight_decay": PREREGISTERED_CONFIG["weight_decay"],
                "grad_clip_norm": PREREGISTERED_CONFIG["grad_clip_norm"],
            },
            "seed": PREREGISTERED_CONFIG["seed"],
            "epochs": 1,
            "minibatch_size": PREREGISTERED_CONFIG["minibatch_size"],
            "update_steps": len(step_logs),
            "train_roots": len(train_enc),
            "total_tokens_processed": train_total_tokens_processed,
            "accepted_supervised_tokens": train_supervised_tokens_processed,
            "wall_s": round(train_wall_s, 3),
            "total_tps": round(train_total_tokens_processed / train_wall_s, 2) if train_wall_s > 0 else 0.0,
            "supervised_tps": round(train_supervised_tokens_processed / train_wall_s, 2) if train_wall_s > 0 else 0.0,
            "steps": step_logs,
        },
        "checkpoint": {
            "sampler_tinker_uri": sampler_ckpt_uri,
            "sampler_smoke_verified": True,
            "sampler_smoke_output_tokens": len(smoke_seq.tokens),
            "sampler_smoke_valid_json": smoke_parsed["valid"],
            "peft_export": peft_export,
            "committed_to_git": False,
        },
        "dev_evaluation": {
            "comparison": dev_cmp,
            "telemetry": {"frozen": frozen_dev_tel, "adapted": adapted_dev_tel},
        },
        "audit_evaluation": audit_section,
        "throttling": {
            "retry_events_count": len(tracker.events),
            "total_backoff_s": round(tracker.total_backoff_s, 3),
            "events": tracker.events,
        },
        "billing_and_spend": {
            "preflight": billing_pre,
            "postflight": billing_post,
            "billing_window_delta_usd": spend_delta_usd,
            "verified_zero_spend": spend_verified_zero,
        },
        "total_pilot_wall_s": round(total_wall_s, 3),
        "local_gpu_used": False,
    }

    receipt_out.parent.mkdir(parents=True, exist_ok=True)
    receipt_out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return receipt


def types_mod_input(types_mod, token_ids: list[int]):
    return types_mod.ModelInput.from_ints(token_ids)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-stage-dir", type=Path, required=True)
    parser.add_argument("--staging-receipt", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--private-run-dir", type=Path, required=True)
    parser.add_argument("--receipt-out", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, default=None)
    args = parser.parse_args(argv)
    receipt = run_pilot(
        private_stage_dir=args.private_stage_dir,
        staging_receipt_path=args.staging_receipt,
        tokenizer_dir=args.tokenizer_dir,
        private_run_dir=args.private_run_dir,
        receipt_out=args.receipt_out,
        key_file=args.key_file,
    )
    print(canonical({
        "run_id": receipt["run_id"],
        "sampler_uri": receipt["checkpoint"]["sampler_tinker_uri"],
        "dev_delta_nats": receipt["dev_evaluation"]["comparison"]["paired_nats"]["delta_nats"],
        "audit_executed": receipt["audit_evaluation"]["executed"],
        "verified_zero_spend": receipt["billing_and_spend"]["verified_zero_spend"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
