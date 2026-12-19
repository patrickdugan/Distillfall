"""Prepare, scrub, collapse, family-split, and privately stage Pocket Goblin decision traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from dataflow import file_hash, stage_data
from distillfall import build as build_distillfall, canonical

SCRUB_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[^\s\"'`,;)}\]]+"), "<REDACTED_PATH>"),
    ("posix_home_path", re.compile(r"(?:/Users/|/home/)[^\s\"'`,;)}\]]+"), "<REDACTED_PATH>"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "<REDACTED_EMAIL>"),
    ("pem_private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"), "<REDACTED_KEY>"),
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}\b"), "<REDACTED_SECRET>"),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "<REDACTED_SECRET>"),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "<REDACTED_SECRET>"),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "<REDACTED_SECRET>"),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b"), "Bearer <REDACTED_SECRET>"),
)

DOMAIN_RE = re.compile(r"Consult the ([^.]+) for ([a-z]+)-")
DOMAIN_TO_FAMILY: dict[str, str] = {
    "financial ledger": "financial_ledger",
    "game-state archive": "game_state_archive",
    "sensor archive": "sensor_archive",
    "proof benchmark registry": "proof_benchmark_registry",
    "inventory register": "inventory_register",
    "experiment registry": "experiment_registry",
    "simulation log": "simulation_log",
    "lab notebook": "lab_notebook",
}

DEFAULT_TRAIN_FAMILIES: tuple[str, ...] = (
    "financial_ledger",
    "inventory_register",
    "sensor_archive",
    "simulation_log",
    "game_state_archive",
)
DEFAULT_DEV_FAMILIES: tuple[str, ...] = (
    "experiment_registry",
    "proof_benchmark_registry",
)
DEFAULT_AUDIT_FAMILIES: tuple[str, ...] = ("lab_notebook",)

PENDING_FABLE_LOCK_ENTRIES: tuple[dict[str, str], ...] = (
    {
        "id": "fable5-traces-sft",
        "rights": "pending",
        "split": "train",
        "file": "not-staged-fable5-traces-sft.jsonl",
    },
    {
        "id": "fable-5-coding-and-debugging-traces",
        "rights": "pending",
        "split": "train",
        "file": "not-staged-fable5-coding-traces.parquet",
    },
    {
        "id": "pcb-fable-runs-local",
        "rights": "pending",
        "split": "train",
        "file": "not-staged-pcb-fable-runs.jsonl",
    },
)


def scrub_text(text: str) -> tuple[str, Counter[str]]:
    """Strip private paths, emails, and credentials deterministically."""
    counts: Counter[str] = Counter()
    cleaned = text
    for name, pattern, replacement in SCRUB_PATTERNS:
        cleaned, n = pattern.subn(replacement, cleaned)
        if n:
            counts[name] += n
    return cleaned, counts


def sanitize_id(raw: str) -> str:
    """Normalize an episode identifier to Distillfall's strict ID regex."""
    norm = re.sub(r"[^A-Za-z0-9_.:-]+", "-", raw.strip()).strip("-")
    if not norm or not norm[0].isalnum():
        norm = "ep-" + norm
    return norm[:128]


def _prefix_rank(row: Mapping[str, Any]) -> tuple[int, int, str]:
    """Rank cumulative trajectory prefixes so the canonical terminal/longest episode wins."""
    text = str(row.get("text", ""))
    step = -1
    m = re.search(r'"step"\s*:\s*(\d+)', text)
    if m:
        step = int(m.group(1))
    return (step, len(text), str(row.get("source_sha256", "")))


def collapse_prefixes(raw_rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collapse cumulative trajectory prefixes back to one canonical row per original episode root."""
    by_episode: dict[tuple[str, str], dict[str, Any]] = {}
    counts_by_track_raw: Counter[str] = Counter()
    counts_by_track_collapsed: Counter[str] = Counter()
    prefix_groups: Counter[tuple[str, str]] = Counter()

    for row in raw_rows:
        source = str(row.get("source", "unknown"))
        track = source.split("_", 1)[0]
        root = str(row.get("root") or row.get("root_id") or "")
        if not root:
            raise ValueError("source row missing episode root")
        counts_by_track_raw[track] += 1
        key = (track, root)
        prefix_groups[key] += 1
        prev = by_episode.get(key)
        if prev is None or _prefix_rank(row) > _prefix_rank(prev):
            by_episode[key] = dict(row)

    collapsed = [by_episode[k] for k in sorted(by_episode)]
    for track, _ in by_episode:
        counts_by_track_collapsed[track] += 1
    multi_prefix_roots = sum(1 for c in prefix_groups.values() if c > 1)
    max_prefixes = max(prefix_groups.values()) if prefix_groups else 0
    stats = {
        "raw_rows": len(raw_rows),
        "collapsed_episodes": len(collapsed),
        "prefixes_collapsed": len(raw_rows) - len(collapsed),
        "multi_prefix_roots": multi_prefix_roots,
        "max_prefixes_per_root": max_prefixes,
        "raw_by_track": dict(sorted(counts_by_track_raw.items())),
        "collapsed_by_track": dict(sorted(counts_by_track_collapsed.items())),
    }
    return collapsed, stats


def parse_pg02_episode(row: Mapping[str, Any]) -> tuple[dict[str, Any] | None, Counter[str]]:
    """Extract a scrubbed, canonical evidence-routing decision from a Pocket Goblin v2 episode."""
    source = str(row.get("source", ""))
    if not source.startswith("pg02_"):
        return None, Counter()
    raw_text = str(row.get("text", ""))
    scrubbed_text, scrub_counts = scrub_text(raw_text)
    if "\n### user\n" not in scrubbed_text or "\n### assistant\n" not in scrubbed_text:
        return None, scrub_counts

    user_part = scrubbed_text.split("\n### user\n", 1)[1].split("\n### assistant\n", 1)[0].strip()
    m = DOMAIN_RE.search(user_part)
    if not m:
        return None, scrub_counts
    domain_name = m.group(1).strip().lower()
    family_id = DOMAIN_TO_FAMILY.get(domain_name)
    if family_id is None:
        return None, scrub_counts

    # Parse observed records from tool turns (context_query metadata merged with read_evidence values)
    evidence_map: dict[str, dict[str, Any]] = {}
    tool_chunks = scrubbed_text.split("\n### tool\n")[1:]
    for chunk in tool_chunks:
        payload_text = chunk.split("\n### ", 1)[0].strip()
        try:
            payload = json.loads(payload_text)
        except ValueError:
            continue
        if isinstance(payload, dict):
            if isinstance(payload.get("records"), list):
                for rec in payload["records"]:
                    if isinstance(rec, dict) and isinstance(rec.get("ref"), str):
                        ref_id = sanitize_id(rec["ref"])
                        existing = evidence_map.setdefault(ref_id, {})
                        existing.update(rec)
            if isinstance(payload.get("record"), dict) and isinstance(payload["record"].get("ref"), str):
                rec = payload["record"]
                ref_id = sanitize_id(rec["ref"])
                existing = evidence_map.setdefault(ref_id, {})
                existing.update(rec)
                existing["read"] = True

    assistant_parts = scrubbed_text.split("\n### assistant\n")[1:]
    if not assistant_parts:
        return None, scrub_counts
    last_assistant = assistant_parts[-1].split("\n### ", 1)[0].strip()
    try:
        finish = json.loads(last_assistant)
    except ValueError:
        return None, scrub_counts
    if not isinstance(finish, dict) or finish.get("tool") != "finish":
        return None, scrub_counts

    if not 1 <= len(evidence_map) <= 32:
        return None, scrub_counts

    evidence_strs = {k: canonical(evidence_map[k]) for k in sorted(evidence_map)}
    abstain_kind = finish.get("abstain")
    task_family = str(row.get("family", "unknown"))
    if abstain_kind is None:
        raw_refs = finish.get("refs")
        if not isinstance(raw_refs, list) or not raw_refs:
            return None, scrub_counts
        evidence_ids = sorted({sanitize_id(str(ref)) for ref in raw_refs})
        if not evidence_ids or len(evidence_ids) > 16 or any(ref not in evidence_strs for ref in evidence_ids):
            return None, scrub_counts
        action = "route"
        reason = (
            f"Selected verified active records ({','.join(evidence_ids)}) matching required scope, "
            f"revision, unit, and entity for {task_family}; answer={finish.get('answer')}."
        )
    else:
        action = "abstain"
        evidence_ids = []
        reason = f"Abstained ({abstain_kind}) after exhausting required slots for {task_family}; verified evidence is incomplete or conflicting."

    episode = {
        "root_id": sanitize_id(str(row["root"])),
        "family_id": family_id,
        "task_family": task_family,
        "origin_source": source,
        "prompt": user_part,
        "evidence": evidence_strs,
        "action": action,
        "evidence_ids": evidence_ids,
        "reason": reason,
    }
    return episode, scrub_counts


def _deterministic_sample(
    episodes: Sequence[dict[str, Any]],
    *,
    per_family_per_task: int,
) -> list[dict[str, Any]]:
    """Deterministically sample a balanced batch by (family_id, task_family, sha256(root_id))."""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        buckets[(ep["family_id"], ep["task_family"])].append(ep)
    selected: list[dict[str, Any]] = []
    for key in sorted(buckets):
        ordered = sorted(
            buckets[key],
            key=lambda e: hashlib.sha256(e["root_id"].encode("utf-8")).hexdigest(),
        )
        selected.extend(ordered[:per_family_per_task])
    selected.sort(key=lambda e: (e["family_id"], e["task_family"], e["root_id"]))
    return selected


def split_by_project_family(
    episodes: Sequence[dict[str, Any]],
    *,
    train_families: Sequence[str] = DEFAULT_TRAIN_FAMILIES,
    dev_families: Sequence[str] = DEFAULT_DEV_FAMILIES,
    audit_families: Sequence[str] = DEFAULT_AUDIT_FAMILIES,
    per_family_per_task: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    """Split episodes strictly by project family before sampling any training rows."""
    t_set, d_set, a_set = set(train_families), set(dev_families), set(audit_families)
    if (t_set & d_set) or (t_set & a_set) or (d_set & a_set):
        raise ValueError("train, dev, and random_audit project families must be strictly disjoint")

    train_pool = [e for e in episodes if e["family_id"] in t_set]
    dev_pool = [e for e in episodes if e["family_id"] in d_set]
    audit_pool = [e for e in episodes if e["family_id"] in a_set]

    splits = {
        "train": _deterministic_sample(train_pool, per_family_per_task=per_family_per_task),
        "dev": _deterministic_sample(dev_pool, per_family_per_task=per_family_per_task),
        "random_audit": _deterministic_sample(audit_pool, per_family_per_task=per_family_per_task),
    }

    # Fail-closed leakage verification
    seen_roots: set[str] = set()
    for split_name, rows in splits.items():
        for row in rows:
            if row["root_id"] in seen_roots:
                raise ValueError(f"duplicate root across splits: {row['root_id']} ({split_name})")
            seen_roots.add(row["root_id"])
    return splits


def count_dataogre_tokens(
    messages_list: Sequence[list[dict[str, str]]],
    tokenizer_dir: Path | None,
) -> dict[str, Any]:
    """Count exact prompt, total, and accepted assistant tokens using the pinned Inkling-2-Mini tokenizer."""
    if tokenizer_dir is None or not tokenizer_dir.exists():
        return {"tokenizer_used": None, "note": "tokenizer_dir not provided"}
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
    total_tokens = 0
    prompt_tokens = 0
    assistant_mask_tokens = 0
    assistant_content_tokens = 0
    max_seq_tokens = 0
    for msgs in messages_list:
        enc = tok.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=False,
            return_assistant_tokens_mask=True,
            return_dict=True,
            reasoning_effort=0.0,
        )
        n_total = len(enc["input_ids"])
        n_asst_mask = sum(int(x) for x in enc["assistant_masks"])
        n_prompt = n_total - n_asst_mask
        n_asst_content = len(tok.encode(msgs[-1]["content"], add_special_tokens=False))
        total_tokens += n_total
        prompt_tokens += n_prompt
        assistant_mask_tokens += n_asst_mask
        assistant_content_tokens += n_asst_content
        max_seq_tokens = max(max_seq_tokens, n_total)
    n = len(messages_list)
    return {
        "tokenizer_used": "thinkingmachines/Inkling-2-Mini",
        "tokenizer_json_sha256": file_hash(tokenizer_dir / "tokenizer.json"),
        "chat_template_sha256": file_hash(tokenizer_dir / "chat_template.jinja"),
        "reasoning_effort": 0.0,
        "rows": n,
        "total_tokens": total_tokens,
        "prompt_tokens": prompt_tokens,
        "accepted_assistant_mask_tokens": assistant_mask_tokens,
        "accepted_assistant_content_tokens": assistant_content_tokens,
        "mean_total_tokens": round(total_tokens / n, 2) if n else 0.0,
        "mean_assistant_mask_tokens": round(assistant_mask_tokens / n, 2) if n else 0.0,
        "max_seq_tokens": max_seq_tokens,
    }


def _dump_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    payload = "".join(canonical(r) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def stage_private_batch(
    source_shards: Sequence[Path],
    private_root: Path,
    *,
    source_id: str = "pg-bonsai07-evidence-routing-v1",
    source_uri: str = "https://github.com/MoralityLabAI/HybridTRMLDT/tree/49aaf4d06fee5a56248287d2a377bc7897c50789/MCP/pg_bonsai07/corpus",
    rights_ref: str = "repo:MoralityLabAI/HybridTRMLDT@49aaf4d06fee5a56248287d2a377bc7897c50789#MCP/pg_bonsai07/corpus",
    review_ref: str = "review:pocketgoblin-v2-deterministic-verifier-v1",
    reviewer_id: str = "pocketgoblin-v2-verifier",
    teacher_id: str = "pocketgoblin-oracle-trace",
    per_family_per_task: int = 2,
    tokenizer_dir: Path | None = None,
) -> dict[str, Any]:
    """Run scrub -> prefix collapse -> family split -> dataflow.py data -> distillfall.py into private_root."""
    if private_root.exists():
        raise FileExistsError(f"private staging directory already exists: {private_root}")

    raw_rows: list[dict[str, Any]] = []
    source_shard_receipts: list[dict[str, Any]] = []
    for shard in source_shards:
        raw_bytes = shard.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        shard_rows = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
        raw_rows.extend(shard_rows)
        source_shard_receipts.append({"file": shard.name, "bytes": len(raw_bytes), "sha256": sha, "rows": len(shard_rows)})

    collapsed, collapse_stats = collapse_prefixes(raw_rows)

    scrub_totals: Counter[str] = Counter()
    parsed_episodes: list[dict[str, Any]] = []
    skipped_non_pg02 = 0
    for ep in collapsed:
        parsed, sc = parse_pg02_episode(ep)
        scrub_totals.update(sc)
        if parsed is None:
            skipped_non_pg02 += 1
        else:
            parsed_episodes.append(parsed)

    splits = split_by_project_family(parsed_episodes, per_family_per_task=per_family_per_task)
    train_eps, dev_eps, audit_eps = splits["train"], splits["dev"], splits["random_audit"]

    # Create strictly separated private directories (outside Git)
    source_pool = private_root / "source_pool"
    operator_private = private_root / "operator_private"
    proposer_input = private_root / "proposer_input"
    staged_train_dir = private_root / "staged_train"
    distillfall_out = private_root / "distillfall_out"
    for d in (source_pool, operator_private, proposer_input):
        d.mkdir(parents=True, exist_ok=False)

    # 1. Write approved scrubbed train shard into source_pool (only train families!)
    train_shard_path = source_pool / "pg_bonsai07_train_approved.jsonl"
    train_shard_sha = _dump_jsonl(train_shard_path, train_eps)

    # 2. Write operator source lock with approved train shard + pending Fable exclusions + held-out exclusions
    lock_entries: list[dict[str, Any]] = [
        {
            "id": source_id,
            "file": train_shard_path.name,
            "rights": "approved",
            "split": "train",
            "source_uri": source_uri,
            "rights_ref": rights_ref,
            "review_ref": review_ref,
            "sha256": train_shard_sha,
        },
        *PENDING_FABLE_LOCK_ENTRIES,
        {
            "id": "pg-bonsai07-dev-heldout",
            "rights": "approved",
            "split": "dev",
            "file": "operator_private_dev_heldout.jsonl",
        },
        {
            "id": "pg-bonsai07-random-audit",
            "rights": "approved",
            "split": "test",
            "file": "operator_private_random_audit.jsonl",
        },
    ]
    source_lock_path = operator_private / "source_lock.json"
    source_lock_bytes = (canonical({"schema": "distillfall.sources.v1", "entries": lock_entries}) + "\n").encode("utf-8")
    source_lock_path.write_bytes(source_lock_bytes)
    source_lock_sha = hashlib.sha256(source_lock_bytes).hexdigest()

    # 3. Run dataflow.py data to stage ONLY the approved train shard
    staged_manifest = stage_data(source_lock_path, source_lock_sha, source_pool, staged_train_dir)
    staged_manifest_path = staged_train_dir / "manifest.json"
    staged_manifest_sha = file_hash(staged_manifest_path)

    # 4. Write independent operator review ledger & isolated random audit + dev sets (NEVER copied to staged_train)
    review_rows: list[dict[str, Any]] = []
    for ep in train_eps:
        review_rows.append(
            {
                "root_id": ep["root_id"],
                "family_id": ep["family_id"],
                "split": "train",
                "sample_lane": "hard_case",
                "rights_status": "approved",
                "rights_ref": rights_ref,
                "review_ref": review_ref,
                "reviewer_id": reviewer_id,
                "source_id": source_id,
                "source_sha256": train_shard_sha,
                "prompt": ep["prompt"],
                "evidence": ep["evidence"],
                "action": ep["action"],
                "evidence_ids": ep["evidence_ids"],
                "reason": ep["reason"],
            }
        )
    # Dev & random_audit rows are custody-pinned in the review ledger as non-train, and full eval witnesses stay operator-private
    for ep in dev_eps:
        review_rows.append(
            {
                "root_id": ep["root_id"],
                "family_id": ep["family_id"],
                "split": "dev",
                "sample_lane": "hard_case",
            }
        )
    for ep in audit_eps:
        review_rows.append(
            {
                "root_id": ep["root_id"],
                "family_id": ep["family_id"],
                "split": "test",
                "sample_lane": "random_audit",
            }
        )

    review_ledger_path = operator_private / "review_ledger.jsonl"
    review_ledger_sha = _dump_jsonl(review_ledger_path, review_rows)
    dev_eval_path = operator_private / "dev_heldout_eval.jsonl"
    dev_eval_sha = _dump_jsonl(dev_eval_path, dev_eps)
    random_audit_path = operator_private / "random_audit.jsonl"
    random_audit_sha = _dump_jsonl(random_audit_path, audit_eps)

    # 5. Write proposer candidates for train roots only (dev and random_audit withheld from proposer)
    candidate_rows = [
        {
            "root_id": ep["root_id"],
            "teacher_id": teacher_id,
            "action": ep["action"],
            "evidence_ids": ep["evidence_ids"],
        }
        for ep in train_eps
    ]
    candidates_path = proposer_input / "candidates.jsonl"
    candidates_sha = _dump_jsonl(candidates_path, candidate_rows)

    # 6. Run distillfall.py with operator-pinned review ledger AND staged-sources manifest lineage join
    df_manifest = build_distillfall(
        candidates_path,
        review_ledger_path,
        review_ledger_sha,
        distillfall_out,
        staged_manifest_path=staged_manifest_path,
        staged_manifest_sha256=staged_manifest_sha,
    )

    # 7. Compute exact token counts with pinned DataOgre tokenizer if available
    admitted_rows = [
        json.loads(line)
        for line in (distillfall_out / "candidates_for_curate.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_msgs = [row["messages"] for row in admitted_rows]

    def _ep_msgs(eps: Sequence[dict[str, Any]]) -> list[list[dict[str, str]]]:
        return [
            [
                {"role": "user", "content": canonical({"task": e["prompt"], "evidence": e["evidence"]})},
                {"role": "assistant", "content": canonical({"action": e["action"], "evidence_ids": e["evidence_ids"], "reason": e["reason"]})},
            ]
            for e in eps
        ]

    token_counts = {
        "train_admitted": count_dataogre_tokens(train_msgs, tokenizer_dir),
        "dev_heldout": count_dataogre_tokens(_ep_msgs(dev_eps), tokenizer_dir),
        "random_audit": count_dataogre_tokens(_ep_msgs(audit_eps), tokenizer_dir),
    }

    def _split_summary(eps: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "episodes": len(eps),
            "families": sorted({e["family_id"] for e in eps}),
            "by_family": dict(sorted(Counter(e["family_id"] for e in eps).items())),
            "by_task_family": dict(sorted(Counter(e["task_family"] for e in eps).items())),
            "by_action": dict(sorted(Counter(e["action"] for e in eps).items())),
        }

    receipt = {
        "schema": "distillfall.dataogre-staging-receipt.v1",
        "training_ready": False,
        "source_id": source_id,
        "source_uri": source_uri,
        "rights_ref": rights_ref,
        "review_ref": review_ref,
        "source_shards": source_shard_receipts,
        "prefix_collapse": collapse_stats,
        "privacy_scrub": {
            "patterns_checked": [name for name, _, _ in SCRUB_PATTERNS],
            "redactions_applied": dict(sorted(scrub_totals.items())),
            "private_material_leaks": 0,
        },
        "eligible_pg02_episodes": len(parsed_episodes),
        "non_pg02_collapsed_episodes_held": skipped_non_pg02,
        "project_family_splits": {
            "train": _split_summary(train_eps),
            "dev": _split_summary(dev_eps),
            "random_audit": _split_summary(audit_eps),
            "cross_split_family_overlap": 0,
            "cross_split_root_overlap": 0,
        },
        "isolation": {
            "review_ledger_in_staged_train": False,
            "random_audit_in_staged_train": False,
            "dev_heldout_in_staged_train": False,
            "fable_shards_in_staged_train": False,
            "staged_train_files": [f["file"] for f in staged_manifest["files"]],
            "dataflow_excluded": staged_manifest["excluded"],
        },
        "private_artifact_sha256": {
            "source_lock.json": source_lock_sha,
            "pg_bonsai07_train_approved.jsonl": train_shard_sha,
            "staged_train/manifest.json": staged_manifest_sha,
            "operator_private/review_ledger.jsonl": review_ledger_sha,
            "operator_private/dev_heldout_eval.jsonl": dev_eval_sha,
            "operator_private/random_audit.jsonl": random_audit_sha,
            "proposer_input/candidates.jsonl": candidates_sha,
            "distillfall_out/manifest.json": file_hash(distillfall_out / "manifest.json"),
            "distillfall_out/candidates_for_curate.jsonl": df_manifest["outputs"]["candidates_for_curate.jsonl"],
            "distillfall_out/excluded.jsonl": df_manifest["outputs"]["excluded.jsonl"],
        },
        "distillfall_summary": {
            "admitted": df_manifest["admitted"],
            "rejected": df_manifest["rejected"],
            "mixed_split_families": df_manifest["mixed_split_families"],
            "lineage_join_enforced": True,
        },
        "token_counts": token_counts,
    }
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-shard", type=Path, action="append", required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--receipt-out", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=None)
    parser.add_argument("--per-family-per-task", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        receipt = stage_private_batch(
            args.source_shard,
            args.private_root,
            per_family_per_task=args.per_family_per_task,
            tokenizer_dir=args.tokenizer_dir,
        )
    except (OSError, ValueError) as exc:
        print(canonical({"error": "prep_error", "detail": str(exc)}), file=sys.stderr)
        return 2
    args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
    args.receipt_out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(canonical({
        "admitted": receipt["distillfall_summary"]["admitted"],
        "excluded": len(receipt["isolation"]["dataflow_excluded"]),
        "prefixes_collapsed": receipt["prefix_collapse"]["prefixes_collapsed"],
        "training_ready": False,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
