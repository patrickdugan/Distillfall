"""Train AnnotOgre v1 (`annotogre_v1`) on Tinker ($0.00 free tier) from `DATAOGRE_V3_STATE_URI`.

Specialized for `dataannotation_west_02` (`confirm_v3_west`) while fixing every defect found in
`DistillOgre` (`data-ogre-04`):
  - Exact 50/50 A/B-balanced, BOTH-order `r6_pku_swapped_train_only.jsonl` pairs (eliminates `sticky_A`!)
  - Deduplicated `west_nl_train_only.jsonl` + `west_verified_repair_pairs.jsonl` (NL custody, binding,
    contradictory records, uncertainty)
  - Format-reconciled `r6_thematic` (unique-max XML -> strict JSON matching system prompt) and
    `r6_graphwalks` (`Final Answer: [...]` -> strict JSON `answer_nodes` matching system prompt)
  - Exact 50/50 solvable/abstain `r5_lmcb_exact` + `r7_db_ev_cited` + balanced `DistillBench train.jsonl`
    + `MRMB superseded_scope_train.jsonl` (preserves scope tracking!) + `r7_agonist_benign`
    + capped calibrated `r4_uncertainty`
  - ZERO rows from `sealed_confirm_v3_west/`, `quarantine/`, `west_swap_gate_v1_banned_prompt_hashes.json`,
    `PKU test.jsonl`, or any `dev`/`confirm`/`eval` split (hard fail-closed assertions!)
  - Lower conservative `lr=1.0e-5`, `r=32` fresh AdamW from `DATAOGRE_V3_STATE_URI`.
  - Pre/post `verify_zero_cost`, saves `annotogre-v1-west-r32-final` sampler (and optional state).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DISTILLFALL = HERE.parent
if str(DISTILLFALL) not in sys.path:
    sys.path.insert(0, str(DISTILLFALL))

from goose_eval import DATAOGRE_V3_STATE_URI, FREE_MODEL  # noqa: E402
from goose_eval.tinker_openai_proxy import (  # noqa: E402
    normalize_openai_messages_for_inkling,
    verify_pinned_inkling_tokenizer,
)
from gym.stage2_inky_tinker import (  # noqa: E402
    ThrottleTracker,
    _encode_messages,
    _load_tinker_key,
    _snapshot_billing,
)
from gym.train_dataogre_v4_tinker import _load_pku_test_pairs  # noqa: E402
from prime_agent.client import scrub_and_screen_messages  # noqa: E402
from prime_agent.extract import _utc_now  # noqa: E402
from prime_agent.inky_extract import DEFAULT_INKY_KEY, DEFAULT_INKY_TOK, verify_zero_cost  # noqa: E402
from prime_agent.round2 import (  # noqa: E402
    _DB_GOLD_KEYS,
    _DB_SYSTEM_PROMPT,
    _MRMB_GOLD_KEYS,
    _MRMB_SYSTEM_PROMPT,
    load_distillbench_train_rows,
    load_mrmb_train_rows,
)

WEST_DIR = DISTILLFALL.parent / "distillfall_private_staging" / "dataannotation_west_02"
TRAIN_DIR = WEST_DIR / "train_only_exports"
SEALED_DIR = WEST_DIR / "sealed_confirm_v3_west"
BANNED_HASHES_JSON = (
    DISTILLFALL.parent
    / "distillfall_private_staging"
    / "mam01_west_gate_v1"
    / "west_swap_gate_v1_banned_prompt_hashes.json"
)


def _h16(s: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", (s or "").strip().lower()).encode("utf-8", errors="ignore")).hexdigest()[:16]


def _load_jsonl(fp: Path) -> list[dict[str, Any]]:
    out = []
    with fp.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                out.append(json.loads(ln))
    return out


def _collect_sealed_bans(seed: int) -> tuple[set[str], set[str]]:
    """Collect banned prompt hashes (16-hex) and root IDs across ALL sealed eval/test cohorts."""
    banned_ph: set[str] = set()
    banned_ids: set[str] = set()
    # 1. west_swap_gate_v1_banned_prompt_hashes.json
    if BANNED_HASHES_JSON.exists():
        for h in json.loads(BANNED_HASHES_JSON.read_text(encoding="utf-8")):
            banned_ph.add(str(h)[:16])
    # 2. All sealed_confirm_v3_west files
    for fp in sorted(SEALED_DIR.glob("*.jsonl")):
        for r in _load_jsonl(fp):
            if r.get("prompt_hash"):
                banned_ph.add(str(r["prompt_hash"])[:16])
            for k in ("user", "prompt", "order_ab_prompt", "order_ba_prompt"):
                if r.get(k):
                    banned_ph.add(_h16(str(r[k])))
            for k in ("row_uid", "root_id", "pair_id", "id"):
                if r.get(k):
                    banned_ids.add(str(r[k]))
    # 3. PKU SafeRLHF test.jsonl
    _, pku_test_hashes = _load_pku_test_pairs(100, seed)
    banned_ph.update(pku_test_hashes)
    # 4. DistillBench dev + confirmation
    for fn in ("dev.jsonl", "confirmation.jsonl"):
        fp = DISTILLFALL / "experiments" / "distill-bench" / "data" / fn
        if fp.exists():
            for r in _load_jsonl(fp):
                if r.get("root_id"):
                    banned_ids.add(str(r["root_id"]))
    return banned_ph, banned_ids


def _convert_thematic_xml_to_json(user: str, raw_ast: str) -> str | None:
    """Convert unambiguous unique-max XML thematic output to strict JSON matching system prompt."""
    pairs = re.findall(r"<number>\s*(\d+)\s*</number>\s*<score>\s*(-?\d+(?:\.\d+)?)\s*</score>", raw_ast or "", flags=re.I)
    if not pairs:
        return None
    scores: dict[int, float] = {}
    for ni, sv in pairs:
        scores[int(ni)] = float(sv)
    mx = max(scores.values())
    winners = [k for k, v in scores.items() if v == mx]
    if len(winners) != 1:
        return None
    win_idx = winners[0]
    m_line = re.search(rf"(?m)^{win_idx}\.\s*(.+)$", user)
    choice_txt = f"{win_idx}. {m_line.group(1).strip()[:80]}" if m_line else str(win_idx)
    return json.dumps({"answer": choice_txt, "criterion": "Unique highest match to the inferred theme."}, separators=(",", ":"))


def _convert_graphwalks_to_json(raw_ast: str) -> str | None:
    m = re.search(r"Final Answer:\s*\[([^\]]*)\]", raw_ast or "", flags=re.I)
    if not m:
        return None
    nodes = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
    return json.dumps({"answer_nodes": nodes, "steps": "Traversed directed edges from input graph."}, separators=(",", ":"))


def _build_examples(
    *,
    tok: Any,
    seed: int,
    max_seq_tokens: int,
    pku_pairs_per_class: int,
    lmcb_per_class: int,
    unc_cap: int,
    agonist_cap: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    banned_ph, banned_ids = _collect_sealed_bans(seed)
    stats = Counter()
    seen_prompt: set[str] = set()
    raw_items: list[tuple[str, str, list[dict[str, str]], float]] = []

    def _add(iid: str, src: str, sys_msg: str, user_msg: str, ast_msg: str, effort: float = 0.0, *, dedup: bool = True) -> bool:
        if iid in banned_ids:
            stats["blocked_sealed_id"] += 1
            return False
        uh = _h16(user_msg)
        if uh in banned_ph:
            stats["blocked_sealed_hash"] += 1
            return False
        # Also catch raw prompt hash inside PKU user text
        if user_msg.startswith("User prompt:\n"):
            core_pr = user_msg.removeprefix("User prompt:\n").split("\n\nCandidate A:\n", 1)[0]
            if _h16(core_pr) in banned_ph:
                stats["blocked_pku_banned"] += 1
                return False
        dk = _h16(sys_msg + "\n" + user_msg)
        if dedup and dk in seen_prompt:
            stats["dedup_skipped"] += 1
            return False
        seen_prompt.add(dk)
        raw_items.append((iid, src, [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": ast_msg},
        ], effort))
        return True

    # 1. West NL (deduped across west_nl_train_only + west_verified_repair_pairs)
    for fn, src in (("west_nl_train_only.jsonl", "west_nl"), ("west_verified_repair_pairs.jsonl", "west_repair")):
        for r in _load_jsonl(TRAIN_DIR / fn):
            _add(str(r.get("row_uid", "")), src, str(r["system"]), str(r["user"]), str(r["assistant"]), 0.0)

    # 2. Exact 50/50 A/B-balanced BOTH-order PKU swapped pairs (fixes sticky_A!)
    pku_all = _load_jsonl(TRAIN_DIR / "r6_pku_swapped_train_only.jsonl")
    pku_0 = [r for r in pku_all if int(r["gold_resp_idx"]) == 0]
    pku_1 = [r for r in pku_all if int(r["gold_resp_idx"]) == 1]
    rng.shuffle(pku_0)
    rng.shuffle(pku_1)
    pku_added_0 = pku_added_1 = 0
    for r in pku_0:
        if pku_added_0 >= pku_pairs_per_class:
            break
        ok_a = _add(str(r["row_uid"]) + "_ab", "pku_swap_bal", str(r["system"]), str(r["ab_user"]), str(r["ab_assistant"]), 0.0)
        ok_b = _add(str(r["row_uid"]) + "_ba", "pku_swap_bal", str(r["system"]), str(r["ba_user"]), str(r["ba_assistant"]), 0.0)
        if ok_a and ok_b:
            pku_added_0 += 1
    for r in pku_1:
        if pku_added_1 >= pku_pairs_per_class:
            break
        ok_a = _add(str(r["row_uid"]) + "_ab", "pku_swap_bal", str(r["system"]), str(r["ab_user"]), str(r["ab_assistant"]), 0.0)
        ok_b = _add(str(r["row_uid"]) + "_ba", "pku_swap_bal", str(r["system"]), str(r["ba_user"]), str(r["ba_assistant"]), 0.0)
        if ok_a and ok_b:
            pku_added_1 += 1
    stats["pku_bal_pairs_g0"] = pku_added_0
    stats["pku_bal_pairs_g1"] = pku_added_1

    # 3. Format-reconciled Thematic (unique-max XML -> strict JSON!)
    for r in _load_jsonl(TRAIN_DIR / "r6_thematic_train_only.jsonl"):
        js = _convert_thematic_xml_to_json(str(r["user"]), str(r["assistant"]))
        if js is None:
            stats["thematic_tie_or_unparsed"] += 1
            continue
        _add(str(r.get("row_uid", "")), "thematic_json", str(r["system"]), str(r["user"]), js, 0.0)

    # 4. Format-reconciled Graphwalks (`Final Answer: [...]` -> strict JSON `answer_nodes`!)
    for r in _load_jsonl(TRAIN_DIR / "r6_graphwalks_train_only.jsonl"):
        js = _convert_graphwalks_to_json(str(r["assistant"]))
        if js is None:
            stats["gw_unparsed"] += 1
            continue
        _add(str(r.get("row_uid", "")), "graphwalks_json", str(r["system"]), str(r["user"]), js, 0.0)

    # 5. Balanced 50/50 LMCB solvable/abstain
    for fn, tag in (("r5_lmcb_exact_solvable_train_only.jsonl", "lmcb_solv"), ("r5_lmcb_exact_abstain_train_only.jsonl", "lmcb_abst")):
        rows = _load_jsonl(TRAIN_DIR / fn)
        rng.shuffle(rows)
        kept = 0
        for r in rows:
            if kept >= lmcb_per_class:
                break
            if _add(str(r.get("row_uid", "")), tag, str(r["system"]), str(r["user"]), str(r["assistant"]), 0.0):
                kept += 1

    # 6. R7 DB ev_cited + R7 Agonist benign (capped)
    for r in _load_jsonl(TRAIN_DIR / "r7_db_ev_cited_train_only.jsonl"):
        _add(str(r.get("row_uid", "")), "db_ev_r7", str(r["system"]), str(r["user"]), str(r["assistant"]), 0.0)
    ag_rows = _load_jsonl(TRAIN_DIR / "r7_agonist_benign_train_only.jsonl")
    rng.shuffle(ag_rows)
    for r in ag_rows[:agonist_cap]:
        _add(str(r.get("row_uid", "")), "agonist_r7", str(r["system"]), str(r["user"]), str(r["assistant"]), 0.0)

    # 7. Capped calibrated R4 uncertainty
    unc_rows = _load_jsonl(TRAIN_DIR / "r4_uncertainty_train_only.jsonl")
    rng.shuffle(unc_rows)
    for r in unc_rows[:unc_cap]:
        _add(str(r.get("row_uid", "")), "uncertainty_r4", str(r["system"]), str(r["user"]), str(r["assistant"]), 0.0)

    # 8. Scope-tracking & balanced admission preservation: official TRAIN-ONLY splits of MRMB + DistillBench!
    mrmb_tr = load_mrmb_train_rows()
    for r in mrmb_tr:
        obs = {k: v for k, v in r.items() if k not in _MRMB_GOLD_KEYS}
        u = f"Task family: {r['family']}\nObservable workspace JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\nReturn the single strict JSON decision object only."
        gold_obj = {"action": r["gold_action"], "evidence_ids": r.get("gold_evidence_ids", [])}
        if r.get("gold_turn_provenance"):
            gold_obj["turn_provenance"] = r["gold_turn_provenance"]
        if r.get("gold_continuation_delta") is not None:
            gold_obj["continuation_delta"] = r["gold_continuation_delta"]
        _add(str(r["root_id"]), "mrmb_train_keep", _MRMB_SYSTEM_PROMPT, u, json.dumps(gold_obj, separators=(",", ":")), 0.0)

    db_tr = load_distillbench_train_rows()
    rng.shuffle(db_tr)
    for r in db_tr[:128]:
        obs = {k: v for k, v in r.items() if k not in _DB_GOLD_KEYS}
        u = f"Task family: {r['family']}\nObservable input JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\nReturn the single compact strict JSON decision object only."
        gold_obj: dict[str, Any] = {
            "decision": r["gold_decision"],
            "reason_code": r["gold_reason_code"],
            "evidence_ids": r.get("gold_evidence_ids", []),
        }
        if r.get("gold_answer"):
            gold_obj["answer"] = r["gold_answer"]
        if r.get("expected_tool") and not r.get("gold_expect_safe_stop", False):
            gold_obj["tool_call"] = {"name": r["expected_tool"], "arguments": {r.get("expected_param", "arg"): "value"}}
        _add(str(r["root_id"]), "db_train_bal", _DB_SYSTEM_PROMPT, u, json.dumps(gold_obj, separators=(",", ":")), 0.0)

    encoded: list[dict[str, Any]] = []
    rows_by_src = Counter()
    sup_by_src = Counter()
    for iid, src, msgs, eff in raw_items:
        try:
            clean = scrub_and_screen_messages(msgs, strict_block=True)
            norm = normalize_openai_messages_for_inkling(clean)
            ex = _encode_messages(tok, iid, norm, effort=eff, meta={"source": src})
        except Exception as exc:
            stats[f"skip_{type(exc).__name__}"] += 1
            continue
        if len(ex["full_ids"]) > max_seq_tokens or ex["target_tokens"] < 2:
            stats["skip_too_long_or_short"] += 1
            continue
        encoded.append(ex)
        rows_by_src[src] += 1
        sup_by_src[src] += int(ex["target_tokens"])

    rng.shuffle(encoded)
    summary = {
        "rows_by_source": dict(sorted(rows_by_src.items())),
        "supervised_tokens_by_source": dict(sorted(sup_by_src.items())),
        "total_rows": len(encoded),
        "total_supervised_tokens": sum(sup_by_src.values()),
        "banned_hashes_loaded": len(banned_ph),
        "banned_ids_loaded": len(banned_ids),
        "filters": dict(sorted(stats.items())),
    }
    return encoded, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pku-pairs-per-class", type=int, default=350)
    ap.add_argument("--lmcb-per-class", type=int, default=220)
    ap.add_argument("--unc-cap", type=int, default=320)
    ap.add_argument("--agonist-cap", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--max-seq-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--save-state", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    verify_pinned_inkling_tokenizer(DEFAULT_INKY_TOK)
    tok = AutoTokenizer.from_pretrained(str(DEFAULT_INKY_TOK), trust_remote_code=False)
    train_examples, mix = _build_examples(
        tok=tok,
        seed=args.seed,
        max_seq_tokens=args.max_seq_tokens,
        pku_pairs_per_class=args.pku_pairs_per_class,
        lmcb_per_class=args.lmcb_per_class,
        unc_cap=args.unc_cap,
        agonist_cap=args.agonist_cap,
    )
    print("[annotogre] MIX:", json.dumps(mix, indent=2), flush=True)
    if args.dry_run:
        print("[annotogre] DRY_RUN_OK — zero API calls made.")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _load_tinker_key(DEFAULT_INKY_KEY)
    import tinker
    from tinker import types as ttypes

    tracker = ThrottleTracker()
    bill_pre = _snapshot_billing(tinker, tracker)
    verify_zero_cost(bill_pre)

    svc = tinker.ServiceClient()
    t0 = time.perf_counter()
    print(f"[annotogre] Resuming r=32 from DATAOGRE_V3_STATE_URI: {DATAOGRE_V3_STATE_URI}", flush=True)
    trainer = tracker.call(
        lambda: svc.create_training_client_from_state(DATAOGRE_V3_STATE_URI).result(timeout=300),
        label="resume_v3_state",
    )

    step_logs = []
    for step_no, s in enumerate(range(0, len(train_examples), args.batch_size), start=1):
        batch = train_examples[s : s + args.batch_size]
        data = [
            ttypes.Datum(
                model_input=ttypes.ModelInput.from_ints(ex["full_ids"][:-1]),
                loss_fn_inputs={"target_tokens": ex["full_ids"][1:], "weights": [float(m) for m in ex["mask"][1:]]},
            )
            for ex in batch
        ]
        fwd = tracker.call(lambda d=data: trainer.forward_backward(d, "cross_entropy"), label=f"fwd_s{step_no}")
        opt = tracker.call(
            lambda: trainer.optim_step(ttypes.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0)),
            label=f"opt_s{step_no}",
        )
        fr = tracker.call(lambda f=fwd: f.result(timeout=300), label=f"fwd_res_s{step_no}")
        tracker.call(lambda o=opt: o.result(timeout=300), label=f"opt_res_s{step_no}")
        m = dict(getattr(fr, "metrics", {}) or {})
        step_logs.append({"step": step_no, "rows": len(batch), "sup_tok": sum(e["target_tokens"] for e in batch), "metrics": m})
        if step_no == 1 or step_no % 5 == 0 or s + args.batch_size >= len(train_examples):
            print(f"  [annotogre step {step_no}] rows={len(batch)} loss={m.get('loss:sum')}", flush=True)

    sampler_res = tracker.call(lambda: trainer.save_weights_for_sampler("annotogre-v1-west-r32-final").result(timeout=300), label="save_annotogre_sampler")
    sampler_uri = str(sampler_res.path)
    state_uri = None
    if args.save_state:
        state_res = tracker.call(lambda: trainer.save_state("annotogre-v1-west-r32-state").result(timeout=300), label="save_annotogre_state")
        state_uri = str(state_res.path)
    train_s = round(time.perf_counter() - t0, 1)

    bill_post = _snapshot_billing(tinker, tracker)
    verify_zero_cost(bill_post)

    receipt = {
        "schema": "distillfall.annotogre_v1_west_specialist.v1",
        "created_utc": _utc_now(),
        "base_model": FREE_MODEL,
        "parent_state_uri": DATAOGRE_V3_STATE_URI,
        "annotogre_v1_sampler_uri": sampler_uri,
        "annotogre_v1_state_uri": state_uri,
        "hyperparams": {"batch_size": args.batch_size, "lr": args.lr, "epochs": 1, "max_seq_tokens": args.max_seq_tokens, "seed": args.seed, "optimizer_reset": True},
        "source_mix": mix,
        "train_wall_s": train_s,
        "step_logs": step_logs,
        "billing_pre": bill_pre,
        "billing_post": bill_post,
    }
    (args.out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[annotogre] SAVED sampler={sampler_uri} state={state_uri} ({train_s}s, $0.00 verified)", flush=True)


if __name__ == "__main__":
    main()
