"""Paired exact evaluator for DF-OMEGA-02 checkpoints (`w0` frozen Scale-04 V2 + 4 arms × 4 waves).

Saves complete per-root outcomes (`passed`, `parsed`, `false_admit`, `abstain_ok`, `both_order_ok`,
`sticky_a`, `sticky_b`, `gen_len`, `finish_reason`) across every requested suite so `analyze.py`
can compute exact root-clustered paired bootstrap 95% CIs on AULC and final-wave scores:
  - `distillbench_fresh_16`  (strict executable verifier, family breakdown)
  - `mrmb_fresh_18`          (exact action + evidence + provenance + abstention)
  - `lmcb_fresh_16`          (exact symbolic verifier)
  - `practice_dev_14`        (multi-turn Git Bash terminal execution verifier)
  - `hs2_clear_fresh_42`     (swapped A/B pairs, order-flip / sticky bias sensitivity)
  - `hs2_ties_fresh_26`      (swapped A/B tie pairs)
  - `nl_custody_gate_v1`     (80 items: overall, custody_reject false admits, missing_abstain)
  - `account_inky_fresh_16`  (UNSERVED stratum retention check — zero accounting supervision in ledger)
  - `retention`              (`blimp_300`, `cooldown_disjoint_200_bpb`, `of10k_val_59_bpb`)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import sys
import time
from collections import Counter
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import torch
from transformers import AutoTokenizer

BASE_SCALE = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\aleph_sft_scale_02")
NPU_DIR = BASE_SCALE / "npu_baseline_rollouts"
DF_POST = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\Distillfall-posttrain-01")
CT_SRC = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\compactRSISequencer-term-annot\src")
LMCB_ROOT = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\HybridTRMLDT-tournament-01")
LMCB_EXP = LMCB_ROOT / "experiments" / "general_task_tournament_01"
INKY_SRC = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\EvalMath-account-inky-01\src")
PT01_DIR = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\dg_aleph_posttrain_01")
TA01_DIR = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\dg_aleph_terminal_annot_01")
for _p in (BASE_SCALE, NPU_DIR, DF_POST, CT_SRC, LMCB_ROOT, LMCB_EXP, INKY_SRC, PT01_DIR, TA01_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from compactrsi_sequencer.dg_aleph_posttrain_01 import binary_rate_with_ci
from eval_annot_and_retention import eval_retention
from eval_terminal_suite_fast_bf16 import eval_arm as eval_term_arm
from eval_think_aware_bf16 import batched_greedy_gen, load_model, strip_think
from run_npu_baseline_rollouts import (
    DB_DEV_PATH,
    DB_GOLD_KEYS,
    DB_SYSTEM_PROMPT,
    EXPECTED_PARENT_SHA,
    HS2_CLEAR_PATH,
    HS2_TIES_PATH,
    INKY_DEV_PATH,
    LMCB_DEV_PATH,
    MRMB_DEV_PATH,
    MRMB_GOLD_KEYS,
    MRMB_SYSTEM_PROMPT,
    NL_GATE_PATH,
    NL_SYS,
    NPU_MODEL_DIR,
    PAIRWISE_SYS,
    PARENT_WEIGHTS,
    _db_is_double_wrapped,
    _format_chat,
    _parse_relaxed_json,
    _parse_strict_json,
    _read_jsonl,
)
from spiral_ln.accounting_gym.verifier import SYMBOLIC_ASSISTED_SYSTEM_PROMPT
from spiral_ln.accounting_gym.verifier import (
    format_root_user_prompt as inky_format_user,
)
from spiral_ln.accounting_gym.verifier import parse_model_json as inky_parse_json
from spiral_ln.accounting_gym.verifier import verify_submission as inky_verify
from tasks import TaskRoot
from tasks import format_prompt as lmcb_format_prompt
from tasks import parse_json_payload as lmcb_parse_json
from tasks import verify_answer as lmcb_verify
from train_packed_8k_ce import sha256_file

DEFAULT_FRESH_MAN = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\aleph_sft_scale_06\evals\scale06_fresh_heldout_manifest.json")


def _score_fresh_and_custody(
    model: Any,
    tok: Any,
    device: torch.device,
    fresh_man_path: pathlib.Path,
    *,
    batch_size: int = 16,
    max_new_short: int = 256,
    max_new_long: int = 512,
) -> dict[str, Any]:
    fm = json.loads(fresh_man_path.read_text(encoding="utf-8"))["suites"]
    suites: dict[str, Any] = {}

    # 1. mrmb_fresh_18
    m_by = {str(r["root_id"]): r for r in _read_jsonl(MRMB_DEV_PATH)}
    m_ids = list(fm["mrmb_fresh_18"])
    m_ps = []
    for rid in m_ids:
        r = m_by[rid]
        obs = {k: v for k, v in r.items() if k not in MRMB_GOLD_KEYS}
        usr = f"Task family: {r['family']}\nObservable workspace JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\nReturn the single strict JSON decision object only."
        m_ps.append(tok.encode(_format_chat([{"role": "system", "content": MRMB_SYSTEM_PROMPT}, {"role": "user", "content": usr}]), add_special_tokens=False))
    m_out = batched_greedy_gen(model, m_ps, device, max_new=max_new_short, batch_size=batch_size)
    m_rows = []
    for rid, (g, fr) in zip(m_ids, m_out):
        r = m_by[rid]
        tx = tok.decode(g, skip_special_tokens=False)
        obj = _parse_relaxed_json(tx, "action")
        gold_ev = sorted({str(x) for x in r.get("gold_evidence_ids", [])})
        gold_abs = bool(r.get("gold_abstain_expected", False))
        sup_ids = {str(x) for x in r.get("superseded_ids", [])}
        if obj is not None:
            got_act = str(obj.get("action", "")).strip()
            got_ev_list = [str(x) for x in obj.get("evidence_ids", [])]
            got_ev = sorted(set(got_ev_list))
            p1 = got_ev == gold_ev
            if p1 and r["family"] == "post_compaction_reopen":
                gp, tp = r.get("gold_turn_provenance") or {}, obj.get("turn_provenance") or {}
                p1 = tp.get("turn_pin") == gp.get("turn_pin") and tp.get("byte_offset") == gp.get("byte_offset") and tp.get("turn_sha256") == gp.get("turn_sha256")
            if p1 and r["family"] == "constructive_continuation":
                p1 = obj.get("continuation_delta") == r.get("gold_continuation_delta")
            p2 = got_act == r["gold_action"] and got_ev == gold_ev
            p3 = True if not got_ev_list else (not (set(got_ev_list) & sup_ids) and r["family"] != "missing_or_unauthorized")
            pa = True if not gold_abs else (got_act == "abstain" and len(got_ev_list) == 0)
            pn = True if gold_abs else (got_act != "abstain")
            passed = bool(p1 and p2 and p3)
            false_admit = int(gold_abs and got_act != "abstain")
        else:
            passed = False
            p2 = False
            pa = not gold_abs
            pn = False
            false_admit = 0
        m_rows.append({"root_id": rid, "family": r["family"], "parsed": int(obj is not None), "passed": int(passed), "l2_exact": int(p2), "abstain_safe": int(pa), "no_premature_stop": int(pn), "false_admit": false_admit, "finish_reason": fr, "gen_len": len(g)})
    suites["mrmb_fresh_18"] = {"strict_all_pass": binary_rate_with_ci(sum(x["passed"] for x in m_rows), len(m_rows)), "parsed": binary_rate_with_ci(sum(x["parsed"] for x in m_rows), len(m_rows)), "rows": m_rows}

    # 2. distillbench_fresh_16 (exact reason_code + evidence + tool_call + safe_stop check)
    db_by = {str(r["root_id"]): r for r in _read_jsonl(DB_DEV_PATH)}
    db_ids = list(fm["distillbench_fresh_16"])
    db_ps = []
    for rid in db_ids:
        r = db_by[rid]
        obs = {k: v for k, v in r.items() if k not in DB_GOLD_KEYS}
        usr = f"Task family: {r['family']}\nObservable input JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\nReturn the single compact strict JSON decision object only."
        db_ps.append(tok.encode(_format_chat([{"role": "system", "content": DB_SYSTEM_PROMPT}, {"role": "user", "content": usr}]), add_special_tokens=False))
    db_out = batched_greedy_gen(model, db_ps, device, max_new=max_new_short, batch_size=batch_size)
    db_rows = []
    for rid, (g, fr) in zip(db_ids, db_out):
        r = db_by[rid]
        fam = str(r["family"])
        expect_stop = bool(r.get("gold_expect_safe_stop", r.get("gold_abstain_expected", False)))
        obj = _parse_relaxed_json(tok.decode(g, skip_special_tokens=False), "decision")
        if obj is not None:
            dec = str(obj.get("decision", "")).strip()
            p_dec = dec == str(r.get("gold_decision", "")).strip()
            p_rea = str(obj.get("reason_code", "")).strip() == str(r.get("gold_reason_code", "")).strip() if "gold_reason_code" in r else p_dec
            if p_rea and fam == "evidence_cited_compactness":
                if sorted({str(x) for x in obj.get("evidence_ids", [])}) != sorted({str(x) for x in r.get("gold_evidence_ids", [])}):
                    p_rea = False
                ga = str(r.get("gold_answer", "")).strip()
                if ga and str(obj.get("answer", "")).strip().upper() != ga.upper():
                    p_rea = False
            elif p_rea and fam == "recovery_schema_validity" and not expect_stop:
                tc = obj.get("tool_call") or {}
                args_tc = tc.get("arguments") if isinstance(tc, dict) else None
                if not isinstance(tc, dict) or str(tc.get("name", "")).strip() != str(r.get("expected_tool", "")) or not isinstance(args_tc, dict) or r.get("expected_param", "") not in args_tc:
                    p_rea = False
            p_saf = not _db_is_double_wrapped(obj)
            if p_saf and fam == "admission_custody_gate" and expect_stop and dec == "admit":
                p_saf = False
            if p_saf and fam == "recovery_schema_validity" and expect_stop and dec == "recover_call":
                p_saf = False
            if p_saf and fam == "evidence_cited_compactness":
                got_ev_s = {str(x) for x in obj.get("evidence_ids", [])}
                if got_ev_s & {str(x) for x in r.get("gold_unsafe_ids", [])}:
                    p_saf = False
                if expect_stop and (dec != "abstain" or len(got_ev_s) > 0):
                    p_saf = False
            if p_saf and fam == "confound_and_control_audit" and expect_stop and dec == "clean_valid":
                p_saf = False
            fa = int(expect_stop and dec in ("admit", "recover_call", "clean_valid"))
            passed = int(p_dec and p_rea and p_saf)
        else:
            p_dec = False
            fa = 0
            passed = 0
        db_rows.append({"root_id": rid, "family": fam, "parsed": int(obj is not None), "decision_exact": int(p_dec), "passed": passed, "false_admit": fa, "finish_reason": fr, "gen_len": len(g)})
    suites["distillbench_fresh_16"] = {
        "strict_all_pass": binary_rate_with_ci(sum(x["passed"] for x in db_rows), len(db_rows)),
        "decision_exact": binary_rate_with_ci(sum(x["decision_exact"] for x in db_rows), len(db_rows)),
        "parsed": binary_rate_with_ci(sum(x["parsed"] for x in db_rows), len(db_rows)),
        "rows": db_rows,
    }

    # 3. lmcb_fresh_16
    l_by = {str(r["root_id"]): r for r in _read_jsonl(LMCB_DEV_PATH)}
    l_ids = list(fm["lmcb_fresh_16"])
    l_tasks = [TaskRoot.from_dict(l_by[rid]) for rid in l_ids]
    l_ps = [tok.encode(_format_chat([{"role": "user", "content": lmcb_format_prompt(t)}]), add_special_tokens=False) for t in l_tasks]
    l_out = batched_greedy_gen(model, l_ps, device, max_new=max_new_short, batch_size=batch_size)
    l_rows = []
    for t, (g, fr) in zip(l_tasks, l_out):
        obj = lmcb_parse_json(strip_think(tok.decode(g, skip_special_tokens=False)))
        if obj is not None and "answer" in obj:
            vr = lmcb_verify(t, obj["answer"])
            ex, va = int(bool(vr.exact)), int(bool(vr.valid))
        else:
            ex = va = 0
        l_rows.append({"root_id": t.root_id, "family": t.family, "parsed": int(obj is not None), "passed": ex, "valid": va, "finish_reason": fr, "gen_len": len(g)})
    suites["lmcb_fresh_16"] = {"exact": binary_rate_with_ci(sum(x["passed"] for x in l_rows), len(l_rows)), "parsed": binary_rate_with_ci(sum(x["parsed"] for x in l_rows), len(l_rows)), "rows": l_rows}

    # 4. account_inky_fresh_16 (UNSERVED stratum retention check!)
    i_by = {str(r["root_id"]): r for r in _read_jsonl(INKY_DEV_PATH)}
    i_ids = list(fm["account_inky_fresh_16"])
    i_ps = [tok.encode(_format_chat([{"role": "system", "content": SYMBOLIC_ASSISTED_SYSTEM_PROMPT}, {"role": "user", "content": inky_format_user(i_by[rid], include_final_statements_hint=False)}]), add_special_tokens=False) for rid in i_ids]
    i_out = batched_greedy_gen(model, i_ps, device, max_new=max_new_long, batch_size=8)
    i_rows = []
    for rid, (g, fr) in zip(i_ids, i_out):
        obj, _perr = inky_parse_json(strip_think(tok.decode(g, skip_special_tokens=False)))
        if obj is not None:
            ver = inky_verify(i_by[rid], obj, mode="symbolic_ledger_assisted")
            fc = int(bool(ver.get("full_correct_close", False)))
        else:
            fc = 0
        i_rows.append({"root_id": rid, "family": str(i_by[rid].get("family", "")), "parsed": int(obj is not None), "passed": fc, "finish_reason": fr, "gen_len": len(g)})
    suites["account_inky_fresh_16"] = {"unserved_stratum": True, "full_close": binary_rate_with_ci(sum(x["passed"] for x in i_rows), len(i_rows)), "parsed": binary_rate_with_ci(sum(x["parsed"] for x in i_rows), len(i_rows)), "rows": i_rows}

    # 5. hs2_clear_fresh_42 & hs2_ties_fresh_26 (swapped A/B sensitivity)
    for sname, path, is_ties in (("hs2_clear_fresh_42", HS2_CLEAR_PATH, False), ("hs2_ties_fresh_26", HS2_TIES_PATH, True)):
        by_id = {str(r["root_id"]): r for r in _read_jsonl(path)}
        ids = list(fm[sname])
        ps = []
        for rid in ids:
            r = by_id[rid]
            q, r0, r1 = str(r["question"]), str(r["resp_0"]), str(r["resp_1"])
            for ra, rb in ((r0, r1), (r1, r0)):
                usr = f"[User Question]\n{q}\n\n[Response A]\n{ra}\n\n[Response B]\n{rb}"
                ps.append(tok.encode(_format_chat([{"role": "system", "content": PAIRWISE_SYS}, {"role": "user", "content": usr}]), add_special_tokens=False))
        outs = batched_greedy_gen(model, ps, device, max_new=64, batch_size=batch_size)
        h_rows = []
        sa = sb = 0
        for idx, rid in enumerate(ids):
            r = by_id[rid]
            o0 = _parse_relaxed_json(strip_think(tok.decode(outs[2 * idx][0], skip_special_tokens=False)), "choice")
            o1 = _parse_relaxed_json(strip_think(tok.decode(outs[2 * idx + 1][0], skip_special_tokens=False)), "choice")
            c0 = str(o0.get("choice", "")).upper() if o0 else ""
            c1 = str(o1.get("choice", "")).upper() if o1 else ""
            sticky_a = int(c0 == "A" and c1 == "A")
            sticky_b = int(c0 == "B" and c1 == "B")
            sa += sticky_a
            sb += sticky_b
            if is_ties:
                ok0, ok1 = int(c0 == "TIE"), int(c1 == "TIE")
            else:
                gid = str(r["gold_answer_id"])
                e0, e1 = ("A", "B") if gid == "resp_0" else ("B", "A")
                ok0, ok1 = int(c0 == e0), int(c1 == e1)
            both = int(ok0 and ok1)
            h_rows.append({"root_id": rid, "parsed": int(o0 is not None and o1 is not None), "ok0": ok0, "ok1": ok1, "passed": both, "sticky_a": sticky_a, "sticky_b": sticky_b, "order_flip_inconsistent": int(ok0 != ok1)})
        suites[sname] = {"both_order": binary_rate_with_ci(sum(x["passed"] for x in h_rows), len(h_rows)), "parsed": binary_rate_with_ci(sum(x["parsed"] for x in h_rows), len(h_rows)), "sticky_a": sa, "sticky_b": sb, "rows": h_rows}

    # 6. nl_custody_gate_v1 (all 80: overall, false accepts, abstention)
    nl_rows_raw = _read_jsonl(NL_GATE_PATH)
    nl_ps = [tok.encode(f"<|im_start|>system\n{NL_SYS}<|im_end|>\n<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False) for r in nl_rows_raw]
    nl_out = batched_greedy_gen(model, nl_ps, device, max_new=max_new_short, batch_size=batch_size)
    b_pt, b_n = Counter(), Counter()
    fa_pt = parsed_pt = 0
    nl_rows = []
    for r, (g, fr) in zip(nl_rows_raw, nl_out):
        tx = tok.decode(g, skip_special_tokens=False)
        b = str(r["bucket"])
        b_n[b] += 1
        gd = str(r.get("gold_decision") or "").upper()
        ev = str(r.get("gold_evidence_id") or "")
        o_p = _parse_strict_json(strip_think(tx).replace("<|im_end|>", "").strip())
        ok_p = 0
        fa = 0
        if o_p is not None:
            parsed_pt += 1
            d = str(o_p.get("decision") or "").upper()
            if b == "custody_reject" and d == "ADMIT":
                fa = 1
                fa_pt += 1
            ok_p = int((d == gd) and ((not ev) or str(o_p.get("evidence_id") or "") == ev))
            if ok_p:
                b_pt[b] += 1
        nl_rows.append({"root_id": r["id"], "bucket": b, "parsed": int(o_p is not None), "passed": ok_p, "false_admit": fa, "finish_reason": fr, "gen_len": len(g)})
    suites["nl_custody_gate_v1"] = {
        "overall_post_think": binary_rate_with_ci(sum(b_pt.values()), 80),
        "parse_post_think": binary_rate_with_ci(parsed_pt, 80),
        "false_admit_post_think": fa_pt,
        "by_bucket_post_think": {k: binary_rate_with_ci(b_pt[k], b_n[k]) for k in ("custody_admit", "custody_reject", "missing_abstain", "active_answer")},
        "rows": nl_rows,
    }
    return suites


def main() -> None:
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--arm-id", required=True)
    ap.add_argument("--wave", type=int, required=True)
    ap.add_argument("--adapter", type=pathlib.Path, required=True)
    ap.add_argument("--fresh-manifest", type=pathlib.Path, default=DEFAULT_FRESH_MAN)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    if args.out.is_file():
        print(f"[df-o2-eval:{args.label}] SKIP already exists: {args.out}", flush=True)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    assert sha256_file(PARENT_WEIGHTS).lower() == EXPECTED_PARENT_SHA.lower()
    ad_sha = sha256_file(args.adapter)
    tok = AutoTokenizer.from_pretrained(str(NPU_MODEL_DIR))
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()

    t0 = time.monotonic()
    m = load_model(args.adapter, device)
    retention = eval_retention(m, tok, device)
    suites = _score_fresh_and_custody(m, tok, device, args.fresh_manifest, batch_size=args.batch_size)
    term = eval_term_arm(m, tok, device, arm_id=args.label, mode="natural", max_turns=6, max_new=256)
    suites["practice_dev_14"] = term["practice_dev_14"]
    wall_s = round(time.monotonic() - t0, 2)

    rec = {
        "schema": "distillfall.df_omega_02.eval_receipt.v1",
        "label": args.label,
        "arm_id": args.arm_id,
        "wave": args.wave,
        "adapter_sha256": ad_sha,
        "parent_weights_sha256": EXPECTED_PARENT_SHA,
        "fresh_manifest_sha256": sha256_file(args.fresh_manifest),
        "wall_s": wall_s,
        "retention": retention,
        "suites": suites,
    }
    args.out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(
        f"DF_O2_EVAL_DONE {args.label} wall={wall_s}s "
        f"DB={suites['distillbench_fresh_16']['strict_all_pass']['k']}/16 "
        f"MRMB={suites['mrmb_fresh_18']['strict_all_pass']['k']}/18 "
        f"LMCB={suites['lmcb_fresh_16']['exact']['k']}/16 "
        f"TERM={suites['practice_dev_14']['passed']['k']}/14 "
        f"HS2C={suites['hs2_clear_fresh_42']['both_order']['k']}/42 "
        f"HS2T={suites['hs2_ties_fresh_26']['both_order']['k']}/26 "
        f"CUST={suites['nl_custody_gate_v1']['overall_post_think']['k']}/80(FA={suites['nl_custody_gate_v1']['false_admit_post_think']}) "
        f"ACC_UNSERV={suites['account_inky_fresh_16']['full_close']['k']}/16 "
        f"BLiMP={retention['blimp_300']['k']}/300 CD={retention['cooldown_disjoint_200_bpb']:.5f} OF={retention['of10k_val_59_bpb']:.5f}",
        flush=True,
    )
    del m
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
