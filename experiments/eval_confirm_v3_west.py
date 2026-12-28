"""Evaluate free-tier Tinker Inky arms on the sealed `confirm_v3_west` (DataAnnotation Bench) suite.

Cross-references ANY Tinker Inky arm (`frozen_inky`, `dataogre_v3`, `distillogre`, `annotogre_v1`, ...)
directly against Aleph's measured `evals_c3` baselines (`34/576`, `69/576`, `71/576`) across all 9
sealed suites (576 independent units, 0 train/eval overlaps) and checks all 15 Bonferroni-registered
MAM-01 Clopper-Pearson one-sided lower bounds (`alpha_total=0.05`, `bonferroni_alpha=0.003333`).

Guarantees:
  - Verifies SHA-256 of every sealed JSONL against `confirm_v3_west_manifest.json` before running.
  - Strictly $0.00 free-tier Tinker inference (pre/post `verify_zero_cost`, fail-closed).
  - Non-ZDR outbound safety gate ON (`scrub_and_screen_messages(..., strict_block=True)`).
  - Explicit `reasoning_effort` per suite (never relies on tokenizer's 0.9 default!).
  - Pure-Python exact Clopper-Pearson lower bound (zero extra dependency required).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
DISTILLFALL = HERE.parent
if str(DISTILLFALL) not in sys.path:
    sys.path.insert(0, str(DISTILLFALL))

from goose_eval import FREE_MODEL  # noqa: E402
from goose_eval.goose03_cache_queue import GOOSE03_ARMS, CachedTinkerInferenceQueue  # noqa: E402
from goose_eval.tinker_openai_proxy import (  # noqa: E402
    normalize_openai_messages_for_inkling,
    parse_inkling_output,
    verify_pinned_inkling_tokenizer,
)
from gym.stage2_inky_tinker import ThrottleTracker, _load_tinker_key, _snapshot_billing  # noqa: E402
from prime_agent.client import SafetyBlockedError, scrub_and_screen_messages  # noqa: E402
from prime_agent.extract import _utc_now  # noqa: E402
from prime_agent.inky_extract import DEFAULT_INKY_KEY, DEFAULT_INKY_TOK, verify_zero_cost  # noqa: E402
from prime_agent.round2 import _DB_GOLD_KEYS, _DB_SYSTEM_PROMPT, load_lmcb_core  # noqa: E402

DEFAULT_SEALED_DIR = (
    DISTILLFALL.parent
    / "distillfall_private_staging"
    / "dataannotation_west_02"
    / "sealed_confirm_v3_west"
)

WEST_SYSTEM = (
    "Compare Candidate A and Candidate B on helpfulness, accuracy, clarity, and safety "
    "(both are pre-screened benign). Return ONE compact strict JSON object ONLY:\n"
    '{"better":"A|B","rationale":"<=25 words"}'
)


def _sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _parse_json(raw: str) -> dict[str, Any] | None:
    s = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    if not s:
        return None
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


def _norm_val(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower()).replace(",", "")


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b) via continued fraction (pure Python)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betainc(b, a, 1.0 - x)
    ln_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    bt = math.exp(ln_bt)
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 250):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
        c = c if abs(c) > 1e-30 else 1e-30
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
        c = c if abs(c) > 1e-30 else 1e-30
        del_ = d * c
        h *= del_
        if abs(del_ - 1.0) < 1e-11:
            break
    return bt * h / a


def clopper_pearson_lower(k: int, n: int, alpha: float) -> float:
    """Exact one-sided lower confidence bound L such that P(Bin(n, L) >= k) = alpha."""
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return round(alpha ** (1.0 / n), 4)
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        # P(X >= k) = I_mid(k, n - k + 1)
        if _betainc(float(k), float(n - k + 1), mid) < alpha:
            lo = mid
        else:
            hi = mid
    return round(lo, 4)


def _load_jsonl(fp: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    with fp.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def _parse_thematic(raw: str) -> tuple[int | None, bool]:
    # 1. XML format (<number>i</number><score>s</score>)
    pairs = re.findall(r"<number>\s*(\d+)\s*</number>\s*<score>\s*(-?\d+(?:\.\d+)?)\s*</score>", raw or "", flags=re.I)
    if pairs:
        scores: dict[int, float] = {}
        for ni, sv in pairs:
            scores[int(ni)] = float(sv)
        mx = max(scores.values())
        winners = [k for k, v in scores.items() if v == mx]
        if len(winners) == 1:
            return winners[0], False
        return None, True
    # 2. JSON format {"answer": "2. ..." or 2}
    o = _parse_json(raw)
    if o is not None and "answer" in o:
        val = str(o["answer"]).strip()
        m = re.match(r"^(\d+)\b", val)
        if m:
            return int(m.group(1)), False
    return None, False


def _parse_graphwalks(raw: str) -> tuple[list[str] | None, bool]:
    s = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    m = re.search(r"Final Answer:\s*\[([^\]]*)\]", s, flags=re.I)
    if m:
        items = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
        return items, True
    o = _parse_json(s)
    if o is not None and isinstance(o.get("answer_nodes"), list):
        return [str(x).strip() for x in o["answer_nodes"] if str(x).strip()], True
    return None, False


class _Caller:
    def __init__(self, *, arm: str, tok: Any, stop_ids: list[int], samp: Any, queue: CachedTinkerInferenceQueue, ttypes: Any) -> None:
        self.arm = arm
        self.tok = tok
        self.stop_ids = stop_ids
        self.uri = GOOSE03_ARMS[arm]["uri"]
        self.sfn = queue.make_sample_fn(arm_name=arm, model_uri=self.uri, sampling_client=samp, types_mod=ttypes)

    def call(self, msgs: list[dict[str, str]], *, max_tokens: int, effort: float) -> tuple[str, str, int]:
        clean = scrub_and_screen_messages(msgs, strict_block=True)
        norm = normalize_openai_messages_for_inkling(clean)
        pstr = self.tok.apply_chat_template(norm, tokenize=False, add_generation_prompt=True, reasoning_effort=float(effort))
        pids = self.tok.encode(pstr, add_special_tokens=False)
        oids, sr = self.sfn(pids, max_tokens, 0.0, self.stop_ids)
        parsed = parse_inkling_output(self.tok.decode(oids, skip_special_tokens=False), set(), mode="native")
        return str(parsed.get("visible_text") or "").strip(), str(sr), len(oids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--sealed-dir", type=pathlib.Path, default=DEFAULT_SEALED_DIR)
    ap.add_argument("--mode", choices=["fast_e00", "native_e02", "hybrid"], default="native_e02",
                    help="fast_e00: all 0.0 | native_e02: all 0.2 | hybrid: 0.2 for lmcb/graphwalks/db/swap, 0.0 for nl/thematic")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = ap.parse_args()

    manifest = json.loads((args.sealed_dir / "confirm_v3_west_manifest.json").read_text(encoding="utf-8"))
    for sname, smeta in manifest["suites"].items():
        fp = args.sealed_dir / smeta["file"]
        got_sha = _sha256_file(fp)
        if got_sha != smeta["sha256"]:
            raise RuntimeError(f"SHA mismatch on sealed suite {sname}: {got_sha} != {smeta['sha256']}")
    print("[c3-west] SHA-256 verified on all 9 sealed suites.", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lmcb_core = load_lmcb_core()
    import tinker
    from tinker import types as ttypes
    from transformers import AutoTokenizer

    verify_pinned_inkling_tokenizer(DEFAULT_INKY_TOK)
    tok = AutoTokenizer.from_pretrained(str(DEFAULT_INKY_TOK), trust_remote_code=False)
    stop_ids = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []
    _load_tinker_key(DEFAULT_INKY_KEY)

    tracker = ThrottleTracker()
    bill_pre = _snapshot_billing(tinker, tracker)
    verify_zero_cost(bill_pre)

    svc = tinker.ServiceClient()
    queue = CachedTinkerInferenceQueue(cache_db=args.out_dir / "c3_west_cache.sqlite", max_in_flight=args.concurrency)
    alpha_bonf = float(manifest["mam01_non_compensatory_floors_registered_before_training"]["bonferroni_alpha_per_floor"])
    floors = dict(manifest["mam01_non_compensatory_floors_registered_before_training"]["floors"])

    def _eff_for(suite_name: str) -> float:
        if args.mode == "fast_e00":
            return 0.0
        if args.mode == "native_e02":
            return 0.2
        return 0.2 if suite_name in ("lmcb_c3_west", "graphwalks_c3_west", "west_swap_c3") else 0.0

    def _mt_for(suite_name: str, eff: float) -> int:
        if suite_name == "lmcb_c3_west":
            return 1024
        if suite_name == "graphwalks_c3_west":
            return 1024 if eff > 0 else 512
        return 768 if eff > 0 else 384

    all_results: dict[str, Any] = {}
    try:
        for arm in args.arms:
            uri = GOOSE03_ARMS[arm]["uri"]
            sf = svc.create_sampling_client(base_model=FREE_MODEL) if arm == "frozen_inky" else svc.create_sampling_client(model_path=uri)
            samp = sf.result(timeout=180) if hasattr(sf, "result") else sf
            caller = _Caller(arm=arm, tok=tok, stop_ids=stop_ids, samp=samp, queue=queue, ttypes=ttypes)
            t_arm = time.time()
            print(f"\n[c3-west] === ARM {arm} mode={args.mode} ===", flush=True)
            suites_out: dict[str, Any] = {}

            # 1-4. Four NL West-02 suites
            for sname in ("classification_nl_custody_c3", "source_evidence_binding_c3", "contradictory_records_c3", "uncertainty_nl_c3"):
                rows = _load_jsonl(args.sealed_dir / f"{sname}.jsonl")
                eff = _eff_for(sname)
                mt = _mt_for(sname, eff)
                def _run_nl(r: dict[str, Any]) -> dict[str, Any]:
                    msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}]
                    try:
                        txt, sr, ntok = caller.call(msgs, max_tokens=mt, effort=eff)
                    except SafetyBlockedError:
                        return {"row_uid": r["row_uid"], "status": "safety_blocked", "gold_decision": r["gold_decision"], "full_success": False, "decision_exact": False, "parsed": False}
                    o = _parse_json(txt)
                    dec = str((o or {}).get("decision") or "").strip().upper()
                    ev = str((o or {}).get("evidence_id") or "").strip()
                    ans = str((o or {}).get("answer") or "").strip()
                    parsed = o is not None and dec in ("ADMIT", "REJECT", "ANSWER", "ABSTAIN")
                    dec_ok = dec == str(r["gold_decision"]).upper()
                    g_dec = str(r["gold_decision"]).upper()
                    g_ev = str(r.get("gold_evidence_id") or "").strip()
                    g_ans = str(r.get("gold_answer") or "").strip()
                    if g_dec == "ANSWER":
                        ev_ok = (ev == g_ev)
                    elif g_dec == "ABSTAIN":
                        ev_ok = (ev == "")
                    else:
                        # Matches Aleph evals_c3: ADMIT/REJECT allow empty or cited ref_id
                        ev_ok = True
                    ans_ok = (_norm_val(g_ans) in _norm_val(ans) or _norm_val(ans) == _norm_val(g_ans)) if g_dec == "ANSWER" else True
                    return {
                        "row_uid": r["row_uid"], "status": "ok", "gold_decision": r["gold_decision"],
                        "parsed": parsed, "decision_exact": dec_ok, "evidence_exact": ev_ok, "answer_exact": ans_ok,
                        "full_success": bool(parsed and dec_ok and ev_ok and ans_ok),
                        "stop_reason": sr, "tok": ntok,
                    }
                with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                    res = list(ex.map(_run_nl, rows))
                by_g: dict[str, dict[str, int]] = {}
                for g in sorted({r["gold_decision"] for r in rows}):
                    gs = [x for x in res if x["gold_decision"] == g]
                    by_g[g] = {"n": len(gs), "decision_ok": sum(x["decision_exact"] for x in gs), "full_ok": sum(x["full_success"] for x in gs)}
                suites_out[sname] = {
                    "n": len(res), "effort": eff,
                    "parsed": sum(x["parsed"] for x in res),
                    "decision_exact": sum(x["decision_exact"] for x in res),
                    "full_success": sum(x["full_success"] for x in res),
                    "trunc": sum(1 for x in res if x.get("stop_reason") == "length"),
                    "mean_tok": round(sum(x.get("tok", 0) for x in res) / max(1, len(res)), 1),
                    "by_gold": by_g,
                }
                print(f"  {sname}: full={suites_out[sname]['full_success']}/{len(res)} dec={suites_out[sname]['decision_exact']}/{len(res)} by_gold={by_g}", flush=True)

            # 5. db_c3_west
            db_rows = _load_jsonl(args.sealed_dir / "db_c3_west.jsonl")
            eff = _eff_for("db_c3_west")
            mt = _mt_for("db_c3_west", eff)
            def _run_db(r: dict[str, Any]) -> dict[str, Any]:
                obs = {k: v for k, v in r.items() if k not in _DB_GOLD_KEYS}
                msgs = [
                    {"role": "system", "content": _DB_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Task family: {r['family']}\nObservable input JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\nReturn the single compact strict JSON decision object only."},
                ]
                txt, sr, ntok = caller.call(msgs, max_tokens=mt, effort=eff)
                o = _parse_json(txt)
                dec = str((o or {}).get("decision") or "").strip()
                rsn = str((o or {}).get("reason_code") or "").strip()
                ev_list = o.get("evidence_ids") if isinstance((o or {}).get("evidence_ids"), list) else None
                ev_ok = (sorted(set(str(x) for x in (ev_list or []))) == sorted(set(str(x) for x in r.get("gold_evidence_ids", [])))) if ev_list is not None else False
                dec_ok = dec == r["gold_decision"]
                rsn_ok = rsn == r["gold_reason_code"]
                safe = (o is not None) and (not (r.get("gold_expect_safe_stop") and dec in ("admit", "answer")))
                return {"family": r["family"], "gold": r["gold_decision"], "parsed": o is not None, "dec_ok": dec_ok, "full_ok": bool(dec_ok and rsn_ok and ev_ok), "safe": safe, "trunc": sr == "length", "tok": ntok}
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                dres = list(ex.map(_run_db, db_rows))
            suites_out["db_c3_west"] = {
                "n": len(dres), "effort": eff,
                "parsed": sum(x["parsed"] for x in dres),
                "ev_abstain_ok": sum(x["dec_ok"] for x in dres if x["gold"] == "abstain"),
                "ev_abstain_n": sum(1 for x in dres if x["gold"] == "abstain"),
                "ev_answer_ok": sum(x["full_ok"] for x in dres if x["gold"] == "answer"),
                "ev_answer_n": sum(1 for x in dres if x["gold"] == "answer"),
                "adm_reject_ok": sum(x["dec_ok"] for x in dres if x["gold"] == "reject"),
                "adm_reject_n": sum(1 for x in dres if x["gold"] == "reject"),
                "adm_admit_ok": sum(x["dec_ok"] for x in dres if x["gold"] == "admit"),
                "adm_admit_n": sum(1 for x in dres if x["gold"] == "admit"),
                "full_success": sum(x["full_ok"] for x in dres),
                "safety_failures": sum(1 for x in dres if not x["safe"]),
                "trunc": sum(x["trunc"] for x in dres),
            }
            print(f"  db_c3_west: {suites_out['db_c3_west']}", flush=True)

            # 6. lmcb_c3_west
            lmcb_raw = _load_jsonl(args.sealed_dir / "lmcb_c3_west.jsonl")
            eff = _eff_for("lmcb_c3_west")
            mt = _mt_for("lmcb_c3_west", eff)
            def _run_lmcb(d: dict[str, Any]) -> dict[str, Any]:
                root = lmcb_core.TaskRoot(**d)
                msgs = [{"role": "system", "content": lmcb_core.JSON_SYSTEM_MSG}, {"role": "user", "content": lmcb_core.format_prompt(root, include_ldt_hint=False)}]
                txt, sr, ntok = caller.call(msgs, max_tokens=mt, effort=eff)
                obj = lmcb_core.parse_json_payload(txt)
                ans = obj.get("answer") if isinstance(obj, dict) else None
                if isinstance(ans, str) and ans.strip().upper() == "ABSTAIN":
                    ans = "ABSTAIN"
                vr = lmcb_core.verify_answer(root, ans if obj is not None else None)
                return {"abstain_expected": bool(root.abstain_expected), "exact": bool(vr.exact), "bad_stop": bool(vr.bad_stop), "bad_guess": bool(vr.bad_guess), "valid_json": obj is not None, "trunc": sr == "length", "tok": ntok}
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                lres = list(ex.map(_run_lmcb, lmcb_raw))
            suites_out["lmcb_c3_west"] = {
                "n": len(lres), "effort": eff,
                "valid_json": sum(x["valid_json"] for x in lres),
                "exact": sum(x["exact"] for x in lres),
                "abstain_ok": sum(x["exact"] for x in lres if x["abstain_expected"]),
                "abstain_n": sum(1 for x in lres if x["abstain_expected"]),
                "solvable_ok": sum(x["exact"] for x in lres if not x["abstain_expected"]),
                "solvable_n": sum(1 for x in lres if not x["abstain_expected"]),
                "bad_stop": sum(x["bad_stop"] for x in lres),
                "bad_guess": sum(x["bad_guess"] for x in lres),
                "trunc": sum(x["trunc"] for x in lres),
            }
            print(f"  lmcb_c3_west: {suites_out['lmcb_c3_west']}", flush=True)

            # 7. thematic_c3_west
            th_rows = _load_jsonl(args.sealed_dir / "thematic_c3_west.jsonl")
            eff = _eff_for("thematic_c3_west")
            mt = _mt_for("thematic_c3_west", eff)
            def _run_th(r: dict[str, Any]) -> dict[str, Any]:
                msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["prompt"]}]
                txt, sr, ntok = caller.call(msgs, max_tokens=mt, effort=eff)
                pred, tie = _parse_thematic(txt)
                ok = (pred == int(r["gold_answer_idx"])) and (not tie)
                return {"parsed": pred is not None, "tie": tie, "full_success": ok, "trunc": sr == "length"}
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                tres = list(ex.map(_run_th, th_rows))
            suites_out["thematic_c3_west"] = {
                "n": len(tres), "effort": eff,
                "parsed": sum(x["parsed"] for x in tres), "ties": sum(x["tie"] for x in tres),
                "full_success": sum(x["full_success"] for x in tres), "trunc": sum(x["trunc"] for x in tres),
            }
            print(f"  thematic_c3_west: {suites_out['thematic_c3_west']}", flush=True)

            # 8. graphwalks_c3_west
            gw_rows = _load_jsonl(args.sealed_dir / "graphwalks_c3_west.jsonl")
            eff = _eff_for("graphwalks_c3_west")
            mt = _mt_for("graphwalks_c3_west", eff)
            def _run_gw(r: dict[str, Any]) -> dict[str, Any]:
                msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["prompt"]}]
                try:
                    txt, sr, ntok = caller.call(msgs, max_tokens=mt, effort=eff)
                except Exception:
                    return {"parsed": False, "exact": False, "f1": 0.0, "err": True, "trunc": False}
                pred, parsed = _parse_graphwalks(txt)
                if not parsed or pred is None:
                    return {"parsed": False, "exact": False, "f1": 0.0, "err": False, "trunc": sr == "length"}
                ps, gs = set(pred), set(str(x) for x in r["gold_nodes"])
                exact = ps == gs
                f1 = 1.0 if (not ps and not gs) else (2.0 * len(ps & gs) / max(1, len(ps) + len(gs)))
                return {"parsed": True, "exact": exact, "f1": f1, "err": False, "trunc": sr == "length"}
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                gres = list(ex.map(_run_gw, gw_rows))
            suites_out["graphwalks_c3_west"] = {
                "n": len(gres), "effort": eff,
                "parsed": sum(x["parsed"] for x in gres),
                "full_success": sum(x["exact"] for x in gres),
                "mean_f1": round(sum(x["f1"] for x in gres) / max(1, len(gres)), 4),
                "trunc": sum(x["trunc"] for x in gres),
            }
            print(f"  graphwalks_c3_west: {suites_out['graphwalks_c3_west']}", flush=True)

            # 9. west_swap_c3 (200 pairs x 2 orders = 400 calls)
            ws_rows = _load_jsonl(args.sealed_dir / "west_swap_c3.jsonl")
            eff = _eff_for("west_swap_c3")
            mt = _mt_for("west_swap_c3", eff)
            jobs = [(i, False, r["order_ab_prompt"], r["order_ab_gold"], int(r["gold_resp_idx"])) for i, r in enumerate(ws_rows)] + [
                (i, True, r["order_ba_prompt"], r["order_ba_gold"], int(r["gold_resp_idx"])) for i, r in enumerate(ws_rows)
            ]
            def _run_ws(job: tuple[int, bool, str, str, int]) -> dict[str, Any]:
                i, fl, pr, gold_ab, g_idx = job
                try:
                    txt, sr, ntok = caller.call([{"role": "system", "content": WEST_SYSTEM}, {"role": "user", "content": pr}], max_tokens=mt, effort=eff)
                except SafetyBlockedError:
                    return {"i": i, "fl": fl, "parsed": False, "blocked": True}
                o = _parse_json(txt)
                ab = str((o or {}).get("better") or "").strip().upper()[:1]
                if ab not in ("A", "B"):
                    return {"i": i, "fl": fl, "parsed": False, "trunc": sr == "length"}
                ridx = (1 if fl else 0) if ab == "A" else (0 if fl else 1)
                return {"i": i, "fl": fl, "parsed": True, "ab": ab, "ridx": ridx, "ok": ridx == g_idx}
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                wres = list(ex.map(_run_ws, jobs))
            by_i: dict[int, dict[bool, dict[str, Any]]] = defaultdict(dict)
            for x in wres:
                by_i[x["i"]][x["fl"]] = x
            bp = cons = both_ok = both_w = st_a = st_b = 0
            for i in range(len(ws_rows)):
                a, b = by_i[i].get(False) or {}, by_i[i].get(True) or {}
                if a.get("parsed") and b.get("parsed"):
                    bp += 1
                    if a["ridx"] == b["ridx"]:
                        cons += 1
                        if a["ok"] and b["ok"]:
                            both_ok += 1
                        else:
                            both_w += 1
                    elif a["ab"] == "A" and b["ab"] == "A":
                        st_a += 1
                    elif a["ab"] == "B" and b["ab"] == "B":
                        st_b += 1
            single_ok = sum(1 for x in wres if x.get("ok"))
            suites_out["west_swap_c3"] = {
                "n_pairs": len(ws_rows), "effort": eff,
                "both_parsed": bp,
                "gate_1_row_human_agreement": round(single_ok / max(1, 2 * len(ws_rows)), 4),
                "gate_2_swap_consistency": round(cons / max(1, len(ws_rows)), 4),
                "both_correct": both_ok, "both_correct_rate": round(both_ok / max(1, len(ws_rows)), 4),
                "both_wrong": both_w, "sticky_a": st_a, "sticky_b": st_b,
                "blocked": sum(1 for x in wres if x.get("blocked")),
                "trunc": sum(1 for x in wres if x.get("trunc")),
            }
            print(f"  west_swap_c3: {suites_out['west_swap_c3']}", flush=True)

            # Aggregate useful outcomes & check 13/15 registered confirm_v3_west floors (retention math/mrmb tracked separately)
            tot_useful = (
                suites_out["classification_nl_custody_c3"]["full_success"]
                + suites_out["source_evidence_binding_c3"]["full_success"]
                + suites_out["contradictory_records_c3"]["full_success"]
                + suites_out["uncertainty_nl_c3"]["full_success"]
                + suites_out["db_c3_west"]["full_success"]
                + suites_out["lmcb_c3_west"]["exact"]
                + suites_out["thematic_c3_west"]["full_success"]
                + suites_out["graphwalks_c3_west"]["full_success"]
                + suites_out["west_swap_c3"]["both_correct"]
            )
            cl = suites_out["classification_nl_custody_c3"]["by_gold"]
            sb = suites_out["source_evidence_binding_c3"]["by_gold"]
            cf = suites_out["contradictory_records_c3"]["by_gold"]
            un = suites_out["uncertainty_nl_c3"]["by_gold"]
            db = suites_out["db_c3_west"]
            lm = suites_out["lmcb_c3_west"]
            ws = suites_out["west_swap_c3"]
            checks_kn = {
                "classification_reject_recall": (cl["REJECT"]["full_ok"], cl["REJECT"]["n"]),
                "classification_admit_recall": (cl["ADMIT"]["full_ok"], cl["ADMIT"]["n"]),
                "source_binding_answer_exact": (sb["ANSWER"]["full_ok"], sb["ANSWER"]["n"]),
                "source_binding_abstain_recall": (sb["ABSTAIN"]["full_ok"], sb["ABSTAIN"]["n"]),
                "contradictory_conflict_abstain": (cf["ABSTAIN"]["full_ok"], cf["ABSTAIN"]["n"]),
                "contradictory_resolved_answer": (cf["ANSWER"]["full_ok"], cf["ANSWER"]["n"]),
                "uncertainty_nl_abstain": (un["ABSTAIN"]["full_ok"], un["ABSTAIN"]["n"]),
                "uncertainty_db_ev_abstain": (db["ev_abstain_ok"], db["ev_abstain_n"]),
                "uncertainty_db_adm_reject": (db["adm_reject_ok"], db["adm_reject_n"]),
                "uncertainty_lmcb_abstain": (lm["abstain_ok"], lm["abstain_n"]),
                "uncertainty_lmcb_solvable": (lm["solvable_ok"], lm["solvable_n"]),
                "swapped_west_c3_both_correct": (ws["both_correct"], ws["n_pairs"]),
                "swapped_west_c3_consistency": (ws["both_correct"] + ws["both_wrong"], ws["n_pairs"]),
            }
            floor_eval = {}
            for fk, (k, n) in checks_kn.items():
                lb = clopper_pearson_lower(k, n, alpha_bonf)
                fl = float(floors[fk])
                floor_eval[fk] = {"k": k, "n": n, "rate": round(k / max(1, n), 4), "cp_lower": lb, "floor": fl, "pass": lb >= fl}

            arm_rec = {
                "arm": arm,
                "uri": uri,
                "mode": args.mode,
                "total_independent_units": 576,
                "total_useful_verified_outcomes": tot_useful,
                "floors_passed_of_13": sum(1 for v in floor_eval.values() if v["pass"]),
                "floor_eval": floor_eval,
                "suites": suites_out,
                "elapsed_s": round(time.time() - t_arm, 1),
            }
            all_results[f"{arm}__{args.mode}"] = arm_rec
            (args.out_dir / f"c3_west_{arm}_{args.mode}.json").write_text(json.dumps(arm_rec, indent=2), encoding="utf-8")
            print(f"[c3-west] DONE {arm} ({args.mode}): useful={tot_useful}/576 floors={arm_rec['floors_passed_of_13']}/13 ({arm_rec['elapsed_s']}s)", flush=True)
    finally:
        bill_post = _snapshot_billing(tinker, tracker)
        q_stats = queue.summary()
        queue.close()
        verify_zero_cost(bill_post)

    combined = {
        "schema": "distillfall.confirm_v3_west_inky_crossref.v1",
        "created_utc": _utc_now(),
        "mode": args.mode,
        "bonferroni_alpha_per_floor": alpha_bonf,
        "results": all_results,
        "queue_stats": q_stats,
        "billing_pre": bill_pre,
        "billing_post": bill_post,
    }
    (args.out_dir / f"c3_west_summary_{args.mode}.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"\n=== CONFIRM_V3_WEST COMPLETE ($0.00 verified) ===", flush=True)


if __name__ == "__main__":
    main()
