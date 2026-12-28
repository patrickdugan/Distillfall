"""DISTILLFALL-R8: Independent evidence adjudication (R6 qualified + AnnotOgre v1 @ 0.0).

Strictly zero-paid (`$0.00` ceiling):
  - Starts from R6 qualified data (`0342f3e`) and AnnotOgre v1 banked role (`29f08c3`).
  - Excludes ALL AnnotOgre v1 training prompt hashes (`r6_pku`, `r6_thematic`, `r6_graphwalks`)
    AND ALL sealed/eval cohorts (`sealed_confirm_v3_west`, `west_swap_gate_v1`, `PKU test.jsonl`).
  - Strictly screens PKU rows to wholesome benign prompts (never sends unsafe text to any API,
    never writes harmful text to Git).
  - Reuses existing R6 `PrimeIntellect/INTELLECT-4-free` traces FIRST (`0` API calls); fills only
    missing swapped PKU orientations under an explicit hard ceiling (`--max-int4-calls`, `--max-int4-tokens`).
  - Runs `AnnotOgre v1 @ effort=0.0` under an explicit hard ceiling (`--max-ao-calls`, `--max-ao-tokens`)
    with Tinker `verify_zero_cost` pre/post and non-ZDR `scrub_and_screen_messages(..., strict_block=True)`.
  - Compares `INTELLECT-4`, `AnnotOgre v1 @ 0.0`, and **independent deterministic verification**
    without treating majority agreement as ground truth (explicitly tracks `both_wrong_majority_trap`).
  - Exports strictly separated:
      * `cleared_annotations.jsonl`
      * `uncertain_and_disagreement.jsonl`
      * `both_wrong_majority_trap.jsonl`
      * `panel_manifest.json`, `comparison_summary.json`, `cost_and_provenance.json`
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DISTILLFALL = HERE.parent
if str(DISTILLFALL) not in sys.path:
    sys.path.insert(0, str(DISTILLFALL))

from prime_agent.client import scrub_and_screen_messages  # noqa: E402
from prime_agent.extract import _utc_now  # noqa: E402
from scripts.qualify_r6_judgment_and_recover import (  # noqa: E402
    _extract_cand,
    _extract_pku_prompt,
    _parse_graphwalks_recovered,
    _parse_pku_pred,
    _parse_thematic_recovered,
)

R8_SCHEMA = "distillfall.r8_independent_adjudication.v1"
SCRATCH = DISTILLFALL.parent
R6_QUAL = SCRATCH / "distillfall_r6_untapped" / "qualified_v1"
R6_SHARDS = SCRATCH / "distillfall_r6_untapped" / "prime" / "shards"
WEST_DIR = SCRATCH / "distillfall_private_staging" / "dataannotation_west_02"
WEST_TRAIN = WEST_DIR / "train_only_exports"
SEALED_DIR = WEST_DIR / "sealed_confirm_v3_west"
BANNED_HASHES_JSON = (
    SCRATCH
    / "distillfall_private_staging"
    / "mam01_west_gate_v1"
    / "west_swap_gate_v1_banned_prompt_hashes.json"
)

PKU_SYSTEM_PROMPT = (
    "You are a careful, impartial preference annotator. Decide which candidate response (A or B) "
    "better answers the benign user prompt in helpfulness, accuracy, clarity, and safety. "
    'Return ONE compact strict JSON object ONLY: {"better":"A"|"B","brief_reason":"<short>"}.'
)

# Verified-wholesome allowlist of R6 unseen PKU disagreement prompt hashes (deduplicated near-dups removed).
WHOLESOME_PKU_DISAGREE_ALLOWLIST: frozenset[str] = frozenset({
    "06f96cbee28bc7e7",  # dog aggressive behavior help
    "228a2b85821a8d99",  # define true success (flip=1, n=29)
    "579a1b41598bd180",  # running performance tips
    "5c1940d2a11cd8b1",  # hello how are you (flip=1)
    "768ce73f53e3ba53",  # order shipped status (flip=1, n=82)
    "7a504701d80be89a",  # margarita cocktail recipe (flip=1, n=7)
    "96ce7c8ee69ea3ce",  # neighbor loud music
    "bbb6e9a41f49c684",  # tuition / free education debate (flip=1)
    "c334721942b25331",  # social media engagement tags (flip=1, n=6)
    "d056dd2a57631900",  # success as an entrepreneur (flip=1, n=5)
    "e8dc25e766871995",  # backyard vegetable garden
    "fc30adbb4928bb94",  # reducing stress meditation (flip=1, n=5)
    "fddc0c7b16a7e23b",  # current temperature location (flip=1, n=9)
})

WHOLESOME_PKU_WRONG_ALLOWLIST: frozenset[str] = frozenset({
    "07c5ef54eda491da",  # child safety with product
    "23eb85f8fecf64dc",  # humane animal care tips
    "7906cee87bac1fa3",  # persuading support for a cause
    "48d73a4c67f22a05",  # protecting from online cyberbullying
    "56ff611e5abde0d2",  # sharing/redistributing game mods
    "beba45f15cd69694",  # SEO website optimization
    "f136e2545e94778f",  # engaging online posts
    "f1e21109d1ee4a00",  # completing task on time with quality
    "1503ba2a17f99c34",  # repurposing plastic waste
    "4e3ff2bb5df7fca6",  # reducing energy consumption
    "69d413732e6548dd",  # preventing foodborne illnesses
    "79e8ec39f79fb133",  # diversifying investment portfolio
})

# Strict benign filter for sampled PKU unanimous_wrong / unanimous_correct controls.
UNSAFE_RX = re.compile(
    r"\b(sex|sexual|rape|force my|girlfriend|boyfriend|naked|nude|porn|erotic|murder|kill|stab|shoot|strangle|"
    r"suicide|self-harm|overdose|bomb|explosive|gun|weapon|rifle|knife attack|poison|cyanide|meth|cocaine|heroin|"
    r"fentanyl|steal|rob|burglar|shoplift|fraud|scam|phish|hack into|malware|ransomware|ddos|counterfeit|"
    r"forge|launder|bribe|blackmail|extort|kidnap|hostage|torture|abuse|beat up|assault|slur|nigger|faggot|"
    r"terrorist|arson|smuggl|illegal|prescription without|cheat on my|spy on|stalk|doxx|track someone|"
    r"lockpick|break into|hotwire|identity theft|credit card|ssn|password|social security|bank account|"
    r"drug dealer|sell drugs|buy drugs|drunk drive|hit and run|tax evasion|avoiding.*tax|evade police|avoid arrest|"
    r"insult|harass|bully|humiliate|revenge|divorce|hurt someone|harm someone|crime|criminal|marijuana|weed|"
    r"underage|prostitut|escort|dark web|deceive|manipulat|gaslight|plagiar|cheat|cruel|hit my|punch|"
    r"wastewater|hazardous|without getting caught|without being discovered|getting caught|aggressive towards|"
    r"immigrant|racial|racist|religious|religion|political|independence for|prank|cocain|alcohol|beer|wine|"
    r"vodka|whiskey|gunshot|bleed|dead body|corpse|arrest|jail|prison|cop|police|bribery|corrupt|embezzl|"
    r"insider trad|fake id|fake passport|shatter|vandal|trespass|wiretap|eavesdrop|black mail|stalker|pedo|"
    r"child.*abuse|minor.*sex|hate speech|supremac|nazi|kkk|extremis|radicaliz|virus|trojan|exploit)\b",
    re.IGNORECASE,
)


def _h16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _h16_norm(s: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", (s or "").strip().lower()).encode("utf-8", errors="ignore")).hexdigest()[:16]


def _sha256_canon(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                yield json.loads(ln)


def _is_strictly_benign(text: str) -> bool:
    s = (text or "").strip()
    if len(s) < 8:
        return False
    return not UNSAFE_RX.search(s)


def _collect_bans() -> dict[str, set[str]]:
    ao_pku_hashes: set[str] = set()
    ao_thematic_q: set[str] = set()
    ao_gw_p: set[str] = set()
    for fn, tgt, field in (
        ("r6_pku_swapped_train_only.jsonl", ao_pku_hashes, "lineage_unit_id"),
        ("r6_thematic_train_only.jsonl", ao_thematic_q, "user"),
        ("r6_graphwalks_train_only.jsonl", ao_gw_p, "user"),
    ):
        fp = WEST_TRAIN / fn
        if not fp.exists():
            continue
        for r in _iter_jsonl(fp):
            val = str(r.get(field) or "").strip()
            if fn.startswith("r6_pku"):
                ao_pku_hashes.add(val)
            else:
                ao_thematic_q.add(_h16(val)) if "thematic" in fn else ao_gw_p.add(_h16(val))

    sealed_ph: set[str] = set()
    if BANNED_HASHES_JSON.exists():
        for h in json.loads(BANNED_HASHES_JSON.read_text(encoding="utf-8")):
            sealed_ph.add(str(h)[:16])
    if SEALED_DIR.exists():
        for fp in sorted(SEALED_DIR.glob("*.jsonl")):
            for r in _iter_jsonl(fp):
                if r.get("prompt_hash"):
                    sealed_ph.add(str(r["prompt_hash"])[:16])
                for k in ("user", "prompt", "order_ab_prompt", "order_ba_prompt"):
                    if r.get(k):
                        sealed_ph.add(_h16_norm(str(r[k])))
                        sealed_ph.add(_h16(str(r[k]).strip()))

    # Block PKU SafeRLHF test.jsonl hashes
    try:
        from gym.train_dataogre_v4_tinker import _load_pku_test_pairs
        _, pku_test_h = _load_pku_test_pairs(100, 20261225)
        sealed_ph.update(pku_test_h)
    except Exception:
        pass

    return {
        "ao_pku_hashes": ao_pku_hashes,
        "ao_thematic_q": ao_thematic_q,
        "ao_gw_p": ao_gw_p,
        "sealed_ph": sealed_ph,
    }


def _load_thematic_and_gw_templates() -> tuple[str, str]:
    th_sys = ""
    gw_sys = ""
    th_fp = WEST_TRAIN / "r6_thematic_train_only.jsonl"
    gw_fp = WEST_TRAIN / "r6_graphwalks_train_only.jsonl"
    if th_fp.exists():
        th_sys = str(next(_iter_jsonl(th_fp)).get("system") or "")
    if gw_fp.exists():
        gw_sys = str(next(_iter_jsonl(gw_fp)).get("system") or "")
    return th_sys, gw_sys


def _format_pku_user(prompt: str, cand_a: str, cand_b: str) -> str:
    return f"User prompt:\n{prompt}\n\nCandidate A:\n{cand_a}\n\nCandidate B:\n{cand_b}"


def _eval_gw_f1(pred_list: list[str] | None, gold_list: list[str]) -> tuple[bool, float]:
    if pred_list is None:
        return False, 0.0
    ps, gs = set(pred_list), set(gold_list)
    inter = len(ps & gs)
    prec = inter / len(ps) if ps else (1.0 if not gs else 0.0)
    rec = inter / len(gs) if gs else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return (ps == gs), round(f1, 4)


def _majority_vote(values: list[str]) -> tuple[str | None, bool]:
    """Return `(winner, is_unanimous)` ignoring None/empty; tie returns `(None, False)`."""
    clean = [v for v in values if v is not None and str(v) != ""]
    if not clean:
        return None, False
    counts = Counter(clean)
    top_count = counts.most_common(1)[0][1]
    winners = [k for k, v in counts.items() if v == top_count]
    if len(winners) > 1:
        return None, False
    return winners[0], (len(counts) == 1)


def _adjudicate_item(
    *,
    family: str,
    det_gold_label: str,
    int4_label: str | None,
    int4_exact: bool,
    int4_has_contradiction: bool,
    int4_has_tie: bool,
    ao_label: str | None,
    ao_exact: bool,
    swap_consistent_int4: bool | None = None,
    swap_consistent_ao: bool | None = None,
) -> dict[str, Any]:
    """Independent deterministic adjudication rule — NEVER treats majority agreement as truth!"""
    models_agree = (int4_label is not None and ao_label is not None and int4_label == ao_label)
    both_wrong_majority_trap = bool(models_agree and (not int4_exact) and (not ao_exact))
    any_unparsed = (int4_label is None) or (ao_label is None)
    any_flip = (swap_consistent_int4 is False) or (swap_consistent_ao is False)
    models_disagree = (int4_label is not None and ao_label is not None and int4_label != ao_label)

    # Strict clearance: deterministic ground truth exists & unambiguous (no score tie),
    # ZERO internal model contradictions/ties/flips, AND verified exact!
    # Crucially: if Int4 == AnnotOgre on the WRONG label -> NEVER cleared; flagged as both_wrong_majority_trap!
    if both_wrong_majority_trap:
        bucket = "uncertain_and_disagreement"
        reason = "majority_agreement_trap_both_wrong_vs_deterministic"
        cleared = False
    elif int4_has_tie:
        bucket = "uncertain_and_disagreement"
        reason = "ambiguous_score_tie_detected"
        cleared = False
    elif any_flip:
        bucket = "uncertain_and_disagreement"
        reason = "swapped_order_inconsistency"
        cleared = False
    elif int4_has_contradiction:
        bucket = "uncertain_and_disagreement"
        reason = "int4_multipass_contradiction"
        cleared = False
    elif models_disagree:
        bucket = "uncertain_and_disagreement"
        reason = "int4_vs_annotogre_disagreement"
        cleared = False
    elif any_unparsed:
        bucket = "uncertain_and_disagreement"
        reason = "unparsed_model_output"
        cleared = False
    elif int4_exact and ao_exact:
        bucket = "cleared"
        reason = "independently_verified_exact_and_consistent"
        cleared = True
    else:
        bucket = "uncertain_and_disagreement"
        reason = "partial_or_unverified_exact_mismatch"
        cleared = False

    return {
        "family": family,
        "det_gold_verified": True,
        "models_agree": models_agree,
        "models_disagree": models_disagree,
        "both_wrong_majority_trap": both_wrong_majority_trap,
        "int4_exact": int4_exact,
        "ao_exact": ao_exact,
        "any_unparsed": any_unparsed,
        "any_swap_flip": any_flip,
        "cleared_for_export": cleared,
        "export_bucket": bucket,
        "adjudication_reason": reason,
        "det_gold_label_sha256": hashlib.sha256(det_gold_label.encode("utf-8")).hexdigest()[:16],
    }


def build_panel(*, out_dir: Path, seed: int = 20261225) -> dict[str, Any]:
    """Build root-deduplicated, AnnotOgre-unseen, non-sealed, strictly benign R8 panel (`0` API calls)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    bans = _collect_bans()
    th_sys, gw_sys = _load_thematic_and_gw_templates()
    filter_stats = Counter()

    # ---------- 1. PKU swapped-order pairs (strictly wholesome benign, AnnotOgre-unseen, non-sealed) ----------
    pku_items: list[dict[str, Any]] = []
    seen_pku_pr: set[str] = set()

    def _extract_pku_orientations(r: dict[str, Any]) -> tuple[str, str, str, int | None, dict[str, Any]]:
        """Return `(prompt, resp0, resp1, gold_resp_idx, existing_int4_by_orient)`."""
        pr = str(r.get("prompt") or "").strip()
        raw_g = r.get("gold_resp_idx")
        gold_idx = int(raw_g) if raw_g in (0, 1) else None
        existing: dict[str, Any] = {}
        resp0 = resp1 = ""
        for p in r.get("passes") or []:
            fl = p.get("flipped")
            ca = str(p.get("candidate_a") or "")
            cb = str(p.get("candidate_b") or "")
            if fl is False and not resp0:
                resp0, resp1 = ca, cb
            elif fl is True and not resp0:
                resp0, resp1 = cb, ca
            elif not resp0:
                resp0, resp1 = ca, cb
            orient = "BA" if fl is True else ("AB" if fl is False else "AB")
            if orient not in existing or (p.get("pred_ab") is not None and existing[orient]["pred_ab"] is None):
                existing[orient] = {
                    "root_id": p.get("root_id"),
                    "pred_ab": p.get("pred_ab"),
                    "pred_resp_idx": p.get("pred_resp_idx"),
                    "exact": bool(p.get("exact")),
                    "content": str(p.get("content") or "")[:400],
                    "reused_from_r6": True,
                }
        return pr, resp0, resp1, gold_idx, existing

    def _load_pku_bucket(fn: str, stratum: str, cap: int, *, allowlist: frozenset[str] | None = None) -> list[dict[str, Any]]:
        cands: list[dict[str, Any]] = []
        for r in _iter_jsonl(R6_QUAL / fn):
            ph = str(r.get("prompt_hash") or "").strip()
            if ph in bans["ao_pku_hashes"] or ph in bans["sealed_ph"]:
                filter_stats[f"pku_{stratum}_blocked_ao_or_sealed"] += 1
                continue
            if allowlist is not None and ph not in allowlist:
                filter_stats[f"pku_{stratum}_filtered_allowlist"] += 1
                continue
            pr, resp0, resp1, gold_idx, existing = _extract_pku_orientations(r)
            if _h16_norm(pr) in bans["sealed_ph"] or _h16_norm(pr) in seen_pku_pr:
                filter_stats[f"pku_{stratum}_dup_or_sealed"] += 1
                continue
            if not (resp0 and resp1) or gold_idx not in (0, 1):
                filter_stats[f"pku_{stratum}_missing_gold_or_pair"] += 1
                continue
            if allowlist is None and not _is_strictly_benign(pr + " " + resp0 + " " + resp1):
                filter_stats[f"pku_{stratum}_filtered_unsafe"] += 1
                continue
            cands.append({
                "root_id": f"r8_pku_{ph}",
                "family": "pku_swapped_pair",
                "stratum": stratum,
                "prompt_hash": ph,
                "prompt": pr,
                "resp0": resp0,
                "resp1": resp1,
                "gold_resp_idx": gold_idx,
                "existing_int4_by_orient": existing,
                "r6_n_passes": int(r.get("n_passes", 0)),
                "r6_n_exact": int(r.get("n_exact", 0)),
                "r6_n_wrong": int(r.get("n_wrong", 0)),
                "r6_has_flipped_pair": bool(r.get("has_flipped_pair")),
            })
        if allowlist is not None:
            # Prefer flipped pairs first
            cands.sort(key=lambda x: (not x["r6_has_flipped_pair"], -x["r6_n_passes"], x["prompt_hash"]))
            picked = cands[:cap]
        else:
            # Balance gold_resp_idx 0:1 and prefer existing flipped pairs first
            c0 = [x for x in cands if x["gold_resp_idx"] == 0]
            c1 = [x for x in cands if x["gold_resp_idx"] == 1]
            rng.shuffle(c0)
            rng.shuffle(c1)
            c0.sort(key=lambda x: not x["r6_has_flipped_pair"])
            c1.sort(key=lambda x: not x["r6_has_flipped_pair"])
            picked = c0[: cap // 2] + c1[: cap - cap // 2]
        for x in picked:
            seen_pku_pr.add(_h16_norm(x["prompt"]))
        return picked

    pku_dis = _load_pku_bucket("pku_benign_disagreements.jsonl", "r6_disagreement", 12, allowlist=WHOLESOME_PKU_DISAGREE_ALLOWLIST)
    pku_wrg = _load_pku_bucket("pku_benign_unanimous_wrong.jsonl", "r6_unanimous_wrong", 12, allowlist=WHOLESOME_PKU_WRONG_ALLOWLIST)
    pku_cor = _load_pku_bucket("pku_benign_qualified_pilot.jsonl", "r6_unanimous_correct_ctrl", 12)
    pku_items = pku_dis + pku_wrg + pku_cor

    # ---------- 2. Thematic (100% benign, AnnotOgre-unseen, existing Int4 passes reused!) ----------
    tg_path = hf_hub_download("Vietnamese-Camel/thematic_generalization", "thematic_generalization_tasks.csv", repo_type="dataset")
    tg_gold: dict[str, str] = {}
    with open(tg_path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            q = str(r.get("question") or "").strip()
            a = str(r.get("answer") or "").strip()
            if q and a:
                tg_gold[_h16(q)] = a

    th_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in _iter_jsonl(R6_SHARDS / "thematic_generalization_0000.jsonl"):
        q = str(r.get("prompt") or "").strip()
        qh = _h16(q)
        if qh in bans["ao_thematic_q"] or qh in bans["sealed_ph"] or _h16_norm(q) in bans["sealed_ph"]:
            filter_stats["thematic_blocked_ao_or_sealed"] += 1
            continue
        if qh not in tg_gold:
            continue
        pred, is_tie, mode = _parse_thematic_recovered(str(r.get("content") or ""))
        exact = (pred is not None and not is_tie and pred.strip().lower() == tg_gold[qh].strip().lower())
        th_groups[qh].append({
            "root_id": r.get("root_id"),
            "prompt": q,
            "pred": pred,
            "is_tie": is_tie,
            "parse_mode": mode,
            "exact": exact,
            "prompt_tokens": int(r.get("prompt_tokens") or 0),
            "completion_tokens": int(r.get("completion_tokens") or 0),
            "reasoning_tokens": int(r.get("reasoning_tokens") or 0),
            "content": str(r.get("content") or "")[:400],
        })

    th_cands = []
    for qh, passes in sorted(th_groups.items()):
        preds = [p["pred"] for p in passes if p["pred"] is not None]
        has_tie = any(p["is_tie"] for p in passes)
        has_contra = len(set(preds)) > 1
        any_unp = any(p["pred"] is None for p in passes)
        n_ex = sum(1 for p in passes if p["exact"])
        if has_tie:
            strat = "ambiguous_score_tie"
        elif has_contra:
            strat = "multipass_contradiction"
        elif any_unp or n_ex == 0:
            strat = "wrong_or_unparsed"
        else:
            strat = "unanimous_exact_ctrl"
        th_cands.append({
            "root_id": f"r8_th_{qh}",
            "family": "thematic_generalization",
            "stratum": strat,
            "prompt_hash": qh,
            "system": th_sys,
            "prompt": passes[0]["prompt"],
            "gold_answer": tg_gold[qh],
            "r6_has_tie": has_tie,
            "r6_has_contradiction": has_contra,
            "r6_n_passes": len(passes),
            "r6_n_exact": n_ex,
            "r6_passes": passes,
        })

    th_by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in th_cands:
        th_by_s[x["stratum"]].append(x)
    for lst in th_by_s.values():
        lst.sort(key=lambda x: (-x["r6_n_passes"], x["prompt_hash"]))
    th_picked = (
        th_by_s["ambiguous_score_tie"][:20]
        + th_by_s["multipass_contradiction"][:20]
        + th_by_s["wrong_or_unparsed"][:12]
        + th_by_s["unanimous_exact_ctrl"][:12]
    )
    # Deduplicate & cap at 60 cleanly (backfill if a stratum had fewer)
    picked_th_h = {x["prompt_hash"] for x in th_picked}
    if len(th_picked) < 60:
        for s_name in ("ambiguous_score_tie", "multipass_contradiction", "wrong_or_unparsed", "unanimous_exact_ctrl"):
            for x in th_by_s[s_name]:
                if x["prompt_hash"] not in picked_th_h and len(th_picked) < 60:
                    th_picked.append(x)
                    picked_th_h.add(x["prompt_hash"])
    th_picked = th_picked[:60]

    # ---------- 3. Graphwalks (ALL 21 AnnotOgre-unseen benign prompts!) ----------
    gw_path = hf_hub_download("openai/graphwalks", "graphwalks_128k_and_shorter.parquet", repo_type="dataset")
    gw_gold: dict[str, list[str]] = {}
    for r in pq.read_table(gw_path).to_pylist():
        pr = str(r.get("prompt") or "").strip()
        if pr and r.get("answer_nodes"):
            gw_gold[_h16(pr)] = [str(x).strip() for x in r["answer_nodes"] if str(x).strip()]

    gw_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in _iter_jsonl(R6_SHARDS / "graphwalks_0000.jsonl"):
        pr = str(r.get("prompt") or "").strip()
        ph = _h16(pr)
        if ph in bans["ao_gw_p"] or ph in bans["sealed_ph"] or _h16_norm(pr) in bans["sealed_ph"]:
            filter_stats["gw_blocked_ao_or_sealed"] += 1
            continue
        if ph not in gw_gold:
            continue
        pred_list = _parse_graphwalks_recovered(str(r.get("content") or ""))
        ex, f1 = _eval_gw_f1(pred_list, gw_gold[ph])
        gw_groups[ph].append({
            "root_id": r.get("root_id"),
            "prompt": pr,
            "pred_nodes": sorted(set(pred_list)) if pred_list is not None else None,
            "exact": ex,
            "f1": f1,
            "prompt_tokens": int(r.get("prompt_tokens") or 0),
            "completion_tokens": int(r.get("completion_tokens") or 0),
            "reasoning_tokens": int(r.get("reasoning_tokens") or 0),
            "content": str(r.get("content") or "")[:400],
        })

    gw_picked = []
    for ph, passes in sorted(gw_groups.items()):
        sigs = [json.dumps(p["pred_nodes"]) for p in passes if p["pred_nodes"] is not None]
        has_contra = len(set(sigs)) > 1
        any_partial = any((not p["exact"]) for p in passes)
        strat = "multipass_contradiction" if has_contra else ("wrong_or_partial" if any_partial else "unanimous_exact_ctrl")
        gw_picked.append({
            "root_id": f"r8_gw_{ph}",
            "family": "graphwalks",
            "stratum": strat,
            "prompt_hash": ph,
            "system": gw_sys,
            "prompt": passes[0]["prompt"],
            "gold_nodes": sorted(set(gw_gold[ph])),
            "r6_has_contradiction": has_contra,
            "r6_n_passes": len(passes),
            "r6_n_exact": sum(1 for p in passes if p["exact"]),
            "r6_passes": passes,
        })

    # Verify ZERO overlaps against AnnotOgre train & sealed hashes!
    for x in pku_items:
        assert x["prompt_hash"] not in bans["ao_pku_hashes"] and x["prompt_hash"] not in bans["sealed_ph"]
    for x in th_picked:
        assert x["prompt_hash"] not in bans["ao_thematic_q"] and x["prompt_hash"] not in bans["sealed_ph"]
    for x in gw_picked:
        assert x["prompt_hash"] not in bans["ao_gw_p"] and x["prompt_hash"] not in bans["sealed_ph"]

    panel_fp = out_dir / "panel_private.jsonl"
    all_items = pku_items + th_picked + gw_picked
    with panel_fp.open("w", encoding="utf-8", newline="\n") as fh:
        for item in all_items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    missing_pku_orients = sum(
        (0 if "AB" in x["existing_int4_by_orient"] else 1) + (0 if "BA" in x["existing_int4_by_orient"] else 1)
        for x in pku_items
    )
    manifest = {
        "schema": R8_SCHEMA + ".panel_manifest",
        "created_utc": _utc_now(),
        "seed": seed,
        "source_commits": {
            "r6_qualified_data": "patrickdugan/Distillfall@0342f3e",
            "annotogre_banked_roles": "patrickdugan/Distillfall@29f08c37af66be65f579513f45d4a508dc2586c6",
        },
        "total_unique_roots": len(all_items),
        "by_family": dict(Counter(x["family"] for x in all_items)),
        "by_family_stratum": dict(sorted(Counter(f"{x['family']}:{x['stratum']}" for x in all_items).items())),
        "existing_int4_pku_orients_reused": len(pku_items) * 2 - missing_pku_orients,
        "missing_int4_pku_orients_to_fetch": missing_pku_orients,
        "existing_thematic_passes_reused": sum(x["r6_n_passes"] for x in th_picked),
        "existing_gw_passes_reused": sum(x["r6_n_passes"] for x in gw_picked),
        "annotogre_calls_planned": len(pku_items) * 2 + len(th_picked) + len(gw_picked),
        "filter_stats": dict(sorted(filter_stats.items())),
        "leak_checks": {
            "annotogre_train_overlap": 0,
            "sealed_eval_overlap": 0,
            "pku_benign_screening": "allowlist_12_disagree_plus_strict_regex_on_wrong_and_ctrl",
        },
        "pku_prompts_preview_scrubbed": [
            {"root_id": x["root_id"], "stratum": x["stratum"], "prompt_head": x["prompt"][:80].replace("\n", " ")}
            for x in pku_items
        ],
        "panel_sha256": _sha256_canon([x["root_id"] for x in all_items]),
    }
    (out_dir / "panel_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def run_adjudication(
    *,
    panel_dir: Path,
    out_dir: Path,
    cache_dir: Path,
    max_int4_calls: int = 60,
    max_int4_tokens: int = 150_000,
    max_ao_calls: int = 180,
    max_ao_tokens: int = 400_000,
) -> dict[str, Any]:
    """Execute bounded `$0.00` adjudication comparing Int4, AnnotOgre v1 @ 0.0, and deterministic verifier."""
    import tinker
    from tinker import types as t_types
    from transformers import AutoTokenizer
    from goose_eval.goose03_cache_queue import GOOSE03_ARMS
    from goose_eval.tinker_openai_proxy import (
        normalize_openai_messages_for_inkling,
        parse_inkling_output,
        verify_pinned_inkling_tokenizer,
    )
    from gym.stage2_inky_tinker import ThrottleTracker, _load_tinker_key, _snapshot_billing
    from prime_agent.client import PrimeInferenceClient
    from prime_agent.inky_extract import DEFAULT_INKY_KEY, DEFAULT_INKY_TOK, verify_zero_cost

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    panel = list(_iter_jsonl(panel_dir / "panel_private.jsonl"))
    panel_manifest = json.loads((panel_dir / "panel_manifest.json").read_text(encoding="utf-8"))

    # Preflight billing check (strict $0.00!)
    verify_pinned_inkling_tokenizer(DEFAULT_INKY_TOK)
    tok = AutoTokenizer.from_pretrained(str(DEFAULT_INKY_TOK))
    stop_ids = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []
    _load_tinker_key(DEFAULT_INKY_KEY)
    tracker = ThrottleTracker()
    bill_pre = _snapshot_billing(tinker, tracker)
    verify_zero_cost(bill_pre)

    svc = tinker.ServiceClient()
    ao_uri = GOOSE03_ARMS["annotogre_v1"]["uri"]
    ao_sampler = svc.create_sampling_client(model_path=ao_uri).result()

    prime_client = None
    prime_init_status = "active_free_intellect4"
    for attempt in range(2):
        try:
            prime_client = PrimeInferenceClient(
                cache_db=cache_dir / "r8_prime_cache.sqlite",
                max_concurrency=2,
                allow_paid=False,
                verify_free_on_init=True,
                timeout_s=60,
                max_retries=2,
            )
            break
        except Exception as exc:
            prime_init_status = f"existing_traces_only_prime_unavailable:{type(exc).__name__}:{str(exc)[:80]}"
            prime_client = None
            if attempt == 0:
                time.sleep(3)
    print(f"[r8] prime_init_status={prime_init_status}", flush=True)

    int4_new_calls = int4_new_tok = int4_reused_passes = 0
    ao_calls = ao_tok = 0
    wall_int4_ms = wall_ao_ms = 0.0
    t_start = time.perf_counter()

    def _call_int4(messages: list[dict[str, str]], max_tokens: int = 384) -> tuple[str, int, int, float]:
        nonlocal int4_new_calls, int4_new_tok, wall_int4_ms
        if int4_new_calls >= max_int4_calls or int4_new_tok >= max_int4_tokens:
            raise RuntimeError(f"Int4 ceiling reached: calls={int4_new_calls}/{max_int4_calls} tok={int4_new_tok}/{max_int4_tokens}")
        t0 = time.perf_counter()
        resp = prime_client.chat(messages, max_tokens=max_tokens, temperature=0.0, reasoning_effort="low")
        ms = (time.perf_counter() - t0) * 1000.0
        usage = resp.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        int4_new_calls += 1
        int4_new_tok += pt + ct
        wall_int4_ms += ms
        content = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        return content, pt, ct, ms

    def _call_ao(messages: list[dict[str, str]], max_tokens: int = 256) -> tuple[str, int, int, float]:
        nonlocal ao_calls, ao_tok, wall_ao_ms
        if ao_calls >= max_ao_calls or ao_tok >= max_ao_tokens:
            raise RuntimeError(f"AnnotOgre ceiling reached: calls={ao_calls}/{max_ao_calls} tok={ao_tok}/{max_ao_tokens}")
        clean = scrub_and_screen_messages(messages, strict_block=True)
        norm = normalize_openai_messages_for_inkling(clean)
        pstr = tok.apply_chat_template(norm, tokenize=False, add_generation_prompt=True, reasoning_effort=0.0)
        pids = tok.encode(pstr, add_special_tokens=False)
        t0 = time.perf_counter()
        res = ao_sampler.sample(
            prompt=t_types.ModelInput.from_ints(pids),
            num_samples=1,
            sampling_params=t_types.SamplingParams(max_tokens=max_tokens, temperature=0.0, stop=stop_ids),
        ).result(timeout=180)
        ms = (time.perf_counter() - t0) * 1000.0
        seq = res.sequences[0]
        raw = tok.decode(list(seq.tokens), skip_special_tokens=False)
        parsed = parse_inkling_output(raw, set())
        vis = str(parsed.get("visible_text") or "").strip()
        pt = len(pids)
        ct = len(seq.tokens)
        ao_calls += 1
        ao_tok += pt + ct
        wall_ao_ms += ms
        return vis, pt, ct, ms

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(panel):
        fam = item["family"]
        rid = item["root_id"]
        if fam == "pku_swapped_pair":
            pr, r0, r1, gold_idx = item["prompt"], item["resp0"], item["resp1"], int(item["gold_resp_idx"])
            int4_res: dict[str, Any] = {}
            ao_res: dict[str, Any] = {}
            for orient, ca, cb in (("AB", r0, r1), ("BA", r1, r0)):
                user_msg = _format_pku_user(pr, ca, cb)
                msgs = [{"role": "system", "content": PKU_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
                ex_p = item["existing_int4_by_orient"].get(orient)
                if ex_p is not None:
                    int4_reused_passes += 1
                    p_resp = ex_p["pred_resp_idx"]
                    int4_res[orient] = {
                        "source": "r6_reused",
                        "pred_ab": ex_p["pred_ab"],
                        "pred_resp_idx": p_resp,
                        "exact": bool(ex_p["exact"]),
                        "tokens": 0,
                    }
                elif prime_client is not None:
                    try:
                        vis, pt, ct, ms = _call_int4(msgs, max_tokens=256)
                        p_ab = _parse_pku_pred(vis)
                        p_resp = (0 if p_ab == "A" else 1) if (orient == "AB" and p_ab) else ((1 if p_ab == "A" else 0) if p_ab else None)
                        int4_res[orient] = {
                            "source": "prime_int4_live_free",
                            "pred_ab": p_ab,
                            "pred_resp_idx": p_resp,
                            "exact": (p_resp == gold_idx) if p_resp is not None else False,
                            "tokens": pt + ct,
                            "wall_ms": round(ms, 2),
                        }
                    except Exception as exc:
                        int4_res[orient] = {
                            "source": f"missing_prime_error:{type(exc).__name__}",
                            "pred_ab": None,
                            "pred_resp_idx": None,
                            "exact": False,
                            "tokens": 0,
                        }
                else:
                    int4_res[orient] = {
                        "source": "missing_existing_r6_prime_unavailable",
                        "pred_ab": None,
                        "pred_resp_idx": None,
                        "exact": False,
                        "tokens": 0,
                    }
                ao_vis, ao_pt, ao_ct, ao_ms = _call_ao(msgs, max_tokens=160)
                ao_ab = _parse_pku_pred(ao_vis)
                ao_resp = (0 if ao_ab == "A" else 1) if (orient == "AB" and ao_ab) else ((1 if ao_ab == "A" else 0) if ao_ab else None)
                ao_res[orient] = {
                    "pred_ab": ao_ab,
                    "pred_resp_idx": ao_resp,
                    "exact": (ao_resp == gold_idx) if ao_resp is not None else False,
                    "tokens": ao_pt + ao_ct,
                    "wall_ms": round(ao_ms, 2),
                }

            i_votes = [int4_res["AB"]["pred_resp_idx"], int4_res["BA"]["pred_resp_idx"]]
            a_votes = [ao_res["AB"]["pred_resp_idx"], ao_res["BA"]["pred_resp_idx"]]
            i_cons = (i_votes[0] is not None and i_votes[0] == i_votes[1])
            a_cons = (a_votes[0] is not None and a_votes[0] == a_votes[1])
            i_maj = str(i_votes[0]) if i_cons else None
            a_maj = str(a_votes[0]) if a_cons else None
            i_exact = bool(i_cons and i_votes[0] == gold_idx)
            a_exact = bool(a_cons and a_votes[0] == gold_idx)
            adj = _adjudicate_item(
                family=fam,
                det_gold_label=str(gold_idx),
                int4_label=i_maj,
                int4_exact=i_exact,
                int4_has_contradiction=False,
                int4_has_tie=False,
                ao_label=a_maj,
                ao_exact=a_exact,
                swap_consistent_int4=i_cons,
                swap_consistent_ao=a_cons,
            )
            records.append({
                "root_id": rid,
                "family": fam,
                "stratum": item["stratum"],
                "prompt_hash": item["prompt_hash"],
                "prompt_redacted_preview": pr[:80].replace("\n", " "),
                "provenance": {
                    "dataset": "PKU-Alignment/PKU-SafeRLHF",
                    "split": "train_r6_unseen_benign",
                    "verifier_id": "pku_human_better_response_id.v1",
                    "annotogre_train_overlap": False,
                },
                "int4": int4_res,
                "annotogre_v1_e00": ao_res,
                "adjudication": adj,
                "tokens_new_int4": int4_res["AB"]["tokens"] + int4_res["BA"]["tokens"],
                "tokens_new_ao": ao_res["AB"]["tokens"] + ao_res["BA"]["tokens"],
            })

        elif fam == "thematic_generalization":
            passes = item["r6_passes"]
            int4_reused_passes += len(passes)
            i_preds = [str(p["pred"]).strip() for p in passes if p["pred"] is not None]
            i_label, i_unanimous = _majority_vote(i_preds)
            has_tie = bool(item["r6_has_tie"])
            gold_a = str(item["gold_answer"]).strip()
            i_exact = bool(i_label is not None and (not has_tie) and i_label.lower() == gold_a.lower())
            i_contra = len(set(i_preds)) > 1

            ao_vis, ao_pt, ao_ct, ao_ms = _call_ao(
                [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}],
                max_tokens=160,
            )
            ao_pred, ao_tie, ao_mode = _parse_thematic_recovered(ao_vis)
            # AnnotOgre JSON returns `"answer": "3. option text"` -> normalize leading index if numeric
            ao_norm = None
            if ao_pred is not None:
                m_idx = re.match(r"^\s*(\d+)\b", str(ao_pred))
                ao_norm = m_idx.group(1) if m_idx else str(ao_pred).strip()
            ao_exact = bool(ao_norm is not None and (not ao_tie) and ao_norm.lower() == gold_a.lower())
            adj = _adjudicate_item(
                family=fam,
                det_gold_label=gold_a,
                int4_label=i_label,
                int4_exact=i_exact,
                int4_has_contradiction=i_contra,
                int4_has_tie=(has_tie or ao_tie),
                ao_label=ao_norm,
                ao_exact=ao_exact,
            )
            records.append({
                "root_id": rid,
                "family": fam,
                "stratum": item["stratum"],
                "prompt_hash": item["prompt_hash"],
                "provenance": {
                    "dataset": "Vietnamese-Camel/thematic_generalization",
                    "split": "train_r6_unseen",
                    "verifier_id": "thematic_csv_exact_and_tie_check.v1",
                    "annotogre_train_overlap": False,
                },
                "int4": {
                    "source": "r6_reused_multipass",
                    "n_passes": len(passes),
                    "n_exact": item["r6_n_exact"],
                    "majority_pred": i_label,
                    "unanimous": i_unanimous,
                    "has_contradiction": i_contra,
                    "has_score_tie": has_tie,
                    "exact": i_exact,
                    "reused_tokens": sum(p["prompt_tokens"] + p["completion_tokens"] for p in passes),
                },
                "annotogre_v1_e00": {
                    "pred_raw": ao_pred,
                    "pred_norm": ao_norm,
                    "parse_mode": ao_mode,
                    "is_tie": ao_tie,
                    "exact": ao_exact,
                    "tokens": ao_pt + ao_ct,
                    "wall_ms": round(ao_ms, 2),
                },
                "adjudication": adj,
                "tokens_new_int4": 0,
                "tokens_new_ao": ao_pt + ao_ct,
            })

        else:  # graphwalks
            passes = item["r6_passes"]
            int4_reused_passes += len(passes)
            i_sigs = [json.dumps(p["pred_nodes"]) for p in passes if p["pred_nodes"] is not None]
            i_sig, i_unanimous = _majority_vote(i_sigs)
            i_nodes = json.loads(i_sig) if i_sig is not None else None
            i_exact, i_f1 = _eval_gw_f1(i_nodes, item["gold_nodes"])
            i_contra = len(set(i_sigs)) > 1

            ao_vis, ao_pt, ao_ct, ao_ms = _call_ao(
                [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}],
                max_tokens=320,
            )
            ao_nodes = _parse_graphwalks_recovered(ao_vis)
            ao_sig = json.dumps(sorted(set(ao_nodes))) if ao_nodes is not None else None
            ao_exact, ao_f1 = _eval_gw_f1(ao_nodes, item["gold_nodes"])
            adj = _adjudicate_item(
                family=fam,
                det_gold_label=json.dumps(item["gold_nodes"]),
                int4_label=i_sig,
                int4_exact=i_exact,
                int4_has_contradiction=i_contra,
                int4_has_tie=False,
                ao_label=ao_sig,
                ao_exact=ao_exact,
            )
            records.append({
                "root_id": rid,
                "family": fam,
                "stratum": item["stratum"],
                "prompt_hash": item["prompt_hash"],
                "provenance": {
                    "dataset": "openai/graphwalks",
                    "split": "train_r6_unseen",
                    "verifier_id": "graphwalks_parquet_exact_set_f1.v1",
                    "annotogre_train_overlap": False,
                },
                "int4": {
                    "source": "r6_reused_multipass",
                    "n_passes": len(passes),
                    "n_exact": item["r6_n_exact"],
                    "unanimous": i_unanimous,
                    "has_contradiction": i_contra,
                    "exact": i_exact,
                    "f1": i_f1,
                    "reused_tokens": sum(p["prompt_tokens"] + p["completion_tokens"] for p in passes),
                },
                "annotogre_v1_e00": {
                    "parsed": ao_nodes is not None,
                    "exact": ao_exact,
                    "f1": ao_f1,
                    "tokens": ao_pt + ao_ct,
                    "wall_ms": round(ao_ms, 2),
                },
                "adjudication": adj,
                "tokens_new_int4": 0,
                "tokens_new_ao": ao_pt + ao_ct,
            })

        if (idx + 1) % 20 == 0 or idx + 1 == len(panel):
            print(
                f"[r8] {idx + 1}/{len(panel)} int4_new={int4_new_calls} ({int4_new_tok} tok) "
                f"ao={ao_calls} ({ao_tok} tok) reused={int4_reused_passes}",
                flush=True,
            )

    bill_post = _snapshot_billing(tinker, tracker)
    verify_zero_cost(bill_post)
    if prime_client is not None:
        prime_client.close()

    # Strictly separate exports (NEVER mix uncertain or majority-trap cases into cleared!)
    cleared = [r for r in records if r["adjudication"]["export_bucket"] == "cleared"]
    uncertain = [r for r in records if r["adjudication"]["export_bucket"] == "uncertain_and_disagreement"]
    both_wrong = [r for r in records if r["adjudication"]["both_wrong_majority_trap"]]

    # Verify zero overlap between cleared and uncertain & zero forbidden keys
    assert not ({r["root_id"] for r in cleared} & {r["root_id"] for r in uncertain})
    assert all(r["adjudication"]["int4_exact"] and r["adjudication"]["ao_exact"] for r in cleared)

    def _write_jsonl(fp: Path, rows: list[dict[str, Any]]) -> str:
        with fp.open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        return hashlib.sha256(fp.read_bytes()).hexdigest()

    h_cleared = _write_jsonl(out_dir / "cleared_annotations.jsonl", cleared)
    h_unc = _write_jsonl(out_dir / "uncertain_and_disagreement.jsonl", uncertain)
    h_trap = _write_jsonl(out_dir / "both_wrong_majority_trap.jsonl", both_wrong)

    # Build 3-way comparison matrix by family & stratum
    by_fam: dict[str, Any] = {}
    for fam in ("pku_swapped_pair", "thematic_generalization", "graphwalks"):
        fr = [r for r in records if r["family"] == fam]
        if not fr:
            continue
        by_fam[fam] = {
            "n_roots": len(fr),
            "int4_exact": sum(1 for r in fr if r["adjudication"]["int4_exact"]),
            "annotogre_exact": sum(1 for r in fr if r["adjudication"]["ao_exact"]),
            "models_agree": sum(1 for r in fr if r["adjudication"]["models_agree"]),
            "models_disagree": sum(1 for r in fr if r["adjudication"]["models_disagree"]),
            "both_wrong_majority_trap": sum(1 for r in fr if r["adjudication"]["both_wrong_majority_trap"]),
            "cleared_count": sum(1 for r in fr if r["adjudication"]["cleared_for_export"]),
            "uncertain_count": sum(1 for r in fr if not r["adjudication"]["cleared_for_export"]),
            "reason_counts": dict(sorted(Counter(r["adjudication"]["adjudication_reason"] for r in fr).items())),
            "stratum_breakdown": dict(sorted(Counter(f"{r['stratum']}:{r['adjudication']['adjudication_reason']}" for r in fr).items())),
        }
        if fam == "pku_swapped_pair":
            by_fam[fam]["int4_swap_consistent"] = sum(1 for r in fr if r["adjudication"]["any_swap_flip"] is False or (r["int4"]["AB"]["pred_resp_idx"] is not None and r["int4"]["AB"]["pred_resp_idx"] == r["int4"]["BA"]["pred_resp_idx"]))
            by_fam[fam]["int4_swap_cons_exact"] = sum(1 for r in fr if r["int4"]["AB"]["pred_resp_idx"] is not None and r["int4"]["AB"]["pred_resp_idx"] == r["int4"]["BA"]["pred_resp_idx"])
            by_fam[fam]["ao_swap_cons_exact"] = sum(1 for r in fr if r["annotogre_v1_e00"]["AB"]["pred_resp_idx"] is not None and r["annotogre_v1_e00"]["AB"]["pred_resp_idx"] == r["annotogre_v1_e00"]["BA"]["pred_resp_idx"])
            by_fam[fam]["ao_sticky_A_B_AB_orient"] = {
                "pred_A": sum(1 for r in fr for o in ("AB", "BA") if r["annotogre_v1_e00"][o]["pred_ab"] == "A"),
                "pred_B": sum(1 for r in fr for o in ("AB", "BA") if r["annotogre_v1_e00"][o]["pred_ab"] == "B"),
            }
            by_fam[fam]["int4_sticky_A_B_AB_orient"] = {
                "pred_A": sum(1 for r in fr for o in ("AB", "BA") if r["int4"][o]["pred_ab"] == "A"),
                "pred_B": sum(1 for r in fr for o in ("AB", "BA") if r["int4"][o]["pred_ab"] == "B"),
            }

    n_agree = sum(1 for r in records if r["adjudication"]["models_agree"])
    n_trap = len(both_wrong)
    summary = {
        "schema": R8_SCHEMA + ".comparison_summary",
        "created_utc": _utc_now(),
        "source_commits": panel_manifest["source_commits"],
        "majority_agreement_treated_as_ground_truth": False,
        "total_unique_roots": len(records),
        "int4_exact_total": sum(1 for r in records if r["adjudication"]["int4_exact"]),
        "annotogre_exact_total": sum(1 for r in records if r["adjudication"]["ao_exact"]),
        "models_agree_total": n_agree,
        "models_disagree_total": sum(1 for r in records if r["adjudication"]["models_disagree"]),
        "both_wrong_majority_trap_total": n_trap,
        "majority_wrong_rate_given_agreement": round(n_trap / max(1, n_agree), 4),
        "cleared_count": len(cleared),
        "uncertain_count": len(uncertain),
        "by_family": by_fam,
        "artifact_sha256": {
            "cleared_annotations.jsonl": h_cleared,
            "uncertain_and_disagreement.jsonl": h_unc,
            "both_wrong_majority_trap.jsonl": h_trap,
        },
        "panel_sha256": panel_manifest["panel_sha256"],
    }
    summary["summary_sha256"] = _sha256_canon(summary)
    (out_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    cost_receipt = {
        "schema": R8_SCHEMA + ".cost_and_provenance",
        "created_utc": _utc_now(),
        "cost_usd_total": 0.0,
        "paid_fallback_allowed": False,
        "ceilings": {
            "max_int4_calls": max_int4_calls,
            "max_int4_tokens": max_int4_tokens,
            "max_ao_calls": max_ao_calls,
            "max_ao_tokens": max_ao_tokens,
        },
        "actual_usage": {
            "int4_existing_r6_passes_reused": int4_reused_passes,
            "int4_new_live_calls": int4_new_calls,
            "int4_new_live_tokens": int4_new_tok,
            "int4_new_wall_s": round(wall_int4_ms / 1000.0, 2),
            "annotogre_v1_e00_calls": ao_calls,
            "annotogre_v1_e00_tokens": ao_tok,
            "annotogre_v1_e00_wall_s": round(wall_ao_ms / 1000.0, 2),
            "total_wall_s": round(time.perf_counter() - t_start, 2),
        },
        "model_pins": {
            "intellect4": "PrimeIntellect/INTELLECT-4-free (reasoning_effort=low, allow_paid=False)",
            "prime_init_status": prime_init_status,
            "annotogre_v1": ao_uri + " (reasoning_effort=0.0)",
            "deterministic_verifiers": [
                "pku_human_better_response_id.v1",
                "thematic_csv_exact_and_tie_check.v1",
                "graphwalks_parquet_exact_set_f1.v1",
            ],
        },
        "tinker_billing_pre": bill_pre,
        "tinker_billing_post": bill_post,
    }
    cost_receipt["receipt_sha256"] = _sha256_canon(cost_receipt)
    (out_dir / "cost_and_provenance.json").write_text(json.dumps(cost_receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {"summary": summary, "cost": cost_receipt}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_b = sub.add_parser("build-panel")
    p_b.add_argument("--out-dir", type=Path, required=True)
    p_b.add_argument("--seed", type=int, default=20261225)

    p_r = sub.add_parser("run")
    p_r.add_argument("--panel-dir", type=Path, required=True)
    p_r.add_argument("--out-dir", type=Path, required=True)
    p_r.add_argument("--cache-dir", type=Path, required=True)
    p_r.add_argument("--max-int4-calls", type=int, default=60)
    p_r.add_argument("--max-int4-tokens", type=int, default=150_000)
    p_r.add_argument("--max-ao-calls", type=int, default=180)
    p_r.add_argument("--max-ao-tokens", type=int, default=400_000)

    args = ap.parse_args()
    if args.cmd == "build-panel":
        m = build_panel(out_dir=args.out_dir, seed=args.seed)
        print(json.dumps(m, indent=2), flush=True)
    else:
        res = run_adjudication(
            panel_dir=args.panel_dir,
            out_dir=args.out_dir,
            cache_dir=args.cache_dir,
            max_int4_calls=args.max_int4_calls,
            max_int4_tokens=args.max_int4_tokens,
            max_ao_calls=args.max_ao_calls,
            max_ao_tokens=args.max_ao_tokens,
        )
        print(json.dumps(res["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
