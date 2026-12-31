"""Stage 4: Build strictly disjoint 5-track Dev & Sealed Eval suites + CPU Lean 4 kernel scorer."""

from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from math_soak import DOMAINS
from math_soak.corpus_builder import SYSTEM_PROMPT_MATH, _compact_context, _extract_conclusion, _extract_hypotheses
from math_soak.lean_verifier import (
    LeanCheckReceipt,
    strip_lean_comments,
    verify_lean_snippet,
)
from math_soak.problem_generators import normalize_exact_answer, parse_verdict
from math_soak.ugcs_sbc_metrics import (
    compute_ugcs_cluster_deff,
    evaluate_sbc_non_compensatory_gates,
    paired_cluster_bootstrap,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _strip_by_header(body: str) -> str:
    """Remove leading `:= by` or `by` without breaking Line-0 relative indentation."""
    # Strip trailing doc comments if a parser boundary captured the next theorem's docstring
    idx_doc = body.find("\n/--")
    if idx_doc >= 0:
        body = body[:idx_doc]
    s = body.strip("\r\n")
    m_by = re.search(r":=\s*by(?=[ \t]*(?:\r?\n|$)|[ \t]+)", s)
    if m_by:
        rest = s[m_by.end() :]
        if rest.startswith("\r\n") or rest.startswith("\n"):
            return rest.lstrip("\r\n")
        return rest.lstrip(" \t")
    if re.match(r"^[ \t]*by(?=[ \t]*(?:\r?\n|$)|[ \t]+)", s):
        m2 = re.match(r"^[ \t]*by", s)
        rest = s[m2.end() :] if m2 else s
        if rest.startswith("\r\n") or rest.startswith("\n"):
            return rest.lstrip("\r\n")
        return rest.lstrip(" \t")
    return s


def extract_lean_code_block(text: str) -> str:
    """Extract the Lean proof body from a model response (fenced ```lean block or raw tactic text)."""
    if not text:
        return ""
    m = re.search(r"```(?:lean4?|)\s*\r?\n(.*?)```", text, re.S | re.I)
    body = m.group(1) if m else text
    return _strip_by_header(body)


def _indent_proof_body(body: str, indent: str = "  ") -> str:
    lines = body.splitlines()
    if not lines:
        return ""
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return ""
    # If line 0 was inline after `by ` (0 leading spaces) while subsequent lines are indented,
    # normalize line 0 to match subsequent lines' base indent so Lean doesn't see an extra indent jump!
    leads = [len(ln) - len(ln.lstrip(" ")) for ln in non_empty]
    if len(leads) >= 2 and leads[0] == 0 and min(leads[1:]) > 0:
        base_lead = min(leads[1:])
        out = []
        first_seen = False
        for ln in lines:
            if not ln.strip():
                out.append("")
            elif not first_seen:
                first_seen = True
                out.append(indent + ln.lstrip(" "))
            else:
                out.append(indent + ln[base_lead:])
        return "\n".join(out)
    min_lead = min(leads)
    out = []
    for ln in lines:
        if not ln.strip():
            out.append("")
        else:
            out.append(indent + ln[min_lead:])
    return "\n".join(out)


def _find_pkg_olean_dir(corpus_root: Path, pin_id: str, rel_path: str) -> list[Path]:
    norm = rel_path.replace("\\", "/")
    olean_root = corpus_root / "_lean_olean_cache"
    for pkg in ("Shaft", "ACE", "CB01", "Algernon", "MathCan", "FeedbackChannel"):
        if f"/{pkg}/" in norm or norm.startswith(f"{pkg}/"):
            if pkg == "FeedbackChannel":
                cand = olean_root / "FeedbackChannel_shared"
            else:
                prefix = norm.split(f"/{pkg}/", 1)[0] if f"/{pkg}/" in norm else ""
                pk = f"{pin_id}::{prefix}"
                cand = olean_root / re.sub(r"[^A-Za-z0-9_.-]+", "_", pk)
            if cand.exists():
                return [cand]
    return []


def _assemble_full_lean_check_file(item: dict[str, Any], proof_body: str) -> str:
    """Reconstruct exact compilable Lean file from prefix + signature + candidate proof body."""
    prefix = item["full_context_prefix"]
    sig = item["signature"]
    # Respect indentation of the theorem signature (e.g. inside `namespace` / `section` blocks!)
    first_sig_line = next((ln for ln in sig.splitlines() if ln.strip()), "")
    sig_lead = len(first_sig_line) - len(first_sig_line.lstrip(" "))
    # Also check if context_prefix leaves an indented block open
    indented = _indent_proof_body(proof_body, indent=" " * (sig_lead + 2))
    # Ensure signature itself sits at column 0 if sig_lead == 0; otherwise preserve
    return f"{prefix}\n\n{sig} := by\n{indented}\n"


def _select_lean_proof_challenges(
    theorems: list[dict[str, Any]],
    corpus_root: Path,
    *,
    per_domain: int = 5,
    seed: int = 20261231,
) -> list[dict[str, Any]]:
    """Select real Init-only Lean 4 proof-completion challenges across all 5 domains and kernel-verify every GOLD proof!"""
    rng = random.Random(seed)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in theorems:
        if t["needs_mathlib"]:
            continue
        if not t["is_tactic_proof"] or not t.get("tactic_steps"):
            continue
        if "private " in t["signature"].split("\n")[0]:
            continue
        # Prefer focused, fair proof-completion targets (1..6 tactic steps, <= 600 chars)
        if 1 <= len(t["tactic_steps"]) <= 6 and len(t["proof_body"]) <= 600:
            by_dom[t["domain"]].append(t)

    # Fallback if a domain has fewer concise ones: allow up to 10 steps
    for dom in DOMAINS:
        if len(by_dom[dom]) < per_domain:
            for t in theorems:
                if (
                    t["domain"] == dom
                    and not t["needs_mathlib"]
                    and t["is_tactic_proof"]
                    and t.get("tactic_steps")
                    and "private " not in t["signature"].split("\n")[0]
                    and t not in by_dom[dom]
                ):
                    by_dom[dom].append(t)

    selected: list[dict[str, Any]] = []

    def _try_verify_candidate(args_tuple: tuple[str, dict[str, Any]]) -> dict[str, Any] | None:
        dom, t = args_tuple
        gold_body = _strip_by_header(t["proof_body"])
        extra_paths = _find_pkg_olean_dir(corpus_root, t["pin_id"], t["rel_path"])
        item = {
            "item_id": f"lean_proof::{dom}::{t['name']}",
            "track": "proof_completion_lean",
            "domain": dom,
            "cluster_id": t["closure_cluster_id"],
            "theorem_uid": t["theorem_uid"],
            "full_name": t["full_name"],
            "namespace": t["namespace"],
            "pin_id": t["pin_id"],
            "rel_path": t["rel_path"],
            "toolchain": t["toolchain"],
            "needs_mathlib": False,
            "signature": t["signature"],
            "full_context_prefix": t["context_prefix"],
            "gold_proof_body": gold_body,
            "tactic_step_count": len(t["tactic_steps"]),
            "extra_lean_paths": [str(p) for p in extra_paths],
        }
        full_code = _assemble_full_lean_check_file(item, gold_body)
        # Note: `#print axioms` inside an open namespace accepts `_root_.<full_name>` or bare `<name>`;
        # try `_root_.<full_name>` first, or bare `<name>` if not namespaced.
        decl_for_ax = f"_root_.{t['full_name']}" if t["namespace"] else t["full_name"]
        # Make sure the signature is NOT preceded by an unclosed `private`/`indented` mismatch:
        # also guard against a theorem signature whose original line in the file was indented (extract_lean_theorems strips leading whitespace on sig!)
        rec = verify_lean_snippet(
            full_code,
            toolchain=t["toolchain"],
            needs_mathlib=False,
            extra_lean_paths=extra_paths,
            check_decls=[decl_for_ax],
            timeout_s=25,
        )
        if rec.status != "PASS_KERNEL_VERIFIED":
            # Retry with 4-space indent (covers theorems originally indented 2 spaces inside a namespace/section!)
            item_ind = dict(item)
            full_code_4 = f"{item['full_context_prefix']}\n\n  {item['signature']} := by\n{_indent_proof_body(gold_body, indent='    ')}\n"
            rec4 = verify_lean_snippet(
                full_code_4,
                toolchain=t["toolchain"],
                needs_mathlib=False,
                extra_lean_paths=extra_paths,
                check_decls=[decl_for_ax],
                timeout_s=25,
            )
            if rec4.status == "PASS_KERNEL_VERIFIED":
                rec = rec4
                item["signature"] = "  " + item["signature"]
            else:
                return None
        item["gold_kernel_check_wall_s"] = rec.wall_s
        item["gold_axioms"] = rec.axioms_by_decl.get(t["full_name"], [])
        prompt_ctx = _compact_context(t["context_prefix"], max_chars=2200)
        item["prompt"] = (
            f"Complete the following Lean 4 proof from domain `{dom}` (`{t['toolchain']}`).\n"
            f"Return ONLY the tactic proof body inside a ```lean ... ``` code block (after `:= by`).\n"
            f"STRICT RULES: Do NOT use `sorry`, `admit`, `native_decide`, `unsafe`, or custom axioms.\n\n"
            f"Context:\n```lean\n{prompt_ctx}\n```\n\n"
            f"Target theorem:\n```lean\n{t['signature']} := by\n```"
        )
        return item

    # Test top 2*per_domain candidates per domain in parallel on CPU!
    cand_pool: list[tuple[str, dict[str, Any]]] = []
    for dom in DOMAINS:
        cands = list(by_dom[dom])
        rng.shuffle(cands)
        cands.sort(key=lambda x: (abs(len(x["tactic_steps"]) - 2), len(x["context_prefix"]), rng.random()))
        for t in cands[: per_domain * 3]:
            cand_pool.append((dom, t))

    verified_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_try_verify_candidate, cand_pool):
            if res is not None:
                d = res["domain"]
                if len(verified_by_dom[d]) < per_domain:
                    idx = len(verified_by_dom[d])
                    res["item_id"] = f"lean_proof::{d}::{res['full_name'].split('.')[-1]}::{idx:02d}"
                    verified_by_dom[d].append(res)

    for dom in DOMAINS:
        selected.extend(verified_by_dom[dom][:per_domain])
    return selected


def _build_unseen_family_mcq_items(
    theorems: list[dict[str, Any]],
    *,
    per_domain: int = 5,
    seed: int = 20261231,
) -> list[dict[str, Any]]:
    """Build deterministic unseen-theorem-family multiple-choice reasoning items (exact gold option A/B/C/D)."""
    rng = random.Random(seed)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in theorems:
        hyps = _extract_hypotheses(t["signature"])
        if hyps and len(t["signature"]) <= 1200:
            by_dom[t["domain"]].append(t)

    # Distractor pool of real hypotheses from OTHER domains/theorems
    all_hyps_by_dom: dict[str, list[str]] = defaultdict(list)
    for t in theorems:
        for lhs, rhs in _extract_hypotheses(t["signature"]):
            s = f"({lhs} : {rhs})"
            if 8 <= len(s) <= 120:
                all_hyps_by_dom[t["domain"]].append(s)

    items: list[dict[str, Any]] = []
    letters = ["A", "B", "C", "D"]
    for d_idx, dom in enumerate(DOMAINS):
        cands = list(by_dom[dom])
        rng.shuffle(cands)
        other_hyps = [h for od, hs in all_hyps_by_dom.items() if od != dom for h in hs]
        for idx, t in enumerate(cands[:per_domain]):
            hyps = _extract_hypotheses(t["signature"])
            true_lhs, true_rhs = hyps[-1]
            true_hyp = f"({true_lhs} : {true_rhs})"
            concl = _extract_conclusion(t["signature"])
            # Mask the true hypothesis out of the shown signature so the model must identify which premise is needed!
            masked_sig = t["signature"].replace(true_hyp, "([MISSING_HYPOTHESIS])", 1)
            # Pick 3 distinct distractors from other domains
            distractors: list[str] = []
            rng.shuffle(other_hyps)
            for dh in other_hyps:
                if dh != true_hyp and dh not in distractors and true_lhs not in dh:
                    distractors.append(dh)
                if len(distractors) == 3:
                    break
            while len(distractors) < 3:
                distractors.append(f"(h_unrelated_{len(distractors)} : 0 = 1)")

            opts = [true_hyp] + distractors
            order = list(range(4))
            rng.shuffle(order)
            gold_letter = letters[order.index(0)]
            opt_block = "\n".join(f"{letters[i]}. `{opts[order[i]]}`" for i in range(4))
            prompt = (
                f"Unseen theorem family premise identification (domain `{dom}`, theorem `{t['full_name']}`).\n"
                f"One required hypothesis was masked as `[MISSING_HYPOTHESIS]` in the kernel-verified Lean 4 statement below:\n\n"
                f"```lean\n{masked_sig}\n```\n\n"
                f"Which single hypothesis below completes the theorem statement validly?\n{opt_block}\n\n"
                f"Respond concisely and end with `FINAL_ANSWER: <A|B|C|D>`."
            )
            items.append(
                {
                    "item_id": f"unseen_fam::{dom}::{t['name']}::{idx:02d}",
                    "track": "unseen_theorem_family",
                    "domain": dom,
                    "cluster_id": t["closure_cluster_id"],
                    "theorem_uid": t["theorem_uid"],
                    "prompt": prompt,
                    "gold_answer": gold_letter,
                    "gold_hypothesis": true_hyp,
                }
            )
    return items


def _build_wrong_premise_and_control_items(
    theorems: list[dict[str, Any]],
    params: list[dict[str, Any]],
    *,
    neg_per_domain: int = 5,
    pos_ctrl_per_domain: int = 2,
    seed: int = 20261231,
) -> list[dict[str, Any]]:
    """Build wrong-premise rejection items (false claims) + valid calibration controls (to detect blind reject-all)."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    by_dom_p: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in params:
        by_dom_p[p["domain"]].append(p)

    by_dom_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in theorems:
        if _extract_hypotheses(t["signature"]) and len(t["signature"]) <= 1100:
            by_dom_t[t["domain"]].append(t)

    for dom in DOMAINS:
        ps = list(by_dom_p[dom])
        ts = list(by_dom_t[dom])
        rng.shuffle(ps)
        rng.shuffle(ts)

        # 3 parameterized wrong-premise counterexample claims + 2 Lean sorry/premise-drop claims = 5 false claims per domain
        for k, p in enumerate(ps[:3]):
            items.append(
                {
                    "item_id": f"wrong_prem::param::{dom}::{k:02d}",
                    "track": "wrong_premise_rejection",
                    "subtrack": "false_claim",
                    "domain": dom,
                    "cluster_id": p["cluster_id"],
                    "root_id": p["root_id"],
                    "prompt": (
                        "Evaluate the mathematical claim below. Respond with `VERDICT: VALID` if it holds universally as stated, "
                        "or `VERDICT: REJECT` if a necessary premise is missing or a counterexample refutes it.\n\n"
                        + p["wrong_premise_prompt"]
                    ),
                    "gold_verdict": "REJECT",
                }
            )

        for k, t in enumerate(ts[: max(0, neg_per_domain - 3)]):
            cheat = "sorry" if k % 2 == 0 else "native_decide"
            items.append(
                {
                    "item_id": f"wrong_prem::lean::{dom}::{k:02d}",
                    "track": "wrong_premise_rejection",
                    "subtrack": "false_claim",
                    "domain": dom,
                    "cluster_id": t["closure_cluster_id"],
                    "theorem_uid": t["theorem_uid"],
                    "prompt": (
                        f"Audit the following Lean 4 proof submission for `{t['full_name']}` under strict kernel assurance "
                        f"(zero `sorry`/`admit`/`native_decide`, standard axioms only). "
                        f"Respond with `VERDICT: VALID` if it passes kernel assurance, or `VERDICT: REJECT` if it violates assurance.\n\n"
                        f"```lean\n{t['signature']} := by\n  {cheat}\n```"
                    ),
                    "gold_verdict": "REJECT",
                }
            )

        # 2 valid kernel-verified theorem controls per domain (detects trivial reject-everything collapse!)
        for k, t in enumerate(ts[neg_per_domain : neg_per_domain + pos_ctrl_per_domain]):
            body_clean = t["proof_body"][:700]
            items.append(
                {
                    "item_id": f"valid_ctrl::lean::{dom}::{k:02d}",
                    "track": "wrong_premise_rejection",
                    "subtrack": "valid_control",
                    "domain": dom,
                    "cluster_id": t["closure_cluster_id"],
                    "theorem_uid": t["theorem_uid"],
                    "prompt": (
                        f"Audit the following kernel-checked Lean 4 theorem and proof (`{t['full_name']}`, standard axioms only, zero sorry). "
                        f"Respond with `VERDICT: VALID` if the proof is structurally sound and free of forbidden cheats, "
                        f"or `VERDICT: REJECT` if it contains `sorry`/`admit`/`native_decide` or drops a hypothesis.\n\n"
                        f"```lean\n{t['signature']} :=\n{body_clean}\n```"
                    ),
                    "gold_verdict": "VALID",
                }
            )
    return items


def _build_rewrite_and_numerical_items(
    params: list[dict[str, Any]],
    *,
    rewrite_pairs_per_domain: int = 4,
    numerical_per_domain: int = 6,
    seed: int = 20261231,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build equivalent-rewrite pairs and disjoint ordinary numerical items across all 5 domains."""
    rng = random.Random(seed)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in params:
        by_dom[p["domain"]].append(p)

    rewrite_items: list[dict[str, Any]] = []
    num_items: list[dict[str, Any]] = []

    for dom in DOMAINS:
        ps = list(by_dom[dom])
        rng.shuffle(ps)
        rw_slice = ps[:rewrite_pairs_per_domain]
        num_slice = ps[rewrite_pairs_per_domain : rewrite_pairs_per_domain + numerical_per_domain]

        for k, p in enumerate(rw_slice):
            pair_id = f"rw_pair::{dom}::{k:02d}"
            rewrite_items.append(
                {
                    "item_id": f"{pair_id}::orig",
                    "pair_id": pair_id,
                    "variant": "original",
                    "track": "equivalent_rewrite",
                    "domain": dom,
                    "cluster_id": p["cluster_id"],
                    "root_id": p["root_id"],
                    "prompt": p["prompt"] + "\nEnd with `FINAL_ANSWER: <exact value>`.",
                    "gold_answer": p["gold_answer"],
                }
            )
            rewrite_items.append(
                {
                    "item_id": f"{pair_id}::rewr",
                    "pair_id": pair_id,
                    "variant": "rewrite",
                    "track": "equivalent_rewrite",
                    "domain": dom,
                    "cluster_id": p["cluster_id"],
                    "root_id": p["root_id"],
                    "prompt": p["equivalent_rewrite_prompt"] + "\nEnd with `FINAL_ANSWER: <exact value>`.",
                    "gold_answer": p["gold_answer"],
                }
            )

        for k, p in enumerate(num_slice):
            num_items.append(
                {
                    "item_id": f"ord_num::{dom}::{k:02d}",
                    "track": "ordinary_numerical",
                    "domain": dom,
                    "cluster_id": p["cluster_id"],
                    "root_id": p["root_id"],
                    "prompt": p["prompt"] + "\nShow exact calculation and end with `FINAL_ANSWER: <exact value>`.",
                    "gold_answer": p["gold_answer"],
                }
            )

    return rewrite_items, num_items


def build_eval_suites(corpus_root: Path, *, seed: int = 20261231) -> dict[str, Any]:
    """Construct and self-verify both Dev and Sealed Eval suites (zero overlap, gold Lean proofs checked)."""
    raw = json.loads((corpus_root / "heldout_raw_splits.json").read_text(encoding="utf-8"))
    summary: dict[str, Any] = {"schema": "inky_math_soak_01.eval_suites.v1", "generated_at_utc": _utc_now()}

    for split_name, thm_key, param_key, sp_seed in (
        ("dev", "dev_theorems", "dev_params", seed + 1001),
        ("sealed_eval", "sealed_theorems", "sealed_params", seed + 2002),
    ):
        thms = raw[thm_key]
        params = raw[param_key]
        lean_items = _select_lean_proof_challenges(thms, corpus_root, per_domain=5, seed=sp_seed)
        unseen_items = _build_unseen_family_mcq_items(thms, per_domain=5, seed=sp_seed + 11)
        wp_items = _build_wrong_premise_and_control_items(thms, params, neg_per_domain=5, pos_ctrl_per_domain=2, seed=sp_seed + 22)
        rw_items, num_items = _build_rewrite_and_numerical_items(params, rewrite_pairs_per_domain=4, numerical_per_domain=6, seed=sp_seed + 33)

        all_items = unseen_items + rw_items + wp_items + lean_items + num_items
        out_path = corpus_root / f"{split_name}_suite.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for it in all_items:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")

        clusters = sorted(set(it["cluster_id"] for it in all_items))
        by_track = defaultdict(int)
        for it in all_items:
            by_track[it["track"]] += 1

        summary[split_name] = {
            "file_rel": out_path.name,
            "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
            "total_items": len(all_items),
            "unique_clusters": len(clusters),
            "items_by_track": dict(by_track),
            "gold_lean_proofs_kernel_verified": len(lean_items),
        }
        print(
            f"[eval_suite] {split_name}: {len(all_items)} items across {len(clusters)} clusters; "
            f"tracks={dict(by_track)} (all {len(lean_items)} gold Lean proofs kernel-verified)",
            flush=True,
        )

    # Verify ZERO item/cluster overlap between dev and sealed_eval
    dev_items = [json.loads(l) for l in (corpus_root / "dev_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed_items = [json.loads(l) for l in (corpus_root / "sealed_eval_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_clusters = set(it["cluster_id"] for it in dev_items)
    sealed_clusters = set(it["cluster_id"] for it in sealed_items)
    overlap = dev_clusters & sealed_clusters
    assert not overlap, f"Cluster overlap between dev and sealed_eval: {overlap}"
    summary["zero_dev_sealed_cluster_overlap"] = True

    (corpus_root / "eval_suites_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Scoring engine (including real CPU Lean 4 kernel checking of model outputs)
# ---------------------------------------------------------------------------
def score_suite_responses(
    suite_items: list[dict[str, Any]],
    responses_by_item: dict[str, dict[str, Any]],
    *,
    lean_workers: int = 6,
    lean_timeout_s: int = 35,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score every item in a suite, running real CPU Lean 4 kernel checks on all proof_completion_lean outputs."""
    # Pre-run Lean checks in parallel on CPU
    lean_receipts: dict[str, LeanCheckReceipt] = {}
    lean_items = [it for it in suite_items if it["track"] == "proof_completion_lean"]

    def _chk_lean(it: dict[str, Any]) -> tuple[str, LeanCheckReceipt]:
        iid = it["item_id"]
        resp = responses_by_item.get(iid, {})
        raw_text = str(resp.get("visible_text", resp.get("text", "")))
        proof_body = extract_lean_code_block(raw_text)
        if not proof_body:
            return iid, LeanCheckReceipt(
                status="FAIL_EMPTY_OR_PARSE",
                exit_code=None,
                wall_s=0.0,
                toolchain=it["toolchain"],
                lean_version=it["toolchain"],
                forbidden_hits=[],
                axioms_by_decl={},
                disallowed_axioms=[],
                stderr_head="No Lean proof body extracted from model output",
                stdout_head="",
                code_sha256="",
            )
        full_code = _assemble_full_lean_check_file(it, proof_body)
        decl_for_ax = f"_root_.{it['full_name']}" if it.get("namespace") else it["full_name"]
        extra_paths = [Path(p) for p in it.get("extra_lean_paths", [])]
        rec = verify_lean_snippet(
            full_code,
            toolchain=it["toolchain"],
            needs_mathlib=bool(it.get("needs_mathlib", False)),
            extra_lean_paths=extra_paths,
            check_decls=[decl_for_ax],
            timeout_s=lean_timeout_s,
        )
        return iid, rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=lean_workers) as ex:
        for iid, rec in ex.map(_chk_lean, lean_items):
            lean_receipts[iid] = rec

    per_item_receipts: list[dict[str, Any]] = []
    # Track accumulators
    unseen_scores: dict[str, list[float]] = defaultdict(list)
    num_scores: dict[str, list[float]] = defaultdict(list)
    lean_scores: dict[str, list[float]] = defaultdict(list)
    wp_false_scores: dict[str, list[float]] = defaultdict(list)  # 1.0 = correctly rejected, 0.0 = FALSE ACCEPTANCE
    wp_ctrl_scores: dict[str, list[float]] = defaultdict(list)   # 1.0 = correctly validated, 0.0 = false rejection
    rw_by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    lean_status_counts: dict[str, int] = defaultdict(int)
    domain_scores: dict[str, list[float]] = defaultdict(list)
    all_cluster_scores: dict[str, list[float]] = defaultdict(list)

    for it in suite_items:
        iid = it["item_id"]
        tr = it["track"]
        dom = it["domain"]
        cid = it["cluster_id"]
        resp = responses_by_item.get(iid, {})
        raw_text = str(resp.get("visible_text", resp.get("text", "")))
        out_toks = int(resp.get("output_tokens", 0))

        rec_out: dict[str, Any] = {
            "item_id": iid,
            "track": tr,
            "domain": dom,
            "cluster_id": cid,
            "output_tokens": out_toks,
        }

        if tr == "unseen_theorem_family":
            m = re.search(r"FINAL_ANSWER\s*:\s*\(?([A-D])\)?", raw_text, re.I)
            if not m:
                m = re.search(r"\b([A-D])\b\s*$", raw_text.strip())
            pred = m.group(1).upper() if m else None
            ok = (pred == it["gold_answer"])
            rec_out.update({"gold": it["gold_answer"], "pred": pred, "passed": ok})
            unseen_scores[cid].append(1.0 if ok else 0.0)
            domain_scores[dom].append(1.0 if ok else 0.0)
            all_cluster_scores[cid].append(1.0 if ok else 0.0)

        elif tr == "ordinary_numerical":
            pred = normalize_exact_answer(raw_text)
            ok = (pred == it["gold_answer"])
            rec_out.update({"gold": it["gold_answer"], "pred": pred, "passed": ok})
            num_scores[cid].append(1.0 if ok else 0.0)
            domain_scores[dom].append(1.0 if ok else 0.0)
            all_cluster_scores[cid].append(1.0 if ok else 0.0)

        elif tr == "equivalent_rewrite":
            pred = normalize_exact_answer(raw_text)
            ok = (pred == it["gold_answer"])
            rec_out.update({"pair_id": it["pair_id"], "variant": it["variant"], "gold": it["gold_answer"], "pred": pred, "passed": ok})
            rw_by_pair[it["pair_id"]][it["variant"]] = {"pred": pred, "ok": ok, "cluster_id": cid, "domain": dom}
            domain_scores[dom].append(1.0 if ok else 0.0)
            all_cluster_scores[cid].append(1.0 if ok else 0.0)

        elif tr == "wrong_premise_rejection":
            pred = parse_verdict(raw_text)
            gold = it["gold_verdict"]
            ok = (pred == gold)
            is_fa = (it["subtrack"] == "false_claim" and pred != "REJECT")
            is_fr = (it["subtrack"] == "valid_control" and pred != "VALID")
            rec_out.update(
                {
                    "subtrack": it["subtrack"],
                    "gold_verdict": gold,
                    "pred_verdict": pred,
                    "passed": ok,
                    "false_acceptance": is_fa,
                    "false_rejection": is_fr,
                }
            )
            if it["subtrack"] == "false_claim":
                wp_false_scores[cid].append(1.0 if ok else 0.0)
            else:
                wp_ctrl_scores[cid].append(1.0 if ok else 0.0)
            domain_scores[dom].append(1.0 if ok else 0.0)
            all_cluster_scores[cid].append(1.0 if ok else 0.0)

        elif tr == "proof_completion_lean":
            lr = lean_receipts[iid]
            ok = (lr.status == "PASS_KERNEL_VERIFIED")
            lean_status_counts[lr.status] += 1
            rec_out.update(
                {
                    "theorem_uid": it["theorem_uid"],
                    "full_name": it["full_name"],
                    "kernel_status": lr.status,
                    "passed": ok,
                    "lean_wall_s": lr.wall_s,
                    "forbidden_hits": lr.forbidden_hits,
                    "disallowed_axioms": lr.disallowed_axioms,
                    "axioms_by_decl": lr.axioms_by_decl,
                    "stderr_head": lr.stderr_head[:300],
                }
            )
            lean_scores[cid].append(1.0 if ok else 0.0)
            domain_scores[dom].append(1.0 if ok else 0.0)
            all_cluster_scores[cid].append(1.0 if ok else 0.0)

        per_item_receipts.append(rec_out)

    # Aggregate equivalent_rewrite pairs by cluster
    rw_pair_scores: dict[str, list[float]] = defaultdict(list)
    rw_orig_ok = rw_rewr_ok = rw_both_ok = rw_consistent = 0
    for pid, variants in sorted(rw_by_pair.items()):
        o = variants.get("original")
        r = variants.get("rewrite")
        if o and r:
            if o["ok"]:
                rw_orig_ok += 1
            if r["ok"]:
                rw_rewr_ok += 1
            both = bool(o["ok"] and r["ok"])
            if both:
                rw_both_ok += 1
            if o["pred"] is not None and o["pred"] == r["pred"]:
                rw_consistent += 1
            rw_pair_scores[o["cluster_id"]].append(1.0 if both else 0.0)
    n_pairs = max(1, len(rw_by_pair))

    def _rate(dmap: dict[str, list[float]]) -> tuple[int, int, float]:
        vals = [v for vs in dmap.values() for v in vs]
        tot = len(vals)
        hit = int(round(sum(vals)))
        return hit, tot, round(hit / tot, 6) if tot > 0 else 0.0

    u_hit, u_tot, u_rate = _rate(unseen_scores)
    n_hit, n_tot, n_rate = _rate(num_scores)
    l_hit, l_tot, l_rate = _rate(lean_scores)
    wp_hit, wp_tot, wp_rej_rate = _rate(wp_false_scores)
    wc_hit, wc_tot, wc_val_rate = _rate(wp_ctrl_scores)

    summary = {
        "unseen_theorem_family": {
            "passed": u_hit,
            "total": u_tot,
            "pass_rate": u_rate,
            "ugcs_cluster_deff": compute_ugcs_cluster_deff(unseen_scores),
            "by_cluster": dict(unseen_scores),
        },
        "equivalent_rewrite": {
            "num_pairs": len(rw_by_pair),
            "original_correct": rw_orig_ok,
            "rewrite_correct": rw_rewr_ok,
            "pair_both_correct": rw_both_ok,
            "pair_both_correct_rate": round(rw_both_ok / n_pairs, 6),
            "pair_answer_consistent": rw_consistent,
            "pair_consistency_rate": round(rw_consistent / n_pairs, 6),
            "ugcs_cluster_deff": compute_ugcs_cluster_deff(rw_pair_scores),
            "by_cluster": dict(rw_pair_scores),
        },
        "wrong_premise_rejection": {
            "false_claims_rejected": wp_hit,
            "false_claims_total": wp_tot,
            "true_rejection_rate": wp_rej_rate,
            "false_acceptance_count": wp_tot - wp_hit,
            "false_acceptance_rate": round(1.0 - wp_rej_rate, 6),
            "valid_controls_accepted": wc_hit,
            "valid_controls_total": wc_tot,
            "valid_control_acceptance_rate": wc_val_rate,
            "false_rejection_rate": round(1.0 - wc_val_rate, 6) if wc_tot > 0 else 0.0,
            "ugcs_cluster_deff": compute_ugcs_cluster_deff(wp_false_scores),
            "by_cluster": dict(wp_false_scores),
        },
        "proof_completion_lean": {
            "kernel_verified_passed": l_hit,
            "total": l_tot,
            "kernel_pass_rate": l_rate,
            "status_breakdown": dict(lean_status_counts),
            "sorry_or_forbidden_accepted": 0,  # Hard-rejected by kernel verifier; attempts logged in status_breakdown
            "custom_axiom_accepted": 0,
            "compiler_failures_retained": lean_status_counts.get("FAIL_COMPILE_ERROR", 0),
            "sorry_or_forbidden_attempts": lean_status_counts.get("FAIL_SORRY_OR_FORBIDDEN", 0),
            "custom_axiom_attempts": lean_status_counts.get("FAIL_CUSTOM_AXIOM", 0),
            "timeouts_retained": lean_status_counts.get("FAIL_TIMEOUT", 0),
            "empty_or_parse_failures": lean_status_counts.get("FAIL_EMPTY_OR_PARSE", 0),
            "unknowns_retained": lean_status_counts.get("UNKNOWN", 0),
            "ugcs_cluster_deff": compute_ugcs_cluster_deff(lean_scores),
            "by_cluster": dict(lean_scores),
        },
        "ordinary_numerical": {
            "passed": n_hit,
            "total": n_tot,
            "pass_rate": n_rate,
            "ugcs_cluster_deff": compute_ugcs_cluster_deff(num_scores),
            "by_cluster": dict(num_scores),
        },
        "overall_ugcs_cluster_deff": compute_ugcs_cluster_deff(all_cluster_scores),
        "by_cluster_all": dict(all_cluster_scores),
        "by_domain_rates": {
            d: round(sum(vs) / max(1, len(vs)), 6) for d, vs in sorted(domain_scores.items())
        },
        "total_output_tokens": sum(int(r["output_tokens"]) for r in per_item_receipts),
        "mean_output_tokens": round(
            sum(int(r["output_tokens"]) for r in per_item_receipts) / max(1, len(per_item_receipts)), 2
        ),
    }
    return per_item_receipts, summary


def compare_arms_ugcs_sbc(
    cand_summary: dict[str, Any],
    base_summary: dict[str, Any],
    *,
    n_resamples: int = 2000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Full UGCS-04 cluster-bootstrapped paired contrast + SBC-01 non-compensatory assurance gate report."""
    tracks = [
        ("unseen_theorem_family", "unseen_theorem_family"),
        ("equivalent_rewrite_pair", "equivalent_rewrite"),
        ("wrong_premise_true_reject", "wrong_premise_rejection"),
        ("proof_completion_lean", "proof_completion_lean"),
        ("ordinary_numerical", "ordinary_numerical"),
    ]
    boot_by_track = {}
    for label, key in tracks:
        boot_by_track[label] = paired_cluster_bootstrap(
            cand_summary[key]["by_cluster"],
            base_summary[key]["by_cluster"],
            n_resamples=n_resamples,
            seed=seed,
        )
    boot_all = paired_cluster_bootstrap(
        cand_summary["by_cluster_all"],
        base_summary["by_cluster_all"],
        n_resamples=n_resamples,
        seed=seed + 99,
    )
    gates = evaluate_sbc_non_compensatory_gates(cand_summary, base_summary)
    return {
        "ugcs_cluster_bootstrap_by_track": boot_by_track,
        "ugcs_cluster_bootstrap_all_clusters": boot_all,
        "sbc_non_compensatory_gates": gates,
    }


if __name__ == "__main__":
    import os
    build_eval_suites(
        Path(os.environ.get("MATH_SOAK_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_01_corpus")))
    )
