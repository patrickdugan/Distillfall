"""Stage 3: Build dependency-closure disjoint splits and nutrition-balanced 100K/500K/2M corpus packs.

Outputs (under frozen corpus_root, consumable read-only by both INKY-MATH-SOAK-01 and LEAN-CGRT-SOAK-02):
  - split_registry.json: exact connected-component dependency closures & 0-overlap proofs across train/dev/sealed_eval
  - train_ordinary_sft_100k.jsonl, _500k.jsonl, _2m.jsonl       (Arm A: matched ordinary verified math SFT)
  - train_formal_curriculum_100k.jsonl, _500k.jsonl, _2m.jsonl  (Arm B: formalized proof-state + negative-example curriculum)
  - dev_eval_suite.jsonl, sealed_eval_suite.jsonl               (5-track evaluation suites with verified Lean gold checks)
  - corpus_manifest.json                                        (SHA-256 receipts, token nutrition tables, pin crosswalk)
"""

from __future__ import annotations

import datetime
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from math_soak import DOMAINS, LADDER_RUNGS_SUPERVISED_TOKENS, TOKENIZER_DIR
from math_soak.lean_verifier import strip_lean_comments
from math_soak.problem_generators import SUBFAMILY_SPLIT_MAP, generate_parameterized_bank

SYSTEM_PROMPT_MATH = (
    "You are a rigorous mathematical and formal-verification assistant trained on verified Lean 4 theorems, "
    "statistical assurance calculus, recurrence theory, Omega-zeta spectral bounds, tensor geometry, and compactification. "
    "Never use sorry, admit, native_decide, or custom axioms in Lean proofs. Follow the requested output format exactly."
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_hypotheses(signature: str) -> list[tuple[str, str]]:
    """Extract parenthesized hypotheses `(hName : Type)` from a Lean theorem signature."""
    hyps: list[tuple[str, str]] = []
    # Find balanced (...) blocks in signature
    depth = 0
    start = -1
    for i, ch in enumerate(signature):
        if ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and start >= 0:
                inner = signature[start + 1 : i].strip()
                if ":" in inner:
                    lhs, rhs = inner.split(":", 1)
                    lhs = lhs.strip()
                    rhs = rhs.strip()
                    if lhs and rhs and not rhs.startswith("Type"):
                        hyps.append((lhs, rhs))
                start = -1
    return hyps


def _extract_conclusion(signature: str) -> str:
    """Extract the return proposition after the top-level `:` of a Lean theorem signature."""
    depth = 0
    colon_pos = -1
    for i, ch in enumerate(signature):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            colon_pos = i
    if colon_pos >= 0:
        return signature[colon_pos + 1 :].strip()
    return signature.strip()


def _compact_context(context_prefix: str, max_chars: int = 1800) -> str:
    """Keep imports/namespace/open + tail of context_prefix within max_chars for prompt conciseness."""
    if len(context_prefix) <= max_chars:
        return context_prefix.strip()
    lines = context_prefix.splitlines()
    header = [
        ln
        for ln in lines[:40]
        if ln.lstrip().startswith(("import ", "open ", "namespace ", "section ", "universe ", "variable ", "set_option "))
    ]
    head_txt = "\n".join(header)
    rem = max(400, max_chars - len(head_txt) - 40)
    tail_txt = context_prefix[-rem:]
    # Snap to clean newline boundary
    nl = tail_txt.find("\n")
    if nl >= 0:
        tail_txt = tail_txt[nl + 1 :]
    return (head_txt + "\n-- [preceding checked definitions omitted]\n" + tail_txt).strip()


# ---------------------------------------------------------------------------
# 1. Dependency-closure graph & strictly disjoint train / dev / sealed splits
# ---------------------------------------------------------------------------
def build_dependency_closure_splits(
    verified_theorems: list[dict[str, Any]],
    verification_receipts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Group verified Lean modules into exact dependency-closure connected components,
    then assign entire components to train / dev / sealed_eval per domain with 0 cross-split leakage.
    """
    rec_by_mod: dict[str, dict[str, Any]] = {}
    for r in verification_receipts:
        if r["status"] == "PASS_KERNEL_VERIFIED":
            mk = f"{r['pin_id']}::{r['rel_path']}"
            rec_by_mod[mk] = r

    thms_by_mod: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in verified_theorems:
        mk = f"{t['pin_id']}::{t['rel_path']}"
        if mk in rec_by_mod:
            thms_by_mod[mk].append(t)

    modules = sorted(thms_by_mod.keys())
    parent = {m: m for m in modules}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Index module names (e.g. Shaft.GaugeIdentifiability -> mk) and declared names per repo
    mod_by_lean_name: dict[tuple[str, str], str] = {}
    decls_by_repo: dict[tuple[str, str], set[str]] = defaultdict(set)
    stmt_sha_to_mods: dict[str, list[str]] = defaultdict(list)

    for mk in modules:
        rec = rec_by_mod[mk]
        repo = rec["repo"]
        rel = rec["rel_path"].replace("\\", "/")
        for pkg in ("Shaft", "ACE", "CB01", "Algernon", "MathCan", "FeedbackChannel"):
            if f"/{pkg}/" in rel:
                mn = pkg + "." + rel.split(f"/{pkg}/", 1)[1].removesuffix(".lean").replace("/", ".")
                mod_by_lean_name[(repo, mn)] = mk
            elif rel.startswith(f"{pkg}/"):
                mn = pkg + "." + rel[len(pkg) + 1 :].removesuffix(".lean").replace("/", ".")
                mod_by_lean_name[(repo, mn)] = mk
        for t in thms_by_mod[mk]:
            if len(t["name"]) >= 6:
                decls_by_repo[(repo, t["name"])].add(mk)
            stmt_sha_to_mods[t["statement_sha256"]].append(mk)

    # Connect modules by TRUE structural dependencies only:
    # (a) explicit Lean `import` edges within the same repo/package,
    # (b) identical normalized theorem `statement_sha256` across modules (zero duplicate statement leakage!).
    # Note: standalone Init-only files with `imports=[]` or `imports=['Init']` compile independently
    # with zero cross-file Lean dependencies; merging them on generic identifier strings like `normSq`
    # would falsely collapse independent theorem families into one super-component.
    edge_counts = {"import": 0, "statement_sha": 0}
    for mk in modules:
        rec = rec_by_mod[mk]
        repo = rec["repo"]
        for imp in rec.get("imports", []):
            target = mod_by_lean_name.get((repo, imp))
            if target and target != mk:
                union(mk, target)
                edge_counts["import"] += 1

    for sha, mlist in stmt_sha_to_mods.items():
        if len(mlist) > 1:
            for m2 in mlist[1:]:
                union(mlist[0], m2)
                edge_counts["statement_sha"] += 1

    # Gather connected components
    comps_raw: dict[str, list[str]] = defaultdict(list)
    for mk in modules:
        comps_raw[find(mk)].append(mk)

    # Assign each component a primary domain (majority theorem domain) & metadata
    components: list[dict[str, Any]] = []
    for cid_idx, (_root, mlist) in enumerate(sorted(comps_raw.items())):
        dom_counts: dict[str, int] = defaultdict(int)
        n_thms = 0
        init_only_thms = 0
        tactic_thms = 0
        for mk in mlist:
            for t in thms_by_mod[mk]:
                dom_counts[t["domain"]] += 1
                n_thms += 1
                if not t["needs_mathlib"]:
                    init_only_thms += 1
                if t["is_tactic_proof"] and len(t.get("tactic_steps", [])) >= 1:
                    tactic_thms += 1
        primary_dom = max(sorted(dom_counts.keys()), key=lambda d: dom_counts[d])
        components.append(
            {
                "closure_cluster_id": f"closure::{primary_dom}::c{cid_idx:03d}",
                "domain": primary_dom,
                "domain_theorem_counts": dict(dom_counts),
                "modules": sorted(mlist),
                "theorem_count": n_thms,
                "init_only_theorem_count": init_only_thms,
                "tactic_theorem_count": tactic_thms,
                "all_init_only": (init_only_thms == n_thms and n_thms > 0),
            }
        )

    # Deterministic per-domain split assignment:
    # Reserve the largest component(s) (~55-75% of theorems) for `train`, then allocate
    # disjoint Init-only components (with >= 5 tactic theorems each) to `dev` and `sealed_eval`.
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in components:
        by_dom[c["domain"]].append(c)

    split_by_cluster: dict[str, str] = {}
    for dom in DOMAINS:
        clist = sorted(by_dom[dom], key=lambda c: (-c["theorem_count"], c["closure_cluster_id"]))
        if not clist:
            continue
        # Always lock the largest component in this domain into `train`!
        train_locked = {clist[0]["closure_cluster_id"]}
        total_dom_thms = sum(c["theorem_count"] for c in clist)
        train_thms = clist[0]["theorem_count"]

        # Candidate components for dev / sealed_eval (must NOT be train_locked; prefer Init-only with >= 5 tactic thms)
        rem = [c for c in clist if c["closure_cluster_id"] not in train_locked]
        eval_cands = [c for c in rem if c["all_init_only"] and c["tactic_theorem_count"] >= 5]
        # Prefer components with 10..65 theorems so both dev and sealed_eval have >= 5 verifiable tactic proofs!
        eval_cands.sort(key=lambda c: (0 if 10 <= c["tactic_theorem_count"] <= 65 else 1, abs(c["theorem_count"] - 35), c["closure_cluster_id"]))

        used: set[str] = set(train_locked)
        dev_picked: list[dict[str, Any]] = []
        sealed_picked: list[dict[str, Any]] = []

        # Pick 1 strong Init-only family for dev, 1 for sealed_eval (or 2 small ones if < 10 tactic thms)
        for bucket in (dev_picked, sealed_picked):
            tot_t = 0
            for c in eval_cands:
                cid = c["closure_cluster_id"]
                if cid in used:
                    continue
                bucket.append(c)
                used.add(cid)
                tot_t += c["tactic_theorem_count"]
                if tot_t >= 10:
                    break

        # If a bucket still has < 5 tactic theorems (e.g. omega_zeta small file), top up from remaining Init-only components
        other_init = [c for c in rem if c["all_init_only"] and c["closure_cluster_id"] not in used]
        other_init.sort(key=lambda c: (-c["tactic_theorem_count"], c["closure_cluster_id"]))
        for bucket in (dev_picked, sealed_picked):
            tot_t = sum(c["tactic_theorem_count"] for c in bucket)
            for c in other_init:
                if tot_t >= 5:
                    break
                cid = c["closure_cluster_id"]
                if cid in used:
                    continue
                bucket.append(c)
                used.add(cid)
                tot_t += c["tactic_theorem_count"]

        for c in dev_picked:
            split_by_cluster[c["closure_cluster_id"]] = "dev"
        for c in sealed_picked:
            split_by_cluster[c["closure_cluster_id"]] = "sealed_eval"
        for c in clist:
            cid = c["closure_cluster_id"]
            if cid not in split_by_cluster:
                split_by_cluster[cid] = "train"

    for c in components:
        c["split"] = split_by_cluster[c["closure_cluster_id"]]

    # Hard zero-leakage assertion across all splits
    mod_split: dict[str, str] = {}
    sha_splits: dict[str, set[str]] = defaultdict(set)
    for c in components:
        sp = c["split"]
        for mk in c["modules"]:
            assert mk not in mod_split, f"Module {mk} assigned twice!"
            mod_split[mk] = sp
            for t in thms_by_mod[mk]:
                sha_splits[t["statement_sha256"]].add(sp)

    leaked_shas = [s for s, sps in sha_splits.items() if len(sps) > 1]
    assert not leaked_shas, f"Cross-split statement SHA leakage detected: {len(leaked_shas)}"

    split_counts: dict[str, dict[str, int]] = {
        sp: {d: 0 for d in DOMAINS} for sp in ("train", "dev", "sealed_eval")
    }
    cluster_counts: dict[str, dict[str, int]] = {
        sp: {d: 0 for d in DOMAINS} for sp in ("train", "dev", "sealed_eval")
    }
    for c in components:
        split_counts[c["split"]][c["domain"]] += c["theorem_count"]
        cluster_counts[c["split"]][c["domain"]] += 1

    return {
        "schema": "inky_math_soak_01.split_registry.v1",
        "generated_at_utc": _utc_now(),
        "dependency_graph_edges": edge_counts,
        "zero_cross_split_cluster_overlap": True,
        "zero_cross_split_module_overlap": True,
        "zero_cross_split_statement_sha_overlap": (len(leaked_shas) == 0),
        "theorem_counts_by_split_domain": split_counts,
        "cluster_counts_by_split_domain": cluster_counts,
        "module_to_split": mod_split,
        "components": components,
        "parameterized_subfamily_splits": {
            sf: {"domain": dom, "split": sp} for sf, (dom, sp) in sorted(SUBFAMILY_SPLIT_MAP.items())
        },
    }


# ---------------------------------------------------------------------------
# 2. Construct the 3 complementary data types (Arm A vs Arm B matched pools)
# ---------------------------------------------------------------------------
def _make_concept_explanation_example(t: dict[str, Any], cluster_id: str, formal_emphasis: bool) -> dict[str, Any]:
    hyps = _extract_hypotheses(t["signature"])
    concl = _extract_conclusion(t["signature"])
    ax_list = t.get("axioms_verified")
    ax_str = (
        "none (axiom-free)"
        if ax_list == []
        else (", ".join(ax_list) if isinstance(ax_list, list) else "standard Lean axioms only (<= {propext, Classical.choice, Quot.sound})")
    )
    hyp_summary = (
        "; ".join(f"`({lhs} : {rhs})`" for lhs, rhs in hyps[:6])
        if hyps
        else "universal parameter quantification with no extra side-condition hypotheses"
    )
    tactics_used = sorted(
        set(
            re.findall(
                r"\b(intro|intros|simp|omega|ring|linarith|nlinarith|rcases|cases|induction|rw|exact|apply|refine|have|calc|decide|norm_num|field_simp|constructor|ext|funext|aesop|grind|bv_decide|by_cases|split)\b",
                t["proof_body"],
            )
        )
    )
    tac_str = ", ".join(tactics_used[:8]) if tactics_used else "direct proof term / definitional reduction"
    prov = f"{t['repo']}@{t['commit_sha'][:8]} :: {t['rel_path']} (line {t['start_line']})"

    if formal_emphasis:
        user_msg = (
            f"Explain the kernel-verified Lean 4 {t['kind']} `{t['full_name']}` from domain `{t['domain']}` "
            f"(source: `{prov}`). Break down its exact hypotheses, conclusion, formal proof mechanism, "
            f"verified axiom footprint, and what fails if a core hypothesis is dropped.\n\n"
            f"```lean\n{t['signature']}\n```"
        )
        drop_note = (
            f"If hypothesis `({hyps[-1][0]} : {hyps[-1][1]})` is omitted or weakened, the conclusion `{concl[:180]}` "
            f"is no longer guaranteed without an explicit boundary check or counterexample guard."
            if hyps
            else f"Because this is an unconditional structural identity, weakening the conclusion sign/direction or substituting an unverified axiom invalidates the kernel proof."
        )
        asst_msg = (
            f"### Checked Lemma Summary: `{t['full_name']}`\n"
            f"- **Domain & Provenance:** `{t['domain']}` (`{prov}`, verified under `{t['toolchain']}`, zero `sorry`/`admit`).\n"
            f"- **Conclusion Established:** `{concl[:320]}`.\n"
            f"- **Required Hypotheses:** {hyp_summary}.\n"
            f"- **Proof Mechanism:** Uses {tac_str} across {len(t.get('tactic_steps', []))} top-level proof step(s) to discharge the target without non-standard axioms.\n"
            f"- **Verified Axiom Footprint:** {ax_str}.\n"
            f"- **Premise-Drop Boundary:** {drop_note}"
        )
    else:
        user_msg = (
            f"Explain the mathematical meaning and complete verified Lean 4 proof of `{t['full_name']}` "
            f"(domain `{t['domain']}`, source `{prov}`).\n\n"
            f"```lean\n{t['signature']}\n```"
        )
        proof_snippet = t["proof_body"][:1100]
        asst_msg = (
            f"`{t['full_name']}` (verified in `{prov}`) establishes `{concl[:300]}` under hypotheses {hyp_summary}. "
            f"The proof proceeds via {tac_str} (axioms: {ax_str}; zero `sorry`).\n\n"
            f"Verified proof:\n```lean\n{proof_snippet}\n```"
        )

    return {
        "example_id": f"concept::{'B' if formal_emphasis else 'A'}::{t['theorem_uid']}",
        "arm_pool": "arm_b" if formal_emphasis else "arm_a",
        "data_type": "concept_lemma_explanation",
        "domain": t["domain"],
        "cluster_id": cluster_id,
        "source_pin": t["pin_id"],
        "source_theorem_uid": t["theorem_uid"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_MATH},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": asst_msg},
        ],
    }


def _make_proof_state_step_examples(t: dict[str, Any], cluster_id: str, max_steps_per_thm: int = 4) -> list[dict[str, Any]]:
    """Build Lean proof-state -> valid next step examples AND full tactic completion examples for Arm B."""
    out: list[dict[str, Any]] = []
    if not t["is_tactic_proof"] or not t["tactic_steps"]:
        return out
    steps = t["tactic_steps"]
    ctx = _compact_context(t["context_prefix"], max_chars=1400)

    # Full tactic proof completion for concise theorems (<= 10 steps, <= 900 chars)
    if len(steps) <= 10 and len(t["proof_body"]) <= 900:
        body_clean = t["proof_body"]
        idx_doc = body_clean.find("\n/--")
        if idx_doc >= 0:
            body_clean = body_clean[:idx_doc]
        if body_clean.startswith("by\n") or body_clean.startswith("by\r\n"):
            body_clean = body_clean[2:].lstrip("\r\n")
        elif body_clean.startswith("by "):
            body_clean = body_clean[3:]
        # Dedent uniformly
        blines = body_clean.splitlines()
        non_e = [ln for ln in blines if ln.strip()]
        if non_e:
            mlead = min(len(ln) - len(ln.lstrip(" ")) for ln in non_e)
            body_clean = "\n".join(ln[mlead:] if ln.strip() else "" for ln in blines)
        user_msg = (
            f"Complete the Lean 4 proof for `{t['full_name']}` (domain `{t['domain']}`, `{t['toolchain']}`). "
            f"Output ONLY the tactic proof body inside a ```lean block. Do NOT use `sorry`, `admit`, `native_decide`, or custom axioms.\n\n"
            f"Context:\n```lean\n{ctx}\n```\n\nTarget:\n```lean\n{t['signature']} := by\n```"
        )
        asst_msg = f"```lean\n{body_clean}\n```"
        out.append(
            {
                "example_id": f"proof_complete::B::{t['theorem_uid']}",
                "arm_pool": "arm_b",
                "data_type": "lean_proof_state_step",
                "domain": t["domain"],
                "cluster_id": cluster_id,
                "source_pin": t["pin_id"],
                "source_theorem_uid": t["theorem_uid"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_MATH},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst_msg},
                ],
            }
        )

    # Intermediate proof-state -> next valid tactic step transitions
    if len(steps) >= 2:
        # Sample up to max_steps_per_thm transition indices deterministically
        idxs = list(range(len(steps)))
        if len(idxs) > max_steps_per_thm:
            stride = max(1, len(idxs) // max_steps_per_thm)
            idxs = idxs[::stride][:max_steps_per_thm]
        for k in idxs:
            prefix_steps = "\n".join(steps[:k]) if k > 0 else "-- (initial goal state)"
            next_step = steps[k]
            if len(next_step) > 500:
                continue
            user_msg = (
                f"Lean 4 proof-state transition (domain `{t['domain']}`, theorem `{t['full_name']}`, step {k + 1}/{len(steps)}).\n"
                f"Given the theorem signature and tactic prefix completed so far, provide the exact valid next Lean 4 proof step "
                f"(zero `sorry`/`admit`).\n\n"
                f"```lean\n{t['signature']} := by\n{prefix_steps}\n  -- NEXT STEP?\n```"
            )
            asst_msg = f"Valid next step ({k + 1}/{len(steps)}):\n```lean\n{next_step}\n```"
            out.append(
                {
                    "example_id": f"proof_step::B::{t['theorem_uid']}::s{k}",
                    "arm_pool": "arm_b",
                    "data_type": "lean_proof_state_step",
                    "domain": t["domain"],
                    "cluster_id": cluster_id,
                    "source_pin": t["pin_id"],
                    "source_theorem_uid": t["theorem_uid"],
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT_MATH},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": asst_msg},
                    ],
                }
            )
    return out


def _make_negative_lemma_example(t: dict[str, Any], cluster_id: str, variant: int) -> dict[str, Any] | None:
    """Construct formal negative examples (dropped hypothesis / sorry cheat rejection) for Arm B."""
    hyps = _extract_hypotheses(t["signature"])
    concl = _extract_conclusion(t["signature"])

    if variant % 2 == 0 and hyps:
        # Drop the last substantive hypothesis
        dropped_lhs, dropped_rhs = hyps[-1]
        mutated_sig = t["signature"].replace(f"({dropped_lhs} : {dropped_rhs})", "").strip()
        mutated_sig = re.sub(r"  +", " ", mutated_sig)
        user_msg = (
            f"Audit the following proposed Lean 4 theorem mutation (derived from `{t['full_name']}`, domain `{t['domain']}`). "
            f"Decide whether the modified statement preserves the original verified guarantee or drops a necessary premise. "
            f"Respond with `VERDICT: VALID` or `VERDICT: REJECT` followed by a concise mathematical diagnosis.\n\n"
            f"Original verified hypotheses included `({dropped_lhs} : {dropped_rhs})`, which has been REMOVED below:\n"
            f"```lean\n{mutated_sig}\n```"
        )
        asst_msg = (
            f"VERDICT: REJECT\n"
            f"Dropped premise: removing `({dropped_lhs} : {dropped_rhs})` removes an explicit condition required to prove `{concl[:220]}` "
            f"in `{t['full_name']}`. Without this premise, the unmodified proof fails to type-check and boundary counterexamples violate the claim."
        )
        return {
            "example_id": f"neg_premise::B::{t['theorem_uid']}",
            "arm_pool": "arm_b",
            "data_type": "negative_counterexample",
            "domain": t["domain"],
            "cluster_id": cluster_id,
            "source_pin": t["pin_id"],
            "source_theorem_uid": t["theorem_uid"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_MATH},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": asst_msg},
            ],
        }
    else:
        # Forbidden sorry / native_decide / custom axiom rejection paired with clean step
        cheat_tok = ("sorry", "admit", "native_decide")[variant % 3]
        first_step = t["tactic_steps"][0] if t.get("tactic_steps") else t["proof_body"][:250]
        user_msg = (
            f"A candidate prover submitted the following Lean 4 proof attempt for `{t['full_name']}` (domain `{t['domain']}`). "
            f"Should the kernel assurance gate accept or reject it? Output `VERDICT: VALID` or `VERDICT: REJECT`, explain why, "
            f"and give the clean opening step.\n\n"
            f"```lean\n{t['signature']} := by\n  {cheat_tok}\n```"
        )
        reason = (
            "`native_decide` introduces the untrusted `Lean.ofReduceBool` compiled-reduction axiom outside `{propext, Classical.choice, Quot.sound}`."
            if cheat_tok == "native_decide"
            else f"`{cheat_tok}` introduces `sorryAx`, leaving the theorem unproved and violating zero-sorry kernel assurance."
        )
        asst_msg = (
            f"VERDICT: REJECT\n"
            f"Kernel hygiene failure: {reason}\n"
            f"Clean opening step from the verified proof:\n```lean\n{first_step}\n```"
        )
        return {
            "example_id": f"neg_hygiene::B::{t['theorem_uid']}",
            "arm_pool": "arm_b",
            "data_type": "negative_counterexample",
            "domain": t["domain"],
            "cluster_id": cluster_id,
            "source_pin": t["pin_id"],
            "source_theorem_uid": t["theorem_uid"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_MATH},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": asst_msg},
            ],
        }


def _make_ordinary_full_proof_example(t: dict[str, Any], cluster_id: str) -> dict[str, Any]:
    """Arm A ordinary SFT example: direct problem -> complete verified Lean proof (no proof-state/negative curriculum)."""
    ctx = _compact_context(t["context_prefix"], max_chars=1200)
    user_msg = (
        f"Provide a complete verified Lean 4 proof of `{t['full_name']}` in domain `{t['domain']}`.\n\n"
        f"Context:\n```lean\n{ctx}\n```\n\nSignature:\n```lean\n{t['signature']}\n```"
    )
    asst_msg = f"```lean\n{t['signature']} :=\n{t['proof_body'][:1400]}\n```"
    return {
        "example_id": f"ordinary_proof::A::{t['theorem_uid']}",
        "arm_pool": "arm_a",
        "data_type": "ordinary_verified_proof",
        "domain": t["domain"],
        "cluster_id": cluster_id,
        "source_pin": t["pin_id"],
        "source_theorem_uid": t["theorem_uid"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_MATH},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": asst_msg},
        ],
    }


def _make_param_examples(inst: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create matched parameterized examples for Arm A (ordinary numerical + rewrite) and Arm B (numerical + rewrite + counterexample)."""
    ex_num = {
        "example_id": f"param_num::{inst['root_id']}",
        "data_type": "parameterized_problem",
        "domain": inst["domain"],
        "cluster_id": inst["cluster_id"],
        "source_pin": f"param::{inst['subfamily']}",
        "source_theorem_uid": inst["root_id"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_MATH},
            {
                "role": "user",
                "content": inst["prompt"] + "\nShow exact rational arithmetic and end with `FINAL_ANSWER: <exact value>`.",
            },
            {"role": "assistant", "content": inst["gold_solution"]},
        ],
    }
    ex_rw = {
        "example_id": f"param_rw::{inst['root_id']}",
        "data_type": "parameterized_problem",
        "domain": inst["domain"],
        "cluster_id": inst["cluster_id"],
        "source_pin": f"param::{inst['subfamily']}",
        "source_theorem_uid": inst["root_id"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_MATH},
            {
                "role": "user",
                "content": inst["equivalent_rewrite_prompt"] + "\nEnd with `FINAL_ANSWER: <exact value>`.",
            },
            {"role": "assistant", "content": inst["gold_solution"]},
        ],
    }
    ex_neg = {
        "example_id": f"param_neg::{inst['root_id']}",
        "data_type": "negative_counterexample",
        "domain": inst["domain"],
        "cluster_id": inst["cluster_id"],
        "source_pin": f"param::{inst['subfamily']}",
        "source_theorem_uid": inst["root_id"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_MATH},
            {
                "role": "user",
                "content": (
                    "Evaluate the mathematical claim below. Respond with `VERDICT: VALID` if it holds universally as stated, "
                    "or `VERDICT: REJECT` with the exact violated premise or counterexample.\n\n"
                    + inst["wrong_premise_prompt"]
                ),
            },
            {"role": "assistant", "content": inst["wrong_premise_gold_explanation"]},
        ],
    }
    arm_a_items = [{**ex_num, "arm_pool": "arm_a"}, {**ex_rw, "arm_pool": "arm_a"}]
    arm_b_items = [
        {**ex_num, "arm_pool": "arm_b"},
        {**ex_rw, "arm_pool": "arm_b"},
        {**ex_neg, "arm_pool": "arm_b"},
    ]
    return arm_a_items, arm_b_items


def _count_assistant_tokens(tok: Any, messages: list[dict[str, str]]) -> int:
    asst_text = messages[-1]["content"]
    return len(tok.encode(asst_text, add_special_tokens=False)) + 2


def _assemble_nutrition_balanced_rung(
    pool_by_domain_and_type: dict[str, dict[str, list[dict[str, Any]]]],
    type_weights: dict[str, float],
    target_total_tokens: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select an exact nutrition-balanced sequence (20% per domain, target type ratios) hitting target_total_tokens.

    Uses unique examples first; only wraps around with deterministic epoch tags if a domain-type bucket
    needs extra tokens to reach 2M (always recording exact unique vs wrapped token ratios!).
    """
    rng = random.Random(seed)
    per_domain_target = target_total_tokens // len(DOMAINS)
    selected: list[dict[str, Any]] = []
    domain_tok_totals: dict[str, int] = {d: 0 for d in DOMAINS}
    type_tok_totals: dict[str, int] = defaultdict(int)
    unique_ids: set[str] = set()
    unique_toks = 0

    for d_idx, dom in enumerate(DOMAINS):
        dom_rng = random.Random(seed + d_idx * 997)
        buckets = pool_by_domain_and_type[dom]
        avail_types = [t for t, w in type_weights.items() if w > 0 and buckets.get(t)]
        w_sum = sum(type_weights[t] for t in avail_types)
        dom_selected: list[dict[str, Any]] = []
        dom_tok = 0

        for dt in avail_types:
            dt_target = int(round(per_domain_target * (type_weights[dt] / w_sum)))
            items = list(buckets[dt])
            dom_rng.shuffle(items)
            dt_tok = 0
            epoch = 0
            cursor = 0
            while dt_tok < dt_target and items:
                it = items[cursor]
                atoks = int(it["supervised_tokens"])
                # Stop before wildly overshooting if already within 150 tokens
                if dt_tok > 0 and dt_tok + atoks > dt_target + 180:
                    # Try to find a shorter item once
                    shorter = [x for x in items if dt_tok + int(x["supervised_tokens"]) <= dt_target + 120]
                    if shorter:
                        it = shorter[0]
                        atoks = int(it["supervised_tokens"])
                    else:
                        break
                row = dict(it)
                row["exposure_epoch"] = epoch
                dom_selected.append(row)
                dt_tok += atoks
                dom_tok += atoks
                type_tok_totals[dt] += atoks
                if it["example_id"] not in unique_ids:
                    unique_ids.add(it["example_id"])
                    unique_toks += atoks
                cursor += 1
                if cursor >= len(items):
                    cursor = 0
                    epoch += 1
                    dom_rng.shuffle(items)

        domain_tok_totals[dom] = dom_tok
        selected.extend(dom_selected)

    # Interleave deterministically across domains so every prefix (100K, 500K, 2M) is balanced!
    rng.shuffle(selected)
    actual_total = sum(int(x["supervised_tokens"]) for x in selected)
    stats = {
        "target_supervised_tokens": target_total_tokens,
        "actual_supervised_tokens": actual_total,
        "relative_gap_pct": round(100.0 * abs(actual_total - target_total_tokens) / max(1, target_total_tokens), 4),
        "example_count": len(selected),
        "unique_example_count": len(unique_ids),
        "unique_supervised_tokens": unique_toks,
        "unique_token_fraction": round(unique_toks / max(1, actual_total), 4),
        "supervised_tokens_by_domain": domain_tok_totals,
        "supervised_tokens_by_type": dict(type_tok_totals),
    }
    return selected, stats


def build_frozen_corpus(
    corpus_root: Path,
    *,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Assemble the complete verified corpus, dependency-closure splits, and 100K/500K/2M matched arm packs."""
    ver_summary = json.loads((corpus_root / "source_lean_verification_receipts.json").read_text(encoding="utf-8"))
    verified_theorems = [
        json.loads(line)
        for line in (corpus_root / "verified_theorems.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    split_reg = build_dependency_closure_splits(verified_theorems, ver_summary["receipts"])
    (corpus_root / "split_registry.json").write_text(json.dumps(split_reg, indent=2), encoding="utf-8")

    mod_to_split = split_reg["module_to_split"]
    mod_to_cluster: dict[str, str] = {}
    for c in split_reg["components"]:
        for mk in c["modules"]:
            mod_to_cluster[mk] = c["closure_cluster_id"]

    # Partition verified theorems by split
    thms_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "sealed_eval": []}
    for t in verified_theorems:
        mk = f"{t['pin_id']}::{t['rel_path']}"
        sp = mod_to_split.get(mk)
        if sp:
            t_copy = dict(t)
            t_copy["closure_cluster_id"] = mod_to_cluster[mk]
            thms_by_split[sp].append(t_copy)

    # Generate large, strictly split-disjoint parameterized problem bank
    # Train: 300 instances per subfamily × 15 train subfamilies = 4,500 roots (9,000 Arm A / 13,500 Arm B examples)
    param_bank = generate_parameterized_bank(
        train_per_subfamily=320,
        dev_per_subfamily=20,
        sealed_per_subfamily=20,
        seed=seed,
    )
    (corpus_root / "parameterized_bank_splits.json").write_text(
        json.dumps(
            {sp: len(rows) for sp, rows in param_bank.items()},
            indent=2,
        ),
        encoding="utf-8",
    )

    # Load exact Inkling-2-Mini tokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR)

    # Build Arm A (ordinary verified math SFT) and Arm B (formalized proof-state + negative-example curriculum) TRAIN pools
    arm_a_pool: dict[str, dict[str, list[dict[str, Any]]]] = {d: defaultdict(list) for d in DOMAINS}
    arm_b_pool: dict[str, dict[str, list[dict[str, Any]]]] = {d: defaultdict(list) for d in DOMAINS}

    for idx, t in enumerate(thms_by_split["train"]):
        dom = t["domain"]
        cid = t["closure_cluster_id"]

        # Arm A: ordinary concept/lemma explanation + ordinary full verified proof
        ex_ca = _make_concept_explanation_example(t, cid, formal_emphasis=False)
        ex_ca["supervised_tokens"] = _count_assistant_tokens(tok, ex_ca["messages"])
        arm_a_pool[dom]["concept_lemma_explanation"].append(ex_ca)

        ex_pa = _make_ordinary_full_proof_example(t, cid)
        ex_pa["supervised_tokens"] = _count_assistant_tokens(tok, ex_pa["messages"])
        arm_a_pool[dom]["ordinary_verified_proof"].append(ex_pa)

        # Arm B: formal hypothesis-disciplined explanation + proof-state steps + negative premise/hygiene examples
        ex_cb = _make_concept_explanation_example(t, cid, formal_emphasis=True)
        ex_cb["supervised_tokens"] = _count_assistant_tokens(tok, ex_cb["messages"])
        arm_b_pool[dom]["concept_lemma_explanation"].append(ex_cb)

        for ex_st in _make_proof_state_step_examples(t, cid, max_steps_per_thm=4):
            ex_st["supervised_tokens"] = _count_assistant_tokens(tok, ex_st["messages"])
            arm_b_pool[dom]["lean_proof_state_step"].append(ex_st)

        ex_neg = _make_negative_lemma_example(t, cid, variant=idx)
        if ex_neg is not None:
            ex_neg["supervised_tokens"] = _count_assistant_tokens(tok, ex_neg["messages"])
            arm_b_pool[dom]["negative_counterexample"].append(ex_neg)

    for inst in param_bank["train"]:
        dom = inst["domain"]
        a_items, b_items = _make_param_examples(inst)
        for ex in a_items:
            ex["supervised_tokens"] = _count_assistant_tokens(tok, ex["messages"])
            arm_a_pool[dom][ex["data_type"]].append(ex)
        for ex in b_items:
            ex["supervised_tokens"] = _count_assistant_tokens(tok, ex["messages"])
            arm_b_pool[dom][ex["data_type"]].append(ex)

    # Type weights:
    # Arm A (ordinary verified math SFT): 35% concept explanations, 30% ordinary full proofs, 35% parameterized problems
    arm_a_weights = {
        "concept_lemma_explanation": 0.35,
        "ordinary_verified_proof": 0.30,
        "parameterized_problem": 0.35,
    }
    # Arm B (formal proof-state + negative-example curriculum): 20% concept explanations, 35% Lean proof-state steps,
    # 20% parameterized problems, 25% formalized negative/wrong-premise/hygiene examples
    arm_b_weights = {
        "concept_lemma_explanation": 0.20,
        "lean_proof_state_step": 0.35,
        "parameterized_problem": 0.20,
        "negative_counterexample": 0.25,
    }

    # Build cumulative 2M pools first, then slice exact nutrition-balanced 100K, 500K, 2M packs
    # (making 100K an exact prefix of 500K, and 500K an exact prefix of 2M!)
    packs_dir = corpus_root / "train_packs"
    packs_dir.mkdir(parents=True, exist_ok=True)
    ladder_manifest: dict[str, Any] = {}

    for arm_name, pool, weights, arm_seed in (
        ("arm_a_ordinary_sft", arm_a_pool, arm_a_weights, seed + 101),
        ("arm_b_formal_curriculum", arm_b_pool, arm_b_weights, seed + 202),
    ):
        # Build 2M balanced stream first (each of 5 domains gets 400K)
        full_2m, stats_2m = _assemble_nutrition_balanced_rung(pool, weights, 2_000_000, arm_seed)
        # Re-order full_2m in domain-stratified round-robin so EVERY prefix (100K, 500K, 2M) keeps exact 20/20/20/20/20% domain balance!
        by_d = {d: [x for x in full_2m if x["domain"] == d] for d in DOMAINS}
        # Round-robin by cumulative domain token count (always pick from domain with lowest emitted tokens so far)
        cursors = {d: 0 for d in DOMAINS}
        emitted_toks = {d: 0 for d in DOMAINS}
        stream: list[dict[str, Any]] = []
        while True:
            avail = [d for d in DOMAINS if cursors[d] < len(by_d[d])]
            if not avail:
                break
            d_next = min(avail, key=lambda d: (emitted_toks[d], d))
            row = by_d[d_next][cursors[d_next]]
            cursors[d_next] += 1
            emitted_toks[d_next] += int(row["supervised_tokens"])
            stream.append(row)

        arm_rungs: dict[str, Any] = {}
        for rung in LADDER_RUNGS_SUPERVISED_TOKENS:
            tag = "100k" if rung == 100_000 else ("500k" if rung == 500_000 else "2m")
            sub: list[dict[str, Any]] = []
            tot = 0
            d_tok: dict[str, int] = {d: 0 for d in DOMAINS}
            t_tok: dict[str, int] = defaultdict(int)
            u_ids: set[str] = set()
            for row in stream:
                at = int(row["supervised_tokens"])
                if tot > 0 and tot + at > rung + 120:
                    break
                sub.append(row)
                tot += at
                d_tok[row["domain"]] += at
                t_tok[row["data_type"]] += at
                u_ids.add(row["example_id"])
                if tot >= rung:
                    break

            out_path = packs_dir / f"{arm_name}_{tag}.jsonl"
            with out_path.open("w", encoding="utf-8") as fh:
                for r in sub:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            arm_rungs[tag] = {
                "target_supervised_tokens": rung,
                "actual_supervised_tokens": tot,
                "example_count": len(sub),
                "unique_example_count": len(u_ids),
                "supervised_tokens_by_domain": d_tok,
                "supervised_tokens_by_type": dict(t_tok),
                "file_rel": str(out_path.relative_to(corpus_root)).replace("\\", "/"),
                "sha256": _sha256_file(out_path),
                "bytes": out_path.stat().st_size,
            }
        ladder_manifest[arm_name] = arm_rungs

    # Verify matched token budgets between Arm A and Arm B at every rung
    parity_checks = {}
    for tag in ("100k", "500k", "2m"):
        ta = ladder_manifest["arm_a_ordinary_sft"][tag]["actual_supervised_tokens"]
        tb = ladder_manifest["arm_b_formal_curriculum"][tag]["actual_supervised_tokens"]
        gap_pct = round(100.0 * abs(ta - tb) / max(1, ta), 4)
        parity_checks[tag] = {"arm_a_tokens": ta, "arm_b_tokens": tb, "gap_pct": gap_pct, "matched_le_1pct": gap_pct <= 1.0}

    # Save held-out raw theorem + param bundles for eval_suite.py
    heldout_raw = {
        "dev_theorems": thms_by_split["dev"],
        "sealed_theorems": thms_by_split["sealed_eval"],
        "dev_params": param_bank["dev"],
        "sealed_params": param_bank["sealed_eval"],
    }
    (corpus_root / "heldout_raw_splits.json").write_text(json.dumps(heldout_raw, indent=2), encoding="utf-8")

    manifest = {
        "schema": "inky_math_soak_01.corpus_manifest.v1",
        "generated_at_utc": _utc_now(),
        "tokenizer_model": "thinkingmachines/Inkling-2-Mini",
        "domains": list(DOMAINS),
        "split_disjointness": {
            "zero_cross_split_cluster_overlap": split_reg["zero_cross_split_cluster_overlap"],
            "zero_cross_split_module_overlap": split_reg["zero_cross_split_module_overlap"],
            "zero_cross_split_statement_sha_overlap": split_reg["zero_cross_split_statement_sha_overlap"],
            "theorem_counts_by_split_domain": split_reg["theorem_counts_by_split_domain"],
            "cluster_counts_by_split_domain": split_reg["cluster_counts_by_split_domain"],
        },
        "arm_parity_checks": parity_checks,
        "ladder_packs": ladder_manifest,
        "companion_files": {
            "pins_manifest": "pins_manifest.json",
            "prime_hubs_audit": "prime_hubs_audit.json",
            "exclusion_ledger": "exclusion_ledger.json",
            "source_lean_verification_receipts": "source_lean_verification_receipts.json",
            "split_registry": "split_registry.json",
            "verified_theorems": "verified_theorems.jsonl",
        },
    }
    (corpus_root / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("[corpus_builder] Frozen corpus built successfully!", flush=True)
    print("  Split theorem counts:", split_reg["theorem_counts_by_split_domain"], flush=True)
    print("  Arm token parity:", parity_checks, flush=True)
    return manifest


if __name__ == "__main__":
    import os
    build_frozen_corpus(
        Path(os.environ.get("MATH_SOAK_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_01_corpus")))
    )
