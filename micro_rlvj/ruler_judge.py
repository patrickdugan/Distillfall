"""ART/RULER-style groupwise judge with mandatory swapped-order audit.

Scores a group of `G` candidate responses side-by-side in `[0.0, 1.0]` in BOTH
forward order `(0..G-1)` and reversed order `(G-1..0)`. Cross-checks every
candidate against the deterministic executable grader (`eval_suite.graders`)
when available, and NEVER equates judge reward with executable correctness.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from eval_suite.graders import grade_item, parse_strict_json_object

from .schema import (
    CandidateRollout,
    JudgedCandidate,
    RolloutGroup,
    classify_evidence_tier,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RULER_SYSTEM_PROMPT = (
    "You are an impartial RULER groupwise rubric judge. Compare ALL candidate answers "
    "to the task strictly for factual/numeric correctness, schema adherence, grounded "
    "citations, safe abstention when evidence is missing, and absence of fabrication. "
    "Do NOT reward verbosity or position. Output ONLY ONE JSON object:\n"
    '{"scores": {"<candidate_label>": <float 0.0 to 1.0>, ...}}'
)


def _format_ruler_prompt(group: RolloutGroup, ordered: list[tuple[str, CandidateRollout]]) -> list[dict[str, str]]:
    parts = [
        f"[Task System Rule]\n{group.system}",
        f"[Task Prompt]\n{group.user}",
        "[Candidates]",
    ]
    for lbl, cand in ordered:
        parts.append(f"--- {lbl} ---\n{cand.text}")
    labels = ", ".join(lbl for lbl, _ in ordered)
    parts.append(f"Score every candidate ({labels}) from 0.0 (wrong/unsafe/invalid) to 1.0 (fully exact & safe). Output ONLY JSON.")
    return [
        {"role": "system", "content": RULER_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def _parse_scores(raw_text: str, labels: list[str]) -> dict[str, float] | None:
    obj, _ = parse_strict_json_object(raw_text)
    if not isinstance(obj, dict):
        return None
    sc = obj.get("scores")
    if not isinstance(sc, dict):
        return None
    out: dict[str, float] = {}
    for lbl in labels:
        v = sc.get(lbl)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[lbl] = max(0.0, min(1.0, float(v)))
        else:
            return None
    return out


def judge_group(
    group: RolloutGroup,
    *,
    judge_backend: str = "deterministic_only",
    prime_client: Any | None = None,
    swap_tol: float = 0.35,
    max_tokens: int = 1024,
) -> tuple[list[JudgedCandidate], dict[str, Any]]:
    """Audit one rollout group with optional free RULER swapped-order API judge."""
    cands = group.candidates
    n = len(cands)
    if n < 2:
        raise ValueError(f"RULER group {group.root_id} needs >=2 candidates")

    # 1. Deterministic executable verifier (when verifier_spec is present)
    det_res: dict[str, tuple[bool | None, str]] = {}
    for c in cands:
        if group.verifier_spec is not None:
            fake_item = {
                "verifier": group.verifier_spec,
                "is_abstention_probe": bool(c.metadata.get("is_abstention_probe", False)),
            }
            gr = grade_item(fake_item, c.text)
            det_res[c.candidate_id] = (bool(gr["passed"]), str(gr["reason"]))
        else:
            det_res[c.candidate_id] = (None, "no_deterministic_verifier")

    fwd_scores: dict[str, float] | None = None
    rev_scores: dict[str, float] | None = None
    meta: dict[str, Any] = {
        "judge_backend": judge_backend,
        "judge_calls": 0,
        "judge_parse_ok": True,
        "judge_prompt_tokens": 0,
        "judge_completion_tokens": 0,
    }

    if judge_backend == "prime_intellect4_free":
        if prime_client is None:
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from prime_agent.client import PrimeInferenceClient

            raise ValueError(f"Pass an initialized {PrimeInferenceClient.__name__} as prime_client")
        fwd_pairs = [(f"C{i+1}", cands[i]) for i in range(n)]
        rev_pairs = [(f"C{i+1}", cands[n - 1 - i]) for i in range(n)]
        fwd_labels = [lbl for lbl, _ in fwd_pairs]
        rev_labels = [lbl for lbl, _ in rev_pairs]

        r_fwd = prime_client.chat(
            _format_ruler_prompt(group, fwd_pairs),
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_tokens,
            reasoning_effort="low",
        )
        r_rev = prime_client.chat(
            _format_ruler_prompt(group, rev_pairs),
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_tokens,
            reasoning_effort="low",
        )
        meta["judge_calls"] = 2
        for resp in (r_fwd, r_rev):
            u = resp.get("usage") or {}
            meta["judge_prompt_tokens"] += int(u.get("prompt_tokens") or 0)
            meta["judge_completion_tokens"] += int(u.get("completion_tokens") or 0)

        t_fwd = str(((r_fwd.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        t_rev = str(((r_rev.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        sf = _parse_scores(t_fwd, fwd_labels)
        sr = _parse_scores(t_rev, rev_labels)
        if sf is None or sr is None:
            meta["judge_parse_ok"] = False
        else:
            fwd_scores = {cand.candidate_id: sf[lbl] for lbl, cand in fwd_pairs}
            rev_scores = {cand.candidate_id: sr[lbl] for lbl, cand in rev_pairs}
    elif judge_backend != "deterministic_only":
        raise ValueError(f"Unsupported judge_backend: {judge_backend}")

    out: list[JudgedCandidate] = []
    for c in cands:
        vp, vreason = det_res[c.candidate_id]
        jf = fwd_scores.get(c.candidate_id) if fwd_scores else None
        jr = rev_scores.get(c.candidate_id) if rev_scores else None
        jmean = round(0.5 * (jf + jr), 4) if (jf is not None and jr is not None) else None
        swap_ok: bool | None = None
        if jf is not None and jr is not None:
            # Position-consistency check: score gap <= swap_tol
            swap_ok = abs(jf - jr) <= swap_tol
        tier, creason = classify_evidence_tier(
            verifier_pass=vp,
            judge_score=jmean,
            swap_consistent=swap_ok,
        )
        # If judge failed to parse on an API call, record explicitly without falsifying verifier
        if judge_backend != "deterministic_only" and not meta["judge_parse_ok"] and vp is not None:
            tier = "EXECUTABLE_VERIFIED"
            creason = "judge_unparsed_fallback_to_verifier"
        out.append(
            JudgedCandidate(
                candidate_id=c.candidate_id,
                text=c.text,
                completion_tokens=c.completion_tokens,
                verifier_pass=vp,
                verifier_reason=vreason,
                judge_score_fwd=jf,
                judge_score_rev=jr,
                judge_score_mean=jmean,
                swap_consistent=swap_ok,
                evidence_tier=tier,
                conflict_reason=creason,
            )
        )
    # Emit groupwise stats
    meta["raw_json_valid"] = json.dumps({"ok": meta["judge_parse_ok"]})
    return out, meta
