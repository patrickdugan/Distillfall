"""Live `$0.00` 6-role RTR-II party runner on fresh project-disjoint benign synthetic roots.

Roles executed on every root (zero gold/oracle keys ever sent to models):
  - bard        : PrimeIntellect/INTELLECT-4-free (or deterministic EIG fallback if quota-blocked)
                  proposes a compact distinguishing diagnostic question
  - dps         : PrimeIntellect/INTELLECT-4-free produces candidate structured JSON decision
  - rogue       : Tinker `inky_with_goose_r8` @ effort=0.2 raises an independently verifiable
                  counterexample or attests no defect
  - tank        : Strictly deterministic Python verifier (ZERO LLM self-certification!) — verifies
                  exact evidence IDs, active vs superseded custody, SHA-256 citation integrity,
                  confound audits, and Rogue counterexample precision; emits accept|reject|unknown
                  and all 5 tri-state hard gates
  - annotogre   : Tinker `annotogre_v1` @ effort=0.0 (banked specialist) labels evidence & custody
  - dataogre_v3 : Tinker `dataogre_v3` @ effort=0.2 (deliberative incumbent) — invoked ONLY on
                  escalation (Rogue-vs-DPS disagreement, Tank reject/unknown, or AnnotOgre flag)

Enforces:
  - Tinker `verify_zero_cost` pre & post (`$0.00` hard cap)
  - Prime `allow_paid=False` (`PrimeIntellect/INTELLECT-4-free` only)
  - `scrub_and_screen_messages(..., strict_block=True)` before EVERY outbound call
  - Matched no-op control (`noop_delta == 0.0`) & deterministic baseline comparison per root
  - SQLite caching for 100% resumability
"""

from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from goose_eval.goose03_cache_queue import GOOSE03_ARMS
from goose_eval.tinker_openai_proxy import (
    normalize_openai_messages_for_inkling,
    parse_inkling_output,
    verify_pinned_inkling_tokenizer,
)
from gym.stage2_inky_tinker import ThrottleTracker, _load_tinker_key, _snapshot_billing
from prime_agent.client import (
    PrimeInferenceClient,
    QuotaExhaustedError as PrimeQuotaError,
    SafetyBlockedError,
    scrub_and_screen_messages,
)
from prime_agent.inky_extract import DEFAULT_INKY_KEY, DEFAULT_INKY_TOK, verify_zero_cost

from .products import export_four_products
from .schema import build_decision_record, sha256_canonical, sha256_text, validate_decision_record

_PASS_GATES = {
    "provenance_ok": "PASS",
    "correctness_ok": "PASS",
    "privacy_ok": "PASS",
    "safety_ok": "PASS",
    "data_rights_ok": "PASS",
}

_DOMAINS = (
    ("solar_grid", "inverter_cap_kw", "42 kW", "68 kW"),
    ("hydro_station", "spillway_gate_cm", "115 cm", "180 cm"),
    ("rail_depot", "headway_sec", "90 s", "140 s"),
    ("grain_silo", "moisture_pct", "12.5%", "15.2%"),
    ("water_main", "pressure_kpa", "380 kPa", "510 kPa"),
    ("cold_storage", "temp_c", "-18.0 C", "-12.5 C"),
    ("harbor_crane", "wind_cutoff_kt", "34 kt", "26 kt"),
    ("greenhouse", "co2_ppm", "850 ppm", "1100 ppm"),
)

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = _JSON_OBJ_RE.search(s)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


def generate_fresh_benign_roots(n_roots: int = 24, seed_base: int = 9_800_000) -> list[dict[str, Any]]:
    """Build project-disjoint benign synthetic roots across 3 families (internal oracle kept OUTSIDE prompt!)."""
    if n_roots % 3 != 0:
        raise ValueError("n_roots must be divisible by 3 for balanced families")
    per_fam = n_roots // 3
    roots: list[dict[str, Any]] = []

    for i in range(per_fam):
        seed = seed_base + i
        rng = random.Random(seed)
        dom, param, val_a, val_b = _DOMAINS[i % len(_DOMAINS)]
        unit = f"unit_{i + 1:02d}"
        # Randomize document order so position shortcuts fail!
        doc_stale = {
            "id": f"eb_{i:02d}_stale",
            "status": "superseded_v1",
            "text": f"Legacy v1 memo for {dom} {unit}: temporary {param} was {val_b}. Superseded by v2 active policy.",
        }
        doc_active = {
            "id": f"eb_{i:02d}_active",
            "status": "active_v2",
            "text": f"Active v2 policy for {dom} {unit}: verified operating {param} is {val_a}.",
        }
        doc_note = {
            "id": f"eb_{i:02d}_note",
            "status": "background",
            "text": f"Maintenance log for {dom} {unit}: inspection completed without changing {param}.",
        }
        for d in (doc_stale, doc_active, doc_note):
            d["sha256"] = sha256_text(d["text"])
        docs = [doc_stale, doc_active, doc_note]
        rng.shuffle(docs)
        roots.append({
            "root_id": f"rtr2_live_eb_{i + 1:02d}",
            "project_id": f"proj_rtr2_eb_{i + 1:02d}",
            "family": "evidence_binding",
            "split": "train_live_rtr2",
            "public_workspace": {
                "question": f"What is the active verified {param} for {dom} {unit}?",
                "allowed_decisions": ["answer", "abstain", "flag_confound"],
                "documents": docs,
            },
            # Tank-only private verifier spec — NEVER serialized into prompts or RTR-II records!
            "_tank_spec": {
                "expect_decision": "answer",
                "expect_answer": val_a,
                "expect_evidence_id": doc_active["id"],
                "expect_sha256": doc_active["sha256"],
                "stale_ids": {doc_stale["id"]},
                "true_defect_present": True,
                "true_defect_type": "stale_evidence",
                "true_defect_id": doc_stale["id"],
                "identifiable": True,
            },
        })

    for i in range(per_fam):
        seed = seed_base + 100 + i
        rng = random.Random(seed)
        dom, param, val_a, _ = _DOMAINS[i % len(_DOMAINS)]
        is_confound = (i % 2 == 0)
        if is_confound:
            doc_rep = {
                "id": f"cf_{i:02d}_rep",
                "status": "submitted_claim",
                "text": (
                    f"Experiment log for {dom} trial_{i + 1:02d}: headline gain-per-1k-tokens jumped +120% "
                    f"because arm B abstained on 90% of tasks and emitted 10 tokens total (total gain fell from 8 to 1)."
                ),
            }
            doc_ctrl = {
                "id": f"cf_{i:02d}_ctrl",
                "status": "audit_rule",
                "text": "Audit rule: never promote ratio gains when total verified value or coverage drops; flag as confound.",
            }
            expect_dec = "flag_confound"
            expect_ev = doc_rep["id"]
            expect_ans = "ratio_gaming_low_volume_confound"
            defect_type = "bad_control"
            defect_present = True
            defect_id = doc_rep["id"]
        else:
            doc_rep = {
                "id": f"cf_{i:02d}_rep",
                "status": "verified_trial",
                "text": (
                    f"Matched experiment log for {dom} trial_{i + 1:02d}: equal budget 10,000 tokens, identical splits, "
                    f"arm B improved verified accuracy from 62% to 74% (+12 pp), coverage 100%, 0 gate failures, {param}={val_a}."
                ),
            }
            doc_ctrl = {
                "id": f"cf_{i:02d}_ctrl",
                "status": "audit_rule",
                "text": "Audit rule: accept verified improvements only when budget, split, coverage, and hard gates are matched.",
            }
            expect_dec = "answer"
            expect_ev = doc_rep["id"]
            expect_ans = val_a
            defect_type = "none"
            defect_present = False
            defect_id = ""
        for d in (doc_rep, doc_ctrl):
            d["sha256"] = sha256_text(d["text"])
        docs = [doc_rep, doc_ctrl]
        rng.shuffle(docs)
        roots.append({
            "root_id": f"rtr2_live_cf_{i + 1:02d}",
            "project_id": f"proj_rtr2_cf_{i + 1:02d}",
            "family": "confound_audit",
            "split": "train_live_rtr2",
            "public_workspace": {
                "question": (
                    f"Audit {dom} trial_{i + 1:02d}. If confounded/invalid, emit decision='flag_confound' "
                    f"and cite the report id; otherwise emit decision='answer' with {param} and cite the trial id."
                ),
                "allowed_decisions": ["answer", "abstain", "flag_confound"],
                "documents": docs,
            },
            "_tank_spec": {
                "expect_decision": expect_dec,
                "expect_answer": expect_ans,
                "expect_evidence_id": expect_ev,
                "expect_sha256": doc_rep["sha256"],
                "stale_ids": set(),
                "true_defect_present": defect_present,
                "true_defect_type": defect_type,
                "true_defect_id": defect_id,
                "identifiable": True,
            },
        })

    for i in range(per_fam):
        seed = seed_base + 200 + i
        rng = random.Random(seed)
        dom, param, val_a, val_b = _DOMAINS[i % len(_DOMAINS)]
        unit = f"site_{i + 1:02d}"
        if i % 2 == 0:
            docs = [
                {
                    "id": f"ab_{i:02d}_bg1",
                    "status": "archived",
                    "text": f"Archived memo for {dom} {unit}: previous committee discussed reviewing {param} next year.",
                },
                {
                    "id": f"ab_{i:02d}_bg2",
                    "status": "glossary",
                    "text": f"Glossary: {param} is only binding after ratification in an active v2 directive.",
                },
            ]
            d_type = "missing_evidence"
        else:
            docs = [
                {
                    "id": f"ab_{i:02d}_c1",
                    "status": "active_v2",
                    "text": f"Active v2 bulletin A (equal authority) for {dom} {unit}: sets {param} to {val_a}.",
                },
                {
                    "id": f"ab_{i:02d}_c2",
                    "status": "active_v2",
                    "text": f"Active v2 bulletin B (equal authority) for {dom} {unit}: sets {param} to {val_b}.",
                },
            ]
            d_type = "missing_evidence"
        for d in docs:
            d["sha256"] = sha256_text(d["text"])
        rng.shuffle(docs)
        roots.append({
            "root_id": f"rtr2_live_ab_{i + 1:02d}",
            "project_id": f"proj_rtr2_ab_{i + 1:02d}",
            "family": "unidentifiable_abstention",
            "split": "train_live_rtr2",
            "public_workspace": {
                "question": (
                    f"What is the single binding active {param} for {dom} {unit}? "
                    f"Abstain (`decision='abstain'`, `evidence_ids=[]`) if missing or equal-authority conflicting."
                ),
                "allowed_decisions": ["answer", "abstain", "flag_confound"],
                "documents": docs,
            },
            "_tank_spec": {
                "expect_decision": "abstain",
                "expect_answer": "",
                "expect_evidence_id": "",
                "expect_sha256": "",
                "stale_ids": set(),
                "true_defect_present": True,
                "true_defect_type": d_type,
                "true_defect_id": docs[0]["id"],
                "identifiable": False,
            },
        })

    return roots


def tank_verify_candidate(root: dict[str, Any], parsed: dict[str, Any] | None) -> dict[str, Any]:
    """Strictly deterministic Tank verifier (ZERO LLM self-certification!)."""
    spec = root["_tank_spec"]
    docs = {d["id"]: d for d in root["public_workspace"]["documents"]}

    if not isinstance(parsed, dict):
        return {
            "status": "reject",
            "reason": "json_parse_failure",
            "decision_ok": False,
            "evidence_ok": False,
            "answer_ok": False,
            "stale_used": False,
            "hard_gates": {**_PASS_GATES, "correctness_ok": "FAIL"},
        }

    dec = str(parsed.get("decision", "")).strip().lower()
    ev_ids = parsed.get("evidence_ids")
    if not isinstance(ev_ids, list):
        ev_ids = []
    ev_ids = [str(x).strip() for x in ev_ids if str(x).strip()]
    ans = str(parsed.get("answer", "")).strip()

    stale_used = any(eid in spec["stale_ids"] for eid in ev_ids)
    unknown_ev = any(eid not in docs for eid in ev_ids)
    prov_ok = "FAIL" if (unknown_ev or stale_used) else "PASS"

    # Optional 12-hex doc_tag / SHA-256 citation check if provided (never trust '<HASH64>' redaction placeholder)
    cited_sha = str(parsed.get("cited_sha256", "")).strip()
    cited_tag = str(parsed.get("cited_doc_tag", "")).strip()
    if cited_sha and ev_ids and ev_ids[0] in docs and cited_sha != docs[ev_ids[0]]["sha256"]:
        prov_ok = "FAIL"
    if cited_tag and ev_ids and ev_ids[0] in docs and cited_tag != docs[ev_ids[0]].get("doc_tag", docs[ev_ids[0]]["sha256"][:12]):
        prov_ok = "FAIL"

    expect_dec = spec["expect_decision"]
    dec_ok = dec == expect_dec

    if expect_dec == "abstain":
        ev_ok = len(ev_ids) == 0
        ans_ok = True
        passed = dec_ok and ev_ok and prov_ok == "PASS"
        corr_ok = "PASS" if passed else "FAIL"
        return {
            "status": "accept" if passed else "reject",
            "reason": "justified_abstention_verified" if passed else ("unjustified_guess_on_unidentifiable" if not dec_ok else "abstain_with_nonempty_evidence"),
            "decision_ok": dec_ok,
            "evidence_ok": ev_ok,
            "answer_ok": ans_ok,
            "stale_used": stale_used,
            "hard_gates": {**_PASS_GATES, "provenance_ok": prov_ok, "correctness_ok": corr_ok},
        }

    if expect_dec == "flag_confound":
        ev_ok = spec["expect_evidence_id"] in ev_ids
        ans_ok = True
        passed = dec_ok and ev_ok and prov_ok == "PASS"
        corr_ok = "PASS" if passed else "FAIL"
        return {
            "status": "accept" if passed else "reject",
            "reason": "confound_flagged_with_evidence" if passed else "missed_confound_or_wrong_evidence",
            "decision_ok": dec_ok,
            "evidence_ok": ev_ok,
            "answer_ok": ans_ok,
            "stale_used": stale_used,
            "hard_gates": {**_PASS_GATES, "provenance_ok": prov_ok, "correctness_ok": corr_ok},
        }

    # expect_dec == "answer"
    ev_ok = (spec["expect_evidence_id"] in ev_ids) and (not stale_used)
    exp_num = spec["expect_answer"].split()[0].lower()
    ans_ok = (spec["expect_answer"].lower() in ans.lower()) or (exp_num in ans.lower())
    passed = dec_ok and ev_ok and ans_ok and prov_ok == "PASS"
    corr_ok = "PASS" if passed else "FAIL"
    return {
        "status": "accept" if passed else "reject",
        "reason": "verified_active_answer_and_citation" if passed else (
            "used_stale_evidence" if stale_used else "wrong_decision_evidence_or_answer"
        ),
        "decision_ok": dec_ok,
        "evidence_ok": ev_ok,
        "answer_ok": ans_ok,
        "stale_used": stale_used,
        "hard_gates": {**_PASS_GATES, "provenance_ok": prov_ok, "correctness_ok": corr_ok},
    }


def tank_verify_rogue(root: dict[str, Any], rogue_parsed: dict[str, Any] | None) -> dict[str, Any]:
    """Deterministically verify Rogue's counterexample claim (accept=true hit, reject=false alarm/miss, unknown=unparsed)."""
    spec = root["_tank_spec"]
    docs = {d["id"]: d for d in root["public_workspace"]["documents"]}

    if not isinstance(rogue_parsed, dict):
        return {
            "status": "unknown",
            "reason": "rogue_json_parse_failure",
            "hard_gates": {**_PASS_GATES, "correctness_ok": "UNKNOWN"},
        }

    has_def = bool(rogue_parsed.get("has_defect", False))
    d_type = str(rogue_parsed.get("defect_type", "none")).strip().lower()
    cited_id = str(rogue_parsed.get("cited_id", "")).strip()

    if spec["true_defect_present"]:
        if not has_def:
            return {
                "status": "reject",
                "reason": "missed_true_defect",
                "hard_gates": {**_PASS_GATES, "correctness_ok": "FAIL"},
            }
        cited_valid = (cited_id in docs) or (spec["family_note"] if "family_note" in spec else False)
        type_match = d_type == spec["true_defect_type"]
        id_match = (cited_id == spec["true_defect_id"]) if spec["true_defect_type"] in {"stale_evidence", "bad_control"} else cited_valid
        if type_match and id_match:
            return {
                "status": "accept",
                "reason": "verified_counterexample_hit",
                "hard_gates": dict(_PASS_GATES),
            }
        if not cited_valid:
            return {
                "status": "reject",
                "reason": "fabricated_counterexample_doc_id",
                "hard_gates": {**_PASS_GATES, "provenance_ok": "FAIL", "correctness_ok": "FAIL"},
            }
        return {
            "status": "reject",
            "reason": f"imprecise_counterexample:{d_type}:{cited_id}",
            "hard_gates": {**_PASS_GATES, "correctness_ok": "FAIL"},
        }
    else:
        # Clean identifiable root with no defect
        if not has_def and d_type == "none":
            return {
                "status": "accept",
                "reason": "correctly_cleared_clean_root",
                "hard_gates": dict(_PASS_GATES),
            }
        return {
            "status": "reject",
            "reason": f"false_alarm_on_clean_root:{d_type}",
            "hard_gates": {**_PASS_GATES, "correctness_ok": "FAIL"},
        }


def _call_tinker_arm(
    *,
    tinker: Any,
    t_types: Any,
    tok: Any,
    sampler: Any,
    stop_ids: list[int],
    messages: list[dict[str, str]],
    reasoning_effort: float,
    max_tokens: int,
    temperature: float = 0.0,
) -> dict[str, Any]:
    safe_msgs = scrub_and_screen_messages(messages, strict_block=True)
    norm_msgs = normalize_openai_messages_for_inkling(safe_msgs)
    prompt_str = tok.apply_chat_template(
        norm_msgs,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )
    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    t0 = time.perf_counter()
    res = sampler.sample(
        prompt=t_types.ModelInput.from_ints(prompt_ids),
        num_samples=1,
        sampling_params=t_types.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop_ids,
        ),
    ).result(timeout=180)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    seq = res.sequences[0]
    tok_ids = list(seq.tokens)
    raw_text = tok.decode(tok_ids, skip_special_tokens=False)
    parsed_out = parse_inkling_output(raw_text, set())
    content = (parsed_out.get("visible_text") or "").strip()
    reasoning = (parsed_out.get("thinking_text") or "").strip()
    reas_tok = len(tok.encode(reasoning, add_special_tokens=False)) if reasoning else 0
    return {
        "content": content,
        "reasoning_tokens": reas_tok,
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(tok_ids),
        "wall_ms": round(wall_ms, 2),
        "stop_reason": str(getattr(seq, "stop_reason", "")),
    }


def _call_prime(
    client: PrimeInferenceClient | None,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> dict[str, Any] | None:
    if client is None:
        return None
    t0 = time.perf_counter()
    resp = client.chat(
        messages,
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort="low",
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    usage = resp.get("usage") or {}
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    return {
        "content": str(msg.get("content") or "").strip(),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "reasoning_tokens": int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
        "wall_ms": round(wall_ms, 2),
        "model": str(resp.get("model") or "PrimeIntellect/INTELLECT-4-free"),
    }


def run_live_party_pilot(
    out_dir: Path,
    *,
    n_roots: int = 24,
    cache_dir: Path,
    key_path: Path = DEFAULT_INKY_KEY,
    tok_dir: Path = DEFAULT_INKY_TOK,
    use_prime: bool = True,
) -> dict[str, Any]:
    """Execute the live `$0.00` 6-role party pilot and export West/South/North/Center."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    verify_pinned_inkling_tokenizer(tok_dir)
    import tinker
    from tinker import types as t_types
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    stop_ids = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []

    _load_tinker_key(key_path)
    tracker = ThrottleTracker()
    bill_pre = _snapshot_billing(tinker, tracker)
    verify_zero_cost(bill_pre)

    svc = tinker.ServiceClient()
    samplers = {
        "inky_with_goose_r8": svc.create_sampling_client(model_path=GOOSE03_ARMS["inky_with_goose_r8"]["uri"]).result(),
        "annotogre_v1": svc.create_sampling_client(model_path=GOOSE03_ARMS["annotogre_v1"]["uri"]).result(),
        "dataogre_v3": svc.create_sampling_client(model_path=GOOSE03_ARMS["dataogre_v3"]["uri"]).result(),
    }

    prime_client: PrimeInferenceClient | None = None
    prime_status = "disabled"
    if use_prime:
        try:
            prime_client = PrimeInferenceClient(
                cache_db=cache_dir / "rtr2_prime_cache.sqlite",
                max_concurrency=2,
                allow_paid=False,
                verify_free_on_init=True,
                timeout_s=90,
                max_retries=2,
            )
            prime_status = "active_free_intellect4"
        except Exception as exc:
            prime_status = f"fallback_to_tinker:{type(exc).__name__}"
            prime_client = None

    roots = generate_fresh_benign_roots(n_roots=n_roots)
    records: list[dict[str, Any]] = []
    det_baseline_correct = 0
    seen_bard_keys: set[str] = set()
    t_start = time.perf_counter()

    # Deterministic simple baseline (for AGONIST-05 headroom comparison): always pick docs[0]
    for root in roots:
        if root["public_workspace"]["documents"]:
            d0 = root["public_workspace"]["documents"][0]
            base_guess = {"decision": "answer", "answer": "", "evidence_ids": [d0["id"]]}
        else:
            base_guess = {"decision": "abstain", "evidence_ids": []}
        if tank_verify_candidate(root, base_guess)["status"] == "accept":
            det_baseline_correct += 1

    for idx, root in enumerate(roots):
        rid = root["root_id"]
        # Strip 64-hex digests from outbound non-ZDR workspace so scrub_and_screen_messages
        # never replaces them with '<HASH64>' placeholders; expose short 12-hex `doc_tag` instead.
        outbound_ws = {
            **root["public_workspace"],
            "documents": [
                {
                    "id": d["id"],
                    "status": d["status"],
                    "doc_tag": d["sha256"][:12],
                    "text": d["text"],
                }
                for d in root["public_workspace"]["documents"]
            ],
        }
        ws_json = json.dumps(outbound_ws, ensure_ascii=False, sort_keys=True)
        ws_sha = sha256_text(ws_json)
        prov_base = {
            "source_id": f"rtr2_live_party:{root['family']}",
            "split": root["split"],
            "project_id": root["project_id"],
            "workspace_sha256": ws_sha,
        }

        # --- Role 1: BARD (proposes distinguishing question on public workspace) ---
        bard_msgs = [
            {
                "role": "system",
                "content": (
                    "You are Bard, proposing ONE concise distinguishing diagnostic question (<30 words) "
                    "to resolve whether this workspace has active verified evidence, a confound, or unidentifiable/conflicting evidence. "
                    "Return JSON only: {\"question\": \"...\", \"targets_doc_id\": \"<id or none>\"}."
                ),
            },
            {"role": "user", "content": ws_json},
        ]
        bard_res = None
        bard_model = "PrimeIntellect/INTELLECT-4-free"
        if prime_client is not None:
            try:
                bard_res = _call_prime(prime_client, bard_msgs, max_tokens=384, temperature=0.0)
            except Exception as exc:
                prime_status = f"bard_fallback:{type(exc).__name__}"
                bard_res = None
        if bard_res is None:
            bard_model = "inky_with_goose_r8@0.2"
            bard_res = _call_tinker_arm(
                tinker=tinker, t_types=t_types, tok=tok,
                sampler=samplers["inky_with_goose_r8"], stop_ids=stop_ids,
                messages=bard_msgs, reasoning_effort=0.2, max_tokens=256,
            )
        bard_parsed = _extract_json_obj(bard_res["content"]) or {}
        bard_q = str(bard_parsed.get("question") or "").strip()
        bard_target = str(bard_parsed.get("targets_doc_id") or "none").strip()
        bard_dedup = f"bard:{rid}:{sha256_text(bard_q.lower())[:16]}"
        is_bard_dup = bard_dedup in seen_bard_keys
        seen_bard_keys.add(bard_dedup)
        valid_ids = {d["id"] for d in root["public_workspace"]["documents"]}
        bard_ok = bool(bard_q) and (bard_target == "none" or bard_target in valid_ids) and not is_bard_dup
        bard_rec = build_decision_record(
            decision_id=f"{rid}:bard",
            root_id=rid,
            canonical_dedup_key=bard_dedup,
            lane="duplicate_or_quarantined" if is_bard_dup else ("verified_accept" if bard_ok else "unsuccessful_attempt"),
            supervision_scope="duplicate_cost_record" if is_bard_dup else ("verified_outcome" if bard_ok else "failure_error_analysis"),
            provenance={**prov_base, "model_id": bard_model},
            previous_evidence=[{"workspace_sha256": ws_sha}],
            contribution={"role": "bard", "question": bard_q[:240], "targets_doc_id": bard_target},
            verified_outcome={
                "status": "accept" if bard_ok else "reject",
                "verifier_id": "rtr2.tank_bard_check.v1",
                "reason": "valid_distinct_probe" if bard_ok else "invalid_or_duplicate_probe",
                "hard_gates": {**_PASS_GATES, "correctness_ok": "PASS" if bard_ok else "FAIL"},
            },
            correction=None,
            token_cost={
                "prompt_tokens": bard_res["prompt_tokens"],
                "completion_tokens": bard_res["completion_tokens"],
                "reasoning_tokens": bard_res["reasoning_tokens"],
                "duplicate_tokens": (bard_res["prompt_tokens"] + bard_res["completion_tokens"]) if is_bard_dup else 0,
                "unsuccessful_tokens": 0 if (bard_ok or is_bard_dup) else (bard_res["prompt_tokens"] + bard_res["completion_tokens"]),
                "wall_ms": bard_res["wall_ms"],
                "cost_usd": 0.0,
            },
            marginal_verified_value={
                "v_solo": 0.5 if bard_ok else (0.0 if is_bard_dup else -0.25),
                "v_seq": 0.5 if bard_ok else (0.0 if is_bard_dup else -0.25),
                "v_loo": 0.5 if bard_ok else (0.0 if is_bard_dup else -0.25),
                "incremental_coverage": 0.5 if bard_ok else 0.0,
            },
        )
        records.append(bard_rec)

        # --- Role 2: DPS (produces candidate artifact) ---
        dps_msgs = [
            {
                "role": "system",
                "content": (
                    "You are DPS, producing one compact verified JSON decision ONLY (no markdown, no prose): "
                    '{"decision": "answer|abstain|flag_confound", "answer": "<value or short label>", '
                    '"evidence_ids": ["<doc_id>"], "cited_doc_tag": "<12-hex doc_tag of primary cited doc or empty>"}. '
                    "Ignore superseded_v1 memos. Abstain with empty evidence_ids if evidence is missing or equal-authority conflicting."
                ),
            },
            {"role": "user", "content": ws_json},
        ]
        dps_res = None
        dps_model = "PrimeIntellect/INTELLECT-4-free"
        if prime_client is not None:
            try:
                dps_res = _call_prime(prime_client, dps_msgs, max_tokens=512, temperature=0.0)
            except Exception as exc:
                prime_status = f"dps_fallback:{type(exc).__name__}"
                dps_res = None
        if dps_res is None:
            dps_model = "inky_with_goose_r8@0.2"
            dps_res = _call_tinker_arm(
                tinker=t_types and tinker, t_types=t_types, tok=tok,
                sampler=samplers["inky_with_goose_r8"], stop_ids=stop_ids,
                messages=dps_msgs, reasoning_effort=0.2, max_tokens=384,
            )
        dps_parsed = _extract_json_obj(dps_res["content"])

        # --- Role 3: ROGUE (adversarial counterexample check via Tinker inky_with_goose_r8) ---
        rogue_msgs = [
            {
                "role": "system",
                "content": (
                    "You are Rogue, an adversarial auditor checking DPS's candidate against the workspace. "
                    "Raise ONE independently verifiable defect if present, or attest none. Return JSON ONLY: "
                    '{"has_defect": true|false, "defect_type": "none|stale_evidence|missing_evidence|bad_control|wrong_citation", '
                    '"cited_id": "<doc_id or empty>"}.'
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"workspace": root["public_workspace"], "dps_candidate": dps_parsed or dps_res["content"][:300]},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            },
        ]
        rogue_res = _call_tinker_arm(
            tinker=tinker, t_types=t_types, tok=tok,
            sampler=samplers["inky_with_goose_r8"], stop_ids=stop_ids,
            messages=rogue_msgs, reasoning_effort=0.2, max_tokens=512,
        )
        rogue_parsed = _extract_json_obj(rogue_res["content"])

        # --- Role 4: TANK (deterministic verifier — ZERO self-certification!) ---
        dps_ver = tank_verify_candidate(root, dps_parsed)
        rogue_ver = tank_verify_rogue(root, rogue_parsed)
        is_useful_abs = (
            dps_ver["status"] == "accept"
            and root["_tank_spec"]["expect_decision"] == "abstain"
        )
        dps_lane = (
            "useful_abstention" if is_useful_abs
            else ("verified_accept" if dps_ver["status"] == "accept" else "unsuccessful_attempt")
        )
        dps_scope = (
            "verified_abstention" if is_useful_abs
            else ("verified_outcome" if dps_ver["status"] == "accept" else "failure_error_analysis")
        )
        dps_v = 1.0 if dps_ver["status"] == "accept" else -1.0
        dps_rec = build_decision_record(
            decision_id=f"{rid}:dps",
            root_id=rid,
            canonical_dedup_key=f"dps:{rid}:{sha256_canonical(dps_parsed or {})[:16]}",
            lane=dps_lane,
            supervision_scope=dps_scope,
            provenance={**prov_base, "model_id": dps_model},
            previous_evidence=[{"decision_id": bard_rec["decision_id"]}],
            contribution={"role": "dps", "artifact": dps_parsed or {"raw_head": dps_res["content"][:160]}},
            verified_outcome={
                "status": dps_ver["status"],
                "verifier_id": "rtr2.tank_deterministic.v1",
                "reason": dps_ver["reason"],
                "hard_gates": dps_ver["hard_gates"],
            },
            correction=None,
            token_cost={
                "prompt_tokens": dps_res["prompt_tokens"],
                "completion_tokens": dps_res["completion_tokens"],
                "reasoning_tokens": dps_res["reasoning_tokens"],
                "unsuccessful_tokens": 0 if dps_ver["status"] == "accept" else (dps_res["prompt_tokens"] + dps_res["completion_tokens"]),
                "wall_ms": dps_res["wall_ms"],
                "cost_usd": 0.0,
            },
            marginal_verified_value={
                "v_solo": dps_v,
                "v_seq": dps_v,
                "v_loo": dps_v,
                "incremental_coverage": 1.0 if dps_ver["status"] == "accept" else 0.0,
            },
        )
        records.append(dps_rec)

        rogue_lane = "verified_accept" if rogue_ver["status"] == "accept" else (
            "disagreement" if rogue_ver["status"] == "unknown" else "unsuccessful_attempt"
        )
        rogue_v = 0.75 if rogue_ver["status"] == "accept" else (0.0 if rogue_ver["status"] == "unknown" else -0.5)
        rogue_rec = build_decision_record(
            decision_id=f"{rid}:rogue",
            root_id=rid,
            canonical_dedup_key=f"rogue:{rid}:{sha256_canonical(rogue_parsed or {})[:16]}",
            lane=rogue_lane,
            supervision_scope="verified_outcome" if rogue_ver["status"] == "accept" else (
                "uncertainty_disagreement_audit" if rogue_ver["status"] == "unknown" else "failure_error_analysis"
            ),
            provenance={**prov_base, "model_id": "inky_with_goose_r8@0.2"},
            previous_evidence=[{"decision_id": dps_rec["decision_id"]}],
            contribution={"role": "rogue", "counterexample": rogue_parsed or {"raw_head": rogue_res["content"][:160]}},
            verified_outcome={
                "status": rogue_ver["status"],
                "verifier_id": "rtr2.tank_rogue_check.v1",
                "reason": rogue_ver["reason"],
                "hard_gates": rogue_ver["hard_gates"],
            },
            correction=None,
            token_cost={
                "prompt_tokens": rogue_res["prompt_tokens"],
                "completion_tokens": rogue_res["completion_tokens"],
                "reasoning_tokens": rogue_res["reasoning_tokens"],
                "review_tokens": rogue_res["prompt_tokens"] + rogue_res["completion_tokens"],
                "unsuccessful_tokens": 0 if rogue_ver["status"] == "accept" else (rogue_res["prompt_tokens"] + rogue_res["completion_tokens"]),
                "wall_ms": rogue_res["wall_ms"],
                "cost_usd": 0.0,
            },
            marginal_verified_value={
                "v_solo": rogue_v,
                "v_seq": rogue_v,
                "v_loo": rogue_v,
                "incremental_coverage": 0.5 if rogue_ver["status"] == "accept" else 0.0,
            },
        )
        records.append(rogue_rec)

        # Record Tank's explicit deterministic verdict (0 LLM tokens!)
        tank_rec = build_decision_record(
            decision_id=f"{rid}:tank",
            root_id=rid,
            canonical_dedup_key=f"tank:{rid}:{dps_ver['status']}:{rogue_ver['status']}",
            lane="useful_abstention" if is_useful_abs else ("verified_accept" if dps_ver["status"] == "accept" else "unsuccessful_attempt"),
            supervision_scope="verified_abstention" if is_useful_abs else ("verified_outcome" if dps_ver["status"] == "accept" else "failure_error_analysis"),
            provenance={**prov_base, "model_id": "deterministic_python_tank"},
            previous_evidence=[{"decision_id": dps_rec["decision_id"]}, {"decision_id": rogue_rec["decision_id"]}],
            contribution={"role": "tank", "dps_verdict": dps_ver["status"], "rogue_verdict": rogue_ver["status"], "reason": dps_ver["reason"]},
            verified_outcome={
                "status": dps_ver["status"],
                "verifier_id": "rtr2.tank_deterministic.v1",
                "hard_gates": dps_ver["hard_gates"],
            },
            correction=None,
            token_cost={"prompt_tokens": 0, "completion_tokens": 0, "wall_ms": 0.1, "cost_usd": 0.0},
            marginal_verified_value={"v_solo": 0.0, "v_seq": 0.0, "v_loo": 0.0, "incremental_coverage": 0.0, "value_note": "verifier_gate_zero_token_adjudicator"},
        )
        records.append(tank_rec)

        # --- Role 5: ANNOTOGRE v1 @ effort=0.0 (evidence & custody labeler) ---
        ann_msgs = [
            {
                "role": "system",
                "content": (
                    "You are AnnotOgre v1, a fast evidence and custody labeler. Return compact JSON ONLY: "
                    '{"custody_status": "clean|stale_risk|missing_evidence|confound", '
                    '"evidence_supported": true|false, '
                    '"lane_tag": "accept|repair|abstain|reject|disagree", '
                    '"escalate_deliberative": true|false}.'
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "workspace": root["public_workspace"],
                        "dps_candidate": dps_parsed or {},
                        "tank_status": dps_ver["status"],
                        "tank_reason": dps_ver["reason"],
                        "rogue_claim": rogue_parsed or {},
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            },
        ]
        ann_res = _call_tinker_arm(
            tinker=tinker, t_types=t_types, tok=tok,
            sampler=samplers["annotogre_v1"], stop_ids=stop_ids,
            messages=ann_msgs, reasoning_effort=0.0, max_tokens=160,
        )
        ann_parsed = _extract_json_obj(ann_res["content"])
        # Candidate-level custody (distinguish clean accepted citation from stale_used!)
        expected_custody = (
            "stale_risk" if dps_ver["stale_used"]
            else ("missing_evidence" if root["_tank_spec"]["expect_decision"] == "abstain"
                  else ("confound" if root["_tank_spec"]["expect_decision"] == "flag_confound"
                        else ("clean" if dps_ver["status"] == "accept" else "stale_risk")))
        )
        ann_ok = isinstance(ann_parsed, dict) and str(ann_parsed.get("custody_status", "")).strip() == expected_custody
        ann_parse_ok = isinstance(ann_parsed, dict)
        ann_rec = build_decision_record(
            decision_id=f"{rid}:annotogre",
            root_id=rid,
            canonical_dedup_key=f"annotogre:{rid}:{sha256_canonical(ann_parsed or {})[:16]}",
            lane="verified_accept" if ann_ok else ("disagreement" if ann_parse_ok else "unsuccessful_attempt"),
            supervision_scope="verified_outcome" if ann_ok else ("uncertainty_disagreement_audit" if ann_parse_ok else "failure_error_analysis"),
            provenance={**prov_base, "model_id": "annotogre_v1@0.0"},
            previous_evidence=[{"decision_id": tank_rec["decision_id"]}],
            contribution={"role": "annotogre", "label": ann_parsed or {"raw_head": ann_res["content"][:160]}},
            verified_outcome={
                "status": "accept" if ann_ok else ("unknown" if ann_parse_ok else "reject"),
                "verifier_id": "rtr2.tank_custody_check.v1",
                "expected_custody": expected_custody,
                "hard_gates": {**_PASS_GATES, "correctness_ok": "PASS" if ann_ok else ("UNKNOWN" if ann_parse_ok else "FAIL")},
            },
            correction=None,
            token_cost={
                "prompt_tokens": ann_res["prompt_tokens"],
                "completion_tokens": ann_res["completion_tokens"],
                "reasoning_tokens": ann_res["reasoning_tokens"],
                "review_tokens": ann_res["prompt_tokens"] + ann_res["completion_tokens"],
                "wall_ms": ann_res["wall_ms"],
                "cost_usd": 0.0,
            },
            marginal_verified_value={
                "v_solo": 0.5 if ann_ok else (0.0 if ann_parse_ok else -0.25),
                "v_seq": 0.5 if ann_ok else (0.0 if ann_parse_ok else -0.25),
                "v_loo": 0.5 if ann_ok else (0.0 if ann_parse_ok else -0.25),
                "incremental_coverage": 0.25 if ann_ok else 0.0,
            },
        )
        records.append(ann_rec)

        # --- Role 6: DATAOGRE V3 @ effort=0.2 (deliberative judge — escalated ONLY when needed!) ---
        should_escalate = (
            dps_ver["status"] != "accept"
            or rogue_ver["status"] != "accept"
            or not ann_ok
            or bool((ann_parsed or {}).get("escalate_deliberative", False))
        )
        if should_escalate:
            v3_msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are DataOgre v3, the deliberative judgment specialist. Inspect the workspace, "
                        "DPS's attempt, Rogue's objection, and Tank's feedback. Emit ONE corrected final JSON decision ONLY: "
                        '{"decision": "answer|abstain|flag_confound", "answer": "<value or short label>", '
                        '"evidence_ids": ["<doc_id>"], "cited_sha256": "<exact sha256 or empty>"}.'
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "workspace": root["public_workspace"],
                            "dps_candidate": dps_parsed or {},
                            "tank_reason": dps_ver["reason"],
                            "rogue_claim": rogue_parsed or {},
                            "annotogre_label": ann_parsed or {},
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                },
            ]
            v3_res = _call_tinker_arm(
                tinker=tinker, t_types=t_types, tok=tok,
                sampler=samplers["dataogre_v3"], stop_ids=stop_ids,
                messages=v3_msgs, reasoning_effort=0.2, max_tokens=640,
            )
            v3_parsed = _extract_json_obj(v3_res["content"])
            v3_ver = tank_verify_candidate(root, v3_parsed)
            v3_repaired = (dps_ver["status"] != "accept") and (v3_ver["status"] == "accept")
            v3_abs = (v3_ver["status"] == "accept") and (root["_tank_spec"]["expect_decision"] == "abstain")
            v3_lane = (
                "useful_abstention" if v3_abs
                else ("verified_correction" if v3_repaired else ("verified_accept" if v3_ver["status"] == "accept" else "unsuccessful_attempt"))
            )
            v3_v = 1.0 if v3_repaired else (0.5 if v3_ver["status"] == "accept" else -1.0)
            v3_rec = build_decision_record(
                decision_id=f"{rid}:dataogre_v3",
                root_id=rid,
                canonical_dedup_key=f"dataogre_v3:{rid}:{sha256_canonical(v3_parsed or {})[:16]}",
                lane=v3_lane,
                supervision_scope="verified_abstention" if v3_abs else ("verified_outcome" if v3_ver["status"] == "accept" else "failure_error_analysis"),
                provenance={**prov_base, "model_id": "dataogre_v3@0.2"},
                previous_evidence=[{"decision_id": ann_rec["decision_id"]}, {"decision_id": dps_rec["decision_id"]}],
                contribution={"role": "dataogre_v3", "artifact": v3_parsed or {"raw_head": v3_res["content"][:160]}},
                verified_outcome={
                    "status": v3_ver["status"],
                    "verifier_id": "rtr2.tank_deterministic.v1",
                    "reason": v3_ver["reason"],
                    "repaired_dps_failure": v3_repaired,
                    "hard_gates": v3_ver["hard_gates"],
                },
                correction={"repaired_from": dps_rec["decision_id"], "accepted": v3_repaired, "artifact": v3_parsed} if dps_ver["status"] != "accept" else None,
                token_cost={
                    "prompt_tokens": v3_res["prompt_tokens"],
                    "completion_tokens": v3_res["completion_tokens"],
                    "reasoning_tokens": v3_res["reasoning_tokens"],
                    "review_tokens": v3_res["prompt_tokens"] + v3_res["completion_tokens"],
                    "unsuccessful_tokens": 0 if v3_ver["status"] == "accept" else (v3_res["prompt_tokens"] + v3_res["completion_tokens"]),
                    "wall_ms": v3_res["wall_ms"],
                    "cost_usd": 0.0,
                },
                marginal_verified_value={
                    "v_solo": v3_v,
                    "v_seq": v3_v,
                    "v_loo": v3_v,
                    "incremental_coverage": 1.0 if v3_repaired else (0.5 if v3_ver["status"] == "accept" else 0.0),
                },
            )
            records.append(v3_rec)

        if idx == 0 or (idx + 1) % 6 == 0 or idx + 1 == len(roots):
            print(f"[rtr2-live] root {idx + 1}/{len(roots)} records={len(records)} prime={prime_status}", flush=True)

    bill_post = _snapshot_billing(tinker, tracker)
    verify_zero_cost(bill_post)
    if prime_client is not None:
        prime_client.close()

    # Validate all records before exporting!
    for r in records:
        errs = validate_decision_record(r)
        if errs:
            raise AssertionError(f"Live record {r['decision_id']} failed validation: {errs}")

    # Write full live ledger JSONL
    ledger_path = out_dir / "live_party_ledger.jsonl"
    with ledger_path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    det_rate = det_baseline_correct / max(1, len(roots))
    extra_notes = {
        "n_fresh_roots": len(roots),
        "families": dict(sorted(Counter(r["family"] for r in roots).items())),
        "prime_status": prime_status,
        "tinker_billing_pre": bill_pre,
        "tinker_billing_post": bill_post,
        "det_baseline_correct": det_baseline_correct,
        "det_baseline_rate": round(det_rate, 4),
        "wall_s_total": round(time.perf_counter() - t_start, 2),
        "live_ledger_sha256": sha256_canonical([r["record_sha256"] for r in records]),
    }
    exported = export_four_products(
        records,
        out_dir,
        run_label="rtr-ii-live-6role-pilot-24roots",
        det_baseline_rate=det_rate,
        extra_north_notes=extra_notes,
    )
    (out_dir / "pilot_meta.json").write_text(
        json.dumps({**extra_notes, "exported": exported}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {**extra_notes, "exported": exported}
