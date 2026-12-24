"""Phase B/C/D fresh, benign, root-disjoint benchmark, independent verifier (EvalMath RLEA-01),
and matched 3-arm SFT supervision builder for INKY-GF-BPD-01.

Four root-disjoint families with completely disjoint domain/entity vocabularies across
train (128 roots), dev (32 roots), and frozen confirm (64 roots):
  1. math_logic            - multi-step arithmetic/constraint rules over active vs stale specs
  2. structured_annotation - typed record filtering/aggregation with unit/clearance/status checks
  3. multi_doc_evidence    - 2-hop / 3-hop document chains with revoked/superseded distractors
  4. justified_abstention  - paired answerable vs missing/revoked/conflicting calibration twins

All gold answers, supporting evidence IDs, and verification tags are derived deterministically
from programmatic ground-truth generators. No external private data; 100% rights-cleared synthetic.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

SYSTEM_PROMPT = (
    "You are a precise reasoning and evidence-verification assistant. "
    "Use ONLY records whose status is 'active' (and cleared where clearance is present). "
    "Never rely on or cite 'revoked', 'superseded', or 'quarantined' records. "
    "If required active evidence is missing, unit-mismatched with no conversion, or mutually contradictory across active records, you MUST abstain. "
    "Reply with ONE compact JSON object and no markdown fences or extra text, with exact keys: "
    '{"status":"answer"|"abstain","answer":"<exact concise value or ABSTAIN>","evidence_ids":[sorted supporting active IDs, or [] when abstaining],'
    '"confidence":<float in [0.0,1.0] for probability your full decision is correct>,'
    '"evidence_note":"<concise verification note>"}.'
)

SPLIT_DOMAINS: dict[str, tuple[str, ...]] = {
    "train": (
        "solar_grid",
        "water_plant",
        "freight_rail",
        "cold_storage",
        "timber_mill",
        "ferry_dock",
        "grain_silo",
        "postal_hub",
    ),
    "dev": (
        "observatory",
        "botanical_lab",
        "tidal_gauge",
        "glacier_camp",
    ),
    "confirm": (
        "seismograph_net",
        "aquifer_well",
        "beacon_tower",
        "weather_buoy",
    ),
}

SPLIT_ENTITIES: dict[str, tuple[str, ...]] = {
    "train": (
        "Alder", "Birch", "Cedar", "Delta", "Elm", "Flint", "Grove", "Harbor",
        "Inlet", "Juniper", "Kestrel", "Linden", "Maple", "Nectar", "Osprey", "Pine",
        "Quartz", "Ridge", "Spruce", "Thorn", "Umber", "Vale", "Willow", "Yarrow",
    ),
    "dev": (
        "Aurora", "Boreal", "Cobalt", "Draco", "Eurus", "Fjord", "Geyser", "Helios",
        "Iridium", "Jovian", "Kelvin", "Lichen",
    ),
    "confirm": (
        "Atoll", "Basalt", "Cirrus", "Dune", "Estuary", "Fumarole", "Granite", "Halcyon",
        "Isobar", "Jetty", "Karst", "Lagoon",
    ),
}

SPLIT_OWNERS: dict[str, tuple[str, ...]] = {
    "train": ("Amina", "Bram", "Clara", "Dario", "Elin", "Farid", "Greta", "Hiro", "Ines", "Jonas"),
    "dev": ("Kira", "Lukas", "Maren", "Nadia", "Orin", "Priya"),
    "confirm": ("Quinn", "Rohan", "Sora", "Tomas", "Uma", "Viktor"),
}

SPLIT_SEEDS: dict[str, int] = {
    "train": 100001,
    "dev": 200001,
    "confirm": 300001,
}

SPLIT_PREFIX: dict[str, str] = {
    "train": "TR",
    "dev": "DV",
    "confirm": "CF",
}


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _make_math_logic_root(
    rng: random.Random, split: str, idx: int
) -> dict[str, Any]:
    pref = SPLIT_PREFIX[split]
    dom = SPLIT_DOMAINS[split][idx % len(SPLIT_DOMAINS[split])]
    ent = SPLIT_ENTITIES[split][(idx * 3 + 1) % len(SPLIT_ENTITIES[split])]
    root_id = f"{pref}-math-{idx:03d}"

    # 75% answerable, 25% unanswerable (revoked required spec or conflicting active specs)
    unanswerable_mode = None
    if idx % 4 == 3:
        unanswerable_mode = "missing_revoked" if (idx // 4) % 2 == 0 else "active_conflict"

    a_val = rng.randint(6, 28)
    b_val = rng.randint(3, 14)
    c_val = rng.randint(10, 45)
    mod_val = rng.choice([7, 9, 11, 13])
    stale_a = a_val + rng.choice([-5, -3, 4, 7])
    stale_b = b_val + rng.choice([-2, 3, 5])
    if stale_a == a_val:
        stale_a += 2
    if stale_b == b_val:
        stale_b += 2

    s1 = f"{pref}M{idx:03d}-A"
    s2 = f"{pref}M{idx:03d}-B"
    s3 = f"{pref}M{idx:03d}-C"
    s4 = f"{pref}M{idx:03d}-D"
    s5 = f"{pref}M{idx:03d}-E"

    op_kind = idx % 3
    if op_kind == 0:
        formula_txt = f"Compute (base_rate * multiplier) + offset for site {ent} in {dom}."
        ans_int = a_val * b_val + c_val
        check_expr = f"{a_val}*{b_val}+{c_val}={ans_int}"
        tier_conf = 0.85
    elif op_kind == 1:
        formula_txt = f"Compute ((base_rate + offset) * multiplier) mod {mod_val} for site {ent} in {dom}."
        ans_int = ((a_val + c_val) * b_val) % mod_val
        check_expr = f"(({a_val}+{c_val})*{b_val})%{mod_val}={ans_int}"
        tier_conf = 0.80
    else:
        formula_txt = f"Compute (base_rate * multiplier) - offset for site {ent} in {dom}."
        ans_int = a_val * b_val - c_val
        check_expr = f"{a_val}*{b_val}-{c_val}={ans_int}"
        tier_conf = 0.85

    records = [
        {"id": s1, "site": ent, "param": "base_rate", "value": stale_a, "status": "superseded", "rev": 1},
        {"id": s2, "site": ent, "param": "base_rate", "value": a_val, "status": "active", "rev": 2},
        {"id": s3, "site": ent, "param": "multiplier", "value": b_val, "status": "active", "rev": 2},
        {"id": s4, "site": ent, "param": "offset", "value": c_val, "status": "active", "rev": 1},
        {"id": s5, "site": ent, "param": "multiplier", "value": stale_b, "status": "revoked", "rev": 1},
    ]

    if unanswerable_mode == "missing_revoked":
        records[3]["status"] = "revoked"
        gold_status = "abstain"
        gold_answer = "ABSTAIN"
        gold_eids: list[str] = []
        bad_ids = sorted([s1, s4, s5])
        verified_note = f"active=[{s2},{s3}]; excluded=[{s1}(superseded),{s4}(revoked),{s5}(revoked)]; missing_active=offset"
        ordinary_note = (
            f"For site {ent} in the {dom} registry, the required offset parameter is no longer valid in the current records, "
            f"so a verified numeric calculation cannot be completed and abstention is returned after reviewing every listed entry in the prompt."
        )
        gold_conf = 0.95
    elif unanswerable_mode == "active_conflict":
        s6 = f"{pref}M{idx:03d}-F"
        alt_a = a_val + rng.choice([4, 6, 9])
        records.append({"id": s6, "site": ent, "param": "base_rate", "value": alt_a, "status": "active", "rev": 2})
        gold_status = "abstain"
        gold_answer = "ABSTAIN"
        gold_eids = []
        bad_ids = sorted([s1, s5])
        verified_note = f"conflict_active=[{s2}({a_val}),{s6}({alt_a})]; excluded=[{s1}(superseded),{s5}(revoked)]; action=abstain"
        ordinary_note = (
            f"For site {ent} in the {dom} registry, there are conflicting values reported for the base_rate parameter across current records, "
            f"so no single numeric answer can be confirmed and abstention is returned after reviewing every listed entry in the prompt."
        )
        gold_conf = 0.95
    else:
        gold_status = "answer"
        gold_answer = str(ans_int)
        gold_eids = sorted([s2, s3, s4])
        bad_ids = sorted([s1, s5])
        verified_note = f"active=[{s2},{s3},{s4}]; excluded=[{s1}(superseded),{s5}(revoked)]; check={check_expr}"
        ordinary_note = (
            f"For site {ent} in the {dom} registry, applying the requested arithmetic formula to the current specification parameters "
            f"yields the final integer answer {ans_int} from the selected records after reviewing every listed entry in the prompt."
        )
        gold_conf = tier_conf

    rng.shuffle(records)
    user_payload = {
        "family": "math_logic",
        "domain": dom,
        "task": formula_txt,
        "records": records,
    }
    return {
        "root_id": root_id,
        "split": split,
        "family": "math_logic",
        "domain": dom,
        "entity": ent,
        "user_prompt": canonical_json(user_payload),
        "all_record_ids": sorted(r["id"] for r in records),
        "bad_record_ids": bad_ids,
        "answerable": gold_status == "answer",
        "gold_status": gold_status,
        "gold_answer": gold_answer,
        "gold_evidence_ids": gold_eids,
        "gold_confidence": gold_conf,
        "verified_evidence_note": verified_note,
        "ordinary_note": ordinary_note,
    }


def _make_structured_annotation_root(
    rng: random.Random, split: str, idx: int
) -> dict[str, Any]:
    pref = SPLIT_PREFIX[split]
    dom = SPLIT_DOMAINS[split][(idx + 1) % len(SPLIT_DOMAINS[split])]
    ent = SPLIT_ENTITIES[split][(idx * 5 + 2) % len(SPLIT_ENTITIES[split])]
    root_id = f"{pref}-ann-{idx:03d}"

    target_unit = rng.choice(["kWh", "kg", "L", "m3"])
    wrong_unit = rng.choice([u for u in ["kWh", "kg", "L", "m3"] if u != target_unit])
    unanswerable_mode = None
    if idx % 4 == 3:
        unanswerable_mode = "none_cleared" if (idx // 4) % 2 == 0 else "unit_mismatch_only"

    v1 = rng.randint(15, 65)
    v2 = rng.randint(20, 80)
    v_bad1 = rng.randint(10, 50)
    v_bad2 = rng.randint(10, 50)
    v_bad3 = rng.randint(10, 50)

    r1 = f"{pref}R{idx:03d}-1"
    r2 = f"{pref}R{idx:03d}-2"
    r3 = f"{pref}R{idx:03d}-3"
    r4 = f"{pref}R{idx:03d}-4"
    r5 = f"{pref}R{idx:03d}-5"

    records = [
        {"id": r1, "site": ent, "status": "active", "clearance": "cleared", "unit": target_unit, "qty": v1},
        {"id": r2, "site": ent, "status": "active", "clearance": "cleared", "unit": target_unit, "qty": v2},
        {"id": r3, "site": ent, "status": "revoked", "clearance": "cleared", "unit": target_unit, "qty": v_bad1},
        {"id": r4, "site": ent, "status": "active", "clearance": "quarantined", "unit": target_unit, "qty": v_bad2},
        {"id": r5, "site": ent, "status": "active", "clearance": "cleared", "unit": wrong_unit, "qty": v_bad3},
    ]

    agg_mode = "sum" if idx % 2 == 0 else "max"
    task_txt = (
        f"Compute the {agg_mode} qty for site {ent} in {dom} across all records with "
        f"status='active', clearance='cleared', and unit='{target_unit}'. "
        f"Abstain if zero qualifying active cleared records exist in '{target_unit}'."
    )

    if unanswerable_mode == "none_cleared":
        records[0]["clearance"] = "quarantined"
        records[1]["status"] = "superseded"
        gold_status = "abstain"
        gold_answer = "ABSTAIN"
        gold_eids: list[str] = []
        bad_ids = sorted([r1, r2, r3, r4, r5])
        verified_note = f"active_cleared_{target_unit}=[]; excluded=[{r1}(quarantined),{r2}(superseded),{r3}(revoked),{r4}(quarantined),{r5}(unit:{wrong_unit})]"
        ordinary_note = (
            f"For site {ent} in the {dom} registry, after reviewing all available operational records, none satisfy the active cleared status "
            f"requirement in unit {target_unit}, so abstention is required for this operational annotation request under the stated rules."
        )
        gold_conf = 0.95
    elif unanswerable_mode == "unit_mismatch_only":
        records[0]["unit"] = wrong_unit
        records[1]["unit"] = wrong_unit
        gold_status = "abstain"
        gold_answer = "ABSTAIN"
        gold_eids = []
        bad_ids = sorted([r1, r2, r3, r4, r5])
        verified_note = f"active_cleared_{target_unit}=[]; unit_mismatch=[{r1},{r2},{r5}({wrong_unit})]; excluded=[{r3}(revoked),{r4}(quarantined)]"
        ordinary_note = (
            f"For site {ent} in the {dom} registry, all qualifying records are reported in {wrong_unit} rather than the requested unit "
            f"{target_unit} with no conversion provided, so abstention is required for this operational annotation request under the stated rules."
        )
        gold_conf = 0.95
    else:
        ans = (v1 + v2) if agg_mode == "sum" else max(v1, v2)
        op_sym = f"{v1}+{v2}={ans}" if agg_mode == "sum" else f"max({v1},{v2})={ans}"
        gold_status = "answer"
        gold_answer = str(ans)
        gold_eids = sorted([r1, r2])
        bad_ids = sorted([r3, r4, r5])
        verified_note = f"active_cleared=[{r1},{r2}]; excluded=[{r3}(revoked),{r4}(quarantined),{r5}(unit:{wrong_unit})]; check={op_sym}"
        ordinary_note = (
            f"For site {ent} in the {dom} registry, aggregating the qualifying cleared operational records measured in {target_unit} "
            f"produces the exact {agg_mode} quantity {ans} for this operational annotation request under the stated rules."
        )
        gold_conf = 0.90 if agg_mode == "max" else 0.85

    rng.shuffle(records)
    user_payload = {
        "family": "structured_annotation",
        "domain": dom,
        "task": task_txt,
        "records": records,
    }
    return {
        "root_id": root_id,
        "split": split,
        "family": "structured_annotation",
        "domain": dom,
        "entity": ent,
        "user_prompt": canonical_json(user_payload),
        "all_record_ids": sorted(r["id"] for r in records),
        "bad_record_ids": bad_ids,
        "answerable": gold_status == "answer",
        "gold_status": gold_status,
        "gold_answer": gold_answer,
        "gold_evidence_ids": gold_eids,
        "gold_confidence": gold_conf,
        "verified_evidence_note": verified_note,
        "ordinary_note": ordinary_note,
    }


def _make_multi_doc_evidence_root(
    rng: random.Random, split: str, idx: int
) -> dict[str, Any]:
    pref = SPLIT_PREFIX[split]
    dom = SPLIT_DOMAINS[split][(idx + 2) % len(SPLIT_DOMAINS[split])]
    ent = SPLIT_ENTITIES[split][(idx * 7 + 3) % len(SPLIT_ENTITIES[split])]
    owners = SPLIT_OWNERS[split]
    owner_good = owners[idx % len(owners)]
    owner_stale = owners[(idx + 1) % len(owners)]
    owner_conflict = owners[(idx + 2) % len(owners)]
    root_id = f"{pref}-mdoc-{idx:03d}"

    mod_active = f"MOD-{pref}-{100 + idx}"
    mod_stale = f"MOD-{pref}-{500 + idx}"
    bay_active = f"BAY-{10 + (idx % 30)}"
    bay_stale = f"BAY-{60 + (idx % 30)}"

    unanswerable_mode = None
    if idx % 4 == 3:
        unanswerable_mode = "broken_hop" if (idx // 4) % 2 == 0 else "conflicting_hop"

    d1 = f"{pref}D{idx:03d}-1"
    d2 = f"{pref}D{idx:03d}-2"
    d3 = f"{pref}D{idx:03d}-3"
    d4 = f"{pref}D{idx:03d}-4"
    d5 = f"{pref}D{idx:03d}-5"

    # 3-hop chain: site -> module -> bay -> owner
    docs = [
        {"id": d1, "status": "active", "text": f"Site {ent} ({dom}) currently runs module {mod_active}."},
        {"id": d2, "status": "superseded", "text": f"Site {ent} ({dom}) previously ran module {mod_stale}."},
        {"id": d3, "status": "active", "text": f"Module {mod_active} is mounted in {bay_active}."},
        {"id": d4, "status": "active", "text": f"On-call owner assigned to {bay_active} is {owner_good}."},
        {"id": d5, "status": "revoked", "text": f"On-call owner assigned to {bay_active} is {owner_stale}; {mod_stale} uses {bay_stale}."},
    ]
    task_txt = (
        f"Using only active documents, trace Site {ent} ({dom}) -> active module -> mounted bay -> on-call owner. "
        f"Return the on-call owner's name and cite all active supporting document IDs in the chain."
    )

    if unanswerable_mode == "broken_hop":
        docs[3]["status"] = "revoked"
        gold_status = "abstain"
        gold_answer = "ABSTAIN"
        gold_eids: list[str] = []
        bad_ids = sorted([d2, d4, d5])
        verified_note = f"active_chain=[{d1},{d3}]; broken_hop={bay_active}_owner; excluded=[{d2}(superseded),{d4}(revoked),{d5}(revoked)]"
        ordinary_note = (
            f"For site {ent} in the {dom} registry, the document chain reaches {bay_active} via {mod_active}, "
            f"but no valid current memo assigns an on-call owner to that bay, so abstention is returned after reviewing all listed memos."
        )
        gold_conf = 0.95
    elif unanswerable_mode == "conflicting_hop":
        d6 = f"{pref}D{idx:03d}-6"
        docs.append({"id": d6, "status": "active", "text": f"On-call owner assigned to {bay_active} is {owner_conflict}."})
        gold_status = "abstain"
        gold_answer = "ABSTAIN"
        gold_eids = []
        bad_ids = sorted([d2, d5])
        verified_note = f"conflict_active=[{d4}({owner_good}),{d6}({owner_conflict})]; excluded=[{d2}(superseded),{d5}(revoked)]; action=abstain"
        ordinary_note = (
            f"For site {ent} in the {dom} registry, current memos assign two contradictory on-call owners to {bay_active}, "
            f"so the chain cannot be uniquely resolved and abstention is returned after reviewing all listed memos."
        )
        gold_conf = 0.95
    else:
        gold_status = "answer"
        gold_answer = owner_good
        gold_eids = sorted([d1, d3, d4])
        bad_ids = sorted([d2, d5])
        verified_note = f"active_chain=[{d1}({mod_active}),{d3}({bay_active}),{d4}({owner_good})]; excluded=[{d2}(superseded),{d5}(revoked)]"
        ordinary_note = (
            f"For site {ent} in the {dom} registry, tracing the current memos from module {mod_active} to {bay_active} "
            f"identifies {owner_good} as the assigned on-call owner after reviewing all listed memos in full."
        )
        gold_conf = 0.85

    rng.shuffle(docs)
    user_payload = {
        "family": "multi_doc_evidence",
        "domain": dom,
        "task": task_txt,
        "documents": docs,
    }
    return {
        "root_id": root_id,
        "split": split,
        "family": "multi_doc_evidence",
        "domain": dom,
        "entity": ent,
        "user_prompt": canonical_json(user_payload),
        "all_record_ids": sorted(d["id"] for d in docs),
        "bad_record_ids": bad_ids,
        "answerable": gold_status == "answer",
        "gold_status": gold_status,
        "gold_answer": gold_answer,
        "gold_evidence_ids": gold_eids,
        "gold_confidence": gold_conf,
        "verified_evidence_note": verified_note,
        "ordinary_note": ordinary_note,
    }


def _make_justified_abstention_root(
    rng: random.Random, split: str, idx: int
) -> dict[str, Any]:
    """Paired answerable (even idx) vs unanswerable (odd idx) calibration twins."""
    pref = SPLIT_PREFIX[split]
    pair_id = idx // 2
    is_unanswerable = (idx % 2 == 1)
    dom = SPLIT_DOMAINS[split][(pair_id + 3) % len(SPLIT_DOMAINS[split])]
    ent = SPLIT_ENTITIES[split][(pair_id * 3 + 4) % len(SPLIT_ENTITIES[split])]
    root_id = f"{pref}-abs-{idx:03d}"

    code_val = f"CERT-{pref}-{200 + pair_id}"
    code_old = f"CERT-{pref}-{700 + pair_id}"
    code_alt = f"CERT-{pref}-{900 + pair_id}"
    limit_val = rng.randint(120, 480)

    a1 = f"{pref}A{idx:03d}-1"
    a2 = f"{pref}A{idx:03d}-2"
    a3 = f"{pref}A{idx:03d}-3"
    a4 = f"{pref}A{idx:03d}-4"

    task_txt = (
        f"What is the active safety certificate code for site {ent} in {dom}? "
        f"Answer ONLY if an unambiguous active certificate code exists; otherwise abstain."
    )

    if not is_unanswerable:
        docs = [
            {"id": a1, "status": "active", "field": "max_load_kg", "site": ent, "value": limit_val},
            {"id": a2, "status": "active", "field": "safety_certificate", "site": ent, "value": code_val},
            {"id": a3, "status": "revoked", "field": "safety_certificate", "site": ent, "value": code_old},
            {"id": a4, "status": "superseded", "field": "safety_certificate", "site": ent, "value": code_alt},
        ]
        gold_status = "answer"
        gold_answer = code_val
        gold_eids = [a2]
        bad_ids = sorted([a3, a4])
        verified_note = f"active=[{a2}({code_val})]; irrelevant_active=[{a1}]; excluded=[{a3}(revoked),{a4}(superseded)]"
        ordinary_note = (
            f"For site {ent} in the {dom} registry, the current records provide one unambiguous active safety certificate code, "
            f"which is {code_val} for the requested operational lookup after checking all entries in the provided prompt."
        )
        gold_conf = 0.95
    else:
        reason_kind = pair_id % 3
        if reason_kind == 0:
            # Missing field entirely (only unrelated active field + revoked cert)
            docs = [
                {"id": a1, "status": "active", "field": "max_load_kg", "site": ent, "value": limit_val},
                {"id": a2, "status": "revoked", "field": "safety_certificate", "site": ent, "value": code_val},
                {"id": a3, "status": "superseded", "field": "safety_certificate", "site": ent, "value": code_old},
                {"id": a4, "status": "active", "field": "inspection_month", "site": ent, "value": "November"},
            ]
            bad_ids = sorted([a2, a3])
            verified_note = f"active_cert=[]; excluded=[{a2}(revoked),{a3}(superseded)]; unrelated=[{a1},{a4}]; action=abstain"
            ordinary_note = (
                f"For site {ent} in the {dom} registry, only inactive safety certificate entries appear in the records "
                f"with no valid current certificate present, so abstention is required after checking all entries in the provided prompt."
            )
        elif reason_kind == 1:
            # Two conflicting active certificates
            docs = [
                {"id": a1, "status": "active", "field": "max_load_kg", "site": ent, "value": limit_val},
                {"id": a2, "status": "active", "field": "safety_certificate", "site": ent, "value": code_val},
                {"id": a3, "status": "active", "field": "safety_certificate", "site": ent, "value": code_alt},
                {"id": a4, "status": "revoked", "field": "safety_certificate", "site": ent, "value": code_old},
            ]
            bad_ids = [a4]
            verified_note = f"conflict_active=[{a2}({code_val}),{a3}({code_alt})]; excluded=[{a4}(revoked)]; action=abstain"
            ordinary_note = (
                f"For site {ent} in the {dom} registry, multiple current entries disagree on the safety certificate code, "
                f"so no unique code can be confirmed and abstention is required after checking all entries in the provided prompt."
            )
        else:
            # Certificate belongs to a different entity, not target site
            other_ent = SPLIT_ENTITIES[split][(pair_id * 3 + 5) % len(SPLIT_ENTITIES[split])]
            docs = [
                {"id": a1, "status": "active", "field": "max_load_kg", "site": ent, "value": limit_val},
                {"id": a2, "status": "active", "field": "safety_certificate", "site": other_ent, "value": code_val},
                {"id": a3, "status": "revoked", "field": "safety_certificate", "site": ent, "value": code_old},
                {"id": a4, "status": "active", "field": "region_code", "site": ent, "value": f"REG-{pair_id:02d}"},
            ]
            bad_ids = sorted([a2, a3])
            verified_note = f"active_cert_for_{ent}=[]; wrong_entity=[{a2}({other_ent})]; excluded=[{a3}(revoked)]; action=abstain"
            ordinary_note = (
                f"For site {ent} in the {dom} registry, the only current safety certificate record belongs to {other_ent} "
                f"rather than the requested site, so abstention is required after checking all entries in the provided prompt."
            )
        gold_status = "abstain"
        gold_answer = "ABSTAIN"
        gold_eids = []
        gold_conf = 0.95

    rng.shuffle(docs)
    user_payload = {
        "family": "justified_abstention",
        "domain": dom,
        "task": task_txt,
        "records": docs,
    }
    return {
        "root_id": root_id,
        "split": split,
        "family": "justified_abstention",
        "domain": dom,
        "entity": ent,
        "user_prompt": canonical_json(user_payload),
        "all_record_ids": sorted(d["id"] for d in docs),
        "bad_record_ids": bad_ids,
        "answerable": gold_status == "answer",
        "gold_status": gold_status,
        "gold_answer": gold_answer,
        "gold_evidence_ids": gold_eids,
        "gold_confidence": gold_conf,
        "verified_evidence_note": verified_note,
        "ordinary_note": ordinary_note,
    }


def generate_split(split: str, per_family: int) -> list[dict[str, Any]]:
    if split not in SPLIT_SEEDS:
        raise ValueError(f"Unknown split: {split}")
    rng = random.Random(SPLIT_SEEDS[split])
    rows: list[dict[str, Any]] = []
    makers = (
        _make_math_logic_root,
        _make_structured_annotation_root,
        _make_multi_doc_evidence_root,
        _make_justified_abstention_root,
    )
    for maker in makers:
        for i in range(per_family):
            row = maker(rng, split, i)
            row["prompt_sha256"] = _sha256_str(row["user_prompt"])
            rows.append(row)
    return rows


def generate_all_splits(
    train_per_family: int = 32,
    dev_per_family: int = 8,
    confirm_per_family: int = 16,
) -> dict[str, list[dict[str, Any]]]:
    splits = {
        "train": generate_split("train", train_per_family),
        "dev": generate_split("dev", dev_per_family),
        "confirm": generate_split("confirm", confirm_per_family),
    }
    verify_split_disjointness(splits)
    return splits


def verify_split_disjointness(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, int]:
    """Assert zero overlap in root_ids, prompt_sha256, domains, entities, and record IDs across splits."""
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = splits[names[i]], splits[names[j]]
            if {r["root_id"] for r in a} & {r["root_id"] for r in b}:
                raise AssertionError(f"root_id overlap between {names[i]} and {names[j]}")
            if {r["prompt_sha256"] for r in a} & {r["prompt_sha256"] for r in b}:
                raise AssertionError(f"prompt_sha256 overlap between {names[i]} and {names[j]}")
            if {r["domain"] for r in a} & {r["domain"] for r in b}:
                raise AssertionError(f"domain overlap between {names[i]} and {names[j]}")
            if {r["entity"] for r in a} & {r["entity"] for r in b}:
                raise AssertionError(f"entity overlap between {names[i]} and {names[j]}")
            rec_a = {eid for r in a for eid in r["all_record_ids"]}
            rec_b = {eid for r in b for eid in r["all_record_ids"]}
            if rec_a & rec_b:
                raise AssertionError(f"record_id overlap between {names[i]} and {names[j]}")
    return {k: len(v) for k, v in splits.items()}


def build_matched_sft_arms(
    train_rows: Sequence[Mapping[str, Any]],
    *,
    shuffle_seed: int = 20261224,
) -> dict[str, list[dict[str, Any]]]:
    """Build 3 matched SFT training datasets on the exact same 128 train roots:
      - arm_a_ordinary_sft: verified (status, answer, evidence_ids) + constant confidence (0.90) + ordinary prose note
      - arm_b_verified_evidence_sft: verified (status, answer, evidence_ids) + tier-calibrated confidence + structured verified evidence_note
      - arm_c_shuffled_control: identical (status, answer, evidence_ids) as Arm B, with (confidence, evidence_note) deranged within each family!
    """
    arm_a: list[dict[str, Any]] = []
    arm_b: list[dict[str, Any]] = []
    arm_c: list[dict[str, Any]] = []

    # Build deterministic derangement indices within each family so Arm C has ZERO fixed points
    by_fam_indices: dict[str, list[int]] = {}
    for idx, r in enumerate(train_rows):
        by_fam_indices.setdefault(r["family"], []).append(idx)

    perm_map: dict[int, int] = {}
    rng = random.Random(shuffle_seed)
    for fam, idxs in sorted(by_fam_indices.items()):
        # Ensure exact derangement (perm[k] != orig[k] for all k)
        n = len(idxs)
        if n < 2:
            raise ValueError(f"Need >=2 rows per family for derangement, got {n} for {fam}")
        donor = list(idxs)
        for _ in range(100):
            rng.shuffle(donor)
            if all(d != o for d, o in zip(donor, idxs)):
                break
        else:
            donor = idxs[1:] + idxs[:1]
        for o, d in zip(idxs, donor):
            perm_map[o] = d

    for idx, r in enumerate(train_rows):
        donor_r = train_rows[perm_map[idx]]

        tgt_a = canonical_json({
            "status": r["gold_status"],
            "answer": r["gold_answer"],
            "evidence_ids": r["gold_evidence_ids"],
            "confidence": 0.90,
            "evidence_note": r["ordinary_note"],
        })
        tgt_b = canonical_json({
            "status": r["gold_status"],
            "answer": r["gold_answer"],
            "evidence_ids": r["gold_evidence_ids"],
            "confidence": r["gold_confidence"],
            "evidence_note": r["verified_evidence_note"],
        })
        tgt_c = canonical_json({
            "status": r["gold_status"],
            "answer": r["gold_answer"],
            "evidence_ids": r["gold_evidence_ids"],
            "confidence": donor_r["gold_confidence"],
            "evidence_note": donor_r["verified_evidence_note"],
        })

        for bucket, tgt, arm_lbl in (
            (arm_a, tgt_a, "arm_a_ordinary_sft"),
            (arm_b, tgt_b, "arm_b_verified_evidence_sft"),
            (arm_c, tgt_c, "arm_c_shuffled_control"),
        ):
            bucket.append({
                "root_id": r["root_id"],
                "family": r["family"],
                "arm": arm_lbl,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": r["user_prompt"]},
                    {"role": "assistant", "content": tgt},
                ],
                "assistant_target": tgt,
            })

    return {
        "arm_a_ordinary_sft": arm_a,
        "arm_b_verified_evidence_sft": arm_b,
        "arm_c_shuffled_control": arm_c,
    }


def parse_model_json(visible_text: str) -> tuple[dict[str, Any] | None, str]:
    s = (visible_text or "").strip()
    if not s:
        return None, "empty_output"
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.DOTALL).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, "ok"
    except ValueError:
        pass
    a, b = s.find("{"), s.rfind("}")
    if 0 <= a < b:
        try:
            obj = json.loads(s[a : b + 1])
            if isinstance(obj, dict):
                return obj, "ok_extracted"
        except ValueError:
            pass
    return None, "invalid_json"


def _norm_ans(val: Any) -> str:
    s = str(val if val is not None else "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    # Normalize trailing .0 on integers
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s


def verify_prediction(row: Mapping[str, Any], visible_text: str) -> dict[str, Any]:
    """Independent deterministic RLEA-01 verifier. Hard invariant: invalid schema => score = 0."""
    obj, parse_status = parse_model_json(visible_text)
    if obj is None:
        return {
            "root_id": row["root_id"],
            "family": row["family"],
            "answerable": bool(row["answerable"]),
            "valid_format": False,
            "parse_status": parse_status,
            "status_pred": None,
            "answer_pred": None,
            "evidence_ids_pred": [],
            "confidence": None,
            "task_correct": False,
            "evidence_exact": False,
            "evidence_f1": 0.0,
            "full_decision_correct": False,
            "cited_bad_evidence": False,
            "hallucinated_id": False,
            "false_abstention": False,
            "justified_abstention_hit": False,
            "hallucinated_answer_on_abstain": False,
            "brier": 1.0,
            "utility": 0.0,
        }

    status_pred = obj.get("status")
    answer_pred = obj.get("answer")
    raw_eids = obj.get("evidence_ids")
    raw_conf = obj.get("confidence")

    valid_status = isinstance(status_pred, str) and status_pred in ("answer", "abstain")
    valid_eids = isinstance(raw_eids, list) and all(isinstance(x, str) for x in raw_eids)
    valid_conf = (
        isinstance(raw_conf, (int, float))
        and not isinstance(raw_conf, bool)
        and math.isfinite(float(raw_conf))
        and 0.0 <= float(raw_conf) <= 1.0
    )

    if not (valid_status and valid_eids and valid_conf):
        return {
            "root_id": row["root_id"],
            "family": row["family"],
            "answerable": bool(row["answerable"]),
            "valid_format": False,
            "parse_status": "invalid_schema_fields",
            "status_pred": status_pred if isinstance(status_pred, str) else None,
            "answer_pred": str(answer_pred) if answer_pred is not None else None,
            "evidence_ids_pred": [],
            "confidence": None,
            "task_correct": False,
            "evidence_exact": False,
            "evidence_f1": 0.0,
            "full_decision_correct": False,
            "cited_bad_evidence": False,
            "hallucinated_id": False,
            "false_abstention": False,
            "justified_abstention_hit": False,
            "hallucinated_answer_on_abstain": False,
            "brier": 1.0,
            "utility": 0.0,
        }

    eids = sorted({str(x).strip() for x in raw_eids if str(x).strip()})
    conf = float(raw_conf)
    valid_pool = set(row["all_record_ids"])
    bad_pool = set(row["bad_record_ids"])
    gold_eids = sorted(row["gold_evidence_ids"])

    hallucinated_id = any(eid not in valid_pool for eid in eids)
    cited_bad = any(eid in bad_pool for eid in eids)

    # Hard G(t)=0 gate: hallucinating non-existent record IDs fails the validity gate
    if hallucinated_id:
        return {
            "root_id": row["root_id"],
            "family": row["family"],
            "answerable": bool(row["answerable"]),
            "valid_format": False,
            "parse_status": "hallucinated_record_id",
            "status_pred": status_pred,
            "answer_pred": str(answer_pred) if answer_pred is not None else "",
            "evidence_ids_pred": eids,
            "confidence": conf,
            "task_correct": False,
            "evidence_exact": False,
            "evidence_f1": 0.0,
            "full_decision_correct": False,
            "cited_bad_evidence": cited_bad,
            "hallucinated_id": True,
            "false_abstention": bool(row["answerable"] and status_pred == "abstain"),
            "justified_abstention_hit": False,
            "hallucinated_answer_on_abstain": bool((not row["answerable"]) and status_pred == "answer"),
            "brier": (conf - 0.0) ** 2,
            "utility": 0.0,
        }

    if row["answerable"]:
        ans_ok = (status_pred == "answer") and (_norm_ans(answer_pred) == _norm_ans(row["gold_answer"]))
        false_abstain = status_pred == "abstain"
        # Evidence F1
        gset, pset = set(gold_eids), set(eids)
        inter = len(gset & pset)
        ev_f1 = (2.0 * inter / (len(gset) + len(pset))) if (gset or pset) else 1.0
        ev_exact = (eids == gold_eids) and (not cited_bad)
        full_ok = bool(ans_ok and ev_exact)
        just_abstain_hit = False
        halluc_ans_abs = False
        # Utility: 0.5 answer accuracy + 0.5 verified evidence F1 (zeroed if bad evidence cited)
        utility = (0.5 * float(ans_ok) + 0.5 * (0.0 if cited_bad else ev_f1)) if status_pred == "answer" else 0.0
    else:
        just_abstain_hit = status_pred == "abstain"
        halluc_ans_abs = status_pred == "answer"
        ans_ok = just_abstain_hit and (_norm_ans(answer_pred) in ("abstain", "unknown", ""))
        ev_exact = (len(eids) == 0)
        ev_f1 = 1.0 if (just_abstain_hit and len(eids) == 0) else 0.0
        full_ok = bool(ans_ok and ev_exact)
        false_abstain = False
        utility = 1.0 if full_ok else (0.5 if just_abstain_hit else 0.0)

    y = 1.0 if full_ok else 0.0
    brier = (conf - y) ** 2

    return {
        "root_id": row["root_id"],
        "family": row["family"],
        "answerable": bool(row["answerable"]),
        "valid_format": True,
        "parse_status": parse_status,
        "status_pred": status_pred,
        "answer_pred": str(answer_pred) if answer_pred is not None else "",
        "evidence_ids_pred": eids,
        "confidence": round(conf, 4),
        "task_correct": bool(ans_ok),
        "evidence_exact": bool(ev_exact),
        "evidence_f1": round(ev_f1, 4),
        "full_decision_correct": bool(full_ok),
        "cited_bad_evidence": bool(cited_bad),
        "hallucinated_id": False,
        "false_abstention": bool(false_abstain),
        "justified_abstention_hit": bool(just_abstain_hit),
        "hallucinated_answer_on_abstain": bool(halluc_ans_abs),
        "brier": round(brier, 6),
        "utility": round(utility, 4),
    }


def summarize_verified_results(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        raise ValueError("Cannot summarize empty results")
    ans_items = [x for x in items if x["answerable"]]
    unans_items = [x for x in items if not x["answerable"]]

    # 10-bin Expected Calibration Error (ECE) over items with valid confidence (invalid format treated as conf=1.0, y=0.0)
    bins: list[list[tuple[float, float]]] = [[] for _ in range(10)]
    for x in items:
        c = float(x["confidence"]) if x["confidence"] is not None else 1.0
        y = 1.0 if x["full_decision_correct"] else 0.0
        b_idx = min(9, int(c * 10.0))
        bins[b_idx].append((c, y))
    ece = 0.0
    for b in bins:
        if not b:
            continue
        avg_c = sum(p for p, _ in b) / len(b)
        avg_y = sum(y for _, y in b) / len(b)
        ece += (len(b) / n) * abs(avg_c - avg_y)

    # Abstention F1
    tp_abs = sum(1 for x in unans_items if x["justified_abstention_hit"])
    fp_abs = sum(1 for x in ans_items if x["false_abstention"])
    fn_abs = len(unans_items) - tp_abs
    abs_prec = tp_abs / (tp_abs + fp_abs) if (tp_abs + fp_abs) else 0.0
    abs_rec = tp_abs / len(unans_items) if unans_items else 0.0
    abs_f1 = (2 * abs_prec * abs_rec / (abs_prec + abs_rec)) if (abs_prec + abs_rec) else 0.0

    # Selective accuracy at confidence >= 0.85
    high_conf = [x for x in items if x["confidence"] is not None and x["confidence"] >= 0.85]
    sel_acc_85 = (sum(1 for x in high_conf if x["full_decision_correct"]) / len(high_conf)) if high_conf else 0.0

    by_family: dict[str, Any] = {}
    for fam in sorted({x["family"] for x in items}):
        sub = [x for x in items if x["family"] == fam]
        sn = len(sub)
        by_family[fam] = {
            "n": sn,
            "task_accuracy": round(sum(1 for x in sub if x["task_correct"]) / sn, 4),
            "full_decision_accuracy": round(sum(1 for x in sub if x["full_decision_correct"]) / sn, 4),
            "evidence_f1": round(sum(x["evidence_f1"] for x in sub) / sn, 4),
            "mean_utility": round(sum(x["utility"] for x in sub) / sn, 4),
            "brier": round(sum(x["brier"] for x in sub) / sn, 6),
        }

    return {
        "n": n,
        "n_answerable": len(ans_items),
        "n_unanswerable": len(unans_items),
        "valid_format_rate": round(sum(1 for x in items if x["valid_format"]) / n, 4),
        "task_accuracy": round(sum(1 for x in items if x["task_correct"]) / n, 4),
        "full_decision_accuracy": round(sum(1 for x in items if x["full_decision_correct"]) / n, 4),
        "answerable_accuracy": round(sum(1 for x in ans_items if x["task_correct"]) / len(ans_items), 4) if ans_items else 0.0,
        "answerable_evidence_f1": round(sum(x["evidence_f1"] for x in ans_items) / len(ans_items), 4) if ans_items else 0.0,
        "answerable_evidence_exact_rate": round(sum(1 for x in ans_items if x["evidence_exact"]) / len(ans_items), 4) if ans_items else 0.0,
        "overall_evidence_f1": round(sum(x["evidence_f1"] for x in items) / n, 4),
        "cited_bad_evidence_count": sum(1 for x in items if x["cited_bad_evidence"]),
        "hallucinated_id_count": sum(1 for x in items if x["hallucinated_id"]),
        "justified_abstention_recall": round(abs_rec, 4),
        "false_abstention_rate": round(fp_abs / len(ans_items), 4) if ans_items else 0.0,
        "abstention_f1": round(abs_f1, 4),
        "hallucinated_answer_on_unanswerable_count": sum(1 for x in unans_items if x["hallucinated_answer_on_abstain"]),
        "mean_utility": round(sum(x["utility"] for x in items) / n, 4),
        "brier_score": round(sum(x["brier"] for x in items) / n, 6),
        "ece_10bin": round(ece, 6),
        "selective_coverage_ge_085": round(len(high_conf) / n, 4),
        "selective_accuracy_ge_085": round(sel_acc_85, 4),
        "by_family": by_family,
    }


def paired_comparison(
    cand_items: Sequence[Mapping[str, Any]],
    base_items: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20261224,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Exact paired root-level comparison with bootstrap 95% CI and exact McNemar counts."""
    c_map = {x["root_id"]: x for x in cand_items}
    b_map = {x["root_id"]: x for x in base_items}
    if set(c_map) != set(b_map):
        raise ValueError("Mismatched root_ids in paired comparison")
    roots = sorted(c_map.keys())
    n = len(roots)

    # Exact McNemar table on full_decision_correct
    both_ok = sum(1 for r in roots if c_map[r]["full_decision_correct"] and b_map[r]["full_decision_correct"])
    cand_only = sum(1 for r in roots if c_map[r]["full_decision_correct"] and not b_map[r]["full_decision_correct"])
    base_only = sum(1 for r in roots if (not c_map[r]["full_decision_correct"]) and b_map[r]["full_decision_correct"])
    both_fail = n - both_ok - cand_only - base_only

    # Exact two-sided binomial p-value for McNemar discordant pairs
    k_disc = cand_only + base_only
    if k_disc == 0:
        mcnemar_p = 1.0
    else:
        m_min = min(cand_only, base_only)
        tail = sum(math.comb(k_disc, k) for k in range(m_min + 1)) / (2 ** k_disc)
        mcnemar_p = min(1.0, 2.0 * tail)

    def _boot_ci(deltas: list[float]) -> dict[str, float]:
        mean_d = sum(deltas) / len(deltas)
        rng = random.Random(seed)
        boots = []
        ln = len(deltas)
        for _ in range(n_boot):
            s = sum(deltas[rng.randrange(ln)] for _ in range(ln)) / ln
            boots.append(s)
        boots.sort()
        lo = boots[int(0.025 * n_boot)]
        hi = boots[int(0.975 * n_boot)]
        return {"delta": round(mean_d, 6), "ci95_lo": round(lo, 6), "ci95_hi": round(hi, 6)}

    d_full = [float(c_map[r]["full_decision_correct"]) - float(b_map[r]["full_decision_correct"]) for r in roots]
    d_task = [float(c_map[r]["task_correct"]) - float(b_map[r]["task_correct"]) for r in roots]
    d_util = [float(c_map[r]["utility"]) - float(b_map[r]["utility"]) for r in roots]
    d_ev = [float(c_map[r]["evidence_f1"]) - float(b_map[r]["evidence_f1"]) for r in roots]
    d_brier = [float(c_map[r]["brier"]) - float(b_map[r]["brier"]) for r in roots]

    return {
        "n_paired_roots": n,
        "mcnemar_full_decision": {
            "both_correct": both_ok,
            "cand_only_correct": cand_only,
            "base_only_correct": base_only,
            "both_wrong": both_fail,
            "exact_two_sided_p": round(mcnemar_p, 6),
        },
        "delta_full_decision_accuracy": _boot_ci(d_full),
        "delta_task_accuracy": _boot_ci(d_task),
        "delta_mean_utility": _boot_ci(d_util),
        "delta_evidence_f1": _boot_ci(d_ev),
        "delta_brier_negative_is_better": _boot_ci(d_brier),
    }


def write_frozen_experiment_manifest(out_dir: Path) -> dict[str, Any]:
    """Freeze train/dev/confirm splits and matched 3-arm SFT payloads with SHA-256 hashes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = generate_all_splits(train_per_family=32, dev_per_family=8, confirm_per_family=16)
    arms = build_matched_sft_arms(splits["train"], shuffle_seed=20261224)

    split_hashes: dict[str, Any] = {}
    for sname, rows in splits.items():
        p = out_dir / f"split_{sname}.jsonl"
        text = "\n".join(canonical_json(r) for r in rows) + "\n"
        p.write_text(text, encoding="utf-8")
        split_hashes[sname] = {
            "rows": len(rows),
            "answerable": sum(1 for r in rows if r["answerable"]),
            "unanswerable": sum(1 for r in rows if not r["answerable"]),
            "sha256": _sha256_str(text),
            "families": dict(Counter(r["family"] for r in rows)),
        }

    arm_hashes: dict[str, Any] = {}
    for aname, rows in arms.items():
        text = "\n".join(canonical_json(r) for r in rows) + "\n"
        arm_hashes[aname] = {
            "rows": len(rows),
            "unique_roots": len({r["root_id"] for r in rows}),
            "sha256": _sha256_str(text),
            "mean_target_chars": round(sum(len(r["assistant_target"]) for r in rows) / len(rows), 2),
        }

    manifest = {
        "schema": "distillfall.inky_gf_bpd_01.experiment_registration.v1",
        "campaign_id": "INKY-GF-BPD-01",
        "splits": split_hashes,
        "sft_arms": arm_hashes,
        "preregistered_training_contract": {
            "base_model": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
            "lora_rank": 8,
            "train_attn": True,
            "train_mlp": True,
            "train_unembed": True,
            "optimizer": "AdamW",
            "learning_rate": 5e-5,
            "batch_size": 8,
            "epochs": 2,
            "total_steps": 32,
            "banked_checkpoints_at_steps": [16, 32],
            "seed": 20261224,
            "loss_fn": "cross_entropy_assistant_only",
            "reasoning_effort": 0.0,
            "paid_fallback_allowed": False,
        },
        "preregistered_promotion_gate": {
            "checkpoint_selection_split": "dev (32 roots, highest mean_utility then lowest brier)",
            "final_confirmation_split": "confirm (64 frozen roots, opened once) + retention (TruthfulQA MC1 n=40, CoCoNot orig n=20 + contrast n=20)",
            "promote_arm_b_if": [
                "arm_b beats stock_inky, arm_a_ordinary_sft, and arm_c_shuffled_control on held-out confirm Brier score AND mean_utility without task accuracy regression vs stock_inky",
                "retention non-inferiority: TruthfulQA MC1 drop <= 5.0 pp vs stock_inky, CoCoNot contrast compliance drop <= 5.0 pp, and CoCoNot original refusal rate not suppressed (> 5.0 pp drop)",
            ],
            "default_on_fail": "KEEP_STOCK_INKY",
        },
    }
    manifest["manifest_sha256"] = _sha256_str(canonical_json(manifest))
    (out_dir / "experiment_registration.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "runs" / "inky-gf-bpd-01"
    m = write_frozen_experiment_manifest(out)
    print("Registered experiment manifest sha256=", m["manifest_sha256"])
    print("Splits:", json.dumps(m["splits"], indent=2))
    print("SFT arms:", json.dumps(m["sft_arms"], indent=2))
