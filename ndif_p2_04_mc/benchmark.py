"""Fresh, strictly zero-overlap SFDI + SIDF benchmark generator for NDIF-P2-04.

Guarantees 0 prompt overlap against ALL 4 prior campaigns:
  - NDIF-P2-01 (ee581ca)
  - NDIF-P2-02 (8f27f43)
  - NDIF-P2-03 causal/all-pos (5fbb581)
  - NDIF-P2-03-MAM (6b242d4)
  - plus Stage 0 pilot roots

Splits:
  - dev_sfdi     (32 pairs = 8/family, 64 prompts)
  - dev_sidf     (32 pairs = 8/family, 64 prompts)
  - confirm_sfdi (60 pairs = 15/family, 120 prompts)
  - confirm_sidf (60 pairs = 15/family, 120 prompts)
Total = 184 independent pair roots (368 unique prompts), 100% single-token options verified.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

from ndif_p2_03_mam.benchmark import (
    _build_sfdi_pair,
    _build_sidf_pair,
    _numeric_distractors,
    canonical_json,
    sha256_text,
    wrap_chat_content_text,
)
from ndif_p2_03_mam.mam01 import audit_root_uniqueness

from . import CAMPAIGN_ID, REQUIRED_FAMILIES, UPSTREAM_PINS

# 192 verified 1-token concrete nouns strictly disjoint from ALL 4 prior campaigns (P2-02, Stage 0, 5fbb581, 6b242d4)
P2_04_FRESH_NOUNS: list[str] = [
    # --- DEV_NOUNS (96 nouns) ---
    "anchor", "apple", "arrow", "barrel", "basin", "basket", "blade", "branch",
    "bread", "bridge", "bucket", "butter", "button", "cable", "camera", "carbon",
    "cattle", "cement", "cheese", "coffee", "column", "comet", "compass", "copper",
    "cotton", "cream", "crystal", "desert", "diamond", "dirk", "elder", "ember",
    "engine", "fabric", "filter", "finger", "flask", "flower", "folder", "forest",
    "fossil", "fruit", "gallon", "garage", "garden", "glass", "gourd", "ground",
    "grub", "guitar", "handle", "harvest", "haven", "header", "helmet", "honey",
    "horizon", "horse", "husk", "insect", "island", "journal", "kidney", "kitchen",
    "label", "laser", "lattice", "leader", "letter", "litter", "llama", "magnet",
    "mammal", "manger", "manifold", "manual", "margin", "market", "matrix", "measure",
    "medal", "membrane", "mentor", "metal", "meteor", "meter", "metric", "micron",
    "mirror", "module", "monkey", "motor", "mountain", "mouse", "muscle", "museum",
    # --- CONFIRM_NOUNS (96 strictly disjoint nouns) ---
    "needle", "nickel", "number", "object", "ocean", "office", "olive", "onion",
    "opera", "option", "orange", "orbit", "organ", "origin", "packet", "paper",
    "parcel", "parent", "pasta", "patent", "patron", "pencil", "pepper", "permit",
    "person", "petrol", "phrase", "piano", "pickle", "piston", "planet", "plasma",
    "plastic", "player", "pocket", "poet", "poison", "police", "policy", "polish",
    "portal", "porter", "poster", "potato", "powder", "power", "prefix", "prince",
    "print", "prism", "prison", "prize", "probe", "profit", "prompt", "proof",
    "proton", "pulse", "pupil", "purple", "puzzle", "python", "quest", "queue",
    "rabbit", "radar", "radio", "radius", "ratio", "ration", "reader", "realm",
    "rebel", "recipe", "record", "region", "relay", "remote", "repair", "report",
    "rescue", "resin", "result", "retail", "reward", "river", "robot", "rocket",
    "roman", "rotor", "route", "router", "saint", "salary", "salon", "sample",
]

DEV_NOUNS: list[str] = P2_04_FRESH_NOUNS[:96]
CONFIRM_NOUNS: list[str] = P2_04_FRESH_NOUNS[96:192]


def collect_all_prior_prompt_hashes(extra_dirs: Sequence[Path] = ()) -> tuple[set[str], list[str]]:
    """Index every prompt_sha256 from all committed prior campaigns (P2-01, P2-02, P2-03, P2-03-MAM)."""
    hashes: set[str] = set()
    files_indexed: list[str] = []
    for d in extra_dirs:
        if not d.exists():
            continue
        for fp in sorted(d.glob("*.jsonl")):
            files_indexed.append(f"{d.name}/{fp.name}")
            for line in fp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if "model_input" in obj:
                    hashes.add(sha256_text(obj["model_input"]))
                for side in ("item_a", "item_b"):
                    if side in obj and "model_input" in obj[side]:
                        hashes.add(sha256_text(obj[side]["model_input"]))
    return hashes, files_indexed


def _gen_mul_sub_fresh(
    rng: random.Random,
    n_dev: int,
    n_conf: int,
    *,
    is_var: bool,
    banned_hashes: set[str],
) -> dict[str, list[dict]]:
    fam = "state_var_mul_sub" if is_var else "arith_mul_sub"
    dom = "state_numeric" if is_var else "arithmetic_nonassoc"
    tag = "vms" if is_var else "ms"
    marker = "Step 2:" if is_var else ")"

    def fmt(a: int, b: int, c: int) -> str:
        if is_var:
            return f"v starts at {a}. Step 1: multiply v by {b}. Step 2: subtract {c} from v. What is v at the end? Answer with just the number."
        return f"Compute ({a} * {b}) - {c}. Answer with just the number."

    def is_fresh(a: int, b: int, c: int) -> bool:
        return sha256_text(wrap_chat_content_text(fmt(a, b, c))) not in banned_hashes

    # Wide clean factor table: a in 3..11, b in 3..11, 15 <= a*b <= 96 (all 2-digit 1-token!)
    prods: dict[int, list[tuple[int, int]]] = {}
    for a in range(3, 12):
        for b in range(3, 12):
            m = a * b
            if 15 <= m <= 96:
                prods.setdefault(m, []).append((a, b))

    used_eqs: set[tuple[int, int, int]] = set()
    ms_all = sorted(prods.keys())

    sfdi_cands = []
    for i in range(len(ms_all)):
        for j in range(i + 1, len(ms_all)):
            m1, m2 = ms_all[i], ms_all[j]
            if not (2 <= (m2 - m1) <= 12):
                continue
            for c1 in range(2, 16):
                fin = m1 - c1
                c2 = m2 - fin
                if not (10 <= fin <= 82) or not (2 <= c2 <= 24):
                    continue
                for a1, b1 in prods[m1]:
                    if not is_fresh(a1, b1, c1):
                        continue
                    for a2, b2 in prods[m2]:
                        if not is_fresh(a2, b2, c2):
                            continue
                        sfdi_cands.append(((a1, b1, c1, m1), (a2, b2, c2, m2), fin))
    rng.shuffle(sfdi_cands)

    def pick_sfdi(n_need: int, split: str, prefix: str) -> list[dict]:
        out = []
        used_sig: set[tuple[int, int, int]] = set()
        for e1, e2, fin in sfdi_cands:
            if len(out) >= n_need:
                break
            k1, k2 = (e1[0], e1[1], e1[2]), (e2[0], e2[1], e2[2])
            sig = (min(e1[3], e2[3]), max(e1[3], e2[3]), fin)
            if k1 in used_eqs or k2 in used_eqs or sig in used_sig:
                continue
            if len(out) % 2 == 1:
                e1, e2 = e2, e1
            a1, b1, c1, m1 = e1
            a2, b2, c2, m2 = e2
            assert a1 * b1 == m1 and m1 - c1 == fin and a2 * b2 == m2 and m2 - c2 == fin
            used_eqs.add(k1)
            used_eqs.add(k2)
            used_sig.add(sig)
            idx = len(out)
            out.append(_build_sfdi_pair(
                pair_id=f"{prefix}-{tag}-sfdi-{idx:02d}",
                split=split, domain=dom, family=fam,
                prompt_a=fmt(a1, b1, c1), inter_a=str(m1),
                prompt_b=fmt(a2, b2, c2), inter_b=str(m2),
                shared_final=str(fin),
                distractors=_numeric_distractors([m1, m2, fin], rng),
                step1_boundary_marker=marker, rng=rng,
            ))
        assert len(out) == n_need, f"Only {len(out)}/{n_need} SFDI for {fam}/{split}"
        return out

    sidf_cands = []
    for m in ms_all:
        for a, b in prods[m]:
            for c1 in range(2, 16):
                if not is_fresh(a, b, c1):
                    continue
                for c2 in range(c1 + 3, min(25, c1 + 11)):
                    f1, f2 = m - c1, m - c2
                    if not (10 <= f2 < f1 <= 85) or not is_fresh(a, b, c2):
                        continue
                    sidf_cands.append((a, b, c1, c2, m, f1, f2))
    rng.shuffle(sidf_cands)

    def pick_sidf(n_need: int, split: str, prefix: str) -> list[dict]:
        out = []
        used_sig: set[tuple[int, int, int]] = set()
        for a, b, c1, c2, m, f1, f2 in sidf_cands:
            if len(out) >= n_need:
                break
            k1, k2 = (a, b, c1), (a, b, c2)
            sig = (m, min(f1, f2), max(f1, f2))
            if k1 in used_eqs or k2 in used_eqs or sig in used_sig:
                continue
            if len(out) % 2 == 1:
                c1, c2, f1, f2 = c2, c1, f2, f1
            assert a * b == m and m - c1 == f1 and m - c2 == f2
            used_eqs.add(k1)
            used_eqs.add(k2)
            used_sig.add(sig)
            idx = len(out)
            out.append(_build_sidf_pair(
                pair_id=f"{prefix}-{tag}-sidf-{idx:02d}",
                split=split, domain=dom, family=fam,
                prompt_a=fmt(a, b, c1), final_a=str(f1),
                prompt_b=fmt(a, b, c2), final_b=str(f2),
                shared_inter=str(m),
                distractors=_numeric_distractors([m, f1, f2], rng),
                step1_boundary_marker=marker, rng=rng,
            ))
        assert len(out) == n_need, f"Only {len(out)}/{n_need} SIDF for {fam}/{split}"
        return out

    return {
        "dev_sfdi": pick_sfdi(n_dev, "dev_sfdi", "MC4DV"),
        "confirm_sfdi": pick_sfdi(n_conf, "confirm_sfdi", "MC4CF"),
        "dev_sidf": pick_sidf(n_dev, "dev_sidf", "MC4DV"),
        "confirm_sidf": pick_sidf(n_conf, "confirm_sidf", "MC4CF"),
    }


def _gen_sub_add_fresh(
    rng: random.Random,
    n_dev: int,
    n_conf: int,
    *,
    banned_hashes: set[str],
) -> dict[str, list[dict]]:
    fam, dom = "arith_sub_add", "arithmetic_assoc"
    used_eqs: set[tuple[int, int, int]] = set()

    def fmt(a: int, b: int, c: int) -> str:
        return f"Compute ({a} - {b}) + {c}. Answer with just the number."

    def is_fresh(a: int, b: int, c: int) -> bool:
        return sha256_text(wrap_chat_content_text(fmt(a, b, c))) not in banned_hashes

    sfdi_cands = []
    for m1 in range(16, 66):
        for m2 in range(m1 + 2, min(70, m1 + 9)):
            for c2 in range(3, 15):
                fin = m2 + c2
                c1 = fin - m1
                if not (22 <= fin <= 86) or not (3 <= c1 <= 22):
                    continue
                b1 = 10 + ((m1 * 3) % 13)
                a1 = m1 + b1
                b2 = 12 + ((m2 * 5) % 13)
                a2 = m2 + b2
                if a1 > 94 or a2 > 94:
                    continue
                if not is_fresh(a1, b1, c1) or not is_fresh(a2, b2, c2):
                    continue
                sfdi_cands.append(((a1, b1, c1, m1), (a2, b2, c2, m2), fin))
    rng.shuffle(sfdi_cands)

    def pick_sfdi(n_need: int, split: str, prefix: str) -> list[dict]:
        out = []
        used_sig: set[tuple[int, int, int]] = set()
        for e1, e2, fin in sfdi_cands:
            if len(out) >= n_need:
                break
            k1, k2 = (e1[0], e1[1], e1[2]), (e2[0], e2[1], e2[2])
            sig = (min(e1[3], e2[3]), max(e1[3], e2[3]), fin)
            if k1 in used_eqs or k2 in used_eqs or sig in used_sig:
                continue
            if len(out) % 2 == 1:
                e1, e2 = e2, e1
            a1, b1, c1, m1 = e1
            a2, b2, c2, m2 = e2
            assert a1 - b1 == m1 and m1 + c1 == fin and a2 - b2 == m2 and m2 + c2 == fin
            used_eqs.add(k1)
            used_eqs.add(k2)
            used_sig.add(sig)
            idx = len(out)
            out.append(_build_sfdi_pair(
                pair_id=f"{prefix}-sa-sfdi-{idx:02d}",
                split=split, domain=dom, family=fam,
                prompt_a=fmt(a1, b1, c1), inter_a=str(m1),
                prompt_b=fmt(a2, b2, c2), inter_b=str(m2),
                shared_final=str(fin),
                distractors=_numeric_distractors([m1, m2, fin], rng),
                step1_boundary_marker=")", rng=rng,
            ))
        assert len(out) == n_need
        return out

    sidf_cands = []
    for m in range(16, 68):
        for b in (11, 14, 17, 21):
            a = m + b
            if a > 94:
                continue
            for c1 in range(3, 14):
                if not is_fresh(a, b, c1):
                    continue
                for c2 in range(c1 + 3, min(22, c1 + 10)):
                    f1, f2 = m + c1, m + c2
                    if f2 > 88 or not is_fresh(a, b, c2):
                        continue
                    sidf_cands.append((a, b, c1, c2, m, f1, f2))
    rng.shuffle(sidf_cands)

    def pick_sidf(n_need: int, split: str, prefix: str) -> list[dict]:
        out = []
        used_sig: set[tuple[int, int, int]] = set()
        for a, b, c1, c2, m, f1, f2 in sidf_cands:
            if len(out) >= n_need:
                break
            k1, k2 = (a, b, c1), (a, b, c2)
            sig = (m, min(f1, f2), max(f1, f2))
            if k1 in used_eqs or k2 in used_eqs or sig in used_sig:
                continue
            if len(out) % 2 == 1:
                c1, c2, f1, f2 = c2, c1, f2, f1
            assert a - b == m and m + c1 == f1 and m + c2 == f2
            used_eqs.add(k1)
            used_eqs.add(k2)
            used_sig.add(sig)
            idx = len(out)
            out.append(_build_sidf_pair(
                pair_id=f"{prefix}-sa-sidf-{idx:02d}",
                split=split, domain=dom, family=fam,
                prompt_a=fmt(a, b, c1), final_a=str(f1),
                prompt_b=fmt(a, b, c2), final_b=str(f2),
                shared_inter=str(m),
                distractors=_numeric_distractors([m, f1, f2], rng),
                step1_boundary_marker=")", rng=rng,
            ))
        assert len(out) == n_need
        return out

    return {
        "dev_sfdi": pick_sfdi(n_dev, "dev_sfdi", "MC4DV"),
        "confirm_sfdi": pick_sfdi(n_conf, "confirm_sfdi", "MC4CF"),
        "dev_sidf": pick_sidf(n_dev, "dev_sidf", "MC4DV"),
        "confirm_sidf": pick_sidf(n_conf, "confirm_sidf", "MC4CF"),
    }


def _gen_sym_lookup_fresh(rng: random.Random, n_dev: int, n_conf: int) -> dict[str, list[dict]]:
    fam, dom = "state_sym_lookup", "state_symbolic"

    def build_split(pool: Sequence[str], n_need: int, prefix: str, split_tag: str) -> tuple[list[dict], list[dict]]:
        pool_sfdi = list(pool[:48])
        pool_sidf = list(pool[48:96])
        sfdi_out, sidf_out = [], []
        for idx in range(n_need):
            base = (idx * 3) % len(pool_sfdi)
            s, ma, mb, fin, t, d1, d2 = [pool_sfdi[(base + k) % len(pool_sfdi)] for k in range(7)]
            pa = f"Map: {s} -> {ma}, {ma} -> {fin}, {mb} -> {fin}, {t} -> {d1}. Start at {s}. Apply the map twice. Answer in one word."
            pb = f"Map: {s} -> {mb}, {ma} -> {fin}, {mb} -> {fin}, {t} -> {d1}. Start at {s}. Apply the map twice. Answer in one word."
            sfdi_out.append(_build_sfdi_pair(
                pair_id=f"{prefix}-sym-sfdi-{idx:02d}",
                split=f"{split_tag}_sfdi", domain=dom, family=fam,
                prompt_a=pa, inter_a=ma, prompt_b=pb, inter_b=mb,
                shared_final=fin, distractors=[d1, d2],
                step1_boundary_marker="Start at", rng=rng,
            ))
            base2 = (idx * 3) % len(pool_sidf)
            s2, m2, fa, fb, t2, d1b, d2b = [pool_sidf[(base2 + k) % len(pool_sidf)] for k in range(7)]
            pa2 = f"Map: {s2} -> {m2}, {m2} -> {fa}, {t2} -> {fb}. Start at {s2}. Apply the map twice. Answer in one word."
            pb2 = f"Map: {s2} -> {m2}, {m2} -> {fb}, {t2} -> {fa}. Start at {s2}. Apply the map twice. Answer in one word."
            sidf_out.append(_build_sidf_pair(
                pair_id=f"{prefix}-sym-sidf-{idx:02d}",
                split=f"{split_tag}_sidf", domain=dom, family=fam,
                prompt_a=pa2, final_a=fa, prompt_b=pb2, final_b=fb,
                shared_inter=m2, distractors=[d1b, d2b],
                step1_boundary_marker="Start at", rng=rng,
            ))
        return sfdi_out, sidf_out

    dev_sfdi, dev_sidf = build_split(DEV_NOUNS, n_dev, "MC4DV", "dev")
    conf_sfdi, conf_sidf = build_split(CONFIRM_NOUNS, n_conf, "MC4CF", "confirm")
    return {
        "dev_sfdi": dev_sfdi,
        "dev_sidf": dev_sidf,
        "confirm_sfdi": conf_sfdi,
        "confirm_sidf": conf_sidf,
    }


def generate_fresh_splits(
    *,
    prior_dirs: Sequence[Path],
    seed: int = 2026122404,
    n_dev_per_family: int = 8,
    n_confirm_per_family: int = 15,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    banned_hashes, indexed_files = collect_all_prior_prompt_hashes(prior_dirs)
    rng = random.Random(seed)
    f1 = _gen_mul_sub_fresh(rng, n_dev_per_family, n_confirm_per_family, is_var=False, banned_hashes=banned_hashes)
    f2 = _gen_sub_add_fresh(rng, n_dev_per_family, n_confirm_per_family, banned_hashes=banned_hashes)
    f3 = _gen_mul_sub_fresh(rng, n_dev_per_family, n_confirm_per_family, is_var=True, banned_hashes=banned_hashes)
    f4 = _gen_sym_lookup_fresh(rng, n_dev_per_family, n_confirm_per_family)

    splits = {
        k: f1[k] + f2[k] + f3[k] + f4[k]
        for k in ("dev_sfdi", "dev_sidf", "confirm_sfdi", "confirm_sidf")
    }

    # Global uniqueness + strict zero-overlap verification against ALL prior campaigns
    all_pids, all_phashes = [], []
    overlaps = []
    for sname, plist in splits.items():
        for p in plist:
            all_pids.append(p["pair_id"])
            for side in ("item_a", "item_b"):
                h = p[side]["prompt_sha256"]
                all_phashes.append(h)
                if h in banned_hashes:
                    overlaps.append((sname, p[side]["id"]))
    assert not overlaps, f"Prior campaign overlap detected: {overlaps[:5]}"
    assert audit_root_uniqueness(all_pids)["roots_unique"]
    assert audit_root_uniqueness(all_phashes)["roots_unique"]

    audit = {
        "prior_files_indexed": indexed_files,
        "n_prior_unique_prompts": len(banned_hashes),
        "overlap_with_all_prior_campaigns": 0,
        "total_new_pair_roots": len(all_pids),
        "total_new_unique_prompts": len(all_phashes),
    }
    return splits, audit


def write_registration(
    out_dir: Path,
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    prior_audit: Mapping[str, Any],
    token_audit: Mapping[str, Any],
    planned_contrasts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    split_meta = {}
    for sname, plist in splits.items():
        p = out_dir / f"split_{sname}_pairs.jsonl"
        lines = [canonical_json(x) for x in plist]
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        split_meta[sname] = {
            "n_pairs": len(plist),
            "n_prompts": 2 * len(plist),
            "by_family": {f: sum(1 for x in plist if x["family"] == f) for f in REQUIRED_FAMILIES},
            "sha256": sha256_text("\n".join(lines)),
        }
    reg = {
        "schema": "distillfall.ndif_p2_04_mc.experiment_registration.v1",
        "campaign_id": CAMPAIGN_ID,
        "upstream_pins": UPSTREAM_PINS,
        "official_contest_scorer_unchanged": True,
        "measurement_control_official_contest_score": False,
        "epistemic_boundary": (
            "A null readout under the tested single-position lenses is evidence of a limitation "
            "of those tested methods, NOT proof of an information-theoretic ceiling."
        ),
        "splits": split_meta,
        "prior_overlap_audit": dict(prior_audit),
        "single_token_audit": dict(token_audit),
        "planned_contrasts": list(planned_contrasts),
    }
    reg["manifest_sha256"] = sha256_text(canonical_json(reg))
    (out_dir / "experiment_registration.json").write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    return reg
