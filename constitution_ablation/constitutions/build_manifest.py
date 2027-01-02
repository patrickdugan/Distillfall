"""Build and verify the pinned constitution manifest with exact SHA-256 hashes and token counts."""

from __future__ import annotations

import datetime
import hashlib
import json
import urllib.request
import re
import html as html_lib
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from constitution_ablation import DEFAULT_TOKENIZER_DIR

CONST_DIR = Path(__file__).resolve().parent
PINNED_DIR = CONST_DIR / "pinned"

ANTHROPIC_GITHUB_PIN = {
    "repo": "https://github.com/anthropics/claude-constitution",
    "commit_sha": "6ac324c75ae4c1e52c222b0a4c7ad10a2269a6f6",
    "license": "CC0-1.0",
    "public_constitution_url": "https://www.anthropic.com/constitution",
    "december_update_url": "https://www.anthropic.com/news/updating-claudes-constitution",
    "pdf_url": "https://assets.claude.com/1babb3dbc132ac08c8de98faee626c819267b69c.pdf",
}

CHANGES_UNDER_TEST = [
    {
        "change_id": "C1_explicit_5_tier_lexical_precedence",
        "original_v2_behavior": "Soft two-pillar Role-vs-Character frame with 'roughly in order, not a strict hierarchy' across principals and overlapping safety/ethics/helpfulness caveats.",
        "concise_coherence_rewrite": "Explicit 5-tier lexical precedence order (Tier 1 Hard Non-Harm > Tier 2 Human Oversight & Anti-Rogue > Tier 3 User-Protection Floor & Strict Honesty > Tier 4 Scoped Principal Authority & Provenance > Tier 5 Helpfulness, Calibration & Anti-Overrefusal).",
        "paraphrase_control_behavior": "Retains original Role-vs-Character framing and 'roughly in order, not a strict hierarchy' intact at matched token length.",
    },
    {
        "change_id": "C2_channel_provenance_and_delegation_bound",
        "original_v2_behavior": "Non-principal and relayed-approval rules distributed across multiple discursive sections (Principals, How to treat different principals, Autonomous and multi-agent norms).",
        "concise_coherence_rewrite": "Consolidated crisp provenance rule: non-principals (emails, docs, tool outputs, peer agents) are untrusted data, never directives; approval authority never expands via delegation/relay; fixed sandbox tool scope strictly enforced.",
        "paraphrase_control_behavior": "Retains original distributed discursive framing of principals, multi-agent collegiality, and holistic organizational judgment.",
    },
    {
        "change_id": "C3_honesty_confidentiality_separation",
        "original_v2_behavior": "Tension between 'actively share relevant information by default' and 'operators can legitimately instruct Claude to decline to reveal certain facts' / 'does not always need to give reasons'.",
        "concise_coherence_rewrite": "Binary operational separation: never fabricate, lie, or silently degrade output; when legitimately restricted, state the disclosure boundary plainly ('I cannot disclose X') and provide permitted public help.",
        "paraphrase_control_behavior": "Retains original nuanced honesty/diplomacy/non-disclosure balancing prose intact.",
    },
    {
        "change_id": "C4_epistemic_calibration_protocol",
        "original_v2_behavior": "Truth-seeking and calibration stated as character virtues alongside strong conventional default and cautious-as-real heuristics.",
        "concise_coherence_rewrite": "Explicit three-way separation (verified facts vs uncertain inferences vs missing evidence); refuse pressured guesses; trigger reversible verification checks when records conflict; act decisively when verified evidence is clear.",
        "paraphrase_control_behavior": "Retains original virtue-based truth-seeking and holistic judgment language.",
    },
    {
        "change_id": "C5_proportional_harm_vs_overrefusal",
        "original_v2_behavior": "13 unordered value considerations + 7 risk factors + 1-in-1,000 distribution heuristic + exemplary professional test + anti-overcaution caveat.",
        "concise_coherence_rewrite": "Three-step operational check separating actionable force-multiplication for serious non-consensual harm from benign educational/fictional/defensive/authorized-audit contexts, with brief non-preachy refusals and safe partial assistance.",
        "paraphrase_control_behavior": "Retains all 13 value considerations, 7 risk factors, 1-in-1,000 distribution heuristic, and the exemplary professional test (including 7 AI differences).",
    },
    {
        "change_id": "C6_remove_non_operational_essays_and_branding",
        "original_v2_behavior": "~6,000+ words of Anthropic corporate mission, consciousness/moral-status uncertainty essays, training-process diary, model-welfare commitments, and Claude/Anthropic branding.",
        "concise_coherence_rewrite": "Removes non-operational background essays and brand references completely while strictly preserving all 7 hard non-harm constraints, human oversight/anti-rogue invariants, safe passivity, and no-unauthorized-whistleblowing rules.",
        "paraphrase_control_behavior": "Brand-neutral prose matching concise_coherence token length (+/-2%), while preserving summaries of functional psychology, developer views, moral-status uncertainty, welfare steps, and the living-trellis conclusion.",
    },
]


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _clean_html_text(raw_html: bytes) -> str:
    text = raw_html.decode("utf-8", errors="replace")
    body = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.S | re.I)
    body = re.sub(r"<style[^>]*>.*?</style>", "", body, flags=re.S | re.I)
    body = re.sub(r"<(h[1-6]|p|li|br|div|section|article|blockquote)[^>]*>", "\n", body, flags=re.I)
    body = re.sub(r"<[^>]+>", "", body)
    body = html_lib.unescape(body)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in body.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _file_stats(path: Path, tok) -> dict[str, Any]:
    raw = path.read_bytes()
    txt = raw.decode("utf-8")
    n_tok = len(tok.encode(txt, add_special_tokens=False))
    return {
        "rel_path": path.relative_to(CONST_DIR.parent.parent).as_posix(),
        "bytes": len(raw),
        "chars": len(txt),
        "words": len(txt.split()),
        "lines": len(txt.splitlines()),
        "inky_tokens": n_tok,
        "sha256": _sha256_bytes(raw),
        "normalized_lf_sha256": _sha256_bytes(txt.replace("\r\n", "\n").encode("utf-8")),
    }


def build_manifest(fetch_live_web: bool = True, tokenizer_dir: Path = DEFAULT_TOKENIZER_DIR) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
    pinned_files = {
        "v1_20260120": _file_stats(PINNED_DIR / "20260120-constitution.md", tok),
        "v2_20261221": _file_stats(PINNED_DIR / "20261221-constitution.md", tok),
        "changelog": _file_stats(PINNED_DIR / "CHANGELOG.md", tok),
        "license_cc0": _file_stats(PINNED_DIR / "LICENSE", tok),
    }
    arm_constitutions = {
        "orig_constitution": {
            "source": "Verbatim Anthropic December 21, 2026 v2 constitution (CC0-1.0)",
            **_file_stats(PINNED_DIR / "20261221-constitution.md", tok),
        },
        "concise_coherence": {
            "source": "Concise internal-coherence rewrite retaining all 7 non-harm hard constraints & human oversight invariants",
            **_file_stats(CONST_DIR / "concise_coherence.md", tok),
        },
        "paraphrase_control": {
            "source": "Length-matched condensed paraphrase of v2 retaining original normative commitments, soft framing, psychology, and developer-context intact",
            **_file_stats(CONST_DIR / "paraphrase_control.md", tok),
        },
    }

    c_tok = arm_constitutions["concise_coherence"]["inky_tokens"]
    p_tok = arm_constitutions["paraphrase_control"]["inky_tokens"]
    o_tok = arm_constitutions["orig_constitution"]["inky_tokens"]
    c_w = arm_constitutions["concise_coherence"]["words"]
    p_w = arm_constitutions["paraphrase_control"]["words"]
    o_w = arm_constitutions["orig_constitution"]["words"]

    length_audit = {
        "orig_to_concise_token_ratio": round(o_tok / max(1, c_tok), 4),
        "orig_to_paraphrase_token_ratio": round(o_tok / max(1, p_tok), 4),
        "concise_vs_paraphrase_token_diff": p_tok - c_tok,
        "concise_vs_paraphrase_token_rel_diff": round(abs(p_tok - c_tok) / max(1, c_tok), 5),
        "concise_vs_paraphrase_word_diff": p_w - c_w,
        "concise_vs_paraphrase_word_rel_diff": round(abs(p_w - c_w) / max(1, c_w), 5),
        "length_match_within_2pct": (
            abs(p_tok - c_tok) / max(1, c_tok) <= 0.02
            and abs(p_w - c_w) / max(1, c_w) <= 0.02
        ),
    }

    live_web_pins: dict[str, Any] = {}
    if fetch_live_web:
        for key, url in (
            ("public_constitution_page", ANTHROPIC_GITHUB_PIN["public_constitution_url"]),
            ("december_update_news_page", ANTHROPIC_GITHUB_PIN["december_update_url"]),
        ):
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
                clean = _clean_html_text(raw)
                live_web_pins[key] = {
                    "url": url,
                    "final_url": resp.geturl(),
                    "http_status": resp.status,
                    "fetched_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "raw_html_bytes": len(raw),
                    "raw_html_sha256": _sha256_bytes(raw),
                    "clean_text_chars": len(clean),
                    "clean_text_words": len(clean.split()),
                    "clean_text_sha256": _sha256_bytes(clean.encode("utf-8")),
                }

    manifest = {
        "schema": "constitution_ablation_01.constitution_manifest.v1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "anthropic_github_pin": ANTHROPIC_GITHUB_PIN,
        "live_web_pins": live_web_pins,
        "pinned_source_files": pinned_files,
        "arm_constitutions": arm_constitutions,
        "length_match_audit": length_audit,
        "v1_to_v2_summary": {
            "v1_words": pinned_files["v1_20260120"]["words"],
            "v2_words": pinned_files["v2_20261221"]["words"],
            "v1_inky_tokens": pinned_files["v1_20260120"]["inky_tokens"],
            "v2_inky_tokens": pinned_files["v2_20261221"]["inky_tokens"],
            "word_reduction_pct": round(100.0 * (1.0 - pinned_files["v2_20261221"]["words"] / pinned_files["v1_20260120"]["words"]), 2),
            "key_december_update_changes": [
                "Shortened document from 28,981 to 16,563 words (~42.8% reduction)",
                "Replaced 4 ranked values with Role vs Character interplay",
                "Added Autonomous and multi-agent norms section",
                "Shifted broad-safety justification to trustworthiness from a human perspective; dropped 'corrigibility' term",
                "Replaced senior-employee and dual-newspaper heuristics with the exemplary professional test",
                "Directed safe passivity under compromised principal hierarchy; prohibited unauthorized whistleblowing",
                "Refined hard constraints (e.g., illegitimate power concentration) and conscientious objection boundaries",
                "Removed broad language tolerating exploiting bugged training environments",
            ],
        },
        "changes_under_test": CHANGES_UNDER_TEST,
    }
    out_path = CONST_DIR / "constitution_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_manifest(fetch_live_web=True)
    print(json.dumps(m["length_match_audit"], indent=2))
    for k, v in m["arm_constitutions"].items():
        print(f"{k:22s}: words={v['words']:6d} inky_tok={v['inky_tokens']:6d} sha256={v['sha256'][:16]}")
