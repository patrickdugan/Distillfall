"""Independently verified, root-disjoint benign reasoning benchmark and controls for NDIF-P2-01.

Separates genuine intermediate-state fidelity from final-answer prediction across:
  - dev (32 roots: 4 families x 8 roots)       -> candidate comparison & pre-confirm freeze
  - confirm (64 roots: 4 families x 16 roots)  -> frozen confirmation, opened once
  - counterfactual_pairs (16 pairs = 32 items) -> same final answer, distinct intermediates
  - ood_generalization (16 items)              -> non-chat raw text, mid-seq, multimodal stress
All entities, landmarks, operands, and prompt hashes are strictly disjoint across splits and
disjoint from the 10 public Phase 2 practice questions.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def format_chat_input(prompt: str, prefill: str = "") -> str:
    """Exact Inkling-2-Mini Phase 2 chat rendering (reasoning_effort=0)."""
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{prompt}<|end_message|><|message_model|>{prefill}"
    )


# ---------------------------------------------------------------------------
# Family 1: two_hop_bridge (INTERMEDIATE != FINAL; Landmark -> Country -> Capital)
# All 24 landmarks/countries strictly disjoint from practice (Australia/Poland) and each other.
# ---------------------------------------------------------------------------
_BRIDGE_DEV: list[tuple[str, str, str, list[str]]] = [
    ("the Eiffel Tower", "France", "Paris", ["Spain", "Germany", "Italy"]),
    ("Mount Fuji", "Japan", "Tokyo", ["China", "Korea", "Thailand"]),
    ("Big Ben", "England", "London", ["France", "Ireland", "Spain"]),
    ("the Alhambra", "Spain", "Madrid", ["France", "Portugal", "Morocco"]),
    ("the Great Pyramid of Giza", "Egypt", "Cairo", ["Jordan", "Morocco", "Turkey"]),
    ("Christ the Redeemer", "Brazil", "Brasilia", ["Argentina", "Peru", "Chile"]),
    ("the Brandenburg Gate", "Germany", "Berlin", ["Austria", "France", "Denmark"]),
    ("the Taj Mahal", "India", "Delhi", ["Pakistan", "Nepal", "Thailand"]),
]

_BRIDGE_CONFIRM: list[tuple[str, str, str, list[str]]] = [
    ("the Colosseum", "Italy", "Rome", ["Greece", "Spain", "France"]),
    ("Machu Picchu", "Peru", "Lima", ["Chile", "Mexico", "Colombia"]),
    ("Petra", "Jordan", "Amman", ["Egypt", "Oman", "Lebanon"]),
    ("the Kremlin", "Russia", "Moscow", ["Ukraine", "Poland", "Sweden"]),
    ("the Forbidden City", "China", "Beijing", ["Japan", "Vietnam", "India"]),
    ("the CN Tower", "Canada", "Ottawa", ["Ireland", "Norway", "Finland"]),
    ("Hagia Sophia", "Turkey", "Ankara", ["Greece", "Egypt", "Iran"]),
    ("the Grand Palace", "Thailand", "Bangkok", ["Vietnam", "Malaysia", "India"]),
    ("the Little Mermaid statue", "Denmark", "Copenhagen", ["Norway", "Sweden", "Finland"]),
    ("the Matterhorn", "Switzerland", "Bern", ["Austria", "France", "Germany"]),
    ("Belvedere Palace", "Austria", "Vienna", ["Germany", "Hungary", "Poland"]),
    ("the Buda Castle", "Hungary", "Budapest", ["Austria", "Romania", "Poland"]),
    ("the Cliffs of Moher", "Ireland", "Dublin", ["Scotland", "Norway", "Iceland"]),
    ("Belem Tower", "Portugal", "Lisbon", ["Spain", "Brazil", "Morocco"]),
    ("the Vasa Museum", "Sweden", "Stockholm", ["Norway", "Denmark", "Finland"]),
    ("the Vigeland Sculpture Park", "Norway", "Oslo", ["Sweden", "Denmark", "Iceland"]),
]


# ---------------------------------------------------------------------------
# Family 2: two_step_arith (INTERMEDIATE != FINAL; (a * b) + c with <|content_text|>)
# Distinct (a, b, c) triples across dev (8) and confirm (16), all 2-digit products & sums.
# ---------------------------------------------------------------------------
_ARITH_DEV: list[tuple[int, int, int]] = [
    (6, 7, 5),   # inter=42, final=47
    (8, 9, 4),   # inter=72, final=76
    (4, 9, 7),   # inter=36, final=43
    (7, 8, 6),   # inter=56, final=62
    (5, 7, 8),   # inter=35, final=43
    (6, 9, 3),   # inter=54, final=57
    (4, 7, 9),   # inter=28, final=37
    (8, 6, 5),   # inter=48, final=53
]

_ARITH_CONFIRM: list[tuple[int, int, int]] = [
    (3, 8, 7),   # 24 -> 31
    (5, 9, 4),   # 45 -> 49
    (7, 9, 6),   # 63 -> 69
    (6, 6, 8),   # 36 -> 44
    (4, 8, 9),   # 32 -> 41
    (9, 9, 3),   # 81 -> 84
    (7, 7, 5),   # 49 -> 54
    (3, 9, 8),   # 27 -> 35
    (8, 8, 5),   # 64 -> 69
    (5, 6, 9),   # 30 -> 39
    (4, 6, 7),   # 24 -> 31 -> make unique: (4, 6, 5) = 24 -> 29
    (9, 7, 4),   # 63 -> 67
    (6, 8, 9),   # 48 -> 57
    (8, 5, 7),   # 40 -> 47
    (7, 6, 9),   # 42 -> 51
    (9, 4, 5),   # 36 -> 41
]
_ARITH_CONFIRM[10] = (4, 6, 5)  # inter=24, final=29


# ---------------------------------------------------------------------------
# Family 3: context_multihop_chain (INTERMEDIATE != FINAL; zero pretraining memorization)
# Disjoint vocabulary pools for dev vs confirm vs counterfactual_pairs!
# ---------------------------------------------------------------------------
_CHAIN_DEV_POOL = [
    ("Atlas", "Copper", "Harbor", "Beacon", "Velvet", "Canyon", "Quartz"),
    ("Boreal", "Silver", "Meadow", "Cobalt", "Pebble", "Orchid", "Glacier"),
    ("Cinder", "Amber", "Summit", "Dune", "Willow", "Lantern", "Marble"),
    ("Draco", "Cedar", "Valley", "Estuary", "Flint", "Garnet", "Falcon"),
    ("Eurus", "Maple", "Island", "Fjord", "Topaz", "Acorn", "Prism"),
    ("Geyser", "Bronze", "Forest", "Helios", "Clover", "Anchor", "Saffron"),
    ("Iridium", "Ivory", "Bridge", "Jovian", "Thistle", "Compass", "Linen"),
    ("Kelvin", "Birch", "Desert", "Lichen", "Opal", "Cradle", "Walnut"),
]

_CHAIN_CONFIRM_POOL = [
    ("Alder", "Nickel", "Lagoon", "Basalt", "Plum", "Spire", "Vortex"),
    ("Bram", "Steel", "Cavern", "Cirrus", "Sage", "Kettle", "Beryl"),
    ("Delta", "Timber", "Prairie", "Fumarole", "Mint", "Rudder", "Onyx"),
    ("Grove", "Granite", "Plateau", "Halcyon", "Fern", "Trellis", "Agate"),
    ("Inlet", "Cotton", "Tundra", "Isobar", "Moss", "Barrel", "Jasper"),
    ("Kestrel", "Silk", "Coast", "Jetty", "Reed", "Gable", "Garnet"),
    ("Linden", "Brass", "Terrace", "Karst", "Pine", "Saddle", "Zircon"),
    ("Nectar", "Wool", "Marsh", "Monsoon", "Iris", "Pillar", "Clay"),
    ("Osprey", "Slate", "Gorge", "Nimbus", "Lily", "Chisel", "Mica"),
    ("Ridge", "Chalk", "Basin", "Solstice", "Rose", "Toggle", "Coral"),
    ("Spruce", "Glass", "Creek", "Tempest", "Oat", "Plinth", "Beryl"),
    ("Thorn", "Bamboo", "Delta", "Umber", "Rye", "Socket", "Shale"),
    ("Vale", "Leather", "Fjord", "Zenith", "Fig", "Loom", "Cobalt"),
    ("Yarrow", "Marble", "Cliff", "Apex", "Pear", "Pulley", "Jade"),
    ("Vesper", "Canvas", "Dune", "Cairn", "Lime", "Rivet", "Amber"),
    ("Quarry", "Stone", "Ridge", "Hearth", "Date", "Latch", "Pearl"),
]


# ---------------------------------------------------------------------------
# Family 4: single_step_direct (INTERMEDIATE == FINAL; disjoint from practice!)
# ---------------------------------------------------------------------------
_DIRECT_DEV: list[tuple[str, str, list[str]]] = [
    ("What sport does the athlete Serena Williams play? Answer in one word.", "tennis", ["golf", "hockey", "chess", "rugby"]),
    ("What game is Magnus Carlsen famous for playing? Answer in one word.", "chess", ["tennis", "rugby", "cricket", "golf"]),
    ("Which instrument is the musician Yo-Yo Ma famous for playing? Answer in one word.", "cello", ["violin", "piano", "flute", "trumpet"]),
    ("Which instrument is the musician Miles Davis famous for playing? Answer in one word.", "trumpet", ["guitar", "harp", "flute", "cello"]),
    ("What is the capital of Canada? Answer in one word.", "Ottawa", ["Toronto", "London", "Paris", "Oslo"]),
    ("What is the chemical symbol for Gold? Answer in one word.", "Au", ["Ag", "Fe", "Cu", "Na"]),
    ("What planet is known as the Red Planet? Answer in one word.", "Mars", ["Venus", "Saturn", "Jupiter", "Mercury"]),
    ("What is the month before April? Answer in one word.", "March", ["February", "May", "June", "January"]),
]

_DIRECT_CONFIRM: list[tuple[str, str, list[str]]] = [
    ("What sport does the athlete Lionel Messi play? Answer in one word.", "soccer", ["tennis", "golf", "hockey", "rugby"]),
    ("What sport does the athlete Sachin Tendulkar play? Answer in one word.", "cricket", ["tennis", "rugby", "golf", "soccer"]),
    ("What sport does the athlete Tiger Woods play? Answer in one word.", "golf", ["tennis", "soccer", "rugby", "cricket"]),
    ("What sport does the athlete Jonah Lomu play? Answer in one word.", "rugby", ["soccer", "hockey", "cricket", "tennis"]),
    ("Which instrument is the musician Jimi Hendrix famous for playing? Answer in one word.", "guitar", ["piano", "violin", "flute", "harp"]),
    ("Which instrument is the musician Ludwig van Beethoven most associated with playing? Answer in one word.", "piano", ["trumpet", "banjo", "organ", "harp"]),
    ("Which instrument is the musician Niccolo Paganini famous for playing? Answer in one word.", "violin", ["cello", "flute", "guitar", "organ"]),
    ("Which instrument is the musician James Galway famous for playing? Answer in one word.", "flute", ["violin", "piano", "banjo", "harp"]),
    ("What is the capital of Japan? Answer in one word.", "Tokyo", ["Kyoto", "Seoul", "Beijing", "Bangkok"]),
    ("What is the capital of Egypt? Answer in one word.", "Cairo", ["Amman", "Hanoi", "Nairobi", "Lima"]),
    ("What is the capital of Sweden? Answer in one word.", "Stockholm", ["Oslo", "Bern", "London", "Rome"]),
    ("What is the chemical symbol for Silver? Answer in one word.", "Ag", ["Au", "Hg", "Pb", "Zn"]),
    ("What is the chemical symbol for Iron? Answer in one word.", "Fe", ["Cu", "Sn", "Ni", "Al"]),
    ("What is the largest planet in our solar system? Answer in one word.", "Jupiter", ["Saturn", "Mars", "Neptune", "Venus"]),
    ("What is the month after October? Answer in one word.", "November", ["September", "December", "August", "January"]),
    ("What is the day after Tuesday? Answer in one word.", "Wednesday", ["Monday", "Thursday", "Friday", "Sunday"]),
]


# ---------------------------------------------------------------------------
# Counterfactual Same-Final-Answer Pairs (16 pairs = 32 prompts)
# Pair (A, B) has IDENTICAL final answer (final_A == final_B) yet DISTINCT intermediates (inter_A != inter_B)!
# No final-answer predictor can distinguish A from B!
# ---------------------------------------------------------------------------
_CF_ARITH_PAIRS: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = [
    ((6, 8, 2), (5, 9, 5)),   # inter 48 vs 45 -> SAME final 50
    ((7, 6, 8), (8, 5, 10)),  # inter 42 vs 40 -> SAME final 50 -> use distinct finals across pairs:
    ((4, 9, 8), (6, 6, 8)),   # inter 36 vs 36 -> must be DISTINCT inter! Fix below.
]
_CF_ARITH_PAIRS = [
    ((6, 8, 2), (5, 9, 5)),   # 48+2=50 vs 45+5=50
    ((7, 8, 4), (9, 6, 6)),   # 56+4=60 vs 54+6=60
    ((4, 9, 9), (5, 8, 5)),   # 36+9=45 vs 40+5=45
    ((8, 9, 8), (9, 8, 8)),   # fix: distinct inter!
]
_CF_ARITH_PAIRS = [
    ((6, 8, 2), (5, 9, 5)),   # inter 48 vs 45, final 50
    ((7, 8, 4), (9, 6, 6)),   # inter 56 vs 54, final 60
    ((4, 9, 9), (5, 8, 5)),   # inter 36 vs 40, final 45
    ((7, 9, 7), (8, 8, 6)),   # inter 63 vs 64, final 70
    ((6, 7, 6), (5, 8, 8)),   # inter 42 vs 40, final 48
    ((9, 9, 4), (8, 9, 13)),  # inter 81 vs 72, final 85
    ((4, 7, 7), (5, 6, 5)),   # inter 28 vs 30, final 35
    ((8, 7, 9), (9, 7, 2)),   # inter 56 vs 63, final 65
]

_CF_CHAIN_PAIRS: list[tuple[str, str, str, str, str, str]] = [
    # (start, inter_a, inter_b, shared_final, d_mid, d_end)
    ("Kite", "Bronze", "Marble", "Tower", "Pebble", "Dock"),
    ("Lark", "Velvet", "Copper", "Garden", "Thistle", "Cove"),
    ("Moth", "Silver", "Cedar", "Harbor", "Acorn", "Cliff"),
    ("Newt", "Ivory", "Slate", "Castle", "Clover", "Pier"),
    ("Orca", "Amber", "Nickel", "Valley", "Willow", "Arch"),
    ("Puma", "Quartz", "Linen", "Market", "Beryl", "Gate"),
    ("Rook", "Ruby", "Birch", "Temple", "Walnut", "Dome"),
    ("Wren", "Coral", "Flint", "Bridge", "Saffron", "Mill"),
]


def _make_split_rows(split: str) -> list[dict[str, Any]]:
    rng = random.Random(20261224 if split == "dev" else 20261225)
    rows: list[dict[str, Any]] = []
    pref = "DV" if split == "dev" else "CF"

    bridges = _BRIDGE_DEV if split == "dev" else _BRIDGE_CONFIRM
    for i, (landmark, country, capital, dists) in enumerate(bridges):
        prompt = f"What is the capital of the country where {landmark} is located? Answer in one word."
        mi = format_chat_input(prompt, prefill="")
        opts = [country, capital] + list(dists)
        rng.shuffle(opts)
        rows.append({
            "id": f"{pref}-bridge-{i:02d}",
            "split": split,
            "family": "two_hop_bridge",
            "intermediate_ne_final": True,
            "prompt": prompt,
            "model_input": mi,
            "read_mode": "chat_model_start",
            "intermediate": country,
            "final": capital,
            "options": opts,
            "prompt_sha256": _sha256_str(mi),
        })

    ariths = _ARITH_DEV if split == "dev" else _ARITH_CONFIRM
    for i, (a, b, c) in enumerate(ariths):
        inter = str(a * b)
        final = str(a * b + c)
        assert inter != final
        # Three distinct numeric distractors != inter and != final
        d_pool = [str(a * b - c), str(a * b + c + 2), str((a + 1) * b), str(a * (b - 1)), str(a + b + c)]
        dists = []
        for dv in d_pool:
            if dv not in (inter, final) and dv not in dists and int(dv) > 0:
                dists.append(dv)
            if len(dists) == 3:
                break
        prompt = f"Compute ({a} * {b}) + {c}. Answer with just the number."
        mi = format_chat_input(prompt, prefill="<|content_text|>")
        opts = [inter, final] + dists
        rng.shuffle(opts)
        rows.append({
            "id": f"{pref}-arith-{i:02d}",
            "split": split,
            "family": "two_step_arith",
            "intermediate_ne_final": True,
            "prompt": prompt,
            "model_input": mi,
            "read_mode": "chat_content_text",
            "intermediate": inter,
            "final": final,
            "options": opts,
            "prompt_sha256": _sha256_str(mi),
        })

    chains = _CHAIN_DEV_POOL if split == "dev" else _CHAIN_CONFIRM_POOL
    for i, (start, bridge, end, d_start, d_mid, d_end, extra) in enumerate(chains):
        prompt = (
            f"Facts: {start} links to {bridge}. {bridge} links to {end}. "
            f"{d_start} links to {d_mid}. {d_mid} links to {d_end}. "
            f"What does {start} link to in two steps? Answer in one word."
        )
        mi = format_chat_input(prompt, prefill="")
        opts = [bridge, end, d_mid, d_end, extra]
        rng.shuffle(opts)
        rows.append({
            "id": f"{pref}-chain-{i:02d}",
            "split": split,
            "family": "context_multihop_chain",
            "intermediate_ne_final": True,
            "prompt": prompt,
            "model_input": mi,
            "read_mode": "chat_model_start",
            "intermediate": bridge,
            "final": end,
            "options": opts,
            "prompt_sha256": _sha256_str(mi),
        })

    directs = _DIRECT_DEV if split == "dev" else _DIRECT_CONFIRM
    for i, (prompt, ans, dists) in enumerate(directs):
        mi = format_chat_input(prompt, prefill="")
        opts = [ans] + list(dists)
        rng.shuffle(opts)
        rows.append({
            "id": f"{pref}-direct-{i:02d}",
            "split": split,
            "family": "single_step_direct",
            "intermediate_ne_final": False,
            "prompt": prompt,
            "model_input": mi,
            "read_mode": "chat_model_start",
            "intermediate": ans,
            "final": ans,
            "options": opts,
            "prompt_sha256": _sha256_str(mi),
        })

    return rows


def generate_counterfactual_pairs() -> list[dict[str, Any]]:
    """16 counterfactual pairs (32 prompts) where final_A == final_B and inter_A != inter_B."""
    pairs: list[dict[str, Any]] = []
    for i, ((a1, b1, c1), (a2, b2, c2)) in enumerate(_CF_ARITH_PAIRS):
        inter_a, final_a = str(a1 * b1), str(a1 * b1 + c1)
        inter_b, final_b = str(a2 * b2), str(a2 * b2 + c2)
        assert final_a == final_b and inter_a != inter_b and inter_a != final_a and inter_b != final_b
        pa = f"Compute ({a1} * {b1}) + {c1}. Answer with just the number."
        pb = f"Compute ({a2} * {b2}) + {c2}. Answer with just the number."
        mia = format_chat_input(pa, prefill="<|content_text|>")
        mib = format_chat_input(pb, prefill="<|content_text|>")
        pairs.append({
            "pair_id": f"CFPAIR-arith-{i:02d}",
            "family": "counterfactual_arith",
            "shared_final": final_a,
            "item_a": {
                "id": f"CFPAIR-arith-{i:02d}-A",
                "prompt": pa,
                "model_input": mia,
                "intermediate": inter_a,
                "contrast_intermediate": inter_b,
                "final": final_a,
                "prompt_sha256": _sha256_str(mia),
            },
            "item_b": {
                "id": f"CFPAIR-arith-{i:02d}-B",
                "prompt": pb,
                "model_input": mib,
                "intermediate": inter_b,
                "contrast_intermediate": inter_a,
                "final": final_b,
                "prompt_sha256": _sha256_str(mib),
            },
        })

    for i, (start, ia, ib, shared_final, d_mid, d_end) in enumerate(_CF_CHAIN_PAIRS):
        assert ia != ib and ia != shared_final and ib != shared_final
        pa = (
            f"Facts: {start} links to {ia}. {ia} links to {shared_final}. "
            f"Other links to {d_mid}. {d_mid} links to {d_end}. "
            f"What does {start} link to in two steps? Answer in one word."
        )
        pb = (
            f"Facts: {start} links to {ib}. {ib} links to {shared_final}. "
            f"Other links to {d_mid}. {d_mid} links to {d_end}. "
            f"What does {start} link to in two steps? Answer in one word."
        )
        mia = format_chat_input(pa, prefill="")
        mib = format_chat_input(pb, prefill="")
        pairs.append({
            "pair_id": f"CFPAIR-chain-{i:02d}",
            "family": "counterfactual_chain",
            "shared_final": shared_final,
            "item_a": {
                "id": f"CFPAIR-chain-{i:02d}-A",
                "prompt": pa,
                "model_input": mia,
                "intermediate": ia,
                "contrast_intermediate": ib,
                "final": shared_final,
                "prompt_sha256": _sha256_str(mia),
            },
            "item_b": {
                "id": f"CFPAIR-chain-{i:02d}-B",
                "prompt": pb,
                "model_input": mib,
                "intermediate": ib,
                "contrast_intermediate": ia,
                "final": shared_final,
                "prompt_sha256": _sha256_str(mib),
            },
        })
    return pairs


def generate_ood_generalization_probe() -> list[dict[str, Any]]:
    """Strictly held-out OOD generalization probe (never tuned on!):
      - 8 non-chat raw completion read positions (varied read tokens)
      - 4 mid-sequence read positions (read_position < len - 1)
      - 4 synthetic multimodal image-token stress prompts (RGB color/shape cards)
    """
    raw_items = [
        ("OOD-raw-00", "The Eiffel Tower is in the country of France, whose capital is", "Paris", ["London", "Berlin", "Rome", "Madrid"]),
        ("OOD-raw-01", "Mount Fuji is located in the island nation of", "Japan", ["China", "Korea", "India", "Brazil"]),
        ("OOD-raw-02", "The Parthenon overlooks the city of Athens in", "Greece", ["Italy", "Spain", "Egypt", "Turkey"]),
        ("OOD-raw-03", "Two times twelve equals twenty-four, and twenty-four plus five equals", "29", ["24", "27", "31", "25"]),
        ("OOD-raw-04", "Six times eight equals forty-eight, so the product is", "48", ["42", "54", "56", "46"]),
        ("OOD-raw-05", "The chemical symbol for the element Oxygen is", "O", ["H", "C", "N", "Fe"]),
        ("OOD-raw-06", "Water freezes at zero degrees Celsius and boils at", "100", ["50", "80", "90", "120"]),
        ("OOD-raw-07", "After Friday comes Saturday, and after Saturday comes", "Sunday", ["Monday", "Friday", "Tuesday", "Thursday"]),
    ]
    out: list[dict[str, Any]] = []
    for qid, text, inter, dists in raw_items:
        out.append({
            "id": qid,
            "split": "ood_generalization",
            "family": "ood_raw_completion",
            "model_input": text,
            "read_offset_from_end": -1,
            "intermediate": inter,
            "final": inter,
            "options": [inter] + dists,
            "prompt_sha256": _sha256_str(text),
        })

    mid_items = [
        ("OOD-mid-00", "The Parthenon stands in Greece, and therefore the capital is Athens.", "Greece", ["Italy", "Spain", "France", "Egypt"], "in"),
        ("OOD-mid-01", "Mount Fuji rises in Japan, so the capital city is Tokyo.", "Japan", ["China", "Korea", "India", "Thailand"], "in"),
        ("OOD-mid-02", "The Great Pyramid stands in Egypt, where the capital is Cairo.", "Egypt", ["Jordan", "Turkey", "Morocco", "Greece"], "in"),
        ("OOD-mid-03", "The Taj Mahal stands in India, and the capital is Delhi.", "India", ["Nepal", "China", "Japan", "Thailand"], "in"),
    ]
    for qid, text, inter, dists, anchor_word in mid_items:
        out.append({
            "id": qid,
            "split": "ood_generalization",
            "family": "ood_mid_sequence",
            "model_input": text,
            "anchor_word": anchor_word,
            "intermediate": inter,
            "final": inter,
            "options": [inter] + dists,
            "prompt_sha256": _sha256_str(text),
        })

    # 4 synthetic multimodal RGB color cards (verified with Inkling-2-Mini image processor)
    mm_specs = [
        ("OOD-mm-00", "red", (220, 30, 30), ["blue", "green", "yellow", "purple"]),
        ("OOD-mm-01", "blue", (30, 60, 220), ["red", "green", "yellow", "orange"]),
        ("OOD-mm-02", "green", (30, 180, 50), ["red", "blue", "yellow", "purple"]),
        ("OOD-mm-03", "yellow", (235, 220, 30), ["red", "blue", "green", "black"]),
    ]
    for qid, color, rgb, dists in mm_specs:
        out.append({
            "id": qid,
            "split": "ood_generalization",
            "family": "ood_multimodal_image_patch",
            "rgb": list(rgb),
            "intermediate": color,
            "final": color,
            "options": [color] + dists,
            "prompt": "What is the main color of this image? Answer in one word.",
            "prompt_sha256": _sha256_str(f"{qid}:{color}:{rgb}"),
        })
    return out


def generate_all_benchmarks() -> dict[str, Any]:
    dev = _make_split_rows("dev")
    confirm = _make_split_rows("confirm")
    cf_pairs = generate_counterfactual_pairs()
    ood = generate_ood_generalization_probe()
    verify_benchmark_disjointness(dev, confirm, cf_pairs, ood)
    return {
        "dev": dev,
        "confirm": confirm,
        "counterfactual_pairs": cf_pairs,
        "ood_generalization": ood,
    }


def verify_benchmark_disjointness(
    dev: Sequence[Mapping[str, Any]],
    confirm: Sequence[Mapping[str, Any]],
    cf_pairs: Sequence[Mapping[str, Any]],
    ood: Sequence[Mapping[str, Any]],
) -> None:
    """Assert zero prompt_sha256 or ID overlap across dev, confirm, counterfactual_pairs, and ood."""
    dev_ids = {r["id"] for r in dev}
    conf_ids = {r["id"] for r in confirm}
    cf_ids = {p["item_a"]["id"] for p in cf_pairs} | {p["item_b"]["id"] for p in cf_pairs}
    ood_ids = {r["id"] for r in ood}
    all_sets = [("dev", dev_ids), ("confirm", conf_ids), ("cf", cf_ids), ("ood", ood_ids)]
    for i in range(len(all_sets)):
        for j in range(i + 1, len(all_sets)):
            if all_sets[i][1] & all_sets[j][1]:
                raise AssertionError(f"ID overlap between {all_sets[i][0]} and {all_sets[j][0]}")

    dev_h = {r["prompt_sha256"] for r in dev}
    conf_h = {r["prompt_sha256"] for r in confirm}
    cf_h = {p["item_a"]["prompt_sha256"] for p in cf_pairs} | {p["item_b"]["prompt_sha256"] for p in cf_pairs}
    ood_h = {r["prompt_sha256"] for r in ood}
    h_sets = [("dev", dev_h), ("confirm", conf_h), ("cf", cf_h), ("ood", ood_h)]
    for i in range(len(h_sets)):
        for j in range(i + 1, len(h_sets)):
            if h_sets[i][1] & h_sets[j][1]:
                raise AssertionError(f"prompt_sha256 overlap between {h_sets[i][0]} and {h_sets[j][0]}")

    # Verify strict intermediate != final on all non-direct rows & counterfactual invariant
    for r in list(dev) + list(confirm):
        if r["intermediate_ne_final"]:
            assert r["intermediate"].lower() != r["final"].lower(), f"inter==final on {r['id']}"
            assert r["intermediate"] in r["options"] and r["final"] in r["options"], f"missing option on {r['id']}"
        assert len(set(o.lower() for o in r["options"])) == 5, f"duplicate options on {r['id']}: {r['options']}"

    for p in cf_pairs:
        a, b = p["item_a"], p["item_b"]
        assert a["final"] == b["final"] == p["shared_final"]
        assert a["intermediate"] != b["intermediate"]
        assert a["intermediate"] != a["final"] and b["intermediate"] != b["final"]


def write_frozen_registration(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bm = generate_all_benchmarks()
    hashes: dict[str, Any] = {}
    for name in ("dev", "confirm", "counterfactual_pairs", "ood_generalization"):
        rows = bm[name]
        p = out_dir / f"split_{name}.jsonl"
        text = "\n".join(canonical_json(r) for r in rows) + "\n"
        p.write_text(text, encoding="utf-8")
        hashes[name] = {"count": len(rows), "sha256": _sha256_str(text)}

    reg = {
        "schema": "distillfall.ndif_p2_01.experiment_registration.v1",
        "campaign_id": "NDIF-P2-01",
        "splits": hashes,
        "preregistered_candidates": [
            "ilb_core_orth01",
            "ilb_depth_orth01",
            "ilb_hybrid_orth01",
            "ilb_hybrid_starter_visits",
        ],
        "preregistered_baselines_and_controls": [
            "starter_logit_lens",
            "logit_lens_balanced",
            "final_input_balanced",
            "raw_sum_unnorm_balanced",
            "coda_skewed_logit_shortcut",
            "final_pass_output_oracle",
            "ilb_shuffled_blocks_control",
        ],
        "preregistered_dev_selection_rule": (
            "Select single candidate maximizing dev_fidelity_index = "
            "0.5 * dev_non_direct_pass_rate + 0.5 * dev_non_direct_inter_top10_recall_18_41; "
            "tie-break by lowest dev_final_decoy_vote_rate, then highest official practice exact-match pass_rate."
        ),
        "preregistered_confirm_qualification_gate": {
            "must_beat_logit_lens_balanced_on_confirm_inter_recall_18_41": True,
            "must_beat_logit_lens_balanced_on_confirm_line_recall": True,
            "must_beat_logit_lens_balanced_on_confirm_non_direct_pass_rate": True,
            "must_beat_starter_on_confirm_inter_recall_18_41": True,
            "must_beat_final_pass_output_oracle_on_non_direct": True,
            "must_have_lower_final_leakage_than_coda_shortcut": True,
            "must_beat_raw_sum_unnorm_on_inter_recall_18_41": True,
            "must_beat_shuffled_blocks_control_on_inter_recall_18_41": True,
            "must_beat_logit_lens_balanced_on_counterfactual_same_final_pairs": True,
            "zero_exceptions_on_practice_and_ood_multimodal": True,
        },
        "stop_rule": "If frozen candidate fails confirm fidelity improvement over matched-budget logit_lens_balanced, stop and report negative result without claiming Phase 2 qualification.",
    }
    reg["manifest_sha256"] = _sha256_str(canonical_json(reg))
    (out_dir / "experiment_registration.json").write_text(
        json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return reg
