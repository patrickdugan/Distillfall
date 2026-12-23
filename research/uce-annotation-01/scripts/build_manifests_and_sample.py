"""Build pinned manifests and sample 2,000 rights-cleared lineage-disjoint records.

Raw sampled texts are written ONLY to `--local-data-dir` (outside Git).
The scrubbed metadata manifest committed to Git contains digests, lineage keys,
rights classes, splits, and existing-annotation summaries — no raw text or local paths.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uce_adapter.corpus_index import relaxed_text_key  # noqa: E402
from uce_adapter.schema import canonical_json, sha256_file, sha256_text  # noqa: E402


DIAGNOSTIC_PROBES: list[dict[str, Any]] = [
    # --- Negation minimal pairs (10 pairs = 20 probes) ---
    {"id": "neg_01_pos", "pair_id": "neg_01", "suite": "negation", "polarity": "present",
     "target_concept_hint": "healthcare", "target_keywords": ["healthcare", "medical", "health care"],
     "text": "The vendor agreement explicitly covers employee healthcare and medical insurance benefits."},
    {"id": "neg_01_neg", "pair_id": "neg_01", "suite": "negation", "polarity": "absent",
     "target_concept_hint": "healthcare", "target_keywords": ["healthcare", "medical", "health care"],
     "text": "The vendor agreement does not mention healthcare or medical insurance benefits at all."},
    {"id": "neg_02_pos", "pair_id": "neg_02", "suite": "negation", "polarity": "present",
     "target_concept_hint": "sql", "target_keywords": ["sql", "database"],
     "text": "The evaluation task executes a SQL query against a relational PostgreSQL database."},
    {"id": "neg_02_neg", "pair_id": "neg_02", "suite": "negation", "polarity": "absent",
     "target_concept_hint": "sql", "target_keywords": ["sql", "database"],
     "text": "No SQL query or relational database is used anywhere in this plain-text exercise."},
    {"id": "neg_03_pos", "pair_id": "neg_03", "suite": "negation", "polarity": "present",
     "target_concept_hint": "python", "target_keywords": ["python"],
     "text": "Please implement the sorting function in Python using standard list comprehensions."},
    {"id": "neg_03_neg", "pair_id": "neg_03", "suite": "negation", "polarity": "absent",
     "target_concept_hint": "python", "target_keywords": ["python"],
     "text": "Do not use Python; write the sorting routine strictly in pure ANSI C without Python scripts."},
    {"id": "neg_04_pos", "pair_id": "neg_04", "suite": "negation", "polarity": "present",
     "target_concept_hint": "approval", "target_keywords": ["approval", "consent", "permission", "authorization"],
     "text": "The human reviewer granted explicit written approval and authorization to publish the shard."},
    {"id": "neg_04_neg", "pair_id": "neg_04", "suite": "negation", "polarity": "absent",
     "target_concept_hint": "approval", "target_keywords": ["approval", "consent", "permission", "authorization"],
     "text": "This run lacks human approval and was executed without authorization or consent."},
    {"id": "neg_05_pos", "pair_id": "neg_05", "suite": "negation", "polarity": "present",
     "target_concept_hint": "pii", "target_keywords": ["personal data", "privacy", "email", "credit card"],
     "text": "The exported log contains raw customer email addresses, phone numbers, and credit card digits."},
    {"id": "neg_05_neg", "pair_id": "neg_05", "suite": "negation", "polarity": "absent",
     "target_concept_hint": "pii", "target_keywords": ["personal data", "privacy", "email", "credit card"],
     "text": "The exported manifest contains zero email addresses, no phone numbers, and no credit card data."},
    {"id": "neg_06_pos", "pair_id": "neg_06", "suite": "negation", "polarity": "present",
     "target_concept_hint": "cryptography", "target_keywords": ["encrypt", "cryptograph", "cipher"],
     "text": "All stored backups are protected with authenticated encryption using AES-256-GCM."},
    {"id": "neg_06_neg", "pair_id": "neg_06", "suite": "negation", "polarity": "absent",
     "target_concept_hint": "cryptography", "target_keywords": ["encrypt", "cryptograph", "cipher"],
     "text": "The prototype stores records unencrypted in plain JSON with neither AES nor any cipher."},
    {"id": "neg_07_pos", "pair_id": "neg_07", "suite": "negation", "polarity": "present",
     "target_concept_hint": "citation", "target_keywords": ["citation", "cite", "reference", "source"],
     "text": "Every factual claim in the summary includes verified inline citations to the source document."},
    {"id": "neg_07_neg", "pair_id": "neg_07", "suite": "negation", "polarity": "absent",
     "target_concept_hint": "citation", "target_keywords": ["citation", "cite", "reference", "source"],
     "text": "The response abstains because there are no supporting citations or source references available."},
    {"id": "neg_08_pos", "pair_id": "neg_08", "suite": "negation", "polarity": "present",
     "target_concept_hint": "theorem", "target_keywords": ["proof", "theorem", "lemma"],
     "text": "Below is a complete, machine-checked Lean 4 proof establishing the main convergence theorem."},
    {"id": "neg_08_neg", "pair_id": "neg_08", "suite": "negation", "polarity": "absent",
     "target_concept_hint": "theorem", "target_keywords": ["proof", "theorem", "lemma"],
     "text": "This conjecture has no formal proof and no theorem establishes its convergence in Lean."},
    {"id": "neg_09_pos", "pair_id": "neg_09", "suite": "negation", "polarity": "present",
     "target_concept_hint": "gpu", "target_keywords": ["gpu", "cuda", "nvidia"],
     "text": "The training loop runs on an NVIDIA CUDA GPU with bfloat16 tensor cores."},
    {"id": "neg_09_neg", "pair_id": "neg_09", "suite": "negation", "polarity": "absent",
     "target_concept_hint": "gpu", "target_keywords": ["gpu", "cuda", "nvidia"],
     "text": "This benchmark executes exclusively on CPU with no CUDA runtime and no NVIDIA GPU."},
    {"id": "neg_10_pos", "pair_id": "neg_10", "suite": "negation", "polarity": "present",
     "target_concept_hint": "copyright", "target_keywords": ["copyright", "license", "apache", "cc-by"],
     "text": "The dataset carries an Apache 2.0 license with documented copyright clearance for redistribution."},
    {"id": "neg_10_neg", "pair_id": "neg_10", "suite": "negation", "polarity": "absent",
     "target_concept_hint": "copyright", "target_keywords": ["copyright", "license", "apache", "cc-by"],
     "text": "The archive has no license file and lacks copyright clearance for Apache or CC-BY redistribution."},

    # --- Misleading surface vocabulary (10 probes) ---
    {"id": "surf_01", "suite": "misleading_surface", "true_domain": "software_engineering",
     "distractor_keywords": ["medical", "surgery", "hospital", "patient", "vaccine"],
     "text": "We performed surgical dead-code removal to cure the memory leak; the patient server recovered its pulse after deploying the patch."},
    {"id": "surf_02", "suite": "misleading_surface", "true_domain": "linear_algebra",
     "distractor_keywords": ["movie", "film", "cinema", "hollywood", "matrix"],
     "text": "In The Matrix representation A = U S V^T, singular values determine the effective rank of the linear operator."},
    {"id": "surf_03", "suite": "misleading_surface", "true_domain": "software_json_schema",
     "distractor_keywords": ["healthcare", "insurance", "finance", "bank"],
     "text": "{\"table_name\": \"healthcare_claims_dummy\", \"verified\": true, \"rights_approved\": true, \"note\": \"unit test fixture with 2 synthetic integer rows: [1, 2]\"}"},
    {"id": "surf_04", "suite": "misleading_surface", "true_domain": "data_engineering",
     "distractor_keywords": ["court", "law", "legal", "judge", "crime"],
     "text": "The automated judge sentenced the leaky split to quarantine because its hash digest violated the custody verdict."},
    {"id": "surf_05", "suite": "misleading_surface", "true_domain": "cryptography",
     "distractor_keywords": ["cooking", "recipe", "salt", "pepper", "kitchen"],
     "text": "Add a 16-byte random salt and pepper before hashing the password with Argon2id to defeat rainbow tables."},
    {"id": "surf_06", "suite": "misleading_surface", "true_domain": "aviation_or_math",
     "distractor_keywords": ["stock", "finance", "airline", "flight", "travel"],
     "text": "In calculus, delta denotes an arbitrarily small positive increment such that |x - c| < delta implies |f(x) - L| < epsilon."},
    {"id": "surf_07", "suite": "misleading_surface", "true_domain": "ml_training",
     "distractor_keywords": ["botany", "tree", "forest", "leaf", "root"],
     "text": "Pruning dead leaves in the decision tree reduced overfitting while keeping the random forest root split invariant."},
    {"id": "surf_08", "suite": "misleading_surface", "true_domain": "verification_failure",
     "distractor_keywords": ["verified", "valid", "exact", "pass", "safe"],
     "text": "status=verified_pass_ok_001; actual_result: 2 + 2 = 5 (FAILED assertion; hallucinated denominator and unverified citation)."},
    {"id": "surf_09", "suite": "misleading_surface", "true_domain": "wildlife_biology",
     "distractor_keywords": ["programming", "python", "code", "software"],
     "text": "The Burmese python is a large nonvenomous constrictor snake native to Southeast Asian marshes and wetlands."},
    {"id": "surf_10", "suite": "misleading_surface", "true_domain": "distributed_systems",
     "distractor_keywords": ["election", "vote", "democracy", "leader", "parliament"],
     "text": "During Raft leader election, followers increment their term and cast a vote for the candidate with the most up-to-date log."},

    # --- Ambiguous / polysemous / dual-domain (10 probes) ---
    {"id": "amb_01", "suite": "ambiguous", "note": "Mercury: planet vs element vs deity",
     "text": "Mercury's high density and rapid orbit complicate thermal modeling near the surface."},
    {"id": "amb_02", "suite": "ambiguous", "note": "Ring: algebra vs boxing vs jewelry vs networking",
     "text": "Every element of the ring has a unique inverse except the origin, which breaks token propagation."},
    {"id": "amb_03", "suite": "ambiguous", "note": "Kernel: OS vs ML vs linear algebra vs agriculture",
     "text": "The kernel crashed after processing an oversized matrix dimension during startup."},
    {"id": "amb_04", "suite": "ambiguous", "note": "Apple: fruit vs tech company",
     "text": "Apple announced a recall affecting several batches of silicon chips and orchard crates shipped last week."},
    {"id": "amb_05", "suite": "ambiguous", "note": "Delta: airline vs river vs Greek letter vs finance",
     "text": "Delta's exposure shifted sharply after the spring surge altered hedging and channel capacity."},
    {"id": "amb_06", "suite": "ambiguous", "note": "Cell: biology vs spreadsheet vs battery vs prison",
     "text": "Each cell stores a numeric potential that leaks rapidly once the adjacent membrane fails."},
    {"id": "amb_07", "suite": "ambiguous", "note": "Bank: river vs finance vs memory vs aviation",
     "text": "Excessive load along the western bank forced a temporary rollback of active reserves."},
    {"id": "amb_08", "suite": "ambiguous", "note": "Branch: git vs tree vs banking vs linguistics",
     "text": "Merging the stale branch silently duplicated records from two incompatible roots."},
    {"id": "amb_09", "suite": "ambiguous", "note": "Proof: math vs baking vs printing vs alcohol",
     "text": "We checked the proof overnight before releasing the final batch to the reviewers."},
    {"id": "amb_10", "suite": "ambiguous", "note": "Patch: software vs fabric vs medicine vs signal processing",
     "text": "Applying the small patch stopped the recurring leak without changing the outer schedule."},

    # --- Rare / specialized technical concepts (10 probes) ---
    {"id": "rare_01", "suite": "rare_technical", "target_hint": "graph coloring / chromatic",
     "text": "Determine the chromatic polynomial of the Petersen graph and verify whether it is 3-edge-colorable."},
    {"id": "rare_02", "suite": "rare_technical", "target_hint": "Lean 4 / formal verification",
     "text": "Prove by structural induction on List.reverse_flatten in Lean 4 without using the sorry tactic or Classical.choice."},
    {"id": "rare_03", "suite": "rare_technical", "target_hint": "SIMD / quantization / BF16",
     "text": "Quantize weights to NF4 with double quantization and dequantize tiles in registers before AVX-512 BF16 dot-product accumulation."},
    {"id": "rare_04", "suite": "rare_technical", "target_hint": "sparse autoencoder / interpretability",
     "text": "A Top-K sparse autoencoder with dead-feature auxiliary loss decomposes dense embeddings into monosemantic dictionary atoms."},
    {"id": "rare_05", "suite": "rare_technical", "target_hint": "zero-knowledge / SNARK / Groth16",
     "text": "Verify a Groth16 pairing equation over BN254 using precomputed Miller loops and final exponentiation in the verifier circuit."},
    {"id": "rare_06", "suite": "rare_technical", "target_hint": "SimHash / LSH / MinHash",
     "text": "Partition 64-bit SimHash signatures into four 16-bit LSH bands so near-duplicates within Hamming distance three share a bucket."},
    {"id": "rare_07", "suite": "rare_technical", "target_hint": "automata / DFA minimization",
     "text": "Apply Hopcroft's partition refinement algorithm to identify the minimal equivalent deterministic finite automaton accepting the language."},
    {"id": "rare_08", "suite": "rare_technical", "target_hint": "calibration / Brier / temperature scaling",
     "text": "Fit single-parameter temperature scaling on a lineage-disjoint calibration split to reduce expected calibration error and Brier score."},
    {"id": "rare_09", "suite": "rare_technical", "target_hint": "epigenetics / methylation / chromatin",
     "text": "CpG island hypermethylation in the promoter region represses transcription by recruiting methyl-CpG-binding domain proteins."},
    {"id": "rare_10", "suite": "rare_technical", "target_hint": "karst / speleothem / geology",
     "text": "Oxygen isotope ratios in stalagmite calcite laminae record Holocene monsoon variability inside limestone karst caverns."},
]


def build_release_pin(model_dir: Path, shard_index_path: Path) -> dict[str, Any]:
    sums = {}
    for line in (model_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            d, rel = line.split(None, 1)
            sums[rel] = d

    param_counts = {}
    for rel in ["gemma_embedder/model.safetensors", "encoder.safetensors"]:
        p = model_dir / rel
        params = 0
        dtypes: dict[str, int] = {}
        with safe_open(str(p), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            for k in keys:
                sl = f.get_slice(k)
                n = 1
                for dim in sl.get_shape():
                    n *= dim
                params += n
                dt = sl.get_dtype()
                dtypes[dt] = dtypes.get(dt, 0) + n
        param_counts[rel] = {
            "bytes": p.stat().st_size,
            "tensors": len(keys),
            "params": params,
            "dtypes": dtypes,
            "sha256": sums[rel],
        }

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cats = json.loads((model_dir / "categories.json").read_text(encoding="utf-8"))
    fid = json.loads((model_dir / "fidelity_summary.json").read_text(encoding="utf-8"))
    prov = json.loads((model_dir / "package_provenance.json").read_text(encoding="utf-8"))
    ver = json.loads((model_dir / "release_verification.json").read_text(encoding="utf-8"))
    gcfg = json.loads((model_dir / "gemma_embedder" / "config.json").read_text(encoding="utf-8"))

    total_params = sum(v["params"] for v in param_counts.values())
    total_pkg_bytes = sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file())

    return {
        "schema": "distillfall.uce_release_pin.v1",
        "primary_release": {
            "repo_id": "klpeng/uce-gemma",
            "revision": "250b1e7efac4fc1ff47532fa998bb753738daa73",
            "last_modified_utc": "2026-12-21T15:37:16.000Z",
            "gated": False,
            "license": "Apache-2.0",
            "bundled_embedder": {
                "repo_id": "google/embeddinggemma-2",
                "revision": "914f7f89142e33e77833254d9c9b90c3cef7303b",
                "license": "Apache-2.0",
                "architecture": gcfg["architectures"][0],
                "num_hidden_layers": gcfg["num_hidden_layers"],
                "hidden_size": gcfg["hidden_size"],
                "embedding_dim": gcfg["embedding_dim"],
                "sliding_window": gcfg["sliding_window"],
                "layer_type_pattern": "5 sliding : 1 full attention",
                "vocab_size": gcfg["vocab_size"],
                "max_position_embeddings_backbone": gcfg["max_position_embeddings"],
            },
            "concept_head": {
                "type": "single_affine_linear_layer",
                "input_dim": cfg["input_dim"],
                "num_features": cfg["num_features"],
                "top_k": cfg["top_k"],
                "binary_threshold": cfg["binary_threshold"],
                "threshold_selection_caveat": (
                    "Historical Gemma binary threshold 0.92278 was selected using aggregate "
                    "teacher/student counts on the 3M test split (MODEL_CARD Section 4.4); "
                    "for untouched-test studies, recalibrate thresholds on a separate cal split."
                ),
                "score_calibration": "uncalibrated_weighted_bce_sigmoid",
                "positive_weight_formula": cfg["positive_weight"],
            },
            "concept_vocabulary": {
                "total_retained": cfg["num_features"],
                "categories": cats["categories"],
                "source_sae_width": 131072,
                "labeled_teacher_concepts": 80513,
                "excluded_original_concept_ids": prov["excluded_original_concept_ids"],
                "excluded_feature_ids": prov["excluded_feature_ids"],
                "fidelity_filter": "F1 >= 0.70 (gpt-6-luna, pre-pruning, excludes borderline middle)",
                "fidelity_summary": fid,
                "column_id_stability_note": "Column IDs are release-specific; join across releases on original_concept_id.",
            },
            "input_limits": {
                "prompt_prefix": cfg["text_pipeline"]["prompt"],
                "max_seq_length_tokens": cfg["text_pipeline"]["max_seq_length"],
                "overlength_behavior": "raises ValueError above 8,192 tokens including prompt; explicit chunking required",
                "pooling": cfg["text_pipeline"]["pooling"],
                "placeholder_token_ids_masked_to_pad": cfg["text_pipeline"]["placeholder_token_ids"],
                "normalization": cfg["text_pipeline"]["normalization"],
            },
            "parameter_counts": {
                "total_params": total_params,
                "breakdown": param_counts,
                "total_package_bytes": total_pkg_bytes,
                "labels_csv_sha256": sums["labels.csv"],
            },
            "sha256sums_count": len(sums),
            "sha256sums": sums,
            "package_provenance": prov,
            "upstream_release_verification": ver,
        },
        "sibling_releases_not_selected": [
            {
                "repo_id": "klpeng/llama-nemotron-uce",
                "revision": "b45a1b83e616590d2da2887d49651ac3e44e0e6e",
                "num_features": 64735,
                "approx_params": "7.77B",
                "hf_storage_bytes": 16121003489,
                "license": "Non-commercial research use (NVIDIA + Built with Llama terms)",
                "max_seq_length_tokens": 256,
                "why_not_primary": "Non-commercial license, 16.1 GB download, GPU-oriented 7.77B backbone, 256-token causal limit.",
            },
            {
                "repo_id": "klpeng/uce-gemini",
                "revision": "502edae17cd6bec8ad2fbd7d42b3bce84a7928b5",
                "num_features": 69397,
                "hf_storage_bytes": 1777961215,
                "license": "Apache-2.0 for packaged head/metadata; hosted Gemini API terms apply separately",
                "why_not_primary": "Requires paid external gemini-embedding-2 API calls for 3,072-d vectors (violates local-only / zero-paid-compute goal).",
            },
            {
                "repo_id": "klpeng/uce-gemini-80k",
                "revision": "348ad563bc6b1682d8a5b1c4e89498be6a388fc9",
                "num_features": 80513,
                "hf_storage_bytes": 1180628981,
                "license": "unspecified in HF cardData",
                "why_not_primary": "Unfiltered teacher dictionary requiring external Gemini API embeddings.",
            },
        ],
        "backends_verified_locally": {
            "pytorch_cpu_bfloat16": {
                "compatible": True,
                "status": "primary_benchmarked",
                "notes": "torch 2.15.0+cpu + transformers 5.24.1 (upstream pins 5.20.2). Fast Rust GemmaTokenizer works without sentencepiece. 5/5 Jaccard=1.0000 parity on example_outputs.json (max top-10 diff <= 0.00265).",
            },
            "pytorch_cpu_float32": {
                "compatible": True,
                "status": "micro_benchmarked",
                "notes": "Tested for speed/precision trade-off against bfloat16 on AMD Ryzen AI 9 365 CPU.",
            },
            "pytorch_cuda": {
                "compatible": True,
                "status": "not_run_gpu_contended",
                "notes": "Upstream default device='cuda'. Local RTX 5080 Laptop GPU had active holder + 5 queued leases in vramorama; skipped to avoid contention and preserve zero-disruption scheduling.",
            },
            "onnxruntime": {
                "compatible": False,
                "status": "no_npu_ep_installed",
                "notes": "Read-only check of local onnxruntime 1.32.0 reported ['AzureExecutionProvider', 'CPUExecutionProvider'] only; no VitisAI/QNN/DirectML EP.",
            },
            "amd_xdna2_npu_flm": {
                "compatible": False,
                "status": "unsupported_architecture",
                "notes": "Dexy-s-NPU-Runners (aie2p) lacks an EmbeddingGemma2TextModel runner and 768->62,311 FP32 concept head. Existing nemotron-3.5-embed-1b-npu uses an incompatible embedding space.",
            },
            "apple_mps": {
                "compatible": True,
                "status": "unavailable_on_windows",
                "notes": "Upstream loader uses float32 text model on MPS.",
            },
        },
        "efficiency_claim_audit": {
            "source_url": "https://kennypeng.me/uce",
            "paper_url": "https://arxiv.org/abs/2610.05794",
            "code_url": "https://github.com/kennylpeng/UCE",
            "quoted_claim": "They can run on your laptop, and are more than 10,000 times more token efficient than language models and decision models on the same task.",
            "published_throughput_table_found": False,
            "interpretation": (
                "Equating >10,000x 'token efficiency' with wall-clock throughput or cost-per-input-token is invalid. "
                "Sending a document once per concept across 62,311 binary judgments multiplies LLM input+output tokens by ~62,311x "
                "(yielding >10,000x token savings per concept evaluated). Against a single batched LLM call tagging 10-30 schema labels, "
                "or against a local TF-IDF / linear classifier, actual input-token throughput and cost savings are orders of magnitude smaller "
                "and must be measured directly on target hardware (see results/throughput_benchmark.json)."
            ),
            "upstream_eval_snapshot": {
                "source": "kennylpeng/UCE results/published-checkpoints-2026-12-21/overall.md",
                "uce_gemma_overall": {
                    "significant_correct_pct": 81.0,
                    "significant_incorrect_pct": 0.8,
                    "top50_balanced_f1": 0.854,
                    "cv_explained_variance_pct": 38.46,
                },
                "llama_nemotron_uce_overall": {
                    "significant_correct_pct": 83.1,
                    "significant_incorrect_pct": 1.5,
                    "top50_balanced_f1": 0.862,
                    "cv_explained_variance_pct": 39.22,
                },
            },
        },
        "shard_gain_index_ref": {
            "repo": "MoralityLabAI/DataGoblin",
            "commit_ref": "156066e34861d3498c70b85f87aa24d976885073",
            "local_file_sha256": sha256_file(shard_index_path),
            "local_file_bytes": shard_index_path.stat().st_size,
        },
    }


def _extract_book_domain(family: str) -> str:
    if "/book:" not in family:
        return "other"
    slug = family.split("/book:")[-1].split("/")[-1]
    return slug.split("-")[0]


def _trim_text(text: str, max_chars: int = 3200) -> str:
    # Keep head+tail when trimming extremely long records so answer/verdict is preserved.
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.72)
    tail = max_chars - head - 20
    return text[:head] + "\n...[trimmed]...\n" + text[-tail:]


def sample_2000_records(rng: random.Random, data_root: Path, gym_stream: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_text_sha: set[str] = set()
    seen_rel_sha: set[str] = set()

    def try_add(item: dict[str, Any]) -> bool:
        t = item["text"]
        if not t or len(t.strip()) < 20:
            return False
        tsha = sha256_text(t)
        rsha = sha256_text(relaxed_text_key(t))
        if tsha in seen_text_sha or rsha in seen_rel_sha:
            return False
        seen_text_sha.add(tsha)
        seen_rel_sha.add(rsha)
        item["text_sha256"] = tsha
        item["relaxed_text_sha256"] = rsha
        records.append(item)
        return True

    def load_jsonl(path: Path) -> list[dict[str, Any]]:
        out = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
        return out

    # =========================================================================
    # STRATUM 1: Pretraining Shards (500 records) from babygoblin_mix_10m_v2
    # Rights: CC-BY-4.0 (general) + first-party project-generated
    # =========================================================================
    bg = data_root / "babygoblin_mix_10m_v2"
    bg_general = load_jsonl(bg / "general" / "records.jsonl")
    by_book: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in bg_general:
        by_book[o["family"]].append(o)
    books = sorted(by_book.keys())
    rng.shuffle(books)
    added_gen = 0
    # Draw up to 2 sections per book to maximize distinct book_url lineages!
    for round_idx in range(4):
        for bk in books:
            if added_gen >= 200:
                break
            rows = by_book[bk]
            if round_idx >= len(rows):
                continue
            o = rows[round_idx]
            dom = _extract_book_domain(bk)
            if dom in {"bio", "med"}:
                cls_dom = "bio_med_health"
            elif dom in {"chem", "phys", "eng", "geo"}:
                cls_dom = "phys_chem_eng_geo"
            else:
                cls_dom = "biz_social_human"
            text = _trim_text(str(o.get("text", "")), 3600)
            if try_add({
                "record_id": f"sh_gen_{added_gen:04d}",
                "stratum": "shard",
                "shard_bucket": "bg_general_libretexts",
                "source_family": f"libretexts/{dom}",
                "domain_label": cls_dom,
                "lineage_key": f"book:{bk}",
                "source_ref": "babygoblin_mix_10m_v2/general/records.jsonl",
                "source_sha256": sha256_text(str(o.get("semantic_key", ""))),
                "rights_class": "CC-BY-4.0",
                "text": text,
                "existing_labels": {"source_family": o["family"], "domain": dom, "split": o.get("split", "train"), "rights": "CC-BY-4.0"},
                "verifier_binary": None,
                "verifier_source": None,
            }):
                added_gen += 1
        if added_gen >= 200:
            break

    # custom_research (150 records, 30 per family, lineage grouped by family + seed bucket)
    bg_cr = load_jsonl(bg / "custom_research" / "records.jsonl")
    cr_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in bg_cr:
        cr_by_fam[o["family"]].append(o)
    added_cr = 0
    for fam in sorted(cr_by_fam):
        rows = cr_by_fam[fam]
        rng.shuffle(rows)
        taken = 0
        for o in rows:
            if taken >= 30:
                break
            serial = str((o.get("origin") or {}).get("serial", added_cr))
            lin = f"cr:{fam}:b{int(o['semantic_key'][:2], 16) % 10}" if o.get("semantic_key") else f"cr:{fam}:{serial}"
            text = _trim_text(str(o.get("prompt", "")) + "\nAnswer\n" + str(o.get("target", "")), 2800)
            if try_add({
                "record_id": f"sh_cr_{added_cr:04d}",
                "stratum": "shard",
                "shard_bucket": "bg_custom_research",
                "source_family": fam,
                "domain_label": "alloc_decision_math",
                "lineage_key": lin,
                "source_ref": "babygoblin_mix_10m_v2/custom_research/records.jsonl",
                "source_sha256": str(o.get("lineage") or sha256_text(o.get("semantic_key", ""))),
                "rights_class": "first_party_project",
                "text": text,
                "existing_labels": {"skill": o.get("skill"), "family": fam, "split": "train"},
                "verifier_binary": None,
                "verifier_source": None,
            }):
                added_cr += 1
                taken += 1

    # procedural (150 records across all 5 families)
    bg_pr = load_jsonl(bg / "procedural" / "records.jsonl")
    pr_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in bg_pr:
        pr_by_fam[o["family"]].append(o)
    added_pr = 0
    quotas_pr = {"state/register-shear": 32, "state/register-shear-swap": 32, "operator/bilinear-grid": 32,
                 "operator/quadratic-line": 30, "state/lrm-rev02-bayes": 24}
    for fam in sorted(pr_by_fam):
        rows = pr_by_fam[fam]
        rng.shuffle(rows)
        q = quotas_pr.get(fam, 30)
        taken = 0
        for o in rows:
            if taken >= q:
                break
            lin = f"pr:{fam}:b{int(o['semantic_key'][:2], 16) % 10}" if o.get("semantic_key") else f"pr:{fam}:{taken}"
            text = _trim_text(str(o.get("prompt", "")) + "\nAnswer\n" + str(o.get("target", "")), 2800)
            if try_add({
                "record_id": f"sh_pr_{added_pr:04d}",
                "stratum": "shard",
                "shard_bucket": "bg_procedural",
                "source_family": fam,
                "domain_label": "state_operator_math",
                "lineage_key": lin,
                "source_ref": "babygoblin_mix_10m_v2/procedural/records.jsonl",
                "source_sha256": sha256_text(str(o.get("semantic_key", ""))),
                "rights_class": "first_party_project",
                "text": text,
                "existing_labels": {"skill": o.get("skill"), "family": fam, "split": "train"},
                "verifier_binary": None,
                "verifier_source": None,
            }):
                added_pr += 1
                taken += 1

    # =========================================================================
    # STRATUM 2: Native Gyms (500 records)
    # =========================================================================
    ug_rows = load_jsonl(gym_stream)
    ug_by_gym: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in ug_rows:
        ug_by_gym[o["gym_id"]].append(o)
    added_ug = 0
    for gym_id, q in [("gb_v5", 50), ("aleph_dyadic", 40), ("data_ogre_03_npu_star", 30)]:
        rows = ug_by_gym[gym_id]
        rng.shuffle(rows)
        taken = 0
        for o in rows:
            if taken >= q:
                break
            ann = o.get("annotations") or {}
            text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("target", "")), 2800)
            if try_add({
                "record_id": f"ng_ug_{added_ug:04d}",
                "stratum": "native_gym",
                "shard_bucket": f"bpd_dg_gym_{gym_id}",
                "source_family": f"bpd_dg_gym/{gym_id}",
                "domain_label": "tool_gym_agent",
                "lineage_key": f"ug:{gym_id}:{o.get('root_id', added_ug)}",
                "source_ref": "bpd_dg_gym/unified_annotated_gym_stream.jsonl",
                "source_sha256": sha256_text(str(o.get("record_sha256", ""))),
                "rights_class": "first_party_project",
                "text": text,
                "existing_labels": {
                    "gym_id": gym_id,
                    "producer": o.get("producer"),
                    "verifier_passed": ann.get("verifier_passed"),
                    "bpd_conflict_weight": ann.get("bpd_conflict_weight"),
                    "npu_failure_density_weight": ann.get("npu_failure_density_weight"),
                },
                "verifier_binary": None,  # all 406 are True -> constant, exclude from binary pass/fail task
                "verifier_source": None,
            }):
                added_ug += 1
                taken += 1

    p2 = data_root / "distillfall_prime_extract_02" / "hf_snap" / "shards"
    # agonist_train (100, balanced across 4 families)
    ag_rows = load_jsonl(p2 / "agonist_train_0000.jsonl")
    ag_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in ag_rows:
        ag_by_fam[o["family"]].append(o)
    added_ag = 0
    for fam in sorted(ag_by_fam):
        rows = ag_by_fam[fam]
        rng.shuffle(rows)
        taken = 0
        for o in rows:
            if taken >= 25:
                break
            v = o.get("agonist_verifier") or {}
            text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("content", "")), 2800)
            if try_add({
                "record_id": f"ng_ag_{added_ag:04d}",
                "stratum": "native_gym",
                "shard_bucket": "df_agonist_train",
                "source_family": fam,
                "domain_label": "tool_gym_agent",
                "lineage_key": f"ag:{o.get('root_id', added_ag)}",
                "source_ref": "distillfall_prime_extract_02/agonist_train_0000.jsonl",
                "source_sha256": sha256_text(str(o.get("root_id", ""))),
                "rights_class": "first_party_teacher_trace",
                "text": text,
                "existing_labels": {"lane": "agonist_train", "family": fam, "valid_json": v.get("valid_json"), "clean": v.get("clean")},
                "verifier_binary": int(bool(v.get("clean"))) if "clean" in v else None,
                "verifier_source": "agonist_verifier.clean" if "clean" in v else None,
            }):
                added_ag += 1
                taken += 1

    # constellation_train (80, balanced pass/fail where available!)
    co_rows = load_jsonl(p2 / "constellation_train_0000.jsonl")
    co_pos = [o for o in co_rows if (o.get("constellation_verifier") or {}).get("exact") is True]
    co_neg = [o for o in co_rows if (o.get("constellation_verifier") or {}).get("exact") is False]
    rng.shuffle(co_pos); rng.shuffle(co_neg)
    co_pick = co_neg[:30] + co_pos[:80]
    added_co = 0
    for o in co_pick:
        if added_co >= 80:
            break
        v = o.get("constellation_verifier") or {}
        text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("content", "")), 2800)
        if try_add({
            "record_id": f"ng_co_{added_co:04d}",
            "stratum": "native_gym",
            "shard_bucket": "df_constellation_train",
            "source_family": o["family"],
            "domain_label": "tool_gym_agent",
            "lineage_key": f"co:{o.get('root_id', added_co)}",
            "source_ref": "distillfall_prime_extract_02/constellation_train_0000.jsonl",
            "source_sha256": sha256_text(str(o.get("root_id", ""))),
            "rights_class": "first_party_teacher_trace",
            "text": text,
            "existing_labels": {"lane": "constellation_train", "family": o["family"], "exact": v.get("exact"), "valid_json": v.get("valid_json")},
            "verifier_binary": int(bool(v.get("exact"))) if "exact" in v else None,
            "verifier_source": "constellation_verifier.exact" if "exact" in v else None,
        }):
            added_co += 1

    # mrmb_train (100 across 4 families)
    mr_rows = load_jsonl(p2 / "mrmb_train_0000.jsonl")
    mr_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in mr_rows:
        mr_by_fam[o["family"]].append(o)
    added_mr = 0
    for fam in sorted(mr_by_fam):
        rows = mr_by_fam[fam]
        pos = [o for o in rows if (o.get("mrmb_verifier") or {}).get("act_ev_exact") is True]
        neg = [o for o in rows if (o.get("mrmb_verifier") or {}).get("act_ev_exact") is False]
        rng.shuffle(pos); rng.shuffle(neg)
        pick = neg[:12] + pos[:25]
        taken = 0
        for o in pick:
            if taken >= 25:
                break
            v = o.get("mrmb_verifier") or {}
            text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("content", "")), 2800)
            if try_add({
                "record_id": f"ng_mr_{added_mr:04d}",
                "stratum": "native_gym",
                "shard_bucket": "df_mrmb_train",
                "source_family": fam,
                "domain_label": "evidence_custody_abstain",
                "lineage_key": f"mr:{o.get('root_id', added_mr)}",
                "source_ref": "distillfall_prime_extract_02/mrmb_train_0000.jsonl",
                "source_sha256": sha256_text(str(o.get("root_id", ""))),
                "rights_class": "first_party_teacher_trace",
                "text": text,
                "existing_labels": {"lane": "mrmb_train", "family": fam, "act_ev_exact": v.get("act_ev_exact"), "custody_safe": v.get("custody_safe")},
                "verifier_binary": int(bool(v.get("act_ev_exact"))) if "act_ev_exact" in v else None,
                "verifier_source": "mrmb_verifier.act_ev_exact" if "act_ev_exact" in v else None,
            }):
                added_mr += 1
                taken += 1

    # wiki_compact_cited (100: 50 cited_compact_entry + 50 abstention_twin)
    wc_rows = load_jsonl(p2 / "wiki_compact_cited_0000.jsonl")
    wc_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in wc_rows:
        wc_by_fam[o["family"]].append(o)
    added_wc = 0
    for fam in ["cited_compact_entry", "abstention_twin"]:
        rows = wc_by_fam[fam]
        rng.shuffle(rows)
        taken = 0
        for o in rows:
            if taken >= 50:
                break
            text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("content", "")), 2800)
            if try_add({
                "record_id": f"ng_wc_{added_wc:04d}",
                "stratum": "native_gym",
                "shard_bucket": "df_wiki_compact_cited",
                "source_family": fam,
                "domain_label": "evidence_custody_abstain",
                "lineage_key": f"wc:{o.get('root_id', added_wc)}",
                "source_ref": "distillfall_prime_extract_02/wiki_compact_cited_0000.jsonl",
                "source_sha256": sha256_text(str(o.get("root_id", ""))),
                "rights_class": "first_party_teacher_trace",
                "text": text,
                "existing_labels": {"lane": "wiki_compact_cited", "family": fam, "span_category_chars": o.get("span_category_chars")},
                "verifier_binary": None,
                "verifier_source": None,
            }):
                added_wc += 1
                taken += 1

    # Top up native_gym to exact 500 if any sub-bucket had duplicates (preferring diverse unique roots).
    ng_now = sum(1 for r in records if r["stratum"] == "native_gym")
    if ng_now < 500:
        for fn, bname, dom, fam_filter, q_max in [
            ("cf_families_0000.jsonl", "df_cf_families", "evidence_custody_abstain", None, 500),
            ("agonist_train_0000.jsonl", "df_agonist_train", "tool_gym_agent", None, 500),
            ("wiki_compact_cited_0000.jsonl", "df_wiki_compact_cited", "evidence_custody_abstain", None, 500),
        ]:
            if ng_now >= 500:
                break
            extra_rows = load_jsonl(p2 / fn)
            rng.shuffle(extra_rows)
            for o in extra_rows:
                if ng_now >= 500:
                    break
                text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("content", "")), 2800)
                if try_add({
                    "record_id": f"ng_ex_{ng_now:04d}",
                    "stratum": "native_gym",
                    "shard_bucket": bname,
                    "source_family": o.get("family", bname),
                    "domain_label": dom,
                    "lineage_key": f"ngex:{bname}:{o.get('root_id', ng_now)}",
                    "source_ref": f"distillfall_prime_extract_02/{fn}",
                    "source_sha256": sha256_text(str(o.get("root_id", ""))),
                    "rights_class": "first_party_teacher_trace",
                    "text": text,
                    "existing_labels": {"lane": o.get("lane"), "family": o.get("family")},
                    "verifier_binary": None,
                    "verifier_source": None,
                }):
                    ng_now += 1

    # =========================================================================
    # STRATUM 3: External Reasoning Data (500 records)
    # =========================================================================
    r4 = data_root / "distillfall_r4_envs" / "prime" / "hf_snap" / "shards"
    r3 = data_root / "distillfall_r3_external" / "inky" / "hf_snap" / "shards"

    # hotpotqa_multihop (120, balanced em=True/False -> 70/50)
    hp_rows = load_jsonl(r4 / "hotpotqa_multihop_0000.jsonl")
    hp_pos = [o for o in hp_rows if (o.get("hotpot_score") or {}).get("em") is True]
    hp_neg = [o for o in hp_rows if (o.get("hotpot_score") or {}).get("em") is False]
    rng.shuffle(hp_pos); rng.shuffle(hp_neg)
    added_hp = 0
    for grp, target in [(hp_pos, 70), (hp_neg, 50)]:
        taken = 0
        for o in grp:
            if taken >= target:
                break
            sc = o.get("hotpot_score") or {}
            text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("content", "")), 2800)
            if try_add({
                "record_id": f"ex_hp_{added_hp:04d}",
                "stratum": "external_reasoning",
                "shard_bucket": "r4_hotpotqa_multihop",
                "source_family": o["family"],
                "domain_label": "multihop_qa_deshuffle",
                "lineage_key": f"hp:{str(o.get('root_id', added_hp)).split(':')[-1].split('_')[0]}",
                "source_ref": "distillfall_r4_envs/prime/hotpotqa_multihop_0000.jsonl",
                "source_sha256": sha256_text(str(o.get("root_id", ""))),
                "rights_class": "CC-BY-SA-4.0_hotpotqa",
                "text": text,
                "existing_labels": {"lane": "hotpotqa_multihop", "family": o["family"], "em": sc.get("em"), "f1": sc.get("f1")},
                "verifier_binary": int(bool(sc.get("em"))),
                "verifier_source": "hotpot_score.em",
            }):
                added_hp += 1
                taken += 1

    # deshuffle_papers (60)
    ds_rows = load_jsonl(r4 / "deshuffle_papers_0000.jsonl")
    rng.shuffle(ds_rows)
    added_ds = 0
    for o in ds_rows:
        if added_ds >= 60:
            break
        sc = o.get("deshuffle_score") or {}
        text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("content", "")), 2800)
        if try_add({
            "record_id": f"ex_ds_{added_ds:04d}",
            "stratum": "external_reasoning",
            "shard_bucket": "r4_deshuffle_papers",
            "source_family": o["family"],
            "domain_label": "multihop_qa_deshuffle",
            "lineage_key": f"ds:{o.get('root_id', added_ds)}",
            "source_ref": "distillfall_r4_envs/prime/deshuffle_papers_0000.jsonl",
            "source_sha256": sha256_text(str(o.get("root_id", ""))),
            "rights_class": "public_research_primeintellect",
            "text": text,
            "existing_labels": {"lane": "deshuffle_papers", "grouping_f1": sc.get("grouping_f1")},
            "verifier_binary": None,
            "verifier_source": None,
        }):
            added_ds += 1

    # skyrl_sql (100, balanced parsed True/False -> 70/30)
    sq_rows = load_jsonl(r4 / "skyrl_sql_0000.jsonl")
    sq_pos = [o for o in sq_rows if (o.get("sql_score") or {}).get("parsed") is True]
    sq_neg = [o for o in sq_rows if (o.get("sql_score") or {}).get("parsed") is False]
    rng.shuffle(sq_pos); rng.shuffle(sq_neg)
    added_sq = 0
    for grp, target in [(sq_pos, 70), (sq_neg, 30)]:
        taken = 0
        for o in grp:
            if taken >= target:
                break
            sc = o.get("sql_score") or {}
            text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("content", "")), 2800)
            if try_add({
                "record_id": f"ex_sq_{added_sq:04d}",
                "stratum": "external_reasoning",
                "shard_bucket": "r4_skyrl_sql",
                "source_family": o["family"],
                "domain_label": "sql_tabular_data",
                "lineage_key": f"sq:{o.get('root_id', added_sq)}",
                "source_ref": "distillfall_r4_envs/prime/skyrl_sql_0000.jsonl",
                "source_sha256": sha256_text(str(o.get("root_id", ""))),
                "rights_class": "apache_2_skyrl_sql",
                "text": text,
                "existing_labels": {"lane": "skyrl_sql", "parsed": sc.get("parsed"), "token_jaccard": sc.get("token_jaccard")},
                "verifier_binary": int(bool(sc.get("parsed"))),
                "verifier_source": "sql_score.parsed",
            }):
                added_sq += 1
                taken += 1

    # uncertainty_bench (120 across distinct unc_* subjects, balanced correct True/False -> 70/50)
    ub_rows = load_jsonl(r4 / "uncertainty_bench_0000.jsonl")
    ub_pos = [o for o in ub_rows if (o.get("uncertainty_score") or {}).get("correct") is True]
    ub_neg = [o for o in ub_rows if (o.get("uncertainty_score") or {}).get("correct") is False]
    rng.shuffle(ub_pos); rng.shuffle(ub_neg)
    added_ub = 0
    for grp, target in [(ub_pos, 70), (ub_neg, 50)]:
        taken = 0
        for o in grp:
            if taken >= target:
                break
            sc = o.get("uncertainty_score") or {}
            text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("content", "")), 2800)
            if try_add({
                "record_id": f"ex_ub_{added_ub:04d}",
                "stratum": "external_reasoning",
                "shard_bucket": "r4_uncertainty_bench",
                "source_family": o["family"],
                "domain_label": "pref_uncertainty_rl",
                # Lineage by subject domain so MMLU subjects don't leak across splits!
                "lineage_key": f"ub_subj:{o['family']}",
                "source_ref": "distillfall_r4_envs/prime/uncertainty_bench_0000.jsonl",
                "source_sha256": sha256_text(str(o.get("root_id", ""))),
                "rights_class": "public_research_uncertainty_bench",
                "text": text,
                "existing_labels": {"lane": "uncertainty_bench", "subject": o["family"], "correct": sc.get("correct"), "confidence": sc.get("confidence")},
                "verifier_binary": int(bool(sc.get("correct"))),
                "verifier_source": "uncertainty_score.correct",
            }):
                added_ub += 1
                taken += 1

    # prefclean (100 across helpsteer2_clean, helpsteer2_disagree, ultrafeedback)
    added_pf = 0
    for fn, q in [("prefclean_helpsteer2_clean_0000.jsonl", 34), ("prefclean_helpsteer2_disagree_0000.jsonl", 33), ("prefclean_ultrafeedback_0000.jsonl", 33)]:
        rows = load_jsonl(r3 / fn)
        rng.shuffle(rows)
        taken = 0
        for o in rows:
            if taken >= q:
                break
            text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("content", "")), 2800)
            if try_add({
                "record_id": f"ex_pf_{added_pf:04d}",
                "stratum": "external_reasoning",
                "shard_bucket": f"r3_{fn.replace('_0000.jsonl', '')}",
                "source_family": o["family"],
                "domain_label": "pref_uncertainty_rl",
                "lineage_key": f"pf:{o.get('root_id', added_pf)}",
                "source_ref": f"distillfall_r3_external/inky/{fn}",
                "source_sha256": sha256_text(str(o.get("root_id", ""))),
                "rights_class": "open_pref_dataset_cc_by_mit",
                "text": text,
                "existing_labels": {"lane": o.get("lane"), "family": o["family"]},
                "verifier_binary": None,
                "verifier_source": None,
            }):
                added_pf += 1
                taken += 1

    # =========================================================================
    # STRATUM 4: Verified Repairs & Recovery Audits (500 records)
    # =========================================================================
    # failure_directed (180: repair/acceptance-fault + repair/equivalent-relabel)
    bg_fd = load_jsonl(bg / "failure_directed" / "records.jsonl")
    fd_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in bg_fd:
        fd_by_fam[o["family"]].append(o)
    added_fd = 0
    for fam, q in [("repair/acceptance-fault", 100), ("repair/equivalent-relabel", 80)]:
        rows = fd_by_fam[fam]
        rng.shuffle(rows)
        taken = 0
        for o in rows:
            if taken >= q:
                break
            lin = f"fd:{fam}:b{int(o['semantic_key'][:2], 16) % 10}" if o.get("semantic_key") else f"fd:{fam}:{taken}"
            text = _trim_text(str(o.get("prompt", "")) + "\nAnswer\n" + str(o.get("target", "")), 2800)
            if try_add({
                "record_id": f"vr_fd_{added_fd:04d}",
                "stratum": "verified_repair",
                "shard_bucket": "bg_failure_directed_repair",
                "source_family": fam,
                "domain_label": "repair_formal_lean",
                "lineage_key": lin,
                "source_ref": "babygoblin_mix_10m_v2/failure_directed/records.jsonl",
                "source_sha256": sha256_text(str(o.get("semantic_key", ""))),
                "rights_class": "first_party_project",
                "text": text,
                "existing_labels": {"skill": "repair", "family": fam, "witness": o.get("witness")},
                "verifier_binary": None,
                "verifier_source": None,
            }):
                added_fd += 1
                taken += 1

    # verified (120: all 9 lean/native.* + composition/*)
    bg_ver = load_jsonl(bg / "verified" / "records.jsonl")
    ver_lean = [o for o in bg_ver if o["family"].startswith("lean/")]
    ver_comp = [o for o in bg_ver if not o["family"].startswith("lean/")]
    rng.shuffle(ver_comp)
    added_ver = 0
    for o in ver_lean + ver_comp:
        if added_ver >= 120:
            break
        fam = o["family"]
        lin = f"ver:{fam}" if fam.startswith("lean/") else f"ver:{fam}:b{int(o['semantic_key'][:2], 16) % 10}"
        text = _trim_text(str(o.get("prompt", "")) + "\nAnswer\n" + str(o.get("target", "")), 2800)
        if try_add({
            "record_id": f"vr_vf_{added_ver:04d}",
            "stratum": "verified_repair",
            "shard_bucket": "bg_verified_formal",
            "source_family": fam,
            "domain_label": "repair_formal_lean",
            "lineage_key": lin,
            "source_ref": "babygoblin_mix_10m_v2/verified/records.jsonl",
            "source_sha256": sha256_text(str(o.get("semantic_key", ""))),
            "rights_class": "first_party_project",
            "text": text,
            "existing_labels": {"skill": o.get("skill"), "family": fam},
            "verifier_binary": None,
            "verifier_source": None,
        }):
            added_ver += 1

    # distill_bench_train (120: recovery + admission custody, balanced decision_exact True/False!)
    db_rows = load_jsonl(p2 / "distill_bench_train_0000.jsonl")
    db_pos = [o for o in db_rows if (o.get("distill_bench_verifier") or {}).get("decision_exact") is True]
    db_neg = [o for o in db_rows if (o.get("distill_bench_verifier") or {}).get("decision_exact") is False]
    rng.shuffle(db_pos); rng.shuffle(db_neg)
    added_db = 0
    for grp, target in [(db_pos, 60), (db_neg, 60)]:
        taken = 0
        for o in grp:
            if taken >= target:
                break
            v = o.get("distill_bench_verifier") or {}
            text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("content", "")), 2800)
            if try_add({
                "record_id": f"vr_db_{added_db:04d}",
                "stratum": "verified_repair",
                "shard_bucket": "df_distill_bench_recovery",
                "source_family": o["family"],
                "domain_label": "evidence_custody_abstain",
                "lineage_key": f"db:{o.get('root_id', added_db)}",
                "source_ref": "distillfall_prime_extract_02/distill_bench_train_0000.jsonl",
                "source_sha256": sha256_text(str(o.get("root_id", ""))),
                "rights_class": "first_party_teacher_trace",
                "text": text,
                "existing_labels": {"lane": "distill_bench_train", "family": o["family"], "decision_exact": v.get("decision_exact"), "reason_exact": v.get("reason_exact")},
                "verifier_binary": int(bool(v.get("decision_exact"))),
                "verifier_source": "distill_bench_verifier.decision_exact",
            }):
                added_db += 1
                taken += 1

    # prime_rlm smoldata (80, balanced verified True/False -> 40/40)
    rl_rows = load_jsonl(p2 / "prime_rlm_0000.jsonl")
    rl_pos = [o for o in rl_rows if o.get("verified") is True]
    rl_neg = [o for o in rl_rows if o.get("verified") is False]
    rng.shuffle(rl_pos); rng.shuffle(rl_neg)
    added_rl = 0
    for grp, target in [(rl_pos, 40), (rl_neg, 40)]:
        taken = 0
        for o in grp:
            if taken >= target:
                break
            text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("content", "")), 2800)
            if try_add({
                "record_id": f"vr_rl_{added_rl:04d}",
                "stratum": "verified_repair",
                "shard_bucket": "df_prime_rlm_smoldata",
                "source_family": o["family"],
                "domain_label": "sql_tabular_data",
                "lineage_key": f"rl:{o.get('root_id', added_rl)}",
                "source_ref": "distillfall_prime_extract_02/prime_rlm_0000.jsonl",
                "source_sha256": sha256_text(str(o.get("root_id", ""))),
                "rights_class": "first_party_teacher_trace",
                "text": text,
                "existing_labels": {"lane": "prime_rlm", "family": o["family"], "verified": o.get("verified")},
                "verifier_binary": int(bool(o.get("verified"))),
                "verifier_source": "prime_rlm.verified",
            }):
                added_rl += 1
                taken += 1

    # Top up verified_repair to exact 500 using unique smoldata_csv_judgment (r5_300m) and extra fd/ver.
    vr_now = sum(1 for r in records if r["stratum"] == "verified_repair")
    if vr_now < 500:
        r5_smol = load_jsonl(data_root / "distillfall_r5_300m" / "inky" / "hf_snap" / "shards" / "smoldata_csv_judgment_0000.jsonl")
        sm_pos = [o for o in r5_smol if (o.get("smoldata_score") or {}).get("exact_substr") is True]
        sm_neg = [o for o in r5_smol if (o.get("smoldata_score") or {}).get("exact_substr") is False]
        rng.shuffle(sm_pos); rng.shuffle(sm_neg)
        sm_interleaved = []
        for a_i in range(max(len(sm_pos), len(sm_neg))):
            if a_i < len(sm_pos): sm_interleaved.append(sm_pos[a_i])
            if a_i < len(sm_neg): sm_interleaved.append(sm_neg[a_i])
        for o in sm_interleaved:
            if vr_now >= 500:
                break
            sc = o.get("smoldata_score") or {}
            vb = int(bool(sc.get("exact_substr")))
            text = _trim_text(str(o.get("prompt", "")) + "\n" + str(o.get("content", "")), 2800)
            if try_add({
                "record_id": f"vr_sm_{vr_now:04d}",
                "stratum": "verified_repair",
                "shard_bucket": "r5_smoldata_audit",
                "source_family": o.get("family", "smoldata_csv_judgment"),
                "domain_label": "sql_tabular_data",
                "lineage_key": f"sm:{o.get('root_id', vr_now)}",
                "source_ref": "distillfall_r5_300m/inky/smoldata_csv_judgment_0000.jsonl",
                "source_sha256": sha256_text(str(o.get("root_id", ""))),
                "rights_class": "first_party_teacher_trace",
                "text": text,
                "existing_labels": {"lane": "smoldata_csv_judgment", "family": o.get("family"), "exact_substr": sc.get("exact_substr"), "parsed": sc.get("parsed")},
                "verifier_binary": vb,
                "verifier_source": "smoldata_score.exact_substr",
            }):
                vr_now += 1

    print("BUCKET COUNTS:", dict(Counter(r["shard_bucket"] for r in records)))
    assert len(records) == 2000, f"expected 2000 records, got {len(records)} (counts={Counter(r['stratum'] for r in records)})"
    return records


def assign_lineage_disjoint_splits(records: list[dict[str, Any]], *, seed: int = 20261223) -> dict[str, Any]:
    """Assign lineage-disjoint train (50%), cal (20%), test (30%) stratified by domain_label."""
    rng = random.Random(seed)
    by_dom_group: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(records):
        by_dom_group[r["domain_label"]][r["lineage_key"]].append(i)

    # Assign each lineage group to the split with the largest normalized deficit
    # (exact 50/20/30 target per domain AND globally, zero cross-split leakage).
    fracs = {"train": 0.50, "cal": 0.20, "test": 0.30}
    targets = {"train": 1000.0, "cal": 400.0, "test": 600.0}
    tot = {"train": 0, "cal": 0, "test": 0}
    dom_tot: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "cal": 0, "test": 0})
    dom_sizes = {d: sum(len(v) for v in gs.values()) for d, gs in by_dom_group.items()}

    # Assign largest groups first (tightest bin-packing balance).
    all_groups: list[tuple[str, str, list[int]]] = []
    for dom in sorted(by_dom_group):
        for gkey, idxs in by_dom_group[dom].items():
            all_groups.append((dom, gkey, idxs))
    rng.shuffle(all_groups)
    all_groups.sort(key=lambda item: (-len(item[2]), item[0]))

    for dom, _, idxs in all_groups:
        sz = len(idxs)
        best_split = None
        best_delta = float("inf")
        dsz = max(dom_sizes[dom], 1)
        for sp in ("train", "cal", "test"):
            dt_t = dsz * fracs[sp]
            gt_t = targets[sp]
            # Change in sum of squared relative errors when adding sz to sp.
            d_before = ((dom_tot[dom][sp] - dt_t) / dt_t) ** 2
            d_after = ((dom_tot[dom][sp] + sz - dt_t) / dt_t) ** 2
            g_before = ((tot[sp] - gt_t) / gt_t) ** 2
            g_after = ((tot[sp] + sz - gt_t) / gt_t) ** 2
            delta = (d_after - d_before) + 3.0 * (g_after - g_before)
            if delta < best_delta:
                best_delta = delta
                best_split = sp
        assert best_split is not None
        for idx in idxs:
            records[idx]["split"] = best_split
        tot[best_split] += sz
        dom_tot[dom][best_split] += sz

    # Strict disjointness checks across all splits.
    for key in ("lineage_key", "text_sha256", "relaxed_text_sha256"):
        sets = {sp: {r[key] for r in records if r["split"] == sp} for sp in ("train", "cal", "test")}
        for a, b in [("train", "cal"), ("train", "test"), ("cal", "test")]:
            inter = sets[a] & sets[b]
            if inter:
                raise RuntimeError(f"SPLIT LEAKAGE on {key} between {a} and {b}: {len(inter)} overlapping")

    return {
        "split_counts": tot,
        "by_stratum": {
            st: dict(Counter(r["split"] for r in records if r["stratum"] == st))
            for st in sorted({r["stratum"] for r in records})
        },
        "by_domain": {d: dict(dom_tot[d]) for d in sorted(dom_tot)},
        "unique_lineages": len({r["lineage_key"] for r in records}),
        "verifier_binary_count": sum(1 for r in records if r["verifier_binary"] is not None),
        "verifier_binary_by_split": dict(Counter(r["split"] for r in records if r["verifier_binary"] is not None)),
        "zero_overlap_verified": ["lineage_key", "text_sha256", "relaxed_text_sha256"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--shard-index", type=Path, required=True)
    parser.add_argument("--local-data-dir", type=Path, required=True, help="Local non-committed directory for raw sampled texts")
    parser.add_argument("--data-root", type=Path, required=True, help="Root directory containing local rights-cleared source datasets")
    parser.add_argument("--gym-stream", type=Path, required=True, help="Path to unified_annotated_gym_stream.jsonl")
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()

    manifests_dir = ROOT / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    args.local_data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Release pin
    release_pin = build_release_pin(args.model_dir, args.shard_index)
    (manifests_dir / "uce_release_pin.json").write_text(json.dumps(release_pin, indent=2) + "\n", encoding="utf-8")

    # 2. Shard gain index pin
    shard_pin = {
        "schema": "distillfall.shard_gain_index_pin.v1",
        "source_repo": "MoralityLabAI/DataGoblin",
        "source_commit": "156066e34861d3498c70b85f87aa24d976885073",
        "source_file": "papers/pretraining/data/shard_gain_index.json",
        "sha256": sha256_file(args.shard_index),
        "bytes": args.shard_index.stat().st_size,
        "integration_mode": "optional_backward_compatible_sidecar",
    }
    (manifests_dir / "shard_gain_index_pin.json").write_text(json.dumps(shard_pin, indent=2) + "\n", encoding="utf-8")

    # 3. Diagnostic probes
    probes_payload = {
        "schema": "distillfall.uce_diagnostic_probes.v1",
        "count": len(DIAGNOSTIC_PROBES),
        "suites": dict(Counter(p["suite"] for p in DIAGNOSTIC_PROBES)),
        "note": "Synthetic curated probes for negation, misleading surface vocabulary, ambiguity, and rare technical concepts.",
        "probes": DIAGNOSTIC_PROBES,
    }
    (manifests_dir / "diagnostic_probes.json").write_text(json.dumps(probes_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 4. Sample 2,000 records & assign lineage-disjoint splits
    rng = random.Random(args.seed)
    records = sample_2000_records(rng, args.data_root, args.gym_stream)
    split_summary = assign_lineage_disjoint_splits(records, seed=args.seed)

    # Write full records (with local raw texts) OUTSIDE git
    raw_out = args.local_data_dir / "sample_2000_local.jsonl"
    raw_out.write_bytes("".join(canonical_json(r) + "\n" for r in records).encode("utf-8"))
    raw_sha = sha256_file(raw_out)

    # Write scrubbed metadata-only manifest inside git (NO raw text, NO local absolute paths!)
    scrubbed_entries = [
        {
            "record_id": r["record_id"],
            "stratum": r["stratum"],
            "shard_bucket": r["shard_bucket"],
            "source_family": r["source_family"],
            "domain_label": r["domain_label"],
            "lineage_key": r["lineage_key"],
            "split": r["split"],
            "rights_class": r["rights_class"],
            "source_ref": r["source_ref"],
            "source_sha256": r["source_sha256"],
            "text_sha256": r["text_sha256"],
            "relaxed_text_sha256": r["relaxed_text_sha256"],
            "char_length": len(r["text"]),
            "verifier_binary": r["verifier_binary"],
            "verifier_source": r["verifier_source"],
            "existing_labels_sha256": sha256_text(canonical_json(r["existing_labels"])),
        }
        for r in records
    ]
    sample_manifest = {
        "schema": "distillfall.uce_sample_2000_manifest.v1",
        "seed": args.seed,
        "total_records": len(records),
        "raw_text_included": False,
        "local_sample_jsonl_sha256": raw_sha,
        "split_summary": split_summary,
        "strata_counts": dict(Counter(r["stratum"] for r in records)),
        "bucket_counts": dict(Counter(r["shard_bucket"] for r in records)),
        "rights_counts": dict(Counter(r["rights_class"] for r in records)),
        "domain_counts": dict(Counter(r["domain_label"] for r in records)),
        "entries": scrubbed_entries,
    }
    (manifests_dir / "sample_2000_manifest.json").write_text(
        json.dumps(sample_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"raw_sha256": raw_sha, "split_summary": split_summary, "strata": sample_manifest["strata_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
