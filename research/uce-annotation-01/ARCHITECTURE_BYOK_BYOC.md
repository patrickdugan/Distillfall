# Incremental Corpus Index Architecture for 1,000–2,000 Opt-In BYOK/BYOC Researchers

Status: **Design proposal & local prototype (`src/uce_adapter/corpus_index.py`)**. No external upload service is deployed, and no private traces or keys leave contributor machines.

## 1. Design Principles

1. **Local-first tagging (zero raw trace egress).** Each contributor runs the pinned Apache-2.0 `klpeng/uce-gemma` encoder (`318.92M` params, `807 MB`, `0 MiB` GPU VRAM on CPU) locally inside their own BYOK/BYOC workspace. Raw traces, prompts, tool logs, API keys, and local paths stay on disk inside the contributor's machine.
2. **User-reviewed export manifests.** Nothing leaves a contributor machine automatically. Exporting produces a canonical, hash-pinned `distillfall.byok_export_manifest.v1` JSONL/JSON bundle with `reviewer_confirmed: true`, `raw_text_included: false`, `secrets_scan_passed: true`, `revocable: true`, and per-entry `certifies_nothing: true`.
3. **Fail-closed secret/PII screening.** Before manifest signing (`manifest_sha256`), `scan_for_secrets()` rejects API tokens (`hf_`, `sk-`, `ghp_`, `github_pat_`, `AKIA`, `AIza`), PEM private keys, `Authorization: Bearer` headers, OS user paths (`C:\Users\...`, `/home/...`), and email addresses.
4. **Strict non-certification.** Sparse concept vectors support discovery, deduplication, balance auditing, and candidate sampling. They **never** certify correctness, rights, safety, or provenance — executable verifiers and out-of-band human review custody (matching `distillfall.py`) own admission.
5. **Backward-compatible & optional.** Existing `DataGoblin` `shard_gain_index.json` and `MyLittlePreTrain` manifests remain untouched; UCE profiles attach strictly via optional `distillfall.shard_uce_sidecar.v1` files.

## 2. End-to-End Architecture

```mermaid
flowchart LR
  A["Contributor Local Data\n(raw text, keys stay local)"] --> B["Local UCE-Gemma Adapter\n(chunk + exact offsets + digests)"]
  B --> C["Local Annotation Sidecar\n(distillfall.uce_annotation.v1)"]
  C --> D["Secret/PII Scanner\n& Human Review Gate"]
  D --> E["Signed Export Manifest\n(hashes + u8 sparse top-128 + ACL)"]
  E --> F["Ingest & Dedup Layer\n(SHA-256 + relaxed + SimHash LSH)"]
  F --> G["Sharded Sparse Inverted Index\n(posting lists + tombstones + ACLs)"]
  G --> H["ACL-Filtered Concept Query\n& Aggregate Histogram API"]
```

### Data Boundary: What Stays Local vs. What May Be Exported

| Artifact | Stays Local | Opt-In Export Manifest |
|---|:---:|:---:|
| Raw documents / traces / prompts / tool outputs | Yes | **Forbidden (`raw_text_included: false`)** |
| API keys (`BYOK`), HF/GitHub tokens, cloud creds (`BYOC`) | Yes | **Blocked (fail-closed regex + entropy)** |
| Host filesystem paths & emails | Yes | **Blocked** |
| Existing verified labels & raw verifier receipts | Yes | Optional aggregate summary only |
| Exact `doc_sha256`, `relaxed_text_sha256`, `simhash64_hex` | Yes | Yes (dedup + split-leakage barrier) |
| Salted/hashed `lineage_group_hash` | Yes | Yes (union-find group isolation) |
| `concept_ids` (`<=128`) + `quantized_scores_u8` (`0..255`) | Yes | Yes (`~1.0–1.5 KB` JSON, `~250–420 B` compressed binary) |
| `access_rights` (`visibility`, `license_tag`, `allowed_tenants`, `consent_epoch`, `revocable: true`) | Yes | Yes |

> **Security caveat on hashes & sparse vectors:** Concept vectors and unkeyed SHA-256 hashes of short/low-entropy texts can leak topic presence or allow dictionary guessing. High-sensitivity contributors should keep `visibility: "private_local"` or export only salted HMAC digests (`HMAC-SHA256(contributor_secret, ...)`) and aggregated shard histograms with differential-privacy noise or minimum cell-size suppression (`k >= 10` docs).

## 3. Multi-Layer Deduplication & Lineage Isolation

1. **Exact dedup:** `doc_sha256` (UTF-8 exact match) scoped globally for non-revoked corpus counting while preserving `UNIQUE(contributor_id, doc_sha256)` idempotency on re-ingest.
2. **Relaxed-text dedup:** Unicode NFC + casefold + collapse non-word runs to single space, matching the UCE model card Section 3.1.
3. **Near-duplicate detection:** 64-bit token SimHash partitioned into four 16-bit LSH bands (`simhash_bands`). Any pair with Hamming distance `<= 3` is guaranteed to collide in at least one band. Duplicates are retained as metadata rows (`is_duplicate = 1`) for auditability but excluded from posting lists so they do not inflate concept prevalence.
4. **Lineage union-find barrier:** `lineage_group_hash` links documents originating from the same book, repository, root task, or conversation so consortium train/cal/test splits never leak across contributors. (Contributors using a shared consortium salt can detect cross-contributor duplicate lineages without sharing raw text.)

## 4. Incremental Sparse Inverted Index & Revocation

- **Model-version partitioning:** Every posting partition is keyed by `(model_repo, model_revision, labels_sha256)`. Because UCE column IDs are release-specific, cross-version comparisons must join through `previous_ids.csv` / `original_concept_id` — never mix different revisions inside one posting shard.
- **Append-only WAL segments + periodic compaction:**
  - Prototype (`IncrementalCorpusIndex`) uses SQLite WAL (`docs`, `simhash_bands`, `postings` indexed by `(concept_id, q_score DESC)`).
  - Production scale (`10M–200M` docs) replaces SQLite `postings` with immutable columnar posting segments (delta-encoded `doc_id` varints + quantized `u8` scores + Roaring bitmaps per `concept_id` for fast `active > threshold` boolean intersections), compacted asynchronously by concept-ID range (e.g. 64 shards of `~1,000` concepts each).
- **Revocation / right-to-be-forgotten:**
  - Each manifest includes `consent_epoch` and optional `revoked_doc_digests`.
  - Soft delete sets `is_revoked = 1` immediately (O(1), hides docs from all queries and aggregates within milliseconds); background compaction physically purges tombstoned `doc_id`s from posting segments and LSH bands within the agreed SLA.
  - Note: if a duplicate doc was uploaded by Contributor A (`live`) and later by Contributor B (`is_duplicate = 1`), revoking A must promote B's copy *only if* B has valid active rights.

## 5. Contributor-Specific Access Rights (ACL Enforcement)

Four visibility tiers enforced on **every** query (`query_concepts`) before returning any match:

- `private_local`: never exported; local queries only.
- `consortium_aggregate`: contributes only to `k`-anonymized aggregate histograms/co-occurrence stats (no per-doc posting hit exposed to peers).
- `acl_shared`: queryable only by the owning `contributor_id` or tenants explicitly listed in `allowed_tenants`.
- `public_cc_by`: queryable by any authenticated consortium member under the declared `license_tag`.

Purpose binding is enforced independently via `allow_retrieval` and `allow_training`: a contributor may permit retrieval/gap discovery while prohibiting training inclusion (`allow_training: false`).

## 6. Capacity & Cost Sizing (1,000–2,000 Contributors)

Assumptions: `avg_nnz_stored = 128`, raw posting = `6 B` (`u32 doc_id + u8 score + u8 flags` or delta-varint equivalent), compression ratio `0.55`, metadata = `144 B/doc`.

| Contributors | Docs / Contributor | Total Docs | Raw Postings (GiB) | Compressed Postings (GiB) | Metadata (GiB) | Total Index (GiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 10,000 | 10,000,000 | 7.15 | 3.93 | 1.34 | **5.28** |
| 1,000 | 50,000 | 50,000,000 | 35.76 | 19.67 | 6.71 | **26.38** |
| 2,000 | 50,000 | 100,000,000 | 71.53 | 39.34 | 13.41 | **52.75** |
| 2,000 | 100,000 | 200,000,000 | 143.05 | 78.68 | 26.82 | **105.50** |

Measured prototype overhead (SQLite with uncompacted B-tree indexes on 2,000 real docs) is reported in `results/byok_index_benchmark.json`. Notice that even `2,000 × 50k = 100M` documents fits on a **single NVMe drive (`~53 GiB` compressed)**, while encoding stays fully distributed across contributors' own CPUs/GPUs (`0` centralized inference bill).

## 7. Governance & Abuse Protections

- **No silent auto-contribution:** Every export requires explicit contributor confirmation (`reviewer_confirmed: true`) and an auditable `consent_epoch`.
- **Concept-poisoning defense:** Concept histograms weight each contributor's share separately (macro average across contributors alongside micro doc counts) so one noisy/adversarial contributor cannot skew consortium-wide rare-concept discovery.
- **No external calls:** Ingestion, dedup, ACL checks, and queries run completely offline/self-hosted with zero third-party LLM or embedding API dependency.
