"""Prototype local incremental corpus index for 1,000-2,000 opt-in BYOK/BYOC researchers.

Features:
- Local-only tagging, fail-closed secret/key/path scanner before export.
- Multi-layer deduplication: exact SHA-256, relaxed-text SHA-256, 64-bit SimHash (4x16-bit bands).
- User-reviewed export manifests (raw_text_included=False, revocable=True, certifies_nothing=True).
- SQLite-backed sharded sparse inverted index with contributor ACL enforcement and tombstones.
- Storage/throughput sizing estimator for 1,000-2,000 contributors.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from .schema import (
    BYOK_MANIFEST_SCHEMA,
    sha256_json,
    sha256_text,
    validate_byok_manifest,
)

# Fail-closed scanner for API keys, private keys, emails, and host-specific absolute paths.
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_fine_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("bearer_header", re.compile(r"Authorization\s*:\s*Bearer\s+[A-Za-z0-9._-]{16,}", re.I)),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+")),
    ("unix_home_path", re.compile(r"/home/[a-zA-Z0-9._-]+/")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
]


def scan_for_secrets(payload: Any) -> list[str]:
    """Return list of secret/PII pattern names found in serialized payload (empty = clean)."""
    text = payload if isinstance(payload, str) else repr(payload)
    hits: list[str] = []
    for name, pat in SECRET_PATTERNS:
        if pat.search(text):
            hits.append(name)
    return hits


def relaxed_text_key(text: str) -> str:
    """Relaxed deduplication key matching UCE model card Section 3.1."""
    norm = unicodedata.normalize("NFC", text).casefold()
    norm = re.sub(r"\W+", " ", norm).strip()
    return norm


def simhash64(text: str) -> int:
    """64-bit token SimHash for local near-duplicate band indexing."""
    tokens = re.findall(r"\w+", relaxed_text_key(text))
    if not tokens:
        return 0
    acc = [0] * 64
    for tok in tokens:
        # 8-byte BLAKE2b digest gives deterministic cross-platform hash.
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
        for b in range(64):
            acc[b] += 1 if ((h >> b) & 1) else -1
    out = 0
    for b in range(64):
        if acc[b] > 0:
            out |= 1 << b
    return out


def simhash_bands(val: int) -> list[int]:
    """Four 16-bit LSH bands (guaranteed hit if Hamming distance <= 3)."""
    return [(val >> (16 * i)) & 0xFFFF for i in range(4)]


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def build_export_manifest(
    *,
    contributor_id: str,
    consent_epoch: int,
    reviewer_confirmed: bool,
    model_repo: str,
    model_revision: str,
    labels_sha256: str,
    access_rights: dict[str, Any],
    local_items: Sequence[dict[str, Any]],
    revoked_doc_digests: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a scrubbed, user-reviewed export manifest with NO raw text or secrets.

    Each local item requires: `text`, `lineage_key`, `token_count`, `concept_ids`, `scores`.
    """
    if not reviewer_confirmed:
        raise PermissionError("contributor must explicitly review and confirm export before building manifest")
    # Fail closed if contributor passed raw secret-like metadata in access_rights or contributor_id.
    meta_hits = scan_for_secrets({"contributor_id": contributor_id, "access_rights": access_rights})
    if meta_hits:
        raise ValueError(f"secret/PII pattern blocked in export metadata: {meta_hits}")

    entries = []
    for item in local_items:
        text = item["text"]
        # Do NOT include raw text — only hashes, quantized sparse vectors, and token count.
        doc_sha = sha256_text(text)
        rel_sha = sha256_text(relaxed_text_key(text))
        sh = simhash64(text)
        lin_sha = sha256_text(str(item["lineage_key"]))
        cids = [int(c) for c in item["concept_ids"][:128]]
        q_scores = [int(max(0, min(255, round(float(s) * 255.0)))) for s in item["scores"][:128]]
        # Sort canonically by concept_id.
        pairs = sorted(zip(cids, q_scores), key=lambda kv: kv[0])
        entries.append({
            "doc_sha256": doc_sha,
            "relaxed_text_sha256": rel_sha,
            "simhash64_hex": f"{sh:016x}",
            "lineage_group_hash": lin_sha,
            "token_count": int(item["token_count"]),
            "concept_ids": [c for c, _ in pairs],
            "quantized_scores_u8": [q for _, q in pairs],
            "certifies_nothing": True,
        })

    payload: dict[str, Any] = {
        "schema": BYOK_MANIFEST_SCHEMA,
        "contributor_id": contributor_id,
        "consent_epoch": int(consent_epoch),
        "reviewer_confirmed": True,
        "raw_text_included": False,
        "secrets_scan_passed": True,
        "model_repo": model_repo,
        "model_revision": model_revision,
        "labels_sha256": labels_sha256,
        "access_rights": {
            "visibility": str(access_rights["visibility"]),
            "license_tag": str(access_rights["license_tag"]),
            "allowed_tenants": sorted(set(str(t) for t in access_rights.get("allowed_tenants", []))),
            "allow_training": bool(access_rights["allow_training"]),
            "allow_retrieval": bool(access_rights["allow_retrieval"]),
            "revocable": True,
        },
        "revoked_doc_digests": sorted(set(revoked_doc_digests)),
        "entries": entries,
    }
    secret_hits = scan_for_secrets(payload)
    if secret_hits:
        raise ValueError(f"secret/PII pattern blocked in export manifest: {secret_hits}")
    payload["manifest_sha256"] = sha256_json(payload)
    validate_byok_manifest(payload)
    return payload


class IncrementalCorpusIndex:
    """SQLite-backed incremental sparse concept index with dedup, ACLs, and tombstones."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA journal_mode=WAL") if str(db_path) != ":memory:" else None
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS docs (
                doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                contributor_id TEXT NOT NULL,
                consent_epoch INTEGER NOT NULL,
                doc_sha256 TEXT NOT NULL,
                relaxed_text_sha256 TEXT NOT NULL,
                simhash64_hex TEXT NOT NULL,
                lineage_group_hash TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                visibility TEXT NOT NULL,
                allowed_tenants TEXT NOT NULL,
                license_tag TEXT NOT NULL,
                allow_training INTEGER NOT NULL,
                allow_retrieval INTEGER NOT NULL,
                is_revoked INTEGER NOT NULL DEFAULT 0,
                is_duplicate INTEGER NOT NULL DEFAULT 0,
                UNIQUE(contributor_id, doc_sha256)
            );
            CREATE INDEX IF NOT EXISTS idx_docs_sha ON docs(doc_sha256);
            CREATE INDEX IF NOT EXISTS idx_docs_rel ON docs(relaxed_text_sha256);
            CREATE TABLE IF NOT EXISTS simhash_bands (
                band_idx INTEGER NOT NULL,
                band_val INTEGER NOT NULL,
                doc_id INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_sh_band ON simhash_bands(band_idx, band_val);
            CREATE TABLE IF NOT EXISTS postings (
                concept_id INTEGER NOT NULL,
                doc_id INTEGER NOT NULL,
                q_score INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_post_concept ON postings(concept_id, q_score DESC);
            CREATE INDEX IF NOT EXISTS idx_post_doc ON postings(doc_id);
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def _is_near_dup(self, simhash_int: int, max_hamming: int = 3) -> bool:
        bands = simhash_bands(simhash_int)
        seen: set[int] = set()
        for bi, bv in enumerate(bands):
            rows = self.conn.execute(
                """
                SELECT d.doc_id, d.simhash64_hex
                FROM simhash_bands sb JOIN docs d ON d.doc_id = sb.doc_id
                WHERE sb.band_idx = ? AND sb.band_val = ? AND d.is_revoked = 0 AND d.is_duplicate = 0
                """,
                (bi, bv),
            ).fetchall()
            for did, sh_hex in rows:
                if did in seen:
                    continue
                seen.add(did)
                if hamming_distance(simhash_int, int(sh_hex, 16)) <= max_hamming:
                    return True
        return False

    def ingest_manifest(self, manifest: dict[str, Any], *, near_dup_hamming: int = 3) -> dict[str, int]:
        validate_byok_manifest(manifest)
        cid = manifest["contributor_id"]
        epoch = manifest["consent_epoch"]
        ar = manifest["access_rights"]
        tenants_csv = ",".join(ar["allowed_tenants"])
        stats = {"inserted": 0, "exact_dup": 0, "near_dup": 0, "revoked": 0, "skipped_existing": 0}

        # Apply revocations scoped strictly to this contributor.
        for rsha in manifest.get("revoked_doc_digests", []):
            cur = self.conn.execute(
                "UPDATE docs SET is_revoked = 1 WHERE contributor_id = ? AND doc_sha256 = ? AND is_revoked = 0",
                (cid, rsha),
            )
            stats["revoked"] += cur.rowcount

        for e in manifest["entries"]:
            exists = self.conn.execute(
                "SELECT 1 FROM docs WHERE contributor_id = ? AND doc_sha256 = ?",
                (cid, e["doc_sha256"]),
            ).fetchone()
            if exists:
                stats["skipped_existing"] += 1
                continue

            dup_exact = self.conn.execute(
                "SELECT 1 FROM docs WHERE (doc_sha256 = ? OR relaxed_text_sha256 = ?) AND is_revoked = 0 AND is_duplicate = 0",
                (e["doc_sha256"], e["relaxed_text_sha256"]),
            ).fetchone()
            sh_int = int(e["simhash64_hex"], 16)
            is_dup = 0
            if dup_exact:
                is_dup = 1
                stats["exact_dup"] += 1
            elif self._is_near_dup(sh_int, max_hamming=near_dup_hamming):
                is_dup = 1
                stats["near_dup"] += 1

            cur = self.conn.execute(
                """
                INSERT INTO docs (
                    contributor_id, consent_epoch, doc_sha256, relaxed_text_sha256,
                    simhash64_hex, lineage_group_hash, token_count, visibility,
                    allowed_tenants, license_tag, allow_training, allow_retrieval,
                    is_revoked, is_duplicate
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    cid, epoch, e["doc_sha256"], e["relaxed_text_sha256"],
                    e["simhash64_hex"], e["lineage_group_hash"], e["token_count"],
                    ar["visibility"], tenants_csv, ar["license_tag"],
                    int(ar["allow_training"]), int(ar["allow_retrieval"]), is_dup,
                ),
            )
            did = cur.lastrowid
            if is_dup == 0:
                self.conn.executemany(
                    "INSERT INTO simhash_bands (band_idx, band_val, doc_id) VALUES (?, ?, ?)",
                    [(bi, bv, did) for bi, bv in enumerate(simhash_bands(sh_int))],
                )
                self.conn.executemany(
                    "INSERT INTO postings (concept_id, doc_id, q_score) VALUES (?, ?, ?)",
                    [(c, did, q) for c, q in zip(e["concept_ids"], e["quantized_scores_u8"])],
                )
            stats["inserted"] += 1
        self.conn.commit()
        return stats

    def revoke_contributor(self, contributor_id: str) -> int:
        cur = self.conn.execute(
            "UPDATE docs SET is_revoked = 1 WHERE contributor_id = ? AND is_revoked = 0",
            (contributor_id,),
        )
        self.conn.commit()
        return cur.rowcount

    def query_concepts(
        self,
        concept_ids: Sequence[int],
        *,
        requester_tenant: str,
        purpose: str = "retrieval",
        min_q_score: int = 235,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """ACL-enforced sparse concept query. Never exposes revoked or unauthorized docs."""
        if not concept_ids:
            return []
        placeholders = ",".join("?" for _ in concept_ids)
        purpose_col = "allow_training" if purpose == "training" else "allow_retrieval"
        rows = self.conn.execute(
            f"""
            SELECT d.doc_id, d.contributor_id, d.doc_sha256, d.visibility, d.allowed_tenants,
                   d.license_tag, d.lineage_group_hash, p.concept_id, p.q_score
            FROM postings p
            JOIN docs d ON d.doc_id = p.doc_id
            WHERE p.concept_id IN ({placeholders})
              AND p.q_score >= ?
              AND d.is_revoked = 0
              AND d.is_duplicate = 0
              AND d.{purpose_col} = 1
            """,
            (*[int(c) for c in concept_ids], int(min_q_score)),
        ).fetchall()

        agg: dict[int, dict[str, Any]] = {}
        for did, owner, sha, vis, tenants_csv, lic, lin, cid, q in rows:
            tenants = set(t for t in tenants_csv.split(",") if t)
            allowed = (
                vis == "public_cc_by"
                or owner == requester_tenant
                or (vis == "acl_shared" and requester_tenant in tenants)
            )
            if not allowed:
                continue
            entry = agg.setdefault(
                did,
                {
                    "doc_id": did,
                    "contributor_id": owner,
                    "doc_sha256": sha,
                    "visibility": vis,
                    "license_tag": lic,
                    "lineage_group_hash": lin,
                    "matched_concepts": [],
                    "score_sum": 0.0,
                },
            )
            entry["matched_concepts"].append(cid)
            entry["score_sum"] += q / 255.0

        ranked = sorted(agg.values(), key=lambda r: (-len(r["matched_concepts"]), -r["score_sum"], r["doc_id"]))
        return ranked[:limit]

    def summary_stats(self) -> dict[str, int]:
        tot = self.conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
        live = self.conn.execute("SELECT COUNT(*) FROM docs WHERE is_revoked = 0 AND is_duplicate = 0").fetchone()[0]
        dup = self.conn.execute("SELECT COUNT(*) FROM docs WHERE is_duplicate = 1").fetchone()[0]
        rev = self.conn.execute("SELECT COUNT(*) FROM docs WHERE is_revoked = 1").fetchone()[0]
        post = self.conn.execute("SELECT COUNT(*) FROM postings").fetchone()[0]
        return {"total_docs": tot, "live_unique_docs": live, "duplicates": dup, "revoked": rev, "postings": post}


def estimate_scale_footprint(
    n_contributors: int,
    docs_per_contributor: int,
    *,
    avg_nnz_stored: int = 128,
    bytes_per_posting_raw: int = 6,
    compression_ratio: float = 0.55,
    metadata_bytes_per_doc: int = 144,
) -> dict[str, Any]:
    """Back-of-envelope storage budget for 1,000-2,000 opt-in BYOK/BYOC researchers."""
    total_docs = n_contributors * docs_per_contributor
    raw_postings_bytes = total_docs * avg_nnz_stored * bytes_per_posting_raw
    compressed_postings_bytes = int(raw_postings_bytes * compression_ratio)
    meta_bytes = total_docs * metadata_bytes_per_doc
    total_compressed_gb = (compressed_postings_bytes + meta_bytes) / (1024 ** 3)
    return {
        "n_contributors": n_contributors,
        "docs_per_contributor": docs_per_contributor,
        "total_docs": total_docs,
        "raw_postings_gb": round(raw_postings_bytes / (1024 ** 3), 2),
        "compressed_postings_gb": round(compressed_postings_bytes / (1024 ** 3), 2),
        "metadata_gb": round(meta_bytes / (1024 ** 3), 2),
        "total_index_gb": round(total_compressed_gb, 2),
        "assumptions": {
            "avg_nnz_stored": avg_nnz_stored,
            "bytes_per_posting_raw": bytes_per_posting_raw,
            "compression_ratio": compression_ratio,
            "metadata_bytes_per_doc": metadata_bytes_per_doc,
        },
    }
