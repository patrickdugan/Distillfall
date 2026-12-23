"""Offline unit tests for UCE annotation adapter, schemas, shard sidecars, and BYOK index.

Zero network calls, zero model downloads, zero GPU usage.
Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uce_adapter.adapter import UCEAnnotationAdapter, pool_chunk_concepts, split_text_with_offsets  # noqa: E402
from uce_adapter.baselines import apply_temperature, expected_calibration_error, fit_temperature_scaling  # noqa: E402
from uce_adapter.corpus_index import (  # noqa: E402
    IncrementalCorpusIndex,
    build_export_manifest,
    estimate_scale_footprint,
    hamming_distance,
    scan_for_secrets,
    simhash64,
)
from uce_adapter.schema import (  # noqa: E402
    NON_CERTIFYING_FLAGS,
    sha256_file,
    sha256_json,
    sha256_text,
    validate_annotation_record,
    validate_byok_manifest,
    validate_shard_sidecar,
)
from uce_adapter.shard_index import (  # noqa: E402
    compute_shard_concept_profile,
    load_shard_index_compat,
    make_shard_sidecar,
)


class _WhitespaceMockTokenizer:
    is_fast = False

    def tokenize_with_offsets(self, text: str) -> list[tuple[int, int]]:
        import re
        return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


class TestSchemaAndAdapter(unittest.TestCase):
    def _mock_adapter(self, chunk_max: int = 20, stride: int = 12) -> UCEAnnotationAdapter:
        pin = {
            "repo_id": "klpeng/uce-gemma",
            "revision": "a" * 40,
            "encoder_sha256": "1" * 64,
            "embedder_sha256": "2" * 64,
            "labels_sha256": "3" * 64,
            "num_features": 100,
            "adapter_version": "0.1.0",
            "dtype_embedder": "bfloat16",
            "dtype_head": "float32",
            "device": "cpu",
        }

        def encode_fn(texts: list[str]):
            out = []
            for t in texts:
                if "medical" in t:
                    out.append(([5, 12], [0.98, 0.40]))
                else:
                    out.append(([2, 12], [0.95, 0.85]))
            embs = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))
            return out, embs

        return UCEAnnotationAdapter(
            model_pin=pin,
            tokenizer=_WhitespaceMockTokenizer(),
            encode_chunks_fn=encode_fn,
            threshold=0.92278,
            top_k=128,
            chunk_max_tokens=chunk_max,
            chunk_stride_tokens=stride,
        )

    def test_chunk_offsets_and_pooling_exact(self) -> None:
        text = " ".join(["alpha"] * 18 + ["medical"] + ["beta"] * 18)
        chunks, n_tok = split_text_with_offsets(text, _WhitespaceMockTokenizer(), chunk_max_tokens=16, chunk_stride_tokens=10)
        self.assertEqual(n_tok, 37)
        self.assertGreaterEqual(len(chunks), 3)
        for ch in chunks:
            self.assertEqual(text[ch.char_start:ch.char_end], ch.text)
            self.assertEqual(sha256_text(ch.text), ch.chunk_sha256)
        self.assertEqual(chunks[0].char_start, 0)
        self.assertEqual(chunks[-1].char_end, len(text))

        pooled = pool_chunk_concepts([([2, 12], [0.95, 0.85]), ([5, 12], [0.98, 0.40])], threshold=0.92278)
        self.assertEqual(pooled["concept_ids"], [2, 5, 12])
        self.assertEqual(pooled["active_concept_ids"], [2, 5])
        self.assertEqual(pooled["best_chunk_index"], [0, 1, 0])

    def test_non_overwrite_and_non_certification(self) -> None:
        adapter = self._mock_adapter()
        existing = {"verifier_passed": True, "rights": "CC-BY-4.0"}
        rec = {
            "record_id": "r1",
            "source_ref": "local/synthetic.jsonl",
            "source_sha256": "4" * 64,
            "text": " ".join(["word"] * 15 + ["medical"] + ["word"] * 15),
            "existing_labels": existing,
        }
        orig_copy = copy.deepcopy(existing)
        anns, _ = adapter.annotate_batch([rec], validate=True)
        ann = anns[0]
        # Existing input dict must remain completely unmodified.
        self.assertEqual(rec["existing_labels"], orig_copy)
        self.assertEqual(ann["existing_labels_preserved"], orig_copy)
        self.assertEqual(ann["certification_flags"], NON_CERTIFYING_FLAGS)

        # Reject tampering with certification flags.
        bad_cert = copy.deepcopy(ann)
        bad_cert["certification_flags"]["certifies_correctness"] = True
        with self.assertRaises(ValueError):
            validate_annotation_record(bad_cert, text=rec["text"])

        # Reject tampering with preserved existing labels.
        bad_lbl = copy.deepcopy(ann)
        bad_lbl["existing_labels_preserved"]["verifier_passed"] = False
        with self.assertRaises(ValueError):
            validate_annotation_record(bad_lbl, text=rec["text"])

        # Refuse overwriting source file or existing sidecar.
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "source.jsonl"
            src.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                adapter.write_sidecar_jsonl(anns, src, source_paths=[src])
            out = Path(td) / "sidecar.jsonl"
            adapter.write_sidecar_jsonl(anns, out, source_paths=[src])
            with self.assertRaises(FileExistsError):
                adapter.write_sidecar_jsonl(anns, out, source_paths=[src], allow_overwrite=False)

    def test_empty_text_handled_safely(self) -> None:
        adapter = self._mock_adapter()
        anns, _ = adapter.annotate_batch([{
            "record_id": "empty", "source_ref": "x", "source_sha256": "5" * 64, "text": ""
        }], validate=True)
        self.assertEqual(anns[0]["token_count"], 0)
        self.assertEqual(anns[0]["char_length"], 0)


class TestShardSidecarCompat(unittest.TestCase):
    def test_optional_backward_compatible_extension(self) -> None:
        base = {"schema": "datagoblin.pretraining.shard_gain_index.v2", "all_direct_single_shard": [{"shard": 78}]}
        with tempfile.TemporaryDirectory() as td:
            base_p = Path(td) / "shard_gain_index.json"
            base_p.write_text(json.dumps(base), encoding="utf-8")
            # Without sidecar -> exact original payload unchanged.
            loaded = load_shard_index_compat(base_p, None)
            self.assertEqual(loaded, base)
            self.assertNotIn("optional_uce_sidecars", loaded)

            # Build valid sidecar from sparse matrix.
            csr = sparse.csr_matrix(np.array([
                [1, 1, 0, 0],
                [1, 1, 1, 0],
                [1, 1, 1, 0],
                [0, 0, 1, 1],
            ], dtype=np.bool_))
            prof = compute_shard_concept_profile(csr, min_co_count=2, n_tokens_encoded=400)
            sc = make_shard_sidecar(
                base_index_schema=base["schema"],
                base_index_sha256=sha256_file(base_p),
                shard_id="shard_78",
                coverage_status="observed_sample",
                model_repo="klpeng/uce-gemma",
                model_revision="b" * 40,
                labels_sha256="c" * 64,
                profile=prof,
            )
            validate_shard_sidecar(sc)
            sc_p = Path(td) / "sidecars.json"
            sc_p.write_text(json.dumps([sc]), encoding="utf-8")
            joined = load_shard_index_compat(base_p, sc_p)
            self.assertEqual(joined["all_direct_single_shard"], base["all_direct_single_shard"])
            self.assertIn("shard_78", joined["optional_uce_sidecars"])

            # Wrong base SHA must fail closed.
            bad_sc = copy.deepcopy(sc)
            bad_sc["base_index_sha256"] = "0" * 64
            sc_p.write_text(json.dumps([bad_sc]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_shard_index_compat(base_p, sc_p)


class TestByokCorpusIndex(unittest.TestCase):
    def test_secret_scanner_blocks_keys_and_paths(self) -> None:
        self.assertIn("hf_token", scan_for_secrets("token=hf_AbCdEfGhIjKlMnOpQrStUvWx"))
        self.assertIn("openai_key", scan_for_secrets("sk-1234567890abcdefghij1234"))
        self.assertIn("windows_user_path", scan_for_secrets(r"C:\Users\alice\secret.txt"))
        self.assertIn("email_address", scan_for_secrets("contact alice@example.org"))
        self.assertEqual(scan_for_secrets("clean sparse concept export manifest"), [])

    def test_reviewer_gate_dedup_acl_and_revocation(self) -> None:
        doc_a = "Universal concept encoders map sparse vectors over interpretable text labels for analysis."
        doc_a_near = "Universal concept encoders map sparse vectors over interpretable text labels for analysis!"
        doc_b = "Lean 4 formal theorem proving verifies algebraic identities without unverified tactics."

        # Unreviewed export must fail closed.
        with self.assertRaises(PermissionError):
            build_export_manifest(
                contributor_id="researcher-a",
                consent_epoch=1,
                reviewer_confirmed=False,
                model_repo="klpeng/uce-gemma",
                model_revision="d" * 40,
                labels_sha256="e" * 64,
                access_rights={"visibility": "public_cc_by", "license_tag": "CC-BY-4.0", "allow_training": True, "allow_retrieval": True},
                local_items=[],
            )

        # Metadata containing secret must fail closed.
        with self.assertRaises(ValueError):
            build_export_manifest(
                contributor_id="researcher-a",
                consent_epoch=1,
                reviewer_confirmed=True,
                model_repo="klpeng/uce-gemma",
                model_revision="d" * 40,
                labels_sha256="e" * 64,
                access_rights={"visibility": "public_cc_by", "license_tag": "hf_AbCdEfGhIjKlMnOpQrStUvWx", "allow_training": True, "allow_retrieval": True},
                local_items=[],
            )

        m_pub = build_export_manifest(
            contributor_id="researcher-a",
            consent_epoch=1,
            reviewer_confirmed=True,
            model_repo="klpeng/uce-gemma",
            model_revision="d" * 40,
            labels_sha256="e" * 64,
            access_rights={"visibility": "public_cc_by", "license_tag": "CC-BY-4.0", "allow_training": True, "allow_retrieval": True},
            local_items=[{"text": doc_a, "lineage_key": "la", "token_count": 12, "concept_ids": [10, 20], "scores": [0.99, 0.96]}],
        )
        validate_byok_manifest(m_pub)
        # Ensure raw text never appears in exported manifest.
        self.assertNotIn("Universal concept encoders", json.dumps(m_pub))

        m_acl = build_export_manifest(
            contributor_id="researcher-b",
            consent_epoch=1,
            reviewer_confirmed=True,
            model_repo="klpeng/uce-gemma",
            model_revision="d" * 40,
            labels_sha256="e" * 64,
            access_rights={
                "visibility": "acl_shared",
                "license_tag": "consortium-only",
                "allowed_tenants": ["partner-x"],
                "allow_training": False,
                "allow_retrieval": True,
            },
            local_items=[
                {"text": doc_a_near, "lineage_key": "la2", "token_count": 12, "concept_ids": [10, 20], "scores": [0.99, 0.96]},
                {"text": doc_b, "lineage_key": "lb", "token_count": 11, "concept_ids": [10, 30], "scores": [0.98, 0.97]},
            ],
        )

        self.assertLessEqual(hamming_distance(simhash64(doc_a), simhash64(doc_a_near)), 3)
        idx = IncrementalCorpusIndex(":memory:")
        s1 = idx.ingest_manifest(m_pub)
        s2 = idx.ingest_manifest(m_acl)
        self.assertEqual(s1["inserted"], 1)
        self.assertEqual(s2["exact_dup"] + s2["near_dup"], 1)

        # ACL enforcement: outsider sees public doc only; partner-x sees both; training excludes doc_b.
        out_hits = idx.query_concepts([10], requester_tenant="outsider", purpose="retrieval", min_q_score=200)
        self.assertEqual([h["contributor_id"] for h in out_hits], ["researcher-a"])
        partner_hits = idx.query_concepts([10], requester_tenant="partner-x", purpose="retrieval", min_q_score=200)
        self.assertEqual(sorted(h["contributor_id"] for h in partner_hits), ["researcher-a", "researcher-b"])
        train_hits = idx.query_concepts([30], requester_tenant="partner-x", purpose="training", min_q_score=200)
        self.assertEqual(train_hits, [])

        # Revocation removes contributor's documents from queries immediately.
        self.assertEqual(idx.revoke_contributor("researcher-b"), 2)
        self.assertEqual(idx.query_concepts([30], requester_tenant="partner-x", purpose="retrieval", min_q_score=200), [])
        idx.close()

    def test_scale_estimator_positive(self) -> None:
        est = estimate_scale_footprint(2000, 50_000)
        self.assertEqual(est["total_docs"], 100_000_000)
        self.assertGreater(est["total_index_gb"], 0)


class TestCalibration(unittest.TestCase):
    def test_temperature_scaling_improves_overconfident_logits(self) -> None:
        rng = np.random.default_rng(7)
        y = rng.integers(0, 2, size=400)
        # Overconfident logits with occasional flips.
        flip = rng.random(400) < 0.15
        eff_y = np.where(flip, 1 - y, y)
        logits = np.where(eff_y == 1, 5.0, -5.0)
        raw_ece = expected_calibration_error(apply_temperature(logits, 1.0), y)
        t = fit_temperature_scaling(logits, y)
        cal_ece = expected_calibration_error(apply_temperature(logits, t), y)
        self.assertGreater(t, 1.5)
        self.assertLess(cal_ece, raw_ece)


class TestPinnedArtifactsPresent(unittest.TestCase):
    def test_sample_manifest_lineage_disjoint(self) -> None:
        mp = ROOT / "manifests" / "sample_2000_manifest.json"
        if not mp.exists():
            self.skipTest("sample manifest not built yet")
        m = json.loads(mp.read_text(encoding="utf-8"))
        self.assertEqual(m["total_records"], 2000)
        self.assertFalse(m["raw_text_included"])
        entries = m["entries"]
        for key in ("lineage_key", "text_sha256", "relaxed_text_sha256"):
            sets = {sp: {e[key] for e in entries if e["split"] == sp} for sp in ("train", "cal", "test")}
            self.assertEqual(sets["train"] & sets["cal"], set())
            self.assertEqual(sets["train"] & sets["test"], set())
            self.assertEqual(sets["cal"] & sets["test"], set())


if __name__ == "__main__":
    unittest.main()
