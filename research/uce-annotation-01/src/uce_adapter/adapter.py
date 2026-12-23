"""Local non-destructive UCE annotation adapter with exact chunk offsets & digests.

Guarantees:
1. Raw texts remain local and unmodified.
2. Existing verified labels are copied read-only with a SHA-256 integrity pin.
3. Documents exceeding chunk_max_tokens are explicitly split with overlapping stride,
   preserving exact character and token offsets back to the original document.
4. No UCE label alone certifies correctness, rights, safety, or provenance.
5. Output directory / JSONL sidecar creation is refuse-to-overwrite by default.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .schema import (
    ADAPTER_VERSION,
    NON_CERTIFYING_FLAGS,
    UCE_ANNOTATION_SCHEMA,
    canonical_json,
    freeze_existing_labels,
    sha256_file,
    sha256_text,
    validate_annotation_record,
)

DEFAULT_PROMPT_PREFIX = "title: none | text: "
DEFAULT_MAX_SEQ_LENGTH = 8192
DEFAULT_CHUNK_MAX_TOKENS = 1024
DEFAULT_CHUNK_STRIDE_TOKENS = 896
DEFAULT_BINARY_THRESHOLD = 0.92278
DEFAULT_TOP_K = 128
DEFAULT_MODEL_REPO = "klpeng/uce-gemma"
DEFAULT_MODEL_REVISION = "250b1e7efac4fc1ff47532fa998bb753738daa73"


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    char_start: int
    char_end: int
    token_start: int
    token_end: int
    text: str
    chunk_sha256: str


def split_text_with_offsets(
    text: str,
    tokenizer: Any,
    *,
    chunk_max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS,
    chunk_stride_tokens: int = DEFAULT_CHUNK_STRIDE_TOKENS,
) -> tuple[list[TextChunk], int]:
    """Split text into token-bounded chunks preserving exact [char_start, char_end) offsets.

    Uses the fast tokenizer's offset mapping when available, falling back to a
    deterministic whitespace-word span chunker for simple mock tokenizers in tests.
    """
    if chunk_max_tokens < 16 or chunk_max_tokens > 8180:
        raise ValueError("chunk_max_tokens must be in [16, 8180] (leaves room for prompt + BOS/EOS)")
    if not (1 <= chunk_stride_tokens <= chunk_max_tokens):
        raise ValueError("chunk_stride_tokens must be in [1, chunk_max_tokens]")

    if not text:
        return [
            TextChunk(
                chunk_index=0,
                char_start=0,
                char_end=0,
                token_start=0,
                token_end=0,
                text="",
                chunk_sha256=sha256_text(""),
            )
        ], 0

    offsets: list[tuple[int, int]] | None = None
    if getattr(tokenizer, "is_fast", False):
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        raw_offsets = enc.get("offset_mapping")
        if raw_offsets is not None:
            offsets = [(int(s), int(e)) for s, e in raw_offsets]
    elif hasattr(tokenizer, "tokenize_with_offsets"):
        offsets = [(int(s), int(e)) for s, e in tokenizer.tokenize_with_offsets(text)]

    if offsets is None:
        # Deterministic fallback for non-fast tokenizers: whitespace-delimited spans.
        import re
        offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]

    n_tokens = len(offsets)
    if n_tokens == 0:
        return [
            TextChunk(
                chunk_index=0,
                char_start=0,
                char_end=len(text),
                token_start=0,
                token_end=0,
                text=text,
                chunk_sha256=sha256_text(text),
            )
        ], 0

    if n_tokens <= chunk_max_tokens:
        return [
            TextChunk(
                chunk_index=0,
                char_start=0,
                char_end=len(text),
                token_start=0,
                token_end=n_tokens,
                text=text,
                chunk_sha256=sha256_text(text),
            )
        ], n_tokens

    chunks: list[TextChunk] = []
    start = 0
    idx = 0
    while start < n_tokens:
        end = min(start + chunk_max_tokens, n_tokens)
        c_start = 0 if idx == 0 else offsets[start][0]
        c_end = len(text) if end == n_tokens else offsets[end - 1][1]
        c_start = max(0, min(c_start, len(text)))
        c_end = max(c_start, min(c_end, len(text)))
        piece = text[c_start:c_end]
        chunks.append(
            TextChunk(
                chunk_index=idx,
                char_start=c_start,
                char_end=c_end,
                token_start=start,
                token_end=end,
                text=piece,
                chunk_sha256=sha256_text(piece),
            )
        )
        if end >= n_tokens:
            break
        start += chunk_stride_tokens
        idx += 1
    return chunks, n_tokens


def pool_chunk_concepts(
    chunk_results: Sequence[tuple[list[int], list[float]]],
    *,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_BINARY_THRESHOLD,
) -> dict[str, list[Any]]:
    """Max-pool sparse top-k concept scores across chunks, tracking best_chunk_index."""
    best: dict[int, tuple[float, int]] = {}
    for ch_idx, (cids, scores) in enumerate(chunk_results):
        for cid, sc in zip(cids, scores):
            prev = best.get(cid)
            if prev is None or sc > prev[0] or (sc == prev[0] and ch_idx < prev[1]):
                best[cid] = (float(sc), int(ch_idx))

    # Keep top_k highest scores, then sort strictly by concept_id for CSR compatibility.
    ranked = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))[:top_k]
    ranked.sort(key=lambda kv: kv[0])
    out_ids = [int(cid) for cid, _ in ranked]
    out_scores = [round(float(val[0]), 6) for _, val in ranked]
    out_best = [int(val[1]) for _, val in ranked]
    out_active = [cid for cid, sc in zip(out_ids, out_scores) if sc > threshold]
    return {
        "concept_ids": out_ids,
        "scores": out_scores,
        "active_concept_ids": out_active,
        "best_chunk_index": out_best,
    }


class UCEAnnotationAdapter:
    """Thin adapter around UCEGemma (or a compatible local scorer) emitting sidecar records."""

    def __init__(
        self,
        *,
        model_pin: dict[str, Any],
        tokenizer: Any,
        encode_chunks_fn: Callable[[list[str]], tuple[list[tuple[list[int], list[float]]], np.ndarray | None]],
        threshold: float = DEFAULT_BINARY_THRESHOLD,
        top_k: int = DEFAULT_TOP_K,
        chunk_max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS,
        chunk_stride_tokens: int = DEFAULT_CHUNK_STRIDE_TOKENS,
        prompt_prefix: str = DEFAULT_PROMPT_PREFIX,
        max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
        calibration_ref: dict[str, Any] | None = None,
    ) -> None:
        self.model_pin = dict(model_pin)
        self.tokenizer = tokenizer
        self._encode_chunks_fn = encode_chunks_fn
        self.threshold = float(threshold)
        self.top_k = int(top_k)
        self.chunk_max_tokens = int(chunk_max_tokens)
        self.chunk_stride_tokens = int(chunk_stride_tokens)
        self.prompt_prefix = str(prompt_prefix)
        self.max_seq_length = int(max_seq_length)
        self.calibration_ref = dict(calibration_ref) if calibration_ref is not None else None

    @classmethod
    def from_local_uce_gemma(
        cls,
        model_dir: Path,
        *,
        device: str = "cpu",
        batch_size: int = 16,
        dtype_embedder: str = "bfloat16",
        revision: str = DEFAULT_MODEL_REVISION,
        repo_id: str = DEFAULT_MODEL_REPO,
        threshold: float | None = None,
        chunk_max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS,
        chunk_stride_tokens: int = DEFAULT_CHUNK_STRIDE_TOKENS,
        include_fidelity: bool = True,
        include_prevalence: bool = True,
    ) -> tuple["UCEAnnotationAdapter", Any]:
        """Load local pinned klpeng/uce-gemma and verify file SHA-256 digests."""
        import torch
        model_dir = Path(model_dir)
        if str(model_dir) not in sys.path:
            sys.path.insert(0, str(model_dir))
        from uce_gemma import UCEGemma  # type: ignore

        model = UCEGemma.from_pretrained(
            str(model_dir),
            device=device,
            local_files_only=True,
            include_fidelity=include_fidelity,
            include_prevalence=include_prevalence,
        )
        if dtype_embedder == "float32":
            model.text_model = model.text_model.to(torch.float32)
        elif dtype_embedder == "bfloat16":
            model.text_model = model.text_model.to(torch.bfloat16)
        elif dtype_embedder == "float16":
            model.text_model = model.text_model.to(torch.float16)
        else:
            raise ValueError(f"unsupported dtype_embedder: {dtype_embedder!r}")

        encoder_sha = sha256_file(model_dir / "encoder.safetensors")
        embedder_sha = sha256_file(model_dir / "gemma_embedder" / "model.safetensors")
        labels_sha = sha256_file(model_dir / "labels.csv")

        # Validate against SHA256SUMS when present in the package directory.
        sums_file = model_dir / "SHA256SUMS"
        if sums_file.is_file():
            expected_map = {}
            for line in sums_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    digest, rel = line.split(None, 1)
                    expected_map[rel] = digest
            for rel, actual in [
                ("encoder.safetensors", encoder_sha),
                ("gemma_embedder/model.safetensors", embedder_sha),
                ("labels.csv", labels_sha),
            ]:
                if rel in expected_map and expected_map[rel] != actual:
                    raise ValueError(f"SHA256 mismatch for {rel}: {actual} != {expected_map[rel]}")

        cfg_thr = float(model.config.get("binary_threshold", DEFAULT_BINARY_THRESHOLD))
        use_thr = cfg_thr if threshold is None else float(threshold)
        model_pin = {
            "repo_id": repo_id,
            "revision": revision,
            "encoder_sha256": encoder_sha,
            "embedder_sha256": embedder_sha,
            "labels_sha256": labels_sha,
            "num_features": int(model.num_features),
            "adapter_version": ADAPTER_VERSION,
            "dtype_embedder": dtype_embedder,
            "dtype_head": "float32",
            "device": str(device),
        }

        def _encode_chunks(texts: list[str]) -> tuple[list[tuple[list[int], list[float]]], np.ndarray]:
            n = len(texts)
            if n == 0:
                return [], np.empty((0, int(model.encoder.input_dim)), dtype=np.float32)
            # Length-sort chunks to eliminate padding waste while preserving exact output order.
            order_len = sorted(range(n), key=lambda i: len(texts[i]))
            sorted_texts = [texts[i] for i in order_len]
            embs_sorted = model.embed(sorted_texts, batch_size=batch_size)
            scores_sorted = model.encoder.encode(embs_sorted, batch_size=max(batch_size, 64), binary=False)
            results: list[tuple[list[int], list[float]]] = [([], []) for _ in range(n)]
            embs = np.empty_like(embs_sorted)
            for s_pos, orig_idx in enumerate(order_len):
                embs[orig_idx] = embs_sorted[s_pos]
                row = scores_sorted.getrow(s_pos)
                order = np.argsort(row.indices)
                cids = [int(row.indices[j]) for j in order]
                scs = [float(row.data[j]) for j in order]
                results[orig_idx] = (cids, scs)
            return results, embs

        adapter = cls(
            model_pin=model_pin,
            tokenizer=model.tokenizer,
            encode_chunks_fn=_encode_chunks,
            threshold=use_thr,
            top_k=int(model.config.get("top_k", DEFAULT_TOP_K)),
            chunk_max_tokens=chunk_max_tokens,
            chunk_stride_tokens=chunk_stride_tokens,
            prompt_prefix=str(model.text_config.get("prompt", DEFAULT_PROMPT_PREFIX)),
            max_seq_length=int(model.text_config.get("max_seq_length", DEFAULT_MAX_SEQ_LENGTH)),
        )
        return adapter, model

    def annotate_batch(
        self,
        records: Sequence[dict[str, Any]],
        *,
        validate: bool = True,
        return_doc_embeddings: bool = False,
    ) -> tuple[list[dict[str, Any]], np.ndarray | None]:
        """Annotate a batch of records without mutating input dicts.

        Each input dict requires: `record_id`, `source_ref`, `source_sha256`, `text`.
        Optional: `existing_labels` (copied read-only into `existing_labels_preserved`).
        """
        all_chunks: list[list[TextChunk]] = []
        tok_counts: list[int] = []
        flat_texts: list[str] = []
        slices: list[tuple[int, int]] = []

        for rec in records:
            text = rec["text"]
            if not isinstance(text, str):
                raise TypeError("record['text'] must be str")
            chunks, n_tok = split_text_with_offsets(
                text,
                self.tokenizer,
                chunk_max_tokens=self.chunk_max_tokens,
                chunk_stride_tokens=self.chunk_stride_tokens,
            )
            all_chunks.append(chunks)
            tok_counts.append(n_tok)
            s = len(flat_texts)
            flat_texts.extend(ch.text for ch in chunks)
            slices.append((s, len(flat_texts)))

        chunk_scores, chunk_embs = self._encode_chunks_fn(flat_texts)
        if len(chunk_scores) != len(flat_texts):
            raise ValueError("encoder returned wrong number of rows")

        annotations: list[dict[str, Any]] = []
        doc_embs_list: list[np.ndarray] = []
        for rec, chunks, n_tok, (s, e) in zip(records, all_chunks, tok_counts, slices):
            text = rec["text"]
            frozen_labels, labels_sha = freeze_existing_labels(rec.get("existing_labels"))
            ch_entries: list[dict[str, Any]] = []
            ch_pairs: list[tuple[list[int], list[float]]] = []
            for ch, (raw_ids, raw_scs) in zip(chunks, chunk_scores[s:e]):
                # Sort by concept_id, enforce top_k.
                if len(raw_ids) > self.top_k:
                    top_idx = sorted(range(len(raw_ids)), key=lambda i: (-raw_scs[i], raw_ids[i]))[: self.top_k]
                    pairs = sorted((int(raw_ids[i]), float(raw_scs[i])) for i in top_idx)
                else:
                    pairs = sorted((int(c), float(v)) for c, v in zip(raw_ids, raw_scs))
                cids = [c for c, _ in pairs]
                scs = [round(v, 6) for _, v in pairs]
                active = [c for c, v in zip(cids, scs) if v > self.threshold]
                ch_entries.append(
                    {
                        "chunk_index": ch.chunk_index,
                        "char_start": ch.char_start,
                        "char_end": ch.char_end,
                        "token_start": ch.token_start,
                        "token_end": ch.token_end,
                        "chunk_sha256": ch.chunk_sha256,
                        "concept_ids": cids,
                        "scores": scs,
                        "active_concept_ids": active,
                    }
                )
                ch_pairs.append((cids, scs))

            doc_pooled = pool_chunk_concepts(ch_pairs, top_k=self.top_k, threshold=self.threshold)
            ann: dict[str, Any] = {
                "schema": UCE_ANNOTATION_SCHEMA,
                "record_id": str(rec["record_id"]),
                "source_ref": str(rec["source_ref"]),
                "source_sha256": str(rec["source_sha256"]),
                "text_sha256": sha256_text(text),
                "char_length": len(text),
                "token_count": int(n_tok),
                "model_pin": dict(self.model_pin),
                "preprocessing": {
                    "prompt_prefix": self.prompt_prefix,
                    "max_seq_length": self.max_seq_length,
                    "chunk_max_tokens": self.chunk_max_tokens,
                    "chunk_stride_tokens": self.chunk_stride_tokens,
                    "pooling": "max_across_chunks",
                },
                "threshold": self.threshold,
                "top_k": self.top_k,
                "chunks": ch_entries,
                "document_concepts": doc_pooled,
                "calibration_ref": dict(self.calibration_ref) if self.calibration_ref is not None else None,
                "existing_labels_preserved": frozen_labels,
                "existing_labels_sha256": labels_sha,
                "certification_flags": dict(NON_CERTIFYING_FLAGS),
            }
            if validate:
                validate_annotation_record(ann, text=text)
            annotations.append(ann)

            if return_doc_embeddings and chunk_embs is not None:
                vec = chunk_embs[s:e].mean(axis=0)
                norm = float(np.linalg.norm(vec))
                doc_embs_list.append((vec / norm if norm > 0 else vec).astype(np.float32))

        doc_embs = np.vstack(doc_embs_list) if (return_doc_embeddings and doc_embs_list) else None
        return annotations, doc_embs

    @staticmethod
    def write_sidecar_jsonl(
        annotations: Sequence[dict[str, Any]],
        out_path: Path,
        *,
        source_paths: Sequence[Path] = (),
        allow_overwrite: bool = False,
    ) -> str:
        """Write sidecar JSONL refusing to overwrite source files or existing outputs."""
        out_resolved = out_path.resolve()
        for sp in source_paths:
            if out_resolved == sp.resolve():
                raise FileExistsError(f"refusing to overwrite source file: {sp}")
        if out_path.exists() and not allow_overwrite:
            raise FileExistsError(f"refusing to overwrite existing sidecar: {out_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(canonical_json(a) + "\n" for a in annotations).encode("utf-8")
        out_path.write_bytes(payload)
        return sha256_file(out_path)
