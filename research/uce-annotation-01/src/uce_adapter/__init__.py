"""Local Universal Concept Encoder (UCE) annotation adapter and analysis toolkit.

Research prototype for Distillfall & MyLittlePreTrain (`UCE-DISTILLFALL-01`).
All outputs are non-certifying sparse concept measurements; no UCE label alone
may certify correctness, rights, safety, or provenance.
"""

from .schema import (
    ADAPTER_VERSION,
    BYOK_MANIFEST_SCHEMA,
    NON_CERTIFYING_FLAGS,
    SHARD_SIDECAR_SCHEMA,
    UCE_ANNOTATION_SCHEMA,
    canonical_json,
    sha256_bytes,
    sha256_file,
    sha256_json,
    sha256_text,
    validate_annotation_record,
    validate_byok_manifest,
    validate_shard_sidecar,
)

__all__ = [
    "ADAPTER_VERSION",
    "BYOK_MANIFEST_SCHEMA",
    "NON_CERTIFYING_FLAGS",
    "SHARD_SIDECAR_SCHEMA",
    "UCE_ANNOTATION_SCHEMA",
    "canonical_json",
    "sha256_bytes",
    "sha256_file",
    "sha256_json",
    "sha256_text",
    "validate_annotation_record",
    "validate_byok_manifest",
    "validate_shard_sidecar",
]
