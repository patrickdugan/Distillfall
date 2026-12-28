"""DF-OMEGA-01 — Multiplicity-invariant Distillfall curriculum selector.

CPU-only, bounded-memory, train-only selection over verified RTR-II exports and
existing terminal/annotation practice traces, comparing:
  - uniform
  - primitive_only_rco
  - raw_prefix_mass_rco
  - mean_mass_impl_rco

All Omega-axis metrics are strictly tagged EMPIRICAL_PROXY (finite-prefix
recoding/multiplicity sensitivity bounds — never claiming true universal Omega).
"""

from .omega_cert import (
    DEFAULT_CODECS,
    RIGOR_EMPIRICAL_PROXY,
    TGR_OMEGA_05_PROVENANCE,
    build_recoding_multiplicity_certificate,
    codec_bit_length,
    continuation_shift_radius_estimate,
    logsumexp,
    spearman_rank_corr,
    tv_distance,
)
from .primitives import (
    PrimitiveSignature,
    assign_primitive_signature,
    verify_primitive_signature,
)

__all__ = [
    "DEFAULT_CODECS",
    "RIGOR_EMPIRICAL_PROXY",
    "TGR_OMEGA_05_PROVENANCE",
    "PrimitiveSignature",
    "assign_primitive_signature",
    "build_recoding_multiplicity_certificate",
    "codec_bit_length",
    "continuation_shift_radius_estimate",
    "logsumexp",
    "spearman_rank_corr",
    "tv_distance",
    "verify_primitive_signature",
]
