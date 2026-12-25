"""Research Trajectory Refinery II (RTR-II).

Unit of value: a verified research decision with an externally verified outcome,
NOT a completed model response.

Six-role party:
  - bard        : proposes a useful question on a benign, licensed task
  - dps         : produces a candidate artifact
  - rogue       : raises an independently verifiable counterexample
  - tank        : verifies the result and records accept, reject, or unknown
  - annotogre   : labels resulting evidence and custody (AnnotOgre v1 @ effort=0.0)
  - dataogre_v3 : handles difficult deliberative judgments (DataOgre v3 @ effort=0.2)

Products from one ledger:
  - West   : annotation & custody data (+ strictly separated non-imitation lanes)
  - South  : contribution-quality data (AGONIST-06 compatible, negatives/zeros preserved)
  - North  : party-evaluation receipts (role attribution + falsifying controls)
  - Center : acquisition-cost economics (whether the data was worth its cost)
"""

from .schema import (
    FORBIDDEN_ORACLE_KEYS,
    HARD_GATE_NAMES,
    NON_IMITATION_LANES,
    PARTY_ROLES,
    RTR_II_RECORD_SCHEMA,
    RTR_II_VALID_LANES,
    RTR_II_VALID_OUTCOMES,
    TRAINABLE_LANES,
    TRISTATES,
    build_decision_record,
    export_rtr_ii_json_schemas,
    sha256_canonical,
    strip_oracle_keys,
    validate_decision_record,
)

__all__ = [
    "FORBIDDEN_ORACLE_KEYS",
    "HARD_GATE_NAMES",
    "NON_IMITATION_LANES",
    "PARTY_ROLES",
    "RTR_II_RECORD_SCHEMA",
    "RTR_II_VALID_LANES",
    "RTR_II_VALID_OUTCOMES",
    "TRAINABLE_LANES",
    "TRISTATES",
    "build_decision_record",
    "export_rtr_ii_json_schemas",
    "sha256_canonical",
    "strip_oracle_keys",
    "validate_decision_record",
]
