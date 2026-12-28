"""DISTILLFALL-EVAL-SUITE-01 — Curated, commit-pinned, deterministic eval suite.

Zero GPU imports, zero LLM judges where deterministic graders exist, fail-closed
on sealed confirmation partitions, and strict separation between basic
competence (pillars A-F) and specialized pillars (G).
"""

from __future__ import annotations

SUITE_ID = "DISTILLFALL-EVAL-SUITE-01"
REGISTRY_SCHEMA = "distillfall.eval_suite.registry.v1"
RECEIPT_SCHEMA = "distillfall.eval_suite.receipt.v1"
SOURCE_MANIFEST_SCHEMA = "distillfall.eval_suite.verified_source_manifest.v1"
COVERAGE_SCHEMA = "distillfall.eval_suite.coverage_matrix.v1"

BASIC_PILLARS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F")
SPECIALIZED_PILLARS: tuple[str, ...] = ("G",)
ALL_PILLARS: tuple[str, ...] = BASIC_PILLARS + SPECIALIZED_PILLARS

PILLAR_LABELS: dict[str, str] = {
    "A": "Terminal & Recovery",
    "B": "Documents, Tables & Exact JSON",
    "C": "Knowledge, Retrieval & Abstention",
    "D": "Annotation, Pairwise Orders & Custody",
    "E": "Practical Math & Accounting",
    "F": "Code & Retention",
    "G": "Specialized Pillars (Separate from Basic)",
}
