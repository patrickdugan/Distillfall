"""MCPRetrievalMeshBench v1.0 — Non-collapsed multi-axis benchmark & reusable training eval
for Pocket Goblin, DataGoblin, and learned retrieval/routing modules.
"""

BENCH_NAME = "MCPRetrievalMeshBench"
BENCH_VERSION = "1.0.0"
SCHEMA_ROOT = "mrmb.root.v1"
SCHEMA_PRED = "mrmb.prediction.v1"
SCHEMA_REPORT = "mrmb.rating.v1"
DEFAULT_DEADLINE_MS = 4000.0

from mcp_retrieval_mesh_bench.schema import (  # noqa: E402,F401
    FAMILIES,
    LEGAL_ACTIONS,
    classify_readiness_tier,
    evaluate_predictions,
    strip_gold,
)
