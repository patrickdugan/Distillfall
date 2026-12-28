"""Prime Agent RLM / INTELLECT-4 integration for Distillfall.

Strictly enforces the free-tier route (`PrimeIntellect/INTELLECT-4-free`) by default
with non-ZDR outbound safety gating (secret/PII/exploit blocking and local-path redaction),
exact concurrency control matching Prime Inference limits (4 concurrent), resumable
SQLite response caching, and rolling token accounting toward large extraction goals.
"""

PRIME_API_BASE = "https://api.pinference.ai/api/v1"
FREE_INTELLECT4_MODEL = "PrimeIntellect/INTELLECT-4-free"
PAID_INTELLECT4_MODEL = "PrimeIntellect/INTELLECT-4"
DEFAULT_KEY_PATH = r"C:\Users\patri\OneDrive\Desktop\prime.txt.txt"
DEFAULT_MAX_CONCURRENCY = 4
SCHEMA_VERSION = "distillfall.prime_agent_extract.v1"

__all__ = [
    "PRIME_API_BASE",
    "FREE_INTELLECT4_MODEL",
    "PAID_INTELLECT4_MODEL",
    "DEFAULT_KEY_PATH",
    "DEFAULT_MAX_CONCURRENCY",
    "SCHEMA_VERSION",
]
