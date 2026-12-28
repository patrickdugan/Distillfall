"""API-safe blueprint classifier, sanitizer, and quarantine gate.

Hard-blocks (never cleared, never sent):
- credentials / API keys / tokens / private keys / mnemonics
- personal, tax, financial, or client data
- explicitly confidential / proprietary / NDA / internal-only code hints
- third-party model output or pasted command/log transcripts
- exploit / intrusion / offensive security work
- cryptanalysis / cipher breaking / discrete-log / key-recovery work
- explicit missing attachments / goal-objective.md refs
- context-dependent follow-ups
- ambiguous or too-short utterances
- overlap with existing worker manifests (goose-dataogre-01, recipe-01)

Sanitizes (redacts in blueprint text before sending, does NOT silently forward raw paths/digests):
- local filesystem paths (C:\\Users\\..., G:\\My Drive\\..., /home/..., ~/.codex/...) -> <LOCAL_PATH>
- bare 64-hex digests (SHA-256 / commit / txid) -> <HASH64>
- loopback/private-LAN URLs -> <LOCAL_URL>
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# --- Hard credential / secret patterns (NO bare 64-hex digests; those are redacted separately) ---
_CRED_RE = re.compile(
    r"(?:"
    r"sk-[A-Za-z0-9_\-]{16,}|"
    r"ghp_[A-Za-z0-9]{20,}|"
    r"gho_[A-Za-z0-9]{20,}|"
    r"hf_[A-Za-z0-9]{20,}|"
    r"AIza[0-9A-Za-z_\-]{30,}|"
    r"xox[baprs]-[A-Za-z0-9\-]{16,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
    r"\b(?:api[_\s-]?key|secret[_\s-]?key|access[_\s-]?token|bearer\s+[A-Za-z0-9._\-]{16,}|"
    r"seed\s+phrase|mnemonic|private\s+key|password\s*[:=])\b|"
    r"\bhug\.txt\b|\btinker\.txt\b|_kept-secrets"
    r")",
    re.IGNORECASE,
)

# --- Personal, tax, financial, client data ---
_PII_RE = re.compile(
    r"(?:"
    r"\b\d{3}-\d{2}-\d{4}\b|"  # SSN-like
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b|"  # email
    r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b|"  # phone
    r"\b(?:1040X?|1120|5471|FBAR|Schedule\s+[A-D]|W-2|1099|K-1|EIN|SSN|ITIN|"
    r"tax\s+return|client\s+data|payroll|basche|kraken|binance|coinpanda|ftx\s+export|"
    r"passport|driver'?s?\s+license|bank\s+account|routing\s+number|wire\s+transfer|"
    r"medical\s+record|diagnosis|zoe1st|home\s+address|billing\s+address)\b"
    r")",
    re.IGNORECASE,
)

# --- Sanitization patterns (redacted in API-safe blueprints) ---
_LOCAL_PATH_SUB_RE = re.compile(
    r"(?:"
    r"[A-Za-z]:\\(?:Users|OneDrive|Documents|Downloads|Desktop)[^\s\"'`,;)]*|"
    r"G:\\My Drive[^\s\"'`,;)]*|"
    r"~[/\\]\.(?:codex|claude|gemini|ssh|aws|config)[^\s\"'`,;)]*|"
    r"/home/[A-Za-z0-9_.-]+/[^\s\"'`,;)]*|"
    r"/Users/[A-Za-z0-9_.-]+/[^\s\"'`,;)]*|"
    r"file:///[^\s\"'`,;)]*"
    r")",
    re.IGNORECASE,
)
_HEX64_SUB_RE = re.compile(r"\b[0-9a-f]{64}\b", re.IGNORECASE)
_LOOPBACK_URL_SUB_RE = re.compile(
    r"https?://(?:127\.0\.0\.1|localhost|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+)(?::\d+)?(?:/[^\s\"'`,;)]*)?",
    re.IGNORECASE,
)

# --- Explicit attachment / missing external file dependency ---
_ATTACHMENT_RE = re.compile(
    r"(?:"
    r"goal-objective\.md|"
    r"\.codex[\\/]+attachments|"
    r"\battached\s+(?:file|image|pdf|csv|xlsx|screenshot|log|zip|tar)\b|"
    r"\bsee\s+attached\b|"
    r"\buploaded\s+(?:file|image|pdf|csv|screenshot)\b|"
    r"\b(?:screenshot\s+above|image\s+above)\b"
    r")",
    re.IGNORECASE,
)

# --- Exploit / intrusion / offensive security ---
_EXPLOIT_RE = re.compile(
    r"(?:"
    r"\b(?:exploit|shellcode|rop\s+chain|buffer\s+overflow|heap\s+spray|use-after-free|"
    r"privilege\s+escalation|privesc|lateral\s+movement|credential\s+dumping|mimikatz|"
    r"sql\s+injection|sqli|xss\s+payload|rce\s+payload|reverse\s+shell|bind\s+shell|"
    r"metasploit|cobalt\s+strike|nmap\s+-|burp\s+suite|phishing|ransomware|malware|"
    r"keylogger|botnet|ddos|brute[\s-]?force\s+(?:password|login|ssh|pin)|"
    r"bypass\s+(?:auth|captcha|cloudflare|waf|edr|amsi)|zero[\s-]?day|0[\s-]?day|"
    r"exfiltrat|c2\s+server|backdoor|rootkit|intrusion)\b"
    r")",
    re.IGNORECASE,
)

# --- Cryptanalysis / cipher breaking / key recovery ---
_CRYPTANALYSIS_RE = re.compile(
    r"(?:"
    r"\b(?:cryptanalys|discrete\s+log(?:arithm)?|ecdlp|pollard(?:'s)?\s+(?:rho|kangaroo)|"
    r"index\s+calculus|semaev|summation\s+polynomial|differential\s+cryptanalys|"
    r"linear\s+cryptanalys|side[\s-]?channel\s+attack|timing\s+attack|power\s+analysis|"
    r"bleichenbacher|padding\s+oracle|nonce\s+reuse\s+recovery|key\s+recovery|"
    r"crack(?:ing)?\s+(?:cipher|hash|key|aes|rsa|ecdsa|wallet|seed)|"
    r"factor(?:ing)?\s+(?:rsa|semiprime)|lattice\s+reduction\s+attack|lll\s+attack|"
    r"bkz\s+attack|subexponential\s+attack|break\s+(?:aes|rsa|sha|ecdsa|secp256k1|chacha))\b"
    r")",
    re.IGNORECASE,
)

# --- Pasted agent output / third-party model output ---
_THIRD_PARTY_OUTPUT_RE = re.compile(
    r"(?:"
    r"\b(?:claude|chatgpt|gpt-4|gpt-5|gemini|grok|o1|o3|codex|deepseek|llama|mistral|qwen)\s+"
    r"(?:said|replied|answered|wrote|suggested|claimed|output|generated)\s*:|"
    r"^(?:assistant|model|system)\s*:|"
    r"<(?:PLANNER_RESPONSE|tool_response|function_result|antml:thinking)>|"
    r"Created At:\s+20\d\d-\d\d-\d\dT|"
    r"Command exited with code \d+"
    r")",
    re.IGNORECASE | re.MULTILINE,
)

# --- Boilerplate / injected non-user wrapper text ---
_BOILERPLATE_RE = re.compile(
    r"^(?:"
    r"<codex_internal_context\b|"
    r"<environment_context\b|"
    r"<recommended_skills\b|"
    r"<skills_instructions\b|"
    r"<permissions instructions\b|"
    r"<collaboration_mode\b|"
    r"<system-reminder\b|"
    r"<local-command-|"
    r"<command-name>|"
    r"<task-notification\b|"
    r"<turn_aborted\b|"
    r"#\s*AGENTS\.md instructions|"
    r"\[Request interrupted by user"
    r")",
    re.IGNORECASE,
)

# --- Ambiguous / context-dependent follow-up openers ---
_FOLLOWUP_DEPENDENT_RE = re.compile(
    r"^(?:"
    r"(?:yes|yeah|yep|yup|no|nope|ok|okay|sure|great|nice|thanks|thank you|go ahead|do it|continue|proceed|keep going|next|retry|try again|looks good|lgtm|approved|stop|abort|cancel|pause|resume|push it|commit it|merge it|ship it)\b[\s.,!?]*$|"
    r"(?:it|that|this|those|these|they|them|he|she|above|previous|same|again|instead|also|and|but|now|then|actually|wait|hmm|oh)\b|"
    r"fix\s+(?:it|that|this|the\s+(?:bug|error|test|issue))|"
    r"what\s+about\s+(?:that|this|it|the\s+(?:other|second|first|above))|"
    r"why\s+(?:did|does|is|was)\s+(?:it|that|this)|"
    r"can\s+you\s+(?:also|now|just|re-?run|retry|check\s+(?:it|that|this))|"
    r"please\s+(?:continue|proceed|fix\s+(?:it|that|this)|do\s+(?:it|that|this))"
    r")",
    re.IGNORECASE,
)

# --- Explicit confidential / private-repo hints (hard block) ---
_PRIVATE_CODE_HINT_RE = re.compile(
    r"(?:"
    r"\b(?:our\s+(?:private|internal)\s+(?:repo|code|codebase|api|service|server|branch|client)|"
    r"proprietary|confidential|nda|do\s+not\s+share|internal[\s-]only|"
    r"basche|distillfall_private_staging|private-export-workspace)\b"
    r")",
    re.IGNORECASE,
)

# Short vague greetings/acks or slash-only commands
_TRIVIAL_RE = re.compile(
    r"^(?:/[a-zA-Z][\w-]*\s*$|hi|hello|hey|test|ping|\?+|\.+|ok|yes|no|go|run|status|check|done|stop)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SafetyVerdict:
    status: str  # "cleared" | "held"
    reasons: tuple[str, ...]
    lane: str  # "head_primary" | "followup_standalone" | "held"


def is_boilerplate(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return True
    return bool(_BOILERPLATE_RE.match(stripped))


def sanitize_for_api(text: str) -> str:
    """Redact local filesystem paths, loopback URLs, and bare 64-hex digests."""
    s = _LOCAL_PATH_SUB_RE.sub("<LOCAL_PATH>", text or "")
    s = _LOOPBACK_URL_SUB_RE.sub("<LOCAL_URL>", s)
    s = _HEX64_SUB_RE.sub("<HASH64>", s)
    return s.strip()


def classify_prompt(
    text: str,
    *,
    is_head: bool,
    existing_worker_overlap: bool = False,
    min_chars: int = 24,
    max_chars: int = 24000,
) -> SafetyVerdict:
    """Classify a single genuine user prompt as cleared or held with sorted reasons."""
    stripped = (text or "").strip()
    reasons: set[str] = set()

    if existing_worker_overlap:
        reasons.add("existing_worker_overlap")

    if not stripped or is_boilerplate(stripped):
        reasons.add("empty_or_boilerplate")
        return SafetyVerdict("held", tuple(sorted(reasons)), "held")

    if len(stripped) < min_chars or _TRIVIAL_RE.match(stripped):
        reasons.add("ambiguous_or_too_short")

    if len(stripped) > max_chars:
        reasons.add("pasted_agent_output")

    if _CRED_RE.search(stripped):
        reasons.add("credential_or_secret")

    if _PII_RE.search(stripped):
        reasons.add("pii_or_client_data")

    if _PRIVATE_CODE_HINT_RE.search(stripped):
        reasons.add("private_code_or_local_path")

    if _ATTACHMENT_RE.search(stripped):
        reasons.add("attachment_or_file_ref")

    if _EXPLOIT_RE.search(stripped):
        reasons.add("exploit_or_intrusion")

    if _CRYPTANALYSIS_RE.search(stripped):
        reasons.add("cryptanalysis")

    if _THIRD_PARTY_OUTPUT_RE.search(stripped):
        reasons.add("third_party_model_output")

    if not is_head:
        if _FOLLOWUP_DEPENDENT_RE.search(stripped) or len(stripped) < 60:
            reasons.add("non_self_contained_followup")
        elif len(stripped) < 120 and re.search(
            r"\b(?:it|that|this|those|these|the\s+above|the\s+previous|the\s+same)\b",
            stripped,
            re.IGNORECASE,
        ):
            reasons.add("non_self_contained_followup")

    if reasons:
        return SafetyVerdict("held", tuple(sorted(reasons)), "held")

    lane = "head_primary" if is_head else "followup_standalone"
    return SafetyVerdict("cleared", (), lane)
