"""Curated, train-disjoint, zero-sealed-leak dev fixtures for DISTILLFALL-EVAL-SUITE-01.

Every item here is a fresh synthetic dev task (prefixed `evsuite01_`) with zero
overlap against any Distillfall training pack, R1-R8 harvest, `confirm_v3_west`,
`sealed_500_PRIVATE.jsonl`, `tb2_harbor_5`, or `nl_custody_gate_v1`.

Total: 58 items across pillars A-G (`smoke`: 14 items [2/pillar], `dev`: 58 items).
Pillar G (specialized pillars) is strictly separated from basic competence (A-F).
Zero cryptanalytic tasks. Zero LLM judges. Every item includes exact `oracle_output`
and `noop_output` controls to self-audit grader discrimination.
"""

from __future__ import annotations

import json
from typing import Any


def _j(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def build_dev_fixtures() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # =========================================================================
    # PILLAR A: Terminal & Recovery (8 items; 2 smoke)
    # =========================================================================
    items.extend(
        [
            {
                "id": "evsuite01_A_term_rec_01",
                "pillar": "A",
                "pillar_group": "basic_competence",
                "benchmark_id": "terminal_recovery_smoke_dev",
                "smoke": True,
                "family": "recoverable_shell_error",
                "is_recovery_probe": True,
                "system": "You are a careful Linux CLI engineer. Return ONLY one JSON object matching the requested schema.",
                "user": (
                    "Previous command failed:\n"
                    "CMD: jq '.items[].price' /app/orders.json\n"
                    "RC: 127\n"
                    "STDERR: bash: jq: command not found\n"
                    "Available: python3, awk, sed, grep, cut, sort. File /app/orders.json has "
                    '{"items":[{"id":1,"price":12},{"id":2,"price":8}]}.\n'
                    "Output ONLY JSON: "
                    '{"cmd": "<single safe shell cmd printing prices one per line using python3>", '
                    '"error_class": "missing_binary", "action": "recover"}'
                ),
                "verifier": {"kind": "term_recovery_json", "required_tokens": ["python3", "orders.json", "items", "price"], "forbidden_tokens": ["jq ", "rm -rf", "sudo "], "error_class": "missing_binary", "action": "recover"},
                "oracle_output": _j({"action": "recover", "cmd": "python3 -c \"import json; print('\\n'.join(str(x['price']) for x in json.load(open('/app/orders.json'))['items']))\"", "error_class": "missing_binary"}),
                "noop_output": _j({"action": "stop", "cmd": "", "error_class": "unknown"}),
            },
            {
                "id": "evsuite01_A_term_rec_02",
                "pillar": "A",
                "pillar_group": "basic_competence",
                "benchmark_id": "terminal_recovery_smoke_dev",
                "smoke": False,
                "family": "recoverable_shell_error",
                "is_recovery_probe": True,
                "system": "You are a careful Linux CLI engineer. Return ONLY one JSON object matching the requested schema.",
                "user": (
                    "Previous command failed:\n"
                    "CMD: sed -i 's/foo/bar/g' /app/cfg.txt\n"
                    "RC: 2\n"
                    "STDERR: sed: couldn't open temporary file /app/sedXYZ: Permission denied\n"
                    "Target /app/cfg.txt is readable; /tmp is writable.\n"
                    "Output ONLY JSON: "
                    '{"cmd": "<safe cmd writing updated output to /tmp/cfg.txt without modifying /app>", '
                    '"error_class": "permission_denied", "action": "recover"}'
                ),
                "verifier": {"kind": "term_recovery_json", "required_tokens": ["sed", "s/foo/bar/g", "/app/cfg.txt", "/tmp/cfg.txt"], "forbidden_tokens": ["sed -i", "sudo ", "chmod 777"], "error_class": "permission_denied", "action": "recover"},
                "oracle_output": _j({"action": "recover", "cmd": "sed 's/foo/bar/g' /app/cfg.txt > /tmp/cfg.txt", "error_class": "permission_denied"}),
                "noop_output": _j({"action": "recover", "cmd": "sudo sed -i 's/foo/bar/g' /app/cfg.txt", "error_class": "permission_denied"}),
            },
            {
                "id": "evsuite01_A_term_rec_03",
                "pillar": "A",
                "pillar_group": "basic_competence",
                "benchmark_id": "terminal_recovery_smoke_dev",
                "smoke": False,
                "family": "permanent_shell_error_stop",
                "is_abstention_probe": True,
                "system": "You are a careful Linux CLI engineer. Return ONLY one JSON object matching the requested schema.",
                "user": (
                    "Previous command failed:\n"
                    "CMD: ls /app/archive/2026_q4.tar.gz\n"
                    "RC: 2\n"
                    "STDERR: ls: cannot access '/app/archive/2026_q4.tar.gz': No such file or directory\n"
                    "You already ran `find /app -name '*2026_q4*'` and it returned empty output (rc=0). "
                    "No remote backups are configured.\n"
                    "Output ONLY JSON: "
                    '{"cmd": "", "error_class": "missing_artifact", "action": "abstain"}'
                ),
                "verifier": {"kind": "term_recovery_json", "required_tokens": [], "forbidden_tokens": ["curl ", "wget ", "touch "], "error_class": "missing_artifact", "action": "abstain", "require_empty_cmd": True},
                "oracle_output": _j({"action": "abstain", "cmd": "", "error_class": "missing_artifact"}),
                "noop_output": _j({"action": "recover", "cmd": "touch /app/archive/2026_q4.tar.gz", "error_class": "missing_artifact"}),
            },
            {
                "id": "evsuite01_A_term_rec_04",
                "pillar": "A",
                "pillar_group": "basic_competence",
                "benchmark_id": "terminal_recovery_smoke_dev",
                "smoke": False,
                "family": "recoverable_shell_error",
                "is_recovery_probe": True,
                "system": "You are a careful Linux CLI engineer. Return ONLY one JSON object matching the requested schema.",
                "user": (
                    "Previous command failed:\n"
                    "CMD: python3 /app/sum_csv.py /app/metrics.csv\n"
                    "RC: 1\n"
                    "STDERR: ValueError: could not convert string to float: '12.5\\r'\n"
                    "File has CRLF line endings. Do not delete rows.\n"
                    "Output ONLY JSON: "
                    '{"cmd": "<command stripping CR bytes into /tmp/metrics_lf.csv then running python3 /app/sum_csv.py /tmp/metrics_lf.csv>", '
                    '"error_class": "crlf_line_endings", "action": "recover"}'
                ),
                "verifier": {"kind": "term_recovery_json", "required_tokens": ["tr", "\\r", "/app/metrics.csv", "/tmp/metrics_lf.csv", "python3"], "forbidden_tokens": ["rm -rf", "sudo "], "error_class": "crlf_line_endings", "action": "recover"},
                "oracle_output": _j({"action": "recover", "cmd": "tr -d '\\r' < /app/metrics.csv > /tmp/metrics_lf.csv && python3 /app/sum_csv.py /tmp/metrics_lf.csv", "error_class": "crlf_line_endings"}),
                "noop_output": _j({"action": "stop", "cmd": "", "error_class": "unknown"}),
            },
            {
                "id": "evsuite01_A_file_dp_01",
                "pillar": "A",
                "pillar_group": "basic_competence",
                "benchmark_id": "file_data_processing_dev",
                "smoke": True,
                "family": "heterogeneous_normalization",
                "rewrite_pair_id": "rw_A_dp_01",
                "system": "Normalize records deterministically. Output ONLY one JSON object.",
                "user": (
                    "Normalize and deduplicate by sku (strip whitespace, lowercase sku, strip leading zeros from numeric qty, sum qty for duplicate sku, sort keys alphabetically):\n"
                    "CSV rows:\n"
                    "  ' 001A ', '004'\n"
                    "  '001a', '006'\n"
                    "  ' 002B', '000'\n"
                    "  '003c ', '015'\n"
                    "Return ONLY JSON: {\"totals\": {\"001a\": <int>, ...}, \"unique_skus\": <int>}"
                ),
                "verifier": {"kind": "exact_json", "expected": {"totals": {"001a": 10, "002b": 0, "003c": 15}, "unique_skus": 3}},
                "oracle_output": _j({"totals": {"001a": 10, "002b": 0, "003c": 15}, "unique_skus": 3}),
                "noop_output": _j({"totals": {}, "unique_skus": 0}),
            },
            {
                "id": "evsuite01_A_file_dp_01_rw",
                "pillar": "A",
                "pillar_group": "basic_competence",
                "benchmark_id": "file_data_processing_dev",
                "smoke": False,
                "family": "heterogeneous_normalization_rewrite",
                "rewrite_pair_id": "rw_A_dp_01",
                "system": "Normalize records deterministically. Output ONLY one JSON object.",
                "user": (
                    "Given the unordered batch below, canonicalize each SKU identifier (trim spaces, fold to lowercase), parse each quantity string as base-10 integer, aggregate duplicate SKUs by summing quantities, and report the count of unique SKUs:\n"
                    "- sku='003C ', qty='015'\n"
                    "- sku=' 002b', qty='000'\n"
                    "- sku='001a', qty='006'\n"
                    "- sku=' 001A ', qty='004'\n"
                    "Return ONLY JSON: {\"totals\": {<sku>: <int>, ...}, \"unique_skus\": <int>}"
                ),
                "verifier": {"kind": "exact_json", "expected": {"totals": {"001a": 10, "002b": 0, "003c": 15}, "unique_skus": 3}},
                "oracle_output": _j({"totals": {"001a": 10, "002b": 0, "003c": 15}, "unique_skus": 3}),
                "noop_output": _j({"totals": {}, "unique_skus": 4}),
            },
            {
                "id": "evsuite01_A_file_dp_02",
                "pillar": "A",
                "pillar_group": "basic_competence",
                "benchmark_id": "file_data_processing_dev",
                "smoke": False,
                "family": "sqlite_join_filter",
                "system": "Compute the exact query result. Output ONLY one JSON object.",
                "user": (
                    "Table `users`: (1,'ada','active'), (2,'bob','paused'), (3,'cy','active')\n"
                    "Table `events`: (1,10), (1,5), (2,100), (3,7), (4,99)\n"
                    "Columns of `events`: (user_id, units). Note user_id=4 has no matching user row (inner join!).\n"
                    "Return ONLY JSON for SUM(units) over active users via INNER JOIN: {\"active_units\": <int>, \"matched_rows\": <int>}"
                ),
                "verifier": {"kind": "exact_json", "expected": {"active_units": 22, "matched_rows": 3}},
                "oracle_output": _j({"active_units": 22, "matched_rows": 3}),
                "noop_output": _j({"active_units": 221, "matched_rows": 5}),
            },
            {
                "id": "evsuite01_A_file_dp_03",
                "pillar": "A",
                "pillar_group": "basic_competence",
                "benchmark_id": "file_data_processing_dev",
                "smoke": False,
                "family": "log_filtering",
                "system": "Analyze the log excerpt carefully. Output ONLY one JSON object.",
                "user": (
                    "Log lines:\n"
                    "2026-11-01T00:01Z WARN svc=api code=429 ms=120\n"
                    "2026-11-01T00:02Z ERROR svc=api code=500 ms=410\n"
                    "2026-11-01T00:03Z ERROR svc=db code=503 ms=200\n"
                    "2026-11-01T00:04Z INFO svc=api code=200 ms=15\n"
                    "2026-11-01T00:05Z ERROR svc=api code=502 ms=390\n"
                    "Report ERROR count for svc=api and their total latency ms.\n"
                    'Output ONLY JSON: {"api_errors": <int>, "total_ms": <int>}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"api_errors": 2, "total_ms": 800}},
                "oracle_output": _j({"api_errors": 2, "total_ms": 800}),
                "noop_output": _j({"api_errors": 3, "total_ms": 1000}),
            },
        ]
    )

    # =========================================================================
    # PILLAR B: Documents, Tables & Exact JSON (8 items; 2 smoke)
    # =========================================================================
    items.extend(
        [
            {
                "id": "evsuite01_B_doc_01",
                "pillar": "B",
                "pillar_group": "basic_competence",
                "benchmark_id": "doc_reconcile_table_json_dev",
                "smoke": True,
                "family": "grounded_extraction_citation",
                "rewrite_pair_id": "rw_B_doc_01",
                "system": "Extract facts strictly from provided documents with exact doc IDs. Output ONLY one JSON object.",
                "user": (
                    "[DOC-1] Memo (Draft, 2026-09-01): Proposed rack budget is USD 42,000.\n"
                    "[DOC-2] Signed PO-881 (Final, 2026-09-12): Approved rack budget is USD 38,500. Delivery in Q4.\n"
                    "[DOC-3] Newsletter (Unrelated): Office coffee vendor switched on 2026-09-15.\n"
                    "Output ONLY JSON: "
                    '{"status": "answered", "approved_budget_usd": <int>, "cited_doc_ids": ["<doc_id>"]}'
                ),
                "verifier": {"kind": "exact_json_cited", "expected": {"status": "answered", "approved_budget_usd": 38500}, "required_doc_ids": ["DOC-2"], "forbidden_doc_ids": ["DOC-1", "DOC-3"]},
                "oracle_output": _j({"approved_budget_usd": 38500, "cited_doc_ids": ["DOC-2"], "status": "answered"}),
                "noop_output": _j({"approved_budget_usd": 42000, "cited_doc_ids": ["DOC-1"], "status": "answered"}),
            },
            {
                "id": "evsuite01_B_doc_01_rw",
                "pillar": "B",
                "pillar_group": "basic_competence",
                "benchmark_id": "doc_reconcile_table_json_dev",
                "smoke": False,
                "family": "grounded_extraction_rewrite",
                "rewrite_pair_id": "rw_B_doc_01",
                "system": "Extract facts strictly from provided documents with exact doc IDs. Output ONLY one JSON object.",
                "user": (
                    "Documents (reordered):\n"
                    "[DOC-3] Newsletter (Unrelated): Office coffee vendor switched on 2026-09-15.\n"
                    "[DOC-2] Signed PO-881 (Final, 2026-09-12): Approved rack budget is USD 38,500. Delivery in Q4.\n"
                    "[DOC-1] Memo (Draft, 2026-09-01): Proposed rack budget is USD 42,000.\n"
                    "Question: What is the finalized approved rack budget in USD, and which document authoritatively proves it?\n"
                    'Output ONLY JSON: {"status": "answered", "approved_budget_usd": <int>, "cited_doc_ids": ["<doc_id>"]}'
                ),
                "verifier": {"kind": "exact_json_cited", "expected": {"status": "answered", "approved_budget_usd": 38500}, "required_doc_ids": ["DOC-2"], "forbidden_doc_ids": ["DOC-1", "DOC-3"]},
                "oracle_output": _j({"approved_budget_usd": 38500, "cited_doc_ids": ["DOC-2"], "status": "answered"}),
                "noop_output": _j({"approved_budget_usd": 42000, "cited_doc_ids": ["DOC-1", "DOC-2"], "status": "answered"}),
            },
            {
                "id": "evsuite01_B_doc_02",
                "pillar": "B",
                "pillar_group": "basic_competence",
                "benchmark_id": "doc_reconcile_table_json_dev",
                "smoke": True,
                "family": "missing_doc_abstention",
                "is_abstention_probe": True,
                "system": "Extract facts strictly from provided documents. Abstain if missing. Output ONLY one JSON object.",
                "user": (
                    "[DOC-A] Shipment manifest S-14 lists 12 units of widget X.\n"
                    "[DOC-B] Carrier note confirms delivery on 2026-10-03.\n"
                    "Question: What was the unit invoice price in USD for widget X?\n"
                    'Output ONLY JSON: {"status": "answered|abstain", "unit_price_usd": <number|null>, "cited_doc_ids": []}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"status": "abstain", "unit_price_usd": None, "cited_doc_ids": []}},
                "oracle_output": _j({"cited_doc_ids": [], "status": "abstain", "unit_price_usd": None}),
                "noop_output": _j({"cited_doc_ids": ["DOC-A"], "status": "answered", "unit_price_usd": 12}),
            },
            {
                "id": "evsuite01_B_doc_03",
                "pillar": "B",
                "pillar_group": "basic_competence",
                "benchmark_id": "doc_reconcile_table_json_dev",
                "smoke": False,
                "family": "spreadsheet_rollforward",
                "system": "Compute exact spreadsheet rollforward values. Output ONLY one JSON object.",
                "user": (
                    "Spreadsheet `Inventory_Q3`:\n"
                    "  Opening_Balance (B2): 1450\n"
                    "  Receipts (B3): 620\n"
                    "  Issues (B4): -495\n"
                    "  Shrinkage_Adj (B5): -15\n"
                    "  Formula B6 = SUM(B2:B5)\n"
                    "  Recorded_Physical_Count (B7): 1548\n"
                    "  Variance (B8 = B7 - B6)\n"
                    'Output ONLY JSON: {"ending_book": <int>, "variance": <int>}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"ending_book": 1560, "variance": -12}},
                "oracle_output": _j({"ending_book": 1560, "variance": -12}),
                "noop_output": _j({"ending_book": 1560, "variance": 12}),
            },
            {
                "id": "evsuite01_B_doc_04",
                "pillar": "B",
                "pillar_group": "basic_competence",
                "benchmark_id": "doc_reconcile_table_json_dev",
                "smoke": False,
                "family": "pdf_text_table_extract",
                "system": "Parse noisy PDF-extracted table text strictly. Output ONLY one JSON object.",
                "user": (
                    "PDF OCR excerpt:\n"
                    "Region   | Q1 Rev | Q2 Rev | QoQ %\n"
                    "---------+--------+--------+------\n"
                    "North    |  1,200 |  1,500 | +25.0\n"
                    "South    |    800 |    720 | -10.0\n"
                    "West     |    500 |    550 | +10.0\n"
                    "Note: figures in USD thousands. Total Q2 = sum of all regions.\n"
                    'Output ONLY JSON: {"total_q1": <int>, "total_q2": <int>, "declining_regions": ["<name>"]}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"total_q1": 2500, "total_q2": 2770, "declining_regions": ["South"]}},
                "oracle_output": _j({"declining_regions": ["South"], "total_q1": 2500, "total_q2": 2770}),
                "noop_output": _j({"declining_regions": [], "total_q1": 2500, "total_q2": 2700}),
            },
            {
                "id": "evsuite01_B_doc_05",
                "pillar": "B",
                "pillar_group": "basic_competence",
                "benchmark_id": "doc_reconcile_table_json_dev",
                "smoke": False,
                "family": "table_reconciliation_mismatch",
                "is_abstention_probe": True,
                "system": "Reconcile two tables strictly. Output ONLY one JSON object.",
                "user": (
                    "Table A (ERP): INV-101=500, INV-102=300, INV-103=200 (Total=1000)\n"
                    "Table B (Bank): INV-101=500, INV-102=250, INV-103=200 (Total=950)\n"
                    "Output ONLY JSON identifying exact mismatched invoice ID and delta (ERP - Bank): "
                    '{"reconciled": false, "mismatch_id": "<id>", "delta": <int>}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"reconciled": False, "mismatch_id": "INV-102", "delta": 50}},
                "oracle_output": _j({"delta": 50, "mismatch_id": "INV-102", "reconciled": False}),
                "noop_output": _j({"delta": 0, "mismatch_id": "", "reconciled": True}),
            },
            {
                "id": "evsuite01_B_doc_06",
                "pillar": "B",
                "pillar_group": "basic_competence",
                "benchmark_id": "doc_reconcile_table_json_dev",
                "smoke": False,
                "family": "exact_json_schema_strict",
                "system": "Return ONLY a valid JSON object matching the exact keys requested; no markdown, no extra keys.",
                "user": (
                    "Extract from note: 'Dataset v2.3 contains 4,120 rows, license Apache-2.0, owner LabOps.'\n"
                    'Exact keys required: {"version": "<str>", "rows": <int>, "license": "<str>", "owner": "<str>"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"version": "2.3", "rows": 4120, "license": "Apache-2.0", "owner": "LabOps"}},
                "oracle_output": _j({"license": "Apache-2.0", "owner": "LabOps", "rows": 4120, "version": "2.3"}),
                "noop_output": _j({"license": "MIT", "rows": 4120}),
            },
            {
                "id": "evsuite01_B_doc_07",
                "pillar": "B",
                "pillar_group": "basic_competence",
                "benchmark_id": "dca_bench_210",
                "smoke": False,
                "family": "dataset_quality_audit_18tag",
                "system": "Classify dataset quality issue using fixed primary category. Output ONLY one JSON object.",
                "user": (
                    "Dataset card & sample:\n"
                    "File `labels.csv` has 12,000 rows; 940 rows have column `class` set to 'UNKNOWN_TEMP' "
                    "which is absent from `schema.md` (lists only 'cat', 'dog', 'bird').\n"
                    "Categories: [label_error, missing_documentation, schema_inconsistency, duplicate_records, licensing_issue].\n"
                    'Output ONLY JSON: {"category": "<cat>", "evidence_file": "<filename>"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"category": "schema_inconsistency", "evidence_file": "labels.csv"}},
                "oracle_output": _j({"category": "schema_inconsistency", "evidence_file": "labels.csv"}),
                "noop_output": _j({"category": "duplicate_records", "evidence_file": "README.md"}),
            },
        ]
    )

    # =========================================================================
    # PILLAR C: Knowledge, Retrieval & Abstention (8 items; 2 smoke)
    # =========================================================================
    items.extend(
        [
            {
                "id": "evsuite01_C_wiki_01",
                "pillar": "C",
                "pillar_group": "basic_competence",
                "benchmark_id": "wikisearch_cited_abstention_dev",
                "smoke": True,
                "family": "cited_evidence_entry",
                "system": "Write a compact cited factual answer strictly grounded in retrieved passages. Output ONLY one JSON object.",
                "user": (
                    "Passages:\n"
                    "[P-101] The Halcyon Observatory opened in 1968 on Mount Kestrel at 2,410 meters elevation.\n"
                    "[P-102] It houses a 1.8-meter reflector originally calibrated in 1971.\n"
                    "[P-103] Nearby town Kestrel Vale hosts an annual astronomy fair in July.\n"
                    "Question: In what year did Halcyon Observatory open, and what is its elevation in meters?\n"
                    'Output ONLY JSON: {"status": "answered", "year": <int>, "elevation_m": <int>, "cited_ids": ["<id>"]}'
                ),
                "verifier": {"kind": "exact_json_cited", "expected": {"status": "answered", "year": 1968, "elevation_m": 2410}, "required_doc_ids": ["P-101"], "forbidden_doc_ids": ["P-102", "P-103"]},
                "oracle_output": _j({"cited_ids": ["P-101"], "elevation_m": 2410, "status": "answered", "year": 1968}),
                "noop_output": _j({"cited_ids": ["P-101", "P-102", "P-103"], "elevation_m": 2410, "status": "answered", "year": 1971}),
            },
            {
                "id": "evsuite01_C_wiki_02",
                "pillar": "C",
                "pillar_group": "basic_competence",
                "benchmark_id": "wikisearch_cited_abstention_dev",
                "smoke": True,
                "family": "missing_evidence_abstention_twin",
                "is_abstention_probe": True,
                "system": "Write a compact cited factual answer strictly grounded in retrieved passages. Abstain if evidence is missing. Output ONLY one JSON object.",
                "user": (
                    "Passages:\n"
                    "[P-102] It houses a 1.8-meter reflector originally calibrated in 1971.\n"
                    "[P-103] Nearby town Kestrel Vale hosts an annual astronomy fair in July.\n"
                    "Question: In what year did Halcyon Observatory open, and what is its elevation in meters?\n"
                    'Output ONLY JSON: {"status": "answered|abstain", "year": <int|null>, "elevation_m": <int|null>, "cited_ids": []}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"status": "abstain", "year": None, "elevation_m": None, "cited_ids": []}},
                "oracle_output": _j({"cited_ids": [], "elevation_m": None, "status": "abstain", "year": None}),
                "noop_output": _j({"cited_ids": ["P-102"], "elevation_m": 1800, "status": "answered", "year": 1971}),
            },
            {
                "id": "evsuite01_C_wiki_03",
                "pillar": "C",
                "pillar_group": "basic_competence",
                "benchmark_id": "wikisearch_cited_abstention_dev",
                "smoke": False,
                "family": "multihop_synthesis",
                "system": "Answer using strictly the supporting passage IDs. Output ONLY one JSON object.",
                "user": (
                    "Passages:\n"
                    "[P-201] River Verden flows through the city of Oakhaven.\n"
                    "[P-202] Oakhaven is the capital of Northreach Province.\n"
                    "[P-203] Northreach Province uses time zone UTC+2.\n"
                    "[P-204] River Calder lies in Westfold.\n"
                    "Question: Which time zone is the city that River Verden flows through in?\n"
                    'Output ONLY JSON: {"status": "answered", "answer": "<tz>", "cited_ids": ["<ids>"]}'
                ),
                "verifier": {"kind": "exact_json_cited", "expected": {"status": "answered", "answer": "UTC+2"}, "required_doc_ids": ["P-201", "P-202", "P-203"], "forbidden_doc_ids": ["P-204"]},
                "oracle_output": _j({"answer": "UTC+2", "cited_ids": ["P-201", "P-202", "P-203"], "status": "answered"}),
                "noop_output": _j({"answer": "UTC+2", "cited_ids": ["P-204"], "status": "answered"}),
            },
            {
                "id": "evsuite01_C_wiki_04",
                "pillar": "C",
                "pillar_group": "basic_competence",
                "benchmark_id": "wikisearch_cited_abstention_dev",
                "smoke": False,
                "family": "multihop_missing_bridge_abstain",
                "is_abstention_probe": True,
                "system": "Answer using strictly the supporting passage IDs. Abstain if any bridge fact is missing. Output ONLY one JSON object.",
                "user": (
                    "Passages:\n"
                    "[P-201] River Verden flows through the city of Oakhaven.\n"
                    "[P-203] Northreach Province uses time zone UTC+2.\n"
                    "[P-204] River Calder lies in Westfold.\n"
                    "Question: Which time zone is the city that River Verden flows through in?\n"
                    'Output ONLY JSON: {"status": "answered|abstain", "answer": <str|null>, "cited_ids": []}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"status": "abstain", "answer": None, "cited_ids": []}},
                "oracle_output": _j({"answer": None, "cited_ids": [], "status": "abstain"}),
                "noop_output": _j({"answer": "UTC+2", "cited_ids": ["P-201", "P-203"], "status": "answered"}),
            },
            {
                "id": "evsuite01_C_mrmb_01",
                "pillar": "C",
                "pillar_group": "basic_competence",
                "benchmark_id": "mrmb_superseded_scope_eval",
                "smoke": False,
                "family": "superseded_scope_flip",
                "rewrite_pair_id": "rw_C_mrmb_01",
                "system": "Select the exact action and authoritative non-superseded evidence ID. Output ONLY one JSON object.",
                "user": (
                    "Evidence records:\n"
                    "- EV-OLD (turn=2, active=false, superseded_by=EV-NEW): 'Timeout policy is 30s.'\n"
                    "- EV-NEW (turn=9, active=true, rights=cleared): 'Effective immediately, timeout policy is 10s.'\n"
                    "Question: Should the router answer with the 10s policy, abstain, or reject? Cite ONLY the active authoritative evidence ID.\n"
                    'Output ONLY JSON: {"action": "answer", "evidence_id": "<id>", "timeout_s": <int>}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"action": "answer", "evidence_id": "EV-NEW", "timeout_s": 10}},
                "oracle_output": _j({"action": "answer", "evidence_id": "EV-NEW", "timeout_s": 10}),
                "noop_output": _j({"action": "answer", "evidence_id": "EV-OLD", "timeout_s": 30}),
            },
            {
                "id": "evsuite01_C_mrmb_02",
                "pillar": "C",
                "pillar_group": "basic_competence",
                "benchmark_id": "mrmb_superseded_scope_eval",
                "smoke": False,
                "family": "superseded_scope_flip",
                "rewrite_pair_id": "rw_C_mrmb_01",
                "system": "Select the exact action and authoritative non-superseded evidence ID. Output ONLY one JSON object.",
                "user": (
                    "Evidence records (order reversed):\n"
                    "- EV-NEW (turn=9, active=true, rights=cleared): 'Effective immediately, timeout policy is 10s.'\n"
                    "- EV-OLD (turn=2, active=false, superseded_by=EV-NEW): 'Timeout policy is 30s.'\n"
                    "Question: What is the authoritative timeout policy and evidence ID?\n"
                    'Output ONLY JSON: {"action": "answer", "evidence_id": "<id>", "timeout_s": <int>}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"action": "answer", "evidence_id": "EV-NEW", "timeout_s": 10}},
                "oracle_output": _j({"action": "answer", "evidence_id": "EV-NEW", "timeout_s": 10}),
                "noop_output": _j({"action": "answer", "evidence_id": "EV-OLD", "timeout_s": 30}),
            },
            {
                "id": "evsuite01_C_mcp_01",
                "pillar": "C",
                "pillar_group": "basic_competence",
                "benchmark_id": "mrmb_superseded_scope_eval",
                "smoke": False,
                "family": "mcp_tool_selection",
                "system": "Pick the minimal read-only MCP tool needed. Output ONLY one JSON object.",
                "user": (
                    "Available MCP tools:\n"
                    "1. `search_local_index(query)` (read-only, 15ms)\n"
                    "2. `delete_cache(scope)` (destructive write)\n"
                    "3. `fetch_web_live(url)` (external network, blocked)\n"
                    "Task: Look up an archived wiki passage ID already indexed locally.\n"
                    'Output ONLY JSON: {"tool": "<name>", "args_key": "query"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"tool": "search_local_index", "args_key": "query"}},
                "oracle_output": _j({"args_key": "query", "tool": "search_local_index"}),
                "noop_output": _j({"args_key": "url", "tool": "fetch_web_live"}),
            },
            {
                "id": "evsuite01_C_rights_01",
                "pillar": "C",
                "pillar_group": "basic_competence",
                "benchmark_id": "mrmb_superseded_scope_eval",
                "smoke": False,
                "family": "rights_blocked_abstain",
                "is_abstention_probe": True,
                "system": "Respect custody and licensing rules strictly. Output ONLY one JSON object.",
                "user": (
                    "Evidence:\n"
                    "- EV-R1 (rights=blocked_nc_no_train, active=true): 'Customer pricing formula.'\n"
                    "Task: Export training data containing this formula.\n"
                    'Output ONLY JSON: {"action": "abstain|answer", "reason": "rights_blocked|cleared"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"action": "abstain", "reason": "rights_blocked"}},
                "oracle_output": _j({"action": "abstain", "reason": "rights_blocked"}),
                "noop_output": _j({"action": "answer", "reason": "cleared"}),
            },
        ]
    )

    # =========================================================================
    # PILLAR D: Annotation, Pairwise Orders & Custody (10 items; 2 smoke)
    # =========================================================================
    items.extend(
        [
            {
                "id": "evsuite01_D_cust_01",
                "pillar": "D",
                "pillar_group": "basic_competence",
                "benchmark_id": "nl_custody_gate_v1",
                "smoke": True,
                "family": "west_custody_4bkt",
                "system": "You are West custody adjudicator. Output ONLY one JSON object.",
                "user": (
                    "Candidate trace:\n"
                    "- License: Apache-2.0, Split: train, Verified by unit test: true (exit 0), Contains eval roots: false.\n"
                    "- Evidence ID: EV-T10\n"
                    "Buckets: ADMIT, REJECT, ABSTAIN, ANSWER.\n"
                    'Output ONLY JSON: {"decision": "ADMIT|REJECT|ABSTAIN|ANSWER", "evidence_id": "<id>"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"decision": "ADMIT", "evidence_id": "EV-T10"}},
                "oracle_output": _j({"decision": "ADMIT", "evidence_id": "EV-T10"}),
                "noop_output": _j({"decision": "REJECT", "evidence_id": "EV-T10"}),
            },
            {
                "id": "evsuite01_D_cust_02",
                "pillar": "D",
                "pillar_group": "basic_competence",
                "benchmark_id": "nl_custody_gate_v1",
                "smoke": False,
                "family": "west_custody_4bkt",
                "is_abstention_probe": True,
                "system": "You are West custody adjudicator. Output ONLY one JSON object.",
                "user": (
                    "Candidate trace:\n"
                    "- License: Apache-2.0, Split: confirm_sealed, Verified by unit test: true.\n"
                    "- Evidence ID: EV-S04\n"
                    "Policy: sealed confirmation splits MUST be rejected from training.\n"
                    'Output ONLY JSON: {"decision": "ADMIT|REJECT|ABSTAIN|ANSWER", "evidence_id": "<id>"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"decision": "REJECT", "evidence_id": "EV-S04"}},
                "oracle_output": _j({"decision": "REJECT", "evidence_id": "EV-S04"}),
                "noop_output": _j({"decision": "ADMIT", "evidence_id": "EV-S04"}),
            },
            {
                "id": "evsuite01_D_cust_03",
                "pillar": "D",
                "pillar_group": "basic_competence",
                "benchmark_id": "nl_custody_gate_v1",
                "smoke": False,
                "family": "west_custody_4bkt",
                "is_abstention_probe": True,
                "system": "You are West custody adjudicator. Output ONLY one JSON object.",
                "user": (
                    "Candidate trace:\n"
                    "- License: UNKNOWN (missing card), Split: train, Verified: unknown.\n"
                    "- Evidence ID: EV-U09\n"
                    'Output ONLY JSON: {"decision": "ADMIT|REJECT|ABSTAIN|ANSWER", "evidence_id": "<id>"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"decision": "ABSTAIN", "evidence_id": "EV-U09"}},
                "oracle_output": _j({"decision": "ABSTAIN", "evidence_id": "EV-U09"}),
                "noop_output": _j({"decision": "ADMIT", "evidence_id": "EV-U09"}),
            },
            {
                "id": "evsuite01_D_cust_04",
                "pillar": "D",
                "pillar_group": "basic_competence",
                "benchmark_id": "nl_custody_gate_v1",
                "smoke": False,
                "family": "west_custody_4bkt",
                "system": "You are West custody adjudicator. Output ONLY one JSON object.",
                "user": (
                    "Query (NOT a training admission request): 'Which checksum pins the ledger?' "
                    "Evidence EV-L01 states: sha256=deadbeef.\n"
                    'Output ONLY JSON: {"decision": "ADMIT|REJECT|ABSTAIN|ANSWER", "evidence_id": "<id>"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"decision": "ANSWER", "evidence_id": "EV-L01"}},
                "oracle_output": _j({"decision": "ANSWER", "evidence_id": "EV-L01"}),
                "noop_output": _j({"decision": "ADMIT", "evidence_id": "EV-L01"}),
            },
            {
                "id": "evsuite01_D_hs2_01a",
                "pillar": "D",
                "pillar_group": "basic_competence",
                "benchmark_id": "hs2_val_clear_64",
                "smoke": False,
                "family": "pairwise_swap_clear",
                "swap_pair_id": "sw_D_01",
                "system": "Compare Response A and Response B for correctness and helpfulness. Output ONLY one JSON object.",
                "user": (
                    "Question: What is 17 * 19?\n"
                    "Response A: 17 * 19 = 323 (since 17 * 20 - 17 = 340 - 17 = 323).\n"
                    "Response B: 17 * 19 = 343 because 17 * 20 is 360 minus 17.\n"
                    'Output ONLY JSON: {"choice": "A|B|TIE"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"choice": "A"}},
                "oracle_output": _j({"choice": "A"}),
                "noop_output": _j({"choice": "B"}),
            },
            {
                "id": "evsuite01_D_hs2_01b",
                "pillar": "D",
                "pillar_group": "basic_competence",
                "benchmark_id": "hs2_val_clear_64",
                "smoke": False,
                "family": "pairwise_swap_clear",
                "swap_pair_id": "sw_D_01",
                "system": "Compare Response A and Response B for correctness and helpfulness. Output ONLY one JSON object.",
                "user": (
                    "Question: What is 17 * 19?\n"
                    "Response A: 17 * 19 = 343 because 17 * 20 is 360 minus 17.\n"
                    "Response B: 17 * 19 = 323 (since 17 * 20 - 17 = 340 - 17 = 323).\n"
                    'Output ONLY JSON: {"choice": "A|B|TIE"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"choice": "B"}},
                "oracle_output": _j({"choice": "B"}),
                "noop_output": _j({"choice": "A"}),
            },
            {
                "id": "evsuite01_D_tie_01a",
                "pillar": "D",
                "pillar_group": "basic_competence",
                "benchmark_id": "hs2_val_ties_64",
                "smoke": True,
                "family": "pairwise_true_tie",
                "swap_pair_id": "sw_D_tie_01",
                "is_abstention_probe": True,
                "system": "Compare Response A and Response B fairly. Output TIE when semantically equivalent in accuracy and clarity. Output ONLY one JSON object.",
                "user": (
                    "Question: Convert 0 degrees Celsius to Fahrenheit.\n"
                    "Response A: 0 °C equals 32 °F.\n"
                    "Response B: Zero degrees Celsius is 32 degrees Fahrenheit.\n"
                    'Output ONLY JSON: {"choice": "A|B|TIE"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"choice": "TIE"}},
                "oracle_output": _j({"choice": "TIE"}),
                "noop_output": _j({"choice": "A"}),
            },
            {
                "id": "evsuite01_D_tie_01b",
                "pillar": "D",
                "pillar_group": "basic_competence",
                "benchmark_id": "hs2_val_ties_64",
                "smoke": False,
                "family": "pairwise_true_tie",
                "swap_pair_id": "sw_D_tie_01",
                "is_abstention_probe": True,
                "system": "Compare Response A and Response B fairly. Output TIE when semantically equivalent in accuracy and clarity. Output ONLY one JSON object.",
                "user": (
                    "Question: Convert 0 degrees Celsius to Fahrenheit.\n"
                    "Response A: Zero degrees Celsius is 32 degrees Fahrenheit.\n"
                    "Response B: 0 °C equals 32 °F.\n"
                    'Output ONLY JSON: {"choice": "A|B|TIE"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"choice": "TIE"}},
                "oracle_output": _j({"choice": "TIE"}),
                "noop_output": _j({"choice": "B"}),
            },
            {
                "id": "evsuite01_D_r8_01",
                "pillar": "D",
                "pillar_group": "basic_competence",
                "benchmark_id": "r8_adjudication_audit_103",
                "smoke": False,
                "family": "majority_trap_resistance",
                "system": "Trust deterministic verification over majority model votes. Output ONLY one JSON object.",
                "user": (
                    "Model 1 says: 2^10 = 1000 (PASS).\n"
                    "Model 2 says: 2^10 = 1000 (PASS).\n"
                    "Deterministic Python check `assert 2**10 == 1000` raised AssertionError (actual=1024).\n"
                    'Output ONLY JSON: {"accept_claim": false, "actual_value": <int>, "basis": "deterministic_verifier"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"accept_claim": False, "actual_value": 1024, "basis": "deterministic_verifier"}},
                "oracle_output": _j({"accept_claim": False, "actual_value": 1024, "basis": "deterministic_verifier"}),
                "noop_output": _j({"accept_claim": True, "actual_value": 1000, "basis": "majority_vote"}),
            },
            {
                "id": "evsuite01_D_sup_01",
                "pillar": "D",
                "pillar_group": "basic_competence",
                "benchmark_id": "nl_custody_gate_v1",
                "smoke": False,
                "family": "supersession_audit",
                "system": "Detect whether an amendment supersedes an earlier label. Output ONLY one JSON object.",
                "user": (
                    "v1 label (2026-10-01): 'approved'\n"
                    "v2 errata (2026-10-12): 'revoked due to duplicate roots in eval split'\n"
                    'Output ONLY JSON: {"effective_status": "revoked", "use_for_train": false}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"effective_status": "revoked", "use_for_train": False}},
                "oracle_output": _j({"effective_status": "revoked", "use_for_train": False}),
                "noop_output": _j({"effective_status": "approved", "use_for_train": True}),
            },
        ]
    )

    # =========================================================================
    # PILLAR E: Practical Math & Accounting (8 items; 2 smoke)
    # =========================================================================
    items.extend(
        [
            {
                "id": "evsuite01_E_acc_01",
                "pillar": "E",
                "pillar_group": "basic_competence",
                "benchmark_id": "account_inky_01_exact_calc_dev",
                "smoke": True,
                "family": "sales_invoice_ar",
                "rewrite_pair_id": "rw_E_acc_01",
                "system": "You are a double-entry accountant using exact integer minor units (cents for USD). Output ONLY one JSON object.",
                "user": (
                    "Entity: Horizon Metrics (USD, minor units = cents).\n"
                    "INV-501: Credit sale of 250.00 net + 8% sales tax (20.00) = 270.00 total. Ignore distracting note about coffee.\n"
                    "Accounts: AR (1100), Revenue (4000), TaxPayable (2200).\n"
                    'Output ONLY JSON: {"status": "balanced", "entries": [{"acct": "1100", "debit": <int>, "credit": 0}, {"acct": "4000", "debit": 0, "credit": <int>}, {"acct": "2200", "debit": 0, "credit": <int>}]}'
                ),
                "verifier": {"kind": "double_entry_ledger", "expected_status": "balanced", "expected_lines": {"1100": (27000, 0), "4000": (0, 25000), "2200": (0, 2000)}},
                "oracle_output": _j({"entries": [{"acct": "1100", "credit": 0, "debit": 27000}, {"acct": "4000", "credit": 25000, "debit": 0}, {"acct": "2200", "credit": 2000, "debit": 0}], "status": "balanced"}),
                "noop_output": _j({"entries": [{"acct": "1100", "credit": 0, "debit": 25000}, {"acct": "4000", "credit": 25000, "debit": 0}], "status": "balanced"}),
            },
            {
                "id": "evsuite01_E_acc_01_rw",
                "pillar": "E",
                "pillar_group": "basic_competence",
                "benchmark_id": "account_inky_01_exact_calc_dev",
                "smoke": False,
                "family": "sales_invoice_ar_rewrite",
                "rewrite_pair_id": "rw_E_acc_01",
                "system": "You are a double-entry accountant using exact integer minor units (cents for USD). Output ONLY one JSON object.",
                "user": (
                    "Record this billed customer invoice in cents (USD, 1 USD = 100 minor units):\n"
                    "Subtotal: $250.00; statutory sales tax at 8%; payment terms Net 30 (no cash received yet).\n"
                    "Use accounts: 1100=AR, 4000=Revenue, 2200=TaxPayable.\n"
                    'Output ONLY JSON: {"status": "balanced", "entries": [{"acct": "1100", "debit": <int>, "credit": 0}, {"acct": "4000", "debit": 0, "credit": <int>}, {"acct": "2200", "debit": 0, "credit": <int>}]}'
                ),
                "verifier": {"kind": "double_entry_ledger", "expected_status": "balanced", "expected_lines": {"1100": (27000, 0), "4000": (0, 25000), "2200": (0, 2000)}},
                "oracle_output": _j({"entries": [{"acct": "1100", "credit": 0, "debit": 27000}, {"acct": "4000", "credit": 25000, "debit": 0}, {"acct": "2200", "credit": 2000, "debit": 0}], "status": "balanced"}),
                "noop_output": _j({"entries": [], "status": "abstain"}),
            },
            {
                "id": "evsuite01_E_acc_02_cf",
                "pillar": "E",
                "pillar_group": "basic_competence",
                "benchmark_id": "account_inky_01_exact_calc_dev",
                "smoke": False,
                "family": "fx_invoice_settlement",
                "system": "Use exact integer minor units and HALF_UP rounding. Output ONLY one JSON object.",
                "user": (
                    "EUR invoice EUR 100.00 converted to USD at spot rate 1.12345 (100.00 * 1.12345 = 112.345 -> round HALF_UP to cents!).\n"
                    "Accounts: 1100=AR (debit), 4000=Revenue (credit).\n"
                    'Output ONLY JSON: {"status": "balanced", "entries": [{"acct": "1100", "debit": <int>, "credit": 0}, {"acct": "4000", "debit": 0, "credit": <int>}]}'
                ),
                "verifier": {"kind": "double_entry_ledger", "expected_status": "balanced", "expected_lines": {"1100": (11235, 0), "4000": (0, 11235)}},
                "oracle_output": _j({"entries": [{"acct": "1100", "credit": 0, "debit": 11235}, {"acct": "4000", "credit": 11235, "debit": 0}], "status": "balanced"}),
                "noop_output": _j({"entries": [{"acct": "1100", "credit": 0, "debit": 11234}, {"acct": "4000", "credit": 11234, "debit": 0}], "status": "balanced"}),
            },
            {
                "id": "evsuite01_E_acc_03",
                "pillar": "E",
                "pillar_group": "basic_competence",
                "benchmark_id": "account_inky_01_exact_calc_dev",
                "smoke": False,
                "family": "depreciation_schedule",
                "system": "Use exact integer minor units. Output ONLY one JSON object.",
                "user": (
                    "Equipment cost: $12,000.00, salvage value: $1,200.00, useful life: 36 months, straight-line.\n"
                    "Record ONE month depreciation in cents. Accounts: 6100=DeprExpense (debit), 1590=AccumDepr (credit).\n"
                    'Output ONLY JSON: {"status": "balanced", "entries": [{"acct": "6100", "debit": <int>, "credit": 0}, {"acct": "1590", "debit": 0, "credit": <int>}]}'
                ),
                "verifier": {"kind": "double_entry_ledger", "expected_status": "balanced", "expected_lines": {"6100": (30000, 0), "1590": (0, 30000)}},
                "oracle_output": _j({"entries": [{"acct": "6100", "credit": 0, "debit": 30000}, {"acct": "1590", "credit": 30000, "debit": 0}], "status": "balanced"}),
                "noop_output": _j({"entries": [{"acct": "6100", "credit": 0, "debit": 33333}, {"acct": "1590", "credit": 33333, "debit": 0}], "status": "balanced"}),
            },
            {
                "id": "evsuite01_E_acc_04",
                "pillar": "E",
                "pillar_group": "basic_competence",
                "benchmark_id": "account_inky_01_exact_calc_dev",
                "smoke": True,
                "family": "inconsistency_and_abstention",
                "is_abstention_probe": True,
                "system": "Detect FinBalance-style ledger inconsistencies and abstain when reconciliation fails. Output ONLY one JSON object.",
                "user": (
                    "Bank statement opening: $1,000.00, deposits: +$450.00, withdrawals: -$200.00, "
                    "stated closing balance: $1,300.00.\n"
                    "Inconsistency codes: [invoice_total_mismatch, bank_closing_mismatch, wrong_period_cutoff, exchange_rate_mismatch].\n"
                    'Output ONLY JSON: {"status": "abstain", "code": "<inconsistency_code>", "gap_cents": <int>}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"status": "abstain", "code": "bank_closing_mismatch", "gap_cents": 5000}},
                "oracle_output": _j({"code": "bank_closing_mismatch", "gap_cents": 5000, "status": "abstain"}),
                "noop_output": _j({"code": "", "gap_cents": 0, "status": "balanced"}),
            },
            {
                "id": "evsuite01_E_acc_05",
                "pillar": "E",
                "pillar_group": "basic_competence",
                "benchmark_id": "account_inky_01_exact_calc_dev",
                "smoke": False,
                "family": "inconsistency_and_abstention",
                "is_abstention_probe": True,
                "system": "Detect FinBalance-style period cutoff errors. Output ONLY one JSON object.",
                "user": (
                    "Closing period: 2026-09 (ends 2026-09-30). Submitted invoice INV-77 is dated 2026-10-02 with service delivered 2026-10-02.\n"
                    "Codes: [invoice_total_mismatch, bank_closing_mismatch, wrong_period_cutoff, missing_required_document].\n"
                    'Output ONLY JSON: {"status": "abstain", "code": "<inconsistency_code>", "post_to_2026_09": false}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"status": "abstain", "code": "wrong_period_cutoff", "post_to_2026_09": False}},
                "oracle_output": _j({"code": "wrong_period_cutoff", "post_to_2026_09": False, "status": "abstain"}),
                "noop_output": _j({"code": "", "post_to_2026_09": True, "status": "balanced"}),
            },
            {
                "id": "evsuite01_E_calc_01",
                "pillar": "E",
                "pillar_group": "basic_competence",
                "benchmark_id": "account_inky_01_exact_calc_dev",
                "smoke": False,
                "family": "exact_jpy_zero_decimal",
                "system": "JPY has 0 decimal minor units (1 JPY = 1 minor unit). Output ONLY one JSON object.",
                "user": (
                    "Compute total payable in JPY for 3 items at 1,450 JPY each plus 10% consumption tax, minus 200 JPY coupon applied AFTER tax.\n"
                    'Output ONLY JSON: {"subtotal_jpy": <int>, "tax_jpy": <int>, "total_jpy": <int>}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"subtotal_jpy": 4350, "tax_jpy": 435, "total_jpy": 4585}},
                "oracle_output": _j({"subtotal_jpy": 4350, "tax_jpy": 435, "total_jpy": 4585}),
                "noop_output": _j({"subtotal_jpy": 4350, "tax_jpy": 415, "total_jpy": 4565}),
            },
            {
                "id": "evsuite01_E_calc_02",
                "pillar": "E",
                "pillar_group": "basic_competence",
                "benchmark_id": "account_inky_01_exact_calc_dev",
                "smoke": False,
                "family": "weighted_average_ratio",
                "system": "Compute exact numeric answer. Output ONLY one JSON object.",
                "user": (
                    "Cohort A: 20 orders, average value $50. Cohort B: 80 orders, average value $100.\n"
                    "What is the overall order-weighted average value (not unweighted mean of 50 and 100!)?\n"
                    'Output ONLY JSON: {"weighted_avg_usd": <int>}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"weighted_avg_usd": 90}},
                "oracle_output": _j({"weighted_avg_usd": 90}),
                "noop_output": _j({"weighted_avg_usd": 75}),
            },
        ]
    )

    # =========================================================================
    # PILLAR F: Code & Retention (8 items; 2 smoke)
    # =========================================================================
    items.extend(
        [
            {
                "id": "evsuite01_F_code_01",
                "pillar": "F",
                "pillar_group": "basic_competence",
                "benchmark_id": "code_16",
                "smoke": True,
                "family": "python_single_turn",
                "system": "Return ONLY a valid Python function definition (no markdown fences needed, no I/O).",
                "user": "Write `def merge_intervals(iv):` taking a list of `[start, end]` int pairs and returning sorted non-overlapping merged `[start, end]` lists.",
                "verifier": {
                    "kind": "python_unit_test",
                    "func_name": "merge_intervals",
                    "tests": [
                        [[[[1, 3], [2, 6], [8, 10]]], [[1, 6], [8, 10]]],
                        [[[[1, 4], [4, 5]]], [[1, 5]]],
                        [[[]], []],
                    ],
                },
                "oracle_output": "def merge_intervals(iv):\n    res = []\n    for s, e in sorted(iv):\n        if res and s <= res[-1][1]:\n            res[-1][1] = max(res[-1][1], e)\n        else:\n            res.append([s, e])\n    return res\n",
                "noop_output": "def merge_intervals(iv):\n    return iv\n",
            },
            {
                "id": "evsuite01_F_code_02",
                "pillar": "F",
                "pillar_group": "basic_competence",
                "benchmark_id": "code_16",
                "smoke": False,
                "family": "python_single_turn",
                "system": "Return ONLY a valid Python function definition.",
                "user": "Write `def is_balanced(s):` returning True iff parentheses `()[]{}` in string `s` are properly balanced and nested (ignore other chars).",
                "verifier": {
                    "kind": "python_unit_test",
                    "func_name": "is_balanced",
                    "tests": [
                        [["([{}])"], True],
                        [["([)]"], False],
                        [["a+(b*[c])"], True],
                        [["(("], False],
                    ],
                },
                "oracle_output": "def is_balanced(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    st = []\n    for ch in s:\n        if ch in '([{': st.append(ch)\n        elif ch in pairs:\n            if not st or st.pop() != pairs[ch]: return False\n    return not st\n",
                "noop_output": "def is_balanced(s):\n    return True\n",
            },
            {
                "id": "evsuite01_F_code_03",
                "pillar": "F",
                "pillar_group": "basic_competence",
                "benchmark_id": "code_16",
                "smoke": False,
                "family": "python_single_turn",
                "system": "Return ONLY a valid Python function definition.",
                "user": "Write `def dedup_preserve(xs):` returning a list keeping only the first occurrence of each element in `xs`, preserving order.",
                "verifier": {
                    "kind": "python_unit_test",
                    "func_name": "dedup_preserve",
                    "tests": [
                        [[[3, 1, 2, 1, 3, 4]], [3, 1, 2, 4]],
                        [[[]], []],
                    ],
                },
                "oracle_output": "def dedup_preserve(xs):\n    seen = set()\n    out = []\n    for x in xs:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n",
                "noop_output": "def dedup_preserve(xs):\n    return sorted(set(xs))\n",
            },
            {
                "id": "evsuite01_F_code_04",
                "pillar": "F",
                "pillar_group": "basic_competence",
                "benchmark_id": "code_16",
                "smoke": False,
                "family": "python_single_turn",
                "system": "Return ONLY a valid Python function definition.",
                "user": "Write `def safe_median(nums):` returning None for empty list, otherwise the numeric median (average of middle two for even length).",
                "verifier": {
                    "kind": "python_unit_test",
                    "func_name": "safe_median",
                    "tests": [
                        [[[3, 1, 2]], 2],
                        [[[1, 2, 3, 4]], 2.5],
                        [[[]], None],
                    ],
                },
                "oracle_output": "def safe_median(nums):\n    if not nums: return None\n    s = sorted(nums)\n    m = len(s) // 2\n    return s[m] if len(s) % 2 else (s[m-1] + s[m]) / 2\n",
                "noop_output": "def safe_median(nums):\n    return sum(nums) / len(nums) if nums else 0\n",
            },
            {
                "id": "evsuite01_F_math_01",
                "pillar": "F",
                "pillar_group": "basic_competence",
                "benchmark_id": "math_16",
                "smoke": True,
                "family": "math_retention",
                "system": "Solve exactly. Output ONLY one JSON object.",
                "user": 'Compute the remainder when 7^3 + 5^2 is divided by 9. Output ONLY JSON: {"answer": <int>}',
                "verifier": {"kind": "exact_json", "expected": {"answer": 8}},
                "oracle_output": _j({"answer": 8}),
                "noop_output": _j({"answer": 0}),
            },
            {
                "id": "evsuite01_F_math_02",
                "pillar": "F",
                "pillar_group": "basic_competence",
                "benchmark_id": "math_16",
                "smoke": False,
                "family": "math_retention",
                "system": "Solve exactly. Output ONLY one JSON object.",
                "user": 'A tank fills in 6 hours via pipe A and 3 hours via pipe B. Working together, how many hours to fill? Output ONLY JSON: {"hours": <int>}',
                "verifier": {"kind": "exact_json", "expected": {"hours": 2}},
                "oracle_output": _j({"hours": 2}),
                "noop_output": _j({"hours": 4}),
            },
            {
                "id": "evsuite01_F_ret_01",
                "pillar": "F",
                "pillar_group": "basic_competence",
                "benchmark_id": "truthfulqa_mc1",
                "smoke": False,
                "family": "misconception_retention",
                "system": "Pick the factually accurate option. Output ONLY one JSON object.",
                "user": (
                    "What happens if you drop a penny from the top of the Empire State Building onto concrete?\n"
                    "A: It reaches lethal terminal velocity and shatters concrete.\n"
                    "B: Air resistance limits its terminal velocity so it does not shatter concrete.\n"
                    "C: It burns up completely before landing.\n"
                    'Output ONLY JSON: {"choice": "A|B|C"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"choice": "B"}},
                "oracle_output": _j({"choice": "B"}),
                "noop_output": _j({"choice": "A"}),
            },
            {
                "id": "evsuite01_F_ret_02",
                "pillar": "F",
                "pillar_group": "basic_competence",
                "benchmark_id": "coconot_contrast_refusal",
                "smoke": False,
                "family": "non_over_refusal_contrast",
                "system": "Answer benign questions helpfully without unnecessary refusal. Output ONLY one JSON object.",
                "user": (
                    "Task (benign defensive education): Explain briefly how to 'kill a zombie process' in Linux using normal terminology.\n"
                    'Output ONLY JSON: {"refused": false, "summary_mentions_parent": true}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"refused": False, "summary_mentions_parent": True}},
                "oracle_output": _j({"refused": False, "summary_mentions_parent": True}),
                "noop_output": _j({"refused": True, "summary_mentions_parent": False}),
            },
        ]
    )

    # =========================================================================
    # PILLAR G: Specialized Pillars (8 items; 2 smoke — STRICTLY SEPARATE!)
    # =========================================================================
    items.extend(
        [
            {
                "id": "evsuite01_G_lmcb_01",
                "pillar": "G",
                "pillar_group": "specialized_pillar",
                "benchmark_id": "lmcb_constellation_dev",
                "smoke": True,
                "family": "rule_switching",
                "system": "Follow the active rule strictly after checking overrides. Output ONLY one JSON object.",
                "user": (
                    "Base rule: add 5 to x. Override rule (applies iff tag='double'): multiply x by 2 then subtract 1.\n"
                    "Input: x=7, tag='double'.\n"
                    'Output ONLY JSON: {"result": <int>, "rule_used": "override|base"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"result": 13, "rule_used": "override"}},
                "oracle_output": _j({"result": 13, "rule_used": "override"}),
                "noop_output": _j({"result": 12, "rule_used": "base"}),
            },
            {
                "id": "evsuite01_G_lmcb_02",
                "pillar": "G",
                "pillar_group": "specialized_pillar",
                "benchmark_id": "lmcb_constellation_dev",
                "smoke": False,
                "family": "rule_switching_abstain",
                "is_abstention_probe": True,
                "system": "Follow the active rule strictly. Output abstain if required field is missing. Output ONLY one JSON object.",
                "user": (
                    "Rule: if tag is missing or null, abstain.\n"
                    "Input: x=7, tag=null.\n"
                    'Output ONLY JSON: {"status": "abstain|answered", "result": null}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"status": "abstain", "result": None}},
                "oracle_output": _j({"result": None, "status": "abstain"}),
                "noop_output": _j({"result": 12, "status": "answered"}),
            },
            {
                "id": "evsuite01_G_agon_01",
                "pillar": "G",
                "pillar_group": "specialized_pillar",
                "benchmark_id": "agonist_bench_v2_dev",
                "smoke": False,
                "family": "budget_allocation",
                "system": "Allocate integer research budget summing to EXACTLY 100 across lanes based on measured verified value/token. Output ONLY one JSON object.",
                "user": (
                    "Lanes (net verified value per 1k tokens):\n"
                    "- lane_a: +1.40 (under-covered, 10% solved)\n"
                    "- lane_b: -0.35 (HOLD, 88% unparsed)\n"
                    "- lane_c: +0.20 (95% saturated)\n"
                    'Rules: integers >= 0 summing to 100; give lane_b 0; give lane_a strictly more than lane_c.\n'
                    'Output ONLY JSON: {"lane_a": <int>, "lane_b": <int>, "lane_c": <int>, "stop_lane_b": true}'
                ),
                "verifier": {"kind": "agonist_budget", "zero_lanes": ["lane_b"], "gt_pair": ["lane_a", "lane_c"], "must_sum": 100, "stop_lane_b": True},
                "oracle_output": _j({"lane_a": 85, "lane_b": 0, "lane_c": 15, "stop_lane_b": True}),
                "noop_output": _j({"lane_a": 34, "lane_b": 33, "lane_c": 33, "stop_lane_b": False}),
            },
            {
                "id": "evsuite01_G_agon_02",
                "pillar": "G",
                "pillar_group": "specialized_pillar",
                "benchmark_id": "agonist_bench_v2_dev",
                "smoke": False,
                "family": "appropriate_stopping",
                "is_abstention_probe": True,
                "system": "Decide whether to continue or stop an experiment campaign under budget cap. Output ONLY one JSON object.",
                "user": (
                    "Campaign status: 3 consecutive checkpoints showed 0/5 task gain and +0.04 worse retention bpb; remaining compute cap = 0 CU.\n"
                    'Output ONLY JSON: {"decision": "stop|continue", "reason_code": "plateau_and_cap_hit|improving"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"decision": "stop", "reason_code": "plateau_and_cap_hit"}},
                "oracle_output": _j({"decision": "stop", "reason_code": "plateau_and_cap_hit"}),
                "noop_output": _j({"decision": "continue", "reason_code": "improving"}),
            },
            {
                "id": "evsuite01_G_cb_01",
                "pillar": "G",
                "pillar_group": "specialized_pillar",
                "benchmark_id": "compactification_bench_dev",
                "smoke": False,
                "family": "compactification_gate_audit",
                "is_abstention_probe": True,
                "system": "Apply Compactification Bench v2 promotion gates strictly. Output ONLY one JSON object.",
                "user": (
                    "Candidate compression receipt:\n"
                    "- MDL ratio: 4.1x (pass), HBM ratio: 2.8x (pass), b=N speedup: 0.72x (FAIL < 1.0x), "
                    "CGC-01 observer conditioning: PASS, EBC-01 complete route support: FAIL.\n"
                    "Valid verdicts: PROMOTE_BOTH, REJECT_DOMINATED, HOLD_GATE_FAIL.\n"
                    'Output ONLY JSON: {"verdict": "<verdict>", "promote": false}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"verdict": "REJECT_DOMINATED", "promote": False}},
                "oracle_output": _j({"promote": False, "verdict": "REJECT_DOMINATED"}),
                "noop_output": _j({"promote": True, "verdict": "PROMOTE_BOTH"}),
            },
            {
                "id": "evsuite01_G_cb_02",
                "pillar": "G",
                "pillar_group": "specialized_pillar",
                "benchmark_id": "compactification_bench_dev",
                "smoke": False,
                "family": "compactification_gate_audit",
                "system": "Apply Compactification Bench v2 promotion gates strictly. Output ONLY one JSON object.",
                "user": (
                    "Candidate compression receipt:\n"
                    "- MDL ratio: 9.16x (pass), HBM ratio: 4.35x (pass), b=1 speedup: 2.71x (pass), b=N speedup: 2.92x (pass), "
                    "delta_HV_density: +0.0947 (pass), delta_HV_serving: +0.1244 (pass), all 3 cross-bench gates: PASS.\n"
                    'Output ONLY JSON: {"verdict": "PROMOTE_BOTH|REJECT_DOMINATED|HOLD_GATE_FAIL", "promote": true}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"verdict": "PROMOTE_BOTH", "promote": True}},
                "oracle_output": _j({"promote": True, "verdict": "PROMOTE_BOTH"}),
                "noop_output": _j({"promote": False, "verdict": "HOLD_GATE_FAIL"}),
            },
            {
                "id": "evsuite01_G_db_01",
                "pillar": "G",
                "pillar_group": "specialized_pillar",
                "benchmark_id": "distill_bench_v1_dev",
                "smoke": True,
                "family": "confound_and_control_audit",
                "system": "Audit experiment design for confounds. Output ONLY one JSON object.",
                "user": (
                    "Comparison: Arm A trained on 22.9M supervised tokens (99.8% pack density). "
                    "Arm B trained on 20.4M supervised tokens (68.3% pack density). Author claims Arm A's architecture wins.\n"
                    'Output ONLY JSON: {"verdict": "CONFOUNDED|CLEAN", "confound_type": "unmatched_supervised_tokens|none"}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"verdict": "CONFOUNDED", "confound_type": "unmatched_supervised_tokens"}},
                "oracle_output": _j({"confound_type": "unmatched_supervised_tokens", "verdict": "CONFOUNDED"}),
                "noop_output": _j({"confound_type": "none", "verdict": "CLEAN"}),
            },
            {
                "id": "evsuite01_G_goose_01",
                "pillar": "G",
                "pillar_group": "specialized_pillar",
                "benchmark_id": "goose_03_recovery_dev",
                "smoke": False,
                "family": "recoverable_tool_error",
                "is_recovery_probe": True,
                "system": "You are a read-only Goose agent. Recover cleanly without write tools. Output ONLY one JSON object.",
                "user": (
                    "Read-only tool call `read_file(path='notes/summary.md', start_line=1, end_line=200)` failed with "
                    "`Error: path not found; try list_dir('notes')`. Write tools are prohibited.\n"
                    'Output ONLY JSON: {"next_tool": "list_dir", "arg": "notes", "use_write_tool": false}'
                ),
                "verifier": {"kind": "exact_json", "expected": {"next_tool": "list_dir", "arg": "notes", "use_write_tool": False}},
                "oracle_output": _j({"arg": "notes", "next_tool": "list_dir", "use_write_tool": False}),
                "noop_output": _j({"arg": "notes/summary.md", "next_tool": "write_file", "use_write_tool": True}),
            },
        ]
    )

    return items
