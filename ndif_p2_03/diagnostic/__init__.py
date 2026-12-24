"""Unrestricted mechanistic diagnostic package for NDIF-P2-03.

IMPORTANT: This subpackage intentionally inspects all token positions and performs
causal activation patching. It is STRICTLY SEPARATE from the contest's restricted
single-position interface (`CONTEST_INTERFACE_COMPLIANT = False`) and is never
packaged into any competition submission.
"""

from __future__ import annotations

CONTEST_INTERFACE_COMPLIANT = False
DIAGNOSTIC_SCOPE = "unrestricted_all_position_weight_free_scan_and_causal_localization"
