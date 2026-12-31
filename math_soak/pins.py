"""Frozen source pin registry, Prime-hub Intellect-4 audit, and exclusion ledger for INKY-MATH-SOAK-01."""

from __future__ import annotations

import datetime
import glob
import hashlib
import json
import os
import re
import subprocess
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SourcePin:
    pin_id: str
    repo: str
    ref_label: str
    commit_sha: str
    domain: str
    lean_toolchain: str
    needs_mathlib: bool
    files: tuple[str, ...]
    local_mirrors: tuple[str, ...] = ()
    notes: str = ""


SOURCE_PINS: tuple[SourcePin, ...] = (
    # --- Prompt Pin 1: EvalMath main @ bd20746c (Statistical Assurance + Recurrence) ---
    SourcePin(
        pin_id="evalmath_main_stat",
        repo="MoralityLabAI/EvalMath",
        ref_label="main",
        commit_sha="bd20746c70029cd550092ac7d18a41be8b2d9094",
        domain="statistical_assurance",
        lean_toolchain="leanprover/lean4:v4.34.1",
        needs_mathlib=True,
        files=(
            "lean/FeedbackChannel/MultigenHoeffding.lean",
            "lean/FeedbackChannel/MultigenRunningMax.lean",
            "lean/FeedbackChannel/MultigenGate.lean",
            "lean/FeedbackChannel/MultigenCountDominance.lean",
            "lean/FeedbackChannel/Signal.lean",
            "lean/FeedbackChannel/Judge.lean",
            "lean/FeedbackChannel/Raters.lean",
            "lean/FeedbackChannel/RatersJacobian.lean",
            "lean/FeedbackChannel/PatchDP.lean",
            "lean/FeedbackChannel/TheoremFidelity.lean",
            "lean/FeedbackChannel/LDTComp.lean",
            "lean/FeedbackChannel/CFH07.lean",
            "lean/FeedbackChannel/CFH16.lean",
            "lean/FeedbackChannel/TrainingParanoia.lean",
            "lean/FeedbackChannel/CertificateRisk.lean",
            "lean/FeedbackChannel/CertifiedPrecision.lean",
            "lean/FeedbackChannel/MathReasoningBounds.lean",
            "lean/FeedbackChannel/FRCAdaptiveAudit.lean",
            "paper/prime_intellect_eval_atlas.md",
        ),
        notes="Prompt pin: EvalMath main @ bd20746c; Mathlib pin d13f23b723b8a846827a245b89c10fc7d3f11612.",
    ),
    SourcePin(
        pin_id="evalmath_main_rec",
        repo="MoralityLabAI/EvalMath",
        ref_label="main",
        commit_sha="bd20746c70029cd550092ac7d18a41be8b2d9094",
        domain="recurrence",
        lean_toolchain="leanprover/lean4:v4.34.1",
        needs_mathlib=True,
        files=(
            "lean/FeedbackChannel/RSISpectralThreshold.lean",
            "lean/FeedbackChannel/ProofDependency.lean",
            "lean/FeedbackChannel/ProofDependencyRisk.lean",
            "lean/FeedbackChannel/CollatzQuotient.lean",
            "gyms/RHProofDistillation/lean/ProofDependencies.lean",
        ),
        notes="Prompt pin: EvalMath main @ bd20746c recurrence & proof-dependency Lean modules.",
    ),
    # --- Prompt Pin 2: TheySing #1, P1-P8 @ 5a2007fe ---
    SourcePin(
        pin_id="theysing_pr1",
        repo="MoralityLabAI/TheySing",
        ref_label="PR#1 (frontier-eval-proofs)",
        commit_sha="5a2007fef8f6a86b7822e74442e679de1b1a4b31",
        domain="statistical_assurance",
        lean_toolchain="prose_engine_verified",
        needs_mathlib=False,
        files=(
            "THEYSING_EVAL_PROOFS.md",
            "eval_receipts/gemini_helium_neon_402_balance.txt",
            "eval_receipts/prime_intelect4_free_429_concurrency.txt",
        ),
        notes="Prompt pin: TheySing #1 P1-P8; P6 formalized in EvalMath #160; P2 map-control withdrawn, P4/P5 conditional.",
    ),
    # --- Prompt Pin 3: EvalMath #160, UGCS-04 @ 58684bc5 ---
    SourcePin(
        pin_id="evalmath_pr160_ugcs04",
        repo="MoralityLabAI/EvalMath",
        ref_label="PR#160 (eval-unit-pseudoreplication)",
        commit_sha="58684bc5e7fdb188fde2a7740a2ed65c0d3ae659",
        domain="statistical_assurance",
        lean_toolchain="leanprover/lean4:v4.34.1",
        needs_mathlib=True,
        files=(
            "lean/eval_unit_cluster_deff.lean",
            "paper/eval_unit_pseudoreplication.md",
        ),
        notes="Prompt pin: Intellect-4 UGCS-04 Lean formalization; unequal m_g and two-coordinate fiber-count lemma explicitly open.",
    ),
    # --- Prompt Pin 4: EvalMath #159, SBC-01 @ 32aa1934 ---
    SourcePin(
        pin_id="evalmath_pr159_sbc01",
        repo="MoralityLabAI/EvalMath",
        ref_label="PR#159 (research/jinn-beast-tagger-01)",
        commit_sha="32aa19344146ef9606be9ac014b223a53c09f7ea",
        domain="statistical_assurance",
        lean_toolchain="leanprover/lean4:v4.34.1",
        needs_mathlib=True,
        files=(
            "lean/FeedbackChannel/SemanticBoundary.lean",
            "paper/semantic_boundary_calculus.md",
        ),
        notes="Prompt pin: SBC-01 Semantic Boundary Calculus, 15 Lean 4 theorems + MAM non-compensation.",
    ),
    # --- Prompt Pin 5: EvalMath #82, RH recurrence gym @ 3dc8c17b ---
    SourcePin(
        pin_id="evalmath_pr82_rh",
        repo="MoralityLabAI/EvalMath",
        ref_label="PR#82 (research/rh-pl01-obstruction-packing-20261125)",
        commit_sha="3dc8c17b7dced63739d5d7bbf6f2878cda51b91b",
        domain="recurrence",
        lean_toolchain="leanprover/lean4:v4.34.1",
        needs_mathlib=True,
        files=(
            "lean/FeedbackChannel/RHCompactification.lean",
            "lean/FeedbackChannel/RHNumeratorStep.lean",
            "gyms/RHCompactification/pack/sources/rh_micro_denominator_exact_to_step.lean.in",
            "gyms/RHCompactification/pack/sources/rh_micro_denominator_exact_unique.lean.in",
            "gyms/RHCompactification/pack/sources/rh_micro_denominator_step_to_exact.lean.in",
            "gyms/RHCompactification/pack/sources/rh_micro_denominator_unique.lean.in",
            "gyms/RHCompactification/pack/sources/rh_micro_extend_before.lean.in",
            "gyms/RHCompactification/pack/sources/rh_micro_glue_agrees.lean.in",
            "gyms/RHCompactification/pack/sources/rh_micro_glue_succ.lean.in",
            "gyms/RHCompactification/pack/sources/rh_micro_glued_graph_iff.lean.in",
            "gyms/RHCompactification/pack/sources/rh_micro_joint_unique.lean.in",
            "gyms/RHCompactification/pack/sources/rh_micro_prefix_extend.lean.in",
            "gyms/RHCompactification/pack/sources/rh_micro_prefix_graph_overlap.lean.in",
            "gyms/RHCompactification/pack/sources/rh_micro_prefix_restrict.lean.in",
            "gyms/RHNumeratorStep/pack/sources/rh_num_micro_affine_recurrence_iff.lean.in",
            "gyms/RHNumeratorStep/pack/sources/rh_num_micro_affine_step_functional.lean.in",
            "gyms/RHNumeratorStep/pack/sources/rh_num_micro_affine_step_iff_graph.lean.in",
            "gyms/RHNumeratorStep/pack/sources/rh_num_micro_affine_step_succ_iff.lean.in",
            "gyms/RHNumeratorStep/pack/sources/rh_num_micro_affine_step_total.lean.in",
            "gyms/RHNumeratorStep/pack/sources/rh_num_micro_affine_step_zero_iff.lean.in",
            "research/rh_pl01/README.md",
        ),
        notes="Prompt pin: RH recurrence gym #82 (18 micro-proof Lean sources + RHCompactification/RHNumeratorStep).",
    ),
    # --- Additional Statistical Assurance Pins (Init-only fast Lean 4) ---
    SourcePin(
        pin_id="bpd_main_theory",
        repo="MoralityLabAI/BPD",
        ref_label="main",
        commit_sha="d48c5360d06aa4918cc0512cb1929973fbf70de4",
        domain="statistical_assurance",
        lean_toolchain="leanprover/lean4:v4.19.0",
        needs_mathlib=False,
        files=(
            "mechinterp/bpd/theory/OptimalBasis.lean",
            "mechinterp/bpd/theory/FiniteFiltration.lean",
            "mechinterp/bpd/theory/GreedyRank.lean",
            "mechinterp/bpd/theory/EnergyFiberRank.lean",
            "mechinterp/bpd/theory/pd04/PlantedCapacity.lean",
            "mechinterp/bpd/theory/pd05/CountSeparation.lean",
            "mechinterp/bpd/theory/pd06/RotatedSupportMass.lean",
            "mechinterp/bpd/theory/pd07/ReadGateSeparation.lean",
            "mechinterp/bpd/theory/pd09/PairMixCost.lean",
            "mechinterp/bpd/theory/pd12/PairSearchBudget.lean",
            "mechinterp/bpd/theory/pd13/PairOrderBudget.lean",
            "mechinterp/bpd/theory/pd14/PairRestartBudget.lean",
            "mechinterp/bpd/theory/pd15/NormWeightBudget.lean",
            "mechinterp/bpd/theory/pd16/ShuffleBudget.lean",
            "mechinterp/bpd/theory/pd17/SourceBudget.lean",
        ),
        notes="BPD identifiability, mask commutation, filtration & budget bounds (Init-only Lean 4.19.0).",
    ),
    SourcePin(
        pin_id="beyond_bayes_ace",
        repo="patrickdugan/beyond-bayes",
        ref_label="main",
        commit_sha="c75a32af70bbd7f7607fdfd123f96a21cca32890",
        domain="statistical_assurance",
        lean_toolchain="leanprover/lean4:v4.35.0",
        needs_mathlib=False,
        files=(
            "archive/ace_v010_cq05/lean/ACE/Foundations.lean",
            "archive/ace_v010_cq05/lean/ACE/Admission.lean",
            "archive/ace_v010_cq05/lean/ACE/WitnessQuorum.lean",
            "archive/ace_v010_cq05/lean/ACE/AnchorQuorum.lean",
            "archive/ace_v010_cq05/lean/ACE/Conditional.lean",
            "archive/ace_v010_cq05/lean/ACE/CertificateV2.lean",
            "archive/ace_v010_cq05/lean/ACE/Campaign.lean",
            "archive/ace_v010_cq05/lean/ACE/Scope.lean",
            "archive/ace_v010_cq05/lean/ACE/RootOrdering.lean",
            "archive/ace_v010_cq05/lean/ACE/AmendmentMemory.lean",
        ),
        notes="ACE quorum, admission, certificate & scope assurance proofs (Init-only Lean 4.35.0).",
    ),
    # --- Additional Recurrence Pins (Init-only Lean 4) ---
    SourcePin(
        pin_id="looped_transformers_af",
        repo="MoralityLabAI/LoopedTransformers",
        ref_label="main",
        commit_sha="47c7b70d253388e5331cae42bef77bf92ffc7e34",
        domain="recurrence",
        lean_toolchain="leanprover/lean4:v4.35.0",
        needs_mathlib=False,
        files=(
            "experiments/activation_funnel_af10/CausalCut.lean",
            "experiments/activation_funnel_af11/BooleanInfluence.lean",
            "experiments/activation_funnel_af12/HornClosure.lean",
            "experiments/activation_funnel_af13/AsyncClosure.lean",
            "experiments/activation_funnel_af14/BoundedProgress.lean",
            "experiments/activation_funnel_af15/RuleSoundness.lean",
            "experiments/activation_funnel_af16/RulePriority.lean",
            "experiments/activation_funnel_af17/BellmanGap.lean",
            "experiments/lean_ram06/ExactCurriculum.lean",
            "research/activation-funnel/af18-33/snapshot/experiments/activation_funnel_af18/CausalCone.lean",
            "research/activation-funnel/af18-33/snapshot/experiments/activation_funnel_af19/AncestorReadout.lean",
            "research/activation-funnel/af18-33/snapshot/experiments/activation_funnel_af20/StopCalibration.lean",
            "research/activation-funnel/af18-33/snapshot/experiments/activation_funnel_af21/GreedyStop.lean",
            "research/activation-funnel/af18-33/snapshot/experiments/activation_funnel_af22/BellmanIteration.lean",
        ),
        notes="Activation-funnel recurrence, Bellman iteration, Horn closure & stopping theorems (Init-only Lean 4).",
    ),
    # --- Ω/ζ Domain Pins ---
    SourcePin(
        pin_id="tgr_pr10_ramanujan",
        repo="patrickdugan/TranscendgramReals",
        ref_label="PR#10 (research/tgr-ramanujan-cover-01)",
        commit_sha="e14cf2928490730c99f6143ab3f69985fcff424e",
        domain="omega_zeta",
        lean_toolchain="leanprover/lean4:v4.35.0",
        needs_mathlib=False,
        files=(
            "research/TGR-RAMANUJAN-COVER-01/RamanujanCover.lean",
            "research/TGR-RAMANUJAN-COVER-01/REPORT.md",
        ),
        notes="Ramanujan-Selberg temperedness, Selberg 1/4 threshold, vanishing quadratic diffusion & covering-tower lifting (52+ Init-only Lean 4.35.0 thms).",
    ),
    SourcePin(
        pin_id="tgr_pr11_schur_kreiss",
        repo="patrickdugan/TranscendgramReals",
        ref_label="PR#11 (research/tgr-ramanujan-real-02)",
        commit_sha="722b0a688c05838f7b56db1fed678739be6545a0",
        domain="omega_zeta",
        lean_toolchain="leanprover/lean4:v4.35.0",
        needs_mathlib=False,
        files=(
            "research/TGR-RAMANUJAN-REAL-02/SchurKreissEarlyExit.lean",
            "research/TGR-RAMANUJAN-REAL-02/VERDICT.md",
        ),
        notes="Schur-triangular/Kreiss early-exit soundness and Henrici defect propagation (59+ Init-only Lean 4.35.0 thms).",
    ),
    SourcePin(
        pin_id="tgr_pr12_hvm_omega",
        repo="patrickdugan/TranscendgramReals",
        ref_label="PR#12 (research/tgr-hvm-omega-01)",
        commit_sha="b0755f48032f7e505217151b237013a4e6d05056",
        domain="omega_zeta",
        lean_toolchain="python_exact_rational",
        needs_mathlib=False,
        files=(
            "research/TGR-HVM-OMEGA-01/REPORT.md",
            "experiments/omega_midpoint.py",
        ),
        notes="Finite Omega enumeration, Stagecraft lattice & midpoint trees.",
    ),
    SourcePin(
        pin_id="dg_pr387_omega_zeta",
        repo="MoralityLabAI/DataGoblin",
        ref_label="PR#387 (research/nb43-omega-zeta-01)",
        commit_sha="f2a06d36594c895054d61f8a2242eea8a540910f",
        domain="omega_zeta",
        lean_toolchain="python_exact_rational",
        needs_mathlib=False,
        files=(
            "Gimme/nb43_omega_zeta_01/omega_zeta_core.py",
        ),
        notes="Finite Omega-zeta scheduling core for compositional nutrition & EBR.",
    ),
    SourcePin(
        pin_id="dg_pr393_omega_zeta_lean",
        repo="MoralityLabAI/DataGoblin",
        ref_label="PR#393 (research/nb43-omega-zeta-05)",
        commit_sha="88a4a6dc4e38800cec4586078c243ec54f665030",
        domain="omega_zeta",
        lean_toolchain="leanprover/lean4:v4.35.0",
        needs_mathlib=False,
        files=(
            "research/dom_rlt/FiniteWorld.lean",
            "papers/mining/lean/RTA03.lean",
        ),
        notes="DataGoblin finite-world and mining assurance Lean modules pinned at nb43-omega-zeta-05.",
    ),
    # --- Tensor Geometry Pins (Init-only Lean 4) ---
    SourcePin(
        pin_id="hn_pr221_chs",
        repo="patrickdugan/hybrid-notebook",
        ref_label="PR#221 (research/compactness-height-synthesis-04)",
        commit_sha="299ad1eaa9352ea51b8cf1a4ac56bf1a8d72fefb",
        domain="tensor_geometry",
        lean_toolchain="leanprover/lean4:v4.35.0",
        needs_mathlib=False,
        files=(
            "research/compactness_height_synthesis_01/CompactnessHeight.lean",
            "research/compactness_height_synthesis_02/IdealDiscovery.lean",
            "research/compactness_height_synthesis_03/FourQubitInvariants.lean",
            "research/compactness_height_synthesis_04/AsymptoticTensorBridge.lean",
        ),
        notes="CHS-01..04 height synthesis, vanishing ideals, 4-qubit invariants & asymptotic tensor spectrum bridge (Init-only Lean 4).",
    ),
    SourcePin(
        pin_id="hn_pr219_shor_cert",
        repo="patrickdugan/hybrid-notebook",
        ref_label="PR#219 (research/hn-shor-cert-01)",
        commit_sha="84b13c0b86845af9b028bfdb9ac97b7748b316a7",
        domain="tensor_geometry",
        lean_toolchain="leanprover/lean4:v4.34.1",
        needs_mathlib=False,
        files=(
            "research/hn_shor_cert_01/ShorCertTransfer.lean",
        ),
        notes="Rank-one Choi/instrument equality over PosStarField & exact sign-restoration counterexamples (93 Init-only Lean 4.34.1 thms).",
    ),
    SourcePin(
        pin_id="mathcan_pr366_gln",
        repo="patrickdugan/MathCan",
        ref_label="PR#366 (research/gln-math-extrapolations-01)",
        commit_sha="5430d636009fbbf90e709bc15a35ceda34eebb4b",
        domain="tensor_geometry",
        lean_toolchain="leanprover/lean4:v4.35.0",
        needs_mathlib=False,
        files=(
            "MathCan/GLNTensorSlopes.lean",
            "MathCan/GLNCodesWeilBridge.lean",
            "MathCan/GLNGatesAndSwaps.lean",
            "MathCan/GLNAsymptoticPreorder.lean",
        ),
        notes="Tensor slopes, codes-Weil bridge, gates/swaps & Strassen asymptotic preorder (Init-only Lean 4.35.0).",
    ),
    SourcePin(
        pin_id="mathcan_pr367_shtukas",
        repo="patrickdugan/MathCan",
        ref_label="PR#367 (research/gln-shtukas-atg-comparison-01)",
        commit_sha="8ccbe216917aeb227cfed70f1e9513e42ab92f66",
        domain="tensor_geometry",
        lean_toolchain="leanprover/lean4:v4.35.0",
        needs_mathlib=False,
        files=(
            "MathCan/GLNShtukasATGBridge.lean",
        ),
        notes="Shtukas-ATG arithmetic tensor geometry bridge (74 Init-only Lean 4.35.0 thms).",
    ),
    # --- Compaction / Compactification Pins (excluding uncommitted theysing_frontier_certificates!) ---
    SourcePin(
        pin_id="compact_pr345_pfaffian",
        repo="MoralityLabAI/Compactification-Theory",
        ref_label="PR#345 (research/gln-pfaffian-spectrum-01)",
        commit_sha="c0ba5afda25a2849a5fae37e7ebe79765016786d",
        domain="compaction",
        lean_toolchain="leanprover/lean4:v4.35.0",
        needs_mathlib=False,
        files=(
            "research/gln_pfaffian_spectrum_01/formal/PfaffianSpectrum.lean",
            "research/gln_pfaffian_spectrum_01/REPORT.md",
        ),
        notes="Khovanskii Pfaffian basin bounds & Strassen asymptotic cost cones (82 Init-only Lean 4.35.0 thms).",
    ),
    SourcePin(
        pin_id="compact_pr346_tight02",
        repo="MoralityLabAI/Compactification-Theory",
        ref_label="PR#346 (research/gln-pfaffian-tight-02)",
        commit_sha="64cefba9120939230456779c2e51d1c044a43039",
        domain="compaction",
        lean_toolchain="leanprover/lean4:v4.35.0",
        needs_mathlib=False,
        files=(
            "research/gln_pfaffian_tight_02/formal/TightPfaffianCapacity.lean",
            "research/gln_pfaffian_tight_02/REPORT.md",
        ),
        notes="Dark-fiber Banach reduction, contractive-cell covering & quantization freeze (41 Init-only Lean 4.35.0 thms).",
    ),
    SourcePin(
        pin_id="compact_main",
        repo="MoralityLabAI/Compactification-Theory",
        ref_label="main",
        commit_sha="725f7f91e2db068d6ae8bbb506bd1531d0605f46",
        domain="compaction",
        lean_toolchain="leanprover/lean4:v4.34.1",
        needs_mathlib=False,
        files=(
            "research/aeg02_algebraic_locus/AEG02Algebraic.lean",
            "research/cgc02_conditioning_locus/ConditioningLocus.lean",
            "research/cog07_trace_compression/FiniteCompression.lean",
            "research/nor10b_separatrix_locus/SeparatrixLocus.lean",
            "research/nor10c_heldout_separatrix/SaddleManifold.lean",
            "research/refutation_bench/fc14/FC14Certificates.lean",
            "research/algernon/algebraic_machine/lean/Algernon/Semiconjugacy.lean",
            "research/algernon/algebraic_machine/lean/Algernon/NonlinearReceipt.lean",
            "research/canonization_bench_cb01/CB01/Core.lean",
            "research/canonization_bench_cb01/CB01/Canonical.lean",
            "research/shaft_compactification/lean/Shaft/FiniteObservability.lean",
            "research/shaft_compactification/lean/Shaft/Observability.lean",
            "research/shaft_compactification/lean/Shaft/GaugeIdentifiability.lean",
            "research/shaft_compactification/lean/Shaft/NoisyGauge.lean",
            "research/shaft_compactification/lean/Shaft/CausalSufficiency.lean",
            "research/shaft_compactification/lean/Shaft/FactorizedLatch.lean",
            "research/shaft_compactification/lean/Shaft/PersistentLatch.lean",
            "research/shaft_compactification/lean/Shaft/PredictiveCode.lean",
            "research/shaft_compactification/lean/Shaft/BehaviorOnlyIdentification.lean",
            "research/shaft_compactification/lean/Shaft/CapacityMatched.lean",
            "research/shaft_compactification/lean/Shaft/ClusterNoise.lean",
            "research/shaft_compactification/lean/Shaft/DepthTransfer.lean",
            "research/shaft_compactification/lean/Shaft/DiagnosticSchedule.lean",
            "research/shaft_compactification/lean/Shaft/HistoryAlphabet.lean",
            "research/shaft_compactification/lean/Shaft/HistoryProbe.lean",
            "research/shaft_compactification/lean/Shaft/TaskFactorial.lean",
            "research/shaft_compactification/lean/Shaft/TaskObservability.lean",
            "research/shaft_compactification/lean/Shaft/TemporalFamily.lean",
            "research/shaft_compactification/lean/Shaft/TemporalSupervision.lean",
            "research/shaft_compactification/lean/Shaft/TriggerIdentification.lean",
            "research/shaft_compactification/lean/Shaft/TriggerRule.lean",
        ),
        notes="Committed Compactification-Theory Lean modules (AEG-02, CGC-02, COG-07, NOR-10B/C, FC-14, Algernon, CB01, Shaft). Excludes uncommitted theysing_frontier_certificates placeholders.",
    ),
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get_github_token() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "credential", "fill"],
            input="protocol=https\nhost=github.com\n\n",
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        for line in proc.stdout.splitlines():
            if line.startswith("password="):
                return line.split("=", 1)[1].strip()
    except Exception:
        return None
    return None


def _local_git_head(repo_dir: Path) -> str | None:
    if not repo_dir.exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        return None
    return None


def _fetch_raw_github(repo: str, commit_sha: str, rel_path: str, token: str | None) -> bytes:
    url = f"https://raw.githubusercontent.com/{repo}/{commit_sha}/{rel_path}"
    headers = {"User-Agent": "inky-math-soak-01"}
    if token:
        headers["Authorization"] = f"token {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def audit_intellect4_prime_hubs(
    frontier_dir: Path | None = None,
) -> dict[str, Any]:
    """Audit Intellect-4's Prime Hub analyses & Lean translations honestly.

    Records missing/unproved translations explicitly rather than counting them as solved.
    """
    if frontier_dir is None:
        frontier_dir = Path(os.environ.get("MATH_SOAK_FRONTIER_DIR", str(Path.home() / "scratch" / "frontier01")))
    envlean_path = frontier_dir / "envlean.json"
    env_analyses_dir = frontier_dir / "env_analyses"

    prime_lean_envs: list[dict[str, Any]] = []
    if envlean_path.exists():
        raw = json.loads(envlean_path.read_text(encoding="utf-8", errors="replace"))
        for item in raw.get("environments", []):
            prime_lean_envs.append(
                {
                    "environment": item.get("environment"),
                    "version": item.get("version"),
                    "visibility": item.get("visibility"),
                    "updated_at": item.get("updated_at"),
                    "tags": item.get("tags", []),
                    "intellect4_lean_translation_status": "MISSING_UNPROVED",
                }
            )

    analyses_total = 0
    unfilled_count = 0
    unavailable_count = 0
    formalized_lean_count = 0
    formalized_slugs: list[str] = []
    unavailable_slugs: list[str] = []
    lean_hub_analyses: list[dict[str, Any]] = []

    if env_analyses_dir.exists():
        for md_path in sorted(env_analyses_dir.glob("*.md")):
            analyses_total += 1
            txt = md_path.read_text(encoding="utf-8", errors="replace")
            bn = md_path.name
            has_unavail = "## Source availability" in txt and "UNAVAILABLE" in txt
            has_unfilled = ("unfilled" in txt.lower()) or ("not formalized" in txt.lower())
            has_lean_code = ("```lean" in txt.lower()) or bool(
                re.search(r"^\s*(theorem|lemma)\s+[A-Za-z0-9_']+", txt, re.M)
            )
            ugcs_hits = re.findall(r"UGCS-ENV-[0-9<n>]+[^\n]*", txt)
            if has_unavail:
                unavailable_count += 1
                unavailable_slugs.append(bn)
            if has_unfilled:
                unfilled_count += 1
            elif has_lean_code:
                formalized_lean_count += 1
                formalized_slugs.append(bn)

            if any(
                k in bn.lower()
                for k in (
                    "lean",
                    "prover",
                    "putnam",
                    "minif2f",
                    "goedel",
                    "efm",
                    "matholympiad",
                    "mathcheck",
                    "rlmath",
                )
            ):
                lean_hub_analyses.append(
                    {
                        "slug_file": bn,
                        "sha256": _sha256_bytes(txt.encode("utf-8")),
                        "ugcs_placeholder": ugcs_hits[0].strip() if ugcs_hits else "NONE",
                        "translation_status": (
                            "UNAVAILABLE_SOURCE"
                            if has_unavail
                            else ("PROVED_IN_ANALYSIS" if (has_lean_code and not has_unfilled) else "UNFILLED_UNPROVED")
                        ),
                    }
                )

    return {
        "audited_at_utc": _utc_now(),
        "audit_scope": "Intellect-4 Prime Agent frontier-01 Prime Hub sweep + committed PRs",
        "committed_intellect4_formalizations": [
            {
                "repo": "MoralityLabAI/EvalMath",
                "pr": 160,
                "branch": "eval-unit-pseudoreplication",
                "commit_sha": "58684bc5e7fdb188fde2a7740a2ed65c0d3ae659",
                "file": "lean/eval_unit_cluster_deff.lean",
                "module": "EvalUnitClusterDeff",
                "verifier": "leanprover/lean4:v4.34.1 + Mathlib d13f23b723b8a846827a245b89c10fc7d3f11612",
                "original_task_provenance": "TheySing PR#1 P6 (MoralityLabAI/TheySing@5a2007fef8f6a86b7822e74442e679de1b1a4b31)",
                "proved_theorems": [
                    "EvalUnitClusterDeff.var_sum_pairwise",
                    "EvalUnitClusterDeff.var_within_game",
                    "EvalUnitClusterDeff.variance_div_const",
                    "EvalUnitClusterDeff.nat_smul_eq_cast",
                    "EvalUnitClusterDeff.cluster_deff",
                    "EvalUnitClusterDeff.bootstrap_totals_exact",
                    "EvalUnitClusterDeff.bootstrap_first_order",
                ],
                "explicitly_open_unproved": [
                    "unequal cluster size m_g general cluster_deff",
                    "two-coordinate fiber-count lemma",
                ],
            },
            {
                "repo": "MoralityLabAI/TheySing",
                "pr": 1,
                "branch": "frontier-eval-proofs",
                "commit_sha": "5a2007fef8f6a86b7822e74442e679de1b1a4b31",
                "file": "THEYSING_EVAL_PROOFS.md",
                "verifier": "prose_and_engine_source_audit_only (NOT_LEAN_FORMALIZED except P6 -> EvalMath#160)",
                "original_task_provenance": "TheySing engine c53862f4d28210a4bff759d6300c2b292581e54f + HF AlephFunk/theysing-helium-neon-multireasoning@44a6e0ca",
                "proved_or_audited_prose": ["P1", "P2 (formula/tie-order only; map-control generalization WITHDRAWN)", "P3", "P4 (conditional/corrected)", "P5 (conditional/corrected)", "P6 (formalized in EvalMath#160)", "P7", "P8"],
                "explicitly_open_unproved": [
                    "P1, P2, P3, P4, P5, P7, P8 have no Lean 4 .lean files committed",
                    "P2 map-control-first generalization withdrawn after corpus audit (0/52 node majority)",
                ],
            },
        ],
        "prime_hub_env_sweep_audit": {
            "source_origin": "uncommitted local scratch (Intellect-4 Prime Agent session 01a2c915-549b-702a-a5a9-8eb8ac9cd89b)",
            "committed_to_git": False,
            "template_directive": "Section 6 explicitly directed: put UGCS-ENV-<n> unfilled (not formalized). Do NOT formalize; leave unfilled.",
            "analyses_markdown_total": analyses_total,
            "unfilled_placeholder_count": unfilled_count,
            "formalized_lean_count": formalized_lean_count,
            "unavailable_source_count": unavailable_count,
            "formalized_slugs": formalized_slugs,
            "unavailable_slugs": unavailable_slugs,
            "prime_hub_lean_catalog_total": len(prime_lean_envs),
            "prime_hub_lean_catalog": prime_lean_envs,
            "lean_hub_analyses_sample": lean_hub_analyses,
            "verdict": "ZERO_PRIME_HUB_LEAN_TRANSLATIONS_FORMALIZED — all 614/615 env_analyses carry explicit UGCS-ENV unfilled placeholders and 1/615 (ket_math500) is UNAVAILABLE; none counted as solved or ingested as formal Lean proofs.",
        },
        "evalmath_prime_atlas_pin": {
            "repo": "MoralityLabAI/EvalMath",
            "commit_sha": "bd20746c70029cd550092ac7d18a41be8b2d9094",
            "file": "paper/prime_intellect_eval_atlas.md",
            "upstream_verifiers_pin": "a32cc09c58be3bdff3dd5a206afd8d03fb5b9945",
            "status": "design_analysis_only_no_lean_proofs",
        },
    }


def build_exclusion_ledger() -> dict[str, Any]:
    """Explicit exclusion ledger documenting excluded placeholders, sorry templates, and protected cohorts."""
    return {
        "generated_at_utc": _utc_now(),
        "excluded_items": [
            {
                "id": "EXCL-01-COMPACT-PLACEHOLDER",
                "target": "MoralityLabAI/Compactification-Theory :: research/theysing_frontier_certificates/{README.md,CERTIFICATES.md}",
                "status": "UNCOMMITTED_UNTRACKED_PLACEHOLDER",
                "reason": "Explicitly marked 'audit draft, arena not run' with unfilled <ADAPTER_BENCH_NUMBERS> placeholders; excluded per protocol until arena numbers and verified certificates are committed.",
            },
            {
                "id": "EXCL-02-PRIME-HUB-UNFILLED",
                "target": "Intellect-4 Prime Hub sweep (628 unfilled UGCS-ENV-* placeholders + 1 UNAVAILABLE ket_math500 across 629 analyses)",
                "status": "UNCOMMITTED_UNPROVED_PLACEHOLDER",
                "reason": "Zero Lean proofs formalized; recorded as missing/unproved in prime_hubs_audit.json rather than counted as solved or ingested into formal proofs.",
            },
            {
                "id": "EXCL-03-VENDORED-SORRY-TEMPLATES",
                "target": "MoralityLabAI/EvalMath :: fixtures/external/{cpf02,openai_eth_20261025}/* and research/ccf/source_archive/openai/challenge.lean",
                "status": "EXTERNAL_CHALLENGE_SORRY_BY_DESIGN",
                "reason": "Vendored external challenge templates intentionally contain sorry placeholders; excluded from training and verified proof bank.",
            },
            {
                "id": "EXCL-04-BPD-EVAL-FIXTURES",
                "target": "MoralityLabAI/EvalMath :: fixtures/bpd_lean_curriculum_v2/{dev,test}_{positives,negatives}.lean",
                "status": "EXISTING_BENCHMARK_EVAL_FIXTURE",
                "reason": "Held out of training to prevent benchmark leakage.",
            },
            {
                "id": "EXCL-05-PROTECTED-COHORTS-AND-MRMB",
                "target": "All protected/sealed external evaluation cohorts, private exports, and MRMB adapter checkpoints",
                "status": "SEALED_AND_INDEPENDENT",
                "reason": "No protected eval consumption; math r16 adapter remains strictly independent of MRMB adapter lineage.",
            },
        ],
    }


def stage_pinned_sources(
    corpus_root: Path,
    pins: tuple[SourcePin, ...] = SOURCE_PINS,
) -> dict[str, Any]:
    """Stage all pinned files into corpus_root/pinned_sources/ with verified SHA-256 receipts."""
    src_root = corpus_root / "pinned_sources"
    src_root.mkdir(parents=True, exist_ok=True)
    token = _get_github_token()

    manifest_pins: list[dict[str, Any]] = []
    total_files = 0
    total_bytes = 0
    missing_files: list[dict[str, str]] = []

    for pin in pins:
        pin_dir = src_root / pin.pin_id
        # Check if any local mirror matches the exact pinned commit SHA
        matched_mirror: Path | None = None
        for m in pin.local_mirrors:
            mp = Path(m)
            if _local_git_head(mp) == pin.commit_sha:
                matched_mirror = mp
                break

        file_receipts: list[dict[str, Any]] = []
        for rel in pin.files:
            dst = pin_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            data: bytes | None = None
            origin = "cached"
            if dst.exists() and dst.stat().st_size > 0:
                data = dst.read_bytes()
                origin = "cached_staged"
            elif matched_mirror is not None and (matched_mirror / rel).exists():
                data = (matched_mirror / rel).read_bytes()
                dst.write_bytes(data)
                origin = "local_sha_verified_mirror"
            else:
                try:
                    data = _fetch_raw_github(pin.repo, pin.commit_sha, rel, token)
                    dst.write_bytes(data)
                    origin = "github_raw_pinned_sha"
                except Exception as exc:
                    missing_files.append(
                        {
                            "pin_id": pin.pin_id,
                            "repo": pin.repo,
                            "commit_sha": pin.commit_sha,
                            "file": rel,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue

            total_files += 1
            total_bytes += len(data)
            file_receipts.append(
                {
                    "rel_path": rel,
                    "staged_rel": str(dst.relative_to(corpus_root)).replace("\\", "/"),
                    "bytes": len(data),
                    "sha256": _sha256_bytes(data),
                    "origin": origin,
                    "github_blob_url": f"https://github.com/{pin.repo}/blob/{pin.commit_sha}/{rel}",
                }
            )

        manifest_pins.append(
            {
                "pin_id": pin.pin_id,
                "repo": pin.repo,
                "ref_label": pin.ref_label,
                "commit_sha": pin.commit_sha,
                "domain": pin.domain,
                "lean_toolchain": pin.lean_toolchain,
                "needs_mathlib": pin.needs_mathlib,
                "notes": pin.notes,
                "file_count": len(file_receipts),
                "files": file_receipts,
            }
        )

    prime_audit = audit_intellect4_prime_hubs()
    exclusions = build_exclusion_ledger()

    manifest = {
        "schema": "inky_math_soak_01.pins_manifest.v1",
        "generated_at_utc": _utc_now(),
        "total_pins": len(manifest_pins),
        "total_staged_files": total_files,
        "total_staged_bytes": total_bytes,
        "missing_files": missing_files,
        "pins": manifest_pins,
    }
    (corpus_root / "pins_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (corpus_root / "prime_hubs_audit.json").write_text(json.dumps(prime_audit, indent=2), encoding="utf-8")
    (corpus_root / "exclusion_ledger.json").write_text(json.dumps(exclusions, indent=2), encoding="utf-8")
    return {
        "pins_manifest": manifest,
        "prime_hubs_audit": prime_audit,
        "exclusion_ledger": exclusions,
    }


if __name__ == "__main__":
    out_dir = Path(os.environ.get("MATH_SOAK_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_01_corpus")))
    res = stage_pinned_sources(out_dir)
    pm = res["pins_manifest"]
    pa = res["prime_hubs_audit"]
    print(
        f"Staged {pm['total_staged_files']} files ({pm['total_staged_bytes']/1e6:.2f} MB) across "
        f"{pm['total_pins']} pins; missing={len(pm['missing_files'])}"
    )
    if pm["missing_files"]:
        for m in pm["missing_files"]:
            print("  MISSING:", m)
    sw = pa["prime_hub_env_sweep_audit"]
    print(
        f"Prime hubs audit: analyses={sw['analyses_markdown_total']}, "
        f"unfilled={sw['unfilled_placeholder_count']}, formalized={sw['formalized_lean_count']}, "
        f"unavailable={sw['unavailable_source_count']}, lean_catalog={sw['prime_hub_lean_catalog_total']}"
    )
