"""DG-PATTERN-01: Shadow-mode generalization controller, decision-weighted loss,
counterfactual family distillation (`P_family`), and cross-scale transfer tools.

Grounded in Resolution's Patterning framework (arXiv:2601.13548, arXiv:2609.00699)
adapted for DataGoblin / Distillfall post-training with matched empirical controls.
"""

from .controller import (
    CurriculumState,
    estimate_empirical_jacobian,
    optimize_mixture_delta,
    spearman_transfer,
)
from .counterfactual import (
    CounterfactualFamily,
    build_wikisearch_counterfactual_family,
    score_family_consistency,
)
from .span_weights import (
    DEFAULT_CATEGORY_WEIGHTS,
    classify_wikisearch_spans,
    decision_weighted_nll,
    random_position_control_weights,
)

__all__ = [
    "DEFAULT_CATEGORY_WEIGHTS",
    "classify_wikisearch_spans",
    "decision_weighted_nll",
    "random_position_control_weights",
    "CounterfactualFamily",
    "build_wikisearch_counterfactual_family",
    "score_family_consistency",
    "CurriculumState",
    "estimate_empirical_jacobian",
    "optimize_mixture_delta",
    "spearman_transfer",
]
