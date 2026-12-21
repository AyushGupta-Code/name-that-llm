"""Tier 1 CPU-only feature engineering, base model zoo, and post-processing."""

from src.tier1.features import (
    DEFAULT_VIEW_SPECS,
    TYPOGRAPHY_MARKS,
    capped_agglo,
    dense_group_centre,
    extract_stylometric_features,
    infer_prompt_groups,
    sparse_group_centre,
)
from src.tier1.models import (
    BASE_MODEL_NAMES,
    fit_or_load_oof_cache,
)
from src.tier1.postprocess import (
    DEFAULT_PP_ORDER,
    PostProcessArtifacts,
    apply_postprocess_pipeline,
    blend_log_probs,
    build_oof_postprocess_artifacts,
    distinct_marginals,
)

__all__ = [
    "BASE_MODEL_NAMES",
    "DEFAULT_PP_ORDER",
    "DEFAULT_VIEW_SPECS",
    "TYPOGRAPHY_MARKS",
    "PostProcessArtifacts",
    "apply_postprocess_pipeline",
    "blend_log_probs",
    "build_oof_postprocess_artifacts",
    "capped_agglo",
    "dense_group_centre",
    "distinct_marginals",
    "extract_stylometric_features",
    "fit_or_load_oof_cache",
    "infer_prompt_groups",
    "sparse_group_centre",
]
