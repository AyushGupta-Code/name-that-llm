"""Tier-2 GPU multi-layer LLM embedding extraction, Gaussian/MLP heads, and ModernBERT fine-tuning."""

from src.tier2.extractors import (
    infer_embedding_prompt_groups,
    resolve_kaggle_model_dir,
)
from src.tier2.heads import (
    FullSharedPromptGaussianHead,
    train_embedding_head_suite,
    train_lm_stats_models,
)

__all__ = [
    "FullSharedPromptGaussianHead",
    "infer_embedding_prompt_groups",
    "resolve_kaggle_model_dir",
    "train_embedding_head_suite",
    "train_lm_stats_models",
]
