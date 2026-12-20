"""Evaluation metric, leak-free CV splitting, and submission validation."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.config import DEFAULT_N_FOLDS, DEFAULT_SEED, ID_COL, PROMPT_ID_COL, TARGET_COL


def compute_balanced_accuracy(y_true: Iterable, y_pred: Iterable) -> float:
    """Compute competition metric: macro-averaged per-class recall."""
    return float(balanced_accuracy_score(y_true, y_pred))


def per_class_recall(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> pd.Series:
    """Return recall per ground-truth class, sorted from lowest to highest."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    classes = np.unique(y_true_arr)
    recalls = {}
    for cls in classes:
        mask = y_true_arr == cls
        recalls[cls] = float(np.mean(y_pred_arr[mask] == cls))
    return pd.Series(recalls, name="recall").sort_values()


def make_folds(
    df: pd.DataFrame,
    n_splits: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
    target_col: str = TARGET_COL,
    group_col: str = PROMPT_ID_COL,
) -> np.ndarray:
    """Create fold assignments using StratifiedGroupKFold on prompt_id when available."""
    folds = np.full(len(df), -1, dtype=int)
    y = df[target_col].to_numpy()

    use_groups = (
        group_col in df.columns
        and df[group_col].notna().all()
        and df[group_col].nunique() >= n_splits
    )

    if use_groups:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(df, y, groups=df[group_col].to_numpy())
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(df, y)

    for fold_idx, (_, val_idx) in enumerate(splits):
        folds[val_idx] = fold_idx

    return folds


def validate_submission(
    sub_df: pd.DataFrame,
    test_df: pd.DataFrame,
    valid_labels: Iterable[str] | None = None,
) -> None:
    """Raise ValueError if a submission DataFrame violates competition format rules."""
    expected_cols = [ID_COL, TARGET_COL]
    if list(sub_df.columns) != expected_cols:
        raise ValueError(f"Expected columns {expected_cols}, got {list(sub_df.columns)}")

    if len(sub_df) != len(test_df):
        raise ValueError(f"Row count mismatch: submission={len(sub_df)}, test={len(test_df)}")

    if sub_df[ID_COL].isna().any() or sub_df[TARGET_COL].isna().any():
        raise ValueError("Submission contains null values.")

    if sub_df[ID_COL].duplicated().any():
        raise ValueError("Submission contains duplicate IDs.")

    if not sub_df[ID_COL].equals(test_df[ID_COL].reset_index(drop=True)):
        if set(sub_df[ID_COL]) != set(test_df[ID_COL]):
            raise ValueError("Submission IDs do not match test set IDs.")
        raise ValueError("Submission IDs are not aligned in the same order as test.csv.")

    if valid_labels is not None:
        allowed = set(valid_labels)
        unknown = set(sub_df[TARGET_COL].unique()) - allowed
        if unknown:
            raise ValueError(f"Submission contains invalid model labels: {sorted(unknown)}")
