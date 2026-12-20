"""Tests for validation utilities and end-to-end baseline pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.baseline import run_baseline
from src.validation import compute_balanced_accuracy, make_folds, validate_submission


def _make_synthetic_dataset(tmp_path: Path) -> Path:
    models = ["model-a", "model-b", "model-c"]
    signatures = {
        "model-a": "Certainly! Here is a concise breakdown with bullet points:",
        "model-b": "Let us carefully analyze this question step-by-step.",
        "model-c": "To answer directly, consider the following structural properties;",
    }
    train_rows = []
    idx = 0
    for prompt_num in range(15):
        prompt_id = f"prompt_{prompt_num}"
        for model in models:
            train_rows.append(
                {
                    "id": f"tr_{idx}",
                    "prompt_id": prompt_id,
                    "text": f"{signatures[model]} Topic {prompt_num} details and examples.",
                    "model": model,
                }
            )
            idx += 1

    test_rows = [
        {"id": f"te_{i}", "text": f"{signatures[m]} Unseen test prompt {i}."}
        for i, m in enumerate(models * 2)
    ]

    pd.DataFrame(train_rows).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame(test_rows).to_csv(tmp_path / "test.csv", index=False)
    return tmp_path


def test_make_folds_prevents_prompt_leakage(tmp_path: Path) -> None:
    data_dir = _make_synthetic_dataset(tmp_path)
    train_df = pd.read_csv(data_dir / "train.csv")
    folds = make_folds(train_df, n_splits=5, seed=42)

    assert len(folds) == len(train_df)
    assert set(folds) == {0, 1, 2, 3, 4}

    train_df["fold"] = folds
    prompts_per_fold = train_df.groupby("prompt_id")["fold"].nunique()
    assert (prompts_per_fold == 1).all()


def test_validate_submission_checks() -> None:
    test_df = pd.DataFrame({"id": ["a", "b"], "text": ["x", "y"]})
    good = pd.DataFrame({"id": ["a", "b"], "model": ["m1", "m2"]})
    validate_submission(good, test_df, valid_labels=["m1", "m2"])

    with pytest.raises(ValueError, match="invalid model labels"):
        bad_label = pd.DataFrame({"id": ["a", "b"], "model": ["m1", "unknown"]})
        validate_submission(bad_label, test_df, valid_labels=["m1", "m2"])

    with pytest.raises(ValueError, match="Row count mismatch"):
        validate_submission(good.iloc[:1], test_df)


def test_baseline_smoke_end_to_end(tmp_path: Path) -> None:
    data_dir = _make_synthetic_dataset(tmp_path)
    out_path = tmp_path / "submission.parquet"

    oof_score, sub_df = run_baseline(
        data_dir=data_dir,
        output_path=out_path,
        n_folds=3,
        max_word_features=1000,
        max_char_features=1000,
    )

    assert out_path.exists()
    assert 0.0 <= oof_score <= 1.0
    assert oof_score == pytest.approx(1.0)
    reloaded = pd.read_parquet(out_path)
    assert list(reloaded.columns) == ["id", "model"]
    assert len(reloaded) == 6
    assert compute_balanced_accuracy(["a", "b"], ["a", "b"]) == 1.0
    assert sub_df.equals(reloaded)
