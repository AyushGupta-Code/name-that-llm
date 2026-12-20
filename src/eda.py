"""Quick exploratory data analysis for the Name That LLM dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import (
    ID_COL,
    PROMPT_ID_COL,
    SAMPLE_SUBMISSION_FILENAME,
    TARGET_COL,
    TEST_FILENAME,
    TEXT_COL,
    TRAIN_FILENAME,
    resolve_data_dir,
)


def run_eda(data_dir: Path | str | None = None) -> None:
    data_path = resolve_data_dir(data_dir)
    train_path = data_path / TRAIN_FILENAME
    test_path = data_path / TEST_FILENAME
    sample_path = data_path / SAMPLE_SUBMISSION_FILENAME

    if not train_path.exists():
        raise FileNotFoundError(
            f"Missing {train_path}. Download the dataset first with ./scripts/download_data.sh"
        )

    train_df = pd.read_csv(train_path)
    print(f"=== Train ({train_path}) ===")
    print(f"Shape: {train_df.shape}")
    print(f"Columns: {list(train_df.columns)}")
    print("Missing values:\n", train_df.isna().sum().to_string())

    if PROMPT_ID_COL in train_df.columns:
        n_prompts = train_df[PROMPT_ID_COL].nunique()
        per_prompt = train_df.groupby(PROMPT_ID_COL).size()
        print(
            f"\nUnique prompts: {n_prompts} "
            f"(passages/prompt: min={per_prompt.min()}, median={per_prompt.median():.1f}, max={per_prompt.max()})"
        )

    print(f"\nUnique target models: {train_df[TARGET_COL].nunique()}")
    counts = train_df[TARGET_COL].value_counts()
    pct = (counts / len(train_df) * 100).round(2)
    dist = pd.DataFrame({"count": counts, "pct": pct})
    print(dist.to_string())

    char_lens = train_df[TEXT_COL].fillna("").str.len()
    word_lens = train_df[TEXT_COL].fillna("").str.split().str.len()
    print("\nText length summary (train):")
    print(
        f"  Chars: min={char_lens.min()}, p50={char_lens.median():.0f}, "
        f"p95={char_lens.quantile(0.95):.0f}, max={char_lens.max()}"
    )
    print(
        f"  Words: min={word_lens.min()}, p50={word_lens.median():.0f}, "
        f"p95={word_lens.quantile(0.95):.0f}, max={word_lens.max()}"
    )
    print(f"  Exact duplicate texts in train: {train_df[TEXT_COL].duplicated().sum()}")

    if test_path.exists():
        test_df = pd.read_csv(test_path)
        print(f"\n=== Test ({test_path}) ===")
        print(f"Shape: {test_df.shape}")
        print(f"Columns: {list(test_df.columns)}")
        print("Missing values:\n", test_df.isna().sum().to_string())
        overlap = len(set(train_df[TEXT_COL].dropna()) & set(test_df[TEXT_COL].dropna()))
        print(f"Exact text overlap between train and test: {overlap}")

    if sample_path.exists():
        sample_df = pd.read_parquet(sample_path)
        print(f"\n=== Sample Submission ({sample_path}) ===")
        print(f"Shape: {sample_df.shape}, Columns: {list(sample_df.columns)}")
        print(sample_df.head(3).to_string(index=False))
        if test_path.exists():
            matches_ids = sample_df[ID_COL].equals(test_df[ID_COL])
            print(f"Sample submission IDs match test.csv exactly: {matches_ids}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EDA on Name That LLM data.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Path to competition data dir")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_eda(args.data_dir)
