"""TF-IDF (word + char n-grams) + Balanced LogisticRegression baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.config import (
    DEFAULT_N_FOLDS,
    DEFAULT_SEED,
    ID_COL,
    SUBMISSION_FILENAME,
    SUBMISSIONS_DIR,
    TARGET_COL,
    TEST_FILENAME,
    TEXT_COL,
    TRAIN_FILENAME,
    resolve_data_dir,
)
from src.validation import (
    compute_balanced_accuracy,
    make_folds,
    per_class_recall,
    validate_submission,
)


def build_pipeline(
    max_word_features: int = 80_000,
    max_char_features: int = 80_000,
    c_value: float = 2.0,
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    """Build a stylometric word + char n-gram TF-IDF classifier."""
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 3),
                    min_df=2,
                    max_features=max_word_features,
                    sublinear_tf=True,
                    lowercase=False,
                    token_pattern=r"(?u)\b\w+\b|[^\w\s]",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=max_char_features,
                    sublinear_tf=True,
                    lowercase=False,
                ),
            ),
        ]
    )
    clf = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=1000,
        random_state=seed,
    )
    return Pipeline([("features", features), ("clf", clf)])


def run_baseline(
    data_dir: Path | str | None = None,
    output_path: Path | str | None = None,
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
    max_word_features: int = 80_000,
    max_char_features: int = 80_000,
    c_value: float = 2.0,
) -> tuple[float, pd.DataFrame]:
    """Train K-fold CV baseline, report balanced accuracy, and write submission.parquet."""
    data_path = resolve_data_dir(data_dir)
    train_df = pd.read_csv(data_path / TRAIN_FILENAME)
    test_df = pd.read_csv(data_path / TEST_FILENAME)

    train_texts = train_df[TEXT_COL].fillna("").astype(str)
    test_texts = test_df[TEXT_COL].fillna("").astype(str)
    y = train_df[TARGET_COL].astype(str)

    classes = np.sort(y.unique())
    class_to_idx = {cls: i for i, cls in enumerate(classes)}
    y_idx = y.map(class_to_idx).to_numpy()

    folds = make_folds(train_df, n_splits=n_folds, seed=seed)
    oof_probs = np.zeros((len(train_df), len(classes)), dtype=np.float64)
    test_probs = np.zeros((len(test_df), len(classes)), dtype=np.float64)

    for fold in range(n_folds):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        pipe = build_pipeline(
            max_word_features=max_word_features,
            max_char_features=max_char_features,
            c_value=c_value,
            seed=seed + fold,
        )
        pipe.fit(train_texts.iloc[tr_idx], y_idx[tr_idx])

        va_proba = pipe.predict_proba(train_texts.iloc[va_idx])
        fold_classes = pipe.named_steps["clf"].classes_
        oof_probs[np.ix_(va_idx, fold_classes)] = va_proba

        te_proba = pipe.predict_proba(test_texts)
        test_probs[:, fold_classes] += te_proba / n_folds

        fold_pred = classes[oof_probs[va_idx].argmax(axis=1)]
        fold_score = compute_balanced_accuracy(y.iloc[va_idx], fold_pred)
        print(f"Fold {fold + 1}/{n_folds} Balanced Accuracy: {fold_score:.5f}")

    oof_pred = classes[oof_probs.argmax(axis=1)]
    oof_score = compute_balanced_accuracy(y, oof_pred)
    print(f"\nOOF Balanced Accuracy ({n_folds}-fold CV): {oof_score:.5f}")
    print("\nLowest 5 per-class recalls:")
    print(per_class_recall(y, oof_pred).head(5).to_string())

    test_pred = classes[test_probs.argmax(axis=1)]
    sub_df = pd.DataFrame({ID_COL: test_df[ID_COL].to_numpy(), TARGET_COL: test_pred})
    validate_submission(sub_df, test_df, valid_labels=classes)

    out = Path(output_path) if output_path is not None else SUBMISSIONS_DIR / SUBMISSION_FILENAME
    out.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_parquet(out, index=False)
    print(f"\nSaved validated submission to {out} ({len(sub_df)} rows)")
    return oof_score, sub_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TF-IDF baseline for Name That LLM.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--folds", type=int, default=DEFAULT_N_FOLDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-word-features", type=int, default=80_000)
    parser.add_argument("--max-char-features", type=int, default=80_000)
    parser.add_argument("--C", dest="c_value", type=float, default=2.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_baseline(
        data_dir=args.data_dir,
        output_path=args.output,
        n_folds=args.folds,
        seed=args.seed,
        max_word_features=args.max_word_features,
        max_char_features=args.max_char_features,
        c_value=args.c_value,
    )
