"""Unit tests for Tier-2 embedding heads, WPCA Gaussian, LM stats, and notebook builder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.build_tier2_gpu_notebook import build_tier2_gpu_notebook
from src.search import run_search_from_cached_oof
from src.tier2.extractors import infer_embedding_prompt_groups
from src.tier2.heads import (
    FullSharedPromptGaussianHead,
    train_embedding_head_suite,
    train_lm_stats_models,
)


def _make_synthetic_embeddings(seed: int = 42):
    rng = np.random.default_rng(seed)
    n_prompts = 12
    n_classes = 6
    feat_dim = 64
    n_tr = n_prompts * n_classes
    n_te = 2 * n_classes

    # True prompt effects + author style effects
    author_vecs = rng.normal(0, 1.4, size=(n_classes, feat_dim))
    prompt_vecs = rng.normal(0, 2.0, size=(n_prompts, feat_dim))

    X_tr = np.zeros((n_tr, feat_dim), dtype=np.float32)
    y_idx = np.zeros(n_tr, dtype=np.int64)
    prompts = np.empty(n_tr, dtype=object)
    folds = np.zeros(n_tr, dtype=np.int64)
    k = 0
    for p in range(n_prompts):
        for c in range(n_classes):
            X_tr[k] = prompt_vecs[p] + author_vecs[c] + rng.normal(0, 0.5, size=feat_dim)
            y_idx[k] = c
            prompts[k] = f"p_{p}"
            folds[k] = p % 3
            k += 1

    te_prompts = rng.normal(0, 2.0, size=(2, feat_dim))
    X_te = np.zeros((n_te, feat_dim), dtype=np.float32)
    k = 0
    for p in range(2):
        for c in range(n_classes):
            X_te[k] = te_prompts[p] + author_vecs[c] + rng.normal(0, 0.5, size=feat_dim)
            k += 1

    return X_tr, X_te, y_idx, prompts, folds, n_classes


def test_full_shared_prompt_gaussian_head_separates_authors() -> None:
    X_tr, X_te, y_idx, prompts, folds, n_classes = _make_synthetic_embeddings()
    tr = folds != 0
    va = folds == 0
    oof_g = infer_embedding_prompt_groups(X_tr[va], cap=n_classes, thr=0.35)
    te_g = infer_embedding_prompt_groups(X_te, cap=n_classes, thr=0.35)

    head = FullSharedPromptGaussianHead(wpca_dim=24)
    va_lp, te_lp = head.fit_predict(X_tr[tr], y_idx[tr], prompts[tr], X_tr[va], oof_g, X_te, te_g, n_classes)
    assert va_lp.shape == (int(va.sum()), n_classes)
    assert te_lp.shape == (len(X_te), n_classes)
    assert np.isfinite(va_lp).all() and np.isfinite(te_lp).all()
    acc = float(np.mean(va_lp.argmax(axis=1) == y_idx[va]))
    assert acc >= 0.80


def test_embedding_head_suite_and_cached_search(tmp_path: Path) -> None:
    X_tr, X_te, y_idx, prompts, folds, n_classes = _make_synthetic_embeddings(seed=7)
    oof_g = np.zeros(len(X_tr), dtype=np.int64)
    offset = 0
    for f in range(3):
        idx = np.flatnonzero(folds == f)
        loc = infer_embedding_prompt_groups(X_tr[idx], cap=n_classes, thr=0.35)
        oof_g[idx] = loc + offset
        offset += int(loc.max()) + 1
    te_g = infer_embedding_prompt_groups(X_te, cap=n_classes, thr=0.35)

    cache_dir = tmp_path / "oof_cache"
    scores = train_embedding_head_suite(
        prefix="q3test",
        train_feats=X_tr,
        test_feats=X_te,
        y_idx=y_idx,
        prompts=prompts,
        folds=folds,
        oof_groups=oof_g,
        test_groups=te_g,
        n_classes=n_classes,
        cache_dir=cache_dir,
        n_blocks=4,
        wpca_dim=20,
        seed=42,
        include_mlp=False,  # Skip torch in CPU-only local venv
    )
    assert len(scores) == 4
    assert max(scores.values()) >= 0.80

    # Also test LM stats models
    rng = np.random.default_rng(11)
    tr_stats = rng.normal(size=(len(X_tr), 22)).astype(np.float32) + y_idx[:, None] * 0.4
    te_stats = rng.normal(size=(len(X_te), 22)).astype(np.float32)
    lm_scores = train_lm_stats_models(
        prefix="q3test",
        train_stats=tr_stats,
        test_stats=te_stats,
        y_idx=y_idx,
        prompts=prompts,
        folds=folds,
        oof_groups=oof_g,
        test_groups=te_g,
        n_classes=n_classes,
        cache_dir=cache_dir,
    )
    assert len(lm_scores) == 2

    # Run unified cached-OOF search over all 6 Tier-2 heads
    classes = np.array([f"fam{i // 2}-m{i}" for i in range(n_classes)])
    train_df = pd.DataFrame(
        {
            "id": [f"tr_{i}" for i in range(len(X_tr))],
            "prompt_id": prompts,
            "text": [f"Sample text for author {classes[y]}." for y in y_idx],
            "model": [classes[y] for y in y_idx],
        }
    )
    test_df = pd.DataFrame(
        {
            "id": [f"te_{i}" for i in range(len(X_te))],
            "text": [f"Unseen test text {i}." for i in range(len(X_te))],
        }
    )
    oof_logp = {p.stem: np.load(p)["oof_logp"] for p in cache_dir.glob("*.npz")}
    test_logp = {p.stem: np.load(p)["test_logp"] for p in cache_dir.glob("*.npz")}

    res = run_search_from_cached_oof(
        train_df=train_df,
        test_df=test_df,
        oof_logp=oof_logp,
        test_logp=test_logp,
        classes=classes,
        y_idx=y_idx,
        folds=folds,
        oof_inferred_groups=oof_g,
        test_inferred_groups=te_g,
        work_dir=tmp_path / "search_out",
        time_budget_minutes=1.0,
        max_trials=40,
        write_submission=True,
    )
    assert (tmp_path / "search_out" / "best_config.json").exists()
    assert (tmp_path / "search_out" / "submission.parquet").exists()
    assert res["report"]["n_trials"] == 40

    # Verify Tier-2 GPU notebook builder
    nb_path = build_tier2_gpu_notebook(search_minutes=15.0, max_trials=2000)
    assert nb_path.exists()
