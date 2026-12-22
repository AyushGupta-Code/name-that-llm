"""Unit tests for the 3-module ordered-permutation nested-CV search."""

import numpy as np

from src.triad_search import (
    _apply_hungarian_dedup,
    apply_module_a,
    apply_module_c,
    apply_pipeline,
    norm_lp,
)


def test_hungarian_dedup_resolves_duplicate_in_cluster():
    lp = norm_lp(
        np.array(
            [
                [3.0, 2.0, 0.0],  # strongly class 0
                [2.2, 2.0, 0.0],  # weakly class 0, close runner-up class 1
                [0.0, 0.0, 4.0],  # class 2
            ]
        )
    )
    clusters = np.array([0, 0, 0])
    out = _apply_hungarian_dedup(lp, clusters)
    preds = out.argmax(axis=1)
    assert preds.tolist() == [0, 1, 2]
    assert np.isfinite(out).all()


def test_module_a_top_k_preserves_order_and_respects_margin_gate():
    lp = norm_lp(
        np.array(
            [
                [1.0, 0.9, 0.85, 0.80, -5.0],  # margin 0.1 < 1.0 -> eligible
                [5.0, 0.0, -1.0, -2.0, -3.0],  # margin 5.0 >= 1.0 -> untouched
            ]
        )
    )
    atlas = norm_lp(
        np.array(
            [
                [0.0, 0.0, 0.0, 3.0, 5.0],  # favors class 3 inside Top-4 (class 4 is outside Top-4!)
                [0.0, 5.0, 0.0, 0.0, 0.0],
            ]
        )
    )
    out = apply_module_a(lp, atlas, atlas, {"top_k": 4, "margin_gate": 1.0, "w": 0.5, "scale": "unscaled"})
    # Row 0 should flip to class 3 (Rank 4), NOT class 4 (outside Top-4)
    assert out[0].argmax() == 3
    # Row 1 should remain unchanged
    assert out[1].argmax() == 0


def test_pipeline_order_matters_for_gated_modules():
    lp = norm_lp(np.array([[1.0, 0.7, 0.2, 0.1]]))
    atlas = norm_lp(np.array([[0.0, 2.5, 0.0, 0.0]]))
    cl5 = norm_lp(np.array([[0.0, 0.0, 3.0, 0.0]]))
    ctx = {
        "atlas_unscaled": atlas,
        "atlas_sqrtlen": atlas,
        "pb512": np.zeros_like(lp),
        "pb256": np.zeros_like(lp),
        "pb160": np.zeros_like(lp),
        "kimi4": np.zeros(1),
        "sf_x257": np.zeros_like(lp),
        "kimi_ungated": np.array([False]),
        "cluster_keys": np.array([0]),
        "kimi_idx": 0,
        "cl5_nonqwen": cl5,
        "cl5_all5": cl5,
        "meta_lr10": cl5,
        "n_words": np.array([50]),
        "families": np.array(["a", "a", "b", "c"]),
    }
    cfg_ac = {
        "order": ["A", "C"],
        "A": {"top_k": 4, "margin_gate": 1.5, "w": 0.8, "scale": "unscaled"},
        "C": {"src": "cl5_nonqwen", "gate": "margin_1.0", "w": 0.6},
    }
    cfg_ca = {**cfg_ac, "order": ["C", "A"]}
    out_ac = apply_pipeline(lp, ctx, cfg_ac)
    out_ca = apply_pipeline(lp, ctx, cfg_ca)
    # Applying A first widens margin past 1.0 so C's margin_1.0 gate skips; C first applies both!
    assert not np.allclose(out_ac, out_ca)
