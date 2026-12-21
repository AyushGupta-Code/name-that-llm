"""Tier 1 CPU base model zoo with resumable per-model OOF & test log-prob caching."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.covariance import ledoit_wolf_shrinkage
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.config import DEFAULT_N_FOLDS, DEFAULT_SEED, PROMPT_ID_COL, TARGET_COL, TEXT_COL
from src.tier1.features import (
    DEFAULT_VIEW_SPECS,
    MultiViewTfidf,
    dense_group_centre,
    extract_stylometric_features,
    infer_prompt_groups,
    sparse_group_centre,
)
from src.tier1.postprocess import log_softmax
from src.validation import compute_balanced_accuracy, make_folds

BASE_MODEL_NAMES: tuple[str, ...] = (
    "svc4_plain",
    "svc4_centered",
    "lr4_plain",
    "lr4_centered",
    "char_svc_plain",
    "char_svc_centered",
    "word_func_lr",
    "ridge4_centered",
    "style_lr_plain",
    "style_lr_centered",
    "style_lgbm",
    "gauss_svd",
)


def _calibrate_decision_scores(
    scores_tr_val: np.ndarray,
    y_val: np.ndarray,
    scores_apply: np.ndarray,
) -> np.ndarray:
    """Fit scalar temperature on decision margins (minimizing NLL) -> log-probabilities."""
    s_val = np.asarray(scores_tr_val, dtype=np.float64)
    s_app = np.asarray(scores_apply, dtype=np.float64)
    if s_val.ndim == 1:
        s_val = np.column_stack([-s_val, s_val])
        s_app = np.column_stack([-s_app, s_app])

    def nll(log_t: float) -> float:
        t = np.exp(log_t)
        scaled = s_val * t
        lse = logsumexp(scaled, axis=1)
        return float(np.mean(lse - scaled[np.arange(len(y_val)), y_val]))

    res = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    scale = float(np.exp(res.x))
    return log_softmax(s_app * scale)


class SharedPromptGaussianHead:
    """Ledoit-Wolf shrunk two-way Gaussian prompt/author model (gauss.py pattern)."""

    def __init__(self, svd_dim: int = 192, seed: int = DEFAULT_SEED) -> None:
        self.svd_dim = svd_dim
        self.seed = seed

    def fit_predict_log_probs(
        self,
        X_tr,
        y_tr: np.ndarray,
        prompts_tr: np.ndarray,
        X_va,
        groups_va: np.ndarray,
        X_te,
        groups_te: np.ndarray,
        n_classes: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_tr, n_feat = X_tr.shape
        dim = min(self.svd_dim, max(2, min(n_tr - 2, n_feat - 1)))
        svd = TruncatedSVD(n_components=dim, random_state=self.seed)
        Z_tr = svd.fit_transform(X_tr).astype(np.float64)
        Z_va = svd.transform(X_va).astype(np.float64)
        Z_te = svd.transform(X_te).astype(np.float64)

        mean = Z_tr.mean(axis=0)
        std = Z_tr.std(axis=0)
        std = np.where(std > 1e-8, std, 1.0)
        Z_tr = (Z_tr - mean) / std
        Z_va = (Z_va - mean) / std
        Z_te = (Z_te - mean) / std

        _, pinv = np.unique(prompts_tr, return_inverse=True)
        n_groups = int(pinv.max()) + 1
        cnt_p = np.bincount(pinv, minlength=n_groups).astype(np.float64)
        mu = np.zeros((n_classes, dim), dtype=np.float64)
        P = np.zeros((n_groups, dim), dtype=np.float64)

        for _ in range(4):
            R = Z_tr - P[pinv]
            for c in range(n_classes):
                mask = y_tr == c
                if np.any(mask):
                    mu[c] = R[mask].mean(axis=0)
            R = Z_tr - mu[y_tr]
            P.fill(0.0)
            np.add.at(P, pinv, R)
            P /= np.maximum(cnt_p[:, None], 1.0)

        E = Z_tr - mu[y_tr] - P[pinv]
        dof = max(n_tr - n_groups - n_classes + 1, 1)
        Se_raw = (E.T @ E) / dof
        try:
            shrink = float(ledoit_wolf_shrinkage(E, assume_centered=True))
        except (ValueError, np.linalg.LinAlgError):
            shrink = 0.25
        Se = (1.0 - shrink) * Se_raw + shrink * (np.trace(Se_raw) / dim) * np.eye(dim)
        Se += 1e-4 * np.eye(dim)
        inv_Se = np.linalg.inv(Se)

        def score(Z: np.ndarray, grp: np.ndarray) -> np.ndarray:
            Zc = dense_group_centre(Z, grp, lo=2, hi=n_classes)
            # Linear discriminant log-likelihood under shared shrunk covariance
            W = mu @ inv_Se  # (C, d)
            b = -0.5 * np.sum(W * mu, axis=1)  # (C,)
            logits = Zc @ W.T + b[None, :]
            return log_softmax(logits)

        return score(Z_va, groups_va), score(Z_te, groups_te)


def _fit_fold_linear_calibrated(
    clf_factory,
    X_tr,
    y_tr: np.ndarray,
    X_va,
    X_te,
    n_classes: int,
    prompts_tr: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit margin classifier (LinearSVC / Ridge) with inner-split temperature calibration."""
    # Quick inner holdout (20% of prompts) for leak-free temperature calibration
    unique_p = np.unique(prompts_tr)
    rng = np.random.default_rng(seed)
    n_cal = max(1, len(unique_p) // 5)
    cal_prompts = set(rng.choice(unique_p, size=n_cal, replace=False).tolist())
    cal_mask = np.isin(prompts_tr, list(cal_prompts))
    fit_mask = ~cal_mask

    if np.sum(fit_mask) >= n_classes and len(np.unique(y_tr[fit_mask])) == n_classes:
        clf_cal = clf_factory()
        clf_cal.fit(X_tr[fit_mask], y_tr[fit_mask])
        cal_scores = clf_cal.decision_function(X_tr[cal_mask])
        y_cal = y_tr[cal_mask]
    else:
        cal_scores = None
        y_cal = None

    clf = clf_factory()
    clf.fit(X_tr, y_tr)
    va_scores = clf.decision_function(X_va)
    te_scores = clf.decision_function(X_te)

    if cal_scores is not None and y_cal is not None:
        va_lp = _calibrate_decision_scores(cal_scores, y_cal, va_scores)
        te_lp = _calibrate_decision_scores(cal_scores, y_cal, te_scores)
    else:
        va_lp = log_softmax(va_scores)
        te_lp = log_softmax(te_scores)
    return va_lp, te_lp


def _pad_proba_to_logp(probs: np.ndarray, fold_classes: np.ndarray, n_classes: int) -> np.ndarray:
    full = np.full((len(probs), n_classes), 1e-12, dtype=np.float64)
    full[:, fold_classes.astype(np.int64)] = np.clip(probs, 1e-12, 1.0)
    return log_softmax(np.log(full))


def _train_single_model(
    model_name: str,
    train_texts: np.ndarray,
    test_texts: np.ndarray,
    y_idx: np.ndarray,
    prompts: np.ndarray,
    folds: np.ndarray,
    oof_inferred_groups: np.ndarray,
    test_inferred_groups: np.ndarray,
    train_style: np.ndarray,
    test_style: np.ndarray,
    n_classes: int,
    seed: int,
    max_features_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Train one Tier 1 base model across all CV folds and return (oof_logp, test_logp)."""
    n_folds = int(folds.max()) + 1
    oof_lp = np.zeros((len(train_texts), n_classes), dtype=np.float64)
    test_lp_folds = np.zeros((len(test_texts), n_classes), dtype=np.float64)

    def scaled_specs(specs: Sequence[tuple[str, int, int, int, float]]):
        return [
            (v, lo, hi, max(500, int(mf * max_features_scale)), w)
            for v, lo, hi, mf, w in specs
        ]

    for fold in range(n_folds):
        tr = folds != fold
        va = folds == fold

        if model_name in ("svc4_plain", "svc4_centered", "lr4_plain", "lr4_centered", "ridge4_centered", "gauss_svd"):
            vec = MultiViewTfidf(view_specs=scaled_specs(DEFAULT_VIEW_SPECS), min_df=2)
            X_tr = vec.fit_transform(train_texts[tr])
            X_va = vec.transform(train_texts[va])
            X_te = vec.transform(test_texts)

            if model_name.endswith("_centered"):
                X_tr = sparse_group_centre(X_tr, prompts[tr], lo=2, hi=n_classes)
                X_va = sparse_group_centre(X_va, oof_inferred_groups[va], lo=2, hi=n_classes)
                X_te = sparse_group_centre(X_te, test_inferred_groups, lo=2, hi=n_classes)

            if model_name in ("svc4_plain", "svc4_centered"):
                va_lp, te_lp = _fit_fold_linear_calibrated(
                    lambda f=fold: LinearSVC(
                        C=0.8 if model_name == "svc4_centered" else 1.0,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=seed + f,
                    ),
                    X_tr, y_idx[tr], X_va, X_te, n_classes, prompts[tr], seed + fold,
                )
            elif model_name in ("lr4_plain", "lr4_centered"):
                clf = LogisticRegression(
                    C=2.5 if model_name == "lr4_centered" else 2.0,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=seed + fold,
                )
                clf.fit(X_tr, y_idx[tr])
                va_lp = _pad_proba_to_logp(clf.predict_proba(X_va), clf.classes_, n_classes)
                te_lp = _pad_proba_to_logp(clf.predict_proba(X_te), clf.classes_, n_classes)
            elif model_name == "ridge4_centered":
                va_lp, te_lp = _fit_fold_linear_calibrated(
                    lambda f=fold: RidgeClassifier(
                        alpha=1.5,
                        class_weight="balanced",
                        random_state=seed + f,
                    ),
                    X_tr, y_idx[tr], X_va, X_te, n_classes, prompts[tr], seed + fold,
                )
            else:  # gauss_svd
                head = SharedPromptGaussianHead(svd_dim=192, seed=seed + fold)
                va_lp, te_lp = head.fit_predict_log_probs(
                    X_tr, y_idx[tr], prompts[tr],
                    X_va, oof_inferred_groups[va],
                    X_te, test_inferred_groups,
                    n_classes,
                )

        elif model_name in ("char_svc_plain", "char_svc_centered"):
            specs = scaled_specs([("char", 2, 6, 300_000, 1.0)])
            vec = MultiViewTfidf(view_specs=specs, min_df=3)
            X_tr = vec.fit_transform(train_texts[tr])
            X_va = vec.transform(train_texts[va])
            X_te = vec.transform(test_texts)
            if model_name == "char_svc_centered":
                X_tr = sparse_group_centre(X_tr, prompts[tr], lo=2, hi=n_classes)
                X_va = sparse_group_centre(X_va, oof_inferred_groups[va], lo=2, hi=n_classes)
                X_te = sparse_group_centre(X_te, test_inferred_groups, lo=2, hi=n_classes)
            va_lp, te_lp = _fit_fold_linear_calibrated(
                lambda f=fold: LinearSVC(
                    C=0.9, class_weight="balanced", max_iter=2000, random_state=seed + f
                ),
                X_tr, y_idx[tr], X_va, X_te, n_classes, prompts[tr], seed + fold,
            )

        elif model_name == "word_func_lr":
            specs = scaled_specs([("word", 1, 3, 200_000, 1.0), ("function", 1, 3, 60_000, 0.7)])
            vec = MultiViewTfidf(view_specs=specs, min_df=2)
            X_tr = vec.fit_transform(train_texts[tr])
            X_va = vec.transform(train_texts[va])
            X_te = vec.transform(test_texts)
            clf = LogisticRegression(
                C=2.0, class_weight="balanced", max_iter=1000, random_state=seed + fold
            )
            clf.fit(X_tr, y_idx[tr])
            va_lp = _pad_proba_to_logp(clf.predict_proba(X_va), clf.classes_, n_classes)
            te_lp = _pad_proba_to_logp(clf.predict_proba(X_te), clf.classes_, n_classes)

        elif model_name in ("style_lr_plain", "style_lr_centered"):
            X_tr = train_style[tr]
            X_va = train_style[va]
            X_te = test_style
            if model_name == "style_lr_centered":
                X_tr = dense_group_centre(X_tr, prompts[tr], lo=2, hi=n_classes)
                X_va = dense_group_centre(X_va, oof_inferred_groups[va], lo=2, hi=n_classes)
                X_te = dense_group_centre(X_te, test_inferred_groups, lo=2, hi=n_classes)
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_va_s = scaler.transform(X_va)
            X_te_s = scaler.transform(X_te)
            clf = LogisticRegression(
                C=0.5, class_weight="balanced", max_iter=1000, random_state=seed + fold
            )
            clf.fit(X_tr_s, y_idx[tr])
            va_lp = _pad_proba_to_logp(clf.predict_proba(X_va_s), clf.classes_, n_classes)
            te_lp = _pad_proba_to_logp(clf.predict_proba(X_te_s), clf.classes_, n_classes)

        elif model_name == "style_lgbm":
            X_tr_c = dense_group_centre(train_style[tr], prompts[tr], lo=2, hi=n_classes)
            X_va_c = dense_group_centre(train_style[va], oof_inferred_groups[va], lo=2, hi=n_classes)
            X_te_c = dense_group_centre(test_style, test_inferred_groups, lo=2, hi=n_classes)
            X_tr = np.hstack([train_style[tr], X_tr_c])
            X_va = np.hstack([train_style[va], X_va_c])
            X_te = np.hstack([test_style, X_te_c])
            clf = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=n_classes,
                n_estimators=220,
                learning_rate=0.05,
                num_leaves=15,
                subsample_for_bin=50000,
                colsample_bytree=0.7,
                subsample=0.8,
                min_child_samples=max(5, len(X_tr) // (n_classes * 6)),
                class_weight="balanced",
                random_state=seed + fold,
                n_jobs=-1,
                verbose=-1,
            )
            clf.fit(X_tr, y_idx[tr])
            va_lp = _pad_proba_to_logp(clf.predict_proba(X_va), clf.classes_, n_classes)
            te_lp = _pad_proba_to_logp(clf.predict_proba(X_te), clf.classes_, n_classes)
        else:
            raise ValueError(f"Unknown base model: {model_name}")

        oof_lp[va] = va_lp
        test_lp_folds += te_lp / n_folds

    return log_softmax(oof_lp), log_softmax(test_lp_folds)


def build_inferred_oof_groups(
    train_texts: np.ndarray,
    folds: np.ndarray,
    cap: int = 18,
    thr: float = 0.15,
) -> np.ndarray:
    """Infer prompt groups independently inside each validation fold (mirrors test-time clustering)."""
    groups = np.zeros(len(train_texts), dtype=np.int64)
    offset = 0
    for fold in np.unique(folds):
        idx = np.flatnonzero(folds == fold)
        local = infer_prompt_groups(train_texts[idx], cap=cap, thr=thr)
        groups[idx] = local + offset
        offset += int(local.max()) + 1 if len(local) else 0
    return groups


def fit_or_load_oof_cache(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cache_dir: Path,
    model_names: Sequence[str] = BASE_MODEL_NAMES,
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
    cluster_thr: float = 0.15,
    max_features_scale: float = 1.0,
) -> dict:
    """Train or resume-load cached OOF & test log-probabilities for all base models."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_texts = train_df[TEXT_COL].fillna("").astype(str).to_numpy()
    test_texts = test_df[TEXT_COL].fillna("").astype(str).to_numpy()
    y_str = train_df[TARGET_COL].astype(str).to_numpy()
    classes = np.sort(np.unique(y_str))
    n_classes = len(classes)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[c] for c in y_str], dtype=np.int64)
    prompts = (
        train_df[PROMPT_ID_COL].astype(str).to_numpy()
        if PROMPT_ID_COL in train_df.columns
        else np.arange(len(train_df)).astype(str)
    )
    folds = make_folds(train_df, n_splits=n_folds, seed=seed)

    meta_path = cache_dir / "meta.npz"
    if meta_path.exists():
        meta = np.load(meta_path, allow_pickle=False)
        oof_inferred_groups = meta["oof_inferred_groups"]
        test_inferred_groups = meta["test_inferred_groups"]
        train_style = meta["train_style"]
        test_style = meta["test_style"]
    else:
        t0 = time.monotonic()
        oof_inferred_groups = build_inferred_oof_groups(
            train_texts, folds, cap=n_classes, thr=cluster_thr
        )
        test_inferred_groups = infer_prompt_groups(test_texts, cap=n_classes, thr=cluster_thr)
        train_style = extract_stylometric_features(train_texts)
        test_style = extract_stylometric_features(test_texts)
        np.savez_compressed(
            meta_path,
            folds=folds,
            y_idx=y_idx,
            classes=classes,
            oof_inferred_groups=oof_inferred_groups,
            test_inferred_groups=test_inferred_groups,
            train_style=train_style,
            test_style=test_style,
        )
        print(f"[cache] Built prompt groups & stylometry in {time.monotonic() - t0:.1f}s", flush=True)

    oof_dict: dict[str, np.ndarray] = {}
    test_dict: dict[str, np.ndarray] = {}
    model_scores: dict[str, float] = {}

    for name in model_names:
        model_path = cache_dir / f"{name}.npz"
        if model_path.exists():
            data = np.load(model_path, allow_pickle=False)
            oof_lp = data["oof_logp"]
            test_lp = data["test_logp"]
            score = compute_balanced_accuracy(y_idx, oof_lp.argmax(axis=1))
            print(f"[cache] Loaded {name:<18} | OOF BalAcc = {score:.5f}", flush=True)
        else:
            t0 = time.monotonic()
            oof_lp, test_lp = _train_single_model(
                model_name=name,
                train_texts=train_texts,
                test_texts=test_texts,
                y_idx=y_idx,
                prompts=prompts,
                folds=folds,
                oof_inferred_groups=oof_inferred_groups,
                test_inferred_groups=test_inferred_groups,
                train_style=train_style,
                test_style=test_style,
                n_classes=n_classes,
                seed=seed,
                max_features_scale=max_features_scale,
            )
            np.savez_compressed(model_path, oof_logp=oof_lp, test_logp=test_lp)
            score = compute_balanced_accuracy(y_idx, oof_lp.argmax(axis=1))
            print(
                f"[cache] Trained {name:<17} | OOF BalAcc = {score:.5f} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )
        oof_dict[name] = oof_lp
        test_dict[name] = test_lp
        model_scores[name] = score

    (cache_dir / "base_scores.json").write_text(json.dumps(model_scores, indent=2))
    return {
        "classes": classes,
        "y_idx": y_idx,
        "folds": folds,
        "oof_logp": oof_dict,
        "test_logp": test_dict,
        "oof_inferred_groups": oof_inferred_groups,
        "test_inferred_groups": test_inferred_groups,
        "train_style": train_style,
        "test_style": test_style,
        "base_scores": model_scores,
    }
