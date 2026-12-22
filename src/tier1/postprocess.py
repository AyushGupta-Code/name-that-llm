"""Post-processing operators: blending, typography, sibling residual, Sinkhorn, exact prompt DP."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.tier1.features import TYPOGRAPHY_MARKS, extract_stylometric_features

# Pure Unicode punctuation invariants safe for soft forbidden-character guards
# (excludes discourse phrases like "In conclusion" which overfit 150 train prompts).
GUARD_TYPOGRAPHY_MARKS: tuple[str, ...] = (
    " — ",
    "—",
    "–",
    "’",
    "‘",
    "“",
    "”",
    '"',
    "«",
    "»",
    "…",
)

DEFAULT_PP_ORDER: tuple[str, ...] = (
    "typography",
    "guards",
    "sibling",
    "sinkhorn",
    "prompt_dp",
)


def log_softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    return arr - logsumexp(arr, axis=1, keepdims=True)


def blend_log_probs(
    log_prob_dict: dict[str, np.ndarray],
    weights: dict[str, float],
    temperatures: dict[str, float] | None = None,
    mode: str = "logprob",
) -> np.ndarray:
    """Combine normalized model log-probabilities in log-prob or probability space."""
    active = [(name, float(w)) for name, w in weights.items() if float(w) > 0.0 and name in log_prob_dict]
    if not active:
        raise ValueError("At least one model must have positive weight.")
    total_w = sum(w for _, w in active)
    temps = temperatures or {}

    if mode == "logprob":
        acc = None
        for name, w in active:
            t = max(float(temps.get(name, 1.0)), 1e-3)
            lp = log_softmax(log_prob_dict[name] / t)
            acc = (w / total_w) * lp if acc is None else acc + (w / total_w) * lp
        return log_softmax(acc)

    if mode == "prob":
        acc = None
        for name, w in active:
            t = max(float(temps.get(name, 1.0)), 1e-3)
            p = softmax(log_prob_dict[name] / t, axis=1)
            acc = (w / total_w) * p if acc is None else acc + (w / total_w) * p
        return log_softmax(np.log(np.clip(acc, 1e-12, None)))

    raise ValueError(f"Unknown blend mode: {mode}")


def _typography_presence(texts: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [[float(mark in str(text)) for mark in TYPOGRAPHY_MARKS] for text in texts],
        dtype=np.float32,
    )


def fit_typography_evidence(
    query_texts: Sequence[str],
    train_texts: Sequence[str],
    train_y_idx: np.ndarray,
    n_classes: int,
    prior_strength: float = 24.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirical-Bayes typography log-likelihood ratio evidence + gates."""
    Xtr = _typography_presence(train_texts)
    Xte = _typography_presence(query_texts)
    y = np.asarray(train_y_idx, dtype=np.int64)
    freq = np.bincount(y, minlength=n_classes).astype(np.float64)
    hits = np.asarray([Xtr[y == k].sum(axis=0) for k in range(n_classes)], dtype=np.float64)

    global_rate = (Xtr.sum(axis=0) + 2.0) / (len(Xtr) + 4.0)
    rate = (hits + prior_strength * global_rate[None, :]) / (freq[:, None] + prior_strength)
    rate = np.clip(rate, 0.01, 0.99)
    global_rate = np.clip(global_rate, 0.01, 0.99)

    signal = np.sqrt(np.mean((rate - global_rate[None, :]) ** 2, axis=0))
    pos = signal[signal > 0]
    med = float(np.median(pos)) if len(pos) > 0 else 1.0
    fw = np.clip(signal / max(med, 1e-6), 0.25, 2.0)

    ev = (Xte * fw[None, :]) @ np.log(rate).T + ((1.0 - Xte) * fw[None, :]) @ np.log1p(-rate).T
    ev -= (
        (Xte * fw[None, :]) @ np.log(global_rate)
        + ((1.0 - Xte) * fw[None, :]) @ np.log1p(-global_rate)
    )[:, None]
    ev -= ev.mean(axis=1, keepdims=True)
    ev = ev / max(float(fw.sum()), 1e-6)

    word_counts = np.array([len(str(t).split()) for t in query_texts], dtype=np.float64)
    length_gate = np.clip(np.sqrt(np.maximum(word_counts, 1.0) / 80.0), 0.40, 1.0)
    coverage_gate = np.clip(np.sqrt((Xte.sum(axis=1) + 1.0) / 4.0), 0.45, 1.0)
    return ev, length_gate * coverage_gate, Xte


def _guard_presence(texts: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [[float(mark in str(text)) for mark in GUARD_TYPOGRAPHY_MARKS] for text in texts],
        dtype=np.float32,
    )


def fit_guard_forbidden_mask(
    query_texts: Sequence[str],
    train_texts: Sequence[str],
    train_y_idx: np.ndarray,
    n_classes: int,
    min_global_hits: int = 12,
    max_class_rate: float = 0.0,
) -> np.ndarray:
    """Learn soft Unicode punctuation forbidden mask (N_query, C) strictly from training folds."""
    Xtr = _guard_presence(train_texts)
    Xte = _guard_presence(query_texts)
    y = np.asarray(train_y_idx, dtype=np.int64)
    freq = np.maximum(np.bincount(y, minlength=n_classes).astype(np.float64), 1.0)
    hits = np.asarray([Xtr[y == k].sum(axis=0) for k in range(n_classes)], dtype=np.float64)
    rates = hits / freq[:, None]  # (C, M)
    global_hits = Xtr.sum(axis=0)  # (M,)

    active_marks = global_hits >= min_global_hits
    if not np.any(active_marks):
        return np.zeros((len(query_texts), n_classes), dtype=bool)

    forbidden_per_mark = (rates <= max_class_rate) & active_marks[None, :]  # (C, M)
    # Count how many forbidden active marks appear in each query text for each class.
    violations = (Xte > 0.5).astype(np.int32) @ forbidden_per_mark.T.astype(np.int32)
    return violations > 0


def discover_families(labels: Sequence[str]) -> list[np.ndarray]:
    """Group candidate models into multi-member families by prefix before '-'."""
    by_prefix: dict[str, list[int]] = {}
    for idx, label in enumerate(labels):
        prefix = str(label).split("-")[0]
        by_prefix.setdefault(prefix, []).append(idx)
    return [np.array(cols, dtype=np.int64) for cols in by_prefix.values() if len(cols) >= 2]


def fit_sibling_evidence(
    query_style: np.ndarray,
    train_style: np.ndarray,
    train_y_idx: np.ndarray,
    families: list[np.ndarray],
    n_classes: int,
    c_value: float = 0.5,
) -> np.ndarray:
    """Fit per-family stylometric classifiers and return (N_query, C) sibling probabilities."""
    evidence = np.full((len(query_style), n_classes), 1.0 / n_classes, dtype=np.float64)
    y = np.asarray(train_y_idx, dtype=np.int64)
    for cols in families:
        mask = np.isin(y, cols)
        y_sub = y[mask]
        if len(np.unique(y_sub)) < 2:
            continue
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c_value, max_iter=1000, class_weight="balanced"),
        )
        clf.fit(train_style[mask], y_sub)
        probs = clf.predict_proba(query_style)
        for j, cls_idx in enumerate(clf.classes_):
            evidence[:, int(cls_idx)] = probs[:, j]
    return evidence


def apply_sibling_residual(
    log_probs: np.ndarray,
    sibling_evidence: np.ndarray,
    families: list[np.ndarray],
    strength: float = 0.10,
    margin_gate: float = 0.65,
) -> np.ndarray:
    """Mass-preserving within-family probability refinement (pngy_residual pattern)."""
    if strength <= 0.0 or not families:
        return log_probs
    out = log_probs.copy()
    for cols in families:
        if len(cols) < 2:
            continue
        p = softmax(out[:, cols], axis=1)
        q = np.maximum(sibling_evidence[:, cols], 1e-12)
        q /= q.sum(axis=1, keepdims=True)
        top = np.partition(p, -2, axis=1)[:, -2:]
        margin = top[:, 1] - top[:, 0]
        gate = np.clip((margin_gate - margin) / max(margin_gate, 1e-6), 0.0, 1.0) * strength
        mixed = np.clip((1.0 - gate[:, None]) * p + gate[:, None] * q, 1e-12, None)
        out[:, cols] = logsumexp(out[:, cols], axis=1, keepdims=True) + np.log(mixed)
    return log_softmax(out)


def apply_sinkhorn_balance(
    log_probs: np.ndarray,
    target_prior: np.ndarray,
    strength: float = 0.30,
    target_mix: float = 0.35,
    n_iters: int = 80,
) -> np.ndarray:
    """Soft Sinkhorn marginal balancing toward a blend of predicted and target class priors."""
    if strength <= 0.0 or len(log_probs) < log_probs.shape[1]:
        return log_probs
    P = softmax(log_probs, axis=1)
    Q = P.copy()
    rho = float(np.clip(target_mix, 0.0, 1.0))
    pred_marg = np.clip(P.mean(axis=0), 1e-6, None)
    pred_marg /= pred_marg.sum()
    prior = np.clip(np.asarray(target_prior, dtype=np.float64), 1e-6, None)
    prior /= prior.sum()
    target = (1.0 - rho) * pred_marg + rho * prior
    target /= target.sum()
    for _ in range(n_iters):
        Q *= (len(Q) * target[None, :]) / np.clip(Q.sum(axis=0, keepdims=True), 1e-12, None)
        Q /= np.clip(Q.sum(axis=1, keepdims=True), 1e-12, None)
    blended = (1.0 - strength) * np.log(P + 1e-12) + strength * np.log(Q + 1e-12)
    return log_softmax(blended)


@lru_cache(maxsize=4)
def _dp_levels(n_classes: int) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    masks = np.arange(1 << n_classes, dtype=np.int32)
    bits = 1 << np.arange(n_classes, dtype=np.int32)
    size = np.zeros(len(masks), dtype=np.uint8)
    for bit in bits:
        size[bit : 2 * bit] = size[:bit] + 1
    levels = tuple(masks[size == k] for k in range(n_classes + 1))
    slot = np.empty_like(masks)
    for layer in levels:
        slot[layer] = np.arange(len(layer), dtype=np.int32)
    return levels, bits, slot


@lru_cache(maxsize=40)
def _dp_edges(n_classes: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    levels, bits, slot = _dp_levels(n_classes)
    child = levels[k]
    used = (child[:, None] & bits) != 0
    labels = np.nonzero(used)[1].reshape(-1, k).astype(np.int32)
    parents = slot[child[:, None] ^ bits[labels]]
    return parents, labels


def distinct_marginals(unary: np.ndarray) -> np.ndarray:
    """Exact marginal posterior over injective (all-distinct) author assignments (2^C DP)."""
    scores = np.asarray(unary, dtype=np.float64)
    n, n_classes = scores.shape
    if n == 1:
        return softmax(scores, axis=1)
    if not (1 <= n <= n_classes <= 18):
        raise ValueError(f"Exact DP requires 1 <= n <= n_classes <= 18, got n={n}, C={n_classes}")

    log_weight = np.zeros(1, dtype=np.float64)
    trace = []
    for row in range(n):
        parents, labels = _dp_edges(n_classes, row + 1)
        incoming = log_weight[parents] + scores[row, labels]
        peak = incoming.max(axis=1)
        mass = np.exp(incoming - peak[:, None])
        total = mass.sum(axis=1)
        log_weight = peak + np.log(total)
        trace.append((parents, labels, mass / total[:, None]))

    posterior = np.exp(log_weight - log_weight.max())
    posterior /= posterior.sum()

    result = np.empty_like(scores)
    for row in range(n - 1, -1, -1):
        parents, labels, transition = trace.pop()
        flow = (posterior[:, None] * transition).ravel()
        result[row] = np.bincount(labels.ravel(), weights=flow, minlength=n_classes)
        posterior = np.bincount(parents.ravel(), weights=flow)
    return result


def _group_sinkhorn_distinct(scores: np.ndarray, n_iters: int = 40) -> np.ndarray:
    """Fast doubly-stochastic approximation for groups when exact DP is skipped."""
    M = np.exp(scores - scores.max(axis=1, keepdims=True))
    for _ in range(n_iters):
        M /= np.clip(M.sum(axis=1, keepdims=True), 1e-12, None)
        col_sum = M.sum(axis=0, keepdims=True)
        # Cap column sum at 1.0 (each author appears at most once per prompt)
        M /= np.maximum(col_sum, 1.0)
    M /= np.clip(M.sum(axis=1, keepdims=True), 1e-12, None)
    return M


def apply_prompt_distinct_posterior(
    log_probs: np.ndarray,
    groups: np.ndarray,
    blend: float = 0.5,
    temperature: float = 1.0,
    max_exact_size: int = 8,
) -> np.ndarray:
    """Apply exact 2^C distinct-author DP (and soft group Sinkhorn for larger clusters)."""
    if blend <= 0.0:
        return log_probs
    n_classes = log_probs.shape[1]
    out = log_probs.copy()
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    for g_id in np.flatnonzero((counts >= 2) & (counts <= n_classes)):
        idx = np.flatnonzero(inv == g_id)
        scaled = log_probs[idx] / max(temperature, 1e-3)
        if len(idx) <= max_exact_size and n_classes <= 18:
            marg = distinct_marginals(scaled)
        else:
            marg = _group_sinkhorn_distinct(scaled)
        dp_lp = np.log(np.clip(marg, 1e-12, None))
        out[idx] = (1.0 - blend) * log_probs[idx] + blend * dp_lp
    return log_softmax(out)


@dataclass
class PostProcessArtifacts:
    """Precomputed leak-free OOF (or full-train -> test) post-processing artifacts."""

    typo_evidence: np.ndarray  # (N, C)
    typo_static_gate: np.ndarray  # (N,)
    guard_forbidden: np.ndarray  # (N, C) bool
    sibling_evidence: np.ndarray  # (N, C)
    families: list[np.ndarray]
    groups: np.ndarray  # (N,) inferred prompt group IDs
    train_prior: np.ndarray  # (C,)
    uniform_prior: np.ndarray  # (C,)


def build_oof_postprocess_artifacts(
    train_texts: Sequence[str],
    y_idx: np.ndarray,
    folds: np.ndarray,
    labels: Sequence[str],
    inferred_oof_groups: np.ndarray,
    train_style: np.ndarray | None = None,
) -> PostProcessArtifacts:
    """Precompute strictly out-of-fold post-processing artifacts for leak-free CV search."""
    n = len(train_texts)
    c = len(labels)
    texts_arr = np.asarray([str(t) for t in train_texts], dtype=object)
    style = extract_stylometric_features(texts_arr) if train_style is None else train_style
    families = discover_families(labels)

    typo_ev = np.zeros((n, c), dtype=np.float64)
    typo_gate = np.zeros(n, dtype=np.float64)
    guard_mask = np.zeros((n, c), dtype=bool)
    sib_ev = np.full((n, c), 1.0 / c, dtype=np.float64)

    for fold in np.unique(folds):
        tr = folds != fold
        va = folds == fold
        ev, gate, _ = fit_typography_evidence(texts_arr[va], texts_arr[tr], y_idx[tr], c)
        typo_ev[va] = ev
        typo_gate[va] = gate
        guard_mask[va] = fit_guard_forbidden_mask(texts_arr[va], texts_arr[tr], y_idx[tr], c)
        sib_ev[va] = fit_sibling_evidence(style[va], style[tr], y_idx[tr], families, c)

    counts = np.bincount(y_idx, minlength=c).astype(np.float64) + 1.0
    train_prior = counts / counts.sum()
    uniform_prior = np.full(c, 1.0 / c, dtype=np.float64)
    return PostProcessArtifacts(
        typo_evidence=typo_ev,
        typo_static_gate=typo_gate,
        guard_forbidden=guard_mask,
        sibling_evidence=sib_ev,
        families=families,
        groups=np.asarray(inferred_oof_groups),
        train_prior=train_prior,
        uniform_prior=uniform_prior,
    )


def build_test_postprocess_artifacts(
    train_texts: Sequence[str],
    y_idx: np.ndarray,
    test_texts: Sequence[str],
    labels: Sequence[str],
    inferred_test_groups: np.ndarray,
    train_style: np.ndarray | None = None,
    test_style: np.ndarray | None = None,
) -> PostProcessArtifacts:
    """Fit post-processing artifacts on full train for test-time inference."""
    c = len(labels)
    tr_style = extract_stylometric_features(train_texts) if train_style is None else train_style
    te_style = extract_stylometric_features(test_texts) if test_style is None else test_style
    families = discover_families(labels)

    ev, gate, _ = fit_typography_evidence(test_texts, train_texts, y_idx, c)
    guard_mask = fit_guard_forbidden_mask(test_texts, train_texts, y_idx, c)
    sib_ev = fit_sibling_evidence(te_style, tr_style, y_idx, families, c)

    counts = np.bincount(y_idx, minlength=c).astype(np.float64) + 1.0
    train_prior = counts / counts.sum()
    uniform_prior = np.full(c, 1.0 / c, dtype=np.float64)
    return PostProcessArtifacts(
        typo_evidence=ev,
        typo_static_gate=gate,
        guard_forbidden=guard_mask,
        sibling_evidence=sib_ev,
        families=families,
        groups=np.asarray(inferred_test_groups),
        train_prior=train_prior,
        uniform_prior=uniform_prior,
    )


def apply_postprocess_pipeline(
    base_log_probs: np.ndarray,
    artifacts: PostProcessArtifacts,
    cfg: dict[str, Any],
    subset_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Apply configured post-processing steps in the configured order."""
    if subset_idx is None:
        lp = log_softmax(base_log_probs)
        typo_ev = artifacts.typo_evidence
        typo_gate = artifacts.typo_static_gate
        guard_mask = artifacts.guard_forbidden
        sib_ev = artifacts.sibling_evidence
        groups = artifacts.groups
    else:
        lp = log_softmax(base_log_probs[subset_idx])
        typo_ev = artifacts.typo_evidence[subset_idx]
        typo_gate = artifacts.typo_static_gate[subset_idx]
        guard_mask = artifacts.guard_forbidden[subset_idx]
        sib_ev = artifacts.sibling_evidence[subset_idx]
        groups = artifacts.groups[subset_idx]

    order = cfg.get("pp_order", DEFAULT_PP_ORDER)
    for step in order:
        if step == "typography":
            w = float(cfg.get("typo_weight", 0.0))
            if w > 0.0:
                cap = float(cfg.get("typo_cap", 0.30))
                margin_thr = float(cfg.get("typo_margin_gate", 0.60))
                probs = softmax(lp, axis=1)
                ordered = np.sort(probs, axis=1)
                margin = ordered[:, -1] - ordered[:, -2]
                conf_gate = np.clip((margin_thr - margin) / max(margin_thr, 1e-6), 0.0, 1.0)
                gate = conf_gate * typo_gate
                delta = np.clip(w * typo_ev, -cap, cap)
                lp = log_softmax(lp + gate[:, None] * delta)

        elif step == "guards":
            penalty = float(cfg.get("guard_penalty", 1.0))
            if 0.0 < penalty < 1.0 and np.any(guard_mask):
                log_pen = np.log(penalty)
                lp = lp + np.where(guard_mask, log_pen, 0.0)
                lp = log_softmax(lp)

        elif step == "sibling":
            strength = float(cfg.get("sibling_strength", 0.0))
            if strength > 0.0:
                lp = apply_sibling_residual(
                    lp,
                    sib_ev,
                    artifacts.families,
                    strength=strength,
                    margin_gate=float(cfg.get("sibling_margin_gate", 0.65)),
                )

        elif step == "sinkhorn":
            strength = float(cfg.get("sinkhorn_strength", 0.0))
            if strength > 0.0:
                target_kind = cfg.get("sinkhorn_target", "uniform")
                prior = artifacts.uniform_prior if target_kind == "uniform" else artifacts.train_prior
                lp = apply_sinkhorn_balance(
                    lp,
                    prior,
                    strength=strength,
                    target_mix=float(cfg.get("sinkhorn_mix", 0.35)),
                )

        elif step == "prompt_dp":
            blend = float(cfg.get("dp_blend", 0.0))
            if blend > 0.0:
                lp = apply_prompt_distinct_posterior(
                    lp,
                    groups,
                    blend=blend,
                    temperature=float(cfg.get("dp_temp", 1.0)),
                    max_exact_size=int(cfg.get("dp_max_exact", 8)),
                )
        else:
            raise ValueError(f"Unknown post-processing step: {step}")

    return lp
