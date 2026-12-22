"""Resumable cached-OOF & Nested StratifiedGroupKFold permutation search engine."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_N_FOLDS,
    DEFAULT_SEED,
    ID_COL,
    SUBMISSION_FILENAME,
    TARGET_COL,
    TEST_FILENAME,
    TEXT_COL,
    TRAIN_FILENAME,
    resolve_data_dir,
)
from src.tier1.models import BASE_MODEL_NAMES, fit_or_load_oof_cache
from src.tier1.postprocess import (
    DEFAULT_PP_ORDER,
    PostProcessArtifacts,
    apply_postprocess_pipeline,
    blend_log_probs,
    build_oof_postprocess_artifacts,
    build_test_postprocess_artifacts,
)
from src.validation import compute_balanced_accuracy, validate_submission

# Default search hyperparameter grids for coordinate / evolutionary mutation.
# Bounds regularized to prevent CV-to-LB overfitting (softer guards & prompt DP).
TYPO_WEIGHTS = [0.0, 0.5, 1.0, 1.5, 2.0]
TYPO_CAPS = [0.15, 0.25, 0.30, 0.40]
TYPO_MARGINS = [0.40, 0.60, 0.80]
GUARD_PENALTIES = [1.0, 0.50, 0.30, 0.15]
SIBLING_STRENGTHS = [0.0, 0.05, 0.10, 0.18, 0.25]
SIBLING_MARGINS = [0.45, 0.65, 0.85]
SINKHORN_STRENGTHS = [0.0, 0.15, 0.30, 0.45]
SINKHORN_MIXES = [0.20, 0.35, 0.55, 0.80]
SINKHORN_TARGETS = ["uniform", "train_prior"]
DP_BLENDS = [0.0, 0.15, 0.25, 0.35, 0.50]
DP_TEMPS = [0.85, 1.0, 1.25, 1.5, 2.0]
DP_MAX_EXACTS = [4, 6, 8]
BLEND_MODES = ["logprob", "prob"]


def canonicalize_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalize config representation for reproducible hashing & deduplication."""
    weights = {
        k: round(float(v), 4)
        for k, v in sorted(cfg.get("weights", {}).items())
        if float(v) > 1e-4
    }
    w_sum = sum(weights.values())
    if w_sum > 0:
        weights = {k: round(v / w_sum, 4) for k, v in weights.items()}

    temps = {
        k: round(float(v), 3)
        for k, v in sorted(cfg.get("temperatures", {}).items())
        if k in weights and abs(float(v) - 1.0) > 1e-3
    }

    norm = {
        "weights": weights,
        "temperatures": temps,
        "blend_mode": str(cfg.get("blend_mode", "logprob")),
        "pp_order": list(cfg.get("pp_order", DEFAULT_PP_ORDER)),
        "typo_weight": round(float(cfg.get("typo_weight", 0.0)), 4),
        "typo_cap": round(float(cfg.get("typo_cap", 0.30)), 4),
        "typo_margin_gate": round(float(cfg.get("typo_margin_gate", 0.60)), 4),
        "guard_penalty": round(float(cfg.get("guard_penalty", 1.0)), 4),
        "sibling_strength": round(float(cfg.get("sibling_strength", 0.0)), 4),
        "sibling_margin_gate": round(float(cfg.get("sibling_margin_gate", 0.65)), 4),
        "sinkhorn_strength": round(float(cfg.get("sinkhorn_strength", 0.0)), 4),
        "sinkhorn_mix": round(float(cfg.get("sinkhorn_mix", 0.35)), 4),
        "sinkhorn_target": str(cfg.get("sinkhorn_target", "uniform")),
        "dp_blend": round(float(cfg.get("dp_blend", 0.0)), 4),
        "dp_temp": round(float(cfg.get("dp_temp", 1.0)), 4),
        "dp_max_exact": int(cfg.get("dp_max_exact", 6)),
    }
    return norm


def config_hash(cfg: dict[str, Any]) -> str:
    payload = json.dumps(canonicalize_config(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def evaluate_config_per_fold(
    cfg: dict[str, Any],
    oof_logp: dict[str, np.ndarray],
    y_idx: np.ndarray,
    folds: np.ndarray,
    artifacts: PostProcessArtifacts,
    stability_penalty: float = 0.15,
) -> dict[str, Any]:
    """Evaluate a config strictly per-fold (no cross-fold batch peeking)."""
    norm = canonicalize_config(cfg)
    blended = blend_log_probs(
        oof_logp,
        weights=norm["weights"],
        temperatures=norm["temperatures"],
        mode=norm["blend_mode"],
    )

    n_folds = int(folds.max()) + 1
    preds = np.empty(len(y_idx), dtype=np.int64)
    fold_scores = []
    for fold in range(n_folds):
        idx = np.flatnonzero(folds == fold)
        lp_fold = apply_postprocess_pipeline(blended, artifacts, norm, subset_idx=idx)
        fold_pred = lp_fold.argmax(axis=1)
        preds[idx] = fold_pred
        fold_scores.append(compute_balanced_accuracy(y_idx[idx], fold_pred))

    overall_oof = compute_balanced_accuracy(y_idx, preds)
    mean_fold = float(np.mean(fold_scores))
    std_fold = float(np.std(fold_scores))
    robust_score = mean_fold - stability_penalty * std_fold
    return {
        "hash": config_hash(norm),
        "overall_oof": overall_oof,
        "mean_fold": mean_fold,
        "std_fold": std_fold,
        "robust_score": robust_score,
        "fold_scores": [round(s, 6) for s in fold_scores],
        "config": norm,
    }


def compute_nested_cv_report(
    records: list[dict[str, Any]],
    stability_penalty: float = 0.15,
) -> dict[str, Any]:
    """Compute true nested outer-fold CV score across all evaluated trials.

    For each outer fold k, selects the best config using ONLY inner folds j != k,
    then reads its untouched outer fold k score. Measures selection optimism gap.
    """
    if not records:
        return {}
    n_folds = len(records[0]["fold_scores"])
    scores_mat = np.array([r["fold_scores"] for r in records], dtype=np.float64)  # (T, K)

    outer_single_raw = []
    outer_single_robust = []
    outer_top3_mean = []
    selected_hashes_robust = []

    for k in range(n_folds):
        inner_cols = [j for j in range(n_folds) if j != k]
        inner_scores = scores_mat[:, inner_cols]
        inner_mean = inner_scores.mean(axis=1)
        inner_std = inner_scores.std(axis=1)
        inner_robust = inner_mean - stability_penalty * inner_std

        best_raw_idx = int(np.argmax(inner_mean))
        best_rob_idx = int(np.argmax(inner_robust))
        top3_idx = np.argsort(inner_robust)[-min(3, len(records)) :]

        outer_single_raw.append(float(scores_mat[best_raw_idx, k]))
        outer_single_robust.append(float(scores_mat[best_rob_idx, k]))
        outer_top3_mean.append(float(scores_mat[top3_idx, k].mean()))
        selected_hashes_robust.append(records[best_rob_idx]["hash"])

    best_raw = max(records, key=lambda r: r["overall_oof"])
    best_robust = max(records, key=lambda r: r["robust_score"])

    return {
        "n_trials": len(records),
        "raw_best_oof": round(best_raw["overall_oof"], 6),
        "raw_best_mean_fold": round(best_raw["mean_fold"], 6),
        "robust_best_oof": round(best_robust["overall_oof"], 6),
        "robust_best_mean_fold": round(best_robust["mean_fold"], 6),
        "robust_best_std_fold": round(best_robust["std_fold"], 6),
        "nested_cv_raw_selector": round(float(np.mean(outer_single_raw)), 6),
        "nested_cv_robust_selector": round(float(np.mean(outer_single_robust)), 6),
        "nested_cv_top3_avg": round(float(np.mean(outer_top3_mean)), 6),
        "selection_optimism_gap": round(
            best_raw["mean_fold"] - float(np.mean(outer_single_raw)), 6
        ),
        "outer_fold_nested_robust": [round(s, 6) for s in outer_single_robust],
        "selected_hashes_per_outer_fold": selected_hashes_robust,
        "best_robust_hash": best_robust["hash"],
    }


def _fast_exhaustive_subset_sweep(
    oof_logp: dict[str, np.ndarray],
    y_idx: np.ndarray,
    folds: np.ndarray,
    model_names: list[str],
    top_k: int = 25,
) -> list[dict[str, Any]]:
    """Evaluate all 2^M - 1 equal-weight subsets (for M <= 15) in seconds."""
    m = len(model_names)
    if m == 0:
        return []
    n_classes = oof_logp[model_names[0]].shape[1]
    lp_stack = np.stack([oof_logp[name] for name in model_names], axis=0)  # (M, N, C)
    prob_stack = np.exp(lp_stack)

    # Precompute class masks for fast balanced accuracy
    class_masks = [y_idx == c for c in range(n_classes)]
    class_counts = np.array([max(1, int(mask.sum())) for mask in class_masks], dtype=np.float64)

    def fast_bal_acc(pred: np.ndarray) -> float:
        hits = sum(float(np.sum(pred[mask] == c)) / class_counts[c] for c, mask in enumerate(class_masks))
        return hits / n_classes

    candidates: list[tuple[float, str, tuple[str, ...]]] = []
    if m <= 14:
        # Exhaustive 2^M - 1 over both logprob & prob spaces
        n_masks = 1 << m
        for mask in range(1, n_masks):
            idxs = [i for i in range(m) if (mask >> i) & 1]
            subset = tuple(model_names[i] for i in idxs)
            lp_sum = lp_stack[idxs].sum(axis=0)
            candidates.append((fast_bal_acc(lp_sum.argmax(axis=1)), "logprob", subset))
            p_sum = prob_stack[idxs].sum(axis=0)
            candidates.append((fast_bal_acc(p_sum.argmax(axis=1)), "prob", subset))
    else:
        # When M > 14 (Tier-1 + Tier-2), run singles + pairs + forward greedy + random subsets
        single_scores = []
        for i in range(m):
            subset = (model_names[i],)
            sc = fast_bal_acc(lp_stack[i].argmax(axis=1))
            single_scores.append((sc, i))
            candidates.append((sc, "logprob", subset))
        for i, j in itertools.combinations(range(m), 2):
            subset = (model_names[i], model_names[j])
            candidates.append((fast_bal_acc((lp_stack[i] + lp_stack[j]).argmax(axis=1)), "logprob", subset))
            candidates.append((fast_bal_acc((prob_stack[i] + prob_stack[j]).argmax(axis=1)), "prob", subset))

        # Forward greedy selection in both logprob and prob spaces
        for mode_name, stack in (("logprob", lp_stack), ("prob", prob_stack)):
            chosen: list[int] = []
            cur_sum = np.zeros_like(stack[0])
            for _ in range(min(10, m)):
                best_i, best_sc = -1, -1.0
                for i in range(m):
                    if i in chosen:
                        continue
                    sc = fast_bal_acc((cur_sum + stack[i]).argmax(axis=1))
                    if sc > best_sc:
                        best_sc, best_i = sc, i
                if best_i < 0:
                    break
                chosen.append(best_i)
                cur_sum = cur_sum + stack[best_i]
                candidates.append((best_sc, mode_name, tuple(model_names[i] for i in sorted(chosen))))

        # Top-10 exhaustive subsets (2^10 - 1 = 1023 subsets)
        top10 = [i for _, i in sorted(single_scores, reverse=True)[:10]]
        for mask in range(1, 1 << len(top10)):
            idxs = [top10[b] for b in range(len(top10)) if (mask >> b) & 1]
            subset = tuple(model_names[i] for i in sorted(idxs))
            candidates.append((fast_bal_acc(lp_stack[idxs].sum(axis=0).argmax(axis=1)), "logprob", subset))
            candidates.append((fast_bal_acc(prob_stack[idxs].sum(axis=0).argmax(axis=1)), "prob", subset))

    candidates.sort(key=lambda x: x[0], reverse=True)
    # Keep top_k plus all single models for baseline logging
    seen = set()
    configs: list[dict[str, Any]] = []
    for name in model_names:
        key = ("logprob", (name,))
        seen.add(key)
        configs.append({"weights": {name: 1.0}, "blend_mode": "logprob"})

    for _, mode, subset in candidates:
        key = (mode, subset)
        if key in seen:
            continue
        seen.add(key)
        configs.append({"weights": {name: 1.0 for name in subset}, "blend_mode": mode})
        if len(configs) >= len(model_names) + top_k:
            break
    return configs


def _mutate_config(
    parent: dict[str, Any],
    model_names: list[str],
    rng: np.random.Generator,
    partner: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a mutated / crossed-over candidate configuration."""
    cfg = json.loads(json.dumps(parent))

    # Optional crossover of model weights
    if partner is not None and rng.random() < 0.4:
        alpha = float(rng.uniform(0.2, 0.8))
        w_new = {}
        for m in model_names:
            w1 = float(cfg["weights"].get(m, 0.0))
            w2 = float(partner["weights"].get(m, 0.0))
            val = alpha * w1 + (1.0 - alpha) * w2
            if val > 0.01:
                w_new[m] = val
        if w_new:
            cfg["weights"] = w_new

    n_edits = int(rng.integers(1, 4))
    for _ in range(n_edits):
        choice = int(rng.integers(0, 12))
        if choice == 0:  # Perturb an existing model weight or add/drop a model
            m = str(rng.choice(model_names))
            cur = float(cfg["weights"].get(m, 0.0))
            if cur == 0.0:
                cfg["weights"][m] = float(rng.uniform(0.05, 0.40))
            elif rng.random() < 0.25 and len(cfg["weights"]) > 1:
                cfg["weights"].pop(m, None)
            else:
                cfg["weights"][m] = float(np.clip(cur * np.exp(rng.normal(0.0, 0.45)), 0.02, 5.0))
        elif choice == 1:  # Model temperature tweak
            active = list(cfg["weights"].keys())
            if active:
                m = str(rng.choice(active))
                cfg.setdefault("temperatures", {})[m] = float(
                    rng.choice([0.65, 0.8, 1.0, 1.25, 1.5])
                )
        elif choice == 2:
            cfg["blend_mode"] = str(rng.choice(BLEND_MODES))
        elif choice == 3:
            cfg["typo_weight"] = float(rng.choice(TYPO_WEIGHTS))
            cfg["typo_cap"] = float(rng.choice(TYPO_CAPS))
        elif choice == 4:
            cfg["typo_margin_gate"] = float(rng.choice(TYPO_MARGINS))
        elif choice == 5:
            cfg["guard_penalty"] = float(rng.choice(GUARD_PENALTIES))
        elif choice == 6:
            cfg["sibling_strength"] = float(rng.choice(SIBLING_STRENGTHS))
            cfg["sibling_margin_gate"] = float(rng.choice(SIBLING_MARGINS))
        elif choice == 7:
            cfg["sinkhorn_strength"] = float(rng.choice(SINKHORN_STRENGTHS))
            cfg["sinkhorn_mix"] = float(rng.choice(SINKHORN_MIXES))
        elif choice == 8:
            cfg["sinkhorn_target"] = str(rng.choice(SINKHORN_TARGETS))
        elif choice == 9:
            cfg["dp_blend"] = float(rng.choice(DP_BLENDS))
            cfg["dp_temp"] = float(rng.choice(DP_TEMPS))
        elif choice == 10:
            cfg["dp_max_exact"] = int(rng.choice(DP_MAX_EXACTS))
        elif choice == 11:  # Permute post-processing application order
            order = list(cfg.get("pp_order", DEFAULT_PP_ORDER))
            i, j = rng.choice(len(order), size=2, replace=False)
            order[i], order[j] = order[j], order[i]
            cfg["pp_order"] = order

    if not cfg.get("weights"):
        cfg["weights"] = {str(rng.choice(model_names)): 1.0}
    return cfg


def predict_test_with_config(
    cfg: dict[str, Any],
    test_logp: dict[str, np.ndarray],
    test_artifacts: PostProcessArtifacts,
    classes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run winning config on test log-probabilities and return (pred_labels, final_logp)."""
    norm = canonicalize_config(cfg)
    blended = blend_log_probs(
        test_logp,
        weights=norm["weights"],
        temperatures=norm["temperatures"],
        mode=norm["blend_mode"],
    )
    final_lp = apply_postprocess_pipeline(blended, test_artifacts, norm)
    pred_labels = classes[final_lp.argmax(axis=1)]
    return pred_labels, final_lp


def run_resumable_search(
    data_dir: Path | str | None = None,
    work_dir: Path | str = "search_outputs",
    resume_from: Path | str | None = None,
    model_names: Sequence[str] = BASE_MODEL_NAMES,
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
    time_budget_minutes: float = 420.0,
    max_trials: int = 5000,
    max_features_scale: float = 1.0,
    stability_penalty: float = 0.15,
    write_submission: bool = True,
) -> dict[str, Any]:
    """Run resumable 3-phase cached-OOF & nested-CV permutation search."""
    t_start = time.monotonic()

    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    cache_dir = work_path / "oof_cache"
    results_jsonl = work_path / "search_results.jsonl"

    # Optional warm-resume from an earlier Kaggle Dataset / directory
    if resume_from is not None:
        src_resume = Path(resume_from)
        cache_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for f in src_resume.rglob("*.npz"):
            dst = cache_dir / f.name
            if not dst.exists():
                dst.write_bytes(f.read_bytes())
                copied += 1
        print(f"[search] Restored {copied} cached .npz files from {src_resume}", flush=True)
        for cand_jsonl in src_resume.rglob("search_results.jsonl"):
            if not results_jsonl.exists():
                results_jsonl.write_bytes(cand_jsonl.read_bytes())
                break

    data_path = resolve_data_dir(data_dir)
    train_df = pd.read_csv(data_path / TRAIN_FILENAME)
    test_df = pd.read_csv(data_path / TEST_FILENAME)
    print(f"[search] Train: {train_df.shape} | Test: {test_df.shape}", flush=True)

    # Stage 1: Fit or load cached OOF & test log-probabilities for all base models
    cache = fit_or_load_oof_cache(
        train_df=train_df,
        test_df=test_df,
        cache_dir=cache_dir,
        model_names=model_names,
        n_folds=n_folds,
        seed=seed,
        max_features_scale=max_features_scale,
    )
    classes = cache["classes"]
    y_idx = cache["y_idx"]
    folds = cache["folds"]
    oof_logp = cache["oof_logp"]
    test_logp = cache["test_logp"]
    active_models = list(oof_logp.keys())

    # Precompute strictly OOF post-processing artifacts once
    train_texts = train_df[TEXT_COL].fillna("").astype(str).to_numpy()
    test_texts = test_df[TEXT_COL].fillna("").astype(str).to_numpy()
    oof_artifacts = build_oof_postprocess_artifacts(
        train_texts=train_texts,
        y_idx=y_idx,
        folds=folds,
        labels=classes,
        inferred_oof_groups=cache["oof_inferred_groups"],
        train_style=cache["train_style"],
    )

    # Reload existing trials if resuming
    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    if results_jsonl.exists():
        for line in results_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["hash"] not in seen_hashes:
                seen_hashes.add(rec["hash"])
                records.append(rec)
        print(f"[search] Resumed {len(records)} previous trials from {results_jsonl}", flush=True)

    best_robust = max(records, key=lambda r: r["robust_score"]) if records else None
    last_ckpt = time.monotonic()

    def save_checkpoint(force: bool = False) -> None:
        nonlocal last_ckpt
        now = time.monotonic()
        if not force and (now - last_ckpt) < 20.0:
            return
        last_ckpt = now
        if not records:
            return
        report = compute_nested_cv_report(records, stability_penalty=stability_penalty)
        ranked = sorted(records, key=lambda r: r["robust_score"], reverse=True)
        (work_path / "best_config.json").write_text(json.dumps(ranked[0], indent=2))
        (work_path / "top_configs.json").write_text(json.dumps(ranked[:20], indent=2))
        (work_path / "nested_cv_report.json").write_text(json.dumps(report, indent=2))

    def try_eval(cfg: dict[str, Any], phase: str) -> dict[str, Any] | None:
        nonlocal best_robust
        h = config_hash(cfg)
        if h in seen_hashes:
            return None
        rec = evaluate_config_per_fold(
            cfg, oof_logp, y_idx, folds, oof_artifacts, stability_penalty=stability_penalty
        )
        rec["phase"] = phase
        rec["elapsed_s"] = round(time.monotonic() - t_start, 2)
        seen_hashes.add(h)
        records.append(rec)
        with results_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if best_robust is None or rec["robust_score"] > best_robust["robust_score"]:
            best_robust = rec
            print(
                f"[NEW BEST | {phase:<12} | trial {len(records):>4}] "
                f"robust={rec['robust_score']:.5f} oof={rec['overall_oof']:.5f} "
                f"mean={rec['mean_fold']:.5f}±{rec['std_fold']:.5f}",
                flush=True,
            )
            save_checkpoint(force=True)
        else:
            save_checkpoint(force=False)
        return rec

    # Start Stage-2 search timer AFTER Stage-1 OOF caching finishes so caching never eats search budget
    deadline = time.monotonic() + max(time_budget_minutes, 0.1) * 60.0

    def has_budget() -> bool:
        return (len(records) == 0) or (time.monotonic() < deadline and len(records) < max_trials)

    # Phase 1: Exhaustive 2^M - 1 base-model subset sweep
    print("[phase 1] Running exhaustive base-model subset sweep...", flush=True)
    phase1_cfgs = _fast_exhaustive_subset_sweep(oof_logp, y_idx, folds, active_models, top_k=25)
    for cfg in phase1_cfgs:
        if not has_budget():
            break
        try_eval(cfg, phase="p1_subset")

    # Phase 2: Exhaustive 2^5 post-processing toggles + ordering permutations on top base blends
    print("[phase 2] Running exhaustive post-processing toggle & order permutations...", flush=True)
    top_base = sorted(records, key=lambda r: r["robust_score"], reverse=True)[:4]
    pp_defaults = {
        "typo": {"typo_weight": 1.5, "typo_cap": 0.30, "typo_margin_gate": 0.60},
        "guard": {"guard_penalty": 0.15},
        "sib": {"sibling_strength": 0.12, "sibling_margin_gate": 0.65},
        "sink": {"sinkhorn_strength": 0.30, "sinkhorn_mix": 0.35, "sinkhorn_target": "uniform"},
        "dp": {"dp_blend": 0.45, "dp_temp": 1.0, "dp_max_exact": 6},
    }
    for base_rec in top_base:
        for bits in itertools.product([0, 1], repeat=5):
            if not has_budget():
                break
            if sum(bits) == 0:
                continue
            cand = json.loads(json.dumps(base_rec["config"]))
            if bits[0]:
                cand.update(pp_defaults["typo"])
            if bits[1]:
                cand.update(pp_defaults["guard"])
            if bits[2]:
                cand.update(pp_defaults["sib"])
            if bits[3]:
                cand.update(pp_defaults["sink"])
            if bits[4]:
                cand.update(pp_defaults["dp"])
            try_eval(cand, phase="p2_pp_grid")

    # Test all permutations of active post-processing step order on the current top-2 configs
    top_after_grid = sorted(records, key=lambda r: r["robust_score"], reverse=True)[:2]
    for rec in top_after_grid:
        cfg = rec["config"]
        active_steps = []
        if cfg["typo_weight"] > 0:
            active_steps.append("typography")
        if cfg["guard_penalty"] < 1.0:
            active_steps.append("guards")
        if cfg["sibling_strength"] > 0:
            active_steps.append("sibling")
        if cfg["sinkhorn_strength"] > 0:
            active_steps.append("sinkhorn")
        if cfg["dp_blend"] > 0:
            active_steps.append("prompt_dp")
        inactive_steps = [s for s in DEFAULT_PP_ORDER if s not in active_steps]
        if len(active_steps) >= 2:
            for perm in itertools.permutations(active_steps):
                if not has_budget():
                    break
                cand = json.loads(json.dumps(cfg))
                cand["pp_order"] = list(perm) + inactive_steps
                try_eval(cand, phase="p2_pp_order")

    # Phase 3: Continuous evolutionary + coordinate refinement until time/trial budget ends
    print("[phase 3] Running continuous evolutionary & coordinate refinement...", flush=True)
    rng = np.random.default_rng(seed + len(records))
    stagnant_steps = 0
    while has_budget():
        ranked = sorted(records, key=lambda r: r["robust_score"], reverse=True)
        elite = ranked[: min(15, len(ranked))]
        parent = elite[int(rng.integers(0, len(elite)))]["config"]
        partner = elite[int(rng.integers(0, len(elite)))]["config"] if len(elite) > 1 else None
        cand = _mutate_config(parent, active_models, rng, partner=partner)
        res = try_eval(cand, phase="p3_evolve")
        if res is None:
            stagnant_steps += 1
            if stagnant_steps > 200:
                # Fresh random exploration restart
                k = int(rng.integers(1, max(2, len(active_models) + 1)))
                chosen = rng.choice(active_models, size=k, replace=False)
                rand_w = rng.dirichlet(np.ones(k))
                rand_cfg = {
                    "weights": {str(m): float(w) for m, w in zip(chosen, rand_w, strict=True)},
                    "blend_mode": str(rng.choice(BLEND_MODES)),
                    "typo_weight": float(rng.choice(TYPO_WEIGHTS)),
                    "guard_penalty": float(rng.choice(GUARD_PENALTIES)),
                    "sibling_strength": float(rng.choice(SIBLING_STRENGTHS)),
                    "sinkhorn_strength": float(rng.choice(SINKHORN_STRENGTHS)),
                    "sinkhorn_target": str(rng.choice(SINKHORN_TARGETS)),
                    "dp_blend": float(rng.choice(DP_BLENDS)),
                    "dp_temp": float(rng.choice(DP_TEMPS)),
                    "pp_order": list(rng.permutation(list(DEFAULT_PP_ORDER))),
                }
                try_eval(rand_cfg, phase="p3_restart")
                stagnant_steps = 0
        else:
            stagnant_steps = 0

    save_checkpoint(force=True)
    report = compute_nested_cv_report(records, stability_penalty=stability_penalty)
    best_rec = max(records, key=lambda r: r["robust_score"])

    print("\n=== SEARCH COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)

    if write_submission:
        test_artifacts = build_test_postprocess_artifacts(
            train_texts=train_texts,
            y_idx=y_idx,
            test_texts=test_texts,
            labels=classes,
            inferred_test_groups=cache["test_inferred_groups"],
            train_style=cache["train_style"],
            test_style=cache["test_style"],
        )
        pred_labels, _ = predict_test_with_config(
            best_rec["config"], test_logp, test_artifacts, classes
        )
        sub_df = pd.DataFrame(
            {ID_COL: test_df[ID_COL].reset_index(drop=True), TARGET_COL: pred_labels}
        )
        validate_submission(sub_df, test_df, valid_labels=classes)
        sub_path = work_path / SUBMISSION_FILENAME
        sub_df.to_parquet(sub_path, index=False)
        print(f"[search] Wrote validated best submission to {sub_path} ({len(sub_df)} rows)", flush=True)

    return {"best": best_rec, "report": report}


def run_search_from_cached_oof(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    oof_logp: dict[str, np.ndarray],
    test_logp: dict[str, np.ndarray],
    classes: np.ndarray,
    y_idx: np.ndarray,
    folds: np.ndarray,
    oof_inferred_groups: np.ndarray,
    test_inferred_groups: np.ndarray,
    work_dir: Path | str = "search_outputs",
    train_style: np.ndarray | None = None,
    test_style: np.ndarray | None = None,
    seed: int = DEFAULT_SEED,
    time_budget_minutes: float = 20.0,
    max_trials: int = 3000,
    stability_penalty: float = 0.15,
    write_submission: bool = True,
) -> dict[str, Any]:
    """Run Stage-2 3-phase Nested-CV permutation search over any dict of cached OOF/test log-probs."""
    t_start = time.monotonic()
    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    results_jsonl = work_path / "search_results.jsonl"

    active_models = sorted(oof_logp.keys())
    train_texts = train_df[TEXT_COL].fillna("").astype(str).to_numpy()
    test_texts = test_df[TEXT_COL].fillna("").astype(str).to_numpy()
    oof_artifacts = build_oof_postprocess_artifacts(
        train_texts=train_texts,
        y_idx=y_idx,
        folds=folds,
        labels=classes,
        inferred_oof_groups=oof_inferred_groups,
        train_style=train_style,
    )

    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    if results_jsonl.exists():
        for line in results_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["hash"] not in seen_hashes:
                seen_hashes.add(rec["hash"])
                records.append(rec)
        print(f"[search] Resumed {len(records)} previous trials from {results_jsonl}", flush=True)

    best_robust = max(records, key=lambda r: r["robust_score"]) if records else None
    last_ckpt = time.monotonic()

    def save_checkpoint(force: bool = False) -> None:
        nonlocal last_ckpt
        now = time.monotonic()
        if not force and (now - last_ckpt) < 20.0:
            return
        last_ckpt = now
        if not records:
            return
        report = compute_nested_cv_report(records, stability_penalty=stability_penalty)
        ranked = sorted(records, key=lambda r: r["robust_score"], reverse=True)
        (work_path / "best_config.json").write_text(json.dumps(ranked[0], indent=2))
        (work_path / "top_configs.json").write_text(json.dumps(ranked[:20], indent=2))
        (work_path / "nested_cv_report.json").write_text(json.dumps(report, indent=2))

    def try_eval(cfg: dict[str, Any], phase: str) -> dict[str, Any] | None:
        nonlocal best_robust
        h = config_hash(cfg)
        if h in seen_hashes:
            return None
        rec = evaluate_config_per_fold(
            cfg, oof_logp, y_idx, folds, oof_artifacts, stability_penalty=stability_penalty
        )
        rec["phase"] = phase
        rec["elapsed_s"] = round(time.monotonic() - t_start, 2)
        seen_hashes.add(h)
        records.append(rec)
        with results_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if best_robust is None or rec["robust_score"] > best_robust["robust_score"]:
            best_robust = rec
            print(
                f"[NEW BEST | {phase:<12} | trial {len(records):>4}] "
                f"robust={rec['robust_score']:.5f} oof={rec['overall_oof']:.5f} "
                f"mean={rec['mean_fold']:.5f}±{rec['std_fold']:.5f}",
                flush=True,
            )
            save_checkpoint(force=True)
        else:
            save_checkpoint(force=False)
        return rec

    deadline = time.monotonic() + max(time_budget_minutes, 0.1) * 60.0

    def has_budget() -> bool:
        return (len(records) == 0) or (time.monotonic() < deadline and len(records) < max_trials)

    print(f"[phase 1] Running subset sweep across {len(active_models)} cached models...", flush=True)
    phase1_cfgs = _fast_exhaustive_subset_sweep(oof_logp, y_idx, folds, active_models, top_k=30)
    for cfg in phase1_cfgs:
        if not has_budget():
            break
        try_eval(cfg, phase="p1_subset")

    print("[phase 2] Running exhaustive post-processing toggle & order permutations...", flush=True)
    top_base = sorted(records, key=lambda r: r["robust_score"], reverse=True)[:4]
    pp_defaults = {
        "typo": {"typo_weight": 1.5, "typo_cap": 0.30, "typo_margin_gate": 0.60},
        "guard": {"guard_penalty": 0.15},
        "sib": {"sibling_strength": 0.12, "sibling_margin_gate": 0.65},
        "sink": {"sinkhorn_strength": 0.30, "sinkhorn_mix": 0.35, "sinkhorn_target": "uniform"},
        "dp": {"dp_blend": 0.35, "dp_temp": 1.0, "dp_max_exact": 6},
    }
    for base_rec in top_base:
        for bits in itertools.product([0, 1], repeat=5):
            if not has_budget():
                break
            if sum(bits) == 0:
                continue
            cand = json.loads(json.dumps(base_rec["config"]))
            if bits[0]:
                cand.update(pp_defaults["typo"])
            if bits[1]:
                cand.update(pp_defaults["guard"])
            if bits[2]:
                cand.update(pp_defaults["sib"])
            if bits[3]:
                cand.update(pp_defaults["sink"])
            if bits[4]:
                cand.update(pp_defaults["dp"])
            try_eval(cand, phase="p2_pp_grid")

    top_after_grid = sorted(records, key=lambda r: r["robust_score"], reverse=True)[:2]
    for rec in top_after_grid:
        cfg = rec["config"]
        active_steps = []
        if cfg["typo_weight"] > 0:
            active_steps.append("typography")
        if cfg["guard_penalty"] < 1.0:
            active_steps.append("guards")
        if cfg["sibling_strength"] > 0:
            active_steps.append("sibling")
        if cfg["sinkhorn_strength"] > 0:
            active_steps.append("sinkhorn")
        if cfg["dp_blend"] > 0:
            active_steps.append("prompt_dp")
        inactive_steps = [s for s in DEFAULT_PP_ORDER if s not in active_steps]
        if len(active_steps) >= 2:
            for perm in itertools.permutations(active_steps):
                if not has_budget():
                    break
                cand = json.loads(json.dumps(cfg))
                cand["pp_order"] = list(perm) + inactive_steps
                try_eval(cand, phase="p2_pp_order")

    print("[phase 3] Running continuous evolutionary & coordinate refinement...", flush=True)
    rng = np.random.default_rng(seed + len(records))
    stagnant_steps = 0
    while has_budget():
        ranked = sorted(records, key=lambda r: r["robust_score"], reverse=True)
        elite = ranked[: min(15, len(ranked))]
        parent = elite[int(rng.integers(0, len(elite)))]["config"]
        partner = elite[int(rng.integers(0, len(elite)))]["config"] if len(elite) > 1 else None
        cand = _mutate_config(parent, active_models, rng, partner=partner)
        res = try_eval(cand, phase="p3_evolve")
        if res is None:
            stagnant_steps += 1
            if stagnant_steps > 200:
                k = int(rng.integers(1, min(9, len(active_models) + 1)))
                chosen = rng.choice(active_models, size=k, replace=False)
                rand_w = rng.dirichlet(np.ones(k))
                rand_cfg = {
                    "weights": {str(m): float(w) for m, w in zip(chosen, rand_w, strict=True)},
                    "blend_mode": str(rng.choice(BLEND_MODES)),
                    "typo_weight": float(rng.choice(TYPO_WEIGHTS)),
                    "guard_penalty": float(rng.choice(GUARD_PENALTIES)),
                    "sibling_strength": float(rng.choice(SIBLING_STRENGTHS)),
                    "sinkhorn_strength": float(rng.choice(SINKHORN_STRENGTHS)),
                    "sinkhorn_target": str(rng.choice(SINKHORN_TARGETS)),
                    "dp_blend": float(rng.choice(DP_BLENDS)),
                    "dp_temp": float(rng.choice(DP_TEMPS)),
                    "pp_order": list(rng.permutation(list(DEFAULT_PP_ORDER))),
                }
                try_eval(rand_cfg, phase="p3_restart")
                stagnant_steps = 0
        else:
            stagnant_steps = 0

    save_checkpoint(force=True)
    report = compute_nested_cv_report(records, stability_penalty=stability_penalty)
    best_rec = max(records, key=lambda r: r["robust_score"])

    print("\n=== SEARCH COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)

    if write_submission:
        test_artifacts = build_test_postprocess_artifacts(
            train_texts=train_texts,
            y_idx=y_idx,
            test_texts=test_texts,
            labels=classes,
            inferred_test_groups=test_inferred_groups,
            train_style=train_style,
            test_style=test_style,
        )
        pred_labels, _ = predict_test_with_config(
            best_rec["config"], test_logp, test_artifacts, classes
        )
        sub_df = pd.DataFrame(
            {ID_COL: test_df[ID_COL].reset_index(drop=True), TARGET_COL: pred_labels}
        )
        validate_submission(sub_df, test_df, valid_labels=classes)
        sub_path = work_path / SUBMISSION_FILENAME
        sub_df.to_parquet(sub_path, index=False)
        print(f"[search] Wrote validated best submission to {sub_path} ({len(sub_df)} rows)", flush=True)

    return {"best": best_rec, "report": report}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resumable Tier-1 nested-CV permutation search.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path("search_outputs"))
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--folds", type=int, default=DEFAULT_N_FOLDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--minutes", type=float, default=420.0)
    parser.add_argument("--max-trials", type=int, default=5000)
    parser.add_argument("--feature-scale", type=float, default=1.0)
    parser.add_argument("--stability-penalty", type=float, default=0.15)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_resumable_search(
        data_dir=args.data_dir,
        work_dir=args.work_dir,
        resume_from=args.resume_from,
        n_folds=args.folds,
        seed=args.seed,
        time_budget_minutes=args.minutes,
        max_trials=args.max_trials,
        max_features_scale=args.feature_scale,
        stability_penalty=args.stability_penalty,
    )
