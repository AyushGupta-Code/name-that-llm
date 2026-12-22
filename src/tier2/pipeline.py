"""End-to-end Tier-2 GPU pipeline: multi-backbone extraction + ModernBERT FT + unified Nested-CV search."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_N_FOLDS,
    DEFAULT_SEED,
    PROMPT_ID_COL,
    TARGET_COL,
    TEST_FILENAME,
    TEXT_COL,
    TRAIN_FILENAME,
    resolve_data_dir,
)
from src.search import run_search_from_cached_oof
from src.tier1.features import extract_stylometric_features
from src.tier1.models import build_inferred_oof_groups
from src.tier2.extractors import (
    STYLE_INSTRUCTION,
    extract_multilayer_features,
    infer_embedding_prompt_groups,
    resolve_kaggle_model_dir,
)
from src.tier2.heads import train_embedding_head_suite, train_lm_stats_models
from src.tier2.modernbert_ft import finetune_modernbert_cv
from src.validation import compute_balanced_accuracy, make_folds


def _infer_fold_embedding_groups(
    train_sem_emb: np.ndarray,
    folds: np.ndarray,
    n_classes: int,
    thr: float = 0.62,
) -> np.ndarray:
    """Cluster each validation fold independently using semantic embeddings (no fold leakage)."""
    groups = np.zeros(len(train_sem_emb), dtype=np.int64)
    offset = 0
    for fold in np.unique(folds):
        idx = np.flatnonzero(folds == fold)
        local = infer_embedding_prompt_groups(train_sem_emb[idx], cap=n_classes, thr=thr)
        groups[idx] = local + offset
        offset += int(local.max()) + 1 if len(local) else 0
    return groups


def _evaluate_group_purity(true_prompts: np.ndarray, pred_groups: np.ndarray, folds: np.ndarray) -> float:
    """Compute weighted average cluster purity against true prompt_id across validation folds."""
    purities = []
    for fold in np.unique(folds):
        idx = np.flatnonzero(folds == fold)
        tp = true_prompts[idx]
        pg = pred_groups[idx]
        correct = 0
        for g in np.unique(pg):
            m = pg == g
            _, counts = np.unique(tp[m], return_counts=True)
            correct += int(counts.max())
        purities.append(correct / max(1, len(idx)))
    return float(np.mean(purities))


def run_tier2_gpu_pipeline(
    data_dir: Path | str | None = None,
    work_dir: Path | str = "tier2_outputs",
    tier1_cache_dir: Path | str | None = None,
    qwen_emb_ref: str = "qwen-lm/qwen-3-embedding/Transformers/4b/1",
    qwen_base_ref: str = "qwen-lm/qwen-3/Transformers/4b-base/1",
    modernbert_ref: str = "answer-ai/modernbert/Transformers/large/2",
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
    search_minutes: float = 15.0,
    max_trials: int = 2500,
    run_qwen_emb: bool = True,
    run_qwen_base: bool = True,
    run_modernbert: bool = True,
    modernbert_epochs: int = 4,
    max_len: int = 512,
) -> dict:
    """Run Tier-2 GPU feature extraction + fine-tuning, merge with Tier-1 cache, and run nested-CV search."""
    t0 = time.monotonic()
    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    cache_dir = work_path / "oof_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Restore Tier-1 cached models if available
    if tier1_cache_dir is not None:
        src_t1 = Path(tier1_cache_dir)
        restored = 0
        for f in src_t1.rglob("*.npz"):
            if f.name == "meta.npz":
                continue
            dst = cache_dir / f.name
            if not dst.exists():
                dst.write_bytes(f.read_bytes())
                restored += 1
        print(f"[tier2] Restored {restored} Tier-1 cached OOF models from {src_t1}", flush=True)

    data_path = resolve_data_dir(data_dir)
    train_df = pd.read_csv(data_path / TRAIN_FILENAME)
    test_df = pd.read_csv(data_path / TEST_FILENAME)
    print(f"[tier2] Train: {train_df.shape} | Test: {test_df.shape}", flush=True)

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

    train_style = extract_stylometric_features(train_texts)
    test_style = extract_stylometric_features(test_texts)
    # Fallback TF-IDF prompt groups (will be upgraded by Qwen3-Embedding semantic groups below)
    oof_groups = build_inferred_oof_groups(train_texts, folds, cap=n_classes, thr=0.15)
    test_groups = infer_embedding_prompt_groups(test_style, cap=n_classes, thr=0.95)
    tfidf_purity = _evaluate_group_purity(prompts, oof_groups, folds)
    print(f"[tier2] TF-IDF inferred OOF group purity: {tfidf_purity:.4f}", flush=True)

    all_scores: dict[str, float] = {}

    # 1. Qwen3-Embedding-4B: semantic prompt clustering + 8-depth multi-layer style heads
    qemb_heads = [
        "q3emb4_lr_plain",
        "q3emb4_lr_centered",
        "q3emb4_svc_centered",
        "q3emb4_gauss_wpca",
        "q3emb4_mlp_centered",
    ]
    if run_qwen_emb and all((cache_dir / f"{h}.npz").exists() for h in qemb_heads):
        print("[tier2] All 5 q3emb4 heads already cached — skipping Qwen3-Embedding-4B extraction!", flush=True)
    elif run_qwen_emb:
        qemb_dir = resolve_kaggle_model_dir(qwen_emb_ref, fallback_keywords=("qwen", "embedding"))
        all_texts = list(train_texts) + list(test_texts)
        qemb_out = extract_multilayer_features(
            qemb_dir,
            all_texts,
            instruction=STYLE_INSTRUCTION,
            max_len=max_len,
            n_depths=8,
            token_budget=4096,
            extract_lm_stats=False,
            pool_mode="last_and_mean",
        )
        n_tr = len(train_texts)
        tr_sem = qemb_out["semantic_emb"][:n_tr]
        te_sem = qemb_out["semantic_emb"][n_tr:]

        # Tune cosine clustering threshold on semantic embeddings cleanly
        best_thr, best_pur = 0.62, -1.0
        for thr in (0.50, 0.56, 0.62, 0.68, 0.74):
            g_cand = _infer_fold_embedding_groups(tr_sem, folds, n_classes=n_classes, thr=thr)
            pur = _evaluate_group_purity(prompts, g_cand, folds)
            _, cnts = np.unique(g_cand, return_counts=True)
            frac_grouped = float(np.mean(cnts[np.unique(g_cand, return_inverse=True)[1]] >= 2))
            score_c = pur * (0.5 + 0.5 * frac_grouped)
            print(f"[cluster] thr={thr:.2f} | purity={pur:.4f} | grouped={frac_grouped:.3f}", flush=True)
            if score_c > best_pur:
                best_pur, best_thr = score_c, thr
        oof_groups = _infer_fold_embedding_groups(tr_sem, folds, n_classes=n_classes, thr=best_thr)
        test_groups = infer_embedding_prompt_groups(te_sem, cap=n_classes, thr=best_thr)
        print(f"[cluster] Selected Qwen3-Embedding cluster thr={best_thr:.2f}", flush=True)

        sc_qemb = train_embedding_head_suite(
            prefix="q3emb4",
            train_feats=qemb_out["layer_feats"][:n_tr],
            test_feats=qemb_out["layer_feats"][n_tr:],
            y_idx=y_idx,
            prompts=prompts,
            folds=folds,
            oof_groups=oof_groups,
            test_groups=test_groups,
            n_classes=n_classes,
            cache_dir=cache_dir,
            n_blocks=16,
            wpca_dim=256,
            seed=seed,
            include_mlp=True,
        )
        all_scores.update(sc_qemb)
        del qemb_out

    # 2. Qwen3-4B-Base: 8-depth causal hidden states + token-level log-prob/entropy fingerprinting
    qbase_heads = [
        "q3base4_lr_plain",
        "q3base4_lr_centered",
        "q3base4_svc_centered",
        "q3base4_gauss_wpca",
        "q3base4_mlp_centered",
        "q3base4_lmstats_lr",
        "q3base4_lmstats_lgbm",
    ]
    if run_qwen_base and all((cache_dir / f"{h}.npz").exists() for h in qbase_heads):
        print("[tier2] All 7 q3base4 heads already cached — skipping Qwen3-4B-Base extraction!", flush=True)
    elif run_qwen_base:
        qbase_dir = resolve_kaggle_model_dir(qwen_base_ref, fallback_keywords=("qwen-3", "4b-base"))
        all_texts = list(train_texts) + list(test_texts)
        qbase_out = extract_multilayer_features(
            qbase_dir,
            all_texts,
            instruction="",
            max_len=max_len,
            n_depths=8,
            token_budget=3072,
            extract_lm_stats=True,
            pool_mode="last_and_mean",
        )
        n_tr = len(train_texts)
        sc_qbase = train_embedding_head_suite(
            prefix="q3base4",
            train_feats=qbase_out["layer_feats"][:n_tr],
            test_feats=qbase_out["layer_feats"][n_tr:],
            y_idx=y_idx,
            prompts=prompts,
            folds=folds,
            oof_groups=oof_groups,
            test_groups=test_groups,
            n_classes=n_classes,
            cache_dir=cache_dir,
            n_blocks=16,
            wpca_dim=256,
            seed=seed + 100,
            include_mlp=True,
        )
        all_scores.update(sc_qbase)

        sc_lms = train_lm_stats_models(
            prefix="q3base4",
            train_stats=qbase_out["lm_stats"][:n_tr],
            test_stats=qbase_out["lm_stats"][n_tr:],
            y_idx=y_idx,
            prompts=prompts,
            folds=folds,
            oof_groups=oof_groups,
            test_groups=test_groups,
            n_classes=n_classes,
            cache_dir=cache_dir,
            seed=seed + 200,
        )
        all_scores.update(sc_lms)
        del qbase_out

    # 3. ModernBERT-large: end-to-end 5-fold fine-tuning + fine-tuned Gaussian head
    if run_modernbert:
        mbert_dir = resolve_kaggle_model_dir(modernbert_ref, fallback_keywords=("modernbert", "large"))
        sc_mb = finetune_modernbert_cv(
            model_path=mbert_dir,
            train_texts=train_texts,
            test_texts=test_texts,
            y_idx=y_idx,
            prompts=prompts,
            folds=folds,
            oof_groups=oof_groups,
            test_groups=test_groups,
            n_classes=n_classes,
            cache_dir=cache_dir,
            max_len=min(768, max_len + 256),
            epochs=modernbert_epochs,
            batch_size=8,
            grad_accum=2,
            lr=3e-5,
            seed=seed + 300,
        )
        all_scores.update(sc_mb)

    # Save updated meta.npz with semantic prompt groups
    np.savez_compressed(
        cache_dir / "meta.npz",
        folds=folds,
        y_idx=y_idx,
        classes=classes,
        oof_inferred_groups=oof_groups,
        test_inferred_groups=test_groups,
        train_style=train_style,
        test_style=test_style,
    )

    # Load ALL cached models (Tier-1 + Tier-2) whose shapes match train & test
    oof_logp: dict[str, np.ndarray] = {}
    test_logp: dict[str, np.ndarray] = {}
    for npz_file in sorted(cache_dir.glob("*.npz")):
        if npz_file.name == "meta.npz":
            continue
        name = npz_file.stem
        arr = np.load(npz_file, allow_pickle=False)
        if "oof_logp" not in arr or "test_logp" not in arr:
            continue
        if arr["oof_logp"].shape != (len(train_df), n_classes):
            continue
        if arr["test_logp"].shape != (len(test_df), n_classes):
            print(f"[tier2] Skipping mismatched test_logp shape for {name}", flush=True)
            continue
        oof_logp[name] = arr["oof_logp"]
        test_logp[name] = arr["test_logp"]
        all_scores[name] = compute_balanced_accuracy(y_idx, arr["oof_logp"].argmax(axis=1))

    (work_path / "all_model_scores.json").write_text(
        json.dumps(dict(sorted(all_scores.items(), key=lambda kv: kv[1], reverse=True)), indent=2)
    )
    print("\n=== ALL CACHED MODEL OOF BALANCED ACCURACIES ===", flush=True)
    for k, v in sorted(all_scores.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {k:<26} {v:.5f}", flush=True)

    # 4. Run unified Nested-CV Permutation Search over ALL Tier-1 + Tier-2 models
    search_res = run_search_from_cached_oof(
        train_df=train_df,
        test_df=test_df,
        oof_logp=oof_logp,
        test_logp=test_logp,
        classes=classes,
        y_idx=y_idx,
        folds=folds,
        oof_inferred_groups=oof_groups,
        test_inferred_groups=test_groups,
        work_dir=work_path,
        train_style=train_style,
        test_style=test_style,
        seed=seed,
        time_budget_minutes=search_minutes,
        max_trials=max_trials,
        stability_penalty=0.15,
        write_submission=True,
    )
    print(f"[tier2] Total GPU pipeline finished in {(time.monotonic() - t0) / 60.0:.1f} min", flush=True)
    return {"model_scores": all_scores, "search": search_res}
