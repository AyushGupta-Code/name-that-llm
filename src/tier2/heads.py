"""Downstream classification heads (WPCA Ledoit-Wolf Gaussian, centered LR/SVC, MLP, LM-stats)."""

from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.covariance import ledoit_wolf_shrinkage
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.tier1.features import dense_group_centre
from src.tier1.postprocess import log_softmax
from src.validation import compute_balanced_accuracy


def _l2_normalize_blocks(X: np.ndarray, n_blocks: int = 8) -> np.ndarray:
    """L2-normalize each depth/pooling block independently before concatenation."""
    arr = np.asarray(X, dtype=np.float32)
    d = arr.shape[1]
    if n_blocks <= 1 or d % n_blocks != 0:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-8)
    bs = d // n_blocks
    out = arr.copy()
    for i in range(n_blocks):
        sl = slice(i * bs, (i + 1) * bs)
        norms = np.linalg.norm(out[:, sl], axis=1, keepdims=True)
        out[:, sl] /= np.maximum(norms, 1e-8)
    return out


def _calibrate_margins(scores_cal: np.ndarray, y_cal: np.ndarray, scores_app: np.ndarray) -> np.ndarray:
    s_val = np.asarray(scores_cal, dtype=np.float64)
    s_app = np.asarray(scores_app, dtype=np.float64)
    if s_val.ndim == 1:
        s_val = np.column_stack([-s_val, s_val])
        s_app = np.column_stack([-s_app, s_app])

    def nll(log_t: float) -> float:
        scaled = s_val * np.exp(log_t)
        lse = logsumexp(scaled, axis=1)
        return float(np.mean(lse - scaled[np.arange(len(y_cal)), y_cal]))

    res = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    return log_softmax(s_app * float(np.exp(res.x)))


class FullSharedPromptGaussianHead:
    """Within-prompt PCA + two-way prompt/author Ledoit-Wolf Gaussian head (gauss.py pattern)."""

    def __init__(self, wpca_dim: int = 256, n_two_way_iters: int = 4) -> None:
        self.wpca_dim = wpca_dim
        self.n_two_way_iters = n_two_way_iters

    def fit_predict(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        prompts_tr: np.ndarray,
        X_va: np.ndarray,
        groups_va: np.ndarray,
        X_te: np.ndarray,
        groups_te: np.ndarray,
        n_classes: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        X_tr64 = np.asarray(X_tr, dtype=np.float64)
        X_va64 = np.asarray(X_va, dtype=np.float64)
        X_te64 = np.asarray(X_te, dtype=np.float64)
        n_tr, feat_dim = X_tr64.shape

        mx = X_tr64.mean(axis=0)
        sx = X_tr64.std(axis=0)
        sx = np.where(sx > 1e-8, sx, 1.0)
        Xs_tr = (X_tr64 - mx) / sx
        Xs_va = (X_va64 - mx) / sx
        Xs_te = (X_te64 - mx) / sx

        _, pinv = np.unique(prompts_tr, return_inverse=True)
        n_groups = int(pinv.max()) + 1
        cnt_p = np.bincount(pinv, minlength=n_groups).astype(np.float64)

        # Within-prompt PCA (WPCA): project onto top style directions after removing prompt means
        pm = np.zeros((n_groups, feat_dim), dtype=np.float64)
        np.add.at(pm, pinv, Xs_tr)
        pm /= np.maximum(cnt_p[:, None], 1.0)
        R_tr = Xs_tr - pm[pinv]

        d = int(min(self.wpca_dim, max(2, n_tr - n_groups - 1), feat_dim))
        if n_tr < feat_dim:
            eigvals, U = np.linalg.eigh(R_tr @ R_tr.T)
            order = np.argsort(eigvals)[::-1][:d]
            eigvals = np.clip(eigvals[order], 1e-12, None)
            V = (R_tr.T @ U[:, order]) / np.sqrt(eigvals)
        else:
            _, _, Vt = np.linalg.svd(R_tr, full_matrices=False)
            V = Vt[:d].T

        Z_tr = Xs_tr @ V
        Z_va = Xs_va @ V
        Z_te = Xs_te @ V

        # Alternating two-way decomposition: Z ≈ mu[author] + P[prompt] + E
        mu = np.zeros((n_classes, d), dtype=np.float64)
        P = np.zeros((n_groups, d), dtype=np.float64)
        for _ in range(self.n_two_way_iters):
            res_a = Z_tr - P[pinv]
            for c in range(n_classes):
                mask = y_tr == c
                if np.any(mask):
                    mu[c] = res_a[mask].mean(axis=0)
            res_p = Z_tr - mu[y_tr]
            P.fill(0.0)
            np.add.at(P, pinv, res_p)
            P /= np.maximum(cnt_p[:, None], 1.0)

        E = Z_tr - mu[y_tr] - P[pinv]
        dof = max(n_tr - n_groups - n_classes + 1, 1)
        Se_raw = (E.T @ E) / dof
        try:
            ae = float(ledoit_wolf_shrinkage(E, assume_centered=True))
        except (ValueError, np.linalg.LinAlgError):
            ae = 0.25
        Se = (1.0 - ae) * Se_raw + ae * (np.trace(Se_raw) / d) * np.eye(d) + 1e-4 * np.eye(d)

        # Also estimate between-prompt covariance Sp for Bayesian prompt marginalization
        Pc = P - P.mean(axis=0)
        Sp_raw = (Pc.T @ Pc) / max(n_groups - 1, 1) - float(np.mean(1.0 / np.maximum(cnt_p, 1.0))) * Se_raw
        try:
            ap = float(ledoit_wolf_shrinkage(Pc, assume_centered=True))
        except (ValueError, np.linalg.LinAlgError):
            ap = 0.25
        tr_sp = max(float(np.trace(Sp_raw)), 1e-8 * float(np.trace(Se)))
        Sp = (1.0 - ap) * Sp_raw + ap * (tr_sp / d) * np.eye(d)

        inv_Se = np.linalg.inv(Se)
        # Whitened discriminant for prompt-centered queries + marginal covariance for singletons
        W_cent = mu @ inv_Se
        b_cent = -0.5 * np.sum(W_cent * mu, axis=1)

        S_marg = Se + np.maximum(0.0, 1.0) * Sp
        # Ensure PSD for singleton marginal scoring
        w_m, v_m = np.linalg.eigh(S_marg)
        S_marg_inv = (v_m / np.clip(w_m, 1e-4, None)) @ v_m.T
        W_marg = mu @ S_marg_inv
        b_marg = -0.5 * np.sum(W_marg * mu, axis=1)

        def score(Z: np.ndarray, groups: np.ndarray) -> np.ndarray:
            Zc = dense_group_centre(Z, groups, lo=2, hi=n_classes)
            _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
            in_group = (cnt[inv] >= 2) & (cnt[inv] <= n_classes)
            logits_c = Zc @ W_cent.T + b_cent[None, :]
            logits_m = Z @ W_marg.T + b_marg[None, :]
            logits = np.where(in_group[:, None], logits_c, logits_m)
            return log_softmax(logits)

        return score(Z_va, groups_va), score(Z_te, groups_te)


def _train_torch_mlp_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    seed: int = 42,
    epochs: int = 35,
    hidden: int = 384,
) -> tuple[np.ndarray, np.ndarray]:
    """Residual 2-layer MLP with class-balanced label-smoothed CE & cosine LR."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scaler = StandardScaler()
    xtr = torch.tensor(scaler.fit_transform(X_tr), dtype=torch.float32)
    xva = torch.tensor(scaler.transform(X_va), dtype=torch.float32)
    xte = torch.tensor(scaler.transform(X_te), dtype=torch.float32)
    ytr = torch.tensor(y_tr, dtype=torch.long)

    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    cw = counts.sum() / np.maximum(n_classes * counts, 1.0)
    cw_t = torch.tensor(cw, dtype=torch.float32, device=device)

    in_dim = xtr.shape[1]
    model = nn.Sequential(
        nn.Dropout(0.35),
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(hidden, hidden // 2),
        nn.LayerNorm(hidden // 2),
        nn.GELU(),
        nn.Dropout(0.20),
        nn.Linear(hidden // 2, n_classes),
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(weight=cw_t, label_smoothing=0.05)

    n = len(xtr)
    batch_size = min(128, max(16, n // 10))
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = xtr[idx].to(device)
            yb = ytr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.inference_mode():
        va_logits = model(xva.to(device)).cpu().numpy()
        te_logits = model(xte.to(device)).cpu().numpy()
    return log_softmax(va_logits), log_softmax(te_logits)


def train_embedding_head_suite(
    prefix: str,
    train_feats: np.ndarray,
    test_feats: np.ndarray,
    y_idx: np.ndarray,
    prompts: np.ndarray,
    folds: np.ndarray,
    oof_groups: np.ndarray,
    test_groups: np.ndarray,
    n_classes: int,
    cache_dir: Path,
    *,
    n_blocks: int = 16,
    wpca_dim: int = 256,
    seed: int = 42,
    include_mlp: bool = True,
) -> dict[str, float]:
    """Train 5 complementary heads (LR plain/centered, SVC centered, WPCA Gauss, MLP) & cache OOF."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    X_all = _l2_normalize_blocks(train_feats, n_blocks=n_blocks)
    X_test = _l2_normalize_blocks(test_feats, n_blocks=n_blocks)
    n_folds = int(folds.max()) + 1

    head_names = [
        f"{prefix}_lr_plain",
        f"{prefix}_lr_centered",
        f"{prefix}_svc_centered",
        f"{prefix}_gauss_wpca",
    ]
    if include_mlp:
        head_names.append(f"{prefix}_mlp_centered")

    scores: dict[str, float] = {}
    for hname in head_names:
        out_path = cache_dir / f"{hname}.npz"
        if out_path.exists():
            data = np.load(out_path, allow_pickle=False)
            sc = compute_balanced_accuracy(y_idx, data["oof_logp"].argmax(axis=1))
            scores[hname] = sc
            print(f"[tier2] Loaded {hname:<26} | OOF BalAcc = {sc:.5f}", flush=True)
            continue

        t0 = time.monotonic()
        oof_lp = np.zeros((len(X_all), n_classes), dtype=np.float64)
        te_lp_acc = np.zeros((len(X_test), n_classes), dtype=np.float64)

        for fold in range(n_folds):
            tr = folds != fold
            va = folds == fold

            if hname.endswith("_lr_plain"):
                clf = LogisticRegression(
                    C=1.5, class_weight="balanced", max_iter=1000, random_state=seed + fold
                )
                clf.fit(X_all[tr], y_idx[tr])
                va_p = np.clip(clf.predict_proba(X_all[va]), 1e-12, 1.0)
                te_p = np.clip(clf.predict_proba(X_test), 1e-12, 1.0)
                va_lp = log_softmax(np.log(va_p))
                te_lp = log_softmax(np.log(te_p))

            elif hname.endswith("_lr_centered"):
                X_tr_c = dense_group_centre(X_all[tr], prompts[tr], lo=2, hi=n_classes)
                X_va_c = dense_group_centre(X_all[va], oof_groups[va], lo=2, hi=n_classes)
                X_te_c = dense_group_centre(X_test, test_groups, lo=2, hi=n_classes)
                clf = LogisticRegression(
                    C=2.0, class_weight="balanced", max_iter=1000, random_state=seed + fold
                )
                clf.fit(X_tr_c, y_idx[tr])
                va_lp = log_softmax(np.log(np.clip(clf.predict_proba(X_va_c), 1e-12, 1.0)))
                te_lp = log_softmax(np.log(np.clip(clf.predict_proba(X_te_c), 1e-12, 1.0)))

            elif hname.endswith("_svc_centered"):
                X_tr_c = dense_group_centre(X_all[tr], prompts[tr], lo=2, hi=n_classes)
                X_va_c = dense_group_centre(X_all[va], oof_groups[va], lo=2, hi=n_classes)
                X_te_c = dense_group_centre(X_test, test_groups, lo=2, hi=n_classes)
                # Inner prompt holdout for margin temperature calibration
                up = np.unique(prompts[tr])
                rng = np.random.default_rng(seed + fold)
                cal_p = set(rng.choice(up, size=max(1, len(up) // 5), replace=False).tolist())
                cal_m = np.isin(prompts[tr], list(cal_p))
                fit_m = ~cal_m
                clf_full = LinearSVC(
                    C=0.6, class_weight="balanced", max_iter=2000, random_state=seed + fold
                )
                clf_full.fit(X_tr_c, y_idx[tr])
                va_s = clf_full.decision_function(X_va_c)
                te_s = clf_full.decision_function(X_te_c)
                if np.sum(fit_m) >= n_classes and len(np.unique(y_idx[tr][fit_m])) == n_classes:
                    clf_cal = LinearSVC(
                        C=0.6, class_weight="balanced", max_iter=2000, random_state=seed + fold
                    )
                    clf_cal.fit(X_tr_c[fit_m], y_idx[tr][fit_m])
                    cal_s = clf_cal.decision_function(X_tr_c[cal_m])
                    va_lp = _calibrate_margins(cal_s, y_idx[tr][cal_m], va_s)
                    te_lp = _calibrate_margins(cal_s, y_idx[tr][cal_m], te_s)
                else:
                    va_lp = log_softmax(va_s)
                    te_lp = log_softmax(te_s)

            elif hname.endswith("_gauss_wpca"):
                head = FullSharedPromptGaussianHead(wpca_dim=wpca_dim)
                va_lp, te_lp = head.fit_predict(
                    X_all[tr],
                    y_idx[tr],
                    prompts[tr],
                    X_all[va],
                    oof_groups[va],
                    X_test,
                    test_groups,
                    n_classes,
                )

            elif hname.endswith("_mlp_centered"):
                X_tr_c = dense_group_centre(X_all[tr], prompts[tr], lo=2, hi=n_classes)
                X_va_c = dense_group_centre(X_all[va], oof_groups[va], lo=2, hi=n_classes)
                X_te_c = dense_group_centre(X_test, test_groups, lo=2, hi=n_classes)
                # Combine plain + prompt-centered representations (twin feature fusion)
                X_tr_f = np.hstack([X_all[tr], X_tr_c])
                X_va_f = np.hstack([X_all[va], X_va_c])
                X_te_f = np.hstack([X_test, X_te_c])
                va_lp, te_lp = _train_torch_mlp_fold(
                    X_tr_f, y_idx[tr], X_va_f, X_te_f, n_classes=n_classes, seed=seed + fold
                )
            else:
                raise ValueError(f"Unknown head: {hname}")

            oof_lp[va] = va_lp
            te_lp_acc += te_lp / n_folds

        oof_lp = log_softmax(oof_lp)
        te_lp_acc = log_softmax(te_lp_acc)
        np.savez_compressed(out_path, oof_logp=oof_lp, test_logp=te_lp_acc)
        sc = compute_balanced_accuracy(y_idx, oof_lp.argmax(axis=1))
        scores[hname] = sc
        print(
            f"[tier2] Trained {hname:<25} | OOF BalAcc = {sc:.5f} ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

    return scores


def train_lm_stats_models(
    prefix: str,
    train_stats: np.ndarray,
    test_stats: np.ndarray,
    y_idx: np.ndarray,
    prompts: np.ndarray,
    folds: np.ndarray,
    oof_groups: np.ndarray,
    test_groups: np.ndarray,
    n_classes: int,
    cache_dir: Path,
    seed: int = 42,
) -> dict[str, float]:
    """Train LogReg + LightGBM on raw + prompt-centered token log-prob/entropy features."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_folds = int(folds.max()) + 1
    scores: dict[str, float] = {}

    for kind in ("lr", "lgbm"):
        name = f"{prefix}_lmstats_{kind}"
        out_path = cache_dir / f"{name}.npz"
        if out_path.exists():
            data = np.load(out_path, allow_pickle=False)
            scores[name] = compute_balanced_accuracy(y_idx, data["oof_logp"].argmax(axis=1))
            continue

        oof_lp = np.zeros((len(train_stats), n_classes), dtype=np.float64)
        te_lp_acc = np.zeros((len(test_stats), n_classes), dtype=np.float64)
        for fold in range(n_folds):
            tr = folds != fold
            va = folds == fold
            tr_c = dense_group_centre(train_stats[tr], prompts[tr], lo=2, hi=n_classes)
            va_c = dense_group_centre(train_stats[va], oof_groups[va], lo=2, hi=n_classes)
            te_c = dense_group_centre(test_stats, test_groups, lo=2, hi=n_classes)
            X_tr = np.hstack([train_stats[tr], tr_c])
            X_va = np.hstack([train_stats[va], va_c])
            X_te = np.hstack([test_stats, te_c])
            if kind == "lr":
                sc = StandardScaler()
                clf = LogisticRegression(
                    C=0.5, class_weight="balanced", max_iter=1000, random_state=seed + fold
                )
                clf.fit(sc.fit_transform(X_tr), y_idx[tr])
                va_lp = log_softmax(np.log(np.clip(clf.predict_proba(sc.transform(X_va)), 1e-12, 1.0)))
                te_lp = log_softmax(np.log(np.clip(clf.predict_proba(sc.transform(X_te)), 1e-12, 1.0)))
            else:
                clf = lgb.LGBMClassifier(
                    objective="multiclass",
                    num_class=n_classes,
                    n_estimators=220,
                    learning_rate=0.04,
                    num_leaves=15,
                    colsample_bytree=0.8,
                    subsample=0.8,
                    min_child_samples=max(5, len(X_tr) // (n_classes * 6)),
                    class_weight="balanced",
                    random_state=seed + fold,
                    n_jobs=-1,
                    verbose=-1,
                )
                clf.fit(X_tr, y_idx[tr])
                va_lp = log_softmax(np.log(np.clip(clf.predict_proba(X_va), 1e-12, 1.0)))
                te_lp = log_softmax(np.log(np.clip(clf.predict_proba(X_te), 1e-12, 1.0)))
            oof_lp[va] = va_lp
            te_lp_acc += te_lp / n_folds

        oof_lp = log_softmax(oof_lp)
        te_lp_acc = log_softmax(te_lp_acc)
        np.savez_compressed(out_path, oof_logp=oof_lp, test_logp=te_lp_acc)
        sc_val = compute_balanced_accuracy(y_idx, oof_lp.argmax(axis=1))
        scores[name] = sc_val
        print(f"[tier2] Trained {name:<25} | OOF BalAcc = {sc_val:.5f}", flush=True)

    return scores
