"""Exhaustive ordered-permutation nested-CV search across three orthogonal upgrade modules.

Modules:
  A: Unscaled / length-scaled Top-K ATLAS conditional log-likelihood (margin-gated).
  B: PB-115 Depth-512/256 Low-Reasoning upgrade + ungated Kimi/X257 + Hungarian cluster dedup.
  C: Non-Qwen multi-family diversity (CL5 4-NonQwen / MetaLR10) with length & tie-break gating.

Evaluates every non-empty subset and permutation order (16 topologies total) under strict
5-fold prompt-grouped nested CV with 5,000-draw prompt-clustered bootstrap 95% CIs.
"""

from __future__ import annotations

import json
from itertools import permutations, product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp, softmax
from sklearn.metrics import balanced_accuracy_score

from src.atlas_search import paired_interval
from src.tier1.features import infer_prompt_groups


def norm_lp(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    return a - logsumexp(a, axis=1, keepdims=True)


def _margins_and_order(lp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-lp, axis=1, kind="stable")
    top2 = np.take_along_axis(lp, order[:, :2], axis=1)
    return order, top2[:, 0] - top2[:, 1]


def apply_module_a(
    lp: np.ndarray,
    atlas_unscaled: np.ndarray,
    atlas_sqrtlen: np.ndarray,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Module A: Margin-gated Top-K ATLAS conditional log-likelihood update."""
    w = float(cfg["w"])
    if w <= 0.0:
        return lp
    src = atlas_sqrtlen if cfg["scale"] == "sqrt_len" else atlas_unscaled
    top_k = int(cfg["top_k"])
    gate = float(cfg["margin_gate"])

    out = lp.copy()
    order, margin = _margins_and_order(out)
    elig = np.ones(len(out), dtype=bool) if gate >= 50.0 else (margin < gate)
    if not np.any(elig):
        return out

    idx = np.flatnonzero(elig)
    if top_k >= out.shape[1]:
        sub_src = src[idx]
        sub_src = sub_src - sub_src.mean(axis=1, keepdims=True)
        out[idx] = norm_lp(out[idx] + w * sub_src)
        return out

    cols = order[idx, :top_k]
    rows_2d = idx[:, None]
    sub_src = src[rows_2d, cols]
    # Zero-mean inside Top-K so total mass of Top-K vs rest is preserved.
    sub_delta = sub_src - sub_src.mean(axis=1, keepdims=True)
    out[rows_2d, cols] += w * sub_delta
    return norm_lp(out)


def _apply_hungarian_dedup(
    lp: np.ndarray,
    cluster_keys: np.ndarray,
    max_cluster_size: int = 8,
    margin_push: float = 0.05,
) -> np.ndarray:
    """Resolve duplicate predicted authors within inferred clusters via exact assignment."""
    out = lp.copy()
    preds = out.argmax(axis=1)
    # Group indices by cluster key quickly via argsort.
    sort_idx = np.argsort(cluster_keys, kind="stable")
    sorted_keys = cluster_keys[sort_idx]
    splits = np.flatnonzero(np.diff(sorted_keys)) + 1
    groups = np.split(sort_idx, splits)

    for grp in groups:
        k = len(grp)
        if k < 2 or k > max_cluster_size:
            continue
        grp_preds = preds[grp]
        if len(set(grp_preds.tolist())) == k:
            continue
        sub_lp = out[grp]
        r_ind, c_ind = linear_sum_assignment(-sub_lp)
        for r, c_opt in zip(r_ind, c_ind):
            row_i = grp[r]
            cur_p = grp_preds[r]
            if cur_p != c_opt:
                # Demote conflicted duplicate just below the assigned author, preserving other log-odds.
                needed = float(out[row_i, cur_p] - out[row_i, c_opt] + margin_push)
                out[row_i, cur_p] -= max(needed, 0.0)
    return norm_lp(out)


def apply_module_b(
    lp: np.ndarray,
    pb512: np.ndarray,
    pb256: np.ndarray,
    pb160: np.ndarray,
    kimi4: np.ndarray,
    sf_x257: np.ndarray,
    kimi_ungated_mask: np.ndarray,
    cluster_keys: np.ndarray,
    kimi_idx: int,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Module B: PB-115 depth parity + ungated Kimi/X257 + Hungarian cluster deduplication."""
    out = lp.copy()
    pb_mode = cfg["pb_mode"]
    pb_w = float(cfg["pb_w"])
    if pb_mode != "none" and pb_w > 0.0:
        if pb_mode == "L512_raw":
            out = out + pb_w * pb512
        elif pb_mode == "L512_delta":
            out = out + pb_w * (pb512 - pb160)
        elif pb_mode == "L256_delta":
            out = out + pb_w * (pb256 - pb160)
        else:
            raise ValueError(f"Unknown pb_mode: {pb_mode}")

    kw = float(cfg["kimi_w"])
    xw = float(cfg["x257_w"])
    if (kw > 0.0 or xw > 0.0) and np.any(kimi_ungated_mask):
        uk = kimi_ungated_mask
        if kw > 0.0:
            out[uk, kimi_idx] += kw * np.clip(kimi4[uk], -6.5, 6.5)
        if xw > 0.0:
            out[uk] += xw * sf_x257[uk]

    out = norm_lp(out)
    if cfg["hungarian"]:
        out = _apply_hungarian_dedup(out, cluster_keys)
    return out


def apply_module_c(
    lp: np.ndarray,
    cl5_nonqwen: np.ndarray,
    cl5_all5: np.ndarray,
    meta_lr10: np.ndarray,
    n_words: np.ndarray,
    families: np.ndarray,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Module C: Non-Qwen multi-family diversity with margin / length / sibling-tie gating."""
    w = float(cfg["w"])
    if w <= 0.0:
        return lp
    src_name = cfg["src"]
    if src_name == "cl5_nonqwen":
        src = cl5_nonqwen
    elif src_name == "cl5_all5":
        src = cl5_all5
    elif src_name == "meta_lr10":
        src = meta_lr10
    else:
        raise ValueError(f"Unknown Module C src: {src_name}")

    out = lp.copy()
    gate = cfg["gate"]
    if gate == "global":
        out = out + w * src
    elif gate == "margin_1.0":
        _, margin = _margins_and_order(out)
        m = margin < 1.0
        out[m] += w * src[m]
    elif gate == "short_80w":
        m = n_words < 80
        out[m] += w * src[m]
    elif gate == "short_boost":
        mult = np.where(n_words < 80, 1.8, 0.5)[:, None]
        out = out + (w * mult) * src
    elif gate == "sibling_tie":
        order, margin = _margins_and_order(out)
        top1, top2 = order[:, 0], order[:, 1]
        same_fam = families[top1] == families[top2]
        src_p = softmax(src, axis=1)
        idx = np.arange(len(out))
        p_t2 = src_p[idx, top2]
        # High-precision tie-break when top-2 are siblings, gap is tight, and non-Qwen backs top-2.
        m = same_fam & (margin < 0.6) & (p_t2 >= 0.45)
        if np.any(m):
            mi = np.flatnonzero(m)
            cols = order[mi, :2]
            rows_2d = mi[:, None]
            sub = src[rows_2d, cols]
            sub = sub - sub.mean(axis=1, keepdims=True)
            out[rows_2d, cols] += (w * 3.0) * sub
    else:
        raise ValueError(f"Unknown Module C gate: {gate}")
    return norm_lp(out)


def apply_pipeline(lp: np.ndarray, ctx: dict[str, Any], cfg: dict[str, Any]) -> np.ndarray:
    """Apply an ordered permutation of modules A, B, C."""
    cur = lp
    for step in cfg["order"]:
        if step == "A":
            cur = apply_module_a(cur, ctx["atlas_unscaled"], ctx["atlas_sqrtlen"], cfg["A"])
        elif step == "B":
            cur = apply_module_b(
                cur,
                ctx["pb512"],
                ctx["pb256"],
                ctx["pb160"],
                ctx["kimi4"],
                ctx["sf_x257"],
                ctx["kimi_ungated"],
                ctx["cluster_keys"],
                ctx["kimi_idx"],
                cfg["B"],
            )
        elif step == "C":
            cur = apply_module_c(
                cur,
                ctx["cl5_nonqwen"],
                ctx["cl5_all5"],
                ctx["meta_lr10"],
                ctx["n_words"],
                ctx["families"],
                cfg["C"],
            )
        else:
            raise ValueError(f"Unknown module step: {step}")
    return cur


def module_a_grid() -> list[dict[str, Any]]:
    grid = []
    for top_k, margin_gate, w in product((2, 4, 18), (1.0, 1.5, 99.0), (0.30, 0.50, 0.70)):
        grid.append({"top_k": top_k, "margin_gate": margin_gate, "w": w, "scale": "unscaled"})
    # Include sqrt_len controls for direct A/B comparison
    for top_k, w in product((4, 18), (0.10, 0.25)):
        grid.append({"top_k": top_k, "margin_gate": 1.5, "w": w, "scale": "sqrt_len"})
    return grid


def module_b_grid() -> list[dict[str, Any]]:
    grid = []
    pb_opts = [
        ("none", 0.0),
        ("L512_raw", 0.15),
        ("L512_raw", 0.25),
        ("L512_delta", 0.25),
        ("L512_delta", 0.40),
        ("L256_delta", 0.25),
    ]
    kimi_opts = [
        (0.0, 0.0),
        (0.7, 0.0),
        (0.7, 0.1),
    ]
    for (pb_mode, pb_w), (kw, xw), hung in product(pb_opts, kimi_opts, (False, True)):
        if pb_mode == "none" and kw == 0.0 and xw == 0.0 and not hung:
            continue
        grid.append({"pb_mode": pb_mode, "pb_w": pb_w, "kimi_w": kw, "x257_w": xw, "hungarian": hung})
    return grid


def module_c_grid() -> list[dict[str, Any]]:
    grid = []
    for src, gate, w in product(
        ("cl5_nonqwen", "cl5_all5", "meta_lr10"),
        ("global", "margin_1.0", "short_80w", "short_boost", "sibling_tie"),
        (0.06, 0.12, 0.20),
    ):
        grid.append({"src": src, "gate": gate, "w": w})
    return grid


def block_weights(frame: pd.DataFrame, n_classes: int) -> np.ndarray:
    """Balanced-accuracy weight matrix (n_blocks, n_rows) across (regime, fold) blocks."""
    groups = []
    for _, part in frame.groupby(["regime", "fold"], sort=True):
        counts = np.bincount(part["y"].to_numpy(), minlength=n_classes)
        assert (counts > 0).all()
        w = np.zeros(len(frame), dtype=np.float64)
        w[part.index.to_numpy()] = 1.0 / (n_classes * counts[part["y"].to_numpy()])
        groups.append(w)
    return np.stack(groups)


def score_predictions(
    preds: np.ndarray,
    y: np.ndarray,
    base_pred: np.ndarray,
    w_blocks: np.ndarray,
) -> tuple[float, float, float, int, int]:
    """Return (mean_ba, mean_gain, robust_gain, changes, positive_blocks)."""
    before_ok = (base_pred == y).astype(np.float64)
    after_ok = (preds == y).astype(np.float64)
    base_scores = w_blocks @ before_ok
    gains = w_blocks @ (after_ok - before_ok)
    mean_gain = float(gains.mean())
    robust_gain = float(mean_gain - 0.25 * gains.std())
    changes = int(np.sum(preds != base_pred))
    pos_blocks = int(np.sum(gains > 0.0))
    return float((base_scores + gains).mean()), mean_gain, robust_gain, changes, pos_blocks


def _subset_ctx(ctx: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    out = {}
    for k, v in ctx.items():
        if isinstance(v, np.ndarray) and len(v) == len(mask):
            out[k] = v[mask]
        else:
            out[k] = v
    return out


def search_outer_fold(
    lp_dev: np.ndarray,
    y_dev: np.ndarray,
    base_pred_dev: np.ndarray,
    ctx_dev: dict[str, Any],
    w_blocks: np.ndarray,
    top_k_per_module: int = 4,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Two-stage exhaustive permutation search on dev folds (4 of 5 folds).

    Stage 1: Score every individual config of A, B, and C.
    Stage 2: Take top `top_k_per_module` configs from each of A, B, C and score ALL
             pair permutations (AB, BA, AC, CA, BC, CB) and ALL 6 full triad
             permutations (ABC, ACB, BAC, BCA, CAB, CBA), plus identity.
    """
    records = []
    configs: list[dict[str, Any]] = []

    def record(cfg: dict[str, Any], pred: np.ndarray) -> None:
        ba, mg, rg, chg, pb = score_predictions(pred, y_dev, base_pred_dev, w_blocks)
        topo = "".join(cfg["order"]) if cfg["order"] else "identity"
        configs.append(cfg)
        records.append(
            {
                "cfg_idx": len(configs) - 1,
                "topology": topo,
                "n_modules": len(cfg["order"]),
                "ba": ba,
                "mean_gain": mg,
                "robust_gain": rg,
                "changes": chg,
                "positive_blocks": pb,
                "config_json": json.dumps(cfg, sort_keys=True),
            }
        )

    # Identity baseline
    record({"order": []}, base_pred_dev)

    # Stage 1: All single-module configs + cache their output lp matrices!
    single_lps: dict[str, list[tuple[dict[str, Any], np.ndarray, float]]] = {"A": [], "B": [], "C": []}
    for mod_key, mod_grid in (("A", module_a_grid()), ("B", module_b_grid()), ("C", module_c_grid())):
        for mcfg in mod_grid:
            cfg = {"order": [mod_key], mod_key: mcfg}
            out_lp = apply_pipeline(lp_dev, ctx_dev, cfg)
            pred = out_lp.argmax(axis=1)
            record(cfg, pred)
            rg = records[-1]["robust_gain"]
            single_lps[mod_key].append((mcfg, out_lp, rg))

    # Select top-K distinct configs per module for full permutation cross-product
    top_mods: dict[str, list[tuple[dict[str, Any], np.ndarray]]] = {}
    for mod_key in ("A", "B", "C"):
        ranked = sorted(single_lps[mod_key], key=lambda item: item[2], reverse=True)
        top_mods[mod_key] = [(c, mat) for c, mat, _ in ranked[:top_k_per_module]]

    # Stage 2a: All 6 ordered pairs (AB, BA, AC, CA, BC, CB) — cache pair output lps for Stage 2b!
    pair_lps: dict[tuple[str, str], list[tuple[dict[str, Any], np.ndarray]]] = {}
    for m1, m2 in permutations(("A", "B", "C"), 2):
        pair_lps[(m1, m2)] = []
        for c1, lp1 in top_mods[m1]:
            for c2, _ in top_mods[m2]:
                cfg_step2 = {"order": [m2], m2: c2}
                lp12 = apply_pipeline(lp1, ctx_dev, cfg_step2)
                full_cfg = {"order": [m1, m2], m1: c1, m2: c2}
                record(full_cfg, lp12.argmax(axis=1))
                pair_lps[(m1, m2)].append((full_cfg, lp12))

    # Stage 2b: All 6 full triad permutations (ABC, ACB, BAC, BCA, CAB, CBA)
    for m1, m2, m3 in permutations(("A", "B", "C"), 3):
        for pair_cfg, lp12 in pair_lps[(m1, m2)]:
            for c3, _ in top_mods[m3]:
                lp123 = apply_pipeline(lp12, ctx_dev, {"order": [m3], m3: c3})
                full_cfg = {
                    "order": [m1, m2, m3],
                    m1: pair_cfg[m1],
                    m2: pair_cfg[m2],
                    m3: c3,
                }
                record(full_cfg, lp123.argmax(axis=1))

    df = pd.DataFrame(records).sort_values(
        ["robust_gain", "n_modules", "changes"], ascending=[False, True, True], kind="stable"
    )
    return df, configs


def build_benchmark_data(
    train_path: Path,
    audit_path: Path,
    stack_path: Path,
    comp_path: Path,
    amanatar_dir: Path,
    atlas_path: Path,
) -> tuple[list[str], dict[str, Any], dict[str, Any]]:
    """Load and align both benchmarks (stack_oof 0.758 proxy & e11b 0.771 multi-regime audit)."""
    train = pd.read_csv(train_path, dtype={"id": str}).set_index("id", verify_integrity=True)
    labels = sorted(train["model"].unique())
    l2i = {l: i for i, l in enumerate(labels)}
    families = np.array([l.split("-")[0] for l in labels])
    kimi_idx = l2i["kimi-k3"]

    audit = pd.read_parquet(audit_path).reset_index(drop=True)
    folds_map = audit.groupby("prompt_id")["fold"].first()
    train["fold"] = train["prompt_id"].map(folds_map).astype(int)
    train["y"] = train["model"].map(l2i).astype(int)
    train["n_words"] = train["text"].str.split().str.len().to_numpy()

    stack = np.load(stack_path, allow_pickle=False)
    assert np.array_equal(stack["ids"], train.index.to_numpy())
    assert list(stack["labels"]) == labels
    stack_lp = norm_lp(stack["lp"])

    comp = np.load(comp_path, allow_pickle=False)
    assert np.array_equal(comp["ids"], train.index.to_numpy())
    kimi4_2699 = comp["kimi_4ref_llr"].astype(np.float64)
    sf_x257_2699 = norm_lp(comp["sf_x257_ll18"])

    bank = np.load(amanatar_dir / "stage1_10model_oof_bank.npz", allow_pickle=True)
    assert np.array_equal(bank["ids"], train.index.to_numpy())
    cl5_nonqwen_2699 = norm_lp(
        np.mean(
            [norm_lp(bank[k]) for k in ("m_cl5_llama32_3b", "m_cl5_olmo2_1b", "m_cl5_granite33_2b", "m_cl5_smollm2_1p7b")],
            axis=0,
        )
    )
    cl5_all5_2699 = norm_lp(
        np.mean(
            [
                norm_lp(bank[k])
                for k in (
                    "m_cl5_llama32_3b",
                    "m_cl5_olmo2_1b",
                    "m_cl5_granite33_2b",
                    "m_cl5_smollm2_1p7b",
                    "m_cl5_qwen3_4b_base",
                )
            ],
            axis=0,
        )
    )
    meta_lr10_2699 = norm_lp(bank["oof_meta_lr10"])

    pb = np.load(amanatar_dir / "pb115_depth_and_ensemble_oofs.npz", allow_pickle=True)
    pb512_2699 = norm_lp(
        0.5 * np.log(np.clip(pb["L512_pb115_lr"], 1e-9, 1.0))
        + 0.5 * np.log(np.clip(pb["L512_pb115_lgb5"], 1e-9, 1.0))
    )
    pb256_2699 = norm_lp(
        0.5 * np.log(np.clip(pb["L256_pb115_lr"], 1e-9, 1.0))
        + 0.5 * np.log(np.clip(pb["L256_pb115_lgb5"], 1e-9, 1.0))
    )
    pb160_2699 = norm_lp(
        0.5 * np.log(np.clip(pb["L160_pb115_lr"], 1e-9, 1.0))
        + 0.5 * np.log(np.clip(pb["L160_pb115_lgb5"], 1e-9, 1.0))
    )

    atlas_df = pd.read_parquet(atlas_path).set_index("id").loc[train.index]
    atlas_raw_2699 = atlas_df[["LL_" + l for l in labels]].to_numpy(np.float64)
    atlas_unscaled_2699 = norm_lp(atlas_raw_2699)
    atlas_sqrtlen_2699 = norm_lp(atlas_raw_2699 * np.sqrt(train["n_words"].to_numpy())[:, None])

    # Build stack benchmark (2,699 rows, inferred TF-IDF clusters within each fold — zero true prompt oracle!)
    stack_clusters = np.empty(len(train), dtype=np.int64)
    offset = 0
    for f in range(5):
        m = (train["fold"] == f).to_numpy()
        g = infer_prompt_groups(train.loc[m, "text"].fillna("").tolist(), cap=18, thr=0.15)
        stack_clusters[m] = g + offset
        offset += int(g.max()) + 1

    # On stack_oof, treat uncertain / non-kimi-leader rows as eligible for kimi4/x257 check
    _, st_margin = _margins_and_order(stack_lp)
    st_kimi_ungated = (stack_lp.argmax(1) != kimi_idx) & (st_margin < 2.5)

    stack_frame = pd.DataFrame(
        {
            "regime": "stack",
            "fold": train["fold"].to_numpy(),
            "prompt": train["prompt_id"].to_numpy(),
            "y": train["y"].to_numpy(),
        }
    )
    stack_bench = {
        "name": "stack_oof",
        "frame": stack_frame,
        "lp": stack_lp,
        "ctx": {
            "atlas_unscaled": atlas_unscaled_2699,
            "atlas_sqrtlen": atlas_sqrtlen_2699,
            "pb512": pb512_2699,
            "pb256": pb256_2699,
            "pb160": pb160_2699,
            "kimi4": kimi4_2699,
            "sf_x257": sf_x257_2699,
            "kimi_ungated": st_kimi_ungated,
            "cluster_keys": stack_clusters,
            "kimi_idx": kimi_idx,
            "cl5_nonqwen": cl5_nonqwen_2699,
            "cl5_all5": cl5_all5_2699,
            "meta_lr10": meta_lr10_2699,
            "n_words": train["n_words"].to_numpy(),
            "families": families,
        },
    }

    # Build e11b multi-regime benchmark (24,557 rows)
    row_idx = train.index.get_indexer(audit["id"])
    assert (row_idx >= 0).all()
    audit_lp = norm_lp(audit[["logp__" + l for l in labels]].to_numpy(np.float64))
    # Unique integer cluster key per (regime, draw, cluster_id)
    cl_codes = pd.Categorical(
        audit["regime"].astype(str) + "|" + audit["draw"].astype(str) + "|" + audit["cluster_id"].astype(str)
    ).codes.astype(np.int64)
    e11b_frame = pd.DataFrame(
        {
            "regime": audit["regime"].to_numpy(),
            "fold": audit["fold"].to_numpy().astype(int),
            "prompt": audit["prompt_id"].to_numpy(),
            "y": audit["true_model"].map(l2i).to_numpy().astype(int),
        }
    )
    e11b_bench = {
        "name": "e11b_audit",
        "frame": e11b_frame,
        "lp": audit_lp,
        "ctx": {
            "atlas_unscaled": atlas_unscaled_2699[row_idx],
            "atlas_sqrtlen": atlas_sqrtlen_2699[row_idx],
            "pb512": pb512_2699[row_idx],
            "pb256": pb256_2699[row_idx],
            "pb160": pb160_2699[row_idx],
            "kimi4": kimi4_2699[row_idx],
            "sf_x257": sf_x257_2699[row_idx],
            "kimi_ungated": ~audit["kimi_used"].to_numpy().astype(bool),
            "cluster_keys": cl_codes,
            "kimi_idx": kimi_idx,
            "cl5_nonqwen": cl5_nonqwen_2699[row_idx],
            "cl5_all5": cl5_all5_2699[row_idx],
            "meta_lr10": meta_lr10_2699[row_idx],
            "n_words": train["n_words"].to_numpy()[row_idx],
            "families": families,
        },
    }
    return labels, stack_bench, e11b_bench


def run_nested_cv(
    bench: dict[str, Any],
    transfer_bench: dict[str, Any],
    labels: list[str],
    top_k_per_module: int = 4,
) -> dict[str, Any]:
    """Run strict 5-fold prompt-grouped nested CV over all 16 ordered topologies."""
    frame = bench["frame"]
    lp = bench["lp"]
    y = frame["y"].to_numpy()
    base_pred = lp.argmax(axis=1)
    ctx = bench["ctx"]

    t_frame = transfer_bench["frame"]
    t_lp = transfer_bench["lp"]
    t_y = t_frame["y"].to_numpy()
    t_base_pred = t_lp.argmax(axis=1)
    t_ctx = transfer_bench["ctx"]

    all_topos = ["identity"]
    for r in (1, 2, 3):
        for p in permutations(("A", "B", "C"), r):
            all_topos.append("".join(p))

    oof_preds: dict[str, np.ndarray] = {k: np.empty(len(frame), dtype=int) for k in all_topos + ["overall_selection"]}
    tr_preds: dict[str, np.ndarray] = {k: np.empty(len(t_frame), dtype=int) for k in all_topos + ["overall_selection"]}
    outer_winners = []
    dev_trials_list = []

    for outer in range(5):
        dev_mask = (frame["fold"] != outer).to_numpy()
        te_mask = ~dev_mask
        dev_df = frame.loc[dev_mask].reset_index(drop=True)
        w_blocks = block_weights(dev_df, len(labels))
        ranked, configs = search_outer_fold(
            lp[dev_mask],
            y[dev_mask],
            base_pred[dev_mask],
            _subset_ctx(ctx, dev_mask),
            w_blocks,
            top_k_per_module=top_k_per_module,
        )
        ranked["outer"] = outer
        dev_trials_list.append(ranked)

        # Best overall config on dev
        top_row = ranked.iloc[0]
        best_cfg = configs[int(top_row["cfg_idx"])]
        outer_winners.append(
            {
                "outer": outer,
                "topology": top_row["topology"],
                "dev_robust_gain": float(top_row["robust_gain"]),
                "dev_mean_gain": float(top_row["mean_gain"]),
                "config": best_cfg,
            }
        )

        # Evaluate best-per-topology + overall_selection on held-out outer fold & transfer outer fold
        te_ctx = _subset_ctx(ctx, te_mask)
        t_te_mask = (t_frame["fold"] == outer).to_numpy()
        t_te_ctx = _subset_ctx(t_ctx, t_te_mask)

        best_by_topo = ranked.drop_duplicates("topology")
        for _, row in best_by_topo.iterrows():
            topo = row["topology"]
            cfg = configs[int(row["cfg_idx"])]
            oof_preds[topo][te_mask] = apply_pipeline(lp[te_mask], te_ctx, cfg).argmax(axis=1)
            tr_preds[topo][t_te_mask] = apply_pipeline(t_lp[t_te_mask], t_te_ctx, cfg).argmax(axis=1)

        oof_preds["overall_selection"][te_mask] = apply_pipeline(lp[te_mask], te_ctx, best_cfg).argmax(axis=1)
        tr_preds["overall_selection"][t_te_mask] = apply_pipeline(t_lp[t_te_mask], t_te_ctx, best_cfg).argmax(axis=1)

    def summarize_all(preds_map: dict[str, np.ndarray], f_df: pd.DataFrame, b_pred: np.ndarray, y_arr: np.ndarray) -> pd.DataFrame:
        rows = []
        base_ba = float(np.mean([balanced_accuracy_score(y_arr[p.index], b_pred[p.index]) for _, p in f_df.groupby("regime")]))
        for name, pred in preds_map.items():
            after_ba = float(np.mean([balanced_accuracy_score(y_arr[p.index], pred[p.index]) for _, p in f_df.groupby("regime")]))
            eval_df = pd.DataFrame(
                {
                    "regime": f_df["regime"].to_numpy(),
                    "prompt": f_df["prompt"].to_numpy(),
                    "truth": y_arr,
                    "before": b_pred,
                    "after": pred,
                    "fold": f_df["fold"].to_numpy(),
                }
            )
            ci = paired_interval(eval_df, labels) if name != "identity" else [0.0, 0.0]
            fx = int(((b_pred != y_arr) & (pred == y_arr)).sum())
            rg = int(((b_pred == y_arr) & (pred != y_arr)).sum())
            pos_f = sum(
                np.mean(
                    [
                        balanced_accuracy_score(g["truth"], g["after"]) - balanced_accuracy_score(g["truth"], g["before"])
                        for _, g in fp.groupby("regime")
                    ]
                )
                > 0
                for _, fp in eval_df.groupby("fold")
            )
            rows.append(
                {
                    "topology": name,
                    "baseline": base_ba,
                    "selected": after_ba,
                    "gain": after_ba - base_ba,
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "changes": int((pred != b_pred).sum()),
                    "fixes": fx,
                    "regressions": rg,
                    "positive_folds": pos_f,
                }
            )
        return pd.DataFrame(rows).sort_values("gain", ascending=False)

    primary_summary = summarize_all(oof_preds, frame, base_pred, y)
    transfer_summary = summarize_all(tr_preds, t_frame, t_base_pred, t_y)

    # Detailed class & length breakdown for the winning topology
    best_topo = primary_summary.iloc[0]["topology"]
    best_pred = oof_preds[best_topo]
    n_words = ctx["n_words"]
    by_class = {}
    for i, lbl in enumerate(labels):
        m = y == i
        b_rec = float(np.mean([ (base_pred[p.index] == i).mean() for _, p in frame[m].groupby("regime") ]))
        a_rec = float(np.mean([ (best_pred[p.index] == i).mean() for _, p in frame[m].groupby("regime") ]))
        by_class[lbl] = round(a_rec - b_rec, 5)

    by_len = {}
    for lo, hi in [(0, 60), (60, 80), (80, 120), (120, 160), (160, 300)]:
        m = (n_words >= lo) & (n_words < hi)
        by_len[f"[{lo},{hi})"] = round(float((best_pred[m] == y[m]).mean() - (base_pred[m] == y[m]).mean()), 5)

    return {
        "benchmark": bench["name"],
        "transfer": transfer_bench["name"],
        "configs_per_fold": len(dev_trials_list[0]),
        "total_evaluations": sum(len(d) for d in dev_trials_list),
        "outer_winners": outer_winners,
        "primary_summary": primary_summary,
        "transfer_summary": transfer_summary,
        "best_topology": best_topo,
        "best_topology_class_delta": by_class,
        "best_topology_len_delta": by_len,
        "dev_trials": pd.concat(dev_trials_list, ignore_index=True),
    }


def main() -> None:
    base = Path("/tmp/name-that-llm-public.WW8P8p")
    aman = Path("/tmp/ntl-oof-banks/amanatar")
    out_dir = Path("search_outputs/triad_search_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    labels, stack_bench, e11b_bench = build_benchmark_data(
        train_path=base / "validation/train.csv",
        audit_path=base / "audit/e11b_oof_rows.parquet",
        stack_path=base / "stack/stack_oof.npz",
        comp_path=base / "audit/e11b_component_oofs_2699.npz",
        amanatar_dir=aman,
        atlas_path=base / "atlas/oof_all.parquet",
    )

    print("=== RUNNING NESTED-CV TRIAD PERMUTATION SEARCH (PRIMARY: stack_oof -> TRANSFER: e11b) ===", flush=True)
    res_stack = run_nested_cv(stack_bench, e11b_bench, labels, top_k_per_module=4)
    print(f"Evaluated {res_stack['configs_per_fold']} configs/fold x 5 = {res_stack['total_evaluations']} runs\n")
    print("--- stack_oof (0.758 LB proxy) HELD-OUT 5-FOLD NESTED CV BY TOPOLOGY ---")
    print(res_stack["primary_summary"].to_string(index=False, float_format=lambda x: f"{x:+.5f}" if x < 0 else f"{x:.5f}"))
    print("\n--- TRANSFER TO e11b (0.771 LB multi-regime) ---")
    print(res_stack["transfer_summary"].head(8).to_string(index=False, float_format=lambda x: f"{x:+.5f}" if x < 0 else f"{x:.5f}"))

    print("\n=== RUNNING NESTED-CV TRIAD PERMUTATION SEARCH (PRIMARY: e11b -> TRANSFER: stack_oof) ===", flush=True)
    res_e11b = run_nested_cv(e11b_bench, stack_bench, labels, top_k_per_module=4)
    print(f"Evaluated {res_e11b['configs_per_fold']} configs/fold x 5 = {res_e11b['total_evaluations']} runs\n")
    print("--- e11b (0.771 LB multi-regime) HELD-OUT 5-FOLD NESTED CV BY TOPOLOGY ---")
    print(res_e11b["primary_summary"].to_string(index=False, float_format=lambda x: f"{x:+.5f}" if x < 0 else f"{x:.5f}"))
    print("\n--- TRANSFER TO stack_oof (0.758 LB proxy) ---")
    print(res_e11b["transfer_summary"].head(8).to_string(index=False, float_format=lambda x: f"{x:+.5f}" if x < 0 else f"{x:.5f}"))

    # Save structured artifacts
    res_stack["primary_summary"].to_csv(out_dir / "stack_primary_summary.csv", index=False)
    res_stack["transfer_summary"].to_csv(out_dir / "stack_to_e11b_transfer.csv", index=False)
    res_e11b["primary_summary"].to_csv(out_dir / "e11b_primary_summary.csv", index=False)
    res_e11b["transfer_summary"].to_csv(out_dir / "e11b_to_stack_transfer.csv", index=False)

    report = {
        "stack_primary": {
            "configs_per_fold": res_stack["configs_per_fold"],
            "total_evaluations": res_stack["total_evaluations"],
            "best_topology": res_stack["best_topology"],
            "outer_winners": res_stack["outer_winners"],
            "best_topology_class_delta": res_stack["best_topology_class_delta"],
            "best_topology_len_delta": res_stack["best_topology_len_delta"],
        },
        "e11b_primary": {
            "configs_per_fold": res_e11b["configs_per_fold"],
            "total_evaluations": res_e11b["total_evaluations"],
            "best_topology": res_e11b["best_topology"],
            "outer_winners": res_e11b["outer_winners"],
            "best_topology_class_delta": res_e11b["best_topology_class_delta"],
            "best_topology_len_delta": res_e11b["best_topology_len_delta"],
        },
    }
    (out_dir / "triad_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved full triad permutation search outputs to {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
