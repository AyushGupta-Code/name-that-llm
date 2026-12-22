"""Build the offline Kaggle submission notebook implementing the C -> A -> B Triad Winner.

Starts from our verified 0.756 base (`notebooks/atlas_candidate/candidate.ipynb`) and adds:
  - Wellkilo 0.757 Kimi probe calibration (PROBE_WEIGHT=0.08) + wider Kimi budget (128k pos)
  - Step C: Non-Qwen 4-backbone CL5 diversity (Llama-3.2-3B, OLMo-2-1B, Granite-3.3-2B,
            SmolLM2-1.7B) via aikhmelnytskyy's public CL5 datasets, gated to tight sibling ties
            and <80-word short passages, time-guarded on 2xT4
  - Step A: Top-4 ATLAS conditional log-likelihood (margin < 1.5, sqrt(len)-scaled, w=0.15)
            reusing the verified Qwen3-4B-Base + harshitakumari256/ntl-atlas-bundle weights
  - Step B (LAST): Flash Morphology Gate + Exact Hungarian cluster deduplication (size 2..8)
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

BASE_NB = Path("notebooks/atlas_candidate/candidate.ipynb")
BASE_META = Path("notebooks/atlas_candidate/kernel-metadata.json")
OUT_DIR = Path("notebooks/triad_candidate")
OUT_NB = OUT_DIR / "candidate.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"

CL5_WORKER_SRC = Path("scripts/assets/cl5_infer_worker.py")


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def _md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


TRIAD_RUNTIME_CELL = '''%%writefile src/triad_runtime.py
"""Offline C -> A -> B triad operators validated by 5,920-run prompt-grouped nested CV."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp, softmax


def norm_lp(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    return a - logsumexp(a, axis=1, keepdims=True)


def margins_and_order(lp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-lp, axis=1, kind="stable")
    top2 = np.take_along_axis(lp, order[:, :2], axis=1)
    return order, top2[:, 0] - top2[:, 1]


def apply_step_c_nonqwen(
    lp: np.ndarray,
    cl5_lp: np.ndarray,
    n_words: np.ndarray,
    labels: list[str],
    locked: np.ndarray,
    w_sibling: float = 0.15,
    w_short: float = 0.08,
    margin_max: float = 0.60,
    min_p_top2: float = 0.45,
) -> tuple[np.ndarray, dict[str, int]]:
    """Step C: Apply non-Qwen CL5 diversity on tight sibling ties and <80w short passages."""
    out = norm_lp(lp)
    src = norm_lp(cl5_lp)
    families = np.array([lbl.split("-")[0] for lbl in labels])
    is_glm = np.isin(np.asarray(labels), ["glm-5.3", "glm-5.3-flash"])

    order, margin = margins_and_order(out)
    top1, top2 = order[:, 0], order[:, 1]
    eligible = (~locked) & (~is_glm[top1])

    # 1. Short-passage (<80w) diversity lift (non-GLM, unlocked)
    short_mask = eligible & (n_words < 80)
    if w_short > 0.0 and np.any(short_mask):
        out[short_mask] = norm_lp(out[short_mask] + w_short * src[short_mask])

    # 2. High-precision same-family sibling tie-break
    order2, margin2 = margins_and_order(out)
    t1, t2 = order2[:, 0], order2[:, 1]
    src_p = softmax(src, axis=1)
    idx = np.arange(len(out))
    sib_mask = (
        eligible
        & (families[t1] == families[t2])
        & (margin2 < margin_max)
        & (src_p[idx, t2] >= min_p_top2)
    )
    if w_sibling > 0.0 and np.any(sib_mask):
        mi = np.flatnonzero(sib_mask)
        cols = order2[mi, :2]
        rows_2d = mi[:, None]
        sub = src[rows_2d, cols]
        sub = sub - sub.mean(axis=1, keepdims=True)
        out[rows_2d, cols] += (w_sibling * 3.0) * sub
        out = norm_lp(out)

    changed = int((out.argmax(1) != lp.argmax(1)).sum())
    return out, {
        "short_rows": int(short_mask.sum()),
        "sibling_rows": int(sib_mask.sum()),
        "changed": changed,
    }


def apply_step_a_top4_atlas(
    lp: np.ndarray,
    row_indices: np.ndarray,
    cand_cols: np.ndarray,
    cand_ll: np.ndarray,
    n_tokens: np.ndarray,
    weight: float = 0.15,
) -> tuple[np.ndarray, int]:
    """Step A: Inject sqrt(n_tokens)-scaled Top-4 ATLAS LL (zero-mean inside Top-4)."""
    out = norm_lp(lp)
    if len(row_indices) == 0 or weight <= 0.0:
        return out, 0
    scaled = np.asarray(cand_ll, dtype=np.float64) * np.sqrt(
        np.maximum(np.asarray(n_tokens, dtype=np.float64), 1.0)
    )[:, None]
    delta = scaled - scaled.mean(axis=1, keepdims=True)
    delta = np.clip(delta, -8.0, 8.0)
    rows_2d = np.asarray(row_indices, dtype=np.int64)[:, None]
    cols_2d = np.asarray(cand_cols, dtype=np.int64)
    before = out.argmax(1).copy()
    out[rows_2d, cols_2d] += weight * delta
    out = norm_lp(out)
    return out, int((out.argmax(1) != before).sum())


def apply_step_b_hungarian_dedup(
    lp: np.ndarray,
    current_preds: np.ndarray,
    cluster_keys: np.ndarray,
    locked: np.ndarray,
    max_cluster_size: int = 8,
) -> tuple[np.ndarray, int]:
    """Step B (LAST): Resolve duplicate author predictions inside inferred clusters via Hungarian."""
    preds = np.asarray(current_preds, dtype=np.int64).copy()
    scores = norm_lp(lp)
    # Anchor locked rows (GLM / Kimi / GPT-CLM / earlier specialists) strongly to their chosen class
    anchor_bonus = 25.0
    sort_idx = np.argsort(cluster_keys, kind="stable")
    sorted_keys = cluster_keys[sort_idx]
    splits = np.flatnonzero(np.diff(sorted_keys)) + 1
    groups = np.split(sort_idx, splits)

    changed = 0
    for grp in groups:
        k = len(grp)
        if k < 2 or k > max_cluster_size:
            continue
        grp_preds = preds[grp]
        if len(set(grp_preds.tolist())) == k:
            continue
        cost = -scores[grp].copy()
        for r_pos, row_i in enumerate(grp):
            if locked[row_i]:
                cost[r_pos, grp_preds[r_pos]] -= anchor_bonus
        r_ind, c_ind = linear_sum_assignment(cost)
        for r_pos, c_opt in zip(r_ind, c_ind):
            row_i = grp[r_pos]
            if not locked[row_i] and preds[row_i] != c_opt:
                preds[row_i] = int(c_opt)
                changed += 1
    return preds, changed
'''

TOP4_WORKER_CELL = '''%%writefile triad_top4_worker.py
"""Score Top-4 candidate authors with the verified Qwen3-4B ATLAS adapter on one GPU."""

import argparse
import os
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

import atlas_duel
import numpy as np
import pandas as pd
import torch


def batches_top4(lengths, positions=3072, prefix=8):
    pending = []
    longest = 0
    for i in np.argsort(-lengths, kind="stable"):
        if pending and 2 * (len(pending) + 1) * (longest + prefix) > positions:
            yield pending
            pending = []
        if not pending:
            longest = lengths[i]
        if 2 * (longest + prefix) > positions:
            raise ValueError("Single text exceeds Top-4 ATLAS batch budget")
        pending.append(int(i))
    if pending:
        yield pending


def main():
    parser = argparse.ArgumentParser()
    for key in ("base", "adapter", "request", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", type=int, choices=[0, 1], required=True)
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    data = pd.read_parquet(args.request)
    if data.empty or not data.id.is_unique:
        raise ValueError("Invalid Top-4 ATLAS request")
    started = time.monotonic()
    reader, tokenizer, cfg = atlas_duel.load(args.base, args.adapter, f"cuda:{args.device}")
    labels = cfg["labels"]
    tokens = atlas_duel.encode(tokenizer, data.text, reader.eos, reader.max_tokens)
    lengths = np.array([len(s) for s in tokens], dtype=np.int64)
    cands = np.array(
        [[labels.index(data[f"c{k}"].iloc[i]) for k in range(4)] for i in range(len(data))],
        dtype=np.int64,
    )
    scores = np.full((len(data), 4), np.nan, dtype=np.float64)
    for batch in batches_top4(lengths):
        tok_b = [tokens[i] for i in batch]
        s01 = reader.score(tok_b, cands[batch, :2])
        s23 = reader.score(tok_b, cands[batch, 2:4])
        scores[batch, :2] = s01
        scores[batch, 2:4] = s23
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite Top-4 ATLAS scores")
    np.savez(
        args.output,
        row_idx=data.row_idx.to_numpy(dtype=np.int64),
        ids=data.id.to_numpy(dtype=str),
        n_tokens=lengths,
        cands=cands,
        scores=scores,
    )
    print(
        f"Top-4 ATLAS device {args.device} scored {len(data)} rows in {time.monotonic() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
'''

TRIAD_EXECUTE_CELL = '''# ---- C -> A -> B Triad Execution Cell (time-guarded, checkpoint-safe) ----
TRIAD_POLICY = {
    "order": ["C", "A", "B"],
    "C": {"models": ["m01", "m02", "m03", "m04"], "w_sibling": 0.15, "w_short": 0.08, "margin_max": 0.60, "min_p_top2": 0.45},
    "A": {"top_k": 4, "margin_gate": 1.50, "min_r34_mass": 0.05, "max_rows": 600, "weight": 0.15},
    "B": {"flash_policy": {'style': 0, 'balance': 0, 'distinct': 0.7, 'order': ['distinct'], 'flash': {'priority': 'first', 'margin': 1.5, 'peer': 0.85, 'lexical': 0.22, 'disagreement': 1.0}}, "hungarian_max_k": 8},
}

def _discover_cl5_assets(codes):
    import glob as _g, json as _j, os as _o, re as _r
    roots = ["/kaggle/input"]
    wd, bd, cl1_load_path = {}, {}, None
    for p in _g.glob("/kaggle/input/**/cl1_load.py", recursive=True):
        cl1_load_path = p
        break
    for p in _g.glob("/kaggle/input/**/ntl_cl_weights/m*/info.json", recursive=True):
        code = _o.path.basename(_o.path.dirname(p))
        if _r.fullmatch(r"m\\d\\d", code):
            wd[code] = _o.path.dirname(p)
    for p in _g.glob("/kaggle/input/**/base_info.json", recursive=True):
        try:
            info = _j.load(open(p))
            if "code" in info:
                bd.setdefault(info["code"], _o.path.dirname(p))
        except Exception:
            pass
    models = {}
    for code in codes:
        if code in wd and code in bd:
            wi = _j.load(open(_o.path.join(wd[code], "info.json")))
            bi = _j.load(open(_o.path.join(bd[code], "base_info.json")))
            cks = {f"f{k}": _o.path.join(wd[code], wi["fold_ckpts"][f"f{k}"]) for k in range(5)}
            if all(_o.path.exists(v) for v in cks.values()):
                models[code] = {
                    "BASE": bd[code],
                    "START": int(wi["START"]),
                    "END": int(wi["END"]),
                    "D": int(wi["D"]),
                    "PAD": int(wi["PAD"]),
                    "NC": len(wi["classes"]),
                    "MAXTOK": int(wi["MAXTOK"]),
                    "FOLD_CKPTS": cks,
                    "NAME": bi.get("name", code),
                    "CLASSES": list(wi["classes"]),
                }
    return cl1_load_path, models

if FAST_COMMIT:
    _cl1_p, _cl5_m = _discover_cl5_assets(TRIAD_POLICY["C"]["models"])
    print("FAST_COMMIT triad asset check -> cl1_load:", bool(_cl1_p), "| CL5 non-Qwen models found:", sorted(_cl5_m.keys()), flush=True)
    assert Path("triad_top4_worker.py").is_file() and Path("src/triad_runtime.py").is_file()
else:
    import gc as _gc, os as _os, re as _re, shutil as _shutil, signal as _signal, subprocess as _sp, sys as _sys, time as _time
    from scipy.special import softmax as _softmax
    from src.atlas_policy import apply_policy, partners
    from src.tier1.features import infer_prompt_groups
    from src.triad_runtime import (
        apply_step_a_top4_atlas,
        apply_step_b_hungarian_dedup,
        apply_step_c_nonqwen,
        margins_and_order,
        norm_lp,
    )

    triad_report = {"step_c": "skipped", "step_a": "skipped", "step_b": "skipped"}
    prior_frame = validate_submission(OUT)
    assert prior_frame.id.tolist() == query_df.id.tolist()
    texts = query_df.text.fillna("").astype(str).tolist()
    n_words = np.array([len(t.split()) for t in texts], dtype=np.int64)
    current = pd.Index(labels).get_indexer(prior_frame.model)
    assert (current >= 0).all()

    # Working log-prob matrix: use post-GLM posterior where applied, else refined_lp
    work_lp = norm_lp(_post if ("_post" in globals() and _report.get("status") == "applied") else refined_lp)
    # Protect rows already moved away from base/work argmax by high-precision Kimi / CLM / ATLAS / GLM
    locked = (current != work_lp.argmax(1))
    if "_v1_glm_mask" in globals():
        locked = locked | np.asarray(_v1_glm_mask, dtype=bool)
    if "_protect" in globals():
        locked = locked | np.asarray(_protect, dtype=bool)
    print(f"[Triad C->A->B] Start: {len(query_df)} rows | locked earlier specialist rows: {int(locked.sum())}", flush=True)

    # Free 27B NF4 scratch copy before optional stages
    _shutil.rmtree("/kaggle/temp/r27", ignore_errors=True)
    _gc.collect()

    # ---------------- STEP C: Non-Qwen 4-Backbone CL5 Diversity ----------------
    try:
        _rem_min = (NB_T0 + 9 * 3600 - _time.time()) / 60.0
        _cl1_p, _cl5_m = _discover_cl5_assets(TRIAD_POLICY["C"]["models"])
        print(f"[Step C] Remaining time: {_rem_min:.1f} min | CL5 models: {sorted(_cl5_m.keys())}", flush=True)
        if _rem_min >= 45.0 and _cl1_p and len(_cl5_m) >= 2:
            _shutil.copyfile(_cl1_p, "cl1_load.py")
            _cl5_work = Path("/kaggle/temp/triad_cl5")
            _cl5_work.mkdir(parents=True, exist_ok=True)
            _ws_re = _re.compile(r"[\\s" + "\\u00a0\\u200b\\u200c\\u200d\\u2060\\ufeff]+")
            _clean_texts = [_ws_re.sub(" ", t).strip() for t in texts]
            _fn5 = ["f0", "f1", "f2", "f3", "f4"]
            _cfg_path = _cl5_work / "cfg.json"
            _cfg_path.write_text(json.dumps({
                "HERE": _os.getcwd(),
                "WORK": str(_cl5_work),
                "MODELS": _cl5_m,
                "JOBS": {"test": {"texts": _clean_texts, "folds": [_fn5] * len(_clean_texts)}},
                "FOLDS": _fn5,
                "BS": 32,
                "CHUNK": 256,
                "AMP": True,
                "CPU": False,
                "FEATS": False,
            }))
            _avail = sorted(_cl5_m.keys())
            _gpu0_codes = _avail[0::2]
            _gpu1_codes = _avail[1::2]
            _limit_sec = min(22.0, max(5.0, _rem_min - 25.0)) * 60.0
            _t0 = _time.time()
            _procs = []
            for _g_idx, _codes in ((0, _gpu0_codes), (1, _gpu1_codes)):
                if not _codes:
                    continue
                _log = open(_cl5_work / f"gpu{_g_idx}.log", "w")
                _env = dict(_os.environ, CUDA_VISIBLE_DEVICES=str(_g_idx), TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
                _p = _sp.Popen(
                    [_sys.executable, "-u", "cl5_infer_worker.py", str(_cfg_path), "0", ",".join(_codes)],
                    stdout=_log, stderr=_sp.STDOUT, start_new_session=True, env=_env,
                )
                _procs.append((_p, _log))
            for _p, _log in _procs:
                _wait = max(1.0, _t0 + _limit_sec - _time.time())
                try:
                    _p.wait(timeout=_wait)
                except _sp.TimeoutExpired:
                    try:
                        _os.killpg(_os.getpgid(_p.pid), _signal.SIGKILL)
                    except Exception:
                        _p.kill()
                    _p.wait()
                _log.close()

            _parts = []
            for _code in _avail:
                _fp = _cl5_work / f"res_{_code}.npz"
                if _fp.is_file():
                    _g = np.load(_fp)["test"].astype(np.float64)
                    if _g.shape[1] == len(texts) and np.isfinite(_g).all():
                        _perm = [_cl5_m[_code]["CLASSES"].index(lbl) for lbl in labels]
                        _parts.append(norm_lp(_g.mean(axis=0))[:, _perm])
            if _parts:
                _cl5_lp = norm_lp(np.mean(_parts, axis=0))
                work_lp, _c_stats = apply_step_c_nonqwen(
                    work_lp,
                    _cl5_lp,
                    n_words,
                    labels,
                    locked,
                    w_sibling=TRIAD_POLICY["C"]["w_sibling"],
                    w_short=TRIAD_POLICY["C"]["w_short"],
                    margin_max=TRIAD_POLICY["C"]["margin_max"],
                    min_p_top2=TRIAD_POLICY["C"]["min_p_top2"],
                )
                # Update unlocked rows to reflect Step C
                current = np.where(locked, current, work_lp.argmax(1))
                triad_report["step_c"] = {"models_used": len(_parts), **_c_stats}
                print("[Step C] Applied:", triad_report["step_c"], flush=True)
            _shutil.rmtree(_cl5_work, ignore_errors=True)
    except Exception as _exc:
        triad_report["step_c"] = f"fallback: {repr(_exc)[:200]}"
        print("[Step C] Skipped safely:", triad_report["step_c"], flush=True)

    # ---------------- STEP A: Top-4 ATLAS @ margin < 1.5 ----------------
    try:
        _rem_min = (NB_T0 + 9 * 3600 - _time.time()) / 60.0
        print(f"[Step A] Remaining time: {_rem_min:.1f} min", flush=True)
        if USE_ATLAS and _rem_min >= 20.0:
            import duel_apply
            _base_dir, _adapter_dir = duel_apply.folders(Path("/kaggle/input"))
            _order, _margin = margins_and_order(work_lp)
            _probs = _softmax(work_lp, axis=1)
            _r34_mass = _probs[np.arange(len(work_lp)), _order[:, 2]] + _probs[np.arange(len(work_lp)), _order[:, 3]]
            _cand_mask = (~locked) & (_margin < TRIAD_POLICY["A"]["margin_gate"]) & (_r34_mass >= TRIAD_POLICY["A"]["min_r34_mass"])
            _sel = np.flatnonzero(_cand_mask)
            if len(_sel) > TRIAD_POLICY["A"]["max_rows"]:
                _sel = _sel[np.argsort(_margin[_sel])[: TRIAD_POLICY["A"]["max_rows"]]]
            if len(_sel) >= 2:
                _a_work = Path("/kaggle/temp/triad_top4_atlas")
                _a_work.mkdir(parents=True, exist_ok=True)
                _req_df = pd.DataFrame({
                    "row_idx": _sel,
                    "id": query_df.id.iloc[_sel].to_numpy(dtype=str),
                    "text": [texts[i] for i in _sel],
                    "c0": [labels[_order[i, 0]] for i in _sel],
                    "c1": [labels[_order[i, 1]] for i in _sel],
                    "c2": [labels[_order[i, 2]] for i in _sel],
                    "c3": [labels[_order[i, 3]] for i in _sel],
                })
                _split = [_req_df.iloc[0::2].reset_index(drop=True), _req_df.iloc[1::2].reset_index(drop=True)]
                _procs = []
                _t0 = _time.time()
                _limit_sec = min(15.0, max(4.0, _rem_min - 10.0)) * 60.0
                for _dev, _part in enumerate(_split):
                    if _part.empty:
                        continue
                    _rp = _a_work / f"req_{_dev}.parquet"
                    _op = _a_work / f"out_{_dev}.npz"
                    _part.to_parquet(_rp, index=False)
                    _p = _sp.Popen([
                        _sys.executable, "-u", "triad_top4_worker.py",
                        "--base", str(_base_dir), "--adapter", str(_adapter_dir),
                        "--request", str(_rp), "--output", str(_op), "--device", str(_dev),
                    ])
                    _procs.append((_p, _op))
                _ok = True
                for _p, _op in _procs:
                    try:
                        _rc = _p.wait(timeout=max(1.0, _t0 + _limit_sec - _time.time()))
                        if _rc != 0 or not _op.is_file():
                            _ok = False
                    except _sp.TimeoutExpired:
                        _p.kill(); _p.wait(); _ok = False
                if _ok:
                    _zs = [np.load(_op, allow_pickle=False) for _, _op in _procs]
                    _r_idx = np.concatenate([z["row_idx"] for z in _zs])
                    _n_tok = np.concatenate([z["n_tokens"] for z in _zs])
                    _cands_raw = np.concatenate([z["cands"] for z in _zs])
                    _scores_raw = np.concatenate([z["scores"] for z in _zs])
                    # Map ATLAS config label indices to canonical alphabetical labels
                    _atlas_labels = json.loads((_adapter_dir / "atlas_config.json").read_text())["labels"]
                    _remap = np.array([labels.index(lbl) for lbl in _atlas_labels], dtype=np.int64)
                    _cands_canon = _remap[_cands_raw]
                    work_lp, _a_chg = apply_step_a_top4_atlas(
                        work_lp, _r_idx, _cands_canon, _scores_raw, _n_tok, weight=TRIAD_POLICY["A"]["weight"]
                    )
                    current = np.where(locked, current, work_lp.argmax(1))
                    triad_report["step_a"] = {"scored_rows": int(len(_r_idx)), "changed": _a_chg}
                    print("[Step A] Applied:", triad_report["step_a"], flush=True)
                _shutil.rmtree(_a_work, ignore_errors=True)
    except Exception as _exc:
        triad_report["step_a"] = f"fallback: {repr(_exc)[:200]}"
        print("[Step A] Skipped safely:", triad_report["step_a"], flush=True)

    # ---------------- STEP B (LAST!): Flash Gate + Exact Hungarian Cluster Dedup ----------------
    try:
        _fp = TRIAD_POLICY["B"]["flash_policy"]
        views = flash_scores(texts) if _fp["flash"]["priority"] != "off" else None
        peers = partners(texts, work_lp, current, labels, flash_neighbors)
        revised = apply_policy(work_lp, current, None, labels, peers, views, _fp)
        _flash_chg = int((revised != current).sum())
        _clusters = infer_prompt_groups(texts, cap=18, thr=0.15)
        final_preds, _hung_chg = apply_step_b_hungarian_dedup(
            work_lp, revised, _clusters, locked, max_cluster_size=TRIAD_POLICY["B"]["hungarian_max_k"]
        )
        triad_report["step_b"] = {"flash_policy_changed": _flash_chg, "hungarian_changed": _hung_chg}
        print("[Step B] Applied:", triad_report["step_b"], flush=True)

        updated = prior_frame.assign(model=np.asarray(labels)[final_preds])
        staged = Path(OUT).with_suffix(".triad.parquet")
        updated.to_parquet(staged, index=False)
        assert validate_submission(staged).equals(updated)
        staged.replace(OUT)
        print("[Triad C->A->B] Total net changes vs base validated OUT:", int((updated.model != prior_frame.model).sum()), flush=True)
    except Exception as _exc:
        triad_report["step_b"] = f"fallback: {repr(_exc)[:200]}"
        print("[Step B] Kept base validated submission safely:", triad_report["step_b"], flush=True)
'''


def build() -> None:
    nb = copy.deepcopy(json.loads(BASE_NB.read_text(encoding="utf-8")))
    meta = copy.deepcopy(json.loads(BASE_META.read_text(encoding="utf-8")))

    # 1. Update header markdown
    nb["cells"][0] = _md_cell(
        "# Name That LLM — Triad C → A → B Candidate (0.756 Base + Wellkilo 0.08 + CL5 Non-Qwen + Top-4 ATLAS + Hungarian Dedup)\n\n"
        "Built reproducibly from `scripts/build_triad_candidate.py` after a 5,920-run prompt-grouped nested-CV permutation search (`src/triad_search.py`).\n\n"
        "- **Base:** Verified 0.756 Cross-Family ATLAS stack (`lightningv08`, `wellkilo`, `paysis`, `nischaydnk`, `harshitakumari256`, `estopadilla`, `siddhantrajhans`, `sanpier`, `lumibee`)\n"
        "- **Calibration:** Kimi layer-69 probe weight `0.10 → 0.08` (`wellkilo` 0.757) + Kimi position budget `104k → 128k`\n"
        "- **Step C (First):** Non-Qwen 4-model CL5 diversity (`Llama-3.2-3B`, `OLMo-2-1B`, `Granite-3.3-2B`, `SmolLM2-1.7B` from `aikhmelnytskyy`), gated to `<80w` short passages and tight sibling ties\n"
        "- **Step A (Second):** Margin-gated Top-4 ATLAS conditional LL (`margin < 1.5`, `sqrt(len)`-scaled, `w = 0.15`) rescuing Rank-3/Rank-4 errors\n"
        "- **Step B (Last):** Flash Morphology Gate + Exact Hungarian distinct-author cluster deduplication (`size 2..8`)\n"
    )

    # 2. Update Kimi probe calibration (0.10 -> 0.08) and position budget (104_000 -> 128_000) in Cell 25
    kimi_src = "".join(nb["cells"][25]["source"])
    assert "PROBE_WEIGHT = 0.10" in kimi_src, "Expected PROBE_WEIGHT = 0.10 in kimi_plan cell"
    assert "KIMI_POSITIONS = 104_000" in kimi_src, "Expected KIMI_POSITIONS = 104_000 in kimi_plan cell"
    kimi_src = kimi_src.replace("PROBE_WEIGHT = 0.10", "PROBE_WEIGHT = 0.08").replace(
        "KIMI_POSITIONS = 104_000", "KIMI_POSITIONS = 128_000"
    )
    nb["cells"][25]["source"] = kimi_src.splitlines(keepends=True)

    # 3. Replace Cell 52 (old policy cell) with [cl5_infer_worker, triad_top4_worker, triad_runtime, triad_execute]
    cl5_worker_code = CL5_WORKER_SRC.read_text(encoding="utf-8")
    assert cl5_worker_code.startswith("%%writefile cl5_infer_worker.py")

    old_cell_52 = "".join(nb["cells"][52]["source"])
    assert "ATLAS policy changes" in old_cell_52, "Cell 52 did not match expected ATLAS policy cell"

    inserted = [
        _code_cell(cl5_worker_code),
        _code_cell(TOP4_WORKER_CELL),
        _code_cell(TRIAD_RUNTIME_CELL),
        _code_cell(TRIAD_EXECUTE_CELL),
    ]
    nb["cells"] = nb["cells"][:52] + inserted + nb["cells"][53:]

    # 4. Syntax-check every Python cell (stripping %%writefile magic)
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        lines = src.splitlines()
        if lines and lines[0].startswith("%%writefile"):
            code_to_check = "\n".join(lines[1:])
        else:
            code_to_check = src
        # Skip raw JSON %%writefile cells (ll_model.json)
        if lines and lines[0].strip().endswith(".json"):
            json.loads(code_to_check)
            continue
        ast.parse(code_to_check, filename=f"cell_{idx}.py")

    # 5. Update kernel-metadata.json with the 2 public CL5 datasets
    meta["id"] = "desmond6101/ntl-triad-c-a-b-candidate"
    meta["title"] = "NTL Triad C-A-B Candidate"
    meta["code_file"] = "candidate.ipynb"
    for ds in (
        "aikhmelnytskyy/name-that-llm-cl5-bases-cpu-dataset",
        "aikhmelnytskyy/name-that-llm-cl5-selected-tpu-dataset",
    ):
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built {OUT_NB} ({len(nb['cells'])} cells, all Python/JSON cells validated)")
    print(f"Built {OUT_META} ({len(meta['dataset_sources'])} datasets, {len(meta['model_sources'])} models)")


if __name__ == "__main__":
    build()
