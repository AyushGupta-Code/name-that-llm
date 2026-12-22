"""Exhaustive CPU replay on public out-of-fold predictions, with a locked prompt holdout."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.atlas_policy import (
    apply_policy,
    combine,
    flash_options,
    flash_vote,
    grid,
    partners,
    refine,
)
from src.tier1.features import extract_stylometric_features
from src.tier1.postprocess import discover_families, fit_sibling_evidence
from src.validation import compute_balanced_accuracy

HOLDOUT = 4
REGIMES = ("neu", "shf", "neu4k", "shf4k")


def load_inputs(train_path, audit_path, stack_path):
    train = pd.read_csv(train_path, dtype={"id": str}).set_index("id", verify_integrity=True)
    labels = sorted(train.model.unique())
    audit = pd.read_parquet(audit_path)
    assert len(labels) == 18 and set(audit.regime) == set(REGIMES)
    assert not audit.duplicated(["regime", "draw", "id"]).any()
    assert (train.loc[audit.id].model.values == audit.true_model).all()
    assert (train.loc[audit.id].prompt_id.values == audit.prompt_id).all()
    folds = audit.groupby("prompt_id").fold
    assert folds.nunique().eq(1).all()
    train["fold"] = train.prompt_id.map(folds.first())
    assert train.fold.notna().all() and set(train.fold) == set(range(5))
    columns = ["logp__" + label for label in labels]
    assert (np.asarray(labels)[audit[columns].values.argmax(1)] == audit.pred_model).all()
    with np.load(stack_path, allow_pickle=False) as data:
        assert data["labels"].tolist() == labels
        assert np.array_equal(data["ids"], train.index)
        assert (np.asarray(labels)[data["y"]] == train.model).all()
        assert train.assign(split=data["folds"]).groupby("prompt_id").split.nunique().eq(1).all()
        transfer = pd.DataFrame(data["lp"].astype(float), columns=columns)
    transfer["id"] = train.index
    transfer["regime"] = "stack"
    transfer["draw"] = 0
    transfer["fold"] = train.fold.to_numpy()
    return train, labels, audit, transfer


def prepare(train, labels, flash_scores):
    text = train.text.fillna("").tolist()
    style = extract_stylometric_features(text)
    y = pd.Index(labels).get_indexer(train.model)
    evidence = np.empty((len(train), len(labels)))
    for fold in range(5):
        query = train.fold.to_numpy() == fold
        fit = ~query & (train.fold.to_numpy() != HOLDOUT)
        evidence[query] = fit_sibling_evidence(
            style[query], style[fit], y[fit], discover_families(labels), len(labels)
        )
    return evidence, flash_scores(text)


def inputs_for_batch(batch, train, labels, features, flash_neighbors):
    ids = train.index.get_indexer(batch.id)
    assert (ids >= 0).all()
    texts = train.text.iloc[ids].fillna("").tolist()
    lp = batch[["logp__" + label for label in labels]].to_numpy(dtype=float)
    assert np.isfinite(lp).all()
    current = lp.argmax(1)
    peers = partners(texts, lp, current, labels, flash_neighbors)
    return lp, current, features[0][ids], labels, peers, features[1][:, ids]


def vote_key(option):
    return tuple(option.get(k) for k in ("margin", "peer", "lexical", "disagreement"))


def replay(inputs, configs):
    """Reuse specialist votes and ordered transformations across the Cartesian product."""
    lp, current, evidence, labels, peers, views = inputs
    votes = {
        vote_key(option): flash_vote(lp, current, labels, peers[1], views, option)
        for option in flash_options()
    }
    general = {}
    predictions = np.empty((len(configs), len(current)), dtype=np.int8)
    for pos, cfg in enumerate(configs):
        key = tuple((step, cfg[step]) for step in cfg["order"])
        if key not in general:
            general[key] = refine(lp, current, evidence, labels, peers[0], cfg)
        flash = cfg["flash"]
        vote = votes[vote_key(flash)]
        predictions[pos] = combine(current, general[key], vote, peers[1], flash["priority"])
    return predictions


def tune(train, labels, audit, features, flash_neighbors, out_dir):
    configs = list(grid())
    assert len({json.dumps(c, sort_keys=True) for c in configs}) == len(configs)
    print(f"Testing {len(configs)} configurations", flush=True)
    rows = pd.DataFrame({"config": [json.dumps(c) for c in configs]})
    rows["changes"] = 0
    folds = []
    dev = audit[audit.fold != HOLDOUT]
    for (regime, fold), part in dev.groupby(["regime", "fold"]):
        # Score macro recall within a regime and fold, then weight each block equally.
        counts = part.true_model.value_counts()
        assert len(counts) == len(labels)
        scores = np.zeros(len(configs))
        for _, batch in part.groupby("draw"):
            inputs = inputs_for_batch(batch, train, labels, features, flash_neighbors)
            pred = replay(inputs, configs)
            y = pd.Index(labels).get_indexer(batch.true_model)
            weights = 1 / (len(labels) * counts.loc[batch.true_model].to_numpy())
            scores += (pred == y) @ weights
            rows["changes"] += (pred != inputs[1]).sum(axis=1)
        column = f"{regime}_fold{fold}"
        rows[column] = scores
        folds.append(column)
        print(column, "baseline", round(scores[0], 5), "best", round(scores.max(), 5), flush=True)
    assert len(folds) == 16 and rows.changes.iloc[0] == 0
    delta = rows[folds] - rows[folds].iloc[0]
    rows["balanced_accuracy"] = rows[folds].mean(axis=1)
    rows["gain"] = delta.mean(axis=1)
    rows["stability_score"] = rows.gain - 0.25 * delta.std(axis=1)
    for regime in REGIMES:
        rows[regime] = rows[[f"{regime}_fold{fold}" for fold in range(4)]].mean(axis=1)
    rows["steps"] = [len(c["order"]) + int(c["flash"]["priority"] != "off") for c in configs]
    rows = rows.sort_values(
        ["stability_score", "steps", "changes"], ascending=[False, True, True], kind="stable"
    )
    rows.to_csv(out_dir / "trials.csv", index=False)
    return configs[rows.index[0]], rows


def check_selected(train, labels, frame, features, flash_neighbors, config):
    """Compare only the preselected policy to identity on held-out prompts."""
    results = []
    for _, batch in frame[frame.fold == HOLDOUT].groupby(["regime", "draw"]):
        inputs = inputs_for_batch(batch, train, labels, features, flash_neighbors)
        pred = apply_policy(*inputs, config)
        truth = train.loc[batch.id]
        results.append(
            pd.DataFrame(
                {
                    "regime": batch.regime.to_numpy(),
                    "prompt": truth.prompt_id.to_numpy(),
                    "truth": pd.Index(labels).get_indexer(truth.model),
                    "before": inputs[1],
                    "after": pred,
                }
            )
        )
    return pd.concat(results, ignore_index=True)


def summarize(frame, labels):
    before = frame.truth == frame.before
    after = frame.truth == frame.after
    return {
        "rows": len(frame),
        "prompts": frame.prompt.nunique(),
        "baseline": compute_balanced_accuracy(frame.truth, frame.before),
        "selected": compute_balanced_accuracy(frame.truth, frame.after),
        "changes": int((frame.before != frame.after).sum()),
        "fixes": int((~before & after).sum()),
        "regressions": int((before & ~after).sum()),
        "recall_delta": {
            labels[i]: float(after[group.index].mean() - before[group.index].mean())
            for i, group in frame.groupby("truth")
        },
    }


def paired_interval(frame, labels):
    # Resample entire prompts, keeping all repeated draws and regimes together.
    regimes = pd.Categorical(frame.regime)
    prompts = pd.Categorical(frame.prompt)
    shape = (len(prompts.categories), len(regimes.categories), len(labels))
    counts = np.zeros(shape)
    difference = np.zeros(shape)
    indices = (prompts.codes, regimes.codes, frame.truth.to_numpy())
    np.add.at(counts, indices, 1)
    np.add.at(
        difference,
        indices,
        (frame.after == frame.truth).astype(int) - (frame.before == frame.truth).astype(int),
    )
    rng = np.random.default_rng(42)
    weights = rng.multinomial(shape[0], np.full(shape[0], 1 / shape[0]), size=5000)
    total = weights @ counts.reshape(shape[0], -1)
    change = weights @ difference.reshape(shape[0], -1)
    covered = (total > 0).all(axis=1)
    gain = (change[covered] / total[covered]).mean(axis=1)
    return np.quantile(gain, [0.025, 0.975]).tolist()


def run_search(train_path, audit_path, stack_path, flash_scores, flash_neighbors, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    train, labels, audit, transfer = load_inputs(train_path, audit_path, stack_path)
    with threadpool_limits(limits=1):
        features = prepare(train, labels, flash_scores)
        selected, trials = tune(train, labels, audit, features, flash_neighbors, out_dir)
        holdout = check_selected(train, labels, audit, features, flash_neighbors, selected)
        secondary = check_selected(train, labels, transfer, features, flash_neighbors, selected)
    report = {
        "trials": len(trials),
        "chosen": selected,
        "development_prompts": train.loc[train.fold != HOLDOUT, "prompt_id"].nunique(),
        "development_baseline": float(trials.loc[0, "balanced_accuracy"]),
        "development_selected": float(trials.iloc[0].balanced_accuracy),
        "by_regime": {r: summarize(part, labels) for r, part in holdout.groupby("regime")},
        "holdout_delta_ci95": paired_interval(holdout, labels),
        "transfer": summarize(secondary, labels),
    }
    for name in ("baseline", "selected"):
        report["holdout_" + name] = float(np.mean([r[name] for r in report["by_regime"].values()]))
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report
