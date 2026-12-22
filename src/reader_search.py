"""Compare public reader and likelihood signals on unseen prompt groups."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from src.atlas_search import load_inputs, paired_interval, summarize

FLASH = ["gemini-3.7-flash", "gemini-3.8-flash"]


def matched_expert(collection, generations, reference, query):
    """Train a pairwise Flash ranker on distinct external prompt pairs."""
    primary = pd.read_csv(generations)
    primary = primary[primary.clean_pair].rename(columns={"prompt_id": "pair_id"})
    panels = []
    for source in (primary, pd.read_csv(collection).dropna(subset=["pair_id"])):
        panels.append(source.pivot(index="pair_id", columns="model", values="text")[FLASH])
    pairs = pd.concat(panels, ignore_index=True).dropna()
    normalized = pairs.apply(
        lambda column: column.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    )
    official = reference.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    keep = ~normalized.isin(set(official)).any(axis=1)
    for name in FLASH:
        keep &= ~normalized[name].duplicated()
    pairs = pairs[keep]
    print("External Flash training pairs", len(pairs), flush=True)
    output = {}
    for mode, ngrams in (("char", (3, 5)), ("word", (1, 3))):
        vectorizer = TfidfVectorizer(
            analyzer=mode,
            ngram_range=ngrams,
            sublinear_tf=True,
            min_df=4,
            max_features=85000,
            lowercase=False,
            dtype=np.float32,
        )
        n = len(pairs)
        matrix = vectorizer.fit_transform(pd.concat([pairs[label] for label in FLASH]))
        # Randomize the orientation so a zero-intercept classifier sees both classes.
        signs = np.random.default_rng(783).choice([-1, 1], size=n)
        contrasts = (matrix[n:] - matrix[:n]).multiply(signs[:, None]).tocsr()
        model = LinearSVC(C=2, fit_intercept=False, dual=True, random_state=32)
        model.fit(contrasts, signs)
        center = model.decision_function(matrix).mean()
        output[mode] = model.decision_function(vectorizer.transform(query)) - center
    return output


def read_signals(files, train, labels):
    signals = {}
    y = pd.Index(labels).get_indexer(train.model)

    def aligned(filename, keys):
        with np.load(files(filename), allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["ids"], train.index)
            np.testing.assert_array_equal(archive["labels"], labels)
            if "y" in archive:
                np.testing.assert_array_equal(archive["y"], y)
            return [archive[k].astype(float) for k in keys]

    for name in ("q14_seth", "q14_gfl", "q25_v5e2", "q38_mix", "q8_mix", "q38r4"):
        filename = f"oof__{name}__stage1_on_train.npz"
        (signals[name],) = aligned(filename, ["lp"])
    (signals["q27"],) = aligned("oof__q38r4__oof.npz", ["lp"])
    small = ["llama32_3b", "olmo2_1b", "granite33_2b", "smollm2_1p7b", "qwen3_4b_base"]
    members = ["m_q14v5", "m_q8v5", "m_ll8v5", "m_nq8", "m_cl6"]
    members += ["m_cl5_" + name for name in small]
    bank = aligned("stage1_10model_oof_bank.npz", members)
    signals["lora"] = np.mean(bank[:3], axis=0)
    signals["native"] = bank[3]
    signals["small"] = np.mean(bank[4:], axis=0)
    signals["multi"] = np.mean(
        [signals[k] for k in ("q14_seth", "q14_gfl", "q25_v5e2", "q38_mix", "q8_mix")], axis=0
    )
    for depth in [160, 256, 512]:
        probs = aligned(
            "pb115_depth_and_ensemble_oofs.npz", [f"L{depth}_pb115_lr", f"L{depth}_pb115_lgb5"]
        )
        signals[f"pb{depth}"] = np.log(np.maximum(np.mean(probs, axis=0), 1e-9))
    components = ["sf_x257_ll18", "kimi_4ref_llr", "sf_fab_glm_ll3_raw"]
    full, kimi, fable = aligned("e11b_component_oofs_2699.npz", components)
    signals["fusion"] = full
    signals["kimi"] = np.zeros_like(full)
    signals["kimi"][:, labels.index("kimi-k3")] = kimi
    with np.load(files("e11b_component_oofs_2699.npz")) as data:
        sub = pd.Index(labels).get_indexer(data["sub3_labels"])
    assert (sub >= 0).all()
    signals["fable"] = np.zeros_like(full)
    signals["fable"][:, sub] = fable - fable.mean(axis=1, keepdims=True)
    atlas = (
        pd.read_parquet(files("oof_all.parquet"))
        .set_index("id", verify_integrity=True)
        .loc[train.index]
    )
    length = np.sqrt(train.text.str.split().str.len().to_numpy())
    signals["atlas"] = atlas[["LL_" + label for label in labels]].to_numpy() * length[:, None]
    flash = matched_expert(files("passages.csv"), files("generations.csv"), train.text, train.text)
    for mode, values in flash.items():
        scores = np.zeros_like(full)
        scores[:, labels.index(FLASH[1])] = values / 2
        scores[:, labels.index(FLASH[0])] = -values / 2
        signals[mode] = scores
    for key, matrix in signals.items():
        if matrix.shape != (len(train), len(labels)) or not np.isfinite(matrix).all():
            raise ValueError(key)
    return signals


def comparisons(frame, train, labels, signals):
    """Keep the best two candidates from the anchor. Each expert provides their score gap."""
    rows = train.index.get_indexer(frame.id)
    assert (rows >= 0).all()
    base = frame[["logp__" + label for label in labels]].to_numpy(float)
    order = np.argsort(-base, axis=1, kind="stable")
    first, second = order[:, 0], order[:, 1]
    families = np.array([s.split("-")[0] for s in labels])
    truth = train.iloc[rows]
    result = pd.DataFrame(
        {
            "regime": frame.regime.to_numpy(),
            "fold": frame.fold.to_numpy(),
            "prompt": truth.prompt_id.to_numpy(),
            "truth": pd.Index(labels).get_indexer(truth.model),
            "before": first,
            "other": second,
            "gap": np.take_along_axis(base, order[:, :2], axis=1) @ np.array([1.0, -1.0]),
            "same": families[first] == families[second],
            "family": families[first],
        }
    )
    for key, values in signals.items():
        gap = values[rows, first] - values[rows, second]
        if key in ("char", "word"):
            gap[
                ~(
                    np.isin(first, [labels.index(s) for s in FLASH])
                    & np.isin(second, [labels.index(s) for s in FLASH])
                )
            ] = 0
        if key == "fable":
            trio = [labels.index(s) for s in ("claude-fable-5", "glm-5.3", "glm-5.3-flash")]
            gap[~(np.isin(first, trio) & np.isin(second, trio))] = 0
        result[key] = gap
    return result


def feature_sets():
    qwen = ["q27", "q14_seth", "multi", "q38r4"]
    diverse = ["small", "native", "lora"]
    ll = ["pb512", "fusion", "kimi", "fable", "atlas"]
    flash = ["char", "word"]
    return {
        "paired_flash": flash,
        "qwen": qwen,
        "diverse": diverse,
        "likelihood": ll,
        "qwen_diverse": qwen + diverse,
        "qwen_likelihood": qwen + ll,
        "all_experts": qwen + diverse + ll + flash,
    }


def fit_reranker(frame, features, regularization, conditional):
    """Fit a ridge-regularized correction to existing log odds, with no target intercept."""
    from scipy.optimize import minimize
    from scipy.special import expit

    usable = (frame.truth == frame.before) | (frame.truth == frame.other)
    data = frame.loc[usable]
    x = design(data, features, conditional)
    target = (data.truth == data.before).to_numpy(dtype=float)
    prior = data.gap.to_numpy()
    # Equal influence for each original prompt and class across repeated audit draws.
    frequency = data.groupby(["prompt", "truth"]).truth.transform("size").to_numpy()
    weight = 1.0 / frequency

    def objective(beta):
        logits = prior + x @ beta
        loss = weight @ (np.logaddexp(0, logits) - target * logits)
        gradient = x.T @ ((expit(logits) - target) * weight)
        return loss + regularization * (beta @ beta) / 2, gradient + regularization * beta

    fit = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def design(frame, features, conditional):
    values = frame[features].to_numpy().clip(-5, 5)
    if not conditional:
        return values
    blocks = [values]
    for family in ("gpt", "claude", "gemini", "glm"):
        mask = (frame.same & frame.family.eq(family)).to_numpy()
        blocks.append(values * mask[:, None])
    blocks.append(values * (~frame.same).to_numpy()[:, None])
    return np.column_stack(blocks)


def weights(frame, n_classes):
    """One balanced-accuracy score per regime and fold."""
    groups = []
    for _, part in frame.groupby(["regime", "fold"]):
        counts = np.bincount(part.truth, minlength=n_classes)
        assert (counts > 0).all()
        w = np.zeros(len(frame))
        w[part.index] = 1 / (n_classes * counts[part.truth])
        groups.append(w)
    return np.stack(groups)


def candidate_signals(dev, signal_names):
    for name in signal_names:
        yield {"method": name, "ridge": 0, "conditional": False}, dev[name].to_numpy()
    for name, features in feature_sets().items():
        for ridge, conditional in product((10, 100, 500), (False, True)):
            prediction = np.empty(len(dev))
            for fold in sorted(dev.fold.unique()):
                held = dev.fold == fold
                beta = fit_reranker(dev[~held], features, ridge, conditional)
                prediction[held] = design(dev[held], features, conditional) @ beta
            yield {"method": name, "ridge": ridge, "conditional": conditional}, prediction


def choose(frame, signal_names, labels, outer):
    dev = frame[frame.fold != outer].reset_index(drop=True)
    w = weights(dev, len(labels))
    before = (dev.before == dev.truth).to_numpy(dtype=float)
    benefit = (dev.other == dev.truth).to_numpy(dtype=float) - before
    baseline = w @ before
    gap = dev.gap.to_numpy()
    scopes = {
        "all": np.ones(len(dev), bool),
        "siblings": dev.same.to_numpy(),
        "cross": ~dev.same.to_numpy(),
    }
    rows = [
        {
            "method": "identity",
            "ridge": 0,
            "conditional": False,
            "scope": "all",
            "strength": 0,
            "changes": 0,
            "mean_gain": 0,
            "robust_gain": 0,
            "accuracy": baseline.mean(),
            "positive_blocks": 0,
        }
    ]
    for params, direction in candidate_signals(dev, signal_names):
        strengths = (
            (0.25, 0.5, 0.75, 1, 1.5) if params["ridge"] else (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
        )
        for scope, mask in scopes.items():
            if params["method"] in ("char", "word", "paired_flash") and scope != "siblings":
                continue
            for strength in strengths:
                edit = mask & (gap + strength * direction < 0)
                gain = w @ (benefit * edit)
                rows.append(
                    dict(
                        **params,
                        scope=scope,
                        strength=strength,
                        changes=int(edit.sum()),
                        mean_gain=gain.mean(),
                        robust_gain=gain.mean() - 0.25 * gain.std(),
                        accuracy=(baseline + gain).mean(),
                        positive_blocks=int((gain > 0).sum()),
                    )
                )
    ranked = pd.DataFrame(rows).sort_values(
        ["robust_gain", "changes"], ascending=[False, True], kind="stable"
    )
    return ranked


def evaluate(dev, query, config):
    method = config["method"]
    if method == "identity":
        return query.before.to_numpy()
    if config["ridge"]:
        columns = feature_sets()[method]
        conditional = config["conditional"]
        beta = fit_reranker(dev, columns, config["ridge"], conditional)
        direction = design(query, columns, conditional) @ beta
    else:
        direction = query[method].to_numpy()
    switch = query.gap + config["strength"] * direction < 0
    if config["scope"] != "all":
        switch &= query.same == (config["scope"] == "siblings")
    return np.where(switch, query.other, query.before)


def scores(frame, labels):
    parts = {name: summarize(part, labels) for name, part in frame.groupby("regime")}
    base, selected = [
        float(np.mean([v[key] for v in parts.values()])) for key in ("baseline", "selected")
    ]
    return {
        "baseline": base,
        "selected": selected,
        "gain": selected - base,
        "ci95": paired_interval(frame, labels),
        "by_regime": parts,
    }


def run(files, output):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    train, labels, audit, stack = load_inputs(
        files("train.csv"), files("e11b_oof_rows.parquet"), files("stack_oof.npz")
    )
    with threadpool_limits(limits=1):
        signals = read_signals(files, train, labels)
        primary = comparisons(audit, train, labels, signals)
        secondary = comparisons(stack, train, labels, signals)
        all_trials = []
        validation = []
        for outer in range(5):
            ranked = choose(primary, signals.keys(), labels, outer)
            ranked["outer"] = outer
            print("Outer fold", outer, ranked.iloc[0].to_dict(), flush=True)
            all_trials.append(ranked)
            dev = primary[primary.fold != outer]
            winners = ranked.drop_duplicates("method")
            for position, config in enumerate(winners.to_dict("records")):
                for key, sample in (("audit", primary), ("transfer", secondary)):
                    held = sample[sample.fold == outer].copy()
                    held["after"] = evaluate(dev, held, config)
                    columns = ["regime", "fold", "prompt", "truth", "before", "after"]
                    tested = held[columns].assign(source=key, method=config["method"])
                    validation.append(tested)
                    if position == 0:
                        validation.append(tested.assign(method="overall_selection"))
        trials = pd.concat(all_trials, ignore_index=True)
        trials.to_csv(output / "reader_trials.csv", index=False)
        validation = pd.concat(validation, ignore_index=True)
        report = {
            "configurations": len(ranked),
            "evaluations": len(trials),
            "outer_choices": [r.iloc[0].to_dict() for r in all_trials],
        }
        summary = []
        for (name, source), part in validation.groupby(["method", "source"]):
            result = scores(part, labels)
            if name == "overall_selection":
                report[source] = result
            change = (part.after == part.truth).astype(int) - (part.before == part.truth).astype(
                int
            )
            gains = change.groupby([part.fold, part.regime, part.truth]).mean()
            summary.append(
                {
                    "method": name,
                    "source": source,
                    "baseline": result["baseline"],
                    "selected": result["selected"],
                    "gain": result["gain"],
                    "ci_low": result["ci95"][0],
                    "ci_high": result["ci95"][1],
                    "changes": int((part.before != part.after).sum()),
                    "fixes": int(((part.before != part.truth) & (part.after == part.truth)).sum()),
                    "regressions": int(
                        ((part.before == part.truth) & (part.after != part.truth)).sum()
                    ),
                    "positive_folds": int((gains.groupby(level=0).mean() > 0).sum()),
                }
            )
        summary = pd.DataFrame(summary).sort_values(["source", "gain"], ascending=[True, False])
        summary.to_csv(output / "comparison.csv", index=False)
        print(summary.groupby("source").head(5).to_string(index=False), flush=True)
        # Diagnostic only. A second team's final probabilities are unavailable at inference.
        stack_lp = stack[["logp__" + label for label in labels]].to_numpy()
        audit_lp = audit[["logp__" + label for label in labels]].to_numpy()
        joined = train.index.get_indexer(audit.id)
        combined = primary.copy()
        combined["after"] = (audit_lp + stack_lp[joined])[combined.index].argmax(axis=1)
        report["diagnostic_equal_stack_blend"] = scores(combined, labels)
        diagnostic = primary[primary.before != primary.truth].copy()
        diagnostic["recoverable"] = diagnostic.other == diagnostic.truth
        confusion = diagnostic.groupby(["truth", "before"]).recoverable.agg(["size", "sum"])
        confusion = confusion.reset_index().sort_values("size", ascending=False)
        confusion = confusion.rename(columns={"size": "errors", "sum": "true_label_second"})
        for key in ("truth", "before"):
            confusion[key] = np.array(labels)[confusion[key]]
        confusion.to_csv(output / "confusions.csv", index=False)
        report["top_two_error_coverage"] = float(diagnostic.recoverable.mean())
    (output / "reader_report.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in ("audit", "transfer", "diagnostic_equal_stack_blend"):
        print(name, {k: v for k, v in report[name].items() if k != "by_regime"})
    return report
