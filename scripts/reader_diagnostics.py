"""Measure remaining errors and attribute blend gains on the two archived ensembles."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.atlas_search import load_inputs
from src.reader_search import comparisons


def diagnose(train, labels, audit, stack):
    columns = ["logp__" + label for label in labels]
    frame = comparisons(audit, train, labels, {})
    first = audit[columns].to_numpy(float)
    assert stack.id.is_unique
    second = stack.set_index("id").loc[audit.id, columns].to_numpy(float)
    frame["blend"] = (first + second).argmax(axis=1)
    # Mean of the four regime-specific balanced accuracies.
    frequency = frame.groupby(["regime", "truth"]).truth.transform("size")
    weights = 1 / (frequency * frame.regime.nunique() * len(labels))
    wrong = frame.before != frame.truth
    correct = frame.blend == frame.truth
    frame["fixes"] = wrong & correct
    frame["regressions"] = ~wrong & ~correct
    frame["gain"] = weights * (frame.fixes.astype(int) - frame.regressions.astype(int))
    frame["model"] = np.array(labels)[frame.truth]
    by_model = frame.groupby(["regime", "model"])[["fixes", "regressions", "gain"]].sum()
    budgets = []
    for name, prefixes in {
        "Gemini Flash": ("gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"),
        "GPT 5.6": ("gpt-5.6-",),
        "Fable and GLM": ("claude-fable-", "glm-"),
    }.items():
        group = [i for i, label in enumerate(labels) if label.startswith(prefixes)]
        inside = frame.truth.isin(group)
        errors = inside & wrong & frame.before.isin(group)
        budgets.append(
            {
                "group": name,
                "error_mass": weights[errors].sum(),
                "runner_up_mass": weights[errors & frame.other.eq(frame.truth)].sum(),
                "blend_gain_on_true_class": frame.loc[inside, "gain"].sum(),
            }
        )
    return by_model, pd.DataFrame(budgets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "audit", "stack", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    models, budgets = diagnose(*load_inputs(args.train, args.audit, args.stack))
    args.output.mkdir(exist_ok=True, parents=True)
    models.to_csv(args.output / "blend_by_model.csv")
    budgets.to_csv(args.output / "error_budget.csv", index=False)
