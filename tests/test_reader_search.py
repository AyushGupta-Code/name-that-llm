import numpy as np
import pandas as pd

from src import reader_search as search


def test_flash_signal_follows_ids_and_only_switches_between_flash_models():
    labels = search.FLASH + ["glm-5.3"]
    train = pd.DataFrame({"prompt_id": [1, 2], "model": labels[:2]}, index=["a", "b"])
    sample = pd.DataFrame(
        {
            "id": ["b", "a"],
            "fold": [0, 1],
            "regime": "test",
            **{
                "logp__" + key: values
                for key, values in zip(labels, [[0, 0], [-0.1, -2], [-1, -0.1]], strict=True)
            },
        }
    )
    signals = {"char": np.array([[2, -2, 0], [-2, 2, 0]])}
    result = search.comparisons(sample, train, labels, signals)
    np.testing.assert_array_equal(result.char, [-4, 0])
    np.testing.assert_array_equal(result.truth, [1, 0])
    config = {"method": "char", "ridge": 0, "strength": 1, "scope": "siblings"}
    np.testing.assert_array_equal(search.evaluate(None, result, config), [1, 0])
    np.testing.assert_array_equal(search.evaluate(None, result, {"method": "identity"}), [0, 0])


def test_selection_excludes_outer_labels_and_predictions(monkeypatch):
    monkeypatch.setattr(search, "feature_sets", lambda: {"learned": ["signal"]})
    sample = pd.DataFrame(
        {
            "fold": np.repeat(range(5), 4),
            "prompt": np.repeat(range(5), 4),
            "regime": "test",
            "before": [0, 1, 0, 1] * 5,
            "other": [1, 0, 1, 0] * 5,
            "truth": [0, 0, 1, 1] * 5,
            "family": "gemini",
            "same": True,
            "signal": [1, -1, -1, 1] * 5,
            "gap": 0.1,
        }
    )
    first = search.choose(sample, ["signal"], [0, 1], 4)
    sample.loc[sample.fold == 4, ["truth", "signal"]] = 97
    second = search.choose(sample, ["signal"], [0, 1], 4)
    pd.testing.assert_frame_equal(first, second)
    assert first.iloc[0].accuracy == 1
    assert first.loc[first.method == "learned", "accuracy"].max() == 1
    assert first.loc[first.method == "identity", "accuracy"].item() == 0.5


def test_weighting_balances_classes_per_fold_and_regime():
    frame = pd.DataFrame({"fold": [0, 0, 0, 1, 1], "regime": "r", "truth": [0, 1, 1, 0, 1]})
    np.testing.assert_allclose(
        search.weights(frame, 2),
        [[0.5, 0.25, 0.25, 0, 0], [0, 0, 0, 0.5, 0.5]],
    )
