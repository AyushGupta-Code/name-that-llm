"""Regression checks for the batched search and exported single-policy path."""

import numpy as np

from src.atlas_policy import apply_policy, grid
from src.atlas_search import replay


def test_replay_matches_deployment_and_preserves_atlas_overrides():
    labels = ["claude-a", "claude-b", "gemini-3.7-flash", "gemini-3.8-flash"]
    scores = np.array(
        [
            [0.0, -0.1, -5, -5],
            [0.0, -2.0, -5, -5],
            [-5, -5, 0.0, -0.1],
            [-5, -5, 0.0, -1.0],
            [-5, -5, 0.0, -0.1],
        ]
    )
    current = scores.argmax(1)
    current[-1] = 3
    evidence = np.full_like(scores, 0.5)
    peers = np.array([1, 0, 3, 2, 4]), np.array([0, 1, 3, 2, 4])
    inputs = scores, current, evidence, labels, peers, np.zeros((2, len(scores)))
    configs = list(grid())
    predictions = replay(inputs, configs)
    np.testing.assert_array_equal(predictions[0], current)
    assert np.all(predictions[:, -1] == 3)
    assert np.any(predictions[:, 2] == 3)
    for index in range(0, len(configs), 113):
        np.testing.assert_array_equal(predictions[index], apply_policy(*inputs, configs[index]))
