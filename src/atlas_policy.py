"""Postprocessing shared by the cloud sweep and offline Cross-Family ATLAS inference."""

from itertools import permutations, product

import numpy as np
from scipy.special import softmax

from src.tier1.postprocess import (
    apply_sibling_residual,
    apply_sinkhorn_balance,
    discover_families,
)


def refinements():
    for style, balance, distinct in product((0, 0.10, 0.25), (0, 0.15, 0.30), (0, 0.35, 0.70)):
        weights = {"style": style, "balance": balance, "distinct": distinct}
        for order in permutations([name for name in weights if weights[name]]):
            yield {**weights, "order": list(order)}


def flash_options():
    yield {"priority": "off"}
    for margin, peer, lexical in product((0.5, 0.95, 1.5), (0.65, 0.85, 1.0), (0, 0.22, 0.44)):
        for disagreement in (0.4, 1.0) if lexical else (1.0,):
            yield {
                "priority": "first",
                "margin": margin,
                "peer": peer,
                "lexical": lexical,
                "disagreement": disagreement,
            }


def grid():
    for general in refinements():
        for flash in flash_options():
            yield {**general, "flash": flash}
            if general["order"] and flash["priority"] != "off":
                yield {**general, "flash": {**flash, "priority": "last"}}


def partners(texts, lp, current, labels, flash_neighbors):
    """Text matching only. Exclude ATLAS overrides from Flash reclassification."""
    left, right = [labels.index(f"gemini-{v}-flash") for v in ("3.7", "3.8")]
    mass = softmax(lp, axis=1)[:, [left, right]].sum(axis=1)
    eligible = np.isin(current, [left, right]) & (current == lp.argmax(1)) & (mass > 0.40)
    candidates = np.flatnonzero(eligible)
    peer = np.arange(len(texts))
    if len(candidates) > 1:
        peer[candidates] = candidates[flash_neighbors([texts[i] for i in candidates])]
    return flash_neighbors(texts), peer


def refine(lp, current, evidence, labels, peer, config):
    scores = lp.copy()
    matched = peer != np.arange(len(peer))
    for step in config["order"]:
        strength = config[step]
        if step == "style":
            scores = apply_sibling_residual(scores, evidence, discover_families(labels), strength)
        elif step == "balance":
            scores = apply_sinkhorn_balance(scores, np.ones(len(labels)), strength, n_iters=20)
        elif step == "distinct":
            # Under distinct authors, each label is discounted by the probability
            # that the other text already has that author.
            other = softmax(scores[peer[matched]], axis=1)
            scores[matched] += strength * np.log(np.maximum(1 - other, 1e-9))
        else:
            raise ValueError(step)
    return np.where(current == lp.argmax(1), scores.argmax(1), current)


def flash_vote(lp, current, labels, peer, views, config):
    """Adapted from evereschen's Flash gate as packaged by maratsaratov v11."""
    if config["priority"] == "off":
        return current
    left, right = [labels.index(f"gemini-{v}-flash") for v in ("3.7", "3.8")]
    gap = lp[:, right] - lp[:, left]
    lexical, shape = views - views[:, peer]
    trust = np.where(lexical * shape > 0, 1.0, config["disagreement"])
    score = gap - config["peer"] * gap[peer] + config["lexical"] * trust * lexical
    valid = (peer != np.arange(len(peer))) & (current == current[peer])
    valid &= np.abs(gap) <= config["margin"]
    vote = np.where(valid, np.where(score > 0, right, left), current)
    changed = vote != current
    if np.any(changed & changed[peer]):
        raise ValueError("Both Flash partners switched")
    return vote


def combine(current, general, flash, peer, priority):
    """Reserve a pair for the first rule that changes either member."""
    if priority == "off":
        return general
    if priority == "first":
        changed = flash != current
        return np.where(changed | changed[peer], flash, general)
    changed = general != current
    return np.where(changed | changed[peer], general, flash)


def apply_policy(lp, current, evidence, labels, peers, views, config):
    general = refine(lp, current, evidence, labels, peers[0], config)
    flash = flash_vote(lp, current, labels, peers[1], views, config["flash"])
    return combine(current, general, flash, peers[1], config["flash"]["priority"])
