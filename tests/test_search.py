"""Tests for Tier-1 features, post-processors, resumable nested-CV search, and notebook builder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.build_cloud_search_notebook import build_cloud_search_notebook
from scripts.cloud_search_loop import export_winner_to_submission_notebook
from src.search import run_resumable_search
from src.tier1.features import capped_agglo, infer_prompt_groups
from src.tier1.postprocess import distinct_marginals


def _make_multifamily_dataset(tmp_path: Path) -> Path:
    models = [
        "claude-a",
        "claude-b",
        "gpt-a",
        "gpt-b",
        "gemini-a",
        "gemini-b",
    ]
    signatures = {
        "claude-a": 'Certainly — here is a clear breakdown; "note" the structure.',
        "claude-b": 'Overall, let us examine this carefully; "consider" the framing.',
        "gpt-a": "However, it’s important to analyze this step-by-step: first, observe.",
        "gpt-b": "Moreover, we’ll break down the core mechanism: simply put, watch.",
        "gemini-a": "In conclusion, this topic depends on fundamental trade-offs (see details).",
        "gemini-b": "Therefore, the primary explanation follows directly from basic principles.",
    }
    topics = [
        "quantum entanglement photon polarization bells inequality spin measurement",
        "medieval feudalism manor economy agriculture vassals taxation",
        "photosynthesis chloroplast thylakoid atp synthase calvin cycle",
        "compiler optimization register allocation ssa form loop unrolling",
        "monetary policy central bank inflation interest rates liquidity",
        "plate tectonics subduction lithosphere magma earthquakes volcano",
        "renaissance architecture perspective dome florence sculpture",
        "distributed consensus raft paxos replication quorum leader election",
        "immune system antibodies t-cells cytokines antigen presentation",
    ]

    train_rows = []
    idx = 0
    for p_idx, topic in enumerate(topics):
        for m in models:
            train_rows.append(
                {
                    "id": f"tr_{idx}",
                    "prompt_id": f"p_{p_idx}",
                    "text": f"{signatures[m]} Regarding {topic}, each factor plays a clear role.",
                    "model": m,
                }
            )
            idx += 1

    test_topics = [
        "neural network backpropagation gradient descent momentum",
        "marine biology coral reef symbiosis acidification ocean",
    ]
    test_rows = []
    t_idx = 0
    for topic in test_topics:
        for m in models:
            test_rows.append(
                {
                    "id": f"te_{t_idx}",
                    "text": f"{signatures[m]} Exploring {topic} reveals key properties.",
                }
            )
            t_idx += 1

    pd.DataFrame(train_rows).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame(test_rows).to_csv(tmp_path / "test.csv", index=False)
    return tmp_path


def test_distinct_marginals_injective_properties() -> None:
    rng = np.random.default_rng(7)
    unary = rng.normal(size=(4, 6))
    marg = distinct_marginals(unary)
    assert marg.shape == (4, 6)
    assert np.allclose(marg.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(marg.sum(axis=0) <= 1.0 + 1e-6)
    assert np.all(marg >= 0.0)


def test_capped_agglo_respects_cap() -> None:
    sim = np.ones((10, 10), dtype=np.float32) * 0.9
    groups = capped_agglo(sim, cap=4, thr=0.1)
    _, counts = np.unique(groups, return_counts=True)
    assert counts.max() <= 4


def test_infer_prompt_groups_recovers_shared_topics(tmp_path: Path) -> None:
    data_dir = _make_multifamily_dataset(tmp_path)
    test_df = pd.read_csv(data_dir / "test.csv")
    groups = infer_prompt_groups(test_df["text"].tolist(), cap=6, thr=0.10, max_df=0.7)
    assert len(groups) == len(test_df)
    assert len(np.unique(groups)) <= 4


def test_resumable_search_and_notebook_export(tmp_path: Path) -> None:
    data_dir = _make_multifamily_dataset(tmp_path)
    work1 = tmp_path / "run1"

    subset_models = (
        "svc4_plain",
        "svc4_centered",
        "lr4_plain",
        "style_lr_plain",
        "gauss_svd",
    )
    res1 = run_resumable_search(
        data_dir=data_dir,
        work_dir=work1,
        model_names=subset_models,
        n_folds=3,
        seed=42,
        time_budget_minutes=2.0,
        max_trials=60,
        max_features_scale=0.05,
        write_submission=True,
    )
    assert (work1 / "best_config.json").exists()
    assert (work1 / "nested_cv_report.json").exists()
    assert (work1 / "search_results.jsonl").exists()
    assert (work1 / "submission.parquet").exists()
    assert res1["report"]["n_trials"] == 60
    assert 0.0 <= res1["report"]["nested_cv_robust_selector"] <= 1.0

    # Resume into a second directory with more trial budget
    work2 = tmp_path / "run2"
    res2 = run_resumable_search(
        data_dir=data_dir,
        work_dir=work2,
        resume_from=work1,
        model_names=subset_models,
        n_folds=3,
        seed=43,
        time_budget_minutes=2.0,
        max_trials=85,
        max_features_scale=0.05,
        write_submission=True,
    )
    assert res2["report"]["n_trials"] == 85
    # Verify no duplicate hashes in search_results.jsonl
    hashes = [
        json.loads(line)["hash"]
        for line in (work2 / "search_results.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(hashes) == len(set(hashes)) == 85

    # Verify winner notebook export & cloud search notebook builder
    exported_nb = export_winner_to_submission_notebook(
        work2 / "best_config.json", target_nb=tmp_path / "winner_sub.ipynb"
    )
    assert exported_nb.exists()
    cloud_nb = build_cloud_search_notebook(time_budget_minutes=30.0, max_trials=500)
    assert cloud_nb.exists()
