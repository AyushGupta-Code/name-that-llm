"""Build self-contained Kaggle cloud search notebook from src/ modules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLOUD_DIR = PROJECT_ROOT / "notebooks" / "cloud_search"

SOURCE_FILES = [
    ("src/config.py", PROJECT_ROOT / "src" / "config.py"),
    ("src/validation.py", PROJECT_ROOT / "src" / "validation.py"),
    ("src/tier1/__init__.py", PROJECT_ROOT / "src" / "tier1" / "__init__.py"),
    ("src/tier1/features.py", PROJECT_ROOT / "src" / "tier1" / "features.py"),
    ("src/tier1/postprocess.py", PROJECT_ROOT / "src" / "tier1" / "postprocess.py"),
    ("src/tier1/models.py", PROJECT_ROOT / "src" / "tier1" / "models.py"),
    ("src/search.py", PROJECT_ROOT / "src" / "search.py"),
]


def build_cloud_search_notebook(
    kaggle_username: str = "desmond6101",
    kernel_slug: str = "name-that-llm-tier-1-nested-cv-search",
    time_budget_minutes: float = 420.0,
    max_trials: int = 5000,
    resume_dataset: str | None = None,
    seed: int = 42,
) -> Path:
    """Create a self-contained Kaggle notebook + kernel-metadata.json in notebooks/cloud_search/."""
    CLOUD_DIR.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            "# Name That LLM — Resumable Tier-1 Nested-CV Permutation Search\n\n"
            "Self-contained Kaggle Cloud search kernel:\n"
            "1. Stage 1 caches 5-fold `StratifiedGroupKFold(prompt_id)` OOF & test log-probs "
            "for 12 diverse Tier-1 base models (4-view TF-IDF plain/centered LinearSVC & LogReg, "
            "char 2-6 SVC, word+function LR, centered Ridge, stylometry LR/LGBM, Ledoit-Wolf Gaussian).\n"
            "2. Stage 2 runs an exhaustive `2^M - 1` model subset sweep, exhaustive `2^5` "
            "post-processing toggle & step-order permutation sweep, and continuous evolutionary "
            "refinement scored with **Nested StratifiedGroupKFold CV**.\n"
            "3. Checkpoints `oof_cache/`, `search_results.jsonl`, `best_config.json`, "
            "`nested_cv_report.json`, and `submission.parquet` to `/kaggle/working/` so runs can "
            "chain across multiple 9-hour Kaggle sessions."
        )
    )

    # Cell 1: Configuration & package scaffold
    cfg_code = f"""from pathlib import Path
import os, sys

TIME_BUDGET_MINUTES = {float(time_budget_minutes)}
MAX_TRIALS = {int(max_trials)}
SEED = {int(seed)}
WORK_DIR = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('search_outputs')
RESUME_DATASET = {resume_dataset!r}

# Create local package tree for self-contained execution
for rel in ['src', 'src/tier1']:
    Path(rel).mkdir(parents=True, exist_ok=True)
Path('src/__init__.py').write_text('', encoding='utf-8')
if str(Path('.').resolve()) not in sys.path:
    sys.path.insert(0, str(Path('.').resolve()))

# Detect optional resume checkpoint mounted under /kaggle/input
RESUME_FROM = None
if RESUME_DATASET:
    slug = RESUME_DATASET.split('/')[-1]
    for candidate in [Path('/kaggle/input') / slug, Path('/kaggle/input/datasets') / RESUME_DATASET]:
        if candidate.exists():
            RESUME_FROM = candidate
            break
print('WORK_DIR:', WORK_DIR, '| RESUME_FROM:', RESUME_FROM)
"""
    cells.append(nbf.v4.new_code_cell(cfg_code))

    # Bundle each source module via %%writefile
    for rel_path, abs_path in SOURCE_FILES:
        content = abs_path.read_text(encoding="utf-8")
        cells.append(nbf.v4.new_code_cell(f"%%writefile {rel_path}\n{content}"))

    # Final execution cell
    run_code = """import json
from pathlib import Path
from src.search import run_resumable_search

result = run_resumable_search(
    work_dir=WORK_DIR,
    resume_from=RESUME_FROM,
    n_folds=5,
    seed=SEED,
    time_budget_minutes=TIME_BUDGET_MINUTES,
    max_trials=MAX_TRIALS,
    stability_penalty=0.15,
    write_submission=True,
)

print('\\n=== BEST ROBUST CONFIG ===')
print(json.dumps(result['best'], indent=2))
print('\\n=== NESTED CV REPORT ===')
print(json.dumps(result['report'], indent=2))
"""
    cells.append(nbf.v4.new_code_cell(run_code))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }

    nb_path = CLOUD_DIR / "search.ipynb"
    nbf.write(nb, nb_path)

    metadata = {
        "id": f"{kaggle_username}/{kernel_slug}",
        "title": "Name That LLM Tier 1 Nested CV Search",
        "code_file": "search.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [resume_dataset] if resume_dataset else [],
        "competition_sources": ["name-that-llm"],
        "kernel_sources": [],
        "model_sources": [],
    }
    meta_path = CLOUD_DIR / "kernel-metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Built {nb_path} and {meta_path}")
    return nb_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Kaggle cloud search notebook.")
    parser.add_argument("--username", default="desmond6101")
    parser.add_argument("--slug", default="name-that-llm-tier-1-nested-cv-search")
    parser.add_argument("--minutes", type=float, default=420.0)
    parser.add_argument("--max-trials", type=int, default=5000)
    parser.add_argument("--resume-dataset", default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_cloud_search_notebook(
        kaggle_username=args.username,
        kernel_slug=args.slug,
        time_budget_minutes=args.minutes,
        max_trials=args.max_trials,
        resume_dataset=args.resume_dataset,
        seed=args.seed,
    )
