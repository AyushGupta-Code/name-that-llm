"""Build self-contained Kaggle GPU Tier-2 extraction, fine-tuning, and Nested-CV search notebook."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TIER2_DIR = PROJECT_ROOT / "notebooks" / "tier2_gpu"

TIER2_SOURCE_FILES = [
    ("src/config.py", PROJECT_ROOT / "src" / "config.py"),
    ("src/validation.py", PROJECT_ROOT / "src" / "validation.py"),
    ("src/tier1/__init__.py", PROJECT_ROOT / "src" / "tier1" / "__init__.py"),
    ("src/tier1/features.py", PROJECT_ROOT / "src" / "tier1" / "features.py"),
    ("src/tier1/postprocess.py", PROJECT_ROOT / "src" / "tier1" / "postprocess.py"),
    ("src/tier1/models.py", PROJECT_ROOT / "src" / "tier1" / "models.py"),
    ("src/search.py", PROJECT_ROOT / "src" / "search.py"),
    ("src/tier2/__init__.py", PROJECT_ROOT / "src" / "tier2" / "__init__.py"),
    ("src/tier2/extractors.py", PROJECT_ROOT / "src" / "tier2" / "extractors.py"),
    ("src/tier2/heads.py", PROJECT_ROOT / "src" / "tier2" / "heads.py"),
    ("src/tier2/modernbert_ft.py", PROJECT_ROOT / "src" / "tier2" / "modernbert_ft.py"),
    ("src/tier2/pipeline.py", PROJECT_ROOT / "src" / "tier2" / "pipeline.py"),
]

DEFAULT_MODELS = [
    "qwen-lm/qwen-3-embedding/Transformers/4b/1",
    "qwen-lm/qwen-3/Transformers/4b-base/1",
    "answer-ai/modernbert/Transformers/large/2",
]


def build_tier2_gpu_notebook(
    kaggle_username: str = "desmond6101",
    kernel_slug: str = "name-that-llm-tier-2-gpu-pipeline",
    tier1_checkpoint_dataset: str | None = "desmond6101/name-that-llm-tier-1-search-checkpoint",
    search_minutes: float = 15.0,
    max_trials: int = 3000,
    modernbert_epochs: int = 4,
    max_len: int = 512,
    seed: int = 42,
) -> Path:
    """Generate self-contained offline GPU Kaggle notebook in notebooks/tier2_gpu/."""
    TIER2_DIR.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Name That LLM — Tier-2 GPU Multi-Backbone Pipeline & Nested-CV Search\n\n"
            "Self-contained offline Kaggle GPU notebook (`enable_gpu: true`, `enable_internet: false`):\n"
            "1. **Qwen3-Embedding-4B:** 8-depth style hidden states + semantic prompt clustering + "
            "LR/SVC/MLP/Ledoit-Wolf WPCA Gaussian heads.\n"
            "2. **Qwen3-4B-Base:** 8-depth causal hidden states + 22 token-level log-prob/entropy/rank "
            "fingerprinting features + 7 heads.\n"
            "3. **ModernBERT-large:** 5-fold end-to-end fine-tuning + fine-tuned Gaussian head.\n"
            "4. **Unified Nested-CV Permutation Search:** merges all Tier-1 cached models + Tier-2 "
            "neural/Gaussian heads with regularized Unicode guards & soft prompt DP."
        )
    ]

    cfg_code = f"""import os, sys, json
from pathlib import Path
import torch

os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f'  GPU {{i}}: {{props.name}} ({{props.total_memory / 2**30:.1f}} GiB)')

WORK_DIR = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('tier2_outputs')
TIER1_DATASET = {tier1_checkpoint_dataset!r}
TIER1_CACHE_DIR = None
if TIER1_DATASET:
    slug = TIER1_DATASET.split('/')[-1]
    for cand in [Path('/kaggle/input') / slug, Path('/kaggle/input/datasets') / TIER1_DATASET]:
        if cand.exists():
            TIER1_CACHE_DIR = cand
            break
print('WORK_DIR:', WORK_DIR, '| TIER1_CACHE_DIR:', TIER1_CACHE_DIR)

for rel in ['src', 'src/tier1', 'src/tier2']:
    Path(rel).mkdir(parents=True, exist_ok=True)
Path('src/__init__.py').write_text('', encoding='utf-8')
if str(Path('.').resolve()) not in sys.path:
    sys.path.insert(0, str(Path('.').resolve()))
"""
    cells.append(nbf.v4.new_code_cell(cfg_code))

    for rel_path, abs_path in TIER2_SOURCE_FILES:
        cells.append(
            nbf.v4.new_code_cell(f"%%writefile {rel_path}\n{abs_path.read_text(encoding='utf-8')}")
        )

    run_code = f"""import json
from src.tier2.pipeline import run_tier2_gpu_pipeline

out = run_tier2_gpu_pipeline(
    work_dir=WORK_DIR,
    tier1_cache_dir=TIER1_CACHE_DIR,
    qwen_emb_ref={DEFAULT_MODELS[0]!r},
    qwen_base_ref={DEFAULT_MODELS[1]!r},
    modernbert_ref={DEFAULT_MODELS[2]!r},
    n_folds=5,
    seed={int(seed)},
    search_minutes={float(search_minutes)},
    max_trials={int(max_trials)},
    run_qwen_emb=True,
    run_qwen_base=True,
    run_modernbert=True,
    modernbert_epochs={int(modernbert_epochs)},
    max_len={int(max_len)},
)

print('\\n=== BEST TIER-1+2 CONFIG ===')
print(json.dumps(out['search']['best'], indent=2))
print('\\n=== NESTED CV REPORT ===')
print(json.dumps(out['search']['report'], indent=2))
"""
    cells.append(nbf.v4.new_code_cell(run_code))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    nb_path = TIER2_DIR / "tier2_search.ipynb"
    nbf.write(nb, nb_path)

    metadata = {
        "id": f"{kaggle_username}/{kernel_slug}",
        "title": "Name That LLM Tier 2 GPU Pipeline",
        "code_file": "tier2_search.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [tier1_checkpoint_dataset] if tier1_checkpoint_dataset else [],
        "competition_sources": ["name-that-llm"],
        "kernel_sources": [],
        "model_sources": list(DEFAULT_MODELS),
    }
    meta_path = TIER2_DIR / "kernel-metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Built {nb_path} and {meta_path}")
    return nb_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Tier-2 Kaggle GPU pipeline notebook.")
    parser.add_argument("--username", default="desmond6101")
    parser.add_argument("--slug", default="name-that-llm-tier-2-gpu-pipeline")
    parser.add_argument("--search-minutes", type=float, default=15.0)
    parser.add_argument("--max-trials", type=int, default=3000)
    parser.add_argument("--modernbert-epochs", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_tier2_gpu_notebook(
        kaggle_username=args.username,
        kernel_slug=args.slug,
        search_minutes=args.search_minutes,
        max_trials=args.max_trials,
        modernbert_epochs=args.modernbert_epochs,
        max_len=args.max_len,
        seed=args.seed,
    )
