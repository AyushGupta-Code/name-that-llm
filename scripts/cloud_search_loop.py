"""Multi-round resumable Kaggle Cloud controller & submission notebook updater.

Workflow per round:
1. Build notebooks/cloud_search/search.ipynb (attaching checkpoint dataset on round >= 2).
2. Push to Kaggle (`kaggle kernels push`) and poll `kaggle kernels status` until COMPLETE.
3. Download outputs (`kaggle kernels output`) to `search_outputs/round_<N>/`.
4. Upload updated `oof_cache/` + `search_results.jsonl` to a private Kaggle checkpoint dataset
   so subsequent 9-hour runs continue seamlessly without repeating any trial.
5. Export the winning configuration into `notebooks/submission.ipynb`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_cloud_search_notebook import (
    CLOUD_DIR,
    SOURCE_FILES,
    build_cloud_search_notebook,
)


def _kaggle_bin() -> str:
    venv_bin = PROJECT_ROOT / ".venv" / "bin" / "kaggle"
    return str(venv_bin) if venv_bin.exists() else "kaggle"


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def push_and_wait(
    kernel_ref: str,
    poll_seconds: int = 30,
    max_wait_minutes: float = 550.0,
) -> str:
    """Push notebooks/cloud_search and wait until Kaggle finishes executing it."""
    kaggle = _kaggle_bin()
    push_res = _run([kaggle, "kernels", "push", "-p", str(CLOUD_DIR)])
    print(push_res.stdout.strip(), flush=True)

    started = time.monotonic()
    deadline = started + max_wait_minutes * 60.0
    time.sleep(10)
    while time.monotonic() < deadline:
        st = _run([kaggle, "kernels", "status", kernel_ref], check=False)
        out = (st.stdout + "\n" + st.stderr).strip()
        elapsed_m = (time.monotonic() - started) / 60.0
        print(f"[{elapsed_m:5.1f}m | status] {out}", flush=True)
        low = out.lower()
        if "complete" in low:
            return "COMPLETE"
        if "kernelworkerstatus.error" in low or "kernelworkerstatus.cancel" in low:
            return out
        time.sleep(poll_seconds)
    return "TIMEOUT"


def _dataset_exists(dataset_ref: str) -> bool:
    kaggle = _kaggle_bin()
    res = subprocess.run(
        [kaggle, "datasets", "status", dataset_ref],
        text=True,
        capture_output=True,
        check=False,
    )
    return res.returncode == 0 and "ready" in res.stdout.lower()


def pull_outputs(kernel_ref: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    kaggle = _kaggle_bin()
    res = _run([kaggle, "kernels", "output", kernel_ref, "-p", str(dest_dir)])
    print(res.stdout.strip(), flush=True)
    return dest_dir


def sync_checkpoint_dataset(
    username: str,
    dataset_slug: str,
    round_dir: Path,
    round_num: int,
) -> str:
    """Upload oof_cache/ + search_results.jsonl as a private Kaggle Dataset for warm resume."""
    kaggle = _kaggle_bin()
    staging = PROJECT_ROOT / "search_outputs" / "_checkpoint_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    for rel in ["search_results.jsonl", "best_config.json", "nested_cv_report.json"]:
        src = round_dir / rel
        if src.is_file():
            shutil.copy2(src, staging / rel)
    oof_dir = round_dir / "oof_cache"
    if oof_dir.is_dir():
        for f in oof_dir.glob("*"):
            if f.is_file():
                shutil.copy2(f, staging / f.name)

    dataset_ref = f"{username}/{dataset_slug}"
    meta = {
        "title": "Name That LLM Tier 1 Search Checkpoint",
        "id": dataset_ref,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (staging / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Try updating existing dataset first; if it doesn't exist yet, create it private
    upd = _run(
        [
            kaggle,
            "datasets",
            "version",
            "-p",
            str(staging),
            "-m",
            f"Checkpoint after round {round_num}",
            "--dir-mode",
            "zip",
        ],
        check=False,
    )
    if upd.returncode != 0:
        crt = _run(
            [kaggle, "datasets", "create", "-p", str(staging), "--dir-mode", "zip"],
            check=True,
        )
        print(crt.stdout.strip(), flush=True)
    else:
        print(upd.stdout.strip(), flush=True)
    return dataset_ref


def export_winner_to_submission_notebook(
    best_config_path: Path,
    target_nb: Path = PROJECT_ROOT / "notebooks" / "submission.ipynb",
) -> Path:
    """Write a clean, self-contained Kaggle submission notebook using the winning search config."""
    best_rec = json.loads(best_config_path.read_text(encoding="utf-8"))
    cfg = best_rec["config"]
    active_models = sorted(cfg["weights"].keys())

    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Name That LLM — Offline Submission Notebook (Tier-1 Search Winner)\n\n"
            f"- **Selected Models:** `{', '.join(active_models)}`\n"
            f"- **5-Fold Prompt-Grouped OOF Balanced Accuracy:** `{best_rec['overall_oof']:.5f}` "
            f"(mean fold `{best_rec['mean_fold']:.5f} ± {best_rec['std_fold']:.5f}`)\n"
            "- Self-contained offline Kaggle Code Competition notebook (no internet required)."
        )
    ]

    setup_code = f"""from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

WINNING_CONFIG = {json.dumps(cfg, indent=2)}
ACTIVE_MODELS = {json.dumps(active_models)}

for rel in ['src', 'src/tier1']:
    Path(rel).mkdir(parents=True, exist_ok=True)
Path('src/__init__.py').write_text('', encoding='utf-8')
if str(Path('.').resolve()) not in sys.path:
    sys.path.insert(0, str(Path('.').resolve()))
"""
    cells.append(nbf.v4.new_code_cell(setup_code))

    for rel_path, abs_path in SOURCE_FILES:
        if rel_path == "src/search.py":
            continue
        cells.append(nbf.v4.new_code_cell(f"%%writefile {rel_path}\n{abs_path.read_text(encoding='utf-8')}"))

    infer_code = """from src.config import ID_COL, SUBMISSION_FILENAME, TARGET_COL, TEST_FILENAME, TEXT_COL, TRAIN_FILENAME, resolve_data_dir
from src.tier1.models import fit_or_load_oof_cache
from src.tier1.postprocess import (
    apply_postprocess_pipeline,
    blend_log_probs,
    build_oof_postprocess_artifacts,
    build_test_postprocess_artifacts,
)
from src.validation import compute_balanced_accuracy, validate_submission

data_dir = resolve_data_dir()
train_df = pd.read_csv(data_dir / TRAIN_FILENAME)
test_df = pd.read_csv(data_dir / TEST_FILENAME)
print(f'Train: {train_df.shape} | Test: {test_df.shape}')

cache = fit_or_load_oof_cache(
    train_df=train_df,
    test_df=test_df,
    cache_dir=Path('/kaggle/temp/oof_cache') if Path('/kaggle/temp').exists() else Path('oof_cache_sub'),
    model_names=ACTIVE_MODELS,
    n_folds=5,
    seed=42,
)
classes = cache['classes']
y_idx = cache['y_idx']
folds = cache['folds']

train_texts = train_df[TEXT_COL].fillna('').astype(str).to_numpy()
test_texts = test_df[TEXT_COL].fillna('').astype(str).to_numpy()

# Verify local OOF Balanced Accuracy
oof_artifacts = build_oof_postprocess_artifacts(
    train_texts=train_texts,
    y_idx=y_idx,
    folds=folds,
    labels=classes,
    inferred_oof_groups=cache['oof_inferred_groups'],
    train_style=cache['train_style'],
)
oof_blend = blend_log_probs(
    cache['oof_logp'],
    weights=WINNING_CONFIG['weights'],
    temperatures=WINNING_CONFIG.get('temperatures'),
    mode=WINNING_CONFIG.get('blend_mode', 'logprob'),
)
oof_pred = np.empty(len(y_idx), dtype=np.int64)
for fold in range(int(folds.max()) + 1):
    idx = np.flatnonzero(folds == fold)
    oof_pred[idx] = apply_postprocess_pipeline(oof_blend, oof_artifacts, WINNING_CONFIG, subset_idx=idx).argmax(axis=1)
print(f'Verified OOF Balanced Accuracy: {compute_balanced_accuracy(y_idx, oof_pred):.5f}')

# Predict test set
test_artifacts = build_test_postprocess_artifacts(
    train_texts=train_texts,
    y_idx=y_idx,
    test_texts=test_texts,
    labels=classes,
    inferred_test_groups=cache['test_inferred_groups'],
    train_style=cache['train_style'],
    test_style=cache['test_style'],
)
test_blend = blend_log_probs(
    cache['test_logp'],
    weights=WINNING_CONFIG['weights'],
    temperatures=WINNING_CONFIG.get('temperatures'),
    mode=WINNING_CONFIG.get('blend_mode', 'logprob'),
)
test_lp = apply_postprocess_pipeline(test_blend, test_artifacts, WINNING_CONFIG)
sub_df = pd.DataFrame({
    ID_COL: test_df[ID_COL].reset_index(drop=True),
    TARGET_COL: pd.Series(classes[test_lp.argmax(axis=1)], dtype='object'),
})
validate_submission(sub_df, test_df, valid_labels=classes)
sub_df.to_parquet(SUBMISSION_FILENAME, index=False)
print(f'Wrote {SUBMISSION_FILENAME}: {sub_df.shape}')
print(sub_df[TARGET_COL].value_counts())
"""
    cells.append(nbf.v4.new_code_cell(infer_code))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    nbf.write(nb, target_nb)
    print(f"Exported winning pipeline to {target_nb}", flush=True)
    return target_nb


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-round Kaggle cloud search controller.")
    parser.add_argument("--username", default="desmond6101")
    parser.add_argument("--slug", default="name-that-llm-tier-1-nested-cv-search")
    parser.add_argument("--checkpoint-dataset", default="name-that-llm-tier-1-search-checkpoint")
    parser.add_argument("--rounds", type=int, default=1, help="Number of 9h-bounded rounds (0 = infinite).")
    parser.add_argument("--minutes-per-round", type=float, default=60.0)
    parser.add_argument("--max-trials-per-round", type=int, default=4000)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--export-winner", action="store_true")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of auto-attaching existing checkpoint dataset on Round 1.",
    )
    args = parser.parse_args()

    kernel_ref = f"{args.username}/{args.slug}"
    dataset_ref = f"{args.username}/{args.checkpoint_dataset}"
    resume_ref: str | None = None
    if not args.no_resume and _dataset_exists(dataset_ref):
        resume_ref = dataset_ref
        print(f"[init] Auto-resuming from existing Kaggle checkpoint: {resume_ref}", flush=True)
    round_num = 1

    while args.rounds == 0 or round_num <= args.rounds:
        print(f"\n================ CLOUD SEARCH ROUND {round_num} ================", flush=True)
        build_cloud_search_notebook(
            kaggle_username=args.username,
            kernel_slug=args.slug,
            time_budget_minutes=args.minutes_per_round,
            max_trials=args.max_trials_per_round * round_num,
            resume_dataset=resume_ref,
            seed=42 + round_num - 1,
        )
        status = push_and_wait(kernel_ref, poll_seconds=args.poll_seconds)
        if status != "COMPLETE":
            print(f"[round {round_num}] Stopped with status: {status}", flush=True)
            sys.exit(1)

        round_dir = PROJECT_ROOT / "search_outputs" / f"round_{round_num}"
        pull_outputs(kernel_ref, round_dir)

        report_path = round_dir / "nested_cv_report.json"
        best_path = round_dir / "best_config.json"
        if report_path.exists():
            print(f"\n[round {round_num}] Nested CV Report:", flush=True)
            print(report_path.read_text(encoding="utf-8"), flush=True)
        if args.export_winner and best_path.exists():
            export_winner_to_submission_notebook(best_path)

        if args.rounds == 0 or round_num < args.rounds:
            resume_ref = sync_checkpoint_dataset(
                args.username, args.checkpoint_dataset, round_dir, round_num
            )
            time.sleep(15)
        round_num += 1


if __name__ == "__main__":
    main()
