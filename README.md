# Name That LLM — Kaggle Competition Workspace

Workspace for [Kaggle: Name That LLM](https://www.kaggle.com/competitions/name-that-llm/overview).

## Competition Summary
- **Task:** Authorship attribution / model fingerprinting across **18 candidate LLMs**.
- **Evaluation Metric:** **Balanced Accuracy** (macro-averaged per-class recall).
- **Format:** **Code Competition** — submit via a Kaggle Notebook with internet **disabled** (up to 9h CPU/GPU runtime).
- **Input / Output:**
  - `train.csv`: `id`, `prompt_id`, `text`, `model`
  - `test.csv`: `id`, `text` (on Kaggle: `/kaggle/input/competitions/name-that-llm/test.csv`)
  - `submission.parquet`: `id`, `model` written to the notebook working directory.
- **Key Deadlines:**
  - Entry & Team Merger: **January 6, 2027**
  - Final Submission: **January 13, 2027 (11:59 PM UTC)**

## Quickstart

### 1. Join the Competition & Configure Kaggle API
1. Join and accept the competition rules on Kaggle:
   https://www.kaggle.com/competitions/name-that-llm/rules
2. Create an API token at https://www.kaggle.com/settings (**API → Create New Token**).
3. Save the downloaded `kaggle.json` to `~/.kaggle/kaggle.json` and restrict permissions:
   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
   chmod 600 ~/.kaggle/kaggle.json
   ```
   *(Alternatively, export `KAGGLE_API_TOKEN` or `KAGGLE_USERNAME` + `KAGGLE_KEY`.)*

### 2. Download the Dataset
```bash
./scripts/download_data.sh
```

### 3. Run EDA & Local Baseline
```bash
uv run python -m src.eda
uv run python -m src.baseline
```
This runs 5-fold `StratifiedGroupKFold` CV grouped by `prompt_id` (preventing prompt leakage) using word + char n-gram TF-IDF and class-balanced Logistic Regression, and outputs `submissions/submission.parquet`.

### 4. Push or Upload Your Kaggle Submission Notebook
- Self-contained offline notebook: `notebooks/submission.ipynb`
- To push via CLI, replace `<YOUR_KAGGLE_USERNAME>` in `notebooks/kernel-metadata.json` and run:
  ```bash
  uv run kaggle kernels push -p notebooks
  ```
- Then submit the notebook version to **Name That LLM** on Kaggle (or upload `notebooks/submission.ipynb` directly in the Kaggle Notebook editor).

### 5. Optional Deep Learning Dependencies
For transformer / DeBERTa / ModernBERT experiments (note: local GPU is GTX 1650 4 GB VRAM, so larger fine-tuning runs are best executed on Kaggle GPUs/TPUs):
```bash
uv sync --extra dl
```

## Project Layout
```text
name-that-llm/
├── data/                       # Downloaded competition data (gitignored)
├── models/                     # Saved model artifacts (gitignored)
├── submissions/                # Local submission outputs (gitignored)
├── notebooks/
│   ├── submission.ipynb        # Offline Kaggle Code Competition notebook
│   └── kernel-metadata.json    # Kaggle CLI push metadata
├── scripts/
│   └── download_data.sh        # Checks auth & downloads/unzips competition data
├── src/
│   ├── config.py               # Paths and competition schema constants
│   ├── validation.py           # Balanced accuracy, StratifiedGroupKFold, submission checks
│   ├── eda.py                  # Dataset EDA script
│   └── baseline.py             # Word + char TF-IDF + Balanced LogisticRegression baseline
└── tests/
    └── test_pipeline.py        # Unit & synthetic end-to-end smoke tests
```
