# Name That LLM • reader search, 21 December 2026

The [private Kaggle CPU run](https://www.kaggle.com/code/desmond6101/ntl-reader-evidence-search) finished successfully. Kaggle submission 60204160 remains at 0.756. This study used cached predictions on official training passages. No entry was submitted.

## Decision

Prioritize an independent model with complementary errors, then a three-way Gemini Flash classifier. Keep the existing submission intact. The available validation files do not contain the exact end-to-end predictions of our 0.756 notebook. Measuring incremental gains against it requires generating its predictions on held-out prompts with the fitted stages kept separate from those prompts.

| Method | Change on e11b, percentage points | Change on second ensemble, percentage points |
|---|---:|---:|
| Equal log-probability blend of both complete ensembles | +1.432 | — |
| Qwen3.8-27B within a model family | +0.158 | +0.074 |
| Learned combination of all feature groups | +0.074 | +0.148 |
| Character and word classifiers trained on 4,269 external Flash pairs | −0.034 | 0.000 |
| Select the highest ranked configuration each fold | −0.061 | +0.111 |

The [e11b author](https://www.kaggle.com/datasets/stupidxie/ntl-e11b-audit-oofs) reports 0.771 public. We measured 0.8098 averaged over four validation conditions. The [second ensemble](https://www.kaggle.com/datasets/tbn12321/ntl-stack-oof) scored 0.7969 here and its author reports 0.758 public. Only its final combiner was evaluated out of fold. These scores cannot be converted into reliable leaderboard forecasts.

The fixed blend scored 0.8241 with a paired 95% bootstrap interval of +0.78 to +2.09 percentage points for the change. The gain appeared in all four conditions. The two datasets supply final training predictions. Applying the blend to test passages would require reproducing both inference pipelines. The interval measures prompt sampling uncertainty and cannot account for optimistic upstream validation or a different test distribution.

The Qwen model was the strongest individual correction on the primary data. All five folds selected a correction of 0.1 or 0.2 times the model's score difference between two same-family candidates. Its paired 95% interval spans −0.073 to +0.400 percentage points. Our existing entry already uses a 27B reader, so this could repeat evidence we already use.

## Where to spend the next training run

| Group | Error within group, points | Of which correct label ranked second | Blend gain on all passages from these classes |
|---|---:|---:|---:|
| Gemini 3.6, 3.7 and 3.8 Flash | 4.39 | 3.67 | +0.03 |
| GPT-5.6 Luna, Sol and Terra | 2.58 | 1.98 | +0.30 |
| Claude Fable and the two GLMs | 1.78 | 1.01 | +0.67 |

The first column of numbers counts errors where the predicted and true labels both belong to the group. It is a ceiling for a perfect repair that introduces zero new mistakes on this validation set. The final column attributes all changes by true model, including changes across groups.

1. Generate prompt-held-out scores for the current entry. Compare against an independently trained classifier from another model family on identical folds. The e11b recipe includes Mistral, Gemma, OLMo and Phi. Start with one model and measure the incremental gain and runtime. Inspect Fable versus GLM first because these three true classes contributed 46% of the blend gain.
2. Train a contextual three-way Flash classifier using matched prompts, with a separate comparison for short passages. The two-way vocabulary approach regressed on 14 draws while fixing 8. Check that recall improves for both 3.7 and 3.8. The full ensemble blend hurt 3.7.
3. Test a three-way GPT-5.6 classifier in isolation. Validate the combined model on held-out prompts and under changing class frequencies before spending a submission. A change of 0.044 is needed for 0.800. Tuning only the top two labels missed 38.7% of the primary ensemble's mistakes.

## Reproduction and interpretation

The notebook lists all seven source datasets and their roles. From the project root, run `python scripts/build_reader_search.py` to regenerate it. The Kaggle run used version 1 of the notebook. The downloaded results are in `search_outputs/reader_search_v1/` locally. The directory is excluded from Git by the existing project configuration.

- `comparison.csv` contains the held-out scores. `reader_trials.csv` contains the development scores for 907 configurations across five outer splits. Selectors saw only four folds per split and learned combinations used inner cross-fitting. Some upstream model scores were produced on different splits. The check on the second ensemble uses the same prompts.
- `reader_report.json` gives the per-condition metrics, choices and blend diagnostic. Resampling used 5,000 draws of whole prompts across 150 prompt groups. The 24,557 observations repeat passages from 2,699 rows. Intervals for individual methods do not correct for testing many methods.
- `confusions.csv` counts draws. To reproduce the two additional local tables, run `python -m scripts.reader_diagnostics PATH/train.csv PATH/e11b_oof_rows.parquet PATH/stack_oof.npz search_outputs/reader_search_v1` with the corresponding source files. `error_budget.csv` and `blend_by_model.csv` use fractions of balanced accuracy. Multiply by 100 to obtain percentage points.

