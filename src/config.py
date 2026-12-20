"""Shared paths and competition constants for Name That LLM."""

from pathlib import Path

COMPETITION_SLUG = "name-that-llm"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KAGGLE_INPUT_DIR = Path("/kaggle/input/competitions") / COMPETITION_SLUG
KAGGLE_LEGACY_INPUT_DIR = Path("/kaggle/input") / COMPETITION_SLUG

LOCAL_DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"

ID_COL = "id"
PROMPT_ID_COL = "prompt_id"
TEXT_COL = "text"
TARGET_COL = "model"

TRAIN_FILENAME = "train.csv"
TEST_FILENAME = "test.csv"
SAMPLE_SUBMISSION_FILENAME = "sample_submission.parquet"
SUBMISSION_FILENAME = "submission.parquet"

DEFAULT_SEED = 42
DEFAULT_N_FOLDS = 5


def resolve_data_dir(data_dir: Path | str | None = None) -> Path:
    """Resolve competition data directory for local runs or Kaggle Notebooks."""
    if data_dir is not None:
        return Path(data_dir)
    if KAGGLE_INPUT_DIR.exists():
        return KAGGLE_INPUT_DIR
    if KAGGLE_LEGACY_INPUT_DIR.exists():
        return KAGGLE_LEGACY_INPUT_DIR
    return LOCAL_DATA_DIR
