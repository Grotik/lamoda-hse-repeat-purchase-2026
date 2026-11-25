"""Central configuration for the Lamoda HSE Repeat Purchase 2026 pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_data_dir() -> Path:
    """Resolve raw data directory (project root by default, or ./data if moved)."""
    if (PROJECT_ROOT / "train.csv").exists():
        return PROJECT_ROOT
    if (PROJECT_ROOT / "data" / "train.csv").exists():
        return PROJECT_ROOT / "data"
    return PROJECT_ROOT


DATA_DIR = _resolve_data_dir()
CACHE_DIR = PROJECT_ROOT / "cache"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
OOF_DIR = PROJECT_ROOT / "oof"
PREDS_DIR = PROJECT_ROOT / "preds"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"

# Competition temporal rules
LAG_DAYS = 14
HISTORY_MAX_DAYS = 730  # ~2 years
TARGET_HORIZON_MONTHS = 3

# Competition schema
ID_COL = "customer_id"
DATE_COL = "scoring_date"
TARGET_COL = "target"
SUBMISSION_SCORE_COL = "score"

# Evaluation metric
AP_TOP_FRACTION = 0.20

# Known scoring cohorts
TRAIN_DATES = ("2022-01-01", "2022-02-01", "2022-03-01")
TEST_DATE = "2022-04-01"
TEMPORAL_VAL_DATE = "2022-03-01"

# Validation defaults
N_FOLDS = 5
RANDOM_SEED = 42


@dataclass(frozen=True)
class PipelinePaths:
    data_dir: Path = DATA_DIR
    cache_dir: Path = CACHE_DIR
    experiments_dir: Path = EXPERIMENTS_DIR
    oof_dir: Path = OOF_DIR
    preds_dir: Path = PREDS_DIR
    submissions_dir: Path = SUBMISSIONS_DIR

    @property
    def train_csv(self) -> Path:
        return self.data_dir / "train.csv"

    @property
    def test_csv(self) -> Path:
        return self.data_dir / "test.csv"

    @property
    def sample_submission_csv(self) -> Path:
        return self.data_dir / "sample_submission.csv"

    @property
    def orders_parquet(self) -> Path:
        return self.data_dir / "orders.parquet"

    @property
    def products_parquet(self) -> Path:
        return self.data_dir / "products.parquet"

    def ensure_output_dirs(self) -> None:
        for d in (
            self.cache_dir,
            self.experiments_dir,
            self.oof_dir,
            self.preds_dir,
            self.submissions_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


PATHS = PipelinePaths()
