"""
config.py
----------
Central configuration for the Automated Legal Document Redaction project.

All paths are built with pathlib and are RELATIVE to the project root, so the
project can be cloned/copied anywhere (Windows, macOS, Linux) and still work
without editing a single path.

Project root is resolved as the parent of the 'src' folder that this file
lives in, which means it works correctly no matter which directory you launch
the script from (VS Code "Run", terminal, etc.).
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Root & folder paths
# ---------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

API_DIR = PROJECT_ROOT / "api"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHARTS_DIR = PROJECT_ROOT / "charts"
AUDIT_LOGS_DIR = PROJECT_ROOT / "audit_logs"
DATA_DIR = PROJECT_ROOT / "data"

ALL_DIRS = [API_DIR, MODELS_DIR, OUTPUTS_DIR, CHARTS_DIR, AUDIT_LOGS_DIR, DATA_DIR]


def ensure_directories() -> None:
    """Create every required project folder if it does not already exist."""
    for directory in ALL_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# File paths (Day 1)
# ---------------------------------------------------------------------------
LEGAL_DOCUMENTS_CSV = DATA_DIR / "legal_documents.csv"
ENTITY_DATASET_CSV = DATA_DIR / "entity_dataset.csv"
LEGAL_DOCUMENTS_CLEANED_CSV = DATA_DIR / "legal_documents_cleaned.csv"
ENTITY_DATASET_CLEANED_CSV = DATA_DIR / "entity_dataset_cleaned.csv"

# ---------------------------------------------------------------------------
# File paths (Day 2)
# ---------------------------------------------------------------------------
REDACTED_OUTPUT_CSV = OUTPUTS_DIR / "redacted_output.csv"
AUDIT_LOG_CSV = AUDIT_LOGS_DIR / "audit_log.csv"

# ---------------------------------------------------------------------------
# File paths (Day 3)
# ---------------------------------------------------------------------------
REDACTION_CLASSIFIER_PKL = MODELS_DIR / "redaction_classifier.pkl"
TFIDF_VECTORIZER_PKL = MODELS_DIR / "tfidf_vectorizer.pkl"
LABEL_ENCODER_PKL = MODELS_DIR / "label_encoder.pkl"
EVALUATION_REPORT_TXT = OUTPUTS_DIR / "evaluation_report.txt"
MODEL_COMPARISON_CSV = OUTPUTS_DIR / "model_comparison.csv"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Dataset generation settings (Day 1)
# ---------------------------------------------------------------------------
NUM_DOCUMENTS = 2000
