"""Centralized configuration, path management, API key security, and logging."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Ensure Matplotlib uses a writable config directory and prevent OpenMP thread clashes on macOS
os.environ.setdefault("MPLCONFIGDIR", "/tmp/realestate_ai_mpl")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# Project root & core directories
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
MODELS_DIR: Path = ROOT_DIR / "models"
ARTIFACTS_DIR: Path = MODELS_DIR / "artifacts"
RAG_DIR: Path = ROOT_DIR / "rag"
VECTORSTORE_DIR: Path = RAG_DIR / "vectorstore"

# Dataset location & public source (Kaggle Housing Price Prediction dataset mirror)
DATASET_PATH: Path = DATA_DIR / "housing.csv"
DEFAULT_DATASET_URL: str = (
    "https://cdn.jsdelivr.net/gh/letisalba/Data_621@master/Final_Project/csv/Housing.csv"
)

# Saved model & evaluation artifact paths
BEST_MODEL_PATH: Path = ARTIFACTS_DIR / "best_model.joblib"
ALL_MODELS_PATH: Path = ARTIFACTS_DIR / "trained_models.joblib"
METRICS_PATH: Path = ARTIFACTS_DIR / "model_metrics.json"
EVAL_DATA_PATH: Path = ARTIFACTS_DIR / "evaluation_results.joblib"
SHAP_SUMMARY_PATH: Path = ARTIFACTS_DIR / "shap_summary.json"

# Dataset schema definitions
TARGET_COL: str = "price"
NUMERIC_BASE_FEATURES: list[str] = ["area", "bedrooms", "bathrooms", "stories", "parking"]
BINARY_FEATURES: list[str] = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]
CATEGORICAL_FEATURES: list[str] = ["furnishingstatus"]
RAW_FEATURES: list[str] = NUMERIC_BASE_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
FURNISHING_OPTIONS: list[str] = ["furnished", "semi-furnished", "unfurnished"]
YES_NO_OPTIONS: list[str] = ["yes", "no"]

# LLM & Embedding configuration
DEFAULT_GROQ_MODEL: str = "openai/gpt-oss-120b"
SUPPORTED_GROQ_MODELS: list[str] = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
DEFAULT_EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

# Load environment variables once without overwriting explicit shell vars
load_dotenv(dotenv_path=ROOT_DIR / ".env", override=False)


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger with consistent formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        level_name = os.getenv("LOG_LEVEL", "INFO").upper()
        level = getattr(logging, level_name, logging.INFO)
        logger.setLevel(level)

        handler = logging.StreamHandler()
        handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def get_groq_api_key(override_key: Optional[str] = None) -> str:
    """Resolve Groq API key safely from runtime override or environment."""
    key = (override_key or os.getenv("GROQ_API_KEY", "")).strip()
    if key in {"", "your_groq_api_key_here", "YOUR_GROQ_API_KEY"}:
        return ""
    return key


def mask_api_key(api_key: str) -> str:
    """Return a masked representation of an API key for safe UI/log display."""
    if not api_key:
        return "Not configured"
    if len(api_key) <= 8:
        return "****"
    return f"{api_key[:4]}...{api_key[-4:]}"


def get_groq_model(override_model: Optional[str] = None) -> str:
    """Return the configured Groq LLM model identifier."""
    return (override_model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)).strip()


def select_fallback_groq_model(client: Any) -> Optional[str]:
    """Query Groq account models and pick a supported chat completion model."""
    try:
        available = [m.id for m in client.models.list().data]
    except Exception:
        return None
    excluded = ("whisper", "orpheus", "prompt-guard", "safeguard")
    chat_models = [m for m in available if not any(tag in m.lower() for tag in excluded)]
    for preferred in SUPPORTED_GROQ_MODELS:
        if preferred in chat_models:
            return preferred
    return chat_models[0] if chat_models else None


def get_embedding_model_name() -> str:
    """Return the configured Sentence Transformers embedding model name."""
    return os.getenv("EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL).strip()
