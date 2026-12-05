"""Settings read from environment variables (or a local .env file)."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    bucket_name: str | None
    version_file_name: str
    min_accuracy: float
    min_roc_auc: float
    local_model_dir: str


def get_settings() -> Settings:
    return Settings(
        bucket_name=os.getenv("GCS_BUCKET_NAME"),
        version_file_name=os.getenv("VERSION_FILE_NAME", "model_version.txt"),
        min_accuracy=float(os.getenv("MIN_ACCURACY", "0.93")),
        min_roc_auc=float(os.getenv("MIN_ROC_AUC", "0.97")),
        local_model_dir=os.getenv("LOCAL_MODEL_DIR", "model"),
    )
