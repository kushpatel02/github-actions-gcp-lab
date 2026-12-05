"""Train the breast cancer classifier, gate it on quality, and publish a new version to GCS.

Run from the repo root:  python -m src.train_and_save_model
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib

from src.config import get_settings
from src.data import CLASS_NAMES, download_data, feature_names, preprocess_data
from src.gcs import get_model_version, update_model_version, upload_artifacts
from src.model import QualityGateError, check_quality_gate, evaluate_model, train_model


def write_github_output(values: dict) -> None:
    """Expose values to later workflow steps (no-op outside GitHub Actions)."""
    path = os.getenv("GITHUB_OUTPUT")
    if not path:
        return
    with open(path, "a") as fh:
        for key, value in values.items():
            fh.write(f"{key}={value}\n")


def save_local(model, metadata: dict, model_dir: str) -> dict[str, str]:
    out = Path(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.joblib"
    meta_path = out / "metadata.json"
    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps(metadata, indent=2))
    return {"model.joblib": str(model_path), "metadata.json": str(meta_path)}


def run(local_only: bool = False) -> dict:
    settings = get_settings()
    if not local_only and not settings.bucket_name:
        raise SystemExit("GCS_BUCKET_NAME is not set (use --local-only to skip GCS)")

    if local_only:
        current_version, generation = 0, 0
    else:
        current_version, generation = get_model_version(settings.bucket_name, settings.version_file_name)
    new_version = current_version + 1

    X, y = download_data()
    X_train, X_test, y_train, y_test = preprocess_data(X, y)
    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    print(f"Metrics: {json.dumps(metrics)}")

    # Stop here if the model is not good enough: nothing is uploaded and the version is unchanged.
    check_quality_gate(metrics, settings.min_accuracy, settings.min_roc_auc)

    metadata = {
        "model_version": new_version,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": os.getenv("GITHUB_SHA", "local"),
        "dataset": "sklearn breast_cancer (Wisconsin Diagnostic)",
        "model_type": "StandardScaler + RandomForestClassifier",
        "classes": CLASS_NAMES,
        "features": feature_names(),
        "metrics": metrics,
    }
    files = save_local(model, metadata, settings.local_model_dir)

    if not local_only:
        uris = upload_artifacts(settings.bucket_name, f"trained_models/v{new_version}", files)
        for uri in uris:
            print(f"Uploaded {uri}")
        update_model_version(settings.bucket_name, settings.version_file_name, new_version, generation)
        print(f"Model version updated to {new_version}")

    write_github_output({"model_version": new_version, **{k: v for k, v in metrics.items()}})
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-only", action="store_true", help="train and save locally, skip GCS")
    args = parser.parse_args()
    try:
        run(local_only=args.local_only)
    except QualityGateError as exc:
        print(f"::error::{exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
