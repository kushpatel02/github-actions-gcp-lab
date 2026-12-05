import json
from unittest.mock import patch

import pytest

from src import train_and_save_model as pipeline
from src.model import QualityGateError


@pytest.fixture
def env(tmp_path, monkeypatch):
    out = tmp_path / "gh_output"
    monkeypatch.setenv("GCS_BUCKET_NAME", "bucket-test")
    monkeypatch.setenv("VERSION_FILE_NAME", "version.txt")
    monkeypatch.setenv("LOCAL_MODEL_DIR", str(tmp_path / "model"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    return tmp_path, out


def test_full_run_publishes_next_version(env):
    tmp_path, out = env
    with patch.object(pipeline, "get_model_version", return_value=(4, 99)), \
         patch.object(pipeline, "upload_artifacts", return_value=[]) as upload, \
         patch.object(pipeline, "update_model_version") as update:
        meta = pipeline.run()

    assert meta["model_version"] == 5
    upload.assert_called_once()
    assert upload.call_args.args[1] == "trained_models/v5"
    update.assert_called_once_with("bucket-test", "version.txt", 5, 99)
    saved = json.loads((tmp_path / "model" / "metadata.json").read_text())
    assert saved["model_version"] == 5 and len(saved["features"]) == 30
    assert "model_version=5" in out.read_text().splitlines()


def test_quality_gate_failure_publishes_nothing(env, monkeypatch):
    monkeypatch.setenv("MIN_ACCURACY", "0.999")
    with patch.object(pipeline, "get_model_version", return_value=(4, 99)), \
         patch.object(pipeline, "upload_artifacts") as upload, \
         patch.object(pipeline, "update_model_version") as update:
        with pytest.raises(QualityGateError):
            pipeline.run()
    upload.assert_not_called()
    update.assert_not_called()


def test_missing_bucket_exits(env, monkeypatch):
    monkeypatch.delenv("GCS_BUCKET_NAME")
    with pytest.raises(SystemExit):
        pipeline.run()
