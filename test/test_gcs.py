import pytest
from google.api_core.exceptions import PreconditionFailed

from src.gcs import VersionConflictError, get_model_version, update_model_version, upload_artifacts


def test_get_model_version_existing(mock_gcs):
    client, bucket, blob = mock_gcs
    blob.exists.return_value = True
    blob.download_as_text.return_value = "3\n"  # set BEFORE the call (the original test did this after)
    blob.generation = 1700

    assert get_model_version("bucket-test", "version.txt") == (3, 1700)
    client.return_value.bucket.assert_called_once_with("bucket-test")
    bucket.blob.assert_called_once_with("version.txt")


def test_get_model_version_missing(mock_gcs):
    _, _, blob = mock_gcs
    blob.exists.return_value = False
    assert get_model_version("bucket-test", "version.txt") == (0, 0)
    blob.download_as_text.assert_not_called()


def test_update_model_version_uses_generation_precondition(mock_gcs):
    _, _, blob = mock_gcs
    update_model_version("bucket-test", "version.txt", 4, generation=1700)
    blob.upload_from_string.assert_called_once_with("4", if_generation_match=1700)


@pytest.mark.parametrize("bad", ["4", 4.0, True, None])
def test_update_model_version_rejects_non_int(mock_gcs, bad):
    with pytest.raises(ValueError):
        update_model_version("bucket-test", "version.txt", bad)


def test_update_model_version_conflict(mock_gcs):
    _, _, blob = mock_gcs
    blob.upload_from_string.side_effect = PreconditionFailed("changed")
    with pytest.raises(VersionConflictError):
        update_model_version("bucket-test", "version.txt", 2, generation=1)


def test_upload_artifacts(mock_gcs):
    _, bucket, blob = mock_gcs
    uris = upload_artifacts("bucket-test", "trained_models/v2", {"model.joblib": "/tmp/m", "metadata.json": "/tmp/j"})
    assert uris == ["gs://bucket-test/trained_models/v2/model.joblib", "gs://bucket-test/trained_models/v2/metadata.json"]
    bucket.blob.assert_any_call("trained_models/v2/model.joblib")
    blob.upload_from_filename.assert_any_call("/tmp/m")
