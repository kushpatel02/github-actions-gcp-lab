import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture
def mock_gcs():
    """Patch storage.Client where src.gcs looks it up; yields (client, bucket, blob)."""
    with patch("src.gcs.storage.Client") as client_cls:
        bucket, blob = MagicMock(), MagicMock()
        client_cls.return_value.bucket.return_value = bucket
        bucket.blob.return_value = blob
        yield client_cls, bucket, blob
