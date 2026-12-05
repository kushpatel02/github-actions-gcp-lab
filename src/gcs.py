"""Google Cloud Storage helpers: model versioning and artifact upload."""
from google.api_core.exceptions import PreconditionFailed
from google.cloud import storage


class VersionConflictError(Exception):
    """Another run changed the version file between our read and our write."""


def get_model_version(bucket_name: str, version_file_name: str) -> tuple[int, int]:
    """Return (current_version, generation) of the version file.

    generation is 0 when the file does not exist yet. It is passed back to
    update_model_version so two pipeline runs can't both claim the same version.
    """
    bucket = storage.Client().bucket(bucket_name)
    blob = bucket.blob(version_file_name)
    if not blob.exists():
        return 0, 0
    blob.reload()
    return int(blob.download_as_text().strip()), int(blob.generation)


def update_model_version(bucket_name: str, version_file_name: str, version: int, generation: int = 0) -> None:
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError("Version must be an integer")
    bucket = storage.Client().bucket(bucket_name)
    blob = bucket.blob(version_file_name)
    try:
        # if_generation_match=0 means "only if the file does not exist yet".
        blob.upload_from_string(str(version), if_generation_match=generation)
    except PreconditionFailed as exc:
        raise VersionConflictError(
            f"{version_file_name} changed while this run was training; re-run the pipeline"
        ) from exc


def upload_artifacts(bucket_name: str, prefix: str, files: dict[str, str]) -> list[str]:
    """Upload {blob_name: local_path} under prefix/ and return the gs:// URIs."""
    bucket = storage.Client().bucket(bucket_name)
    uris = []
    for blob_name, local_path in files.items():
        full_name = f"{prefix}/{blob_name}"
        bucket.blob(full_name).upload_from_filename(local_path)
        uris.append(f"gs://{bucket_name}/{full_name}")
    return uris
