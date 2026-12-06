import uuid
from pathlib import Path
from typing import BinaryIO

from app.core.config import settings

LOCAL_STORAGE_DIR = Path("storage/documents")


# def _get_s3_client():
#     # Lazy import: boto3 is only needed when S3 is actually configured.
#     # Local-only setups (dev, testing stack) must run without it.
#     import boto3
#     from botocore.config import Config

#     return boto3.client(
#         "s3",
#         endpoint_url=settings.S3_ENDPOINT or None,
#         region_name=settings.S3_REGION,
#         aws_access_key_id=settings.S3_ACCESS_KEY_ID or None,
#         aws_secret_access_key=settings.S3_SECRET_ACCESS_KEY or None,
#         config=Config(signature_version="s3v4"),
#     )
def _get_s3_client():
    _validate_s3_config()

    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=settings.S3_ENDPOINT or None,
        region_name=settings.S3_REGION,
        aws_access_key_id=settings.S3_ACCESS_KEY_ID or None,
        aws_secret_access_key=settings.S3_SECRET_ACCESS_KEY or None,
        config=Config(signature_version="s3v4"),
    )

# def _is_s3_configured() -> bool:
#     return bool(settings.S3_ENDPOINT and settings.S3_ACCESS_KEY_ID and settings.S3_SECRET_ACCESS_KEY)
def _is_s3_configured() -> bool:
    return settings.STORAGE_PROVIDER.lower() == "s3"


def _validate_s3_config():
    required = {
        "S3_ENDPOINT": settings.S3_ENDPOINT,
        "S3_ACCESS_KEY_ID": settings.S3_ACCESS_KEY_ID,
        "S3_SECRET_ACCESS_KEY": settings.S3_SECRET_ACCESS_KEY,
        "S3_BUCKET_NAME": settings.S3_BUCKET_NAME,
    }

    missing = [key for key, value in required.items() if not value]

    if missing:
        raise RuntimeError(
            f"Missing S3 configuration: {', '.join(missing)}"
        )

def generate_s3_key(user_id: str, original_filename: str) -> str:
    ext = Path(original_filename).suffix
    return f"{user_id}/{uuid.uuid4().hex}{ext}"


def upload_file(user_id: str, filename: str, file_obj: BinaryIO, content_type: str | None = None) -> str:
    s3_key = generate_s3_key(user_id, filename)
    if _is_s3_configured():
        client = _get_s3_client()
        extra = {"ContentType": content_type} if content_type else {}
        client.upload_fileobj(file_obj, settings.S3_BUCKET_NAME, s3_key, ExtraArgs=extra)
    else:
        local_path = LOCAL_STORAGE_DIR / s3_key
        local_path.parent.mkdir(parents=True, exist_ok=True)
        with open(local_path, "wb") as f:
            f.write(file_obj.read())
    return s3_key


def delete_file(s3_key: str) -> None:
    if _is_s3_configured():
        client = _get_s3_client()
        client.delete_object(Bucket=settings.S3_BUCKET_NAME, Key=s3_key)
    else:
        local_path = LOCAL_STORAGE_DIR / s3_key
        if local_path.exists():
            local_path.unlink()


def read_file_bytes(s3_key: str) -> bytes:
    """Read a stored file's raw bytes (S3 or local).

    Raises FileNotFoundError when the object is missing locally.
    """
    if _is_s3_configured():
        client = _get_s3_client()
        resp = client.get_object(Bucket=settings.S3_BUCKET_NAME, Key=s3_key)
        return resp["Body"].read()
    local_path = LOCAL_STORAGE_DIR / s3_key
    if not local_path.exists():
        raise FileNotFoundError(f"Local file not found: {local_path}")
    return local_path.read_bytes()


def read_document_text(s3_key: str, filename: str) -> str:
    """Read a stored file and parse it to plain text (insight extraction).

    Returns "" on any parse failure — insight extraction must never break.
    """
    try:
        from app.core.document_parser import parse_from_bytes

        return parse_from_bytes(read_file_bytes(s3_key), filename).text
    except Exception:
        return ""
