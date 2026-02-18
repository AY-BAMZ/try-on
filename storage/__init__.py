"""
S3 storage – upload result images to AWS S3.
Falls back to Base64 if S3 is not configured.
"""

from __future__ import annotations

import io
import logging
import uuid
from datetime import datetime

import boto3
from botocore.exceptions import ClientError, NoCredentialsError
from PIL import Image

from config import AWS_S3_BUCKET, AWS_S3_PREFIX, AWS_S3_REGION

logger = logging.getLogger("tryon.storage")

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = boto3.client("s3", region_name=AWS_S3_REGION)
    return _client


def s3_configured() -> bool:
    return bool(AWS_S3_BUCKET)


def upload_image(img: Image.Image, fmt: str = "PNG") -> str | None:
    """
    Upload a PIL Image to S3 and return its public URL.
    Returns None if S3 is not configured or upload fails.
    """
    if not s3_configured():
        return None

    try:
        buf = io.BytesIO()
        img.save(buf, format=fmt)
        buf.seek(0)

        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        key = f"{AWS_S3_PREFIX}{ts}_{uuid.uuid4().hex[:8]}.{fmt.lower()}"

        content_type = f"image/{fmt.lower()}"
        _get_client().upload_fileobj(
            buf,
            AWS_S3_BUCKET,
            key,
            ExtraArgs={"ContentType": content_type, "ACL": "public-read"},
        )

        url = f"https://{AWS_S3_BUCKET}.s3.{AWS_S3_REGION}.amazonaws.com/{key}"
        logger.info(f"Uploaded to S3: {url}")
        return url

    except (ClientError, NoCredentialsError) as e:
        logger.warning(f"S3 upload failed: {e}")
        return None
