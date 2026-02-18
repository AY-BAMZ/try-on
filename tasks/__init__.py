"""
Celery worker for asynchronous try-on jobs.

Enable with  USE_CELERY=true  and a running Redis instance.
Start:  celery -A tasks.worker worker --loglevel=info --concurrency=1
"""

from __future__ import annotations

import logging
import uuid

from celery import Celery
from PIL import Image

from config import REDIS_URL

logger = logging.getLogger("tryon.worker")

celery_app = Celery("tryon", broker=REDIS_URL, backend=REDIS_URL)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    task_time_limit=300,
    worker_prefetch_multiplier=1,    # one task at a time (GPU bound)
    worker_concurrency=1,
)

# In-memory result store (for polling before S3 is set up)
# In production → use S3 URLs stored in Redis/DB.
_results: dict[str, dict] = {}


@celery_app.task(bind=True, name="tryon.run_inference")
def run_inference(self, job_id: str, person_b64: str, garment_b64: str):
    """
    Async try-on task.
    Expects Base64-encoded person and garment images.
    Stores result in _results dict and (optionally) S3.
    """
    from pipeline.predictor import predictor
    from utils import base64_to_pil, pil_to_base64
    from storage import upload_image, s3_configured

    self.update_state(state="PROCESSING", meta={"progress": 10})

    # Load models if not already loaded
    predictor.load()
    self.update_state(state="PROCESSING", meta={"progress": 20})

    person_img = base64_to_pil(person_b64)
    garment_img = base64_to_pil(garment_b64)
    self.update_state(state="PROCESSING", meta={"progress": 30})

    result = predictor.predict(person_img, garment_img)
    self.update_state(state="PROCESSING", meta={"progress": 90})

    # Upload or encode
    image_url = upload_image(result.image) if s3_configured() else None
    image_b64 = pil_to_base64(result.image) if image_url is None else None

    output = {
        "status": "completed",
        "image_url": image_url,
        "image_base64": image_b64,
        "elapsed_seconds": result.elapsed,
        "resolution": result.resolution,
        "stages": result.stages,
    }

    _results[job_id] = output
    return output


def get_result(job_id: str) -> dict | None:
    return _results.get(job_id)
