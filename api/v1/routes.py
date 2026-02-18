"""
API v1 routes – /api/v1/try-on
"""

from __future__ import annotations

import logging
import time
import uuid

import torch
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from pydantic import BaseModel

from config import USE_CELERY
from pipeline.predictor import predictor
from storage import s3_configured, upload_image
from utils import normalize_upload, pil_to_base64

logger = logging.getLogger("tryon.api")

router = APIRouter(prefix="/api/v1", tags=["try-on"])


# ── Response schemas ──────────────────────────────────────────────────────────
class TryOnSyncResponse(BaseModel):
    status: str
    image_url: str | None = None
    image_base64: str | None = None
    elapsed_seconds: float
    resolution: str
    stages: dict[str, float]


class TryOnAsyncResponse(BaseModel):
    status: str
    job_id: str
    message: str


class JobStatusResponse(BaseModel):
    status: str
    progress: int | None = None
    image_url: str | None = None
    image_base64: str | None = None
    elapsed_seconds: float | None = None
    resolution: str | None = None
    stages: dict[str, float] | None = None


# ── Background task runner (non-Celery) ───────────────────────────────────────
_bg_results: dict[str, dict] = {}


def _bg_inference(job_id: str, person_bytes: bytes, garment_bytes: bytes):
    """Run inference in a FastAPI BackgroundTask."""
    try:
        _bg_results[job_id] = {"status": "processing", "progress": 30}

        person_img = normalize_upload(person_bytes)
        garment_img = normalize_upload(garment_bytes)

        result = predictor.predict(person_img, garment_img)

        image_url = upload_image(result.image) if s3_configured() else None
        image_b64 = pil_to_base64(result.image) if image_url is None else None

        _bg_results[job_id] = {
            "status": "completed",
            "progress": 100,
            "image_url": image_url,
            "image_base64": image_b64,
            "elapsed_seconds": result.elapsed,
            "resolution": result.resolution,
            "stages": result.stages,
        }
    except Exception as exc:
        logger.error(f"Background job {job_id} failed: {exc}", exc_info=True)
        _bg_results[job_id] = {"status": "failed", "error": str(exc)}


# ══════════════════════════════════════════════════════════════════════════════
#  Endpoints
# ══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/try-on",
    response_model=TryOnSyncResponse,
    summary="Virtual Try-On (synchronous)",
    description="Upload person + garment images → receive the composited result.",
)
async def try_on_sync(
    person_img: UploadFile = File(..., description="Full-body photo of the person"),
    garment_img: UploadFile = File(..., description="Product shot of the garment"),
):
    """Synchronous try-on – blocks until inference completes (~15 s)."""
    t0 = time.time()
    logger.info(f"[sync] person={person_img.filename}  garment={garment_img.filename}")

    try:
        person = normalize_upload(await person_img.read())
        garment = normalize_upload(await garment_img.read())
    except Exception as exc:
        raise HTTPException(400, f"Invalid image: {exc}")

    try:
        result = predictor.predict(person, garment)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise HTTPException(503, "GPU OOM – retry in a moment.")
    except Exception as exc:
        logger.error(f"Inference failed: {exc}", exc_info=True)
        raise HTTPException(500, f"Inference error: {exc}")

    image_url = upload_image(result.image) if s3_configured() else None
    image_b64 = pil_to_base64(result.image) if image_url is None else None

    return TryOnSyncResponse(
        status="success",
        image_url=image_url,
        image_base64=image_b64,
        elapsed_seconds=result.elapsed,
        resolution=result.resolution,
        stages=result.stages,
    )


@router.post(
    "/try-on/async",
    response_model=TryOnAsyncResponse,
    summary="Virtual Try-On (async job)",
    description="Submit a try-on job and poll /status/{job_id} for result.",
)
async def try_on_async(
    background_tasks: BackgroundTasks,
    person_img: UploadFile = File(...),
    garment_img: UploadFile = File(...),
):
    """Async try-on – returns immediately with a job_id for polling."""
    job_id = uuid.uuid4().hex

    person_bytes = await person_img.read()
    garment_bytes = await garment_img.read()

    if USE_CELERY:
        import base64
        from tasks import run_inference

        p_b64 = base64.b64encode(person_bytes).decode()
        g_b64 = base64.b64encode(garment_bytes).decode()
        run_inference.delay(job_id, p_b64, g_b64)
    else:
        _bg_results[job_id] = {"status": "queued", "progress": 0}
        background_tasks.add_task(_bg_inference, job_id, person_bytes, garment_bytes)

    return TryOnAsyncResponse(
        status="queued",
        job_id=job_id,
        message="Job submitted. Poll GET /api/v1/try-on/status/{job_id}",
    )


@router.get(
    "/try-on/status/{job_id}",
    response_model=JobStatusResponse,
    summary="Poll async job status",
)
async def try_on_status(job_id: str):
    """Check progress and retrieve the result of an async try-on job."""
    if USE_CELERY:
        from tasks import celery_app, get_result

        task = celery_app.AsyncResult(job_id)
        if task.state == "PENDING":
            return JobStatusResponse(status="queued", progress=0)
        if task.state == "PROCESSING":
            return JobStatusResponse(
                status="processing",
                progress=task.info.get("progress", 50),
            )
        if task.state == "SUCCESS":
            data = task.result or get_result(job_id) or {}
            return JobStatusResponse(**data)
        return JobStatusResponse(status=task.state.lower(), progress=0)

    data = _bg_results.get(job_id)
    if data is None:
        raise HTTPException(404, "Job not found")
    return JobStatusResponse(**data)
