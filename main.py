"""
Try It On – FastAPI main application

Endpoints:
  GET  /health
  POST /api/v1/try-on              (sync)
  POST /api/v1/try-on/async        (async with polling)
  GET  /api/v1/try-on/status/{id}  (poll result)

Run:
  uvicorn main:app --host 0.0.0.0 --port 8000
  gunicorn -c gunicorn.conf.py main:app
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import CORS_ORIGINS, DEVICE, DTYPE
from api.v1.routes import router as v1_router
from pipeline.predictor import predictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-24s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("tryon")


# ── Lifespan: load models once, release on shutdown ──────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Device={DEVICE}  dtype={DTYPE}")
    predictor.load()
    logger.info("Server ready 🚀")
    yield
    predictor.unload()
    logger.info("Shutdown complete.")


# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Try It On – Virtual Try-On API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(v1_router)


@app.get("/health", tags=["infra"])
async def health():
    return {
        "status": "ok",
        "gpu": torch.cuda.is_available(),
        "device": DEVICE,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "vram_gb": round(torch.cuda.get_device_properties(0).total_mem / 1e9, 1)
        if torch.cuda.is_available()
        else None,
    }


if __name__ == "__main__":
    import uvicorn
    from config import HOST, PORT

    uvicorn.run("main:app", host=HOST, port=PORT, reload=False, workers=1)
