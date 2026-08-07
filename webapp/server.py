# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FastAPI server for the Alpamayo web demo."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from webapp.clip_loader import MODEL_IMAGE_SIZE, ClipCacheStore
from webapp.config import (
    CACHE_ROOT,
    CLIPS_ROOT,
    MODEL_PATH,
    NAV_PRESETS,
    VLM_CONFIG_PATH,
    VQA_CAMERA_ORDER,
    VQA_PRESETS,
)
from webapp.model_runtime import ModelRuntime

STATIC_DIR = Path(__file__).resolve().parent / "static"

store = ClipCacheStore(cache_root=CACHE_ROOT, clips_root=CLIPS_ROOT)
runtime = ModelRuntime(model_path=MODEL_PATH, vlm_config_path=VLM_CONFIG_PATH)
infer_lock = asyncio.Lock()


class TrajectoryRequest(BaseModel):
    clip_id: str
    t0_us: int
    num_traj_samples: int = Field(default=1, ge=1, le=8)
    nav_text: str | None = Field(
        default=None,
        description="Optional navigation instruction, e.g. 'Turn left in 40m.'",
    )


class VQARequest(BaseModel):
    clip_id: str
    t0_us: int
    question: str = Field(min_length=1)
    # Match official notebook default (front wide only). Pass null/omit for default;
    # use e.g. [1, 6] to add front tele, or [0,1,2,6] for all demo cams.
    cameras: list[int] | None = Field(
        default=None,
        description="Alpamayo camera indices for VQA. Default: front wide only.",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Loading Alpamayo model from {MODEL_PATH} ...", flush=True)
    runtime.load()
    print("Model ready.", flush=True)
    yield


app = FastAPI(title="Alpamayo Web Demo", lifespan=lifespan)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "model_loaded": runtime.model is not None,
        "busy": infer_lock.locked(),
        "cache_root": str(CACHE_ROOT),
    }


@app.get("/api/clips")
def list_clips() -> dict[str, Any]:
    return {
        "clips": store.list_clips(),
        "vqa_presets": VQA_PRESETS,
        "nav_presets": NAV_PRESETS,
    }


@app.get("/api/clips/{clip_id}/meta")
def clip_meta(clip_id: str) -> dict[str, Any]:
    try:
        return store.meta(clip_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/clips/{clip_id}/preview")
def clip_preview(
    clip_id: str,
    t0_us: int = Query(...),
    cam: int = Query(..., description="Alpamayo camera index"),
    original: bool = Query(False, description="Serve full-resolution source image"),
    model_input: bool = Query(
        False,
        description="Serve the exact HxW RGB fed into the model before VLM processor",
    ),
):
    try:
        if model_input:
            jpeg = store.model_input_jpeg(clip_id, t0_us, cam)
            return Response(content=jpeg, media_type="image/jpeg")
        path = (
            store.original_image_path(clip_id, t0_us, cam)
            if original
            else store.thumb_path(clip_id, t0_us, cam)
        )
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/runtime/image_info")
def image_info() -> dict[str, Any]:
    h, w = MODEL_IMAGE_SIZE
    return {
        "model_input_hw": [h, w],
        "vlm_max_pixels": 196608,
        "vlm_min_pixels": 163840,
        "note": (
            "Loader resizes to model_input_hw; Qwen-VL processor then shrinks "
            "further to ~max_pixels. Normalized boxes are relative to the "
            "processor view (same aspect), so large errors are usually model "
            "localization limits, not a draw/original mismatch."
        ),
    }

async def _run_exclusive(fn, *args, **kwargs):
    if infer_lock.locked():
        raise HTTPException(status_code=409, detail="Inference already in progress")
    async with infer_lock:
        return await asyncio.to_thread(fn, *args, **kwargs)


@app.post("/api/infer/trajectory")
async def infer_trajectory(req: TrajectoryRequest) -> dict[str, Any]:
    try:
        data = store.load_model_inputs(req.clip_id, req.t0_us)
    except (FileNotFoundError, RuntimeError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _job():
        return runtime.infer_trajectory(
            data,
            num_traj_samples=req.num_traj_samples,
            nav_text=req.nav_text,
        )

    return await _run_exclusive(_job)


@app.post("/api/infer/vqa")
async def infer_vqa(req: VQARequest) -> dict[str, Any]:
    cams = req.cameras if req.cameras else list(VQA_CAMERA_ORDER)
    try:
        data = store.load_model_inputs(req.clip_id, req.t0_us, camera_indices=cams)
    except (FileNotFoundError, RuntimeError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _job():
        return runtime.infer_vqa(data, question=req.question)

    return await _run_exclusive(_job)


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
