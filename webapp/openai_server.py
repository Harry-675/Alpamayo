# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible Alpamayo VQA service for VLM_Infer (port 7861).

Single-image VQA only:
- last user message text -> question
- base64 data:image -> repeat x4 temporal frames, camera_indices=[1]
- fake SSE when stream=true
- single concurrency; busy -> HTTP 409
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional, Union

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from webapp.config import MODEL_PATH, VLM_CONFIG_PATH
from webapp.model_runtime import ModelRuntime
from webapp.openai_compat import extract_last_user_vqa, image_bytes_to_frames

MODEL_ID = "Alpamayo-1.5-10B"
DEFAULT_MAX_TOKENS = 256

runtime = ModelRuntime(model_path=MODEL_PATH, vlm_config_path=VLM_CONFIG_PATH)
infer_lock = asyncio.Lock()


class ChatMessage(BaseModel):
    role: str
    content: Optional[Union[str, list[Any]]] = None


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[ChatMessage]
    temperature: Optional[float] = 0.6
    max_tokens: Optional[int] = DEFAULT_MAX_TOKENS
    stream: bool = False
    top_p: Optional[float] = 0.98


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[openai_server] Loading Alpamayo from {MODEL_PATH} ...", flush=True)
    runtime.load()
    print("[openai_server] Model ready.", flush=True)
    yield


app = FastAPI(title="Alpamayo OpenAI-Compatible VQA", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "model_loaded": runtime.model is not None,
        "busy": infer_lock.locked(),
        "model": MODEL_ID,
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "owned_by": "local",
            }
        ],
    }


def _run_vqa(question: str, image_bytes: bytes, max_tokens: int) -> str:
    data = image_bytes_to_frames(image_bytes)
    out = runtime.infer_vqa(
        data,
        question=question,
        max_generation_length=max(16, int(max_tokens or DEFAULT_MAX_TOKENS)),
    )
    answer = (out.get("answer") or "").strip()
    if not answer:
        # fall back to cot if answer span empty
        answer = (out.get("cot") or "").strip()
    return answer or "(empty)"


async def _infer_exclusive(question: str, image_bytes: bytes, max_tokens: int) -> str:
    if infer_lock.locked():
        raise HTTPException(status_code=409, detail="Inference already in progress")
    async with infer_lock:
        return await asyncio.to_thread(_run_vqa, question, image_bytes, max_tokens)


def _completion_payload(text: str, model: str, *, stream_chunk: bool = False) -> dict[str, Any]:
    created = int(time.time())
    if stream_chunk:
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": text},
                    "finish_reason": None,
                }
            ],
        }
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


async def _fake_sse(text: str, model: str, chunk_size: int = 24) -> AsyncIterator[bytes]:
    # Initial role chunk (some clients expect this)
    head = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
    }
    yield f"data: {json.dumps(head, ensure_ascii=False)}\n\n".encode("utf-8")

    if not text:
        text = " "
    for i in range(0, len(text), chunk_size):
        piece = text[i : i + chunk_size]
        payload = _completion_payload(piece, model, stream_chunk=True)
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
        await asyncio.sleep(0)

    tail = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(tail, ensure_ascii=False)}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    messages = [m.model_dump() for m in req.messages]
    try:
        question, image_bytes = extract_last_user_vqa(messages)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    model = req.model or MODEL_ID
    max_tokens = req.max_tokens or DEFAULT_MAX_TOKENS

    try:
        answer = await _infer_exclusive(question, image_bytes, max_tokens)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"VQA failed: {exc}") from exc

    if req.stream:
        return StreamingResponse(
            _fake_sse(answer, model),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )
    return JSONResponse(_completion_payload(answer, model))


# Convenience alias without /v1 prefix (some clients strip it inconsistently)
@app.post("/chat/completions")
async def chat_completions_alias(req: ChatCompletionRequest):
    return await chat_completions(req)
