# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers: OpenAI chat messages -> single-image Alpamayo VQA inputs."""

from __future__ import annotations

import base64
import io
import re
from typing import Any

import numpy as np
import torch
from PIL import Image

from webapp.clip_loader import MODEL_IMAGE_SIZE
from webapp.config import NUM_IMAGE_FRAMES

_DATA_URL_RE = re.compile(r"^data:(image/[\w+.-]+);base64,(.+)$", re.DOTALL | re.IGNORECASE)


def parse_data_url(data_url: str) -> bytes:
    m = _DATA_URL_RE.match((data_url or "").strip())
    if not m:
        raise ValueError("Only base64 data:image/...;base64,... image URLs are supported")
    return base64.b64decode(m.group(2).strip())


def _pil_to_chw(im: Image.Image, size_hw: tuple[int, int] = MODEL_IMAGE_SIZE) -> torch.Tensor:
    im = im.convert("RGB")
    if im.size != (size_hw[1], size_hw[0]):
        im = im.resize((size_hw[1], size_hw[0]), Image.Resampling.BILINEAR)
    arr = np.array(im, dtype=np.uint8, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def image_bytes_to_frames(
    raw: bytes,
    *,
    num_frames: int = NUM_IMAGE_FRAMES,
    camera_index: int = 1,
) -> dict[str, Any]:
    """Build Alpamayo VQA tensors by repeating one image across the temporal window."""
    with Image.open(io.BytesIO(raw)) as im:
        chw = _pil_to_chw(im)
    # (Ncam=1, T, C, H, W)
    frames = chw.unsqueeze(0).repeat(1, num_frames, 1, 1, 1)
    return {
        "image_frames": frames,
        "camera_indices": torch.tensor([camera_index], dtype=torch.int64),
        "clip_id": "openai_single_image",
        "t0_us": 0,
    }


def _content_to_text_and_images(content: Any) -> tuple[str, list[str]]:
    """Extract plain text + data-URL images from OpenAI message content."""
    if content is None:
        return "", []
    if isinstance(content, str):
        return content.strip(), []
    if not isinstance(content, list):
        return str(content).strip(), []

    texts: list[str] = []
    images: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "text":
            t = (part.get("text") or "").strip()
            if t:
                texts.append(t)
        elif ptype == "image_url":
            url_obj = part.get("image_url") or {}
            url = url_obj.get("url") if isinstance(url_obj, dict) else url_obj
            url = (url or "").strip()
            if url:
                images.append(url)
        elif ptype == "image":
            # occasional alternate shape
            url = (part.get("image") or part.get("url") or "").strip()
            if url:
                images.append(url)
    return "\n".join(texts).strip(), images


def extract_last_user_vqa(messages: list[dict[str, Any]]) -> tuple[str, bytes]:
    """Use the last user turn only: question text + one base64 image."""
    last_user = None
    for msg in reversed(messages or []):
        if isinstance(msg, dict) and msg.get("role") == "user":
            last_user = msg
            break
    if last_user is None:
        raise ValueError("No user message found")

    question, images = _content_to_text_and_images(last_user.get("content"))
    if not question:
        raise ValueError("Last user message has empty text (question required)")
    if not images:
        raise ValueError("Last user message must include a base64 data:image URL")
    if len(images) > 1:
        # phase-1: single image only; take the last attached image
        images = images[-1:]
    raw = parse_data_url(images[0])
    return question, raw
