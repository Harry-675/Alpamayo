# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paths and camera mapping for the Alpamayo web demo."""

from __future__ import annotations

from pathlib import Path

CLIPS_ROOT = Path("/mnt/vepfs/share/gw00367839/Data/clips")
CACHE_ROOT = Path("/mnt/vepfs/share/gw00367839/Data/alpamayo_web_cache")
MODEL_PATH = Path("/mnt/vepfs/share/gw00367839/Documents/models/Alpamayo-1.5-10B")
VLM_CONFIG_PATH = Path.home() / (
    ".cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/"
    "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
)

# Alpamayo camera index -> clip folder name
DEFAULT_CAMERA_MAP: dict[int, str] = {
    0: "camera_5",  # Front left
    1: "camera_1",  # Front wide
    2: "camera_3",  # Front right
    6: "traffic_2",  # Front tele
}

CAMERA_DISPLAY_ORDER = [0, 1, 2, 6]
# Official VQA notebook uses a single front-wide camera; multi-cam + low
# max_pixels tends to latch answers/boxes onto the most salient obstacle.
VQA_CAMERA_ORDER = [1]
CAMERA_LABELS = {
    0: "Front left",
    1: "Front",
    2: "Front right",
    6: "Front tele",
}

NUM_HISTORY_STEPS = 16
NUM_IMAGE_FRAMES = 4
TIME_STEP_S = 0.1
TIME_STEP_US = int(TIME_STEP_S * 1_000_000)
THUMB_MAX_SIDE = 320

VQA_PRESETS = [
    "Describe the scene.",
    "What are the key traffic elements visible in this scene and how should they influence driving behavior?",
    "Is the lane ahead clear?",
    "Are there any pedestrians or cyclists nearby?",
    "Where is the exit sign? Return the bounding box as [x1, y1, x2, y2] in normalized coordinates.",
]

NAV_PRESETS = [
    "Continue straight.",
    "Turn left in 40m.",
    "Turn right in 40m.",
    "Keep left at the fork.",
    "Keep right at the fork.",
    "Stop and wait.",
]
