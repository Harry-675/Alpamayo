# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Online clip loader: assemble Alpamayo inputs from cache + original images."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from webapp.clip_data import (
    history_timestamps_us,
    image_timestamps_us,
    interpolate_poses,
    nearest_frame_index,
    world_to_ego_frame,
)
from webapp.config import (
    CACHE_ROOT,
    CAMERA_DISPLAY_ORDER,
    CLIPS_ROOT,
    DEFAULT_CAMERA_MAP,
    NUM_HISTORY_STEPS,
    NUM_IMAGE_FRAMES,
)

# Common CHW spatial size for stacking multi-camera tensors (H, W).
MODEL_IMAGE_SIZE = (1080, 1920)


def _load_rgb_chw(path: Path, size_hw: tuple[int, int] = MODEL_IMAGE_SIZE) -> torch.Tensor:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (size_hw[1], size_hw[0]):
            im = im.resize((size_hw[1], size_hw[0]), Image.Resampling.BILINEAR)
        arr = np.array(im, dtype=np.uint8, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _load_rgb_pil(path: Path, size_hw: tuple[int, int] | None = None) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if size_hw is not None and im.size != (size_hw[1], size_hw[0]):
            im = im.resize((size_hw[1], size_hw[0]), Image.Resampling.BILINEAR)
        return im.copy()


class ClipCacheStore:
    """Read preprocessed clip cache."""

    def __init__(self, cache_root: Path = CACHE_ROOT, clips_root: Path = CLIPS_ROOT):
        self.cache_root = Path(cache_root)
        self.clips_root = Path(clips_root)

    def list_clips(self) -> list[dict[str, Any]]:
        # Prefer scanning cache dirs so a partial/stale index.json during
        # incremental prepare does not hide already-ready clips.
        out: list[dict[str, Any]] = []
        if not self.cache_root.exists():
            return out
        for p in sorted(self.cache_root.iterdir()):
            meta_path = p / "meta.json"
            if not meta_path.is_file():
                continue
            meta = json.loads(meta_path.read_text())
            out.append(
                {
                    "clip_id": meta["clip_id"],
                    "ok": True,
                    "num_t0": len(meta.get("t0_us_list", [])),
                    "duration_s": meta.get("duration_s", 0.0),
                }
            )
        if out:
            return out
        index_path = self.cache_root / "index.json"
        if index_path.exists():
            data = json.loads(index_path.read_text())
            return [x for x in data if x.get("ok")]
        return out

    def meta(self, clip_id: str) -> dict[str, Any]:
        path = self.cache_root / clip_id / "meta.json"
        if not path.exists():
            raise FileNotFoundError(f"Cache meta not found for clip {clip_id}: {path}")
        return json.loads(path.read_text())

    def _snap_t0(self, clip_id: str, t0_us: int) -> int:
        t0_list = self.meta(clip_id)["t0_us_list"]
        return int(min(t0_list, key=lambda t: abs(t - t0_us)))

    def thumb_path(self, clip_id: str, t0_us: int, alp_cam: int) -> Path:
        folder = DEFAULT_CAMERA_MAP[alp_cam]
        path = self.cache_root / clip_id / "thumbs" / folder / f"{t0_us}.jpg"
        if not path.exists():
            nearest = self._snap_t0(clip_id, t0_us)
            path = self.cache_root / clip_id / "thumbs" / folder / f"{nearest}.jpg"
        if not path.exists():
            raise FileNotFoundError(f"Thumbnail missing: {path}")
        return path

    def original_image_path(self, clip_id: str, t0_us: int, alp_cam: int) -> Path:
        """Resolve full-resolution JPEG under the clip data root."""
        if alp_cam not in DEFAULT_CAMERA_MAP:
            raise KeyError(f"Unknown camera index: {alp_cam}")
        meta = self.meta(clip_id)
        clips_root = Path(meta.get("clips_root") or self.clips_root)
        t0_us = self._snap_t0(clip_id, t0_us)
        frames = self._frames(clip_id)
        idx = nearest_frame_index(list(frames), t0_us)
        if idx is None:
            raise FileNotFoundError(f"No frame near t0={t0_us} for clip {clip_id}")
        rel = frames[idx]["cameras"].get(alp_cam)
        if not rel:
            raise FileNotFoundError(f"Camera {alp_cam} missing at t0={t0_us}")
        path = clips_root / clip_id / rel
        if not path.is_file():
            raise FileNotFoundError(f"Original image missing: {path}")
        return path

    def model_input_jpeg(self, clip_id: str, t0_us: int, alp_cam: int) -> bytes:
        """JPEG bytes of the exact RGB tensor size fed into the model (pre-processor)."""
        import io

        path = self.original_image_path(clip_id, t0_us, alp_cam)
        im = _load_rgb_pil(path, MODEL_IMAGE_SIZE)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    @lru_cache(maxsize=8)
    def _frames(self, clip_id: str) -> tuple[dict[str, Any], ...]:
        path = self.cache_root / clip_id / "frames.jsonl"
        frames = []
        with path.open() as f:
            for line in f:
                fr = json.loads(line)
                cams = {int(k): v for k, v in fr["cameras"].items()}
                frames.append({"t0_us": int(fr["t0_us"]), "cameras": cams})
        return tuple(frames)

    @lru_cache(maxsize=8)
    def _poses(self, clip_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        data = np.load(self.cache_root / clip_id / "ego_poses.npz")
        return data["times_us"], data["xyz"], data["rot_mats"]

    def load_model_inputs(
        self,
        clip_id: str,
        t0_us: int,
        camera_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        """Build Alpamayo-ready tensors for a clip at t0_us.

        Args:
            camera_indices: Subset of Alpamayo camera ids to include.
                Defaults to ``CAMERA_DISPLAY_ORDER`` (4 cams). Official VQA
                examples often use only the front wide camera.
        """
        meta = self.meta(clip_id)
        clips_root = Path(meta.get("clips_root") or self.clips_root)
        clip_dir = clips_root / clip_id
        frames = list(self._frames(clip_id))
        times_us, xyz, rot_mats = self._poses(clip_id)

        # Snap t0 to nearest valid cached timestamp
        t0_list = meta["t0_us_list"]
        t0_us = int(min(t0_list, key=lambda t: abs(t - t0_us)))

        cam_order = list(camera_indices) if camera_indices else list(CAMERA_DISPLAY_ORDER)
        for alp_idx in cam_order:
            if alp_idx not in DEFAULT_CAMERA_MAP:
                raise KeyError(f"Unknown camera index: {alp_idx}")

        img_ts = image_timestamps_us(t0_us, NUM_IMAGE_FRAMES)
        image_list = []
        for alp_idx in cam_order:
            cam_frames = []
            for t in img_ts:
                idx = nearest_frame_index(frames, int(t))
                if idx is None:
                    raise RuntimeError(f"Missing image frame near {t} for camera {alp_idx}")
                rel = frames[idx]["cameras"][alp_idx]
                img_path = clip_dir / rel
                cam_frames.append(_load_rgb_chw(img_path))
            image_list.append(torch.stack(cam_frames, dim=0))

        image_frames = torch.stack(image_list, dim=0)  # (Ncam, T, C, H, W)
        cam_tensor = torch.tensor(cam_order, dtype=torch.int64)

        hist_ts = history_timestamps_us(t0_us, NUM_HISTORY_STEPS)
        hist_xyz_w, hist_rot_w = interpolate_poses(hist_ts, times_us, xyz, rot_mats)
        hist_xyz, hist_rot = world_to_ego_frame(hist_xyz_w, hist_rot_w)

        return {
            "clip_id": clip_id,
            "t0_us": t0_us,
            "image_frames": image_frames,
            "camera_indices": cam_tensor,
            "ego_history_xyz": torch.from_numpy(hist_xyz).float().unsqueeze(0).unsqueeze(0),
            "ego_history_rot": torch.from_numpy(hist_rot).float().unsqueeze(0).unsqueeze(0),
        }
