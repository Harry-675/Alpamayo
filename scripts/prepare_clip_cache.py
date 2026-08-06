#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline preprocess of local clips into Alpamayo web-demo cache."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image
from tqdm import tqdm

# Allow running as `python scripts/prepare_clip_cache.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from webapp.clip_data import (  # noqa: E402
    history_timestamps_us,
    image_timestamps_us,
    list_clip_ids,
    load_ego_poses,
    load_match_frames,
    nearest_frame_index,
)
from webapp.config import (  # noqa: E402
    CACHE_ROOT,
    CAMERA_DISPLAY_ORDER,
    CAMERA_LABELS,
    CLIPS_ROOT,
    DEFAULT_CAMERA_MAP,
    NUM_HISTORY_STEPS,
    NUM_IMAGE_FRAMES,
    THUMB_MAX_SIDE,
    TIME_STEP_US,
)


def _make_thumb(src: Path, dst: Path, max_side: int = THUMB_MAX_SIDE) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
        im.save(dst, format="JPEG", quality=85)


def _valid_t0(
    frames: list[dict],
    times_us,
    t0_us: int,
) -> bool:
    """t0 is valid if image window frames exist and pose covers history."""
    img_ts = image_timestamps_us(t0_us, NUM_IMAGE_FRAMES)
    for t in img_ts:
        if nearest_frame_index(frames, int(t)) is None:
            return False
    hist_ts = history_timestamps_us(t0_us, NUM_HISTORY_STEPS)
    if hist_ts[0] < times_us[0] - TIME_STEP_US:
        return False
    if hist_ts[-1] > times_us[-1] + TIME_STEP_US:
        return False
    return True


def prepare_clip(
    clip_id: str,
    clips_root: Path,
    cache_root: Path,
    thumb_workers: int = 8,
) -> dict:
    clip_dir = clips_root / clip_id
    out_dir = cache_root / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = load_match_frames(clip_dir, DEFAULT_CAMERA_MAP)
    if not frames:
        raise RuntimeError(f"{clip_id}: no match frames with all mapped cameras")

    times_us, xyz, rot_mats = load_ego_poses(clip_dir)
    npz_path = out_dir / "ego_poses.npz"
    import numpy as np

    np.savez_compressed(npz_path, times_us=times_us, xyz=xyz, rot_mats=rot_mats)

    # Persist frame index as JSONL for easy browsing
    frames_path = out_dir / "frames.jsonl"
    with frames_path.open("w") as f:
        for fr in frames:
            f.write(json.dumps(fr) + "\n")

    valid_t0 = [fr["t0_us"] for fr in frames if _valid_t0(frames, times_us, fr["t0_us"])]
    if not valid_t0:
        raise RuntimeError(f"{clip_id}: no valid t0 after history/image checks")

    # Thumbnails for preview cameras at each valid t0 (use that match frame's images)
    t0_set = set(valid_t0)
    thumb_jobs: list[tuple[Path, Path]] = []
    for fr in frames:
        if fr["t0_us"] not in t0_set:
            continue
        for alp_idx in CAMERA_DISPLAY_ORDER:
            rel = fr["cameras"][alp_idx]
            src = clip_dir / rel
            folder = DEFAULT_CAMERA_MAP[alp_idx]
            dst = out_dir / "thumbs" / folder / f"{fr['t0_us']}.jpg"
            thumb_jobs.append((src, dst))

    with ThreadPoolExecutor(max_workers=thumb_workers) as ex:
        futs = [ex.submit(_make_thumb, s, d) for s, d in thumb_jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{clip_id} thumbs", leave=False):
            fut.result()

    meta = {
        "clip_id": clip_id,
        "clips_root": str(clips_root),
        "camera_map": {str(k): v for k, v in DEFAULT_CAMERA_MAP.items()},
        "camera_order": CAMERA_DISPLAY_ORDER,
        "camera_labels": CAMERA_LABELS,
        "num_history_steps": NUM_HISTORY_STEPS,
        "num_image_frames": NUM_IMAGE_FRAMES,
        "time_step_us": TIME_STEP_US,
        "t0_us_list": valid_t0,
        "t0_min_us": valid_t0[0],
        "t0_max_us": valid_t0[-1],
        "num_match_frames": len(frames),
        "num_poses": int(len(times_us)),
        "duration_s": (valid_t0[-1] - valid_t0[0]) / 1_000_000.0,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Alpamayo web demo clip cache")
    parser.add_argument("--clips-root", type=Path, default=CLIPS_ROOT)
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    parser.add_argument("--clip-id", type=str, default=None, help="Prepare a single clip")
    parser.add_argument("--thumb-workers", type=int, default=8)
    args = parser.parse_args()

    args.cache_root.mkdir(parents=True, exist_ok=True)
    clip_ids = [args.clip_id] if args.clip_id else list_clip_ids(args.clips_root)
    if not clip_ids:
        raise SystemExit(f"No clips found under {args.clips_root}")

    summary = []
    for clip_id in clip_ids:
        print(f"Preparing {clip_id} ...")
        try:
            meta = prepare_clip(clip_id, args.clips_root, args.cache_root, args.thumb_workers)
            summary.append(
                {
                    "clip_id": clip_id,
                    "ok": True,
                    "num_t0": len(meta["t0_us_list"]),
                    "duration_s": meta["duration_s"],
                }
            )
            print(f"  OK: {len(meta['t0_us_list'])} t0, {meta['duration_s']:.1f}s")
        except Exception as exc:  # noqa: BLE001
            summary.append({"clip_id": clip_id, "ok": False, "error": str(exc)})
            print(f"  FAIL: {exc}")

    (args.cache_root / "index.json").write_text(json.dumps(summary, indent=2))
    ok = sum(1 for s in summary if s.get("ok"))
    print(f"Done: {ok}/{len(summary)} clips cached at {args.cache_root}")


if __name__ == "__main__":
    main()
