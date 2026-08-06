# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared clip parsing helpers for cache prep and online loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import scipy.spatial.transform as spt

from webapp.config import DEFAULT_CAMERA_MAP, TIME_STEP_US


def list_clip_ids(clips_root: Path) -> list[str]:
    """Return clip directory names under clips_root."""
    if not clips_root.exists():
        return []
    return sorted(
        p.name
        for p in clips_root.iterdir()
        if p.is_dir() and (p / "match_json").is_dir() and (p / "localization_pose").is_dir()
    )


def load_match_frames(
    clip_dir: Path,
    camera_map: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Load match_json entries that have all mapped cameras present.

    Returns a list sorted by target_timestamp, each item:
      {
        "t0_us": int,
        "cameras": {alpamayo_idx: relative_path_str, ...}
      }
    """
    camera_map = camera_map or DEFAULT_CAMERA_MAP
    match_dir = clip_dir / "match_json"
    frames: list[dict[str, Any]] = []
    for path in sorted(match_dir.glob("*.json")):
        data = json.loads(path.read_text())
        frame = data.get("frame", data)
        cams: dict[int, str] = {}
        ok = True
        for alp_idx, folder in camera_map.items():
            rel = frame.get(folder) or ""
            if not rel:
                ok = False
                break
            full = clip_dir / rel
            if not full.is_file():
                ok = False
                break
            cams[alp_idx] = rel
        if not ok:
            continue
        t0_us = int(frame.get("target_timestamp") or path.stem)
        frames.append({"t0_us": t0_us, "cameras": cams})
    frames.sort(key=lambda x: x["t0_us"])
    return frames


def _pose_timestamp_us(payload: dict[str, Any], header: dict[str, Any]) -> int | None:
    mt = payload.get("measurement_time")
    if mt is not None and str(mt).isdigit():
        return int(mt)
    ts = header.get("timestamp")
    if ts is not None and str(ts).isdigit():
        # header timestamps are nanoseconds in this dataset
        return int(int(ts) // 1000)
    return None


def load_ego_poses(clip_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load localization poses sorted by time.

    Returns:
        times_us: (N,) int64
        xyz: (N, 3) float64
        rot_mats: (N, 3, 3) float64
    """
    pose_dir = clip_dir / "localization_pose"
    times: list[int] = []
    xyz_list: list[np.ndarray] = []
    rot_list: list[np.ndarray] = []
    for path in pose_dir.glob("*.json"):
        data = json.loads(path.read_text())
        header = data.get("header", {})
        payload = data.get("payload", data)
        t_us = _pose_timestamp_us(payload, header)
        if t_us is None:
            continue
        pos = payload.get("position")
        euler = payload.get("euler_angles")
        if not pos or not euler:
            continue
        xyz = np.array([pos["x"], pos["y"], pos["z"]], dtype=np.float64)
        rot = spt.Rotation.from_euler(
            "xyz", [euler["x"], euler["y"], euler["z"]], degrees=False
        ).as_matrix()
        times.append(t_us)
        xyz_list.append(xyz)
        rot_list.append(rot)

    if not times:
        raise RuntimeError(f"No localization poses found in {pose_dir}")

    order = np.argsort(np.asarray(times, dtype=np.int64))
    times_us = np.asarray(times, dtype=np.int64)[order]
    xyz = np.stack(xyz_list, axis=0)[order]
    rot_mats = np.stack(rot_list, axis=0)[order]
    # Deduplicate identical timestamps (keep last)
    _, unique_idx = np.unique(times_us, return_index=True)
    # unique returns first occurrence; we want last — reverse trick
    times_rev = times_us[::-1]
    _, uniq_rev = np.unique(times_rev, return_index=True)
    keep = len(times_us) - 1 - uniq_rev
    keep = np.sort(keep)
    return times_us[keep], xyz[keep], rot_mats[keep]


def interpolate_poses(
    query_us: np.ndarray,
    times_us: np.ndarray,
    xyz: np.ndarray,
    rot_mats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate poses at query timestamps (linear xyz + slerp rot)."""
    query_us = np.asarray(query_us, dtype=np.int64)
    out_xyz = np.zeros((len(query_us), 3), dtype=np.float64)
    out_rot = np.zeros((len(query_us), 3, 3), dtype=np.float64)
    rots = spt.Rotation.from_matrix(rot_mats)
    t0 = float(times_us[0])
    t_rel = times_us.astype(np.float64) - t0
    for i, q in enumerate(query_us):
        qf = float(q) - t0
        if qf <= t_rel[0]:
            out_xyz[i] = xyz[0]
            out_rot[i] = rot_mats[0]
            continue
        if qf >= t_rel[-1]:
            out_xyz[i] = xyz[-1]
            out_rot[i] = rot_mats[-1]
            continue
        idx = int(np.searchsorted(t_rel, qf) - 1)
        idx = max(0, min(idx, len(t_rel) - 2))
        t_a, t_b = t_rel[idx], t_rel[idx + 1]
        alpha = 0.0 if t_b == t_a else (qf - t_a) / (t_b - t_a)
        out_xyz[i] = (1.0 - alpha) * xyz[idx] + alpha * xyz[idx + 1]
        out_rot[i] = spt.Slerp([t_a, t_b], rots[idx : idx + 2])([qf]).as_matrix()[0]
    return out_xyz, out_rot


def history_timestamps_us(t0_us: int, num_steps: int = 16) -> np.ndarray:
    """Timestamps for ego history ending at t0."""
    offsets = np.arange(-(num_steps - 1), 1, dtype=np.int64) * TIME_STEP_US
    return t0_us + offsets


def image_timestamps_us(t0_us: int, num_frames: int = 4) -> np.ndarray:
    """Timestamps for multi-frame image window ending at t0."""
    return np.asarray(
        [t0_us - (num_frames - 1 - i) * TIME_STEP_US for i in range(num_frames)],
        dtype=np.int64,
    )


def world_to_ego_frame(
    xyz_world: np.ndarray,
    rot_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform trajectory into the frame of the last pose (t0)."""
    t0_xyz = xyz_world[-1]
    t0_rot = spt.Rotation.from_matrix(rot_world[-1])
    t0_rot_inv = t0_rot.inv()
    xyz_local = t0_rot_inv.apply(xyz_world - t0_xyz)
    rot_local = (t0_rot_inv * spt.Rotation.from_matrix(rot_world)).as_matrix()
    return xyz_local.astype(np.float32), rot_local.astype(np.float32)


def nearest_frame_index(frames: list[dict[str, Any]], t_us: int) -> int | None:
    """Find index of frame with target_timestamp closest to t_us within half step."""
    if not frames:
        return None
    ts = np.asarray([f["t0_us"] for f in frames], dtype=np.int64)
    idx = int(np.argmin(np.abs(ts - t_us)))
    if abs(int(ts[idx]) - int(t_us)) > TIME_STEP_US // 2:
        return None
    return idx
