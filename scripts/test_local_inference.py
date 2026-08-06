# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Smoke-test Alpamayo 1.5 using a local checkpoint.

Uses a local Qwen3-VL processor/tokenizer (same base vocab as Cosmos-Reason2)
because Cosmos-Reason2 / PhysicalAI dataset are gated on HuggingFace.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import transformers

from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5


DEFAULT_MODEL = "/mnt/vepfs/share/gw00367839/Documents/models/Alpamayo-1.5-10B"
# Cosmos-Reason2-8B is gated; Qwen3-VL-8B-Instruct matches Alpamayo's VLM architecture.
DEFAULT_VLM_CONFIG = str(
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots"
    / "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
)


def _patch_vlm_lookups(vlm_path: str) -> None:
    """Route gated Cosmos-Reason2 / default processor lookups to a local path."""
    import alpamayo1_5.models.base_model as base_model

    original_processor = transformers.AutoProcessor.from_pretrained
    original_cfg = base_model.Qwen3VLConfig.from_pretrained

    def _proc_from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
        name = str(pretrained_model_name_or_path)
        if "Cosmos-Reason" in name or name in {
            "Qwen/Qwen3-VL-2B-Instruct",
            "Qwen/Qwen3-VL-8B-Instruct",
        }:
            pretrained_model_name_or_path = vlm_path
            kwargs["local_files_only"] = True
        return original_processor(pretrained_model_name_or_path, *args, **kwargs)

    def _cfg_from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
        name = str(pretrained_model_name_or_path)
        if "Cosmos-Reason" in name:
            pretrained_model_name_or_path = vlm_path
            kwargs["local_files_only"] = True
        return original_cfg(pretrained_model_name_or_path, *args, **kwargs)

    transformers.AutoProcessor.from_pretrained = _proc_from_pretrained
    helper.AutoProcessor.from_pretrained = _proc_from_pretrained
    base_model.AutoProcessor.from_pretrained = _proc_from_pretrained
    base_model.Qwen3VLConfig.from_pretrained = _cfg_from_pretrained
    helper.BASE_PROCESSOR_NAME = vlm_path


def _make_synthetic_data(
    num_cameras: int = 4,
    num_frames: int = 4,
    height: int = 512,
    width: int = 768,
) -> dict:
    """Create synthetic inputs with the shapes expected by the model."""
    camera_indices = torch.tensor([0, 1, 2, 6], dtype=torch.int64)[:num_cameras]
    image_frames = torch.randint(
        0, 255, (num_cameras, num_frames, 3, height, width), dtype=torch.uint8
    )
    # Simple forward motion history in ego frame.
    t = torch.linspace(-1.5, 0.0, 16)
    ego_history_xyz = torch.zeros(1, 1, 16, 3)
    ego_history_xyz[0, 0, :, 0] = t * 5.0  # ~5 m/s along x
    ego_history_rot = torch.eye(3).view(1, 1, 1, 3, 3).expand(1, 1, 16, 3, 3).contiguous()
    return {
        "image_frames": image_frames,
        "camera_indices": camera_indices,
        "ego_history_xyz": ego_history_xyz,
        "ego_history_rot": ego_history_rot,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--vlm-config", default=DEFAULT_VLM_CONFIG)
    parser.add_argument("--num-traj-samples", type=int, default=1)
    args = parser.parse_args()

    vlm_path = args.vlm_config
    if not Path(vlm_path).exists():
        raise FileNotFoundError(
            f"VLM config/tokenizer path not found: {vlm_path}. "
            "Download Qwen/Qwen3-VL-8B-Instruct sidecar files first."
        )
    if not Path(args.model).exists():
        raise FileNotFoundError(f"Model path not found: {args.model}")

    print(f"Patching Cosmos-Reason2 lookups -> {vlm_path}")
    _patch_vlm_lookups(vlm_path)

    print(f"Loading model from {args.model} ...")
    model = Alpamayo1_5.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    model.eval()
    print("Model loaded.")

    processor = helper.get_processor(model.tokenizer)
    data = _make_synthetic_data()
    messages = helper.create_message(
        frames=data["image_frames"].flatten(0, 1),
        camera_indices=data["camera_indices"],
    )
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        continue_final_message=True,
        return_dict=True,
        return_tensors="pt",
    )
    model_inputs = {
        "tokenized_data": inputs,
        "ego_history_xyz": data["ego_history_xyz"],
        "ego_history_rot": data["ego_history_rot"],
    }
    model_inputs = helper.to_device(model_inputs, "cuda")

    print("Running sample_trajectories_from_data_with_vlm_rollout ...")
    torch.cuda.manual_seed_all(42)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            data=model_inputs,
            top_p=0.98,
            temperature=0.6,
            num_traj_samples=args.num_traj_samples,
            max_generation_length=128,
            return_extra=True,
        )

    print("pred_xyz shape:", tuple(pred_xyz.shape))
    print("pred_rot shape:", tuple(pred_rot.shape))
    cot = extra.get("cot", [None])[0]
    print("Chain-of-Causation (truncated):\n", (cot or "")[:500])
    finite = torch.isfinite(pred_xyz).all().item()
    print("pred_xyz all finite:", finite)
    print("GPU peak mem (GB):", round(torch.cuda.max_memory_allocated() / 1024**3, 2))
    if not finite:
        raise RuntimeError("Non-finite values in predicted trajectory")
    print("SUCCESS: local model inference completed.")


if __name__ == "__main__":
    main()
