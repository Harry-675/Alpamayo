# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resident Alpamayo model runtime for the web demo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers

from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from webapp.config import MODEL_PATH, VLM_CONFIG_PATH


def patch_vlm_lookups(vlm_path: str | Path) -> None:
    """Route gated Cosmos-Reason2 lookups to a local Qwen3-VL-8B sidecar path."""
    import alpamayo1_5.models.base_model as base_model

    vlm_path = str(vlm_path)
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


class ModelRuntime:
    """Load once, serve trajectory + VQA inference."""

    def __init__(
        self,
        model_path: Path | str = MODEL_PATH,
        vlm_config_path: Path | str = VLM_CONFIG_PATH,
        device: str = "cuda",
    ):
        self.model_path = Path(model_path)
        self.vlm_config_path = Path(vlm_config_path)
        self.device = device
        self.model: Alpamayo1_5 | None = None
        self.processor = None

    def load(self) -> None:
        if not self.vlm_config_path.exists():
            raise FileNotFoundError(
                f"VLM config/tokenizer path not found: {self.vlm_config_path}. "
                "Download Qwen/Qwen3-VL-8B-Instruct sidecar files first."
            )
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model path not found: {self.model_path}")

        patch_vlm_lookups(self.vlm_config_path)
        self.model = Alpamayo1_5.from_pretrained(
            str(self.model_path), dtype=torch.bfloat16
        ).to(self.device)
        self.model.eval()
        self.processor = helper.get_processor(self.model.tokenizer)

    def _ensure_loaded(self) -> None:
        if self.model is None or self.processor is None:
            raise RuntimeError("ModelRuntime is not loaded")

    def _build_traj_inputs(
        self,
        data: dict[str, Any],
        nav_text: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_loaded()
        nav = nav_text.strip() if isinstance(nav_text, str) else None
        if not nav:
            nav = None
        messages = helper.create_message(
            frames=data["image_frames"].flatten(0, 1),
            camera_indices=data["camera_indices"],
            nav_text=nav,
        )
        inputs = self.processor.apply_chat_template(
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
        return helper.to_device(model_inputs, self.device)

    def _build_vqa_inputs(self, data: dict[str, Any], question: str) -> dict[str, Any]:
        self._ensure_loaded()
        messages = helper.create_vqa_message(
            frames=data["image_frames"].flatten(0, 1),
            question=question,
            camera_indices=data["camera_indices"],
        )
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            continue_final_message=True,
            return_dict=True,
            return_tensors="pt",
        )
        return helper.to_device({"tokenized_data": inputs}, self.device)

    @torch.inference_mode()
    def infer_trajectory(
        self,
        data: dict[str, Any],
        num_traj_samples: int = 1,
        max_generation_length: int = 128,
        nav_text: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_loaded()
        nav = nav_text.strip() if isinstance(nav_text, str) else None
        if not nav:
            nav = None
        model_inputs = self._build_traj_inputs(data, nav_text=nav)
        torch.cuda.manual_seed_all(42)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred_xyz, pred_rot, extra = self.model.sample_trajectories_from_data_with_vlm_rollout(
                data=model_inputs,
                top_p=0.98,
                temperature=0.6,
                num_traj_samples=num_traj_samples,
                max_generation_length=max_generation_length,
                return_extra=True,
            )
        # pred_xyz: [B, n_traj_group, K, T, 3]
        pred_xy = pred_xyz[0, 0, :, :, :2].detach().float().cpu().numpy()
        cot = extra.get("cot", [[""]])[0]
        if isinstance(cot, np.ndarray):
            cot_text = str(cot.reshape(-1)[0]) if cot.size else ""
        elif isinstance(cot, (list, tuple)):
            cot_text = str(cot[0]) if cot else ""
        else:
            cot_text = str(cot)
        return {
            "pred_xy": np.asarray(pred_xy).tolist(),  # [K, T, 2]
            "cot": cot_text,
            "nav_text": nav,
            "t0_us": int(data["t0_us"]),
            "clip_id": str(data["clip_id"]),
        }

    @torch.inference_mode()
    def infer_vqa(
        self,
        data: dict[str, Any],
        question: str,
        max_generation_length: int = 256,
        seed: int | None = None,
    ) -> dict[str, Any]:
        self._ensure_loaded()
        model_inputs = self._build_vqa_inputs(data, question)
        if seed is not None:
            torch.cuda.manual_seed_all(seed)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            extra = self.model.generate_text(
                data=model_inputs,
                top_p=0.98,
                temperature=0.6,
                num_samples=1,
                max_generation_length=max_generation_length,
            )
        answer = extra.get("answer", np.array([[""]]))[0, 0]
        cot = extra.get("cot", np.array([[""]]))[0, 0]
        cams = data["camera_indices"].detach().cpu().tolist()
        return {
            "question": question,
            "answer": str(answer),
            "cot": str(cot),
            "cameras_used": cams,
            "t0_us": int(data["t0_us"]),
            "clip_id": str(data["clip_id"]),
        }
