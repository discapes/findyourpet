"""
Unified Tier-1 Vision Backbone running in BF16 on Verda NVIDIA B200.

Combines:
  1. Arctic-Pet-ReID (512-d) — our fine-tuned DINOv2-Large (Reg4) + GeM + BNNeck biometric
     encoder trained on Verda 8x H100 SXM5 (dogs & cats, 94.07% 1-shot Recall@1, 99.86% ROC-AUC).
     Falls back cleanly to stock facebook/dinov2-large if checkpoint is absent.
  2. SigLIP-SO400M (google/siglip-so400m-patch14-384, 1152-d) — semantic coat/breed/lighting invariance.

Exposes:
  - encode_reid(images)   -> L2-normalized 512-d Arctic-Pet-ReID biometric embeddings (for /embed, /compare, /match)
  - encode_images(images) -> L2-normalized 1664-d weighted fused embeddings (for Tier-2 0.6s Per-Pet Micro-Fine-Tuning)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModel, SiglipImageProcessor, SiglipVisionModel

# Make reid_model importable whether running locally or on B200
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_REID_DIR = _HERE.parent / "pet_reid"
if _REID_DIR.exists() and str(_REID_DIR) not in sys.path:
    sys.path.insert(0, str(_REID_DIR))


def _build_reid_transform(img_size: int = 336):
    return transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


class DualPetBackbone:
    def __init__(
        self,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        reid_checkpoint: Optional[str] = None,
        dinov2_id: str = "facebook/dinov2-large",
        siglip_id: str = "google/siglip-so400m-patch14-384",
    ):
        self.device = device
        self.dtype = dtype
        t0 = time.perf_counter()

        ckpt_path = Path(
            reid_checkpoint
            or os.environ.get("PET_REID_CHECKPOINT", "/workspace/pet_micro/checkpoints/arctic_pet_reid_fp16.pt")
        )
        self.using_arctic_reid = False
        self.reid_config = {}
        self.reid_val_metrics = {}
        self.reid_model = None
        self.reid_transform = None

        if ckpt_path.exists():
            print(f"[backbone] Loading Fine-Tuned Arctic-Pet-ReID (8x H100) from {ckpt_path}...", flush=True)
            try:
                from reid_model import ArcticPetReID
            except ImportError:
                from model import ArcticPetReID  # type: ignore

            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.reid_config = ckpt.get("config", {})
            self.reid_val_metrics = ckpt.get("val_metrics", {})
            img_size = int(self.reid_config.get("img_size", 336))
            self.reid_model = ArcticPetReID(
                backbone_name=self.reid_config.get("backbone", "vit_large_patch14_reg4_dinov2.lvd142m"),
                img_size=img_size,
                embed_dim=int(self.reid_config.get("embed_dim", 512)),
                pretrained=False,
            )
            state = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict")
            self.reid_model.load_state_dict(state, strict=True)
            self.reid_model.to(device).eval()
            for p in self.reid_model.parameters():
                p.requires_grad_(False)
            self.reid_transform = _build_reid_transform(img_size)
            self.dino_dim = int(self.reid_config.get("embed_dim", 512))
            self.using_arctic_reid = True
        else:
            print(f"[backbone] Loading stock {dinov2_id} on {device} ({dtype})...", flush=True)
            self.dino_proc = AutoImageProcessor.from_pretrained(dinov2_id)
            self.dino = AutoModel.from_pretrained(dinov2_id, dtype=dtype, use_kernels=False).to(device).eval()
            for p in self.dino.parameters():
                p.requires_grad_(False)
            self.dino_dim = self.dino.config.hidden_size

        print(f"[backbone] Loading {siglip_id} on {device} ({dtype})...", flush=True)
        self.siglip_proc = SiglipImageProcessor.from_pretrained(siglip_id)
        self.siglip = SiglipVisionModel.from_pretrained(siglip_id, dtype=dtype, use_kernels=False).to(device).eval()
        for p in self.siglip.parameters():
            p.requires_grad_(False)

        self.siglip_dim = self.siglip.config.hidden_size
        self.total_dim = self.dino_dim + self.siglip_dim
        self.backbone_label = (
            f"Arctic-Pet-ReID (8x H100, {self.dino_dim}d) + SigLIP-SO400M ({self.siglip_dim}d)"
            if self.using_arctic_reid
            else f"DINOv2-Large ({self.dino_dim}d) + SigLIP-SO400M ({self.siglip_dim}d)"
        )

        # Warmup CUDA kernels on B200 so live requests have zero JIT overhead
        dummy = Image.new("RGB", (256, 256), (128, 128, 128))
        _ = self.encode_images([dummy, dummy], batch_size=2)
        torch.cuda.synchronize()
        print(f"[backbone] Ready in {time.perf_counter() - t0:.2f}s | {self.backbone_label} | dim={self.total_dim}", flush=True)

    @torch.inference_mode()
    def encode_reid(self, images: List[Image.Image], batch_size: int = 64) -> torch.Tensor:
        """Encode PIL images into L2-normalized 512-d Arctic-Pet-ReID biometric embeddings."""
        vecs = []
        for i in range(0, len(images), batch_size):
            batch = [ImageOps.exif_transpose(im).convert("RGB") for im in images[i : i + batch_size]]
            if self.using_arctic_reid and self.reid_model is not None and self.reid_transform is not None:
                tensors = torch.stack([self.reid_transform(im) for im in batch]).to(self.device)
                with torch.amp.autocast("cuda", dtype=self.dtype, enabled=(self.device == "cuda")):
                    emb = self.reid_model(tensors)
                vecs.append(F.normalize(emb.float(), p=2, dim=-1).to(self.dtype))
            else:
                d_in = self.dino_proc(images=batch, return_tensors="pt").to(self.device, dtype=self.dtype)
                d_out = self.dino(**d_in)
                cls_tok = d_out.last_hidden_state[:, 0]
                patch_mean = d_out.last_hidden_state[:, 1:].mean(dim=1)
                vecs.append(F.normalize((cls_tok + patch_mean) * 0.5, dim=-1))
        return torch.cat(vecs, dim=0)

    @torch.inference_mode()
    def encode_images(
        self,
        images: List[Image.Image],
        batch_size: int = 64,
        return_parts: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode PIL images into L2-normalized fused [Arctic-Pet-ReID || SigLIP] embeddings on GPU."""
        d_all = self.encode_reid(images, batch_size=batch_size)
        sig_vecs = []
        for i in range(0, len(images), batch_size):
            batch = [ImageOps.exif_transpose(im).convert("RGB") for im in images[i : i + batch_size]]
            s_in = self.siglip_proc(images=batch, return_tensors="pt").to(self.device, dtype=self.dtype)
            s_out = self.siglip(**s_in)
            sig_vecs.append(F.normalize(s_out.pooler_output, dim=-1))
        s_all = torch.cat(sig_vecs, dim=0)

        # Weight fine-tuned Arctic-Pet-ReID higher than generic SigLIP when active
        w_reid = 1.35 if self.using_arctic_reid else 1.0
        w_sig = 0.65 if self.using_arctic_reid else 1.0
        fused = F.normalize(torch.cat([d_all * w_reid, s_all * w_sig], dim=-1), dim=-1)

        if return_parts:
            return fused, d_all, s_all
        return fused
