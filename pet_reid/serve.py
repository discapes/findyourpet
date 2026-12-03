"""
Arctic-Pet-ReID GPU Inference API (FastAPI + Verda Serverless Container Ready).

Endpoints:
- GET  /health         : Model metadata, GPU device, latency check
- GET  /benchmark      : Returns verified Before vs. After unseen-pet benchmark metrics
- POST /embed          : Upload an image (file or URL) -> 512-d L2-normalized biometric embedding
- POST /compare        : Compare lost pet photo(s) vs. shelter intake photo(s) -> calibrated match score & verdict
- POST /match          : Rank a list of shelter intake image URLs/base64 against 1..N owner lost-pet photos!
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import List, Optional

import httpx
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from eval_benchmark import build_eval_transform
from model import ArcticPetReID

CHECKPOINT_PATH = os.environ.get("PET_REID_CHECKPOINT", "/workspace/checkpoints/arctic_pet_reid_best.pt")
BENCHMARK_PATH = os.environ.get("PET_REID_BENCHMARK", "/workspace/results/benchmark_results.json")

app = FastAPI(
    title="Arctic-Pet-ReID Biometric Matching API",
    description="Fine-tuned DINOv2-Large Individual Pet Re-Identification running on Verda GPUs.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Engine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[ArcticPetReID] = None
        self.transform = None
        self.config = {}
        self.val_metrics = {}

    def load(self, ckpt_path: str):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.config = ckpt.get("config", {})
        self.val_metrics = ckpt.get("val_metrics", {})
        img_size = self.config.get("img_size", 336)
        self.model = ArcticPetReID(
            backbone_name=self.config.get("backbone", "vit_large_patch14_reg4_dinov2.lvd142m"),
            img_size=img_size,
            embed_dim=self.config.get("embed_dim", 512),
            pretrained=False,
        )
        state = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict")
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.transform = build_eval_transform(img_size)

        # Warmup GPU kernel
        dummy = torch.zeros(1, 3, img_size, img_size, device=self.device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            _ = self.model(dummy)

    @torch.no_grad()
    def embed_images(self, images: List[Image.Image]) -> np.ndarray:
        assert self.model is not None and self.transform is not None
        tensors = torch.stack([self.transform(ImageOps.exif_transpose(im).convert("RGB")) for im in images])
        tensors = tensors.to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            embs = self.model(tensors)
        embs = F.normalize(embs.float(), p=2, dim=-1)
        return embs.cpu().numpy()


engine = Engine()


@app.on_event("startup")
def _startup():
    if Path(CHECKPOINT_PATH).exists():
        engine.load(CHECKPOINT_PATH)
        print(f"[serve] Loaded Arctic-Pet-ReID checkpoint from {CHECKPOINT_PATH} on {engine.device}")
    else:
        print(f"[serve] WARNING: checkpoint not found at {CHECKPOINT_PATH}")


async def _load_image_from_input(url: Optional[str] = None, b64: Optional[str] = None) -> Image.Image:
    if b64:
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if url:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(url, headers={"User-Agent": "ArcticPetReID/1.0"})
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content)).convert("RGB")
    raise HTTPException(status_code=400, detail="Provide either image_url or image_base64")


def _cosine_to_probability(cos_sim: float) -> float:
    """Calibrated logistic mapping from Re-ID cosine similarity to [0, 1] match probability."""
    # Center around ~0.48 decision boundary with sharp slope for biometric embeddings
    z = (cos_sim - 0.48) * 10.0
    return float(1.0 / (1.0 + np.exp(-z)))


class ImageRef(BaseModel):
    id: Optional[str] = None
    image_url: Optional[str] = None
    image_base64: Optional[str] = None


class MatchRequest(BaseModel):
    lost_pet_photos: List[ImageRef] = Field(..., min_length=1, description="1..N photos of the missing pet")
    shelter_candidates: List[ImageRef] = Field(..., min_length=1, description="Shelter intake candidate photos")
    threshold: float = Field(0.50, description="Cosine similarity alert threshold")


@app.get("/health")
def health():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "status": "ok" if engine.model is not None else "no_checkpoint",
        "device": str(engine.device),
        "gpu": gpu_name,
        "config": engine.config,
    }


@app.get("/benchmark")
def get_benchmark():
    if Path(BENCHMARK_PATH).exists():
        with open(BENCHMARK_PATH) as f:
            return json.load(f)
    return {"val_metrics": engine.val_metrics}


@app.post("/embed")
async def embed_upload(file: UploadFile = File(...)):
    if engine.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    t0 = time.perf_counter()
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    emb = engine.embed_images([img])[0]
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "embed_dim": len(emb),
        "latency_ms": round(ms, 2),
        "embedding": emb.tolist(),
    }


@app.post("/compare")
async def compare_uploads(
    lost_pet: UploadFile = File(...),
    shelter_photo: UploadFile = File(...),
):
    if engine.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    t0 = time.perf_counter()
    im1 = Image.open(io.BytesIO(await lost_pet.read())).convert("RGB")
    im2 = Image.open(io.BytesIO(await shelter_photo.read())).convert("RGB")
    embs = engine.embed_images([im1, im2])
    cos_sim = float(np.dot(embs[0], embs[1]))
    prob = _cosine_to_probability(cos_sim)
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "cosine_similarity": round(cos_sim, 4),
        "match_probability": round(prob, 4),
        "alert_verdict": "HIGH_CONFIDENCE_MATCH" if cos_sim >= 0.62 else ("POSSIBLE_MATCH" if cos_sim >= 0.48 else "NO_MATCH"),
        "latency_ms": round(ms, 2),
    }


@app.post("/match")
async def match_candidates(req: MatchRequest):
    if engine.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    t0 = time.perf_counter()

    lost_imgs = [await _load_image_from_input(p.image_url, p.image_base64) for p in req.lost_pet_photos]
    cand_imgs = []
    valid_cands = []
    errors = []
    for idx, c in enumerate(req.shelter_candidates):
        try:
            im = await _load_image_from_input(c.image_url, c.image_base64)
            cand_imgs.append(im)
            valid_cands.append((idx, c))
        except Exception as e:
            errors.append({"index": idx, "id": c.id, "error": str(e)})

    if not cand_imgs:
        raise HTTPException(status_code=400, detail={"message": "No candidate images could be loaded", "errors": errors})

    # Compute L2-normalized multi-photo identity prototype for the lost pet
    lost_embs = engine.embed_images(lost_imgs)
    proto = lost_embs.mean(axis=0)
    proto = proto / max(np.linalg.norm(proto), 1e-8)

    cand_embs = engine.embed_images(cand_imgs)
    proto_sims = cand_embs @ proto
    max_photo_sims = (cand_embs @ lost_embs.T).max(axis=1)

    # Blend multi-photo prototype similarity with best single-view match
    blended = 0.65 * proto_sims + 0.35 * max_photo_sims

    ranked = []
    for i, (orig_idx, cand) in enumerate(valid_cands):
        score = float(blended[i])
        ranked.append({
            "id": cand.id or f"cand_{orig_idx}",
            "image_url": cand.image_url,
            "cosine_similarity": round(score, 4),
            "prototype_similarity": round(float(proto_sims[i]), 4),
            "best_view_similarity": round(float(max_photo_sims[i]), 4),
            "match_probability": round(_cosine_to_probability(score), 4),
            "is_alert": score >= req.threshold,
        })

    ranked.sort(key=lambda x: x["cosine_similarity"], reverse=True)
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "num_lost_photos": len(lost_imgs),
        "num_candidates": len(ranked),
        "latency_ms": round(ms, 2),
        "matches": ranked,
        "errors": errors,
    }
