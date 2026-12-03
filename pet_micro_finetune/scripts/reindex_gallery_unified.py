"""
Fast (~25s on B200) gallery re-indexer using the unified
Tier-1 Arctic-Pet-ReID (8x H100) + SigLIP-SO400M backbone.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backbone import DualPetBackbone

ROOT = Path(os.environ.get("PET_MICRO_ROOT", "/workspace/pet_micro"))


def main():
    t0 = time.perf_counter()
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    gallery_items = manifest["gallery_items"]

    backbone = DualPetBackbone(device="cuda", dtype=torch.bfloat16)
    print(f"[reindex] Re-encoding {len(gallery_items)} shelter photos with {backbone.backbone_label}...", flush=True)

    imgs = []
    valid = []
    for it in gallery_items:
        try:
            imgs.append(Image.open(it["path"]).convert("RGB"))
            valid.append(it)
        except Exception:
            continue

    fused, reid_part, sig_part = backbone.encode_images(imgs, batch_size=128, return_parts=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"[reindex] Encoded {len(valid)} images in {dt:.2f}s ({len(valid)/dt:.0f} img/s) | dim={fused.shape[-1]}", flush=True)

    out_path = ROOT / "gallery_index.pt"
    torch.save({
        "backbone_label": backbone.backbone_label,
        "using_arctic_reid": backbone.using_arctic_reid,
        "fused": fused.cpu(),
        "dino": reid_part.cpu(),
        "siglip": sig_part.cpu(),
        "items": valid,
    }, out_path)
    print(f"[reindex] Saved unified GPU gallery index -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
