"""
Prepares the individual dog & cat dataset and pre-computes the GPU Gallery Index
on Verda B200 NVMe + HBM3e.

Creates:
  1. /workspace/pet_micro/data/images/... (clean resized JPEGs)
  2. /workspace/pet_micro/data/shelter_queries/... (deterministic Shelter-Cam degraded held-out photos)
  3. /workspace/pet_micro/data/manifest.json (strictly identity-disjoint gallery + 120 test pets + VLM split)
  4. /workspace/pet_micro/gallery_index.pt (pre-encoded DINOv2 + SigLIP embeddings for instant <0.5ms hard-neg mining)
"""

from __future__ import annotations

import io
import json
import os
import random
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps

from backbone import DualPetBackbone
from shelter_aug import apply_shelter_cam

ROOT = Path(os.environ.get("PET_MICRO_ROOT", "/workspace/pet_micro"))
RAW_DIR = ROOT / "raw"
DATA_DIR = ROOT / "data"
IMG_DIR = DATA_DIR / "images"
SHELTER_DIR = DATA_DIR / "shelter_queries"
MAX_SIDE = 448
SEED = 42


def _save_jpeg(img: Image.Image, out_path: Path) -> bool:
    try:
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        if min(w, h) < 40:
            return False
        if max(w, h) > MAX_SIDE:
            scale = MAX_SIDE / float(max(w, h))
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path, format="JPEG", quality=92)
        return True
    except Exception:
        return False


def _extract_dog_parquet(args: Tuple[str, int]) -> List[Tuple[str, str, str]]:
    parquet_path, fidx = args
    table = pq.read_table(parquet_path)
    imgs = table["image"]
    labels = table["label"]
    out = []
    for i in range(len(table)):
        lbl = labels[i].as_py()
        item = imgs[i].as_py()
        b = item.get("bytes") if isinstance(item, dict) else None
        if not b:
            continue
        pet_id = f"dog_{lbl}"
        dst = IMG_DIR / "dogs" / pet_id / f"f{fidx}_{i:05d}.jpg"
        try:
            if dst.exists() or _save_jpeg(Image.open(io.BytesIO(b)), dst):
                out.append((pet_id, "dog", str(dst)))
        except Exception:
            continue
    return out


def _extract_cat_batch(args: Tuple[str, List[Tuple[str, str, str]]]) -> List[Tuple[str, str, str]]:
    zip_path, entries = args
    out = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member, pet_id, dst_str in entries:
            dst = Path(dst_str)
            try:
                if dst.exists() or _save_jpeg(Image.open(io.BytesIO(zf.read(member))), dst):
                    out.append((pet_id, "cat", dst_str))
            except Exception:
                continue
    return out


def _make_shelter_query(args: Tuple[str, str, int]) -> bool:
    src, dst, seed = args
    try:
        im = Image.open(src).convert("RGB")
        deg = apply_shelter_cam(im, seed=seed, strength="medium")
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        deg.save(dst, format="JPEG", quality=88)
        return True
    except Exception:
        return False


def main():
    t0 = time.perf_counter()
    rng = random.Random(SEED)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    SHELTER_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Extract dogs from DogFaceNet_large
    dog_parquets = sorted(RAW_DIR.glob("dog-*.parquet"))
    print(f"[prepare] Extracting dogs from {len(dog_parquets)} parquets...", flush=True)
    records: List[Tuple[str, str, str]] = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for res in ex.map(_extract_dog_parquet, [(str(p), i) for i, p in enumerate(dog_parquets)]):
            records.extend(res)
    print(f"[prepare] Extracted {len(records)} dog photos in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Download & extract real cats from timm/oxford-iiit-pet (12 cat breeds, ~2,400 real cats)
    t_cat = time.perf_counter()
    cat_gallery_items = []
    try:
        from datasets import load_dataset
        print("[prepare] Loading cats from timm/oxford-iiit-pet...", flush=True)
        ds = load_dataset("timm/oxford-iiit-pet", split="train")
        ds_test = load_dataset("timm/oxford-iiit-pet", split="test")
        label_names = ds.features["label"].names if "label" in ds.features else []
        cat_count = 0
        for split_idx, split_ds in enumerate([ds, ds_test]):
            for i in range(len(split_ds)):
                row = split_ds[i]
                # In timm/oxford-iiit-pet, label_cat_dog == 1 is cat (or uppercase breed names are cats)
                is_cat = False
                breed = "cat"
                if "label_cat_dog" in row:
                    # Check breed name casing: in Oxford-IIIT Pet, Cat breeds start with Capital letter
                    lbl_id = row["label"]
                    if label_names and lbl_id < len(label_names):
                        bname = label_names[lbl_id]
                        breed = bname
                        if bname[0].isupper():
                            is_cat = True
                if not is_cat:
                    continue
                pet_id = f"oxcat_{breed.lower().replace(' ', '_')}_{split_idx}_{i:04d}"
                dst = IMG_DIR / "cats" / f"{pet_id}.jpg"
                if dst.exists() or _save_jpeg(row["image"], dst):
                    cat_gallery_items.append({
                        "pet_id": pet_id,
                        "species": "cat",
                        "breed": breed,
                        "path": str(dst),
                    })
                    cat_count += 1
        print(f"[prepare] Extracted {cat_count} real cat photos (12 breeds) in {time.perf_counter() - t_cat:.1f}s", flush=True)
    except Exception as e:
        print(f"[prepare] Warning: oxford-iiit-pet cat download skipped ({e})", flush=True)

    # Group multi-photo individual dogs by pet_id
    by_pet: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for pet_id, species, path in records:
        by_pet[pet_id].append((species, path))

    dogs_multi = [pid for pid, items in by_pet.items() if items[0][0] == "dog" and len(items) >= 4]
    rng.shuffle(dogs_multi)

    # Strictly identity-disjoint split:
    # - 120 Test Pets for Per-Pet Micro-Fine-Tune Benchmark (all unseen unique dogs with >=4 distinct photos)
    # - 50 Held-Out Pets for VLM Forensics Eval
    # - Remaining ~2,334 unique dogs + ~2,400 real cats -> Live Hard-Negative Shelter Gallery + VLM Train split
    test_dogs = dogs_multi[:120]
    vlm_val_dogs = dogs_multi[120:170]
    reserved_ids = set(test_dogs + vlm_val_dogs)

    test_pets = []
    shelter_tasks = []
    for idx, pid in enumerate(test_dogs):
        items = list(by_pet[pid])
        rng.shuffle(items)
        species = items[0][0]
        owner_photos = [p for _, p in items[:3]]
        held_out_clean = items[3][1]
        held_out_shelter = str(SHELTER_DIR / f"{pid}_shelter.jpg")
        shelter_tasks.append((held_out_clean, held_out_shelter, 10000 + idx))
        test_pets.append({
            "pet_id": pid,
            "species": species,
            "owner_photos": owner_photos,
            "held_out_clean": held_out_clean,
            "held_out_shelter": held_out_shelter,
        })

    # Also build shelter-degraded copies for VLM val pets
    vlm_val_pets = []
    for idx, pid in enumerate(vlm_val_dogs):
        items = list(by_pet[pid])
        rng.shuffle(items)
        species = items[0][0]
        owner_photo = items[0][1]
        held_out_clean = items[1][1]
        held_out_shelter = str(SHELTER_DIR / f"vlmval_{pid}_shelter.jpg")
        shelter_tasks.append((held_out_clean, held_out_shelter, 20000 + idx))
        vlm_val_pets.append({
            "pet_id": pid,
            "species": species,
            "owner_photo": owner_photo,
            "held_out_clean": held_out_clean,
            "held_out_shelter": held_out_shelter,
        })

    print(f"[prepare] Creating {len(shelter_tasks)} deterministic Shelter-Cam degraded photos...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        list(ex.map(_make_shelter_query, shelter_tasks))

    # Build background Shelter Distractor Gallery (up to 2 photos per non-reserved dog + all ~2,400 cats)
    gallery_items = []
    vlm_train_pets = []
    for pid, items in sorted(by_pet.items()):
        if pid in reserved_ids:
            continue
        species = items[0][0]
        paths = [p for _, p in items]
        rng.shuffle(paths)
        for p in paths[:2]:
            gallery_items.append({"pet_id": pid, "species": species, "breed": "mixed", "path": p})
        if len(paths) >= 2:
            vlm_train_pets.append({
                "pet_id": pid,
                "species": species,
                "photo_a": paths[0],
                "photo_b": paths[1],
            })

    # Add real cats to gallery (keep 20 demo cats aside with shelter-degraded copies too!)
    rng.shuffle(cat_gallery_items)
    demo_cats = []
    for idx, c in enumerate(cat_gallery_items[:12]):
        sh_path = str(SHELTER_DIR / f"{c['pet_id']}_shelter.jpg")
        _make_shelter_query((c["path"], sh_path, 30000 + idx))
        demo_cats.append({
            "pet_id": c["pet_id"],
            "species": "cat",
            "breed": c["breed"],
            "owner_photos": [c["path"]],
            "held_out_shelter": sh_path,
        })
    gallery_items.extend(cat_gallery_items[12:])

    manifest = {
        "stats": {
            "total_unique_dogs": len(by_pet),
            "total_cats": len(cat_gallery_items),
            "test_pets": len(test_pets),
            "demo_cats": len(demo_cats),
            "vlm_val_pets": len(vlm_val_pets),
            "vlm_train_pets": len(vlm_train_pets),
            "gallery_items": len(gallery_items),
        },
        "test_pets": test_pets,
        "demo_cats": demo_cats,
        "vlm_val_pets": vlm_val_pets,
        "vlm_train_pets": vlm_train_pets,
        "gallery_items": gallery_items,
    }
    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[prepare] Saved manifest: {manifest['stats']}", flush=True)

    # 3. Pre-encode Gallery on B200 in BF16
    t_enc = time.perf_counter()
    backbone = DualPetBackbone(device="cuda", dtype=torch.bfloat16)

    print(f"[prepare] Encoding {len(gallery_items)} gallery photos on B200...", flush=True)
    gal_imgs = []
    valid_gal = []
    for it in gallery_items:
        try:
            gal_imgs.append(Image.open(it["path"]).convert("RGB"))
            valid_gal.append(it)
        except Exception:
            continue

    fused, dino, siglip = backbone.encode_images(gal_imgs, batch_size=128, return_parts=True)
    torch.cuda.synchronize()
    print(f"[prepare] Encoded {len(valid_gal)} gallery images in {time.perf_counter() - t_enc:.2f}s ({len(valid_gal)/(time.perf_counter()-t_enc):.0f} img/s)!", flush=True)

    index_path = ROOT / "gallery_index.pt"
    torch.save({
        "fused": fused.cpu(),
        "dino": dino.cpu(),
        "siglip": siglip.cpu(),
        "items": valid_gal,
    }, index_path)
    print(f"[prepare] Saved GPU gallery index -> {index_path} | Total elapsed: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
