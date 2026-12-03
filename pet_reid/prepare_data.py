"""
Fast Multi-Process Dataset Preparation for Arctic-Pet-ReID.

Combines two open-source individual pet re-identification datasets:
1. DogFaceNet_large (HuggingFace: dimidagd/DogFaceNet_large) -> ~11,171 images, ~2,504 unique dogs
2. CatIndividualImages (Kaggle: timost1234/cat-individuals) -> ~13,536 images, ~518 unique cats

Produces:
- Strictly identity-disjoint train/val split (85% train IDs / 15% unseen test IDs,
  stratified separately by species: dogs & cats). ZERO identity leakage.
- Pre-resized clean JPEGs (max side 512px) on fast local NVMe for saturating 8x H100s.
- Deterministic Shelter-Cam degraded copies of every unseen validation image so
  every baseline (CLIP, zero-shot DINOv2) and our fine-tuned model are evaluated
  byte-for-byte on identical clean & shelter-intake photos.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageOps

from augmentations import apply_deterministic_shelter_cam

DATA_ROOT = Path(os.environ.get("PET_REID_DATA_DIR", "/workspace/data"))
CLEAN_DIR = DATA_ROOT / "clean_images"
SHELTER_VAL_DIR = DATA_ROOT / "shelter_val_images"
RAW_DIR = DATA_ROOT / "raw"

MAX_SIDE = 512
VAL_ID_FRACTION = 0.15
SEED = 42


def _save_resized_pil(img: Image.Image, out_path: Path, max_side: int = MAX_SIDE) -> bool:
    try:
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        if min(w, h) < 32:
            return False
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path, format="JPEG", quality=93, optimize=False)
        return True
    except Exception:
        return False


def _process_cat_zip_entry(args: Tuple[str, str, str]) -> Tuple[str, str, str, bool]:
    zip_path, member, out_path = args
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            data = zf.read(member)
        img = Image.open(io.BytesIO(data))
        ok = _save_resized_pil(img, Path(out_path))
        # Identity is the parent directory name inside the zip
        parts = Path(member).parts
        cat_id = parts[-2] if len(parts) >= 2 else "unknown"
        return (f"cat::{cat_id}", "cat", out_path, ok)
    except Exception:
        return ("", "cat", out_path, False)


def _process_dog_parquet_batch(args: Tuple[str, int, str]) -> List[Tuple[str, str, str]]:
    parquet_path, file_idx, clean_dir = args
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    images_col = table["image"]
    labels_col = table["label"]
    results = []

    for idx in range(len(table)):
        lbl = labels_col[idx].as_py()
        img_struct = images_col[idx].as_py()
        img_bytes = img_struct.get("bytes") if isinstance(img_struct, dict) else None
        if not img_bytes:
            continue
        identity = f"dog::{lbl}"
        out_path = Path(clean_dir) / "dogs" / f"d_{lbl}" / f"f{file_idx}_{idx:06d}.jpg"
        try:
            img = Image.open(io.BytesIO(img_bytes))
            if _save_resized_pil(img, out_path):
                results.append((identity, "dog", str(out_path)))
        except Exception:
            continue
    return results


def _make_shelter_copy(args: Tuple[str, str, int]) -> Tuple[str, bool]:
    src_path, dst_path, seed = args
    try:
        img = Image.open(src_path).convert("RGB")
        degraded = apply_deterministic_shelter_cam(img, seed=seed)
        Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
        degraded.save(dst_path, format="JPEG", quality=90)
        return dst_path, True
    except Exception:
        return dst_path, False


def download_datasets() -> Tuple[List[Path], Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. DogFaceNet_large parquets from HuggingFace (fast parallel curl)
    dog_files = [
        ("train-00000-of-00002.parquet", "https://huggingface.co/datasets/dimidagd/DogFaceNet_large/resolve/main/data/train-00000-of-00002.parquet"),
        ("train-00001-of-00002.parquet", "https://huggingface.co/datasets/dimidagd/DogFaceNet_large/resolve/main/data/train-00001-of-00002.parquet"),
    ]
    dog_paths = []
    procs = []
    for fname, url in dog_files:
        out = RAW_DIR / fname
        dog_paths.append(out)
        if not out.exists() or out.stat().st_size < 100_000_000:
            print(f"[download] Starting {fname}...")
            p = subprocess.Popen(["curl", "-sSL", "-o", str(out), url])
            procs.append((fname, p))

    # 2. CatIndividualImages zip from Kaggle (direct public download)
    cat_zip = RAW_DIR / "cat-individuals.zip"
    if not cat_zip.exists() or cat_zip.stat().st_size < 1_000_000_000:
        print("[download] Starting CatIndividualImages (11.2 GB)...")
        cat_url = "https://www.kaggle.com/api/v1/datasets/download/timost1234/cat-individuals"
        p = subprocess.Popen(["curl", "-sSL", "-o", str(cat_zip), cat_url])
        procs.append(("cat-individuals.zip", p))

    t0 = time.time()
    for name, p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Download failed for {name} (rc={rc})")
        print(f"[download] Finished {name} in {time.time() - t0:.1f}s")

    return dog_paths, cat_zip


def main():
    t_start = time.time()
    n_workers = min(64, os.cpu_count() or 16)
    print(f"[prepare_data] Using {n_workers} CPU workers | DATA_ROOT={DATA_ROOT}")

    dog_parquets, cat_zip = download_datasets()

    # Extract & resize dogs from parquet (parallel per row-group or per file + thread/process)
    print("[prepare_data] Extracting DogFaceNet_large images...")
    t0 = time.time()
    all_records: List[Dict] = []

    # Split parquet rows into chunks across workers for 64-core speed!
    import pyarrow.parquet as pq

    def _extract_dogs_fast():
        records = []
        # Read parquet tables and save in parallel
        for fi, pq_path in enumerate(dog_parquets):
            pf = pq.ParquetFile(pq_path)
            print(f"  {pq_path.name}: {pf.num_row_groups} row groups, {pf.metadata.num_rows} rows")

            def _rg_worker(rg_idx: int):
                tbl = pq.ParquetFile(pq_path).read_row_group(rg_idx)
                imgs = tbl["image"].to_pylist()
                lbls = tbl["label"].to_pylist()
                out = []
                for j, (im_d, lbl) in enumerate(zip(imgs, lbls)):
                    b = im_d.get("bytes") if isinstance(im_d, dict) else None
                    if not b:
                        continue
                    out_p = CLEAN_DIR / "dogs" / f"d_{lbl}" / f"f{fi}_rg{rg_idx}_{j:05d}.jpg"
                    try:
                        if _save_resized_pil(Image.open(io.BytesIO(b)), out_p):
                            out.append((f"dog::{lbl}", "dog", str(out_p)))
                    except Exception:
                        pass
                return out

            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                for chunk in ex.map(_rg_worker, range(pf.num_row_groups)):
                    records.extend(chunk)
        return records

    dog_recs = _extract_dogs_fast()
    print(f"[prepare_data] Extracted {len(dog_recs)} dog images in {time.time() - t0:.1f}s")

    # Extract & resize cats from Kaggle zip in parallel across processes
    print("[prepare_data] Extracting CatIndividualImages...")
    t0 = time.time()
    cat_tasks = []
    with zipfile.ZipFile(cat_zip, "r") as zf:
        for idx, info in enumerate(zf.infolist()):
            if info.is_dir():
                continue
            low = info.filename.lower()
            if not (low.endswith(".jpg") or low.endswith(".jpeg") or low.endswith(".png") or low.endswith(".webp")):
                continue
            parts = Path(info.filename).parts
            if len(parts) < 2:
                continue
            cat_id = parts[-2]
            out_p = str(CLEAN_DIR / "cats" / f"c_{cat_id}" / f"img_{idx:06d}.jpg")
            cat_tasks.append((str(cat_zip), info.filename, out_p))

    print(f"  Found {len(cat_tasks)} candidate cat images in zip. Decoding & resizing with {n_workers} procs...")
    cat_recs = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for ident, sp, path, ok in ex.map(_process_cat_zip_entry, cat_tasks, chunksize=64):
            if ok and ident:
                cat_recs.append((ident, sp, path))
    print(f"[prepare_data] Extracted {len(cat_recs)} cat images in {time.time() - t0:.1f}s")

    # Group by identity and filter to >= 2 images per individual
    by_id: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for ident, sp, path in dog_recs + cat_recs:
        by_id[ident].append((sp, path))

    valid_ids = {k: v for k, v in by_id.items() if len(v) >= 2}
    dog_ids = sorted([k for k, v in valid_ids.items() if v[0][0] == "dog"])
    cat_ids = sorted([k for k, v in valid_ids.items() if v[0][0] == "cat"])

    rng = random.Random(SEED)
    rng.shuffle(dog_ids)
    rng.shuffle(cat_ids)

    n_val_dogs = max(50, int(len(dog_ids) * VAL_ID_FRACTION))
    n_val_cats = max(40, int(len(cat_ids) * VAL_ID_FRACTION))

    val_id_set = set(dog_ids[:n_val_dogs] + cat_ids[:n_val_cats])
    train_id_list = sorted([k for k in valid_ids if k not in val_id_set])
    val_id_list = sorted(list(val_id_set))

    train_id_to_idx = {k: i for i, k in enumerate(train_id_list)}
    val_id_to_idx = {k: i for i, k in enumerate(val_id_list)}

    train_samples = []
    for k in train_id_list:
        cid = train_id_to_idx[k]
        for sp, path in valid_ids[k]:
            train_samples.append({"path": path, "identity": k, "label": cid, "species": sp})

    val_samples = []
    shelter_tasks = []
    for k in val_id_list:
        cid = val_id_to_idx[k]
        for j, (sp, path) in enumerate(valid_ids[k]):
            rel = Path(path).relative_to(CLEAN_DIR)
            shelter_path = str(SHELTER_VAL_DIR / rel)
            seed = int(hashlib.md5(f"{k}_{j}_{SEED}".encode()).hexdigest()[:8], 16)
            shelter_tasks.append((path, shelter_path, seed))
            val_samples.append({
                "path": path,
                "shelter_path": shelter_path,
                "identity": k,
                "label": cid,
                "species": sp,
            })

    print(f"[prepare_data] Generating {len(shelter_tasks)} deterministic Shelter-Cam validation images...")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        ok_count = sum(1 for _, ok in ex.map(_make_shelter_copy, shelter_tasks, chunksize=32) if ok)
    print(f"[prepare_data] Generated {ok_count}/{len(shelter_tasks)} shelter-cam val images in {time.time() - t0:.1f}s")

    manifest = {
        "seed": SEED,
        "stats": {
            "total_train_images": len(train_samples),
            "total_train_identities": len(train_id_list),
            "train_dog_identities": len(dog_ids) - n_val_dogs,
            "train_cat_identities": len(cat_ids) - n_val_cats,
            "total_val_images": len(val_samples),
            "total_val_identities": len(val_id_list),
            "val_dog_identities": n_val_dogs,
            "val_cat_identities": n_val_cats,
        },
        "train": train_samples,
        "val": val_samples,
    }

    manifest_path = DATA_ROOT / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)

    print(f"\n[prepare_data] DONE in {time.time() - t_start:.1f}s!")
    print(json.dumps(manifest["stats"], indent=2))


if __name__ == "__main__":
    main()
